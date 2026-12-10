//! Blocking range transport used only by the native indexer. The system curl
//! handles redirects and TLS with the operator's configured trust store.
use rg_index::{Error, RangeRead};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    process::Command,
    time::UNIX_EPOCH,
};
type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    pub size: u64,
    pub etag: String,
    pub modified_s: i64,
    pub modified: String,
}
impl Identity {
    pub fn validator(&self) -> &str {
        if self.etag.is_empty() || self.etag.starts_with("W/") {
            &self.modified
        } else {
            &self.etag
        }
    }
}
enum Location {
    File(File),
    Http(String),
}
pub struct Source {
    location: Location,
    identity: Option<Identity>,
}
impl Source {
    pub fn open(url: &str) -> Result<Self> {
        if url.starts_with("https://") || url.starts_with("http://") {
            return Ok(Self {
                location: Location::Http(url.to_owned()),
                identity: None,
            });
        }
        let f = File::open(url.strip_prefix("file://").unwrap_or(url))?;
        let identity = local_id(&f)?;
        Ok(Self {
            location: Location::File(f),
            identity: Some(identity),
        })
    }
    pub fn identity(&self) -> Result<&Identity> {
        self.identity
            .as_ref()
            .ok_or_else(|| "object identity unknown".into())
    }
}
fn local_id(file: &File) -> Result<Identity> {
    let meta = file.metadata()?;
    let modified = meta.modified()?;
    Ok(Identity {
        size: meta.len(),
        modified_s: modified.duration_since(UNIX_EPOCH)?.as_secs().try_into()?,
        modified: httpdate::fmt_http_date(modified),
        etag: String::new(),
    })
}
impl RangeRead for Source {
    fn read(&mut self, start: u64, end: u64) -> Result<Vec<u8>> {
        if start >= end {
            return Err("empty range".into());
        }
        let (id, bytes) = match &mut self.location {
            Location::File(f) => {
                let id = local_id(f)?;
                if start >= id.size {
                    return Err("range beyond EOF".into());
                }
                let mut buf = vec![0; usize::try_from(id.size.min(end) - start)?];
                f.seek(SeekFrom::Start(start))?;
                f.read_exact(&mut buf)?;
                if local_id(f)? != id {
                    return Err("file changed during read".into());
                }
                (id, buf)
            }
            Location::Http(url) => {
                let range = format!("{start}-{}", end - 1);
                let max_size = (end - start).to_string();
                let res = Command::new("curl")
                    .args([
                        "--silent",
                        "--show-error",
                        "--fail",
                        "--location",
                        "--suppress-connect-headers",
                        "--proto",
                        "=http,https",
                        "--proto-redir",
                        "=http,https",
                        "--max-filesize",
                        &max_size,
                        "--range",
                        &range,
                        "--include",
                        "--url",
                        url,
                    ])
                    .output()?;
                if !res.status.success() {
                    return Err(format!("HTTP range read failed ({})", res.status).into());
                }
                parse_response(&res.stdout, start, end)?
            }
        };
        if self.identity.as_ref().is_some_and(|known| known != &id) {
            return Err("object changed while indexing".into());
        }
        self.identity = Some(id);
        Ok(bytes)
    }
}
fn parse_response(mut raw: &[u8], start: u64, end: u64) -> Result<(Identity, Vec<u8>)> {
    let (headers, body) = loop {
        let pos = raw
            .windows(4)
            .position(|s| s == b"\r\n\r\n")
            .ok_or("missing response headers")?;
        let headers = std::str::from_utf8(&raw[..pos])?;
        raw = &raw[pos + 4..];
        let status = headers
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .ok_or("missing response status")?
            .parse::<u16>()?;
        if (300..400).contains(&status) || (100..200).contains(&status) {
            continue;
        }
        if status != 206 {
            return Err("server did not return HTTP 206".into());
        }
        break (headers, raw);
    };
    let get = |name: &str| {
        headers
            .lines()
            .filter_map(|l| l.split_once(':'))
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.trim())
    };
    let range = get("content-range")
        .and_then(|v| v.strip_prefix("bytes "))
        .ok_or("missing Content-Range total")?;
    let (span, total) = range.split_once('/').ok_or("invalid Content-Range")?;
    let size = total.parse()?;
    let (a, b) = span.split_once('-').ok_or("invalid Content-Range extent")?;
    if start >= size
        || a.parse::<u64>()? != start
        || b.parse::<u64>()? != end.min(size) - 1
        || body.len() as u64 != end.min(size) - start
    {
        return Err("wrong range response".into());
    }
    let modified = get("last-modified").unwrap_or_default();
    let modified_s = httpdate::parse_http_date(modified)
        .ok()
        .and_then(|d| d.duration_since(UNIX_EPOCH).ok())
        .and_then(|d| d.as_secs().try_into().ok())
        .unwrap_or(0);
    Ok((
        Identity {
            size,
            modified_s,
            modified: modified.to_owned(),
            etag: get("etag").unwrap_or_default().to_owned(),
        },
        body.to_vec(),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranges_capture_one_object_identity() {
        let response=b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /asset\r\n\r\nHTTP/2 206\r\nContent-Range: bytes 3-5/6\r\nETag: \"hello\"\r\nLast-Modified: Wed, 21 Oct 2015 07:28:00 GMT\r\n\r\n123";
        let (id, body) = parse_response(response, 3, 10000).unwrap();
        assert_eq!(id.size, 6);
        assert_eq!(id.validator(), "\"hello\"");
        assert_eq!(id.modified_s, 1445412480);
        assert_eq!(body, b"123");
        assert!(parse_response(response, 2, 6).is_err());
        assert!(parse_response(&response[..response.len() - 1], 3, 6).is_err());
    }
}
