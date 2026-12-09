//! Projection of the first Pixels element. Attribute values borrow the XML buffer.
//! Unrelated annotations, comments and CDATA never become plane mappings.
use super::ifd::{Invalid, Result};
use rg_core::AxesDesc;

#[derive(Default, Debug)]
pub(super) struct Run {
    pub ifd: Option<u32>,
    pub first: [u32; 3],
    pub count: Option<u32>,
}
pub(super) struct Pixels {
    pub axes: AxesDesc,
    pub xy: [u32; 2],
    order: [usize; 3],
    pub runs: Vec<Run>,
    pub scale: [f64; 3],
}

// Visit quoted attributes without constructing a DOM or copying strings.
fn attrs(mut s: &str, mut visit: impl FnMut(&str, &str) -> Result<()>) -> Result<()> {
    while !s.trim_start().is_empty() {
        s = s.trim_start();
        let (key, rest) = s
            .split_once('=')
            .ok_or(Invalid("missing attribute value"))?;
        let key = key.trim_end();
        if key.is_empty() || key.contains(char::is_whitespace) {
            return Err(Invalid("invalid attribute name"));
        }
        let rest = rest.trim_start();
        let quote = rest
            .chars()
            .next()
            .filter(|c| matches!(c, '\'' | '"'))
            .ok_or(Invalid("unquoted attribute"))?;
        let (val, next) = rest[1..]
            .split_once(quote)
            .ok_or(Invalid("unterminated attribute"))?;
        visit(key, val)?;
        s = next;
    }
    Ok(())
}
fn uint(v: &str) -> Result<u32> {
    v.parse().map_err(|_| Invalid("integer attribute"))
}

impl Pixels {
    pub fn parse(bytes: &[u8], samples: u16) -> Result<Self> {
        let mut s = std::str::from_utf8(bytes)
            .map_err(|_| Invalid("OME XML encoding"))?
            .trim_end_matches('\0');
        let mut out = None;
        let mut channels = 0u32;
        let mut uuid = None;
        let mut stack = Vec::new();
        while let Some((_, rest)) = s.split_once('<') {
            if let Some((body, term)) = [("!--", "-->"), ("![CDATA[", "]]>"), ("?", "?>")]
                .into_iter()
                .find_map(|(p, t)| rest.strip_prefix(p).map(|v| (v, t)))
            {
                s = body
                    .split_once(term)
                    .ok_or(Invalid("unterminated XML section"))?
                    .1;
                continue;
            }
            if rest.starts_with('!') {
                return Err(Invalid("XML declaration unsupported"));
            }
            let mut quote = None;
            let end = rest
                .bytes()
                .position(|b| {
                    if quote == Some(b) {
                        quote = None
                    } else if quote.is_none() {
                        if b == b'>' {
                            return true;
                        }
                        if matches!(b, b'\'' | b'"') {
                            quote = Some(b)
                        }
                    }
                    false
                })
                .ok_or(Invalid("unterminated XML tag"))?;
            s = &rest[end + 1..];
            let raw = rest[..end].trim_end();
            let empty = raw.ends_with('/');
            let tag = raw.trim_end_matches('/');
            let (name, attributes) = tag.split_once(char::is_whitespace).unwrap_or((tag, ""));
            let closing = name.starts_with('/');
            let qualified = name.trim_start_matches('/');
            let local = qualified.rsplit(':').next().unwrap();
            if closing {
                if stack.pop() != Some(qualified) {
                    return Err(Invalid("unbalanced XML"));
                }
                if local == "Pixels" && out.is_some() {
                    break;
                }
                continue;
            }
            let parent = stack.last().and_then(|s: &&str| s.rsplit(':').next());
            match local {
                "OME" => attrs(attributes, |k, v| {
                    if k == "UUID" {
                        uuid = Some(v.to_owned())
                    }
                    Ok(())
                })?,
                "Pixels" if parent == Some("Image") => {
                    let mut p = Pixels {
                        axes: AxesDesc { t: 0, c: 0, z: 0 },
                        xy: [0; 2],
                        order: [3; 3],
                        runs: Vec::new(),
                        scale: [1.; 3],
                    };
                    attrs(attributes, |k, v| {
                        match k {
                            "SizeT" => p.axes.t = uint(v)?,
                            "SizeC" => p.axes.c = uint(v)?,
                            "SizeZ" => p.axes.z = uint(v)?,
                            "SizeX" => p.xy[0] = uint(v)?,
                            "SizeY" => p.xy[1] = uint(v)?,
                            "DimensionOrder" => {
                                let v = v
                                    .strip_prefix("XY")
                                    .filter(|s| s.len() == 3)
                                    .ok_or(Invalid("DimensionOrder"))?;
                                let mut seen = [false; 3];
                                for (d, b) in p.order.iter_mut().zip(v.bytes()) {
                                    *d = match b {
                                        b'T' => 0,
                                        b'C' => 1,
                                        b'Z' => 2,
                                        _ => return Err(Invalid("DimensionOrder")),
                                    };
                                    if std::mem::replace(&mut seen[*d], true) {
                                        return Err(Invalid("duplicate axis"));
                                    }
                                }
                            }
                            "PhysicalSizeX" | "PhysicalSizeY" | "PhysicalSizeZ" => {
                                let i = match k {
                                    "PhysicalSizeX" => 0,
                                    "PhysicalSizeY" => 1,
                                    _ => 2,
                                };
                                let size: f64 = v.parse().map_err(|_| Invalid("physical size"))?;
                                if !size.is_finite() || size <= 0. {
                                    return Err(Invalid("physical size"));
                                }
                                p.scale[i] = size;
                            }
                            _ => {}
                        }
                        Ok(())
                    })?;
                    if [p.axes.t, p.axes.c, p.axes.z, p.xy[0], p.xy[1]].contains(&0)
                        || p.order.contains(&3)
                        || p.axes.c % u32::from(samples) != 0
                    {
                        return Err(Invalid("Pixels dimensions"));
                    }
                    p.axes.c /= u32::from(samples);
                    u64::from(p.axes.t)
                        .checked_mul(p.axes.c.into())
                        .and_then(|n| n.checked_mul(p.axes.z.into()))
                        .ok_or(Invalid("plane count overflow"))?;
                    out = Some(p);
                }
                "Channel" if parent == Some("Pixels") && out.is_some() => {
                    let mut spp = 1;
                    attrs(attributes, |k, v| {
                        if k == "SamplesPerPixel" {
                            spp = uint(v)?
                        }
                        Ok(())
                    })?;
                    if spp != u32::from(samples) {
                        return Err(Invalid("Channel SamplesPerPixel"));
                    }
                    channels = channels
                        .checked_add(1)
                        .ok_or(Invalid("channel count overflow"))?;
                }
                "TiffData" if parent == Some("Pixels") && out.is_some() => {
                    let mut run = Run::default();
                    attrs(attributes, |k, v| {
                        match k {
                            "IFD" => run.ifd = Some(uint(v)?),
                            "PlaneCount" => run.count = Some(uint(v)?),
                            "FirstT" => run.first[0] = uint(v)?,
                            "FirstC" => run.first[1] = uint(v)?,
                            "FirstZ" => run.first[2] = uint(v)?,
                            _ => {}
                        }
                        Ok(())
                    })?;
                    out.as_mut().unwrap().runs.push(run);
                }
                "UUID" if parent == Some("TiffData") && out.is_some() => {
                    if uuid.as_deref() != s.split_once('<').map(|(v, _)| v.trim()) || empty {
                        return Err(Invalid("foreign TIFF object"));
                    }
                }
                _ => {}
            }
            if !empty {
                stack.push(qualified)
            } else if local == "Pixels" && out.is_some() {
                break;
            }
        }
        let p = out.ok_or(Invalid("missing Pixels"))?;
        if stack.iter().any(|q| q.rsplit(':').next() == Some("Pixels")) {
            return Err(Invalid("unterminated Pixels"));
        }
        if channels != 0 && channels != p.axes.c {
            return Err(Invalid("channel count"));
        }
        Ok(p)
    }
    pub fn ordinal(&self, first: [u32; 3]) -> Result<u64> {
        let dims = [self.axes.t, self.axes.c, self.axes.z];
        let mut n = 0;
        for &axis in self.order.iter().rev() {
            if first[axis] >= dims[axis] {
                return Err(Invalid("TiffData first coordinate"));
            }
            n = n * u64::from(dims[axis]) + u64::from(first[axis]);
        }
        Ok(n)
    }
    pub fn canonical(&self, mut ordinal: u64) -> u64 {
        let dims = [self.axes.t, self.axes.c, self.axes.z];
        let mut coords = [0; 3];
        for &axis in &self.order {
            coords[axis] = ordinal % u64::from(dims[axis]);
            ordinal /= u64::from(dims[axis]);
        }
        (coords[0] * u64::from(self.axes.c) + coords[1]) * u64::from(self.axes.z) + coords[2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xml(order: &str, children: &str) -> String {
        format!(
            "<?xml version='1.0'?><o:OME UUID='u'><o:Image><!-- <Pixels/> --><o:Pixels ID='x>y' SizeX='9' SizeY='6' SizeZ='2' SizeC='3' SizeT='4' DimensionOrder='{order}'>{children}</o:Pixels></o:Image></o:OME>"
        )
    }
    #[test]
    fn all_six_raster_orders() {
        for (suffix, stride) in [
            ("TCZ", [1, 4, 12]),
            ("TZC", [1, 8, 4]),
            ("CTZ", [3, 1, 12]),
            ("CZT", [6, 1, 3]),
            ("ZTC", [2, 8, 1]),
            ("ZCT", [6, 2, 1]),
        ] {
            let input = xml(
                &format!("XY{suffix}"),
                "<![CDATA[<TiffData/>]]><TiffData FirstC='2' PlaneCount='1'><UUID>u</UUID></TiffData>",
            );
            let p = Pixels::parse(input.as_bytes(), 1).unwrap();
            assert_eq!(p.runs.len(), 1);
            assert_eq!(p.runs[0].first, [0, 2, 0]);
            for t in 0..4 {
                for c in 0..3 {
                    for z in 0..2 {
                        let expected = u64::from(t * stride[0] + c * stride[1] + z * stride[2]);
                        assert_eq!(p.ordinal([t, c, z]).unwrap(), expected);
                        assert_eq!(p.canonical(expected), u64::from((t * 3 + c) * 2 + z));
                    }
                }
            }
        }
    }
    #[test]
    fn interleaved_samples_and_invalid_metadata() {
        let rgb = xml("XYZCT", "<Channel SamplesPerPixel='3'/>");
        assert_eq!(Pixels::parse(rgb.as_bytes(), 3).unwrap().axes.c, 1);
        for bad in [
            rgb.replace("XYZCT", "XYCCT"),
            rgb.replace("SizeZ='2'", "SizeZ='0'"),
            rgb.replace("</o:Pixels>", ""),
            rgb.replace("'3'/>", "'1'/>"),
            rgb.replace("SizeT='4'", "SizeT='-1'"),
            rgb.replace("SizeT='4'", "SizeT='4294967296'"),
            xml("XYZCT", "<TiffData><UUID>foreign</UUID></TiffData>"),
        ] {
            assert!(Pixels::parse(bad.as_bytes(), 3).is_err(), "{bad}");
        }
        let huge = xml("XYZCT", "")
            .replace("SizeT='4'", "SizeT='4294967295'")
            .replace("SizeZ='2'", "SizeZ='4294967295'");
        assert!(Pixels::parse(huge.as_bytes(), 1).is_err());
    }
}
