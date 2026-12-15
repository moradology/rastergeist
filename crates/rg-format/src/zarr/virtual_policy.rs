//! Centralized memory limits and URL/SSRF authorization policy for virtual Zarr stores.
use crate::FormatError;
use zarr_virtual::{EndpointPolicy, Error as ZvError, ErrorKind as ZvErrorKind, Origin, ReadLimits};

/// Initial browser-safe resource limits for virtual Zarr stores.
pub const MAX_KERCHUNK_MANIFEST_BYTES: usize = 4 << 20;
pub const MAX_ICECHUNK_MANIFEST_BYTES: usize = 4 << 20;
/// Raw compressed framing allowance for Icechunk binary objects (header + zstd framing).
pub const MAX_ICECHUNK_RAW_OBJECT_BYTES: u64 = (4 << 20) + (64 << 10);
pub const MAX_HIERARCHY_METADATA_BYTES: usize = 8 << 20;
pub const MAX_KERCHUNK_EXPANDED_BYTES: usize = 8 << 20;
pub const MAX_PARSED_METADATA_BYTES: usize = 16 << 20;
pub const MAX_CACHED_MANIFESTS: usize = 4;
pub const MAX_CACHED_MANIFEST_BYTES: usize = 8 << 20;
pub const MAX_REF_JSON_BYTES: usize = 64 << 10;
pub const MAX_TARGET_URI_BYTES: usize = 8 << 10;
pub const MAX_WHOLE_CHUNK_BYTES: usize = 4 << 20;
pub const MAX_CONCURRENT_METADATA_READS: usize = 4;
pub const MAX_METADATA_ROUNDS: usize = 64;
pub const MAX_HIERARCHY_NODES: usize = 4_096;
pub const MAX_SNAPSHOT_NODES: usize = 4_096;
pub const MAX_SNAPSHOT_MANIFEST_REFS: usize = 65_536;
pub const MAX_MANIFEST_CHUNK_REFS: usize = 262_144;

/// Build the browser-safe [`ReadLimits`] passed to `zarr-virtual`.
pub fn virtual_read_limits() -> ReadLimits {
    ReadLimits::default()
        .with_max_manifest_bytes(MAX_ICECHUNK_MANIFEST_BYTES)
        .with_max_kerchunk_manifest_bytes(MAX_KERCHUNK_MANIFEST_BYTES)
        .with_max_chunk_bytes(MAX_WHOLE_CHUNK_BYTES)
        .with_max_cached_manifests(MAX_CACHED_MANIFESTS)
        .with_max_cached_manifest_bytes(Some(MAX_CACHED_MANIFEST_BYTES))
        .with_max_kerchunk_target_uri_bytes(MAX_TARGET_URI_BYTES)
        .with_max_kerchunk_expanded_bytes(MAX_KERCHUNK_EXPANDED_BYTES)
        .with_max_hierarchy_nodes(MAX_HIERARCHY_NODES)
        .with_max_hierarchy_metadata_bytes(MAX_HIERARCHY_METADATA_BYTES)
        .with_max_parsed_metadata_bytes(Some(MAX_PARSED_METADATA_BYTES))
        .with_max_snapshot_nodes(Some(MAX_SNAPSHOT_NODES))
        .with_max_snapshot_manifest_refs(Some(MAX_SNAPSHOT_MANIFEST_REFS))
        .with_max_manifest_chunk_refs(Some(MAX_MANIFEST_CHUNK_REFS))
}

/// Strip query string and fragment before placing a URL in an error message.
pub fn redact_url(url: &str) -> &str {
    url.split(['?', '#']).next().unwrap_or(url)
}

fn has_control(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x1f || b == 0x7f)
}

/// Parse an `http://` or `https://` URL's canonical origin (`scheme://host[:port]`).
/// Rejects credentials, backslashes, control characters, empty hosts, and non-HTTP schemes.
pub fn parse_http_origin(url: &str) -> Option<String> {
    if has_control(url) || url.contains('\\') {
        return None;
    }
    let (scheme, rest) = url.split_once("://")?;
    let scheme_lower = scheme.to_ascii_lowercase();
    if scheme_lower != "http" && scheme_lower != "https" {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next()?;
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    // Reject whitespace or percent-encoding in authority.
    if authority
        .bytes()
        .any(|b| b.is_ascii_whitespace() || b == b'%')
    {
        return None;
    }
    let host_lower = authority.to_ascii_lowercase();
    // Normalize default ports so https://host:443 matches https://host.
    let normalized = match (scheme_lower.as_str(), host_lower.as_str()) {
        ("https", h) if h.ends_with(":443") => &h[..h.len() - 4],
        ("http", h) if h.ends_with(":80") => &h[..h.len() - 3],
        (_, h) => h,
    };
    if normalized.is_empty() || normalized.starts_with(':') {
        return None;
    }
    Some(format!("{scheme_lower}://{normalized}"))
}

fn has_unsafe_path_segments(path: &str) -> bool {
    if has_control(path) || path.contains('\\') || path.contains('#') {
        return true;
    }
    let lower = path.to_ascii_lowercase();
    if lower.contains("%2f") || lower.contains("%5c") || lower.contains("%00") {
        return true;
    }
    for seg in lower.split('/') {
        let decoded = seg.replace("%2e", ".");
        if decoded == "." || decoded == ".." {
            return true;
        }
    }
    false
}

/// Same-origin URL authorization and Kerchunk target resolution policy.
#[derive(Debug, Clone)]
pub struct VirtualUrlPolicy {
    source_url: String,
    origin: String,
    endpoints: EndpointPolicy,
}

impl VirtualUrlPolicy {
    /// Construct a policy anchored to the user-supplied source URL.
    pub fn from_source_url(source_url: impl Into<String>) -> Result<Self, FormatError> {
        let source_url = source_url.into();
        if source_url.len() > MAX_TARGET_URI_BYTES {
            return Err(FormatError::Zarr("source URL exceeds limit"));
        }
        let origin = parse_http_origin(&source_url)
            .ok_or(FormatError::Zarr("virtual source requires an HTTP(S) URL"))?;
        let path_part = source_url.split(['?', '#']).next().unwrap_or(&source_url);
        let after_scheme = path_part.split_once("://").map_or("", |(_, r)| r);
        if let Some((_, rel_path)) = after_scheme.split_once('/')
            && has_unsafe_path_segments(rel_path)
        {
            return Err(FormatError::Zarr("unsafe path in virtual source URL"));
        }
        // Explicitly allow the source's own origin (and nothing else). Local targets remain denied.
        let endpoints = EndpointPolicy::allow_prefixes([origin.as_str()])
            .map_err(|_| FormatError::Zarr("invalid virtual source origin"))?;
        Ok(Self {
            source_url,
            origin,
            endpoints,
        })
    }

    pub fn source_url(&self) -> &str {
        &self.source_url
    }

    pub fn origin(&self) -> &str {
        &self.origin
    }

    pub fn endpoint_policy(&self) -> EndpointPolicy {
        self.endpoints.clone()
    }

    /// Authorize an absolute external target URI against the source origin and resolver policy.
    pub fn authorize_external_uri(&self, uri: &str) -> Result<String, FormatError> {
        if uri.is_empty()
            || uri.len() > MAX_TARGET_URI_BYTES
            || has_control(uri)
            || uri.contains('\\')
            || uri.contains('#')
        {
            return Err(FormatError::Zarr("disallowed external virtual target"));
        }
        let target_origin = parse_http_origin(uri)
            .ok_or(FormatError::Zarr("disallowed external virtual target"))?;
        if target_origin != self.origin {
            return Err(FormatError::Zarr("external virtual target origin mismatch"));
        }
        let path_part = uri.split('?').next().unwrap_or(uri);
        let after_scheme = path_part.split_once("://").map_or("", |(_, r)| r);
        if let Some((_, rel_path)) = after_scheme.split_once('/')
            && has_unsafe_path_segments(rel_path)
        {
            return Err(FormatError::Zarr("unsafe path in external virtual target"));
        }
        // Also enforce zarr-virtual's EndpointPolicy (Origin::Remote, LocalTargets::Deny).
        self.endpoints
            .authorize(Origin::Remote, uri)
            .map_err(|_| FormatError::Zarr("external virtual target rejected by policy"))?;
        Ok(uri.to_owned())
    }

    /// Validate a store-relative key (e.g. Icechunk `repo`, `snapshots/<id>`, `chunks/<id>`).
    pub fn validate_store_key(&self, key: &str) -> Result<(), FormatError> {
        if key.is_empty()
            || key.len() > MAX_TARGET_URI_BYTES
            || key.starts_with('/')
            || key.contains(':')
            || key.contains('?')
            || has_unsafe_path_segments(key)
        {
            return Err(FormatError::Zarr("invalid virtual store key"));
        }
        Ok(())
    }

    /// Kerchunk `target_resolver` hook: resolves relative references against the manifest
    /// directory while preserving signed-query inheritance, and enforces same-origin policy
    /// on absolute HTTP(S) targets while preserving their own query strings.
    pub fn resolve_kerchunk_target(
        &self,
        manifest_uri: &str,
        target: &str,
    ) -> Result<String, ZvError> {
        if target.is_empty()
            || target.len() > MAX_TARGET_URI_BYTES
            || has_control(target)
            || target.contains('\\')
            || target.contains('#')
            || target.starts_with("//")
            || target.starts_with('/')
        {
            return Err(ZvError::new(
                ZvErrorKind::Forbidden,
                "disallowed Kerchunk target URI",
            ));
        }
        // Detect explicit scheme (before any `/` or `?`).
        let before_delim = target.split(['/', '?']).next().unwrap_or(target);
        if before_delim.contains(':') {
            return self.authorize_external_uri(target).map_err(|_| {
                ZvError::new(
                    ZvErrorKind::Forbidden,
                    "disallowed external Kerchunk target",
                )
            });
        }
        // Relative reference: validate path portion before `?`.
        let (rel_path, rel_query) = match target.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (target, None),
        };
        if rel_path.is_empty() || has_unsafe_path_segments(rel_path) {
            return Err(ZvError::new(
                ZvErrorKind::Forbidden,
                "unsafe relative Kerchunk target",
            ));
        }
        // Resolve against manifest directory, inheriting manifest query only when target has none.
        let (base_no_frag, _) = manifest_uri.split_once('#').unwrap_or((manifest_uri, ""));
        let (base_path, base_query) = match base_no_frag.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (base_no_frag, None),
        };
        let (dir, _) = base_path.rsplit_once('/').ok_or_else(|| {
            ZvError::new(
                ZvErrorKind::InvalidInput,
                "manifest URI has no parent directory",
            )
        })?;
        let resolved = match (rel_query, base_query) {
            (Some(q), _) => format!("{dir}/{rel_path}?{q}"),
            (None, Some(q)) => format!("{dir}/{rel_path}?{q}"),
            (None, None) => format!("{dir}/{rel_path}"),
        };
        self.authorize_external_uri(&resolved).map_err(|_| {
            ZvError::new(
                ZvErrorKind::Forbidden,
                "resolved Kerchunk target rejected by policy",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kerchunk_target_resolver_preserves_signed_queries_and_blocks_ssrf() {
        let policy =
            VirtualUrlPolicy::from_source_url("https://data.example.com/v1/manifest.json?sig=abc")
                .unwrap();
        // Relative without query inherits manifest query.
        assert_eq!(
            policy
                .resolve_kerchunk_target(policy.source_url(), "chunks/a.bin")
                .unwrap(),
            "https://data.example.com/v1/chunks/a.bin?sig=abc"
        );
        // Relative with own query keeps its own query.
        assert_eq!(
            policy
                .resolve_kerchunk_target(policy.source_url(), "chunks/a.bin?tok=own")
                .unwrap(),
            "https://data.example.com/v1/chunks/a.bin?tok=own"
        );
        // Same-origin absolute keeps its own query.
        assert_eq!(
            policy
                .resolve_kerchunk_target(
                    policy.source_url(),
                    "https://data.example.com/other/b.nc?k=1"
                )
                .unwrap(),
            "https://data.example.com/other/b.nc?k=1"
        );
        // Reject traversal, cross-origin, credentials, schemes, protocol-relative, encoded separators.
        for bad in [
            "../secret.bin",
            "%2e%2e/secret.bin",
            "a/%2f/b",
            "//evil.example.com/x",
            "/etc/passwd",
            "file:///etc/passwd",
            "s3://bucket/key",
            "https://evil.example.com/x.bin",
            "https://user:pass@data.example.com/x.bin",
            "https://data.example.com/x.bin#frag",
            "https://data.example.com/a\\b",
            "https://data.example.com/a\nb",
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1/x.bin",
        ] {
            assert!(
                policy
                    .resolve_kerchunk_target(policy.source_url(), bad)
                    .is_err(),
                "expected rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn redact_url_strips_query_and_fragment() {
        assert_eq!(
            redact_url("https://data.example.com/a.bin?sig=secret#x"),
            "https://data.example.com/a.bin"
        );
    }
}
