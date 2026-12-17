//! Source and origin registry: stable `SourceId` / origin ids for host URLs.
//!
//! A source is keyed by `(url, revision)`: a new revision of the same URL is a new source
//! (so cached blocks are never mixed across revisions). Ids start at 1 and are never reused.

use std::collections::BTreeMap;

use rg_core::SourceId;

#[cfg(feature = "format-virtual-zarr")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VirtualSourceKind {
    Kerchunk,
    Icechunk,
}

#[cfg(feature = "format-virtual-zarr")]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct VirtualSourceKey {
    pub url: String,
    pub kind: VirtualSourceKind,
    pub selection: String,
    pub ref_kind: u8,
    pub ref_value: String,
    pub revision: String,
}

#[cfg(feature = "format-virtual-zarr")]
fn canonicalize_virtual_url(url: &str) -> String {
    let Some(origin) = rg_format::zarr::virtual_policy::parse_http_origin(url) else {
        return url.to_owned();
    };
    let Some((_, rest)) = url.split_once("://") else {
        return url.to_owned();
    };
    let tail_idx = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    format!("{origin}{}", &rest[tail_idx..])
}

#[cfg(feature = "format-virtual-zarr")]
impl VirtualSourceKey {
    pub fn kerchunk(url: String, selection: String, revision: String) -> Self {
        Self {
            url: canonicalize_virtual_url(&url),
            kind: VirtualSourceKind::Kerchunk,
            selection,
            ref_kind: 0,
            ref_value: String::new(),
            revision,
        }
    }

    pub fn icechunk(
        url: String,
        selection: String,
        selector: &rg_format::zarr::icechunk::IcechunkSelector,
        revision: String,
    ) -> Self {
        Self {
            url: canonicalize_virtual_url(&url),
            kind: VirtualSourceKind::Icechunk,
            selection,
            ref_kind: selector.kind_code() as u8,
            ref_value: selector.value().to_owned(),
            revision,
        }
    }
}

#[derive(Debug, Default)]
pub struct Registry {
    sources: BTreeMap<(String, String), SourceId>,
    #[cfg(feature = "format-virtual-zarr")]
    virtual_sources: BTreeMap<VirtualSourceKey, SourceId>,
    urls: BTreeMap<u32, String>,
    /// IDs reserved by spatial pages, claimed by the first matching signed href.
    packed: BTreeMap<String, SourceId>,
    latest: BTreeMap<String, SourceId>,
    /// Interned child objects (e.g. Zarr chunks/metadata), keyed independently of public revisions.
    objects: BTreeMap<(SourceId, String), SourceId>,
    /// Parent source for interned child objects (e.g. Zarr chunks/metadata).
    parents: BTreeMap<u32, SourceId>,
    origins: BTreeMap<String, u32>,
}

impl Registry {
    /// The id for `(url, revision)`, assigning the next free one on first sight.
    pub fn source(&mut self, url: &str, revision: &str) -> SourceId {
        if let Some(&id) = self.sources.get(&(url.to_owned(), revision.to_owned())) {
            return id;
        }
        let key = identity_key(url);
        let id = self
            .packed
            .remove(&key)
            .unwrap_or_else(|| SourceId(self.urls.len() as u32 + 1));
        self.latest.insert(key, id);
        self.sources
            .insert((url.to_owned(), revision.to_owned()), id);
        self.urls.insert(id.0, url.to_owned());
        id
    }

    /// Typed identity for a virtual Zarr source (Kerchunk or Icechunk), kept completely
    /// separate from ordinary `(url, revision)` and packed COG identities.
    #[cfg(feature = "format-virtual-zarr")]
    pub fn virtual_source(&mut self, key: VirtualSourceKey) -> SourceId {
        if let Some(&id) = self.virtual_sources.get(&key) {
            return id;
        }
        let id = SourceId(self.urls.len() as u32 + 1);
        let url = key.url.clone();
        self.virtual_sources.insert(key, id);
        self.urls.insert(id.0, url);
        id
    }

    pub(crate) fn pack_source(&mut self, url: &str) -> SourceId {
        let key = identity_key(url);
        if let Some(id) = self.latest.get(&key).or_else(|| self.packed.get(&key)) {
            return *id;
        }
        let id = SourceId(self.urls.len() as u32 + 1);
        self.packed.insert(key.clone(), id);
        self.urls.insert(id.0, key);
        id
    }

    /// Intern a transport URL independently of the parent source's block identity
    /// and public `(url, revision)` registrations.
    #[cfg(test)]
    pub(crate) fn object(&mut self, source: SourceId, key: &str) -> Option<SourceId> {
        self.resolve_object(source, rg_core::ObjectUri::Store(key.to_owned()))
    }
    pub(crate) fn resolve_object(
        &mut self,
        source: SourceId,
        target: rg_core::ObjectUri,
    ) -> Option<SourceId> {
        use rg_core::ObjectUri;
        let base = self.url(source)?;
        let (path, suffix) = base.split_at(base.find(['?', '#']).unwrap_or(base.len()));
        let url = match target {
            ObjectUri::Absolute(url) => {
                // Pool only exact same-origin targets. Absolute references own their query.
                let origin = |s: &str| {
                    let (scheme, rest) = s.split_once("://")?;
                    let host = rest.split(['/', '?', '#']).next()?;
                    (matches!(scheme, "https" | "http") && !host.is_empty() && !host.contains('@'))
                        .then(|| format!("{scheme}://{host}"))
                };
                if origin(&url)? != origin(path)?
                    || url.contains('\\')
                    || url.chars().any(char::is_control)
                {
                    return None;
                }
                url
            }
            relative => {
                let (dir, key) = match relative {
                    ObjectUri::Store(k) => (path.trim_end_matches('/'), k),
                    ObjectUri::FileRelative(k) => (path.rsplit_once('/')?.0, k),
                    _ => unreachable!(),
                };
                if key.starts_with('/')
                    || key.contains(['\\', ':', '#'])
                    || key.chars().any(char::is_control)
                    || key.split('/').any(|p| {
                        matches!(
                            p.to_ascii_lowercase().replace("%2e", ".").as_str(),
                            "." | ".."
                        )
                    })
                {
                    return None;
                }
                let suffix = if key.contains('?') { "" } else { suffix };
                format!("{dir}/{key}{suffix}")
            }
        };
        if let Some(&id) = self.objects.get(&(source, url.clone())) {
            return Some(id);
        }
        let id = SourceId(self.urls.len() as u32 + 1);
        self.objects.insert((source, url.clone()), id);
        self.urls.insert(id.0, url);
        self.parents.insert(id.0, source);
        Some(id)
    }

    /// Parent source for an interned child object, if any.
    pub fn parent(&self, source: SourceId) -> Option<SourceId> {
        self.parents.get(&source.0).copied()
    }

    pub fn url(&self, source: SourceId) -> Option<&str> {
        self.urls.get(&source.0).map(String::as_str)
    }

    /// The id for `origin` (for example `https://host:443`), assigning the next free one
    /// (starting at 1) on first sight.
    pub fn origin(&mut self, origin: &str) -> u32 {
        let next = self.origins.len() as u32 + 1;
        *self.origins.entry(origin.to_owned()).or_insert(next)
    }
}

/// Query parameters that name a distinct object version: S3 `versionId`, Azure
/// `versionid`/`snapshot` and GCS `generation` (matched case-insensitively).
const VERSION_PARAMS: [&str; 3] = ["versionid", "generation", "snapshot"];

/// Logical identity of a packed or claimed object: the path plus its sorted version
/// selectors. Signatures and every other query parameter stay out of the key, so a
/// rotated signature keeps its claim while two versions of one path can never claim
/// each other's packed metadata. Mirrors `urlKey` in `js/stac/header-pack.js`.
pub(crate) fn identity_key(url: &str) -> String {
    let url = &url[..url.find('#').unwrap_or(url.len())];
    let (path, query) = url.split_once('?').unwrap_or((url, ""));
    let mut kept: Vec<&str> = query
        .split('&')
        .filter(|pair| {
            let name = pair.split('=').next().unwrap_or("");
            VERSION_PARAMS.iter().any(|v| name.eq_ignore_ascii_case(v))
        })
        .collect();
    if kept.is_empty() {
        return path.to_owned();
    }
    kept.sort_unstable();
    format!("{path}?{}", kept.join("&"))
}

pub(crate) fn zarr_base(url: &str) -> String {
    let (path, suffix) = url.split_at(url.find(['?', '#']).unwrap_or(url.len()));
    let path = path.trim_end_matches('/');
    format!(
        "{}{suffix}",
        path.strip_suffix("/zarr.json").unwrap_or(path)
    )
}

#[test]
fn packed_claims_keep_version_selectors_and_drop_signatures() {
    assert_eq!(
        identity_key("https://b/k.tif?X-Amz-Signature=s&versionId=2#f"),
        "https://b/k.tif?versionId=2"
    );
    assert_eq!(
        identity_key("https://b/k.tif?sig=a&snapshot=t&generation=7"),
        "https://b/k.tif?generation=7&snapshot=t"
    );
    assert_eq!(identity_key("https://b/k.tif?sig=a"), "https://b/k.tif");

    let mut r = Registry::default();
    let packed_v1 = r.pack_source("https://b/k.tif?versionId=1");
    let packed_plain = r.pack_source("https://b/k.tif");
    assert_ne!(packed_v1, packed_plain);
    // A rotated signature claims the same packed identity.
    let signed = r.source("https://b/k.tif?versionId=1&sig=one", "null");
    assert_eq!(signed, packed_v1);
    assert_eq!(r.pack_source("https://b/k.tif?versionId=1"), packed_v1);
    // Another version of the same path never claims version 1's pack.
    let v2 = r.source("https://b/k.tif?versionId=2&sig=two", "null");
    assert_ne!(v2, packed_v1);
    assert_ne!(v2, packed_plain);
    assert_ne!(r.pack_source("https://b/k.tif?versionId=2"), packed_v1);
    let plain = r.source("https://b/k.tif?sig=three", "null");
    assert_eq!(plain, packed_plain);
}

#[test]
fn file_relative_and_absolute_references_respect_owner_and_origin() {
    use rg_core::ObjectUri::*;
    let mut r = Registry::default();
    let source = r.source("https://test/data/a.json?sig=parent", "v1");
    let child = r
        .resolve_object(source, FileRelative("b.bin".into()))
        .unwrap();
    assert_eq!(r.url(child), Some("https://test/data/b.bin?sig=parent"));
    assert_eq!(r.parent(child), Some(source));
    let own = r
        .resolve_object(source, Absolute("https://test/b?sig=own".into()))
        .unwrap();
    assert_eq!(r.url(own), Some("https://test/b?sig=own"));
    for bad in [
        Absolute("https://other/b".into()),
        FileRelative("../b".into()),
        FileRelative("//other".into()),
    ] {
        assert!(r.resolve_object(source, bad).is_none());
    }
}

#[cfg(all(test, feature = "format-virtual-zarr"))]
#[test]
fn virtual_source_identities_are_typed_and_isolated() {
    use rg_format::zarr::icechunk::IcechunkSelector;
    let mut r = Registry::default();
    let plain = r.source("https://data.test/repo/", "null");
    let kc_a = r.virtual_source(VirtualSourceKey::kerchunk(
        "https://data.test/repo/".into(),
        "a".into(),
        "null".into(),
    ));
    let kc_b = r.virtual_source(VirtualSourceKey::kerchunk(
        "https://data.test/repo/".into(),
        "b".into(),
        "null".into(),
    ));
    let ic_main = r.virtual_source(VirtualSourceKey::icechunk(
        "https://data.test/repo/".into(),
        "a".into(),
        &IcechunkSelector::Branch("main".into()),
        "null".into(),
    ));
    let ic_main_again = r.virtual_source(VirtualSourceKey::icechunk(
        "https://data.test/repo/".into(),
        "a".into(),
        &IcechunkSelector::default(),
        "null".into(),
    ));
    let ic_tag = r.virtual_source(VirtualSourceKey::icechunk(
        "https://data.test/repo/".into(),
        "a".into(),
        &IcechunkSelector::Tag("main".into()),
        "null".into(),
    ));
    assert_eq!(ic_main, ic_main_again);
    assert_ne!(plain, kc_a);
    assert_ne!(kc_a, kc_b);
    assert_ne!(kc_a, ic_main);
    assert_ne!(ic_main, ic_tag);

    // Scheme/host casing and default ports canonicalize to the same SourceId while preserving query.
    let upper = r.virtual_source(VirtualSourceKey::kerchunk(
        "HTTPS://Example.COM:443/a.json?sig=1".into(),
        "temp".into(),
        "null".into(),
    ));
    let lower = r.virtual_source(VirtualSourceKey::kerchunk(
        "https://example.com/a.json?sig=1".into(),
        "temp".into(),
        "null".into(),
    ));
    assert_eq!(upper, lower);
    assert_eq!(r.url(upper), Some("https://example.com/a.json?sig=1"));
}
