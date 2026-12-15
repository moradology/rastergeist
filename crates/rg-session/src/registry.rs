//! Source and origin registry: stable `SourceId` / origin ids for host URLs.
//!
//! A source is keyed by `(url, revision)`: a new revision of the same URL is a new source
//! (so cached blocks are never mixed across revisions). Ids start at 1 and are never reused.

use std::collections::BTreeMap;

use rg_core::SourceId;

#[derive(Debug, Default)]
pub struct Registry {
    sources: BTreeMap<(String, String), SourceId>,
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
        let key = url.split(['?', '#']).next().unwrap_or(url);
        let id = self
            .packed
            .remove(key)
            .unwrap_or_else(|| SourceId(self.urls.len() as u32 + 1));
        self.latest.insert(key.to_owned(), id);
        self.sources
            .insert((url.to_owned(), revision.to_owned()), id);
        self.urls.insert(id.0, url.to_owned());
        id
    }

    pub(crate) fn pack_source(&mut self, url: &str) -> SourceId {
        let key = url.split(['?', '#']).next().unwrap_or(url);
        if let Some(id) = self.latest.get(key).or_else(|| self.packed.get(key)) {
            return *id;
        }
        let id = SourceId(self.urls.len() as u32 + 1);
        self.packed.insert(key.to_owned(), id);
        self.urls.insert(id.0, key.to_owned());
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

pub(crate) fn zarr_base(url: &str) -> String {
    let (path, suffix) = url.split_at(url.find(['?', '#']).unwrap_or(url.len()));
    let path = path.trim_end_matches('/');
    format!(
        "{}{suffix}",
        path.strip_suffix("/zarr.json").unwrap_or(path)
    )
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
