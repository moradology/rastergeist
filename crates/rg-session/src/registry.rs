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
    origins: BTreeMap<String, u32>,
}

impl Registry {
    /// The id for `(url, revision)`, assigning the next free one on first sight.
    pub fn source(&mut self, url: &str, revision: &str) -> SourceId {
        if let Some(&id) = self.sources.get(&(url.to_owned(), revision.to_owned())) {
            return id;
        }
        let id = SourceId(self.urls.len() as u32 + 1);
        self.sources
            .insert((url.to_owned(), revision.to_owned()), id);
        self.urls.insert(id.0, url.to_owned());
        id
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
