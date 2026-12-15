use super::ZarrIndex;
use crate::FormatError;
use rg_core::ObjectId;
use std::collections::BTreeMap;

#[derive(Default)]
pub struct ZarrProbe {
    ready: Option<Box<crate::SourceIndex>>,
    group: Vec<u8>,
    paths: Vec<String>,
    levels: BTreeMap<String, Vec<u8>>,
}

impl ZarrProbe {
    pub fn take_ready(&mut self) -> Option<Box<crate::SourceIndex>> {
        self.ready.take()
    }
    pub fn accept(&mut self, object: ObjectId, bytes: Vec<u8>) -> Result<(), FormatError> {
        self.ready = self.push(object, bytes)?.map(|i| Box::new(i.into()));
        Ok(())
    }
    pub fn poll(&mut self) -> Result<crate::probe::ProbeStep, FormatError> {
        use crate::probe::ProbeStep;
        if let Some(index) = self.ready.take() {
            return Ok(ProbeStep::Ready(index));
        }
        let mut needs = Vec::new();
        while needs.len() < 4
            && let Some(object) =
                self.next_pending(|o| needs.iter().any(|r: &rg_core::ReadRequest| r.object == o))
        {
            needs.push(rg_core::ReadRequest {
                object,
                offset: 0,
                len: 4 << 20,
                mode: rg_core::FetchMode::Range,
            });
        }
        Ok(ProbeStep::Need(needs))
    }
    fn next_pending(&self, mut is_in_flight: impl FnMut(ObjectId) -> bool) -> Option<ObjectId> {
        if self.group.is_empty() {
            return (!is_in_flight(ObjectId::ROOT)).then_some(ObjectId::ROOT);
        }
        self.paths.iter().enumerate().find_map(|(i, p)| {
            let object = ObjectId(i as u32 + 1);
            (!self.levels.contains_key(p) && !is_in_flight(object)).then_some(object)
        })
    }
    fn is_complete(&self) -> bool {
        !self.group.is_empty() && self.paths.iter().all(|p| self.levels.contains_key(p))
    }
    pub fn key(&self, object: ObjectId) -> Option<String> {
        if object == ObjectId::ROOT {
            Some("zarr.json".into())
        } else {
            Some(format!(
                "{}/zarr.json",
                self.paths.get(object.0 as usize - 1)?
            ))
        }
    }
}

impl ZarrProbe {
    pub fn retained_meta_bytes(&self) -> usize {
        self.group.capacity()
            + self.paths.iter().map(String::capacity).sum::<usize>()
            + self
                .levels
                .iter()
                .map(|(k, v)| k.capacity() + v.capacity())
                .sum::<usize>()
    }
    fn push(&mut self, object: ObjectId, buf: Vec<u8>) -> Result<Option<ZarrIndex>, FormatError> {
        if object == ObjectId::ROOT {
            match ZarrIndex::parse(&buf) {
                Ok(index) => return Ok(Some(index)),
                Err(e) => {
                    let paths = ZarrIndex::dataset_paths(&buf)
                        .ok()
                        .filter(|p| !p.is_empty())
                        .ok_or(e)?;
                    self.group = buf;
                    self.paths = paths;
                }
            }
        } else {
            let key = self
                .paths
                .get(object.0 as usize - 1)
                .ok_or(FormatError::FailedBlock)?
                .clone();
            self.levels.insert(key, buf);
            if self.is_complete() {
                return ZarrIndex::multiscale(&self.group, &self.levels).map(Some);
            }
        }
        Ok(None)
    }
}
