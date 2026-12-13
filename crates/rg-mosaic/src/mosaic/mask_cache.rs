//! Final analytics masks, independent of manifest numbering and residency.
use super::*;

const LIMIT: usize = 4096;
const BUDGET: usize = (4 << 20) - LIMIT * size_of::<Box<Entry>>();

/// Session-local LRU. The host must invalidate source IDs before reusing
/// them for another revision, including secondary bindings.
pub struct MaskCache {
    entries: VecDeque<Box<Entry>>,
    bytes: usize,
    budget: usize,
    #[cfg(test)]
    pub(super) misses: usize,
}

impl Default for MaskCache {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            bytes: 0,
            budget: BUDGET,
            #[cfg(test)]
            misses: 0,
        }
    }
}

struct Entry {
    hash: u64,
    camera: Camera3857,
    ifd: u16,
    sources: Box<[(SourceId, bool)]>,
    mesh: TileMesh,
    mask: ClipMask,
    bytes: usize,
}

fn key_hash(camera: Camera3857, ifd: u16, sources: &[(SourceId, bool)], mesh: &TileMesh) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    camera.width.hash(&mut h);
    camera.height.hash(&mut h);
    for b in camera.bounds {
        b.to_bits().hash(&mut h);
    }
    ifd.hash(&mut h);
    mesh.tile.coord().hash(&mut h);
    sources.hash(&mut h);
    h.finish()
}

// A legacy fit can change with the stack or residency. Compare all geometry
// used by clipping, including the packed residuals, without relying on the
// renderer's 32-bit content hash. Only manifest numbering is stack-local.
fn same_mesh(a: &TileMesh, b: &TileMesh) -> bool {
    a.tile.coord() == b.tile.coord()
        && a.tile.valid_rect == b.tile.valid_rect
        && a.level == b.level
        && a.coverage() == b.coverage()
        && a.origin.map(f64::to_bits) == b.origin.map(f64::to_bits)
        && a.bounds.map(f32::to_bits) == b.bounds.map(f32::to_bits)
        && a.error.to_bits() == b.error.to_bits()
        && a.indices == b.indices
        && a.vertices.len() == b.vertices.len()
        && a.vertices.iter().zip(&b.vertices).all(|(a, b)| {
            a.off_hi.map(f32::to_bits) == b.off_hi.map(f32::to_bits)
                && a.off_lo.map(f32::to_bits) == b.off_lo.map(f32::to_bits)
                && a.px.map(f32::to_bits) == b.px.map(f32::to_bits)
        })
}

impl MaskCache {
    pub fn invalidate(&mut self, source: SourceId) {
        self.entries
            .retain(|e| !e.sources.iter().any(|&(id, _)| id == source));
        if self.entries.is_empty() {
            self.entries.shrink_to_fit();
        }
        self.bytes = self.entries.iter().map(|e| e.bytes).sum();
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.bytes = 0;
    }

    pub fn retained_bytes(&self) -> usize {
        self.bytes + self.entries.capacity() * size_of::<Box<Entry>>()
    }

    pub(super) fn get(
        &mut self,
        camera: Camera3857,
        ifd: u16,
        sources: &[(SourceId, bool)],
        mesh: &TileMesh,
    ) -> Option<ClipMask> {
        let hash = key_hash(camera, ifd, sources, mesh);
        let hit = self.entries.iter().position(|e| {
            e.hash == hash
                && e.ifd == ifd
                && e.sources.as_ref() == sources
                && e.camera.width == camera.width
                && e.camera.height == camera.height
                && e.camera.bounds.map(f64::to_bits) == camera.bounds.map(f64::to_bits)
                && same_mesh(&e.mesh, mesh)
        });
        #[cfg(test)]
        if hit.is_none() {
            self.misses += 1;
        }
        let entry = self.entries.remove(hit?).unwrap();
        let mask = entry.mask.clone();
        self.entries.push_back(entry);
        Some(mask)
    }

    pub(super) fn put(
        &mut self,
        camera: Camera3857,
        ifd: u16,
        sources: &[(SourceId, bool)],
        mesh: &TileMesh,
        mask: &ClipMask,
    ) {
        let mesh = mesh.clone();
        let mask = mask.clone();
        let bytes = size_of::<Entry>()
            + size_of_val(sources)
            + mesh.vertices.capacity() * size_of::<MeshVertex>()
            + mesh.indices.capacity() * size_of::<u16>()
            + mask.heap_bytes();
        if bytes > self.budget {
            return;
        }
        while self.entries.len() == LIMIT || self.bytes > self.budget - bytes {
            self.bytes -= self.entries.pop_front().unwrap().bytes;
        }
        let hash = key_hash(camera, ifd, sources, &mesh);
        self.entries.push_back(Box::new(Entry {
            hash,
            camera,
            ifd,
            sources: sources.into(),
            mesh,
            mask,
            bytes,
        }));
        self.bytes += bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rg_core::Rect;

    #[test]
    fn bounded_lru_charges_rows_and_checks_exact_geometry() {
        let mut cache = MaskCache::default();
        let camera = Camera3857 {
            bounds: [0., 0., 8., 8.],
            width: 8,
            height: 8,
        };
        let mut mesh = TileMesh::from_parts(
            NativeTileSpec {
                tile_id: 0,
                primary_ifd: 0,
                tx: 0,
                ty: 0,
                valid_rect: Rect::new(0, 0, 8, 8),
            },
            MeshLevel::Fine,
            [0.; 2],
            vec![MeshVertex {
                off_hi: [0.; 2],
                off_lo: [0.; 2],
                px: [0.; 2],
            }],
            vec![0; 3],
        );
        let mut rows = ClipRowsBuilder::new(8);
        rows.push_span(1..5);
        rows.end_row();
        let mask = rows.finish(&mesh);
        let key = |id| [(SourceId(id), true), (SourceId(9), false)];
        cache.put(camera, 0, &key(1), &mesh, &mask);
        let weight = cache.bytes;
        assert_eq!(
            weight,
            size_of::<Entry>()
                + size_of_val(&key(1))
                + size_of::<MeshVertex>()
                + 3 * size_of::<u16>()
                + 9 * size_of::<u32>()
                + size_of::<Range<u32>>()
        );
        cache.budget = 2 * weight;
        cache.put(camera, 0, &key(2), &mesh, &mask);
        mesh.tile.tile_id = 22;
        assert_eq!(cache.get(camera, 0, &key(1), &mesh), Some(mask.clone()));
        cache.put(camera, 0, &key(3), &mesh, &mask);
        assert_eq!(cache.bytes, cache.budget);
        assert!(cache.get(camera, 0, &key(2), &mesh).is_none());
        assert!(cache.get(camera, 1, &key(1), &mesh).is_none());
        // Primary vs secondary binding flag must not alias.
        assert!(cache.get(camera, 0, &[(SourceId(1), true), (SourceId(9), true)], &mesh).is_none());
        let mut moved = camera;
        moved.bounds[2] = moved.bounds[2].next_up();
        assert!(cache.get(moved, 0, &key(1), &mesh).is_none());
        mesh.vertices[0].off_lo[0] = 0f32.next_up();
        assert!(cache.get(camera, 0, &key(1), &mesh).is_none());
        cache.invalidate(SourceId(9));
        assert_eq!(cache.bytes, 0);
        cache.budget = weight - 1;
        cache.put(camera, 0, &key(3), &mesh, &mask);
        assert!(cache.entries.is_empty());
        cache.budget = BUDGET;
        for id in 0..=LIMIT {
            cache.put(camera, 0, &key(id as u32), &mesh, &mask);
        }
        assert_eq!(cache.entries.len(), LIMIT);
        assert!(cache.retained_bytes() <= 4 << 20);
    }
}
