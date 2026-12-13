//! Optional warm readout of finalized ring-backed bands. Source rows have
//! already been acknowledged. These entries are always evictable and never
//! participate in plan feasibility.
use super::*;

struct Band {
    level: Option<u16>,
    rect: Rect,
    words: Vec<u8>,
    counts: Vec<u16>,
}

#[derive(Default)]
pub(crate) struct ReadoutCache {
    bands: VecDeque<Band>,
    pub(crate) bytes: usize,
    pub(crate) enabled: bool,
}

impl ReadoutCache {
    pub(crate) fn trim(&mut self, arena: &mut Arena, limit: usize) {
        while self.bytes > limit {
            let band = self.bands.pop_front().unwrap();
            let bytes = band.words.len() + band.counts.len() * 2;
            self.bytes -= bytes;
            arena.release(bytes);
        }
    }

    pub(super) fn insert(
        &mut self,
        arena: &mut Arena,
        tile: Option<NativeTileSpec>,
        rect: Rect,
        words: &[u8],
        counts: &[u16],
    ) {
        let bytes = words.len() + size_of_val(counts);
        let limit = (arena.budget() / 4).min(6 << 20);
        if bytes > limit {
            return;
        }
        self.trim(arena, limit - bytes);
        if bytes > arena.free() {
            return;
        }
        let rect = if let Some(t) = tile {
            let (x, y) = (t.valid_rect.x0, t.valid_rect.y0);
            Rect::new(x + rect.x0, y + rect.y0, x + rect.x1, y + rect.y1)
        } else {
            rect
        };
        arena.charge(bytes);
        self.bytes += bytes;
        self.bands.push_back(Band {
            rect,
            level: tile.map(|t| t.primary_ifd),
            words: words.to_vec(),
            counts: counts.to_vec(),
        });
    }

    pub(super) fn get(&self, level: Option<u16>, x: u32, y: u32) -> Option<(u32, u16)> {
        let band = self.bands.iter().rev().find(|b| {
            b.level == level
                && (b.rect.x0..b.rect.x1).contains(&x)
                && (b.rect.y0..b.rect.y1).contains(&y)
        })?;
        let index = ((y - band.rect.y0) as usize * band.rect.width() as usize)
            + (x - band.rect.x0) as usize;
        let word = u32::from_le_bytes(band.words[4 * index..][..4].try_into().unwrap());
        Some((word, band.counts[index]))
    }
}

#[cfg(test)]
impl ReadoutCache {
    pub(crate) fn seed_pixel(&mut self, arena: &mut Arena) {
        self.insert(arena, None, Rect::new(0, 0, 1, 1), &[1; 4], &[1]);
    }
}
