//! Container-agnostic GPU view manifest types shared between geo (`rg-geo`) and
//! flat pixel-space (`rg-plan::flat`) planners.

use rg_core::PixelFormat;

use crate::NativeTileSpec;

pub type Point = [f64; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u32)]
pub enum MeshLevel {
    Fine = 0,
    Underlay = 1,
}

impl MeshLevel {
    /// A data-dependent witness must belong to the same rendering stage:
    /// coarse fill never waits for fine data across scenes, and coarse data
    /// never hides a fine tile (settled frames draw no coarse tiles). Coarse
    /// tiles may witness lower coarse tiles. The host may drop a coarse tile
    /// from a manifest (texture size or GPU budget), so it reports every tile
    /// it drops before the engine can let one count as a witness
    /// (`rg_mosaic_drop_coarse_tiles`).
    pub fn may_cover(self, lower: Self) -> bool {
        self == lower
    }
}

pub const DEFAULT_GPU_BYTES: u64 = 192 << 20;
/// "2MGR" little endian: a versioned mosaic manifest.
pub const MOSAIC_MAGIC: u32 = 0x5247_4d32;
/// Mosaic manifest layout version (88-byte tile records).
pub const MOSAIC_VERSION: u32 = 3;

/// Three consecutive vec2 attributes in the native little-endian vertex stream.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshVertex {
    /// Offset in view-space coordinates relative to the tile origin.
    pub off_hi: [f32; 2],
    /// Residual after rounding the offset to its high word.
    pub off_lo: [f32; 2],
    /// Tile-local source pixel-edge coordinates.
    pub px: [f32; 2],
}

impl MeshVertex {
    pub fn offset(self) -> [f64; 2] {
        std::array::from_fn(|i| f64::from(self.off_hi[i]) + f64::from(self.off_lo[i]))
    }
}

/// Geometry for one physical tile at the selected subdivision level.
pub struct TileMesh {
    pub tile: NativeTileSpec,
    pub level: MeshLevel,
    /// Shared grid dimension, or a high-bit content key for explicitly indexed geometry.
    pub cells: u32,
    /// View-space tile origin, retained in f64 when the mesh is packed.
    pub origin: Point,
    /// Outward-rounded `[left, bottom, right, top]` offsets from the origin.
    pub bounds: [f32; 4],
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u16>,
    /// Maximum sampled error in framebuffer pixels, including capped perimeter edges.
    pub error: f64,
    /// Error used for subdivision selection. Excludes perimeter edges whose
    /// optional refinement stopped at its depth or u16 vertex limit.
    #[doc(hidden)]
    pub refinement_error: f64,
    #[doc(hidden)]
    pub covers_tile: bool,
    /// Gutter owner band per texture axis: a fragment may read a gutter texel
    /// only while its owning texel lies within this many texels of that
    /// gutter's edge. Zero leaves the axis uncapped. Mosaic manifests carry
    /// it to the scalar sampler, and the overlap DAG certifies only these bands.
    pub gutter_band: [u16; 2],
}

impl TileMesh {
    /// Explicit geometry for tests and tools outside the planner. `bounds` are
    /// recomputed from the vertex offsets.
    #[doc(hidden)]
    pub fn from_parts(
        tile: NativeTileSpec,
        level: MeshLevel,
        origin: Point,
        vertices: Vec<MeshVertex>,
        indices: Vec<u16>,
    ) -> Self {
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for v in &vertices {
            for (axis, hi) in v.off_hi.into_iter().enumerate() {
                let d = v.offset()[axis];
                bounds[axis] =
                    bounds[axis].min(if f64::from(hi) > d { hi.next_down() } else { hi });
                bounds[axis + 2] =
                    bounds[axis + 2].max(if f64::from(hi) < d { hi.next_up() } else { hi });
            }
        }
        Self {
            tile,
            level,
            cells: 1,
            origin,
            bounds,
            vertices,
            indices,
            error: 0.,
            refinement_error: 0.,
            covers_tile: true,
            gutter_band: [0; 2],
        }
    }

    /// The f64 view-space position the df64 vertex shader reconstructs.
    pub fn position(&self, v: MeshVertex) -> [f64; 2] {
        let [dx, dy] = v.offset();
        [self.origin[0] + dx, self.origin[1] + dy]
    }

    #[doc(hidden)]
    pub fn geometry_key(&self) -> u32 {
        // FNV-1a over the wire representation. The high bit reserves 8/16/32 for grids.
        let mut hash = 0x811c9dc5u32;
        for byte in self
            .origin
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .chain((self.vertices.len() as u32).to_le_bytes())
            .chain(
                self.vertices
                    .iter()
                    .flat_map(|v| v.off_hi.into_iter().chain(v.off_lo).chain(v.px))
                    .flat_map(|v| v.to_le_bytes()),
            )
            .chain(self.indices.iter().flat_map(|i| i.to_le_bytes()))
        {
            hash = (hash ^ u32::from(byte)).wrapping_mul(0x01000193);
        }
        hash | 0x8000_0000
    }

    // Conservative for regular grids whose index buffer is shared in WebGL.
    pub fn gpu_bytes(&self) -> u64 {
        let r = self.tile.valid_rect;
        (u64::from(r.width()) + 2)
            * (u64::from(r.height()) + 2)
            * PixelFormat::R32ui.bytes_per_pixel() as u64
            + (self.vertices.len() * size_of::<MeshVertex>()) as u64
            + self.indices.len() as u64 * 2
    }
}

pub struct NativeView {
    pub tiles: Vec<TileMesh>,
    pub mesh_cells: u32,
    pub max_err_micro_px: u32,
    pub row_streaming: bool,
    pub resolved_ifd: u16,
    pub proj_points: u64,
}

impl NativeView {
    /// Little endian. Six u32 header words (last = total vertex count), 80-byte
    /// records, 24-byte vertices (offset hi.xy, offset lo.xy, pixel.xy) and
    /// tile-local u16 indices. Record offsets count vertices and indices
    /// respectively. Bounds are relative to the f64 tile origin.
    pub fn pack(&self) -> Vec<u8> {
        self.pack_records(None)
    }

    /// Mosaic v3 prepends a magic and version to the header above and appends
    /// a painter scene index and the gutter owner band (`x | y << 16`) to each
    /// tile record (88 bytes). The level word has the same meaning in both formats.
    pub fn pack_scenes(&self, scenes: &[usize]) -> Vec<u8> {
        assert_eq!(scenes.len(), self.tiles.len());
        self.pack_records(Some(scenes))
    }

    fn pack_records(&self, scenes: Option<&[usize]>) -> Vec<u8> {
        let mut out = vec![];
        if scenes.is_some() {
            out.extend(MOSAIC_MAGIC.to_le_bytes());
            out.extend(MOSAIC_VERSION.to_le_bytes());
        }
        let mut vert_start = 0;
        let mut idx_start = 0;
        for v in [
            self.tiles.len() as u32,
            self.mesh_cells,
            self.max_err_micro_px,
            self.row_streaming as u32,
            u32::from(self.resolved_ifd),
            self.tiles.iter().map(|m| m.vertices.len() as u32).sum(),
        ] {
            out.extend(v.to_le_bytes());
        }
        for (i, m) in self.tiles.iter().enumerate() {
            let t = m.tile;
            for v in [
                t.tile_id,
                u32::from(t.primary_ifd),
                t.tx,
                t.ty,
                t.valid_rect.width(),
                t.valid_rect.height(),
            ] {
                out.extend(v.to_le_bytes());
            }
            for v in m.origin {
                out.extend(v.to_le_bytes());
            }
            for v in [
                vert_start,
                m.vertices.len() as u32,
                idx_start,
                m.indices.len() as u32,
            ] {
                out.extend(v.to_le_bytes());
            }
            for v in m.bounds {
                out.extend(v.to_le_bytes());
            }
            out.extend((m.level as u32).to_le_bytes());
            out.extend(m.cells.to_le_bytes());
            if let Some(ids) = scenes {
                out.extend((ids[i] as u32).to_le_bytes());
                let [bx, by] = m.gutter_band.map(u32::from);
                out.extend((bx | by << 16).to_le_bytes());
            }
            vert_start += m.vertices.len() as u32;
            idx_start += m.indices.len() as u32;
        }
        for m in &self.tiles {
            for v in &m.vertices {
                for word in v.off_hi.into_iter().chain(v.off_lo).chain(v.px) {
                    out.extend(word.to_le_bytes());
                }
            }
        }
        for m in &self.tiles {
            for v in &m.indices {
                out.extend(v.to_le_bytes());
            }
        }
        out
    }
}
