use rg_core::PixelFormat;
use rg_expr::Program;
use rg_kernel::RgbStretch;
use rg_plan::{InputBinding, NativeTileSpec};

/// Explicit tile request. Resident keys are scoped to the caller's expression and sources.
#[derive(Clone, Debug)]
pub struct NativeQuerySpec {
    pub tiles: Vec<NativeTileSpec>,
    pub inputs: Vec<InputBinding>,
    pub program: Program,
    pub output_format: PixelFormat,
    pub have: Vec<(u16, u32, u32)>,
    pub band_rows: u32,
}

/// Explicit 3-channel True-Color RGB native tile request (`PixelFormat::Rgba8`).
#[derive(Clone, Debug)]
pub struct NativeRgbQuerySpec {
    pub tiles: Vec<NativeTileSpec>,
    pub inputs: Vec<InputBinding>,
    pub programs: [Program; 3],
    pub stretch: RgbStretch,
    pub have: Vec<(u16, u32, u32)>,
    pub band_rows: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NativeStats {
    /// Adaptive coordinate grids actually evaluated during raster execution (one per input patch).
    pub warp_calls: u64,
    /// Destination pixels in those grids, summed across input bindings.
    pub warp_px: u64,
    pub proj_points: u64,
    pub tiles_visible: u64,
    pub tiles_scheduled: u64,
    pub strips: u64,
    pub rows: u64,
    pub mesh_verts: u64,
    pub mesh_tris: u64,
    pub max_err_micro_px: u64,
    /// At the first strip, bytes received for its most recently fed physical dependency.
    pub first_strip_bytes_seen: u64,
    pub first_strip_block_len: u64,
}

/// Owns four-byte-aligned strip bytes. WASM exposes R32UI strips directly as Uint32Array.
#[derive(Debug)]
pub struct StripData(Box<[u32]>);

impl StripData {
    pub(crate) fn new(byte_len: usize) -> Self {
        debug_assert_eq!(byte_len % 4, 0);
        Self(vec![0; byte_len / 4].into_boxed_slice())
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        // u32 permits every bit pattern. The mutable byte view has exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * 4) }
    }
}

impl std::ops::Deref for StripData {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // All words are initialized and the slice borrows the backing allocation.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 4) }
    }
}
