//! Affine `PixelGrid2D` scene builder, level selection, and analytic clip masks.
//!
//! Operates directly in canonical source pixel-edge coordinates `[0, width) × [0, height)`
//! (Y-down) and converts once to the renderer's Y-up frame (`y_display = -v_source`).
//! Performs zero CRS transforms, zero adaptive subdivisions, and emits 1 world copy
//! with 1 tile-aligned quad (4 vertices, 6 indices).

use crate::mesh::{GeometryKey, MeshVertex, TileMesh};
use crate::scene::{SceneLevel, SceneMesh};
use crate::{ClipMask, ClipRowsBuilder, DEFAULT_GPU_BYTES, MeshLevel, NativeView};
use rg_core::{PixelFormat, Rect, SourceId};
use rg_format::{LevelIndex, SourceIndex};
use rg_georef::{
    InputBinding, NativeLevel, NativeTileSpec, PixelCamera, PlanError, Point, pixel_decimation,
    rescale_pixel, resolve_pixel_grid,
};
use std::collections::BTreeMap;

/// Per-tile geometry overhead in GPU bytes (4 vertices × 24 B + 6 indices × 2 B).
const QUAD_GEOM_BYTES: u64 = (4 * size_of::<MeshVertex>() + 6 * size_of::<u16>()) as u64;

#[inline]
fn split_hi_lo(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

/// Build an axis-aligned Y-up quad (4 vertices, 6 CCW indices) for `rect` at level `level_dims`
/// mapped into base reference coordinates `base_dims`.
///
/// Vertex `px` holds `q` in `[0, rect.width()] × [0, rect.height()]`.
fn build_affine_quad(
    rect: Rect,
    level_dims: [u32; 2],
    base_dims: [u32; 2],
) -> (Point, Vec<MeshVertex>, Vec<u16>) {
    let bx0 = rescale_pixel(f64::from(rect.x0), level_dims[0], base_dims[0]);
    let bx1 = rescale_pixel(f64::from(rect.x1), level_dims[0], base_dims[0]);
    let by0 = rescale_pixel(f64::from(rect.y0), level_dims[1], base_dims[1]);
    let by1 = rescale_pixel(f64::from(rect.y1), level_dims[1], base_dims[1]);

    // Convert Y-down source coordinates to the renderer's Y-up frame:
    // display_x = bx, display_y = -by.
    let origin = [bx0, -by1];
    let w_d = bx1 - bx0;
    let h_d = by1 - by0;
    let (wx_hi, wx_lo) = split_hi_lo(w_d);
    let (hy_hi, hy_lo) = split_hi_lo(h_d);
    let rw = rect.width() as f32;
    let rh = rect.height() as f32;

    // 0: TL (q = 0, 0), 1: TR (q = rw, 0), 2: BL (q = 0, rh), 3: BR (q = rw, rh)
    let vertices = vec![
        MeshVertex {
            off_hi: [0.0, hy_hi],
            off_lo: [0.0, hy_lo],
            px: [0.0, 0.0],
        },
        MeshVertex {
            off_hi: [wx_hi, hy_hi],
            off_lo: [wx_lo, hy_lo],
            px: [rw, 0.0],
        },
        MeshVertex {
            off_hi: [0.0, 0.0],
            off_lo: [0.0, 0.0],
            px: [0.0, rh],
        },
        MeshVertex {
            off_hi: [wx_hi, 0.0],
            off_lo: [wx_lo, 0.0],
            px: [rw, rh],
        },
    ];
    // Two CCW triangles in Y-up: (TL, BL, TR) and (TR, BL, BR).
    let indices = vec![0, 2, 1, 1, 2, 3];
    (origin, vertices, indices)
}

/// Exact affine `SceneLevel` mapping reference-level `q` (anchored at `rect`) into `level_ifd`.
fn pixel_scene_level(
    cog: &SourceIndex,
    ref_dims: [u32; 2],
    level_ifd: u16,
    rect: Rect,
) -> Option<SceneLevel> {
    let meta = cog.level(level_ifd)?;
    if meta.width == 0 || meta.height == 0 || rect.is_empty() {
        return None;
    }
    let at = [
        rescale_pixel(f64::from(rect.x0), ref_dims[0], meta.width),
        rescale_pixel(f64::from(rect.y0), ref_dims[1], meta.height),
    ];
    let dx = rescale_pixel(f64::from(rect.x1), ref_dims[0], meta.width);
    let dy = rescale_pixel(f64::from(rect.y1), ref_dims[1], meta.height);
    let scale = [
        (dx - at[0]) / f64::from(rect.width()),
        (dy - at[1]) / f64::from(rect.height()),
    ];
    if !scale.iter().all(|s| s.is_finite() && *s > 0.0) {
        return None;
    }
    let whole = at.map(f64::floor);
    if whole.iter().any(|v| v.abs() > f64::from(i32::MAX)) {
        return None;
    }
    let phase = std::array::from_fn(|i| ((at[i] - whole[i]) as f32).min(1f32.next_down()));
    Some(SceneLevel {
        ifd: level_ifd,
        dims: [meta.width, meta.height],
        tile: [meta.tile_width, meta.tile_height],
        anchor: whole.map(|v| v as i32),
        phase,
        scale: scale.map(|s| s as f32),
        octave: (-0.5 * (scale[0] * scale[1]).log2()) as f32,
    })
}

/// Compact in-place binary heapsort (O(n log n) worst-case, zero allocations, avoids std driftsort bloat).
fn sort_compact<T>(slice: &mut [T], mut lt: impl FnMut(&T, &T) -> bool) {
    let n = slice.len();
    if n < 2 {
        return;
    }
    for phase in 0..2 {
        let count = if phase == 0 { n / 2 } else { n - 1 };
        for step in 0..count {
            let (mut root, end) = if phase == 0 {
                (n / 2 - 1 - step, n)
            } else {
                let end = n - 1 - step;
                slice.swap(0, end);
                (0, end)
            };
            loop {
                let child = 2 * root + 1;
                if child >= end {
                    break;
                }
                let mut swap = root;
                if lt(&slice[swap], &slice[child]) {
                    swap = child;
                }
                if child + 1 < end && lt(&slice[swap], &slice[child + 1]) {
                    swap = child + 1;
                }
                if swap == root {
                    break;
                }
                slice.swap(root, swap);
                root = swap;
            }
        }
    }
}

/// Resolve all compatible pixel-grid levels sorted finest-first, deduplicated by decimation.
pub fn pixel_compatible_levels(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
) -> Result<Vec<(f64, u16, NativeLevel)>, PlanError> {
    let primary_id = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cog = sources
        .get(&primary_id)
        .ok_or(PlanError::MissingSource(primary_id))?;
    let mut levels = Vec::new();
    for i in 0..cog.levels() {
        let ifd = i as u16;
        if let Ok(level) = resolve_pixel_grid(sources, inputs, ifd)
            && let Some(dec) = pixel_decimation(cog, ifd)
        {
            levels.push((dec, ifd, level));
        }
    }
    if levels.is_empty() {
        return Err(resolve_pixel_grid(sources, inputs, 0).unwrap_err());
    }
    // IFD pyramids have at most a handful of levels: 5-line inline insertion sort avoids
    // monomorphizing heapsort a second time for `(f64, u16, NativeLevel)`.
    for i in 1..levels.len() {
        let mut j = i;
        while j > 0 && levels[j].0.total_cmp(&levels[j - 1].0).is_lt() {
            levels.swap(j, j - 1);
            j -= 1;
        }
    }
    levels.dedup_by(|a, b| a.0 == b.0);
    Ok(levels)
}

/// Compute the tile-aligned visible rectangle in `meta`'s pixel coordinates for `camera`,
/// or `None` when the camera does not intersect `[0, base_dims[0]) × [0, base_dims[1])`.
fn visible_tile_rect(base_dims: [u32; 2], meta: &LevelIndex, camera: PixelCamera) -> Option<Rect> {
    let [left, top, right, bottom] = camera.bounds;
    let cl = left.clamp(0.0, f64::from(base_dims[0]));
    let cr = right.clamp(0.0, f64::from(base_dims[0]));
    let ct = top.clamp(0.0, f64::from(base_dims[1]));
    let cb = bottom.clamp(0.0, f64::from(base_dims[1]));
    if cl >= cr || ct >= cb {
        return None;
    }
    let u0 = rescale_pixel(cl, base_dims[0], meta.width);
    let u1 = rescale_pixel(cr, base_dims[0], meta.width);
    let v0 = rescale_pixel(ct, base_dims[1], meta.height);
    let v1 = rescale_pixel(cb, base_dims[1], meta.height);

    let tw = meta.tile_width.max(1);
    let th = meta.tile_height.max(1);
    let x0 = ((u0 / f64::from(tw)).floor().max(0.0) as u32)
        .saturating_mul(tw)
        .min(meta.width);
    let x1 = ((u1 / f64::from(tw)).ceil().max(0.0) as u32)
        .saturating_mul(tw)
        .min(meta.width);
    let y0 = ((v0 / f64::from(th)).floor().max(0.0) as u32)
        .saturating_mul(th)
        .min(meta.height);
    let y1 = ((v1 / f64::from(th)).ceil().max(0.0) as u32)
        .saturating_mul(th)
        .min(meta.height);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    Some(Rect::new(x0, y0, x1, y1))
}

/// Conservative GPU byte estimate for all tiles in `rect` without allocating them.
fn estimate_rect_gpu_bytes(rect: Rect, meta: &LevelIndex) -> u64 {
    let tw = meta.tile_width.max(1);
    let th = meta.tile_height.max(1);
    let nx = u64::from(rect.width().div_ceil(tw));
    let ny = u64::from(rect.height().div_ceil(th));
    let pixels = u64::from(rect.width()).saturating_mul(u64::from(rect.height()));
    pixels
        .saturating_mul(PixelFormat::R32ui.bytes_per_pixel() as u64)
        .saturating_add(nx.saturating_mul(ny).saturating_mul(QUAD_GEOM_BYTES))
}

/// Plan a `PixelGrid2D` scene using [`DEFAULT_GPU_BYTES`].
pub fn plan_pixel_scene(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    camera: PixelCamera,
    emit_tiles: bool,
) -> Result<(NativeView, Option<SceneMesh>), PlanError> {
    plan_pixel_scene_with_budget(sources, inputs, camera, DEFAULT_GPU_BYTES, emit_tiles)
}

/// Plan a `PixelGrid2D` scene with an explicit GPU byte budget.
///
/// Selects the reference level using `camera.target_scale()` (`sx.min(sy)`), downgrading
/// to coarser levels if the visible tile set would exceed `gpu_bytes` (checked analytically
/// before allocating any tile vector).
pub fn plan_pixel_scene_with_budget(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    camera: PixelCamera,
    gpu_bytes: u64,
    emit_tiles: bool,
) -> Result<(NativeView, Option<SceneMesh>), PlanError> {
    let (view, mesh, _, _) =
        plan_pixel_scene_from_rank(sources, inputs, camera, gpu_bytes, 0, emit_tiles)?;
    Ok((view, mesh))
}

/// Plan a `PixelGrid2D` scene starting no finer than `min_rank` in the sorted compatible
/// pyramid, returning `(view, mesh, chosen_rank, total_levels)` so callers can coarsen
/// further when page-window or slot limits reject the chosen level.
pub fn plan_pixel_scene_from_rank(
    sources: &BTreeMap<SourceId, SourceIndex>,
    inputs: &[InputBinding],
    camera: PixelCamera,
    gpu_bytes: u64,
    min_rank: usize,
    emit_tiles: bool,
) -> Result<(NativeView, Option<SceneMesh>, usize, usize), PlanError> {
    camera.validate()?;
    let primary_id = inputs.first().ok_or(PlanError::NoInputs)?.source;
    let cog = sources
        .get(&primary_id)
        .ok_or(PlanError::MissingSource(primary_id))?;
    let base = cog.level(0).ok_or(PlanError::InvalidIfd(primary_id, 0))?;
    let base_dims = [base.width, base.height];

    let compatible = pixel_compatible_levels(sources, inputs)?;
    let total_levels = compatible.len();
    if min_rank >= total_levels {
        return Err(PlanError::GpuBudget);
    }
    let target_scale = camera.target_scale();
    let target_idx = compatible
        .iter()
        .rposition(|l| l.0 <= target_scale)
        .unwrap_or(0)
        .max(min_rank);

    // Pick the finest level >= target_idx whose visible tile set fits in `gpu_bytes`.
    let mut chosen = None;
    for (offset, &(_, ifd, ref level)) in compatible[target_idx..].iter().enumerate() {
        let meta = cog.level(ifd).unwrap();
        let Some(rect) = visible_tile_rect(base_dims, meta, camera) else {
            return Ok((
                NativeView {
                    resolved_ifd: ifd,
                    row_streaming: level.row_streaming,
                    ..NativeView::empty()
                },
                None,
                target_idx + offset,
                total_levels,
            ));
        };
        if estimate_rect_gpu_bytes(rect, meta) <= gpu_bytes {
            chosen = Some((target_idx + offset, ifd, level.row_streaming, meta, rect));
            break;
        }
    }
    let Some((chosen_rank, ifd, row_streaming, meta, rect)) = chosen else {
        return Err(PlanError::GpuBudget);
    };

    let ref_dims = [meta.width, meta.height];
    let (origin, vertices, indices) = build_affine_quad(rect, ref_dims, base_dims);

    let mut levels = Vec::with_capacity(compatible.len());
    for &(_, l_ifd, _) in &compatible {
        if let Some(level) = pixel_scene_level(cog, ref_dims, l_ifd, rect) {
            levels.push(level);
        }
    }
    if levels.len() > 16 {
        let reference_index = levels.iter().position(|l| l.ifd == ifd).unwrap_or(0);
        let start = reference_index.saturating_sub(7).min(levels.len() - 16);
        let root = *levels.last().unwrap();
        levels = levels[start..start + 15].to_vec();
        levels.push(root);
    }
    let ref_level = levels
        .iter()
        .position(|l| l.ifd == ifd)
        .ok_or(PlanError::GeometryLimit)? as u16;
    let mut scene = SceneMesh::from_parts(origin, rect, levels, vertices, indices);
    scene.ref_level = ref_level;
    scene.key = GeometryKey::of(scene.origin, &scene.vertices, &scene.indices);

    let mut view = NativeView {
        tiles: Vec::new(),
        mesh_cells: 1,
        max_err_micro_px: 0,
        row_streaming,
        resolved_ifd: ifd,
        proj_points: 0,
    };

    if emit_tiles {
        let tw = meta.tile_width.max(1);
        let th = meta.tile_height.max(1);
        let tx0 = rect.x0 / tw;
        let tx1 = rect.x1.div_ceil(tw);
        let ty0 = rect.y0 / th;
        let ty1 = rect.y1.div_ceil(th);
        let cx = (camera.bounds[0] + camera.bounds[2]) * 0.5;
        let cy = (camera.bounds[1] + camera.bounds[3]) * 0.5;
        let [sx, sy] = camera.resolution();

        let mut tiles = Vec::with_capacity(((tx1 - tx0) * (ty1 - ty0)) as usize);
        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                let valid_rect = NativeTileSpec::physical(meta, tx, ty);
                if valid_rect.is_empty() {
                    continue;
                }
                let spec = NativeTileSpec {
                    tile_id: 0,
                    primary_ifd: ifd,
                    tx,
                    ty,
                    valid_rect,
                };
                #[cfg(target_arch = "wasm32")]
                {
                    let bx0 = rescale_pixel(f64::from(valid_rect.x0), ref_dims[0], base_dims[0]);
                    let bx1 = rescale_pixel(f64::from(valid_rect.x1), ref_dims[0], base_dims[0]);
                    let by0 = rescale_pixel(f64::from(valid_rect.y0), ref_dims[1], base_dims[1]);
                    let by1 = rescale_pixel(f64::from(valid_rect.y1), ref_dims[1], base_dims[1]);
                    let mut m = TileMesh::from_parts(
                        spec,
                        MeshLevel::Fine,
                        [bx0, -by1],
                        Vec::new(),
                        Vec::new(),
                    );
                    m.bounds = [0.0, 0.0, (bx1 - bx0) as f32, (by1 - by0) as f32];
                    tiles.push(m);
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let (t_origin, t_verts, t_indices) =
                        build_affine_quad(valid_rect, ref_dims, base_dims);
                    tiles.push(TileMesh::from_parts(
                        spec,
                        MeshLevel::Fine,
                        t_origin,
                        t_verts,
                        t_indices,
                    ));
                }
            }
        }
        sort_compact(&mut tiles, |a, b| {
            let dist2 = |m: &TileMesh| {
                let dx = (m.origin[0] + (f64::from(m.bounds[0]) + f64::from(m.bounds[2])) * 0.5 - cx) / sx;
                let dy = (-(m.origin[1] + (f64::from(m.bounds[1]) + f64::from(m.bounds[3])) * 0.5) - cy) / sy;
                dx * dx + dy * dy
            };
            dist2(a).total_cmp(&dist2(b)).is_lt()
        });
        view.tiles = tiles;
        view.assign_tile_ids();
    }

    Ok((view, Some(scene), chosen_rank, total_levels))
}

/// Exact 1D pixel-center inclusion range `[i0, i1)` inside `[r0, r1)` of a level of size `wl`
/// against camera interval `[lo, hi)` in base coordinates of size `w0`.
fn pixel_center_range(r0: u32, r1: u32, wl: u32, w0: u32, lo: f64, hi: f64) -> (u32, u32) {
    if r0 >= r1 || lo >= hi || hi <= 0.0 || lo >= f64::from(w0) {
        return (r0, r0);
    }
    let mut i0 = if lo <= 0.0 {
        r0
    } else {
        ((rescale_pixel(lo, w0, wl) - 0.5).ceil().max(0.0) as u32).clamp(r0, r1)
    };
    while i0 > r0 && rescale_pixel(f64::from(i0 - 1) + 0.5, wl, w0) >= lo {
        i0 -= 1;
    }
    while i0 < r1 && rescale_pixel(f64::from(i0) + 0.5, wl, w0) < lo {
        i0 += 1;
    }

    let mut i1 = if hi >= f64::from(w0) {
        r1
    } else {
        ((rescale_pixel(hi, w0, wl) - 0.5).ceil().max(0.0) as u32).clamp(r0, r1)
    };
    while i1 < r1 && rescale_pixel(f64::from(i1) + 0.5, wl, w0) < hi {
        i1 += 1;
    }
    while i1 > i0 && rescale_pixel(f64::from(i1 - 1) + 0.5, wl, w0) >= hi {
        i1 -= 1;
    }
    (i0, i1)
}

/// Analytic pixel-center clip mask for one physical tile under `camera`.
///
/// Classifies pixel centers `(px + 0.5, py + 0.5)` mapped via exact overview rescaling
/// against `[left, right) × [top, bottom)`. Produces `Empty`, `Full`, or packed `Rows`
/// with zero geographic projection calls.
pub fn pixel_clip_mask(
    camera: PixelCamera,
    cog: &SourceIndex,
    tile: NativeTileSpec,
) -> Result<ClipMask, PlanError> {
    camera.validate()?;
    let base = cog
        .level(0)
        .ok_or(PlanError::InvalidNativeTile("missing base IFD"))?;
    let level = cog
        .level(tile.primary_ifd)
        .ok_or(PlanError::InvalidNativeTile("missing tile IFD"))?;
    let r = tile.valid_rect;
    if r.is_empty() {
        return Ok(ClipMask::Empty);
    }
    let [left, top, right, bottom] = camera.bounds;
    let (ix0, ix1) = pixel_center_range(r.x0, r.x1, level.width, base.width, left, right);
    let (iy0, iy1) = pixel_center_range(r.y0, r.y1, level.height, base.height, top, bottom);
    if ix0 >= ix1 || iy0 >= iy1 {
        return Ok(ClipMask::Empty);
    }
    if ix0 == r.x0 && ix1 == r.x1 && iy0 == r.y0 && iy1 == r.y1 {
        return Ok(ClipMask::Full);
    }
    let lx0 = ix0 - r.x0;
    let lx1 = ix1 - r.x0;
    let ly0 = iy0 - r.y0;
    let ly1 = iy1 - r.y0;
    let h = r.height();
    let mut builder = ClipRowsBuilder::new(h as usize);
    for y in 0..h {
        if y >= ly0 && y < ly1 {
            builder.push_span(lx0..lx1);
        }
        builder.end_row();
    }
    let stub = TileMesh::from_parts(tile, MeshLevel::Fine, [0.0, 0.0], Vec::new(), Vec::new());
    Ok(builder.finish(&stub))
}

/// Analytic clip masks for every tile in `view`. Underlay tiles receive `ClipMask::Empty`.
pub fn pixel_clip_masks(
    view: &NativeView,
    camera: PixelCamera,
    cog: &SourceIndex,
) -> Result<Vec<ClipMask>, PlanError> {
    camera.validate()?;
    let mut out = Vec::with_capacity(view.tiles.len());
    for m in &view.tiles {
        out.push(if m.level != MeshLevel::Fine {
            ClipMask::Empty
        } else {
            pixel_clip_mask(camera, cog, m.tile)?
        });
    }
    Ok(out)
}
