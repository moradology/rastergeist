use crate::{NativeLevel, NativeTileMode, NativeTileSpec, Plan, PlanBuilder, PlanError, PlanKind};
use crate::{NativeOutput, UnitKind};
use rg_core::{PixelFormat, Rect, SourceId, TileCoord};
use rg_format::SourceIndex;
use rg_georef::{InputBinding, SourceGrids, resolve_cached_grid};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

fn unit_kind(output: NativeOutput, tile: NativeTileSpec) -> UnitKind {
    UnitKind::Native { tile, output }
}

/// Appends native tiles to one row-streaming plan in call order. Output
/// rectangles are tile-local. Grids and resolved levels are built on first use
/// and shared by every later tile.
pub struct NativeRowPlanner<'a> {
    sources: &'a BTreeMap<SourceId, SourceIndex>,
    band_rows: u32,
    format: PixelFormat,
    arena_budget: usize,
    grids: BTreeMap<SourceId, SourceGrids<'a>>,
    levels: BTreeMap<(&'a [InputBinding], u16), NativeLevel>,
    pub(super) plan: PlanBuilder,
}

impl<'a> NativeRowPlanner<'a> {
    pub fn new(
        sources: &'a BTreeMap<SourceId, SourceIndex>,
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Self {
        Self {
            sources,
            band_rows: band_rows.max(1),
            format,
            arena_budget,
            grids: BTreeMap::new(),
            levels: BTreeMap::new(),
            plan: PlanBuilder::default(),
        }
    }

    /// Append the row units of `tile` evaluated over `inputs`. `Skip` adds nothing.
    #[cfg_attr(feature = "pixel-grid", inline(never))]
    pub fn push(
        &mut self,
        inputs: &'a [InputBinding],
        tile: NativeTileSpec,
        mode: NativeTileMode,
    ) -> Result<(), PlanError> {
        self.push_output(inputs, tile, mode, NativeOutput::Display, &[])
    }

    /// Preserve the painter's scene on every row, including extra page donors.
    pub fn push_scene(
        &mut self,
        scene: rg_core::SceneIndex,
        inputs: &'a [InputBinding],
        tile: NativeTileSpec,
        mode: NativeTileMode,
    ) -> Result<(), PlanError> {
        self.push_scene_output(scene, inputs, tile, mode, NativeOutput::Display, &[])
    }

    /// [`Self::push_scene`] with explicit display routing.
    pub fn push_scene_output(
        &mut self,
        scene: rg_core::SceneIndex,
        inputs: &'a [InputBinding],
        tile: NativeTileSpec,
        mode: NativeTileMode,
        display: NativeOutput,
        resident: &[bool],
    ) -> Result<(), PlanError> {
        let start = self.unit_count();
        self.push_output(inputs, tile, mode, display, resident)?;
        for unit in &mut self.plan.units[start..] {
            unit.scene = scene;
        }
        Ok(())
    }

    pub fn push_output(
        &mut self,
        inputs: &'a [InputBinding],
        tile: NativeTileSpec,
        mode: NativeTileMode,
        display: NativeOutput,
        resident: &[bool],
    ) -> Result<(), PlanError> {
        if mode == NativeTileMode::Skip {
            return Ok(());
        }
        let level = match self.levels.entry((inputs, tile.primary_ifd)) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                for input in inputs {
                    if let Entry::Vacant(g) = self.grids.entry(input.source) {
                        let cog = self
                            .sources
                            .get(&input.source)
                            .ok_or(PlanError::MissingSource(input.source))?;
                        g.insert(SourceGrids::new(cog));
                    }
                }
                e.insert(resolve_cached_grid(&self.grids, inputs, tile.primary_ifd)?)
            }
        };
        // Slot 0 of a resolved level is the primary at `tile.primary_ifd`.
        let primary = level.bindings[0];
        let ifd = self.sources[&primary.source].level(primary.ifd).unwrap();
        if tile.tx >= ifd.tiles_across || tile.ty >= ifd.tiles_down {
            return Err(PlanError::InvalidNativeTile("coordinates outside IFD"));
        }
        let rect = NativeTileSpec::physical(ifd, tile.tx, tile.ty);
        if tile.valid_rect != rect || rect.is_empty() {
            return Err(PlanError::InvalidNativeTile(
                "valid_rect differs from physical tile extent",
            ));
        }
        let (sources, band_rows, format, arena) =
            (self.sources, self.band_rows, self.format, self.arena_budget);
        let plan = &mut self.plan;
        plan.begin();
        let result = (|| {
            let mut append = |y0: u32, y1: u32, output: NativeOutput| {
                plan.append_tile_rows(
                    sources,
                    &level.bindings,
                    tile.tx,
                    tile.ty,
                    Rect::new(rect.x0, y0, rect.x1, y1),
                    (rect.x0, rect.y0),
                    band_rows,
                    format,
                    arena,
                    unit_kind(output, tile),
                    resident,
                )
            };
            match mode {
                NativeTileMode::Skip => Ok(()),
                NativeTileMode::Display => append(rect.y0, rect.y1, display),
                NativeTileMode::HistogramOnly => {
                    append(rect.y0, rect.y1, NativeOutput::HistogramOnly)
                }
                NativeTileMode::Resume {
                    rows,
                    histogram_prefix,
                } => {
                    // The final retained rows may have arrived before the block's
                    // compressed padding was validated: an incomplete tile always
                    // keeps at least its last row, and hence a physical dependency.
                    let height = rect.height();
                    if rows == 0 || height <= 1 {
                        return append(rect.y0, rect.y1, display);
                    }
                    let split = rect.y0 + rows.min(height - 1);
                    if histogram_prefix {
                        append(rect.y0, split, NativeOutput::HistogramOnly)?;
                    }
                    append(split, rect.y1, display)
                }
            }
        })();
        match result {
            Ok(()) => self.plan.commit(),
            Err(_) => self.plan.rollback(),
        }
        result
    }

    /// Units appended so far.
    pub fn unit_count(&self) -> usize {
        self.plan.units.len()
    }

    /// Seed a pre-validated pixel-grid level into the planner's level cache so
    /// subsequent `push` / `push_output` calls reuse it without invoking the
    /// geographic `resolve_cached_grid` resolver.
    #[cfg(feature = "pixel-grid")]
    pub fn seed_level(
        &mut self,
        inputs: &'a [InputBinding],
        primary_ifd: u16,
        level: NativeLevel,
    ) {
        self.levels.insert((inputs, primary_ifd), level);
    }

    pub fn finish(self) -> Plan {
        self.plan.finish(Rect::new(0, 0, 0, 0), PlanKind::Native)
    }

    /// Append halo-expanded stencil row units for `tile` evaluated over `inputs`.
    /// `Skip` adds nothing.
    #[cfg(feature = "stencils")]
    pub fn push_stencil(
        &mut self,
        inputs: &'a [InputBinding],
        program: &rg_expr::SpatialProgram,
        tile: NativeTileSpec,
        mode: NativeTileMode,
    ) -> Result<(), PlanError> {
        self.push_stencil_output(inputs, program, tile, mode, NativeOutput::Display)
    }

    /// Append halo-expanded stencil row units for `tile` with explicit display routing.
    #[cfg(feature = "stencils")]
    pub fn push_stencil_output(
        &mut self,
        inputs: &'a [InputBinding],
        program: &rg_expr::SpatialProgram,
        tile: NativeTileSpec,
        mode: NativeTileMode,
        display: NativeOutput,
    ) -> Result<(), PlanError> {
        if mode == NativeTileMode::Skip {
            return Ok(());
        }
        if inputs.len() < usize::from(program.num_inputs()) || inputs.len() > 256 {
            return Err(PlanError::InvalidNativeTile(
                "stencil input count does not match spatial program",
            ));
        }
        let level = match self.levels.entry((inputs, tile.primary_ifd)) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                for input in inputs {
                    if let Entry::Vacant(g) = self.grids.entry(input.source) {
                        let cog = self
                            .sources
                            .get(&input.source)
                            .ok_or(PlanError::MissingSource(input.source))?;
                        g.insert(SourceGrids::new(cog));
                    }
                }
                e.insert(resolve_cached_grid(&self.grids, inputs, tile.primary_ifd)?)
            }
        };
        let primary = level.bindings[0];
        let ifd = self.sources[&primary.source].level(primary.ifd).unwrap();
        if tile.tx >= ifd.tiles_across || tile.ty >= ifd.tiles_down {
            return Err(PlanError::InvalidNativeTile("coordinates outside IFD"));
        }
        let rect = NativeTileSpec::physical(ifd, tile.tx, tile.ty);
        if tile.valid_rect != rect || rect.is_empty() {
            return Err(PlanError::InvalidNativeTile(
                "valid_rect differs from physical tile extent",
            ));
        }
        let (sources, band_rows, format, arena) =
            (self.sources, self.band_rows, self.format, self.arena_budget);
        let plan = &mut self.plan;
        plan.begin();
        let result = (|| {
            let mut append = |y0: u32, y1: u32, output: NativeOutput| {
                plan.append_stencil_tile_rows(
                    sources,
                    &level.bindings,
                    program,
                    Rect::new(rect.x0, y0, rect.x1, y1),
                    (rect.x0, rect.y0),
                    band_rows,
                    format,
                    arena,
                    crate::StencilOutput::Native { tile, output },
                )
            };
            match mode {
                NativeTileMode::Skip => Ok(()),
                NativeTileMode::Display => append(rect.y0, rect.y1, display),
                NativeTileMode::HistogramOnly => {
                    append(rect.y0, rect.y1, NativeOutput::HistogramOnly)
                }
                NativeTileMode::Resume {
                    rows,
                    histogram_prefix,
                } => {
                    let height = rect.height();
                    if rows == 0 || height <= 1 {
                        return append(rect.y0, rect.y1, display);
                    }
                    let split = rect.y0 + rows.min(height - 1);
                    if histogram_prefix {
                        append(rect.y0, split, NativeOutput::HistogramOnly)?;
                    }
                    append(split, rect.y1, display)
                }
            }
        })();
        match result {
            Ok(()) => self.plan.commit(),
            Err(_) => self.plan.rollback(),
        }
        result
    }
}

impl Plan {
    /// Build a row-streaming native plan for `PixelGrid2D` tiles using [`rg_georef::resolve_pixel_grid`].
    #[cfg(feature = "pixel-grid")]
    pub fn build_selected_pixel_rows(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        tiles: &[NativeTileSpec],
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
        select: impl Fn(&NativeTileSpec) -> NativeTileMode,
    ) -> Result<Self, PlanError> {
        Self::build_selected_rows_inner(
            sources,
            inputs,
            tiles,
            band_rows,
            format,
            arena_budget,
            true,
            &select,
        )
    }

    #[cfg(feature = "pixel-grid")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn build_selected_rows_inner(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        tiles: &[NativeTileSpec],
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
        pixel: bool,
        select: &dyn Fn(&NativeTileSpec) -> NativeTileMode,
    ) -> Result<Self, PlanError> {
        if inputs.is_empty() {
            return Err(PlanError::NoInputs);
        }
        let mut planner = NativeRowPlanner::new(sources, band_rows, format, arena_budget);
        let mut ids = BTreeSet::new();
        let mut keys = BTreeSet::new();
        let mut seeded = BTreeSet::new();
        for &tile in tiles {
            if !ids.insert(tile.tile_id) || !keys.insert(tile.coord()) {
                return Err(PlanError::InvalidNativeTile(
                    "duplicate tile ID or coordinates",
                ));
            }
            let mode = select(&tile);
            if pixel {
                if mode == NativeTileMode::Skip {
                    continue;
                }
                if seeded.insert(tile.primary_ifd) {
                    let level = rg_georef::resolve_pixel_grid(sources, inputs, tile.primary_ifd)?;
                    planner.seed_level(inputs, tile.primary_ifd, level);
                }
            }
            planner.push(inputs, tile, mode)?;
        }
        Ok(planner.finish())
    }

    /// Build one graph across all requested tiles and levels. Output rectangles are tile-local.
    pub fn build_native_rows(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        tiles: &[NativeTileSpec],
        have: &[TileCoord],
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        let resident: BTreeSet<_> = have.iter().copied().collect();
        Self::build_selected_native_rows(
            sources,
            inputs,
            tiles,
            band_rows,
            format,
            arena_budget,
            |t| {
                if resident.contains(&t.coord()) {
                    NativeTileMode::Skip
                } else {
                    NativeTileMode::Display
                }
            },
        )
    }

    pub fn build_selected_native_rows(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        tiles: &[NativeTileSpec],
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
        select: impl Fn(&NativeTileSpec) -> NativeTileMode,
    ) -> Result<Self, PlanError> {
        #[cfg(feature = "pixel-grid")]
        {
            Self::build_selected_rows_inner(
                sources,
                inputs,
                tiles,
                band_rows,
                format,
                arena_budget,
                false,
                &select,
            )
        }
        #[cfg(not(feature = "pixel-grid"))]
        {
            if inputs.is_empty() {
                return Err(PlanError::NoInputs);
            }
            let mut planner = NativeRowPlanner::new(sources, band_rows, format, arena_budget);
            let mut ids = BTreeSet::new();
            let mut keys = BTreeSet::new();
            for &tile in tiles {
                if !ids.insert(tile.tile_id) || !keys.insert(tile.coord()) {
                    return Err(PlanError::InvalidNativeTile(
                        "duplicate tile ID or coordinates",
                    ));
                }
                planner.push(inputs, tile, select(&tile))?;
            }
            Ok(planner.finish())
        }
    }

    /// Build a halo-expanded native stencil plan across all requested tiles and levels.
    #[cfg(feature = "stencils")]
    #[allow(clippy::too_many_arguments)]
    pub fn build_native_stencil_rows(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        program: &rg_expr::SpatialProgram,
        tiles: &[NativeTileSpec],
        have: &[TileCoord],
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
    ) -> Result<Self, PlanError> {
        let resident: BTreeSet<_> = have.iter().copied().collect();
        Self::build_selected_native_stencil_rows(
            sources,
            inputs,
            program,
            tiles,
            band_rows,
            format,
            arena_budget,
            |t| {
                if resident.contains(&t.coord()) {
                    NativeTileMode::Skip
                } else {
                    NativeTileMode::Display
                }
            },
        )
    }

    /// Build a halo-expanded native stencil plan with per-tile mode selection.
    #[cfg(feature = "stencils")]
    #[allow(clippy::too_many_arguments)]
    pub fn build_selected_native_stencil_rows(
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        program: &rg_expr::SpatialProgram,
        tiles: &[NativeTileSpec],
        band_rows: u32,
        format: PixelFormat,
        arena_budget: usize,
        select: impl Fn(&NativeTileSpec) -> NativeTileMode,
    ) -> Result<Self, PlanError> {
        if inputs.is_empty() {
            return Err(PlanError::NoInputs);
        }
        let mut planner = NativeRowPlanner::new(sources, band_rows, format, arena_budget);
        let mut ids = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for &tile in tiles {
            if !ids.insert(tile.tile_id) || !keys.insert(tile.coord()) {
                return Err(PlanError::InvalidNativeTile(
                    "duplicate tile ID or coordinates",
                ));
            }
            planner.push_stencil(inputs, program, tile, select(&tile))?;
        }
        Ok(planner.finish())
    }
}
