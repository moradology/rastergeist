//! Independent paged mosaic fits, before stack-local tile numbering and masking.
use rg_core::SourceId;
use rg_format::SourceIndex;
use rg_kernel::ResampleMode;
use rg_plan::{InputBinding, NativeView, PageCamera, PlanError, SceneFit, SceneMesh};
use std::collections::{BTreeMap, VecDeque};

const MAX_ENTRIES: usize = 256;
// Charge the entire pointer queue even when empty after invalidation.
const ENTRY_BUDGET: usize = (4 << 20) - MAX_ENTRIES * size_of::<Box<Entry>>();

#[derive(PartialEq, Eq)]
struct ViewKey {
    bounds: [u64; 4],
    size: [u32; 2],
    projection: Option<([u64; 16], [u32; 2])>,
    nearest: bool,
    resample: ResampleMode,
    masks: bool,
}

type Fit = (NativeView, Option<SceneMesh>);

struct Entry {
    key: ViewKey,
    inputs: Box<[InputBinding]>,
    fit: Fit,
    bytes: usize,
}

// Measure the allocations actually retained, including unused vector capacity.
fn weight(inputs: &[InputBinding], (view, mesh): &Fit) -> usize {
    fn storage<T>(v: &Vec<T>) -> usize {
        v.capacity() * size_of::<T>()
    }
    size_of::<Entry>()
        + size_of_val(inputs)
        + storage(&view.tiles)
        + view
            .tiles
            .iter()
            .map(|t| storage(&t.vertices) + storage(&t.indices))
            .sum::<usize>()
        + mesh.as_ref().map_or(0, |m| {
            storage(&m.levels) + storage(&m.vertices) + storage(&m.indices)
        })
}

pub(super) struct SceneFits {
    budget: usize,
    entries: VecDeque<Box<Entry>>,
    bytes: usize,
    #[cfg(test)]
    fits: usize,
}

impl Default for SceneFits {
    fn default() -> Self {
        Self {
            budget: ENTRY_BUDGET,
            entries: VecDeque::with_capacity(MAX_ENTRIES),
            bytes: 0,
            #[cfg(test)]
            fits: 0,
        }
    }
}

impl SceneFits {
    // Source IDs are revision-scoped by Engine::invalidate_source_state.
    // A secondary input can change the common grid too.
    pub(super) fn invalidate(&mut self, source: SourceId) {
        self.entries
            .retain(|e| !e.inputs.iter().any(|i| i.source == source));
        self.bytes = self.entries.iter().map(|e| e.bytes).sum();
    }

    /// The cached fit, or one step of a new one. `None` asks for another step.
    pub(super) fn advance(
        &mut self,
        fit: &mut SceneFit,
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        display: PageCamera,
        masks: bool,
        resample: ResampleMode,
    ) -> Result<Option<Fit>, PlanError> {
        let camera = display.camera;
        let key = ViewKey {
            bounds: camera.bounds.map(f64::to_bits),
            size: [camera.width, camera.height],
            projection: display
                .projection
                .map(|p| (p.matrix.map(f64::to_bits), p.viewport)),
            nearest: display.nearest,
            resample,
            masks,
        };
        // Bindings include fixed IFDs. Auto is deterministic for this exact
        // camera and these source revisions, so a hit also skips level selection.
        if let Some(i) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.inputs.as_ref() == inputs)
        {
            let entry = self.entries.remove(i).unwrap();
            let mut fit = entry.fit.clone();
            self.entries.push_back(entry);
            // Projection work is per query, not part of the geometry.
            fit.0.proj_points = 0;
            return Ok(Some(fit));
        }
        let Some(fit) = fit.step(sources, inputs, camera, masks)? else {
            return Ok(None);
        };
        #[cfg(test)]
        {
            self.fits += 1;
        }
        let bytes = weight(inputs, &fit);
        if bytes > self.budget {
            return Ok(Some(fit));
        }
        while self.bytes > self.budget - bytes || self.entries.len() == MAX_ENTRIES {
            self.bytes -= self.entries.pop_front().unwrap().bytes;
        }
        let result = fit.clone();
        self.entries.push_back(Box::new(Entry {
            key,
            inputs: inputs.into(),
            fit,
            bytes,
        }));
        self.bytes += bytes;
        Ok(Some(result))
    }

    #[cfg(test)]
    fn fit(
        &mut self,
        sources: &BTreeMap<SourceId, SourceIndex>,
        inputs: &[InputBinding],
        display: PageCamera,
        masks: bool,
        resample: ResampleMode,
    ) -> Result<Fit, PlanError> {
        let mut fit = SceneFit::default();
        loop {
            if let Some(done) = self.advance(&mut fit, sources, inputs, display, masks, resample)? {
                return Ok(done);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Action, Config, Engine, WorkBudget, manifest_v4};
    use rg_expr::{Expr, Program};
    use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use rg_mosaic::MosaicScene;
    use rg_plan::{Camera3857, GroundProjection};

    const CAMERA: Camera3857 = Camera3857 {
        bounds: [0., 0., 256., 256.],
        width: 256,
        height: 256,
    };

    fn index() -> rg_format::CogIndex {
        let level = |side| {
            IfdMetaBuilder::new(side, side)
                .tile_size(side, side)
                .bbox(CAMERA.bounds)
                .offsets_and_counts(vec![4096], vec![side * side])
                .build()
        };
        CogIndexBuilder::from_ifds(vec![level(256), level(128)])
            .epsg(3857)
            .build()
    }

    fn geometry(engine: &mut Engine, scenes: &[MosaicScene], camera: Camera3857) -> Vec<u8> {
        engine.submit_native_mosaic_with_sketch(
            scenes.to_vec(),
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            Default::default(),
            true,
            None,
        );
        for _ in 0..200 {
            match engine.poll(WorkBudget::UNLIMITED) {
                Action::Yield => continue,
                Action::NativeView(bytes) => {
                    let decoded = manifest_v4::decode(&bytes).unwrap();
                    assert_eq!(decoded.scenes.len(), scenes.len());
                    assert!(decoded.vertex_count > 0 && decoded.index_count > 0);
                    // Skip sequence number and residency commands. Compare every
                    // byte of the scene records, levels, vertices and indices.
                    let start = manifest_v4::HEADER_BYTES
                        + 4 * manifest_v4::COMMAND_WORDS * decoded.commands.len();
                    return bytes[start..].to_vec();
                }
                other => panic!("expected geometry, got {other:?}"),
            }
        }
        panic!("no geometry");
    }

    #[test]
    fn warm_mosaic_has_identical_geometry_and_zero_refits() {
        let mut engine = Engine::new(Config {
            gpu_expr: false,
            ..Default::default()
        });
        engine.set_ledger_residency(true);
        engine.set_paged_native(true, 256);
        let scenes: Vec<_> = (0..64)
            .map(|id| {
                let source = SourceId(id);
                engine.register_source_index(source, index());
                MosaicScene {
                    inputs: vec![InputBinding::auto(source, 0)],
                    bounds: None,
                }
            })
            .collect();
        let cold = geometry(&mut engine, &scenes, CAMERA);
        assert_eq!(engine.scene_fits.fits, 64);
        let zoomed = Camera3857 {
            width: 128,
            height: 128,
            ..CAMERA
        };
        assert_ne!(geometry(&mut engine, &scenes, zoomed), cold);
        assert_eq!(engine.scene_fits.fits, 128);
        assert_eq!(geometry(&mut engine, &scenes, CAMERA), cold);
        assert_eq!(engine.scene_fits.fits, 128);
        engine.supersede_active();
        engine.register_source_index(SourceId(3), index());
        assert_eq!(engine.scene_fits.entries.len(), 126);
        geometry(&mut engine, &scenes, CAMERA);
        assert_eq!(engine.scene_fits.fits, 129);

        engine.supersede_active();
        let source = SourceId(4);
        engine
            .replay_active_query(crate::ReplayCause::StalePack { source })
            .unwrap();
        assert!(engine.sources.index(source).is_none());
        assert_eq!(engine.scene_fits.entries.len(), 125);
        engine.register_source_index(source, index());
        geometry(&mut engine, &scenes, CAMERA);
        assert_eq!(engine.scene_fits.fits, 130);
    }

    #[test]
    fn mask_cache_tracks_upper_revisions_and_session_clear() {
        for replace in [true, false] {
            let mut engine = Engine::new(Config {
                gpu_expr: false,
                ..Default::default()
            });
            engine.set_ledger_residency(true);
            engine.set_paged_native(true, 256);
            let scenes = [1, 2].map(|id| {
                engine.register_source_index(SourceId(id), index());
                MosaicScene {
                    inputs: vec![InputBinding::auto(SourceId(id), 0)],
                    bounds: None,
                }
            });
            let empty = engine.mask_cache.retained_bytes();
            geometry(&mut engine, &scenes, CAMERA);
            for _ in 0..10 {
                engine.poll(WorkBudget::UNLIMITED);
                if engine.mask_cache.retained_bytes() > empty {
                    break;
                }
            }
            assert!(engine.mask_cache.retained_bytes() > empty);
            engine.supersede_active();
            if replace {
                engine.register_source_index(SourceId(2), index());
            } else {
                engine.clear_native_residency();
            }
            assert_eq!(engine.mask_cache.retained_bytes(), empty);
        }
    }

    #[test]
    fn a_poll_fits_one_continental_scene() {
        // Canada misses the quarter pixel on every uniform grid, so each fit
        // is long. Display-only fits have no analytics tiles to charge either.
        let mut engine = Engine::new(Config {
            gpu_expr: false,
            ..Default::default()
        });
        engine.set_ledger_residency(true);
        engine.set_paged_native(true, 256);
        let scenes: Vec<_> = (0..3)
            .map(|id| {
                let level = IfdMetaBuilder::new(128, 108)
                    .tile_size(128, 128)
                    .bbox([-2_600_010., -885_060., 3_099_990., 3_914_940.])
                    .offsets_and_counts(vec![4096], vec![128 * 128])
                    .build();
                let index = CogIndexBuilder::from_ifds(vec![level]).epsg(3979).build();
                engine.register_source_index(SourceId(id), index);
                MosaicScene {
                    inputs: vec![InputBinding::auto(SourceId(id), 0)],
                    bounds: None,
                }
            })
            .collect();
        let half = [720. * 8_227., 450. * 8_227.];
        engine.submit_native_mosaic_with_sketch(
            scenes,
            Camera3857 {
                bounds: [
                    -10_300_000. - half[0],
                    9_450_000. - half[1],
                    -10_300_000. + half[0],
                    9_450_000. + half[1],
                ],
                width: 1440,
                height: 900,
            },
            Program::compile(&Expr::band(0)).unwrap(),
            Default::default(),
            false,
            None,
        );
        for _ in 0..20 {
            let before = engine.scene_fits.fits;
            let action = engine.poll(WorkBudget(1_000_000));
            assert!(
                engine.scene_fits.fits <= before + 1,
                "several fits in a poll"
            );
            if matches!(action, Action::NativeView(_)) {
                assert_eq!(engine.scene_fits.fits, 3);
                return;
            }
            assert!(matches!(action, Action::Yield), "{action:?}");
        }
        panic!("no geometry");
    }

    #[test]
    fn one_hard_scene_yields_between_steps_and_can_be_replaced() {
        // Australia and the south polar cap, whose mesh alone takes most of a million projections.
        let side = 4096;
        let level = IfdMetaBuilder::new(side, side)
            .tile_size(256, 256)
            .bbox([-5_000_000., -9_000_000., 6_000_000., 1_000_000.])
            .offsets_and_counts(vec![4096; 256], vec![256 * 256; 256])
            .build();
        let index = || {
            CogIndexBuilder::from_ifds(vec![level.clone()])
                .epsg(3577)
                .build()
        };
        let world = |res: f64| Camera3857 {
            bounds: [
                16_000_000. - 720. * res,
                -10_000_000. - 450. * res,
                16_000_000. + 720. * res,
                -10_000_000. + 450. * res,
            ],
            width: 1440,
            height: 900,
        };
        let program = || Program::compile(&Expr::band(0)).unwrap();
        let histogram = Some((0., 255., 32));
        for mosaic in [false, true] {
            let mut engine = Engine::new(Config {
                gpu_expr: false,
                ..Default::default()
            });
            engine.set_ledger_residency(true);
            engine.set_paged_native(true, 256);
            engine.register_source_index(SourceId(1), index());
            let inputs = vec![InputBinding::auto(SourceId(1), 0)];
            let submit = |engine: &mut Engine, camera| {
                if mosaic {
                    let bounds = None;
                    let scenes = vec![MosaicScene {
                        inputs: inputs.clone(),
                        bounds,
                    }];
                    let (have, program) = (Default::default(), program());
                    engine.submit_native_mosaic_with_sketch(
                        scenes, camera, program, have, true, histogram,
                    )
                } else {
                    let (have, program) = (vec![], program());
                    let inputs = inputs.clone();
                    engine
                        .submit_native_camera_with_sketch(inputs, camera, program, have, histogram)
                }
            };
            let plan = |engine: &mut Engine| {
                let mut yields = 0;
                loop {
                    match engine.poll(WorkBudget(1_000_000)) {
                        Action::Yield => yields += 1,
                        Action::NativeView(bytes) => return (yields, bytes),
                        other => panic!("{other:?}"),
                    }
                }
            };
            // Leave one fit half done: the next query starts its own.
            submit(&mut engine, world(39_136.));
            assert!(matches!(engine.poll(WorkBudget(1_000_000)), Action::Yield));
            submit(&mut engine, world(19_568.));
            let (yields, bytes) = plan(&mut engine);
            assert!(yields >= 3, "{yields} yields");
            let drawn = &manifest_v4::decode(&bytes).unwrap().scenes[0];
            let sources = BTreeMap::from([(SourceId(1), index().into())]);
            let whole =
                rg_plan::plan_paged_scene_with_masks(&sources, &inputs, world(19_568.), true);
            let mesh = whole.unwrap().1.unwrap();
            assert_eq!(drawn.vertices.len(), mesh.vertices.len());
            assert_eq!(drawn.indices.len(), mesh.indices.len());
        }
    }

    #[test]
    fn a_large_view_clips_its_masks_over_several_polls() {
        // A raster without overviews, all in view.
        let side = 6_000;
        let count = 6_000usize.div_ceil(256).pow(2);
        let level = IfdMetaBuilder::new(side, side)
            .tile_size(256, 256)
            .bbox([300_000., 4_000_000., 360_000., 4_060_000.])
            .offsets_and_counts(vec![4096; count], vec![256 * 256; count])
            .build();
        let index = || CogIndexBuilder::from_ifd(level.clone()).epsg(32633).build();
        let camera = Camera3857 {
            bounds: [1_400_000., 4_300_000., 1_510_000., 4_410_000.],
            width: 1024,
            height: 1024,
        };
        let mut engine = Engine::new(Config {
            gpu_expr: false,
            ..Default::default()
        });
        engine.set_ledger_residency(true);
        engine.set_paged_native(true, 256);
        engine.register_source_index(SourceId(1), index());
        let inputs = vec![InputBinding::auto(SourceId(1), 0)];
        engine.submit_native_camera_with_sketch(
            inputs.clone(),
            camera,
            Program::compile(&Expr::band(0)).unwrap(),
            vec![],
            Some((0., 255., 32)),
        );
        let mut yields = None;
        loop {
            match engine.poll(WorkBudget(1_000_000)) {
                Action::NativeView(_) => yields = Some(0),
                Action::Yield => {
                    if let Some(n) = &mut yields {
                        *n += 1;
                    }
                }
                Action::Fetch { .. } => break,
                other => panic!("{other:?}"),
            }
        }
        assert!(yields >= Some(1), "{yields:?} yields after the view");
        let sources = BTreeMap::from([(SourceId(1), index().into())]);
        let (mut view, _) =
            rg_plan::plan_paged_scene_with_masks(&sources, &inputs, camera, true).unwrap();
        view.clip_masks(camera, &sources[&SourceId(1)]).unwrap();
        assert_eq!(engine.native_stats().proj_points, view.proj_points);
    }

    #[test]
    fn exact_view_and_overview_required() {
        let id = SourceId(1);
        let sources = BTreeMap::from([(id, index().into())]);
        let mut cache = SceneFits::default();
        let auto = InputBinding::auto(id, 0);
        let base = PageCamera::from(CAMERA);
        let mut check = |input, display, masks, mode| {
            let before = cache.fits;
            let (view, _) = cache.fit(&sources, &[input], display, masks, mode).unwrap();
            assert_eq!(cache.fits, before + 1);
            view.resolved_ifd
        };
        use ResampleMode::{Bilinear, Nearest};
        assert_eq!(check(auto, base, true, Nearest), 0);
        assert_eq!(check(InputBinding::fixed(id, 1, 0), base, true, Nearest), 1);
        check(auto, base, false, Nearest);
        check(auto, base, true, Bilinear);
        check(
            auto,
            PageCamera {
                nearest: true,
                ..base
            },
            true,
            Nearest,
        );
        let mut moved = base;
        moved.camera.bounds[2] = 256.0_f64.next_up();
        check(auto, moved, true, Nearest);
        let mut resized = base;
        resized.camera.width += 1;
        check(auto, resized, true, Nearest);
        let mut p = GroundProjection {
            matrix: [0.; 16],
            viewport: [256; 2],
        };
        for (scale, height) in [(1., 256), (2., 256), (2., 257)] {
            p.matrix[0] = scale;
            p.viewport[1] = height;
            check(
                auto,
                PageCamera {
                    projection: Some(p),
                    ..base
                },
                true,
                Nearest,
            );
        }
    }

    #[test]
    fn secondary_source_replacement_drops_fit_and_charge() {
        let mut engine = Engine::new(Config::default());
        let inputs = [1, 2].map(|id| {
            engine.register_source_index(SourceId(id), index());
            InputBinding::auto(SourceId(id), 0)
        });
        engine
            .scene_fits
            .fit(
                engine.sources.indices(),
                &inputs,
                CAMERA.into(),
                true,
                ResampleMode::Nearest,
            )
            .unwrap();
        assert!(engine.scene_fits.bytes > 0);
        engine.register_source_index(SourceId(2), index());
        assert!(engine.scene_fits.entries.is_empty());
        assert_eq!(engine.scene_fits.bytes, 0);
    }

    #[test]
    fn byte_limit_evicts_least_recently_used_and_bypasses_oversize() {
        let sources = BTreeMap::from([1, 2, 3].map(|id| (SourceId(id), index().into())));
        let mut cache = SceneFits::default();
        let visit = |cache: &mut SceneFits, id| {
            cache
                .fit(
                    &sources,
                    &[InputBinding::auto(SourceId(id), 0)],
                    CAMERA.into(),
                    true,
                    ResampleMode::Nearest,
                )
                .unwrap()
        };
        let mut first = visit(&mut cache, 1);
        let bytes = cache.bytes;
        assert!(bytes > size_of::<Entry>());
        first.0.tiles[0].tile.tile_id = 99;
        cache.budget = 2 * bytes;
        visit(&mut cache, 2);
        assert_ne!(visit(&mut cache, 1).0.tiles[0].tile.tile_id, 99);
        visit(&mut cache, 3);
        assert_eq!(cache.bytes, cache.budget);
        visit(&mut cache, 1);
        assert_eq!(cache.fits, 3);
        visit(&mut cache, 2);
        assert_eq!(cache.fits, 4);
        let mut small = SceneFits {
            budget: bytes - 1,
            ..Default::default()
        };
        assert!(visit(&mut small, 1).1.is_some());
        assert_eq!(small.bytes, 0);
        assert!(small.entries.is_empty());
    }
}
