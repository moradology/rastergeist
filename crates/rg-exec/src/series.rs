//! Fetching and warm-only point series share the registration and the expression evaluator.
use super::*;
use rg_core::SceneIndex;
use rg_plan::SeriesSlot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SeriesStatus {
    Ok,
    Nodata,
    Outside,
    Sparse,
    NotResident,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeriesSample {
    pub scene: SceneIndex,
    pub valid: bool,
    pub value: f64,
    pub raw: f64,
    pub ifd: u16,
    pub src_x: u32,
    pub src_y: u32,
    pub status: SeriesStatus,
}

impl SeriesSample {
    pub(super) fn empty(scene: SceneIndex, status: SeriesStatus) -> Self {
        Self {
            scene,
            status,
            valid: false,
            value: f64::NAN,
            raw: f64::NAN,
            ifd: 0,
            src_x: 0,
            src_y: 0,
        }
    }

    pub fn to_array(self) -> [f64; 8] {
        [
            f64::from(self.scene.0),
            f64::from(self.valid),
            self.value,
            self.raw,
            f64::from(self.ifd),
            f64::from(self.src_x),
            f64::from(self.src_y),
            f64::from(self.status as u8),
        ]
    }
}

/// Evaluate one scene at its located pixel. `companions` are the internal-mask and
/// alpha reads paired with the values (see [`SeriesSlot::companions`]); they gate
/// validity exactly as the per-scene render does.
pub(super) fn sample_slot(
    blocks: &impl BlockRows,
    frame: &mut Frame,
    slot: &SeriesSlot,
    companions: &[rg_plan::PointCompanion],
    scene: SceneIndex,
    program: &QueryProgram,
) -> SeriesSample {
    let locations = match slot {
        SeriesSlot::Covered(locs) => locs,
        SeriesSlot::Outside => return SeriesSample::empty(scene, SeriesStatus::Outside),
        SeriesSlot::MissingHeader => return SeriesSample::empty(scene, SeriesStatus::NotResident),
        SeriesSlot::Error => return SeriesSample::empty(scene, SeriesStatus::Error),
    };
    let primary = locations[0].expect("covered point has a primary input");
    let mut sample = SeriesSample {
        ifd: primary.ifd,
        src_x: primary.px,
        src_y: primary.py,
        ..SeriesSample::empty(scene, SeriesStatus::NotResident)
    };
    let companion_resident = |c: &rg_plan::PointCompanion| {
        blocks
            .retained_rows(&c.read.key)
            .is_some_and(|rows| rows.contains(&c.read.row))
    };
    if locations
        .iter()
        .flatten()
        .any(|l| !inspect::resident(blocks, l))
        || !companions.iter().all(companion_resident)
    {
        return sample;
    }
    let hit = inspect::evaluate_point_with(
        blocks,
        frame,
        locations,
        companions,
        primary,
        program,
        usize::from(scene.0),
    );
    sample.raw = hit.raw;
    sample.value = hit.value;
    sample.valid = hit.valid;
    sample.status = if hit.valid {
        SeriesStatus::Ok
    } else if locations.iter().flatten().any(|l| l.block.is_none()) {
        SeriesStatus::Sparse
    } else {
        SeriesStatus::Nodata
    };
    sample
}

impl Engine {
    /// Resolve an explicit stack against the active render by input binding identity.
    fn series_groups(&self, scenes: &[MosaicScene], level: SeriesLevel) -> Vec<Vec<InputBinding>> {
        let mut resolved = BTreeMap::new();
        if level == SeriesLevel::Render
            && let Some(Rendered { groups, levels, .. }) = &self.last_rendered
        {
            resolved.extend(groups.iter().zip(levels));
        }
        scenes
            .iter()
            .map(|scene| {
                resolved
                    .get(&scene.inputs)
                    .copied()
                    .unwrap_or(&scene.inputs)
                    .clone()
            })
            .collect()
    }

    /// Schedule independent one-pixel reads. Like a window submission, this supersedes the active query.
    pub fn submit_point_series(
        &mut self,
        scenes: Vec<MosaicScene>,
        x: f64,
        y: f64,
        level: SeriesLevel,
        program: Program,
    ) -> QueryId {
        self.submit_point_series_calibrated(scenes, x, y, level, program, Vec::new())
    }

    /// Atomically install the value calibrations with the stack, before any warm planning.
    pub fn submit_point_series_calibrated(
        &mut self,
        mut scenes: Vec<MosaicScene>,
        x: f64,
        y: f64,
        level: SeriesLevel,
        program: Program,
        values: Vec<Program>,
    ) -> QueryId {
        let groups = self.series_groups(&scenes, level);
        for (scene, group) in scenes.iter_mut().zip(groups) {
            scene.inputs = group
        }
        let inputs = scenes
            .iter()
            .flat_map(|s| s.inputs.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        self.start_stack_query(
            inputs,
            program.into(),
            OutputSpec {
                format: PixelFormat::R32ui,
                ramp: None,
                histogram: None,
            },
            ResampleMode::Nearest,
            Target::PointSeries {
                scenes: scenes.into(),
                x,
                y,
                level,
            },
            (values, Vec::new()),
        )
    }

    /// `companions` applies the per-scene render's internal masks and alpha. Composite
    /// readouts opt out: their accumulators apply masks themselves and ignore alpha.
    #[allow(clippy::too_many_arguments)]
    fn read_series(
        &mut self,
        groups: &[Vec<InputBinding>],
        x: f64,
        y: f64,
        level: SeriesLevel,
        program: &QueryProgram,
        overrides: &[Program],
        companions: bool,
    ) -> Vec<SeriesSample> {
        groups
            .iter()
            .enumerate()
            .map(|(i, inputs)| {
                let calibrated = overrides
                    .get(i)
                    .or_else(|| program.rgb_at(i).map(|rgb| &rgb[0]))
                    .map(|p| QueryProgram::Scalar(p.clone()));
                let program = calibrated.as_ref().unwrap_or(program);
                let scene = SceneIndex(i as u16);
                if inputs.len() < program.max_inputs(i) || inputs.len() > usize::from(u8::MAX) + 1 {
                    return SeriesSample::empty(scene, SeriesStatus::Error);
                }
                let mut slot = SeriesSlot::locate(self.sources.indices(), inputs, x, y, level);
                let companions = if companions {
                    slot.companions(self.sources.indices(), inputs)
                } else {
                    Vec::new()
                };
                if let SeriesSlot::Covered(locs) = &mut slot {
                    for (loc, binding) in locs.iter_mut().zip(inputs) {
                        if let Some(index) = self.zarr.ready.get(&binding.source)
                            && let Some(read) = loc.as_mut().and_then(|l| l.block.as_mut())
                        {
                            let Some(physical) =
                                index.physical_block(read.key.ifd, read.key.block_idx)
                            else {
                                return SeriesSample::empty(scene, SeriesStatus::Error);
                            };
                            let Some(plane) = index.plane_for(read.key.ifd, binding.band) else {
                                return SeriesSample::empty(scene, SeriesStatus::Error);
                            };
                            read.key.block_idx = physical;
                            read.band_offset = plane;
                        }
                    }
                }
                sample_slot(
                    &self.blocks,
                    &mut self.frame,
                    &slot,
                    &companions,
                    scene,
                    program,
                )
            })
            .collect()
    }

    /// Sample explicitly bound scenes using only decoded rows. Does not schedule or supersede a query.
    pub fn inspect_stack_3857(
        &mut self,
        scenes: &[MosaicScene],
        x: f64,
        y: f64,
        level: SeriesLevel,
        program: &Program,
    ) -> Vec<SeriesSample> {
        self.inspect_stack_with(scenes, x, y, level, program, true)
    }

    pub(super) fn inspect_stack_with(
        &mut self,
        scenes: &[MosaicScene],
        x: f64,
        y: f64,
        level: SeriesLevel,
        program: &Program,
        companions: bool,
    ) -> Vec<SeriesSample> {
        let groups = self.series_groups(scenes, level);
        self.read_series(
            &groups,
            x,
            y,
            level,
            &QueryProgram::Scalar(program.clone()),
            &[],
            companions,
        )
    }

    /// Warm point readout for scenes with independent radiometric calibrations.
    pub fn inspect_stack_programs_3857(
        &mut self,
        scenes: &[MosaicScene],
        x: f64,
        y: f64,
        level: SeriesLevel,
        programs: &[Program],
    ) -> Vec<SeriesSample> {
        self.inspect_stack_programs_with(scenes, x, y, level, programs, true)
    }

    pub(super) fn inspect_stack_programs_with(
        &mut self,
        scenes: &[MosaicScene],
        x: f64,
        y: f64,
        level: SeriesLevel,
        programs: &[Program],
        companions: bool,
    ) -> Vec<SeriesSample> {
        let groups = self.series_groups(scenes, level);
        if programs.len() != groups.len() {
            return (0..groups.len())
                .map(|i| SeriesSample::empty(SceneIndex(i as u16), SeriesStatus::Error))
                .collect();
        }
        self.read_series(
            &groups,
            x,
            y,
            level,
            &QueryProgram::Scalar(self.identity_program.clone()),
            programs,
            companions,
        )
    }

    /// One warm record per canonical scene, including uncovered and nonresident pixels.
    pub fn inspect_series_3857(&mut self, x: f64, y: f64, level: SeriesLevel) -> Vec<SeriesSample> {
        self.inspect_series_with(x, y, level, true)
    }

    pub(super) fn inspect_series_with(
        &mut self,
        x: f64,
        y: f64,
        level: SeriesLevel,
        companions: bool,
    ) -> Vec<SeriesSample> {
        let Some(Rendered {
            groups,
            program,
            levels,
            scene_programs,
            ..
        }) = self.last_rendered.as_ref()
        else {
            let Some(id) = self.sources.first_ready() else {
                return Vec::new();
            };
            return self.read_series(
                &[vec![InputBinding::auto(id, 0)]],
                x,
                y,
                level,
                &QueryProgram::Scalar(self.identity_program.clone()),
                &[],
                companions,
            );
        };
        let groups = if level == SeriesLevel::Render && levels.len() == groups.len() {
            levels.clone()
        } else {
            groups.clone()
        };
        let scene_programs = scene_programs.clone();
        self.read_series(
            &groups,
            x,
            y,
            level,
            &program.clone(),
            &scene_programs,
            companions,
        )
    }
}

pub(super) fn at_render_level(
    sources: &BTreeMap<SourceId, CogIndex>,
    inputs: &[InputBinding],
    ifd: Option<u16>,
) -> Vec<InputBinding> {
    if let Some(ifd) = ifd
        && let Ok(level) = rg_plan::resolve_common_grid(sources, inputs, ifd)
    {
        return level
            .bindings
            .iter()
            .map(|b| InputBinding::fixed(b.source, b.ifd, b.band))
            .collect();
    }
    inputs.to_vec()
}
