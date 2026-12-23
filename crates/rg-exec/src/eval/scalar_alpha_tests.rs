//! Source alpha hides exactly the pixels that inspection reports as transparent.
use super::*;
use rg_core::{Affine2D, SampleType};
use rg_format::fixture::{CogIndexBuilder, IfdMetaBuilder};

/// Wider than one evaluation chunk.
const W: u32 = 300;
const H: u32 = 2;
const AREA: f64 = (W * H) as f64;

fn value(x: usize) -> f32 {
    10. + x as f32
}

/// Chunky `u16` file of `value(x) + step * band` bands and one straight alpha band.
/// `opaque` files have no transparent pixel.
fn file(bands: u16, opaque: bool) -> (rg_format::CogIndex, Vec<u8>) {
    let mut bytes = vec![0; 16];
    for i in 0..(W * H) as usize {
        let x = i % W as usize;
        for b in 0..bands {
            bytes.extend((value(x) as u16 + 1000 * b).to_le_bytes());
        }
        let alpha = if opaque { 65535 } else { [0, 1, 32768, 65535][x % 4] };
        bytes.extend(u16::to_le_bytes(alpha));
    }
    let ifd = IfdMetaBuilder::new(W, H)
        .tile_size(W, H)
        .bbox([0., 0., f64::from(W), f64::from(H)])
        .sample_type(SampleType::Uint16)
        .bands(bands + 1)
        .extra_samples([vec![0; usize::from(bands) - 1], vec![2]].concat())
        .offsets_and_counts(vec![16], vec![bytes.len() as u32 - 16])
        .build();
    (CogIndexBuilder::from_ifd(ifd).epsg(3857).build(), bytes)
}

/// `files[i]` is source `i`.
struct World {
    engine: Engine,
    files: Vec<Vec<u8>>,
}

type Strips = BTreeMap<(u32, u32), Vec<[u8; 4]>>;

impl World {
    fn new(files: Vec<(rg_format::CogIndex, Vec<u8>)>) -> Self {
        let mut engine = Engine::new(Config::default());
        let mut bytes = Vec::new();
        for (i, (index, file)) in files.into_iter().enumerate() {
            engine.register_source_index(SourceId(i as u32), index);
            bytes.push(file);
        }
        Self {
            engine,
            files: bytes,
        }
    }

    /// Pixels of every emitted strip by `(tile, first row)`. Windows are tile zero.
    fn finish(&mut self) -> (Strips, QueryStats) {
        let mut strips = Strips::new();
        for _ in 0..500 {
            match self.engine.poll(WorkBudget::UNLIMITED) {
                Action::Fetch {
                    id,
                    source,
                    offset,
                    len,
                    ..
                } => {
                    let meta = ResponseMeta {
                        status: 206,
                        content_range_start: Some(offset),
                        content_range_end_inclusive: Some(offset + len - 1),
                        content_length: Some(len),
                        complete_length: None,
                        validator: None,
                    };
                    self.engine.response_begin(id, &meta).unwrap();
                    let body = &self.files[source.0 as usize][offset as usize..][..len as usize];
                    self.engine.ingest_bytes(id, body).unwrap();
                    self.engine.fetch_end(id, Ok(()));
                }
                Action::Emit {
                    rect, data, token, ..
                } => {
                    strips.insert((0, rect.y0), data.as_chunks::<4>().0.to_vec());
                    self.engine.release(token);
                }
                Action::Done { stats, .. } => {
                    self.engine.assert_arena_accounting();
                    return (strips, stats);
                }
                a @ Action::Failed { .. } => panic!("{a:?}"),
                _ => (),
            }
        }
        panic!("query stalled")
    }
}

fn band(source: u32, band: u16) -> InputBinding {
    InputBinding::fixed(SourceId(source), 0, band)
}

fn compile(e: &Expr) -> Program {
    Program::compile(e).unwrap()
}

fn f32s(pixels: &[[u8; 4]]) -> Vec<Option<f32>> {
    let some = |p: &[u8; 4]| Some(f32::from_le_bytes(*p)).filter(|v| !v.is_nan());
    pixels.iter().map(some).collect()
}

/// The image as a plain window, or through the warp at one source pixel per output pixel.
fn window(
    inputs: Vec<InputBinding>,
    program: Program,
    format: PixelFormat,
    warped: bool,
) -> QuerySpec {
    QuerySpec {
        inputs,
        window: Rect::new(0, 0, W, H),
        reproj: warped.then(|| ReprojTarget {
            dst_crs: CrsModel::WEB_MERCATOR,
            dst_pixel_to_crs: Affine2D {
                a: 1.,
                b: 0.,
                c: 0.,
                d: 0.,
                e: -1.,
                f: f64::from(H),
            },
            width: W,
            height: H,
            patch_size: 512,
            resample_halo: 1,
        }),
        resample: ResampleMode::Bilinear,
        program,
        output: OutputSpec {
            format,
            ramp: None,
            histogram: Some((-10., 400., 41)),
        },
    }
}

/// `x` is transparent where `y`, from an opaque file, is not.
#[test]
fn an_input_the_expression_never_reads_hides_nothing() {
    let inputs = || vec![band(0, 0), band(1, 0)];
    let y = || compile(&Expr::band(1));
    for warped in [false, true] {
        let mut world = World::new(vec![file(1, false), file(1, true)]);
        let spec = window(inputs(), y(), PixelFormat::F32, warped);
        world.engine.submit(spec);
        let (strips, stats) = world.finish();
        let pixels = strips.into_values().flatten().collect::<Vec<_>>();
        let all: Vec<_> = (0..(W * H) as usize)
            .map(|i| Some(value(i % W as usize)))
            .collect();
        assert_eq!(f32s(&pixels), all, "warped {warped}");
        assert_eq!(stats.histogram.unwrap().valid_count, AREA as u64);
        let hit = world.engine.inspect_point_3857(0.5, 0.5).unwrap();
        assert_eq!((hit.valid, hit.value), (true, 10.));

        let spec = window(inputs(), y(), PixelFormat::Rgba8, warped);
        world.engine.submit_rgb(
            spec.inputs,
            spec.window,
            spec.reproj,
            spec.resample,
            [y(), y(), y()],
            RgbStretch::uniform(0., 10., 1.),
        );
        let (strips, _) = world.finish();
        assert!(strips.into_values().flatten().all(|p| p == [255; 4]));
        let hit = world.engine.inspect_point_3857(0.5, 0.5).unwrap();
        assert_eq!((hit.valid, hit.rgba), (true, Some([255; 4])));

        // One channel that reads `x` hides the pixel.
        let spec = window(inputs(), y(), PixelFormat::Rgba8, warped);
        world.engine.submit_rgb(
            spec.inputs,
            spec.window,
            spec.reproj,
            spec.resample,
            [y(), compile(&Expr::band(0)), y()],
            RgbStretch::uniform(0., 10., 1.),
        );
        let (strips, _) = world.finish();
        let pixels = strips.into_values().flatten().collect::<Vec<_>>();
        assert_eq!((pixels[0], pixels[3]), ([0; 4], [255; 4]), "warped {warped}");
    }
}
