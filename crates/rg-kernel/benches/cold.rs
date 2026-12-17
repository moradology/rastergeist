//! Native: `cargo bench -p rg-kernel --bench cold`
//! SIMD128 (mode numbers follow the native output order, starting at zero):
//! ```sh
//! cargo build -p rg-kernel --bench cold --profile wasm-release --target wasm32-unknown-unknown
//! node -e '
//! const bytes = require("fs").readFileSync(process.argv[1]);
//! const {run} = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
//! run(3);
//! for (let mode = 0; mode < 8; mode++) {
//!   console.time(String(mode)); run(mode); console.timeEnd(String(mode));
//! }' "$(find target/wasm32-unknown-unknown/wasm-release -name 'cold-*.wasm' | head -1)"
//! ```
//! Each run starts with empty analytics. Source generation is outside the timer.
//! The eval+pack control retains the same strip setup and clip arithmetic.
use rg_core::{ByteOrder, LANES, SampleType};
use rg_expr::{Expr, Program};
use rg_kernel::{DdSketch, Frame, Histogram, HistogramStrip, RowView};
use std::{hint::black_box, sync::OnceLock};

const WIDTH: usize = 512;
const ROWS: usize = 16;

// Cycle through 64 distinct source strips. Spatially varying vegetation, water,
// low contrast and nodata exercise both signs and near-zero ratios.
fn source() -> &'static [u8] {
    static DATA: OnceLock<Vec<u8>> = OnceLock::new();
    DATA.get_or_init(|| {
        let mut seed = 17u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 23) as u16
        };
        let mut data = Vec::new();
        for scene in 0..64 {
            for _ in 0..ROWS {
                for band in [0, 1] {
                    for x in 0..WIDTH {
                        let base = match (scene + x / 128) % 4 {
                            0 => [1250, 850],
                            1 => [1800, 1950],
                            _ => [1100, 3600],
                        };
                        let v = if noise() == 0 {
                            0
                        } else {
                            base[band] + noise()
                        };
                        data.extend(v.to_le_bytes());
                    }
                }
            }
        }
        data
    })
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub fn run(mode: u32) -> u64 {
    let data = source();
    let ndvi = Expr::norm_diff(Expr::band(1), Expr::band(0));
    let expr = match mode {
        5 => Expr::band_scaled(0, 0.0001, -1000.),
        6 => Expr::sqrt(Expr::abs(ndvi)),
        _ => ndvi,
    };
    let program = Program::compile(&expr).unwrap();
    let fused = (mode == 7).then(|| rg_kernel::R32uiPlan::compile(&program).unwrap());
    let mut row_out = [0; WIDTH * 4];
    let mut frame = Frame::new();
    let mut out = [0; LANES * 4];
    let bins = mode == 1 || mode >= 3;
    let sketch = mode >= 2;
    let histogram = || Histogram::new(-1., 1., 128);
    let mut total = DdSketch::new();
    let mut counts = histogram();
    let mut pixels = 0;
    for scene in 0..64 {
        for tile in 0..4 {
            let mut merged = DdSketch::new();
            let mut fixed = histogram();
            for strip in 0..WIDTH / ROWS {
                let mut s = DdSketch::new();
                let mut h = histogram();
                let mut writer = if sketch {
                    HistogramStrip::with_sketch(&mut s, bins.then_some(&mut h))
                } else {
                    HistogramStrip::new(&mut h)
                };
                for y in 0..ROWS {
                    let row = ((scene + strip) % 64 * ROWS + y) * WIDTH * 4;
                    let views = [0, 1].map(|b| RowView::Raw {
                        bytes: &data[row + b * WIDTH * 2..][..WIDTH * 2],
                        sample_type: SampleType::Uint16,
                        nodata: Some(0.),
                        byte_order: ByteOrder::Little,
                        samples_per_pixel: 1,
                        band_offset: 0,
                    });
                    let edge = (strip * ROWS + y + scene) % 128;
                    let (lo, hi) = match tile {
                        0 => (0, WIDTH),
                        1 => (edge, WIDTH - 64),
                        2 => (0, 160 + edge),
                        _ => (300 - edge, WIDTH),
                    };
                    if let Some(plan) = &fused {
                        assert_eq!(
                            plan.write_row(&views, 0, &mut row_out),
                            rg_kernel::WriteRowOutcome::Written
                        );
                        black_box(&row_out);
                        writer.accumulate_r32ui_bytes(&row_out[lo * 4..hi * 4]);
                        pixels += (hi - lo) as u64;
                        continue;
                    }
                    for x in (0..WIDTH).step_by(LANES) {
                        let reg = frame.eval_chunk(&program, &views, x, LANES).unwrap();
                        frame.pack_r32ui(reg, LANES, &mut out);
                        black_box(&out);
                        let start = lo.saturating_sub(x);
                        let end = hi.saturating_sub(x).min(LANES);
                        if start < end {
                            pixels += (end - start) as u64;
                            if mode != 0 {
                                writer.accumulate(&frame, reg, start, end);
                            }
                        }
                    }
                }
                writer.finish();
                if mode == 4 {
                    black_box((&s, &h));
                } else {
                    if sketch {
                        merged.merge(&s);
                    }
                    if bins {
                        fixed.merge(&h);
                    }
                }
            }
            total.merge(&merged);
            counts.merge(&fixed);
        }
    }
    if bins && sketch && mode != 4 {
        assert_eq!(total.valid_count(), counts.valid_count);
        assert_eq!(total.invalid_count(), counts.invalid_count);
        assert_eq!(counts.valid_count + counts.invalid_count, pixels);
        assert_eq!(counts.bins.iter().sum::<u64>(), counts.valid_count);
    }
    black_box((total, counts));
    pixels
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    for (mode, name) in [
        "eval+pack",
        "+bins",
        "+sketch",
        "+both",
        "+both without merges",
        "linear +both",
        "sqrt(abs(NDVI)) +both",
        "fused NDVI +both",
    ]
    .iter()
    .enumerate()
    {
        source();
        let start = std::time::Instant::now();
        let n = run(mode as u32);
        println!("{name}: {:?} ({n} visible pixels)", start.elapsed());
    }
}
#[cfg(target_arch = "wasm32")]
fn main() {}
