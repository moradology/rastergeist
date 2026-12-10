//! Pixelwise program sketches. A sidecar is bound to one TIFF validator, so
//! all inputs here are explicit sample planes of that one object.
use crate::{RangeRead, Result, decode_block};
use cogzilla_codec::PlanarConfig;
use cogzilla_tiff::CogIndex;
use rg_core::LANES;
use rg_expr::Program;
use rg_format::stats::program::ProgramSketches;
use rg_kernel::{CoarseSketch, Frame, RowView, Validity};
use std::collections::BTreeMap;

pub fn index_program(
    source: &mut impl RangeRead,
    cog: &CogIndex,
    size: u64,
    p: u8,
    program: &Program,
    bands: &[u16],
) -> Result<ProgramSketches> {
    if bands.is_empty()
        || bands.len() != usize::from(program.num_inputs())
        || program.outputs().len() != 1
    {
        return Err("binding list must supply each scalar program input".into());
    }
    let mut result = ProgramSketches {
        words: rg_expr::gpu::encode_gpu(program)?.words().to_vec(),
        bands: bands.to_vec(),
        blocks: BTreeMap::new(),
    };
    let mut frame = Frame::new();
    let nodata = cog.nodata_f64.or(cog.nodata.map(f64::from));
    for (level, ifd) in cog.ifds.iter().enumerate() {
        if bands.iter().any(|&b| b >= ifd.samples_per_pixel) {
            return Err("binding outside TIFF samples".into());
        }
        let spatial = ifd
            .tiles_across
            .checked_mul(ifd.tiles_down)
            .ok_or("tile grid overflow")?;
        for tile in 0..spatial {
            let idx = |band: u16| -> Result<u32> {
                if ifd.planar_config == PlanarConfig::Chunky {
                    Ok(tile)
                } else {
                    u32::from(band)
                        .checked_mul(spatial)
                        .and_then(|n| n.checked_add(tile))
                        .ok_or_else(|| "planar block index overflow".into())
                }
            };
            let mut decoded = BTreeMap::new();
            let mut inputs = Vec::new();
            for &band in bands {
                let block = idx(band)?;
                if let std::collections::btree_map::Entry::Vacant(e) = decoded.entry(block) {
                    let start = *ifd
                        .tile_offsets
                        .get(block as usize)
                        .ok_or("missing block offset")?;
                    let len = *ifd
                        .tile_byte_counts
                        .get(block as usize)
                        .ok_or("missing block byte count")?;
                    e.insert(if len == 0 {
                        None
                    } else {
                        Some(decode_block(source, size, ifd, block, nodata, start, len)?)
                    });
                }
                inputs.push((
                    block,
                    if ifd.planar_config == PlanarConfig::Chunky {
                        band
                    } else {
                        0
                    },
                ));
            }
            let x = (tile % ifd.tiles_across)
                .checked_mul(ifd.tile_width)
                .ok_or("tile x overflow")?;
            let y = (tile / ifd.tiles_across)
                .checked_mul(ifd.tile_height)
                .ok_or("tile y overflow")?;
            let width = ifd
                .width
                .checked_sub(x)
                .ok_or("tile x out of bounds")?
                .min(ifd.tile_width) as usize;
            let height = ifd
                .height
                .checked_sub(y)
                .ok_or("tile y out of bounds")?
                .min(ifd.tile_height);
            let mut sketch = CoarseSketch::new(p).ok_or("invalid precision")?;
            for row in 0..height {
                let views: Vec<_> = inputs
                    .iter()
                    .map(|&(block, band_offset)| match &decoded[&block] {
                        None => RowView::Invalid,
                        Some(d) => RowView::Raw {
                            bytes: d.row_bytes(row),
                            sample_type: d.spec.sample_type,
                            byte_order: d.spec.byte_order,
                            samples_per_pixel: d.spec.samples_per_pixel,
                            band_offset,
                            nodata,
                        },
                    })
                    .collect();
                for col in (0..width).step_by(LANES) {
                    let n = LANES.min(width - col);
                    let r = frame.eval_chunk(program, &views, col, n);
                    let valid = frame.validity(r);
                    for (i, &v) in frame.f[r].0[..n].iter().enumerate() {
                        if match valid {
                            Validity::All => true,
                            Validity::None => false,
                            Validity::Mixed(mask) => mask[i] != 0,
                        } {
                            sketch.add(v);
                        }
                    }
                }
            }
            result
                .blocks
                .insert((u16::try_from(level)?, tile), sketch.encode());
        }
    }
    Ok(result)
}
