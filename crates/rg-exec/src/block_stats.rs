//! Bind sidecar records to the physical block, decoder, runtime nodata, and image extent.
use crate::sources::SourceTable;
use rg_core::BlockKey;
use rg_expr::AbsVal;
use rg_format::stats::{Record, StatsView, decoder_fingerprint};
use rg_kernel::CoarseSketch;
use rg_plan::BlockStats;

pub(super) struct StatsInputs<'a> {
    pub sources: &'a SourceTable,
    pub external_jpeg: bool,
}

fn same_nodata(a: Option<f64>, b: Option<f64>) -> bool {
    a == b || a.zip(b).is_some_and(|(a, b)| a.is_nan() && b.is_nan())
}

impl StatsInputs<'_> {
    fn record(
        &self,
        key: BlockKey,
        plane: u32,
        provisional: bool,
    ) -> Option<(StatsView<'_>, Record<'_>)> {
        let table = if provisional {
            self.sources.provisional_stats(key.source)?
        } else {
            self.sources.stats(key.source)?
        };
        let view = table.view();
        let ifd = self
            .sources
            .index(key.source)?
            .ifds
            .get(usize::from(key.ifd))?;
        let record = view.record(
            usize::from(key.ifd),
            key.block_idx,
            u16::try_from(plane).ok()?,
        )?;
        let level = view.level(usize::from(key.ifd))?;
        let planes = if ifd.planar_config == cogzilla_codec::PlanarConfig::Chunky {
            ifd.samples_per_pixel
        } else {
            1
        };
        // RGBS describes decoded sample planes. A separate validity IFD has no record here.
        if ifd.mask_ifd.is_some()
            || view.planes_per_block != planes
            || (
                level.width,
                level.height,
                level.blocks_across,
                level.blocks_down,
            ) != (ifd.width, ifd.height, ifd.tiles_across, ifd.tiles_down)
            || u64::from(level.n_records) != ifd.tile_offsets.len() as u64 * u64::from(planes)
            || view.sample_type != ifd.sample_type
            || u64::from(record.total_count) != self.in_image_pixels(key)?
            || record.valid_count.checked_add(record.sentinel_count)? != record.total_count
        {
            return None;
        }
        Some((view, record))
    }
}

impl BlockStats for StatsInputs<'_> {
    fn abs(&self, key: BlockKey, plane: u32, nodata: Option<f64>) -> Option<AbsVal> {
        // Reserve overview records for approximate stretch. Only full-resolution
        // decoded samples may supply the bounds of a pruning proof.
        if key.ifd != 0 {
            return None;
        }
        let (view, r) = self.record(key, plane, false)?;
        let ifd = self
            .sources
            .index(key.source)?
            .ifds
            .get(usize::from(key.ifd))?;
        let jpeg = ifd.compression == rg_format::TiffCompression::Jpeg;
        if (jpeg || view.lossy)
            && (view.fingerprint != decoder_fingerprint() || (jpeg && self.external_jpeg))
        {
            return None;
        }
        Some(rg_kernel::reconcile_nodata(
            view.sample_type,
            r.min,
            r.max,
            r.valid_count,
            r.total_count,
            r.sentinel_count,
            r.has_valid_nan,
            view.nodata,
            nodata,
        ))
    }

    fn sketch(&self, key: BlockKey, plane: u32, nodata: Option<f64>) -> Option<CoarseSketch> {
        let (view, record) = self.record(key, plane, true)?;
        // A wider interval can absorb a changed sentinel, but a distribution cannot
        // remove an unknown number of newly invalid samples.
        if !same_nodata(view.nodata, nodata) {
            return None;
        }
        CoarseSketch::decode(view.sketch_bits, record.sketch?)
    }

    fn program_sketch(
        &self,
        words: &[u32],
        bindings: &[(u8, BlockKey, u16)],
    ) -> Option<CoarseSketch> {
        let &(_, key, _) = bindings.first()?;
        let cog = self.sources.index(key.source)?;
        let ifd = cog.ifds.get(usize::from(key.ifd))?;
        let view = self.sources.provisional_stats(key.source)?.view();
        if !same_nodata(
            view.nodata,
            cog.nodata_f64.or_else(|| cog.nodata.map(f64::from)),
        ) {
            return None;
        }
        let tiles = u64::from(ifd.tiles_across) * u64::from(ifd.tiles_down);
        let spatial = u64::from(key.block_idx).checked_rem(tiles)? as u32;
        let mut bands = Vec::with_capacity(bindings.len());
        for (i, &(slot, block, plane)) in bindings.iter().enumerate() {
            if usize::from(slot) != i
                || block.source != key.source
                || block.ifd != key.ifd
                || u64::from(block.block_idx) % tiles != u64::from(spatial)
            {
                return None;
            }
            self.record(block, plane.into(), true)?;
            bands.push(
                if ifd.planar_config == cogzilla_codec::PlanarConfig::Planar {
                    u16::try_from(u64::from(block.block_idx) / tiles).ok()?
                } else {
                    plane
                },
            );
        }
        CoarseSketch::decode(
            view.sketch_bits,
            view.program_sketch(words, &bands, key.ifd, spatial)?,
        )
    }

    fn in_image_pixels(&self, key: BlockKey) -> Option<u64> {
        let ifd = self
            .sources
            .index(key.source)?
            .ifds
            .get(usize::from(key.ifd))?;
        let across = u64::from(ifd.tiles_across);
        let tiles = across * u64::from(ifd.tiles_down);
        let idx = u64::from(key.block_idx).checked_rem(tiles)?;
        let x = idx % across * u64::from(ifd.tile_width);
        let y = idx / across * u64::from(ifd.tile_height);
        let width = u64::from(ifd.width)
            .checked_sub(x)?
            .min(ifd.tile_width.into());
        let height = u64::from(ifd.height)
            .checked_sub(y)?
            .min(ifd.tile_height.into());
        Some(width * height)
    }
}
