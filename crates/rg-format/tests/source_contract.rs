#![cfg(feature = "test-util")]
use rg_format::{
    BlockAddress, BlockSpec, ObjectId, PlanarConfig, SourceIndex, TileLocation,
    fixture::{CogIndexBuilder, IfdMetaBuilder},
    tile_block_index,
};

#[test]
fn tiff_lookup_matches_tile_block_index() {
    for layout in [PlanarConfig::Chunky, PlanarConfig::Planar] {
        let make = |w, h, tw, th, stripped| {
            let mut d = IfdMetaBuilder::new(w, h)
                .tile_size(tw, th)
                .bands(3)
                .planar(layout)
                .build();
            d.is_stripped = stripped;
            d.tile_byte_counts[1] = 0;
            d
        };
        let cog =
            CogIndexBuilder::from_ifds(vec![make(11, 9, 4, 4, false), make(6, 5, 6, 2, true)])
                .nodata(17.)
                .build();
        let source = SourceIndex::Tiff(cog.clone());
        for (l, d) in cog.ifds.iter().enumerate() {
            let l = l as u16;
            assert!(std::ptr::eq(source.level(l).unwrap(), &d.level));
            for y in 0..d.tiles_down {
                for x in 0..d.tiles_across {
                    for b in 0..3 {
                        let (idx, address) = tile_block_index(d, x, y, b).unwrap();
                        let loc = source.locate(l, x, y, b).unwrap();
                        assert_eq!(loc.block_idx, idx);
                        assert_eq!(
                            loc.band_offset,
                            if layout == PlanarConfig::Chunky { b } else { 0 }
                        );
                        assert_eq!(
                            loc.address,
                            match address {
                                TileLocation::Sparse => BlockAddress::Sparse,
                                TileLocation::Data { offset, len } => BlockAddress::Range {
                                    object: ObjectId::ROOT,
                                    offset,
                                    len
                                },
                            }
                        );
                        assert_eq!(loc.spec, BlockSpec::from_ifd(d, idx, Some(17.)));
                        if l == 1 && y == 2 {
                            assert_eq!(loc.spec.height, 1)
                        }
                    }
                }
            }
            assert!(source.locate(l, 0, 0, 3).is_none());
            assert!(source.locate(l, d.tiles_across, 0, 0).is_none());
        }
    }
}

#[test]
fn indexed_directories_reject_invalid_extents_and_mask_collisions() {
    use rg_format::{Directory, EdgeBlocks, IndexedRaster};
    let d = IfdMetaBuilder::new(1, 1).build();
    let spec = BlockSpec::from_ifd(&d, 0, None);
    let open = |width, dir| IndexedRaster::new(width, 1, spec, EdgeBlocks::Padded, None, dir);
    assert!(
        open(
            1,
            Directory::Regular {
                offset: u64::MAX,
                stride: 1
            }
        )
        .is_none()
    );
    assert!(
        open(
            (1 << 31) + 1,
            Directory::Regular {
                offset: 0,
                stride: 1
            }
        )
        .is_none()
    );
    for address in [
        BlockAddress::Range {
            object: ObjectId::ROOT,
            offset: u64::MAX,
            len: 1,
        },
        BlockAddress::Fill { value: 256. },
    ] {
        assert!(
            open(
                1,
                Directory::Pages {
                    page_size: 1,
                    pages: vec![Box::new([address])]
                }
            )
            .is_none()
        );
    }
}
