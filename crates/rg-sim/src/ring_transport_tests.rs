//! A four-scene raw stack exceeds this arena with whole destinations. On a
//! multiplexed connection readers have to park. With a single connection no
//! parked stream may prevent the other three contributors reaching the band.
use super::*;
use cogzilla_tiff::{Compression as TiffCompression, Predictor as TiffPredictor};
use rg_exec::{Camera3857, CompositeOp, Config, MosaicScene, Transport};
use rg_expr::{Expr, Program};
use rg_plan::InputBinding;

fn run(
    side: u32,
    index: rg_format::CogIndex,
    bytes: Vec<u8>,
    streams: usize,
    budget: usize,
    expected: impl Fn(u32, u32) -> f32,
) -> QueryStats {
    let mut engine = Engine::new(Config {
        arena_bytes: budget,
        streaming_band_rows: 4,
        max_inflight_fetches: streams,
        ..Default::default()
    });
    let mut net = SimNet::new(9, 4000, 31000);
    let scenes = (0..4)
        .map(|i| {
            let id = SourceId(i);
            engine.register_source_index(id, index.clone());
            engine.set_transport(
                id,
                1,
                if streams == 1 {
                    Transport::Http1 { connections: 1 }
                } else {
                    Transport::Multiplexed
                },
            );
            net.add_source(id, bytes.clone(), "v1");
            MosaicScene {
                inputs: vec![InputBinding::fixed(id, 0, 0)],
                bounds: None,
            }
        })
        .collect();
    engine.submit_composite(
        scenes,
        Camera3857 {
            width: side,
            height: side,
            bounds: [0., 0., side.into(), side.into()],
        },
        Program::compile(&Expr::band(0)).unwrap(),
        CompositeOp::Median,
        false,
        false,
        None,
    );
    let mut pixels = 0;
    let stats = net
        .drive(&mut engine, |e, action| {
            if let Action::NativeStrip {
                row_start,
                token,
                data,
                ..
            } = action
            {
                for (i, chunk) in data.chunks_exact(4).enumerate() {
                    let want = expected(i as u32 % side, row_start + i as u32 / side);
                    assert_eq!(
                        u32::from_le_bytes(chunk.try_into().unwrap()),
                        rg_core::r32ui::encode(want)
                    );
                    pixels += 1;
                }
                e.release(token);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(pixels, side * side);
    assert!(engine.arena_peak() <= budget);
    assert_eq!(stats.blocks_fetched, 4);
    assert_eq!(stats.min_sim.unwrap().predicted_refetches, 0);
    assert_eq!(
        stats.issued_block_bytes,
        stats.min_sim.unwrap().total_compressed_bytes
    );
    stats
}

#[test]
fn saturated_rings_resume_on_multiplexed_and_single_connection_transports() {
    let side = 256;
    let bytes = super::early_stop_tests::cog_file(
        side,
        side,
        side,
        TiffCompression::None,
        TiffPredictor::None,
    );
    let index = rg_format::parse_cog(&bytes).unwrap();
    for streams in [4, 1] {
        let stats = run(
            side,
            index.clone(),
            bytes.clone(),
            streams,
            176 << 10,
            |x, y| f32::from(super::early_stop_tests::pixel(x, y)),
        );
        assert_eq!(stats.http_block_fetches, if streams == 4 { 4 } else { 32 });
    }
}

#[test]
fn bounded_zstd_frame_prefix_is_used_for_planning_and_decode() {
    let side = 512;
    let bytes = super::early_stop_tests::cog_file(
        side,
        side,
        side,
        TiffCompression::Deflate,
        TiffPredictor::None,
    );
    let mut index = rg_format::parse_cog(&bytes).unwrap();
    let ifd = &mut std::sync::Arc::make_mut(&mut index.ifds)[0];
    // Standard non-single-segment frame, 1 KiB Window_Descriptor, RLE blocks.
    let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0x80, 0, 0, 0, 8, 0];
    for i in 0..512 {
        let header = (1024u32 << 3) | 2 | u32::from(i == 511);
        frame.extend_from_slice(&header.to_le_bytes()[..3]);
        frame.push(1);
    }
    ifd.compression = rg_format::TiffCompression::Zstd;
    ifd.tile_offsets[0] = 32;
    ifd.tile_byte_counts[0] = frame.len() as u32;
    let mut file = vec![0; 32];
    file.extend(frame);
    let stats = run(side, index, file, 4, 600 << 10, |_, _| 257.);
    assert_eq!(stats.http_block_fetches, 8);
    assert_eq!(stats.bytes_ingested_blocks, stats.issued_block_bytes);
}
