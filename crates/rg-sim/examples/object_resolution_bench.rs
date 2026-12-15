//! Compare cold and repeated windows on a deterministic multiplexed connection.
//! Times are simulated transport time. The page reader retains one directory byte.
use rg_core::{FetchMode, ObjectId, ObjectUri, PixelFormat, ReadRequest, Rect, SourceId};
use rg_exec::{Action, Config, Engine, OutputSpec, QuerySpec};
use rg_expr::{Expr, Program};
use rg_format::{
    BlockAddress, Directory, DirectoryReader, EdgeBlocks, FormatError, IndexedRaster, PageId,
    PayloadId, SourceIndex,
    fixture::{CogIndexBuilder, IfdMetaBuilder},
};
use rg_kernel::ResampleMode;
use rg_plan::InputBinding;
use rg_sim::timed::{Profile, TimedNet};
use std::sync::{Arc, OnceLock};

const ID: SourceId = SourceId(1);
const PAGE: ObjectId = ObjectId(9);

#[derive(Debug, Default)]
struct Reader {
    mixed: bool,
    page: OnceLock<u8>,
}
impl DirectoryReader for Reader {
    fn page(&self, _: u32) -> PageId {
        PageId(0)
    }
    fn request(&self, _: PageId) -> Result<Option<ReadRequest>, FormatError> {
        Ok(self.page.get().is_none().then_some(ReadRequest {
            object: PAGE,
            mode: FetchMode::Range,
            offset: 0,
            len: 1,
        }))
    }
    fn resolve(
        &self,
        _: PageId,
        blocks: &[u32],
        bytes: &[u8],
    ) -> Result<Vec<BlockAddress>, FormatError> {
        let n = *self.page.get_or_init(|| bytes[0]);
        assert_eq!(n, 8);
        Ok(blocks
            .iter()
            .map(|&i| match (self.mixed, i) {
                (true, 1) => BlockAddress::Whole {
                    object: ObjectId(2),
                    max_bytes: 4,
                },
                (true, 2) => BlockAddress::Inline {
                    payload: PayloadId(0),
                },
                (true, 3) => BlockAddress::Fill { value: 42. },
                _ => BlockAddress::Range {
                    object: ObjectId(1 + i % 8),
                    offset: u64::from(i / 8) * 4,
                    len: 4,
                },
            })
            .collect())
    }
    fn object_uri(&self, id: ObjectId) -> Option<ObjectUri> {
        Some(ObjectUri::FileRelative(id.0.to_string()))
    }
    fn payload(&self, _: PayloadId) -> Option<Arc<[u8]>> {
        Some(Arc::from([42; 4]))
    }
    fn retained_meta_bytes(&self) -> usize {
        usize::from(self.page.get().is_some())
    }
}

fn main() {
    for (name, side, visible) in [
        ("cog", 0, 64),
        ("eight", 16, 16),
        ("million", 1000, 4),
        ("mixed", 2, 2),
    ] {
        let mut e = Engine::new(Config {
            compressed_bytes: 0,
            ..Config::default()
        });
        let mut net = TimedNet::new(53);
        net.add_source(
            &mut e,
            ID,
            1,
            Profile::P2,
            include_bytes!("../../../js/demo/fixtures/seam_3857.tif")
                .as_slice()
                .into(),
            "root",
        );
        let index = if side == 0 {
            None
        } else {
            let ifd = IfdMetaBuilder::new(2, 2)
                .tile_size(2, 2)
                .offsets_and_counts(vec![0], vec![4])
                .build();
            let template: SourceIndex = CogIndexBuilder::from_ifd(ifd).epsg(3857).build().into();
            let reader = Arc::new(Reader {
                mixed: name == "mixed",
                ..Default::default()
            });
            let raster = IndexedRaster::new(
                side * 2,
                side * 2,
                template.spec(0, 0).unwrap(),
                EdgeBlocks::Padded,
                None,
                Directory::Deferred(reader),
            )
            .unwrap();
            let index = SourceIndex::Indexed(Box::new(raster));
            e.register_index(ID, index.clone());
            net.add_object(ID, PAGE, Arc::from([8]), "page");
            let data: Arc<[u8]> = vec![42; 4 * (side * side).div_ceil(8) as usize].into();
            for i in 1..=8 {
                net.add_object(ID, ObjectId(i), data.clone(), &format!("v{i}"));
            }
            Some(index)
        };
        for pass in ["cold", "warm"] {
            let start = net.requests.len();
            e.set_clock_ms(net.now_ms());
            e.submit(QuerySpec {
                inputs: vec![InputBinding::fixed(ID, 0, 0)],
                window: Rect::new(0, 0, visible * 2, visible * 2),
                reproj: None,
                resample: ResampleMode::Nearest,
                program: Program::compile(&Expr::band(0)).unwrap(),
                output: OutputSpec {
                    format: PixelFormat::F32,
                    ramp: None,
                    histogram: None,
                },
            });
            let mut first = None;
            net.run_until(&mut e, net.now_ms() + 60000., |e, a| match a {
                Action::Emit { token, data, .. } => {
                    if side != 0 {
                        assert!(data.chunks_exact(4).all(|v| v == 42f32.to_le_bytes()));
                    }
                    e.release(token);
                }
                Action::Done { stats, .. } => first = stats.timeline.first_emit_ms,
                _ => panic!("{a:?}"),
            });
            let requests = &net.requests[start..];
            let metadata = requests
                .iter()
                .filter(|r| r.object == PAGE || (side == 0 && r.offset == 0))
                .count();
            let bytes: u64 = requests
                .iter()
                .map(|r| r.delivery.last().map_or(0, |v| v.0))
                .sum();
            let retained = index.as_ref().map_or_else(
                || e.source_cache_usage().1,
                SourceIndex::retained_meta_bytes,
            );
            println!(
                "{name} {pass} requests={} metadata={metadata} bytes={bytes} retained={retained} first_ms={:.3}",
                requests.len(),
                first.unwrap()
            );
        }
    }
}
