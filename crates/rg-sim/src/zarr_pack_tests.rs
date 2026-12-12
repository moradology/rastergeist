//! A packed multiscale hierarchy exercises the public session boundary including
//! URL signing, page ordering, validator scope and exact HTTP byte ranges.
use super::*;
use rg_core::FragToken;
use rg_exec::{InstallStatus, PackTrust};
use rg_format::pack::{PackEntry, encode_pack};
use rg_session::{Cmd, Event, Payload, Reply, Session, SessionConfig, Submit};
use serde_json::json;

const BASE: &str = "https://example.test/season.zarr";

struct Hierarchy {
    objects: BTreeMap<String, Vec<u8>>,
    index_offsets: BTreeMap<String, u64>,
    entries: Vec<PackEntry>,
}

fn tag(key: &str) -> String {
    format!("\"revision-{key}\"")
}

impl Hierarchy {
    fn new() -> Self {
        let mut h = Self {
            objects: BTreeMap::new(),
            index_offsets: BTreeMap::new(),
            entries: vec![],
        };
        let group = json!({"zarr_format":3,"node_type":"group","attributes":{
            "bounds":[0.,0.,8.,2.],"proj:epsg":3857,
            "multiscales":[{"datasets":[{"path":"fine"},{"path":"coarse"}]}]}});
        h.metadata("zarr.json", group);
        for (level, name, height, width) in [(0, "fine", 2, 8), (1, "coarse", 1, 4)] {
            let array = json!({"zarr_format":3,"node_type":"array","dimension_names":["y","x"],
                "shape":[height,width],"data_type":"uint8","fill_value":0,
                "chunk_key_encoding":{"name":"default"},"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,4]}},
                "codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[1,2],"codecs":[{"name":"bytes"}],
                    "index_codecs":[{"name":"bytes"}],"index_location":"end"}}]});
            h.metadata(&format!("{name}/zarr.json"), array);
            for row in 0..height {
                for col in 0..width / 4 {
                    let key = format!("{name}/c/{row}/{col}");
                    let pad = 1 + row * 3 + col + level * 8;
                    let mut data = vec![0xff; pad];
                    let mut index = Vec::new();
                    for x in 0..2 {
                        index.extend((data.len() as u64).to_le_bytes());
                        index.extend(2u64.to_le_bytes());
                        for i in 0..2 {
                            data.push((23 + level * 31 + row * 8 + col * 4 + x * 2 + i) as u8);
                        }
                    }
                    let off = data.len() as u64;
                    data.extend(&index);
                    h.entries.push(PackEntry::shard_index(
                        format!("{BASE}/{key}"),
                        data.len() as u64,
                        off,
                        index,
                    ));
                    h.index_offsets.insert(key.clone(), off);
                    h.objects.insert(key, data);
                }
            }
        }
        for entry in &mut h.entries {
            let key = entry
                .url
                .strip_prefix(BASE)
                .unwrap()
                .trim_start_matches('/');
            entry.validator = tag(key);
            entry.validator_kind = 1;
        }
        h
    }
    fn metadata(&mut self, key: &str, value: serde_json::Value) {
        let bytes = value.to_string().into_bytes();
        self.entries.push(PackEntry::zarr_metadata(
            format!("{BASE}/{key}"),
            key.into(),
            bytes.clone(),
        ));
        self.objects.insert(key.to_owned(), bytes);
    }
}

#[derive(Default)]
struct Render {
    pixels: Vec<u8>,
    metadata_gets: usize,
    pixel_gets: usize,
    shard_heads: usize,
    missing_shards: u64,
}

fn run(h: &Hierarchy, packed: bool, ifd: u16) -> Render {
    let mut s = Session::new(SessionConfig::default());
    if packed {
        // One entry per page. The sorted group entry follows its child arrays.
        let bytes = encode_pack(&h.entries, 1, false).unwrap();
        assert_eq!(
            s.command(Cmd::InstallHeaderPack {
                bytes,
                trust: PackTrust::Verified
            }),
            vec![Event::PackInstalled {
                entries: vec![InstallStatus::Installed; h.entries.len()]
            }]
        );
    }
    let resolved = s.command(Cmd::ResolveSource {
        url: format!("{BASE}/zarr.json?sig=one"),
        revision: "asset-rev".into(),
    });
    let [Event::Reply(Reply::Source(id))] = resolved.as_slice() else {
        panic!("resolve failed: {resolved:?}")
    };
    let (w, height) = if ifd == 0 { (8, 2) } else { (4, 1) };
    s.command(Cmd::Submit(Submit::SingleBand {
        source: id.0,
        ifd: ifd.into(),
        band: 0,
        window: [0, 0, w, height],
        vmin: 0.,
        vmax: 128.,
        ramp: 0,
    }));
    let mut output = Render {
        pixels: vec![0; w as usize * height as usize * 4],
        ..Default::default()
    };
    for _ in 0..200 {
        let record = s.poll(WorkBudget::UNLIMITED);
        match record.payload {
            Payload::Fetch {
                id,
                source,
                offset,
                len,
                ..
            } => {
                let resolved = s.command(Cmd::SourceUrl(SourceId(source)));
                let [Event::Reply(Reply::Url(Some(url)))] = resolved.as_slice() else {
                    panic!("url missing")
                };
                let key = url
                    .strip_prefix(&format!("{BASE}/"))
                    .unwrap()
                    .strip_suffix("?sig=one")
                    .unwrap();
                let fetch = FetchId(id);
                let Some(bytes) = h.objects.get(key) else {
                    let response = ResponseMeta {
                        status: 404,
                        content_range_start: None,
                        content_range_end_inclusive: None,
                        content_length: Some(0),
                        complete_length: None,
                        validator: None,
                    };
                    assert_eq!(
                        s.command(Cmd::ResponseHeaders {
                            fetch,
                            meta: response
                        }),
                        []
                    );
                    s.command(Cmd::FetchEnd { fetch, ok: true });
                    continue;
                };
                let size = bytes.len() as u64;
                let end = (offset + len).min(size);
                let head = len == 0;
                if head {
                    output.shard_heads += usize::from(!key.ends_with("zarr.json"));
                } else if key.ends_with("zarr.json") || Some(&offset) == h.index_offsets.get(key) {
                    output.metadata_gets += 1;
                } else {
                    assert!(end <= h.index_offsets[key]);
                    output.pixel_gets += 1;
                }
                let response = ResponseMeta {
                    status: if head { 200 } else { 206 },
                    content_range_start: (!head).then_some(offset),
                    content_range_end_inclusive: (!head).then(|| end - 1),
                    content_length: Some(if head { size } else { end - offset }),
                    complete_length: Some(size),
                    validator: Some(tag(key)),
                };
                assert_eq!(
                    s.command(Cmd::ResponseHeaders {
                        fetch,
                        meta: response
                    }),
                    []
                );
                if !head {
                    s.ingest_bytes(fetch, &bytes[offset as usize..end as usize])
                        .unwrap();
                }
                assert_eq!(s.command(Cmd::FetchEnd { fetch, ok: true }), []);
            }
            Payload::Emit { rect, token, .. } => {
                let raw = s.fragment(FragToken(token)).unwrap();
                let [x, y, rw, _] = rect;
                for (i, row) in raw.chunks_exact(rw as usize * 4).enumerate() {
                    let start = ((y as usize + i) * w as usize + x as usize) * 4;
                    output.pixels[start..start + row.len()].copy_from_slice(row);
                }
                s.command(Cmd::ReleaseFrag(FragToken(token)));
            }
            Payload::Done(_) => {
                let run = s.run(rg_core::QueryId(record.query)).unwrap();
                let rg_session::RunState::Finished(rg_session::RunOutcome::Done(stats)) =
                    &run.state
                else {
                    panic!("expected completed query")
                };
                output.missing_shards = stats.missing_shards;
                return output;
            }
            Payload::None | Payload::CancelFetch { .. } => {}
            other => panic!("unexpected session action {other:?}"),
        }
    }
    panic!("session stalled")
}

#[test]
fn multiscales_header_pack_reads_only_pixels_on_both_levels() {
    let hierarchy = Hierarchy::new();
    for ifd in [0, 1] {
        let live = run(&hierarchy, false, ifd);
        let packed = run(&hierarchy, true, ifd);
        assert!(live.metadata_gets >= 4 && live.pixel_gets > 0);
        assert_eq!((packed.metadata_gets, packed.shard_heads), (0, 0));
        assert_eq!(packed.pixel_gets, live.pixel_gets);
        assert_eq!(packed.pixels, live.pixels);
        assert!(
            packed
                .pixels
                .chunks_exact(4)
                .any(|v| v != &packed.pixels[..4])
        );
    }
}

#[test]
fn stale_packed_shard_reloads_its_index_before_exposing_changed_pixels() {
    let mut h = Hierarchy::new();
    let stale = h
        .entries
        .iter_mut()
        .find(|e| e.url.ends_with("/coarse/c/0/0"))
        .unwrap();
    stale.validator = "\"old\"".into();
    // The old index addresses a padding run within the live object's extent.
    // Merely accepting the new ETag would decode different pixel values.
    stale.chunks[0].1[..8].copy_from_slice(&0u64.to_le_bytes());
    let expected = run(&h, false, 1);
    let packed = run(&h, true, 1);
    assert!(packed.metadata_gets >= 1);
    assert_eq!(packed.pixels, expected.pixels);
}

#[test]
fn packed_shard_deleted_after_pack_creation_fills_and_counts_once() {
    let mut h = Hierarchy::new();
    let present = run(&h, false, 0);
    h.objects.remove("fine/c/0/0").unwrap();
    let expected = run(&h, false, 0);
    let packed = run(&h, true, 0);
    assert_ne!(expected.pixels, present.pixels);
    assert_eq!(expected.missing_shards, 1);
    assert_eq!(packed.missing_shards, 1);
    assert_eq!(packed.pixels, expected.pixels);
}
