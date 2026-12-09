//! Bit-exact conformance against buffers produced by the real C-Blosc 1.21.6 encoder
//! (see `tools/gen_vectors.c`), plus malformed-input safety.

use rg_codec_blosc::{Decoder, Error, Header, decode, decode_into, decompressed_len};

pub struct Case {
    pub name: String,
    pub raw: Vec<u8>,
    pub comp: Vec<u8>,
}

fn u32_at(b: &[u8], at: &mut usize) -> usize {
    let v = u32::from_le_bytes(b[*at..*at + 4].try_into().unwrap()) as usize;
    *at += 4;
    v
}

fn load() -> Vec<Case> {
    let b = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/vectors.bin"
    ))
    .unwrap();
    assert_eq!(&b[..8], b"RGBLOSC1");
    let mut at = 8;
    let nds = u32_at(&b, &mut at);
    let mut datasets = Vec::new();
    for _ in 0..nds {
        let n = u32_at(&b, &mut at);
        datasets.push(b[at..at + n].to_vec());
        at += n;
    }
    let ncases = u32_at(&b, &mut at);
    let mut cases = Vec::new();
    for _ in 0..ncases {
        let nl = b[at] as usize;
        let name = String::from_utf8(b[at + 1..at + 1 + nl].to_vec()).unwrap();
        at += 1 + nl;
        let ds = u32_at(&b, &mut at);
        let cl = u32_at(&b, &mut at);
        cases.push(Case {
            name,
            raw: datasets[ds].clone(),
            comp: b[at..at + cl].to_vec(),
        });
        at += cl;
    }
    assert_eq!(at, b.len());
    cases
}

#[test]
fn all_reference_vectors_decode_bit_exact() {
    let cases = load();
    assert_eq!(cases.len(), 285);
    let mut dec = Decoder::new();
    let mut seen = std::collections::BTreeSet::new();
    for c in &cases {
        let h = Header::parse(&c.comp).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        seen.insert((h.flags >> 5, h.flags & 0x17));
        let mut out = vec![0xAA; c.raw.len() + 3];
        let n = dec
            .decode_into(&c.comp, &mut out)
            .unwrap_or_else(|e| panic!("{}: {e}", c.name));
        assert_eq!(n, c.raw.len(), "{}", c.name);
        assert_eq!(&out[..n], &c.raw[..], "{}", c.name);
        assert_eq!(&out[n..], &[0xAA; 3], "{}: wrote past nbytes", c.name);
        assert_eq!(decode(&c.comp, usize::MAX).unwrap(), c.raw, "{}", c.name);
    }
    // Every codec x filter x split combination is really exercised (not silently MEMCPYED).
    for codec in [0u8, 1, 3, 4] {
        for filt in [0u8, 1, 4, 0x10, 0x11, 0x14] {
            assert!(
                seen.contains(&(codec, filt)),
                "missing codec {codec} flags {filt:#x}"
            );
        }
    }
    assert!(seen.iter().any(|&(_, f)| f & 2 != 0), "no MEMCPYED vector");
}

#[test]
fn bitshuffle_tail_vectors_cover_non_multiple_of_8_blocks() {
    // signal4501 / blocksize 2048 (non-split): the leftover block has 405 bytes -> 202
    // elems for ts=2, not a multiple of 8, so C-Blosc stores it un-bitshuffled; ts=3 full
    // blocks hold 682 elems (not a multiple of 8 either) and ts=8 blocks hold 256.
    let cases = load();
    let tails: Vec<_> = cases
        .iter()
        .filter(|c| {
            c.name.starts_with("signal4501/")
                && c.name.contains("/s2/")
                && c.name.contains("/nosplit/")
        })
        .collect();
    assert_eq!(tails.len(), 25);
    for c in tails {
        let h = Header::parse(&c.comp).unwrap();
        assert_eq!((h.flags & 0x17, h.nblocks()), (0x14, 3), "{}", c.name);
        assert_eq!(decode(&c.comp, usize::MAX).unwrap(), c.raw, "{}", c.name);
    }
}

#[test]
fn multithreaded_out_of_order_blocks_decode() {
    let cases = load();
    let mut non_monotonic = 0;
    for c in cases.iter().filter(|c| c.name.ends_with("/th4")) {
        let h = Header::parse(&c.comp).unwrap();
        let starts: Vec<u32> = (0..h.nblocks())
            .map(|j| u32::from_le_bytes(c.comp[16 + 4 * j..20 + 4 * j].try_into().unwrap()))
            .collect();
        non_monotonic += usize::from(starts.windows(2).any(|w| w[0] > w[1]));
        assert_eq!(decode(&c.comp, usize::MAX).unwrap(), c.raw, "{}", c.name);
    }
    // Not guaranteed by C-Blosc scheduling, so only report.
    eprintln!("{non_monotonic} multi-threaded vectors have out-of-order block starts");
}

// ---------------------------------------------------------------- malformed input

fn find(cases: &[Case], prefix: &str) -> Vec<u8> {
    cases
        .iter()
        .find(|c| c.name.starts_with(prefix))
        .unwrap()
        .comp
        .clone()
}

fn err(src: &[u8], cap: usize) -> Error {
    let mut out = vec![0; cap];
    decode_into(src, &mut out).expect_err("malformed input decoded")
}

#[test]
fn malformed_headers_are_typed_errors() {
    let cases = load();
    let good = find(&cases, "signal4501/lz4/c5/s1/t2/b2048/nosplit");
    let cap = 4501;

    for n in 0..16 {
        assert_eq!(
            err(&good[..n], cap),
            Error::Truncated,
            "header truncated to {n}"
        );
    }
    assert_eq!(err(&good[..good.len() - 1], cap), Error::Truncated);

    let patch = |at: usize, bytes: &[u8]| {
        let mut b = good.clone();
        b[at..at + bytes.len()].copy_from_slice(bytes);
        b
    };
    assert_eq!(err(&patch(3, &[0]), cap), Error::BadTypesize);
    assert_eq!(err(&patch(0, &[3]), cap), Error::BadVersion);
    assert_eq!(err(&patch(0, &[0]), cap), Error::BadVersion);
    assert_eq!(err(&patch(1, &[2]), cap), Error::BadVersion);
    assert_eq!(err(&patch(2, &[good[2] | 0x08]), cap), Error::BadFlags);
    assert_eq!(err(&patch(2, &[good[2] | 0x05]), cap), Error::BadFlags);
    assert_eq!(
        err(&patch(2, &[(good[2] & 0x1f) | (2 << 5)]), cap),
        Error::UnsupportedCodec
    );
    assert_eq!(
        err(&patch(2, &[(good[2] & 0x1f) | (7 << 5)]), cap),
        Error::UnsupportedCodec
    );
    assert_eq!(
        err(&patch(8, &0u32.to_le_bytes()), cap),
        Error::BadBlocksize
    );
    assert_eq!(
        err(&patch(8, &0x7fff_ffffu32.to_le_bytes()), cap),
        Error::BadBlocksize
    );
    assert_eq!(
        err(&patch(4, &0x8000_0000u32.to_le_bytes()), cap),
        Error::TooLarge
    );
    assert_eq!(
        err(&patch(12, &u32::MAX.to_le_bytes()), cap),
        Error::TooLarge
    );
    assert_eq!(err(&patch(12, &8u32.to_le_bytes()), cap), Error::BadCbytes);
    // nbytes > dst capacity
    assert_eq!(err(&good, cap - 1), Error::DstTooSmall);
    assert_eq!(decode(&good, cap - 1), Err(Error::DstTooSmall));
    // Huge nbytes with a tiny blocksize: block table cannot fit in cbytes (no OOM attempt).
    let bomb = patch(4, &0x7fff_0000u32.to_le_bytes());
    assert_eq!(decode(&bomb, usize::MAX), Err(Error::Truncated));
    // MEMCPYED flag with a cbytes that does not match nbytes + 16.
    assert_eq!(err(&patch(2, &[good[2] | 0x02]), cap), Error::BadCbytes);
}

#[test]
fn malformed_block_offsets_are_typed_errors() {
    let cases = load();
    let good = find(&cases, "signal4501/lz4/c5/s1/t2/b2048/nosplit");
    let cap = 4501;
    let h = Header::parse(&good).unwrap();
    assert_eq!(h.nblocks(), 3);
    let start = |j: usize| u32::from_le_bytes(good[16 + 4 * j..20 + 4 * j].try_into().unwrap());
    let with_start = |j: usize, v: u32| {
        let mut b = good.clone();
        b[16 + 4 * j..20 + 4 * j].copy_from_slice(&v.to_le_bytes());
        b
    };
    // Out of bounds, into the header / start table, negative-as-i32.
    assert_eq!(err(&with_start(0, h.cbytes), cap), Error::BadOffset);
    assert_eq!(err(&with_start(1, 0xffff_fff0), cap), Error::BadOffset);
    assert_eq!(err(&with_start(2, 4), cap), Error::BadOffset);
    assert_eq!(err(&with_start(0, 16), cap), Error::BadOffset);
    // Last 3 bytes of the buffer: split-length read runs off the end.
    assert_eq!(err(&with_start(2, h.cbytes - 3), cap), Error::BadOffset);
    // Overlap: block 1 re-reads block 0's bytes (decodes fine, but aliases its range).
    let mut alias = good.clone();
    alias[20..24].copy_from_slice(&start(0).to_le_bytes());
    assert!(matches!(
        err(&alias, cap),
        Error::OverlappingBlocks | Error::SizeMismatch
    ));
    // Duplicate an entire full block start (both blocks are full 2048-byte blocks).
    let dup = with_start(1, start(0));
    assert_eq!(err(&dup, cap), Error::OverlappingBlocks);
    // Split length larger than the remaining buffer.
    let mut big = good.clone();
    let s0 = start(0) as usize;
    big[s0..s0 + 4].copy_from_slice(&0x7fff_ffffu32.to_le_bytes());
    assert_eq!(err(&big, cap), Error::BadOffset);
}

#[test]
fn corrupt_codec_payloads_are_typed_errors() {
    let cases = load();
    for (prefix, expect) in [
        ("signal4501/blosclz/c5/s1/t2/b2048/nosplit/", Error::BloscLz),
        ("signal4501/lz4/c5/s0/t1/b2048/nosplit/", Error::Lz4),
        ("signal4501/lz4hc/c5/s0/t1/b2048/nosplit/", Error::Lz4),
        ("signal4501/zlib/c5/s0/t1/b2048/nosplit/", Error::Zlib),
        ("signal4501/zstd/c5/s0/t1/b2048/nosplit/", Error::Zstd),
    ] {
        let good = find(&cases, prefix);
        let s0 = u32::from_le_bytes(good[16..20].try_into().unwrap()) as usize;
        let csize = u32::from_le_bytes(good[s0..s0 + 4].try_into().unwrap()) as usize;
        assert!(csize < 2048, "{prefix} block 0 must be compressed");
        let payload = s0 + 4;
        let mut hits = 0;
        // Flip every byte of the first block's payload; each result is either Ok (the flip hit
        // literal bytes, which no LZ format can detect) or a typed error. Never a panic.
        for i in payload..payload + csize {
            for flip in [0xff, 0x01, 0x80] {
                let mut bad = good.clone();
                bad[i] ^= flip;
                let mut out = vec![0; 4501];
                match decode_into(&bad, &mut out) {
                    Ok(_) => {}
                    Err(e) => {
                        assert!(
                            [expect, Error::SizeMismatch, Error::OverlappingBlocks].contains(&e),
                            "{prefix}: byte {i} -> {e:?}"
                        );
                        hits += 1;
                    }
                }
            }
        }
        assert!(hits > 0, "{prefix}: no corruption detected");
        // Truncated payload length (claim fewer bytes) must fail as the codec / size.
        let mut short = good.clone();
        short[s0..s0 + 4].copy_from_slice(&((csize / 2) as u32).to_le_bytes());
        let e = err(&short, 4501);
        assert!(
            [expect, Error::SizeMismatch].contains(&e),
            "{prefix}: short -> {e:?}"
        );
        // Zero-length payload.
        let mut empty = good.clone();
        empty[s0..s0 + 4].copy_from_slice(&0u32.to_le_bytes());
        let e = err(&empty, 4501);
        assert!(
            [expect, Error::SizeMismatch].contains(&e),
            "{prefix}: empty -> {e:?}"
        );
    }
}

#[test]
fn every_truncation_of_every_codec_is_safe() {
    let cases = load();
    for c in cases
        .iter()
        .filter(|c| c.name.starts_with("signal4501/") && c.name.contains("/t2/"))
    {
        for n in 0..c.comp.len() {
            let mut out = vec![0; c.raw.len()];
            assert!(
                decode_into(&c.comp[..n], &mut out).is_err(),
                "{} len {n}",
                c.name
            );
        }
    }
}

#[test]
fn random_garbage_never_panics() {
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let cases = load();
    let mut dec = Decoder::new();
    let mut out = vec![0; 1 << 16];
    for i in 0..20_000 {
        let base = &cases[i % cases.len()].comp;
        let mut b = base.clone();
        // Keep a plausible header most of the time, mutate a few bytes anywhere.
        for _ in 0..1 + next() % 4 {
            let at = (next() as usize) % b.len();
            b[at] = next() as u8;
        }
        let _ = dec.decode_into(&b, &mut out);
        let _ = decompressed_len(&b);
    }
}

#[test]
fn error_codes_are_stable_and_distinct() {
    for (i, e) in Error::ALL.iter().enumerate() {
        assert_eq!(e.code(), -(i as i32) - 1);
        assert_eq!(Error::from_code(e.code()), Some(*e));
    }
    assert_eq!(Error::from_code(0), None);
}
