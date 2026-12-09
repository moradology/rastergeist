//! Decode-throughput benchmark on C-Blosc-encoded 16-bit fluorescence microscopy chunks.
//!
//!   cargo run --release --locked -p rg-codec-blosc --example bench [-- <iters> <reps>]
//!
//! Every chunk is first verified bit-exact (FNV-1a-64 of the decoded bytes against
//! `benches/data/manifest.tsv`, written by the C-Blosc reference encoder). Throughput is
//! uncompressed MB/s (1e6 B/s), best and median of `reps` repetitions of `iters` decodes,
//! single thread, reusing one `Decoder` and one output buffer (as a worker would).

use std::time::Instant;

use rg_codec_blosc::Decoder;

fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| {
        (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3)
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let iters: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(200);
    let reps: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(9);
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/data");
    let manifest = std::fs::read_to_string(format!("{dir}/manifest.tsv")).expect("manifest");

    println!("rg-codec-blosc native decode ({iters} iters x {reps} reps, 1 thread)");
    println!(
        "{:<30} {:>9} {:>7} {:>11} {:>11}",
        "chunk", "nbytes", "ratio", "best MB/s", "median MB/s"
    );
    let mut dec = Decoder::new();
    for line in manifest.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let (name, nbytes, hash) = (
            f[0],
            f[1].parse::<usize>().unwrap(),
            u64::from_str_radix(f[3], 16).unwrap(),
        );
        let src = std::fs::read(format!("{dir}/{name}")).unwrap();
        let mut out = vec![0u8; nbytes];
        assert_eq!(dec.decode_into(&src, &mut out), Ok(nbytes), "{name}");
        assert_eq!(
            fnv1a(&out),
            hash,
            "{name}: decoded bytes differ from the C-Blosc input"
        );

        let mut times: Vec<f64> = (0..reps)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..iters {
                    std::hint::black_box(dec.decode_into(std::hint::black_box(&src), &mut out))
                        .unwrap();
                }
                t.elapsed().as_secs_f64() / iters as f64
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let mbs = |t: f64| nbytes as f64 / t / 1e6;
        println!(
            "{:<30} {:>9} {:>6.2}x {:>11.1} {:>11.1}",
            name,
            nbytes,
            nbytes as f64 / src.len() as f64,
            mbs(times[0]),
            mbs(times[reps / 2])
        );
    }
}
