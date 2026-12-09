# OME-TIFF first-paint benchmark

Run `cargo run --locked -p rg-sim --example ome_layout_bench`. The example also runs under `cargo test --workspace --locked`.

The fixtures model byte placement in three writer families. Each contains eight planes (four channels, two Z slices), three tiled levels and a 2 MiB XML comment. Packed uses front-loaded BigTIFF SubIFDs like raw2ometiff. Legacy uses a Classic TIFF primary chain with two reduced IFDs after each full-resolution plane. Scattered places the BigTIFF directories in the last 64 KiB to model appended IFDs. Each full-resolution offset table has 131,072 entries, with a separate count table of the same size.

The harness supplies only requested bytes to the production directory walker. An RTT is one batch of independent range responses. Head and optional tail probes share the initial RTT. Missing tile offset and length windows can share a later RTT. The byte counter includes probe over-read and stops when the first coarsest tile of physical IFD0 resolves. Assertions check every pre-paint response for even partial overlap with the XML and full-resolution tables.

After preview, the harness reads the XML, resolves canonical planes, decodes all populated tiles with the streaming decoder, and compares every byte to a coordinate-based pixel oracle. Each base and middle plane has populated first, middle and last tiles. Both coarse tiles are populated. This gives 64 verified tiles across the eight planes for each configuration.
