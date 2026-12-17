# Adding a source reader

A source identifies one selected view of a dataset. Keep its selection stable for
the lifetime of its index. A block key describes the logical block and an object
ID identifies the backing bytes within that source. Equal offsets in different
objects are independent.

## Opening and reading

1. Implement `rg_format::probe::IndexedProbe` and use `Engine::declare_reader`
   with a factory for `SourceProbe::Indexed`.
   Return a wave of `ReadRequest` values from `poll`. Match responses in `push`
   by request, allowing independent reads to complete in either order. Include
   retained buffers in `retained_meta_bytes`. Bound all reads and check arithmetic
   before constructing offsets. Return `ProbeStep::Ready` once geometry, sample
   layout and block identity are known.
2. Construct a `SourceIndex::Indexed` with a regular, in-memory or deferred
   directory. A deferred reader maps visible blocks to page IDs. Its `request`
   can return `None` when the page is already local. Resolve one address per
   requested block in input order. A result of `Pending` requests a dependent
   page. Page IDs and payload IDs are local to the reader.
3. Intern each target once and expose its `ObjectUri` from the probe or ready
   directory as appropriate. Object zero is the root. The session resolves
   child references and keeps validators separate. File-relative targets use
   the containing directory. Store keys use the store root. The browser canary
   uses same-origin siblings and preserves the signed query string.
4. Choose the HTTP mode before dispatch. A range requires 206 and a matching
   extent. HEAD obtains metadata without a body. Whole uses a bounded GET
   requiring 200, with length validation at EOF. Whole and inline blocks decode
   locally. Fill uses a typed sample, while sparse marks pixels invalid.

`ReadRequest.len` is the requested byte count for a range, the maximum for a
whole object and zero for HEAD. The existing 32-byte fetch record still uses
zero length for HEAD. Whole uses a separate poll tag. URL-only COG input keeps
the existing sparse TIFF probe and remote decode path.

## Downstream readers

| Selection | Opening | Visible blocks |
| --- | --- | --- |
| FITS image HDU and plane (#45) | Read 2880-byte header units and validate padded HDU extents. Derive big-endian samples from BITPIX. | Use regular row strips starting at the selected plane, with clipped final rows. Check raw BLANK and NaN before calibration. |
| Tile-compressed FITS (#45) | Read BINTABLE geometry and heap origin. | Defer descriptor pages and return checked heap ranges on the root object. Record framing and Rice decoding belong in the codec. |
| HDF5 / NeXus dataset and frame (#49) | Follow the superblock and selected dataset metadata. Resolve linked files to child objects. | Traverse chunk-index nodes using dependent pages. Return ranges on the owning file or a typed fill for absent chunks. Validate filter masks and framing in the reader and codec. |

These are integration points for future readers. Scientific selection, codecs,
calibration and WCS still need their own implementations and reference fixtures.
The planner, arena, coalescer and MapLibre layer need no knowledge of HDUs or
HDF5 links.

## Reproducing the virtual Zarr witness

The `full` WASM profile (`rg_full.wasm`) carries `format-virtual-zarr`. Build
it and run both the Node and Chromium checks with Playwright installed. CI runs
the same suites against `dist/wasm/rg_full.wasm`.

```sh
cargo test --offline -p rg-sim --features format-virtual-zarr --lib virtual_store_tests
./scripts/build-pages.sh
RG_VIRTUAL_WASM=dist/wasm/rg_full.wasm RG_VIRTUAL_BROWSER=1 \
  node --test js/tests/{source_reader,virtual_zarr}.test.mjs
```

Clients opt in with `init(canvas, { features: ["format-virtual-zarr"] })`;
`client.supportsKerchunk` and `client.supportsIcechunk` report the verified
capabilities.
Pass an input such as `{url, sourceKind: "kerchunk", selection: "temp"}` or
`{url, sourceKind: "icechunk", selection: "temp", branch: "main"}` (or `tag` / `snapshot`).
Both Kerchunk v1 (inline, external, and consolidated hierarchy metadata) and
Icechunk v1/v2 repositories (with lazy, extent-pruned manifest resolution and
manifest-pinned ETag/Last-Modified validation) stream through the shared sans-IO
store bridge and existing streaming Blosc, Zstd, and gzip decoders. Inline and
missing fill chunks require no payload requests.

Run `cargo run --offline -p rg-sim --example source_parity` on both revisions
using the same example file and compare stdout. For cold and warm windows,
run `cargo run --offline -p rg-sim --example object_resolution_bench`. The
latter reports simulated first output time, bytes delivered including gaps,
and retained index bytes. Warm queries can reuse decoded blocks. The mixed
case uses a synthetic directory so the browser fixture remains the test of
actual Kerchunk parsing.
