# Decoder changes against ruzstd 0.9.1

The vendored crate comes from the crates.io 0.9.1 release. The source delta is
confined to `src/decoding/frame_decoder.rs` and `src/decoding/decode_buffer.rs`.

- `FrameDecoder::reset_with_reserve(source, hint)` reserves history up to
  `min(window_size, hint)` for both fresh and reused frames. History grows on
  demand. The ordinary `reset` keeps the upstream allocation policy.
- `FrameDecoder::block_maximum_size()` returns the smaller of the current
  frame's window size and 128 KiB, or zero before initialization.
- `FrameDecoder::buffered_output()` borrows the two occupied ring slices in
  logical order, including retained match history. The TIFF decoder can copy new
  bytes into its output and reverse predictors there while the frame decoder
  continues to use the original bytes.
