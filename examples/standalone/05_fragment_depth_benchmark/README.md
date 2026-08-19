# Conservative fragment-depth Early-Z A/B benchmark

This is deliberately separate from the visual correctness demo. It compares
two pipelines whose WGSL shaders differ only in the fragment-depth qualifier:

```wgsl
// control
@builtin(frag_depth)

// experimental
@builtin(frag_depth, greater)
```

The benchmark uses conventional Z (`LessEqual`), a `Depth32Float` attachment,
raster depth `0.2`, and a runtime uniform that produces final depths in the
range `0.2..0.9`. It measures both `FRAGMENT_SHADER_INVOCATIONS` and GPU
timestamps for visible and occluded passes. The measured order is `A-B-B-A`.

Run a release build on a native adapter with both query features:

```text
cargo run --release -p wgpu-fragment-depth-benchmark -- target/fragment-depth-early-z
```

The benchmark requires `TIMESTAMP_QUERY` and `PIPELINE_STATISTICS_QUERY` and
fails instead of silently producing CPU-only timing if the adapter lacks them.
It writes control/qualified PNGs and a `.runtime.txt` report. The strongest
Early-Z evidence is identical output, a collapse in qualified fragment
invocations for the occluded case, and a corresponding GPU timestamp decrease.

The optimization is optional. A lack of a signature is a valid result for a
driver that does not exploit the conservative-depth contract. Compare only on
the same GPU and driver, and use release builds. For the RTX Vulkan run,
capture the labelled passes with NVIDIA Nsight Graphics GPU Trace to inspect
fragment work and PROP/ZROP Early-Z/Late-Z activity.
