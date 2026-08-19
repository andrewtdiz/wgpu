# Conservative fragment-depth runtime demo

This offscreen demo exercises the merged WGSL API through the public `wgpu`
crate. It creates a real `Depth32Float` attachment with `GreaterEqual`, draws
two overlapping analytic sphere impostors, and writes their conservative depth
through:

```wgsl
requires fragment_depth;
@builtin(frag_depth, greater)
```

Run it from the workspace root:

```text
cargo run -p wgpu-fragment-depth-demo -- target/fragment-depth-runtime.png
```

The PNG is the runtime render. The adjacent `.runtime.txt` file records the
adapter, WGSL language features, pipeline creation, depth state, and readback
probes. The front orange sphere is deliberately rasterized first; the back
blue sphere is rasterized second. Orange must still win the overlap under
`GreaterEqual`, proving that depth testing—not draw order—selected it.

![Runtime render: the orange front sphere wins the depth-tested overlap](screenshot.png)

The corresponding Naga SPIR-V snapshot confirms that the qualifier survives
backend lowering:

```text
OpExecutionMode %8 DepthReplacing
OpExecutionMode %8 DepthGreater
```

See `naga/tests/out/spv/wgsl-fragment-depth.greater.spvasm` for the complete
snapshot. The ordinary `frag_depth` variant retains `DepthReplacing` without
`DepthGreater`, as required.
