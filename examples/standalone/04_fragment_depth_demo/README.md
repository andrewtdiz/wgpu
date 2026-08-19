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
probes. The front orange sphere must win the overlap against the back blue
sphere under `GreaterEqual`.

![Runtime render: the orange front sphere wins the depth-tested overlap](screenshot.png)
