requires fragment_depth;

struct Params {
    depth_base: f32,
    depth_range: f32,
    work_bias: f32,
    padding: f32,
}

@group(0) @binding(0)
var<uniform> params: Params;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) instance: u32,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let vertices = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
    );

    var output: VertexOutput;
    // Conventional-Z raster depth: clip z = 0.2, w = 1.0 => depth 0.2.
    output.position = vec4<f32>(vertices[vertex_index], 0.2, 1.0);
    output.local = vertices[vertex_index];
    output.instance = instance_index;
    return output;
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth{{QUALIFIER}}) depth: f32,
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
    // The uniform values are supplied at runtime. The application promises
    // depth_base >= 0.2 and depth_range >= 0.0, but the compiler cannot use
    // those runtime values to prove the unqualified shader's depth direction.
    var work = dot(input.local, input.local)
        + f32(input.instance) * 0.0001
        + params.work_bias;
    for (var iteration = 0u; iteration < 64u; iteration++) {
        work = abs(sin(work * 1.003 + f32(iteration) * 0.017))
            + cos(work * 0.997 + params.work_bias);
    }

    let normalized_work = fract(abs(work));
    var output: FragmentOutput;
    output.color = vec4<f32>(normalized_work, 0.2, 0.4, 1.0);
    output.depth = params.depth_base + params.depth_range * normalized_work;
    return output;
}
