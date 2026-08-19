requires fragment_depth;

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
    let centers = array<vec2<f32>, 2>(
        vec2<f32>(-0.22, 0.0),
        vec2<f32>(0.18, 0.08),
    );

    var output: VertexOutput;
    output.position = vec4<f32>(centers[instance_index] + vertices[vertex_index] * 0.62, 0.0, 1.0);
    output.local = vertices[vertex_index];
    output.instance = instance_index;
    return output;
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth, greater) depth: f32,
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
    let radius_squared = dot(input.local, input.local);
    if radius_squared > 1.0 {
        discard;
    }

    // Clip-space z = 0.0 and w = 1.0 produce a raster depth of 0.0. Both
    // analytic depths are greater than that value, satisfying the conservative
    // `greater` contract.
    let sphere_surface = sqrt(max(0.0, 1.0 - radius_squared));
    let back = input.instance == 0u;
    let base_depth = select(0.82, 0.64, back);

    var output: FragmentOutput;
    output.color = select(
        vec4<f32>(1.0, 0.25, 0.04, 1.0),
        vec4<f32>(0.06, 0.32, 0.95, 1.0),
        back,
    );
    output.depth = base_depth + sphere_surface * 0.14;
    return output;
}
