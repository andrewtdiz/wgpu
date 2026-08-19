use std::{
    error::Error,
    fs::{self, File},
    path::{Path, PathBuf},
};

const WIDTH: u32 = 512;
const HEIGHT: u32 = 512;
const INSTANCE_COUNT: u32 = 96;
const WARMUP_PASSES: usize = 100;
const MEASURED_PASSES: usize = 400;
const COLOR_BYTES_PER_PIXEL: u32 = 4;
const QUALIFIER_MARKER: &str = "{{QUALIFIER}}";
const REQUIRED_FEATURES: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::PIPELINE_STATISTICS_QUERY);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Variant {
    Control,
    Qualified,
}

impl Variant {
    fn token(self) -> &'static str {
        match self {
            Self::Control => "@builtin(frag_depth)",
            Self::Qualified => "@builtin(frag_depth, greater)",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Scenario {
    Visible,
    Occluded,
}

impl Scenario {
    fn label(self) -> &'static str {
        match self {
            Self::Visible => "visible",
            Self::Occluded => "occluded",
        }
    }

    fn depth_clear(self) -> f32 {
        match self {
            Self::Visible => 1.0,
            Self::Occluded => 0.1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    variant: Variant,
    timestamp_ns: f64,
    fragment_invocations: u64,
}

#[derive(Debug)]
struct ScenarioResult {
    samples: Vec<Sample>,
    control_pixels: Vec<u8>,
    qualified_pixels: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct Summary {
    count: usize,
    median_ns: f64,
    p95_ns: f64,
    median_invocations: f64,
    p95_invocations: f64,
}

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::builder()
        .filter_level(log::LevelFilter::Info)
        .format_timestamp_millis()
        .init();

    let output_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/fragment-depth-early-z"));
    fs::create_dir_all(&output_dir)?;

    let report = pollster::block_on(run(&output_dir))?;
    let report_path = output_dir.join("fragment-depth-early-z.runtime.txt");
    fs::write(&report_path, &report)?;
    println!("{report}");
    println!("REPORT: {}", report_path.display());
    Ok(())
}

async fn run(output_dir: &Path) -> Result<String, Box<dyn Error>> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let wgsl_language_features = instance.wgsl_language_features();
    if !wgsl_language_features.contains(wgpu::WgslLanguageFeatures::FragmentDepth) {
        return Err(
            "adapter instance does not advertise WgslLanguageFeatures::FragmentDepth".into(),
        );
    }

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })
        .await?;
    let adapter_info = adapter.get_info();
    let adapter_features = adapter.features();
    let missing_features = REQUIRED_FEATURES - adapter_features;
    if !missing_features.is_empty() {
        return Err(format!(
            "adapter {} ({:?}) lacks required native query features: {missing_features:?}; supported: {adapter_features:?}",
            adapter_info.name, adapter_info.backend
        )
        .into());
    }

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("fragment-depth-early-z-benchmark-device"),
            required_features: REQUIRED_FEATURES,
            required_limits: wgpu::Limits::downlevel_defaults(),
            default_queue: wgpu::QueueDescriptor { label: None },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        })
        .await?;

    let shader_template = include_str!("shader.wgsl");
    let control_source = shader_template.replace(QUALIFIER_MARKER, "");
    let qualified_source = shader_template.replace(QUALIFIER_MARKER, ", greater");
    let control_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fragment-depth-early-z-control-shader"),
        source: wgpu::ShaderSource::Wgsl(control_source.into()),
    });
    let qualified_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fragment-depth-early-z-qualified-shader"),
        source: wgpu::ShaderSource::Wgsl(qualified_source.into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fragment-depth-early-z-params-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("fragment-depth-early-z-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let control_pipeline =
        create_pipeline(&device, &control_shader, &pipeline_layout, "control/plain");
    let qualified_pipeline = create_pipeline(
        &device,
        &qualified_shader,
        &pipeline_layout,
        "experimental/greater",
    );
    let params_buffer = create_params_buffer(&device, &queue);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: params_buffer.as_entire_binding(),
        }],
        label: Some("fragment-depth-early-z-params-bind-group"),
    });

    let mut report = format!(
        "WGSL conservative fragment-depth Early-Z A/B benchmark\n\
adapter: {}\n\
backend: {:?}\n\
device_type: {:?}\n\
wgsl_language_features: {:?}\n\
required_features: {:?}\n\
control_token: {}\n\
experimental_token: {}\n\
pipeline_state: Depth32Float, LessEqual, depth clear varies by scenario, raster depth 0.2\n\
shader_output_contract: runtime uniform depth range 0.2..0.9\n\
dimensions: {}x{}, instances: {}, warmup passes: {}, measured passes: {}\n\
order: A-B-B-A repeated (A=control/plain, B=experimental/greater)\n",
        adapter_info.name,
        adapter_info.backend,
        adapter_info.device_type,
        wgsl_language_features,
        REQUIRED_FEATURES,
        Variant::Control.token(),
        Variant::Qualified.token(),
        WIDTH,
        HEIGHT,
        INSTANCE_COUNT,
        WARMUP_PASSES,
        MEASURED_PASSES,
    );

    for scenario in [Scenario::Visible, Scenario::Occluded] {
        let result = run_scenario(
            &device,
            &queue,
            &control_pipeline,
            &qualified_pipeline,
            &bind_group,
            scenario,
        )?;
        let control_path = output_dir.join(format!("{}-control.png", scenario.label()));
        let qualified_path = output_dir.join(format!("{}-qualified.png", scenario.label()));
        write_png(&control_path, &result.control_pixels)?;
        write_png(&qualified_path, &result.qualified_pixels)?;

        let identical = result.control_pixels == result.qualified_pixels;
        let control_summary = summarize(&result.samples, Variant::Control);
        let qualified_summary = summarize(&result.samples, Variant::Qualified);
        let signal = classify_signal(scenario, control_summary, qualified_summary);
        report.push_str(&format!(
            "\nscenario: {}\n\
depth_clear: {}\n\
rendered_output_identical: {}\n\
control: {}\n\
experimental: {}\n\
signal: {}\n\
control_png: {}\n\
experimental_png: {}\n",
            scenario.label(),
            scenario.depth_clear(),
            identical,
            format_summary(control_summary),
            format_summary(qualified_summary),
            signal,
            control_path.display(),
            qualified_path.display(),
        ));

        if !identical {
            return Err(format!(
                "{} control and qualified readback images differ",
                scenario.label()
            )
            .into());
        }
    }

    report.push_str(
        "\ninterpretation: query counts/timestamps are same-GPU, same-driver evidence;\n\
the conservative qualifier permits early rejection but does not require the driver to use it.\n",
    );
    Ok(report)
}

fn create_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    label: &'static str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8UnormSrgb.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn create_params_buffer(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Buffer {
    // These values are written at runtime rather than being shader constants.
    let values = [0.2f32, 0.7, 0.03125, 0.0];
    let contents: Vec<u8> = values.into_iter().flat_map(f32::to_ne_bytes).collect();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fragment-depth-early-z-runtime-params"),
        size: contents.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, &contents);
    buffer
}

fn variant_at(index: usize) -> Variant {
    match index % 4 {
        0 | 3 => Variant::Control,
        1 | 2 => Variant::Qualified,
        _ => unreachable!(),
    }
}

fn run_scenario(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    control_pipeline: &wgpu::RenderPipeline,
    qualified_pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    scenario: Scenario,
) -> Result<ScenarioResult, Box<dyn Error>> {
    let color_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fragment-depth-early-z-color"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fragment-depth-early-z-depth"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });

    let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let row_bytes = WIDTH * COLOR_BYTES_PER_PIXEL;
    let padded_row_bytes =
        align_to(row_bytes as u64, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64) as u32;
    let image_bytes = padded_row_bytes as u64 * HEIGHT as u64;
    let control_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fragment-depth-early-z-control-readback"),
        size: image_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let qualified_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fragment-depth-early-z-qualified-readback"),
        size: image_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let timestamp_query_count = (MEASURED_PASSES * 2) as u32;
    let timestamp_queries = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("fragment-depth-early-z-timestamps"),
        ty: wgpu::QueryType::Timestamp,
        count: timestamp_query_count,
    });
    let statistics_queries = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("fragment-depth-early-z-pipeline-statistics"),
        ty: wgpu::QueryType::PipelineStatistics(
            wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS,
        ),
        count: MEASURED_PASSES as u32,
    });

    let timestamp_bytes = timestamp_query_count as u64 * wgpu::QUERY_SIZE as u64;
    let statistics_offset = align_to(timestamp_bytes, wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT);
    let statistics_bytes = MEASURED_PASSES as u64 * wgpu::QUERY_SIZE as u64;
    let resolve_size = statistics_offset + statistics_bytes;
    let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fragment-depth-early-z-query-resolve"),
        size: resolve_size,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let query_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fragment-depth-early-z-query-readback"),
        size: resolve_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fragment-depth-early-z-command-encoder"),
    });

    for pass_index in 0..WARMUP_PASSES {
        record_pass(
            &mut encoder,
            &color_view,
            &depth_view,
            control_pipeline,
            qualified_pipeline,
            bind_group,
            scenario,
            variant_at(pass_index),
            None,
            &timestamp_queries,
            &statistics_queries,
        );
    }

    let mut control_captured = false;
    let mut qualified_captured = false;
    for pass_index in 0..MEASURED_PASSES {
        let variant = variant_at(pass_index);
        let timestamp_index = (pass_index * 2) as u32;
        record_pass(
            &mut encoder,
            &color_view,
            &depth_view,
            control_pipeline,
            qualified_pipeline,
            bind_group,
            scenario,
            variant,
            Some(timestamp_index),
            &timestamp_queries,
            &statistics_queries,
        );

        let target = match variant {
            Variant::Control if !control_captured => {
                control_captured = true;
                Some(&control_readback)
            }
            Variant::Qualified if !qualified_captured => {
                qualified_captured = true;
                Some(&qualified_readback)
            }
            _ => None,
        };
        if let Some(target) = target {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &color_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: target,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_row_bytes),
                        rows_per_image: Some(HEIGHT),
                    },
                },
                wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    encoder.resolve_query_set(
        &timestamp_queries,
        0..timestamp_query_count,
        &resolve_buffer,
        0,
    );
    encoder.resolve_query_set(
        &statistics_queries,
        0..MEASURED_PASSES as u32,
        &resolve_buffer,
        statistics_offset,
    );
    encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &query_readback, 0, resolve_size);
    queue.submit(Some(encoder.finish()));

    let (sender, receiver) = std::sync::mpsc::channel();
    for buffer in [&query_readback, &control_readback, &qualified_readback] {
        let sender = sender.clone();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).expect("readback receiver dropped");
            });
    }
    device.poll(wgpu::PollType::wait_indefinitely())?;
    for _ in 0..3 {
        receiver.recv()??;
    }

    let (timestamps, invocations) = {
        let mapped = query_readback.slice(..).get_mapped_range().unwrap();
        let timestamps = read_u64s(&mapped[..timestamp_bytes as usize]);
        let invocations = read_u64s(
            &mapped[statistics_offset as usize..(statistics_offset + statistics_bytes) as usize],
        );
        (timestamps, invocations)
    };
    query_readback.unmap();

    let samples = (0..MEASURED_PASSES)
        .map(|index| {
            let start = timestamps[index * 2];
            let end = timestamps[index * 2 + 1];
            Sample {
                variant: variant_at(index),
                timestamp_ns: end.wrapping_sub(start) as f64 * queue.get_timestamp_period() as f64,
                fragment_invocations: invocations[index],
            }
        })
        .collect();

    let control_pixels = read_image(&control_readback, row_bytes, padded_row_bytes, HEIGHT);
    let qualified_pixels = read_image(&qualified_readback, row_bytes, padded_row_bytes, HEIGHT);
    control_readback.unmap();
    qualified_readback.unmap();

    Ok(ScenarioResult {
        samples,
        control_pixels,
        qualified_pixels,
    })
}

#[allow(clippy::too_many_arguments)]
fn record_pass(
    encoder: &mut wgpu::CommandEncoder,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    control_pipeline: &wgpu::RenderPipeline,
    qualified_pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    scenario: Scenario,
    variant: Variant,
    timestamp_index: Option<u32>,
    timestamp_queries: &wgpu::QuerySet,
    statistics_queries: &wgpu::QuerySet,
) {
    let timestamp_writes = timestamp_index.map(|index| wgpu::RenderPassTimestampWrites {
        query_set: timestamp_queries,
        beginning_of_pass_write_index: Some(index),
        end_of_pass_write_index: Some(index + 1),
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(match (scenario, variant) {
            (Scenario::Visible, Variant::Control) => "early-z/visible/control",
            (Scenario::Visible, Variant::Qualified) => "early-z/visible/qualified",
            (Scenario::Occluded, Variant::Control) => "early-z/occluded/control",
            (Scenario::Occluded, Variant::Qualified) => "early-z/occluded/qualified",
        }),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: 0.015,
                    g: 0.02,
                    b: 0.04,
                    a: 1.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(scenario.depth_clear()),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    let measured = if let Some(timestamp_index) = timestamp_index {
        pass.begin_pipeline_statistics_query(statistics_queries, timestamp_index / 2);
        true
    } else {
        false
    };
    pass.set_pipeline(match variant {
        Variant::Control => control_pipeline,
        Variant::Qualified => qualified_pipeline,
    });
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..6, 0..INSTANCE_COUNT);
    if measured {
        pass.end_pipeline_statistics_query();
    }
}

fn read_u64s(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|chunk| u64::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn read_image(
    buffer: &wgpu::Buffer,
    row_bytes: u32,
    padded_row_bytes: u32,
    height: u32,
) -> Vec<u8> {
    let mapped = buffer.slice(..).get_mapped_range().unwrap();
    let mut pixels = vec![0u8; (row_bytes * height) as usize];
    for y in 0..height as usize {
        let source_start = y * padded_row_bytes as usize;
        let destination_start = y * row_bytes as usize;
        pixels[destination_start..destination_start + row_bytes as usize]
            .copy_from_slice(&mapped[source_start..source_start + row_bytes as usize]);
    }
    pixels
}

fn write_png(path: &Path, pixels: &[u8]) -> Result<(), Box<dyn Error>> {
    let file = File::create(path)?;
    let mut encoder = png::Encoder::new(file, WIDTH, HEIGHT);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(pixels)?;
    Ok(())
}

fn summarize(samples: &[Sample], variant: Variant) -> Summary {
    let mut timestamps: Vec<f64> = samples
        .iter()
        .filter(|sample| sample.variant == variant)
        .map(|sample| sample.timestamp_ns)
        .collect();
    let mut invocations: Vec<f64> = samples
        .iter()
        .filter(|sample| sample.variant == variant)
        .map(|sample| sample.fragment_invocations as f64)
        .collect();
    timestamps.sort_by(f64::total_cmp);
    invocations.sort_by(f64::total_cmp);
    Summary {
        count: timestamps.len(),
        median_ns: percentile(&timestamps, 0.50),
        p95_ns: percentile(&timestamps, 0.95),
        median_invocations: percentile(&invocations, 0.50),
        p95_invocations: percentile(&invocations, 0.95),
    }
}

fn percentile(values: &[f64], fraction: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let index = ((values.len() - 1) as f64 * fraction).round() as usize;
    values[index]
}

fn format_summary(summary: Summary) -> String {
    format!(
        "n={}, timestamp_ns median={:.0} p95={:.0}, fragment_invocations median={:.0} p95={:.0}",
        summary.count,
        summary.median_ns,
        summary.p95_ns,
        summary.median_invocations,
        summary.p95_invocations,
    )
}

fn classify_signal(scenario: Scenario, control: Summary, qualified: Summary) -> &'static str {
    match scenario {
        Scenario::Visible => {
            if qualified.median_invocations > 0.0
                && qualified.median_invocations / control.median_invocations.max(1.0) > 0.5
            {
                "visible workload kept comparable fragment work"
            } else {
                "visible workload did not produce comparable invocation counts"
            }
        }
        Scenario::Occluded => {
            if qualified.median_invocations < control.median_invocations * 0.5
                && qualified.median_ns < control.median_ns * 0.9
            {
                "early-z signature observed: fewer invocations and lower GPU time"
            } else if qualified.median_invocations < control.median_invocations * 0.5 {
                "early-z rejection observed; workload is not clearly fragment-time bound"
            } else {
                "no early-z signature observed; optimization is optional"
            }
        }
    }
}

fn align_to(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}
