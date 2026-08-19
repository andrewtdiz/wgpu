use std::{error::Error, fs::File, path::PathBuf};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 480;
const COLOR_BYTES_PER_PIXEL: u32 = 4;

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::builder()
        .filter_level(log::LevelFilter::Info)
        .format_timestamp_millis()
        .init();

    let output_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/fragment-depth-runtime.png"));
    let log_path = output_path.with_extension("runtime.txt");

    let evidence = pollster::block_on(render(&output_path))?;
    std::fs::write(&log_path, &evidence.log)?;

    println!("{}", evidence.log);
    println!("PNG: {}", output_path.display());
    println!("LOG: {}", log_path.display());
    Ok(())
}

struct Evidence {
    log: String,
}

async fn render(output_path: &PathBuf) -> Result<Evidence, Box<dyn Error>> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let wgsl_language_features = instance.wgsl_language_features();
    if !wgsl_language_features.contains(wgpu::WgslLanguageFeatures::FragmentDepth) {
        return Err("adapter does not advertise WgslLanguageFeatures::FragmentDepth".into());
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
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("fragment-depth-runtime-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            default_queue: wgpu::QueueDescriptor { label: None },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        })
        .await?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fragment-depth-runtime-shader"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("shader.wgsl"))),
    });

    let color_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fragment-depth-runtime-color"),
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
        label: Some("fragment-depth-runtime-depth"),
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

    let row_bytes = WIDTH * COLOR_BYTES_PER_PIXEL;
    let padded_row_bytes =
        row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fragment-depth-runtime-readback"),
        size: padded_row_bytes as u64 * HEIGHT as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("fragment-depth-runtime-pipeline"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8UnormSrgb.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fragment-depth-runtime-encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fragment-depth-runtime-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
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
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        // Front sphere first, then back sphere. GreaterEqual must keep the
        // larger analytic depth in the overlap, so orange must still win even
        // though blue is rasterized later.
        pass.draw(0..6, 1..2);
        pass.draw(0..6, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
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
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        sender
            .send(result)
            .expect("readback callback receiver dropped");
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    receiver.recv()??;

    let pixels = {
        let mapped = slice.get_mapped_range().unwrap();
        let mut pixels = vec![0u8; (row_bytes * HEIGHT) as usize];
        for y in 0..HEIGHT as usize {
            let src_start = y * padded_row_bytes as usize;
            let dst_start = y * row_bytes as usize;
            pixels[dst_start..dst_start + row_bytes as usize]
                .copy_from_slice(&mapped[src_start..src_start + row_bytes as usize]);
        }
        pixels
    };
    readback.unmap();

    let output_file = File::create(output_path)?;
    let mut encoder = png::Encoder::new(output_file, WIDTH, HEIGHT);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&pixels)?;

    let back_only = probe(&pixels, 150, 240);
    let overlap = probe(&pixels, 330, 220);
    let background = probe(&pixels, 40, 40);
    let back_only_kind = classify(back_only);
    let overlap_kind = classify(overlap);
    let background_kind = classify(background);
    if back_only_kind != "back/blue"
        || overlap_kind != "front/orange"
        || background_kind != "clear/background"
    {
        return Err(format!(
            "runtime probe assertion failed: back={back_only_kind}, overlap={overlap_kind}, background={background_kind}"
        )
        .into());
    }
    let log = format!(
        "WGSL conservative fragment-depth runtime evidence\n\
feature: requires fragment_depth; @builtin(frag_depth, greater)\n\
adapter: {}\n\
backend: {:?}\n\
device_type: {:?}\n\
wgsl_language_features: {:?}\n\
pipeline: created successfully\n\
depth_attachment: Depth32Float, compare GreaterEqual, clear 0.0\n\
draw_order: front/orange first (depth 0.82..0.96), back/blue second (depth 0.64..0.78)\n\
probe back-only (150,240): {:?} ({})\n\
probe overlap (330,220): {:?} ({})\n\
probe background (40,40): {:?} ({})\n\
result: rendered and read back successfully\n",
        adapter_info.name,
        adapter_info.backend,
        adapter_info.device_type,
        wgsl_language_features,
        back_only,
        back_only_kind,
        overlap,
        overlap_kind,
        background,
        background_kind,
    );

    Ok(Evidence { log })
}

fn probe(pixels: &[u8], x: u32, y: u32) -> [u8; 4] {
    let index = ((y * WIDTH + x) * COLOR_BYTES_PER_PIXEL) as usize;
    pixels[index..index + 4].try_into().unwrap()
}

fn classify(pixel: [u8; 4]) -> &'static str {
    if pixel[0] < 80 && pixel[1] < 80 && pixel[2] < 100 {
        "clear/background"
    } else if pixel[0] > pixel[2].saturating_add(20) {
        "front/orange"
    } else if pixel[2] > pixel[0].saturating_add(20) {
        "back/blue"
    } else {
        "clear/background"
    }
}
