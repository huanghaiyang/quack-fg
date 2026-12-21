//! GPU frame generation pipeline:
//!
//! ```text
//! color(A) ──► luma pyramid (full / half / quarter)
//! color(B) ──► luma pyramid (full / half / quarter)
//!
//! forward flow A→B :  coarse (1/4 res, full search ±16) → mid (1/2 res, ±4) → fine (full res, ±2) → 3x3 median
//!                     → per-pixel ±1 refinement (dense W x H flow field)
//! backward flow B→A:  same with A/B swapped
//!
//! interpolate(t)  :  for every pixel, dense per-pixel forward/backward flow with
//!                    forward-backward + photometric consistency checks,
//!                    warp the valid side(s) and cross-fade; occluded pixels use
//!                    the one valid side, fully unreliable pixels use the nearest frame.
//! ```
//!
//! Everything is compute-shader based (WGSL) and vendor agnostic; on Windows it
//! runs on the DX12 backend, which the NVIDIA driver implements natively.

use crate::gpu::Gpu;

pub const BLOCK: u32 = 8;

/// coarse, mid, fine pyramid levels
const COARSE_RADIUS: i32 = 16; // quarter-res px => ±64 px at full res
const MID_RADIUS: i32 = 4; // half-res px   => ±8 px
const FINE_RADIUS: i32 = 2; // full-res px   => ±2 px
/// Number of ping-pong propagation pairs (2 passes each) run per flow direction.
const PROPAGATE_PAIRS: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct FlowParams {
    a: [i32; 4],
    b: [i32; 4],
    c: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SmoothParams {
    a: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ValidateParams {
    a: [i32; 4],
    b: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplatParams {
    a: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ResolveParams {
    a: [i32; 4],
    b: [f32; 4],
    c: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RefineParams {
    a: [i32; 4],
}

fn bytes_of<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

fn ceil_div(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

/// Workgroup count for an 8x8 workgroup over a `w` x `h` grid.
fn groups(w: u32, h: u32) -> (u32, u32) {
    (ceil_div(w, 8).max(1), ceil_div(h, 8).max(1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpMode {
    Flow = 0,
    Blend = 1,
    CopyA = 2,
    CopyB = 3,
}

pub struct Tex {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

fn make_tex(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    label: &str,
) -> Tex {
    let width = width.max(1);
    let height = height.max(1);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Tex {
        texture,
        view,
        width,
        height,
    }
}

fn make_uniform(device: &wgpu::Device, size: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn tex_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn texture_binding(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn shader_module(device: &wgpu::Device, label: &str, source: &'static str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

/// Bind groups for one flow direction (A = `slot_a`, B = `slot_b`).
struct DirBindings {
    /// [0] color→luma0, [1] luma0→luma1, [2] luma1→luma2
    luma_a: [wgpu::BindGroup; 3],
    luma_b: [wgpu::BindGroup; 3],
    /// [0] coarse, [1] mid, [2] fine
    flow_fwd: [wgpu::BindGroup; 3],
    flow_bwd: [wgpu::BindGroup; 3],
    refine_fwd: wgpu::BindGroup,
    refine_bwd: wgpu::BindGroup,
    /// flow propagation ping-pong: 1 = pix -> tmp, 2 = tmp -> pix
    prop_fwd_1: wgpu::BindGroup,
    prop_fwd_2: wgpu::BindGroup,
    prop_bwd_1: wgpu::BindGroup,
    prop_bwd_2: wgpu::BindGroup,
    validate: wgpu::BindGroup,
    splat_a: wgpu::BindGroup,
    splat_b: wgpu::BindGroup,
    resolve: wgpu::BindGroup,
}

pub struct FrameGen {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub width: u32,
    pub height: u32,
    color_format: wgpu::TextureFormat,

    p_luma_color: wgpu::ComputePipeline,
    p_luma_down: wgpu::ComputePipeline,
    p_flow: wgpu::ComputePipeline,
    p_smooth: wgpu::ComputePipeline,
    p_refine: wgpu::ComputePipeline,
    p_propagate: wgpu::ComputePipeline,
    p_validate: wgpu::ComputePipeline,
    p_splat: wgpu::RenderPipeline,
    p_resolve: wgpu::ComputePipeline,

    /// input color frames (slot 0 / slot 1)
    color: [Tex; 2],
    /// luma pyramid per slot: [full, half, quarter]
    luma: [[Tex; 3]; 2],
    /// [coarse, mid, fine_raw, fine_smooth]
    flow_fwd: [Tex; 4],
    flow_bwd: [Tex; 4],
    /// dense per-pixel flow fields (W x H)
    flow_fwd_pix: Tex,
    flow_bwd_pix: Tex,
    /// propagation ping-pong scratch fields
    flow_fwd_tmp: Tex,
    flow_bwd_tmp: Tex,
    /// per-pixel motion validity masks (W x H, r32float)
    mask_a: Tex,
    mask_b: Tex,
    /// additive splat accumulation target (W x H, rgba16float)
    accum: Tex,
    /// interpolated result (Rgba8Unorm)
    out: Tex,
    _dummy_flow: Tex,

    _flow_bufs: [wgpu::Buffer; 3],
    _smooth_buf: wgpu::Buffer,
    _refine_buf: wgpu::Buffer,
    _validate_buf: wgpu::Buffer,
    splat_a_buf: wgpu::Buffer,
    splat_b_buf: wgpu::Buffer,
    resolve_buf: wgpu::Buffer,

    smooth_fwd_bg: wgpu::BindGroup,
    smooth_bwd_bg: wgpu::BindGroup,

    /// dirs[0]: A=slot0, B=slot1 ; dirs[1]: A=slot1, B=slot0
    dirs: [DirBindings; 2],

    /// cells for [coarse, mid, fine]
    flow_cells: [(u32, u32); 3],
    _smooth_sampler: wgpu::Sampler,
}

impl FrameGen {
    pub fn new(gpu: &Gpu, width: u32, height: u32, color_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let queue = &gpu.queue;
        assert!(width > 0 && height > 0, "frame dimensions must be non-zero");

        // ---------- dimensions ----------
        let hw = width.div_ceil(2);
        let hh = height.div_ceil(2);
        let qw = hw.div_ceil(2);
        let qh = hh.div_ceil(2);
        let luma_dims = [(width, height), (hw, hh), (qw, qh)];
        let cells_fine = (width.div_ceil(BLOCK), height.div_ceil(BLOCK));
        let cells_mid = (hw.div_ceil(BLOCK), hh.div_ceil(BLOCK));
        let cells_coarse = (qw.div_ceil(BLOCK), qh.div_ceil(BLOCK));
        let flow_cells = [cells_coarse, cells_mid, cells_fine];

        // ---------- shader modules & layouts ----------
        let m_luma_color = shader_module(device, "luma_color.wgsl", include_str!("../shaders/luma_color.wgsl"));
        let m_luma_down = shader_module(device, "luma_down.wgsl", include_str!("../shaders/luma_down.wgsl"));
        let m_flow = shader_module(device, "flow.wgsl", include_str!("../shaders/flow.wgsl"));
        let m_smooth = shader_module(device, "smooth.wgsl", include_str!("../shaders/smooth.wgsl"));
        let m_refine = shader_module(device, "refine.wgsl", include_str!("../shaders/refine.wgsl"));
        let m_propagate = shader_module(device, "propagate.wgsl", include_str!("../shaders/propagate.wgsl"));
        let m_validate = shader_module(device, "validate.wgsl", include_str!("../shaders/validate.wgsl"));
        let m_splat = shader_module(device, "splat.wgsl", include_str!("../shaders/splat.wgsl"));
        let m_resolve = shader_module(device, "resolve.wgsl", include_str!("../shaders/resolve.wgsl"));

        let bgl_luma_color = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("luma_color.bgl"),
            entries: &[
                tex_entry(0, true),
                storage_entry(1, wgpu::TextureFormat::R32Float),
            ],
        });
        let bgl_luma_down = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("luma_down.bgl"),
            entries: &[
                tex_entry(0, false),
                storage_entry(1, wgpu::TextureFormat::R32Float),
            ],
        });
        let bgl_flow = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flow.bgl"),
            entries: &[
                tex_entry(0, false),
                tex_entry(1, false),
                tex_entry(2, false),
                storage_entry(3, wgpu::TextureFormat::Rg32Float),
                uniform_entry(4),
            ],
        });
        let bgl_smooth = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth.bgl"),
            entries: &[
                tex_entry(0, false),
                storage_entry(1, wgpu::TextureFormat::Rg32Float),
                uniform_entry(2),
            ],
        });
        let bgl_refine = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("refine.bgl"),
            entries: &[
                tex_entry(0, false),
                tex_entry(1, false),
                tex_entry(2, false),
                storage_entry(3, wgpu::TextureFormat::Rg32Float),
                uniform_entry(4),
            ],
        });
        let bgl_propagate = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("propagate.bgl"),
            entries: &[
                tex_entry(0, false),
                tex_entry(1, false),
                tex_entry(2, false),
                storage_entry(3, wgpu::TextureFormat::Rg32Float),
                uniform_entry(4),
            ],
        });
        let bgl_validate = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("validate.bgl"),
            entries: &[
                tex_entry(0, false),
                tex_entry(1, false),
                tex_entry(2, false),
                tex_entry(3, false),
                storage_entry(4, wgpu::TextureFormat::R32Float),
                storage_entry(5, wgpu::TextureFormat::R32Float),
                uniform_entry(6),
            ],
        });
        let bgl_splat = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat.bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bgl_resolve = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve.bgl"),
            entries: &[
                tex_entry(0, false),
                tex_entry(1, false),
                tex_entry(2, false),
                tex_entry(3, false),
                tex_entry(4, false),
                tex_entry(5, false),
                tex_entry(6, false),
                storage_entry(7, wgpu::TextureFormat::Rgba8Unorm),
                uniform_entry(8),
            ],
        });

        let make_layout = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let pl_luma_color = make_layout("luma_color.pl", &bgl_luma_color);
        let pl_luma_down = make_layout("luma_down.pl", &bgl_luma_down);
        let pl_flow = make_layout("flow.pl", &bgl_flow);
        let pl_smooth = make_layout("smooth.pl", &bgl_smooth);
        let pl_refine = make_layout("refine.pl", &bgl_refine);
        let pl_propagate = make_layout("propagate.pl", &bgl_propagate);
        let pl_validate = make_layout("validate.pl", &bgl_validate);
        let pl_splat = make_layout("splat.pl", &bgl_splat);
        let pl_resolve = make_layout("resolve.pl", &bgl_resolve);

        let p_luma_color = compute_pipeline(device, "luma_color", &m_luma_color, &pl_luma_color);
        let p_luma_down = compute_pipeline(device, "luma_down", &m_luma_down, &pl_luma_down);
        let p_flow = compute_pipeline(device, "flow", &m_flow, &pl_flow);
        let p_smooth = compute_pipeline(device, "smooth", &m_smooth, &pl_smooth);
        let p_refine = compute_pipeline(device, "refine", &m_refine, &pl_refine);
        let p_propagate = compute_pipeline(device, "propagate", &m_propagate, &pl_propagate);
        let p_validate = compute_pipeline(device, "validate", &m_validate, &pl_validate);
        let p_resolve = compute_pipeline(device, "resolve", &m_resolve, &pl_resolve);
        let p_splat = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splat.pipeline"),
            layout: Some(&pl_splat),
            vertex: wgpu::VertexState {
                module: &m_splat,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::PointList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &m_splat,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // ---------- textures ----------
        let color: [Tex; 2] = [0, 1].map(|i| {
            make_tex(
                device,
                width,
                height,
                color_format,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                if i == 0 { "color0" } else { "color1" },
            )
        });
        let luma_usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let luma: [[Tex; 3]; 2] = [0, 1].map(|slot| {
            [0, 1, 2].map(|lvl| {
                make_tex(
                    device,
                    luma_dims[lvl].0,
                    luma_dims[lvl].1,
                    wgpu::TextureFormat::R32Float,
                    luma_usage,
                    "luma",
                )
            })
        });
        let flow_usage = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let make_flow_set = |name: &str| -> [Tex; 4] {
            [
                make_tex(device, cells_coarse.0, cells_coarse.1, wgpu::TextureFormat::Rg32Float, flow_usage, name),
                make_tex(device, cells_mid.0, cells_mid.1, wgpu::TextureFormat::Rg32Float, flow_usage, name),
                make_tex(device, cells_fine.0, cells_fine.1, wgpu::TextureFormat::Rg32Float, flow_usage, name),
                make_tex(device, cells_fine.0, cells_fine.1, wgpu::TextureFormat::Rg32Float, flow_usage, name),
            ]
        };
        let flow_fwd = make_flow_set("flow_fwd");
        let flow_bwd = make_flow_set("flow_bwd");
        let flow_fwd_pix = make_tex(device, width, height, wgpu::TextureFormat::Rg32Float, flow_usage, "flow_fwd_pix");
        let flow_bwd_pix = make_tex(device, width, height, wgpu::TextureFormat::Rg32Float, flow_usage, "flow_bwd_pix");
        let flow_fwd_tmp = make_tex(device, width, height, wgpu::TextureFormat::Rg32Float, flow_usage, "flow_fwd_tmp");
        let flow_bwd_tmp = make_tex(device, width, height, wgpu::TextureFormat::Rg32Float, flow_usage, "flow_bwd_tmp");
        let mask_usage =
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        let mask_a = make_tex(device, width, height, wgpu::TextureFormat::R32Float, mask_usage, "mask_a");
        let mask_b = make_tex(device, width, height, wgpu::TextureFormat::R32Float, mask_usage, "mask_b");
        let accum = make_tex(
            device,
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            "splat_accum",
        );
        let out = make_tex(
            device,
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            "interp_out",
        );
        let mut dummy_flow = make_tex(
            device,
            1,
            1,
            wgpu::TextureFormat::Rg32Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            "dummy_flow",
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_flow.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        // keep the field a plain Tex; nothing else needed
        dummy_flow.width = 1;
        dummy_flow.height = 1;

        // ---------- uniform buffers ----------
        let flow_bufs = [
            make_uniform(device, 48, "flow_params_coarse"),
            make_uniform(device, 48, "flow_params_mid"),
            make_uniform(device, 48, "flow_params_fine"),
        ];
        let smooth_buf = make_uniform(device, 16, "smooth_params");
        let refine_buf = make_uniform(device, 16, "refine_params");
        let validate_buf = make_uniform(device, 32, "validate_params");
        let splat_a_buf = make_uniform(device, 16, "splat_a_params");
        let splat_b_buf = make_uniform(device, 16, "splat_b_params");
        let resolve_buf = make_uniform(device, 48, "resolve_params");
        let refine_params = RefineParams {
            a: [width as i32, height as i32, cells_fine.0 as i32, cells_fine.1 as i32],
        };
        queue.write_buffer(&refine_buf, 0, bytes_of(&refine_params));
        let validate_params = ValidateParams {
            a: [width as i32, height as i32, 0, 0],
            b: [6.0, 0.15, 0.12, 256.0], // fb_abs, fb_rel, patch_tol (3x3 SAD sum), max_flow
        };
        queue.write_buffer(&validate_buf, 0, bytes_of(&validate_params));

        let coarse_params = FlowParams {
            a: [qw as i32, qh as i32, COARSE_RADIUS, 0],
            b: [1, 1, cells_coarse.0 as i32, cells_coarse.1 as i32],
            c: [1.0, 4.0, 0.0, 0.0],
        };
        let mid_params = FlowParams {
            a: [hw as i32, hh as i32, MID_RADIUS, 1],
            b: [cells_coarse.0 as i32, cells_coarse.1 as i32, cells_mid.0 as i32, cells_mid.1 as i32],
            c: [2.0, 2.0, 0.0, 0.0],
        };
        let fine_params = FlowParams {
            a: [width as i32, height as i32, FINE_RADIUS, 1],
            b: [cells_mid.0 as i32, cells_mid.1 as i32, cells_fine.0 as i32, cells_fine.1 as i32],
            c: [1.0, 1.0, 0.0, 0.0],
        };
        queue.write_buffer(&flow_bufs[0], 0, bytes_of(&coarse_params));
        queue.write_buffer(&flow_bufs[1], 0, bytes_of(&mid_params));
        queue.write_buffer(&flow_bufs[2], 0, bytes_of(&fine_params));

        let smooth_params = SmoothParams {
            a: [cells_fine.0 as i32, cells_fine.1 as i32, 0, 0],
        };
        queue.write_buffer(&smooth_buf, 0, bytes_of(&smooth_params));

        // ---------- sampler ----------
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // ---------- bind groups ----------
        fn make_bg(
            device: &wgpu::Device,
            label: &str,
            layout: &wgpu::BindGroupLayout,
            entries: &[wgpu::BindGroupEntry<'_>],
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        }

        let smooth_fwd_bg = make_bg(
            device,
            "smooth_fwd",
            &bgl_smooth,
            &[
                texture_binding(0, &flow_fwd[2].view),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&flow_fwd[3].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: smooth_buf.as_entire_binding(),
                },
            ],
        );
        let smooth_bwd_bg = make_bg(
            device,
            "smooth_bwd",
            &bgl_smooth,
            &[
                texture_binding(0, &flow_bwd[2].view),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&flow_bwd[3].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: smooth_buf.as_entire_binding(),
                },
            ],
        );

        let build_dir = |a: usize, b: usize, name: &str| -> DirBindings {
            let luma_a = [
                make_bg(
                    device,
                    &format!("{name}.luma_a0"),
                    &bgl_luma_color,
                    &[
                        texture_binding(0, &color[a].view),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&luma[a][0].view),
                        },
                    ],
                ),
                make_bg(
                    device,
                    &format!("{name}.luma_a1"),
                    &bgl_luma_down,
                    &[
                        texture_binding(0, &luma[a][0].view),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&luma[a][1].view),
                        },
                    ],
                ),
                make_bg(
                    device,
                    &format!("{name}.luma_a2"),
                    &bgl_luma_down,
                    &[
                        texture_binding(0, &luma[a][1].view),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&luma[a][2].view),
                        },
                    ],
                ),
            ];
            let luma_b = [
                make_bg(
                    device,
                    &format!("{name}.luma_b0"),
                    &bgl_luma_color,
                    &[
                        texture_binding(0, &color[b].view),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&luma[b][0].view),
                        },
                    ],
                ),
                make_bg(
                    device,
                    &format!("{name}.luma_b1"),
                    &bgl_luma_down,
                    &[
                        texture_binding(0, &luma[b][0].view),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&luma[b][1].view),
                        },
                    ],
                ),
                make_bg(
                    device,
                    &format!("{name}.luma_b2"),
                    &bgl_luma_down,
                    &[
                        texture_binding(0, &luma[b][1].view),
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&luma[b][2].view),
                        },
                    ],
                ),
            ];

            let flow_fwd_bgs = [
                make_bg(
                    device,
                    &format!("{name}.fwd_coarse"),
                    &bgl_flow,
                    &[
                        texture_binding(0, &luma[a][2].view),
                        texture_binding(1, &luma[b][2].view),
                        texture_binding(2, &dummy_flow.view),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&flow_fwd[0].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: flow_bufs[0].as_entire_binding(),
                        },
                    ],
                ),
                make_bg(
                    device,
                    &format!("{name}.fwd_mid"),
                    &bgl_flow,
                    &[
                        texture_binding(0, &luma[a][1].view),
                        texture_binding(1, &luma[b][1].view),
                        texture_binding(2, &flow_fwd[0].view),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&flow_fwd[1].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: flow_bufs[1].as_entire_binding(),
                        },
                    ],
                ),
                make_bg(
                    device,
                    &format!("{name}.fwd_fine"),
                    &bgl_flow,
                    &[
                        texture_binding(0, &luma[a][0].view),
                        texture_binding(1, &luma[b][0].view),
                        texture_binding(2, &flow_fwd[1].view),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&flow_fwd[2].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: flow_bufs[2].as_entire_binding(),
                        },
                    ],
                ),
            ];

            let flow_bwd_bgs = [
                make_bg(
                    device,
                    &format!("{name}.bwd_coarse"),
                    &bgl_flow,
                    &[
                        texture_binding(0, &luma[b][2].view),
                        texture_binding(1, &luma[a][2].view),
                        texture_binding(2, &dummy_flow.view),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&flow_bwd[0].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: flow_bufs[0].as_entire_binding(),
                        },
                    ],
                ),
                make_bg(
                    device,
                    &format!("{name}.bwd_mid"),
                    &bgl_flow,
                    &[
                        texture_binding(0, &luma[b][1].view),
                        texture_binding(1, &luma[a][1].view),
                        texture_binding(2, &flow_bwd[0].view),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&flow_bwd[1].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: flow_bufs[1].as_entire_binding(),
                        },
                    ],
                ),
                make_bg(
                    device,
                    &format!("{name}.bwd_fine"),
                    &bgl_flow,
                    &[
                        texture_binding(0, &luma[b][0].view),
                        texture_binding(1, &luma[a][0].view),
                        texture_binding(2, &flow_bwd[1].view),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&flow_bwd[2].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: flow_bufs[2].as_entire_binding(),
                        },
                    ],
                ),
            ];

            let refine_fwd = make_bg(
                device,
                &format!("{name}.refine_fwd"),
                &bgl_refine,
                &[
                    texture_binding(0, &luma[a][0].view),
                    texture_binding(1, &luma[b][0].view),
                    texture_binding(2, &flow_fwd[3].view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&flow_fwd_pix.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: refine_buf.as_entire_binding(),
                    },
                ],
            );
            let refine_bwd = make_bg(
                device,
                &format!("{name}.refine_bwd"),
                &bgl_refine,
                &[
                    texture_binding(0, &luma[b][0].view),
                    texture_binding(1, &luma[a][0].view),
                    texture_binding(2, &flow_bwd[3].view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&flow_bwd_pix.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: refine_buf.as_entire_binding(),
                    },
                ],
            );

            let prop_fwd_1 = make_bg(
                device,
                &format!("{name}.prop_fwd_1"),
                &bgl_propagate,
                &[
                    texture_binding(0, &luma[a][0].view),
                    texture_binding(1, &luma[b][0].view),
                    texture_binding(2, &flow_fwd_pix.view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&flow_fwd_tmp.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: refine_buf.as_entire_binding(),
                    },
                ],
            );
            let prop_fwd_2 = make_bg(
                device,
                &format!("{name}.prop_fwd_2"),
                &bgl_propagate,
                &[
                    texture_binding(0, &luma[a][0].view),
                    texture_binding(1, &luma[b][0].view),
                    texture_binding(2, &flow_fwd_tmp.view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&flow_fwd_pix.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: refine_buf.as_entire_binding(),
                    },
                ],
            );
            let prop_bwd_1 = make_bg(
                device,
                &format!("{name}.prop_bwd_1"),
                &bgl_propagate,
                &[
                    texture_binding(0, &luma[b][0].view),
                    texture_binding(1, &luma[a][0].view),
                    texture_binding(2, &flow_bwd_pix.view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&flow_bwd_tmp.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: refine_buf.as_entire_binding(),
                    },
                ],
            );
            let prop_bwd_2 = make_bg(
                device,
                &format!("{name}.prop_bwd_2"),
                &bgl_propagate,
                &[
                    texture_binding(0, &luma[b][0].view),
                    texture_binding(1, &luma[a][0].view),
                    texture_binding(2, &flow_bwd_tmp.view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&flow_bwd_pix.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: refine_buf.as_entire_binding(),
                    },
                ],
            );

            let validate = make_bg(
                device,
                &format!("{name}.validate"),
                &bgl_validate,
                &[
                    texture_binding(0, &flow_fwd_pix.view),
                    texture_binding(1, &flow_bwd_pix.view),
                    texture_binding(2, &luma[a][0].view),
                    texture_binding(3, &luma[b][0].view),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&mask_a.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&mask_b.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: validate_buf.as_entire_binding(),
                    },
                ],
            );
            let splat_a = make_bg(
                device,
                &format!("{name}.splat_a"),
                &bgl_splat,
                &[
                    texture_binding(0, &flow_fwd_pix.view),
                    texture_binding(1, &color[a].view),
                    texture_binding(2, &mask_a.view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: splat_a_buf.as_entire_binding(),
                    },
                ],
            );
            let splat_b = make_bg(
                device,
                &format!("{name}.splat_b"),
                &bgl_splat,
                &[
                    texture_binding(0, &flow_bwd_pix.view),
                    texture_binding(1, &color[b].view),
                    texture_binding(2, &mask_b.view),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: splat_b_buf.as_entire_binding(),
                    },
                ],
            );
            let resolve = make_bg(
                device,
                &format!("{name}.resolve"),
                &bgl_resolve,
                &[
                    texture_binding(0, &accum.view),
                    texture_binding(1, &color[a].view),
                    texture_binding(2, &color[b].view),
                    texture_binding(3, &flow_fwd_pix.view),
                    texture_binding(4, &flow_bwd_pix.view),
                    texture_binding(5, &mask_a.view),
                    texture_binding(6, &mask_b.view),
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&out.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: resolve_buf.as_entire_binding(),
                    },
                ],
            );

            DirBindings {
                luma_a,
                luma_b,
                flow_fwd: flow_fwd_bgs,
                flow_bwd: flow_bwd_bgs,
                refine_fwd,
                refine_bwd,
                prop_fwd_1,
                prop_fwd_2,
                prop_bwd_1,
                prop_bwd_2,
                validate,
                splat_a,
                splat_b,
                resolve,
            }
        };

        let dirs = [build_dir(0, 1, "d01"), build_dir(1, 0, "d10")];

        Self {
            device: device.clone(),
            queue: queue.clone(),
            width,
            height,
            color_format,
            p_luma_color,
            p_luma_down,
            p_flow,
            p_smooth,
            p_refine,
            p_propagate,
            p_validate,
            p_splat,
            p_resolve,
            color,
            luma,
            flow_fwd,
            flow_bwd,
            flow_fwd_pix,
            flow_bwd_pix,
            flow_fwd_tmp,
            flow_bwd_tmp,
            mask_a,
            mask_b,
            accum,
            out,
            _dummy_flow: dummy_flow,
            _flow_bufs: flow_bufs,
            _smooth_buf: smooth_buf,
            _refine_buf: refine_buf,
            _validate_buf: validate_buf,
            splat_a_buf,
            splat_b_buf,
            resolve_buf,
            smooth_fwd_bg,
            smooth_bwd_bg,
            dirs,
            flow_cells,
            _smooth_sampler: sampler,
        }
    }

    pub fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    pub fn out_view(&self) -> &wgpu::TextureView {
        &self.out.view
    }

    pub fn out_texture(&self) -> &wgpu::Texture {
        &self.out.texture
    }

    /// Smoothed forward (true) or backward (false) flow cell texture, RG32Float, full-res pixels.
    pub fn flow_texture(&self, forward: bool) -> &wgpu::Texture {
        if forward {
            &self.flow_fwd[3].texture
        } else {
            &self.flow_bwd[3].texture
        }
    }

    pub fn fine_cells(&self) -> (u32, u32) {
        self.flow_cells[2]
    }

    /// Dense per-pixel forward (true) or backward (false) flow field, RG32Float, W x H.
    pub fn pixel_flow_texture(&self, forward: bool) -> &wgpu::Texture {
        if forward {
            &self.flow_fwd_pix.texture
        } else {
            &self.flow_bwd_pix.texture
        }
    }

    /// Motion validity mask for frame A (true) or B (false), R32Float, W x H.
    pub fn mask_texture(&self, a_side: bool) -> &wgpu::Texture {
        if a_side {
            &self.mask_a.texture
        } else {
            &self.mask_b.texture
        }
    }

    /// Additive splat accumulation target, Rgba16Float (rgb = color*weight, a = weight).
    pub fn accum_texture(&self) -> &wgpu::Texture {
        &self.accum.texture
    }

    /// Upload a tightly packed frame (width*height*4 bytes) into color slot 0 or 1.
    pub fn upload(&self, slot: usize, data: &[u8]) {
        debug_assert_eq!(data.len(), (self.width * self.height * 4) as usize);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color[slot].texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 4),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Record luminance pyramids + forward/backward optical flow for `dirs[dir]`.
    pub fn record_flow(&self, encoder: &mut wgpu::CommandEncoder, dir: usize) {
        let d = &self.dirs[dir];

        // color -> luma0 (both frames)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("luma_color"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_luma_color);
            let (gx, gy) = groups(self.luma[0][0].width, self.luma[0][0].height);
            for bg in [&d.luma_a[0], &d.luma_b[0]] {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }

        // luma0 -> luma1 -> luma2 (both frames)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("luma_down"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_luma_down);
            for bgs in [&d.luma_a, &d.luma_b] {
                for lvl in 1..3usize {
                    pass.set_bind_group(0, &bgs[lvl], &[]);
                    let (gx, gy) = groups(self.luma[0][lvl].width, self.luma[0][lvl].height);
                    pass.dispatch_workgroups(gx, gy, 1);
                }
            }
        }

        // forward flow: coarse -> mid -> fine
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flow_fwd"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_flow);
            for (lvl, bg) in d.flow_fwd.iter().enumerate() {
                pass.set_bind_group(0, bg, &[]);
                let (gx, gy) = groups(self.flow_cells[lvl].0, self.flow_cells[lvl].1);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
        // forward median
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("smooth_fwd"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_smooth);
            pass.set_bind_group(0, &self.smooth_fwd_bg, &[]);
            let (gx, gy) = groups(self.flow_cells[2].0, self.flow_cells[2].1);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        // backward flow
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flow_bwd"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_flow);
            for (lvl, bg) in d.flow_bwd.iter().enumerate() {
                pass.set_bind_group(0, bg, &[]);
                let (gx, gy) = groups(self.flow_cells[lvl].0, self.flow_cells[lvl].1);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("smooth_bwd"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_smooth);
            pass.set_bind_group(0, &self.smooth_bwd_bg, &[]);
            let (gx, gy) = groups(self.flow_cells[2].0, self.flow_cells[2].1);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        // per-pixel refinement of the smoothed block flow (dense W x H fields)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refine"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_refine);
            let (gx, gy) = groups(self.width, self.height);
            pass.set_bind_group(0, &d.refine_fwd, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
            pass.set_bind_group(0, &d.refine_bwd, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        // per-pixel flow propagation: neighbour-flow candidates graft accurate
        // object motion onto boundary pixels (pairs of passes keep the result in flow_*_pix)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("propagate"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_propagate);
            let (gx, gy) = groups(self.width, self.height);
            for _ in 0..PROPAGATE_PAIRS {
                pass.set_bind_group(0, &d.prop_fwd_1, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                pass.set_bind_group(0, &d.prop_bwd_1, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                pass.set_bind_group(0, &d.prop_fwd_2, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                pass.set_bind_group(0, &d.prop_bwd_2, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }

        // motion validity masks (forward/backward consistency + photometric check)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("validate"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.p_validate);
            pass.set_bind_group(0, &d.validate, &[]);
            let (gx, gy) = groups(self.width, self.height);
            pass.dispatch_workgroups(gx, gy, 1);
        }
    }

    /// Record the frame interpolation into `self.out`.
    ///
    /// `t` in (0, 1) with `InterpMode::Flow` runs the forward mesh warp (A and B
    /// splatted into the accumulation buffer) followed by the resolve pass.
    pub fn record_interp(&self, encoder: &mut wgpu::CommandEncoder, dir: usize, t: f32, mode: InterpMode) {
        let d = &self.dirs[dir];
        let t = t.clamp(0.0, 1.0);
        let w = self.width as f32;
        let h = self.height as f32;
        let splat_a = SplatParams { a: [t, t, w, h] };
        let splat_b = SplatParams {
            a: [1.0 - t, 1.0 - t, w, h],
        };
        self.queue.write_buffer(&self.splat_a_buf, 0, bytes_of(&splat_a));
        self.queue.write_buffer(&self.splat_b_buf, 0, bytes_of(&splat_b));
        let resolve = ResolveParams {
            a: [self.width as i32, self.height as i32, 0, 0],
            b: [t, 0.0, 0.0, 0.0],
            c: [mode as u32, 0, 0, 0],
        };
        self.queue.write_buffer(&self.resolve_buf, 0, bytes_of(&resolve));

        if mode == InterpMode::Flow && t > 0.0 && t < 1.0 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splat"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.accum.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.p_splat);
            let verts = self.width * self.height;
            pass.set_bind_group(0, &d.splat_a, &[]);
            pass.draw(0..verts, 0..1);
            pass.set_bind_group(0, &d.splat_b, &[]);
            pass.draw(0..verts, 0..1);
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resolve"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.p_resolve);
        pass.set_bind_group(0, &d.resolve, &[]);
        let (gx, gy) = groups(self.width, self.height);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}