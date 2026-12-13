//! wgpu setup. Each frame:
//!   1. rasterize the chunk meshes into a G-buffer (position, normal, material)
//!   2. compute passes light every pixel by tracing rays through the voxel
//!      trees (sun shadows, bounce light), reuse last frame's lighting for
//!      the same surface points, and blur what is still noisy
//!   3. a fullscreen pass tonemaps the result to the window
//!
//! Chunk data lives in growable pools that are patched in place.

use crate::chunk::{Node, Vert};
use crate::occlusion::{DepthReduce, Occluders};
use crate::stream::{MAX_RINGS, View};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct RingU {
    /// Camera position in this ring's cell coordinates (always 0..ring width).
    pub cam: [f32; 3],
    /// Cell size in cm.
    pub cell: f32,
    /// World chunk coordinate of the window's minimum corner.
    pub origin: [i32; 3],
    /// Width of this ring in chunks.
    pub chunks: u32,
    /// Converts a position in this ring to the next coarser one: p / 4 + to_next.
    pub to_next: [f32; 3],
    /// Distance (cm) at which this ring hands over to the next coarser one; 0 = never.
    pub fade: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct Params {
    pub width: u32,
    pub height: u32,
    pub frame: u32,
    pub samples: u32,
    pub gamma_correct: u32,
    pub exposure: f32,
    pub num_rings: u32,
    pub ring_chunks: u32,
    pub lod_primary: f32,
    pub lod_secondary: f32,
    pub max_bounces: u32,
    /// 0 = rasterized smooth mesh lit by voxel rays, 1 = pure voxel ray tracing.
    pub mode: u32,
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub sun_dir: [f32; 4],
    /// Last frame's camera axes (w of fwd = tan(fov / 2)).
    pub prev_right: [f32; 4],
    pub prev_up: [f32; 4],
    pub prev_fwd: [f32; 4],
    /// Camera movement since last frame in cm; w = history length cap (0 = denoiser off).
    pub cam_delta: [f32; 4],
    /// x = feature switches (bit mask), y = 1 when the light is the moon, z = sine of the sun's height,
    /// w = lighting scale (1 = full resolution, 2 = half).
    pub misc: [f32; 4],
    /// Lamp position relative to the camera (cm); w = brightness.
    pub lamp: [f32; 4],
    /// x = month (0 to 12, 0 = the start of January), y = the sun's strength, z = how wintry its course is (0 to 1), w = hour of the day (-1 = sun placed by hand).
    pub season: [f32; 4],
    /// The weather (see weather.rs), six rows:
    /// 0: share of the sky under low cloud, rain or snow (0 to 1), fog, mist over low ground;
    /// 1: temperature at the lake (C), how wet the ground is, how far the lake is frozen, lightning's brightness now;
    /// 2: how far the clouds have drifted (x, z, cm), their base above the lake and the layer's depth (cm);
    /// 3: their kind (0 layer, 0.5 heaps, 1 storm towers), their density, the high cirrus, the mean share of sunlight they let through;
    /// 4: the lightning's foot relative to the camera (x, -, z; cm) with storminess in y, and its seed (-1: none) in w;
    /// 5: how far rain is blown sideways per cm of fall (x, z), strength of sun rays in the haze, lightning held a few frames.
    pub wx: [[f32; 4]; 7],
    /// Snow lying, cm, at 16 heights above the lake, 30 m apart.
    pub snow: [[f32; 4]; 4],
    /// The night sky (sky.rs): its three axes as world directions (with, in w: the moon's lit share,
    /// tonight's meteor shower 0 to 1, which shower), toward the moon (w: its size), toward the sky's sun.
    pub sky: [[f32; 4]; 5],
    /// The pictures of the rivers (water.rs): for each, its corner from the camera
    /// (x, z; cm), a texel's size (cm) and how many texels it has to a side.
    /// The volume the running water is drawn from (flow.rs): its corner from the camera (cm) and a cell's
    /// size (cm); and the same corner in the world, in cells (wrapped: only the noise on the water uses it).
    pub vol: [f32; 4],
    pub vol_at: [f32; 4],
    pub rings: [RingU; MAX_RINGS],
    /// What is on its way down, this frame and last (see `write_bodies`, and `Body`
    /// in common.wgsl). The renderer fills them in.
    pub bodies: [[f32; 12]; BODIES],
    pub prev_bodies: [[f32; 12]; BODIES],
}

/// The lighting shader is long, so it lives in several files that are compiled
/// as one (WGSL has no `include`, and does not mind the order of declarations).
const LIGHTING_PARTS: &[&str] = &[
    include_str!("shaders/lighting_core.wgsl"), // data, random numbers, the voxel ray tracer
    include_str!("shaders/materials.wgsl"),     // colours, sky and clouds, surface detail
    include_str!("shaders/light_pass.wgsl"),    // sun, lamp, bounce light, water mirror (`voxel_rays`, `light_find`, `light_rays`, `light_store`)
    include_str!("shaders/denoise.wgsl"),       // edge-aware blur (`atrous0..3`)
    include_str!("shaders/composite.wgsl"),     // final shading at full resolution (`composite`)
    include_str!("shaders/bloom.wgsl"),         // glow around bright things
];

/// A complete shader: the shared declarations followed by the given parts.
fn shader(parts: &[&str]) -> String {
    let mut src = String::from(include_str!("shaders/common.wgsl"));
    for p in parts {
        src.push('\n');
        src.push_str(p);
    }
    src
}

/// Meshes that are not a chunk of the world's: the pieces of a tree on its way down
/// (fall.rs). Their entries in the instance buffer come after the chunks'.
pub const LOOSE_INSTANCES: usize = 4096;
/// How many things can be on their way down at once, each with a pose of its own for
/// `vs` in mesh.wgsl (pose 0 is "where it was made": the chunks').
pub const BODIES: usize = 16;
/// The pose of a body that has not moved.
pub const STILL_BODY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// One chunk mesh to draw.
#[derive(Clone, Copy)]
pub struct Draw {
    pub first_index: u32,
    pub index_count: u32,
    /// The first `one_sided` of those indices are triangles that only show
    /// their outer face; the rest show both (see `ChunkMesh`).
    pub one_sided: u32,
    /// The last `water` of them are the water's surface, drawn in a pass of their own.
    pub water: u32,
    pub base_vertex: i32,
    /// Slot index: selects the chunk's entry in the instance buffer.
    pub instance: u32,
}

/// The on-screen readout: 8 lines of 20 characters, stored after the image.
pub const OVERLAY_CHARS: usize = 220;
/// The viewer's list of samples, down the left of the window (drawn by
/// `menu_panel` in blit.wgsl, which has the same numbers): at most this
/// many lines of this many characters. In the buffer: eight numbers (see
/// `write_menu`), the characters, then one number a line (1: a heading).
pub const MENU_ROWS: usize = 64;
pub const MENU_COLS: usize = 16;
/// Its measures, in dots (a dot is `height / 360` pixels): the panel's
/// width, where the first line starts, a line's height, and the scroll
/// bar's left and right edges.
pub const MENU_WIDTH: u32 = 76;
pub const MENU_TOP: u32 = 8;
pub const MENU_LINE: u32 = 9;
pub const MENU_BAR: (u32, u32) = (71, 74);

/// The readout's and the menu's lettering: a character's place in the font of blit.wgsl.
fn glyph_code(ch: char) -> f32 {
    (match ch {
        '0'..='9' => ch as u32 - '0' as u32,
        'A'..='Z' => ch as u32 - 'A' as u32 + 10,
        'a'..='z' => ch as u32 - 'a' as u32 + 10,
        '.' => 36,
        ':' => 37,
        '/' => 39,
        '-' => 40,
        _ => 38,
    }) as f32
}
/// The squares drawn for falling rain and snow: 2 kinds x 3 grids x 16^3 cells x 2 to a cell (see `vs_fall` in blit.wgsl).
const FALL_INSTANCES: u32 = 2 * 3 * 16 * 16 * 16 * 2;

const GPOS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const GNRM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Which side of a one-sided triangle is dropped. The mesher winds triangles
/// counter-clockwise seen from outside; see `ChunkMesh`.
const CULL_FACE: Option<wgpu::Face> = Some(wgpu::Face::Back);

/// Measures how long the GPU spends in each pass (where the GPU supports it).
struct GpuTimer {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    /// 0 = idle, 1 = waiting for the readback, 2 = readback ready
    state: Arc<std::sync::atomic::AtomicU8>,
    ns_per_tick: f32,
    /// Milliseconds: mesh pass, then lighting split into trace / denoise /
    /// shade / bloom, then the display pass.
    ms: [f32; 6],
}

struct GBuffer {
    pos: wgpu::TextureView,
    nrm: wgpu::TextureView,
    depth: wgpu::TextureView,
    /// The water in front of the ground, per pixel: how far off its surface
    /// is (below 0: none), its velocity (x, z; cm/s), and how far across a
    /// stream the point is (-1: still water). See `fs_water` in mesh.wgsl.
    water: wgpu::TextureView,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// voxel_rays, light_find, light_rays, light_store, atrous0..3 (lighting resolution), composite and taa (full), exposure meter and bloom passes (quarter)
    compute_pipelines: Vec<wgpu::ComputePipeline>,
    compute_bgl: wgpu::BindGroupLayout,
    /// The repeating 3D texture of fine rock detail, and how it is sampled.
    detail: ([wgpu::TextureView; 3], wgpu::Sampler),
    /// The repeating 3D noise the clouds are carved from (see clouds.rs).
    cloud_noise: wgpu::TextureView,
    /// Two bind groups: the history buffers swap roles every frame.
    compute_bg: [wgpu::BindGroup; 2],
    parity: std::cell::Cell<usize>,
    hist: [wgpu::Buffer; 2],
    pixel_queue: [wgpu::Buffer; 2],
    params_buf: wgpu::Buffer,
    nodes_buf: wgpu::Buffer,
    mats_buf: wgpu::Buffer,
    grid_buf: wgpu::Buffer,
    accum_buf: wgpu::Buffer,
    /// Where no rain falls (shelter.rs), for the display pass.
    shelter_buf: wgpu::Buffer,
    /// The viewer's list of samples (see `MENU_ROWS`), for the display pass.
    menu_buf: wgpu::Buffer,
    /// Is anything falling (and the world on show)? Then the display pass draws it.
    fall_on: bool,
    verts_buf: wgpu::Buffer,
    idx_buf: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    /// See `write_rest_poses` and `write_rests`.
    rests_buf: wgpu::Buffer,
    chunk_rests_buf: wgpu::Buffer,
    /// The poses of what is on its way down, this frame and last (see `write_bodies`).
    bodies: [[f32; 12]; BODIES],
    prev_bodies: [[f32; 12]; BODIES],
    /// The running water's surface (flow.rs): vertices, indices, an instance
    /// per chunk of water, and the draws (first index, count, first vertex, instance).
    /// Running water (water_vol.wgsl): how full each cell near the camera is, what the water is
    /// like there, and a box for each cell with a piece of the surface in it.
    vol_tex: [wgpu::Texture; 2],
    vol_bg: wgpu::BindGroup,
    vol_pipeline: wgpu::RenderPipeline,
    vol_boxes: Option<wgpu::Buffer>,
    vol_count: u32,
    /// The rows and slices of the water's volume that were last sent (all of it, before any was).
    vol_used: [[u32; 2]; 2],
    /// One draw record per visible chunk, so all chunks go to the GPU in one
    /// call. None if the GPU cannot do that (or VOXEL_NO_BATCH is set): then
    /// each chunk is its own draw call.
    indirect_buf: Option<wgpu::Buffer>,
    /// Two versions of the mesh pipeline: one that drops triangles facing
    /// away from the camera (solid ground, rock, walls), one that draws both
    /// sides (tree crowns, skirts, blades, leaves).
    mesh_pipeline: [wgpu::RenderPipeline; 2],
    /// The water's surface, into `GBuffer::water`.
    water_pipeline: wgpu::RenderPipeline,
    mesh_bg: wgpu::BindGroup,
    gbuffer: GBuffer,
    max_pool_bytes: u64,
    max_mesh_bytes: u64,
    pub width: u32,
    pub height: u32,
    surface: Option<SurfaceState>,
    offscreen: Option<Offscreen>,
    timer: Option<GpuTimer>,
    /// Occlusion culling (see occlusion.rs): the pass that reduces each
    /// frame's depth, the view to capture this frame with (None = do not),
    /// and the latest grid to have come back.
    occl: DepthReduce,
    pub occl_view: Option<View>,
    occluders: Option<Occluders>,
}

/// Headless stand-in for the window: the display pass renders into a texture.
struct Offscreen {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    pipeline: wgpu::RenderPipeline,
    fall: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
}

struct SurfaceState {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    fall: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
    gamma_correct: bool,
}

fn storage_entry(binding: u32, vis: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Compile a shader. If it does not compile, say where and why (wgpu's own
/// message says neither) and stop.
fn shader_module(device: &wgpu::Device, label: &str, source: String) -> wgpu::ShaderModule {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let desc = wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.as_str().into()) };
    // Without the counter that wgpu adds to every loop of a shader so that none can run for
    // ever (64 bits, tested at each turn, in the rays' traversal too). These shaders are our
    // own and every loop of theirs ends by its own count. Measured at 1280 x 720, three runs
    // each: mesh 4.25 -> 3.43 ms, trace 4.68 -> 4.10, shade 2.94 -> 2.67, 1.8 ms a frame in
    // all. (`KARST_LOOPS_BOUNDED=1` puts the counters back, to tell a loop that hangs the
    // graphics card from anything else. Reads outside arrays are still checked.)
    let checks = wgpu::ShaderRuntimeChecks { force_loop_bounding: std::env::var_os("KARST_LOOPS_BOUNDED").is_some(), ..wgpu::ShaderRuntimeChecks::checked() };
    // SAFETY: the shaders are the program's own (src/shaders), and none has a loop without an end.
    let module = unsafe { device.create_shader_module_trusted(desc, checks) };
    if pollster::block_on(scope.pop()).is_some() {
        for m in pollster::block_on(module.get_compilation_info()).messages {
            let line = m.location.map_or(0, |l| l.line_number as usize);
            eprintln!("shader '{label}', line {line}: {}", m.message);
            for (i, text) in source.lines().enumerate().skip(line.saturating_sub(3)).take(5) {
                eprintln!("{:5} | {text}", i + 1);
            }
        }
        panic!("the '{label}' shader does not compile");
    }
    module
}

fn uniform_entry(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const COPY: wgpu::BufferUsages = wgpu::BufferUsages::COPY_DST.union(wgpu::BufferUsages::COPY_SRC);
const POOL_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(COPY);
const VERT_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::VERTEX.union(COPY);
const IDX_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::INDEX.union(COPY);

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl Renderer {
    /// `window` = None for headless (screenshot) mode.
    pub async fn new(
        instance: wgpu::Instance,
        window: Option<Arc<winit::window::Window>>,
        width: u32,
        height: u32,
        grid_words: usize,
    ) -> Self {
        let slots = grid_words;
        let surface = window.map(|w| instance.create_surface(w).expect("create surface"));
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface.as_ref(),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("no suitable GPU adapter");
        let info = adapter.get_info();
        let limits = adapter.limits();
        let max_pool_bytes = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size).min(3 << 30) & !0xFFFF;
        let max_mesh_bytes = limits.max_buffer_size.min(3 << 30) & !0xFFFF;
        println!("GPU: {} ({:?}), up to {} MB per pool", info.name, info.backend, max_pool_bytes >> 20);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                required_features: adapter.features() & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::INDIRECT_FIRST_INSTANCE),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .expect("request device");

        let cs = wgpu::ShaderStages::COMPUTE;
        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trace bgl"),
            entries: &[
                uniform_entry(0, cs),
                storage_entry(1, cs, true),
                storage_entry(2, cs, true),
                storage_entry(3, cs, true),
                storage_entry(4, cs, false),
                storage_entry(5, cs, false),
                texture_entry(6),
                texture_entry(7),
                storage_entry(8, cs, true),
                storage_entry(9, cs, false),
                storage_entry(14, cs, false),
                storage_entry(17, cs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: cs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // The clouds' noise (see clouds.rs).
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let trace_module = shader_module(&device, "lighting", shader(LIGHTING_PARTS));
        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("trace layout"),
            bind_group_layouts: &[Some(&compute_bgl)],
            immediate_size: 0,
        });
        let compute_pipelines = ["voxel_rays", "light_find", "light_rays", "light_store", "atrous0", "atrous1", "atrous2", "atrous3", "composite", "taa", "meter", "bloom_down", "bloom_h", "bloom_v", "bloom_h", "bloom_v"]
            .into_iter()
            .map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&compute_layout),
                    module: &trace_module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();

        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let dst = wgpu::BufferUsages::COPY_DST;
        let params_buf = buffer("params", std::mem::size_of::<Params>() as u64, wgpu::BufferUsages::UNIFORM | dst);
        let nodes_buf = buffer("nodes", (16u64 << 20).min(max_pool_bytes), POOL_USAGE);
        let mats_buf = buffer("mats", (32u64 << 20).min(max_pool_bytes), POOL_USAGE);
        let grid_buf = buffer("grid", grid_words as u64 * 4, wgpu::BufferUsages::STORAGE | dst);
        let accum_buf = Self::make_accum(&device, width, height);
        let shelter_buf = buffer("shelter", (crate::shelter::N * crate::shelter::N) as u64 * 8, wgpu::BufferUsages::STORAGE | dst);
        queue.write_buffer(&shelter_buf, 0, bytemuck::cast_slice(&[vec![-1.0e9f32; (crate::shelter::N * crate::shelter::N) as usize], vec![0.0; (crate::shelter::N * crate::shelter::N) as usize]].concat()));
        // (All zeros: no menu.)
        let menu_buf = buffer("menu", ((8 + MENU_ROWS * MENU_COLS + MENU_ROWS) * 4) as u64, wgpu::BufferUsages::STORAGE | dst);
        let verts_buf = buffer("mesh vertices", (32u64 << 20).min(max_mesh_bytes), VERT_USAGE);
        let idx_buf = buffer("mesh indices", (16u64 << 20).min(max_mesh_bytes), IDX_USAGE);
        let inst_buf = buffer("chunk instances", (slots as usize + LOOSE_INSTANCES) as u64 * 16, wgpu::BufferUsages::VERTEX | dst);
        let batch = device.features().contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) && std::env::var_os("VOXEL_NO_BATCH").is_none();
        println!("chunk draws: {}", if batch { "batched into one call" } else { "one call per chunk" });
        // Room for two draws per chunk: its one-sided and its two-sided triangles.
        let indirect_buf = batch.then(|| buffer("chunk draws", (slots as usize + LOOSE_INSTANCES) as u64 * 60, wgpu::BufferUsages::INDIRECT | dst));
        let gbuffer = Self::make_gbuffer(&device, width, height);
        let occl = DepthReduce::new(&device, &gbuffer.pos, width, height);
        let hist = [Self::make_hist(&device, width, height), Self::make_hist(&device, width, height)];
        let pixel_queue = Self::make_queue(&device, width, height);
        let detail = Self::make_detail(&device, &queue);
        let cloud_noise = Self::make_cloud_noise(&device, &queue);
        // The pieces of felled trees at rest: where each lies (see `write_rest_poses`),
        // and which of them each chunk's vertices are marked with (`write_rests`).
        let rests_buf = buffer("rest poses", crate::felled::RESTS as u64 * 48, wgpu::BufferUsages::STORAGE | dst);
        let chunk_rests_buf = buffer("chunk rests", slots as u64 * crate::chunk::RESTS_PER_CHUNK as u64 * 4, wgpu::BufferUsages::STORAGE | dst);
        let compute_bg = Self::make_compute_bgs(
            &device, &compute_bgl, &params_buf, &nodes_buf, &mats_buf, &grid_buf, &accum_buf, &gbuffer, &hist, &pixel_queue, &detail, &cloud_noise, &rests_buf,
        );

        // Mesh -> G-buffer pipeline.
        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT), storage_entry(1, wgpu::ShaderStages::VERTEX, true), storage_entry(2, wgpu::ShaderStages::VERTEX, true)],
        });
        let mesh_module = shader_module(&device, "mesh", shader(&[include_str!("shaders/mesh.wgsl")]));
        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh layout"),
            bind_group_layouts: &[Some(&mesh_bgl)],
            immediate_size: 0,
        });
        let mesh_pipeline = [CULL_FACE, None].map(|cull_mode| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &mesh_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: 12,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Uint16x4, 1 => Snorm8x4],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: 16,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![2 => Sint32x4],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mesh_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(GPOS_FORMAT.into()), Some(GNRM_FORMAT.into())],
            }),
            primitive: wgpu::PrimitiveState { cull_mode, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater), // reversed depth: precise from 5 cm to the horizon
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        }));
        // The water's surface: the same vertices, seen from above only (from
        // under water there is no surface to shade), nearest first by the
        // ground's own depth buffer, so that it is hidden by whatever
        // stands in front of it.
        let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &mesh_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: 12,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Uint16x4, 1 => Snorm8x4],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: 16,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![2 => Sint32x4],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mesh_module,
                entry_point: Some("fs_water"),
                compilation_options: Default::default(),
                targets: &[Some(GPOS_FORMAT.into())],
            }),
            primitive: wgpu::PrimitiveState { cull_mode: CULL_FACE, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let mesh_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh bg"),
            layout: &mesh_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: chunk_rests_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: rests_buf.as_entire_binding() }],
        });

        // Running water, out of a volume: see water_vol.wgsl.
        let vol_tex = [(crate::flow::VOL, wgpu::TextureFormat::R8Unorm), (crate::flow::VOL.map(|n| n / 2), wgpu::TextureFormat::Rgba8Unorm)].map(|(n, format)| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("running water"),
                size: wgpu::Extent3d { width: n[0] as u32, height: n[1] as u32, depth_or_array_layers: n[2] as u32 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                texture_binding_view_dimension: None,
                view_formats: &[],
            })
        });
        let vol_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("running water sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let tex3d = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false },
            count: None,
        };
        let samp = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let vol_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("running water bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT), tex3d(1), tex3d(2), samp(3), tex3d(4), samp(5)],
        });
        let vol_views = [vol_tex[0].create_view(&Default::default()), vol_tex[1].create_view(&Default::default())];
        let vol_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("running water bg"),
            layout: &vol_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vol_views[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&vol_views[1]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&vol_samp) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&cloud_noise) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&detail.1) },
            ],
        });
        let vol_module = shader_module(&device, "running water", shader(&[include_str!("shaders/water_vol.wgsl")]));
        let vol_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("running water layout"),
            bind_group_layouts: &[Some(&vol_bgl)],
            immediate_size: 0,
        });
        // (The far sides of the boxes are drawn, so that a box the camera stands in is drawn too;
        // each pixel writes the depth of the water it finds, not the box's.)
        // (Only the far sides: `vs_vol` winds the faces clockwise seen from outside, so those are
        // the front faces here. With both sides drawn every pixel of a box followed its ray twice,
        // to the same answer.)
        let vol_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("running water"),
            layout: Some(&vol_layout),
            vertex: wgpu::VertexState {
                module: &vol_module,
                entry_point: Some("vs_vol"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &vol_module,
                entry_point: Some("fs_vol"),
                compilation_options: Default::default(),
                targets: &[Some(GPOS_FORMAT.into())],
            }),
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let surface = surface.map(|surface| {
            let caps = surface.get_capabilities(&adapter);
            let format = caps.formats.iter().copied().find(|f| f.remove_srgb_suffix() != *f).unwrap_or(caps.formats[0]);
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width,
                height,
                present_mode: wgpu::PresentMode::AutoVsync,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
                color_space: wgpu::SurfaceColorSpace::Auto,
            };
            surface.configure(&device, &config);
            let (pipeline, fall, bgl) = Self::make_blit(&device, format);
            let bg = Self::make_blit_bg(&device, &bgl, &params_buf, &accum_buf, &gbuffer, &shelter_buf, &menu_buf);
            SurfaceState { surface, config, pipeline, fall, bgl, bg, gamma_correct: format.remove_srgb_suffix() == format }
        });

        let timer = device.features().contains(wgpu::Features::TIMESTAMP_QUERY).then(|| GpuTimer {
            set: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("pass timers"), ty: wgpu::QueryType::Timestamp, count: 12 }),
            resolve: buffer("timer resolve", 96, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer("timer read", 96, wgpu::BufferUsages::MAP_READ | dst),
            state: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            ns_per_tick: queue.get_timestamp_period(),
            ms: [0.0; 6],
        });

        let offscreen = surface.is_none().then(|| {
            let format = wgpu::TextureFormat::Rgba8UnormSrgb;
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&Default::default());
            let (pipeline, fall, bgl) = Self::make_blit(&device, format);
            let bg = Self::make_blit_bg(&device, &bgl, &params_buf, &accum_buf, &gbuffer, &shelter_buf, &menu_buf);
            Offscreen { tex, view, pipeline, fall, bgl, bg }
        });

        Renderer {
            device,
            queue,
            compute_pipelines,
            compute_bgl,
            detail,
            cloud_noise,
            compute_bg,
            parity: std::cell::Cell::new(0),
            hist,
            pixel_queue,
            params_buf,
            nodes_buf,
            mats_buf,
            grid_buf,
            accum_buf,
            shelter_buf,
            menu_buf,
            fall_on: false,
            verts_buf,
            idx_buf,
            inst_buf,
            rests_buf,
            chunk_rests_buf,
            bodies: [STILL_BODY; BODIES],
            prev_bodies: [STILL_BODY; BODIES],
            vol_tex,
            vol_bg,
            vol_pipeline,
            vol_boxes: None,
            vol_count: 0,
            vol_used: [[0, crate::flow::VOL[1] as u32], [0, crate::flow::VOL[2] as u32]],
            indirect_buf,
            mesh_pipeline,
            water_pipeline,
            mesh_bg,
            gbuffer,
            max_pool_bytes,
            max_mesh_bytes,
            width,
            height,
            surface,
            offscreen,
            timer,
            occl,
            occl_view: None,
            occluders: None,
        }
    }

    /// Per-pixel history: 5 vec4 per pixel (light + shadow, position, normal + material,
    /// count + reflection, grass + lamp).
    fn make_hist(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("history"),
            size: (w as u64 * h as u64 * 96).max(96), // HS (6) vec4 a pixel
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    /// The queue of lighting pixels to trace this frame (four counters, then
    /// one pixel number each), and what their rays found (three vec4 each).
    fn make_queue(device: &wgpu::Device, w: u32, h: u32) -> [wgpu::Buffer; 2] {
        let pixels = (w as u64 * h as u64).max(1);
        [("pixel queue", 16 + pixels * 4, wgpu::BufferUsages::COPY_DST), ("ray results", pixels * 48, wgpu::BufferUsages::empty())].map(
            |(label, size, usage)| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::STORAGE | usage,
                    mapped_at_creation: false,
                })
            },
        )
    }

    /// Filter scratch (2 sections) + final image (third section), one vec4 per pixel each.
    fn make_accum(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("work"),
            // image sections + readout text + two quarter-resolution bloom sections
            // + the second copy of the picture (see image_base in common.wgsl)
            size: (w as u64 * h as u64 * 48).max(48) + OVERLAY_CHARS as u64 * 4 + (w as u64).div_ceil(4) * (h as u64).div_ceil(4) * 32 + w as u64 * h as u64 * 16 + 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn make_gbuffer(device: &wgpu::Device, w: u32, h: u32) -> GBuffer {
        let tex = |label: &str, format: wgpu::TextureFormat| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        GBuffer { pos: tex("g position", GPOS_FORMAT), nrm: tex("g normal", GNRM_FORMAT), depth: tex("depth", DEPTH_FORMAT), water: tex("water", GPOS_FORMAT) }
    }

    /// Uploads the fine-detail textures (see `detail.rs`: rock, grain, fibre) with all their coarser versions.
    fn make_detail(device: &wgpu::Device, queue: &wgpu::Queue) -> ([wgpu::TextureView; 3], wgpu::Sampler) {
        let n = crate::detail::SIZE as u32;
        let views = [crate::detail::rock(), crate::detail::grain(), crate::detail::fibre()].map(|levels| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rock detail"),
            size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        for (level, data) in levels.iter().enumerate() {
            let m = n >> level;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(m * 4), rows_per_image: Some(m) },
                wgpu::Extent3d { width: m, height: m, depth_or_array_layers: m },
            );
        }
        tex.create_view(&Default::default())
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("detail sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        (views, sampler)
    }

    fn make_cloud_noise(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
        let n = crate::clouds::SIZE as u32;
        let size = wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cloud noise"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &crate::clouds::noise(),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: Some(n) },
            size,
        );
        tex.create_view(&Default::default())
    }

    #[allow(clippy::too_many_arguments)]
    fn make_compute_bgs(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        nodes: &wgpu::Buffer,
        mats: &wgpu::Buffer,
        grid: &wgpu::Buffer,
        work: &wgpu::Buffer,
        g: &GBuffer,
        hist: &[wgpu::Buffer; 2],
        queue: &[wgpu::Buffer; 2],
        detail: &([wgpu::TextureView; 3], wgpu::Sampler),
        cloud_noise: &wgpu::TextureView,
        rests: &wgpu::Buffer,
    ) -> [wgpu::BindGroup; 2] {
        fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let make = |prev: &wgpu::Buffer, cur: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light bg"),
                layout: bgl,
                entries: &[
                    e(0, params),
                    e(1, nodes),
                    e(2, mats),
                    e(3, grid),
                    e(4, &queue[0]),
                    e(14, &queue[1]),
                    e(5, work),
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&g.pos) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&g.nrm) },
                    e(8, prev),
                    e(9, cur),
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&detail.0[0]) },
                    wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&detail.0[1]) },
                    wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&detail.0[2]) },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&detail.1) },
                    wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(cloud_noise) },
                    wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&g.water) },
                    e(17, rests),
                ],
            })
        };
        [make(&hist[1], &hist[0]), make(&hist[0], &hist[1])]
    }

    /// The display pass (tonemap, FXAA, bloom) for a given target format.
    fn make_blit(device: &wgpu::Device, format: wgpu::TextureFormat) -> (wgpu::RenderPipeline, wgpu::RenderPipeline, wgpu::BindGroupLayout) {
        let fs = wgpu::ShaderStages::FRAGMENT;
        let both = fs | wgpu::ShaderStages::VERTEX; // the falling rain and snow are placed by the vertex shader
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit bgl"),
            entries: &[uniform_entry(0, both), storage_entry(1, fs, true), wgpu::BindGroupLayoutEntry { visibility: fs, ..texture_entry(2) }, storage_entry(3, both, true), storage_entry(4, fs, true)],
        });
        let module = shader_module(&device, "display", shader(&[include_str!("shaders/blit.wgsl")]));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        // Rain and snow: squares blended over the finished picture (`vs_fall` in blit.wgsl).
        let fall = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("falling"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_fall"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_fall"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        (pipeline, fall, bgl)
    }

    fn make_blit_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        accum: &wgpu::Buffer,
        g: &GBuffer,
        shelter: &wgpu::Buffer,
        menu: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: accum.as_entire_binding() },
                // (How far away each pixel's surface is: rain and snow fall in front of it or behind.)
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&g.pos) },
                wgpu::BindGroupEntry { binding: 3, resource: shelter.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: menu.as_entire_binding() },
            ],
        })
    }

    fn rebind(&mut self) {
        self.compute_bg = Self::make_compute_bgs(
            &self.device,
            &self.compute_bgl,
            &self.params_buf,
            &self.nodes_buf,
            &self.mats_buf,
            &self.grid_buf,
            &self.accum_buf,
            &self.gbuffer,
            &self.hist,
            &self.pixel_queue,
            &self.detail,
            &self.cloud_noise,
            &self.rests_buf,
        );
        if let Some(s) = &mut self.surface {
            s.bg = Self::make_blit_bg(&self.device, &s.bgl, &self.params_buf, &self.accum_buf, &self.gbuffer, &self.shelter_buf, &self.menu_buf);
        }
        if let Some(o) = &mut self.offscreen {
            o.bg = Self::make_blit_bg(&self.device, &o.bgl, &self.params_buf, &self.accum_buf, &self.gbuffer, &self.shelter_buf, &self.menu_buf);
        }
    }

    // ---------------------------------------------------------- pools ---

    /// Pool capacities, in nodes and in 4-byte material words.
    pub fn nodes_cap(&self) -> u32 {
        (self.nodes_buf.size() / 16) as u32
    }
    pub fn mats_cap(&self) -> u32 {
        (self.mats_buf.size() / 4) as u32
    }

    pub fn write_nodes(&self, first: u32, nodes: &[Node]) {
        self.queue.write_buffer(&self.nodes_buf, first as u64 * 16, bytemuck::cast_slice(nodes));
    }
    pub fn write_mats(&self, first_word: u32, bytes: &[u8]) {
        self.queue.write_buffer(&self.mats_buf, first_word as u64 * 4, bytes);
    }
    pub fn write_grid(&self, first_word: usize, words: &[u32]) {
        self.queue.write_buffer(&self.grid_buf, first_word as u64 * 4, bytemuck::cast_slice(words));
    }
    /// The shelter map: per column, the height below which no rain or snow is drawn.
    pub fn write_shelter(&self, top: &[f32]) {
        self.queue.write_buffer(&self.shelter_buf, 0, bytemuck::cast_slice(top));
    }
    /// The viewer's list: the lines in view (`heading`: not to be chosen), which
    /// of them is chosen and which is under the mouse (if any), and the scroll
    /// bar's top and length as parts of the panel's height (no bar if the
    /// length is 1 or more).
    pub fn write_menu(&self, lines: &[(&str, bool)], chosen: Option<usize>, hover: Option<usize>, bar: (f32, f32)) {
        let mut m = vec![38.0f32; 8 + MENU_ROWS * MENU_COLS + MENU_ROWS];
        let n = lines.len().min(MENU_ROWS);
        m[..8].copy_from_slice(&[1.0, n as f32, chosen.map_or(-1.0, |c| c as f32), bar.0, bar.1, hover.map_or(-1.0, |c| c as f32), 0.0, 0.0]);
        for (row, (line, heading)) in lines.iter().take(n).enumerate() {
            for (col, ch) in line.chars().take(MENU_COLS).enumerate() {
                m[8 + row * MENU_COLS + col] = glyph_code(ch);
            }
            m[8 + MENU_ROWS * MENU_COLS + row] = *heading as u32 as f32;
        }
        self.queue.write_buffer(&self.menu_buf, 0, bytemuck::cast_slice(&m));
    }
    /// Set the readout text (upper-case letters, digits, ". : / -"), one string
    /// per line; `None` hides it.
    pub fn write_overlay(&self, lines: Option<&[String]>) {
        let mut codes = [38.0f32; OVERLAY_CHARS];
        match lines {
            None => codes[0] = -1.0,
            Some(lines) => {
                for (row, line) in lines.iter().take(OVERLAY_CHARS / 20).enumerate() {
                    for (col, ch) in line.chars().take(20).enumerate() {
                        codes[row * 20 + col] = glyph_code(ch);
                    }
                }
            }
        }
        let offset = self.width as u64 * self.height as u64 * 48;
        self.queue.write_buffer(&self.accum_buf, offset, bytemuck::cast_slice(&codes));
    }

    /// Mesh pool capacities, in vertices and in 16-bit indices.
    pub fn verts_cap(&self) -> u32 {
        (self.verts_buf.size() / 12) as u32
    }
    pub fn idx_cap(&self) -> u32 {
        (self.idx_buf.size() / 2) as u32
    }
    pub fn write_verts(&self, first: u32, verts: &[Vert]) {
        self.queue.write_buffer(&self.verts_buf, first as u64 * 12, bytemuck::cast_slice(verts));
    }
    pub fn write_idx(&self, first: u32, idx: &[u16]) {
        // Buffer writes must be a multiple of 4 bytes.
        if idx.len().is_multiple_of(2) {
            self.queue.write_buffer(&self.idx_buf, first as u64 * 2, bytemuck::cast_slice(idx));
        } else {
            let mut v = idx.to_vec();
            v.push(0);
            self.queue.write_buffer(&self.idx_buf, first as u64 * 2, bytemuck::cast_slice(&v));
        }
    }
    /// Replaces the running water: how full the cells are, what the water in them is like, and the boxes to draw.
    /// `used`: the rows and the slices of the volume that hold water. Only those are sent, and
    /// those that held some last time (to empty them): all 50 MB of it took 5 ms of the frame
    /// it came in, ten times a second, and most of it is air.
    pub fn set_volume(&mut self, fill: &[u8], kind: &[u8], boxes: &[[f32; 4]], used: [[i32; 2]; 2]) {
        let n = crate::flow::VOL.map(|n| n as u32);
        let now = used.map(|r| r.map(|v| v as u32));
        let was = std::mem::replace(&mut self.vol_used, now);
        let both = |a: [u32; 2], b: [u32; 2]| if a[0] >= a[1] { b } else if b[0] >= b[1] { a } else { [a[0].min(b[0]), a[1].max(b[1])] };
        let (y, z) = (both(now[0], was[0]), both(now[1], was[1]));
        if y[0] < y[1] && z[0] < z[1] {
            // (The coarser picture has half the cells each way: the ranges are even numbers.)
            for (tex, data, n, y, z, bytes) in [(&self.vol_tex[0], fill, n, y, z, 1), (&self.vol_tex[1], kind, n.map(|n| n / 2), y.map(|v| v / 2), z.map(|v| v / 2), 4)] {
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: y[0], z: z[0] }, aspect: wgpu::TextureAspect::All },
                    data,
                    wgpu::TexelCopyBufferLayout { offset: ((y[0] + n[1] * z[0]) * n[0] * bytes) as u64, bytes_per_row: Some(n[0] * bytes), rows_per_image: Some(n[1]) },
                    wgpu::Extent3d { width: n[0], height: y[1] - y[0], depth_or_array_layers: z[1] - z[0] },
                );
            }
        }
        self.vol_count = boxes.len() as u32;
        if boxes.is_empty() {
            return;
        }
        let data: &[u8] = bytemuck::cast_slice(boxes);
        if !self.vol_boxes.as_ref().is_some_and(|b| b.size() >= data.len() as u64) {
            self.vol_boxes = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("running water boxes"),
                size: (data.len() as u64 * 3 / 2).next_multiple_of(16),
                usage: VERT_USAGE,
                mapped_at_creation: false,
            }));
        }
        self.queue.write_buffer(self.vol_boxes.as_ref().unwrap(), 0, data);
    }
    /// Where each thing on its way down is, for the next frame: a point of it that was
    /// at `p` from the camera when it was made is now at `m * p + d`, given as the
    /// three rows of `m`, each followed by its part of `d` (cm). To be called once a
    /// frame, before `render`: the poses it replaces are last frame's, which the
    /// lighting and the anti-aliasing need to find where each point of it was.
    pub fn write_bodies(&mut self, poses: &[[f32; 12]; BODIES]) {
        self.prev_bodies = self.bodies;
        self.bodies = *poses;
    }
    /// Where each piece of a felled tree at rest lies, from the camera, by its number
    /// (`felled::rest_poses`): for the shading pass, which draws its textures where it grew.
    pub fn write_rest_poses(&self, poses: &[[f32; 12]]) {
        let n = poses.len().min(crate::felled::RESTS);
        if n > 1 {
            self.queue.write_buffer(&self.rests_buf, 0, bytemuck::cast_slice(&poses[..n]));
        }
    }

    /// Which pieces at rest the vertices of the chunk in `slot` are marked with
    /// (`ChunkMesh::rests`). Only a chunk with marks reads its list.
    pub fn write_rests(&self, slot: usize, rests: &[u16]) {
        let mut list = [0u32; crate::chunk::RESTS_PER_CHUNK];
        for (l, &r) in list.iter_mut().zip(rests) {
            *l = r as u32;
        }
        self.queue.write_buffer(&self.chunk_rests_buf, (slot * crate::chunk::RESTS_PER_CHUNK * 4) as u64, bytemuck::cast_slice(&list));
    }

    pub fn write_instance(&self, slot: usize, data: [i32; 4]) {
        self.queue.write_buffer(&self.inst_buf, slot as u64 * 16, bytemuck::cast_slice(&data));
    }
    pub fn grow_verts(&mut self, min_verts: u64) -> Option<u32> {
        self.verts_buf = self.grow(&self.verts_buf, "mesh vertices", min_verts * 12, VERT_USAGE, self.max_mesh_bytes)?;
        Some(self.verts_cap())
    }
    pub fn grow_idx(&mut self, min_idx: u64) -> Option<u32> {
        self.idx_buf = self.grow(&self.idx_buf, "mesh indices", min_idx * 2, IDX_USAGE, self.max_mesh_bytes)?;
        Some(self.idx_cap())
    }

    /// Replace a pool with a larger one, keeping its contents. None if at the GPU's limit.
    fn grow(&self, old: &wgpu::Buffer, label: &str, min_bytes: u64, usage: wgpu::BufferUsages, max: u64) -> Option<wgpu::Buffer> {
        let size = ((old.size() * 2).max(min_bytes).min(max) + 3) & !3;
        if size <= old.size() || size < min_bytes {
            return None;
        }
        let new = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(old, 0, &new, 0, old.size());
        self.queue.submit([enc.finish()]);
        Some(new)
    }

    /// Returns the new capacity in nodes.
    pub fn grow_nodes(&mut self, min_nodes: u64) -> Option<u32> {
        self.nodes_buf = self.grow(&self.nodes_buf, "nodes", min_nodes * 16, POOL_USAGE, self.max_pool_bytes)?;
        self.rebind();
        Some(self.nodes_cap())
    }

    /// Returns the new capacity in words.
    pub fn grow_mats(&mut self, min_words: u64) -> Option<u32> {
        self.mats_buf = self.grow(&self.mats_buf, "mats", min_words * 4, POOL_USAGE, self.max_pool_bytes)?;
        self.rebind();
        Some(self.mats_cap())
    }

    pub fn pool_bytes(&self) -> u64 {
        self.nodes_buf.size() + self.mats_buf.size() + self.verts_buf.size() + self.idx_buf.size()
    }

    // ------------------------------------------------------ rendering ---

    pub fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.width = w;
        self.height = h;
        self.accum_buf = Self::make_accum(&self.device, w, h);
        self.gbuffer = Self::make_gbuffer(&self.device, w, h);
        self.occl = DepthReduce::new(&self.device, &self.gbuffer.pos, w, h);
        self.occluders = None;
        self.hist = [Self::make_hist(&self.device, w, h), Self::make_hist(&self.device, w, h)];
        self.pixel_queue = Self::make_queue(&self.device, w, h);
        if let Some(s) = &mut self.surface {
            s.config.width = w;
            s.config.height = h;
            s.surface.configure(&self.device, &s.config);
        }
        self.rebind();
    }

    /// What hid what a frame or two ago, for `Streamer::draw_list`.
    pub fn occluders(&self) -> Option<&Occluders> {
        self.occluders.as_ref()
    }

    pub fn gamma_correct(&self) -> bool {
        self.surface.as_ref().is_some_and(|s| s.gamma_correct)
    }

    fn encode_frame(&self, enc: &mut wgpu::CommandEncoder, params: &Params, draws: &[Draw]) {
        // (Body 0 is none: its spare number says whether anything is on its way down, now or a frame ago.)
        let mut bodies = self.bodies;
        bodies[0][3] = (1..BODIES).any(|k| self.bodies[k] != STILL_BODY || self.prev_bodies[k] != STILL_BODY) as u32 as f32;
        let params = &Params { bodies, prev_bodies: self.prev_bodies, ..*params };
        self.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(params));
        // Each chunk's water, for the pass after the ground's.
        let wet = || draws.iter().filter(|d| d.water > 0).map(|d| (d.first_index + d.index_count - d.water, d.water, d.base_vertex, d.instance));
        // (Where the water's records start in the buffer of draws, and how many there are.)
        let mut wet_records = (0u64, 0u32);
        {
            // 1. Chunk meshes -> G-buffer. Position alpha < 0 marks "no geometry" (sky).
            let clear = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: -1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("g-buffer"),
                color_attachments: &[clear(&self.gbuffer.pos), clear(&self.gbuffer.nrm)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.gbuffer.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.as_ref().map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: None,   // (the water's pass, next, ends the measure)
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !draws.is_empty() {
                pass.set_bind_group(0, &self.mesh_bg, &[]);
                pass.set_vertex_buffer(0, self.verts_buf.slice(..));
                pass.set_vertex_buffer(1, self.inst_buf.slice(..));
                pass.set_index_buffer(self.idx_buf.slice(..), wgpu::IndexFormat::Uint16);
                // Each chunk's one-sided triangles, then each chunk's two-sided ones.
                // (first index, index count, base vertex, instance), nearest chunk first.
                let part = |two_sided: bool| {
                    draws.iter().filter_map(move |d| {
                        let (first, count) = if two_sided { (d.first_index + d.one_sided, d.index_count - d.one_sided - d.water) } else { (d.first_index, d.one_sided) };
                        (count > 0).then_some((first, count, d.base_vertex, d.instance))
                    })
                };
                if let Some(buf) = &self.indirect_buf {
                    // Five words per draw: index count, instance count, first index, base vertex, first instance.
                    let record = |(first, count, base, inst): (u32, u32, i32, u32)| [count, 1, first, base as u32, inst];
                    let mut args: Vec<u32> = part(false).flat_map(record).collect();
                    let n_one = args.len() as u32 / 5;
                    args.extend(part(true).flat_map(record));
                    let n_two = args.len() as u32 / 5 - n_one;
                    args.extend(wet().flat_map(record));
                    wet_records = ((n_one + n_two) as u64 * 20, args.len() as u32 / 5 - n_one - n_two);
                    self.queue.write_buffer(buf, 0, bytemuck::cast_slice(&args));
                    for (pipeline, offset, n) in [(&self.mesh_pipeline[0], 0, n_one), (&self.mesh_pipeline[1], n_one as u64 * 20, n_two)] {
                        if n > 0 {
                            pass.set_pipeline(pipeline);
                            pass.multi_draw_indexed_indirect(buf, offset, n);
                        }
                    }
                } else {
                    for (pipeline, two_sided) in [(&self.mesh_pipeline[0], false), (&self.mesh_pipeline[1], true)] {
                        pass.set_pipeline(pipeline);
                        for (first, count, base, inst) in part(two_sided) {
                            pass.draw_indexed(first..first + count, base, inst..inst + 1);
                        }
                    }
                }
            }
        }
        {
            // 1b. The water's surface, where it is nearer than the ground.
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.gbuffer.water,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: -1.0, g: 0.0, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.gbuffer.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.as_ref().map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(1),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if wet().next().is_some() {
                pass.set_pipeline(&self.water_pipeline);
                pass.set_bind_group(0, &self.mesh_bg, &[]);
                pass.set_vertex_buffer(0, self.verts_buf.slice(..));
                pass.set_vertex_buffer(1, self.inst_buf.slice(..));
                pass.set_index_buffer(self.idx_buf.slice(..), wgpu::IndexFormat::Uint16);
                if let Some(buf) = &self.indirect_buf {
                    pass.multi_draw_indexed_indirect(buf, wet_records.0, wet_records.1);
                } else {
                    for (first, count, base, inst) in wet() {
                        pass.draw_indexed(first..first + count, base, inst..inst + 1);
                    }
                }
            }
            if let Some(boxes) = self.vol_boxes.as_ref().filter(|_| self.vol_count > 0) {
                pass.set_pipeline(&self.vol_pipeline);
                pass.set_bind_group(0, &self.vol_bg, &[]);
                pass.set_vertex_buffer(0, boxes.slice(..));
                pass.draw(0..36, 0..self.vol_count);
            }
        }
        if let Some(view) = self.occl_view {
            self.occl.encode(enc, &self.queue, view);
        }
        // 2. Lighting: trace + reuse history, blur (4 iterations), composite.
        let parity = self.parity.get();
        self.parity.set(1 - parity);
        // One compute pass per stage, so each can be timed on its own.
        let scale = (params.misc[3] as u32).max(1);
        enc.clear_buffer(&self.pixel_queue[0], 0, Some(16)); // the pixel queue's counters
        // The pure voxel view starts with a pass of camera rays.
        let first = if params.mode == 1 { 0 } else { 1 };
        let stages: [(&str, std::ops::Range<usize>, u32); 4] = [
            ("trace", first..4, scale), // rays + history, at lighting resolution
            ("denoise", 4..8, scale),   // four blur iterations
            ("shade", 8..10, 1),        // final shading and anti-aliasing at full resolution
            ("bloom", 10..self.compute_pipelines.len(), 4),
        ];
        for (k, (label, pipelines, div)) in stages.into_iter().enumerate() {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(2 + 2 * k as u32),
                    end_of_pass_write_index: Some(3 + 2 * k as u32),
                }),
            });
            pass.set_bind_group(0, &self.compute_bg[parity], &[]);
            for p in &self.compute_pipelines[pipelines] {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(self.width.div_ceil(div).div_ceil(8), self.height.div_ceil(div).div_ceil(8), 1);
            }
        }
    }

    /// Trace one sample per pixel and present it.
    pub fn render(&mut self, params: &Params, draws: &[Draw]) {
        self.fall_on = params.wx[0][1] > 0.0 && params.mode == 0 && params.gamma_correct & 4 == 0;
        // Collect the previous frame's pass timings, if they have arrived.
        self.collect_timings();
        let Some(s) = &self.surface else { return };
        let frame = match s.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                s.surface.configure(&self.device, &s.config);
                return;
            }
            _ => return,
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_frame(&mut enc, params, draws);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timer.as_ref().map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(10),
                    end_of_pass_write_index: Some(11),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&s.pipeline);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.draw(0..3, 0..1);
            if self.fall_on {
                pass.set_pipeline(&s.fall);
                pass.draw(0..6, 0..FALL_INSTANCES);
            }
        }
        self.submit_timed(enc, 0..12);
        self.queue.present(frame);
    }

    /// GPU time of the last measured frame in ms (mesh, trace, denoise, shade,
    /// bloom, display), if the GPU can time passes.
    pub fn gpu_ms(&self) -> Option<[f32; 6]> {
        self.timer.as_ref().map(|t| t.ms)
    }

    /// Headless: trace without presenting.
    pub fn trace_only(&mut self, params: &Params, draws: &[Draw]) {
        self.fall_on = params.wx[0][1] > 0.0 && params.mode == 0 && params.gamma_correct & 4 == 0;
        self.collect_timings();
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_frame(&mut enc, params, draws);
        // No display pass here, so its two timestamps are never written.
        self.submit_timed(enc, 0..10);
    }

    /// Read back the pass timings of an earlier frame, if they have arrived.
    fn collect_timings(&mut self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
        if let Some(o) = self.occl.collect() {
            self.occluders = Some(o);
        }
        if let Some(t) = &mut self.timer
            && t.state.load(std::sync::atomic::Ordering::Acquire) == 2 {
                if let Ok(data) = t.read.slice(..).get_mapped_range() {
                    let ticks: &[u64] = bytemuck::cast_slice(&data);
                    for k in 0..6 {
                        t.ms[k] = ticks[k * 2 + 1].saturating_sub(ticks[k * 2]) as f32 * t.ns_per_tick / 1e6;
                    }
                }
                t.read.unmap();
                t.state.store(0, std::sync::atomic::Ordering::Release);
            }
    }

    /// Submit a frame, asking for its pass timings (`queries` = the timestamps
    /// it wrote) unless an earlier request is still on its way back.
    fn submit_timed(&self, mut enc: wgpu::CommandEncoder, queries: std::ops::Range<u32>) {
        let measure = self.timer.as_ref().is_some_and(|t| t.state.load(std::sync::atomic::Ordering::Acquire) == 0);
        if let (true, Some(t)) = (measure, &self.timer) {
            enc.resolve_query_set(&t.set, queries.clone(), &t.resolve, 0);
            enc.copy_buffer_to_buffer(&t.resolve, 0, &t.read, 0, queries.len() as u64 * 8);
        }
        self.queue.submit([enc.finish()]);
        self.occl.submitted();
        if let (true, Some(t)) = (measure, &self.timer) {
            t.state.store(1, std::sync::atomic::Ordering::Release);
            let state = t.state.clone();
            t.read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { 2 } else { 0 }, std::sync::atomic::Ordering::Release);
            });
        }
    }

    /// Headless: how long the display pass takes, in ms, by the clock on the
    /// wall over `n` runs (pictures run it once, at the end, so the pass
    /// timers have nothing for it).
    pub fn time_display(&self, n: u32) -> f64 {
        let o = self.offscreen.as_ref().expect("time_display is for headless mode");
        let run = |count: u32| {
            for _ in 0..count {
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("display, timed"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &o.view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&o.pipeline);
                    pass.set_bind_group(0, &o.bg, &[]);
                    pass.draw(0..3, 0..1);
                    if self.fall_on {
                        pass.set_pipeline(&o.fall);
                        pass.draw(0..6, 0..FALL_INSTANCES);
                    }
                }
                self.queue.submit([enc.finish()]);
            }
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        };
        run(4);
        let start = std::time::Instant::now();
        run(n);
        start.elapsed().as_secs_f64() * 1000.0 / n as f64
    }

    /// Headless: run the display pass into a texture and read it back as sRGB8
    /// pixels. This is exactly what the window would show.
    pub fn read_image(&self) -> Vec<u8> {
        let o = self.offscreen.as_ref().expect("read_image is for headless mode");
        let (w, h) = (self.width, self.height);
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: row as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("display"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &o.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&o.pipeline);
            pass.set_bind_group(0, &o.bg, &[]);
            pass.draw(0..3, 0..1);
            if self.fall_on {
                pass.set_pipeline(&o.fall);
                pass.draw(0..6, 0..FALL_INSTANCES);
            }
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &o.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let data = staging.slice(..).get_mapped_range().expect("mapped range");
        let mut out = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h as usize {
            let line = &data[y * row as usize..y * row as usize + w as usize * 4];
            for px in line.chunks_exact(4) {
                out.extend_from_slice(&px[..3]);
            }
        }
        out
    }
}
