// Shared by every shader: the per-frame parameters, and the formulas that
// two shaders must agree on exactly. gpu.rs puts this file in front of each
// shader before compiling it.

struct Ring {
    cam: vec3<f32>,
    cell: f32,
    origin: vec3<i32>,
    pad0: u32,
    to_next: vec3<f32>,
    fade: f32,            // distance (cm) where this ring hands over to the next coarser one; 0 = never
};

struct Params {
    width: u32,
    height: u32,
    frame: u32,           // global frame counter (RNG seed)
    samples: u32,         // accumulated samples; 0 = reset
    gamma_correct: u32,
    exposure: f32,
    num_rings: u32,
    ring_chunks: u32,
    lod_primary: f32,     // a node is drawn as one block when size <= distance * lod
    lod_secondary: f32,
    max_bounces: u32,
    mode: u32,            // 0 = rasterized mesh lit by voxel rays, 1 = pure voxel ray tracing
    cam_right: vec4<f32>, // w = sub-pixel jitter x (clip units)
    cam_up: vec4<f32>,    // w = sub-pixel jitter y
    cam_fwd: vec4<f32>,   // w = tan(fov / 2)
    sun_dir: vec4<f32>,    // w = water surface height relative to the camera (cm)
    prev_right: vec4<f32>, // last frame's camera, for reusing its lighting; w = world clock (s)
    prev_up: vec4<f32>,    // w = lighting sample pattern (see sample_off in lighting_core.wgsl)
    prev_fwd: vec4<f32>,   // w = tan(fov / 2)
    cam_delta: vec4<f32>,  // camera movement since last frame (cm); w = history length cap, 0 = denoiser off
    misc: vec4<f32>,       // x = feature switches (bits), y = 1 when the light is the moon, z = sine of the sun's height, w = lighting scale (1 or 2)
    lamp: vec4<f32>,       // lamp position relative to the camera (cm); w = brightness
    rings: array<Ring, 8>,
};

// The finished picture is kept twice in the work buffer: this frame's, and
// last frame's for the anti-aliasing pass to blend with. The two places swap
// roles every frame. `which`: 0 = this frame's, 1 = last frame's.
// Layout of the work buffer, in pixels (n = width * height): two sections of
// filter scratch, picture A, the readout text (50), two quarter-resolution
// bloom sections, picture B.
fn image_base(which: u32) -> u32 {
    let n = params.width * params.height;
    let bloom_px = ((params.width + 3u) / 4u) * ((params.height + 3u) / 4u);
    if (((params.frame + which) & 1u) == 0u) {
        return 2u * n;
    }
    return 3u * n + 50u + 2u * bloom_px;
}

const F_TAA: u32 = 64u; // feature switch: temporal anti-aliasing
const F_DETAIL: u32 = 256u; // feature switch: sub-voxel detail from a repeating 3D texture
const F_SHARPEN: u32 = 512u; // feature switch: light sharpening of the anti-aliased picture
const F_AUTO_EXPOSURE: u32 = 128u; // feature switch: exposure follows the brightness of the view

// Where the work buffer keeps the automatic exposure (x = factor applied on
// top of params.exposure, y = 1 once it has been set): just after picture B.
fn exposure_cell() -> u32 {
    let n = params.width * params.height;
    let bloom_px = ((params.width + 3u) / 4u) * ((params.height + 3u) / 4u);
    return 4u * n + 50u + 2u * bloom_px;
}

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// ---- wind -------------------------------------------------------------
// The mesh shader moves vertices with these; the lighting shader uses the
// same functions to shade leaves and grass as if they had not moved. Keeping
// them here is what keeps the two in step.

const CROWN_SWAY_CM: f32 = 1.0;     // how far a tree crown sways
const F_WIND: u32 = 1024u;          // feature switch (key G): things near you move in the wind

// How much the wind shows on something `dist` cm away: fully up close, not
// at all past 25 m. Movement of things a few pixels across is seen as
// flicker, not as wind, so only what is near moves.
fn wind_near(dist: f32) -> f32 {
    return select(0.0, 1.0 - smoothstep(1200.0, 2500.0, dist), (u32(params.misc.x) & F_WIND) != 0u);
}

// Offset (cm) of a crown point at world-ish position `p_cm` at time `t` (s):
// the meadow's wave, so a whole bough leans with the wind and comes back
// (it used to go round three ways at once, which read as jitter).
fn crown_sway(p_cm: vec3<f32>, t: f32) -> vec3<f32> {
    return vec3<f32>(GRASS_WIND_DIR.x, 0.0, GRASS_WIND_DIR.y) * grass_wave(p_cm.xz * 0.5, t) * CROWN_SWAY_CM;
}

// One slow wave rolling across the meadow (-1.4 .. 1.4): neighbouring blades
// lean together instead of each going its own way.
const GRASS_WIND_DIR: vec2<f32> = vec2<f32>(0.8, 0.6);
fn grass_wave(p_cm: vec2<f32>, t: f32) -> f32 {
    return sin(t * 1.1 - (p_cm.x * 0.8 + p_cm.y * 0.6) * 0.011) + 0.4 * sin(t * 0.7 - (p_cm.x * 0.6 - p_cm.y * 0.8) * 0.019);
}
