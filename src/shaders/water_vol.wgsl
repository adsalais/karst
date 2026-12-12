// Running water, drawn from a volume.
//
// The water near the camera is a 3D picture of how full each 16 cm cell is
// (flow.rs, `Sim::mesh`): 1 under the surface, the share that is filled in
// the cell the surface is in, 0 above and beside. Read between its cells
// (the GPU blends the eight nearest) it is a smooth field, and the water's
// surface is where that field passes one half: a surface with no triangles
// in it, so nothing about the water can change from one triangle to the
// next. What is drawn is only a box round each cell that holds a piece of
// the surface; for every pixel of a box the ray through that pixel is
// followed across the box until it enters the water.
//
// A second, coarser volume says what the water is like there: its velocity
// (x, z), how white it is, and how much it is a fall.

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var vol_fill: texture_3d<f32>;
@group(0) @binding(2) var vol_kind: texture_3d<f32>;
@group(0) @binding(3) var vol_samp: sampler;     // blends, does not repeat
@group(0) @binding(4) var noise_tex: texture_3d<f32>;
@group(0) @binding(5) var noise_samp: sampler;   // blends, repeats

const VOL_NEAR: f32 = 5.0;                                // cm; as in mesh.wgsl
const BOX: vec3<f32> = vec3<f32>(1.3, 1.3, 1.3);          // half a box, cells
const STEPS: i32 = 14;

struct VolOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) rel: vec3<f32>,                          // from the camera, cm
    @location(1) @interpolate(flat) centre: vec3<f32>,    // of the box, cells of the volume
};

@vertex
fn vs_vol(@builtin(vertex_index) i: u32, @location(0) inst: vec4<f32>) -> VolOut {
    // A cube's 12 triangles out of its 8 corners.
    var order = array<u32, 36>(
        0u, 1u, 3u, 0u, 3u, 2u, 4u, 6u, 7u, 4u, 7u, 5u,
        0u, 4u, 5u, 0u, 5u, 1u, 2u, 3u, 7u, 2u, 7u, 6u,
        0u, 2u, 6u, 0u, 6u, 4u, 1u, 5u, 7u, 1u, 7u, 3u);
    let c = order[i];
    let corner = vec3<f32>(f32(c & 1u), f32((c >> 1u) & 1u), f32(c >> 2u)) * 2.0 - 1.0;
    let rel = params.vol.xyz + (inst.xyz + corner * BOX) * params.vol.w;
    let w = dot(params.cam_fwd.xyz, rel);
    let t = params.cam_fwd.w;
    let aspect = f32(params.width) / f32(params.height);
    var o: VolOut;
    o.clip = vec4<f32>(
        dot(params.cam_right.xyz, rel) / (aspect * t) + params.cam_right.w * w,
        dot(params.cam_up.xyz, rel) / t + params.cam_up.w * w,
        VOL_NEAR,
        w);
    o.rel = rel;
    o.centre = inst.xyz;
    return o;
}

// How far inside the water a place is (in cells of the volume): above 0 in
// it. The surface is where the field passes one half, but in a fall, where
// noise in long falling strands moves it a great deal: the fall is frayed
// into them. (Nothing moves it elsewhere. Noise fixed in the world did, by
// 4 cm, to make shores uneven: it showed all over the water as a pattern
// that stood still while the water ran.)
fn inside(p: vec3<f32>) -> f32 {
    let uvw = p / VOL_CELLS;
    let fill = textureSampleLevel(vol_fill, vol_samp, uvw, 0.0).r;
    let fall = textureSampleLevel(vol_kind, vol_samp, uvw, 0.0).a;
    let world = (p + params.vol_at.xyz) * params.vol.w;   // cm, wraps
    var bar = 0.5;
    if (fall > 0.02) {
        let slide = params.prev_right.w * 300.0;
        let strands = textureSampleLevel(noise_tex, noise_samp, vec3<f32>(world.x / 41.0, (world.y + slide) / 900.0, world.z / 41.0), 0.0);
        let fine = textureSampleLevel(noise_tex, noise_samp, vec3<f32>(world.x / 13.0, (world.y + slide * 1.3) / 400.0, world.z / 13.0), 0.0);
        bar += fall * ((strands.g - 0.5) * 0.7 + (fine.b - 0.5) * 0.35);
    }
    // (Never under a quarter: lower, the surface would lie further from the cells that hold
    // water than the boxes drawn round them reach, and a fall had square holes.)
    return fill - max(bar, 0.25);
}

struct VolFrag {
    @location(0) water: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

// What `fs_water` in mesh.wgsl writes for a lake, for the water in the
// volume: the distance to its surface along this pixel's ray, its velocity
// there (x, z; cm/s) and how white it is (0 to 0.5; above 0.75: how much a fall).
// The depth is the surface's own, not the box's: the nearest surface wins
// among the boxes that overlap, and the ground hides what is behind it.
@fragment
fn fs_vol(v: VolOut) -> VolFrag {
    let rd = normalize(v.rel);
    let eye = -params.vol.xyz / params.vol.w;              // the camera, in cells of the volume
    let inv = 1.0 / rd;
    let a = (v.centre - BOX - eye) * inv;
    let b = (v.centre + BOX - eye) * inv;
    let lo = min(a, b);
    let hi = max(a, b);
    let enter = max(max(max(lo.x, lo.y), lo.z), 0.0);
    let leave = min(min(hi.x, hi.y), hi.z);
    if (leave <= enter) {
        discard;
    }
    // (Already in the water where the ray enters the box: the surface is nearer, in another box. Or the camera is under water.)
    if (inside(eye + rd * enter) > 0.0) {
        discard;
    }
    let step = (leave - enter) / f32(STEPS);
    var before = enter;
    var after = -1.0;
    for (var k = 1; k <= STEPS; k++) {
        let t = enter + step * f32(k);
        if (inside(eye + rd * t) > 0.0) {
            after = t;
            break;
        }
        before = t;
    }
    if (after < 0.0) {
        discard;
    }
    for (var k = 0; k < 5; k++) {
        let mid = 0.5 * (before + after);
        if (inside(eye + rd * mid) > 0.0) { after = mid; } else { before = mid; }
    }
    let t = 0.5 * (before + after);
    let p = eye + rd * t;
    let kind = textureSampleLevel(vol_kind, vol_samp, p / VOL_CELLS, 0.0);
    let dist = t * params.vol.w;
    // (Towards the volume's sides the generated river takes over: see `water_far`.)
    if (water_mix(v.clip.xy) < water_far(rd * dist)) {
        discard;
    }
    var o: VolFrag;
    o.water = vec4<f32>(dist, (kind.rg * 255.0 - 128.0) / 127.0 * 508.0, select(kind.b * 0.5, 0.5 + 0.5 * kind.a, kind.a > 0.5));
    o.depth = VOL_NEAR / max(dot(params.cam_fwd.xyz, rd * dist), VOL_NEAR);
    return o;
}
