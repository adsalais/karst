// Shared by every shader: the per-frame parameters, and the formulas that
// two shaders must agree on exactly. gpu.rs puts this file in front of each
// shader before compiling it.

struct Ring {
    cam: vec3<f32>,
    cell: f32,
    origin: vec3<i32>,
    chunks: u32,          // width of this ring in chunks (the finest can be narrower)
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
    ring_chunks: u32,     // width in chunks of every ring but the finest (see Ring.chunks)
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
    season: vec4<f32>,     // x = month (0 to 12, 0 = the start of January), y = the sun's strength, z = how wintry its course is, w = hour of the day (-1: sun placed by hand)
    // The weather (weather.rs works these out; the names used below are in `wx_*`).
    wx0: vec4<f32>,        // share of the sky under low cloud, rain or snow (0 to 1), fog, mist over low ground
    wx1: vec4<f32>,        // temperature at the lake (C), how wet the ground is, how far the lake is frozen, lightning's brightness now
    wx2: vec4<f32>,        // the clouds' drift (x, z; cm), their base above the lake, the layer's depth (cm)
    wx3: vec4<f32>,        // their kind (0 layer, 0.5 heaps, 1 towers), density, the high cirrus, mean share of sunlight let through
    wx4: vec4<f32>,        // lightning's foot from the camera (x, z in x and z; cm), storminess in y, its seed in w (-1: none)
    wx5: vec4<f32>,        // rain's slant (x, z per cm of fall), sun rays in the haze, lightning held a few frames
    wx6: vec4<f32>,        // the weather number itself (0 clear to 1 storm), which word names it (see WEATHER_WORDS in blit.wgsl), how much of a blizzard it is where the camera stands
    snow: array<vec4<f32>, 4>,   // snow lying (cm) at 16 heights above the lake, 30 m apart
    // The night sky (sky.rs).
    sky0: vec4<f32>,       // the sky's first axis as a world direction (toward its spring point); w = the share of the moon's face that is lit
    sky1: vec4<f32>,       // its second axis; w = how strong tonight's meteor shower is (0 to 1)
    sky2: vec4<f32>,       // its pole; w = which shower (0 or 1)
    sky3: vec4<f32>,       // toward the moon; w = its size (about 1)
    sky4: vec4<f32>,       // toward the sun as the sky has it (it lights the moon); w = 1 while the eye is in a lake's water
    vol: vec4<f32>,        // the volume of running water (water_vol.wgsl): its corner from the camera (cm), w = a cell's size (cm)
    vol_at: vec4<f32>,     // the same corner in the world, in cells (wrapped)
    rings: array<Ring, 8>,
    // What is on its way down (fall.rs), this frame and last: see `Body`. 0 is none
    // (no pixel has it): `bodies[0].r0.w` is 1 while anything is on its way down,
    // this frame or last (see `anything_falling`), else 0.
    bodies: array<Body, 16>,
    prev_bodies: array<Body, 16>,
};

// A piece of a tree on its way down. Its mesh was made where the piece grew; a
// point of it that was at `p` from the camera there is now at M p + d, where M's
// rows are the `xyz` of r0, r1, r2 and d is their `w` (cm). A pixel of it carries
// its number in bits 19 to 22 of the G-buffer's info (see `body_of`).
//
// Where it grew is its *reference position*: its textures are drawn there, so that
// they move with it and do not slide through it as it falls (`body_back`).
struct Body {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
};

fn anything_falling() -> bool {
    return params.bodies[0].r0.w > 0.0;
}

// The piece of a felled tree at rest a pixel is part of goes in the G-buffer's
// grass weight (`nrm.w`, a half float), which a tree has not, and which is never
// negative: as a negative half float whose bits are the number (from the smallest
// normal one up, so none is lost on the way). As the value itself, only the
// numbers up to 2048 were exact. Its pose is `rests[k]`, in the lighting's and
// shading's bindings.
fn rest_to_grass(k: u32) -> f32 {
    return unpack2x16float(0x8400u + k - 1u).x;
}

// And back (0: none).
fn rest_of(grass_w: f32) -> u32 {
    if (grass_w >= 0.0) {
        return 0u;
    }
    return (pack2x16float(vec2<f32>(grass_w, 0.0)) & 0xffffu) - 0x8400u + 1u;
}

fn body_of(info: u32) -> u32 {
    return (info >> 19u) & 15u;
}

// A direction turned as the body is.
fn body_turn(b: Body, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(b.r0.xyz, v), dot(b.r1.xyz, v), dot(b.r2.xyz, v));
}

// And back, to how it was where the piece grew.
fn body_turn_back(b: Body, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(b.r0.x * v.x + b.r1.x * v.y + b.r2.x * v.z, b.r0.y * v.x + b.r1.y * v.y + b.r2.y * v.z, b.r0.z * v.x + b.r1.z * v.y + b.r2.z * v.z);
}

// A point where the body has it (from the camera, cm), from where it was where the piece grew.
fn body_at(b: Body, p: vec3<f32>) -> vec3<f32> {
    return body_turn(b, p) + vec3<f32>(b.r0.w, b.r1.w, b.r2.w);
}

// A point of the body (from the camera, cm) where it was where the piece grew: its reference position.
fn body_back(b: Body, p: vec3<f32>) -> vec3<f32> {
    return body_turn_back(b, p - vec3<f32>(b.r0.w, b.r1.w, b.r2.w));
}

// Where a point of the body that is at `rel` from the camera now was from last
// frame's camera, last frame.
fn body_was(k: u32, rel: vec3<f32>) -> vec3<f32> {
    return body_at(params.prev_bodies[k], body_back(params.bodies[k], rel) + params.cam_delta.xyz);
}

// The finished picture is kept twice in the work buffer: this frame's, and
// last frame's for the anti-aliasing pass to blend with. The two places swap
// roles every frame. `which`: 0 = this frame's, 1 = last frame's.
// Layout of the work buffer, in pixels (n = width * height): two sections of
// filter scratch, picture A, the readout text (55), two quarter-resolution
// bloom sections, picture B.
fn image_base(which: u32) -> u32 {
    let n = params.width * params.height;
    let bloom_px = ((params.width + 3u) / 4u) * ((params.height + 3u) / 4u);
    if (((params.frame + which) & 1u) == 0u) {
        return 2u * n;
    }
    return 3u * n + 55u + 2u * bloom_px;
}

// The weather's two numbers that depend on height (cm above the lake).
// Temperature (C) at a height above the lake.
fn temp_at(alt: f32) -> f32 {
    return params.wx1.x - 0.0006 * alt;
}

// Snow lying at a height above the lake, cm.
fn snow_depth(alt: f32) -> f32 {
    let f = clamp(alt / 3000.0, 0.0, 14.999);
    let i = u32(f);
    return mix(params.snow[i / 4u][i % 4u], params.snow[(i + 1u) / 4u][(i + 1u) % 4u], f - f32(i));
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
    return 4u * n + 55u + 2u * bloom_px;
}

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// ---- seasons ----------------------------------------------------------
// The time of year is one number, the month (0 = the start of January, 5.5 =
// mid-June), and everything that follows it is a smooth curve of that
// number: nothing changes at a month's border. The mesh shader (which leaves
// are drawn), the tracer (which foliage casts shade) and the shading (what
// colour) all use these curves, which is what keeps them in step.

// Trees do not all turn on the same day: each stretch of wood is up to this
// many months ahead of the calendar, or behind it.
const TREE_SPREAD: f32 = 0.6;

// The month as the trees at a place live it. `base` + `local`: world
// position on the ground plane, cm (whole part and rest).
fn tree_month(base: vec2<i32>, local: vec2<f32>) -> f32 {
    let q = (vec2<f32>(base & vec2<i32>(511)) + local) / 512.0;
    let c = (base >> vec2<u32>(9u)) + vec2<i32>(floor(q));
    let f0 = q - floor(q);
    let f = f0 * f0 * (3.0 - 2.0 * f0);
    var n = 0.0;
    for (var k = 0; k < 4; k++) {
        let d = vec2<i32>(k & 1, k >> 1);
        let w = select(1.0 - f.x, f.x, d.x == 1) * select(1.0 - f.y, f.y, d.y == 1);
        n += w * f32(pcg(bitcast<u32>(c.x + d.x) ^ pcg(bitcast<u32>(c.y + d.y) + 0x5ea5u)) & 1023u) / 1023.0;
    }
    return params.season.x + clamp((n - 0.5) * 2.6, -1.0, 1.0) * TREE_SPREAD;
}

// How much of its foliage a broadleaf tree carries (pines and firs keep
// theirs): leaves fall from October to mid-December and grow back from
// mid-March to mid-May.
fn leaf_cover(m: f32) -> f32 {
    return select(smoothstep(2.4, 4.3, m), 1.0 - smoothstep(9.9, 11.4, m), m > 7.0);
}

// How far the leaves have turned to their autumn colour (September to mid-October).
fn leaf_turn(m: f32) -> f32 {
    return smoothstep(8.5, 10.3, m);
}

// How new the leaves are: small, pale and yellow-green in April.
fn leaf_fresh(m: f32) -> f32 {
    return 1.0 - smoothstep(3.2, 4.8, m);
}

// Is every broadleaf tree in full leaf (so nothing needs working out)?
fn leaves_all_on() -> bool {
    let m = params.season.x;
    return leaf_cover(m - TREE_SPREAD) >= 1.0 && leaf_cover(m + TREE_SPREAD) >= 1.0;
}

// How dry the grass is: green in summer, straw by November, and green again
// from March to mid-May.
fn grass_dry(m: f32) -> f32 {
    return select(1.0 - smoothstep(2.0, 4.3, m), smoothstep(8.0, 11.5, m), m > 6.0);
}

// How tall the grass stands, as a share of its summer height: it dies back
// from mid-October and is all but gone from December to March.
fn grass_len(m: f32) -> f32 {
    return select(mix(0.06, 1.0, smoothstep(2.3, 4.5, m)), mix(1.0, 0.06, smoothstep(9.5, 11.8, m)), m > 6.0);
}

// Meadow flowers: from late March, at their best in April and May, over by June.
fn flower_time(m: f32) -> f32 {
    return smoothstep(2.8, 3.6, m) * (1.0 - smoothstep(4.6, 5.3, m));
}

// Newly fallen leaves on the ground: from late September, thickest in
// November and December, rotting away by mid-March.
fn leaf_fall(m: f32) -> f32 {
    return select(1.0 - smoothstep(0.0, 2.5, m), smoothstep(9.2, 10.8, m), m > 6.0);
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

// The running water's volume (flow.rs, water_vol.wgsl), in cells: `VOL` in flow.rs.
const VOL_CELLS: vec3<f32> = vec3<f32>(512.0, 128.0, 512.0);

// Which water is drawn at a place (from the camera, cm): 0, the simulated one, out of the
// volume; 1, the generated river in the chunks' meshes (chunk.rs: `water_mesh`); between
// the two, from 30 m to 38 m from the camera and in the volume's top and bottom 3 m, one
// pixel has the one and the next the other, more of the second the further (`water_mix`).
// (The volume ends 40 m off: cut there, the stream changed all at once along a line.)
fn water_far(rel: vec3<f32>) -> f32 {
    let q = (rel - params.vol.xyz) / params.vol.w;
    if (any(q.xz < vec2<f32>(2.0)) || any(q.xz > VOL_CELLS.xz - 2.0)) {
        return 1.0;
    }
    let side = smoothstep(3000.0, 3800.0, length(rel.xz));
    let face = 1.0 - smoothstep(2.0, 20.0, min(q.y, VOL_CELLS.y - q.y));
    return max(side, face);
}

// A number from 0 to 1 for a pixel, unlike its neighbours' and the same every frame.
fn water_mix(px: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(floor(px), vec2<f32>(0.06711056, 0.00583715))));
}

// A broadleaf's leaf, as the trees draw it (mesh.wgsl) and as it lies once
// fallen (`leaf_carpet` in materials.wgsl): half its width at `a`, from 0 at
// the stalk to 1 at the tip, in leaf lengths. `kind`: 0 oak, 1 birch, 2
// camphor (as in `chunk::shade_kind`).
fn leaf_half(kind: u32, a: f32) -> f32 {
    if (a >= 1.0) {
        return 0.0;
    }
    if (kind == 1u) {
        // Birch: a rounded triangle with a drawn-out point and a toothed edge.
        if (a <= 0.0) {
            return 0.0;
        }
        return 0.44 * min(a * 5.0, 1.0) * pow(1.0 - a, 0.75) * (0.90 + 0.10 * cos(a * 60.0));
    }
    if (kind == 2u) {
        // Camphor: smooth-edged, oval with a drawn-out point.
        if (a <= 0.02) {
            return 0.0;
        }
        return 0.50 * pow(a, 0.6) * pow(1.0 - a, 0.85);
    }
    // Oak: narrow at the stalk, widest past the middle, lobed.
    if (a <= 0.04) {
        return 0.0;
    }
    return 0.40 * pow(a, 0.7) * sqrt(1.0 - a) * (0.78 + 0.22 * cos(a * 25.0));
}

// The relief of a broadleaf's leaf, shared by the trees' (mesh.wgsl) and the
// fallen ones (`leaf_carpet` in materials.wgsl). `q`: the point in the leaf,
// `q.x` from -1 at the stalk to 1 at the tip, `q.y` across, in half-lengths
// (signed). `cup`: how much its sides curl up. Gives the midrib and veins
// (0 to 1, for their colour), where across it is (`s`, 0 on the midrib, 1
// at the edge), and how its normal leans, in its own frame (x along, y
// across): the sides rising from the midrib, and the midrib and the veins
// standing a little proud of the leaf, so that the light catches one flank
// of each and not the other. Veins: as many pairs as the tree's leaf has
// (oak 6, birch 8, camphor 5), slanting toward the tip, fading before the edge.
struct LeafRelief {
    tilt: vec2<f32>,
    rib: f32,
    vein: f32,
    s: f32,
}

fn leaf_relief(kind: u32, q: vec2<f32>, cup: f32) -> LeafRelief {
    var o: LeafRelief;
    let a = q.x * 0.5 + 0.5;
    let half = 2.0 * leaf_half(kind, a);
    o.s = clamp(abs(q.y) / max(half, 1e-3), 0.0, 1.0);
    o.rib = 1.0 - smoothstep(0.012, 0.03, abs(q.y) / mix(1.0, 0.3, a));
    let pairs = select(select(6.0, 8.0, kind == 1u), 5.0, kind == 2u);
    let vpos = (a - 0.55 * o.s * half) * pairs;
    o.vein = smoothstep(0.84, 0.94, abs(fract(vpos) - 0.5) * 2.0) * (1.0 - smoothstep(0.5, 0.95, o.s)) * step(0.06, a);
    var tl = vec2<f32>(0.0, -q.y * cup);                              // a side rises: its normal leans in
    tl.y += sign(q.y) * o.rib * (1.0 - o.rib) * 4.0 * 0.45;
    let vdir = normalize(vec2<f32>(1.0, -1.1 * sign(q.y) * half));    // across a vein, toward the next one
    tl += vdir * select(-1.0, 1.0, fract(vpos) < 0.5) * o.vein * (1.0 - o.vein) * 4.0 * 0.30;
    o.tilt = tl;
    return o;
}
