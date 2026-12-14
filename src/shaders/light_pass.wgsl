// A lit surface point, from the G-buffer or from a voxel hit.
struct Surf {
    ok: bool,
    pos: vec3<f32>,   // in `ring` cell coordinates
    ring: u32,
    n: vec3<f32>,     // geometric normal: where rays start
    ns: vec3<f32>,    // shading normal: how light falls (includes small relief)
    alb: vec3<f32>,
    emis: vec3<f32>,
    foliage: bool,    // leaves: thin, so some sun comes through from behind
    crown: bool,      // foliage drawn as the closed surface of a whole crown, not as single leaves
    lift: f32,        // how far (cells) secondary rays start above the surface
    t_min: f32,       // voxels to ignore near the start (cells)
};

fn surf_from_hit(h: Hit) -> Surf {
    var s: Surf;
    s.ok = h.hit;
    s.pos = h.pos;
    s.ring = h.ring;
    s.n = h.normal;
    s.ns = h.normal;
    s.alb = albedo(h.mat, h.cell, params.rings[h.ring].cell);
    // Snow lying on it: light that bounces off the ground is then white.
    // (Roughly: wherever a surface faces up and a hand's depth lies at that height.)
    let hr = params.rings[h.ring];
    s.foliage = h.mat == 14u || h.mat == 15u || is_shade(h.mat);
    let depth = snow_depth((h.pos.y - hr.cam.y) * hr.cell - params.sun_dir.w);
    var lying = smoothstep(2.0, 6.0, depth) * smoothstep(0.4, 0.8, h.normal.y);
    if (s.foliage) {
        // A crown: snow lies on the top of every bough (composite.wgsl), and
        // from the side one sees those tops, not the side of a block of
        // leaves. Without this a lake mirrored its shore's trees in their
        // autumn colours, bare of snow, under trees that stood white.
        lying = smoothstep(1.0, 7.0, depth) * max(smoothstep(-0.1, 0.5, h.normal.y), 0.5);
    }
    s.alb = mix(s.alb, vec3<f32>(0.88, 0.91, 0.96), lying * 0.85);
    s.emis = emission(h.mat);
    s.crown = s.foliage;
    s.lift = 0.02;
    s.t_min = 0.0;
    return s;
}

// What the lamp sends to a surface facing `n`, if nothing is in the way.
// `to_lamp`: from the surface point to the lamp, cm.
fn lamp_radiance(to_lamp: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let dist = length(to_lamp);
    let ndl = max(dot(n, to_lamp / max(dist, 1e-3)), 0.0);
    return LAMP_COLOR * params.lamp.w * ndl / (dist * dist / 10000.0 + 0.06) * (1.0 - smoothstep(1200.0, 1800.0, dist));
}

// Light arriving at surface `first`, split in two so each part can be handled
// the best way:
//   vis  whether the sun reaches the point (one shadow ray). The sun's actual
//        contribution is computed later at full resolution with the detailed
//        normal, so relief and highlights stay crisp.
//   ind  bounce light: sky and light reflected off other surfaces (one path).
//   lamp whether the lamp reaches the point. Like the sun's, its contribution
//        is computed later at full resolution, so the relief of a lamp-lit
//        wall is as crisp while walking as when standing still.
// The foliage masses round twigs: oak, birch, camphor, pine, fir.
fn is_shade(m: u32) -> bool {
    return m == 23u || (m >= 26u && m <= 29u);
}

const SHADOW_STEPS: u32 = 256u; // step limit of sun shadow rays
// How much of the light filtered through a crown its far surface shows:
// about what the single leaves drawn near you add up to.
const CROWN_BACKLIGHT: f32 = 0.5;
// A sun ray deep in foliage looks on for the hill that may hide the sun:
// up to this many times, each from this far (cm) beyond the foliage it met.
const FOLIAGE_LOOKS: u32 = 4u;
const FOLIAGE_SKIP: f32 = 400.0;
// Each further stretch of foliage such a look meets lets this share of the
// light through: a deep line of trees is dark, but not black. (1 = foliage
// beyond costs nothing, which was too bright; 0 = it blocks like a wall,
// which was too dark.)
const FOLIAGE_DEEPER: f32 = 0.25;


struct Light {
    ind: vec3<f32>,
    vis: f32,
    lamp: f32,
};

// The air between the eye and far things, as a landscape painter does it:
// distance turns everything toward blue, first keeping its lights and darks
// (blue hills, still with white snow), and only very far away fading into
// the sky. Thicker low down (valleys, over water), thinner with height.
const AIR_REACH: f32 = 260000.0;    // cm over which low air takes on most of the blue

fn fogged(L: vec3<f32>, rd: vec3<f32>, dist_cm: f32) -> vec3<f32> {
    let cam_alt = -params.sun_dir.w;                       // camera height above the water line
    let mid_alt = max(cam_alt + 0.5 * rd.y * dist_cm, 0.0);
    let depth = dist_cm / AIR_REACH * (0.35 + 1.0 * exp(-mid_alt / 12000.0));
    // The air's own colour: the blue of the sky a third of the way up in
    // that direction (so it follows the hour), deepened toward violet.
    let flat = normalize(vec3<f32>(rd.x, 0.0, rd.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let blue = sky(normalize(flat + vec3<f32>(0.0, 0.45, 0.0)), false) * vec3<f32>(0.55, 0.66, 1.0);
    let air = mix(blue, sky(rd, false), 1.0 - exp(-depth * 0.22));
    return hazed(mix(air, L, exp(-depth)), rd, dist_cm);
}

// How much of a medium that thins out with height (by e every `h` cm) a ray
// passes through: from height `a0`, climbing `dy` per cm, over `dist` cm.
fn through_layer(a0: f32, dy: f32, dist: f32, h: f32) -> f32 {
    let k = dy * dist / h;
    // (1 - exp(-k)) / k, also right for a level ray (k near 0) and bounded for a steeply falling one.
    let part = select((1.0 - exp(-k)) / k, 1.0 - 0.5 * k, abs(k) < 1e-3);
    return exp(-max(a0, 0.0) / h) * dist * min(part, 60.0);
}

// Fog, the haze of falling rain, and mist over the low ground, between the
// eye and something `dist_cm` away (the sky: a large number). All three
// lie low and thin out with height: fog and rain haze over 300 m, mist
// over 25 m. So a mountain top stands clear of the mist, a view down into
// the valley shows it as a white floor, and the sky straight up is hidden
// by thick fog only.
const FOG_TOP: f32 = 30000.0;
const MIST_TOP: f32 = 2500.0;
fn hazed(L: vec3<f32>, rd: vec3<f32>, dist_cm: f32) -> vec3<f32> {
    let fog = params.wx0.z;
    let mist = params.wx0.w;
    if (fog + mist <= 0.001) {
        return L;
    }
    let a0 = cam_alt();
    let dist = min(dist_cm, 6.0e6);
    let od = fog * fog * 5.0e-4 * through_layer(a0, rd.y, dist, FOG_TOP) + mist * 2.2e-4 * through_layer(a0, rd.y, dist, MIST_TOP);
    // Lit by the whole sky, and by the sun as far as the clouds let it
    // through; brighter toward the sun.
    let toward = max(dot(rd, params.sun_dir.xyz), 0.0);
    // (Half way from the zenith's colour to grey: droplets scatter all colours alike, and blue sky alone made it violet at dawn.)
    let zenith = sky(vec3<f32>(0.0, 1.0, 0.0), false) * 1.15;
    let c = mix(zenith, vec3<f32>(dot(zenith, vec3<f32>(0.25, 0.6, 0.15))), 0.5) + sun_color() * params.wx3.w * (0.10 + 0.35 * toward * toward);
    return mix(c, L, exp(-od));
}

// Direction through point `at` of screen pixel `px` (0.5, 0.5 = its centre),
// with the picture shifted by `shift` (clip units).
fn screen_dir(px: vec2<u32>, at: vec2<f32>, shift: vec2<f32>) -> vec3<f32> {
    let res = vec2<f32>(f32(params.width), f32(params.height));
    var uv = (vec2<f32>(px) + at) / res * 2.0 - 1.0;
    uv.y = -uv.y;
    uv -= shift;
    let tf = params.cam_fwd.w;
    return normalize(params.cam_fwd.xyz
        + params.cam_right.xyz * uv.x * tf * (res.x / res.y)
        + params.cam_up.xyz * uv.y * tf);
}

// The direction the mesh pass actually drew a pixel along. For anti-aliasing
// the mesh is drawn shifted by a different fraction of a pixel every frame;
// this takes that shift into account.
fn pixel_dir(px: vec2<u32>, jitter: vec2<f32>) -> vec3<f32> {
    return screen_dir(px, jitter, vec2<f32>(params.cam_right.w, params.cam_up.w));
}

// The direction through the exact centre of a pixel, whatever this frame's shift.
fn centre_dir(px: vec2<u32>) -> vec3<f32> {
    return screen_dir(px, vec2<f32>(0.5), vec2<f32>(0.0));
}

// ---------------------------------------------------------------- water ---

// Water is drawn as a surface of its own after the ground (mesh.wgsl:
// `fs_water`), into a picture that says for every pixel how far off the
// water is, if there is any in front of the ground.
//
// What `water_t` found, for whoever shades the water: x > 0.5 if it is a
// river (not a lake), then its velocity (x, z; cm/s) and how far across
// the stream the point is; and how the surface slopes there (its rise per
// cm along x and along z: nothing in a pool, steep in a fall).
var<private> water_flow: vec4<f32>;
var<private> water_slope: vec2<f32>;

// The lakes' level as a plane: for rays that are not the camera's (a
// mirror's), and for the view of the bare voxels, which has no meshes.
// Distance along the ray, or -1 if it reaches a solid surface (at `dist`,
// or none if dist <= 0) first or never gets there.
fn lake_t(rd: vec3<f32>, dist: f32) -> f32 {
    let wy = params.sun_dir.w;
    if (wy >= 0.0 || rd.y > -1e-4) {
        return -1.0;
    }
    let t = wy / rd.y;
    if (t > 4.0e6 || (dist > 0.0 && t >= dist)) {
        return -1.0;
    }
    return t;
}

// Distance along the camera's ray through pixel `px` to the water's
// surface, or -1 if there is none before the ground.
fn water_t(px: vec2<u32>, rd: vec3<f32>, dist: f32) -> f32 {
    water_flow = vec4<f32>(0.0);
    water_slope = vec2<f32>(0.0);
    if (params.mode == 1u) {
        return lake_t(rd, dist);
    }
    let p = vec2<i32>(px);
    let w = textureLoad(water_buf, p, 0);
    if (w.x <= 0.0) {
        return -1.0;
    }
    water_flow = vec4<f32>(select(0.0, 1.0, w.w > -0.5), w.yzw);
    // The surface's slope, from where it is in the next pixel to the right and the next one down.
    let a = textureLoad(water_buf, p + vec2<i32>(1, 0), 0).x;
    let b = textureLoad(water_buf, p + vec2<i32>(0, 1), 0).x;
    if (a > 0.0 && b > 0.0 && w.w > -0.5) {
        let here = centre_dir(px) * w.x;
        let n = cross(centre_dir(px + vec2<u32>(1u, 0u)) * a - here, centre_dir(px + vec2<u32>(0u, 1u)) * b - here);
        if (abs(n.y) > 1e-4 * length(n)) {
            water_slope = clamp(-n.xz / n.y, vec2<f32>(-4.0), vec2<f32>(4.0));
        }
    }
    return w.x;
}

// One field of ripples: its slope (x, z) at `w` (world cm). Its crests lie
// across `dir`, `size.x` cm from one to the next and `size.y` cm long, they
// run along `dir` at `run` cm/s, and change shape as `tau` goes by.
fn ripple_field(w: vec2<f32>, tau: f32, dir: vec2<f32>, size: vec2<i32>, run: f32, life: i32) -> vec2<f32> {
    let q = vec3<f32>(dot(w, dir) - run * params.prev_right.w, tau, dot(w, vec2<f32>(-dir.y, dir.x)));
    let sc = vec3<i32>(size.x, life, size.y);
    let e = vec2<f32>(size) * 0.3;
    let v0 = vnoise3(vec3<i32>(0), q, sc);
    let d = vec2<f32>(vnoise3(vec3<i32>(0), q + vec3<f32>(e.x, 0.0, 0.0), sc) - v0, vnoise3(vec3<i32>(0), q + vec3<f32>(0.0, 0.0, e.y), sc) - v0);
    // (Across the crests the slope is as steep as before; along them, less by as much as they are longer.)
    let along = d.x;
    let across = d.y * f32(size.x) / f32(size.y);
    return dir * along + vec2<f32>(-dir.y, dir.x) * across;
}

// Ripple normal at a point on the water (position in ring-0 cells).
fn water_normal(p: vec3<f32>, t: f32) -> vec3<f32> {
    let r = params.rings[0];
    // The third noise axis is time, so ripples shift and change shape. (So
    // the ring's own height must stay out of it: with it in, the pattern
    // jumped to another, 64 cm of that axis or 2.9 s away, each time the
    // finest ring moved up or down a chunk, as it does going down to a lake.)
    let base = vec3<i32>(r.origin.x, 0, r.origin.z) * (64 * i32(r.cell));
    let local = vec3<f32>(p.x * r.cell, params.prev_right.w * 22.0, p.z * r.cell);
    let w = vec2<f32>(base.xz) + local.xz;
    // How much water a pixel covers there, along the line of sight: seen
    // at a low angle it is a long strip (11 m of it 100 m off, from eye
    // height). Ripples smaller than that cannot be drawn: one point of them
    // a pixel, a new one each frame, is a flicker. So each field fades out
    // as the strip grows from a quarter of its crests' spacing to the whole
    // of it. (Before, two square noises of 32 and 128 cm, only flattened
    // by 1 / (1 + t / 25 m): standing by the lake, in the water just under
    // the far shore, 2.50 % of the pixels jumped by more than 6 of 255 and
    // back from one frame to the next; now 0.09 %, which is what is left
    // there with no ripples at all. Half way there, 0.79 % and 0.06 %. Fading from 0.6 of the spacing to twice it: 0.30 % and
    // 1.15 %. The shading pass: 2.52 ms before, 2.68 ms now, four runs each.)
    let px = t * 2.0 * params.cam_fwd.w / f32(params.height);
    let strip = px / max(abs(p.y - r.cam.y) * r.cell / max(t, 1.0), 0.02);
    // Fields of three unlike sizes, each across the wind at its own angle,
    // so that no grid shows; the wind's gusts ruffle the water in patches.
    var g = vec2<f32>(0.0);
    let f0 = 1.0 - smoothstep(0.25, 1.0, strip / 26.0);
    if (f0 > 0.0) {
        // (Two small fields crossing, each running its own way: one alone, changing
        // shape faster than it ran, was seen to rock back and forth on the spot, and
        // its long crests all lay one way.)
        g += ripple_field(w, local.y, vec2<f32>(0.999, -0.052), vec2<i32>(26, 38), 30.0, 80) * 0.8 * f0;
        g += ripple_field(w, local.y, vec2<f32>(0.139, 0.990), vec2<i32>(31, 44), 26.0, 95) * 0.7 * f0;
    }
    let f1 = 1.0 - smoothstep(0.25, 1.0, strip / 83.0);
    if (f1 > 0.0) {
        g += ripple_field(w, local.y, vec2<f32>(0.545, 0.839), vec2<i32>(83, 120), 40.0, 200) * 0.9 * f1;
    }
    let f2 = 1.0 - smoothstep(0.25, 1.0, strip / 310.0);
    if (f2 > 0.0) {
        g += ripple_field(w, local.y, vec2<f32>(0.891, 0.454), vec2<i32>(310, 420), 55.0, 400) * 0.45 * f2;
        g *= 0.45 + 1.0 * smoothstep(0.3, 0.7, vnoise2(w / 1400.0 + vec2<f32>(0.05, 0.02) * params.prev_right.w));
    }
    let rain = params.wx0.y * smoothstep(-0.5, 1.5, params.wx1.x);
    if (rain > 0.0 && t < 3000.0) {
        // Rain: every drop sends out a ring. One drop at a time in each
        // 36 cm square, at its own moment and its own spot.
        let w = vec2<f32>(base.xz) + local.xz;
        let cell = floor(w / 36.0);
        let h = hash_cell(vec3<i32>(vec2<i32>(cell), 7).xzy);
        let age = fract(params.prev_right.w * 1.7 + f32(h & 255u) / 255.0);
        let centre = (cell + 0.5 + (vec2<f32>(f32((h >> 8u) & 255u), f32((h >> 16u) & 255u)) / 255.0 - 0.5) * 0.4) * 36.0;
        let off = w - centre;
        let dist = length(off) + 1e-3;
        // (Fewer squares have a drop in light rain; a ring fades as it widens.)
        let on = step(f32((h >> 24u) & 255u) / 255.0, 0.25 + 0.75 * rain);
        let ring = exp(-pow((dist - age * 11.0) / 1.3, 2.0)) * (1.0 - age) * on;
        g += off / dist * ring * 1.6 * (1.0 - t / 3000.0);
    }
    // And all of them flatten with distance, little by little, down to
    // nothing 45 m off: a tilt bends the mirror image by as many pixels far
    // off as close by, and far water that swings as wide as the water at
    // one's feet looks rough, where a real lake seen from afar lies still.
    let far = t / 2500.0;
    let flat = (1.0 - smoothstep(1500.0, 4500.0, t)) / (1.0 + far * far);
    return normalize(vec3<f32>(-g.x, 0.0, -g.y) * 0.22 * flat + vec3<f32>(0.0, 1.0, 0.0));
}

// How far (in lighting pixels) the water's mirror rays are spread around
// their pixel: a soft-edged spot about three pixels across.
const MIRROR_SPREAD: f32 = 1.5;
const MIRROR_SPREAD_STILL: f32 = 2.5;

// Is this surface glossy enough to mirror its surroundings? Wet ground by the
// water, polished planks.
// Is this a lake's or its shore's (`mark_shore` in chunk.rs)? Only there is
// the ground wet near the lakes' level and a lake's bed under it: a pit dug
// that low elsewhere is dry. (Cards have no such mark, nor the bare voxels:
// they go by the height alone.)
fn by_lake(info: u32) -> bool {
    return params.mode == 1u || ((info >> 9u) & 3u) != 0u;
}

fn is_glossy(info: u32, above_water: f32) -> bool {
    let mat = info & 0xffu;
    return mat == 17u || (above_water > -1.0 && above_water < 24.0 && mat != 10u && mat != 14u && mat != 15u && by_lake(info));
}

// -------------------------------------------------- history of a pixel ---

const SKIP_PERIOD: u32 = 4u;     // a settled pixel is traced once in this many frames
const SETTLED: f32 = 6.0;        // samples a pixel needs before it may take turns
const ACTIVE_FRAMES: f32 = 12.0; // after a change, trace every frame for this long

// Last frame's light for a surface point.
struct Reuse {
    ok: bool,
    L: vec4<f32>,   // bounce light, sun visibility
    count: f32,     // samples behind it
    lamp: f32,      // lamp visibility
    busy: f32,      // this pixel: 1 = a sample disagreed with history, 2+ = the light changed here
    near: f32,      // 2+ = the light changed within two pixels of here
    open: f32,      // how much of what falls from the sky gets here (see J_OPEN)
    open_n: f32,    // rays behind that
};

// Find where the point was on screen last frame and read what was stored
// there, if it really is the same surface (same plane, same facing).
// `rel`: position relative to the camera (cm), `n`: surface normal.
// A leaf, too, keeps only its own history: it does not take up that of
// leaves nearby. It used to (any leaf within 40 cm turned the same way to
// the sun, and wood within 12 cm, when its own history did not match), so
// that its light would not start over each time the sub-pixel shift put
// another leaf under the pixel. But standing still, light handed from leaf
// to leaf for hundreds of frames drifted away from what the rays find: dark
// patches spread over sunlit crowns for seconds after one stopped walking.
// Measured under the pines by the lake (sun visibility, against the plain
// average of 1024 frames with the denoiser off, auto exposure off; mean
// difference over 16 px blocks, of 255): walking 3.2, then 8.0 after
// standing 1000 frames; without it, 2.6 and 1.4. Counting the borrowed
// light as a single sample still drifted, to 3.0. Without it, pixels
// unsteady after standing 300 frames at the start (frame-to-frame deviation
// over 4 of 255) went from 0.54 to 0.65 % in June, 0.37 to 0.39 % in March;
// 44 frames after stopping by the lake, no change. The trace pass is
// 0.26 ms shorter (a leaf read 16 pixels of history, now 4).
// `body`: the piece on its way down the point is part of (0: none). Its history
// is looked up where that point of it was last frame, facing as it faced then:
// what moves keeps its light, and nothing else loses its own.
fn reuse_history(lp: vec2<u32>, rel: vec3<f32>, n_now: vec3<f32>, dist: f32, blade_slack: f32, body: u32) -> Reuse {
    var out: Reuse;
    out.ok = false;
    out.count = 0.0;
    out.busy = 0.0;
    out.near = 0.0;
    out.open = 1.0;
    out.open_n = 0.0;
    let ld = light_dims();
    let lsf = f32(light_scale());
    let res = vec2<f32>(f32(params.width), f32(params.height));
    var q = rel + params.cam_delta.xyz; // position relative to last frame's camera
    var n = n_now;
    if (body != 0u) {
        q = body_was(body, rel);
        n = body_turn(params.prev_bodies[body], body_turn_back(params.bodies[body], n_now));
    }
    let w = dot(params.prev_fwd.xyz, q);
    if (w <= 1.0) {
        return out;
    }
    let t = params.prev_fwd.w;
    let ndc = vec2<f32>(dot(params.prev_right.xyz, q) / (res.x / res.y * t * w), dot(params.prev_up.xyz, q) / (t * w));
    var fp = (vec2<f32>((ndc.x * 0.5 + 0.5) * res.x, (0.5 - ndc.y * 0.5) * res.y) - 0.5 - vec2<f32>(sample_off_prev())) / lsf;
    if (camera_still() && body == 0u) {
        fp = vec2<f32>(lp); // nothing moved: this pixel's own history, untouched
    }
    let base = floor(fp);
    let f = fp - base;
    var sum = vec4<f32>(0.0);
    var csum = 0.0;
    var lsum = 0.0;
    var osum = vec2<f32>(0.0);
    var wsum = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let o = vec2<i32>(i32(k & 1u), i32(k >> 1u));
        let pc = vec2<i32>(base) + o;
        if (pc.x < 0 || pc.y < 0 || pc.x >= i32(ld.x) || pc.y >= i32(ld.y)) {
            continue;
        }
        let j = (u32(pc.y) * ld.x + u32(pc.x)) * HS;
        let g1 = hist_prev[j + 1u];
        let g2 = hist_prev[j + 2u];
        // Grass blades stand up to 13 cm off the ground they are lit with.
        if (g1.w > 0.0 && dot(g2.xyz, n) > 0.85 && abs(dot(n, g1.xyz - q)) < 0.01 * dist + 1.5 + blade_slack) {
            // The four pixels round the point count by how near they are.
            let bw = (1.0 - abs(f32(o.x) - f.x)) * (1.0 - abs(f32(o.y) - f.y)) + 1e-4;
            sum += hist_prev[j] * bw;
            csum += hist_prev[j + 3u].x * bw;
            lsum += hist_prev[j + 4u].w * bw;
            osum += hist_prev[j + 5u].xy * bw;
            wsum += bw;
        }
    }
    if (wsum <= 0.0) {
        return out;
    }
    out.ok = true;
    out.L = sum / wsum;
    out.count = csum / wsum;
    out.lamp = lsum / wsum;
    out.open = osum.x / wsum;
    out.open_n = osum.y / wsum;
    // A confirmed change (2 or more) anywhere within two pixels counts; a
    // mere suspicion (1) only counts for the pixel itself.
    let c = vec2<i32>(round(fp));
    for (var dy = -2; dy <= 2; dy += 2) {
        for (var dx = -2; dx <= 2; dx += 2) {
            for (var e = 0; e < 2; e++) {
                // two rings of taps: at distance 2 and at distance 1
                let pc = c + vec2<i32>(dx, dy) / (1 + e);
                if (pc.x >= 0 && pc.y >= 0 && pc.x < i32(ld.x) && pc.y < i32(ld.y)) {
                    let v = max(hist_prev[(u32(pc.y) * ld.x + u32(pc.x)) * HS + 4u].z, 0.0); // negative marks a skipped pixel
                    if (dx == 0 && dy == 0) {
                        out.busy = v;
                    } else if (v >= 2.0) {
                        out.near = max(out.near, v);
                    }
                }
            }
        }
    }
    return out;
}

// ----------------------------------------------- the rays of one pixel ---
//
// What a lighting pixel traces: the mirror ray of water or a glossy surface,
// then the light at its surface (sun, lamp, one path of bounce light). It is
// written as a list of stages, `job_state`, each of which ends by starting a
// ray (`ray_begin`) or by moving on. `job_advance` runs stages until a ray
// is under way or the pixel is done (the stages are in the order they follow
// one another, so one pass through them does it); the caller then steps that ray
// (`ray_step`) and calls again. So one thread can work through a pixel's
// rays a step at a time, and take up another pixel the moment it is done.

const J_DONE: u32 = 0u;
const J_MIRROR: u32 = 1u;       // start the mirror ray, if the pixel has a mirror
const J_MIRROR_HIT: u32 = 2u;
const J_LIGHT: u32 = 3u;        // start on the light at the surface
const J_SURFACE: u32 = 4u;      // at a surface (the pixel's, then each bounce's): sun ray
const J_SUN_RAY: u32 = 5u;      // a sun ray came back: follow it through foliage
const J_SUN: u32 = 6u;          // the sun's share is known: lamp ray
const J_LAMP_RAY: u32 = 7u;
const J_LAMP: u32 = 8u;         // the lamp's share is known: the back of a crown
const J_CROWN: u32 = 9u;
const J_LEAF_BACK: u32 = 10u;
const J_BOUNCE: u32 = 11u;      // send the bounce ray
const J_BOUNCE_HIT: u32 = 12u;
const J_OPEN: u32 = 13u;        // the ray toward where the rain and snow come from is back

var<private> job_state: u32;
var<private> job_s: Surf;            // the surface being lit
var<private> job_cam_rd: vec3<f32>;  // the camera ray of the pixel
var<private> job_tw: f32;            // distance to the water along it, or <= 0
var<private> job_lp: vec2<u32>;
var<private> job_info: u32;
var<private> job_rel_y: f32;
// Outcome.
var<private> job_light: Light;
var<private> job_refl: vec3<f32>;
var<private> job_mirror_shows: f32;   // 0: what `job_refl` says; 1: the sky in the direction `job_refl`; 2: that sky with its clouds
// How far behind the mirror the mirrored thing is, cm.
var<private> mirror_depth: f32;
// Under way.
var<private> job_mirror_rd: vec3<f32>;
var<private> job_mirror_sky: bool;
var<private> job_sun_c: vec3<f32>;
var<private> job_dir: vec3<f32>;     // the direction the path arrived from
var<private> job_thr: vec3<f32>;     // how much of the light found from here on reaches the pixel
var<private> job_b: u32;             // bounces so far
var<private> job_p: vec3<f32>;       // where this surface's rays start
var<private> job_sd: vec3<f32>;      // toward a point of the sun's disc
var<private> job_gndl: f32;
var<private> sun_then: u32;          // the stage to go to when the sun ray is settled
var<private> sun_soft: bool;
var<private> sun_through: f32;
var<private> sun_k: u32;
var<private> sun_looking: bool;
var<private> sun_share: f32;         // the answer
var<private> lamp_dist: f32;
var<private> lamp_share: f32;        // the answer
var<private> job_open_ask: bool;     // send the ray up into the weather for this pixel
var<private> job_open: f32;          // what it found: 0 under cover, 1 under the sky; -1 not asked

fn job_begin(s: Surf, cam_rd: vec3<f32>, tw: f32, lp: vec2<u32>, info: u32, rel_y: f32) {
    job_s = s;
    job_cam_rd = cam_rd;
    job_tw = tw;
    job_lp = lp;
    job_info = info;
    job_rel_y = rel_y;
    job_light.ind = vec3<f32>(0.0);
    job_light.vis = 0.0;
    job_light.lamp = 0.0;
    job_refl = vec3<f32>(0.0);
    job_mirror_shows = 0.0;
    mirror_depth = 0.0;
    job_open = -1.0;
    ray_on = false;
    job_state = J_MIRROR;
}

// The sky a mirror shows in direction `rd`; `detailed`: with its sun,
// stars and clouds (water), or plain (a glossy surface).
fn mirrored_sky(rd: vec3<f32>, detailed: bool) -> vec3<f32> {
    var c = sky(rd, detailed);
    if (detailed) {
        // The clouds in the mirror: walked more coarsely than the
        // sky's own (the water's ripples blur them anyway).
        let cl = clouds(cam_xz(), max(cam_alt(), 0.0), rd, 1.0e9, 10, 0.5);
        c = hazed(c * cl.a + cl.rgb, rd, 1.0e9);
    }
    return min(c, vec3<f32>(60.0));
}

// What a mirror at `p` (cells of `ring`) shows along `rr`: one ray through
// the voxels, lit simply (sun + sky), or the sky itself.
fn mirror_begin(p: vec3<f32>, ring: u32, rr: vec3<f32>, t_min: f32, sky_detail: bool) {
    job_mirror_rd = rr;
    job_mirror_sky = sky_detail;
    // Mirror images need much finer geometry than soft bounce light does.
    ray_begin(p, ring, rr, max(params.lod_primary * 3.0, 0.004), 320u, t_min);
    job_state = J_MIRROR_HIT;
}

// How much of the sun's light reaches `p` along `job_sd`: 0 behind anything
// solid, 1 in the open. The answer is in `sun_share` at stage `then`.
// With `soft`, a mass of leaves round a spray of twigs is not a wall: the
// sun gets through, losing part of its light for each of the first two
// 70 cm of foliage. So the leaves drawn inside such a mass are lit, less and
// less with depth, and the shade under the tree is soft. Deeper than that a
// little still filters down (half of what was left).
// But only if the sun reaches the tree at all: a ray still in foliage after
// that is followed on (see FOLIAGE_LOOKS), and gets nothing if it meets
// something solid. (A birch in the shadow of a hill used to be lit as soon
// as its ray met another tree further up the slope.)
// A ray that runs out of steps counts as blocked. Such rays are the long
// ones skimming the ground toward a low sun, and most of them are on their
// way into a hillside: counting them as clear let dawn light through the
// mountain the sun was still behind.
// Sun rays are traced exactly (lod 0): a node is never taken as one solid
// block of its main material, however far the ray has gone. Coarsened, a
// ray 40 to 80 m out took a whole block of a wood as solid foliage, and
// whether it was then in the 16 cm ring (see-through foliage) or the 64 cm
// ring (solid leaf clumps) depended on where the ring windows stood, so on
// the way the camera came: a spot in a wood was lit when loaded there and
// shaded after walking 5 m back to it (mean ground level 70.9 and 53.2 of
// 255). Exact, it is 78.5 and 75.9. Cost: 0.24 to 0.73 ms more in the trace
// pass (start view, wood view). A distance past which rays went on in the
// 64 cm ring made it steady but darker than exact; a coarser grid made
// see-through, or the leaf cards added to the 1 to 16 cm rings' foliage,
// still changed with the way walked.
fn sun_begin(p: vec3<f32>, ring: u32, t_min: f32, soft: bool, then: u32) {
    sun_then = then;
    sun_soft = soft;
    sun_through = 1.0;
    sun_k = 0u;
    sun_looking = false;
    ray_begin(p, ring, job_sd, 0.0, SHADOW_STEPS, t_min);
    job_state = J_SUN_RAY;
}

fn job_advance() {
    if (job_state == J_MIRROR) {
        job_state = J_LIGHT;
        if (job_tw > 0.0) {
            // Water in front of the surface: trace what it mirrors.
            // The mirror ray goes through a random point of the patch of screen
            // this lighting pixel stands for, a new one every frame, moving or
            // not. The mirrored voxels are full of detail smaller than a pixel;
            // a ray through the same point every frame (as it was while standing
            // still) picks out a speckle of it, which the ripples then make
            // sparkle. Averaged over frames, random points give the smooth image
            // that used to appear only while walking.
            let lsf = f32(light_scale());
            let spread = (vec2<f32>(rand(), rand()) + vec2<f32>(rand(), rand()) - 1.0) * select(MIRROR_SPREAD, MIRROR_SPREAD_STILL, camera_still());
            var rdw = pixel_dir(job_lp * light_scale(), (vec2<f32>(0.5) + spread) * lsf);
            var twj = lake_t(rdw, -1.0);
            if (params.mode == 1u || twj <= 0.0) {
                rdw = job_cam_rd;
                twj = job_tw;
            }
            let r = params.rings[0];
            let p = r.cam + rdw * (twj / r.cell);
            // The image of a *flat* mirror is traced and kept: it is smooth, so it
            // can be reused from frame to frame without blurring. The ripples are
            // put on afterwards, at full resolution, by the shading pass.
            var rr = reflect(rdw, vec3<f32>(0.0, 1.0, 0.0));
            rr.y = max(rr.y, 0.02);
            mirror_begin(p + vec3<f32>(0.0, 0.5 / r.cell, 0.0), 0u, normalize(rr), 0.0, true);
        } else if (job_s.ok && feat(F_REFLECT) && is_glossy(job_info, job_rel_y - params.sun_dir.w)) {
            // Glossy surface: trace what it mirrors.
            let rr = reflect(job_cam_rd, job_s.n);
            if (dot(rr, job_s.n) > 0.03) {
                mirror_begin(job_s.pos + job_s.n * job_s.lift, job_s.ring, rr, job_s.t_min * 2.0, false);
            }
        }
    }
    if (job_state == J_MIRROR_HIT && !ray_on) {
        let h = ray_hit;
        if (!h.hit) {
            // The sky. Not looked at here: its colour, and for water its
            // clouds (a walk of ten steps through them), would be worked
            // out by this thread alone while the others of its group wait.
            // The direction is kept in the colour's place, and
            // `light_store`, where the threads go together, turns it into
            // the colour (`mirrored_sky`).
            mirror_depth = 4.0e6; // as good as infinitely far
            job_refl = job_mirror_rd;
            job_mirror_shows = select(1.0, 2.0, job_mirror_sky);
        } else {
            mirror_depth = h.dist;
            let s = surf_from_hit(h);
            let lit = s.alb * (sun_color() * params.wx3.w * max(dot(s.n, params.sun_dir.xyz), 0.0) * 0.7 + sky(vec3<f32>(0.0, 1.0, 0.0), false) * 0.45) + s.emis;
            job_refl = min(fogged(lit, job_mirror_rd, h.dist), vec3<f32>(60.0));
        }
        job_state = J_LIGHT;
    }
    if (job_state == J_LIGHT && !ray_on) {
        if (job_s.ok) {
            // (Light that has bounced: the sun as the clouds dim it on average,
            // not point by point. Smooth, and the same from frame to frame.)
            job_sun_c = sun_color() * params.wx3.w;
            job_dir = vec3<f32>(0.0, 1.0, 0.0);
            job_thr = vec3<f32>(1.0);
            job_b = 0u;
            job_state = J_SURFACE;
        } else {
            job_state = J_DONE;   // the sky: nothing to light
        }
    }
    if (job_state == J_BOUNCE_HIT && !ray_on) {
        if (ray_hit.spent) {
            job_state = J_DONE;   // unknown, so no light from there (not the open sky's)
        } else {
            job_s = surf_from_hit(ray_hit);
            job_b += 1u;
            job_state = J_SURFACE;
        }
    }
    if (job_state == J_SURFACE && !ray_on) {
        if (!job_s.ok) {
            job_light.ind += job_thr * sky(job_dir, false);
            job_state = J_DONE;
        } else {
            // (Not the lamp's own glow: the lamp ray below already brings the
            // lamp's light to every bounce point. Counted here as well, the one
            // ray in thousands that happens to hit the small flame left a bright
            // spot that came and went: very visible at night.)
            if (job_b > 0u && job_s.emis.r <= job_s.emis.b) {
                job_light.ind += job_thr * job_s.emis;
            }
            // Secondary rays start in the ring the surface was found in.
            job_p = job_s.pos + job_s.n * job_s.lift;
            job_sd = normalize(params.sun_dir.xyz + random_unit() * 0.009);
            job_gndl = dot(job_s.n, job_sd);
            if (job_gndl > 0.0 && job_sun_c.x > 0.0) {
                // Ignore voxels until the ray is `t_min` cells above the surface plane,
                // so the voxel staircase under a smooth slope doesn't shadow it.
                sun_begin(job_p, job_s.ring, min(job_s.t_min / max(job_gndl, 0.15), 10.0), job_b == 0u, J_SUN);
            } else {
                sun_share = 0.0;
                job_state = J_SUN;
            }
        }
    }
    if (job_state == J_SUN_RAY && !ray_on) {
        let sh = ray_hit;
        let shade = sun_soft && sh.hit && is_shade(sh.mat);
        if (!sun_looking && shade && sun_k < 2u) {
            // (A birch's foliage, material 26, is thinner: more gets through.)
            sun_through *= select(0.62, 0.80, sh.mat == 26u);
            sun_k += 1u;
            ray_begin(sh.pos + job_sd * (70.0 / params.rings[sh.ring].cell), sh.ring, job_sd, 0.0, SHADOW_STEPS, 0.0);
        } else if (!sun_looking && shade) {
            // Deep in foliage: half of what is left still filters down, however
            // much foliage follows, unless something solid stands behind it. So
            // look on, in long skips, from beyond each stretch of foliage in turn.
            sun_looking = true;
            sun_k = 1u;
            ray_begin(sh.pos + job_sd * (FOLIAGE_SKIP / params.rings[sh.ring].cell), sh.ring, job_sd, 0.0, 128u, 0.0);
        } else if (!sun_looking) {
            sun_share = select(0.0, sun_through, !sh.hit && !sh.spent);
            job_state = sun_then;
        } else if (shade && sun_k < FOLIAGE_LOOKS) {
            sun_through *= FOLIAGE_DEEPER;
            sun_k += 1u;
            ray_begin(sh.pos + job_sd * (FOLIAGE_SKIP / params.rings[sh.ring].cell), sh.ring, job_sd, 0.0, 128u, 0.0);
        } else {
            sun_share = select(sun_through * 0.5, 0.0, sh.spent || (sh.hit && !is_shade(sh.mat)));
            job_state = sun_then;
        }
    }
    if (job_state == J_SUN && !ray_on) {
        if (job_gndl > 0.0 && job_sun_c.x > 0.0) {
            if (job_b == 0u) {
                job_light.vis = sun_share;
            } else {
                job_light.ind += job_thr * job_s.alb * job_sun_c * max(dot(job_s.ns, job_sd), 0.0) * sun_share;
            }
        }
        // Does the lamp reach this point? One shadow ray toward a random point
        // of the flame (so the shadow edge is soft).
        lamp_share = 0.0;
        job_state = J_LAMP;
        if (params.lamp.w > 0.0) {
            let n = select(job_s.ns, job_s.n, job_b == 0u);
            let cell = params.rings[job_s.ring].cell;
            let d = params.rings[job_s.ring].cam + (params.lamp.xyz + random_unit() * 5.0) / cell - job_p;
            lamp_dist = length(d) * cell;
            if (lamp_dist <= 1800.0 && dot(n, d) > 0.0) {
                ray_begin(job_p, job_s.ring, normalize(d), 0.0, 128u, job_s.t_min);
                job_state = J_LAMP_RAY;
            }
        }
    }
    if (job_state == J_LAMP_RAY && !ray_on) {
        // Blocked, unless the first thing in the way is the lamp itself.
        let h = ray_hit;
        lamp_share = select(1.0, 0.0, h.hit && h.mat != 21u && h.dist < lamp_dist - 8.0);
        job_state = J_LAMP;
    }
    if (job_state == J_LAMP && !ray_on) {
        let cell = params.rings[job_s.ring].cell;
        if (job_b == 0u) {
            // Like the sun's, the lamp's light on the pixel itself is worked
            // out later at full resolution; here only whether it arrives.
            job_light.lamp = lamp_share;
        } else {
            var from_lamp = vec3<f32>(0.0);
            if (lamp_share > 0.0) {
                from_lamp = lamp_radiance((params.rings[job_s.ring].cam - job_p) * cell + params.lamp.xyz, job_s.ns);
            }
            // (Capped at what the lamp gives from 3 m: a bounce that lands
            // right beside the flame is a hundred times brighter, and the rare
            // ray from a leaf outside that does so left a bright spot on it.)
            job_light.ind += job_thr * job_s.alb * min(from_lamp, LAMP_COLOR * params.lamp.w / 9.0);
        }
        job_state = J_BOUNCE;
        if (job_gndl <= 0.0 && job_b == 0u && job_s.foliage && job_sun_c.x > 0.0) {
            // The shaded side of a tree crown: is the crown itself in the sun?
            // A negative value marks light that will arrive *through* the leaves.
            if (job_s.crown) {
                // Far trees are drawn as the surface of the whole crown, and
                // seen against the sun all of that surface faces away from
                // it. Near ones are drawn leaf by leaf, and the leaves turned
                // to the sun are lit through the foliage (see `sun_begin`). So
                // the crown's surface gets what those leaves get, or the tree
                // would darken as it went from one drawing to the other.
                sun_begin(job_p, job_s.ring, 0.0, true, J_CROWN);
            } else {
                // A single leaf: skip past the crown (2.6 m) and test beyond.
                ray_begin(job_s.pos + job_sd * (260.0 / cell), job_s.ring, job_sd, params.lod_secondary, 96u, 0.0);
                job_state = J_LEAF_BACK;
            }
        }
    }
    if (job_state == J_CROWN && !ray_on) {
        job_light.vis = -CROWN_BACKLIGHT * sun_share;
        job_state = J_BOUNCE;
    }
    if (job_state == J_LEAF_BACK && !ray_on) {
        if (!ray_hit.hit && !ray_hit.spent) {
            job_light.vis = -1.0;
        }
        job_state = J_BOUNCE;
    }
    // Can rain and snow get here? One ray from the surface up toward where
    // they come from: straight up in calm air, leaning a little into the
    // wind when it blows. So floors under a roof,
    // sheds and the lee of a wall stay dry and bare at any distance, and
    // a little less lies in the lee of things. The ray is aimed
    // anywhere within some 20 degrees of that: what falls does not come
    // down in one line, and where a roof ends the snow thins out over a
    // hand's breadth instead of stopping at a ruled line.
    // Leaves let half of it through; a bare bough stops the rays that meet
    // it, so that less lies under a tree, by how much wood is overhead.
    // (Before this the snow went by height alone and lay on the floor of
    // any shed; only floorboards were left out, by name.)
    if (job_state == J_BOUNCE && !ray_on && job_open_ask) {
        job_open_ask = false;
        let alt = job_rel_y - params.sun_dir.w;
        // (Only half as far as the rain leans. Snow that lies came down in
        // all winds: leaning as far as a blizzard's flakes do, the ray left
        // a whole hillside bare the moment the blizzard began.)
        let lean = 0.5;
        var rd = normalize(vec3<f32>(-params.wx5.x * lean, 1.0, -params.wx5.y * lean) + random_unit() * 0.36);
        if (dot(rd, job_s.n) < 0.02) {
            rd = normalize(rd + job_s.n * (0.04 - dot(rd, job_s.n)));
        }
        ray_begin(job_p, job_s.ring, rd, params.lod_secondary * 4.0, 64u, min(job_s.t_min / max(dot(job_s.n, rd), 0.15), 10.0));
        job_state = J_OPEN;
    }
    if (job_state == J_OPEN && !ray_on) {
        // (A ray that ran out of steps was still in the open air after 64 of them: open.)
        job_open = select(1.0, select(0.0, 0.5, is_shade(ray_hit.mat)), ray_hit.hit);
        job_state = J_BOUNCE;
    }
    if (job_state == J_BOUNCE && !ray_on) {
        var go = job_b != params.max_bounces;
        if (go && job_b > 0u) {
            job_thr *= job_s.alb;
            // Later bounces carry little light (most surfaces reflect a
            // third or less). Follow only a share of those paths, the share
            // being how much light is left, and count each followed path for
            // all of them: the same light on average, for far fewer rays.
            let keep = clamp(max(job_thr.x, max(job_thr.y, job_thr.z)), 0.1, 1.0);
            if (rand() >= keep) {
                go = false;
            } else {
                job_thr /= keep;
            }
        }
        if (go) {
            var rd = cosine_dir(job_s.ns);
            if (dot(rd, job_s.n) < 0.02) {
                rd = normalize(rd + job_s.n * (0.04 - dot(rd, job_s.n)));
            }
            job_dir = rd;
            ray_begin(job_p, job_s.ring, rd, params.lod_secondary, 160u, min(job_s.t_min / max(dot(job_s.n, rd), 0.15), 10.0));
            job_state = J_BOUNCE_HIT;
        } else {
            job_state = J_DONE;
        }
    }
}

// ------------------------------------------------------ the pixel passes ---
//
// The lighting of a frame is made in three passes over the lighting pixels:
//   light_find   look up each pixel's surface and what history holds for it;
//                settle the pixels that trace nothing this frame, and put
//                the others in a queue
//   light_rays   trace the queued pixels' rays. A thread does not belong to
//                a pixel: it takes the next pixel off the queue whenever its
//                own is done. (The GPU runs threads in lockstep, 32 at a
//                time. Rays differ wildly in length, so when each thread kept
//                to its own pixel, well over half of all steps were threads
//                waiting for the longest ray among their neighbours.)
//   light_store  blend each traced pixel with its history
// In the pure voxel view a pass comes first, `voxel_rays`, which finds each
// pixel's surface with a camera ray instead of taking it from the mesh.

const RAY_BURST: u32 = 16u;  // steps a thread takes before it may turn to its next ray

// The pixel a thread works on in the per-pixel passes; z = 0 if it has none.
// Threads are not laid out like the picture: the pixels that share a turn
// (see "settled pixels" below) are put side by side, in four vertical bands.
// The GPU runs neighbouring threads in lockstep, so a thread that skips its
// pixel only saves time if its neighbours skip theirs too. With turns
// scattered pixel by pixel, skipping three pixels in four saved almost
// nothing.
fn thread_pixel(gid: vec3<u32>) -> vec3<u32> {
    let ld = light_dims();
    let band_w = (ld.x + 3u) / 4u;
    let turn = gid.x / band_w;
    let lp = vec2<u32>((gid.x % band_w) * 4u + ((turn + 2u * gid.y) & 3u), gid.y);
    return vec3<u32>(lp, u32(turn <= 3u && lp.x < ld.x && lp.y < ld.y));
}

// A pixel between the passes.
var<private> px_s: Surf;            // the visible surface
var<private> px_rel: vec3<f32>;     // its position relative to the camera, cm
var<private> px_dist: f32;          // -1 for the sky
var<private> px_info: u32;
var<private> px_grass: f32;
var<private> px_rd: vec3<f32>;      // the camera ray
var<private> px_tw: f32;            // distance to the water along it, or <= 0
var<private> px_h: Reuse;           // what history holds for the surface point
var<private> px_settled: bool;
var<private> px_open: f32;          // this frame's answer of the ray up into the weather, or -1

// The visible surface at lighting pixel `lp`: from the rasterized mesh, or
// (the pure voxel view) from what the pixel's camera ray found.
fn pixel_surface(lp: vec2<u32>) {
    let fpx = light_sample_px(lp);      // the screen pixel this lighting pixel samples this frame
    var s: Surf;
    s.ok = false;
    var rel = vec3<f32>(0.0);
    var dist = -1.0;
    var info = 0u;
    var grass_w = 0.0;
    var rd = pixel_dir(fpx, vec2<f32>(0.5));
    if (params.mode == 1u) {
        let at = (lp.y * light_dims().x + lp.x) * 3u;
        let a = job_out[at];
        let b = job_out[at + 1u];
        let c = job_out[at + 2u];
        rd = b.xyz;
        if (a.w >= 0.0) {
            var h: Hit;
            h.hit = true;
            h.spent = false;
            h.pos = a.xyz;
            h.dist = a.w;
            // The face that was hit: 1 + its axis, plus 3 if it faces the positive way.
            let code = u32(b.w);
            let face = (code >> 8u) - 1u;
            h.normal = select(vec3<f32>(0.0), vec3<f32>(select(-1.0, 1.0, face >= 3u)), vec3<u32>(face % 3u) == vec3<u32>(0u, 1u, 2u));
            if (code < 256u) {
                h.normal = vec3<f32>(0.0);
            }
            h.mat = code & 0xffu;
            h.ring = u32(c.w);
            h.cell = params.rings[h.ring].origin * 64 + vec3<i32>(c.xyz);
            s = surf_from_hit(h);
            rel = rd * h.dist;
            dist = h.dist;
            info = h.mat | (h.ring << 16u);
            grass_w = select(0.0, 1.0, h.mat == 1u);
        }
    } else {
        let g = textureLoad(gpos, vec2<i32>(fpx), 0);
        if (g.w >= 0.0) {
            info = u32(g.w);
            let hard = ((info >> 8u) & 1u) != 0u;
            let ring = (info >> 16u) & 7u;
            let r = params.rings[ring];
            s.ok = true;
            s.pos = r.cam + g.xyz / r.cell;
            s.ring = ring;
            let gn = textureLoad(gnrm, vec2<i32>(fpx), 0);
            grass_w = gn.w;
            s.n = gn.xyz;
            s.foliage = (info & 0xffu) == 14u || (info & 0xffu) == 15u;
            s.crown = s.foliage && ((info >> 9u) & 1u) == 0u;
            // (A piece of a felled tree has its relief where it grew: see `Body`.)
            let body = body_of(info);
            let rest = rest_of(gn.w);
            if (body == 0u && rest == 0u) {
                s.ns = bumped(info & 0xffu, ring, s.pos, s.n, length(g.xyz));
            } else {
                var b = rests[rest];
                if (body != 0u) {
                    b = params.bodies[body];
                }
                s.ns = body_turn(b, bumped(info & 0xffu, ring, r.cam + body_back(b, g.xyz) / r.cell, body_turn_back(b, s.n), length(g.xyz)));
            }
            // (In cells, as made for 4 cm cells: 3 cm and 6.4 cm. A mesh of
            // finer cells keeps those centimetres, as a coarse pixel does
            // below when it goes to finer voxels. At 1 cm they were 0.75
            // and 1.6 cm, and the leaf cards of a crown, which stand off its
            // voxels, shadowed themselves on them: a shrub dark inside.)
            let fine = max(4.0 / r.cell, 1.0);
            s.lift = select(0.75 * fine, 0.05, hard);
            s.t_min = select(1.6 * fine, 0.0, hard);
            // Lighting rays use the finest voxels loaded at this point, whichever
            // detail level the mesh pixel came from. Otherwise, where two levels
            // cross-fade, neighbouring pixels would be shadowed by different
            // versions of the same tree, and the shadow would shimmer.
            var finer = 1.0;
            for (var k = 0u; k < 4u; k++) {
                if (s.ring == 0u) {
                    break;
                }
                let W = f32(params.rings[s.ring - 1u].chunks) * 64.0;
                let q = (s.pos - params.rings[s.ring - 1u].to_next) * 4.0;
                if (any(q < vec3<f32>(8.0)) || any(q > vec3<f32>(W - 8.0))) {
                    break;
                }
                s.pos = q;
                s.ring -= 1u;
                finer *= 4.0;
            }
            if (finer > 1.0) {
                // The coarse mesh can sit a fraction of its own cell off the fine voxels.
                s.lift = select(0.75, 0.4, hard) * finer;
                s.t_min = select(1.6, 1.0, hard) * finer;
            }
            rel = g.xyz;
            dist = max(length(rel), 0.001);
            rd = rel / dist;
        }
    }
    px_s = s;
    px_rel = rel;
    px_dist = dist;
    px_info = info;
    px_grass = grass_w;
    px_rd = rd;
    px_tw = water_t(vec2<u32>(fpx), rd, dist);
}

// The same for a pixel that `light_find` queued, in `light_rays`: as
// `light_find` found it, read back from where it was left (`hist_cur`, and
// `job_out` until the pixel's rays overwrite it with their findings).
//
// `light_rays` used to work the surface out again with `pixel_surface`. A
// thread of it does that when it takes a pixel off the queue, at a moment of
// its own, and the other threads of its group wait meanwhile: the relief of
// the surface alone (`bumped`) is 64 cell hashes, and it had been worked out
// once already. Now it is worked out in `light_find`, where every thread
// does the same thing at the same time.
// (Not in the pure voxel view: there `job_out` holds what the camera ray found.)
fn pixel_found(lp: vec2<u32>, pixel: u32) {
    let i = pixel * HS;
    let e1 = hist_cur[i + 1u];
    let e2 = hist_cur[i + 2u];
    let ns_tw = job_out[pixel * 3u];
    let pos_ring = job_out[pixel * 3u + 1u];
    let starts = job_out[pixel * 3u + 2u];
    let info = u32(e2.w);
    var s: Surf;
    s.ok = e1.w >= 0.0;
    var rd = pixel_dir(light_sample_px(lp), vec2<f32>(0.5));
    if (s.ok) {
        s.pos = pos_ring.xyz;
        s.ring = u32(pos_ring.w);
        s.n = e2.xyz;
        s.ns = ns_tw.xyz;
        s.foliage = (info & 0xffu) == 14u || (info & 0xffu) == 15u;
        s.crown = s.foliage && ((info >> 9u) & 1u) == 0u;
        s.lift = starts.x;
        s.t_min = starts.y;
        rd = e1.xyz / e1.w;
    }
    px_s = s;
    px_rel = e1.xyz;
    px_dist = e1.w;
    px_info = info;
    px_grass = hist_cur[i + 4u].y;
    px_rd = rd;
    px_tw = ns_tw.w;
}

// Look up what history holds for the pixel's surface point, and decide
// whether the pixel sits this frame out (true: it has been stored already).
fn pixel_history(lp: vec2<u32>) -> bool {
    let ld = light_dims();
    let i = (lp.y * ld.x + lp.x) * HS;
    let s = px_s;
    let rel = px_rel;
    let dist = px_dist;
    let info = px_info;
    let grass_w = px_grass;
    let tw = px_tw;
    // What history holds for this surface point.
    let max_history = params.cam_delta.w;
    let blade_slack = select(0.0, 14.0, (info & 0xffu) == 10u || (info & 0xffu) == 1u);
    var h: Reuse;
    h.ok = false;
    if (s.ok && max_history > 0.0) {
        h = reuse_history(lp, rel, s.n, dist, blade_slack, body_of(info));
    }

    // Settled pixels take turns. Where the light has been steady for a while
    // (enough samples, no recent change here or nearby), only one pixel of
    // every 2x2 block is traced each frame; the others carry their light
    // over. Water and glossy surfaces are left out: their mirror image moves
    // every frame. Right after an edit (short history) nothing is skipped.
    let mirrors = tw > 0.0 || (feat(F_REFLECT) && is_glossy(info, rel.y - params.sun_dir.w));
    // Half-shadowed pixels (soft shadow edges, dappled light) are the grainy
    // ones and keep every sample they can get.
    let clear_cut = abs(abs(h.L.w) - 0.5) > 0.4 && abs(h.lamp - 0.5) > 0.4;
    let settled = feat(F_SKIP) && h.ok && !mirrors && max_history > 8.0 && h.count >= SETTLED && h.busy <= 0.0 && h.near <= 0.0 && clear_cut;
    px_h = h;
    px_settled = settled;
    if (settled && ((lp.x + lp.y * 2u + params.frame) % SKIP_PERIOD) != 0u) {
        hist_cur[i] = h.L;
        hist_cur[i + 1u] = vec4<f32>(rel, dist);
        hist_cur[i + 2u] = vec4<f32>(s.n, f32(info));
        hist_cur[i + 3u] = vec4<f32>(h.count, 0.0, 0.0, 0.0);
        hist_cur[i + 4u] = vec4<f32>(0.0, grass_w, -1.0, h.lamp); // z = -1: skipped this frame
        hist_cur[i + 5u] = vec4<f32>(h.open, h.open_n, 0.0, 0.0);
        return true;
    }
    return false;
}

// Blend what the pixel's rays found with its history, and store it.
fn pixel_store(lp: vec2<u32>, light: Light, refl_in: vec3<f32>) {
    let ld = light_dims();
    let lsf = f32(light_scale());
    let i = (lp.y * ld.x + lp.x) * HS;
    let s = px_s;
    let rel = px_rel;
    let dist = px_dist;
    let info = px_info;
    let grass_w = px_grass;
    let rd = px_rd;
    let tw = px_tw;
    let h = px_h;
    let settled = px_settled;
    let max_history = params.cam_delta.w;
    var refl = refl_in;

    // Mirror images are reused across frames like the rest of the lighting:
    // find where the reflecting point was on screen last frame and blend with
    // what was stored there. Without this, each frame shows a slightly
    // different sample of a rippling mirror and the reflection flickers.
    let res = vec2<f32>(f32(params.width), f32(params.height));
    if (params.cam_delta.w > 0.0 && dot(refl, vec3<f32>(1.0)) > 0.0) {
        // A mirror image does not move across the screen like the mirror's
        // surface does: it moves like something as far *behind* the mirror
        // as the mirrored thing is in front. Looking history up there keeps
        // the image sharp while the camera moves; looking it up at the
        // surface smeared it.
        let q = rd * (select(dist, tw, tw > 0.0) + mirror_depth) + params.cam_delta.xyz;
        let w = dot(params.prev_fwd.xyz, q);
        if (w > 1.0) {
            let t = params.prev_fwd.w;
            let ndc = vec2<f32>(dot(params.prev_right.xyz, q) / (res.x / res.y * t * w), dot(params.prev_up.xyz, q) / (t * w));
            var fp = (vec2<f32>((ndc.x * 0.5 + 0.5) * res.x, (0.5 - ndc.y * 0.5) * res.y) - 0.5 - vec2<f32>(sample_off_prev())) / lsf;
            if (camera_still()) {
                fp = vec2<f32>(lp); // nothing moved: this pixel's own history, untouched
            }
            let base = floor(fp);
            let f = fp - base;
            var sum = vec3<f32>(0.0);
            var wsum = 0.0;
            for (var k = 0u; k < 4u; k++) {
                let o = vec2<u32>(k & 1u, k >> 1u);
                let pc = vec2<i32>(base) + vec2<i32>(o);
                if (pc.x < 0 || pc.y < 0 || pc.x >= i32(ld.x) || pc.y >= i32(ld.y)) {
                    continue;
                }
                let old = hist_prev[(u32(pc.y) * ld.x + u32(pc.x)) * HS + 3u].yzw;
                if (dot(old, vec3<f32>(1.0)) > 0.0) {
                    let bw = select(1.0 - f.x, f.x, o.x == 1u) * select(1.0 - f.y, f.y, o.y == 1u) + 1e-4;
                    sum += old * bw;
                    wsum += bw;
                }
            }
            if (wsum > 0.0) {
                // How much the new sample counts: about a seventh while
                // the camera moves (enough memory to calm the image, short
                // enough not to smear it), less and less while standing
                // still, more right after the scene or the light changed.
                // One rule for both, so stopping and starting do not show.
                refl = mix(sum / wsum, refl, clamp(4.8 / params.cam_delta.w, 0.03, 1.0));
            }
        }
    }

    if (!s.ok) {
        hist_cur[i] = vec4<f32>(0.0);
        hist_cur[i + 1u] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        hist_cur[i + 2u] = vec4<f32>(0.0);
        hist_cur[i + 3u] = vec4<f32>(0.0, refl);
        hist_cur[i + 4u] = vec4<f32>(0.0);
        hist_cur[i + 5u] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        return;
    }
    let n = s.n;

    // Firefly clamp: no single sample may be absurdly bright for the hour
    // (by night the picture is so dark that far less shows as a spot).
    let ceiling = mix(0.6, 20.0, smoothstep(-0.15, 0.35, params.misc.z));
    var L = vec4<f32>(min(light.ind, vec3<f32>(ceiling)), light.vis);
    if (any(L != L)) {
        L = vec4<f32>(0.0);
    }
    var count = 1.0;
    var busy = 0.0;
    var lamp = light.lamp;

    // Blend with what history holds for this surface point. `count` is the
    // number of real samples behind the result. A settled pixel is only
    // traced every fourth frame, so it is allowed a quarter as many: its
    // memory then spans the same stretch of time as everyone else's.
    if (h.ok) {
        let kept = min(h.count, select(max_history, max(max_history / f32(SKIP_PERIOD), SETTLED), settled));
        count = kept + 1.0;
        // Did the sun's visibility here change? One sample that contradicts a
        // confident history may be noise (a grass tuft, a leaf): the pixel is
        // only traced again next frame. Two in a row mean something moved:
        // this pixel and its neighbours are traced every frame for a while.
        let contradicts = abs(L.w - h.L.w) > 0.6 || abs(lamp - h.lamp) > 0.6;
        busy = max(h.busy - 1.0, 0.0);
        if (contradicts) {
            busy = select(1.0, ACTIVE_FRAMES, h.busy >= 1.0);
        }
        // One sample far brighter than what this point has shown so far is
        // a rare lucky ray, not news: it is let in at four times the known
        // level at most (real changes still arrive, over a few frames).
        if (h.count >= 4.0) {
            L = vec4<f32>(min(L.rgb, h.L.rgb * 4.0 + vec3<f32>(0.02)), L.w);
        }
        L = mix(h.L, L, 1.0 / count);
        lamp = mix(h.lamp, lamp, 1.0 / count);
    }
    hist_cur[i] = L;
    hist_cur[i + 1u] = vec4<f32>(rel, dist);
    hist_cur[i + 2u] = vec4<f32>(n, f32(info));
    hist_cur[i + 3u] = vec4<f32>(count, refl);
    // Whether rain and snow reach the point (see J_OPEN). It hardly ever
    // changes, so a quarter of the pixels ask each frame and the answers of
    // the last 64 that did are averaged. Fewer, and the edge of the snow
    // under a bough crept back and forth as single rays came and went:
    // each answer is all or nothing, and the snow's edge is where their
    // average crosses a line. (Measured under bare trees with snow lying,
    // camera still: frame-to-frame change 0.778 of 255 with the ray and
    // without it.)
    var open = 1.0;
    var open_n = 0.0;
    if (h.ok) {
        open = h.open;
        open_n = h.open_n;
    }
    if (px_open >= 0.0) {
        open_n = min(open_n, 63.0) + 1.0;
        open = mix(open, px_open, 1.0 / open_n);
    }
    hist_cur[i + 4u] = vec4<f32>(0.0, grass_w, busy, lamp);
    hist_cur[i + 5u] = vec4<f32>(open, open_n, 0.0, 0.0);
}

// Between `light_find` and `light_store`, a queued pixel's history entry
// holds what `pixel_store` will need: (history's light), (position), (normal,
// material), (history's count, has history, settled, 1 = queued), (history's
// nothing, grass, busy, lamp). Its rays' findings go to `job_out`, three
// entries per pixel: (bounce light, sun), (mirror image, lamp), (mirror depth).

// Queue the pixel for `light_rays`, and keep what `light_store` will need.
fn pixel_enqueue(pixel: u32) {
    let k = atomicAdd(&jobs[0], 1u);
    atomicStore(&jobs[2u + k], pixel);
}

fn pixel_keep(pixel: u32) {
    let i = pixel * HS;
    hist_cur[i] = px_h.L;
    hist_cur[i + 1u] = vec4<f32>(px_rel, px_dist);
    hist_cur[i + 2u] = vec4<f32>(px_s.n, f32(px_info));
    hist_cur[i + 3u] = vec4<f32>(px_h.count, f32(px_h.ok), f32(px_settled), 1.0);
    hist_cur[i + 4u] = vec4<f32>(0.0, px_grass, px_h.busy, px_h.lamp);
    hist_cur[i + 5u] = vec4<f32>(px_h.open, px_h.open_n, 0.0, 0.0);
}

// The pure voxel view: each pixel's camera ray. What it finds is left in
// `job_out` for `pixel_surface`: (position, distance or -1), (direction,
// material and face), (cell, ring). Camera rays are the longest rays there are and
// the most unequal, so here too threads take pixels as they come free.
@compute @workgroup_size(8, 8)
fn voxel_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ld = light_dims();
    let pixels = ld.x * ld.y;
    var pixel = 0u;
    ray_on = false;
    loop {
        let k = atomicAdd(&jobs[2], 1u);
        if (k >= pixels) {
            break;
        }
        pixel = k;
        let lp = vec2<u32>(pixel % ld.x, pixel / ld.x);
        rng = pcg(lp.x + pcg(lp.y + pcg(params.frame)));
        let jitter = select(vec2<f32>(0.5), vec2<f32>(rand(), rand()), params.samples > 0u);
        let rd = pixel_dir(light_sample_px(lp), jitter);
        ray_begin(params.rings[0].cam, 0u, rd, params.lod_primary, 768u, 0.0);
        while (ray_on) {
            ray_step();
        }
        let h = ray_hit;
        let n = h.normal;
        let face = select(0u, 1u + u32(abs(n.y) > 0.5) + 2u * u32(abs(n.z) > 0.5) + 3u * u32(n.x + n.y + n.z > 0.0), dot(n, n) > 0.5);
        job_out[pixel * 3u] = vec4<f32>(h.pos, select(-1.0, h.dist, h.hit));
        job_out[pixel * 3u + 1u] = vec4<f32>(rd, f32(h.mat + face * 256u));
        // (The cell within its ring: world cell numbers are too large to keep as floats.)
        job_out[pixel * 3u + 2u] = vec4<f32>(vec3<f32>(h.cell - params.rings[h.ring].origin * 64), f32(h.ring));
    }
}

@compute @workgroup_size(8, 8)
fn light_find(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = thread_pixel(gid);
    if (at.z == 0u) {
        return;
    }
    let lp = at.xy;
    let pixel = lp.y * light_dims().x + lp.x;
    pixel_surface(lp);
    if (pixel_history(lp)) {
        return;
    }
    if (!px_s.ok && px_tw <= 0.0) {
        // Open sky: no rays.
        var none: Light;
        mirror_depth = 0.0;
        px_open = -1.0;
        pixel_store(lp, none, vec3<f32>(0.0));
        return;
    }
    let i = pixel * HS;
    hist_cur[i] = px_h.L;
    hist_cur[i + 1u] = vec4<f32>(px_rel, px_dist);
    hist_cur[i + 2u] = vec4<f32>(px_s.n, f32(px_info));
    hist_cur[i + 3u] = vec4<f32>(px_h.count, f32(px_h.ok), f32(px_settled), 1.0);
    hist_cur[i + 4u] = vec4<f32>(0.0, px_grass, px_h.busy, px_h.lamp);
    hist_cur[i + 5u] = vec4<f32>(px_h.open, px_h.open_n, 0.0, 0.0);
    if (params.mode != 1u) {
        // The rest of the surface, for `pixel_found`.
        job_out[pixel * 3u] = vec4<f32>(px_s.ns, px_tw);
        job_out[pixel * 3u + 1u] = vec4<f32>(px_s.pos, f32(px_s.ring));
        job_out[pixel * 3u + 2u] = vec4<f32>(px_s.lift, px_s.t_min, 0.0, 0.0);
    }
    let k = atomicAdd(&jobs[0], 1u);
    atomicStore(&jobs[4u + k], pixel);
}

@compute @workgroup_size(8, 8)
fn light_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ld = light_dims();
    let queued = atomicLoad(&jobs[0]);
    var pixel = 0u;
    job_state = J_DONE;
    ray_on = false;
    loop {
        if (job_state == J_DONE) {
            // Take the next pixel off the queue.
            let k = atomicAdd(&jobs[1], 1u);
            if (k >= queued) {
                break;
            }
            pixel = atomicLoad(&jobs[4u + k]);
            let lp = vec2<u32>(pixel % ld.x, pixel / ld.x);
            rng = pcg(lp.x + pcg(lp.y + pcg(params.frame)));
            if (params.mode == 1u) {
                // Not the numbers the camera ray was aimed with.
                rand();
                rand();
                pixel_surface(lp);
            } else {
                pixel_found(lp, pixel);
            }
            job_begin(px_s, px_rd, px_tw, lp, px_info, px_rel.y);
            // Is anything falling, or lying, or wet, that a roof would have
            // kept off? Then ask whether this point is under one: every
            // frame until eight rays have answered, one frame in four after.
            // (No random number is drawn for it in dry weather: the picture
            // is then exactly what it was before there was any weather.)
            job_open_ask = false;
            // (Not for twigs and boughs: a pixel on one seldom finds its
            // history, would ask every frame, and a wood full of them cost
            // 0.8 ms. They count as under the open sky, as crowns do.)
            let pm = px_info & 0xffu;
            let thin = px_s.foliage || pm == 13u || pm == 22u || pm == 24u || pm == 25u || pm == 30u;
            if (px_s.ok && !thin && (params.wx0.y > 0.0 || params.wx1.y > 0.0 || snow_depth(px_rel.y - params.sun_dir.w) > 0.0)) {
                job_open_ask = hist_cur[pixel * HS + 5u].y < 4.0 || rand() < 0.125;
            }
        }
        if (!ray_on) {
            job_advance();
            if (job_state == J_DONE) {
                job_out[pixel * 3u] = vec4<f32>(job_light.ind, job_light.vis);
                job_out[pixel * 3u + 1u] = vec4<f32>(job_refl, job_light.lamp);
                job_out[pixel * 3u + 2u] = vec4<f32>(mirror_depth, job_open, job_mirror_shows, 0.0);
            }
        }
        // Deciding what to trace next costs many times what a step does, and
        // the threads of a group all wait while one of them does it. So the
        // group steps a while between two such stops.
        for (var k = 0u; k < RAY_BURST && ray_on; k++) {
            ray_step();
        }
    }
}

@compute @workgroup_size(8, 8)
fn light_store(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = thread_pixel(gid);
    if (at.z == 0u) {
        return;
    }
    let lp = at.xy;
    let pixel = lp.y * light_dims().x + lp.x;
    let i = pixel * HS;
    let e3 = hist_cur[i + 3u];
    if (e3.w != 1.0) {
        return;   // not queued, or sitting this frame out: it has been stored
    }
    let e1 = hist_cur[i + 1u];
    let e2 = hist_cur[i + 2u];
    let e4 = hist_cur[i + 4u];
    var s: Surf;
    s.ok = e1.w >= 0.0;
    s.n = e2.xyz;
    px_s = s;
    px_rel = e1.xyz;
    px_dist = e1.w;
    px_info = u32(e2.w);
    px_grass = e4.y;
    px_rd = pixel_dir(light_sample_px(lp), vec2<f32>(0.5));
    if (s.ok) {
        px_rd = px_rel / px_dist;
    }
    px_tw = water_t(light_sample_px(lp), px_rd, px_dist);
    var h: Reuse;
    h.ok = e3.y > 0.5;
    h.L = hist_cur[i];
    h.count = e3.x;
    h.busy = e4.z;
    h.lamp = e4.w;
    let e5 = hist_cur[i + 5u];
    h.open = e5.x;
    h.open_n = e5.y;
    px_h = h;
    px_settled = e3.z > 0.5;
    let o0 = job_out[pixel * 3u];
    let o1 = job_out[pixel * 3u + 1u];
    let o2 = job_out[pixel * 3u + 2u];
    mirror_depth = o2.x;
    px_open = o2.y;
    var refl = o1.xyz;
    if (o2.z > 0.5) {
        refl = mirrored_sky(refl, o2.z > 1.5);
    }
    var light: Light;
    light.ind = o0.xyz;
    light.vis = o0.w;
    light.lamp = o1.w;
    pixel_store(lp, light, refl);
}
