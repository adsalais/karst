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
    s.emis = emission(h.mat);
    s.foliage = h.mat == 14u || h.mat == 15u || is_shade(h.mat);
    s.crown = s.foliage;
    s.lift = 0.02;
    s.t_min = 0.0;
    return s;
}

// Direct light from the lamp at a surface point: one shadow ray toward a
// random point on the lamp. Falls off with the square of the distance.
fn lamp_light(p: vec3<f32>, ring: u32, n: vec3<f32>, t_min: f32) -> vec3<f32> {
    let v = lamp_vis(p, ring, n, t_min);
    if (v <= 0.0) {
        return vec3<f32>(0.0);
    }
    let cell = params.rings[ring].cell;
    return lamp_radiance((params.rings[ring].cam - p) * cell + params.lamp.xyz, n);
}

// What the lamp sends to a surface facing `n`, if nothing is in the way.
// `to_lamp`: from the surface point to the lamp, cm.
fn lamp_radiance(to_lamp: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let dist = length(to_lamp);
    let ndl = max(dot(n, to_lamp / max(dist, 1e-3)), 0.0);
    return LAMP_COLOR * params.lamp.w * ndl / (dist * dist / 10000.0 + 0.06) * (1.0 - smoothstep(1200.0, 1800.0, dist));
}

// Does the lamp reach this point? One shadow ray toward a random point of
// the flame (so the shadow edge is soft). 1 or 0.
fn lamp_vis(p: vec3<f32>, ring: u32, n: vec3<f32>, t_min: f32) -> f32 {
    if (params.lamp.w <= 0.0) {
        return 0.0;
    }
    let cell = params.rings[ring].cell;
    let d = params.rings[ring].cam + (params.lamp.xyz + random_unit() * 5.0) / cell - p;
    let dist = length(d) * cell;
    if (dist > 1800.0 || dot(n, d) <= 0.0) {
        return 0.0;
    }
    let h = trace(p, ring, normalize(d), 0.0, 128u, t_min);
    // Blocked, unless the first thing in the way is the lamp itself.
    if (h.hit && h.mat != 21u && h.dist < dist - 8.0) {
        return 0.0;
    }
    return 1.0;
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

struct Light {
    ind: vec3<f32>,
    vis: f32,
    lamp: f32,
};

fn light_at(first: Surf) -> Light {
    var s = first;
    var rd = vec3<f32>(0.0, 1.0, 0.0);
    var thr = vec3<f32>(1.0);
    var out: Light;
    out.ind = vec3<f32>(0.0);
    out.vis = 0.0;
    out.lamp = 0.0;
    let sun = params.sun_dir.xyz;
    let sun_c = sun_color();

    for (var b = 0u; b <= params.max_bounces; b++) {
        if (!s.ok) {
            out.ind += thr * sky(rd, false);
            break;
        }
        // (Not the lamp's own glow: `lamp_light` below already brings the
        // lamp's light to every bounce point. Counted here as well, the one
        // ray in thousands that happens to hit the small flame left a bright
        // spot that came and went: very visible at night.)
        if (b > 0u && s.emis.r <= s.emis.b) {
            out.ind += thr * s.emis;
        }
        // Secondary rays start in the ring the surface was found in.
        let p = s.pos + s.n * s.lift;
        let sd = normalize(sun + random_unit() * 0.009);
        let gndl = dot(s.n, sd);
        if (gndl > 0.0 && sun_c.x > 0.0) {
            // Ignore voxels until the ray is `t_min` cells above the surface plane,
            // so the voxel staircase under a smooth slope doesn't shadow it.
            // A ray that runs out of steps counts as blocked. Such rays are
            // the long ones skimming the ground toward a low sun, and most of
            // them are on their way into a hillside: counting them as clear
            // let dawn light through the mountain the sun was still behind.
            var sh = trace(p, s.ring, sd, params.lod_secondary, SHADOW_STEPS, min(s.t_min / max(gndl, 0.15), 10.0));
            // A mass of leaves round a spray of twigs (material 23) is not a
            // wall: the sun gets through, losing part of its light for
            // every 70 cm of foliage. So the leaves drawn inside such a
            // mass are lit, less and less with depth, and the shade under
            // the tree is soft.
            var through = 1.0;
            // (A birch's foliage, material 26, is thinner: more gets through.)
            for (var k = 0u; k < 2u && b == 0u && sh.hit && is_shade(sh.mat); k++) {
                through *= select(0.62, 0.80, sh.mat == 26u);
                sh = trace(sh.pos + sd * (70.0 / params.rings[sh.ring].cell), sh.ring, sd, params.lod_secondary, SHADOW_STEPS, 0.0);
            }
            if (b == 0u && sh.hit && is_shade(sh.mat)) {
                out.vis = through * 0.5;   // deep inside: a little still filters down
            }
            if (!sh.hit && !sh.spent) {
                if (b == 0u) {
                    out.vis = through;
                } else {
                    out.ind += thr * s.alb * sun_c * max(dot(s.ns, sd), 0.0);
                }
            }
        }
        if (b == 0u) {
            out.lamp = lamp_vis(p, s.ring, s.n, s.t_min);
        } else {
            // (Capped at what the lamp gives from 3 m: a bounce that lands
            // right beside the flame is a hundred times brighter, and the rare
            // ray from a leaf outside that does so left a bright spot on it.)
            out.ind += thr * s.alb * min(lamp_light(p, s.ring, s.ns, s.t_min), LAMP_COLOR * params.lamp.w / 9.0);
        }
        if (gndl <= 0.0 && b == 0u && s.foliage && sun_c.x > 0.0) {
            // The shaded side of a tree crown: is the crown itself in the sun?
            // Skip past it (2.6 m) and test beyond. A negative value marks
            // light that will arrive *through* the leaves.
            let cell = params.rings[s.ring].cell;
            if (s.crown) {
                // Far trees are drawn as the surface of the whole crown, and
                // seen against the sun all of that surface faces away from
                // it. Near ones are drawn leaf by leaf, and the leaves turned
                // to the sun are lit through the foliage (see above). So the
                // crown's surface gets what those leaves get, or the tree
                // would darken as it went from one drawing to the other.
                var sh = trace(p, s.ring, sd, params.lod_secondary, SHADOW_STEPS, 0.0);
                var through = 1.0;
                for (var k = 0u; k < 2u && sh.hit && is_shade(sh.mat); k++) {
                    through *= select(0.62, 0.80, sh.mat == 26u);
                    sh = trace(sh.pos + sd * (70.0 / params.rings[sh.ring].cell), sh.ring, sd, params.lod_secondary, SHADOW_STEPS, 0.0);
                }
                if (sh.hit && is_shade(sh.mat)) {
                    out.vis = -through * 0.5 * CROWN_BACKLIGHT;
                } else if (!sh.hit && !sh.spent) {
                    out.vis = -through * CROWN_BACKLIGHT;
                }
            } else {
                let sh = trace(s.pos + sd * (260.0 / cell), s.ring, sd, params.lod_secondary, 96u, 0.0);
                if (!sh.hit && !sh.spent) {
                    out.vis = -1.0;
                }
            }
        }
        if (b == params.max_bounces) {
            break;
        }
        if (b > 0u) {
            thr *= s.alb;
            // Later bounces carry little light (most surfaces reflect a
            // third or less). Follow only a share of those paths, the share
            // being how much light is left, and count each followed path for
            // all of them: the same light on average, for far fewer rays.
            let keep = clamp(max(thr.x, max(thr.y, thr.z)), 0.1, 1.0);
            if (rand() >= keep) {
                break;
            }
            thr /= keep;
        }
        rd = cosine_dir(s.ns);
        if (dot(rd, s.n) < 0.02) {
            rd = normalize(rd + s.n * (0.04 - dot(rd, s.n)));
        }
        let bounce = trace(p, s.ring, rd, params.lod_secondary, 160u, min(s.t_min / max(dot(s.n, rd), 0.15), 10.0));
        if (bounce.spent) {
            break;   // unknown, so no light from there (not the open sky's)
        }
        s = surf_from_hit(bounce);
    }
    return out;
}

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
    return mix(air, L, exp(-depth));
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

// Distance along a camera ray to the water surface, or -1 if the ray reaches
// a solid surface (at `dist`, or none if dist <= 0) first or never gets there.
fn water_t(rd: vec3<f32>, dist: f32) -> f32 {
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

// Ripple normal at a point on the water (position in ring-0 cells).
fn water_normal(p: vec3<f32>, t: f32) -> vec3<f32> {
    let r = params.rings[0];
    let base = r.origin * (64 * i32(r.cell));
    // The third noise axis is time, so ripples shift and change shape.
    let local = vec3<f32>(p.x * r.cell, params.prev_right.w * 22.0, p.z * r.cell);
    var g = vec2<f32>(0.0);
    for (var o = 0; o < 2; o++) {
        let sc = 32 << u32(o * 2);
        let e = f32(sc) * 0.3;
        let v0 = vnoise(base, local, sc);
        g += vec2<f32>(vnoise(base, local + vec3<f32>(e, 0.0, 0.0), sc) - v0, vnoise(base, local + vec3<f32>(0.0, 0.0, e), sc) - v0)
            * select(1.0, 1.6, o == 1);
    }
    // Ripples flatten with distance (they would only flicker there).
    return normalize(vec3<f32>(-g.x, 0.0, -g.y) * 0.22 / (1.0 + t / 2500.0) + vec3<f32>(0.0, 1.0, 0.0));
}

// What a mirror at `p` (cells of `ring`) shows along `rr`: one ray through
// the voxels, lit simply (sun + sky), or the sky itself.
// How far behind the mirror the mirrored thing is, cm (set by `mirror`).
var<private> mirror_depth: f32;

fn mirror(p: vec3<f32>, ring: u32, rr: vec3<f32>, t_min: f32, sky_detail: bool) -> vec3<f32> {
    // Mirror images need much finer geometry than soft bounce light does.
    let h = trace(p, ring, rr, max(params.lod_primary * 3.0, 0.004), 320u, t_min);
    if (!h.hit) {
        mirror_depth = 4.0e6; // the sky: as good as infinitely far
        return sky(rr, sky_detail);
    }
    mirror_depth = h.dist;
    let s = surf_from_hit(h);
    let lit = s.alb * (sun_color() * max(dot(s.n, params.sun_dir.xyz), 0.0) * 0.7 + sky(vec3<f32>(0.0, 1.0, 0.0), false) * 0.45) + s.emis;
    return fogged(lit, rr, h.dist);
}

// How far (in lighting pixels) the water's mirror rays are spread around
// their pixel: a soft-edged spot about three pixels across.
const MIRROR_SPREAD: f32 = 1.5;
const MIRROR_SPREAD_STILL: f32 = 2.5;

// What the water mirrors along camera ray `rd` at distance `t`.
fn water_reflection(rd: vec3<f32>, t: f32) -> vec3<f32> {
    let r = params.rings[0];
    let p = r.cam + rd * (t / r.cell);
    // The image of a *flat* mirror is traced and kept: it is smooth, so it
    // can be reused from frame to frame without blurring. The ripples are
    // put on afterwards, at full resolution, by the shading pass.
    var rr = reflect(rd, vec3<f32>(0.0, 1.0, 0.0));
    rr.y = max(rr.y, 0.02);
    return mirror(p + vec3<f32>(0.0, 0.5 / r.cell, 0.0), 0u, normalize(rr), 0.0, true);
}

// Is this surface glossy enough to mirror its surroundings? Wet ground by the
// water, polished planks, crystal.
fn is_glossy(mat: u32, above_water: f32) -> bool {
    return mat == 17u || mat == 7u || (above_water > -1.0 && above_water < 24.0 && mat != 10u && mat != 14u && mat != 15u);
}

// ------------------------------------------------- pass 1: trace + reuse ---

const SKIP_PERIOD: u32 = 4u;     // a settled pixel is traced once in this many frames
const SETTLED: f32 = 6.0;        // samples a pixel needs before it may take turns
const ACTIVE_FRAMES: f32 = 12.0; // after a change, trace every frame for this long

// Last frame's light for a surface point.
struct Reuse {
    ok: bool,
    L: vec4<f32>,   // bounce light, sun visibility
    count: f32,     // samples behind it
    shaft: f32,
    lamp: f32,      // lamp visibility
    busy: f32,      // this pixel: 1 = a sample disagreed with history, 2+ = the light changed here
    near: f32,      // 2+ = the light changed within two pixels of here
};

// Find where the point was on screen last frame and read what was stored
// there, if it really is the same surface (same plane, same facing).
// `rel`: position relative to the camera (cm), `n`: surface normal.
fn reuse_history(lp: vec2<u32>, rel: vec3<f32>, n: vec3<f32>, dist: f32, blade_slack: f32) -> Reuse {
    var out: Reuse;
    out.ok = false;
    out.count = 0.0;
    out.busy = 0.0;
    out.near = 0.0;
    let ld = light_dims();
    let lsf = f32(light_scale());
    let res = vec2<f32>(f32(params.width), f32(params.height));
    let q = rel + params.cam_delta.xyz; // position relative to last frame's camera
    let w = dot(params.prev_fwd.xyz, q);
    if (w <= 1.0) {
        return out;
    }
    let t = params.prev_fwd.w;
    let ndc = vec2<f32>(dot(params.prev_right.xyz, q) / (res.x / res.y * t * w), dot(params.prev_up.xyz, q) / (t * w));
    var fp = (vec2<f32>((ndc.x * 0.5 + 0.5) * res.x, (0.5 - ndc.y * 0.5) * res.y) - 0.5 - vec2<f32>(sample_off_prev())) / lsf;
    if (camera_still()) {
        fp = vec2<f32>(lp); // nothing moved: this pixel's own history, untouched
    }
    let base = floor(fp);
    let f = fp - base;
    var sum = vec4<f32>(0.0);
    var csum = 0.0;
    var ssum = 0.0;
    var lsum = 0.0;
    var wsum = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let o = vec2<u32>(k & 1u, k >> 1u);
        let pc = vec2<i32>(base) + vec2<i32>(o);
        if (pc.x < 0 || pc.y < 0 || pc.x >= i32(ld.x) || pc.y >= i32(ld.y)) {
            continue;
        }
        let j = (u32(pc.y) * ld.x + u32(pc.x)) * HS;
        let g1 = hist_prev[j + 1u];
        let g2 = hist_prev[j + 2u];
        // Grass blades stand up to 13 cm off the ground they are lit with.
        if (g1.w > 0.0 && dot(g2.xyz, n) > 0.85 && abs(dot(n, g1.xyz - q)) < 0.01 * dist + 1.5 + blade_slack) {
            let bw = select(1.0 - f.x, f.x, o.x == 1u) * select(1.0 - f.y, f.y, o.y == 1u) + 1e-4;
            sum += hist_prev[j] * bw;
            csum += hist_prev[j + 3u].x * bw;
            ssum += hist_prev[j + 4u].x * bw;
            lsum += hist_prev[j + 4u].w * bw;
            wsum += bw;
        }
    }
    if (wsum <= 0.0) {
        return out;
    }
    out.ok = true;
    out.L = sum / wsum;
    out.count = csum / wsum;
    out.shaft = ssum / wsum;
    out.lamp = lsum / wsum;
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

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ld = light_dims();
    // Which lighting pixel this thread works on. Threads are not laid out
    // like the picture: the pixels that share a turn (see "settled pixels"
    // below) are put side by side, in four vertical bands. The GPU runs
    // neighbouring threads in lockstep, so a thread that skips its pixel only
    // saves time if its neighbours skip theirs too. With turns scattered
    // pixel by pixel, skipping three pixels in four saved almost nothing.
    let band_w = (ld.x + 3u) / 4u;
    let turn = gid.x / band_w;
    let lp = vec2<u32>((gid.x % band_w) * 4u + ((turn + 2u * gid.y) & 3u), gid.y);
    if (turn > 3u || lp.x >= ld.x || lp.y >= ld.y) {
        return;
    }
    rng = pcg(lp.x + pcg(lp.y + pcg(params.frame)));
    let i = (lp.y * ld.x + lp.x) * HS;
    let fpx = light_sample_px(lp);      // the screen pixel this lighting pixel samples this frame
    let lsf = f32(light_scale());

    // The visible surface: from the rasterized mesh, or from a voxel camera ray.
    var s: Surf;
    s.ok = false;
    var rel = vec3<f32>(0.0);
    var dist = -1.0;
    var info = 0u;
    var grass_w = 0.0;
    var rd = pixel_dir(fpx, vec2<f32>(0.5));
    if (params.mode == 1u) {
        let jitter = select(vec2<f32>(0.5), vec2<f32>(rand(), rand()), params.samples > 0u);
        rd = pixel_dir(fpx, jitter);
        let h = trace(params.rings[0].cam, 0u, rd, params.lod_primary, 768u, 0.0);
        if (h.hit) {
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
            let ring = info >> 16u;
            let r = params.rings[ring];
            s.ok = true;
            s.pos = r.cam + g.xyz / r.cell;
            s.ring = ring;
            let gn = textureLoad(gnrm, vec2<i32>(fpx), 0);
            grass_w = gn.w;
            s.n = gn.xyz;
            s.foliage = (info & 0xffu) == 14u || (info & 0xffu) == 15u;
            s.crown = s.foliage && ((info >> 9u) & 1u) == 0u;
            s.ns = bumped(info & 0xffu, ring, s.pos, s.n, length(g.xyz));
            s.lift = select(0.75, 0.05, hard);
            s.t_min = select(1.6, 0.0, hard);
            // Lighting rays use the finest voxels loaded at this point, whichever
            // detail level the mesh pixel came from. Otherwise, where two levels
            // cross-fade, neighbouring pixels would be shadowed by different
            // versions of the same tree, and the shadow would shimmer.
            let W = f32(params.ring_chunks) * 64.0;
            var finer = 1.0;
            for (var k = 0u; k < 4u; k++) {
                if (s.ring == 0u) {
                    break;
                }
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

    // What history holds for this surface point.
    let max_history = params.cam_delta.w;
    let blade_slack = select(0.0, 14.0, (info & 0xffu) == 10u || (info & 0xffu) == 1u);
    var h: Reuse;
    h.ok = false;
    if (s.ok && max_history > 0.0) {
        h = reuse_history(lp, rel, s.n, dist, blade_slack);
    }
    let tw = water_t(rd, dist);

    // Settled pixels take turns. Where the light has been steady for a while
    // (enough samples, no recent change here or nearby), only one pixel of
    // every 2x2 block is traced each frame; the others carry their light
    // over. Water and glossy surfaces are left out: their mirror image moves
    // every frame. Right after an edit (short history) nothing is skipped.
    let mirrors = tw > 0.0 || (feat(F_REFLECT) && is_glossy(info & 0xffu, rel.y - params.sun_dir.w));
    // Half-shadowed pixels (soft shadow edges, dappled light) are the grainy
    // ones and keep every sample they can get.
    let clear_cut = abs(abs(h.L.w) - 0.5) > 0.4 && abs(h.lamp - 0.5) > 0.4;
    let settled = feat(F_SKIP) && h.ok && !mirrors && max_history > 8.0 && h.count >= SETTLED && h.busy <= 0.0 && h.near <= 0.0 && clear_cut;
    if (settled && ((lp.x + lp.y * 2u + params.frame) % SKIP_PERIOD) != 0u) {
        hist_cur[i] = h.L;
        hist_cur[i + 1u] = vec4<f32>(rel, dist);
        hist_cur[i + 2u] = vec4<f32>(s.n, f32(info));
        hist_cur[i + 3u] = vec4<f32>(h.count, 0.0, 0.0, 0.0);
        hist_cur[i + 4u] = vec4<f32>(h.shaft, grass_w, -1.0, h.lamp); // z = -1: skipped this frame
        return;
    }

    // Water in front of the surface: trace what it mirrors.
    var refl = vec3<f32>(0.0);
    mirror_depth = 0.0;
    if (tw > 0.0) {
        // The mirror ray goes through a random point of the patch of screen
        // this lighting pixel stands for, a new one every frame, moving or
        // not. The mirrored voxels are full of detail smaller than a pixel;
        // a ray through the same point every frame (as it was while standing
        // still) picks out a speckle of it, which the ripples then make
        // sparkle. Averaged over frames, random points give the smooth image
        // that used to appear only while walking.
        let spread = (vec2<f32>(rand(), rand()) + vec2<f32>(rand(), rand()) - 1.0) * select(MIRROR_SPREAD, MIRROR_SPREAD_STILL, camera_still());
        var rdw = pixel_dir(lp * light_scale(), (vec2<f32>(0.5) + spread) * lsf);
        var twj = water_t(rdw, -1.0);
        if (params.mode == 1u || twj <= 0.0) {
            rdw = rd;
            twj = tw;
        }
        refl = min(water_reflection(rdw, twj), vec3<f32>(60.0));
    }

    else if (s.ok && feat(F_REFLECT) && is_glossy(info & 0xffu, rel.y - params.sun_dir.w)) {
        // Glossy surface: trace what it mirrors.
        let rr = reflect(rd, s.n);
        if (dot(rr, s.n) > 0.03) {
            refl = min(mirror(s.pos + s.n * s.lift, s.ring, rr, s.t_min * 2.0, false), vec3<f32>(60.0));
        }
    }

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

    var shaft = 1.0;   // (the sun-lit mist that used this is gone: it showed as white grain toward the sun)

    if (!s.ok) {
        // Sky: shafts are reused by view direction (the sky has no position).
        let w = dot(params.prev_fwd.xyz, rd);
        if (params.cam_delta.w > 0.0 && w > 0.05) {
            let t = params.prev_fwd.w;
            let ndc = vec2<f32>(dot(params.prev_right.xyz, rd) / (res.x / res.y * t * w), dot(params.prev_up.xyz, rd) / (t * w));
            let pc = vec2<i32>(floor(vec2<f32>((ndc.x * 0.5 + 0.5) * res.x, (0.5 - ndc.y * 0.5) * res.y) / lsf));
            if (pc.x >= 0 && pc.y >= 0 && pc.x < i32(ld.x) && pc.y < i32(ld.y)) {
                let j = (u32(pc.y) * ld.x + u32(pc.x)) * HS;
                if (hist_prev[j + 1u].w < 0.0) {
                    shaft = mix(hist_prev[j + 4u].x, shaft, 0.1);
                }
            }
        }
        hist_cur[i] = vec4<f32>(0.0);
        hist_cur[i + 1u] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        hist_cur[i + 2u] = vec4<f32>(0.0);
        hist_cur[i + 3u] = vec4<f32>(0.0, refl);
        hist_cur[i + 4u] = vec4<f32>(shaft, 0.0, 0.0, 0.0);
        return;
    }
    let n = s.n;

    let light = light_at(s);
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
        shaft = mix(h.shaft, shaft, max(1.0 / count, 0.04));
        lamp = mix(h.lamp, lamp, 1.0 / count);
    }
    hist_cur[i] = L;
    hist_cur[i + 1u] = vec4<f32>(rel, dist);
    hist_cur[i + 2u] = vec4<f32>(n, f32(info));
    hist_cur[i + 3u] = vec4<f32>(count, refl);
    hist_cur[i + 4u] = vec4<f32>(shaft, grass_w, busy, lamp);
}
