// Draws the smooth chunk meshes into the G-buffer: camera-relative position,
// normal, and material. No lighting here; the compute pass does that.

@group(0) @binding(0) var<uniform> params: Params;

const NEAR: f32 = 5.0; // cm

struct VIn {
    @location(0) pm: vec4<u32>,   // xyz: position in 1/128 cells (+160 cells: see `pack_x` in chunk.rs), w: material | hard << 8 | detail << 9
    @location(1) n: vec4<f32>,
    @location(2) inst: vec4<i32>, // chunk coordinate, ring | fade flag << 8 | body << 16 (0: none, the chunk is the world's)
    @builtin(instance_index) slot: u32,   // a chunk's: its slot (see `chunk_rests`)
};

// For each chunk's slot, the pieces of felled trees at rest in it (`felled::rest_number`):
// a tree vertex of one of them has its place in this list, from 1, in `n.w`. See
// `tag_rests` in chunk.rs, and `Body` in common.wgsl.
@group(0) @binding(1) var<storage, read> chunk_rests: array<u32>;
const RESTS_PER_CHUNK: u32 = 8u;
// Where those pieces lie (felled.rs: `rest_poses`).
@group(0) @binding(2) var<storage, read> rests: array<Body>;

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) rel: vec3<f32>,                  // cm, relative to the camera
    @location(1) n: vec3<f32>,
    @location(2) @interpolate(flat) info: u32,    // material | hard << 8 | detail << 9 | fade << 12 | ring << 16
    @location(3) grass: f32,                      // 1 at grass vertices: blends smoothly across triangles
    @location(4) wp: vec3<f32>,                   // world-anchored position (cm, wraps every 20.48 m)
    @location(5) uv: vec2<f32>,                   // across a leaf card: (0.5, 0) is the foot of its twig
    @location(6) tm: f32,                         // broadleaf foliage: the month as its tree lives it (see `tree_month`)
    @location(7) canopy: f32,                     // ground: how far under a broadleaf crown it lies (0 to 1)
};

const RIVER_NEARER: f32 = 1.0;

@vertex
fn vs(v: VIn) -> VOut {
    let ring = u32(v.inst.w) & 255u;
    let fade_in = (u32(v.inst.w) >> 8u) & 1u;   // 1 = the finer ring covers this chunk near the camera
    let body = u32(v.inst.w) >> 16u;
    let r = params.rings[ring];
    let local = vec3<f32>(v.pm.xyz) / 128.0 - 160.0;
    // Position in the ring's own cell coordinates: small numbers, exact anywhere in the world.
    let p = vec3<f32>(v.inst.xyz - r.origin) * 64.0 + local;
    var rel = (p - r.cam) * r.cell;
    // Wind: near crowns sway a few centimetres. Neighbouring vertices move together.
    let mat = v.pm.w & 0xffu;
    let tip = (v.pm.w >> 9u) & 1u;
    if (mat == 14u || mat == 15u) {
        let t = params.prev_right.w;
        rel += crown_sway(p * r.cell, t) * wind_near(length(rel));
    }
    if (mat == 10u && tip == 1u) {
        // Grass blade tip: bends in the wind, and shrinks back into the ground
        // with distance, before blades get thinner than a pixel.
        let t = params.prev_right.w;
        let w = p * r.cell;
        let height = v.n.w * 32.0 * r.cell;
        // Blades lean with the meadow's wave, a few millimetres.
        rel += vec3<f32>(GRASS_WIND_DIR.x, 0.0, GRASS_WIND_DIR.y) * grass_wave(w.xz, t) * height * 0.06 * wind_near(length(rel));
        // Blades are gone before they are thinner than a pixel (thinner ones would sparkle).
        let px_cm = length(rel) * 2.0 * params.cam_fwd.w / f32(params.height);
        // Taller grass lasts further; all of it is gone by 24 m, where the
        // columns that carry blades end.
        let reach = clamp(height / 10.0, 1.0, 3.0);
        // And with the season: in winter the grass has died back to stubble.
        // And snow buries it: a dusting leaves the tips standing out, a
        // hand's depth covers a lawn, and tall grass takes more.
        let buried = clamp((snow_depth(rel.y - params.sun_dir.w) - 1.5) / (height * 0.9 + 1.0), 0.0, 1.0);
        rel -= v.n.xyz * height * max(max(max(smoothstep(1.6 * reach, 4.0 * reach, px_cm), smoothstep(1700.0, 2400.0, length(rel))), 1.0 - grass_len(params.season.x)), buried);
    }
    // Snow has depth: ground that faces up rises by what lies on it, six
    // tenths of the fallen depth (it packs down), so boulders, trunks and
    // the foot of a wall sink into it. Not what is built, nor trees, nor
    // the lake's bed. By the height band alone, so every ring agrees.
    if ((mat <= 6u || mat == 12u || mat == 18u || mat == 19u || mat == 20u) && mat != 0u) {
        let alt = rel.y - params.sun_dir.w;
        let lying = max(snow_depth(alt) - 4.0, 0.0) * 0.6;
        rel.y += lying * smoothstep(0.45, 0.9, v.n.y) * smoothstep(0.0, 40.0, alt);
    }

    if (mat == 31u && v.n.z > -0.5) {
        // A river's surface (chunk.rs: `water_mesh`) is brought RIVER_NEARER of its ring's
        // cells nearer the camera, along the line of sight. It is the generated surface, and
        // the ground it lies on is this ring's, evened out over cells of 16 cm, 64 cm or more:
        // in a thin stream or down a fall the two are within centimetres of each other, and
        // which was in front changed from one frame to the next with the camera's shift
        // inside the pixel. A far fall was there in one frame and gone in the next.
        rel -= normalize(rel) * min(RIVER_NEARER * r.cell, 0.5 * length(rel));
    }
    var nrm = v.n.xyz;
    if (body != 0u) {
        // A piece of a tree on its way down: made where it grew, drawn where it has got to.
        let b = params.bodies[body];
        rel = body_at(b, rel);
        nrm = body_turn(b, nrm);
    }
    let w = dot(params.cam_fwd.xyz, rel);
    let t = params.cam_fwd.w;
    let aspect = f32(params.width) / f32(params.height);
    var o: VOut;
    // Reversed, infinite-far depth: depth = NEAR / distance.
    o.clip = vec4<f32>(
        dot(params.cam_right.xyz, rel) / (aspect * t) + params.cam_right.w * w,
        dot(params.cam_up.xyz, rel) / t + params.cam_up.w * w,
        NEAR,
        w);
    if (mat == 14u && leaf_cover(params.season.x - TREE_SPREAD) <= 0.0 && leaf_cover(params.season.x + TREE_SPREAD) <= 0.0) {
        // Deep winter: no broadleaf tree has a leaf left. Their foliage is
        // not drawn at all (rather than drawn and thrown away pixel by pixel).
        o.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    }
    o.rel = rel;
    o.n = nrm;
    // The piece of a felled tree at rest it is part of (0: none).
    var rest = 0u;
    let woody = mat == 13u || mat == 22u || mat == 24u || mat == 25u || mat == 30u;
    if (body == 0u && (woody || mat == 14u || mat == 15u) && v.n.w > 0.0) {
        rest = chunk_rests[v.slot * RESTS_PER_CHUNK + u32(round(v.n.w * 127.0)) - 1u];
    }
    // A piece at rest has its foliage's patterns (which bits of a crown are cut
    // away, which leaves have fallen, its season) where it grew, as while it fell:
    // how far that is from where it lies.
    var grew = vec3<f32>(0.0);
    if (rest != 0u) {
        grew = body_back(rests[rest], rel) - rel;
    }
    // (Bits 19 and up: the body, 1 to 15, or 15 + the piece at rest. A vertex is
    // never both, and `fs` moves the second out of the info. With one more value
    // passed to the pixel for the piece at rest, the mesh pass measured 4.39 ms
    // against 4.22 on main, in runs that were disturbed; this way, 4.30 against
    // 4.22, A B B A, four runs each, at the start view.)
    o.info = v.pm.w | (fade_in << 12u) | (ring << 16u) | (select(body, rest + 15u, rest != 0u) << 19u);
    o.uv = vec2<f32>(f32((v.pm.w >> 10u) & 1u), f32((v.pm.w >> 11u) & 1u));
    // Grass weight for soft borders; for blades, 2 + how far up the blade (0 root, 1 tip).
    // (Ground under grass carries how well it grows there, 0 at the edge of
    // bare soil: see `mark_cover` in chunk.rs. Even at 0 it is still grass,
    // thin, hence the 0.25.)
    // Bare soil carries a little too (0.12): on a rock triangle that is what
    // tells soil from rock, and composite.wgsl counts grass from there up.
    o.grass = select(select(select(0.0, 0.12, mat == 2u), select(1.0, 0.25 + 0.75 * v.n.w, mat == 1u), mat == 1u || mat == 19u), 2.0 + f32(tip), mat == 10u);
    let cell_cm = i32(r.cell);
    o.tm = 0.0;
    // (On ground vertices bits 14 and 15 are not the kind of leaf: see `mark_canopy` in chunk.rs.)
    o.canopy = select(f32((v.pm.w >> 14u) & 3u) / 3.0, 0.0, mat == 14u || mat == 15u);
    if (mat == 31u) {
        // (Water: how far across a stream, 0.5 at its edge. See `fs_water`.)
        o.tm = v.n.w;
    }
    if (mat == 14u) {
        o.tm = tree_month(v.inst.xz * (64 * cell_cm), local.xz * r.cell + grew.xz);
    }
    o.wp = vec3<f32>((v.inst.xyz * (64 * cell_cm)) & vec3<i32>(2047)) + local * r.cell + grew;
    return o;
}

// Smooth 3D noise whose lattice wraps at `mask` + 1, matching the wrap of `wp`.
fn wnoise(p: vec3<f32>, mask: i32) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec3<i32>(fl);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let d = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
        let q = (c + d) & vec3<i32>(mask);
        let w = mix(vec3<f32>(1.0) - u, u, vec3<f32>(d));
        acc += w.x * w.y * w.z * f32(pcg(bitcast<u32>(q.x) ^ pcg(bitcast<u32>(q.y) ^ pcg(bitcast<u32>(q.z)))) & 1023u) / 1023.0;
    }
    return acc;
}

// Is this point of a leaf card part of the sprig drawn on it? Broadleaves:
// a short twig ending in a rosette of lobed leaves, as on an oak. Conifers:
// a twig with a spray of needles.
fn sprig(uv: vec2<f32>, needles: bool) -> bool {
    let p = vec2<f32>(uv.x - 0.5, uv.y);
    if (needles) {
        if (abs(p.x) < 0.012 && p.y < 0.80) {
            return true;
        }
        for (var k = 0; k < 13; k++) {
            let t = (f32(k) + 0.5) / 13.0;
            var dir = normalize(vec2<f32>(select(-0.85, 0.85, (k & 1) == 1), 0.55));
            var foot = vec2<f32>(0.0, 0.05 + t * 0.72);
            if (k == 12) {
                dir = vec2<f32>(0.0, 1.0);
                foot = vec2<f32>(0.0, 0.60);
            }
            let d = p - (foot + dir * 0.20);
            let along = dot(d, dir) / 0.20;
            let side = abs(d.x * dir.y - d.y * dir.x);
            if (abs(along) < 1.0 && side < 0.013 * (1.0 - along * along)) {
                return true;
            }
        }
        return false;
    }
    if (abs(p.x) < 0.012 && p.y < 0.42) {
        return true;
    }
    // Six leaves fanning out from the twig's end.
    let hub = vec2<f32>(0.0, 0.40);
    for (var k = 0; k < 6; k++) {
        let a = (f32(k) - 2.5) * 0.82 + 1.5708;
        let len = select(0.46, 0.38, k == 0 || k == 5);   // the two that hang back are shorter
        if (leaf(p - hub, vec2<f32>(cos(a), sin(a)), len)) {
            return true;
        }
    }
    return false;
}

// Is `d` (measured from a leaf's stalk) on a lobed leaf `len` long that
// points along `dir`? Narrow at the stalk, widest past the middle.
// The leaf a card's pixel is on, once one of the functions below has found
// it: where in it (as `leaf_relief` in common.wgsl wants it; x below -1:
// on no leaf, but a twig or a stalk), and which way it points on the card.
var<private> hit_q: vec2<f32>;
var<private> hit_dir: vec2<f32>;

// Is `d` on a leaf of kind `kind` (`leaf_half` in common.wgsl: the outline
// is shared with the fallen leaves) `len` long, pointing along `dir`? If so,
// where on it (`hit_q`).
fn on_leaf(kind: u32, d: vec2<f32>, dir: vec2<f32>, len: f32) -> bool {
    let along = dot(d, dir) / len;                    // 0 at the stalk, 1 at the tip
    let side = d.x * dir.y - d.y * dir.x;
    if (abs(side) < len * leaf_half(kind, along)) {
        hit_q = vec2<f32>(along * 2.0 - 1.0, side / (len * 0.5));
        hit_dir = dir;
        return true;
    }
    return false;
}

fn leaf(d: vec2<f32>, dir: vec2<f32>, len: f32) -> bool {
    return on_leaf(0u, d, dir, len);
}

// A card that lies along a real twig (the twig runs up its middle): leaves
// leave the twig alternately left and right, angled toward its tip, and one
// grows from the end. A thin line stands for the twig itself where the real
// one is too fine to show.
fn shoot(uv: vec2<f32>) -> bool {
    let p = vec2<f32>(uv.x - 0.5, uv.y);
    if (abs(p.x) < 0.010 && p.y < 0.66) {
        return true;
    }
    for (var k = 0; k < 5; k++) {
        let s = select(-1.0, 1.0, (k & 1) == 1);
        let foot = vec2<f32>(0.0, 0.04 + f32(k) * 0.125);
        if (leaf(p - foot, normalize(vec2<f32>(s * 0.80, 0.60)), 0.42)) {
            return true;
        }
    }
    return leaf(p - vec2<f32>(0.0, 0.62), vec2<f32>(0.0, 1.0), 0.38);
}

// A camphor shoot: glossy leaves, smooth-edged, oval with a drawn-out point.
fn camphor_leaf(d: vec2<f32>, dir: vec2<f32>, len: f32) -> bool {
    return on_leaf(2u, d, dir, len);
}

fn camphor_shoot(uv: vec2<f32>) -> bool {
    let p = vec2<f32>(uv.x - 0.5, uv.y);
    if (abs(p.x) < 0.010 && p.y < 0.66) {
        return true;
    }
    for (var k = 0; k < 5; k++) {
        let s = select(-1.0, 1.0, (k & 1) == 1);
        let foot = vec2<f32>(0.0, 0.05 + f32(k) * 0.125);
        if (camphor_leaf(p - foot, normalize(vec2<f32>(s * 0.78, 0.62)), 0.40)) {
            return true;
        }
    }
    return camphor_leaf(p - vec2<f32>(0.0, 0.62), vec2<f32>(0.0, 1.0), 0.36);
}

// A conifer twig `len` long up the middle of `p`, with needles `needle`
// long from `y_from` up, both sides, slanting toward its tip (`slope` =
// rise per unit sideways), one every `gap`.
fn frond(p: vec2<f32>, len: f32, y_from: f32, needle: f32, slope: f32, gap: f32) -> bool {
    if (abs(p.x) < 0.009 && p.y > 0.0 && p.y < len) {
        return true;
    }
    let y0 = p.y - abs(p.x) * slope;   // where on the twig this needle starts
    if (y0 < y_from || y0 > len) {
        return false;
    }
    // No two needles alike: each has its own length, and a few are missing.
    let n = floor(y0 / gap + 0.5 * step(0.0, p.x));
    let own = fract(sin(n * 12.9898 + 4.1 * step(0.0, p.x)) * 43758.5453);
    if (own < 0.12) {
        return false;
    }
    let reach = needle * (0.62 + 0.38 * own) * (1.0 - 0.45 * (y0 - y_from) / (len - y_from)) / sqrt(1.0 + slope * slope);
    return abs(p.x) < reach && fract(y0 / gap + 0.5 * step(0.0, p.x)) < 0.46;
}

// A pine shoot: a bare twig ending in a brush of long needles that fan
// out and forward from its last third.
fn pine_tuft(p: vec2<f32>) -> bool {
    if (abs(p.x) < 0.010 && p.y > 0.0 && p.y < 0.5) {
        return true;
    }
    for (var k = 0; k < 2; k++) {
        let d = p - vec2<f32>(0.0, 0.30 + 0.18 * f32(k));
        let r = length(d);
        let a = atan2(d.x, d.y);   // 0 = along the twig
        let n = floor(a / 0.14 + 0.5 * f32(k));
        let reach = 0.36 + 0.10 * fract(sin(n * 12.9898 + f32(k)) * 43758.5453);
        if (abs(a) < 1.35 && r > 0.02 && r < reach && abs(fract(a / 0.14 + 0.5 * f32(k)) - 0.5) * 0.14 * r < 0.0055) {
            return true;
        }
    }
    return false;
}

// A fir spray: a flat frond of short needles, with a side frond each way.
fn fir_spray(p: vec2<f32>) -> bool {
    // (Close-set needles slanting well forward, and four side fronds of
    // unequal length: with few, evenly spaced, it read as a fern.)
    if (frond(p, 0.92, 0.04, 0.085, 1.1, 0.021)) {
        return true;
    }
    for (var k = 0; k < 4; k++) {
        let s = select(-1.0, 1.0, (k & 1) == 1);
        let q = p - vec2<f32>(0.0, 0.12 + 0.17 * f32(k));
        let dir = normalize(vec2<f32>(s * (0.80 - 0.08 * f32(k)), 0.62));
        let local = vec2<f32>(q.x * dir.y - q.y * dir.x, dot(q, dir));
        if (frond(local, 0.46 - 0.07 * f32(k), 0.03, 0.07, 1.1, 0.021)) {
            return true;
        }
    }
    return false;
}

// A birch twig: a thread with small leaves hanging off it on stalks, left
// and right. The leaf is a rounded triangle with a drawn-out point and a
// toothed edge.
fn birch_leaf(d: vec2<f32>, dir: vec2<f32>, len: f32) -> bool {
    let along = dot(d, dir) / len;
    let side = abs(d.x * dir.y - d.y * dir.x);
    if (along <= 0.0 || along >= 1.0) {
        return side < 0.006 && along > -0.35 && along <= 0.0;   // its stalk
    }
    return on_leaf(1u, d, dir, len);
}

fn birch_shoot(uv: vec2<f32>) -> bool {
    let p = vec2<f32>(uv.x - 0.5, uv.y);
    if (abs(p.x) < 0.007 && p.y < 0.86) {
        return true;
    }
    for (var k = 0; k < 6; k++) {
        let s = select(-1.0, 1.0, (k & 1) == 1);
        let dir = normalize(vec2<f32>(s * 0.90, 0.25 + 0.06 * f32(k % 3)));
        let foot = vec2<f32>(0.0, 0.06 + f32(k) * 0.13) + dir * 0.09;
        if (birch_leaf(p - foot, dir, 0.27)) {
            return true;
        }
    }
    return birch_leaf(p - vec2<f32>(0.0, 0.84), vec2<f32>(0.0, 1.0), 0.15);
}

struct FOut {
    @location(0) pos: vec4<f32>,
    @location(1) nrm: vec4<f32>,
};

@fragment
fn fs(v: VOut) -> FOut {
    // Screen-space derivatives must be taken before any discard.
    let face = cross(dpdx(v.rel), dpdy(v.rel));
    // And for a leaf card, which way across it (u) and along it (v) lie in
    // the world, for the relief of its leaves.
    let duv_x = dpdx(v.uv);
    let duv_y = dpdy(v.uv);
    let dp_x = dpdx(v.rel);
    let dp_y = dpdy(v.rel);
    let det = duv_x.x * duv_y.y - duv_x.y * duv_y.x;
    let card_u = (dp_x * duv_y.y - dp_y * duv_x.y) * sign(det);
    let card_v = (dp_y * duv_x.x - dp_x * duv_y.x) * sign(det);
    // Hand-over between detail levels. Around the hand-over distance both the
    // finer and the coarser mesh are drawn, and each pixel picks one of them
    // by a fixed fine-grained pattern whose mix shifts with distance. The eye
    // reads that as one level dissolving into the next, instead of a pop.
    let ring = (v.info >> 16u) & 7u;
    let far = max(abs(v.rel.x), max(abs(v.rel.y), abs(v.rel.z)));
    var pattern = fract(52.9829189 * fract(dot(v.clip.xy, vec2<f32>(0.06711056, 0.00583715))));
    if ((u32(params.misc.x) & F_TAA) != 0u) {
        // With temporal anti-aliasing the pattern changes every frame, and
        // the blend of frames turns the speckle into a true cross-fade.
        pattern = fract(pattern + f32(params.frame & 63u) * 0.61803399);
    }
    let out_at = params.rings[ring].fade;
    if (out_at > 0.0 && pattern < smoothstep(out_at * 0.8, out_at, far)) {
        discard;   // this far out, the coarser ring takes over
    }
    if (((v.info >> 12u) & 1u) == 1u) {
        let in_at = params.rings[ring - 1u].fade;
        // The two levels' surfaces are not at exactly the same distance, so
        // their two tests can disagree by a hair. The small margin makes both
        // draw such a pixel (the nearer wins) rather than neither, which
        // would leave a pinhole. (No margin nearer than the hand-over zone:
        // there the finer level is on its own.)
        let coarse_share = smoothstep(in_at * 0.8, in_at, far);
        if (pattern >= coarse_share + select(0.0, 0.04, coarse_share > 0.0)) {
            discard;   // this close in, the finer ring is drawn instead
        }
    }
    var n = normalize(v.n);
    let mat = v.info & 0xffu;
    let card = ((v.info >> 9u) & 1u) != 0u;
    let px_cm = max(far, 1.0) * 2.0 * params.cam_fwd.w / f32(params.height);   // size of a pixel here, roughly
    if ((mat == 14u || mat == 15u) && card) {
        if (mat == 14u) {
            // Autumn: the leaves fall a spray at a time, here and there on
            // the tree, until the twigs are bare; in spring they come back
            // the same way. (Sprays of 32 cm, not single leaves: a thin
            // scatter of leaves one pixel wide against the sky is the worst
            // case for the anti-aliasing, and flickers. And this test comes first:
            // most of a half-bare tree's cards are thrown away here, cheaply.)
            // (In full leaf nothing falls: the noise is not even worked out.
            // In summer that is every pixel of every card.)
            let cover = leaf_cover(v.tm);
            if (cover <= 0.0) {
                discard;
            }
            if (cover < 1.0 && clamp((wnoise(v.wp / 32.0, 63) - 0.5) * 2.4 + 0.5, 0.0, 0.999) >= cover) {
                discard;
            }
        }
        // Sprigs dissolve before their leaves are pixel-sized (they would
        // sparkle). Tested before the leaves are drawn, which costs far more.
        if (pattern < smoothstep(3.0, 7.0, px_cm)) {
            discard;
        }
        let on_twig = ((v.info >> 13u) & 1u) != 0u;
        // Which tree's leaves: bits 14 and 15 (see `chunk::shade_kind`).
        let kind = (v.info >> 14u) & 3u;
        var drawn = false;
        hit_q = vec2<f32>(-2.0, 0.0);
        if (!on_twig) {
            drawn = sprig(v.uv, mat == 15u);
        } else if (mat == 15u) {
            let p = vec2<f32>(v.uv.x - 0.5, v.uv.y);
            if (kind == 1u) {
                drawn = fir_spray(p);
            } else {
                drawn = pine_tuft(p);
            }
        } else if (kind == 1u) {
            drawn = birch_shoot(v.uv);
        } else if (kind == 2u) {
            drawn = camphor_shoot(v.uv);
        } else {
            drawn = shoot(v.uv);
        }
        if (!drawn) {
            discard;
        }
        // Its relief, as the fallen leaves have it (`leaf_relief` in
        // common.wgsl): the midrib and veins standing proud, the sides
        // curling up. It fades out before the veins are a pixel wide.
        let fine = 1.0 - smoothstep(0.3, 1.2, px_cm);
        if (mat == 14u && hit_q.x > -1.5 && fine > 0.0) {
            let lr = leaf_relief(select(kind, 0u, !on_twig), hit_q, 0.5);
            let t = hit_dir * lr.tilt.x + vec2<f32>(hit_dir.y, -hit_dir.x) * lr.tilt.y;   // on the card: (u, v)
            let w = normalize(card_u + 1e-6) * t.x + normalize(card_v + 1e-6) * t.y;
            n = normalize(n + w * fine);
        }
        // (The normal is kept as it is, even seen from behind: a leaf is
        // thin, and glows from below with the light that falls on it.)
    }
    if ((mat == 14u || mat == 15u) && !card) {
        // The mass of leaves round a spray of twigs is not drawn up close,
        // where its leaves are drawn instead; it fades in over the distance
        // at which they fade out, and is solid from there on. (The cheapest
        // test, so it comes first: up close it throws every pixel away.)
        // (Not in a coarser chunk that stands in for the finest ring, near the camera, until
        // the fine chunks round it have loaded: its leaves are not there to be drawn. They
        // are made for cells of 4 cm only (`twig_leaves` in chunk.rs). By the size of a pixel
        // alone its crowns were thrown away with nothing to take their place, and running
        // through a wood the trees stood bare to the twigs until their chunks came. Where
        // the finest ring is loaded, and beyond its reach, nothing is changed.)
        let stands_in = ring > 0u && ((v.info >> 12u) & 1u) == 0u && far < params.rings[ring - 1u].fade;
        if (((v.info >> 13u) & 1u) != 0u && !stands_in && pattern >= smoothstep(2.5, 5.5, px_cm)) {
            discard;
        }
        if (mat == 14u && leaf_cover(v.tm) < 1.0) {
            // A crown losing its leaves thins out in patches the size of a
            // spray; from far away in bigger ones, a bough at a time. The
            // patches are fixed to the tree (noise of the world position),
            // so they hold still as you move and from frame to frame.
            // Do not thin it with `pattern` (the screen speckle above, which
            // changes every frame): a crown half gone then shimmered all
            // over, in autumn and spring, moving or not.
            // (In full leaf nothing is thinned, and the noise is skipped.)
            let hold = clamp((mix(wnoise(v.wp / 32.0, 63), wnoise(v.wp / 128.0, 15), smoothstep(6.0, 16.0, px_cm)) - 0.5) * 2.4 + 0.5, 0.0, 0.999);
            if (hold >= leaf_cover(v.tm)) {
                discard;
            }
        }
        // Foliage: cut gaps out of the solid crown so it reads as leaves, not
        // a balloon. More gaps toward the outline, where a real crown thins out.
        // Through a gap you see the inside of the far side of the crown.
        let d = length(v.rel);
        let facing = abs(dot(n, v.rel)) / d;
        // Fine gaps fade out before they are pixel-sized, coarse gaps later:
        // from far away a crown is solid and calm.
        let fine_w = 1.0 - smoothstep(1.0, 2.5, px_cm);
        var k = 0.4 * wnoise(v.wp / 32.0, 63);
        if (mat == 15u) {
            k += 0.6 * mix(0.5, wnoise(v.wp / 4.0, 511), fine_w);
        } else {
            k += 0.6 * mix(0.5, wnoise(v.wp / 8.0, 255), fine_w);
        }
        var thr = mix(0.34, 0.57, (1.0 - facing) * (1.0 - facing)) * mix(0.72, 1.0, fine_w) * (1.0 - smoothstep(4.0, 9.0, px_cm));
        let mass = ((v.info >> 13u) & 1u) != 0u;
        if (mass) {
            // A mass of leaves on twigs keeps a ragged outline from far
            // away too: toward its silhouette most of it is cut away, in
            // pieces the size of a spray of leaves (bigger ones further
            // off, so they never shrink to sparkling pixels), and a few
            // holes are left in its face.
            let edge = (1.0 - facing) * (1.0 - facing);
            let big = wnoise(v.wp / 128.0, 15);
            k = mix(0.55 * wnoise(v.wp / 32.0, 63) + 0.45 * big, big, smoothstep(6.0, 16.0, px_cm));
            thr = (0.27 + 0.55 * edge) * (1.0 - smoothstep(25.0, 50.0, px_cm));
            if (mat == 14u && ((v.info >> 14u) & 3u) == 1u) {
                // Birch: light, open foliage you see through, even from far away.
                thr = (0.46 + 0.42 * edge) * (1.0 - 0.45 * smoothstep(25.0, 60.0, px_cm));
            }
        }
        if (k < thr) {
            discard;
        }
        if (dot(n, v.rel) > 0.0) {
            n = -n; // the inside surface, seen through a gap
        }
        if (mass) {
            // Lit like its leaves, which mostly face the sky: a softer
            // falling-off of the light round the shape than a solid has.
            n = normalize(n + vec3<f32>(0.0, 0.55, 0.0));
        }
    }
    if (((v.info >> 8u) & 1u) != 0u) {
        // Built blocks: flat face normal, snapped to the nearest axis, for crisp edges.
        var f = face;
        if (dot(f, v.rel) > 0.0) {
            f = -f;
        }
        let a = abs(f);
        if (a.x >= a.y && a.x >= a.z) {
            n = vec3<f32>(sign(f.x), 0.0, 0.0);
        } else if (a.y >= a.z) {
            n = vec3<f32>(0.0, sign(f.y), 0.0);
        } else {
            n = vec3<f32>(0.0, 0.0, sign(f.z));
        }
    }
    var o: FOut;
    let rest = select(0u, (v.info >> 19u) - 15u, (v.info >> 19u) > 15u);
    var info = select(v.info, v.info & 0x7ffffu, rest != 0u);
    if (mat != 14u && mat != 15u) {
        // How far under a crown this bit of ground is, in four steps, their
        // borders broken up so that the triangles do not show.
        let step = u32(clamp(v.canopy * 3.0 + wnoise(v.wp / 16.0, 127) * 1.4 - 0.2, 0.0, 3.0));
        info = (info & 0xffff3fffu) | (step << 14u);
    }
    o.pos = vec4<f32>(v.rel, f32(info));
    o.nrm = vec4<f32>(n, v.grass);
    if (rest != 0u) {
        // (A tree has no grass weight: there, the number of the piece at rest.)
        o.nrm.w = rest_to_grass(rest);
    }
    return o;
}

// The water's surface (chunk.rs: `water_mesh`), drawn after the ground and
// hidden by it: how far off it is, its velocity (x, z; cm/s) and what it is
// like: -1 for still water (a lake); for a river 0, or from 0.5 to 1 as it
// is a fall. A water vertex carries those where another has its normal.
// A river ends at its own edge (`v.tm`), not where the ground hides it: its squares reach a
// cell beyond the stream and it is drawn a cell nearer than it is (see `vs`), so that at
// each coarser level it was wider, by a metre and more from one ring to the next, and
// changed width all at once as the camera came a step nearer.
// A river is not drawn where the running water's volume has it (water_vol.wgsl):
// there the water is the simulated one, and this is the generated river. Where the
// one gives way to the other, see `water_far`.
@fragment
fn fs_water(v: VOut) -> @location(0) vec4<f32> {
    if (v.n.z > -0.5 && (water_mix(v.clip.xy) >= water_far(v.rel) || v.tm > 0.5)) {
        discard;
    }
    return vec4<f32>(length(v.rel), v.n.xy * 508.0, v.n.z);
}
