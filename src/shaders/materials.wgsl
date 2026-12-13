// -------------------------------------------------------------- shading ---

fn pmod(a: i32, m: i32) -> i32 {
    return ((a % m) + m) % m;
}

fn hash_cell(c: vec3<i32>) -> u32 {
    return pcg(bitcast<u32>(c.x) ^ pcg(bitcast<u32>(c.y) ^ pcg(bitcast<u32>(c.z))));
}

// A broadleaf's leaves through the year. `c`: their summer colour; `kind`:
// 0 oak, 1 birch, 2 camphor; `tm`: the month as the tree lives it; `v`: a
// number (0 to 1) that differs from leaf to leaf, so that a tree turns leaf
// by leaf and not all in one tone.
fn season_leaf(c: vec3<f32>, kind: u32, tm: f32, v: f32) -> vec3<f32> {
    // New leaves are pale and yellow-green.
    let o = c * mix(vec3<f32>(1.0), vec3<f32>(1.32, 1.28, 0.72), leaf_fresh(tm));
    let turn = leaf_turn(tm + (v - 0.5) * 0.9);
    if (turn <= 0.0) {
        return o;
    }
    var a = mix(vec3<f32>(0.50, 0.25, 0.045), vec3<f32>(0.34, 0.15, 0.045), v);       // oak: orange-brown to rust
    if (kind == 1u) {
        a = mix(vec3<f32>(0.66, 0.50, 0.05), vec3<f32>(0.62, 0.36, 0.04), v);         // birch: yellow to gold
    } else if (kind == 2u) {
        a = mix(vec3<f32>(0.58, 0.11, 0.05), vec3<f32>(0.62, 0.27, 0.05), v);         // camphor: red to orange
    }
    // The last leaves to hang on are brown.
    a = mix(a, vec3<f32>(0.27, 0.15, 0.07), smoothstep(10.4, 11.4, tm) * 0.7);
    // The light and dark of the painted crown are kept.
    let lum = dot(c, vec3<f32>(0.3, 0.6, 0.1));
    return mix(o, a * clamp(lum / 0.14, 0.35, 2.2), turn);
}

// Grass through the year: straw-coloured from autumn, fresh green in spring.
fn season_grass(c: vec3<f32>) -> vec3<f32> {
    let m = params.season.x;
    let dry = grass_dry(m);
    let lum = dot(c, vec3<f32>(0.3, 0.6, 0.1));
    let o = mix(c, vec3<f32>(0.37, 0.30, 0.13) * (lum / 0.17), dry * 0.9);
    return o * mix(vec3<f32>(1.0), vec3<f32>(1.10, 1.18, 0.80), leaf_fresh(m) * (1.0 - dry));
}

// This year's fallen leaves, one by one: each an oval lying flat at its own
// angle, with a midrib and a darker rim, over and under its neighbours, and
// a little shadow on the ground beside it. `w` + `fr`: world position on
// the ground plane, cm (whole part and rest); `density`: how thickly they
// lie (0 to 1). Returns the leaf's colour and 1, or (shade for the ground,
// 0) between leaves.
// `old`: how thickly last year's leaves lie as well, brown and half rotted
// (the litter of a wood floor: there all year).
// The tilt of the leaf `leaf_carpet` found, if it found one: how much its
// normal leans toward world x and z. Each leaf leans its own way and its
// sides curl up, so that the sun lights each a little differently.
var<private> leaf_tilt: vec2<f32>;

// One leaf of the carpet: where it lies, how it is turned, which tree's it
// is (and so its shape and size), how high it lies above what is under it
// (1 to 5 cm: some flat, some curled up on others), and which is on top.
struct CarpetLeaf {
    centre: vec2<f32>,
    a: f32,
    len: f32,      // half its length (from the stalk to the tip, halved)
    wid: f32,      // scale across (the outline itself is the tree's)
    lift: f32,
    rank: f32,
    h: u32,
    h2: u32,
    lot: f32,
    kind: u32,     // 0 oak, 1 birch, 2 camphor (as `leaf_half`)
}

// `whose`: the tree whose crown is over this ground most (0 none: see
// `mark_canopy` in chunk.rs). Seven leaves in ten are its; the others are
// of any of the three, blown from the trees round about.
fn carpet_leaf(cell: vec2<i32>, k: i32, whose: u32) -> CarpetLeaf {
    let d = vec2<i32>(k % 3, (k / 3) % 3) - 1;
    let c = cell + d;
    let h = pcg(bitcast<u32>(c.x) ^ pcg(bitcast<u32>(c.y) ^ pcg(u32(k / 9) + 0x1eafu)));
    let h2 = pcg(h);
    let h3 = pcg(h2);
    var l: CarpetLeaf;
    l.h = h;
    l.h2 = h2;
    l.lot = f32(h & 1023u) / 1023.0;
    l.centre = vec2<f32>(d) + vec2<f32>(f32((h >> 10u) & 255u), f32((h >> 18u) & 255u)) / 255.0;
    l.a = f32(h2 & 255u) / 255.0 * 6.2832;
    l.kind = select(((h3 >> 8u) & 255u) % 3u, whose - 1u, whose != 0u && ((h3 >> 16u) & 255u) < 179u);
    // The size the trees draw them (`shoot`, `birch_shoot`, `camphor_shoot`
    // in mesh.wgsl, on cards of 46 cm): oak 15 to 23 cm long, camphor 14
    // to 22, birch 10 to 15. In 16 cm squares, halved.
    let size = 0.8 + 0.4 * f32((h2 >> 8u) & 255u) / 255.0;
    var full = 19.3;
    if (l.kind == 1u) { full = 12.4; } else if (l.kind == 2u) { full = 18.4; }
    l.len = full * size / 32.0;
    l.wid = l.len * (0.85 + 0.30 * f32((h2 >> 16u) & 15u) / 15.0);
    l.rank = f32(h2 >> 20u);
    l.lift = (1.0 + 4.0 * f32(h3 & 255u) / 255.0) / 16.0;         // in 16 cm squares
    return l;
}

fn h3_of(l: CarpetLeaf) -> u32 {
    return pcg(l.h2);
}

// Where `p` lies in the leaf: its own frame, scaled to the leaf's size.
fn in_leaf(l: CarpetLeaf, p: vec2<f32>) -> vec2<f32> {
    let r = p - l.centre;
    return vec2<f32>(r.x * cos(l.a) + r.y * sin(l.a), r.y * cos(l.a) - r.x * sin(l.a)) / vec2<f32>(l.len, l.wid);
}

// Its outline, the trees' own (`leaf_half` in common.wgsl): below 1 inside,
// growing outward. `q.x` from -1 at the stalk to 1 at the tip; `q.y` across,
// in half-lengths.
fn leaf_rim(q: vec2<f32>, kind: u32) -> f32 {
    return max(q.x * q.x, abs(q.y) / max(2.0 * leaf_half(kind, q.x * 0.5 + 0.5), 1e-3));
}

fn leaf_carpet(w: vec2<i32>, fr: vec2<f32>, density_in: f32, old: f32, whose: u32) -> vec4<f32> {
    // (More than the cover says: at that, the ground showed through too much.)
    let density = min(density_in * 1.8, 1.0);
    let m = params.season.x;
    let age_now = select(0.0, smoothstep(0.0, 2.0, m), m < 6.0);
    // 16 cm squares, up to three leaves in each: the largest leaves reach no
    // further than the squares round this one, all of which are looked at.
    // (With 8 cm squares, leaves the size of the trees' were cut off at the
    // edge of the third.)
    let cell = w >> vec2<u32>(4u);
    let p = (vec2<f32>(w & vec2<i32>(15)) + fr) / 16.0;              // place in the square
    leaf_tilt = vec2<f32>(0.0);
    // The leaf on top here, if any.
    var best = -1.0;
    var top: CarpetLeaf;
    var top_q = vec2<f32>(0.0);
    for (var k = 0; k < 27; k++) {
        let l = carpet_leaf(cell, k, whose);
        if (l.lot >= max(density, old)) {
            continue;
        }
        let q = in_leaf(l, p);
        if (leaf_rim(q, l.kind) < 1.0 && l.rank > best) {
            best = l.rank;
            top = l;
            top_q = q;
        }
    }
    // On a leaf, the shadows of the leaves above it: a leaf lying higher
    // casts it further from itself, away from the sun, and further the lower
    // the sun. (Before, one shadow of one size beside each leaf, the same way
    // round whatever the sun: the leaves looked painted on.) None on the
    // ground: grey on the stone round each leaf, it looked like a stain.
    if (best < 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 0.0);
    }
    let sun = params.sun_dir.xyz;
    let toward = sun.xz / max(sun.y, 0.25);                          // shadow offset per unit of height
    let base_lift = top.lift;
    var shade = 1.0;
    for (var k = 0; k < 27; k++) {
        let l = carpet_leaf(cell, k, whose);
        if (l.lot >= max(density, old) || l.rank <= best) {
            continue;
        }
        let q = in_leaf(l, p + toward * (l.lift - base_lift + 0.01));
        shade = min(shade, mix(0.48, 1.0, smoothstep(0.8, 1.15, leaf_rim(q, l.kind))));
    }
    let l = top;
    let q = top_q;
    let h = l.h;
    let h2 = l.h2;
    let age = select(age_now, 1.25, l.lot >= density);
    let h4 = pcg(h2 ^ 0x5eedu);
    var leaf = vec3<f32>(0.72, 0.52, 0.06);
    let pick = (h >> 26u) & 7u;
    if (pick == 1u || pick == 2u) { leaf = vec3<f32>(0.68, 0.33, 0.05); } else if (pick == 3u) { leaf = vec3<f32>(0.55, 0.13, 0.05); } else if (pick >= 4u && pick <= 5u) { leaf = vec3<f32>(0.46, 0.25, 0.07); } else if (pick == 6u) { leaf = vec3<f32>(0.62, 0.44, 0.10); }
    // And some of other colours: deep orange, wine red.
    let more = (h4 >> 24u) & 15u;
    if (more == 1u) { leaf = vec3<f32>(0.75, 0.30, 0.03); } else if (more == 2u) { leaf = vec3<f32>(0.42, 0.08, 0.07); }
    leaf = mix(leaf, vec3<f32>(0.24, 0.135, 0.065), min(age * (0.75 + 0.25 * f32((h2 >> 4u) & 15u) / 15.0), 1.0));
    if (age > 1.0) {
        leaf = mix(leaf, vec3<f32>(dot(leaf, vec3<f32>(0.4))), 0.35) * 0.8;   // last year's: greyer and darker still
    }
    // Its detail (`leaf_relief` in common.wgsl, the trees' leaves' too).
    // (Before, three vein lines to a leaf whatever its size: the leaves
    // looked drawn in less detail once they were the trees' size.)
    let a = q.x * 0.5 + 0.5;
    let cup = 0.30 + 0.70 * f32((h4 >> 16u) & 255u) / 255.0;
    let lr = leaf_relief(l.kind, q, cup);
    let s = lr.s;
    let rib = lr.rib;
    let vein = lr.vein;
    // Darker and browner toward its edge, which dries first; lighter at the
    // stalk; and blotched, each leaf its own way.
    let edge = smoothstep(0.55, 1.0, s) * (0.5 + 0.5 * f32((h4 >> 20u) & 15u) / 15.0);
    let blot = 0.5 + 0.5 * sin(q.x * (5.0 + f32(h & 7u)) + f32((h2 >> 24u) & 255u)) * sin(q.y * (7.0 + f32((h >> 3u) & 7u)) + f32(h4 & 255u));
    var col = leaf * (0.80 + 0.30 * f32((h2 >> 12u) & 15u) / 15.0);
    col *= 1.0 + 0.12 * (1.0 - a) - 0.14 * blot * f32((h4 >> 12u) & 3u) / 3.0;
    col = mix(col, col * vec3<f32>(0.55, 0.42, 0.30), edge * 0.6);
    col *= (1.0 + 0.25 * rib + 0.13 * vein * (1.0 - rib)) * (1.0 - 0.30 * smoothstep(0.85, 1.0, max(s, q.x * q.x)));
    // Its tilt: the relief, and the whole leaf leaning its own way (up to
    // 0.35) and bending along its length, ends up or ends down; in the
    // leaf's frame, turned to the world's.
    let lean = (vec2<f32>(f32(h4 & 255u), f32((h4 >> 8u) & 255u)) / 255.0 - 0.5) * 0.7;
    let bend = (f32((h3_of(l) >> 24u) & 255u) / 255.0 - 0.5) * 0.9;
    let tl = lr.tilt + vec2<f32>(-q.x * bend, 0.0);
    leaf_tilt = lean + vec2<f32>(tl.x * cos(l.a) - tl.y * sin(l.a), tl.x * sin(l.a) + tl.y * cos(l.a));
    return vec4<f32>(col * shade, 1.0);
}

fn leaf_carpet_mean() -> vec3<f32> {
    let m = params.season.x;
    return mix(vec3<f32>(0.60, 0.34, 0.06), vec3<f32>(0.24, 0.135, 0.065), select(0.0, smoothstep(0.0, 2.0, m), m < 6.0) * 0.85);
}

// Limestone lies in beds: layers a hand or two thick, each a little lighter
// or darker than the next, dipping gently (1 in 8 one way, 1 in 16 the
// other). The voxels are coloured by bed (`albedo`); close up the same beds
// are drawn finely (`limestone`), so the two agree.
const BED_CM: i32 = 14;
const LIMESTONE: vec3<f32> = vec3<f32>(0.47, 0.455, 0.42);

// The fine look of a limestone face. `base` + `local`: world position, cm
// (whole part and rest); `n`: the face's normal; `fade`: 1 close up, 0 far.
fn limestone(base: vec3<i32>, local: vec3<f32>, n: vec3<f32>, fade: f32) -> vec3<f32> {
    // Height through the beds, cm: they dip, and they are not quite flat.
    let lf = local.y + local.x / 8.0 + local.z / 16.0 + (vnoise(base, local, 180) - 0.5) * 9.0 + 64.0;
    let ti = base.y + (base.x >> 3u) + (base.z >> 4u) + 1000000 - 64 + i32(floor(lf));
    let bed = ti / BED_CM;
    let h = pcg(bitcast<u32>(bed));
    let up = (f32(ti - bed * BED_CM) + fract(lf)) / f32(BED_CM);         // 0 at the bed's foot, 1 at its top
    var c = LIMESTONE * (0.80 + 0.28 * f32(h & 255u) / 255.0);
    // Some beds are of a warmer, creamier stone, some of a bluer grey.
    c *= mix(vec3<f32>(0.96, 0.98, 1.04), vec3<f32>(1.06, 1.0, 0.90), f32((h >> 8u) & 255u) / 255.0);
    // Within a bed the stone is a touch darker toward its foot.
    c *= 0.93 + 0.10 * up;
    let steep = 1.0 - smoothstep(0.55, 0.9, abs(n.y));
    // The parting between two beds: a thin dark line, stronger between
    // some beds than others, and only where the face cuts across the beds.
    let hn = pcg(bitcast<u32>(bed + 1));
    let part = max((1.0 - smoothstep(0.0, 0.07, up)) * f32((h >> 16u) & 255u), (1.0 - smoothstep(0.0, 0.05, 1.0 - up)) * f32((hn >> 16u) & 255u)) / 255.0;
    c *= 1.0 - 0.55 * part * part * steep * fade;
    // Joints: here and there a bed is split by a crack straight across it
    // (not every bed, and none of them ruler-straight).
    let run = f32(pmod(base.x, 4096)) + local.x + 0.6 * (f32(pmod(base.z, 4096)) + local.z) + (vnoise(base, local, 45) - 0.5) * 22.0;
    let jw = 160.0 + 300.0 * f32((h >> 4u) & 255u) / 255.0;
    let ju = fract(run / jw + f32((h >> 12u) & 255u) / 255.0);
    c *= 1.0 - 0.5 * (1.0 - smoothstep(0.0, 0.9 / jw, min(ju, 1.0 - ju))) * steep * fade * f32(((h >> 20u) & 3u) == 0u);
    // Rain runs down a cliff and leaves grey streaks.
    let streak = vnoise3(base, local, vec3<i32>(22, 320, 22));
    c *= 1.0 - 0.22 * smoothstep(0.5, 0.8, streak) * steep;
    return c;
}

fn albedo(m: u32, cell: vec3<i32>, s: f32) -> vec3<f32> {
    let hc = hash_cell(cell);
    let r1 = f32(hc & 255u) / 255.0;
    let r2 = f32((hc >> 8u) & 255u) / 255.0;
    let w = cell * i32(s);   // world position in cm
    var c = vec3<f32>(1.0, 0.0, 1.0);
    switch m {
        case 1u: { c = vec3<f32>(0.095, 0.235, 0.05); }                                         // grass
        case 2u: { c = vec3<f32>(0.285, 0.205, 0.135); }                                       // dirt: a grey-brown earth (it was a brick orange)
        case 3u: {                                                                            // stone, with strata
            let band = pcg(bitcast<u32>((w.y + (w.x >> 3u) + (w.z >> 4u) + 1000000) / BED_CM));
            c = LIMESTONE * (0.80 + 0.28 * f32(band & 255u) / 255.0);
        }
        case 4u: { c = vec3<f32>(0.19, 0.21, 0.28); }                                         // deepslate
        case 5u: { c = vec3<f32>(0.82, 0.73, 0.52); }                                         // sand
        case 6u: { c = vec3<f32>(0.90, 0.93, 0.98); }                                         // snow
        case 8u: { c = vec3<f32>(0.08, 0.08, 0.08); }                                         // bedrock
        case 9u: {                                                                            // brick + mortar
            c = vec3<f32>(0.58, 0.22, 0.16);
            if (s <= 4.0) {
                let row = (w.y + 1000000) / 8;
                let off = (row & 1) * 11;
                if (pmod(w.y, 8) == 0 || pmod(w.x + off, 22) == 0 || pmod(w.z + off, 22) == 0) {
                    c = vec3<f32>(0.62, 0.60, 0.56);
                } else {
                    c *= 0.85 + 0.3 * f32(pcg(bitcast<u32>(row * 7 + (w.x + off + 1000000) / 22 + (w.z + off + 1000000) / 22 * 13)) & 255u) / 255.0;
                }
            }
        }
        case 10u: { c = mix(vec3<f32>(0.13, 0.32, 0.06), vec3<f32>(0.36, 0.44, 0.09), r2); }  // grass blade
        case 11u: {                                                                           // flower
            let k = hash_cell(vec3<i32>(cell.x, 0, cell.z)) % 3u;
            if (k == 0u) { c = vec3<f32>(0.95, 0.80, 0.15); } else if (k == 1u) { c = vec3<f32>(0.92, 0.92, 0.88); } else { c = vec3<f32>(0.80, 0.30, 0.55); }
        }
        case 12u: { c = vec3<f32>(0.38, 0.36, 0.325); }                                       // pebble
        case 13u, 22u: { c = vec3<f32>(0.285, 0.245, 0.20); }                                        // bark
        case 24u: { c = vec3<f32>(0.80, 0.79, 0.74); }                                        // birch bark
        case 25u: { c = vec3<f32>(0.15, 0.105, 0.085); }                                      // birch twig
        case 26u: { c = mix(vec3<f32>(0.07, 0.21, 0.06), vec3<f32>(0.17, 0.31, 0.06), 0.35 + 0.3 * r2); }  // birch leaves
        case 27u: { c = mix(vec3<f32>(0.05, 0.19, 0.06), vec3<f32>(0.13, 0.28, 0.055), 0.35 + 0.3 * r2); }  // camphor leaves
        case 28u: { c = mix(vec3<f32>(0.045, 0.15, 0.06), vec3<f32>(0.09, 0.20, 0.07), 0.35 + 0.3 * r2); }  // pine needles
        case 29u: { c = mix(vec3<f32>(0.03, 0.12, 0.075), vec3<f32>(0.06, 0.17, 0.09), 0.35 + 0.3 * r2); }  // fir needles
        case 30u: { c = vec3<f32>(0.30, 0.185, 0.125); }                                       // pine bark
        case 14u, 23u: { c = mix(vec3<f32>(0.035, 0.15, 0.065), vec3<f32>(0.10, 0.23, 0.055), 0.35 + 0.3 * r2); }  // leaves
        case 15u: { c = mix(vec3<f32>(0.03, 0.12, 0.075), vec3<f32>(0.06, 0.17, 0.09), 0.35 + 0.3 * r2); }  // needles
        case 16u: { c = vec3<f32>(0.70, 0.65, 0.54); }                                        // stone wall
        case 17u: { c = vec3<f32>(0.40, 0.30, 0.20); }                                        // planks
        case 18u: { c = vec3<f32>(0.56, 0.24, 0.15); }                                        // roof tiles
        case 19u: {                                                                           // distant forest
            // Too far for single trees: the wood's colour as a whole. Part of it is evergreen.
            let mo = params.season.x;
            c = mix(vec3<f32>(0.045, 0.15, 0.075), vec3<f32>(0.27, 0.17, 0.05), leaf_turn(mo) * 0.75);
            c = mix(c, vec3<f32>(0.12, 0.115, 0.095), (1.0 - leaf_cover(mo)) * 0.6);
        }
        case 20u: { c = vec3<f32>(0.215, 0.155, 0.095); }                                     // leaf litter: dark humus and old brown leaves
        case 21u: { c = vec3<f32>(1.00, 0.80, 0.50); }                                        // lamp
        default: {}
    }
    if (m == 23u || m == 26u || m == 27u) {
        c = season_leaf(c, select(select(0u, 1u, m == 26u), 2u, m == 27u), tree_month(w.xz, vec2<f32>(0.0)), r2);
    } else if (m == 1u || m == 10u) {
        c = season_grass(c);
    }
    // Per-cell grain: strong for the voxel look, faint under the smooth mesh.
    return c * select(0.86 + 0.28 * r1, 0.96 + 0.08 * r1, params.mode == 0u);
}

fn emission(m: u32) -> vec3<f32> {
    if (m == 21u) {
        return LAMP_COLOR * params.lamp.w;
    }
    return vec3<f32>(0.0);
}

// Colour and strength of the main light: the sun by day, the moon at night.
fn sun_color() -> vec3<f32> {
    let s = params.sun_dir.y;
    if (params.misc.y > 0.5) {
        // (By how much of its face is lit: a thin crescent gives hardly any light.)
        return vec3<f32>(0.11, 0.15, 0.26) * 0.8 * smoothstep(-0.03, 0.15, s) * (0.04 + 0.96 * pow(params.sky0.w, 1.5));
    }
    // (In the cold half of the year the sun stays low and its light golden
    // for longer, and it is a little weaker.)
    let tint = mix(vec3<f32>(1.0, 0.45, 0.2), vec3<f32>(1.0, 0.91, 0.74), smoothstep(0.0, 0.45 + 0.35 * params.season.z, s));
    return tint * 3.2 * params.season.y * smoothstep(-0.03, 0.08, s);
}

fn hash2(p: vec2<i32>) -> f32 {
    return f32(pcg(bitcast<u32>(p.x) ^ pcg(bitcast<u32>(p.y))) & 1023u) / 1023.0;
}

fn vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec2<i32>(i);
    return mix(mix(hash2(c), hash2(c + vec2<i32>(1, 0)), u.x), mix(hash2(c + vec2<i32>(0, 1)), hash2(c + vec2<i32>(1, 1)), u.x), u.y);
}

// Camera position in world cm (x, z). Fine for cloud-sized features.
fn cam_xz() -> vec2<f32> {
    let r = params.rings[0];
    return vec2<f32>(r.origin.xz * (64 * i32(r.cell))) + r.cam.xz * r.cell;
}

// ----------------------------------------------------------- night sky ---
// Stars, the Milky Way, the moon and shooting stars. Where they are is
// worked out in sky.rs (see there); `params.sky0..2` are the sky's own axes
// as world directions, so `to_sky` turns a view direction into a place
// among the stars, which goes round with the hour and the season.

fn to_sky(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(d, params.sky0.xyz), dot(d, params.sky1.xyz), dot(d, params.sky2.xyz));
}

// The angle one pixel covers.
fn pixel_angle() -> f32 {
    return 2.0 * params.cam_fwd.w / f32(params.height);
}

// How much Milky Way there is toward `c` (a place among the stars): a band
// right round the sky, widest and brightest toward its heart, with dark
// rifts of dust along its middle. x: its light, y: how near its heart (for
// the colour), z: the band without the mottling (for the stars' numbers).
const GALAXY_POLE: vec3<f32> = vec3<f32>(-0.42, 0.52, 0.744);
const GALAXY_HEART: vec3<f32> = vec3<f32>(0.33, -0.676, 0.659);
fn milky_way(c: vec3<f32>) -> vec3<f32> {
    let off = dot(c, GALAXY_POLE);                 // sine of the height above the band
    let heart = dot(c, GALAXY_HEART);
    let near = smoothstep(-0.2, 1.0, heart);
    let wide = 0.10 + 0.10 * near * near;
    let band = exp(-off * off / (wide * wide)) * (0.30 + 0.70 * near) + 0.9 * exp(-(1.0 - heart) * 9.0) * exp(-off * off / 0.06);
    if (band < 0.004) {
        return vec3<f32>(0.0, near, 0.0);
    }
    // Mottled like cloud, in two sizes, and riven by dust near the middle.
    let n1 = textureSampleLevel(cloud_tex, detail_samp, c * 0.9 + vec3<f32>(0.37, 0.11, 0.73), 0.0);
    let n2 = textureSampleLevel(cloud_tex, detail_samp, c.zxy * 2.9 + vec3<f32>(0.5, 0.2, 0.9), 0.0);
    let mottle = 0.35 + 0.95 * n1.a + 0.5 * (n2.a - 0.5);
    let lane = smoothstep(0.45, 0.75, 0.6 * n1.g + 0.4 * n2.g + 0.25 * near) * exp(-off * off / (0.45 * wide * wide));
    return vec3<f32>(band * max(mottle, 0.0) * (1.0 - 0.8 * lane), near, band);
}

// The stars of one layer round `c`: the sky is cut into squares (the six
// faces of a cube, `n` squares along each edge, evened out so that they
// are much of a size), and a square holds one star or none, at a place of
// its own. A star is a round spot with a soft edge, a pixel or two
// across: the brighter, the bigger. `many`: the share of squares with a
// star; `bright`: how bright the layer's brightest are.
// A star is never less than 1.7 pixels across, and soft: a point smaller
// than a pixel would come and go as the anti-aliasing shifts the picture.
// Measured on a moonless night, camera still: the picture changes from
// frame to frame by 2.9 of 255 with the stars and 3.0 without (that much is
// the grain of any dark picture); the largest change is 12.5, where the
// square stars this replaces had 53.
fn star_layer(c: vec3<f32>, n: f32, seed: u32, many: f32, bright: f32, px: f32) -> vec3<f32> {
    let a = abs(c);
    var face = 0u;
    var uv = c.yz / a.x;
    var sgn = sign(c.x);
    if (a.y >= a.x && a.y >= a.z) {
        face = 1u;
        uv = c.zx / a.y;
        sgn = sign(c.y);
    } else if (a.z >= a.x && a.z >= a.y) {
        face = 2u;
        uv = c.xy / a.z;
        sgn = sign(c.z);
    }
    let g = (atan(uv) * (2.0 / PI) + 0.5) * n;
    let cell = floor(g);
    let h = pcg(u32(cell.x) + u32(n) * u32(cell.y) + (face * 2u + u32(sgn > 0.0)) * 65537u + seed * 7919u);
    if (f32(h & 1023u) / 1023.0 >= many) {
        return vec3<f32>(0.0);
    }
    let h2 = pcg(h);
    let at = cell + 0.2 + 0.6 * vec2<f32>(f32(h2 & 1023u), f32((h2 >> 10u) & 1023u)) / 1023.0;
    let st = tan((at / n - 0.5) * (PI / 2.0));
    var dir = vec3<f32>(sgn, st.x * 1.0, st.y);
    if (face == 1u) {
        dir = vec3<f32>(st.y, sgn, st.x);
    } else if (face == 2u) {
        dir = vec3<f32>(st.x, st.y, sgn);
    }
    dir = normalize(dir);
    // Few are bright, most are faint.
    let m = f32((h2 >> 20u) & 1023u) / 1023.0;
    let mag = m * m * m * m * m * m;
    let r = px * (0.85 + 0.9 * mag);
    let off = c - dir;
    let spot = exp(-dot(off, off) / (r * r) * 1.6);
    if (spot < 0.01) {
        return vec3<f32>(0.0);
    }
    // Their colours: most white, the hot ones blue-white, a few yellow, orange or red.
    let t = f32((h >> 12u) & 1023u) / 1023.0;
    var tint = mix(vec3<f32>(0.70, 0.80, 1.0), vec3<f32>(1.0, 0.97, 0.92), smoothstep(0.0, 0.45, t));
    tint = mix(tint, vec3<f32>(1.0, 0.82, 0.55), smoothstep(0.6, 0.85, t));
    tint = mix(tint, vec3<f32>(1.0, 0.55, 0.38), smoothstep(0.9, 1.0, t));
    return tint * spot * bright * (0.10 + 0.90 * mag);
}

// A shooting star, or none: light toward `c` (a place among the stars).
// Time is cut into two-second slots; a slot has a meteor or, nearly
// always, none. One in the open is about one in three minutes over the
// whole sky; on the best night of a shower, one in eight seconds, all
// streaming away from the same point of the sky (the shower's radiant).
// Each has its size: most are faint and short, one in some dozens is
// long, broad and bright, with a flare at its end.
const METEOR_SLOT: f32 = 2.0;
fn meteors(c: vec3<f32>, px: f32) -> vec3<f32> {
    let time = params.prev_right.w;
    let shower = params.sky1.w;
    let chance = METEOR_SLOT / 180.0 + shower * METEOR_SLOT / 8.0;
    var sum = vec3<f32>(0.0);
    for (var k = 0; k < 2; k++) {
        let slot = floor(time / METEOR_SLOT) - f32(k);
        if (slot < 0.0) {
            continue;
        }
        let h = pcg(u32(slot) * 2654435761u + 77u);
        let u = f32(h >> 8u) / 16777216.0;
        if (u >= chance) {
            continue;
        }
        let h2 = pcg(h);
        let h3 = pcg(h2);
        let r = vec3<f32>(f32(h2 & 1023u), f32((h2 >> 10u) & 1023u), f32((h2 >> 20u) & 1023u)) / 1023.0;
        let q = vec3<f32>(f32(h3 & 1023u), f32((h3 >> 10u) & 1023u), f32((h3 >> 20u) & 1023u)) / 1023.0;
        // Where it begins: anywhere.
        let z = r.x * 2.0 - 1.0;
        let s0 = vec3<f32>(sqrt(max(1.0 - z * z, 0.0)) * vec2<f32>(cos(r.y * 2.0 * PI), sin(r.y * 2.0 * PI)), z);
        // Which way it goes: a shower's away from the radiant, the others' any way.
        var axis = normalize(cross(s0, vec3<f32>(q.x - 0.5, q.y - 0.5, q.z - 0.5) + vec3<f32>(0.01)));
        if (u < chance - METEOR_SLOT / 180.0) {
            let radiant = select(vec3<f32>(0.368, 0.381, 0.848), vec3<f32>(-0.314, 0.778, 0.545), params.sky2.w > 0.5);
            let ax = cross(radiant, s0);
            if (dot(ax, ax) > 1e-4) {
                axis = normalize(ax);
            }
        }
        let fwd = cross(axis, s0);
        // Its size: the bigger the rarer.
        let size = pow(r.z, 7.0);
        let length = 0.10 + 0.22 * q.z + 0.35 * size;          // radians of sky crossed
        let lasts = 0.35 + 0.5 * q.z + 0.6 * size;            // seconds
        let begins = slot * METEOR_SLOT + q.x * (METEOR_SLOT - 0.1);
        let prog = (time - begins) / lasts;
        if (prog <= 0.0 || prog >= 1.25) {
            continue;
        }
        let along = atan2(dot(c, fwd), dot(c, s0));
        let off = dot(c, axis);
        let head = length * min(prog, 1.0);
        let tail = (0.035 + 0.12 * size) * (1.0 + prog);
        let behind = head - along;
        if (behind < -3.0 * px || behind > tail || along < 0.0) {
            continue;
        }
        let wide = px * (0.9 + 2.2 * size);
        // Brightens as it comes in, burns out at the end (the big ones with a flare), and the trail fades after it.
        let burn = smoothstep(0.0, 0.25, prog) * (1.0 - smoothstep(0.85, 1.0, prog)) + size * 2.5 * exp(-(prog - 0.9) * (prog - 0.9) * 180.0);
        let trail = (1.0 - behind / tail) * (1.0 - behind / tail) * (1.0 - smoothstep(1.0, 1.25, prog));
        let core = exp(-off * off / (wide * wide)) * select(trail, 1.0, behind < 0.0) * exp(-max(-behind, 0.0) * max(-behind, 0.0) / (wide * wide));
        let headglow = exp(-(off * off + behind * behind) / (wide * wide * 4.0)) * burn;
        // White at the head; the trail greenish or orange, by what the stone is made of.
        let tint = mix(vec3<f32>(0.55, 1.0, 0.75), vec3<f32>(1.0, 0.72, 0.45), step(0.5, q.y));
        sum += (mix(tint, vec3<f32>(1.0), 0.55) * core * (0.25 + 0.5 * burn) + vec3<f32>(1.0, 0.98, 0.95) * headglow) * (0.5 + 5.0 * size);
    }
    return sum;
}

// The moon's face at `q` (a point of its near side: x to the right, y
// toward the sky's pole, z toward us): how light the ground is there.
// Dark seas of old lava on pale highlands, some large craters, and two
// young ones with bright rays thrown out over everything. Like ours in
// kind; the map is its own.
fn moon_face(q: vec3<f32>) -> f32 {
    // (From the clouds' noise, which is smooth at every size: three sizes
    // of it. Noise made here on a grid of points showed the grid, as blocks.)
    let w = textureSampleLevel(cloud_tex, detail_samp, q * 0.21 + vec3<f32>(0.31, 0.77, 0.13), 0.0);
    let m = textureSampleLevel(cloud_tex, detail_samp, q.yzx * 0.47 + vec3<f32>(0.6, 0.1, 0.4), 0.0);
    let f = textureSampleLevel(cloud_tex, detail_samp, q.zxy * 1.6 + vec3<f32>(0.2, 0.5, 0.8), 0.0);
    // The seas: wide, with ragged shores and bays. (More of them to the
    // upper left and across the middle; the lower right is highland.)
    let n = 0.60 * w.a + 0.28 * m.a + 0.12 * f.a;
    let sea = smoothstep(0.56, 0.61, n + 0.10 * q.y - 0.10 * q.x + 0.05 * q.z);
    // Highlands are rough and pale, the seas smooth and dark, with paler streaks and a few wrinkles.
    let rough = 0.74 + 0.22 * (m.g - 0.5) + 0.20 * (f.a - 0.5) + 0.10 * (f.b - 0.5);
    let smooth_dark = 0.27 + 0.10 * (m.a - 0.5) + 0.05 * (f.a - 0.5);
    var a = mix(rough, smooth_dark, sea);
    // Craters of three sizes, one to a cell or none: a pale rim, a darker
    // floor, the small ones many and the large ones few; fewer on the seas,
    // which are younger.
    for (var k = 0; k < 3; k++) {
        let scale = array<f32, 3>(2.3, 4.6, 9.0)[k];
        let g = q * scale + f32(k) * 3.7;
        let cell = vec3<i32>(floor(g));
        let h = hash_cell(cell + vec3<i32>(17 + 31 * k));
        if (f32(h & 255u) / 255.0 < 0.55 - 0.3 * sea) {
            let jit = vec3<f32>(f32((h >> 8u) & 255u), f32((h >> 16u) & 255u), f32((h >> 24u) & 255u)) / 255.0;
            let centre = normalize((vec3<f32>(cell) + 0.3 + 0.4 * jit - f32(k) * 3.7) / scale);
            let t = length(q - centre) * scale / (0.16 + 0.14 * jit.x);
            a += (0.16 * exp(-(t - 1.0) * (t - 1.0) * 10.0) - 0.14 * (1.0 - smoothstep(0.4, 0.95, t))) * (1.0 - 0.4 * sea);
        }
    }
    // The two young craters and their rays.
    for (var k = 0; k < 2; k++) {
        let at = select(normalize(vec3<f32>(0.18, -0.68, 0.71)), normalize(vec3<f32>(-0.52, 0.22, 0.83)), k == 1);
        let v = q - at;
        let dist = length(v);
        let dir = v / max(dist, 1e-4);
        let streak = textureSampleLevel(cloud_tex, detail_samp, dir * select(0.9, 0.7, k == 1) + f32(k) * 0.37, 0.0).g;
        a += select(0.30, 0.18, k == 1) * exp(-dist * select(2.4, 4.5, k == 1)) * smoothstep(0.42, 0.7, streak) + 0.28 * exp(-dist * dist / 0.0012);
    }
    return clamp(a, 0.14, 1.0);
}

// The moon as seen toward `d` (a world direction): its light (rgb) and how
// much of what is behind it it hides (a). Always the same face, lit from
// wherever the sun is: so it waxes and wanes, and the dark part shows
// faintly by the light the earth throws back at it.
fn moon(d: vec3<f32>, day: f32, px: f32) -> vec4<f32> {
    let m = params.sky3.xyz;
    let rho = 0.035 * params.sky3.w;                // its radius: 2 degrees, four times ours, as a painter would have it (and so that its face can be read)
    let cosang = dot(d, m);
    if (cosang < cos(rho * 1.1)) {
        return vec4<f32>(0.0);
    }
    let up0 = params.sky2.xyz - m * dot(params.sky2.xyz, m);
    let up = normalize(up0);
    let right = cross(up, m);
    let xy = vec2<f32>(dot(d, right), dot(d, up)) / sin(rho);
    let r2 = dot(xy, xy);
    let edge = 1.0 - smoothstep(1.0 - 2.0 * px / rho, 1.0, sqrt(r2));
    if (edge <= 0.0) {
        return vec4<f32>(0.0);
    }
    let z = sqrt(max(1.0 - r2, 0.0));
    let q = vec3<f32>(xy, z);
    let n = right * xy.x + up * xy.y - m * z;
    let ndl = dot(n, params.sky4.xyz);
    // (Dust, not chalk: the full moon is nearly as bright at its rim as in the middle.)
    let lit = smoothstep(-0.02, 0.10, ndl) * pow(max(ndl, 0.0), 0.35);
    let face = moon_face(q);
    let earthshine = vec3<f32>(0.010, 0.014, 0.022) * (1.0 - params.sky0.w) * (1.0 - day);
    // By day it is a pale shape in the blue: only its lit part shows, thinly.
    // (No brighter than this: at three times the light the exposure and the
    // glow round bright things left a plain white disc, seas and all.)
    let col = vec3<f32>(0.34, 0.335, 0.315) * face * lit * mix(1.0, 0.6, day) + earthshine * face;
    return vec4<f32>(col * edge, edge * mix(1.0, lit * 0.5, smoothstep(0.0, 0.5, day)));
}

// Everything of the night sky toward `d`, to add to the sky's own colour.
// `clear`: 1 under an open sky, 0 under a closed deck.
fn night_sky(d: vec3<f32>, day: f32, clear: f32) -> vec4<f32> {
    let px = pixel_angle();
    let disc = moon(d, day, px);
    var c = vec3<f32>(0.0);
    let night = (1.0 - smoothstep(0.0, 0.6, day)) * clear;
    if (night > 0.0 && d.y > 0.0 && disc.a < 1.0) {
        let s = to_sky(d);
        // Low down the air is thick: stars thin out toward the horizon. A
        // bright moon in the sky drowns the faint ones and the Milky Way.
        let low = smoothstep(0.0, 0.3, d.y);
        let moonlight = params.sky0.w * smoothstep(-0.05, 0.2, params.sky3.y);
        let mw = milky_way(s);
        let glow = mix(vec3<f32>(0.50, 0.62, 1.0), vec3<f32>(1.0, 0.86, 0.66), mw.y * mw.y) * mw.x * 0.040;
        var stars = star_layer(s, 26.0, 1u, 0.16, 1.5, px);
        stars += star_layer(s, 70.0, 2u, 0.10 + 0.3 * min(mw.z, 1.0), 0.40, px) * (1.0 - 0.6 * moonlight);
        stars += star_layer(s, 150.0, 3u, 0.06 + 0.55 * min(mw.z, 1.0), 0.16, px) * (1.0 - 0.8 * moonlight);
        c = (stars * (0.25 + 0.75 * low) + glow * low * (1.0 - 0.75 * moonlight) + meteors(s, px)) * night * (1.0 - disc.a);
    }
    return vec4<f32>(c + disc.rgb, disc.a);
}

// ------------------------------------------------------------- weather ---
// The sky's weather. weather.rs decides what it is (see there); here it is
// drawn: clouds with depth to them, their shadows, haze, and the plain sky
// behind. Heights are in cm above the lake.

// The camera's height above the lake.
fn cam_alt() -> f32 {
    return -params.sun_dir.w;
}

const CLOUD_TILE: f32 = 320000.0;     // the billows repeat every 3.2 km (never seen: what lies where is set by `cloud_where`)
const CLOUD_FAR: f32 = 4.0e6;         // no cloud is drawn beyond 40 km
const CLOUD_THICK: f32 = 1.0 / 8000.0;   // how fast full cloud dims what is behind it, per cm

// Where the clouds are, seen from above: a number that is high in their
// middles. Smooth and large (shapes of 1 to 12 km), drifting with the wind.
fn cloud_where(xz: vec2<f32>) -> f32 {
    let q = xz + params.wx2.xy;
    // (Heaps are a field of separate clouds: more of the small shapes. A layer is one sheet: more of the large.)
    let small = mix(0.34, 0.56, smoothstep(0.2, 0.5, params.wx3.x));
    return (1.0 - small) * textureSampleLevel(cloud_tex, detail_samp, vec3<f32>(q.x / 2.6e6, 0.37, q.y / 2.6e6), 0.0).a
        + small * textureSampleLevel(cloud_tex, detail_samp, vec3<f32>(q.y / 0.71e6, 0.81, q.x / 0.71e6), 0.0).a;
}

// The level `cloud_where` must pass for there to be cloud: lower the more of the sky is covered.
fn cloud_level() -> f32 {
    return mix(0.74, 0.12, params.wx0.x);   // (0.74, not 0.78: outlines a little wider, to make up for the shreds `cloud_density` leaves out)
}

// How dense the cloud is at a point (world x, height above the lake, world
// z), 0 = clear air. `fine`: with the small wisps at its edges (near
// clouds only: far ones are smaller than a step of the march).
fn cloud_density(p: vec3<f32>, fine: bool) -> f32 {
    let h = (p.y - params.wx2.z) / params.wx2.w;
    if (h <= 0.0 || h >= 1.0) {
        return 0.0;
    }
    let inside = cloud_where(p.xz) - cloud_level();   // how far inside a cloud's outline, seen from above
    if (inside <= 0.0) {
        return 0.0;
    }
    // Each kind of cloud has its shape from bottom to top. A layer is even.
    // Heaps have flat bases and are tall only in their middles. Storm
    // towers likewise, and spread out again at the very top (the anvil).
    let kind = params.wx3.x;
    let heaped = smoothstep(0.2, 0.5, kind);
    let tower = smoothstep(0.7, 1.0, kind);
    var top = mix(0.9, clamp(0.25 + inside * 3.4, 0.25, 1.0), heaped);
    top = mix(top, 1.0, tower * smoothstep(0.80, 0.86, h) * smoothstep(0.08, 0.2, inside));
    let shape = smoothstep(0.0, mix(0.12, 0.05, heaped), h) * (1.0 - smoothstep(top * mix(0.7, 0.25, heaped), top, h));
    // How much cloud there may be here, 0 to 1; the billows decide what is
    // left of it. Where it is 1 all of the noise shows, cloud with thin
    // places; where it is small only the noise's peaks do, as separate
    // puffs: so an outline is made of billows, not of a smooth curve.
    // (No cloud at all where there is room for a shred only: at the rim of
    // an outline, and for outlines too small to hold a billow. Those came
    // out as lone smooth lumps.)
    let room = max(smoothstep(0.0, mix(0.10, 0.26, heaped), inside) * shape * mix(1.0, 0.80, heaped) - 0.14 * heaped, 0.0) / (1.0 - 0.14 * heaped);
    if (room <= 0.0) {
        return 0.0;
    }
    let q = vec3<f32>(p.x + params.wx2.x, p.y, p.z + params.wx2.y) / CLOUD_TILE;
    // (Two sizes of billow. The texture has 64 cells to its 3.2 km, 50 m
    // each: with the large size alone a small fair-weather cloud was four
    // or five cells across and showed them, as a smooth lump with corners.)
    let small = mix(0.55, 0.36, room);   // (a small cloud is made of the small billows more)
    let billow = (1.0 - small) * textureSampleLevel(cloud_tex, detail_samp, q, 0.0).r
        + small * textureSampleLevel(cloud_tex, detail_samp, q.zxy * 3.1 + vec3<f32>(0.37, 0.11, 0.73), 0.0).r;
    var d = (billow - (1.0 - room)) / max(room, 1e-3);
    if (d <= 0.0) {
        return 0.0;
    }
    if (fine) {
        // Wisps: finer noise eats into the edges, hardly into the body.
        let wisp = 1.0 - 0.6 * textureSampleLevel(cloud_tex, detail_samp, q * 7.3, 0.0).g - 0.4 * textureSampleLevel(cloud_tex, detail_samp, q.yzx * 19.0, 0.0).b;
        d = (d - wisp * 0.5 * (1.0 - 0.75 * smoothstep(0.0, 0.7, d))) / (1.0 - 0.1);
    }
    return clamp(d * mix(1.6, 2.1, heaped), 0.0, 1.0) * params.wx3.y;
}

// How much sun gets through the clouds to a point (world x and z, height
// above the lake). Taken from the clouds' outlines seen from above, where
// the sun's ray passes through the layer: smooth, and it moves with them.
// A low sun under a closed sky reaches neither the clouds here nor the
// ground: its light would have to come level through tens of kilometres
// of the same layer, far more than one look at the cloud overhead (the
// ground's shadow) or three toward the sun (the clouds' own shading)
// cover. Left out, a storm at sunrise had orange streaks in its clouds
// and orange patches on the slopes. The share of sunlight let in.
fn low_sun_let_in() -> f32 {
    return 1.0 - 0.94 * smoothstep(0.6, 0.95, params.wx0.x) * (1.0 - smoothstep(0.1, 0.45, params.sun_dir.y));
}

fn cloud_shadow(xz: vec2<f32>, alt: f32) -> f32 {
    if (params.wx0.x <= 0.001) {
        return 1.0;
    }
    let s = params.sun_dir.xyz;
    let up = params.wx2.z + 0.3 * params.wx2.w - alt;
    if (up < -0.7 * params.wx2.w) {
        return 1.0;   // above the clouds
    }
    let inside = cloud_where(xz + s.xz / max(s.y, 0.15) * max(up, 0.0)) - cloud_level();
    let heaped = smoothstep(0.2, 0.5, params.wx3.x);
    // (Heaps let sun through between them and at their thin edges; a layer is thin everywhere but has no gaps.)
    let thick = smoothstep(0.0, mix(0.10, 0.22, heaped), inside - mix(0.0, 0.05, heaped)) * params.wx2.w / 60000.0 * params.wx3.y;
    return max(exp(-2.6 * thick), 0.02) * low_sun_let_in();
}

// Colour and strength of the main light where no cloud is in the way.
// (`sun_color` below; the ground takes `cloud_shadow` off it point by point,
// and light that has bounced takes off the mean, `params.wx3.w`.)

const STARLIGHT: f32 = 12.0;   // see `sky`
// The plain sky in direction `d`: the blue of a clear day, the grey of an
// overcast one. `detail` adds the sun's disc, the stars and the high
// cirrus (camera rays only). The clouds proper are drawn over this by
// `clouds`: this is what shows between them, and what lights the ground.
fn sky(d: vec3<f32>, detail: bool) -> vec3<f32> {
    let s = params.sun_dir.xyz;
    let sun_h = params.misc.z;                       // the real sun's height, even when the moon is the light
    let day = smoothstep(-0.15, 0.35, sun_h);
    let sun_c = sun_color();
    // Deep blue overhead, pale haze at the horizon, warm near a low sun.
    let up = max(d.y, 0.0);
    // (Painted-background palette: a strong cobalt that pales to a light
    // blue, not to white, so clouds and snow stand out against it.)
    let zenith = vec3<f32>(0.035, 0.14, 0.58);
    let horizon = mix(vec3<f32>(0.95, 0.62, 0.38), vec3<f32>(0.42, 0.64, 0.95), smoothstep(0.0, 0.5, sun_h));
    var c = mix(horizon, zenith, pow(up, 0.42));
    if (d.y < 0.0) {
        c = mix(horizon, vec3<f32>(0.28, 0.27, 0.25), clamp(-d.y * 5.0, 0.0, 1.0));
    }
    // Under a closed deck the sky is its underside: grey, a little lighter
    // toward the horizon, about as bright as the blue was (a grey day is
    // not a dark one), darker under rain cloud and much darker under a storm.
    let closed = smoothstep(0.55, 0.97, params.wx0.x);
    let grey = mix(vec3<f32>(0.40, 0.43, 0.48), vec3<f32>(0.56, 0.58, 0.60), pow(1.0 - up, 3.0)) * mix(1.0, 0.62, params.wx0.y) * mix(1.0, 0.42, params.wx4.y);
    c = mix(c, grey, closed);
    // (The night sky is a little lighter under a full moon.)
    var dark = 0.012 * (1.0 + 0.6 * params.sky0.w * smoothstep(-0.05, 0.2, params.sky3.y));
    if (!detail) {
        // As a light on the ground, a night sky without a moon gives twelve
        // times what it shows (and a moonlit one what it shows): the eye
        // sees its way by starlight though the sky looks black. So the
        // land keeps its shapes on the darkest nights and the sky stays
        // dark. (Opening the exposure instead made the sky bright, and at
        // the true level the ground was plain black.)
        let moon_up = params.sky0.w * smoothstep(-0.05, 0.2, params.sky3.y);
        dark *= mix(STARLIGHT, 1.0, smoothstep(0.0, 0.35, moon_up));
    }
    c *= mix(dark, 1.0, day);
    // Glow around the sun (not through a closed deck).
    let sd = max(dot(d, s), 0.0);
    c += sun_c * (0.045 * pow(sd, 8.0) + 0.22 * pow(sd, 64.0)) * (1.0 - 0.7 * up) * (1.0 - closed);
    // Lightning lights the whole sky for an instant.
    c += vec3<f32>(0.55, 0.60, 0.85) * params.wx1.w * 0.5;
    if (detail) {
        // The moon, and by night the stars (see `night_sky`). The moon hides
        // the stars behind it, not the sky's own glow: that is air, in front of it.
        c += night_sky(d, day, 1.0 - closed).rgb;
        if (params.wx3.z > 0.01 && d.y > 0.02) {
            // Cirrus: ice cloud far above everything else, in long combed
            // streaks. Flat (at 6 km nothing passes in front of or through
            // it), thin, and the first sign of a change in the weather.
            let q = (cam_xz() + d.xz / (d.y + 0.06) * 600000.0 + params.wx2.xy * 1.7) / 2.6e6;
            let streak = textureSampleLevel(cloud_tex, detail_samp, vec3<f32>(q.x * 0.35 + q.y * 0.1, 0.13, q.y), 0.0);
            let spot = textureSampleLevel(cloud_tex, detail_samp, vec3<f32>(q.y * 0.21, 0.61, q.x * 0.21), 0.0).a;
            let a = smoothstep(0.50, 0.85, 0.55 * streak.a + 0.45 * streak.g + (spot - 0.5) * 0.9 + (params.wx3.z - 1.0) * 0.35) * smoothstep(0.02, 0.2, d.y);
            c = mix(c, (vec3<f32>(0.85, 0.88, 0.95) * mix(0.03, 1.0, day) + sun_c * (0.12 + 0.5 * pow(sd, 6.0))), a * 0.42 * params.wx3.z);
        }
        if (sd > 0.99965 && params.misc.y < 0.5) {
            c += sun_c * 30.0;
        }
    }
    return c;
}

// Where the last call of `clouds` found its cloud, on average (cm along the ray).
var<private> cloud_dist: f32;

// The clouds along a ray from a point `alt` above the lake at world (x, z)
// `at`, toward `rd`, as far as `t_max` (cm; the ground, if the ray ends on
// it: a mountain can stand in the clouds). Returns the light they send
// (rgb) and the share of what lies behind that still shows (a).
// `steps`: how finely the ray is walked. `jitter` (0 to 1) shifts the
// steps along the ray; it is fixed for a pixel, never changed from frame
// to frame (see "Weather" in docs/TECHNICAL.md: a changing one makes the clouds
// boil, and the anti-aliasing does not average that away).
fn clouds(at: vec2<f32>, alt: f32, rd: vec3<f32>, t_max: f32, steps: i32, jitter: f32) -> vec4<f32> {
    cloud_dist = 0.0;
    if (params.wx0.x <= 0.001) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    // The part of the ray inside the layer.
    let base = params.wx2.z;
    let top = base + params.wx2.w;
    var t0 = 0.0;
    var t1 = min(t_max, CLOUD_FAR);
    var leave = 1.0e9;   // where the ray comes out of the layer
    if (abs(rd.y) > 1e-4) {
        let a = (base - alt) / rd.y;
        let b = (top - alt) / rd.y;
        t0 = max(min(a, b), 0.0);
        leave = max(a, b);
        t1 = min(leave, t1);
    } else if (alt <= base || alt >= top) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    if (t1 <= t0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let sun = params.sun_dir.xyz;
    let sun_c = sun_color();
    let sky_up = sky(vec3<f32>(0.0, 1.0, 0.0), false);
    // Toward the sun the edges of a cloud shine (light scattered forward).
    let toward = max(dot(rd, sun), 0.0);
    let shine = 0.62 + 1.5 * pow(toward, 6.0) + 6.0 * pow(toward, 48.0);
    let sun_in = low_sun_let_in();
    // Short steps first, longer ones further off: over a long, flat path
    // (looking along the layer) the near cloud needs them most.
    let len = t1 - t0;
    let curve = 1.0 + clamp(len / 600000.0, 0.0, 1.2);
    var through = 1.0;
    var light = vec3<f32>(0.0);
    var seen = 0.0;
    var start = t0;
    for (var i = 0; i < steps; i++) {
        let to = t0 + len * pow(f32(i + 1) / f32(steps), curve);
        let t = mix(start, to, jitter);
        let dt = to - start;
        start = to;
        let p = vec3<f32>(at.x + rd.x * t, alt + rd.y * t, at.y + rd.z * t);
        let d = cloud_density(p, t < 2.5e6);
        if (d <= 0.0) {
            continue;
        }
        // How much cloud the sunlight has come through to get here: three
        // looks toward the sun, each further than the last.
        var shade = 0.0;
        var reach = 5000.0;
        var ps = p;
        for (var k = 0; k < 3; k++) {
            ps += sun * reach;
            shade += cloud_density(ps, false) * reach;
            reach *= 2.6;
        }
        shade *= CLOUD_THICK * 1.8;
        // (Light also arrives round about, scattered many times: it fades
        // more slowly than the direct beam, and keeps thick cloud from going black.)
        let lit = 0.72 * exp(-shade) + 0.28 * exp(-0.22 * shade);
        let h = clamp((p.y - base) / (top - base), 0.0, 1.0);
        // From the open sky above and around, less of it low inside the layer; a little from the ground.
        let ambient = sky_up * (0.20 + 0.90 * h) * mix(1.0, 0.45, params.wx0.x * (1.0 - h)) + vec3<f32>(0.02, 0.022, 0.018) * lum(sun_c);
        var c = sun_c * sun_in * lit * shine + ambient;
        if (params.wx1.w > 0.0) {
            // Lightning: the cloud round the stroke lights up from inside.
            let off = (p.xz - at - params.wx4.xz) / 90000.0;
            c += vec3<f32>(3.2, 3.6, 5.5) * params.wx1.w / (1.0 + dot(off, off)) * (1.0 - 0.6 * h);
        }
        let a = 1.0 - exp(-d * dt * CLOUD_THICK);
        light += through * a * c;
        seen += through * a * t;
        through *= 1.0 - a;
        if (through < 0.015) {
            through = 0.0;
            break;
        }
    }
    if (through > 0.0 && t_max > CLOUD_FAR && leave > CLOUD_FAR) {
        // The ray is still in the layer where the marching stops. What lies
        // beyond is taken as one even cloud, as much of it as the sky is
        // covered: without it an overcast ended at a line above the
        // horizon, with a strip of clear sky under it.
        let beyond = min(leave, 4.0 * CLOUD_FAR) - CLOUD_FAR;
        let a = pow(params.wx0.x, 1.5) * (1.0 - exp(-beyond / (0.35 * CLOUD_FAR)));
        let c = sun_c * params.wx3.w * 0.3 * shine + sky_up * 0.65;
        light += through * a * c;
        seen += through * a * CLOUD_FAR;
        through *= 1.0 - a;
    }
    cloud_dist = seen / max(1.0 - through, 1e-4);
    return vec4<f32>(light, through);
}

// Where along its steps a ray through cloud or haze takes its samples (0
// to 1): an even-looking number for each pixel, moved on every frame by
// the golden ratio. Without an offset the steps show as bands across the
// clouds. With one that is fixed for each pixel (as it first was, for fear
// of shimmer) the bands become a stipple that stays on screen: clouds
// looked made of dots, worst at thin edges. Moved every frame, each pixel
// covers its whole step within a few frames and the anti-aliasing blends
// them: smooth clouds. Measured with a still camera, the sky then changes
// from frame to frame by 0.47 of 255 on average under broken cloud and
// 0.24 under a closed deck: the same as with the fixed offset (0.45 and
// 0.24), and no more than a clear sky (0.53).
fn pixel_jitter(px: vec2<u32>) -> f32 {
    return fract(52.9829189 * fract(dot(vec2<f32>(px), vec2<f32>(0.06711056, 0.00583715))) + f32(params.frame % 1024u) * 0.61803399);
}

// Shafts of sunlight in damp air under broken cloud ("god rays"): the haze
// along the ray is bright where the sun reaches it between the clouds and
// dull in their shadows. Only when weather.rs says so (a low sun, broken
// cloud, damp air: `params.wx5.z`), and no further than 2.5 km or the ground.
fn sun_rays(rd: vec3<f32>, dist: f32, jitter: f32) -> vec3<f32> {
    let reach = min(dist, 250000.0);
    let at = cam_xz();
    let alt = cam_alt();
    var sum = 0.0;
    var norm = 0.0;
    for (var i = 0; i < 14; i++) {
        let t = reach * (f32(i) + jitter) / 14.0;
        // The haze is in the low air: thinner with height.
        let w = exp(-max(alt + rd.y * t, 0.0) / 22000.0) * exp(-t / 160000.0);
        sum += w * cloud_shadow(at + rd.xz * t, alt + rd.y * t);
        norm += 1.0;
    }
    let toward = max(dot(rd, params.sun_dir.xyz), 0.0);
    return sun_color() * params.wx5.z * (sum / norm) * (reach / 250000.0) * (0.07 + 1.3 * pow(toward, 5.0));
}

fn cosine_dir(n: vec3<f32>) -> vec3<f32> {
    let r1 = rand();
    let r2 = rand();
    let phi = 2.0 * PI * r1;
    let r = sqrt(r2);
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    return normalize(tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(1.0 - r2));
}

fn random_unit() -> vec3<f32> {
    let z = rand() * 2.0 - 1.0;
    let a = rand() * 2.0 * PI;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3<f32>(r * cos(a), r * sin(a), z);
}

// Smooth value noise in world space. `base` is an exact integer world
// position (cm), `local` a small float offset from it, `scale` the feature
// size in cm. (Any size: what `base` leaves over after whole features is
// carried into the float part, so the pattern does not shift when the ring's
// origin does. It used to, for sizes that do not divide the origin.)
fn vnoise(base: vec3<i32>, local: vec3<f32>, scale: i32) -> f32 {
    return vnoise3(base, local, vec3<i32>(scale));
}

// Noise stretched along some axes: `vnoise3` of the point `m` times as far
// out along each axis (whole numbers), at feature sizes `s`: the features are
// s / m cm along each. The whole point is stretched, the ring's origin with
// it, so every ring draws the same pattern. (Stretching only what is left from
// the ring's origin, as the bark did, drew another pattern on each ring: a
// birch's dashes and a pine's plates changed where a finer ring took over.)
fn stretched(base: vec3<i32>, local: vec3<f32>, m: vec3<i32>, s: vec3<i32>) -> f32 {
    return vnoise3(base * m, local * vec3<f32>(m), s);
}

// The same with a feature size per axis: noise stretched along some of them
// (beds of rock, streaks down a cliff).
fn vnoise3(base: vec3<i32>, local: vec3<f32>, scale: vec3<i32>) -> f32 {
    // The whole features in `base` and what is left over, 0 to scale - 1: one
    // division an axis. (The division rounds toward zero; below zero that is
    // one feature too many. With `pmod` and a division of what it left, it
    // was three divisions an axis for the same two numbers.)
    let toward_zero = base / scale;
    let below = base - toward_zero * scale < vec3<i32>(0);
    let whole = toward_zero - vec3<i32>(below);
    let rest = base - whole * scale;
    let q = (vec3<f32>(rest) + local) / vec3<f32>(scale);
    let fl = floor(q);
    let f = q - fl;
    let u = f * f * (3.0 - 2.0 * f);
    let c = whole + vec3<i32>(fl);
    var acc = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let d = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
        let w = mix(vec3<f32>(1.0) - u, u, vec3<f32>(d));
        acc += w.x * w.y * w.z * f32(hash_cell(c + d) & 1023u) / 1023.0;
    }
    return acc;
}

// Masonry, planks and roof tiles, drawn from the exact world position (1 cm steps).
// `w` = world cm, `n` = surface normal (picks which two axes run along the face).
fn built_pattern(m: u32, c_in: vec3<f32>, w: vec3<i32>, n: vec3<f32>) -> vec3<f32> {
    var c = c_in;
    let an = abs(n);
    // u runs along the face horizontally, v upward (or along z for floors).
    var u = w.x;
    var v = w.y;
    if (an.x > an.y && an.x > an.z) { u = w.z; }
    if (an.y >= an.x && an.y >= an.z) { v = w.z; }
    if (m == 16u || m == 9u) {
        // Blocks in staggered courses, with mortar lines.
        let bw = select(22, 44, m == 16u);
        let bh = select(8, 22, m == 16u);
        let row = (v + 1000000) / bh;
        let uu = u + (row & 1) * (bw / 2);
        if (pmod(v, bh) < 2 || pmod(uu, bw) < 2) {
            return vec3<f32>(0.40, 0.38, 0.35);
        }
        let id = pcg(bitcast<u32>(row * 131 + (uu + 1000000) / bw));
        return c * (0.80 + 0.35 * f32(id & 255u) / 255.0);
    }
    if (m == 17u) {
        // Planks 18 cm wide.
        let id = pcg(bitcast<u32>((u + 1000000) / 18));
        if (pmod(u, 18) < 1) {
            return c * 0.45;
        }
        return c * (0.80 + 0.35 * f32(id & 255u) / 255.0);
    }
    if (m == 18u) {
        // Tile courses down the slope, staggered.
        let row = (w.y + 1000000) / 14;
        let uu = w.x + (row & 1) * 11;
        let id = pcg(bitcast<u32>(row * 57 + (uu + 1000000) / 22));
        c *= 0.78 + 0.40 * f32(id & 255u) / 255.0;
        if (pmod(w.y, 14) < 2 || pmod(uu, 22) < 1) {
            c *= 0.55;
        }
    }
    return c;
}

// Surface colour for the smooth mesh: the material's base colour with soft
// multi-scale variation instead of per-voxel squares.
fn mesh_albedo(m: u32, ring: u32, pos: vec3<f32>, n: vec3<f32>, dist_cm: f32) -> vec3<f32> {
    let r = params.rings[ring];
    let s = i32(r.cell);
    let base = r.origin * (64 * s);          // exact: ring origin in world cm
    let local = pos * r.cell;                // cm from the ring origin
    let cell = r.origin * 64 + vec3<i32>(floor(pos));
    var c = albedo(m, cell, r.cell);
    let fade = clamp(1.0 - dist_cm / 3000.0, 0.0, 1.0);
    if (m == 9u || (m >= 16u && m <= 18u)) {
        if (dist_cm < 6000.0) {
            c = mix(c, built_pattern(m, c, base + vec3<i32>(floor(local)), n), clamp(2.0 - dist_cm / 3000.0, 0.0, 1.0));
        }
        return c * (1.0 + (vnoise(base, local, 32) - 0.5) * 0.25);
    }
    // Fine grain fades out with distance so far terrain doesn't shimmer.
    let fine = vnoise(base, local, 8) - 0.5;
    let mid = vnoise(base, local, 64) - 0.5;
    let big = vnoise(base, local, 512) - 0.5;
    if (m == 1u) {
        // Grass: drift between a lush and a dry green.
        c = mix(c, season_grass(vec3<f32>(0.27, 0.32, 0.07)), clamp(0.15 + big * 2.2 + mid * 0.8, 0.0, 1.0) * 0.55);
    } else if (m == 3u || m == 4u) {
        // Rock: smooth layered bands, dark cracks, lichen in broad patches.
        if (m == 3u) {
            // Limestone: beds, partings and joints (no cracks at random).
            c = limestone(base, local, n, clamp(1.5 - dist_cm / 4000.0, 0.0, 1.0));
        } else {
            // A few thin cracks: where two noise fields cross their mid level together.
            let crease = (1.0 - abs(mid * 2.0)) * smoothstep(0.45, 0.6, vnoise(base, local, 128));
            c *= 1.0 - 0.45 * smoothstep(0.95, 0.995, crease) * clamp(1.5 - dist_cm / 4000.0, 0.0, 1.0);
        }
        // Lichen in broad patches.
        c = mix(c, c * vec3<f32>(0.84, 0.90, 0.70), smoothstep(0.1, 0.5, big * 2.0 + mid));
        // Moss on the tops and ledges, in patches: soft green cushions.
        // (Cushions have an edge: a narrow step, broken up by a fine noise
        // up close. As a wide, smooth fade the moss was a green haze on the
        // stone, out of focus beside the stone's own sharp detail.)
        let near = clamp(1.5 - dist_cm / 1500.0, 0.0, 1.0);
        let cushion = big + 0.6 * mid + ((vnoise(base, local, 6) - 0.5) * 0.10 + (vnoise(base, local, 2) - 0.5) * 0.05) * near;
        let moss = smoothstep(0.45, 0.85, n.y) * smoothstep(mix(0.08, 0.17, near), mix(0.30, 0.21, near), cushion) * clamp(1.5 - dist_cm / 20000.0, 0.0, 1.0);
        // (Tufted: lighter and darker by the same fine noise.)
        c = mix(c, vec3<f32>(0.17, 0.25, 0.06) * (0.8 + 0.4 * vnoise(base, local, 3)), moss * 0.8);
        if (m == 3u) {
            // (Its beds carry the tone: little of the general mottling on top.)
            return c * (1.0 + fine * 0.18 * fade + mid * 0.10 + big * 0.10);
        }
    } else if (m == 2u) {
        // Bare soil is not one colour: damp, dark, humus-rich patches, paler
        // dry ones with more clay, and small stones lying in it.
        let damp = smoothstep(0.42, 0.62, 0.6 * vnoise(base, local, 140) + 0.4 * vnoise(base, local, 37));
        c = mix(c, c * vec3<f32>(0.60, 0.62, 0.66), damp);
        let dry = smoothstep(0.55, 0.75, 0.5 * vnoise(base, local, 310) + 0.5 * vnoise(base, local, 61));
        c = mix(c, vec3<f32>(0.37, 0.31, 0.235), dry * 0.45);
        // A small round stone in one 6 cm square out of five.
        let wp = base + vec3<i32>(floor(local));
        let sq = vec3<i32>(wp.x - pmod(wp.x, 6), 0, wp.z - pmod(wp.z, 6)) / 6;
        let h = hash_cell(sq);
        if ((h & 7u) < 2u && fade > 0.0) {
            let at = vec2<f32>(f32(pmod(wp.x, 6)), f32(pmod(wp.z, 6))) + fract(local.xz) - (vec2<f32>(1.5) + 3.0 * vec2<f32>(f32((h >> 4u) & 15u), f32((h >> 8u) & 15u)) / 15.0);
            let size = 0.5 + 1.1 * f32((h >> 12u) & 15u) / 15.0;
            let stone = vec3<f32>(0.34, 0.32, 0.29) * (0.75 + 0.5 * f32((h >> 16u) & 15u) / 15.0);
            c = mix(c, stone, (1.0 - smoothstep(size - 0.35, size, length(at))) * fade);
        }
        return c * (1.0 + fine * 0.30 * fade + mid * 0.16 + big * 0.10);
    } else if (m == 20u) {
        // Fallen leaves: ochre, rust and brown flecks over dark soil.
        // (The leaves themselves are drawn one by one up close: see
        // `leaf_carpet`, called from composite.wgsl. Here, the floor under
        // them: darker and damper in patches. It used to be orange flecks
        // on a 5 cm grid, which read as a printed pattern.)
        c *= 0.78 + 0.5 * (0.6 * vnoise(base, local, 120) + 0.4 * vnoise(base, local, 29));
        return c * (1.0 + fine * 0.25 * fade + mid * 0.15);
    } else if (m == 14u || m == 15u) {
        // Foliage, blocked in like a painted tree: each clump is a warm
        // yellow-green where it faces the sky and a deep blue-green
        // underneath, and whole trees differ a little in hue.
        let facing = smoothstep(-0.45, 0.85, n.y);
        c *= mix(vec3<f32>(0.50, 0.72, 0.98), vec3<f32>(1.45, 1.22, 0.62), facing);
        let hue = vnoise(base, local, 1024) - 0.5 + 0.5 * (vnoise(base, local, 256) - 0.5);
        c *= mix(vec3<f32>(0.80, 0.96, 1.12), vec3<f32>(1.28, 1.10, 0.72), clamp(0.5 + hue * 1.6, 0.0, 1.0));
        return c * (1.0 + fine * 0.30 * fade + mid * 0.20);
    } else if (m == 24u) {
        // Birch bark: chalk white in faint bands, with short dark dashes
        // across the trunk and rough black patches.
        c *= 0.90 + 0.20 * stretched(base, local, vec3<i32>(3, 1, 3), vec3<i32>(320, 20, 320));
        let dash = smoothstep(0.61, 0.64, stretched(base, local, vec3<i32>(1, 2, 1), vec3<i32>(16, 5, 16)));
        let scab = smoothstep(0.62, 0.66, 0.7 * vnoise3(base, local, vec3<i32>(40, 100, 40)) + 0.3 * vnoise(base, local, 9));
        c = mix(c, vec3<f32>(0.06, 0.055, 0.05), max(dash * 0.9, scab));
        return c * (1.0 + fine * 0.15 * fade);
    } else if (m == 30u) {
        // Pine bark: reddish plates with dark cracks between them.
        // Each plate has its own tone, from grey-brown to orange; the cracks
        // are the lines where two noise fields pass their middle, so they
        // join into a net round plates taller than wide.
        let tone = stretched(base, local, vec3<i32>(1, 3, 1), vec3<i32>(11, 110, 11));
        c = mix(c * vec3<f32>(0.80, 0.82, 0.86), c * vec3<f32>(1.35, 1.05, 0.80), tone);
        let ca = abs(vnoise3(base, local, vec3<i32>(14, 50, 14)) - 0.5);
        let cb = abs(vnoise3(base + vec3<i32>(37, 24, 5), local, vec3<i32>(9, 20, 9)) - 0.5);
        let crack = 1.0 - smoothstep(0.0, 0.07, min(ca, cb * 1.6));
        c *= 1.0 - 0.78 * crack * mix(0.4, 1.0, fade);
    } else if (m == 13u || m == 22u) {
        // Bark: vertical streaks.
        c *= 0.75 + 0.5 * stretched(base, local, vec3<i32>(1, 3, 1), vec3<i32>(4, 100, 4));
    }
    return c * (1.0 + fine * 0.45 * fade + mid * 0.30 + big * 0.20);
}

// Small-scale surface relief for lighting: tilts the normal by the slope of a
// noise field, so flat triangles catch the light like rough ground or foliage.
fn bumped(m: u32, ring: u32, pos: vec3<f32>, n: vec3<f32>, dist_cm: f32) -> vec3<f32> {
    var k = 0.0;
    var scale = 16;
    switch m {
        case 1u, 19u: { k = 0.65; scale = 4; }      // grass
        case 2u, 5u: { k = 0.5; }                   // dirt, sand
        case 3u, 4u, 12u: { k = 0.5; scale = 16; }  // rock
        case 20u: { k = 0.7; scale = 4; }           // leaf litter
        case 14u, 15u: { k = 1.1; scale = 16; }     // foliage
        case 13u, 22u, 30u: { k = 0.7; scale = 4; }      // bark
        case 24u: { k = 0.3; scale = 4; }           // birch bark: smooth
        case 18u: { k = 0.35; scale = 8; }          // roof
        case 16u, 9u: { k = 0.45; scale = 4; }      // masonry
        case 17u: { k = 0.3; scale = 4; }           // planks
        case 6u: { k = 0.25; scale = 8; }           // snow
        default: {}
    }
    k *= clamp(1.0 - dist_cm / 4000.0, 0.0, 1.0);
    if (k <= 0.0) {
        return n;
    }
    let r = params.rings[ring];
    let base = r.origin * (64 * i32(r.cell));
    let local = pos * r.cell;
    var g = vec3<f32>(0.0);
    // Rock gets creased relief (sharp ridges and cracks); everything else rounded.
    let creased = m == 3u || m == 4u || m == 12u;
    // (Limestone's relief runs along its beds: wide and low.)
    let stretch = select(vec3<f32>(1.0), vec3<f32>(3.0, 0.625, 3.0), m == 3u);
    // Two sizes of relief: fine grain and broader lumps.
    for (var o = 0; o < 2; o++) {
        let sc = scale << u32(o * 2);
        let sc3 = vec3<i32>(vec3<f32>(f32(sc)) * stretch);
        let e3 = vec3<f32>(sc3) * 0.35;
        var v = vec4<f32>(
            vnoise3(base, local, sc3),
            vnoise3(base, local + vec3<f32>(e3.x, 0.0, 0.0), sc3),
            vnoise3(base, local + vec3<f32>(0.0, e3.y, 0.0), sc3),
            vnoise3(base, local + vec3<f32>(0.0, 0.0, e3.z), sc3));
        if (creased) {
            v = vec4<f32>(1.0) - abs(v * 2.0 - 1.0);
        }
        g += (v.yzw - vec3<f32>(v.x)) / stretch * (3.0 * k * select(1.0, 0.7, o == 1));
    }
    // Only the part of the slope that lies in the surface tilts the normal.
    return normalize(n - (g - n * dot(g, n)));
}

// Detail finer than the voxels. Three small 3D textures that repeat through
// space (rock: lumps, creases and pits; grain: crumbs and grit; fibre: ridges
// and furrows) and a recipe per material saying which one to read, how often
// it repeats along each axis (so fibre can be stretched into bark or wood
// grain), and what the height it returns does to the surface.
// A surface far away reads a pre-blurred version, chosen from the size of a
// pixel there, so detail melts away with distance instead of shimmering.
struct Recipe {
    tex: u32,              // 0 none, 1 rock, 2 grain, 3 fibre
    tiles: vec3<i32>,      // cm per repeat along x, y, z
    wide: i32,             // a second, larger reading of the same texture (0 = none): hides the repetition
    relief: f32,           // how strongly the slope tilts the normal
    tone: f32,             // how much the height lightens and darkens the colour
    pit: f32,              // extra darkening of the lowest spots (cracks, furrows, gaps)
    gloss: f32,            // high spots smoother, low spots rougher
}

fn recipe(m: u32, n: vec3<f32>) -> Recipe {
    var r = Recipe(0u, vec3<i32>(32), 0, 0.0, 0.0, 0.0, 0.0);
    switch m {
        // Limestone: the lumps and creases are read four times as wide as
        // tall, so the relief runs along the beds (ledges and partings, not
        // lumps in all directions), and it is a dull, chalky stone: no polish.
        case 3u: { r = Recipe(1u, vec3<i32>(72, 18, 72), 224, 1.7, 0.55, 0.40, 0.08); }
        case 4u: { r = Recipe(1u, vec3<i32>(32), 224, 2.2, 0.76, 0.45, 0.5); }               // deepslate: hard and a little polished
        case 12u: { r = Recipe(1u, vec3<i32>(32), 224, 1.6, 0.60, 0.40, 0.1); }              // pebbles and boulders: weathered, dull
        case 2u: { r = Recipe(2u, vec3<i32>(28), 140, 1.5, 0.55, 0.30, 0.1); }               // soil
        case 20u: { r = Recipe(2u, vec3<i32>(36), 180, 1.3, 0.45, 0.35, 0.0); }              // leaf litter
        case 5u: { r = Recipe(2u, vec3<i32>(14), 126, 0.7, 0.22, 0.10, 0.2); }               // sand
        case 6u: { r = Recipe(2u, vec3<i32>(20), 160, 0.5, 0.08, 0.0, 0.5); }                // snow
        case 13u, 22u, 30u: { r = Recipe(3u, vec3<i32>(34, 272, 34), 0, 3.6, 0.80, 0.60, 0.2); }       // bark: furrows run up the trunk
        case 17u: {                                                                          // planks: grain runs along them
            r = Recipe(3u, vec3<i32>(26, 208, 26), 0, 0.9, 0.38, 0.25, 0.4);
            if (abs(n.y) > 0.7) { r.tiles = vec3<i32>(26, 26, 208); }
        }
        case 16u, 9u: { r = Recipe(1u, vec3<i32>(40), 0, 1.1, 0.36, 0.30, 0.2); }            // masonry
        case 18u: { r = Recipe(2u, vec3<i32>(18), 0, 0.8, 0.30, 0.20, 0.1); }                // roof tiles
        default: {}
    }
    return r;
}

fn detail_read(tex: u32, uvw: vec3<f32>, level: f32) -> vec4<f32> {
    // (Only the one that is wanted is read. All three used to be, for fear
    // that a texture lookup may not sit inside a branch: that holds for
    // `textureSample`, which works out the level itself, not for this one,
    // which is told it.)
    switch tex {
        case 1u: { return textureSampleLevel(detail_tex, detail_samp, uvw, level); }
        case 2u: { return textureSampleLevel(grain_tex, detail_samp, uvw, level); }
        default: { return textureSampleLevel(fibre_tex, detail_samp, uvw, level); }
    }
}

// Returns the slope in xyz and the height (0..1, 0.5 on average) in w.
fn surface_detail(r: Recipe, ring: u32, pos: vec3<f32>, px_cm: f32) -> vec4<f32> {
    let g = params.rings[ring];
    let base = g.origin * (64 * i32(g.cell));
    let local = pos * g.cell;
    // Whole repeats are dropped from the exact integer part, so the texture
    // stays sharp however far the world position is from zero.
    let tiles = vec3<f32>(r.tiles);
    let finest = min(tiles.x, min(tiles.y, tiles.z));
    let uvw = (vec3<f32>(base % r.tiles) + local) / tiles;
    let level = log2(max(px_cm * 128.0 / finest, 1e-3));
    let fine = detail_read(r.tex, uvw, max(level, 0.0));
    var slope = (fine.rgb - 0.5) * (finest / tiles);
    var height = 0.5 + (fine.a - 0.47) * 0.6;
    if (r.wide > 0) {
        let wuv = (vec3<f32>(base % r.wide) + local) / f32(r.wide) + vec3<f32>(0.37, 0.11, 0.73);
        let wide = detail_read(r.tex, wuv.zxy, max(level - log2(f32(r.wide) / finest), 0.0));
        slope += (wide.rgb - 0.5).yzx * 0.8;
        height += (wide.a - 0.47) * 0.6;
    } else {
        height += (fine.a - 0.47) * 0.4;
    }
    return vec4<f32>(slope, height);
}

// Grass with depth: the mesh surface is treated as the top of a 7 cm layer of
// procedural blades. The view ray is marched down through that layer until it
// meets a blade (a thin cone on a 1.6 cm grid) or the soil, so you see blades
// in front of blades, dark gaps between them and bright tips, and it all
// shifts correctly as you move (parallax). The wind bends the tips.
// Returns a colour factor for the grass at this pixel.
fn grass_blades(wbase: vec3<i32>, wlocal: vec3<f32>, n: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    let H = 7.0;
    let C = 1.6;
    let down = max(-dot(n, rd), 0.06);
    let ds = min(0.5 * C / max(length(rd.xz), 0.05), H / 10.0 / down);
    let t = params.prev_right.w;
    var s = ds * 0.5;
    for (var k = 0; k < 24; k++) {
        let h = H - down * s;
        if (h <= 0.0) {
            break;
        }
        let p = wlocal + rd * s;
        let f = h / H;
        // The same slow wave as the real blades.
        let wind = GRASS_WIND_DIR * grass_wave(p.xz, t) * f * f * 0.45 * wind_near(0.0);
        let q = (p.xz - wind) / C;
        let ci = (wbase.xz * 5) / 8 + vec2<i32>(floor(q));
        let hh = pcg(bitcast<u32>(ci.x) ^ pcg(bitcast<u32>(ci.y) + 77u));
        if ((hh & 15u) < 13u) {
            let hb = H * (0.40 + 0.60 * f32((hh >> 4u) & 255u) / 255.0);
            if (h < hb) {
                let c = vec2<f32>(0.3 + 0.4 * f32((hh >> 12u) & 255u) / 255.0, 0.3 + 0.4 * f32((hh >> 20u) & 255u) / 255.0);
                if (length(q - floor(q) - c) < 0.42 * (1.0 - h / hb) + 0.06) {
                    // Dark at the root, light and slightly yellow at the tip.
                    let tone = mix(vec3<f32>(0.36, 0.52, 0.26), vec3<f32>(1.38, 1.30, 0.85), f * f);
                    return tone * (0.80 + 0.40 * f32((hh >> 8u) & 15u) / 15.0);
                }
            }
        }
        s += ds;
    }
    return vec3<f32>(0.34, 0.36, 0.26); // soil and shadow between the blades
}
