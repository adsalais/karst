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
fn leaf_carpet(w: vec2<i32>, fr: vec2<f32>, density: f32) -> vec4<f32> {
    let m = params.season.x;
    let age = select(0.0, smoothstep(0.0, 2.0, m), m < 6.0);
    let cell = w >> vec2<u32>(3u);                                   // 8 cm squares
    let p = (vec2<f32>(w & vec2<i32>(7)) + fr) / 8.0;                // place in the square
    var best = -1.0;
    var col = vec3<f32>(0.0);
    var shade = 1.0;
    for (var k = 0; k < 18; k++) {
        let d = vec2<i32>(k % 3, (k / 3) % 3) - 1;
        let c = cell + d;
        let h = pcg(bitcast<u32>(c.x) ^ pcg(bitcast<u32>(c.y) ^ pcg(u32(k / 9) + 0x1eafu)));
        let h2 = pcg(h);
        if (f32(h & 1023u) / 1023.0 >= density) {
            continue;
        }
        let centre = vec2<f32>(d) + vec2<f32>(f32((h >> 10u) & 255u), f32((h >> 18u) & 255u)) / 255.0;
        let a = f32(h2 & 255u) / 255.0 * 6.2832;
        let len = 0.42 + 0.30 * f32((h2 >> 8u) & 255u) / 255.0;      // half-length: 3.4 to 5.8 cm
        let wid = len * (0.42 + 0.22 * f32((h2 >> 16u) & 15u) / 15.0);
        let r = p - centre;
        let q = vec2<f32>(r.x * cos(a) + r.y * sin(a), r.y * cos(a) - r.x * sin(a)) / vec2<f32>(len, wid);
        // Pointed at the tip, round at the stalk.
        let rim = q.x * q.x + q.y * q.y * (1.0 + 0.9 * max(q.x, 0.0));
        let rank = f32(h2 >> 20u);
        if (rim < 1.0 && rank > best) {
            best = rank;
            var leaf = vec3<f32>(0.72, 0.52, 0.06);
            let pick = (h >> 26u) & 7u;
            if (pick == 1u || pick == 2u) { leaf = vec3<f32>(0.68, 0.33, 0.05); } else if (pick == 3u) { leaf = vec3<f32>(0.55, 0.13, 0.05); } else if (pick >= 4u && pick <= 5u) { leaf = vec3<f32>(0.46, 0.25, 0.07); } else if (pick == 6u) { leaf = vec3<f32>(0.62, 0.44, 0.10); }
            leaf = mix(leaf, vec3<f32>(0.24, 0.135, 0.065), age * (0.75 + 0.25 * f32((h2 >> 4u) & 15u) / 15.0));
            // The midrib and the veins off it, lighter; the rim, darker and curled.
            let rib = 1.0 - smoothstep(0.03, 0.10, abs(q.y));
            let vein = (1.0 - smoothstep(0.05, 0.14, abs(fract(q.x * 3.0 + abs(q.y) * 1.5) - 0.5))) * 0.35;
            col = leaf * (0.80 + 0.30 * f32((h2 >> 12u) & 15u) / 15.0) * (1.0 + 0.22 * max(rib, vein)) * (1.0 - 0.38 * smoothstep(0.55, 1.0, rim));
        }
        // Its shadow, a little to one side.
        let s = (r - vec2<f32>(0.07, 0.05)) / vec2<f32>(len, len);
        shade = min(shade, mix(0.62, 1.0, smoothstep(0.5, 1.15, length(vec2<f32>(s.x * cos(a) + s.y * sin(a), (s.y * cos(a) - s.x * sin(a)) * len / wid)))));
    }
    if (best >= 0.0) {
        return vec4<f32>(col, 1.0);
    }
    return vec4<f32>(vec3<f32>(shade), 0.0);
}

// The colour of the leaf carpet as a whole, for where single leaves are too small to draw.
fn leaf_carpet_mean() -> vec3<f32> {
    let m = params.season.x;
    return mix(vec3<f32>(0.60, 0.34, 0.06), vec3<f32>(0.24, 0.135, 0.065), select(0.0, smoothstep(0.0, 2.0, m), m < 6.0) * 0.85);
}

fn albedo(m: u32, cell: vec3<i32>, s: f32) -> vec3<f32> {
    let hc = hash_cell(cell);
    let r1 = f32(hc & 255u) / 255.0;
    let r2 = f32((hc >> 8u) & 255u) / 255.0;
    let w = cell * i32(s);   // world position in cm
    var c = vec3<f32>(1.0, 0.0, 1.0);
    switch m {
        case 1u: { c = vec3<f32>(0.095, 0.235, 0.05); }                                         // grass
        case 2u: { c = vec3<f32>(0.40, 0.255, 0.13); }                                         // dirt
        case 3u: {                                                                            // stone, with strata
            let band = pcg(bitcast<u32>((w.y + (w.x >> 3u) + (w.z >> 4u) + 1000000) / 14));
            c = vec3<f32>(0.42, 0.395, 0.35) * (0.78 + 0.32 * f32(band & 255u) / 255.0);
        }
        case 4u: { c = vec3<f32>(0.19, 0.21, 0.28); }                                         // deepslate
        case 5u: { c = vec3<f32>(0.82, 0.73, 0.52); }                                         // sand
        case 6u: { c = vec3<f32>(0.90, 0.93, 0.98); }                                         // snow
        case 7u: { c = vec3<f32>(0.50, 0.90, 1.00); }                                         // crystal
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
        case 12u: { c = vec3<f32>(0.50, 0.47, 0.42); }                                        // pebble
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
        case 20u: { c = vec3<f32>(0.33, 0.20, 0.09); }                                        // leaf litter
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
    if (m == 7u) {
        return vec3<f32>(0.6, 2.8, 4.0) * 3.0;
    }
    if (m == 21u) {
        return LAMP_COLOR * params.lamp.w;
    }
    return vec3<f32>(0.0);
}

// Colour and strength of the main light: the sun by day, the moon at night.
fn sun_color() -> vec3<f32> {
    let s = params.sun_dir.y;
    if (params.misc.y > 0.5) {
        return vec3<f32>(0.11, 0.15, 0.26) * 0.8 * smoothstep(-0.03, 0.15, s);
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

// The cloud layer as a function of world position, drifting with the wind.
// The sky shows it from below and the ground gets its shadows, so a cloud and
// its shadow always match.
fn cloud_density(p: vec2<f32>) -> f32 {
    let q = p / 90000.0 + vec2<f32>(0.011, 0.004) * params.prev_right.w + vec2<f32>(37.0, 11.0);
    return vnoise2(q) * 0.5 + vnoise2(q * 2.1) * 0.25 + vnoise2(q * 4.3) * 0.125 + vnoise2(q * 8.9) * 0.0625;
}

// How much sun gets through the clouds to the point at world (x, z).
fn cloud_shadow(p: vec2<f32>) -> f32 {
    let s = params.sun_dir.xyz;
    let n = cloud_density(p + s.xz / max(s.y, 0.12) * CLOUD_H);
    return 1.0 - 0.62 * smoothstep(0.46, 0.80, n);
}

// Sky colour in direction `d`. `detail` adds the sun disc and clouds (camera
// rays only; lighting rays use the plain gradient, which is smoother).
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
    c *= mix(0.012, 1.0, day);
    // Glow around the sun.
    let sd = max(dot(d, s), 0.0);
    c += sun_c * (0.045 * pow(sd, 8.0) + 0.22 * pow(sd, 64.0)) * (1.0 - 0.7 * up);
    if (detail) {
        if (d.y > 0.015) {
            // A flat cloud layer: wispy noise, thinning toward the horizon.
            let n = cloud_density(cam_xz() + d.xz / (d.y + 0.07) * CLOUD_H);
            // Heaped clouds with a clear outline: bright white where thick,
            // blue-violet in their thin, shaded rims.
            let cover = smoothstep(0.54, 0.64, n) * smoothstep(0.015, 0.12, d.y);
            let lit = mix(vec3<f32>(0.60, 0.68, 0.90), vec3<f32>(1.12, 1.10, 1.06), smoothstep(0.56, 0.74, n)) * mix(0.05, 1.0, day)
                + sun_c * 0.12 * pow(sd, 4.0);
            c = mix(c, lit, cover * 0.95);
        }
        if (day < 0.6 && d.y > 0.0) {
            // Stars: a few bright points on a fine grid of directions, hidden by cloud.
            let h = hash_cell(vec3<i32>(floor(d * 170.0)));
            if ((h & 1023u) < 3u) {
                c += vec3<f32>(0.9, 0.95, 1.0) * (0.3 + f32((h >> 10u) & 255u) / 200.0) * (1.0 - day / 0.6)
                    * (1.0 - smoothstep(0.50, 0.70, cloud_density(cam_xz() + d.xz / (d.y + 0.07) * CLOUD_H)));
            }
        }
        if (sd > 0.99965) {
            c += select(sun_c * 30.0, vec3<f32>(1.6, 1.7, 1.9), params.misc.y > 0.5);
        }
    }
    return c;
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
// size in cm (a power of two, so the integer part stays exact).
fn vnoise(base: vec3<i32>, local: vec3<f32>, scale: i32) -> f32 {
    let q = local / f32(scale);
    let fl = floor(q);
    let f = q - fl;
    let u = f * f * (3.0 - 2.0 * f);
    let c = base / scale + vec3<i32>(fl);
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
            c = vec3<f32>(0.42, 0.395, 0.35) * (0.74 + 0.40 * vnoise(base, local * vec3<f32>(0.25, 3.0, 0.25), 32));
        }
        // A few thin cracks: where two noise fields cross their mid level together.
        let crease = (1.0 - abs(mid * 2.0)) * smoothstep(0.45, 0.6, vnoise(base, local, 128));
        c *= 1.0 - 0.45 * smoothstep(0.95, 0.995, crease) * clamp(1.5 - dist_cm / 4000.0, 0.0, 1.0);
        c = mix(c, c * vec3<f32>(0.78, 0.88, 0.62), smoothstep(0.1, 0.5, big * 2.0 + mid));
        // Moss on the tops and ledges, in patches: soft green cushions.
        let moss = smoothstep(0.45, 0.85, n.y) * smoothstep(-0.05, 0.25, big + 0.6 * mid) * clamp(1.5 - dist_cm / 20000.0, 0.0, 1.0);
        c = mix(c, vec3<f32>(0.17, 0.25, 0.06), moss * 0.8);
    } else if (m == 20u) {
        // Fallen leaves: ochre, rust and brown flecks over dark soil.
        let h = hash_cell((base + vec3<i32>(floor(local))) / 5);
        let k = f32(h & 255u) / 255.0;
        if ((h >> 8u & 3u) != 0u) {
            c = mix(vec3<f32>(0.46, 0.25, 0.07), vec3<f32>(0.30, 0.14, 0.06), k);
            if ((h >> 10u & 7u) == 0u) { c = vec3<f32>(0.55, 0.42, 0.10); }
        }
        c = mix(vec3<f32>(0.33, 0.21, 0.10), c, fade);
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
        c *= 0.90 + 0.20 * vnoise(base, local * vec3<f32>(0.3, 1.6, 0.3), 32);
        let dash = smoothstep(0.61, 0.64, vnoise(base, local * vec3<f32>(0.5, 3.2, 0.5), 8));
        let scab = smoothstep(0.62, 0.66, 0.7 * vnoise(base, local * vec3<f32>(1.0, 0.4, 1.0), 40) + 0.3 * vnoise(base, local, 9));
        c = mix(c, vec3<f32>(0.06, 0.055, 0.05), max(dash * 0.9, scab));
        return c * (1.0 + fine * 0.15 * fade);
    } else if (m == 30u) {
        // Pine bark: reddish plates with dark cracks between them.
        // Each plate has its own tone, from grey-brown to orange; the cracks
        // are the lines where two noise fields pass their middle, so they
        // join into a net round plates taller than wide.
        let tone = vnoise(base, local * vec3<f32>(1.0, 0.3, 1.0), 11);
        c = mix(c * vec3<f32>(0.80, 0.82, 0.86), c * vec3<f32>(1.35, 1.05, 0.80), tone);
        let ca = abs(vnoise(base, local * vec3<f32>(1.0, 0.28, 1.0), 14) - 0.5);
        let cb = abs(vnoise(base, local * vec3<f32>(1.0, 0.45, 1.0) + vec3<f32>(37.0, 11.0, 5.0), 9) - 0.5);
        let crack = 1.0 - smoothstep(0.0, 0.07, min(ca, cb * 1.6));
        c *= 1.0 - 0.78 * crack * mix(0.4, 1.0, fade);
    } else if (m == 13u || m == 22u) {
        // Bark: vertical streaks.
        c *= 0.75 + 0.5 * vnoise(base, local * vec3<f32>(1.0, 0.12, 1.0), 4);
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
    // Two sizes of relief: fine grain and broader lumps.
    for (var o = 0; o < 2; o++) {
        let sc = scale << u32(o * 2);
        let e = f32(sc) * 0.35;
        var v = vec4<f32>(
            vnoise(base, local, sc),
            vnoise(base, local + vec3<f32>(e, 0.0, 0.0), sc),
            vnoise(base, local + vec3<f32>(0.0, e, 0.0), sc),
            vnoise(base, local + vec3<f32>(0.0, 0.0, e), sc));
        if (creased) {
            v = vec4<f32>(1.0) - abs(v * 2.0 - 1.0);
        }
        g += (v.yzw - vec3<f32>(v.x)) * (3.0 * k * select(1.0, 0.7, o == 1));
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
        case 3u, 4u, 12u: { r = Recipe(1u, vec3<i32>(32), 224, 2.2, 0.76, 0.45, 0.5); }      // rock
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
    // (All three are read: a texture lookup may not sit inside a branch.)
    let a = textureSampleLevel(detail_tex, detail_samp, uvw, level);
    let b = textureSampleLevel(grain_tex, detail_samp, uvw, level);
    let c = textureSampleLevel(fibre_tex, detail_samp, uvw, level);
    return select(select(c, b, tex == 2u), a, tex == 1u);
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
