// ---------------------------------------------------- pass 3: composite ---

// How much the new frame counts in the anti-aliased picture while the camera
// moves. Lower is steadier (thin leaves crossing pixels against the sky
// flicker less: at 0.1 twice as many pixels flipped back and forth as at
// 0.06, measured turning slowly with `--turn`), higher is crisper in motion.
const TAA_NEW: f32 = 0.075;
const TAA_NEW_STILL: f32 = 0.002;  // the same for solid things while the camera stands (see `taa`)
const TAA_NEW_WATER: f32 = 0.2;
// A river's ripples and foam are carried along by its flow for this many
// seconds at a time (see the two copies in the water's shading).
const STREAM_BEAT: f32 = 1.4;
// Standing still, history outside its range goes this share of the way back
// in per frame. Kept small on purpose: for a pixel half on a dark leaf and
// half on bright sky, every frame whose samples all miss the sky finds the
// (right) history "too bright" and pulls it down; at 0.15 such pixels sank
// for a dozen frames and snapped back, over and over.
const TAA_PULL_STILL: f32 = 0.05;
const TAA_RANGE: f32 = 1.25; // history is kept within this many standard deviations of the pixel's surroundings

// How rough each material is: 1 = chalky, 0 = mirror.
const SNOW_SKY: f32 = 0.95;

fn roughness(m: u32) -> f32 {
    switch m {
        case 3u: { return 0.86; }            // limestone: chalky (at 0.62 it shone like wet stone)
        case 4u: { return 0.50; }            // deepslate
        case 6u: { return 0.45; }            // snow
        case 12u: { return 0.8; }            // pebble (at 0.55 the stones in bare soil flashed white in the sun)
        case 14u, 10u: { return 0.62; }      // leaves: slightly waxy
        case 15u: { return 0.66; }           // needles
        case 16u, 9u: { return 0.70; }       // masonry
        case 17u: { return 0.38; }           // planks: worn smooth
        case 21u: { return 0.30; }           // lamp glass
        case 18u: { return 0.70; }           // roof tiles
        default: { return 0.85; }            // grass, dirt, sand, bark
    }
}

// Sun highlight (GGX microfacet model, non-metal). Includes the n.l factor.
fn sun_specular(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32) -> f32 {
    let ndl = dot(n, l);
    let ndv = max(dot(n, v), 1e-3);
    if (ndl <= 0.0) {
        return 0.0;
    }
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let a = rough * rough;
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * d * d);
    let V = 0.5 / (ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2));
    let F = 0.04 + 0.96 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    return D * V * F * ndl * PI;
}

// Camera-relative position (xyz) and distance (w, or -1 for sky) at a screen pixel.
fn geo_pos(px: vec2<u32>) -> vec4<f32> {
    if (params.mode == 1u) {
        return hist_cur[(px.y * params.width + px.x) * HS + 1u];
    }
    let g = textureLoad(gpos, vec2<i32>(px), 0);
    if (g.w < 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    return vec4<f32>(g.xyz, max(length(g.xyz), 0.001));
}

// The denoised light (bounce rgb, sun visibility) for a screen pixel. At half
// resolution it is blended from the four nearest lighting pixels, counting
// only those on the same surface, so light doesn't leak across edges.
// Also leaves the lamp's visibility there in `lamp_seen`.
var<private> lamp_seen: f32;
// And how much of the rain and snow gets there (traced: J_OPEN in light_pass.wgsl).
var<private> open_seen: f32;
// The same smoothed, where it was (see `open_prefilter` in denoise.wgsl): for
// where the snow lies.
var<private> open_soft: f32;

fn soft_of(j: u32) -> f32 {
    let o = hist_cur[j * HS + 5u];
    return select(o.x, o.z, o.w > 0.5);
}

fn light_for(px: vec2<u32>, pos: vec3<f32>, n: vec3<f32>, dist: f32, slack: f32) -> vec4<f32> {
    let n_px = params.width * params.height;
    let s = light_scale();
    lamp_seen = 0.0;
    open_seen = 1.0;
    open_soft = 1.0;
    if (s == 1u) {
        lamp_seen = hist_cur[(px.y * params.width + px.x) * HS + 4u].w;
        open_seen = hist_cur[(px.y * params.width + px.x) * HS + 5u].x;
        open_soft = soft_of(px.y * params.width + px.x);
        return work[n_px + px.y * params.width + px.x];
    }
    let ld = light_dims();
    // Each lighting pixel's value belongs to the exact screen pixel it sampled this frame.
    let lp = (vec2<f32>(px) - vec2<f32>(sample_off())) / f32(s);
    let b = floor(lp);
    let f = lp - b;
    var sum = vec4<f32>(0.0);
    var ws = 0.0;
    var any = vec4<f32>(0.0);
    var wa = 0.0;
    var lamp_sum = 0.0;
    var lamp_any = 0.0;
    var open_sum = 0.0;
    var open_any = 0.0;
    var soft_sum = 0.0;
    var soft_any = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let o = vec2<u32>(k & 1u, k >> 1u);
        let q = vec2<u32>(clamp(vec2<i32>(b) + vec2<i32>(o), vec2<i32>(0), vec2<i32>(ld) - 1));
        let j = q.y * ld.x + q.x;
        let t1 = hist_cur[j * HS + 1u];
        if (t1.w <= 0.0) {
            continue;
        }
        let bw = select(1.0 - f.x, f.x, o.x == 1u) * select(1.0 - f.y, f.y, o.y == 1u) + 0.01;
        let v = work[n_px + j];
        let lv = hist_cur[j * HS + 4u].w;
        let ov = hist_cur[j * HS + 5u].x;
        let sv = soft_of(j);
        open_any += ov * bw;
        soft_any += sv * bw;
        any += v * bw;
        lamp_any += lv * bw;
        wa += bw;
        let w = bw * pow(max(dot(n, hist_cur[j * HS + 2u].xyz), 0.0), 8.0) * exp(-abs(dot(n, t1.xyz - pos)) / (0.01 * dist + 2.0 + slack));
        sum += v * w;
        lamp_sum += lv * w;
        open_sum += ov * w;
        soft_sum += sv * w;
        ws += w;
    }
    if (ws > 1e-4) {
        lamp_seen = lamp_sum / ws;
        open_seen = open_sum / ws;
        open_soft = soft_sum / ws;
        return sum / ws;
    }
    if (wa > 0.0) {
        lamp_seen = lamp_any / wa;
        open_seen = open_any / wa;
        open_soft = soft_any / wa;
        return any / wa;
    }
    // None of the four saw a surface: this pixel is a leaf or a twig against
    // the sky, and the lighting pixels round it all looked past it. Take the
    // light of the nearest surfaces a little further out. (Without this such
    // pixels were black: dark specks in thin foliage against a bright sky.)
    for (var k = 0; k < 16; k++) {
        let o = vec2<i32>(k % 4, k / 4) - 1;
        let q = vec2<u32>(clamp(vec2<i32>(b) + o, vec2<i32>(0), vec2<i32>(ld) - 1));
        let j = q.y * ld.x + q.x;
        if (hist_cur[j * HS + 1u].w > 0.0) {
            let w = 1.0 / (1.0 + dot(vec2<f32>(o) - f, vec2<f32>(o) - f));
            any += work[n_px + j] * w;
            lamp_any += hist_cur[j * HS + 4u].w * w;
            open_any += hist_cur[j * HS + 5u].x * w;
            soft_any += soft_of(j) * w;
            wa += w;
        }
    }
    if (wa > 0.0) {
        lamp_seen = lamp_any / wa;
        open_seen = open_any / wa;
        open_soft = soft_any / wa;
        return any / wa;
    }
    // Still nothing: lit as open ground under the sky would be.
    return vec4<f32>(sky(vec3<f32>(0.0, 1.0, 0.0), false) * 0.5, 1.0);
}

// The traced mirror image (water, glossy surfaces) for a screen pixel.
fn mirror_for(px: vec2<u32>) -> vec3<f32> {
    let s = light_scale();
    if (s == 1u) {
        return hist_cur[(px.y * params.width + px.x) * HS + 3u].yzw;
    }
    let ld = light_dims();
    // Each lighting pixel's value belongs to the exact screen pixel it sampled this frame.
    let lp = (vec2<f32>(px) - vec2<f32>(sample_off())) / f32(s);
    let b = floor(lp);
    let f = lp - b;
    var sum = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let o = vec2<u32>(k & 1u, k >> 1u);
        let q = vec2<u32>(clamp(vec2<i32>(b) + vec2<i32>(o), vec2<i32>(0), vec2<i32>(ld) - 1));
        sum += hist_cur[(q.y * ld.x + q.x) * HS + 3u].yzw * select(1.0 - f.x, f.x, o.x == 1u) * select(1.0 - f.y, f.y, o.y == 1u);
    }
    return sum;
}

// Fine contact shadow from the picture itself: looks at the nearest few
// centimetres of neighbouring pixels for geometry rising above this point.
// It restores the small-scale shading (where a wall meets the ground, under a
// stone) that the voxel rays are too coarse to see.
fn contact_ao(px: vec2<u32>, p: vec3<f32>, n: vec3<f32>, dist: f32) -> f32 {
    let focal = f32(params.height) / (2.0 * params.cam_fwd.w);
    let rad = clamp(16.0 / dist * focal, 1.5, 22.0);
    var occ = 0.0;
    // The eight directions are turned by a different amount for every pixel
    // and every frame, and the anti-aliasing blend averages the result: the
    // same eight everywhere showed as faint bands around contact lines.
    var turn = 0.3;
    if (feat(F_TAA)) {
        turn = 0.7854 * fract(52.9829189 * fract(dot(vec2<f32>(px), vec2<f32>(0.06711056, 0.00583715))) + f32(params.frame & 63u) * 0.61803399);
    }
    for (var k = 0; k < 8; k++) {
        let a = f32(k) * 0.7854 + turn;
        let o = vec2<f32>(cos(a), sin(a)) * rad * select(1.0, 0.5, (k & 1) == 1);
        let q = vec2<i32>(px) + vec2<i32>(round(o));
        if (q.x < 0 || q.y < 0 || q.x >= i32(params.width) || q.y >= i32(params.height)) {
            continue;
        }
        let t1 = geo_pos(vec2<u32>(q));
        if (t1.w <= 0.0) {
            continue;
        }
        let d = t1.xyz - p;
        let len = length(d);
        if (len > 0.01 && len < 28.0) {
            occ += max(dot(n, d / len) - 0.2, 0.0) * (1.0 - len / 28.0);
        }
    }
    return clamp(1.0 - occ * 0.38, 0.3, 1.0);
}

// Light focused by ripples onto the lake bed: thin bright moving lines.
fn caustics(p: vec2<f32>) -> f32 {
    let t = params.prev_right.w * 0.35;
    let a = vnoise2(p / 34.0 + vec2<f32>(t, t * 0.6));
    let b = vnoise2(p / 27.0 - vec2<f32>(t * 0.8, t) + vec2<f32>(5.2, 1.3));
    return pow(1.0 - min(abs(a - b) * 3.2, 1.0), 5.0);
}

@compute @workgroup_size(8, 8)
fn composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let n_px = params.width * params.height;
    let i = gid.y * params.width + gid.x;
    // The surface at this pixel, at full resolution.
    var g1 = geo_pos(gid.xy);
    var g2 = vec4<f32>(0.0);
    var gw = 0.0;
    if (params.mode == 1u) {
        g2 = hist_cur[i * HS + 2u];
        gw = hist_cur[i * HS + 4u].y;
    } else if (g1.w > 0.0) {
        let gn = textureLoad(gnrm, vec2<i32>(gid.xy), 0);
        g2 = vec4<f32>(gn.xyz, textureLoad(gpos, vec2<i32>(gid.xy), 0).w);
        gw = gn.w;
    }
    if (g1.w > 0.0 && params.mode == 0u) {
        // For anti-aliasing the mesh is drawn shifted by a fraction of a
        // pixel, differently each frame. That is meant to vary which surface
        // an edge pixel shows, not to slide the texture about inside a
        // surface (fine texture would shimmer). So the surface is shaded
        // where the ray through the pixel's centre meets its plane.
        let centre = centre_dir(gid.xy);
        let along = dot(g2.xyz, centre);
        if (abs(along) > 0.05) {
            let p = centre * (dot(g2.xyz, g1.xyz) / along);
            let px_cm = g1.w * 2.0 * params.cam_fwd.w / f32(params.height);
            // (not where the plane is seen so edge-on that the point lands far away)
            if (distance(p, g1.xyz) < 2.0 * px_cm) {
                g1 = vec4<f32>(p, length(p));
            }
        }
    }
    let refl = mirror_for(gid.xy);
    let sun = params.sun_dir.xyz;
    let sun_c = sun_color();
    let sky_up = sky(vec3<f32>(0.0, 1.0, 0.0), false);   // the sky straight overhead: used several times below
    var rd = pixel_dir(gid.xy, vec2<f32>(0.5));
    var c: vec3<f32>;
    var sun_seen = 1.0;   // how much of the sun the surface sees (for the foam of a stream over it)
    if (g1.w <= 0.0) {
        c = hazed(sky(rd, true), rd, 1.0e9);
    } else {
        rd = g1.xyz / g1.w;
        let n = g2.xyz;
        let info = u32(g2.w);
        let mat = info & 0xffu;
        let ring = (info >> 16u) & 7u;
        let r = params.rings[ring];
        let pos = r.cam + g1.xyz / r.cell;
        // A piece of a felled tree, on its way down or at rest, is drawn with its
        // textures where it grew (its reference position), so that they move with it
        // and stay as they were when it lies: `tpos` and `tn` are where its surface
        // was there and which way it faced, `bp` its pose. Elsewhere they are `pos`, `n`.
        let body = body_of(info);
        let rest = rest_of(gw);
        let posed = body != 0u || rest != 0u;
        var bp: Body;
        if (body != 0u) {
            bp = params.bodies[body];
        } else if (rest != 0u) {
            bp = rests[rest];
        }
        var tpos = pos;
        var tn = n;
        if (posed) {
            tpos = r.cam + body_back(bp, g1.xyz) / r.cell;
            tn = body_turn_back(bp, n);
        }
        var alb: vec3<f32>;
        var ns = n;
        // The material whose relief and sheen the pixel shows: at a border
        // between two grounds, the one that wins there (see below).
        var dmat = mat;
        // How far fallen leaves smooth the fine grain of what they lie on (see below).
        var leaf_smooth = 0.0;
        var grassy = select(0.0, 1.0, mat == 1u);
        let foliage = mat == 14u || mat == 15u;
        if (params.mode == 1u) {
            alb = albedo(mat, r.origin * 64 + vec3<i32>(floor(pos - n * 0.5)), r.cell);
        } else {
            let sp = tpos - tn * 0.4;
            if (mat == 10u) {
                // A real blade: the meadow's colour here, dark at the root, light at the tip.
                let up = clamp(gw - 2.0, 0.0, 1.0);
                alb = mesh_albedo(1u, ring, sp, tn, g1.w) * mix(vec3<f32>(0.40, 0.56, 0.30), vec3<f32>(1.30, 1.24, 0.85), up * up);
            } else {
                alb = mesh_albedo(mat, ring, sp, tn, g1.w);
            }
            ns = bumped(mat, ring, tpos, tn, g1.w);
            if (posed) {
                ns = body_turn(bp, ns);
            }
            if (foliage) {
                // Which tree (see `chunk::shade_kind`).
                let kind = (info >> 14u) & 3u;
                if (mat == 14u && kind == 1u) {
                    alb *= vec3<f32>(1.42, 1.40, 0.95);   // birch: a light, fresh yellow-green
                } else if (mat == 14u && kind == 2u) {
                    alb *= vec3<f32>(1.10, 1.18, 0.80);   // camphor: bright and glossy
                } else if (mat == 15u && kind == 0u && ((info >> 13u) & 1u) != 0u) {
                    alb *= vec3<f32>(1.45, 1.30, 0.78);   // pine: a warmer green than the fir's
                }
                if (mat == 14u) {
                    // The season: new leaves in spring, autumn colours, leaf by leaf.
                    let r0 = params.rings[ring];
                    let b0 = r0.origin * (64 * i32(r0.cell));
                    let leafv = clamp((vnoise(b0, tpos * r0.cell, 12) - 0.5) * 2.2 + 0.5, 0.0, 1.0);
                    alb = season_leaf(alb, kind, tree_month(b0.xz, tpos.xz * r0.cell), leafv);
                }
            }
            if (foliage) {
                // Both fade where the sprigs dissolve with distance, so a far
                // crown is one calm mass instead of bright specks on dark.
                let near_leaf = 1.0 - smoothstep(3.0, 7.0, g1.w * 2.0 * params.cam_fwd.w / f32(params.height));
                if (((info >> 9u) & 1u) == 0u) {
                    // The solid crown behind the sprigs: the dark, bluish
                    // inside of the tree that the leaves stand out against.
                    alb *= mix(vec3<f32>(0.42, 0.56, 0.74), vec3<f32>(0.85), near_leaf);
                    if (((info >> 13u) & 1u) != 0u) {
                        // A mass of leaves on twigs, seen from too far to
                        // draw its leaves: the same three flat tones as the
                        // leaves have, in patches the size of a spray, so it
                        // reads as foliage and not as a moulded shape.
                        let r0 = params.rings[ring];
                        let base0 = r0.origin * (64 * i32(r0.cell));
                        let tone = 0.6 * vnoise(base0, tpos * r0.cell, 48) + 0.4 * vnoise(base0, tpos * r0.cell, 160);
                        alb *= 1.18 * select(select(1.0, 0.74, tone < 0.42), 1.26, tone > 0.56);
                    }
                } else {
                    // Sprigs in three flat tones, in patches, as painted.
                    let r0 = params.rings[ring];
                    let tone = vnoise(r0.origin * (64 * i32(r0.cell)), tpos * r0.cell, 16);
                    alb *= mix(1.0, select(select(1.0, 0.80, tone < 0.38), 1.24, tone > 0.60), near_leaf);
                }
            }
            let cell_cm = i32(r.cell);
            let wbase = r.origin * (64 * cell_cm);
            let wlocal = pos * r.cell;
            let px_cm = g1.w * 2.0 * params.cam_fwd.w / f32(params.height);   // size of a pixel at this distance
            if (mat <= 5u || mat == 12u || mat == 19u || mat == 20u) {
                // Soft, ragged borders between grass and other ground: the
                // per-vertex grass weight blends across triangles, and noise
                // breaks up the edge.
                // The weight also falls off over a wide band toward bare
                // soil (the mesher's doing); there the grass breaks up into
                // tongues and patches with soil between, larger ones the
                // nearer the soil.
                // The border itself is crisp, as the textures on both sides
                // are: a narrow step, its line broken up down to the size of
                // a tuft (noise of 5 and 2 cm). With a wide, smooth step the
                // two grounds faded into each other over a hand's width and
                // the border looked out of focus beside them. From further
                // away the fine noise goes and the step widens to a pixel
                // or so, or it would shimmer.
                let graw = min(gw, 1.0);
                let g = clamp((graw - 0.12) / 0.88, 0.0, 1.0);   // (bare soil carries 0.12: see mesh.wgsl)
                let fine = 1.0 - smoothstep(1.0, 3.0, px_cm);
                // (No noise at all where the weight is 0 or 1: plain grass stays whole, plain soil bare.
                // And there it is not worked out either: four noises a pixel, for most of the ground.)
                let at_border = smoothstep(0.0, 0.1, g) * smoothstep(1.0, 0.88, g);
                let half = mix(0.2, 0.045, fine);
                var broken = 0.0;
                var ragged = 0.0;
                // (Under 0.2 the edge of the soil on rock uses it too, below.)
                if (fine > 0.0 && (at_border > 0.0 || graw < 0.2)) {
                    ragged = ((vnoise(wbase, wlocal, 5) - 0.5) * 0.34 + (vnoise(wbase, wlocal, 2) - 0.5) * 0.18) * fine;
                }
                if (at_border > 0.0) {
                    broken = ((vnoise(wbase, wlocal, 16) - 0.5) * 0.7 + (vnoise(wbase, wlocal, 70) - 0.5) * 0.9 * smoothstep(1.0, 0.75, g) + ragged) * at_border;
                }
                var w = smoothstep(0.5 - half, 0.5 + half, g + broken);
                // In winter the grass has died back and the soil shows through in patches.
                let thin = 1.0 - grass_len(params.season.x);
                if (thin > 0.0) {
                    w *= 1.0 - 0.75 * thin * smoothstep(0.38, 0.62, 0.6 * vnoise(wbase, wlocal, 40) + 0.4 * vnoise(wbase, wlocal, 11));
                }
                // Away from a border the weight is exactly 0 or 1 and the other
                // ground's colour would not show: it is only worked out on the border.
                if (mat == 1u || mat == 19u) {
                    if (w < 1.0) {
                        alb = mix(mesh_albedo(2u, ring, sp, n, g1.w), alb, w);
                    }
                    if (w < 0.5) {
                        dmat = 2u;   // soil showing through the turf has the soil's relief
                    }
                } else if (mat == 3u || mat == 4u) {
                    // Rock: the turf does not end on it at a line. A rim of
                    // soil lies on the rock first, its edge ragged, and the
                    // grass starts on that. (Every triangle with a corner on
                    // rock and one on grass is a rock triangle: see `compact`
                    // in chunk.rs. Where it meets a grass triangle the
                    // weight is at least 0.25 and it shows what that one does.)
                    // (The rim's edge is crisp too, and stops short of plain rock.)
                    if (graw > 0.0) {
                        var cover = mesh_albedo(2u, ring, sp, n, g1.w);
                        if (w > 0.0) {
                            cover = mix(cover, mesh_albedo(1u, ring, sp, n, g1.w), w);
                        }
                        let rim = smoothstep(0.04 - half * 0.2, 0.04 + half * 0.2, graw + ((vnoise(wbase, wlocal, 9) - 0.5) * 0.06 + ragged * 0.07) * smoothstep(0.0, 0.03, graw));
                        alb = mix(alb, cover, rim);
                        if (rim > 0.5) {
                            dmat = select(2u, 1u, w >= 0.5);
                        }
                    }
                } else if (w > 0.0) {
                    alb = mix(alb, mesh_albedo(1u, ring, sp, n, g1.w), w);
                    if (w >= 0.5) {
                        dmat = 1u;
                    }
                }
                if (dmat != mat) {
                    ns = bumped(dmat, ring, pos, n, g1.w);
                }
                grassy = w;
            }
            if (feat(F_PARALLAX_GRASS) && grassy > 0.5 && mat != 19u && px_cm < 1.3) {
                // Blades, fading out before they get smaller than a pixel
                // (and as the grass dies back in winter).
                let blades = grass_blades(wbase, wlocal, n, rd);
                alb *= mix(vec3<f32>(1.0), blades / 0.82, (1.0 - smoothstep(0.65, 1.3, px_cm)) * smoothstep(0.5, 0.8, grassy) * smoothstep(0.1, 0.6, grass_len(params.season.x)));
            }
            let wcm = wbase + vec3<i32>(floor(wlocal));
            let flowers = flower_time(params.season.x);
            if (flowers > 0.0 && px_cm < 5.0 && (grassy > 0.5 || (mat == 10u && gw > 2.5))) {
                // Spring: small flowers in the meadow, in drifts. One to an
                // 8 cm square at most; on the blades, toward their tips.
                let fh = hash_cell(vec3<i32>(wcm.x >> 3u, 3, wcm.z >> 3u));
                let drift = smoothstep(0.40, 0.56, 0.6 * vnoise(wbase, wlocal, 500) + 0.4 * vnoise(wbase, wlocal, 130));
                let at = (vec2<f32>(wcm.xz & vec2<i32>(7)) + fract(wlocal.xz)) / 8.0 - 0.5;
                if (f32(fh & 255u) / 255.0 < 0.22 * drift * flowers && dot(at, at) < 0.10) {
                    let pick = (fh >> 8u) % 4u;
                    var fcol = vec3<f32>(0.90, 0.72, 0.08);
                    if (pick == 1u) { fcol = vec3<f32>(0.88, 0.88, 0.82); } else if (pick == 2u) { fcol = vec3<f32>(0.42, 0.24, 0.72); } else if (pick == 3u) { fcol = vec3<f32>(0.82, 0.32, 0.52); }
                    alb = mix(alb, fcol, 1.0 - smoothstep(2.5, 5.0, px_cm));
                }
            }
            let fall = leaf_fall(params.season.x);
            // (The litter of a wood floor has last year's leaves on it all year.)
            let old = select(0.0, 0.55, mat == 20u);
            if ((fall > 0.0 || old > 0.0) && n.y > 0.45 && (mat <= 3u || mat == 5u || mat == 10u || mat == 12u || mat == 20u)) {
                // Autumn: the fallen leaves. Thick under the broadleaf crowns
                // (the mesh says where those are: bits 14 and 15, see
                // `mark_canopy` in chunk.rs), a scattering in the open.
                let under = max(f32((info >> 14u) & 3u) / 3.0, select(0.0, 0.5, mat == 20u));
                // They do not lie evenly: the wind heaps them in drifts and
                // clumps, they slide off what slopes, and blow off stone.
                // (Evenly, a boulder under a crown was dotted all over with
                // leaves of one size at one spacing.)
                let heap = clamp(0.5 + 1.1 * (vnoise(wbase, wlocal, 55) - 0.5) + 0.7 * (vnoise(wbase, wlocal, 17) - 0.5), 0.0, 1.0);
                let lie = mix(0.25, 1.0, heap) * smoothstep(0.45, 0.85, n.y) * select(1.0, 0.85, mat == 3u || mat == 4u);
                // (They lie on the grass as well: its blades are coloured like the ground under them.)
                let density = fall * mix(0.08, 0.95, under) * lie;
                // How much of the ground two layers of leaves that thick hide.
                let lying = max(density, old * mix(0.6, 1.0, heap));
                let hidden = 1.0 - (1.0 - lying * 0.62) * (1.0 - lying * 0.62);
                let near = 1.0 - smoothstep(1.2, 3.5, px_cm);
                // Far off, where single leaves are not drawn, the layer is a colour
                // of its own (older, darker leaves and humus) as far as it hides the
                // ground. Up close, between the leaves drawn, it is the ground as it
                // is. (With that colour there too, as far as the leaves hid the
                // ground, it painted over the ground's grain where they lay thick
                // and not where they lay thin: smooth patches and grainy ones.)
                let humus = mix(vec3<f32>(0.19, 0.125, 0.075), leaf_carpet_mean(), density / max(lying, 1e-3));
                let between = mix(alb, humus, hidden * (1.0 - near));
                var carpet = between;
                var on_leaf = 0.0;
                if (near > 0.0) {
                    // (Whose leaves: bits 11 and 13, see `mark_canopy` in chunk.rs.)
                    let whose = ((info >> 11u) & 1u) | (((info >> 13u) & 1u) << 1u);
                    let leaf = leaf_carpet(wcm.xz, fract(wlocal.xz), density, old * mix(0.6, 1.0, heap), whose);
                    on_leaf = leaf.w;
                    carpet = mix(carpet, select(between * leaf.rgb, leaf.rgb, leaf.w > 0.5), near);
                }
                // Grass stands up through the leaves: its blades show them at the foot only.
                let on = select(1.0, 1.0 - 0.85 * smoothstep(0.15, 0.7, clamp(gw - 2.0, 0.0, 1.0)), mat == 10u);
                alb = mix(alb, carpet, on);
                if (mat != 10u) {
                    // A leaf lying on the ground has not the ground's relief nor its
                    // grain; between the leaves the ground keeps its own, untouched.
                    // (Smoothed by region, as far as the leaves hid the ground, it
                    // changed in steps where the crowns' cover does, a third at a
                    // time (see `mark_canopy`), with leaves on both sides of each
                    // step; and where they hid more than half the grain was the
                    // litter's, crumbs and pits at full strength: on a boulder it
                    // looked like soil, on the floor of a wood in a low sun it
                    // drowned the leaves.)
                    leaf_smooth = on_leaf * 0.9 * near;
                    ns = normalize(mix(ns, n, leaf_smooth));
                    // A leaf has its own lean and curl (see `leaf_tilt`).
                    ns = normalize(ns + vec3<f32>(leaf_tilt.x, 0.0, leaf_tilt.y) * on_leaf * near);
                }
            }
        }
        let L = light_for(gid.xy, g1.xyz, n, g1.w, select(0.0, 12.0, mat == 10u || mat == 1u));
        let v = -rd;
        let wxz = cam_xz() + g1.xz;                  // world position (cm)
        let above = g1.y - params.sun_dir.w;         // height above the water line (cm)
        // The same for what is wet by a lake or under one; far above, for what is not a lake's.
        let shore = select(1e5, above, by_lake(info));
        // ---- What the weather has left on it: snow, frost, rain.
        var snowy = 0.0;
        // Only where it can fall: a ray from the point up into the weather
        // says how much of it arrives (none under a roof, part
        // of it under a tree). Crowns are not asked: snow lies on their tops.
        let rained = select(open_seen, 1.0, foliage);
        if (params.mode == 0u && mat != 21u && mat != 6u && shore > 0.0) {
            let wb = r.origin * (64 * i32(r.cell));
            let wl = pos * r.cell;
            // Less under cover, and none where only a ray in ten finds the
            // sky: with 70 cm lying outside, that tenth was enough to
            // whiten the floor under every window of the house.
            let lying = snow_depth(above) * rained * smoothstep(0.1, 0.5, rained);   // cm at this height
            if (lying > 0.0) {
                // Snow settles on what faces up. How much has to fall before
                // a spot is white differs from spot to spot: first a
                // dusting in patches, then all of it; last on steep faces
                // and under trees. The edge of a patch is crisp.
                var need = 0.4 + 2.6 * vnoise(wb, wl, 43) + 1.4 * vnoise(wb, wl, 9);
                var faces_up = smoothstep(0.30, 0.75, n.y);
                if (foliage) {
                    // On a crown it lies on the top of every bough: by the
                    // leaves' own patches, and more where they face the sky.
                    need = 1.0 + 3.5 * vnoise(wb, wl, 30) + 4.0 * (1.0 - smoothstep(0.1, 0.9, n.y));
                    faces_up = smoothstep(-0.1, 0.5, n.y);
                } else {
                    need += (1.0 - n.y) * 14.0 + f32((info >> 14u) & 3u) * 0.7;
                }
                // Lying = depth outside x `cover` (what the ray up says gets
                // here), so the test is `cover` against need / depth. Where much
                // snow lies that is a narrow range of `cover`: with 30 cm, from
                // no snow to all of it between 0.09 and 0.23. And `cover` is
                // noisy, each ray all or nothing, so it wobbles by some
                // hundredths from pixel to pixel and frame to frame: under a
                // tree whether the snow lay was decided pixel by pixel, grain
                // standing still, a smear moving, a flicker always (`rained`
                // held at one value, there was none). So under cover the
                // thresholds are spread over 0.25 of `cover` at least, round
                // the same middle, and the edge over 0.07: the patches are the
                // same (`need`), and as much lies, but the wobble moves an
                // edge a little instead of deciding it.
                let depth = max(snow_depth(above), 0.01);
                // (`open_soft`: `rained` smoothed, see `open_prefilter`.)
                let cover = open_soft * smoothstep(0.1, 0.5, open_soft);
                let mid = 2.4 / depth;
                let t = max(mid + (need / depth - mid) * max(1.0, 0.25 * depth / 4.0), 0.015);
                snowy = select(smoothstep(t, t + max(0.8 / depth, 0.07), cover), smoothstep(need, need + 0.8, lying), foliage) * faces_up;
                if (mat == 10u) {
                    // A blade stands out of thin snow (deep snow buries it: see mesh.wgsl).
                    snowy *= 1.0 - 0.8 * clamp(gw - 2.0, 0.0, 1.0) * (1.0 - smoothstep(4.0, 12.0, lying));
                }
            }
            let cold = temp_at(above);
            // Hoar frost in the cold, where no snow lies: a pale bloom on grass, leaves and ground.
            let frost = smoothstep(-0.5, -5.0, cold) * (1.0 - snowy) * smoothstep(0.1, 0.7, n.y) * (0.35 + 0.65 * vnoise(wb, wl, 21));
            alb = mix(alb, vec3<f32>(0.78, 0.84, 0.90), frost * 0.42);
            if (snowy > 0.0) {
                // (A little blue in the hollows of its surface, so that it is not one flat white.)
                let snow_c = vec3<f32>(0.90, 0.93, 0.98) * (0.93 + 0.07 * vnoise(wb, wl, 60));
                alb = mix(alb, snow_c, snowy * select(1.0, 0.9, foliage));
                ns = normalize(mix(ns, n, snowy * 0.8));
                grassy *= 1.0 - snowy;
                if (snowy > 0.5 && !foliage) {
                    dmat = 6u;
                }
            }
            // Rain: wet things are darker and shine.
            let wet = params.wx1.y * smoothstep(-1.0, 1.0, cold) * (1.0 - snowy) * rained;
            if (wet > 0.0) {
                alb *= 1.0 - select(0.22, 0.38, mat <= 5u || mat == 19u || mat == 20u) * wet;
            }
        }
        var rough = roughness(dmat);
        if (params.wx1.y > 0.0 && snowy < 1.0 && shore > 0.0) {
            rough = mix(rough, 0.32, params.wx1.y * smoothstep(-1.0, 1.0, temp_at(above)) * (1.0 - snowy) * 0.75 * rained);
        }
        if (foliage && ((info >> 9u) & 1u) == 0u) {
            rough = 0.95;   // a mass of leaves has no sheen of its own (it looked like plastic)
        }
        var rc = recipe(dmat, tn);
        rc.relief *= 1.0 - 0.8 * leaf_smooth;
        rc.tone *= 1.0 - 0.8 * leaf_smooth;
        rc.pit *= 1.0 - leaf_smooth;
        if (dmat == 2u) {
            // Soil is cloddy here and trodden smooth there: evenly crumbed
            // all over, it looked like a printed pattern.
            let clods = vnoise(r.origin * (64 * i32(r.cell)), pos * r.cell, 85);
            rc.relief *= 0.35 + 1.3 * clods;
            rc.tone *= 0.5 + clods;
        }
        if (feat(F_DETAIL) && rc.tex != 0u && g1.w < 6000.0) {
            // Finer than the voxels (see `recipe`): the low spots are darker
            // and duller, the high spots lighter and a little polished, and
            // the slope of the detail tilts the normal so the sun picks out
            // every grain.
            let px_cm = g1.w * 2.0 * params.cam_fwd.w / f32(params.height);
            // (A piece on its way down has it where it grew, and turned as the
            // piece is: the bark's furrows run along the trunk as it falls.)
            var d = surface_detail(rc, ring, tpos, px_cm / sqrt(max(dot(n, v), 0.08)));
            if (posed) {
                d = vec4<f32>(body_turn(bp, d.xyz), d.w);
            }
            let tilt = d.xyz - n * dot(d.xyz, n);
            ns = normalize(ns - tilt * rc.relief);
            alb *= (1.0 - rc.tone * 0.5 + rc.tone * d.w) * mix(1.0 - rc.pit, 1.0, smoothstep(0.12, 0.38, d.w));
            rough = clamp(rough + (0.5 - d.w) * rc.gloss, 0.25, 0.95);
        }
        var sun_gain = cloud_shadow(wxz, above);     // moving cloud shadows
        let clouded = sun_gain;
        if (grassy > 0.5) {
            // Wind: gusts cross the grass as bands of lighter, shinier blades.
            let gust = vnoise2(wxz / 900.0 + vec2<f32>(0.45, 0.18) * params.prev_right.w);
            let near = wind_near(g1.w);
            alb *= 1.0 + (0.18 * gust - 0.08) * near;
            rough = mix(rough, 0.55, gust * gust * near);
        }
        // Wet band along the shore: darker and glossy.
        let wet = (1.0 - smoothstep(3.0, 28.0, shore)) * step(-1.0, shore);
        alb *= 1.0 - 0.45 * wet;
        rough = mix(rough, 0.22, wet);
        if (shore < 0.0) {
            sun_gain *= 0.55 + 1.9 * caustics(wxz) * exp(shore / 160.0);
        }
        // Sun: diffuse + highlight, both using the detailed normal.
        let lit = max(L.w, 0.0);
        // (Through the clouds: without that, foam glared white under a rain sky.)
        sun_seen = lit * clouded;
        var direct = (alb * max(dot(ns, sun), 0.0) + vec3<f32>(sun_specular(ns, v, sun, rough))) * sun_c * lit * sun_gain;
        if (foliage) {
            // Sunlight coming through the leaves on the shaded side: a warm
            // yellow-green glow, strongest when you look toward the sun.
            let toward = max(dot(rd, sun), 0.0);
            direct += alb * vec3<f32>(1.35, 1.30, 0.45) * sun_c * max(-L.w, 0.0) * sun_gain * 0.30 * (0.4 + 0.6 * toward * toward);
        }
        if (mat == 5u || mat == 6u || snowy > 0.6) {
            // Sand and snow: single grains flash when they line up with the sun.
            let grain = hash_cell(vec3<i32>(floor(pos * r.cell * 0.7)));
            if ((grain & 255u) > 251u) {
                direct += sun_c * lit * sun_gain * 2.5 * pow(max(dot(reflect(rd, ns), sun), 0.0), 24.0);
            }
        }
        // Lamp: like the sun, shaded here with the detailed normal.
        if (lamp_seen > 0.0) {
            // The lamp hangs on a wall and rakes across it; at that angle the
            // full relief turns into harsh speckle, so it is taken at half strength.
            direct += alb * lamp_radiance(params.lamp.xyz - g1.xyz, normalize(mix(n, ns, 0.5))) * lamp_seen;
        }
        var ao = 1.0;
        if (feat(F_CONTACT)) {
            ao = contact_ao(gid.xy, g1.xyz, n, g1.w);
        }
        // Sky sheen at grazing angles, dimmed where little bounce light arrives (crevices, interiors).
        let open = clamp(lum(L.rgb) / (lum(sky_up) + 1e-3), 0.0, 1.0);
        let fres = (0.04 + 0.96 * pow(1.0 - max(dot(ns, v), 0.0), 5.0)) * (1.0 - rough) * (1.0 - rough);
        var sheen = sky(reflect(rd, ns), false) * fres * open;
        if (feat(F_REFLECT) && is_glossy(info, above)) {
            // Glossy: the traced mirror image replaces the plain sky sheen.
            let gloss = select(wet, 1.0, mat == 17u);
            sheen = mix(sheen, refl * (0.05 + 0.95 * pow(1.0 - max(dot(ns, v), 0.0), 4.0)) * 0.9, gloss);
        }
        // Inside a crown the voxel rays see almost no light; real leaves pass some on.
        let inner = select(vec3<f32>(0.0), alb * sky_up * 0.16, foliage);
        c = direct * mix(1.0, ao, 0.5) + (alb * L.rgb + sheen) * ao + inner + emission(mat);
        if (params.wx1.w > 0.0) {
            // Lightning: for an instant everything is lit from where it struck,
            // without shadows (it is too brief for them to be missed).
            let to = normalize(vec3<f32>(params.wx4.x, 40000.0, params.wx4.z) - g1.xyz);
            let near = 1.0 / (1.0 + dot(params.wx4.xz, params.wx4.xz) / 4.0e10);
            c += alb * vec3<f32>(2.6, 2.9, 4.2) * params.wx1.w * (0.3 + 0.7 * max(dot(n, to), 0.0)) * (0.25 + 0.75 * near) * ao;
        }
    }

    // Water: see through it to the bed (tinted with depth), mirror on top,
    // more mirror-like at grazing angles (Fresnel).
    // (With the eye in the lake there is no surface in front: see `dived` below.)
    let dived = params.sky4.w > 0.5 && params.sun_dir.w > 0.0;
    let tw = select(water_t(gid.xy, rd, g1.w), -1.0, dived);
    let flow = water_flow;
    let tilt = water_slope;
    if (tw > 0.0) {
        var depth = select(g1.w - tw, 1.0e5, g1.w <= 0.0);
        // Running water (voxels, flow.rs) is tinted as if 45 cm deeper than it is:
        // a film of a centimetre or two could not be seen at all otherwise. And at its
        // edge it thins out to nothing over its last 5 cm of depth, so that it meets
        // the ground in a soft line and not along the edges of its mesh.
        var shore = 1.0;
        if (flow.x > 0.5) {
            shore = smoothstep(0.0, 5.0, depth);
            depth += 45.0;
        }
        let through = exp(-depth * vec3<f32>(0.0110, 0.0042, 0.0034));
        let murk = vec3<f32>(0.015, 0.085, 0.10) * (sun_c * max(sun.y, 0.0) * 0.35 + sky_up * 0.6);
        let bed = select(c, vec3<f32>(0.0), g1.w <= 0.0);
        let under = bed * through + murk * (vec3<f32>(1.0) - through);
        var nw = water_normal(params.rings[0].cam + rd * (tw / params.rings[0].cell), tw);
        // ---- A river: its ripples run with the water, and it foams where it is fast for its depth.
        var white = 0.0;
        var relief = 1.0;
        var matt = 0.0;
        // How much a rapid or a fall it is, whatever the moment: for its ice.
        var rapid = 0.0;
        // Running water frozen (see flow.rs: the simulation stands still then): 0 to 1.
        let stream_ice = smoothstep(0.14, 0.18, params.wx1.z);
        if (flow.x > 0.5) {
            let speed = length(flow.yz);
            let down = flow.yz / max(speed, 1.0);
            // Anything carried along by the flow is drawn twice, each copy
            // carried for `STREAM_BEAT` seconds and then put back, half a
            // beat apart, and the two are cross-faded: so it moves with the
            // water for ever without being pulled out of shape.
            // (Everywhere at the same moment. Each place at its own time, by noise, was tried:
            // where that time changes from place to place the copies are carried by unlike
            // amounts, and the foam was squeezed into thin lines like a map's contours.)
            let w = cam_xz() + rd.xz * tw;
            let beat = fract(vec2<f32>(params.prev_right.w / STREAM_BEAT) + vec2<f32>(0.0, 0.5));
            let lin = 1.0 - abs(2.0 * beat - 1.0);
            let share = lin;
            // (For the foam the two copies are weighed so that their mix keeps the contrast
            // of one: two unlike patterns, half and half, make a flatter one, and the whole
            // stream was seen to beat, paler every 0.7 s.)
            let even = lin / length(lin);
            let cell = params.rings[0].cell;
            let at = params.rings[0].cam + rd * (tw / cell);
            let c0 = flow.yz * ((beat.x - 0.5) * STREAM_BEAT) / cell;
            let c1 = flow.yz * ((beat.y - 0.5) * STREAM_BEAT) / cell;
            let n0 = water_normal(at - vec3<f32>(c0.x, 0.0, c0.y), tw);
            let n1 = water_normal(at - vec3<f32>(c1.x, 0.0, c1.y), tw);
            // (Rougher the faster it runs.)
            let rough = 1.0 + speed / 70.0;
            // (On the river's own slope, which in a fall is steep.)
            // (The two copies weighed as for the foam: half and half the ripples were flatter, and beat too.)
            // (The surface's own slope counts for less the shallower the water: at its very edge
            // the surface is bent down to meet the ground, and mirrored another part of the sky
            // than the stream beside it: a band along the shore with a hard inner edge.)
            // Far off nothing on the water moves: its ripples and the grain of its foam are
            // smaller than a pixel there, and moving they are a flicker, most of all down a
            // fall, whose pattern slides at 3 m a second. From 30 m to 38 m the ripples
            // flatten out and the foam's pattern comes to rest (where the generated river
            // takes over from the simulated one: `water_far`), and the pattern itself fades
            // out as a pixel grows from 4 cm of it to 9 (see below).
            let still = smoothstep(3000.0, 3800.0, tw);
            let px_cm = tw * 2.0 * params.cam_fwd.w / f32(params.height);
            nw = normalize(vec3<f32>((n0.xz * even.x + n1.xz * even.y) * rough * (1.0 - still) * (1.0 - stream_ice) - tilt * smoothstep(47.0, 65.0, depth), 1.0).xzy);
            // How deep it is straight down, and how fast for that depth (the
            // Froude number: above 1 the water shoots, breaks and turns white).
            let deep = max(depth * abs(rd.y), 2.0);
            let shooting = speed / sqrt(981.0 * deep);
            // Over a steep bed it falls: a waterfall is all white.
            // (A steep bed only if the water moves: still water against the side of a boulder is not a fall.)
            // (A fall's own speed is its pool's, which is slow: so the surface's slope counts whatever the speed.)
            // (The mesh says how much it falls at each of its corners (flow.rs): from the slope seen
            // in the picture, every step between two cells of water was a white triangle.)
            // (0 to 0.5: the surface, how white; above: the sheet of a fall, how far down it.)
            let falling = select(clamp(flow.w * 2.0, 0.0, 1.0), 1.0, flow.w > 0.5);
            // (How much it is the sheet of a fall, for the foam's pattern.)
            let sheet = clamp((flow.w - 0.75) * 4.0, 0.0, 1.0);
            // (Never quite all of it: at 1 the foam's own streaks are gone and a rapid is a
            // white sheet. And fast shallow water counts for little here: the water's depth
            // is that of cells of 16 cm, drawn at least half a cell deep, not the stream's.)
            // (And shallow water foams for its speed only from 5 cm deep, fully from 20 cm:
            // at the water's very edge, a film on the ground, the least speed counted as
            // shooting, and the shore was lined with foam. What the water itself says is
            // white, a rapid or a fall, is white whatever is under it: a fall hangs a hand
            // from the rock behind it.)
            let off_shore = smoothstep(50.0, 65.0, depth);
            let amount = clamp(falling * 0.82 + smoothstep(0.9, 2.6, shooting) * 0.3 * off_shore, 0.0, 0.88);
            // The foam's own pattern. What is wanted is what a photograph of white water
            // shows: mostly white, with an uneven grain in it.
            // It is the same pattern on the stream as in a fall (`froth`: the clouds' noise at
            // two sizes). In a fall it is fixed in space across the face and slides down it.
            // On the stream it is carried by the water (twice, half a beat apart, as above),
            // changing slowly as it goes, and that is all: not drawn out along the flow.
            // (Smeared along the flow, as a shutter left open would, it was bands.)
            // The pattern's mean, 0.58, is taken off before the two copies are mixed: their
            // weights add up to more in the middle of a beat than at its ends, and what was
            // left of the mean made all the foam swell and shrink with the beat.
            let high = cam_alt() + rd.y * tw;
            let now = params.prev_right.w;
            // It is carried the way the water goes but at one speed everywhere, 70 cm/s: by the
            // water's own speed, which doubles over a step and halves after it, the pattern
            // was squeezed along the stream wherever the water slowed, into bars across it.
            let carry = down * 70.0 * smoothstep(2.0, 12.0, speed);
            var run = 0.0;
            for (var j = 0; j < 2; j++) {
                let q = w - carry * ((beat[j] - 0.5) * STREAM_BEAT);
                run += (froth(vec3<f32>(q.x / 62.0, now * 0.12 + f32(j) * 0.5, q.y / 62.0)) - 0.58) * even[j];
            }
            let pf = vec3<f32>(w.x / 62.0, (high + now * 300.0) / 230.0, w.y / 62.0);
            var grain = mix(run, froth(pf) - 0.58, sheet);
            if (still > 0.0) {
                let at_rest = mix(froth(vec3<f32>(w.x / 62.0, 0.37, w.y / 62.0)), froth(vec3<f32>(w.x / 62.0, high / 230.0, w.y / 62.0)), sheet) - 0.58;
                grain = mix(grain, at_rest, still);
            }
            // (The pattern repeats every 62 cm and its grain is a few centimetres: from 9 cm to
            // a pixel, 55 m off in a picture 720 high, each pixel had a value unlike the next,
            // a chessboard of light and dark down a far fall, which changed places as the
            // camera shifted inside the pixel. Standing still did not cure that.)
            grain *= 1.0 - smoothstep(4.0, 9.0, px_cm);
            // All white where there is much foam, with the grain as light and shade in it;
            // streaks of white where there is less.
            relief = clamp(0.92 + grain * (0.9 + 1.3 * sheet), 0.5, 1.15);
            white = clamp(amount * 1.7 - 0.45 + grain * 1.6, 0.0, 1.0) * min(amount * 3.0, 1.0);
            // A fall is foam all through, not a mirror with foam on it: at least four fifths
            // white, and it mirrors nothing (see `fres` below). As a mirror, a sheet that
            // stands upright showed the sky and the far bank smeared down its strands, blue
            // and see-through from close by.
            white = max(white, sheet * 0.8);
            rapid = max(min(amount * 1.4, 1.0), sheet);
            // (And nothing from where the water begins to fall, not only where it is all sheet.
            // A fall comes into view and goes out of it over a second and a half (flow.rs),
            // and its edges are part fall: there it was still a mirror, as much as it was not
            // yet sheet, standing upright. Seen along the rock, where a mirror is at its
            // strongest, the fall had green and dark blotches in it: the trees and the far
            // bank, from an image traced for a surface that lies flat.)
            // (Nor where the surface itself stands steeper than 56 degrees, fully from 72,
            // whatever the water says of itself.)
            matt = max(smoothstep(0.5, 0.62, flow.w), smoothstep(1.5, 3.0, length(tilt)));
        }
        let fres = (0.02 + 0.98 * pow(1.0 - max(dot(-rd, nw), 0.0), 5.0)) * (1.0 - matt);
        // Ripples bend the mirror image. A wavelet tilted toward you shows
        // what a flat mirror shows further down the screen, one tilted
        // sideways what it shows to that side: so the flat image is looked
        // up a little off this pixel, by an amount set by the tilt.
        let focal = f32(params.height) / (2.0 * params.cam_fwd.w);
        let ahead = normalize(vec3<f32>(params.cam_fwd.x, 0.0, params.cam_fwd.z) + vec3<f32>(1e-5, 0.0, 0.0));
        let reach = 0.05 * f32(params.height);
        let shift = clamp(vec2<f32>(dot(nw, params.cam_right.xyz), -dot(nw, ahead)) * focal * 0.9, vec2<f32>(-reach), vec2<f32>(reach));
        let at = clamp(vec2<i32>(round(vec2<f32>(gid.xy) + shift)), vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
        var image = mirror_for(vec2<u32>(at));
        if (dot(image, vec3<f32>(1.0)) <= 0.0) {
            image = refl; // looked past the water's edge
        }
        // A thin bright line where water meets land.
        let edge = (1.0 - smoothstep(0.0, 6.0, depth)) * 0.25;
        var surface = mix(under, image, fres * shore) + vec3<f32>(edge) * sun_c * 0.3;
        if (white > 0.0) {
            // Foam is matt and white: lit by the sun and the sky like snow.
            // (By a sky paler than the one overhead: all of it, not only the zenith.)
            let ambient = mix(sky_up, vec3<f32>(dot(sky_up, vec3<f32>(0.3, 0.5, 0.2))), 0.55) * 1.25;
            let foam = (sun_c * sun_seen * (0.2 + 0.8 * max(sun.y, 0.0)) + ambient) * 0.85;
            surface = mix(surface, foam * relief, white);
        }
        surface = mix(bed, surface, shore);
        // (Running water freezes all at once, when the lake's shallows have: `stream_ice`.)
        if (params.wx1.z > 0.0 && (flow.x < 0.5 || stream_ice > 0.0)) {
            // Ice. The lake freezes from its shores in: the shallows first,
            // then further and further out, and last the deep middle. Thin
            // new ice is dark and you see the water through it; older ice
            // is pale, with cracks; snow lies on it once enough has fallen.
            let ice = params.wx1.z;
            let wb = params.rings[0].origin * (64 * i32(params.rings[0].cell));
            let wl = (params.rings[0].cam + rd * (tw / params.rings[0].cell)) * params.rings[0].cell;
            let deep = select(depth * max(-rd.y, 0.02), 1.0e5, g1.w <= 0.0);   // water under this spot, cm
            let reach = ice * ice * 900.0 / max(1.0 - ice, 0.004) * (0.7 + 0.6 * vnoise(wb, wl, 400));
            let edge_px = max(tw * 2.0 * params.cam_fwd.w / f32(params.height), 0.5);
            var frozen = 1.0 - smoothstep(reach - 3.0 * edge_px - 4.0, reach, deep + (vnoise(wb, wl, 60) - 0.5) * 30.0 * min(ice * 4.0, 1.0));
            var old = smoothstep(0.0, 0.6, (reach - deep) / max(reach, 1.0));   // how long this spot has been frozen
            if (flow.x > 0.5) {
                // A stream: ice over all of it, thinning out at its edge like the water; white
                // where it was a rapid or a fall.
                frozen = stream_ice * shore;
                old = mix(0.55, 1.0, rapid);
            }
            if (frozen > 0.0) {
                // Clear ice, dark with the water under it and a mirror at a low
                // angle; a few long cracks; snow over it in patches as it falls.
                // (It used to be pale all through, with curling lines where a
                // noise crossed its middle: it read as snow with scribbles on it.)
                let thick = mix(8.0, 55.0, old);                                // cm
                let ww = vec2<f32>(wb.xz) + wl.xz;
                // A crack goes down through the ice as a sheet, and the eye's
                // ray, bent as it enters, runs on under the surface: where it
                // meets a sheet lower down the crack shows again, paler the
                // deeper. That band beside each crack is what gives the ice
                // its thickness.
                let sin_r = length(rd.xz) / 1.31;
                let tan_r = sin_r / sqrt(max(1.0 - sin_r * sin_r, 0.05));
                // How far the nearest crack is, and how far on, the way the ray runs
                // under the surface, the next one stands: so how deep down the ray
                // meets its sheet (0: at the surface, 1: at the underside of the ice).
                // Worked out, not searched for in steps: the band is one, and fades
                // evenly. (Five steps down drew five bands.)
                let ck = ice_cracks(ww, normalize(rd.xz + vec2<f32>(1e-5, 0.0)));
                let down = ck.y / (tan_r * thick + 1e-3);
                let seen = (1.0 - smoothstep(8.0, 30.0, edge_px)) * smoothstep(0.15, 0.5, old);
                let crack = (1.0 - smoothstep(0.5, 1.0, ck.x / max(1.2, 0.8 * edge_px))) * seen;
                let sheet = pow(1.0 - clamp(down, 0.0, 1.0), 1.6) * seen;
                let light = sun_c * max(sun.y, 0.0) * cloud_shadow(cam_xz() + rd.xz * tw, 0.0) + sky_up * 0.95;
                let body = mix(vec3<f32>(0.06, 0.15, 0.21), vec3<f32>(0.20, 0.33, 0.42), old * (0.6 + 0.4 * vnoise(wb, wl, 310))) * light * 0.55;
                let see = mix(0.85, 0.5, old);   // how much of the water below shows through
                var ice_c = mix(body, under, see);
                ice_c = mix(ice_c, vec3<f32>(0.42, 0.62, 0.78) * light, sheet * 0.55);
                ice_c = mix(ice_c, vec3<f32>(0.80, 0.90, 0.96) * light, crack * 0.85);
                // Snow: the wind sweeps the ice, and leaves it lying in a few
                // drifts only. While it snows it covers the ice as it covers
                // the ground. And it is the ground's snow: where it lies is
                // settled the same way (`need`: a dusting in patches at a
                // drift's rim, all of it inside), and it has the same grain
                // and relief, the same sun on it, the same sparkle. (It was
                // one flat white lit from straight above: beside the snow
                // of the shore it looked painted on.)
                let snowing = params.wx0.y * (1.0 - smoothstep(-0.5, 1.5, params.wx1.x));
                let need = 0.4 + 2.6 * vnoise(wb, wl, 43) + 1.4 * vnoise(wb, wl, 9);
                let drift = 7.0 * smoothstep(0.60, 0.78, 0.6 * vnoise(wb, wl, 700) + 0.4 * vnoise(wb, wl, 150)) * smoothstep(1.0, 4.0, snow_depth(0.0));
                let lying = max(drift, snow_depth(0.0) * smoothstep(0.0, 0.4, snowing));   // cm
                let white = smoothstep(need, need + 0.8, lying) * smoothstep(0.0, 0.3, old);
                if (white > 0.0) {
                    let up = vec3<f32>(0.0, 1.0, 0.0);
                    let p0 = params.rings[0].cam + rd * (tw / params.rings[0].cell);
                    var sn = bumped(6u, 0u, p0, up, tw);
                    var snow_alb = vec3<f32>(0.90, 0.93, 0.98) * (0.93 + 0.07 * vnoise(wb, wl, 60));
                    var snow_rough = roughness(6u);
                    if (feat(F_DETAIL) && tw < 6000.0) {
                        let rc = recipe(6u, up);
                        let d = surface_detail(rc, 0u, p0, tw * 2.0 * params.cam_fwd.w / f32(params.height) / sqrt(max(-rd.y, 0.08)));
                        sn = normalize(sn - (d.xyz - up * d.y) * rc.relief);
                        snow_alb *= (1.0 - rc.tone * 0.5 + rc.tone * d.w) * mix(1.0 - rc.pit, 1.0, smoothstep(0.12, 0.38, d.w));
                        snow_rough = clamp(snow_rough + (0.5 - d.w) * rc.gloss, 0.25, 0.95);
                    }
                    // The shadows of the shore: the bed's own, where the water is
                    // shallow and the bed lies right under the ice. (The ice has
                    // none of its own: it is not in the picture the light is worked
                    // out for.) Further out, the clouds' only.
                    let clouds = cloud_shadow(cam_xz() + rd.xz * tw, 0.0);
                    let sun_here = mix(clouds, sun_seen, 1.0 - smoothstep(40.0, 200.0, depth));
                    var snow_c = (snow_alb * max(dot(sn, sun), 0.0) + vec3<f32>(sun_specular(sn, -rd, sun, snow_rough))) * sun_c * sun_here;
                    let grain = hash_cell(vec3<i32>(i32(floor(wl.x * 0.7)), 0, i32(floor(wl.z * 0.7))) + wb);
                    if ((grain & 255u) > 251u) {
                        snow_c += sun_c * sun_here * 2.5 * pow(max(dot(reflect(rd, sn), sun), 0.0), 24.0);
                    }
                    let snow_fres = (0.04 + 0.96 * pow(1.0 - max(dot(sn, -rd), 0.0), 5.0)) * (1.0 - snow_rough) * (1.0 - snow_rough);
                    snow_c += snow_alb * sky_up * SNOW_SKY + sky(reflect(rd, sn), false) * snow_fres;
                    ice_c = mix(ice_c, snow_c, white);
                }
                ice_c = mix(ice_c, vec3<f32>(0.82, 0.90, 0.95) * light, rapid * select(0.0, 0.85, flow.x > 0.5) * (1.0 - white));
                // A mirror at a low angle; none under snow.
                let fres_ice = (0.03 + 0.97 * pow(1.0 - max(-rd.y, 0.0), 5.0)) * (1.0 - white) * (1.0 - 0.6 * crack) * 0.85;
                let flat = mirror_for(gid.xy);
                let frozen_c = mix(ice_c, select(flat, refl, dot(flat, vec3<f32>(1.0)) <= 0.0), fres_ice);
                surface = mix(surface, frozen_c, frozen);
            }
        }
        c = fogged(surface, rd, tw);
    } else if (g1.w > 0.0) {
        c = fogged(c, rd, g1.w);
    }
    // The clouds, over the sky and over whatever stands in or behind them
    // (as far as that thing, so a peak in the cloud fades into it and is
    // not cut off). They take on the blue of distance like anything else.
    let seen_to = select(select(g1.w, tw, tw > 0.0), 1.0e9, g1.w <= 0.0 && tw <= 0.0);
    let jit = pixel_jitter(gid.xy);
    let cl = clouds(cam_xz(), cam_alt(), rd, seen_to, 40, jit);
    if (cl.a < 1.0) {
        let own = fogged(cl.rgb / (1.0 - cl.a), rd, cloud_dist) * (1.0 - cl.a);
        c = c * cl.a + own;
    }
    if (params.wx5.z > 0.01) {
        c += sun_rays(rd, seen_to, jit);
    }

    if (dived) {
        // The eye is in the lake. Everything is seen through water, which
        // takes the red out of it within a metre or two and hides it in its
        // own colour within some ten; what lies deep was lit through the
        // water above it, too. Looking up there is the surface from below,
        // and the world above through it, which the display pass bends by
        // the ripples.
        let wy = params.sun_dir.w;                                  // the surface, cm above the eye
        let ts = select(-1.0, wy / max(rd.y, 1e-4), rd.y > 1e-4);    // to the surface along this ray
        let fade = vec3<f32>(0.0110, 0.0042, 0.0034);               // as from above: see `through`
        let murk = vec3<f32>(0.015, 0.085, 0.10) * (sun_c * max(sun.y, 0.0) * 0.35 + sky_up * 0.6) * exp(-wy * fade * 0.25) * 2.2;
        var path = 1.0e5;
        if (g1.w > 0.0 && (ts < 0.0 || g1.w < ts)) {
            let below = max(wy - rd.y * g1.w, 0.0);
            c *= exp(-below * fade * 0.33);
            path = g1.w;
        } else if (ts > 0.0) {
            let nw = water_normal(params.rings[0].cam + rd * (ts / params.rings[0].cell), ts);
            // All of the world above shows through it, a little dimmer the
            // lower the angle, and its ripples catch the sun's light or turn
            // from it. (Real water shows it only inside a cone 97 degrees
            // wide and is a dark mirror outside: drawn so, with the picture
            // itself not squeezed into the cone, it was a bright patch in a
            // dark field, and read as a lamp, not as a surface.)
            let low = 1.0 - smoothstep(0.1, 0.7, rd.y);
            let glint = clamp(1.0 + 1.5 * dot(nw.xz, normalize(sun.xz + vec2<f32>(1e-4, 0.0))), 0.85, 1.2);
            c = mix(c * glint, murk, 0.25 * low);
            path = ts;
        } else {
            c = murk;
        }
        // (A third of what the water takes from above, where it is looked
        // into at a slant through its mirror: at the full rate nothing was
        // left of a boulder 5 m off, and a swimmer saw only fog.)
        let through = exp(-min(path, 1.0e5) * fade * 0.33);
        c = c * through + murk * (vec3<f32>(1.0) - through);
    }
    if (any(c != c)) {
        c = vec3<f32>(0.0);
    }
    if (feat(F_SHOW_SKIP)) {
        let ld = light_dims();
        let q = min(gid.xy / light_scale(), ld - vec2<u32>(1u));
        let j = (q.y * ld.x + q.x) * HS;
        if (hist_cur[j + 1u].w > 0.0) {
            c = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), hist_cur[j + 4u].z < -0.5) * (0.3 + dot(c, vec3<f32>(0.3)));
        }
    }
    // This frame's picture, before anti-aliasing: into the first scratch
    // section, which the blur no longer needs.
    work[i] = vec4<f32>(c, 1.0);
}

// The lake ice's cracks, at `w` (world cm): x, how far the nearest is (cm);
// y, how far on the next one stands going the way `dir` (cm). They are the
// borders between the plates the ice has broken into, one plate round each
// of a scatter of points, plates some 9 m by 19: so every crack runs straight, or
// nearly (the whole is bent a little), until it meets another, and none
// ends in the middle of the ice.
fn ice_cracks(w_in: vec2<f32>, dir_in: vec2<f32>) -> vec2<f32> {
    let bent = w_in + (vec2<f32>(vnoise2(w_in / 1300.0), vnoise2(w_in / 1300.0 + vec2<f32>(17.3, 5.1))) - 0.5) * 300.0;
    // (The plates are twice as long one way as the other: as wide as long,
    // they were a honeycomb.)
    let turn = vec2<f32>(0.825, 0.565);
    let w = vec2<f32>((turn.x * bent.x + turn.y * bent.y) * 0.5, turn.x * bent.y - turn.y * bent.x);
    let dir_s = vec2<f32>((turn.x * dir_in.x + turn.y * dir_in.y) * 0.5, turn.x * dir_in.y - turn.y * dir_in.x);
    let dir = dir_s / max(length(dir_s), 1e-4);
    let size = 950.0;
    let g = w / size;
    let ci = vec2<i32>(floor(g));
    let fr = g - floor(g);
    // The plate this point is in: the nearest of the points.
    var near = 1.0e9;
    var a = vec2<f32>(0.0);
    for (var k = 0; k < 9; k++) {
        let o = vec2<i32>(k % 3 - 1, k / 3 - 1);
        let h = hash_cell(vec3<i32>(ci.x + o.x, 57, ci.y + o.y));
        let site = vec2<f32>(o) + 0.04 + 0.92 * vec2<f32>(f32(h & 1023u), f32((h >> 10u) & 1023u)) / 1023.0 - fr;
        let d = dot(site, site);
        if (d < near) {
            near = d;
            a = site;
        }
    }
    // Its borders: half way to each of the others.
    var edge = 1.0e9;
    var ahead = 1.0e9;
    for (var k = 0; k < 25; k++) {
        let o = vec2<i32>(k % 5 - 2, k / 5 - 2);
        let h = hash_cell(vec3<i32>(ci.x + o.x, 57, ci.y + o.y));
        let b = vec2<f32>(o) + 0.04 + 0.92 * vec2<f32>(f32(h & 1023u), f32((h >> 10u) & 1023u)) / 1023.0 - fr;
        let ab = b - a;
        if (dot(ab, ab) > 1e-4) {
            let n = normalize(ab);
            let d = dot((a + b) * 0.5, n);
            // (Back to true centimetres from the squeezed ones.)
            edge = min(edge, d / length(vec2<f32>(n.x * 0.5, n.y)));
            let v = dot(dir, n);
            if (v > 1e-3) {
                ahead = min(ahead, d / v / max(length(dir_s), 1e-4));
            }
        }
    }
    return vec2<f32>(edge, ahead) * size;
}

// ------------------------------------------- pass 4: anti-aliasing ---
// Foam and spray: the clouds' noise at p, two sizes of it. About 0.2 to 1.
fn froth(p: vec3<f32>) -> f32 {
    let s = textureSampleLevel(cloud_tex, detail_samp, p, 0.0);
    let fine = textureSampleLevel(cloud_tex, detail_samp, p * 3.7 + vec3<f32>(0.3, 0.6, 0.1), 0.0);
    return 0.55 * (1.0 - s.g) + 0.25 * s.a + 0.35 * (1.0 - fine.b);
}

// Temporal anti-aliasing. Every frame the camera looks through a slightly
// different point of each pixel (a sub-pixel shift set by main.rs), and each
// pixel is blended with what the same spot of the world showed last frame.
// Over a dozen frames an edge pixel settles on its true mix of foreground and
// background, and a tree three pixels wide stops flickering as it crosses
// pixel boundaries.

// Bright light is squeezed before blending, so that one very bright sample
// (the sun's glint) does not outweigh a dozen ordinary ones, and unsqueezed after.
fn squeeze(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + lum(c));
}
fn unsqueeze(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - lum(c), 1e-3);
}

fn frame_px(p: vec2<i32>) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
    return squeeze(work[u32(q.y) * params.width + u32(q.x)].rgb);
}

fn last_px(p: vec2<i32>) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
    return squeeze(work[image_base(1u) + u32(q.y) * params.width + u32(q.x)].rgb);
}

// Last frame's picture at a fractional pixel position, with a sharp
// (Catmull-Rom) filter: plain bilinear blending, repeated every frame while
// the camera moves, would blur the picture.
fn last_at(fp: vec2<f32>) -> vec3<f32> {
    let b = floor(fp);
    let f = fp - b;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let wx = array<f32, 4>(w0.x, w1.x, w2.x, w3.x);
    let wy = array<f32, 4>(w0.y, w1.y, w2.y, w3.y);
    var sum = vec3<f32>(0.0);
    for (var j = 0; j < 4; j++) {
        for (var k = 0; k < 4; k++) {
            sum += last_px(vec2<i32>(b) + vec2<i32>(k - 1, j - 1)) * wx[k] * wy[j];
        }
    }
    return max(sum, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8)
fn taa(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let i = gid.y * params.width + gid.x;
    let o = image_base(0u) + i;
    let now = work[i].rgb;
    if (params.samples > 0u) {
        // Time is paused and nothing moves: plain average of all frames so
        // far, for a clean still.
        let old = work[image_base(1u) + i].rgb;
        work[o] = vec4<f32>(mix(old, now, 1.0 / f32(params.samples + 1u)), 1.0);
        return;
    }
    if (!feat(F_TAA)) {
        work[o] = vec4<f32>(now, 1.0);
        return;
    }
    // Where was this spot of the world on screen last frame? Solid ground
    // and the water surface by their position, the sky by its direction.
    // Always measured from the centre of the pixel, not from the shifted
    // point this frame happened to sample: with a still camera each pixel
    // then blends with exactly itself.
    let g1 = geo_pos(gid.xy);
    let rd = centre_dir(gid.xy);
    let tw = select(water_t(gid.xy, rd, g1.w), -1.0, params.sky4.w > 0.5 && params.sun_dir.w > 0.0);
    var q = rd;
    var w_min = 0.05;
    if (tw > 0.0) {
        q = rd * tw + params.cam_delta.xyz;
        w_min = 1.0;
    } else if (g1.w > 0.0) {
        q = rd * g1.w + params.cam_delta.xyz;
        w_min = 1.0;
        // A piece on its way down: where this point of it was last frame.
        let info = textureLoad(gpos, vec2<i32>(gid.xy), 0).w;
        if (info >= 0.0 && body_of(u32(info)) != 0u) {
            q = body_was(body_of(u32(info)), rd * g1.w);
        }
    }
    let res = vec2<f32>(f32(params.width), f32(params.height));
    let w = dot(params.prev_fwd.xyz, q);
    let t = params.prev_fwd.w;
    let ndc = vec2<f32>(dot(params.prev_right.xyz, q) / (res.x / res.y * t * w), dot(params.prev_up.xyz, q) / (t * w));
    let fp = vec2<f32>((ndc.x * 0.5 + 0.5) * res.x, (0.5 - ndc.y * 0.5) * res.y) - 0.5;
    if (w <= w_min || any(fp < vec2<f32>(-0.5)) || any(fp > res - 0.5)) {
        work[o] = vec4<f32>(now, 1.0);   // it was off screen: nothing to blend with
        return;
    }
    let nearest = vec2<u32>(clamp(fp + 0.5, vec2<f32>(0.0), res - 1.0));
    if (work[image_base(1u) + nearest.y * params.width + nearest.x].w < 0.5) {
        work[o] = vec4<f32>(now, 1.0);   // the very first frame: there is no last picture yet
        return;
    }
    // Where a piece of a tree is falling, or was last frame, what was at that spot
    // last frame must be this same point. Without this check, the ground and the
    // trees behind a falling crown took their history from where its leaves had
    // just been (leaf against leaf, the colour clamp below lets it through), and
    // the crown left trails along its arc. The last frame's surfaces are in the
    // lighting's history, at its own resolution. (Only while anything falls: it is
    // two more reads a pixel.)
    if (anything_falling()) {
        let ld = light_dims();
        let lsf = f32(light_scale());
        let lp = vec2<u32>(clamp((fp + 0.5) / lsf, vec2<f32>(0.0), vec2<f32>(ld) - 1.0));
        let j = (lp.y * ld.x + lp.x) * HS;
        let e1 = hist_prev[j + 1u];
        let e2 = hist_prev[j + 2u];
        let here = textureLoad(gpos, vec2<i32>(gid.xy), 0).w;
        let moving_now = g1.w > 0.0 && here >= 0.0 && body_of(u32(here)) != 0u;
        let moving_then = e1.w > 0.0 && body_of(u32(e2.w)) != 0u;
        if ((moving_now || moving_then) && (e1.w <= 0.0 || g1.w <= 0.0 || length(e1.xyz - q) > 0.03 * g1.w + 25.0)) {
            work[o] = vec4<f32>(now, 1.0);
            return;
        }
    }
    // What this pixel and its eight neighbours show now bounds what it can
    // plausibly show: history outside that range belongs to something else
    // (a tree that moved off this spot) and is pulled back in.
    var mean = vec3<f32>(0.0);
    var sq = vec3<f32>(0.0);
    var lo = vec3<f32>(1e9);
    var hi = vec3<f32>(-1e9);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let v = frame_px(vec2<i32>(gid.xy) + vec2<i32>(dx, dy));
            mean += v;
            sq += v * v;
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    mean /= 9.0;
    let dev = sqrt(max(sq / 9.0 - mean * mean, vec3<f32>(0.0))) * TAA_RANGE;
    // While the camera moves the range is tight (within TAA_RANGE standard
    // deviations), which stops trails. Once it stands still nothing slides
    // across the screen any more, and the tight range does harm instead: a
    // far tree a pixel or two wide is caught differently by each frame's
    // sub-pixel shift, the range jumps about with it, and the pixel flickers
    // for ever. So standing still, anything between the darkest and the
    // brightest neighbour is accepted and the blend can settle.
    var low = lo;
    var high = hi;
    if (!camera_still()) {
        low = max(lo, mean - dev);
        high = min(hi, mean + dev);
    }
    // Even that range fails for leaves against the sky: in a frame whose
    // nine samples all miss the leaf, a history that was right is thrown out
    // at once and the pixel jumps. So standing still, history outside the
    // range is only pulled part of the way in each frame. One odd frame then
    // changes little, while colour that really is stale (a leaf the wind
    // moved, a hole just dug) is still gone within a quarter of a second.
    let kept = last_at(fp);
    var old = clamp(kept, low, high);
    // (Water moves, so it is left out of all this, but only as far as its
    // ripples go: from 15 m they fade, and beyond 45 m it lies still, see
    // `water_normal`. Taken as moving there too, the far water never
    // settled: a fifth of each new frame, each drawn a part of a pixel
    // aside, kept its mirror image wandering. Measured standing by the
    // lake, time held, in 4 px blocks just under the far shore: 9.4 of 255
    // between the least and the most in a second, the land above it 1.1;
    // now 1.65. And of the pixels of the shoreline itself 0.35 % jumped by
    // more than 6 and back from one frame to the next; now none.)
    let lively = select(0.0, 1.0 - smoothstep(1500.0, 4500.0, tw), tw > 0.0);
    if (camera_still()) {
        old = mix(kept, old, mix(TAA_PULL_STILL, 1.0, lively));
    }
    // Standing still, each new frame also counts for less: what differs
    // from frame to frame is then mostly the sub-pixel shift itself, and the
    // less of it gets through, the steadier fine detail is.
    // (Far water, while one walks, takes in the new frame as the land does:
    // with a fifth of it, its mirror image flickered more than what it
    // mirrors. Walking sideways by the lake, 5 cm a frame, pixels of the far
    // water jumping by more than 6 of 255 and back: 0.13 %, now 0.05 %; of
    // the land beyond, 0.09 %.)
    var share = mix(TAA_NEW, TAA_NEW_WATER, lively);
    if (camera_still() && lively < 1.0) {
        // Very little, and the same from the first frame: the picture one
        // stops on is the moving one, and it turns into the standing one
        // (sharper, each pixel the average of many frames) too slowly to be
        // seen doing it. The share used to start at 0.025 and come down to
        // 0.006 as 1/2, 1/3, 1/4 ... of the frames stood: the flicker went at
        // once, but the picture sharpened in the first half second, which
        // showed at every stop. Measured after a run, time held, fine detail
        // (4 px blocks against their 5 x 5 surroundings, of 255) 2.65 while
        // moving: 60 frames after the stop 3.08 before, 2.68 now; 300 frames
        // after, 3.23 and 2.87. Blocks changing by more than 4 from one frame
        // to the next, 20 to 40 frames after the stop: none, before and now.
        // (At 0.006 from the first frame: 2.77 and 3.14.) What changes while
        // one stands (the hour, a leaf the wind moved) still arrives, three
        // times slower than at 0.006; the range above is what clears stale
        // colour.
        share = mix(TAA_NEW_STILL, share, lively);
    }
    if (camera_still() && g1.w <= 0.0 && tw <= 0.0
        && geo_pos(min(gid.xy + vec2<u32>(2u, 0u), vec2<u32>(params.width - 1u, params.height - 1u))).w <= 0.0
        && geo_pos(min(gid.xy + vec2<u32>(0u, 2u), vec2<u32>(params.width - 1u, params.height - 1u))).w <= 0.0
        && geo_pos(vec2<u32>(max(gid.x, 2u) - 2u, gid.y)).w <= 0.0
        && geo_pos(vec2<u32>(gid.x, max(gid.y, 2u) - 2u)).w <= 0.0) {
        // Open sky, nothing but sky around: clouds drift across it, and the
        // long memory of a still camera would smear them (a low cloud in a
        // storm crosses 30 pixels in the three seconds it spans). The
        // moving camera's share does. Not for sky seen between leaves: that
        // is the case the long memory is for.
        share = TAA_NEW;
    }
    if (params.wx5.w > 0.0) {
        // Lightning: the whole picture changes from one frame to the next,
        // and should. For the flash and a quarter of a second after it the
        // new frame counts for half and old colour outside the range is
        // dropped at once: with the slow blend the flash came up late and
        // left a glow that took a second to fade.
        old = clamp(kept, low, high);
        share = max(share, 0.5);
    }
    work[o] = vec4<f32>(unsqueeze(mix(old, squeeze(now), share)), 1.0);
}
