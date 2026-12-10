// ---------------------------------------------------- pass 3: composite ---

// How much the new frame counts in the anti-aliased picture while the camera
// moves. Lower is steadier (thin leaves crossing pixels against the sky
// flicker less: at 0.1 twice as many pixels flipped back and forth as at
// 0.06, measured turning slowly with `--turn`), higher is crisper in motion.
const TAA_NEW: f32 = 0.075;
const TAA_NEW_STILL: f32 = 0.025;  // the same for solid things just after the camera stops (then less and less: see `taa`)
const TAA_NEW_FLOOR: f32 = 0.006;  // ...but never less than this, so that slow changes (the hour, the season) still arrive
const TAA_NEW_WATER: f32 = 0.2;
// Standing still, history outside its range goes this share of the way back
// in per frame. Kept small on purpose: for a pixel half on a dark leaf and
// half on bright sky, every frame whose samples all miss the sky finds the
// (right) history "too bright" and pulls it down; at 0.15 such pixels sank
// for a dozen frames and snapped back, over and over.
const TAA_PULL_STILL: f32 = 0.05;
const TAA_RANGE: f32 = 1.25; // history is kept within this many standard deviations of the pixel's surroundings

// How rough each material is: 1 = chalky, 0 = mirror.
fn roughness(m: u32) -> f32 {
    switch m {
        case 3u: { return 0.62; }            // stone
        case 4u: { return 0.50; }            // deepslate
        case 6u: { return 0.45; }            // snow
        case 7u: { return 0.15; }            // crystal
        case 12u: { return 0.55; }           // pebble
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

fn light_for(px: vec2<u32>, pos: vec3<f32>, n: vec3<f32>, dist: f32, slack: f32) -> vec4<f32> {
    let n_px = params.width * params.height;
    let s = light_scale();
    lamp_seen = 0.0;
    if (s == 1u) {
        lamp_seen = hist_cur[(px.y * params.width + px.x) * HS + 4u].w;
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
        any += v * bw;
        lamp_any += lv * bw;
        wa += bw;
        let w = bw * pow(max(dot(n, hist_cur[j * HS + 2u].xyz), 0.0), 8.0) * exp(-abs(dot(n, t1.xyz - pos)) / (0.01 * dist + 2.0 + slack));
        sum += v * w;
        lamp_sum += lv * w;
        ws += w;
    }
    if (ws > 1e-4) {
        lamp_seen = lamp_sum / ws;
        return sum / ws;
    }
    if (wa > 0.0) {
        lamp_seen = lamp_any / wa;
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
            wa += w;
        }
    }
    if (wa > 0.0) {
        lamp_seen = lamp_any / wa;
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
    if (g1.w <= 0.0) {
        c = sky(rd, true);
    } else {
        rd = g1.xyz / g1.w;
        let n = g2.xyz;
        let info = u32(g2.w);
        let mat = info & 0xffu;
        let ring = info >> 16u;
        let r = params.rings[ring];
        let pos = r.cam + g1.xyz / r.cell;
        var alb: vec3<f32>;
        var ns = n;
        var grassy = select(0.0, 1.0, mat == 1u);
        let foliage = mat == 14u || mat == 15u;
        if (params.mode == 1u) {
            alb = albedo(mat, r.origin * 64 + vec3<i32>(floor(pos - n * 0.5)), r.cell);
        } else {
            let sp = pos - n * 0.4;
            if (mat == 10u) {
                // A real blade: the meadow's colour here, dark at the root, light at the tip.
                let up = clamp(gw - 2.0, 0.0, 1.0);
                alb = mesh_albedo(1u, ring, sp, n, g1.w) * mix(vec3<f32>(0.40, 0.56, 0.30), vec3<f32>(1.30, 1.24, 0.85), up * up);
            } else {
                alb = mesh_albedo(mat, ring, sp, n, g1.w);
            }
            ns = bumped(mat, ring, pos, n, g1.w);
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
                    let leafv = clamp((vnoise(b0, pos * r0.cell, 12) - 0.5) * 2.2 + 0.5, 0.0, 1.0);
                    alb = season_leaf(alb, kind, tree_month(b0.xz, pos.xz * r0.cell), leafv);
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
                        let tone = 0.6 * vnoise(base0, pos * r0.cell, 48) + 0.4 * vnoise(base0, pos * r0.cell, 160);
                        alb *= 1.18 * select(select(1.0, 0.74, tone < 0.42), 1.26, tone > 0.56);
                    }
                } else {
                    // Sprigs in three flat tones, in patches, as painted.
                    let r0 = params.rings[ring];
                    let tone = vnoise(r0.origin * (64 * i32(r0.cell)), pos * r0.cell, 16);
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
                var w = smoothstep(0.30, 0.70, min(gw, 1.0) + (vnoise(wbase, wlocal, 16) - 0.5) * 0.7);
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
                } else if (w > 0.0) {
                    alb = mix(alb, mesh_albedo(1u, ring, sp, n, g1.w), w);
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
            if (fall > 0.0 && n.y > 0.45 && (mat <= 3u || mat == 5u || mat == 10u || mat == 12u || mat == 20u)) {
                // Autumn: the fallen leaves. Thick under the broadleaf crowns
                // (the mesh says where those are: bits 14 and 15, see
                // `mark_canopy` in chunk.rs), a scattering in the open.
                let under = max(f32((info >> 14u) & 3u) / 3.0, select(0.0, 0.5, mat == 20u));
                // (They lie on the grass as well: its blades are coloured like the ground under them.)
                let density = fall * mix(0.08, 0.95, under);
                // How much of the ground two layers of leaves that thick hide.
                let hidden = 1.0 - (1.0 - density * 0.62) * (1.0 - density * 0.62);
                let near = 1.0 - smoothstep(1.2, 3.5, px_cm);
                var carpet = mix(alb, leaf_carpet_mean(), hidden);
                if (near > 0.0) {
                    let leaf = leaf_carpet(wcm.xz, fract(wlocal.xz), density);
                    carpet = mix(carpet, select(alb * leaf.rgb, leaf.rgb, leaf.w > 0.5), near);
                }
                // Grass stands up through the leaves: its blades show them at the foot only.
                alb = mix(alb, carpet, select(1.0, 1.0 - 0.85 * smoothstep(0.15, 0.7, clamp(gw - 2.0, 0.0, 1.0)), mat == 10u));
            }
        }
        let L = light_for(gid.xy, g1.xyz, n, g1.w, select(0.0, 12.0, mat == 10u || mat == 1u));
        let v = -rd;
        let wxz = cam_xz() + g1.xz;                  // world position (cm)
        let above = g1.y - params.sun_dir.w;         // height above the water line (cm)
        var rough = roughness(mat);
        if (foliage && ((info >> 9u) & 1u) == 0u) {
            rough = 0.95;   // a mass of leaves has no sheen of its own (it looked like plastic)
        }
        let rc = recipe(mat, n);
        if (feat(F_DETAIL) && rc.tex != 0u && g1.w < 6000.0) {
            // Finer than the voxels (see `recipe`): the low spots are darker
            // and duller, the high spots lighter and a little polished, and
            // the slope of the detail tilts the normal so the sun picks out
            // every grain.
            let px_cm = g1.w * 2.0 * params.cam_fwd.w / f32(params.height);
            let d = surface_detail(rc, ring, pos, px_cm / sqrt(max(dot(n, v), 0.08)));
            let tilt = d.xyz - n * dot(d.xyz, n);
            ns = normalize(ns - tilt * rc.relief);
            alb *= (1.0 - rc.tone * 0.5 + rc.tone * d.w) * mix(1.0 - rc.pit, 1.0, smoothstep(0.12, 0.38, d.w));
            rough = clamp(rough + (0.5 - d.w) * rc.gloss, 0.25, 0.95);
        }
        var sun_gain = cloud_shadow(wxz);            // moving cloud shadows
        if (grassy > 0.5) {
            // Wind: gusts cross the grass as bands of lighter, shinier blades.
            let gust = vnoise2(wxz / 900.0 + vec2<f32>(0.45, 0.18) * params.prev_right.w);
            let near = wind_near(g1.w);
            alb *= 1.0 + (0.18 * gust - 0.08) * near;
            rough = mix(rough, 0.55, gust * gust * near);
        }
        // Wet band along the shore: darker and glossy.
        let wet = (1.0 - smoothstep(3.0, 28.0, above)) * step(-1.0, above);
        alb *= 1.0 - 0.45 * wet;
        rough = mix(rough, 0.22, wet);
        if (above < 0.0) {
            sun_gain *= 0.55 + 1.9 * caustics(wxz) * exp(above / 160.0);
        }
        // Sun: diffuse + highlight, both using the detailed normal.
        let lit = max(L.w, 0.0);
        var direct = (alb * max(dot(ns, sun), 0.0) + vec3<f32>(sun_specular(ns, v, sun, rough))) * sun_c * lit * sun_gain;
        if (foliage) {
            // Sunlight coming through the leaves on the shaded side: a warm
            // yellow-green glow, strongest when you look toward the sun.
            let toward = max(dot(rd, sun), 0.0);
            direct += alb * vec3<f32>(1.35, 1.30, 0.45) * sun_c * max(-L.w, 0.0) * sun_gain * 0.30 * (0.4 + 0.6 * toward * toward);
        }
        if (mat == 5u || mat == 6u) {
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
        if (feat(F_REFLECT) && is_glossy(mat, above)) {
            // Glossy: the traced mirror image replaces the plain sky sheen.
            let gloss = select(wet, 1.0, mat == 17u || mat == 7u);
            sheen = mix(sheen, refl * (0.05 + 0.95 * pow(1.0 - max(dot(ns, v), 0.0), 4.0)) * 0.9, gloss);
        }
        // Inside a crown the voxel rays see almost no light; real leaves pass some on.
        let inner = select(vec3<f32>(0.0), alb * sky_up * 0.16, foliage);
        c = direct * mix(1.0, ao, 0.5) + (alb * L.rgb + sheen) * ao + inner + emission(mat);
    }

    // Water: see through it to the bed (tinted with depth), mirror on top,
    // more mirror-like at grazing angles (Fresnel).
    let tw = water_t(rd, g1.w);
    if (tw > 0.0) {
        let depth = select(g1.w - tw, 1.0e5, g1.w <= 0.0);
        let through = exp(-depth * vec3<f32>(0.0110, 0.0042, 0.0034));
        let murk = vec3<f32>(0.015, 0.085, 0.10) * (sun_c * max(sun.y, 0.0) * 0.35 + sky_up * 0.6);
        let bed = select(c, vec3<f32>(0.0), g1.w <= 0.0);
        let under = bed * through + murk * (vec3<f32>(1.0) - through);
        let nw = water_normal(params.rings[0].cam + rd * (tw / params.rings[0].cell), tw);
        let fres = 0.02 + 0.98 * pow(1.0 - max(dot(-rd, nw), 0.0), 5.0);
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
        c = fogged(mix(under, image, fres) + vec3<f32>(edge) * sun_c * 0.3, rd, tw);
    } else if (g1.w > 0.0) {
        c = fogged(c, rd, g1.w);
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

// ------------------------------------------- pass 4: anti-aliasing ---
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
    let tw = water_t(rd, g1.w);
    var q = rd;
    var w_min = 0.05;
    if (tw > 0.0) {
        q = rd * tw + params.cam_delta.xyz;
        w_min = 1.0;
    } else if (g1.w > 0.0) {
        q = rd * g1.w + params.cam_delta.xyz;
        w_min = 1.0;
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
    if (camera_still() && tw <= 0.0) {
        old = mix(kept, old, TAA_PULL_STILL);
    }
    // Standing still, each new frame also counts for less: what differs
    // from frame to frame is then mostly the sub-pixel shift itself, and the
    // less of it gets through, the steadier fine detail is.
    var share = select(TAA_NEW, TAA_NEW_WATER, tw > 0.0);
    if (camera_still() && tw <= 0.0) {
        // And the longer it stands, the less: the picture becomes the plain
        // average of all the frames since it stopped (1/2, 1/3, 1/4 ...).
        // A fixed share never settles on a leaf against the sky: one frame
        // that catches the sky lifts the pixel, the next ones let it sink,
        // and it wanders for ever by a fifth of its brightness. (History is
        // 32 frames long at the moment the camera stops, and grows by one a
        // frame: see `history_cap` in main.rs. After a change of light it is
        // short again, and so is the memory here.)
        share = clamp(1.0 / (max(params.cam_delta.w - 32.0, 0.0) + 2.0), TAA_NEW_FLOOR, TAA_NEW_STILL);
    }
    work[o] = vec4<f32>(unsqueeze(mix(old, squeeze(now), share)), 1.0);
}
