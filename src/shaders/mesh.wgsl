// Draws the smooth chunk meshes into the G-buffer: camera-relative position,
// normal, and material. No lighting here; the compute pass does that.

@group(0) @binding(0) var<uniform> params: Params;

const NEAR: f32 = 5.0; // cm

struct VIn {
    @location(0) pm: vec4<u32>,   // xyz: position in 1/256 cells (+4 cells), w: material | hard << 8 | detail << 9
    @location(1) n: vec4<f32>,
    @location(2) inst: vec4<i32>, // chunk coordinate, ring | fade flag << 8
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) rel: vec3<f32>,                  // cm, relative to the camera
    @location(1) n: vec3<f32>,
    @location(2) @interpolate(flat) info: u32,    // material | hard << 8 | detail << 9 | fade << 12 | ring << 16
    @location(3) grass: f32,                      // 1 at grass vertices: blends smoothly across triangles
    @location(4) wp: vec3<f32>,                   // world-anchored position (cm, wraps every 20.48 m)
    @location(5) uv: vec2<f32>,                   // across a leaf card: (0.5, 0) is the foot of its twig
};

@vertex
fn vs(v: VIn) -> VOut {
    let ring = u32(v.inst.w) & 255u;
    let fade_in = u32(v.inst.w) >> 8u;   // 1 = the finer ring covers this chunk near the camera
    let r = params.rings[ring];
    let local = vec3<f32>(v.pm.xyz) / 256.0 - 4.0;
    // Position in the ring's own cell coordinates: small numbers, exact anywhere in the world.
    let p = vec3<f32>(v.inst.xyz - r.origin) * 64.0 + local;
    var rel = (p - r.cam) * r.cell;
    // Wind: tree crowns sway a few centimetres. Neighbouring vertices move together.
    let mat = v.pm.w & 0xffu;
    let tip = (v.pm.w >> 9u) & 1u;
    if (mat == 14u || mat == 15u) {
        let t = params.prev_right.w;
        rel += crown_sway(p * r.cell, t);
    }
    if (mat == 10u && tip == 1u) {
        // Grass blade tip: bends in the wind, and shrinks back into the ground
        // with distance, before blades get thinner than a pixel.
        let t = params.prev_right.w;
        let w = p * r.cell;
        let height = v.n.w * 32.0 * r.cell;
        // Blades lean with the meadow's wave, a few millimetres.
        rel += vec3<f32>(GRASS_WIND_DIR.x, 0.0, GRASS_WIND_DIR.y) * grass_wave(w.xz, t) * height * 0.06;
        // Blades are gone before they are thinner than a pixel (thinner ones would sparkle).
        let px_cm = length(rel) * 2.0 * params.cam_fwd.w / f32(params.height);
        // Taller grass lasts further; all of it is gone by 24 m, where the
        // columns that carry blades end.
        let reach = clamp(height / 10.0, 1.0, 3.0);
        rel -= v.n.xyz * height * max(smoothstep(1.6 * reach, 4.0 * reach, px_cm), smoothstep(1700.0, 2400.0, length(rel)));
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
    o.rel = rel;
    o.n = v.n.xyz;
    o.info = v.pm.w | (fade_in << 12u) | (ring << 16u);
    o.uv = vec2<f32>(f32((v.pm.w >> 10u) & 1u), f32((v.pm.w >> 11u) & 1u));
    // Grass weight for soft borders; for blades, 2 + how far up the blade (0 root, 1 tip).
    o.grass = select(select(0.0, 1.0, mat == 1u || mat == 19u), 2.0 + f32(tip), mat == 10u);
    let cell_cm = i32(r.cell);
    o.wp = vec3<f32>((v.inst.xyz * (64 * cell_cm)) & vec3<i32>(2047)) + local * r.cell;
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

// Is this point of a leaf card part of the sprig drawn on it? A twig up the
// middle with pointed leaves leaving it left and right and one at the tip,
// or, for conifers, a spray of needles.
fn sprig(uv: vec2<f32>, needles: bool) -> bool {
    let p = vec2<f32>(uv.x - 0.5, uv.y);
    if (abs(p.x) < 0.012 && p.y < 0.80) {
        return true;
    }
    let count = select(7, 13, needles);
    let half_len = select(0.19, 0.20, needles);
    let half_wid = select(0.068, 0.013, needles);
    for (var k = 0; k < count; k++) {
        let t = (f32(k) + 0.5) / f32(count);
        var dir = normalize(vec2<f32>(select(-0.85, 0.85, (k & 1) == 1), 0.55));
        var foot = vec2<f32>(0.0, 0.05 + t * 0.72);
        if (k == count - 1) {
            dir = vec2<f32>(0.0, 1.0);    // the leaf at the tip
            foot = vec2<f32>(0.0, 0.60);
        }
        let d = p - (foot + dir * half_len);
        let along = dot(d, dir) / half_len;
        let side = abs(d.x * dir.y - d.y * dir.x);
        if (abs(along) < 1.0 && side < half_wid * (1.0 - along * along)) {
            return true;
        }
    }
    return false;
}

struct FOut {
    @location(0) pos: vec4<f32>,
    @location(1) nrm: vec4<f32>,
};

@fragment
fn fs(v: VOut) -> FOut {
    // Screen-space derivatives must be taken before any discard.
    let face = cross(dpdx(v.rel), dpdy(v.rel));
    // Hand-over between detail levels. Around the hand-over distance both the
    // finer and the coarser mesh are drawn, and each pixel picks one of them
    // by a fixed fine-grained pattern whose mix shifts with distance. The eye
    // reads that as one level dissolving into the next, instead of a pop.
    let ring = v.info >> 16u;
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
        // Sprigs dissolve before their leaves are pixel-sized (they would sparkle).
        if (pattern < smoothstep(1.8, 4.5, px_cm) || !sprig(v.uv, mat == 15u)) {
            discard;
        }
        if (dot(n, v.rel) > 0.0) {
            n = -n; // lit from either side
        }
    }
    if ((mat == 14u || mat == 15u) && !card) {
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
        let thr = mix(0.34, 0.57, (1.0 - facing) * (1.0 - facing)) * mix(0.72, 1.0, fine_w) * (1.0 - smoothstep(4.0, 9.0, px_cm));
        if (k < thr) {
            discard;
        }
        if (dot(n, v.rel) > 0.0) {
            n = -n; // the inside surface, seen through a gap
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
    o.pos = vec4<f32>(v.rel, f32(v.info));
    o.nrm = vec4<f32>(n, v.grass);
    return o;
}
