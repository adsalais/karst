// How solid each surface point of a chunk is, once the shapes near it (tree
// parts, boulders, walls, edits) have been applied: the inner loop of
// `chunk::density`, for many chunks at once. Everything here mirrors
// `terrain::Prim::dist` and `Prim::rough`; change them together.

struct Job {
    o: vec3<i32>,      // the chunk's first padded cell
    sf: f32,           // cell size, cm
    prim_base: u32,
    bin_base: u32,
    pad0: u32,
    pad1: u32,
}

struct Prim {
    c: vec3<f32>,
    kind: u32,         // shape | material << 8
    h: vec3<f32>,
    r: f32,
}

struct Info {
    count: u32,
    seed_lobe: u32,
    seed_fine: u32,
    pad: u32,
}

@group(0) @binding(0) var<storage, read> jobs: array<Job>;
@group(0) @binding(1) var<storage, read> prims: array<Prim>;
@group(0) @binding(2) var<storage, read> bins: array<u32>;
// x: cell in the padded chunk (7 bits each for x, y, z) and the job (from bit 21).
// y: the ground's own value there (bits of an f32).
@group(0) @binding(3) var<storage, read> points: array<vec2<u32>>;
// x: the value with the shapes applied (bits of an f32). y: material of the
// last solid shape that covers the point, 0 if none does.
@group(0) @binding(4) var<storage, read_write> result: array<vec2<u32>>;
@group(0) @binding(5) var<uniform> info: Info;

const ROUGH_REACH: f32 = 1.45;
const BIN: u32 = 6u;     // `Bins::B`
const NB: u32 = 11u;     // `Bins::NB`

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    var h = seed ^ (bitcast<u32>(x) * 0x8da6b343u) ^ (bitcast<u32>(y) * 0xd8163841u) ^ (bitcast<u32>(z) * 0xcb1ab31fu);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

// Floor division (the period is positive).
fn div_floor(x: i32, p: i32) -> i32 {
    let q = x / p;
    return select(q, q - 1, x - q * p < 0);
}

fn chan(a: u32, b: u32, c: u32, d: u32, sh: u32, u: f32, v: f32) -> f32 {
    let fa = f32((a >> sh) & 1023u) / 511.5 - 1.0;
    let fb = f32((b >> sh) & 1023u) / 511.5 - 1.0;
    let fc = f32((c >> sh) & 1023u) / 511.5 - 1.0;
    let fd = f32((d >> sh) & 1023u) / 511.5 - 1.0;
    let ab = fa + (fb - fa) * u;
    let cd = fc + (fd - fc) * u;
    return ab + (cd - ab) * v;
}

fn noise3ch(x: i32, z: i32, period: i32, seed: u32) -> vec3<f32> {
    let xi = div_floor(x, period);
    let zi = div_floor(z, period);
    let fx = f32(x - xi * period) / f32(period);
    let fz = f32(z - zi * period) / f32(period);
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fz * fz * (3.0 - 2.0 * fz);
    let a = hash3(xi, 0x3C, zi, seed);
    let b = hash3(xi + 1, 0x3C, zi, seed);
    let c = hash3(xi, 0x3C, zi + 1, seed);
    let d = hash3(xi + 1, 0x3C, zi + 1, seed);
    return vec3<f32>(chan(a, b, c, d, 0u, u, v), chan(a, b, c, d, 10u, u, v), chan(a, b, c, d, 20u, u, v));
}

// (wide, top, bottom) of a ragged ball in the column at world (x, z).
fn rough(p: Prim, x: f32, z: f32) -> vec3<f32> {
    let least = min(p.h.x, p.h.z);
    var lobe = max(i32(least * 0.8), 8);
    if (p.r >= 4.0) {
        lobe = max(i32(least * 0.55), 8);
    } else if (p.r >= 3.0) {
        lobe = 150;
    }
    let qx = i32(x + p.c.y * 3.7);
    let qz = i32(z - p.c.y * 2.3);
    let n = noise3ch(qx, qz, lobe, info.seed_lobe);
    if (p.r == 5.0) {
        return vec3<f32>(clamp(1.0 + 0.34 * n.x, 0.6, ROUGH_REACH), clamp(0.85 + 0.30 * n.y, 0.5, ROUGH_REACH), clamp(1.0 + 0.50 * n.z, 0.45, ROUGH_REACH));
    }
    if (p.r == 4.0) {
        return vec3<f32>(clamp(1.0 + 0.36 * n.x, 0.6, ROUGH_REACH), clamp(1.0 + 0.40 * n.y, 0.5, ROUGH_REACH), clamp(0.42 + 0.22 * n.z, 0.2, 1.0));
    }
    var w = vec3<f32>(0.34 * n.x, 0.44 * n.y, 0.60 * n.z);
    if (p.r == 2.0) {
        let f = noise3ch(qx, qz, 13, info.seed_fine);
        w += vec3<f32>(0.10 * f.x, 0.16 * f.y, 0.22 * f.z);
    }
    return vec3<f32>(clamp(1.0 + w.x, 0.6, ROUGH_REACH), clamp(1.0 + w.y, 0.5, ROUGH_REACH), clamp(1.0 + w.z, 0.45, ROUGH_REACH));
}

fn least3(v: vec3<f32>) -> f32 {
    return min(v.x, min(v.y, v.z));
}

fn most3(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

// Signed distance to the shape's surface (approximate), negative inside.
fn dist(p: Prim, at: vec3<f32>) -> f32 {
    let d = at - p.c;
    let h = p.h;
    let shape = p.kind & 255u;
    switch (shape) {
        case 5u: {
            return length(d - h * clamp(dot(d, h) / dot(h, h), 0.0, 1.0)) - p.r;
        }
        case 6u, 7u, 8u: {
            // A sawn stick (`STICK_FROM`, `STICK_TO`, `STICK_BOTH`): the capsule, and not
            // beyond the plane of a sawn end.
            let len = length(h);
            let along = dot(d, h) / len;
            var v = length(d - h * clamp(along / len, 0.0, 1.0)) - p.r;
            if (shape != 7u) {
                v = max(v, -along);
            }
            if (shape != 6u) {
                v = max(v, along - len);
            }
            return v;
        }
        case 1u: {
            return most3(abs(d) - h);
        }
        case 2u: {
            return max(sqrt(d.x * d.x + d.z * d.z) - h.x, abs(d.y) - h.y);
        }
        case 3u: {
            let k = h.x * h.y / sqrt(h.x * h.x + h.y * h.y);
            return max((sqrt(d.x * d.x + d.z * d.z) / h.x + d.y / h.y - 1.0) * k, -d.y);
        }
        case 4u: {
            let k = h.z * h.y / sqrt(h.z * h.z + h.y * h.y);
            return max(max((abs(d.z) / h.z + d.y / h.y - 1.0) * k, -d.y), abs(d.x) - h.x);
        }
        default: {
            if (p.r > 0.0) {
                // Far outside, the exact shape doesn't matter: skip the noise.
                let far = length(d / (h * ROUGH_REACH));
                if (far > 1.25) {
                    return (far - 1.0) * least3(h);
                }
                let w = rough(p, at.x, at.z);
                let radii = vec3<f32>(h.x * w.x, h.y * select(w.z, w.y, d.y > 0.0), h.z * w.x);
                return (length(d / radii) - 1.0) * least3(h);
            }
            return (length(d / h) - 1.0) * least3(h);
        }
    }
}

@compute @workgroup_size(64)
fn shapes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= info.count) {
        return;
    }
    let key = points[i].x;
    let cell = vec3<u32>(key & 127u, (key >> 7u) & 127u, (key >> 14u) & 127u);
    let job = jobs[key >> 21u];
    let c = (vec3<f32>(job.o + vec3<i32>(cell)) + 0.5) * job.sf;
    var d = bitcast<f32>(points[i].y);
    var mat = 0u;
    let b = job.bin_base + 2u * (cell.x / BIN + NB * (cell.y / BIN + NB * (cell.z / BIN)));
    let first = job.bin_base + bins[b];
    let n = bins[b + 1u];
    for (var k = 0u; k < n; k++) {
        let p = prims[job.prim_base + bins[first + k]];
        // A shape only counts within two cells of its bounding box (see `chunk::density`).
        var bc = p.c;
        var bh = p.h + 1.0;
        let shape = p.kind & 255u;
        if (shape >= 5u && shape <= 8u) {
            bc = p.c + p.h * 0.5;
            bh = abs(p.h) * 0.5 + p.r + 1.0;
        } else if (shape == 0u && p.r > 0.0) {
            bh = p.h * ROUGH_REACH + 1.0;
        }
        if (most3(abs(c - bc) - bh) > 2.0 * job.sf) {
            continue;
        }
        let od = dist(p, c);
        let m = p.kind >> 8u;
        if (m == 0u) {
            d = min(d, od);
        } else {
            d = max(d, -od);
            if (od <= 0.0) {
                mat = m;
            }
        }
    }
    result[i] = vec2<u32>(bitcast<u32>(d), mat);
}
