// Lighting: voxel ray tracer + small path tracer + denoiser.
//
// Passes (entry points), run in this order every frame:
//   main       trace 1 sample per pixel of sun visibility and bounce light (no
//              surface colour), blend with last frame's result for the same
//              surface point; trace the mirror ray for water pixels
//   atrous0-3  edge-aware blur, strong where a pixel has little history
//   composite  full-resolution shading: normal-mapped sun light, specular
//              highlights, water, fog and sky
//
// In the default mode the visible surface comes from the rasterized G-buffer
// (smooth mesh) and this shader only traces *lighting* rays through the voxel
// trees: sun shadows and bounce light. Mode 1 traces the voxels for the
// camera rays as well (the pure voxel look).
//
// The world is a set of nested rings around the camera. Ring L has cells of
// 4^L cm and is `ring_chunks` chunks (of 64^3 cells) wide. All ray maths is
// done in the *current ring's cell coordinates* (0 .. ring width), so numbers
// stay small and exact no matter where in the world the camera is.
//
// Per step the tracer looks up, coarse to fine:
//   1. the ring's chunk grid                 -> skip 64 cells, or several
//                                               chunks where those around
//                                               are empty too
//   2. the chunk's 64-tree (3 levels)        -> skip 16 / 4 / 1 cells, or
//                                               twice that where the
//                                               neighbouring cells are empty
// and it starts from the node the last step ended in whenever that node
// still holds the ray. When a ray leaves a ring (or meets a chunk that is still loading) it
// continues in the next coarser ring.

struct Node {
    mask_lo: u32,
    mask_hi: u32,
    child: u32,
    info: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> mats: array<u32>;
@group(0) @binding(3) var<storage, read> grid: array<u32>;
// Scratch + output, three sections of width*height entries each:
//   [0, n) and [n, 2n): filter ping-pong, [2n, 3n): final image for display.
@group(0) @binding(5) var<storage, read_write> work: array<vec4<f32>>;
@group(0) @binding(6) var gpos: texture_2d<f32>;
@group(0) @binding(7) var gnrm: texture_2d<f32>;
// Per-pixel history, 4 entries per pixel:
//   (bounce light rgb, sun visibility), (camera-relative position, distance or -1 for sky),
//   (normal, material info), (sample count, water reflection rgb),
//   (sun shaft amount, grass blend weight).
@group(0) @binding(8) var<storage, read> hist_prev: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> hist_cur: array<vec4<f32>>;
// Fine surface detail (see detail.rs): rgb = slope, a = height, repeating.
@group(0) @binding(10) var detail_tex: texture_3d<f32>;
@group(0) @binding(11) var detail_samp: sampler;
@group(0) @binding(12) var grain_tex: texture_3d<f32>;
@group(0) @binding(13) var fibre_tex: texture_3d<f32>;

const LEAF: u32 = 256u;
const EMPTY: u32 = 0xffffffffu;
const NOT_LOADED: u32 = 0xfffffffeu;
// An empty chunk's grid word is this plus the number of layers of chunks
// around it that are empty too (see stream.rs).
const EMPTY_NEAR: u32 = 0xffffff00u;
const PI: f32 = 3.14159265;
const HS: u32 = 5u;            // history entries per pixel
const CLOUD_H: f32 = 150000.0; // cloud layer height above the ground (cm)
const SHAFT_RANGE: f32 = 6000.0; // sun shafts are traced through the nearest 60 m
const MIST: f32 = 1.0 / 42000.0;
const LAMP_COLOR: vec3<f32> = vec3<f32>(15.0, 10.0, 5.2);
// Feature switches (for measuring what each one costs).
const F_SHAFTS: u32 = 1u;
const F_PARALLAX_GRASS: u32 = 2u;
const F_CONTACT: u32 = 4u;
const F_REFLECT: u32 = 8u;
const F_SHOW_SKIP: u32 = 32u; // diagnostic: paint skipped pixels blue, traced ones red
const F_SKIP: u32 = 16u;    // settled pixels are traced every fourth frame only

// ------------------------------------------------------------------ rng ---

var<private> rng: u32;

fn rand() -> f32 {
    rng = pcg(rng);
    return f32(rng >> 8u) / 16777216.0;
}

// Lighting can be traced at half resolution (a quarter of the rays): each
// lighting pixel then covers 2x2 screen pixels and samples a different one of
// the four each frame, so over a few frames all of them contribute.
fn light_scale() -> u32 {
    return max(u32(params.misc.w), 1u);
}

fn light_dims() -> vec2<u32> {
    let s = light_scale();
    return vec2<u32>((params.width + s - 1u) / s, (params.height + s - 1u) / s);
}

// Lighting runs at half resolution: every lighting pixel looks at one of its
// 2x2 screen pixels, a different one each frame while the camera moves.
// While the camera stands still it keeps looking at the same one. Otherwise
// each frame's history would have to be resampled half a pixel sideways, and
// hundreds of such resamplings blur shadows away.
// prev_up.w packs: bits 0-1 = which pixel now, bits 2-3 = which one last
// frame, bit 4 = the camera has not moved since last frame.
fn sample_off_of(phase: u32) -> vec2<u32> {
    return vec2<u32>(phase & 1u, (phase >> 1u) & 1u) % vec2<u32>(light_scale());
}
fn sample_off() -> vec2<u32> {
    return sample_off_of(u32(params.prev_up.w));
}
fn sample_off_prev() -> vec2<u32> {
    return sample_off_of(u32(params.prev_up.w) >> 2u);
}
fn camera_still() -> bool {
    return (u32(params.prev_up.w) & 16u) != 0u;
}

fn light_sample_px(lp: vec2<u32>) -> vec2<u32> {
    return min(lp * light_scale() + sample_off(), vec2<u32>(params.width - 1u, params.height - 1u));
}

fn feat(bit: u32) -> bool {
    return (u32(params.misc.x) & bit) != 0u;
}

// ------------------------------------------------------------- traversal ---

struct Hit {
    hit: bool,
    spent: bool,        // no hit, but only because the ray ran out of steps: what lies beyond is unknown
    dist: f32,          // cm from the ray origin
    mat: u32,
    normal: vec3<f32>,
    ring: u32,
    pos: vec3<f32>,     // hit point in `ring` cell coordinates
    cell: vec3<i32>,    // world cell coordinate (in `ring` cells)
};

// Bit `b` (0..63) of a node's mask says whether child `b` exists; the
// children that do are stored in order, so a child's place is the number of
// bits below its own.
fn has_bit(n: Node, b: u32) -> bool {
    let word = select(n.mask_lo, n.mask_hi, b >= 32u);
    return ((word >> (b & 31u)) & 1u) != 0u;
}

fn rank_below(n: Node, b: u32) -> u32 {
    let high = b >= 32u;
    let word = select(n.mask_lo, n.mask_hi, high);
    return countOneBits(word & ((1u << (b & 31u)) - 1u)) + select(0u, countOneBits(n.mask_lo), high);
}

fn mat_at(i: u32) -> u32 {
    return (mats[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

// `o_in` is the ray origin in ring `ring_in` cell coordinates.
// Voxels closer than `t_min` cells are ignored: a ray leaving the smooth mesh
// starts very near (sometimes just inside) the blocky voxel version of the
// same surface, and must not be shadowed by it.
fn trace(o_in: vec3<f32>, ring_in: u32, rd_in: vec3<f32>, lod: f32, max_steps: u32, t_min: f32) -> Hit {
    var h: Hit;
    h.hit = false;
    h.spent = false;
    h.dist = 1e30;
    h.mat = 0u;
    h.normal = vec3<f32>(0.0);

    let R = params.ring_chunks;
    let grid_words = R * R * R;
    let Wi = vec3<i32>(i32(R) * 64);
    let tiny = vec3<f32>(1e-7);
    let sgn = select(vec3<f32>(-1.0), vec3<f32>(1.0), rd_in >= vec3<f32>(0.0));
    let rd = select(rd_in, sgn * tiny, abs(rd_in) < tiny);
    let inv = 1.0 / rd;
    let pos_dir = rd > vec3<f32>(0.0);
    let eps = 1.0 / 256.0;

    var L = ring_in;
    var ring_origin = params.rings[L].origin;
    var o = o_in;
    var t = 0.0;        // distance in cells of ring L
    var pos = o;        // lookup position: always strictly inside the cell being examined
    var entered = vec3<bool>(false, true, false); // the axis the ray crossed to enter the current cell
    var grid_base = L * grid_words;
    // The nodes the last step went through, from the chunk's root down, and
    // the cell it looked up. The next step starts from the deepest of them
    // that still holds its cell, instead of from the top.
    var path: array<u32, 3>;
    var have = 0u;
    var last = vec3<i32>(0);

    for (var i = 0u; i < max_steps; i++) {
        // All sizes are powers of two, so the cell holding `pos` at every
        // level is a matter of shifting its whole-number coordinates.
        let ip = vec3<i32>(floor(pos));
        var up = any(ip < vec3<i32>(0)) || any(ip >= Wi);
        var shift = 0u;     // the empty cell found is 2^shift cells wide ...
        var layers = 0;     // ... with this many more of them empty on every side
        var found = false;
        var mat = 0u;

        if (!up) {
            let moved = ip ^ last;
            let m = u32(moved.x | moved.y | moved.z);
            // ... and no deeper than the distance allows: a node that has
            // shrunk to about a pixel since is drawn as one block (see below).
            let tl = t * lod;
            var depth = min(min(have, u32(m < 64u) + u32(m < 16u) + u32(m < 4u)),
                            1u + u32(tl < 16.0) + u32(tl < 4.0));
            if (depth == 0u) {
                let wc = ring_origin + (ip >> vec3<u32>(6u));
                let tc = wc & vec3<i32>(i32(R) - 1);
                let g = grid[grid_base + u32(tc.x) + R * (u32(tc.z) + R * u32(tc.y))];
                if (g == NOT_LOADED && L + 1u < params.num_rings) {
                    up = true;
                } else if (g >= EMPTY_NEAR) {
                    shift = 6u;
                    layers = select(i32(g & 0x3fu), 0, g == NOT_LOADED);
                } else {
                    path[0] = g;
                    depth = 1u;
                }
            }
            have = depth;
            last = ip;
            while (depth > 0u) {
                let n = nodes[path[depth - 1u]];
                let sh = 6u - 2u * depth;   // children are 2^sh cells wide
                let c = vec3<u32>(ip >> vec3<u32>(sh)) & vec3<u32>(3u);
                let b = c.x + c.z * 4u + c.y * 16u;
                shift = sh;
                if (!has_bit(n, b)) {
                    // If the seven children that share a 2x2x2 block with
                    // this one are missing too, leave them all in one step.
                    let word = select(n.mask_lo, n.mask_hi, c.y >= 2u);
                    let block = 0x00330033u << ((c.x & 2u) + (c.z & 2u) * 4u);
                    shift += u32((word & block) == 0u);
                    break;
                }
                let ci = n.child + rank_below(n, b);
                if ((n.info & LEAF) != 0u) {
                    if (t >= t_min) {
                        mat = mat_at(ci);
                        found = true;
                    }
                    break;
                }
                if (f32(1u << sh) <= t * lod) {
                    // Far enough that this node is about a pixel: draw it as one block.
                    mat = nodes[ci].info & 0xffu;
                    found = true;
                    break;
                }
                path[depth] = ci;
                depth += 1u;
                have = depth;
            }
        }

        if (up) {
            // Continue in the next coarser ring.
            if (L + 1u >= params.num_rings) {
                return h;
            }
            o = o * 0.25 + params.rings[L].to_next;
            t = t * 0.25;
            L = L + 1u;
            ring_origin = params.rings[L].origin;
            grid_base = L * grid_words;
            have = 0u;
            pos = o + rd * (t + 0.004);
            continue;
        }

        if (found) {
            h.hit = true;
            h.dist = t * params.rings[L].cell;
            h.mat = mat;
            h.normal = select(vec3<f32>(0.0), -sgn, entered);
            h.ring = L;
            h.pos = o + rd * t;
            h.cell = ring_origin * 64 + ip;
            return h;
        }

        // Jump to where the ray leaves the empty cell.
        let cell_min = vec3<f32>(((ip >> vec3<u32>(shift)) - vec3<i32>(layers)) << vec3<u32>(shift));
        let cell_max = cell_min + vec3<f32>(f32((2 * layers + 1) << shift));
        let side = select(cell_min, cell_max, pos_dir);
        let ts = (side - o) * inv;
        let tnext = min(min(ts.x, ts.y), ts.z);
        let ex = tnext == ts.x;
        let ey = !ex && tnext == ts.y;
        entered = vec3<bool>(ex, ey, !ex && !ey);
        t = max(t, tnext);
        // On the axis crossed, just past the face; on the others, kept inside.
        let inside = clamp(o + rd * t, cell_min, cell_max - vec3<f32>(eps));
        let beyond = select(cell_min - vec3<f32>(eps), cell_max, pos_dir);
        pos = select(inside, beyond, entered);
    }
    h.spent = true;
    return h;
}
