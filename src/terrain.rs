//! Deterministic procedural generator, in centimetres.
//!
//! All noise is evaluated on integer lattices from integer world coordinates
//! (1 unit = 1 cm), so results are exact and identical anywhere in the world:
//! no float precision loss far from the origin.
//!
//! LOD level `l` has cells of 4^l cm. Every function here is a pure function of
//! world position (and level), which is what lets chunks be generated
//! independently, in any order, on any thread.

use glam::Vec3;

pub const SEED: u32 = 0x5EED_1234;

// Material ids (must match `albedo()` / `emission()` in shaders/materials.wgsl).
pub const AIR: u8 = 0;
pub const GRASS: u8 = 1;
pub const DIRT: u8 = 2;
pub const STONE: u8 = 3;
pub const DEEPSLATE: u8 = 4;
pub const SAND: u8 = 5;
pub const SNOW: u8 = 6;
pub const BEDROCK: u8 = 8;
pub const BRICK: u8 = 9;
pub const BLADE: u8 = 10;
pub const FLOWER: u8 = 11;
pub const PEBBLE: u8 = 12;
pub const BARK: u8 = 13;
pub const LEAVES: u8 = 14;
pub const NEEDLES: u8 = 15;
pub const WALL: u8 = 16;
pub const PLANK: u8 = 17;
pub const ROOF: u8 = 18;
pub const FOREST: u8 = 19;
pub const LITTER: u8 = 20;
pub const LAMP: u8 = 21;
/// A twig that carries leaves: bark, from which the mesher grows leaf sprigs.
pub const TWIG: u8 = 22;
/// The mass of leaves round a spray of twigs. Solid to traced light (it
/// casts the tree's shade and shows in reflections). Drawn as a veil: not at
/// all up close, where the leaves themselves are drawn in and around it, and
/// half see-through from further off, so the twigs inside still show.
pub const SHADE: u8 = 23;
/// Birch: its white bark, the thin dark twigs that carry its leaves, and
/// the hanging mass of leaves round them (as `TWIG` and `SHADE` are to the oak).
pub const BIRCH: u8 = 24;
pub const BIRCH_TWIG: u8 = 25;
pub const BIRCH_SHADE: u8 = 26;
/// The foliage masses of the camphor, the pine and the fir (as `SHADE` is
/// the oak's), and the pine's red bark.
pub const CAMPHOR_SHADE: u8 = 27;
pub const PINE_SHADE: u8 = 28;
pub const FIR_SHADE: u8 = 29;
pub const PINE_BARK: u8 = 30;
/// Not a solid: the mark on the vertices of a water surface (see `chunk::water_mesh`).
pub const WATER_SURFACE: u8 = 31;

/// Materials that keep flat faces and sharp edges when meshed.
pub fn is_hard(m: u8) -> bool {
    matches!(m, BRICK | WALL | PLANK | LAMP)
}

// Surface kinds per column.
pub const K_GRASS: u8 = 0;
pub const K_DIRT: u8 = 1;
pub const K_SAND: u8 = 2;
pub const K_SNOW: u8 = 3;
pub const K_ROCK: u8 = 4;
/// Far-away forest: no individual trees at this distance, just a darker floor.
pub const K_FOREST: u8 = 5;
/// Fallen leaves and bare soil under the trees.
pub const K_LITTER: u8 = 6;

/// Water surface height (cm). Everything lower is lake bed.
pub const WATER: f32 = 5600.0;

/// The height a lake stands at over a column whose generated ground (not
/// counting what has been dug or built) is at `ground`, if the column is a
/// lake's: where the land was made lower than the water.
///
/// Only such columns hold a lake. Whatever is dug below that height
/// elsewhere is a dry hole, until it is opened to a lake and the water runs
/// in (flow.rs). Everything that asks where the lakes are asks here: the
/// surface that is drawn, the running water, the swimmer.
pub fn lake_level(ground: f32) -> Option<f32> {
    (ground < WATER).then_some(WATER)
}

/// Chunk edge in cells, and padded edge (1 cell border on each side).
// These two are close to sqrt(2) and 2 pi on purpose, not by mistake: the
// terrain is defined by these exact numbers, and "correcting" them would move
// every hill and tree by a hair, so saved edits would no longer sit flush.
#[allow(clippy::approx_constant)]
const GRAD_AXIS: f32 = 1.4142;
#[allow(clippy::approx_constant)]
pub const TURN: f32 = 6.283;

pub const CHUNK: i32 = 64;

/// Grass tufts, flowers and pebbles as 1 cm voxels: for the voxel view
/// (`--voxels`) alone. In the mesh the grass is the turf's shading and its
/// blades, at every level, and these voxels came out as lumps of their own
/// that the 4 cm ring beyond did not have.
static VOXEL_GRASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn voxel_grass() -> bool {
    VOXEL_GRASS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set once at start, before any tile is made.
pub fn set_voxel_grass(on: bool) {
    VOXEL_GRASS.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub const PAD: usize = 66;

#[inline]
pub fn cell_size(l: u32) -> i32 {
    1 << (2 * l)
}

// ---------------------------------------------------------------- hashing ---

#[inline]
pub fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = seed
        ^ (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// The eight gradients of the 2D noise: the two numbers x and y are
/// multiplied by, and which of the results count (0: their sum, 1: x's
/// alone, 2: y's alone). A table, not a `match` on the hash: that compiled
/// to a jump on a random number, which the processor cannot guess (16.9 ns
/// a value became 13.6). The values are the same to the last bit, the sign
/// of a zero included (see the test `grad2_is_what_it_was`): the plain
/// `g[0] * x + g[1] * y` is faster still (11.9 ns) but gives +0 for -0
/// where a gradient along one axis adds a zero, 203 times in 15 million.
const GRAD2: [[f32; 2]; 8] = [[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [GRAD_AXIS, 0.0], [-GRAD_AXIS, 0.0], [0.0, GRAD_AXIS], [0.0, -GRAD_AXIS]];
const GRAD2_KIND: [u8; 8] = [0, 0, 0, 0, 1, 1, 2, 2];

#[inline]
fn grad2(h: u32, x: f32, y: f32) -> f32 {
    let i = (h & 7) as usize;
    let (a, b) = (GRAD2[i][0] * x, GRAD2[i][1] * y);
    [a + b, a, b][GRAD2_KIND[i] as usize]
}

/// 2D gradient noise with an integer period (cm). Roughly in [-1, 1].
pub fn noise2i(x: i32, z: i32, period: i32, seed: u32) -> f32 {
    let (xi, zi) = (x.div_euclid(period), z.div_euclid(period));
    let inv = 1.0 / period as f32;
    let (fx, fz) = (x.rem_euclid(period) as f32 * inv, z.rem_euclid(period) as f32 * inv);
    let (u, v) = (fade(fx), fade(fz));
    let g = |dx: i32, dz: i32| grad2(hash3(xi + dx, zi + dz, 0, seed), fx - dx as f32, fz - dz as f32);
    lerp(lerp(g(0, 0), g(1, 0), u), lerp(g(0, 1), g(1, 1), u), v) * 0.7
}

/// A square grid of points: (x0 + i * step, z0 + j * step) for i < nx, j < nz, in rows of z.
#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub x0: i32,
    pub z0: i32,
    pub step: i32,
    pub nx: usize,
    pub nz: usize,
}

impl Grid {
    pub fn len(&self) -> usize {
        self.nx * self.nz
    }
    /// The same grid, moved.
    fn moved(self, dx: i32, dz: i32) -> Grid {
        Grid { x0: self.x0.wrapping_add(dx), z0: self.z0.wrapping_add(dz), ..self }
    }
    fn x(&self, i: usize) -> i32 {
        self.x0.wrapping_add(i as i32 * self.step)
    }
    fn z(&self, j: usize) -> i32 {
        self.z0.wrapping_add(j as i32 * self.step)
    }
}

/// `noise2i` at every point of a grid, into `out`: the same values to the
/// last bit (test `grids_are_the_points`).
///
/// A height tile is this noise some thirty times over at each of its 4356
/// columns. Asked point by point, each value hashes the four corners of its
/// lattice square and divides twice to find it. But along a row the square
/// changes only every `period / step` points, and what depends on x alone or
/// on z alone is the same down a whole column or along a whole row: so the
/// hashes are made once per square and row, and the divisions once per
/// column and per row.
///
/// A tile takes 3.1 ms instead of 4.1 ms (its trees and boulders, a third
/// of that, are not noise), and in a load at the start the tiles take 23.5 s
/// of the generation threads' time instead of 31 s. The load itself is no
/// shorter that can be measured: 180 s of processor time against 181 s, and
/// a wait that varies more between two runs than the half second this could
/// save. The tiles are the same: one fingerprint for 140 of them, at every
/// level, before and after.
pub(crate) fn noise2i_grid(g: Grid, period: i32, seed: u32, out: &mut [f32]) {
    let inv = 1.0 / period as f32;
    // Per column: the lattice square, where in it, and the blend.
    let cols: Vec<(i32, f32, f32)> = (0..g.nx)
        .map(|i| {
            let x = g.x(i);
            let fx = x.rem_euclid(period) as f32 * inv;
            (x.div_euclid(period), fx, fade(fx))
        })
        .collect();
    for (j, row) in out[..g.len()].chunks_exact_mut(g.nx).enumerate() {
        let z = g.z(j);
        let zi = z.div_euclid(period);
        let fz = z.rem_euclid(period) as f32 * inv;
        let v = fade(fz);
        let (mut at, mut h) = (None, [0u32; 4]);
        for (o, &(xi, fx, u)) in row.iter_mut().zip(&cols) {
            if at != Some(xi) {
                at = Some(xi);
                h = [hash3(xi, zi, 0, seed), hash3(xi + 1, zi, 0, seed), hash3(xi, zi + 1, 0, seed), hash3(xi + 1, zi + 1, 0, seed)];
            }
            let (a, b) = (grad2(h[0], fx, fz), grad2(h[1], fx - 1.0, fz));
            let (c, d) = (grad2(h[2], fx, fz - 1.0), grad2(h[3], fx - 1.0, fz - 1.0));
            *o = lerp(lerp(a, b, u), lerp(c, d, u), v) * 0.7;
        }
    }
}

/// `fbm` at every point of a grid (`tmp`: room for one value per point).
fn fbm_grid(g: Grid, period: i32, octaves: u32, seed: u32, tmp: &mut [f32]) -> Vec<f32> {
    let mut sum = vec![0f32; g.len()];
    let (mut amp, mut norm, mut p) = (1.0, 0.0, period);
    for i in 0..octaves {
        noise2i_grid(g, p, seed.wrapping_add(i * 101), tmp);
        sum.iter_mut().zip(tmp.iter()).for_each(|(s, n)| *s += n * amp);
        norm += amp;
        amp *= 0.5;
        p /= 2;
    }
    sum.iter_mut().for_each(|s| *s /= norm);
    sum
}

/// `ridged` at every point of a grid.
fn ridged_grid(g: Grid, period: i32, octaves: u32, seed: u32, tmp: &mut [f32]) -> Vec<f32> {
    let mut sum = vec![0f32; g.len()];
    let (mut amp, mut norm, mut p) = (1.0, 0.0, period);
    for i in 0..octaves {
        noise2i_grid(g, p, seed.wrapping_add(i * 977), tmp);
        sum.iter_mut().zip(tmp.iter()).for_each(|(s, n)| {
            let n = 1.0 - n.abs();
            *s += n * n * amp;
        });
        norm += amp;
        amp *= 0.5;
        p /= 2;
    }
    sum.iter_mut().for_each(|s| *s /= norm);
    sum
}

/// A noise at every point of a grid, as a list of its own.
fn noise_of(g: Grid, period: i32, seed: u32) -> Vec<f32> {
    let mut out = vec![0f32; g.len()];
    noise2i_grid(g, period, seed, &mut out);
    out
}

/// Three independent smooth noises at once, each in -1..1, for the price of
/// one (they share the four lattice hashes). Used where speed matters more
/// than the quality of the noise.
pub fn noise3ch(x: i32, z: i32, period: i32, seed: u32) -> [f32; 3] {
    let (xi, zi) = (x.div_euclid(period), z.div_euclid(period));
    let fx = x.rem_euclid(period) as f32 / period as f32;
    let fz = z.rem_euclid(period) as f32 / period as f32;
    let (u, v) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let corner = |dx: i32, dz: i32| hash3(xi + dx, 0x3C, zi + dz, seed);
    let (a, b, c, d) = (corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1));
    let ch = |sh: u32| {
        let f = |h: u32| ((h >> sh) & 1023) as f32 / 511.5 - 1.0;
        lerp(lerp(f(a), f(b), u), lerp(f(c), f(d), u), v)
    };
    [ch(0), ch(10), ch(20)]
}

fn fbm(x: i32, z: i32, period: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut p) = (0.0, 1.0, 0.0, period);
    for i in 0..octaves {
        sum += noise2i(x, z, p, seed.wrapping_add(i * 101)) * amp;
        norm += amp;
        amp *= 0.5;
        p /= 2;
    }
    sum / norm
}

fn ridged(x: i32, z: i32, period: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut p) = (0.0, 1.0, 0.0, period);
    for i in 0..octaves {
        let n = 1.0 - noise2i(x, z, p, seed.wrapping_add(i * 977)).abs();
        sum += n * n * amp;
        norm += amp;
        amp *= 0.5;
        p /= 2;
    }
    sum / norm
}

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ------------------------------------------------------------------ height ---

/// Large-scale terrain height in cm (all wavelengths >= 4 m): hills, ridged
/// mountains, bumps. Expensive (18 noise evaluations), so fine levels evaluate
/// it on a 16 cm lattice and interpolate.
pub fn base_height(x: i32, z: i32) -> f32 {
    if scene() != Scene::World {
        return crate::showcase::GROUND;   // a showcase: a flat lawn
    }
    base_from(x, z, natural_height(x, z))
}

/// `base_height` at every point of a grid (see `noise2i_grid`).
pub(crate) fn base_height_grid(g: Grid) -> Vec<f32> {
    if scene() != Scene::World {
        return vec![crate::showcase::GROUND; g.len()];
    }
    let natural = natural_height_grid(g);
    (0..g.len()).map(|i| base_from(g.x(i % g.nx), g.z(i / g.nx), natural[i])).collect()
}

/// The land's height at (x, z) from its natural height `h` there: the house's plot and the rivers.
fn base_from(x: i32, z: i32, h: f32) -> f32 {
    // Level the ground under and around the house, blending out over 8 m.
    let d = ((x - HOUSE_X).abs() - 400).max((z - HOUSE_Z).abs() - 320).max(0);
    if d >= 800 {
        // The rivers' beds and banks are cut into the land (water.rs).
        return crate::water::carve(x, z, h);
    }
    lerp(natural_height(HOUSE_X, HOUSE_Z), h, smoothstep(0.0, 800.0, d as f32))
}

pub fn natural_height(x: i32, z: i32) -> f32 {
    natural_from(
        fbm(x, z, 40960, 5, SEED),
        fbm(x, z, 6400, 3, SEED ^ 77),
        fbm(x.wrapping_add(137_000), z.wrapping_sub(42_000), 81920, 3, SEED ^ 0xAB),
        ridged(x, z, 25600, 5, SEED ^ 0x77),
        fbm(x.wrapping_add(9_000), z.wrapping_sub(7_000), 12800, 2, SEED ^ 0x0C),
        ridged(x, z, 3200, 3, SEED ^ 0x0D),
        noise2i(x, z, 800, SEED ^ 0x801),
        noise2i(x, z, 400, SEED ^ 0x802),
    )
}

/// `natural_height` at every point of a grid (see `noise2i_grid`).
fn natural_height_grid(g: Grid) -> Vec<f32> {
    let tmp = &mut vec![0f32; g.len()];
    let b = fbm_grid(g, 40960, 5, SEED, tmp);
    let b2 = fbm_grid(g, 6400, 3, SEED ^ 77, tmp);
    let mask = fbm_grid(g.moved(137_000, -42_000), 81920, 3, SEED ^ 0xAB, tmp);
    let r = ridged_grid(g, 25600, 5, SEED ^ 0x77, tmp);
    let patch = fbm_grid(g.moved(9_000, -7_000), 12800, 2, SEED ^ 0x0C, tmp);
    let crag = ridged_grid(g, 3200, 3, SEED ^ 0x0D, tmp);
    let (bump, bump2) = (noise_of(g, 800, SEED ^ 0x801), noise_of(g, 400, SEED ^ 0x802));
    (0..g.len()).map(|i| natural_from(b[i], b2[i], mask[i], r[i], patch[i], crag[i], bump[i], bump2[i])).collect()
}

/// The land's height from its noises (see `natural_height`, which says where each is taken).
#[allow(clippy::too_many_arguments)]
#[inline]
fn natural_from(b: f32, b2: f32, mask: f32, r: f32, patch: f32, crag: f32, bump: f32, bump2: f32) -> f32 {
    let hills = 7000.0 + b * 7500.0 + b2 * 650.0;
    let mask = smoothstep(-0.12, 0.28, mask);
    // Rocky outcrops: sharp ridges a few metres high, in patches.
    let patch = smoothstep(0.05, 0.40, patch);
    let raw = (crag - 0.45).max(0.0) * 900.0 * patch;
    // ...stepped into ledges about 1.3 m high, like layered rock.
    let step = raw / 130.0;
    let outcrop = (step.floor() + smoothstep(0.30, 0.70, step - step.floor())) * 130.0;
    let bumps = bump * 60.0 + bump2 * 24.0;
    // Above 125 m the land climbs faster and faster: the hills round the
    // lakes stay as they are, and the ranges behind them become real
    // mountains (up to about 400 m) with room for a treeline, bare alpine
    // slopes and snow.
    let low = hills + mask * r * 13000.0;
    let high = (low - 12500.0).max(0.0);
    (low + high * high / 9000.0).clamp(400.0, 42000.0) + outcrop + bumps
}

/// Terrain height at a point, as the finest level sees it.
pub fn surface_height(x: i32, z: i32) -> f32 {
    base_height(x, z) + detail_height(x, z, 1)
}

/// Snow lies above this height (cm), give or take.
pub const SNOW_LINE: f32 = 27000.0;

/// The height (cm) above which no tree grows. It wanders by some 15 m.
pub fn treeline(x: i32, z: i32) -> f32 {
    treeline_from(noise2i(x, z, 3000, SEED ^ 0x7E1))
}
// (Each of these from its noises, for `column_tile`, which has them for all its columns at once.)
fn treeline_from(n: f32) -> f32 {
    18500.0 + n * 1500.0
}

/// How tall the grass grows here: 1 = short turf, up to 3.2 in the meadows,
/// and more in scattered tussocks. Shorter again toward the heights.
pub fn grass_height(x: i32, z: i32, ground: f32) -> f32 {
    let meadow = smoothstep(-0.05, 0.25, noise2i(x, z, 2400, SEED ^ 0x6A1) + 0.3 * noise2i(x, z, 500, SEED ^ 0x6A2));
    let tussock = smoothstep(0.30, 0.42, noise2i(x, z, 70, SEED ^ 0x6A3)) * smoothstep(-0.2, 0.2, noise2i(x, z, 900, SEED ^ 0x6A4));
    (1.0 + meadow * 2.2 + tussock * 3.0) * (1.0 - 0.6 * smoothstep(15000.0, 21000.0, ground))
}

pub use crate::showcase::Scene;
static SCENE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Choose what the generator makes: the world, or the viewer's lawn
/// (see showcase.rs). To be called once, before anything is generated.
pub fn set_scene(s: Scene) {
    SCENE.store(s as u8, std::sync::atomic::Ordering::Relaxed);
}
pub fn scene() -> Scene {
    match SCENE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Scene::Viewer,
        _ => Scene::World,
    }
}

/// Above this the ground is bare soil (see `dirt_noise`).
const DIRT_AT: f32 = 0.42;
fn dirt_noise(x: i32, z: i32) -> f32 {
    dirt_from(noise2i(x, z, 1100, SEED ^ 0xD1), noise2i(x, z, 260, SEED ^ 0xD2))
}
fn dirt_from(a: f32, b: f32) -> f32 {
    a + 0.5 * b
}
/// Above this, in a wood, the ground is leaf litter.
const LITTER_AT: f32 = 0.08;
fn litter_noise(x: i32, z: i32) -> f32 {
    litter_from(noise2i(x, z, 300, SEED ^ 0x117), noise2i(x, z, 90, SEED ^ 0x118))
}
fn litter_from(a: f32, b: f32) -> f32 {
    a + 0.5 * b
}

/// How well the grass grows at a place that has grass: 1 in the open
/// meadow, falling to 0 where bare soil or leaf litter begins. Grass does
/// not stop at a line: toward bare ground it gets shorter and sparser and
/// the soil shows between it (blades and tufts thin out by this, and the
/// shader lets the soil's colour through: see `mark_cover` in chunk.rs).
pub fn grass_cover(x: i32, z: i32) -> f32 {
    if scene() != Scene::World {
        return crate::showcase::grass_cover(x, z);
    }
    cover_from(dirt_noise(x, z), forest(x, z), litter_noise(x, z))
}
fn cover_from(dirt: f32, forest: f32, litter: f32) -> f32 {
    let by_soil = 1.0 - smoothstep(DIRT_AT - 0.30, DIRT_AT, dirt);
    let wood = smoothstep(0.38, 0.45, forest);
    let by_litter = 1.0 - wood * smoothstep(LITTER_AT - 0.30, LITTER_AT, litter);
    by_soil.min(by_litter)
}

/// Forest density in 0..1.
pub fn forest(x: i32, z: i32) -> f32 {
    forest_from(noise2i(x, z, 9000, SEED ^ 0xF0), noise2i(x, z, 2200, SEED ^ 0xF1))
}
fn forest_from(a: f32, b: f32) -> f32 {
    smoothstep(-0.10, 0.40, a + 0.4 * b)
}

/// Small-scale relief (wavelengths 24 cm - 1.6 m). Octaves too fine for the
/// level's cell size are dropped (they would only alias).
fn detail_height(x: i32, z: i32, s: i32) -> f32 {
    let mut d = 0.0;
    for (i, (period, amp)) in [(160, 9.0f32), (64, 3.5), (24, 1.2)].into_iter().enumerate() {
        if period >= 2 * s {
            d += noise2i(x, z, period, SEED ^ (0xD00 + i as u32)) * amp;
        }
    }
    d
}

/// The ground's finest relief, where the cells are 1 cm: clods and small
/// hollows, 8 and 3 cm across. At 4 cm cells the 8 cm one would be at the
/// limit of what they sample, and only alias; so these are not in
/// `surface_height` either, which trees and boulders stand on and saved
/// edits were made against: they move nothing by more than the 1.25 cm
/// they reach up or down.
const FINE_RELIEF: [(i32, f32); 2] = [(8, 0.9), (3, 0.35)];

fn fine_relief(x: i32, z: i32) -> f32 {
    FINE_RELIEF.iter().enumerate().map(|(i, &(period, amp))| noise2i(x, z, period, SEED ^ (0xD10 + i as u32)) * amp).sum()
}

/// `fine_relief` at every point of a grid, added to `d`.
fn add_fine_relief_grid(g: Grid, d: &mut [f32]) {
    let tmp = &mut vec![0f32; g.len()];
    for (i, &(period, amp)) in FINE_RELIEF.iter().enumerate() {
        noise2i_grid(g, period, SEED ^ (0xD10 + i as u32), tmp);
        d.iter_mut().zip(tmp.iter()).for_each(|(d, n)| *d += n * amp);
    }
}

/// `detail_height` at every point of a grid (see `noise2i_grid`).
fn detail_height_grid(g: Grid, s: i32) -> Vec<f32> {
    let mut d = vec![0f32; g.len()];
    let tmp = &mut vec![0f32; g.len()];
    for (i, (period, amp)) in [(160, 9.0f32), (64, 3.5), (24, 1.2)].into_iter().enumerate() {
        if period >= 2 * s {
            noise2i_grid(g, period, SEED ^ (0xD00 + i as u32), tmp);
            d.iter_mut().zip(tmp.iter()).for_each(|(d, n)| *d += n * amp);
        }
    }
    d
}

/// Heights and surface info for one column of chunks (padded by one cell).
pub struct Tile {
    /// Terrain height in cm at each padded column (66 x 66).
    pub h: Vec<f32>,
    /// Surface kind (K_*).
    pub kind: Vec<u8>,
    /// Grass tuft height in cells (level 0 only).
    pub tuft: Vec<u8>,
    /// How well the grass grows on each column, 0 to 255: `grass_cover`,
    /// and less and less toward bare rock (see `column_tile`).
    pub cover: Vec<u8>,
    pub hmin: f32,
    pub hmax: f32,
    /// Trees, boulders and buildings that touch this column.
    pub feats: Vec<Prim>,
    /// The masses of broadleaf foliage whose fallen leaves reach this column
    /// (`leaf_drift`), whether they touch it or not (see `chunk::mark_canopy`).
    pub crowns: Vec<Prim>,
}

/// Is this a mass of broadleaf foliage, whose leaves fall?
pub fn is_leaf_mass(mat: u8) -> bool {
    matches!(mat, SHADE | BIRCH_SHADE | CAMPHOR_SHADE)
}

/// How far, sideways, the leaves fallen from a mass of foliage lie: half
/// widths round its centre (cm), past the crown's edge too.
pub fn leaf_drift(m: &Prim) -> (Vec3, Vec3) {
    let (c, h) = m.bounds();
    (c, h * 1.6 + 40.0)
}

/// How far past a mass of foliage its fallen leaves reach at most (cm): a
/// camphor's widest, 808 cm (the oak's 307, the birch's 175).
pub const LEAF_DRIFT_REACH: i32 = 820;

const BASE_LATTICE: i32 = 16;

/// Tiles kept for whoever asks on the main thread (the walker, the shelter's map): which
/// column of which level, the tile, and when it was last asked for.
#[derive(Default)]
struct Kept {
    tiles: std::collections::HashMap<(u32, i32, i32), (std::sync::Arc<Tile>, u64)>,
    coming: std::collections::HashSet<(u32, i32, i32)>,
    clock: u64,
}

/// No more tiles than this are kept (in a wood one is some 150 kB).
const KEPT_TILES: usize = 256;
static KEPT: std::sync::LazyLock<std::sync::Mutex<Kept>> = std::sync::LazyLock::new(Default::default);
/// The thread that makes the tiles asked for ahead of need (`want_tile`).
static AHEAD: std::sync::LazyLock<std::sync::Mutex<std::sync::mpsc::Sender<(u32, i32, i32)>>> = std::sync::LazyLock::new(|| {
    let (tx, rx) = std::sync::mpsc::channel::<(u32, i32, i32)>();
    std::thread::Builder::new()
        .name("tiles ahead".into())
        .spawn(move || {
            for (l, cx, cz) in rx {
                let tile = std::sync::Arc::new(column_tile(l, cx, cz));
                let mut kept = KEPT.lock().unwrap();
                kept.coming.remove(&(l, cx, cz));
                keep(&mut kept, (l, cx, cz), tile);
            }
        })
        .expect("start thread");
    std::sync::Mutex::new(tx)
});

fn keep(kept: &mut Kept, key: (u32, i32, i32), tile: std::sync::Arc<Tile>) {
    if kept.tiles.len() >= KEPT_TILES {
        // (The half that was asked for longest ago goes.)
        let mut ages: Vec<u64> = kept.tiles.values().map(|(_, at)| *at).collect();
        ages.sort_unstable();
        let old = ages[ages.len() / 2];
        kept.tiles.retain(|_, (_, at)| *at > old);
    }
    kept.clock += 1;
    let now = kept.clock;
    kept.tiles.insert(key, (tile, now));
}

/// `column_tile`, kept and shared: made now if it is not there. For the main thread, where
/// making one is 1 to 6 ms of a frame: the walker asked for the tile of every column of
/// 2.56 m it came into, and the shelter's map for the same one again. See `want_tile`.
pub fn shared_tile(l: u32, cx: i32, cz: i32) -> std::sync::Arc<Tile> {
    {
        let mut kept = KEPT.lock().unwrap();
        kept.clock += 1;
        let now = kept.clock;
        if let Some((tile, at)) = kept.tiles.get_mut(&(l, cx, cz)) {
            *at = now;
            return tile.clone();
        }
    }
    let tile = std::sync::Arc::new(column_tile(l, cx, cz));
    keep(&mut KEPT.lock().unwrap(), (l, cx, cz), tile.clone());
    tile
}

/// Forget the tiles kept: the trees in them are no longer what they were (felled.rs).
pub fn forget_tiles() {
    KEPT.lock().unwrap().tiles.clear();
}

/// Has a tile made on another thread, if it is not kept or on its way already, so that
/// `shared_tile` finds it there when it is needed.
pub fn want_tile(l: u32, cx: i32, cz: i32) {
    let mut kept = KEPT.lock().unwrap();
    if kept.tiles.contains_key(&(l, cx, cz)) || !kept.coming.insert((l, cx, cz)) {
        return;
    }
    let _ = AHEAD.lock().unwrap().send((l, cx, cz));
}

/// Build the height tile for chunk column (cx, cz) at level `l`.
/// Shared by every chunk stacked in that column.
pub fn column_tile(l: u32, cx: i32, cz: i32) -> Tile {
    let s = cell_size(l);
    let (ox, oz) = (cx * CHUNK - 1, cz * CHUNK - 1);
    let n = PAD;
    let mut base = vec![0f32; n * n];
    let mut slope = vec![0f32; n * n];
    let pos = |o: i32, i: usize| (o + i as i32) * s + s / 2;

    if s < BASE_LATTICE {
        // Bilinear interpolation of the base height from a 16 cm lattice.
        // The slope is interpolated the same way, from the lattice points'
        // own slopes (central differences, hence the lattice's extra
        // border). Taken from the bilinear patches instead, it jumped at
        // every line of the lattice, and the rock, which begins at a slope,
        // ended in straight 16 cm steps along those lines.
        let (lx0, lz0) = (pos(ox, 0).div_euclid(BASE_LATTICE) - 1, pos(oz, 0).div_euclid(BASE_LATTICE) - 1);
        let nx = (pos(ox, n - 1).div_euclid(BASE_LATTICE) + 2 - lx0 + 1) as usize;
        let nz = (pos(oz, n - 1).div_euclid(BASE_LATTICE) + 2 - lz0 + 1) as usize;
        let lat = base_height_grid(Grid { x0: lx0 * BASE_LATTICE, z0: lz0 * BASE_LATTICE, step: BASE_LATTICE, nx, nz });
        let inv = 1.0 / BASE_LATTICE as f32;
        let grad = |i: usize, j: usize| ((lat[i + 1 + j * nx] - lat[i - 1 + j * nx]) * 0.5 * inv, (lat[i + (j + 1) * nx] - lat[i + (j - 1) * nx]) * 0.5 * inv);
        for z in 0..n {
            let pz = pos(oz, z);
            let lj = (pz.div_euclid(BASE_LATTICE) - lz0) as usize;
            let fz = pz.rem_euclid(BASE_LATTICE) as f32 * inv;
            for x in 0..n {
                let px = pos(ox, x);
                let li = (px.div_euclid(BASE_LATTICE) - lx0) as usize;
                let fx = px.rem_euclid(BASE_LATTICE) as f32 * inv;
                let (b00, b10) = (lat[li + lj * nx], lat[li + 1 + lj * nx]);
                let (b01, b11) = (lat[li + (lj + 1) * nx], lat[li + 1 + (lj + 1) * nx]);
                base[x + z * n] = lerp(lerp(b00, b10, fx), lerp(b01, b11, fx), fz);
                let (g00, g10, g01, g11) = (grad(li, lj), grad(li + 1, lj), grad(li, lj + 1), grad(li + 1, lj + 1));
                let gx = lerp(lerp(g00.0, g10.0, fx), lerp(g01.0, g11.0, fx), fz);
                let gz = lerp(lerp(g00.1, g10.1, fx), lerp(g01.1, g11.1, fx), fz);
                slope[x + z * n] = (gx * gx + gz * gz).sqrt();
            }
        }
    } else {
        // Coarse levels: evaluate directly, with one extra border for slopes.
        let m = n + 2;
        let b = base_height_grid(Grid { x0: (ox - 1) * s + s / 2, z0: (oz - 1) * s + s / 2, step: s, nx: m, nz: m });
        let inv = 1.0 / (2 * s) as f32;
        for z in 0..n {
            for x in 0..n {
                let c = (x + 1) + (z + 1) * m;
                base[x + z * n] = b[c];
                let gx = (b[c + 1] - b[c - 1]) * inv;
                let gz = (b[c + m] - b[c - m]) * inv;
                slope[x + z * n] = (gx * gx + gz * gz).sqrt();
            }
        }
    }

    // The noises of the loop below, at all the columns at once (see `noise2i_grid`).
    let g = Grid { x0: pos(ox, 0), z0: pos(oz, 0), step: s, nx: n, nz: n };
    let world = scene() == Scene::World;
    let mut detail = detail_height_grid(g, s);
    if s <= 1 {
        add_fine_relief_grid(g, &mut detail);
    }
    let (wander_a, wander_b) = (noise_of(g, 130, SEED ^ 0x51A), noise_of(g, 31, SEED ^ 0x51B));
    // The finer breaking up of the line between grass and rock: outcrops
    // and patches, as small as the cells can show (see `to_rock` below).
    let ragged: Vec<Vec<f32>> = ROCK_RAGGED.iter().enumerate().map(|(k, &(period, _))| if period >= 2 * s { noise_of(g, period, SEED ^ (0x51C + k as u32)) } else { Vec::new() }).collect();
    // (Only what the world's ground is made of, not a showcase's lawn.)
    let of = |period: i32, seed: u32| if world { noise_of(g, period, seed) } else { Vec::new() };
    let snow = of(1400, SEED ^ 0x5A0);
    let (dirt_a, dirt_b) = (of(1100, SEED ^ 0xD1), of(260, SEED ^ 0xD2));
    let (forest_a, forest_b) = (of(9000, SEED ^ 0xF0), of(2200, SEED ^ 0xF1));
    let (litter_a, litter_b) = (of(300, SEED ^ 0x117), of(90, SEED ^ 0x118));
    let line = if s > 64 { of(3000, SEED ^ 0x7E1) } else { Vec::new() };
    let clumps = if l == 0 && voxel_grass() { noise_of(g, 37, SEED ^ 0x7F) } else { Vec::new() };

    let mut crowns = Vec::new();
    let feats = features(l, cx, cz, &mut crowns);
    let mut t = Tile { h: vec![0.0; n * n], kind: vec![0; n * n], tuft: vec![0; n * n], cover: vec![0; n * n], hmin: f32::MAX, hmax: f32::MIN, feats, crowns };
    for z in 0..n {
        let pz = pos(oz, z);
        for x in 0..n {
            let px = pos(ox, x);
            let i = x + z * n;
            let h = base[i] + detail[i];
            t.h[i] = h;
            t.hmin = t.hmin.min(h);
            t.hmax = t.hmax.max(h);
            let hv = hash3(px, 17, pz, SEED ^ 0x51);
            // Higher up the grass gives way to bare rock on gentler and gentler slopes.
            // The line between the two wanders (a smooth noise, in tongues a
            // metre or so across with smaller ones on them). It used to be
            // drawn column by column with a random number: a band of single
            // cells of grass and of rock, which showed as a scatter of
            // triangles. `to_rock`: how far this column is from turning to
            // rock, in units of slope.
            let wander = 0.5 + 0.55 * wander_a[i] + 0.30 * wander_b[i];
            let rag: f32 = ROCK_RAGGED.iter().zip(&ragged).filter(|(_, n)| !n.is_empty()).map(|(&(_, amp), n)| n[i] * amp).sum();
            let to_rock = 0.8 - 0.45 * smoothstep(19000.0, 27000.0, h) - (slope[i] + wander * 0.18) + rag;
            let rocky = to_rock < 0.0;
            let kind = if scene() != Scene::World {
                crate::showcase::kind_at(px, pz)
            } else if h > SNOW_LINE + snow[i] * 1500.0 {
                if slope[i] > 1.5 { K_ROCK } else { K_SNOW }
            } else if h < WATER + 110.0 {
                K_SAND
            } else if let Some(bed) = crate::water::bed_kind(px, pz) {
                bed
            } else if rocky {
                K_ROCK
            } else if dirt_from(dirt_a[i], dirt_b[i]) > DIRT_AT {
                K_DIRT
            } else if s > 64 && h < treeline_from(line[i]) - 2500.0 && forest_from(forest_a[i], forest_b[i]) > 0.55 {
                K_FOREST
            } else if s <= 64 && forest_from(forest_a[i], forest_b[i]) > 0.45 && litter_from(litter_a[i], litter_b[i]) > LITTER_AT {
                K_LITTER
            } else {
                K_GRASS
            };
            t.kind[i] = kind;
            if kind == K_GRASS {
                // The turf thins out toward the rock, as it does toward bare
                // soil: where the slope steepens the soil is thin.
                let by_rock = if scene() == Scene::World { smoothstep(0.0, 0.10, to_rock) } else { 1.0 };
                let cover = if world { cover_from(dirt_from(dirt_a[i], dirt_b[i]), forest_from(forest_a[i], forest_b[i]), litter_from(litter_a[i], litter_b[i])) } else { grass_cover(px, pz) };
                t.cover[i] = (cover.min(by_rock) * 255.0) as u8;
            }
            if l == 0 && kind == K_GRASS && voxel_grass() {
                // Grass tufts: 1-3 cm blades, in clumps.
                // (Fewer toward bare ground.)
                let clump = (0.38 + 0.34 * clumps[i]) * (0.15 + 0.85 * t.cover[i] as f32 / 255.0);
                let r = ((hv >> 8) % 1000) as f32 / 1000.0;
                t.tuft[i] = if r < clump * 0.50 {
                    1
                } else if r < clump * 0.82 {
                    2
                } else if r < clump {
                    3
                } else {
                    0
                };
            }
        }
    }
    t
}

// --------------------------------------------------------------- materials ---

/// Where the grass gives way to rock, the line between them is broken up
/// by these noises (period in cm, and how far they move it, in units of
/// slope), as well as by its wander: near the line the rock comes up
/// through the turf in outcrops, and patches of soil and grass lie on the
/// rock, smaller and fewer the further from the line. With the wander alone
/// the two met at one long line, crisp and smooth. Each is left out where
/// the cells are too coarse to show it (as the ground's relief is).
const ROCK_RAGGED: [(i32, f32); 3] = [(60, 0.08), (14, 0.05), (5, 0.03)];

/// Natural material of the solid cell (x, y, z) at level `l`, given its column data.
pub fn natural(l: u32, x: i32, y: i32, z: i32, h: f32, kind: u8, tuft: u8) -> u8 {
    if y <= 0 {
        return BEDROCK;
    }
    let s = cell_size(l);
    let sf = s as f32;
    let (px, py, pz) = (x * s + s / 2, y * s + s / 2, z * s + s / 2);
    let yc = (y as f32 + 0.5) * sf;
    if l == 0 && yc >= h && voxel_grass() {
        // Above the terrain surface: a grass blade (or a flower on top of a tall one).
        let top0 = (h - 0.5).ceil() as i32;
        let flower = tuft == 3 && y == top0 + 2 && hash3(x, 5, z, SEED ^ 0xF10).is_multiple_of(9);
        return if flower { FLOWER } else { BLADE };
    }
    let depth = h - yc;
    match kind {
        K_GRASS if depth < sf.max(4.0) => return GRASS,
        K_FOREST if depth < sf => return FOREST,
        K_LITTER if depth < sf.max(4.0) => return LITTER,
        K_SAND if depth < sf.max(60.0) => return SAND,
        K_SNOW if depth < sf.max(25.0) => return SNOW,
        _ => {}
    }
    if kind == K_GRASS || kind == K_DIRT || kind == K_FOREST || kind == K_LITTER {
        let soil = 38.0 + (hash3(px >> 3, 3, pz >> 3, SEED ^ 0x50) % 22) as f32;
        if depth < soil {
            // (Pebbles as voxels only at 1 cm, for the voxel view. In the
            // mesh a pebble voxel came out as a pale triangle; there the
            // soil's stones are drawn by its shading: `mesh_albedo`.)
            return if l == 0 && voxel_grass() && hash3(px >> 1, py >> 1, pz >> 1, SEED ^ 0x9E).is_multiple_of(34) { PEBBLE } else { DIRT };
        }
    }
    if py < 3400 + (hash3(px >> 2, py >> 2, pz >> 2, SEED) % 24) as i32 {
        DEEPSLATE
    } else {
        STONE
    }
}

// ---------------------------------------------------------------- features ---

pub const SPHERE: u8 = 0; // ellipsoid with radii h; r > 0 makes it ragged (see `Prim::rough`)
/// A ragged ball reaches at most this many times its smooth radii.
const ROUGH_REACH: f32 = 1.45;
pub const BOX: u8 = 1; // half-extents h
pub const CYL: u8 = 2; // vertical cylinder: radius h.x, half-height h.y
pub const CONE: u8 = 3; // vertical cone: base centre c, base radius h.x, height h.y
pub const CAPSULE: u8 = 5; // rounded stick from c to c + h, radius r (trunks and branches)
pub const PRISM: u8 = 4; // roof shape, ridge along x: base centre c, half-length h.x, height h.y, half-width h.z
/// A stick that was cut through (felled.rs): as `CAPSULE`, but sawn off flat at its
/// start, at its end, or at both, where the rounded end of a capsule would stand out
/// of the cut by the stick's radius.
pub const STICK_FROM: u8 = 6;
pub const STICK_TO: u8 = 7;
pub const STICK_BOTH: u8 = 8;

/// A capsule or a sawn stick.
pub fn is_stick(shape: u8) -> bool {
    (CAPSULE..=STICK_BOTH).contains(&shape)
}

/// A solid shape placed in the world: part of a tree, a boulder, a wall, or a
/// player edit. `mat` 0 removes material instead. Shapes are applied in order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prim {
    pub c: Vec3,
    pub h: Vec3,
    pub mat: u8,
    pub shape: u8,
    /// Radius, for capsules.
    pub r: f32,
}

impl Prim {
    /// Does the shape's bounding box touch the box [lo, hi) (cm)?
    pub fn overlaps(&self, lo: Vec3, hi: Vec3) -> bool {
        let (c, m) = self.bounds();
        (c + m).cmpge(lo).all() && (c - m).cmplt(hi).all()
    }

    /// Centre and half-size of a box containing the shape (with 1 cm to spare).
    pub fn bounds(&self) -> (Vec3, Vec3) {
        if is_stick(self.shape) {
            (self.c + self.h * 0.5, self.h.abs() * 0.5 + self.r + 1.0)
        } else if self.shape == SPHERE && self.r > 0.0 {
            (self.c, self.h * ROUGH_REACH + 1.0)
        } else {
            (self.c, self.h + 1.0)
        }
    }

    pub fn capsule(a: Vec3, b: Vec3, r: f32, mat: u8) -> Prim {
        Prim { c: a, h: b - a, mat, shape: CAPSULE, r }
    }

    /// Signed distance to the surface (approximate), negative inside.
    /// A twig with no thickness: there for the leaves on it (`chunk::twig_leaves`)
    /// where the cells are too coarse to draw it, and never made into voxels.
    pub fn ghost(&self) -> bool {
        is_stick(self.shape) && self.r <= 0.0
    }

    pub fn dist(&self, p: Vec3) -> f32 {
        let d = p - self.c;
        let h = self.h;
        match self.shape {
            CAPSULE => (d - h * (d.dot(h) / h.length_squared()).clamp(0.0, 1.0)).length() - self.r,
            STICK_FROM | STICK_TO | STICK_BOTH => {
                // The capsule, and not beyond the plane of a sawn end.
                let len = h.length();
                let along = d.dot(h) / len;
                let mut v = (d - h * (along / len).clamp(0.0, 1.0)).length() - self.r;
                if self.shape != STICK_TO {
                    v = v.max(-along);
                }
                if self.shape != STICK_FROM {
                    v = v.max(along - len);
                }
                v
            }
            BOX => (d.abs() - h).max_element(),
            CYL => ((d.x * d.x + d.z * d.z).sqrt() - h.x).max(d.y.abs() - h.y),
            CONE => {
                let k = h.x * h.y / (h.x * h.x + h.y * h.y).sqrt();
                (((d.x * d.x + d.z * d.z).sqrt() / h.x + d.y / h.y - 1.0) * k).max(-d.y)
            }
            PRISM => {
                let k = h.z * h.y / (h.z * h.z + h.y * h.y).sqrt();
                ((d.z.abs() / h.z + d.y / h.y - 1.0) * k).max(-d.y).max(d.x.abs() - h.x)
            }
            _ if self.r > 0.0 => {
                // Far outside, the exact shape doesn't matter: skip the noise.
                let far = (d / (h * ROUGH_REACH)).length();
                if far > 1.25 {
                    return (far - 1.0) * h.min_element();
                }
                let (wide, top, bottom) = self.rough(p.x, p.z);
                let radii = Vec3::new(h.x * wide, h.y * if d.y > 0.0 { top } else { bottom }, h.z * wide);
                ((d / radii).length() - 1.0) * h.min_element()
            }
            _ => ((d / h).length() - 1.0) * h.min_element(),
        }
    }

    /// A ragged ball (`SPHERE` with `r` > 0): how much wider, and how much
    /// taller above and below its centre, it is in the column at world
    /// (x, z). Foliage clumps use this so they are lumpy masses with tufts
    /// hanging underneath, not smooth eggs. `r` >= 2 adds leaf-sized detail.
    fn rough(&self, x: f32, z: f32) -> (f32, f32, f32) {
        // (`r` = 3 is the body of a big crown: lumps the size of a bough's foliage.)
        let lobe = if self.r >= 4.0 { ((self.h.x.min(self.h.z) * 0.55) as i32).max(8) } else if self.r >= 3.0 { 150 } else { ((self.h.x.min(self.h.z) * 0.8) as i32).max(8) };
        // Each clump gets its own stretch of the noise.
        let (qx, qz) = ((x + self.c.y * 3.7) as i32, (z - self.c.y * 2.3) as i32);
        let n = noise3ch(qx, qz, lobe, SEED ^ 0x10B0);
        if self.r == 5.0 {
            // A birch's hanging foliage: narrow, ragged underneath.
            return ((1.0 + 0.34 * n[0]).clamp(0.6, ROUGH_REACH), (0.85 + 0.30 * n[1]).clamp(0.5, ROUGH_REACH), (1.0 + 0.50 * n[2]).clamp(0.45, ROUGH_REACH));
        }
        if self.r == 4.0 {
            // The mass of leaves round a spray of twigs: lumpy, domed on
            // top, and cut short underneath.
            return ((1.0 + 0.36 * n[0]).clamp(0.6, ROUGH_REACH), (1.0 + 0.40 * n[1]).clamp(0.5, ROUGH_REACH), (0.42 + 0.22 * n[2]).clamp(0.2, 1.0));
        }
        let (mut wide, mut top, mut bottom) = (0.34 * n[0], 0.44 * n[1], 0.60 * n[2]);
        if self.r == 2.0 {
            let f = noise3ch(qx, qz, 13, SEED ^ 0x10B1);
            wide += 0.10 * f[0];
            top += 0.16 * f[1];
            bottom += 0.22 * f[2];
        }
        ((1.0 + wide).clamp(0.6, ROUGH_REACH), (1.0 + top).clamp(0.5, ROUGH_REACH), (1.0 + bottom).clamp(0.45, ROUGH_REACH))
    }

    /// The vertical extent (world y, cm) of the shape above the point (dx, dz) from its centre.
    pub fn span(&self, dx: f32, dz: f32) -> Option<(f32, f32)> {
        let (c, h) = (self.c, self.h);
        match self.shape {
            CAPSULE | STICK_FROM | STICK_TO | STICK_BOTH => {
                // Vertical line against a slanted cylinder (a quadratic in y), clipped
                // to the stick's length, plus the two rounded ends.
                let r = self.r;
                let len = h.length();
                let u = h / len;
                let w0 = Vec3::new(dx, 0.0, dz);
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                let k2 = 1.0 - u.y * u.y;
                let wu = w0.dot(u);
                if k2 > 1e-5 {
                    let bq = -wu * u.y;
                    let disc = bq * bq - k2 * (w0.length_squared() - wu * wu - r * r);
                    if disc >= 0.0 {
                        let (mut y1, mut y2) = ((-bq - disc.sqrt()) / k2, (-bq + disc.sqrt()) / k2);
                        if u.y.abs() > 1e-5 {
                            let (ya, yb) = (-wu / u.y, (len - wu) / u.y);
                            y1 = y1.max(ya.min(yb));
                            y2 = y2.min(ya.max(yb));
                        } else if wu < 0.0 || wu > len {
                            y2 = y1 - 1.0;
                        }
                        if y1 <= y2 {
                            (lo, hi) = (y1, y2);
                        }
                    }
                } else if w0.length_squared() <= r * r {
                    (lo, hi) = (h.y.min(0.0), h.y.max(0.0));
                }
                // (A sawn end has no rounded cap: the cylinder stops at its plane.)
                let sawn = [self.shape == STICK_FROM || self.shape == STICK_BOTH, self.shape == STICK_TO || self.shape == STICK_BOTH];
                for (e, sawn) in [Vec3::ZERO, h].into_iter().zip(sawn) {
                    let q = r * r - (dx - e.x) * (dx - e.x) - (dz - e.z) * (dz - e.z);
                    if q >= 0.0 && !sawn {
                        lo = lo.min(e.y - q.sqrt());
                        hi = hi.max(e.y + q.sqrt());
                    }
                }
                (lo <= hi).then_some((c.y + lo, c.y + hi))
            }
            BOX => (dx.abs() <= h.x && dz.abs() <= h.z).then_some((c.y - h.y, c.y + h.y)),
            CYL => (dx * dx + dz * dz <= h.x * h.x).then_some((c.y - h.y, c.y + h.y)),
            CONE => {
                let r = (dx * dx + dz * dz).sqrt();
                (r < h.x).then(|| (c.y, c.y + h.y * (1.0 - r / h.x)))
            }
            PRISM => (dx.abs() <= h.x && dz.abs() < h.z).then(|| (c.y, c.y + h.y * (1.0 - dz.abs() / h.z))),
            _ if self.r > 0.0 => {
                let (wide, top, bottom) = self.rough(c.x + dx, c.z + dz);
                let q = 1.0 - (dx / (h.x * wide)).powi(2) - (dz / (h.z * wide)).powi(2);
                (q >= 0.0).then(|| (c.y - h.y * bottom * q.sqrt(), c.y + h.y * top * q.sqrt()))
            }
            _ => {
                let q = 1.0 - (dx / h.x) * (dx / h.x) - (dz / h.z) * (dz / h.z);
                (q >= 0.0).then(|| (c.y - h.y * q.sqrt(), c.y + h.y * q.sqrt()))
            }
        }
    }
}

/// Where the demo house stands (cm): a gentle slope above a lake.
pub const HOUSE_X: i32 = -10800;
pub const HOUSE_Z: i32 = 47600;

/// The lamp inside the house, relative to the middle of its floor (cm).
pub const LAMP_POS: [f32; 3] = [0.0, 226.0, 236.0];

/// Floor level of the house.
pub fn house_floor() -> f32 {
    surface_height(HOUSE_X, HOUSE_Z) + 22.0
}

/// A stone cottage: plinth, plank floor, four walls with a door and windows,
/// gables, a pitched roof open to the room below, and a chimney.
fn house(out: &mut Vec<Prim>) {
    let o = Vec3::new(HOUSE_X as f32, house_floor(), HOUSE_Z as f32);
    let mut add = |c: [f32; 3], h: [f32; 3], mat: u8, shape: u8| {
        out.push(Prim { c: o + Vec3::from(c), h: Vec3::from(h), mat, shape, r: 0.0 });
    };
    add([0.0, 290.0, 0.0], [420.0, 290.0, 340.0], AIR, BOX); // clear the site
    add([0.0, -160.0, 0.0], [384.0, 160.0, 304.0], WALL, BOX); // plinth, reaching into the ground
    add([0.0, -14.0, -332.0], [84.0, 10.0, 28.0], WALL, BOX); // door step
    add([0.0, 4.0, 0.0], [360.0, 4.0, 280.0], PLANK, BOX); // floor
    for sz in [-1.0f32, 1.0] {
        add([0.0, 158.0, sz * 268.0], [360.0, 150.0, 12.0], WALL, BOX); // long walls
        add([sz * 348.0, 158.0, 0.0], [12.0, 150.0, 280.0], WALL, BOX); // end walls
        add([sz * 348.0, 308.0, 0.0], [12.0, 232.0, 280.0], WALL, PRISM); // gables
    }
    add([0.0, 308.0, 0.0], [408.0, 258.0, 324.0], ROOF, PRISM); // roof
    add([0.0, 304.0, 0.0], [336.0, 236.0, 292.0], AIR, PRISM); // ...hollow inside
    add([0.0, 112.0, -268.0], [48.0, 104.0, 20.0], AIR, BOX); // door
    for sx in [-1.0f32, 1.0] {
        add([sx * 208.0, 164.0, -268.0], [44.0, 52.0, 20.0], AIR, BOX); // front windows
        add([sx * 348.0, 164.0, 0.0], [20.0, 52.0, 64.0], AIR, BOX); // side windows
    }
    add([0.0, 164.0, 268.0], [72.0, 52.0, 20.0], AIR, BOX); // back window
    add([228.0, 470.0, 150.0], [28.0, 170.0, 28.0], WALL, BOX); // chimney
    add([228.0, 600.0, 150.0], [16.0, 44.0, 16.0], AIR, BOX); // ...with a flue
    add([LAMP_POS[0], LAMP_POS[1], LAMP_POS[2] + 8.0], [4.0, 4.0, 8.0], PLANK, BOX); // lamp bracket
    add(LAMP_POS, [8.0, 10.0, 8.0], LAMP, BOX); // the lamp
}

pub fn near_house(x: i32, z: i32, r: i32) -> bool {
    (x - HOUSE_X).abs() < 384 + r && (z - HOUSE_Z).abs() < 304 + r
}

#[inline]
fn rnd(h: u32, shift: u32) -> f32 {
    ((h >> shift) & 1023) as f32 / 1023.0
}

/// Boulders: half-buried stone blobs, more of them where the ground is rocky.
fn boulder(gx: i32, gz: i32, min_r: f32, out: &mut Vec<Prim>) {
    const G: i32 = 192;
    let h = hash3(gx, 55, gz, SEED ^ 0xB0D);
    let (x, z) = (gx * G + (h % G as u32) as i32, gz * G + ((h >> 8) % G as u32) as i32);
    let rocky = smoothstep(0.0, 0.5, noise2i(x, z, 3000, SEED ^ 0xB1) + 0.5 * noise2i(x, z, 700, SEED ^ 0xB2));
    let chance = 0.05 + rocky * 0.40;
    let roll = rnd(h, 16);
    if roll >= chance + 0.40 || near_house(x, z, 150) {
        return;
    }
    let t = rnd(h, 22);
    let mut r = 14.0 + t * t * t * 150.0 + rocky * 14.0;
    if roll >= chance {
        r = 7.0 + t * 20.0; // a shore pebble, if this turns out to be a shore
    }
    if r < min_r {
        return;
    }
    // None in a river's bed or reaching into it (the largest lobe ends 2.3 radii from the middle).
    if crate::water::near_bed(x, z, r * 2.3) {
        return;
    }
    let ground = surface_height(x, z);
    if roll >= chance && ground > WATER + 170.0 {
        return;
    }
    let h3 = hash3(gx, 56, gz, SEED ^ 0xB0E);
    let size = Vec3::new(r * (0.8 + rnd(h3, 0) * 0.5), r * (0.55 + rnd(h3, 10) * 0.3), r * (0.8 + rnd(h3, 20) * 0.5));
    let c = Vec3::new(x as f32, ground + size.y * 0.25, z as f32);
    out.push(Prim { c, h: size, mat: STONE, shape: SPHERE, r: 0.0 });
    // Two smaller lobes make the outline irregular instead of egg-shaped.
    for i in 0..2 {
        let hl = hash3(gx, 57 + i, gz, SEED ^ 0xB0F);
        let a = rnd(hl, 0) * TURN;
        let k = 0.50 + rnd(hl, 10) * 0.25;
        let off = Vec3::new(a.cos() * size.x * 0.55, (rnd(hl, 20) - 0.3) * size.y * 0.6, a.sin() * size.z * 0.55);
        out.push(Prim { c: c + off, h: size * k, mat: STONE, shape: SPHERE, r: 0.0 });
    }
}

/// Small stones lying in the soil, 1 to 8 cm across, where the cells are
/// 1 cm (coarser ones cannot draw them: they fade out where the 1 cm ring
/// hands over). One may lie in each square of `STONE_GRID`, more often
/// where the ground is rocky, as the boulders are; none in a river's bed or
/// by the house. Each is sunk into the ground, its finest relief counted.
const STONE_GRID: i32 = 40;

fn stones((x0, z0): (i32, i32), (x1, z1): (i32, i32), out: &mut Vec<Prim>) {
    const G: i32 = STONE_GRID;
    for gz in (z0 - 8).div_euclid(G)..=(z1 + 8).div_euclid(G) {
        for gx in (x0 - 8).div_euclid(G)..=(x1 + 8).div_euclid(G) {
            let h = hash3(gx, 91, gz, SEED ^ 0x570E);
            let (x, z) = (gx * G + (h % G as u32) as i32, gz * G + ((h >> 8) % G as u32) as i32);
            let rocky = smoothstep(0.0, 0.5, noise2i(x, z, 3000, SEED ^ 0xB1) + 0.5 * noise2i(x, z, 700, SEED ^ 0xB2));
            if rnd(h, 16) >= 0.3 + 0.6 * rocky {
                continue;
            }
            let t = rnd(h, 22);
            let r = 0.6 + t * t * 3.4;
            if near_house(x, z, 60) || crate::water::near_bed(x, z, r * 2.0) {
                continue;
            }
            let h3 = hash3(gx, 92, gz, SEED ^ 0x570F);
            let size = Vec3::new(r * (0.8 + rnd(h3, 0) * 0.5), r * (0.45 + rnd(h3, 10) * 0.3), r * (0.8 + rnd(h3, 20) * 0.5));
            let ground = surface_height(x, z) + fine_relief(x, z);
            out.push(Prim { c: Vec3::new(x as f32, ground - size.y * 0.35, z as f32), h: size, mat: STONE, shape: SPHERE, r: 0.0 });
        }
    }
}

/// Everything placed on the terrain that can touch chunk column (cx, cz) at level `l`.
/// Pure function of position, so every chunk sees the same trees and walls.
/// Levels too coarse to show a feature leave it out.
/// `crowns` is given the masses of foliage whose fallen leaves reach the column.
pub fn features(l: u32, cx: i32, cz: i32, crowns: &mut Vec<Prim>) -> Vec<Prim> {
    let s = cell_size(l);
    let mut out = Vec::new();
    if s > 256 {
        return out;
    }
    // Four cells to spare: a shape counts up to two cells outside its
    // bounding box (see `density` in chunk.rs), and two neighbouring chunks
    // must both know of it or their meshes do not join.
    let (x0, z0) = ((cx * CHUNK - 4) * s, (cz * CHUNK - 4) * s);
    let (x1, z1) = ((cx * CHUNK + CHUNK + 4) * s, (cz * CHUNK + CHUNK + 4) * s);
    let lo = Vec3::new(x0 as f32, -1e9, z0 as f32);
    let hi = Vec3::new(x1 as f32, 1e9, z1 as f32);
    if scene() != Scene::World {
        crate::showcase::shapes(s, (x0, z0), (x1, z1), &mut out);
        return out;
    }
    let mut all = Vec::new();
    if s > 64 {
        // Far away only the big trees still show (as one shape each).
        crate::trees::place(s, (x0, z0), (x1, z1), &mut out);
        return out;
    }
    if x0 < HOUSE_X + 440 && x1 > HOUSE_X - 440 && z0 < HOUSE_Z + 380 && z1 > HOUSE_Z - 380 {
        house(&mut all);
    }
    {
        let min_r = if s <= 4 { 0.0 } else if s <= 16 { 30.0 } else { 80.0 };
        let (g, m) = (192, 260);
        for gz in (z0 - m).div_euclid(g)..=(z1 + m).div_euclid(g) {
            for gx in (x0 - m).div_euclid(g)..=(x1 + m).div_euclid(g) {
                boulder(gx, gz, min_r, &mut all);
            }
        }
    }
    if s <= 1 {
        stones((x0, z0), (x1, z1), &mut all);
    }
    crate::trees::place_with_crowns(s, (x0, z0), (x1, z1), &mut all, Some(crowns));
    out.extend(all.into_iter().filter(|p| p.overlaps(lo, hi)));
    out
}

/// The solid things placed on the terrain that can touch the box x0..x1, z0..z1 (cm), as
/// cells `s` cm wide have them: what a falling tree can come down on (fall.rs).
pub fn placed(s: i32, (x0, z0): (i32, i32), (x1, z1): (i32, i32)) -> Vec<Prim> {
    let mut all = Vec::new();
    if scene() != Scene::World {
        crate::showcase::shapes(s, (x0, z0), (x1, z1), &mut all);
        return all;
    }
    if x0 < HOUSE_X + 440 && x1 > HOUSE_X - 440 && z0 < HOUSE_Z + 380 && z1 > HOUSE_Z - 380 {
        house(&mut all);
    }
    let (g, m) = (192, 260);
    for gz in (z0 - m).div_euclid(g)..=(z1 + m).div_euclid(g) {
        for gx in (x0 - m).div_euclid(g)..=(x1 + m).div_euclid(g) {
            boulder(gx, gz, 30.0, &mut all);
        }
    }
    crate::trees::place(s, (x0, z0), (x1, z1), &mut all);
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table gives what the `match` it replaced gave, bit for bit.
    #[test]
    /// The noises worked out over a grid (`noise2i_grid` and what is built
    /// on it) are the very numbers the point-by-point functions give, at
    /// every step from finer than the lattice to much coarser, and on both
    /// sides of zero.
    fn grids_are_the_points() {
        for (x0, z0) in [(900, -11200), (-7_000_123, 3_000_457), (0, 0), (HOUSE_X - 300, HOUSE_Z - 300)] {
            for step in [4, 16, 64, 256, 1024] {
                let g = Grid { x0, z0, step, nx: 23, nz: 17 };
                let at = |i: usize| (x0 + (i % g.nx) as i32 * step, z0 + (i / g.nx) as i32 * step);
                for period in [24, 37, 400, 9000, 81920] {
                    let mut out = vec![0f32; g.len()];
                    noise2i_grid(g, period, SEED ^ 0x51A, &mut out);
                    for (i, v) in out.iter().enumerate() {
                        let (x, z) = at(i);
                        assert_eq!(v.to_bits(), noise2i(x, z, period, SEED ^ 0x51A).to_bits(), "noise, period {period}, step {step}, at {x},{z}");
                    }
                }
                for (i, v) in base_height_grid(g).iter().enumerate() {
                    let (x, z) = at(i);
                    assert_eq!(v.to_bits(), base_height(x, z).to_bits(), "height, step {step}, at {x},{z}");
                }
                let mut fine = vec![0f32; g.len()];
                add_fine_relief_grid(g, &mut fine);
                for (i, v) in fine.iter().enumerate() {
                    let (x, z) = at(i);
                    assert_eq!(v.to_bits(), fine_relief(x, z).to_bits(), "fine relief, step {step}, at {x},{z}");
                }
                for s in [4, 16, 64, 256] {
                    for (i, v) in detail_height_grid(g, s).iter().enumerate() {
                        let (x, z) = at(i);
                        assert_eq!(v.to_bits(), detail_height(x, z, s).to_bits(), "detail, cells {s}, step {step}, at {x},{z}");
                    }
                }
            }
        }
    }

    #[test]
    fn grad2_is_what_it_was() {
        let was = |h: u32, x: f32, y: f32| match h & 7 {
            0 => x + y,
            1 => -x + y,
            2 => x - y,
            3 => -x - y,
            4 => x * GRAD_AXIS,
            5 => -x * GRAD_AXIS,
            6 => y * GRAD_AXIS,
            _ => -y * GRAD_AXIS,
        };
        let vals = [0.0f32, -0.0, 1.0, -1.0, 0.5, -0.5, 0.123, -0.987, 1.0 / 3.0, 31.0 / 130.0 - 1.0];
        for h in 0..8 {
            for x in vals {
                for y in vals {
                    assert_eq!(grad2(h, x, y).to_bits(), was(h, x, y).to_bits(), "gradient {h} of ({x}, {y})");
                }
            }
        }
    }
}



