//! The viewer (`viewer`, see src/bin): instead of the generated world, a
//! flat lawn with one sample per plot: the materials in a row along x, and
//! the trees in a second row 300 m behind it. Everything else is the real
//! thing: the same chunks, meshes, lighting and shaders draw them, so what
//! you see here is what the world shows.
//!
//! The terrain generator asks here what the ground is made of and what
//! stands on it whenever a scene other than the world is chosen
//! (`terrain::set_scene`). lib.rs lists the samples down the left of the
//! window and turns the camera round the one that is chosen.

use crate::terrain::{self as t, Prim};
use crate::trees::{self, Species};
use glam::{DVec3, Vec3};

/// Which scene the program shows.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Scene {
    World = 0,
    Viewer = 1,
}

/// The lawn's height, cm: well above the water line.
pub const GROUND: f32 = t::WATER + 900.0;

/// A material sample: what the ground of its plot is, and what stands on it.
struct Sample {
    name: &'static str,
    kind: u8,
    /// Material of the things on the plot (0: nothing, the ground is the sample).
    mat: u8,
    /// 1: a ball, 2: a wall, 3: a ball and a wall, 4: a trunk.
    form: u8,
}

const MATERIALS: [Sample; 15] = [
    Sample { name: "LIMESTONE", kind: t::K_ROCK, mat: t::STONE, form: 3 },
    Sample { name: "SOIL", kind: t::K_DIRT, mat: t::DIRT, form: 1 },
    Sample { name: "GRASS", kind: t::K_GRASS, mat: 0, form: 0 },
    Sample { name: "LEAF LITTER", kind: t::K_LITTER, mat: 0, form: 0 },
    Sample { name: "SAND", kind: t::K_SAND, mat: t::SAND, form: 1 },
    Sample { name: "SNOW", kind: t::K_SNOW, mat: t::SNOW, form: 1 },
    Sample { name: "DEEPSLATE", kind: t::K_GRASS, mat: t::DEEPSLATE, form: 3 },
    Sample { name: "PEBBLE", kind: t::K_GRASS, mat: t::PEBBLE, form: 1 },
    Sample { name: "BRICK", kind: t::K_GRASS, mat: t::BRICK, form: 2 },
    Sample { name: "STONE WALL", kind: t::K_GRASS, mat: t::WALL, form: 2 },
    Sample { name: "PLANKS", kind: t::K_GRASS, mat: t::PLANK, form: 2 },
    Sample { name: "ROOF TILES", kind: t::K_GRASS, mat: t::ROOF, form: 2 },
    Sample { name: "OAK BARK", kind: t::K_GRASS, mat: t::BARK, form: 4 },
    Sample { name: "BIRCH BARK", kind: t::K_GRASS, mat: t::BIRCH, form: 4 },
    Sample { name: "PINE BARK", kind: t::K_GRASS, mat: t::PINE_BARK, form: 4 },
];
/// Plots are this far apart, cm; a sample's ground is a disc this wide.
const PLOT: i32 = 800;
const DISC: f32 = 290.0;

/// A tree of the row: species, age (1 = full grown), seed.
const TREES: [(&str, Species, f32, u32); 12] = [
    ("OAK", Species::Oak, 1.0, 0x0A4),
    ("OAK HALF GROWN", Species::Oak, 0.6, 0x1B7),
    ("OAK YOUNG", Species::Oak, 0.3, 0x2C9),
    ("BIRCH", Species::Birch, 1.0, 0x311),
    ("BIRCH YOUNG", Species::Birch, 0.6, 0x4E2),
    ("CAMPHOR", Species::Camphor, 1.0, 0x5F3),
    ("PINE", Species::Pine, 1.0, 0x6A4),
    ("PINE YOUNG", Species::Pine, 0.6, 0x7B5),
    ("FIR", Species::Fir, 1.0, 0x8C6),
    ("FIR YOUNG", Species::Fir, 0.6, 0x9D7),
    ("BUSH", Species::Bush, 1.0, 0xAE8),
    ("OAK ANOTHER", Species::Oak, 0.9, 0xBF9),
];
const TREE_PLOT: i32 = 4200;
/// The row of trees is this far behind the row of materials, cm.
const TREE_ROW: i32 = 30000;

/// The samples come in groups, listed one after the other: each group's
/// heading and how many samples it has.
pub const GROUPS: [(&str, usize); 2] = [("TEXTURES", MATERIALS.len()), ("TREES", TREES.len())];

/// How many samples there are.
pub fn count() -> usize {
    MATERIALS.len() + TREES.len()
}

pub fn name(i: usize) -> &'static str {
    if i < MATERIALS.len() { MATERIALS[i].name } else { TREES[i - MATERIALS.len()].0 }
}

/// How to look at sample `i` to begin with: the point the camera turns
/// round (cm), and how far from it the camera starts.
pub fn subject(i: usize) -> (DVec3, f32) {
    if let Some(k) = i.checked_sub(MATERIALS.len()) {
        // The tree's own size: its shapes are grown (coarsely) and measured.
        let (_, sp, age, seed) = TREES[k];
        let x = k as i32 * TREE_PLOT;
        let mut shapes = Vec::new();
        trees::grow(sp, Vec3::new(x as f32, GROUND, TREE_ROW as f32), seed, age, 16, &mut shapes);
        let (mut top, mut wide) = (GROUND + 100.0, 100.0f32);
        for p in &shapes {
            let (c, m) = p.bounds();
            top = top.max(c.y + m.y);
            wide = wide.max((c.x - x as f32).abs() + m.x).max((c.z - TREE_ROW as f32).abs() + m.z);
        }
        let tall = top - GROUND;
        // (Far enough for the whole of it to stand in the window.)
        (DVec3::new(x as f64, (GROUND + tall * 0.5) as f64, TREE_ROW as f64), tall.max(wide * 1.4) * 1.05 + 150.0)
    } else {
        (DVec3::new((i as i32 * PLOT) as f64, GROUND as f64 + 75.0, 70.0), 430.0)
    }
}

/// The material sample whose disc of ground holds (x, z), and how far inside
/// the disc's edge the point is (cm).
fn sample_at(x: i32, z: i32) -> Option<(&'static Sample, f32)> {
    let i = (x + PLOT / 2).div_euclid(PLOT);
    if i < 0 || i as usize >= MATERIALS.len() {
        return None;
    }
    let d = DISC - (((x - i * PLOT) as f32).powi(2) + (z as f32).powi(2)).sqrt();
    (d > 0.0).then_some((&MATERIALS[i as usize], d))
}

/// What the ground is at (x, z): a `terrain::K_*`.
pub fn kind_at(x: i32, z: i32) -> u8 {
    sample_at(x, z).map_or(t::K_GRASS, |(s, _)| s.kind)
}

/// How well the grass grows at (x, z) (see `terrain::grass_cover`): it thins
/// out toward the discs of bare soil, of leaf litter and of rock, as it does in the world.
pub fn grass_cover(x: i32, z: i32) -> f32 {
    let i = (x + PLOT / 2).div_euclid(PLOT);
    if i < 0 || i as usize >= MATERIALS.len() || !matches!(MATERIALS[i as usize].kind, t::K_DIRT | t::K_LITTER | t::K_ROCK) {
        return 1.0;
    }
    let out = (((x - i * PLOT) as f32).powi(2) + (z as f32).powi(2)).sqrt() - DISC;
    t::smoothstep(0.0, 110.0, out)
}

/// The shapes that stand on the lawn and reach into the box (x0, z0)..(x1, z1), for cells of `s` cm.
pub fn shapes(s: i32, (x0, z0): (i32, i32), (x1, z1): (i32, i32), out: &mut Vec<Prim>) {
    let (lo, hi) = (Vec3::new(x0 as f32, -1e9, z0 as f32), Vec3::new(x1 as f32, 1e9, z1 as f32));
    let mut all = Vec::new();
    if z0 <= 400 && z1 >= -400 {
        for (i, m) in MATERIALS.iter().enumerate() {
            let cx = (i as i32 * PLOT) as f32;
            if cx + 400.0 < lo.x || cx - 400.0 > hi.x {
                continue;
            }
            if m.form & 1 != 0 {
                // A ball, half a metre high, standing a little into the ground.
                let r = 55.0;
                all.push(Prim { c: Vec3::new(cx - if m.form == 3 { 105.0 } else { 0.0 }, GROUND + r * 0.8, 20.0), h: Vec3::splat(r), mat: m.mat, shape: t::SPHERE, r: 0.0 });
            }
            if m.form & 2 != 0 {
                // A wall two metres high: a face seen square on, an edge, a top.
                all.push(Prim { c: Vec3::new(cx + if m.form == 3 { 60.0 } else { 0.0 }, GROUND + 95.0, 170.0), h: Vec3::new(120.0, 105.0, 22.0), mat: m.mat, shape: t::BOX, r: 0.0 });
            }
            if m.form == 4 {
                all.push(Prim::capsule(Vec3::new(cx, GROUND - 30.0, 60.0), Vec3::new(cx, GROUND + 330.0, 60.0), 40.0, m.mat));
            }
        }
    }
    for (i, &(_, sp, age, seed)) in TREES.iter().enumerate() {
        let x = i as i32 * TREE_PLOT;
        let m = (trees::spread(sp) * 1.4) as i32 + 64;
        if x + m < x0 || x - m > x1 || TREE_ROW + m < z0 || TREE_ROW - m > z1 {
            continue;
        }
        trees::grow(sp, Vec3::new(x as f32, t::surface_height(x, TREE_ROW), TREE_ROW as f32), seed, age, s, &mut all);
    }
    out.extend(all.into_iter().filter(|p| p.overlaps(lo, hi)));
}
