//! Trees, grown from a few numbers per species.
//!
//! A tree is a list of simple solid shapes (`Prim`): sticks for the trunk and
//! boughs, flattened balls for the clumps of foliage. The terrain code turns
//! them into voxels like everything else, so trees cast shadows, can be dug
//! into and are meshed with the ground.
//!
//! The foliage is built the way a background painter blocks it in: not
//! leaves but *clumps*, one or more at the end of every bough, each lit on
//! top and dark underneath, with sky showing between them.
//!
//! Everything is a pure function of position: every chunk and every level of
//! detail grows the same tree. Coarser levels get the same tree with fewer
//! shapes (`Sink`): thin sticks are left out, small clumps are merged.

use crate::terrain::{self as t, CONE, Prim, SPHERE};
use glam::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Species {
    /// Broad dome on a short thick trunk.
    Oak,
    /// The giant of the forest: a huge spreading crown, rare.
    Camphor,
    /// Slender, tall and narrow, with small light clumps.
    Birch,
    /// Leaning trunk, flat pads of needles on level boughs.
    Pine,
    /// Tall cone of drooping tiers, for the heights.
    Fir,
    /// No trunk to speak of: a few clumps on the ground.
    Bush,
}

/// The numbers that make a species. Lengths are fractions of the height.
struct Form {
    height: (f32, f32),  // cm, full-grown
    girth: f32,          // trunk radius at the foot
    fork: (f32, f32),    // where the boughs leave the trunk
    boughs: (u32, u32),
    reach: (f32, f32),   // bough length
    pitch: (f32, f32),   // bough angle above level (radians)
    rise: f32,           // how much a bough curves upward along its length
    clump: f32,          // foliage clump radius
    flat: f32,           // clump height / width
    lean: f32,           // how far the trunk leans and wanders
    leaf: u8,
}

fn form(sp: Species) -> Form {
    match sp {
        Species::Oak => Form { height: (1100.0, 1900.0), girth: 0.024, fork: (0.26, 0.38), boughs: (5, 7), reach: (0.32, 0.44), pitch: (0.25, 0.80), rise: 0.40, clump: 0.125, flat: 0.68, lean: 0.07, leaf: t::LEAVES },
        Species::Camphor => Form { height: (2400.0, 3300.0), girth: 0.030, fork: (0.22, 0.32), boughs: (7, 9), reach: (0.36, 0.46), pitch: (0.20, 0.85), rise: 0.45, clump: 0.105, flat: 0.72, lean: 0.05, leaf: t::LEAVES },
        Species::Birch => Form { height: (900.0, 1500.0), girth: 0.012, fork: (0.40, 0.55), boughs: (4, 6), reach: (0.15, 0.22), pitch: (0.70, 1.10), rise: 0.20, clump: 0.085, flat: 1.00, lean: 0.05, leaf: t::LEAVES },
        Species::Pine => Form { height: (800.0, 1500.0), girth: 0.020, fork: (0.50, 0.65), boughs: (4, 6), reach: (0.28, 0.40), pitch: (-0.05, 0.30), rise: 0.10, clump: 0.150, flat: 0.36, lean: 0.24, leaf: t::NEEDLES },
        Species::Fir => Form { height: (1400.0, 2700.0), girth: 0.016, fork: (0.12, 0.18), boughs: (7, 10), reach: (0.17, 0.22), pitch: (0.0, 0.0), rise: 0.0, clump: 0.0, flat: 0.0, lean: 0.03, leaf: t::NEEDLES },
        Species::Bush => Form { height: (110.0, 260.0), girth: 0.03, fork: (0.2, 0.3), boughs: (3, 6), reach: (0.35, 0.60), pitch: (0.2, 0.9), rise: 0.0, clump: 0.33, flat: 0.80, lean: 0.0, leaf: t::LEAVES },
    }
}

/// Repeatable random numbers for one tree.
struct Rng(u32);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = t::hash3(self.0 as i32, 0x51, 7, 0x7EE5);
        (self.0 >> 8) as f32 / 16_777_216.0
    }
    fn range(&mut self, (a, b): (f32, f32)) -> f32 {
        a + (b - a) * self.unit()
    }
    fn count(&mut self, (a, b): (u32, u32)) -> u32 {
        a + (self.unit() * (b - a + 1) as f32) as u32
    }
    /// A level direction.
    fn around(&mut self) -> Vec3 {
        let a = self.unit() * t::TURN;
        Vec3::new(a.cos(), 0.0, a.sin())
    }
}

/// Collects a tree's shapes at a level of detail with cells `s` cm wide:
/// what is too thin to fill a cell is left out, and foliage clumps too small
/// to show are merged into one shape that covers them.
struct Sink<'a> {
    s: f32,
    out: &'a mut Vec<Prim>,
    leaf: u8,
    /// Bounding box of the clumps merged so far.
    merged: Option<(Vec3, Vec3)>,
}

impl Sink<'_> {
    fn stick(&mut self, a: Vec3, b: Vec3, r: f32) {
        if r >= self.s * 0.3 {
            self.out.push(Prim::capsule(a, b, r, t::BARK));
        }
    }

    fn clump(&mut self, c: Vec3, radii: Vec3) {
        // From 64 cm cells up, clumps only keep their identity if they are a
        // good cell wide; at 2.5 m cells a whole crown is one shape.
        if self.s <= 16.0 || (self.s <= 64.0 && radii.min_element() >= self.s * 0.75) {
            // Smooth clumps for now. `r` = 1 makes them lumpy and 2 adds
            // leaf-sized tufts (see `Prim::rough`), but covered in leaf
            // cards that read as balls of polygons: to be revisited.
            let rough = 0.0;
            self.out.push(Prim { c, h: radii, mat: self.leaf, shape: SPHERE, r: rough });
        } else {
            let (lo, hi) = self.merged.unwrap_or((c, c));
            self.merged = Some((lo.min(c - radii * 0.8), hi.max(c + radii * 0.8)));
        }
    }

    /// Ends a bough: up to 64 cm cells its small clumps merge into one
    /// shape of their own, so a far crown is still several masses.
    fn group(&mut self) {
        if self.s <= 64.0 {
            self.finish();
        }
    }

    fn finish(&mut self) {
        if let Some((lo, hi)) = self.merged.take() {
            let radii = (hi - lo) * 0.5;
            if radii.min_element() >= self.s * 0.45 {
                self.out.push(Prim { c: (lo + hi) * 0.5, h: radii, mat: self.leaf, shape: SPHERE, r: 0.0 });
            }
        }
    }
}

/// Grows one tree standing at `foot` (cm) into `out`, for cells `s` cm wide.
/// `age` scales it: 1 = full-grown, 0.3 = a young tree.
pub fn grow(sp: Species, foot: Vec3, seed: u32, age: f32, s: i32, out: &mut Vec<Prim>) {
    let f = form(sp);
    let mut rng = Rng(seed);
    let ht = rng.range(f.height) * age;
    // Young trees are thinner for their height, and have fewer boughs.
    let r0 = ht * f.girth * (0.6 + 0.4 * age);
    let lean = rng.around() * f.lean * rng.unit();
    let up = (Vec3::Y + lean).normalize();
    let mut sink = Sink { s: s as f32, out, leaf: f.leaf, merged: None };

    if sp == Species::Bush {
        // Three habits: a rounded shrub of many small clumps, a low
        // spreading one, and a tall one on bare leaning stems.
        match seed % 3 {
            0 => {
                for _ in 0..rng.count((6, 9)) {
                    let rc = ht * rng.range((0.17, 0.30));
                    let c = foot + rng.around() * ht * rng.range((0.0, 0.45)) + Vec3::Y * rng.range((rc * 0.5, ht * 0.75));
                    sink.stick(foot - Vec3::Y * 8.0, c, 2.5);
                    sink.clump(c, Vec3::new(rc * rng.range((0.8, 1.3)), rc * rng.range((0.6, 0.95)), rc * rng.range((0.8, 1.3))));
                }
            }
            1 => {
                for _ in 0..rng.count((5, 8)) {
                    let rc = ht * rng.range((0.20, 0.34));
                    let c = foot + rng.around() * ht * rng.range((0.1, 0.95)) + Vec3::Y * rc * rng.range((0.25, 0.6));
                    sink.stick(foot - Vec3::Y * 8.0, c, 2.5);
                    sink.clump(c, Vec3::new(rc * rng.range((0.9, 1.4)), rc * 0.5, rc * rng.range((0.9, 1.4))));
                }
            }
            _ => {
                let tall = ht * 1.7;
                for _ in 0..rng.count((4, 6)) {
                    let top = foot + rng.around() * tall * rng.range((0.15, 0.45)) + Vec3::Y * tall * rng.range((0.65, 1.0));
                    let elbow = foot.lerp(top, 0.5) + rng.around() * tall * 0.06;
                    sink.stick(foot - Vec3::Y * 8.0, elbow, 3.6);
                    sink.stick(elbow, top, 2.8);
                    for _ in 0..2 {
                        let rc = tall * rng.range((0.10, 0.17));
                        let c = top + rng.around() * rc * 0.8 - Vec3::Y * rc * rng.range((0.0, 0.9));
                        sink.clump(c, Vec3::new(rc * rng.range((0.8, 1.3)), rc * rng.range((0.6, 0.9)), rc * rng.range((0.8, 1.3))));
                    }
                }
            }
        }
        sink.finish();
        return;
    }

    if sp == Species::Fir {
        let top = foot + up * ht;
        sink.stick(foot - Vec3::Y * 30.0, foot + up * ht * 0.5, r0);
        sink.stick(foot + up * ht * 0.5, foot + up * ht * 0.92, r0 * 0.55);
        let tiers = rng.count(f.boughs);
        if sink.s > 64.0 {
            // Far away: one cone.
            let base = foot + up * ht * f.fork.0;
            sink.out.push(Prim { c: base, h: Vec3::new(ht * f.reach.1, top.y - base.y, ht * f.reach.1), mat: f.leaf, shape: CONE, r: 0.0 });
            return;
        }
        // Drooping tiers: cones stacked up the trunk, each a little narrower,
        // a little off-centre, overlapping the one below.
        let start = rng.range(f.fork);
        for i in 0..tiers {
            let k = i as f32 / tiers as f32;
            let rad = ht * rng.range(f.reach) * (1.0 - k * 0.82) * 1.15;
            let step = (1.0 - start) / tiers as f32;
            let base = foot + up * ht * (start + k * (1.0 - start)) + rng.around() * rad * 0.10;
            let hgt = ht * step * 2.3;
            if rad >= sink.s * 0.6 {
                sink.out.push(Prim { c: base, h: Vec3::new(rad, hgt.min(top.y + ht * 0.03 - base.y), rad), mat: f.leaf, shape: CONE, r: 0.0 });
            }
        }
        return;
    }

    // --- Trunk: up to the fork in two pieces that wander a little, flaring
    // into the ground, then a thinner leader on to the top.
    let fork_h = ht * rng.range(f.fork);
    let wander = rng.around() * ht * f.lean * 0.6;
    let knee = foot + up * fork_h * 0.5 + wander * 0.5;
    let fork = foot + up * fork_h - wander * 0.2;
    let top = fork + (up * (ht * 0.80 - fork_h) + wander * 0.8);
    sink.stick(foot - Vec3::Y * 30.0, knee, r0);
    sink.stick(knee, fork, r0 * 0.82);
    sink.stick(fork, top, r0 * 0.55);
    if age > 0.5 {
        for _ in 0..4 {
            let d = rng.around();
            sink.stick(foot + Vec3::Y * r0 * 1.6, foot + d * r0 * 2.3 - Vec3::Y * 12.0, r0 * 0.5);
        }
    }

    // --- Boughs: evenly round the trunk (with some disorder), each curving
    // upward, with clumps of foliage at its end and along its outer half.
    let n = (rng.count(f.boughs) as f32 * (0.55 + 0.45 * age)).round().max(3.0) as u32;
    let turn0 = rng.unit() * t::TURN;
    let rc0 = ht * f.clump;
    // No two clumps the same shape.
    let squash = |r: f32| {
        let k = t::hash3((r * 977.0) as i32, seed as i32, 3, 0xC1);
        let v = |sh: u32| 0.80 + 0.45 * ((k >> sh) & 255) as f32 / 255.0;
        Vec3::new(r * v(0), r * f.flat * (0.85 + 0.3 * ((k >> 24) & 255) as f32 / 255.0), r * v(8))
    };
    let open = sp == Species::Oak;
    for i in 0..n {
        let az = turn0 + (i as f32 + rng.range((-0.3, 0.3))) * t::TURN / n as f32;
        let pitch = rng.range(f.pitch);
        let dir = Vec3::new(az.cos() * pitch.cos(), pitch.sin(), az.sin() * pitch.cos());
        // Boughs leave from the fork and from the leader above it.
        let along = rng.unit();
        let from = fork.lerp(top, along * 0.65);
        let len = ht * rng.range(f.reach) * (1.0 - along * 0.45);
        let mid = from + dir * len * 0.55;
        let tip = mid + (dir + Vec3::Y * f.rise).normalize() * len * 0.45;
        let rb = r0 * (0.42 - along * 0.15);
        sink.stick(from, mid, rb);
        sink.stick(mid, tip, rb * 0.65);
        if open {
            // An open crown: the bough forks into branches that stay
            // visible, each carrying a few small flat pads of leaves with
            // sky between them.
            let pad = |sink: &mut Sink, rng: &mut Rng, at: Vec3, k: f32| {
                let rp = ht * 0.062 * k * rng.range((0.8, 1.25));
                sink.clump(at + Vec3::Y * rp * 0.35, Vec3::new(rp * rng.range((0.95, 1.45)), rp * rng.range((0.55, 0.85)), rp * rng.range((0.95, 1.45))));
            };
            let side = Vec3::new(-dir.z, 0.0, dir.x).normalize_or(Vec3::X);
            let twigs = rng.count((3, 4));
            for j in 0..twigs {
                let p0 = from.lerp(mid, 0.75).lerp(tip, (j as f32 + rng.unit()) / twigs as f32 * 0.8);
                let turn = if j % 2 == 0 { 1.0 } else { -1.0 } * rng.range((0.5, 1.1));
                let d = (dir * turn.cos() + side * turn.sin() + Vec3::Y * rng.range((0.0, 0.55))).normalize();
                let e = p0 + d * len * rng.range((0.30, 0.52));
                sink.stick(p0, e, rb * 0.42);
                pad(&mut sink, &mut rng, e, 1.0);
                for _ in 0..rng.count((2, 3)) {
                    let at = p0.lerp(e, rng.range((0.45, 0.85))) + rng.around() * ht * 0.035 + Vec3::Y * ht * rng.range((0.0, 0.03));
                    let k = rng.range((0.55, 0.9));
                    pad(&mut sink, &mut rng, at, k);
                }
            }
            pad(&mut sink, &mut rng, tip, 1.15);
            let back = tip - dir * len * 0.14 + rng.around() * ht * 0.04 + Vec3::Y * ht * 0.03;
            pad(&mut sink, &mut rng, back, 0.9);
            sink.group();
            continue;
        }
        let rc = rc0 * rng.range((0.85, 1.20));
        sink.clump(tip + Vec3::Y * rc * f.flat * 0.3, squash(rc));
        sink.clump(mid.lerp(tip, 0.35) + Vec3::Y * rc * f.flat * 0.75, squash(rc * 0.82));
        // Side clumps on twigs, for an uneven outline.
        for _ in 0..2 {
            let rs = rc * rng.range((0.50, 0.80));
            let c = tip + rng.around() * rc * rng.range((0.7, 1.1)) + Vec3::Y * rc * rng.range((-0.35, 0.45));
            sink.stick(mid.lerp(tip, 0.7), c, rb * 0.3);
            sink.clump(c, squash(rs));
        }
    }
    // --- The top: a big clump on the leader and a ring of smaller ones.
    let rc = rc0 * if open { 0.62 } else { 1.25 };
    sink.clump(top + Vec3::Y * rc * f.flat * 0.4, squash(rc));
    for _ in 0..if open { 5 } else { 3 } {
        let c = top + rng.around() * rc * if open { 1.7 } else { 0.95 } - Vec3::Y * rc * rng.range((0.1, 0.6));
        if open {
            sink.stick(top - up * rc, c, r0 * 0.14);
        }
        sink.clump(c, squash(rc * rng.range((0.6, 0.85))));
    }
    sink.finish();
}

/// Farthest a tree's shapes can lie from its foot, sideways (cm).
fn spread(sp: Species) -> f32 {
    let f = form(sp);
    if sp == Species::Bush {
        return f.height.1 * 1.7 * 0.9;
    }
    f.height.1 * (f.reach.1 + f.clump * 5.2 + f.lean * 1.6 + 0.02)
}

/// Can a tree stand here? Returns the ground height if so.
fn ground_for_tree(x: i32, z: i32, clear_of_house: i32) -> Option<f32> {
    if t::near_house(x, z, clear_of_house) {
        return None;
    }
    let ground = t::surface_height(x, z);
    if !(t::WATER + 190.0..t::treeline(x, z)).contains(&ground) {
        return None;
    }
    let slope = (t::base_height(x + 80, z) - t::base_height(x - 80, z)).abs().max((t::base_height(x, z + 80) - t::base_height(x, z - 80)).abs()) / 160.0;
    if slope > 0.55 || t::cave_field(x, ground as i32 - 60, z, false).0 < 0.001 {
        return None;
    }
    Some(ground)
}

/// Which species grows at a spot: firs on the heights, pines near the shore,
/// and lower down oak woods with birch groves in them.
///
/// The bands blend into each other: between about 95 m and 140 m a tree is
/// more and more likely to be a fir, and where one band ends is itself
/// uneven from place to place.
fn species_at(x: i32, z: i32, ground: f32, h: u32) -> Species {
    let roll = (h >> 4 & 1023) as f32 / 1023.0;
    let pick = (h >> 14 & 1023) as f32 / 1023.0;
    let uneven = t::noise2i(x, z, 2600, t::SEED ^ 0x7B2) * 1500.0;
    let fir = t::smoothstep(9500.0, 14000.0, ground + uneven);
    if roll < fir {
        return Species::Fir;
    }
    // Pines keep to a strip along the water, and are rare elsewhere.
    let shore = 1.0 - t::smoothstep(t::WATER + 250.0, t::WATER + 650.0, ground + uneven * 0.1);
    if pick < shore * 0.65 + 0.03 {
        return Species::Pine;
    }
    let grove = t::noise2i(x, z, 5200, t::SEED ^ 0x7B1);
    if pick > 1.0 - (0.14 + grove * 1.6).clamp(0.02, 0.85) { Species::Birch } else { Species::Oak }
}

/// One layer of the forest: a grid with at most one plant per cell.
struct Layer {
    cell: i32,
    salt: u32,
    /// Chance of a plant in a cell, from the forest density there (0..1).
    chance: fn(f32) -> f32,
    /// Coarsest cell size (cm) that still shows this layer.
    max_cell: i32,
}

const LAYERS: [Layer; 4] = [
    // Giants, far apart.
    Layer { cell: 2560, salt: 0xA1, chance: |d| (d - 0.55) * 0.9, max_cell: 256 },
    // The canopy, and lone trees out on the meadows.
    Layer { cell: 640, salt: 0xA2, chance: |d| d * 0.80 + 0.012, max_cell: 256 },
    // Young trees under and between them.
    Layer { cell: 320, salt: 0xA3, chance: |d| d * 0.22, max_cell: 64 },
    // Bushes: thickest at the forest's edge.
    Layer { cell: 200, salt: 0xA4, chance: |d| 0.02 + 0.22 * (1.0 - (d - 0.35).abs() * 3.0).max(0.0), max_cell: 16 },
];

/// All tree shapes that can touch the box x0..x1, z0..z1 (cm), for cells `s` cm wide.
pub fn place(s: i32, (x0, z0): (i32, i32), (x1, z1): (i32, i32), out: &mut Vec<Prim>) {
    for (li, layer) in LAYERS.iter().enumerate() {
        if s > layer.max_cell {
            continue;
        }
        let g = layer.cell;
        let widest = match li {
            0 => spread(Species::Camphor),
            1 => spread(Species::Oak).max(spread(Species::Pine)),
            2 => spread(Species::Oak) * 0.5,
            _ => spread(Species::Bush),
        };
        let m = widest.ceil() as i32 + g;
        for gz in (z0 - m).div_euclid(g)..=(z1 + m).div_euclid(g) {
            for gx in (x0 - m).div_euclid(g)..=(x1 + m).div_euclid(g) {
                let h = t::hash3(gx, 91, gz, t::SEED ^ 0x7EE ^ layer.salt);
                let h2 = t::hash3(gx, 92, gz, t::SEED ^ 0x7EF ^ layer.salt);
                let (x, z) = (gx * g + (h % (g as u32 * 3 / 4)) as i32, gz * g + ((h >> 10) % (g as u32 * 3 / 4)) as i32);
                let roll = (h2 & 1023) as f32 / 1023.0;
                let chance = (layer.chance)(t::forest(x, z));
                if roll >= chance {
                    continue;
                }
                let Some(ground) = ground_for_tree(x, z, if li < 2 { 900 } else { 520 }) else { continue };
                // Toward the treeline the forest thins out and the trees are
                // stunted; above it there are none. Crests and summits that
                // stand well above the land around them stay bare too.
                let line = t::treeline(x, z);
                let thin = t::smoothstep(line - 4500.0, line, ground);
                let around = (t::base_height(x + 5000, z) + t::base_height(x - 5000, z) + t::base_height(x, z + 5000) + t::base_height(x, z - 5000)) * 0.25;
                let exposed = t::smoothstep(500.0, 1700.0, ground - around);
                if roll >= chance * (1.0 - thin) * (1.0 - exposed) {
                    continue;
                }
                let foot = Vec3::new(x as f32, ground, z as f32);
                let size = (h2 >> 10 & 1023) as f32 / 1023.0;
                let (sp, age) = match li {
                    0 => (if ground > 10500.0 { Species::Fir } else { Species::Camphor }, 0.85 + size * 0.15),
                    1 => (species_at(x, z, ground, h2), 0.62 + size * 0.38),
                    2 => (species_at(x, z, ground, h2), 0.22 + size * 0.26),
                    _ => (Species::Bush, 0.6 + size * 0.4),
                };
                let age = age * (1.0 - 0.45 * t::smoothstep(line - 3500.0, line, ground));
                let first = out.len();
                grow(sp, foot, h ^ h2.rotate_left(13), age, s, out);
                // Keep only what reaches the box.
                let (lo, hi) = (Vec3::new(x0 as f32, -1e9, z0 as f32), Vec3::new(x1 as f32, 1e9, z1 as f32));
                let mut keep = first;
                for i in first..out.len() {
                    if out[i].overlaps(lo, hi) {
                        out[keep] = out[i];
                        keep += 1;
                    }
                }
                out.truncate(keep);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Species; 6] = [Species::Oak, Species::Camphor, Species::Birch, Species::Pine, Species::Fir, Species::Bush];

    fn shapes(sp: Species, s: i32) -> Vec<Prim> {
        let mut out = Vec::new();
        grow(sp, Vec3::new(0.0, 1000.0, 0.0), 1234, 1.0, s, &mut out);
        out
    }

    #[test]
    fn every_species_grows_and_stays_within_its_spread() {
        for sp in ALL {
            for seed in 0..40 {
                let mut out = Vec::new();
                grow(sp, Vec3::ZERO, seed * 7919 + 1, 1.0, 4, &mut out);
                assert!(out.len() >= 3, "{sp:?}: only {} shapes", out.len());
                for p in &out {
                    let (c, h) = p.bounds();
                    let side = (c.x.abs() + h.x).max(c.z.abs() + h.z);
                    assert!(side <= spread(sp), "{sp:?} seed {seed}: reaches {side}, spread {}", spread(sp));
                    assert!(c.y + h.y <= form(sp).height.1 * if sp == Species::Bush { 2.2 } else { 1.25 }, "{sp:?}: too tall");
                    assert!(p.c.is_finite() && p.h.is_finite());
                }
            }
        }
    }

    #[test]
    fn coarser_levels_use_fewer_shapes_and_keep_the_crown() {
        for sp in ALL {
            let n: Vec<usize> = [4, 16, 64, 256].iter().map(|&s| shapes(sp, s).len()).collect();
            assert!(n[0] >= n[1] && n[1] >= n[2] && n[2] >= n[3], "{sp:?}: {n:?}");
            assert!(n[3] <= 3, "{sp:?}: {} shapes at 2.5 m cells", n[3]);
        }
        // A big tree still has foliage at every level; a bush is gone far away.
        for s in [4, 16, 64, 256] {
            assert!(shapes(Species::Oak, s).iter().any(|p| p.mat == t::LEAVES), "oak has no crown at {s} cm");
        }
        assert!(shapes(Species::Bush, 256).is_empty());
    }

    #[test]
    fn the_same_tree_everywhere() {
        // Two boxes that share a tree get identical shapes for it.
        let (mut a, mut b) = (Vec::new(), Vec::new());
        place(16, (-2000, -2000), (2000, 2000), &mut a);
        place(16, (0, 0), (4000, 4000), &mut b);
        let shared = a.iter().filter(|p| b.contains(p)).count();
        let in_both = a.iter().filter(|p| p.overlaps(Vec3::new(0.0, -1e9, 0.0), Vec3::new(2000.0, 1e9, 2000.0))).count();
        assert_eq!(shared, in_both.max(shared));
        assert!(a.iter().filter(|p| p.overlaps(Vec3::new(0.0, -1e9, 0.0), Vec3::new(2000.0, 1e9, 2000.0))).all(|p| b.contains(p)));
    }
}
