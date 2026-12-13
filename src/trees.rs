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
//!
//! **Rule: no gaps.** Every stick must start on the wood it grows from, so that
//! the whole tree holds together, through its sticks, to the ones in the
//! ground. Two sticks hold together when their axes come within 0.95 of their
//! two radii, plus half a centimetre. A gap of a few centimetres does not show
//! from a distance, but it leaves a bough hanging in the air: its voxels touch
//! nothing, and when the tree is cut it comes away by itself. Two ways to make
//! one, both found in this file before they were fixed:
//!
//! - starting a stick on the smooth curve that `taper` follows: `taper` draws
//!   straight sticks through points of that curve, and the curve bulges away
//!   from them by more than a twig's radius. Use `along_taper`, which gives a
//!   point on the sticks drawn;
//! - starting it straight below (or beside) the end of a stick that leans. Use
//!   a point of the stick itself (`onto`, or `along_taper`).
//!
//! Only the start of a stick needs to move. The foliage it carries can stay
//! where it was.
//!
//! `every_stick_holds_to_the_ground` (in the tests below) grows every species
//! at several ages and seeds, at cells of 4 cm and of 1 cm, and fails, naming each loose
//! stick and the distance to the wood nearest it. Run it after any change to how
//! a tree grows, and add a new species to `ALL` there.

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
        Species::Oak => Form { height: (1300.0, 2100.0), girth: 0.036, fork: (0.26, 0.38), boughs: (5, 7), reach: (0.32, 0.44), pitch: (0.25, 0.80), rise: 0.40, clump: 0.125, flat: 0.68, lean: 0.07, leaf: t::LEAVES },
        Species::Camphor => Form { height: (2400.0, 3300.0), girth: 0.030, fork: (0.22, 0.32), boughs: (7, 9), reach: (0.36, 0.46), pitch: (0.20, 0.85), rise: 0.45, clump: 0.105, flat: 0.72, lean: 0.05, leaf: t::LEAVES },
        Species::Birch => Form { height: (1100.0, 1800.0), girth: 0.0105, fork: (0.40, 0.55), boughs: (4, 6), reach: (0.15, 0.22), pitch: (0.70, 1.10), rise: 0.20, clump: 0.085, flat: 1.00, lean: 0.05, leaf: t::LEAVES },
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
    bark: u8,
    /// The material of the foliage masses round twigs, and of the twigs in them.
    shade: u8,
    twig: u8,
    /// Bounding box of the clumps merged so far.
    merged: Option<(Vec3, Vec3)>,
    /// Leaves on twigs instead of masses of foliage, where the cells are fine enough.
    twiggy: bool,
}

impl Sink<'_> {
    /// The thickness of thin wood that carries something (a mass of foliage,
    /// a pad, more wood): `at4` where the cells are 4 cm or coarser, which is
    /// as thin as they draw it, and its own, `at1`, where they are 1 cm. The
    /// tree at 4 cm is the one felling goes by (`felled::FINE`), so the
    /// wood that holds it together is all there at 4 cm.
    fn size(&self, at4: f32, at1: f32) -> f32 {
        if self.s <= 1.0 { at1 } else { at4 }
    }

    /// A twig at the end of the wood, that nothing grows from. Cells of 1 cm
    /// draw it as thin as it is; coarser ones cannot, and leave it out, so it
    /// fades out with distance where the 1 cm ring hands over to the 4 cm
    /// one, instead of being drawn as thick as a cell. (Up to 4 cm, a twig
    /// that leaves grow on is still given, with no thickness, for its
    /// leaves: see `Prim::ghost`.)
    fn end_twig(&mut self, a: Vec3, b: Vec3, r: f32, mat: u8) {
        if self.s <= 1.0 {
            self.out.push(Prim::capsule(a, b, r, mat));
        } else if self.s <= 4.0 && (mat == t::TWIG || mat == t::BIRCH_TWIG) {
            self.out.push(Prim::capsule(a, b, 0.0, mat));
        }
    }

    fn stick(&mut self, a: Vec3, b: Vec3, r: f32) {
        if r >= self.s * 0.3 {
            self.out.push(Prim::capsule(a, b, r, self.bark));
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
    grow_as(sp, foot, seed, age, s, out, true)
}

/// As `grow`. With `twiggy`, a tree seen up close (4 cm cells) has no
/// masses of foliage: its branches divide down to twigs, and the leaves grow
/// on the twigs (only the oak does this so far).
pub fn grow_as(sp: Species, foot: Vec3, seed: u32, age: f32, s: i32, out: &mut Vec<Prim>, twiggy: bool) {
    let f = form(sp);
    let mut rng = Rng(seed);
    let ht = rng.range(f.height) * age;
    // Young trees are thinner for their height, and have fewer boughs.
    let r0 = ht * f.girth * (0.6 + 0.4 * age);
    let lean = rng.around() * f.lean * rng.unit();
    let up = (Vec3::Y + lean).normalize();
    let mut sink = Sink { s: s as f32, out, leaf: f.leaf, bark: t::BARK, shade: t::SHADE, twig: t::TWIG, merged: None, twiggy };

    if sp == Species::Bush {
        // Three habits: a rounded shrub of many small clumps, a low
        // spreading one, and a tall one on bare leaning stems.
        match seed % 3 {
            0 => {
                for _ in 0..rng.count((6, 9)) {
                    let rc = ht * rng.range((0.17, 0.30));
                    let c = foot + rng.around() * ht * rng.range((0.0, 0.45)) + Vec3::Y * rng.range((rc * 0.5, ht * 0.75));
                    sink.stick(foot - Vec3::Y * 8.0, c, sink.size(2.5, 1.0));
                    let radii = Vec3::new(rc * rng.range((0.8, 1.3)), rc * rng.range((0.6, 0.95)), rc * rng.range((0.8, 1.3)));
                    mass(&mut sink, &mut rng, onto(foot - Vec3::Y * 8.0, c, c - Vec3::Y * radii.y * 0.5), c, radii);
                }
            }
            1 => {
                for _ in 0..rng.count((5, 8)) {
                    let rc = ht * rng.range((0.20, 0.34));
                    let c = foot + rng.around() * ht * rng.range((0.1, 0.95)) + Vec3::Y * rc * rng.range((0.25, 0.6));
                    sink.stick(foot - Vec3::Y * 8.0, c, sink.size(2.5, 1.0));
                    let radii = Vec3::new(rc * rng.range((0.9, 1.4)), rc * 0.5, rc * rng.range((0.9, 1.4)));
                    mass(&mut sink, &mut rng, onto(foot - Vec3::Y * 8.0, c, c - Vec3::Y * radii.y * 0.5), c, radii);
                }
            }
            _ => {
                let tall = ht * 1.7;
                for _ in 0..rng.count((4, 6)) {
                    let top = foot + rng.around() * tall * rng.range((0.15, 0.45)) + Vec3::Y * tall * rng.range((0.65, 1.0));
                    let elbow = foot.lerp(top, 0.5) + rng.around() * tall * 0.06;
                    sink.stick(foot - Vec3::Y * 8.0, elbow, sink.size(3.6, 1.6));
                    sink.stick(elbow, top, sink.size(2.8, 1.1));
                    for _ in 0..2 {
                        let rc = tall * rng.range((0.10, 0.17));
                        let c = top + rng.around() * rc * 0.8 - Vec3::Y * rc * rng.range((0.0, 0.9));
                        let radii = Vec3::new(rc * rng.range((0.8, 1.3)), rc * rng.range((0.6, 0.9)), rc * rng.range((0.8, 1.3)));
                        mass(&mut sink, &mut rng, top, c, radii);
                    }
                }
            }
        }
        sink.finish();
        return;
    }

    if sp == Species::Fir {
        let top = foot + up * ht;
        (sink.shade, sink.leaf) = (t::FIR_SHADE, t::FIR_SHADE);
        if sink.s <= 16.0 {
            fir(&mut sink, &mut rng, foot, up, ht, r0);
            return;
        }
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

    if sp == Species::Oak || sp == Species::Camphor {
        if sp == Species::Camphor {
            // Its own leaves, drawn in the masses only: its twigs are bare wood.
            (sink.shade, sink.twig, sink.leaf) = (t::CAMPHOR_SHADE, t::BARK, t::CAMPHOR_SHADE);
        }
        oak(&mut sink, &mut rng, foot, up, ht, r0, age, if sp == Species::Oak { &OAK } else { &CAMPHOR });
        sink.finish();
        return;
    }
    if sp == Species::Pine {
        pine(&mut sink, &mut rng, foot, up, ht, r0, age);
        sink.finish();
        return;
    }
    if sp == Species::Birch {
        birch(&mut sink, &mut rng, foot, ht, r0, age);
        sink.finish();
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
    let rc = rc0 * 1.25;
    sink.clump(top + Vec3::Y * rc * f.flat * 0.4, squash(rc));
    for _ in 0..3 {
        let c = top + rng.around() * rc * 0.95 - Vec3::Y * rc * rng.range((0.1, 0.6));
        sink.clump(c, squash(rc * rng.range((0.6, 0.85))));
    }
    sink.finish();
}

/// How far an oak's crown reaches sideways and how big its leaf pads are, as
/// fractions of its height.
const OAK_REACH: f32 = 0.64;
const OAK_PAD: f32 = 0.098;

/// An old field oak, after photographs: a short massive trunk that divides
/// low into a few great limbs; these fork again and again, crookedly, out to
/// a dome wider than the tree is tall, whose lowest boughs run level. The
/// leaves sit in many small masses on the outside of the dome, so the inside
/// is open and its branches show.
///
/// The crown is grown backwards: first the points on the dome where foliage
/// should be, then limbs that divide until each point has its own twig.
/// The camphor shares this build, with other proportions (`habit`): a
/// shorter, more massive trunk, more limbs, and a wider, fuller dome.
struct Habit {
    /// Height of the fork as a share of the tree's (and at least so many cm when full-grown).
    fork: (f32, f32),
    fork_min: f32,
    /// How far the crown reaches sideways, as a share of the height.
    reach: f32,
    /// How many twig ends, against an oak's.
    ends: f32,
}

const OAK: Habit = Habit { fork: (0.17, 0.25), fork_min: 330.0, reach: OAK_REACH, ends: 1.0 };
const CAMPHOR: Habit = Habit { fork: (0.10, 0.15), fork_min: 260.0, reach: 0.52, ends: 1.3 };

#[allow(clippy::too_many_arguments)]
fn oak(sink: &mut Sink, rng: &mut Rng, foot: Vec3, up: Vec3, ht: f32, r0: f32, age: f32, habit: &Habit) {
    // In a wood an oak is drawn up toward the light: a longer trunk and a
    // narrow crown. Alone in a field it spreads.
    let open = 1.0 - t::smoothstep(0.15, 0.5, t::forest(foot.x as i32, foot.z as i32));
    // (An old one carries its first limbs at least 3 m up.)
    let fork_h = (ht * (rng.range(habit.fork) + 0.2 * (1.0 - open))).max(habit.fork_min * age.min(1.0));
    let fork = foot + up * fork_h;
    // The trunk tapers from the fork down, and near the ground it spreads:
    // a bell, wider and wider toward the soil.
    let flare = r0 * 3.0;
    let lean = rng.around() * r0 * 0.25;
    if sink.s <= 64.0 {
        taper(sink, foot + up * flare, foot + up * fork_h * 0.5 + lean, fork, r0 * 1.0, r0 * 0.86, 4);
    }
    let steps = if sink.s <= 64.0 { 6 } else { 1 };
    for k in 0..steps {
        let (h0, h1) = (flare * k as f32 / steps as f32, flare * (k + 1) as f32 / steps as f32);
        let bell = 1.0 + 0.42 * t::smoothstep(0.3, 0.7, age) * (-(h0 + h1) * 0.5 / (r0 * 1.1)).exp();
        let top = if steps == 1 { fork } else { foot + up * h1 };
        sink.stick(foot + up * h0 - Vec3::Y * if k == 0 { 30.0 } else { 0.0 }, top, r0 * if steps == 1 { 0.95 } else { bell });
    }
    // The roots are that spreading carried on: each begins inside the bell
    // as a ridge down the trunk's flank, low, runs out along the ground half
    // buried, thinning, and sinks into the soil. Nothing stands off the
    // trunk like a leg. They follow the ground on a slope.
    // (A young tree has not grown them yet: its foot is a plain stem.)
    if sink.s <= 64.0 && age > 0.45 {
        let ground = |p: Vec3, sunk: f32| Vec3::new(p.x, t::base_height(p.x as i32, p.z as i32).min(foot.y + r0 * 2.0) - sunk, p.z);
        let roots = 6 + (rng.unit() * 3.0) as u32;
        let turn = rng.unit() * t::TURN;
        for i in 0..roots {
            let az = turn + (i as f32 + rng.range((-0.3, 0.3))) * t::TURN / roots as f32;
            let d = Vec3::new(az.cos(), 0.0, az.sin());
            let side = Vec3::new(-d.z, 0.0, d.x);
            let big = rng.range((0.75, 1.3));
            let thick = r0 * 0.62 * big;
            let reach = r0 * rng.range((3.4, 5.2)) * big;
            // The ridge: its top is inside the trunk, so it grows out of the
            // bark gradually on the way down.
            let start = foot + d * r0 * 0.62 + Vec3::Y * r0 * rng.range((1.5, 2.1));
            let heel = ground(foot + d * r0 * 1.25, -thick * 0.35);
            let run = (d + side * rng.range((-0.4, 0.4))).normalize();
            let mid = ground(foot + d * r0 * 1.25 + run * reach * 0.45 + side * reach * rng.range((-0.1, 0.1)), thick * 0.05);
            let end = ground(foot + d * r0 * 1.25 + run * reach, thick * 0.55);
            taper(sink, start, start.lerp(heel, 0.6) - d * r0 * 0.1, heel, thick * 0.92, thick, 3);
            taper(sink, heel, heel.lerp(mid, 0.5) + Vec3::Y * thick * 0.08, mid, thick, thick * 0.5, 4);
            taper(sink, mid, mid.lerp(end, 0.5), end, thick * 0.5, thick * 0.16, 3);
            // It forks on the way: a thinner root off to one side.
            let to = if rng.unit() < 0.5 { 1.0 } else { -1.0 };
            let from = heel.lerp(mid, rng.range((0.45, 0.9)));
            let end2 = ground(from + (run * 0.7 + side * to * rng.range((0.5, 0.9))) * reach * 0.5, thick * 0.4);
            taper(sink, from, from.lerp(end2, 0.5) + side * to * reach * 0.06, end2, thick * 0.55, thick * 0.13, 3);
        }
    }

    // Points on the dome, evenly spread (a spiral), from a little below the
    // fork up to the top.
    let n = (((13.0 + 17.0 * open) * age.powf(1.5) * habit.ends) as usize).clamp(5, (38.0 * habit.ends) as usize);
    let (rx, ry) = (ht * habit.reach * (0.75 + 0.25 * age) * (0.5 + 0.5 * open), ht - fork_h);
    let turn0 = rng.unit() * t::TURN;
    let squash = rng.range((0.85, 1.0));
    let mut ends: Vec<(f32, Vec3)> = (0..n)
        .map(|i| {
            let az = turn0 + i as f32 * 2.399_963 + rng.range((-0.25, 0.25));
            let y = 0.14 + 0.86 * (i as f32 + rng.unit()) / n as f32;
            let flat = (1.0 - y * y).max(0.0).sqrt();
            let k = rng.range((0.84, 1.0));
            (az.rem_euclid(t::TURN), fork + Vec3::new(az.cos() * flat * rx, y * ry * 0.96, az.sin() * flat * rx * squash) * k)
        })
        .collect();
    // The great limbs: each takes a sector of the dome.
    ends.sort_by(|a, b| a.0.total_cmp(&b.0));
    let limbs = ((n as f32 / 6.0).round() as usize).clamp(2, 5);
    let all: Vec<Vec3> = ends.iter().map(|e| e.1).collect();
    for part in all.chunks(n.div_ceil(limbs)) {
        let mut part = part.to_vec();
        // The body of the crown: one mass per limb, set back from the
        // dome, that the leaf masses at the twig ends stand out from as
        // lumps. Seen from the side an old oak is a solid dome; from below
        // it is open, with its limbs showing.
        if part.len() >= 3 && !(sink.twiggy && sink.s <= 16.0) {
            let c = part.iter().copied().sum::<Vec3>() / part.len() as f32;
            let ext = part.iter().map(|e| (*e - c).length()).fold(0.0, f32::max);
            let at = c.lerp(fork + up * ry * 0.5, 0.22);
            let radii = Vec3::new(ext * 0.66, (ext * 0.55).min(ry * 0.4), ext * 0.66);
            sink.clump(at, radii);
        }
        let r = r0 * 0.85 * (part.len() as f32 / n as f32).powf(0.42);
        let c = part.iter().copied().sum::<Vec3>() / part.len() as f32;
        let heading = ((c - fork).normalize_or(up) * 0.45 + up).normalize();
        limb(sink, rng, fork - up * r0 * 0.5, r, &mut part, ht, heading);
        sink.group();
    }
}

/// A mass of foliage at `c`, on a twig from `from`. Up close it is lumpy
/// and filled with leaves on twigs (see `chunk::twig_leaves`); further off
/// it is a plain clump, and small ones merge.
fn mass(sink: &mut Sink, rng: &mut Rng, from: Vec3, c: Vec3, radii: Vec3) {
    if sink.s > 16.0 {
        sink.clump(c, radii);
        return;
    }
    sink.out.push(Prim { c, h: radii, mat: sink.shade, shape: SPHERE, r: 4.0 });
    if sink.s <= 4.0 {
        for _ in 0..2 {
            let tip = c + rng.around() * radii.x * rng.range((0.3, 0.8)) + Vec3::Y * radii.y * rng.range((-0.2, 0.6));
            let bark = sink.bark;
            sink.end_twig(from, tip, 0.6, bark);
        }
    }
}

/// A pine of the shore, after the red pines of Japanese gardens and coasts:
/// a crooked, leaning trunk in red plated bark, bare for half its height; a
/// few long boughs that leave nearly level and turn up at the end; and the
/// needles in flat-bottomed pads on top of them, like clouds, the shoots
/// standing up out of each pad.
fn pine(sink: &mut Sink, rng: &mut Rng, foot: Vec3, up: Vec3, ht: f32, r0: f32, age: f32) {
    (sink.bark, sink.shade, sink.leaf) = (t::PINE_BARK, t::PINE_SHADE, t::PINE_SHADE);
    // The trunk: four pieces, each off at its own slant.
    let mut knots = vec![foot];
    let mut drift = Vec3::ZERO;
    for k in 1..=4 {
        // (A young pine is straight; the crookedness comes with the years.)
        drift += rng.around() * ht * rng.range((0.02, 0.06)) * t::smoothstep(0.25, 0.8, age);
        knots.push(foot + up * ht * 0.86 * k as f32 / 4.0 + drift);
    }
    let thick = |u: f32| (r0 * (1.0 - 0.68 * u)).max(2.5);
    sink.stick(foot - Vec3::Y * 30.0, foot + Vec3::Y * r0 * 1.2, r0 * 1.25);
    let mut bulges = [Vec3::ZERO; 4];
    for k in 0..4 {
        let (a, b) = (knots[k], knots[k + 1]);
        let bulge = rng.around() * ht * 0.02;
        bulges[k] = bulge;
        if sink.s <= 64.0 {
            taper(sink, a, a.lerp(b, 0.5) + bulge, b, thick(k as f32 / 4.0), thick((k + 1) as f32 / 4.0), 3);
        } else {
            sink.stick(a, b, thick((k as f32 + 0.5) / 4.0));
        }
    }
    // A few roots showing at the foot.
    if sink.s <= 16.0 {
        for _ in 0..rng.count((2, 4)) {
            let d = rng.around();
            let end = foot + d * r0 * rng.range((2.5, 4.0));
            let end = Vec3::new(end.x, t::base_height(end.x as i32, end.z as i32).min(foot.y + r0) - r0 * 0.3, end.z);
            taper(sink, foot + d * r0 * 0.5 + Vec3::Y * r0 * 0.9, foot + d * r0 * 1.4 + Vec3::Y * r0 * 0.25, end, r0 * 0.42, r0 * 0.12, 3);
        }
    }
    // A point of the trunk as it is drawn, bulging between its knots.
    let s = sink.s;
    let at = |u: f32| {
        let f = (u * 4.0).clamp(0.0, 3.999);
        let (a, b) = (knots[f as usize], knots[f as usize + 1]);
        along_taper(s, a, a.lerp(b, 0.5) + bulges[f as usize], b, 3, f.fract())
    };
    let pad = |sink: &mut Sink, rng: &mut Rng, from: Vec3, c: Vec3, w: f32| {
        let radii = Vec3::new(w * rng.range((1.15, 1.5)), w * rng.range((0.42, 0.55)), w * rng.range((1.15, 1.5)));
        mass(sink, rng, from, c + Vec3::Y * radii.y * 0.4, radii);
    };
    let w0 = ht * 0.095;
    let n = ((rng.count((5, 8)) as f32 * (0.5 + 0.5 * age)).round() as u32).max(5);
    let turn = rng.unit() * t::TURN;
    for i in 0..n {
        // An old pine has shed its lower boughs; a young one is clothed
        // nearly to the ground, its boughs shorter toward the top: a cone.
        let low = 0.48 - 0.30 * (1.0 - t::smoothstep(0.3, 0.75, age));
        let u = low + (0.95 - low) * (i as f32 + rng.unit()) / n as f32;
        let from = at(u);
        let az = turn + i as f32 * 2.399_963 + rng.range((-0.4, 0.4));
        let out = Vec3::new(az.cos(), 0.0, az.sin());
        let len = ht * rng.range((0.20, 0.34)) * (1.25 - u * 0.7);
        let mid = from + out * len * 0.55 + Vec3::Y * len * rng.range((-0.08, 0.10));
        let tip = from + out * len + Vec3::Y * len * rng.range((0.12, 0.28));
        let rb = (thick(u) * 0.5).max(sink.size(3.0, 1.2));
        taper(sink, from, mid, tip, rb, (rb * 0.6).max(sink.size(2.6, 0.9)), 3);
        let on = |v: f32| from.lerp(mid, v).lerp(mid.lerp(tip, v), v);
        let wood = |v: f32| along_taper(s, from, mid, tip, 3, v);
        // The pad at its end, and smaller ones back along it and beside it.
        let w = w0 * rng.range((0.9, 1.25));
        pad(sink, rng, tip, tip, w);
        for _ in 0..rng.count((2, 3)) {
            let v = rng.range((0.45, 0.95));
            let side = Vec3::new(-out.z, 0.0, out.x) * rng.range((-1.0, 1.0)) * w0 * 1.3;
            let c = on(v) + side + Vec3::Y * w0 * rng.range((0.15, 0.6));
            sink.stick(wood(v), c, sink.size(3.2, 1.0));
            let w = w0 * rng.range((0.6, 0.9));
            pad(sink, rng, on(v), c, w);
        }
        sink.group();
    }
    // The top: pads round the end of the trunk.
    let top = knots[4];
    pad(sink, rng, top, top + Vec3::Y * w0 * 0.3, w0 * 1.2);
    for _ in 0..2 {
        let c = top + rng.around() * w0 * rng.range((0.9, 1.5)) - Vec3::Y * w0 * rng.range((0.0, 0.5));
        // (From the trunk a little below its end: straight below the end is beside a leaning trunk.)
        sink.stick(at(1.0 - (w0 * 0.6 / (ht * 0.86)).min(0.25)), c, sink.size(3.2, 1.0));
        let w = w0 * rng.range((0.65, 0.95));
        pad(sink, rng, top, c, w);
    }
}

/// A fir up close: one straight stem to the tip, and whorls of branches
/// round it all the way up, each a little shorter than the one below, so
/// the tree is a spire. The branches droop under their own weight and lift
/// at the end, and carry flat sprays of needles along their length.
fn fir(sink: &mut Sink, rng: &mut Rng, foot: Vec3, up: Vec3, ht: f32, r0: f32) {
    let top = foot + up * ht;
    let thick = |u: f32| (r0 * (1.0 - 0.95 * u)).max(2.4);
    sink.stick(foot - Vec3::Y * 30.0, foot + up * r0 * 1.5, r0 * 1.2);
    for k in 0..5 {
        let (u0, u1) = (k as f32 / 5.0, (k + 1) as f32 / 5.0);
        sink.stick(foot.lerp(top, u0), foot.lerp(top, u1), thick((u0 + u1) * 0.5));
    }
    let start = rng.range((0.12, 0.18));
    let whorls = ((ht / 115.0) as u32).clamp(6, 15);
    let reach = ht * rng.range((0.17, 0.22)) * 1.1;
    for w in 0..whorls {
        let k = w as f32 / whorls as f32;
        let p = foot.lerp(top, start + k * (1.0 - start) * 0.96);
        let len = reach * (1.0 - 0.86 * k) * rng.range((0.85, 1.0));
        let n = if k < 0.6 { 5 } else { 4 };
        let turn = rng.unit() * t::TURN;
        for b in 0..n {
            let az = turn + (b as f32 + rng.range((-0.2, 0.2))) * t::TURN / n as f32;
            let out = Vec3::new(az.cos(), 0.0, az.sin());
            let sag = len * 0.16 * (1.0 - k);
            let mid = p + out * len * 0.5 - Vec3::Y * sag;
            let tip = p + out * len - Vec3::Y * sag * 0.6;
            sink.stick(p, mid, (thick(k) * 0.3).max(sink.size(2.4, 1.0)));
            sink.stick(mid, tip, sink.size(2.4, 0.7));
            // Sprays: one at the end, and one halfway on the longer branches.
            let spots: &[f32] = if len > 130.0 { &[0.5, 0.95] } else { &[0.8] };
            for &v in spots {
                let c = if v < 0.75 { p.lerp(mid, v * 2.0) } else { mid.lerp(tip, v * 2.0 - 1.0) };
                let wide = len * if spots.len() == 2 { 0.30 } else { 0.42 };
                sink.out.push(Prim { c, h: Vec3::new(wide, wide * 0.30 + 6.0, wide), mat: sink.shade, shape: SPHERE, r: 4.0 });
            }
        }
    }
    // The leader.
    let w = ht * 0.018 + 14.0;
    sink.out.push(Prim { c: top - up * w, h: Vec3::new(w, w * 2.2, w), mat: sink.shade, shape: SPHERE, r: 0.0 });
}

/// How far a birch's branches reach and how wide its hanging foliage is, as
/// fractions of its height.
const BIRCH_REACH: f32 = 0.17;
const BIRCH_PAD: f32 = 0.034;

/// A birch, after photographs: slender white stems, often two or three from
/// one foot leaning apart and straightening as they rise, with no spreading
/// roots; thin branches that leave the stem steeply upward and arch over;
/// and light foliage hanging from them in strands, so the crown is a narrow,
/// airy oval you can see the stems through.
fn birch(sink: &mut Sink, rng: &mut Rng, foot: Vec3, ht: f32, r0: f32, age: f32) {
    sink.bark = t::BIRCH;
    sink.leaf = t::BIRCH_SHADE;
    let pick = rng.unit();
    let stems = if age < 0.5 || pick < 0.5 { 1 } else if pick < 0.8 { 2 } else { 3 };
    let turn = rng.unit() * t::TURN;
    for i in 0..stems {
        let az = turn + (i as f32 + rng.range((-0.2, 0.2))) * t::TURN / stems as f32;
        let d = Vec3::new(az.cos(), 0.0, az.sin());
        let splay = if stems == 1 { rng.range((0.0, 0.07)) } else { rng.range((0.10, 0.22)) };
        let h = ht * if i == 0 { 1.0 } else { rng.range((0.75, 0.95)) };
        let r = r0 * if stems == 1 { 1.0 } else { 0.8 } * h / ht;
        let base = foot + d * if stems == 1 { 0.0 } else { r * 0.7 };
        let top = base + d * h * splay * 0.6 + Vec3::Y * h + rng.around() * h * 0.03;
        let ctrl = base + d * h * splay * 0.9 + Vec3::Y * h * 0.45;
        let at = |u: f32| base.lerp(ctrl, u).lerp(ctrl.lerp(top, u), u);
        // (Its sticks join `at` at seven points: what grows from it starts on them.)
        let s = sink.s;
        let stem = |u: f32| along_taper(s, base, ctrl, top, 7, u);
        let thick = |u: f32| (r * (1.0 - 0.9 * u)).max(2.2);
        // The stem, a little swollen where it meets the ground.
        sink.stick(base - Vec3::Y * 30.0, base + Vec3::Y * r * 1.4, r * 1.22);
        let n = if sink.s <= 64.0 { 7 } else { 1 };
        for k in 0..n {
            let (u0, u1) = (k as f32 / n as f32, (k + 1) as f32 / n as f32);
            sink.stick(at(u0), at(u1), thick((u0 + u1) * 0.5));
        }
        // Branches, spiralling up the stem from a third of the way.
        let nb = ((16.0 * age.powf(0.7)) as u32).max(6);
        for k in 0..nb {
            let u = 0.32 + 0.66 * (k as f32 + rng.unit()) / nb as f32;
            let p = stem(u);
            let a = k as f32 * 2.399_963 + rng.unit();
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            // Longest about halfway up: a narrow oval crown.
            let shape = (1.0 - ((u - 0.5) / 0.55).powi(2)).max(0.25);
            let len = ht * BIRCH_REACH * shape * rng.range((0.7, 1.1));
            let bend = p + (out * 0.35 + Vec3::Y * 0.55) * len;
            let end = p + out * len * 0.85 + Vec3::Y * len * 0.22;
            let rb = (thick(u) * 0.4).max(sink.size(2.3, 0.8));
            // (Thin wood is dark on a birch.)
            sink.bark = if rb >= 3.6 { t::BIRCH } else { t::BARK };
            taper(sink, p, bend, end, rb, (rb * 0.7).max(sink.size(2.2, 0.6)), 2);
            sink.bark = t::BIRCH;
            let on = |v: f32| p.lerp(bend, v).lerp(bend.lerp(end, v), v);
            let wood = |v: f32| along_taper(s, p, bend, end, 2, v);
            for v in [0.5, 0.78, 1.0] {
                let w = ht * BIRCH_PAD * shape.sqrt() * rng.range((0.8, 1.25));
                let radii = Vec3::new(w * rng.range((1.0, 1.3)), w * rng.range((1.5, 2.1)), w * rng.range((1.0, 1.3)));
                let c = on(v) - Vec3::Y * radii.y * 0.55 + rng.around() * w * 0.3;
                hanging(sink, rng, wood(v), c, radii);
            }
        }
        // And the top of the stem.
        let w = ht * BIRCH_PAD;
        hanging(sink, rng, top, top - Vec3::Y * w * 0.6, Vec3::new(w, w * 1.7, w));
        sink.group();
    }
}

/// A mass of a birch's hanging foliage, below `from` on a branch. Up close
/// it is filled with leaves on falling twigs (see `chunk::twig_leaves`), and
/// a couple of those twigs are real.
fn hanging(sink: &mut Sink, rng: &mut Rng, from: Vec3, c: Vec3, radii: Vec3) {
    if sink.s > 16.0 {
        sink.clump(c, radii);
        return;
    }
    sink.out.push(Prim { c, h: radii, mat: t::BIRCH_SHADE, shape: SPHERE, r: 5.0 });
    if sink.s <= 4.0 {
        for _ in 0..2 {
            let tip = from + rng.around() * radii.x * rng.range((0.4, 0.9)) - Vec3::Y * radii.y * rng.range((0.5, 1.1));
            sink.end_twig(from, tip, 0.5, t::BIRCH_TWIG);
        }
    }
}

/// A curved, tapering piece of wood from `a` to `b`, bending toward `ctrl`,
/// as a chain of `n` sticks.
/// The point `u` (0 to 1) of the way along what `taper` draws from `a` to `b` round
/// `ctrl` in `n` sticks, at cells `s` cm wide: on the axis of one of those sticks, not
/// on the curve they follow (which bulges away from them by up to a quarter of the
/// distance from `ctrl` to the chord, more than a twig's radius).
fn along_taper(s: f32, a: Vec3, ctrl: Vec3, b: Vec3, n: u32, u: f32) -> Vec3 {
    let n = if s > 64.0 { 1 } else { n };
    let at = |k: u32| {
        let u = k as f32 / n as f32;
        a.lerp(ctrl, u).lerp(ctrl.lerp(b, u), u)
    };
    let f = (u.clamp(0.0, 1.0) * n as f32).min(n as f32 - 1e-4);
    at(f as u32).lerp(at(f as u32 + 1), f.fract())
}

/// The point of the stick from `a` to `b` nearest to `p`.
fn onto(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let d = b - a;
    a + d * ((p - a).dot(d) / d.length_squared().max(1e-6)).clamp(0.0, 1.0)
}

fn taper(sink: &mut Sink, a: Vec3, ctrl: Vec3, b: Vec3, r_a: f32, r_b: f32, n: u32) {
    let at = |k: u32| {
        let u = k as f32 / n as f32;
        a.lerp(ctrl, u).lerp(ctrl.lerp(b, u), u)
    };
    if sink.s > 64.0 {
        // Far away, one stick.
        sink.stick(a, b, (r_a + r_b) * 0.5);
        return;
    }
    for k in 0..n {
        sink.stick(at(k), at(k + 1), r_a + (r_b - r_a) * (k as f32 + 0.5) / n as f32);
    }
}

/// One limb of an oak and everything it carries: it runs part of the way
/// toward the points it must reach, with a kink, then divides in two.
///
/// `heading` is the direction the wood it grows from was running: the limb
/// leaves that way and curves into its own, and it tapers along its length,
/// so forks are smooth joints, not sticks stuck together.
fn limb(sink: &mut Sink, rng: &mut Rng, from: Vec3, r: f32, ends: &mut [Vec3], ht: f32, heading: Vec3) {
    let n = ends.len();
    let centre = ends.iter().copied().sum::<Vec3>() / n as f32;
    let to = if n == 1 { centre } else { from.lerp(centre, rng.range((0.42, 0.58))) };
    let run = to - from;
    // Crooked: the middle is pushed aside and a little upward, so limbs arch.
    let aside = run.cross(Vec3::new(rng.unit() - 0.5, rng.unit() - 0.5, rng.unit() - 0.5)).normalize_or_zero();
    let bend = from.lerp(to, rng.range((0.4, 0.6))) + aside * run.length() * 0.2 + Vec3::Y * run.length() * 0.09;
    let ctrl = bend.lerp(from + heading * run.length() * 0.5, 0.5);
    let r_end = r * 0.8;
    let pieces = if r > 10.0 { 5 } else if r > 4.0 { 3 } else { 1 };
    taper(sink, from, ctrl, to, r, r_end, pieces);
    let s = sink.s;
    let wood = |u: f32| along_taper(s, from, ctrl, to, pieces, u);
    let elbow = from.lerp(ctrl, 0.5).lerp(ctrl.lerp(to, 0.5), 0.5);
    let heading = (to - ctrl).normalize_or(heading);
    if n == 1 {
        // A twig end: a mass of leaves, with smaller ones around and behind
        // it so the dome's outline is lumpy.
        let rp = ht * OAK_PAD * rng.range((0.85, 1.25));
        if sink.twiggy && sink.s <= 16.0 {
            // The branch ends in a few sprays: a fan of twigs reaching up
            // and out, inside a generous lumpy mass that the mesher fills
            // with leaves on finer, virtual twigs (see `chunk::twig_leaves`).
            // The masses are the tree's foliage from a distance too: there
            // is no other, bigger shape over them.
            for _ in 0..5 {
                let at = elbow.lerp(to, rng.range((0.35, 1.1))) + rng.around() * rp * rng.range((0.25, 1.0)) + Vec3::Y * rp * rng.range((-0.35, 0.55));
                let w = rp * rng.range((0.40, 0.62));
                // (On the limb's own sticks: the curve they follow is off them.)
                let from = wood(0.5 + 0.5 * rng.range((0.3, 0.9)));
                sink.stick(from, at, sink.size(4.5, 1.4));
                let radii = Vec3::new(w * rng.range((1.25, 1.6)), w * rng.range((0.9, 1.15)), w * rng.range((1.25, 1.6)));
                sink.out.push(Prim { c: at + Vec3::Y * w * 0.3, h: radii, mat: sink.shade, shape: SPHERE, r: 4.0 });
                let out_from = (at - from).normalize_or(Vec3::X);
                for _ in 0..7 {
                    let d = (rng.around() + out_from * 0.4 + Vec3::Y * rng.range((-0.1, 0.9))).normalize_or(Vec3::X);
                    let tip = at + d * w * rng.range((0.7, 1.3));
                    let twig = sink.twig;
                    sink.end_twig(at, tip, 0.5, twig);
                }
            }
            return;
        }
        let mut pad = |at: Vec3, k: f32, rng: &mut Rng| {
            let rp = rp * k;
            sink.clump(at, Vec3::new(rp * rng.range((0.9, 1.35)), rp * rng.range((0.65, 0.9)), rp * rng.range((0.9, 1.35))));
        };
        pad(to + Vec3::Y * rp * 0.3, 1.0, rng);
        for _ in 0..2 {
            let at = to + rng.around() * rp * rng.range((0.8, 1.3)) + Vec3::Y * rp * rng.range((-0.45, 0.5));
            let k = rng.range((0.55, 0.85));
            pad(at, k, rng);
        }
        return;
    }
    // Divide the points in two along the direction they are most spread in.
    let far = ends.iter().copied().max_by(|a, b| (*a - centre).length_squared().total_cmp(&(*b - centre).length_squared())).unwrap();
    let axis = (far - centre).normalize_or(Vec3::X);
    ends.sort_by(|a, b| a.dot(axis).total_cmp(&b.dot(axis)));
    let cut = if n <= 3 { 1 } else { ((n as f32 * rng.range((0.35, 0.65))) as usize).clamp(1, n - 1) };
    let (a, b) = ends.split_at_mut(cut);
    for half in [a, b] {
        let rc = (r_end * 1.04 * (half.len() as f32 / n as f32).powf(0.42)).max(sink.size(2.2, 0.7));
        limb(sink, rng, to, rc, half, ht, heading);
    }
}

/// Farthest a tree's shapes can lie from its foot, sideways (cm).
pub fn spread(sp: Species) -> f32 {
    let f = form(sp);
    if sp == Species::Bush {
        return f.height.1 * 1.7 * 0.9;
    }
    if sp == Species::Oak {
        return f.height.1 * (OAK_REACH + OAK_PAD * 4.2);
    }
    if sp == Species::Camphor {
        return f.height.1 * (CAMPHOR.reach + OAK_PAD * 4.2);
    }
    if sp == Species::Pine {
        return f.height.1 * 1.0;
    }
    if sp == Species::Fir {
        return f.height.1 * 0.42;
    }
    if sp == Species::Birch {
        return f.height.1 * (0.19 + BIRCH_REACH + BIRCH_PAD * 3.0);
    }
    f.height.1 * (f.reach.1 + f.clump * 5.2 + f.lean * 1.6 + 0.02)
}

/// Can a tree stand here? Returns the ground height if so.
fn ground_for_tree(x: i32, z: i32, clear_of_house: i32) -> Option<f32> {
    if t::near_house(x, z, clear_of_house) || crate::water::in_bed(x, z) {
        return None;
    }
    let ground = t::surface_height(x, z);
    if !(t::WATER + 190.0..t::treeline(x, z)).contains(&ground) {
        return None;
    }
    let slope = (t::base_height(x + 80, z) - t::base_height(x - 80, z)).abs().max((t::base_height(x, z + 80) - t::base_height(x, z - 80)).abs()) / 160.0;
    if slope > 0.55 {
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
    Species::Oak
}

/// The hand-planted birch grove by the house (cm).
const HOUSE_GROVE: (i32, i32) = (t::HOUSE_X - 1700, t::HOUSE_Z - 900);

/// How strongly a spot belongs to a birch grove (0 = not at all). Birches
/// do not stand alone: they spread from their roots into colonies, so they
/// come as groves some tens of metres across, on open ground and at the
/// edge of the woods.
fn birch_grove(x: i32, z: i32) -> f32 {
    let (dx, dz) = ((x - HOUSE_GROVE.0) as f32, (z - HOUSE_GROVE.1) as f32);
    let planted = 1.0 - t::smoothstep(700.0, 1000.0, (dx * dx + dz * dz).sqrt());
    let wild = t::smoothstep(0.24, 0.30, t::noise2i(x, z, 4200, t::SEED ^ 0x7B1) + 0.25 * t::noise2i(x, z, 900, t::SEED ^ 0x7B3));
    planted.max(wild * (1.0 - t::smoothstep(0.55, 0.85, t::forest(x, z))))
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

const LAYERS: [Layer; 5] = [
    // Giants, far apart.
    Layer { cell: 2560, salt: 0xA1, chance: |d| (d - 0.55) * 0.9, max_cell: 256 },
    // The canopy, and lone trees out on the meadows.
    Layer { cell: 640, salt: 0xA2, chance: |d| d * 0.80 + 0.012, max_cell: 256 },
    // Young trees under and between them.
    Layer { cell: 320, salt: 0xA3, chance: |d| d * 0.22, max_cell: 64 },
    // Bushes: thickest at the forest's edge.
    Layer { cell: 200, salt: 0xA4, chance: |d| 0.02 + 0.22 * (1.0 - (d - 0.35).abs() * 3.0).max(0.0), max_cell: 16 },
    // Birch groves: close together, only inside a grove (see `birch_grove`).
    Layer { cell: 270, salt: 0xA5, chance: |_| 0.62, max_cell: 256 },
];

/// One tree of the forest: which it is, where it stands and what it is like. Its number
/// is its layer and its cell in that layer's grid (the oak by the house has one of its
/// own), so that what is known of a tree (felled.rs) can be kept against it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tree {
    pub id: u64,
    pub sp: Species,
    pub foot: Vec3,
    pub seed: u32,
    pub age: f32,
}

/// The number of the oak by the house.
const HOUSE_OAK: u64 = u64::MAX;

impl Tree {
    /// Its shapes as it grew, for cells `s` cm wide.
    pub fn grow(&self, s: i32, out: &mut Vec<Prim>) {
        grow(self.sp, self.foot, self.seed, self.age, s, out)
    }

    /// Farthest its shapes can lie from its foot, sideways (cm).
    pub fn reach(&self) -> f32 {
        spread(self.sp) * if self.id == HOUSE_OAK { 1.3 } else { 1.0 }
    }

    /// The tree with this number, if there is one.
    pub fn by_id(id: u64) -> Option<Tree> {
        if id == HOUSE_OAK {
            return Some(house_oak());
        }
        let cell = |v: u64| ((v & 0x3FFF_FFFF) as i32) << 2 >> 2;
        tree_at((id >> 60) as usize, cell(id >> 30), cell(id))
    }
}

/// The house oak: one full-grown oak planted by hand, on your left as you face the
/// door. It is older and bigger than any other.
fn house_oak() -> Tree {
    let (hx, hz) = (t::HOUSE_X + 900, t::HOUSE_Z - 650);
    Tree { id: HOUSE_OAK, sp: Species::Oak, foot: Vec3::new(hx as f32, t::surface_height(hx, hz), hz as f32), seed: 0x0A4, age: 1.25 }
}

/// The tree of cell (gx, gz) of layer `li`, if one grows there.
fn tree_at(li: usize, gx: i32, gz: i32) -> Option<Tree> {
    let layer = LAYERS.get(li)?;
    let g = layer.cell;
    let h = t::hash3(gx, 91, gz, t::SEED ^ 0x7EE ^ layer.salt);
    let h2 = t::hash3(gx, 92, gz, t::SEED ^ 0x7EF ^ layer.salt);
    let (x, z) = (gx * g + (h % (g as u32 * 3 / 4)) as i32, gz * g + ((h >> 10) % (g as u32 * 3 / 4)) as i32);
    let roll = (h2 & 1023) as f32 / 1023.0;
    // A birch grove is all birch (with bushes): the other trees keep out.
    let grove = if li == 3 { 0.0 } else { birch_grove(x, z) };
    let chance = if li == 4 { (layer.chance)(0.0) * grove } else { (layer.chance)(t::forest(x, z)) * (1.0 - grove) };
    if roll >= chance {
        return None;
    }
    let ground = ground_for_tree(x, z, if li < 2 { 900 } else { 520 })?;
    // Toward the treeline the forest thins out and the trees are
    // stunted; above it there are none. Crests and summits that
    // stand well above the land around them stay bare too.
    let line = t::treeline(x, z);
    let thin = t::smoothstep(line - 4500.0, line, ground);
    let around = (t::base_height(x + 5000, z) + t::base_height(x - 5000, z) + t::base_height(x, z + 5000) + t::base_height(x, z - 5000)) * 0.25;
    let exposed = t::smoothstep(500.0, 1700.0, ground - around);
    if roll >= chance * (1.0 - thin) * (1.0 - exposed) {
        return None;
    }
    let foot = Vec3::new(x as f32, ground, z as f32);
    let size = (h2 >> 10 & 1023) as f32 / 1023.0;
    let (sp, age) = match li {
        0 => (if ground > 10500.0 { Species::Fir } else { Species::Camphor }, 0.85 + size * 0.15),
        1 => (species_at(x, z, ground, h2), 0.62 + size * 0.38),
        2 => (species_at(x, z, ground, h2), 0.22 + size * 0.26),
        4 => (Species::Birch, 0.6 + size * 0.4),
        _ => (Species::Bush, 0.6 + size * 0.4),
    };
    let age = age * (1.0 - 0.45 * t::smoothstep(line - 3500.0, line, ground));
    let id = (li as u64) << 60 | (gx as u32 as u64 & 0x3FFF_FFFF) << 30 | (gz as u32 as u64 & 0x3FFF_FFFF);
    Some(Tree { id, sp, foot, seed: h ^ h2.rotate_left(13), age })
}

/// Every tree whose shapes can touch the box x0..x1, z0..z1 (cm), for cells `s` cm wide
/// (the coarser levels leave the small ones out).
pub fn each_tree(s: i32, (x0, z0): (i32, i32), (x1, z1): (i32, i32), mut f: impl FnMut(Tree)) {
    let oak = house_oak();
    let m = oak.reach().ceil() as i32;
    let (hx, hz) = (oak.foot.x as i32, oak.foot.z as i32);
    if x0 - m < hx && hx < x1 + m && z0 - m < hz && hz < z1 + m {
        f(oak);
    }
    for (li, layer) in LAYERS.iter().enumerate() {
        if s > layer.max_cell {
            continue;
        }
        let g = layer.cell;
        let widest = match li {
            0 => spread(Species::Camphor),
            1 => spread(Species::Oak).max(spread(Species::Pine)),
            2 => spread(Species::Oak) * 0.5,
            3 => spread(Species::Bush),
            _ => spread(Species::Birch),
        };
        let m = widest.ceil() as i32 + g;
        for gz in (z0 - m).div_euclid(g)..=(z1 + m).div_euclid(g) {
            for gx in (x0 - m).div_euclid(g)..=(x1 + m).div_euclid(g) {
                if let Some(tree) = tree_at(li, gx, gz) {
                    f(tree);
                }
            }
        }
    }
}

/// All tree shapes that can touch the box x0..x1, z0..z1 (cm), for cells `s` cm wide:
/// the trees as they grew, but for those that have been cut (felled.rs), of which what
/// still stands and what lies on the ground.
pub fn place(s: i32, (x0, z0): (i32, i32), (x1, z1): (i32, i32), out: &mut Vec<Prim>) {
    place_with_crowns(s, (x0, z0), (x1, z1), out, None)
}

/// As `place`; and `crowns`, if given, gets the masses of broadleaf foliage
/// whose fallen leaves reach the box (`terrain::leaf_drift`), which may be
/// of trees that do not reach it. (With the masses that touched a column
/// only, the leaves on the ground stopped short at the edges of a column
/// that a crown did not reach: in squares of 64 cm and of 2.56 m where the
/// cells are 1 and 4 cm, in snow or bare ground.)
pub fn place_with_crowns(s: i32, (x0, z0): (i32, i32), (x1, z1): (i32, i32), out: &mut Vec<Prim>, mut crowns: Option<&mut Vec<Prim>>) {
    let (lo, hi) = (Vec3::new(x0 as f32, -1e9, z0 as f32), Vec3::new(x1 as f32, 1e9, z1 as f32));
    let cut = crate::felled::any();
    let m = if crowns.is_some() { t::LEAF_DRIFT_REACH } else { 0 };
    each_tree(s, (x0 - m, z0 - m), (x1 + m, z1 + m), |tree| {
        let first = out.len();
        tree.grow(s, out);
        if cut {
            crate::felled::apply(&tree, out, first);
        }
        if let Some(crowns) = crowns.as_deref_mut() {
            for p in &out[first..] {
                if t::is_leaf_mass(p.mat) {
                    let (c, h) = t::leaf_drift(p);
                    if c.x - h.x < hi.x && c.x + h.x > lo.x && c.z - h.z < hi.z && c.z + h.z > lo.z {
                        crowns.push(*p);
                    }
                }
            }
        }
        // Keep only what reaches the box.
        let mut keep = first;
        for i in first..out.len() {
            if out[i].overlaps(lo, hi) {
                out[keep] = out[i];
                keep += 1;
            }
        }
        out.truncate(keep);
    });
    // What lies where it fell, which may be further from its foot than a tree reaches.
    if cut {
        crate::felled::lying(s, lo, hi, out);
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

    /// The nearest points of two segments (each from `p` along `d`), as shares of their lengths.
    fn nearest(p1: Vec3, d1: Vec3, p2: Vec3, d2: Vec3) -> (f32, f32) {
        let r = p1 - p2;
        let (a, e, f) = (d1.length_squared(), d2.length_squared(), d2.dot(r));
        if a <= 1e-9 && e <= 1e-9 {
            return (0.0, 0.0);
        }
        if a <= 1e-9 {
            return (0.0, (f / e).clamp(0.0, 1.0));
        }
        let c = d1.dot(r);
        if e <= 1e-9 {
            return ((-c / a).clamp(0.0, 1.0), 0.0);
        }
        let b = d1.dot(d2);
        let den = a * e - b * b;
        let mut s = if den > 1e-9 { ((b * f - c * e) / den).clamp(0.0, 1.0) } else { 0.0 };
        let mut u = (b * s + f) / e;
        if u < 0.0 {
            u = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else if u > 1.0 {
            u = 1.0;
            s = ((b - c) / a).clamp(0.0, 1.0);
        }
        (s, u)
    }

    /// How far apart two sticks' axes are, less their radii: under zero they overlap.
    fn apart(a: &Prim, b: &Prim) -> f32 {
        let (s, u) = nearest(a.c, a.h, b.c, b.h);
        (a.c + a.h * s - b.c - b.h * u).length() - a.r - b.r
    }

    /// The sticks of a tree that hold to nothing in the ground: for each set of sticks
    /// that hold together and have no point of an axis under the ground, the stick of it
    /// nearest to a stick outside it, that stick, and how far apart they are (cm).
    /// Two sticks hold together when their axes come within 0.95 of their two radii,
    /// and half a centimetre: they then share voxels at any cell size.
    fn gaps(shapes: &[Prim]) -> Vec<(Prim, Prim, f32)> {
        let sticks: Vec<Prim> = shapes.iter().copied().filter(|p| p.shape == t::CAPSULE).collect();
        let n = sticks.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for i in 0..n {
            let (ci, hi) = sticks[i].bounds();
            for j in i + 1..n {
                let (cj, hj) = sticks[j].bounds();
                if ((ci - cj).abs() - hi - hj).max_element() > 0.0 {
                    continue;
                }
                if apart(&sticks[i], &sticks[j]) <= 0.5 - 0.05 * (sticks[i].r + sticks[j].r) {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                    parent[a] = b;
                }
            }
        }
        let mut held = vec![false; n];
        for i in 0..n {
            let p = &sticks[i];
            if [0.0, 0.5, 1.0].iter().any(|&u| {
                let q = p.c + p.h * u;
                q.y < t::surface_height(q.x as i32, q.z as i32) + 1.0
            }) {
                let root = find(&mut parent, i);
                held[root] = true;
            }
        }
        let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
        let mut loose: Vec<usize> = roots.iter().copied().filter(|&r| !held[r]).collect();
        loose.sort_unstable();
        loose.dedup();
        loose
            .into_iter()
            .map(|set| {
                let mut best = (sticks[set], sticks[set], f32::MAX);
                for i in (0..n).filter(|&i| roots[i] == set) {
                    for j in (0..n).filter(|&j| roots[j] != set) {
                        let d = apart(&sticks[i], &sticks[j]);
                        if d < best.2 {
                            best = (sticks[i], sticks[j], d);
                        }
                    }
                }
                best
            })
            .collect()
    }

    /// A tree is one thing: every stick of it holds, through the others, to one that
    /// is in the ground. (A bough that starts a few centimetres off its limb is a
    /// bough in the air: voxels that touch nothing, and a piece of the tree that comes
    /// away by itself when the tree is cut.)
    #[test]
    fn every_stick_holds_to_the_ground() {
        let mut report = Vec::new();
        for sp in ALL {
            let mut found = Vec::new();
            for seed in 0..20 {
                for (age, cell) in [0.3, 0.6, 1.0, 1.25].into_iter().flat_map(|a| [(a, 4), (a, 1)]) {
                    let (x, z) = (t::HOUSE_X + 3000, t::HOUSE_Z + 3000);
                    let mut out = Vec::new();
                    grow(sp, Vec3::new(x as f32, t::surface_height(x, z), z as f32), seed * 7919 + 1, age, cell, &mut out);
                    for (a, b, d) in gaps(&out) {
                        found.push(format!("seed {seed} age {age} cells {cell} cm: {d:.1} cm between the stick from {:?} to {:?} (r {}) and the one from {:?} to {:?} (r {})", a.c.round(), (a.c + a.h).round(), a.r, b.c.round(), (b.c + b.h).round(), b.r));
                    }
                }
            }
            if !found.is_empty() {
                report.push(format!("{sp:?}: {} sets of sticks hold to nothing:\n{}", found.len(), found[..found.len().min(6)].join("\n")));
            }
        }
        assert!(report.is_empty(), "{}", report.join("\n"));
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
            assert!(shapes(Species::Oak, s).iter().any(|p| p.mat == t::LEAVES || p.mat == t::SHADE), "oak has no crown at {s} cm");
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
