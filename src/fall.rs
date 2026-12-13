//! Pieces of trees on their way down.
//!
//! When the digging cuts a tree through, felled.rs says which pieces of it no longer
//! hold to the ground. Each is then taken out of the world and let fall:
//!
//! 1. Its mesh is made, on other threads, by the chunk mesher itself: the chunks it is
//!    in, with nothing in them but the piece. So it looks exactly as it did standing.
//! 2. The generator is told to leave it out, and the chunks it was in are made again;
//!    meanwhile the mesh is drawn where the piece grew.
//! 3. It falls as one rigid body (Rapier): its sticks as capsules, its foliage as weight.
//!    What it comes down on is the ground as generated (not what was dug or built: a
//!    hole dug under it is not fallen into), the trunks and boughs of the trees around
//!    and what is left of its own, boulders and the house. Its mesh is drawn with the
//!    body's pose (`vs` in mesh.wgsl). While it falls it is in no chunk: it casts no
//!    shadow and stops no ray.
//! 4. At rest, the generator is told where it lies, and makes it there: voxels like the
//!    rest of the world, lit, walked on, dug into. Its mesh goes when the chunks are there.
//!
//! All lengths in the physics are metres from the tree's foot; the world's are cm.

use crate::chunk::{self, Mask, Op};
use crate::felled::{self, Pose, State};
use crate::gpu::{BODIES, Renderer};
use crate::stream::Streamer;
use crate::terrain::{self as t, Prim, Tile, PAD};
use crate::trees::{self, Tree};
use glam::{DVec3, IVec3, Mat3, Quat, Vec3};
use rapier3d::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};

/// A piece's mesh, chunk by chunk: the chunk, its vertices, its indices and how many
/// of them are one-sided triangles.
/// A piece's chunk meshes at one level: chunk, vertices, indices, one-sided indices.
type Meshes = Vec<(IVec3, Vec<chunk::Vert>, Vec<u16>, u32)>;

/// How far round a piece's shapes what is made of them can reach (cm): the
/// leaf cards on its twigs are 46 cm across (`chunk::twig_leaves`). (Not
/// round its leafy shapes alone: they are what sets its reach.)
const SHAPE_REACH: f32 = 50.0;

/// The boxes (cm) that a piece's shapes for one ring touch, where `pose` puts
/// them: the world's chunks to make again when it leaves or comes to lie.
/// Not one box round the whole piece: for a big oak that was 3840 chunks of
/// the 1 cm ring and 1950 of the 4 cm one to make again, nearly all of them
/// the air in its crown, and its fall waited for them.
fn shape_boxes(shapes: &[Prim], pose: &Pose) -> Vec<(IVec3, IVec3)> {
    shapes
        .iter()
        .map(|p| {
            let (c, h) = felled::moved(p, pose).bounds();
            int_box((c - h - SHAPE_REACH, c + h + SHAPE_REACH))
        })
        .collect()
}

/// A piece no longer moves when it has been slower than this (m/s, and rad/s) for `STILL` seconds.
const SLOW: f32 = 0.08;
const STILL: f32 = 0.8;
/// A tree sawn straight through stands on its stump: its weight is over the cut, and a
/// trunk is wide. What takes a real one over is the notch cut in its side, and the wind.
/// Here a piece that stands on a cut end is drawn sideways, the way its weight hangs
/// from the cut, by this share of its weight, until it leans `LEANT` degrees (from
/// there its weight does the rest) or for `LEAN_FOR` seconds (it is held by its
/// neighbours, and stays hung in them).
const LEAN: f32 = 0.2;
const LEANT: f32 = 14.0;
const LEAN_FOR: f32 = 10.0;
/// However it rolls, it is put to rest after this long (s).
const LONGEST: f32 = 30.0;
/// The chunks a piece left, or came to lie in, are waited for no longer than this (s).
const WAIT: f32 = 2.0;

enum Stage {
    /// Its mesh is being made; the world still has it.
    Meshing,
    /// The world is being made again without it (for so long).
    Leaving(f32),
    Falling,
    /// The world is being made again with it lying (for so long).
    Settling(f32),
    Done,
}

struct Body {
    piece: usize,
    /// Which pose of mesh.wgsl's `bodies` is its own (1 and up).
    slot: usize,
    stage: Stage,
    handle: Option<RigidBodyHandle>,
    /// Its meshes in the streamer (`Streamer::add_loose`).
    meshes: Vec<usize>,
    /// Its shapes at the level of each ring (empty for the rings it has no mesh at).
    shapes: Vec<Vec<Prim>>,
    pose: Pose,
    still: f32,
    age: f32,
    /// A piece that stands on its stump: the level direction its weight hangs to, in
    /// which it is drawn over (see `LEAN`).
    lean: Option<Vec3>,
}

/// What came away from one tree at one cut, falling together.
struct Group {
    tree: Tree,
    origin: DVec3,
    bodies: Vec<Body>,
    /// For each piece, its meshes at the level of each ring.
    made: Receiver<(Vec<Vec<(usize, Meshes, Vec<Prim>)>>, f64)>,
    /// The edits near the tree when it was cut.
    ops: Vec<Op>,
    world: Option<PhysicsWorld>,
    /// The world they fall in, when it has been set up (on another thread: it is some
    /// 45 ms of work for a big tree): with it, each body's handle and its lean.
    set_up: Option<Receiver<(PhysicsWorld, Vec<(RigidBodyHandle, Option<Vec3>)>)>>,
    /// When it was cut, and when its meshes were in (for the log).
    cut_at: std::time::Instant,
    meshed_at: Option<std::time::Instant>,
    /// Time not yet stepped (s).
    owed: f32,
}

/// The finest level a piece that comes away is meshed at, while it falls:
/// 1, cells of 4 cm. The rings finer than that get no mesh of their own, and
/// the piece's 4 cm one is drawn up to the camera (`first_ring`). Meshed at
/// 1 cm as well, an oak of 140 cm took 5.67 s on other threads before it
/// began to fall, in 5930 chunk meshes and 2.68 M triangles, against 0.34 s
/// (296, 0.45 M) at 4 cm. A moving piece does not need the finer one; once
/// it lies, the world's chunks have it at every level again.
const MOVING_FINEST: u32 = 1;

/// The first ring a falling piece has a mesh for (see `MOVING_FINEST`).
fn first_ring(base: u32, rings: usize) -> usize {
    (MOVING_FINEST.saturating_sub(base) as usize).min(rings - 1)
}

#[derive(Default)]
pub struct Falls {
    groups: Vec<Group>,
    used: [bool; BODIES],
}

fn v(p: Vec3) -> Vector {
    Vector::new(p.x, p.y, p.z)
}

/// A stick as a capsule, in metres from `origin`. A sawn end has no rounded cap: the
/// capsule's is drawn in by the radius there, so that two halves of a cut stick touch
/// and do not start inside each other.
fn capsule(p: &Prim, origin: Vec3) -> (Vector, Vector, f32) {
    let len = p.h.length().max(1e-3);
    let pull = (p.r / len).min(0.45);
    let a = if p.shape == t::STICK_FROM || p.shape == t::STICK_BOTH { pull } else { 0.0 };
    let b = if p.shape == t::STICK_TO || p.shape == t::STICK_BOTH { 1.0 - pull } else { 1.0 };
    (v((p.c + p.h * a - origin) * 0.01), v((p.c + p.h * b - origin) * 0.01), p.r * 0.01)
}

/// A stick that stands, less what the digging has taken off its ends (and nothing if
/// its whole axis is dug away): the generator makes such a stick whole and lets the
/// edits carve it, but a falling piece must not be held up by wood that is not there.
fn undug(p: &Prim, ops: &[Op]) -> Option<Prim> {
    let (c, h) = p.bounds();
    let near: Vec<Op> = ops.iter().copied().filter(|op| op.mat == t::AIR && op.overlaps((c - h).floor().as_ivec3(), (c + h).ceil().as_ivec3())).collect();
    if near.is_empty() {
        return Some(*p);
    }
    let n = ((p.h.length() / 4.0).ceil() as usize).clamp(2, 100);
    let wood = |k: &usize| !felled::dug(ops, p.c + p.h * (*k as f32 / n as f32));
    let (first, last) = ((0..=n).find(wood)?, (0..=n).rev().find(wood)?);
    (last > first).then(|| felled::stretch(p, first as f32 / n as f32, last as f32 / n as f32))
}

/// The meshes of a piece standing where it grew: every chunk of level `l` that its
/// shapes touch, made with nothing in it but them and the edits (so that a cut end is
/// the shape the digging gave it).
fn mesh_piece(l: u32, shapes: Vec<Prim>, ops: Vec<Op>) -> Meshes {
    let s = t::cell_size(l);
    let size = (t::CHUNK * s) as f32;
    let mut chunks: HashSet<IVec3> = HashSet::new();
    for p in &shapes {
        let (c, h) = p.bounds();
        let (lo, hi) = (((c - h - 3.0 * s as f32) / size).floor().as_ivec3(), ((c + h + 3.0 * s as f32) / size).floor().as_ivec3());
        for z in lo.z..=hi.z {
            for y in lo.y.max(0)..=hi.y {
                for x in lo.x..=hi.x {
                    chunks.insert(IVec3::new(x, y, z));
                }
            }
        }
    }
    let chunks: Vec<IVec3> = chunks.into_iter().collect();
    // No ground: a tile whose terrain is far below everything.
    let deep = -1e7f32;
    let tile = Tile { h: vec![deep; PAD * PAD], kind: vec![0; PAD * PAD], tuft: vec![0; PAD * PAD], cover: vec![0; PAD * PAD], hmin: deep, hmax: deep, feats: shapes, crowns: Vec::new() };
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let mut out = Vec::new();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&cc) = chunks.get(i) else { break };
                        if let Mask::Mixed(cols) = chunk::chunk_mask(l, cc, &tile, &ops) {
                            let m = chunk::mesh_chunk(l, cc, &tile, &cols, &ops);
                            if !m.idx.is_empty() {
                                mine.push((cc, m.verts, m.idx, m.one_sided));
                            }
                        }
                    }
                    mine
                })
            })
            .collect();
        for w in workers {
            out.extend(w.join().unwrap_or_default());
        }
    });
    out
}

fn int_box((lo, hi): (Vec3, Vec3)) -> (IVec3, IVec3) {
    (lo.floor().as_ivec3(), hi.ceil().as_ivec3())
}

impl Falls {
    /// Is anything on its way down?
    pub fn any(&self) -> bool {
        !self.groups.is_empty()
    }

    /// Forget everything on its way down (the world is about to be another: a save is loaded).
    pub fn clear(&mut self, st: &mut Streamer) {
        for b in self.groups.drain(..).flat_map(|g| g.bodies) {
            for k in b.meshes {
                st.free_loose(k);
            }
        }
        self.used = [false; BODIES];
    }

    /// The world was dug at: look at the trees it may have cut, and start what comes away.
    pub fn dug(&mut self, st: &Streamer, op: Op) {
        if op.mat != t::AIR || t::scene() != t::Scene::World {
            return;
        }
        let r = op.r.ceil() as i32 + 1;
        let mut near = Vec::new();
        trees::each_tree(4, (op.c.x - r, op.c.z - r), (op.c.x + r, op.c.z + r), |tree| near.push(tree));
        for tree in near {
            let reach = tree.reach() + op.r;
            let d = op.c.as_vec3() - tree.foot;
            if d.x.abs() > reach || d.z.abs() > reach {
                continue;
            }
            let t0 = std::time::Instant::now();
            let (foot, m) = (tree.foot.as_ivec3(), tree.reach().ceil() as i32 + 8);
            let ops = st.ops.read().unwrap().query(foot - IVec3::new(m, 400, m), foot + IVec3::new(m, 6000, m));
            let Some((rec, new)) = felled::cut(&tree, &ops) else { continue };
            let mut bodies = Vec::new();
            let mut work = Vec::new();
            for k in new {
                // (More at once than there are poses for: the rest stays where it grew, in the air.)
                let Some(slot) = (1..BODIES).find(|&b| !self.used[b]) else { break };
                self.used[slot] = true;
                println!("a piece of {:.0} kg comes away from a {:?} ({:.1} ms to tell)", rec.pieces[k].mass, tree.sp, t0.elapsed().as_secs_f64() * 1000.0);
                bodies.push(Body { piece: k, slot, stage: Stage::Meshing, handle: None, meshes: Vec::new(), shapes: Vec::new(), pose: Pose::GROWN, still: 0.0, age: 0.0, lean: None });
                work.push(k);
            }
            if bodies.is_empty() {
                continue;
            }
            let (tx, made) = channel();
            let (level, rings) = (st.base, st.num_rings);
            let near_ops = ops.clone();
            std::thread::Builder::new()
                .name("felled mesh".into())
                .spawn(move || {
                    // At the level of each ring, as the world's chunks are, each drawn
                    // where that ring is (see `add_loose`): so a piece far off is as
                    // coarse on its way down as when it lies, and coming to rest does
                    // not change it. (Made only at the finest, it was drawn finer
                    // than everything round it while it fell, and changed at rest.)
                    // (Not finer than `MOVING_FINEST`, though: see there.)
                    let t0 = std::time::Instant::now();
                    let first = first_ring(level, rings);
                    let all: Vec<Vec<(usize, Meshes, Vec<Prim>)>> = work
                        .iter()
                        .map(|&k| {
                            (0..rings)
                                .map(|ring| {
                                    let shapes = rec.piece_shapes(k, t::cell_size(level + ring as u32));
                                    let meshes = if ring >= first { mesh_piece(level + ring as u32, shapes.clone(), ops.clone()) } else { Vec::new() };
                                    (ring, meshes, shapes)
                                })
                                .collect()
                        })
                        .collect();
                    let _ = tx.send((all, t0.elapsed().as_secs_f64()));
                })
                .expect("start thread");
            self.groups.push(Group { tree, origin: tree.foot.as_dvec3(), bodies, made, ops: near_ops, world: None, set_up: None, owed: 0.0, cut_at: std::time::Instant::now(), meshed_at: None });
        }
    }

    /// Move on by `dt` seconds. Returns true when the world's chunks changed by it
    /// (a piece left them, or came to lie): what is kept of the world must be looked at again.
    pub fn update(&mut self, dt: f32, st: &mut Streamer, gpu: &mut Renderer) -> bool {
        let mut changed = false;
        for g in &mut self.groups {
            let Some(rec) = felled::get(g.tree.id) else { continue };
            let origin = g.origin.as_vec3();
            // 1. The meshes are there: the pieces leave the world.
            if let Ok((all, took)) = g.made.try_recv() {
                let t0 = std::time::Instant::now();
                let each = || all.iter().flatten().flat_map(|r| r.1.iter());
                let (chunks, triangles) = (each().count(), each().map(|m| m.2.len() / 3).sum::<usize>());
                let mut boxes = vec![Vec::new(); st.num_rings];
                for (b, meshes) in g.bodies.iter_mut().zip(all) {
                    for (ring, meshes, shapes) in meshes {
                        for (cc, verts, idx, one_sided) in &meshes {
                            b.meshes.extend(st.add_loose(gpu, *cc, ring, ring > first_ring(st.base, st.num_rings), b.slot as u32, verts, idx, *one_sided));
                        }
                        boxes[ring].extend(shape_boxes(&shapes, &Pose::GROWN));
                        b.shapes.push(shapes);
                    }
                    felled::set(g.tree.id, b.piece, State::Moving, Pose::GROWN);
                    b.stage = Stage::Leaving(0.0);
                }
                g.meshed_at = Some(std::time::Instant::now());
                t::forget_tiles();
                st.remake_rings(&boxes, true);
                println!("what comes away: {chunks} chunk meshes, {:.2} M triangles, made in {:.2} s on other threads; taken in in {:.1} ms", triangles as f64 / 1e6, took, t0.elapsed().as_secs_f64() * 1000.0);
                // (Now that the generator leaves them out: what stands is what they can fall on.)
                let (tx, rx) = channel();
                let (tree, rec, ops, pieces) = (g.tree, rec.clone(), g.ops.clone(), g.bodies.iter().map(|b| b.piece).collect::<Vec<_>>());
                std::thread::Builder::new().name("felled physics".into()).spawn(move || tx.send(physics(&tree, &rec, &pieces, &ops))).expect("start thread");
                g.set_up = Some(rx);
                changed = true;
            }
            if let Some((world, bodies)) = g.set_up.as_ref().and_then(|rx| rx.try_recv().ok()) {
                for (b, (handle, lean)) in g.bodies.iter_mut().zip(bodies) {
                    (b.handle, b.lean) = (Some(handle), lean);
                }
                g.world = Some(world);
                g.set_up = None;
            }
            // 2. They fall.
            let falling = g.bodies.iter().any(|b| matches!(b.stage, Stage::Falling));
            if let (Some(world), true) = (&mut g.world, falling) {
                for b in &g.bodies {
                    let (Some(h), Some(dir)) = (b.handle, b.lean) else { continue };
                    let body = &mut world.bodies[h];
                    body.reset_forces(false);
                    let tilt = (b.pose.rot * Vec3::Y).y.clamp(-1.0, 1.0).acos().to_degrees();
                    if matches!(b.stage, Stage::Falling) && tilt < LEANT && b.age < LEAN_FOR {
                        body.add_force(v(dir * LEAN * body.mass() * 9.81), true);
                    }
                }
                g.owed = (g.owed + dt).min(0.1);
                let step = world.integration_parameters.dt;
                while g.owed >= step {
                    world.step();
                    g.owed -= step;
                }
            }
            for b in &mut g.bodies {
                match &mut b.stage {
                    Stage::Leaving(waited) => {
                        *waited += dt;
                        // (Not less than 0.1 s, as it was: the jobs waited for are counted as
                        // soon as they are asked for, and the piece's own meshes are drawn
                        // already. The pine by the start camera fell 0.12 to 0.13 s after the
                        // cut instead of 0.17 s, A B B A B A.)
                        if *waited > 0.0 && g.world.is_some() && (st.coarse_outstanding() == 0 || *waited > WAIT) {
                            let meshed = g.meshed_at.map_or(0.0, |m| (m - g.cut_at).as_secs_f64());
                            println!("a piece starts to fall {:.2} s after the cut: its meshes in at {meshed:.2} s, then the world made again without it ({} chunk jobs still waiting{})", g.cut_at.elapsed().as_secs_f64(), st.coarse_outstanding(), if *waited > WAIT { ", no longer waited for" } else { "" });
                            b.stage = Stage::Falling;
                        }
                    }
                    Stage::Falling => {
                        let (Some(world), Some(h)) = (&g.world, b.handle) else { continue };
                        let body = &world.bodies[h];
                        let (at, rot) = (body.position().translation, body.position().rotation);
                        b.pose = Pose { pivot: origin, rot: Quat::from_xyzw(rot.x, rot.y, rot.z, rot.w), shift: Vec3::new(at.x, at.y, at.z) * 100.0 };
                        b.age += dt;
                        if std::env::var_os("FELL_TRACE").is_some() && ((b.age * 60.0).round() as u32).is_multiple_of(15) {
                            let com = body.center_of_mass();
                            println!("  {:5.2} s piece {}: tilt {:5.1} deg, centre of mass at ({:6.2}, {:6.2}, {:6.2}) m from the foot, {:5.2} m/s, {:5.2} rad/s", b.age, b.piece, (b.pose.rot * Vec3::Y).y.clamp(-1.0, 1.0).acos().to_degrees(), com.x, com.y, com.z, body.linvel().length(), body.angvel().length());
                        }
                        let slow = body.linvel().length() < SLOW && body.angvel().length() < SLOW;
                        b.still = if slow { b.still + dt } else { 0.0 };
                        let lost = at.y < -200.0;
                        if body.is_sleeping() || b.still > STILL || b.age > LONGEST || lost {
                            // 3. At rest: the world has it again, where it lies.
                            felled::set(g.tree.id, b.piece, if lost { State::Gone } else { State::Lying }, b.pose);
                            t::forget_tiles();
                            st.remake_rings(&b.shapes.iter().map(|shapes| shape_boxes(shapes, &b.pose)).collect::<Vec<_>>(), false);
                            println!("a piece of a {:?} came to rest after {:.1} s, {:.1} m from where it grew", g.tree.sp, b.age, b.pose.shift.length() / 100.0);
                            b.stage = Stage::Settling(0.0);
                            changed = true;
                        }
                    }
                    Stage::Settling(waited) => {
                        *waited += dt;
                        if *waited > 0.1 && (st.outstanding == 0 || *waited > WAIT) {
                            for k in b.meshes.drain(..) {
                                st.free_loose(k);
                            }
                            self.used[b.slot] = false;
                            b.stage = Stage::Done;
                            changed = true;
                        }
                    }
                    Stage::Meshing | Stage::Done => {}
                }
            }
        }
        self.groups.retain(|g| !g.bodies.iter().all(|b| matches!(b.stage, Stage::Done)));
        changed
    }

    /// Bring everything to where it will lie, without waiting to see it fall (for a save).
    pub fn finish(&mut self, st: &mut Streamer, gpu: &mut Renderer, pump: impl FnMut(&mut Streamer, &mut Renderer)) {
        self.run(f32::MAX, st, gpu, pump)
    }

    /// Let what is on its way down fall for `seconds` (or until all of it is at rest),
    /// as fast as it can be worked out. `pump`: what takes in the chunks made meanwhile.
    pub fn run(&mut self, seconds: f32, st: &mut Streamer, gpu: &mut Renderer, mut pump: impl FnMut(&mut Streamer, &mut Renderer)) {
        let mut fallen = 0.0;
        while self.any() && fallen < seconds {
            let falling = self.groups.iter().any(|g| g.bodies.iter().any(|b| matches!(b.stage, Stage::Falling)));
            if !falling {
                // (Waiting for meshes or chunks: that takes the time it takes.)
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            pump(st, gpu);
            self.update(if falling { 1.0 / 60.0 } else { 0.002 }, st, gpu);
            fallen += if falling { 1.0 / 60.0 } else { 0.0 };
        }
    }

    /// The poses for this frame (see `Renderer::write_bodies`), the camera being at `cam`.
    pub fn poses(&self, cam: DVec3) -> [[f32; 12]; BODIES] {
        let mut out = [[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]; BODIES];
        for g in &self.groups {
            let o = (g.origin - cam).as_vec3();
            for b in &g.bodies {
                let m = Mat3::from_quat(b.pose.rot);
                let d = o + b.pose.shift - m * o;
                let (r0, r1, r2) = (m.row(0), m.row(1), m.row(2));
                out[b.slot] = [r0.x, r0.y, r0.z, d.x, r1.x, r1.y, r1.z, d.y, r2.x, r2.y, r2.z, d.z];
            }
        }
        out
    }
}

/// The world a tree's pieces fall in: the ground, what stands on it, and the pieces.
fn physics(tree: &Tree, rec: &Arc<felled::Record>, pieces: &[usize], ops: &[Op]) -> (PhysicsWorld, Vec<(RigidBodyHandle, Option<Vec3>)>) {
    let mut world = PhysicsWorld::default();
    let origin = tree.foot;
    // How far anything can get: as far as the pieces are high, and some.
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for &k in pieces {
        let (a, z) = rec.piece_box(k, &Pose::GROWN);
        (lo, hi) = (lo.min(a), hi.max(z));
    }
    let far = (hi.y - lo.y) + 600.0;
    let (lo, hi) = (lo - far, hi + far);
    // The ground as generated, a height every half metre or so.
    let n = (((hi.x - lo.x).max(hi.z - lo.z) / 50.0) as usize).clamp(8, 240) + 1;
    let mut heights = Array2::repeat(n, n, 0.0f32);
    for iz in 0..n {
        for ix in 0..n {
            let (x, z) = (lo.x + (hi.x - lo.x) * ix as f32 / (n - 1) as f32, lo.z + (hi.z - lo.z) * iz as f32 / (n - 1) as f32);
            heights[(iz, ix)] = (t::surface_height(x as i32, z as i32) - origin.y) * 0.01;
        }
    }
    let middle = ((lo + hi) * 0.5 - origin) * 0.01;
    world.colliders.insert(ColliderBuilder::heightfield(heights, Vector::new((hi.x - lo.x) * 0.01, 1.0, (hi.z - lo.z) * 0.01)).translation(Vector::new(middle.x, 0.0, middle.z)).friction(0.9));
    // What stands on it, as cells of 16 cm have it: trunks and boughs, what is left of
    // this tree, boulders, walls. Nothing that stands breaks, yet: so that a tree of
    // eleven tons is not left hanging in a neighbour's crown by boughs as thick as a
    // wrist (it was, the first time one was cut in a wood), only wood thick enough for
    // the weight coming down stops it. A stick's strength goes as the cube of its
    // radius: the least radius that holds goes as the cube root of the weight, 8 cm
    // for 150 kg and 36 cm for 11 tons.
    let heaviest = pieces.iter().map(|&k| rec.pieces[k].mass).fold(0.0, f32::max);
    let holds = (1.6 * heaviest.cbrt()).clamp(6.0, 40.0);
    for p in t::placed(16, (lo.x as i32, lo.z as i32), (hi.x as i32, hi.z as i32)) {
        let c = (p.c - origin) * 0.01;
        let h = p.h * 0.01;
        let solid = if t::is_stick(p.shape) && p.r >= holds {
            let Some(p) = undug(&p, ops) else { continue };
            let (a, b, r) = capsule(&p, origin);
            ColliderBuilder::capsule_from_endpoints(a, b, r)
        } else if p.shape == t::BOX && p.mat != t::AIR {
            ColliderBuilder::cuboid(h.x, h.y, h.z).translation(v(c))
        } else if p.shape == t::PRISM {
            ColliderBuilder::cuboid(h.x, h.y * 0.5, h.z).translation(v(c + Vec3::Y * h.y * 0.5))
        } else if p.shape == t::SPHERE && p.mat == t::STONE {
            ColliderBuilder::ball(h.min_element()).translation(v(c))
        } else {
            continue;
        };
        world.colliders.insert(solid.friction(0.8));
    }
    // The pieces: every stick of some thickness a capsule (the thickest 500, in a big
    // tree), and the foliage weight that touches nothing.
    let mut bodies = Vec::new();
    for &k in pieces {
        let mut lean = None;
        let shapes = rec.piece_fine(k);
        let mut radii: Vec<f32> = shapes.iter().filter(|p| t::is_stick(p.shape)).map(|p| p.r).collect();
        radii.sort_by(|a, b| b.total_cmp(a));
        let least = radii.get(500).copied().unwrap_or(0.0).max(if radii.first().is_some_and(|&r| r >= 3.0) { 3.0 } else { 0.0 });
        let handle = world.bodies.insert(RigidBodyBuilder::dynamic().linear_damping(0.05).angular_damping(0.35));
        for p in &shapes {
            let collider = if t::is_stick(p.shape) {
                if p.r < least {
                    continue;
                }
                let (a, z, r) = capsule(p, origin);
                ColliderBuilder::capsule_from_endpoints(a, z, r).density(felled::WOOD * 1e6).friction(0.8).restitution(0.0)
            } else {
                let c = if p.shape == t::CONE { p.c + Vec3::Y * p.h.y * 0.3 } else { p.c };
                let r = (p.h.x * p.h.y * p.h.z).cbrt() * 0.01;
                ColliderBuilder::ball(r).translation(v((c - origin) * 0.01)).density(felled::FOLIAGE * 1e6).collision_groups(InteractionGroups::none())
            };
            world.colliders.insert_with_parent(collider, handle, &mut world.bodies);
        }
        // Does it stand on a cut end? Its thickest sawn stick is under its centre of
        // mass, and that is more above the cut than beside it.
        let mut com = Vec3::ZERO;
        let mut mass = 0.0;
        for p in &shapes {
            let (at, m) = if t::is_stick(p.shape) { (p.c + p.h * 0.5, p.r * p.r * p.h.length() * 3.14 * felled::WOOD) } else { (p.c, 4.19 * p.h.x * p.h.y * p.h.z * felled::FOLIAGE) };
            com += at * m;
            mass += m;
        }
        let com = com / mass.max(1e-6);
        let sawn = shapes.iter().filter(|p| p.shape != t::CAPSULE && t::is_stick(p.shape)).max_by(|a, b| a.r.total_cmp(&b.r));
        if let Some(p) = sawn {
            let end = if p.shape == t::STICK_TO { p.c + p.h } else { p.c };
            let off = com - end;
            let level = Vec3::new(off.x, 0.0, off.z);
            if off.y > 0.0 && level.length() < off.y * 0.5 {
                // (Weight right over the cut: any way will do, the tree's own.)
                let any = Vec3::new((tree.seed as f32).cos(), 0.0, (tree.seed as f32).sin());
                lean = Some(if level.length() > 2.0 { level.normalize() } else { any });
            }
        }
        bodies.push((handle, lean));
    }
    (world, bodies)
}
