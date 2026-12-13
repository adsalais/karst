//! Trees that have been cut: what of each still stands, and what has come away.
//!
//! A tree is a list of shapes grown from a seed (trees.rs), and most of them are sticks.
//! When the digging cuts a stick right through, the tree is in two or more *pieces*: sets
//! of sticks (or stretches of a stick, where it was cut) that hold together, with the
//! foliage they carry. The pieces that hold to nothing in the ground come away. Each is
//! kept here as the shapes it is made of and where it now is: lying where it came to
//! rest (the generator then makes it there, as voxels like everything else), on its way
//! down (fall.rs moves and draws it; the generator leaves it out), or gone.
//!
//! The generator asks here for every tree it grows (`apply`, `lying`), on every thread,
//! at every level of detail: a record is found by the tree's number, and is never changed
//! once made (a change makes a new one), so that asking takes no lock for long.
//!
//! Pieces are told apart on the tree at its finest (cells of 4 cm). A coarser level grows
//! the same tree with fewer shapes: a stick that is also one of the fine ones is divided
//! as that one is, and any other shape goes with the fine stick nearest to it.

use crate::chunk::Op;
use crate::terrain::{self as t, Prim};
use crate::trees::Tree;
use glam::{Mat3, Quat, Vec3};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

/// The cell size at which pieces are told apart (cm).
const FINE: i32 = 4;
/// Wood and foliage, kg per cubic cm (700 and 4 kg a cubic metre: a mass of foliage is
/// mostly air).
pub const WOOD: f32 = 700e-6;
pub const FOLIAGE: f32 = 4e-6;
/// What comes away weighing less than this (kg) is not followed down: twigs and leaves.
const LEAST: f32 = 3.0;
/// "Still standing", where a piece's number is expected.
const NONE: u32 = u32::MAX;

/// A stretch of one of the tree's fine shapes: all of it (0 to 1), or of a stick the
/// part between two cuts, as shares of its length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seg {
    pub prim: u32,
    pub t0: f32,
    pub t1: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    /// At rest: the generator makes it where `pose` puts it.
    Lying,
    /// On its way down: fall.rs has it, and the generator leaves it out.
    Moving,
    /// No longer anywhere.
    Gone,
}

/// Where a piece is, against where it grew: turned by `rot` about `pivot`, then moved by `shift` (cm).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub pivot: Vec3,
    pub rot: Quat,
    pub shift: Vec3,
}

impl Pose {
    pub const GROWN: Pose = Pose { pivot: Vec3::ZERO, rot: Quat::IDENTITY, shift: Vec3::ZERO };

    pub fn at(&self, p: Vec3) -> Vec3 {
        self.pivot + self.rot * (p - self.pivot) + self.shift
    }

    /// Where a point that is now at `p` was where the piece grew.
    pub fn back(&self, p: Vec3) -> Vec3 {
        self.pivot + self.rot.inverse() * (p - self.shift - self.pivot)
    }

    fn grown(&self) -> bool {
        self.rot == Quat::IDENTITY && self.shift == Vec3::ZERO
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub segs: Vec<Seg>,
    pub state: State,
    pub pose: Pose,
    /// kg.
    pub mass: f32,
}

/// What is known of one tree that has been cut.
pub struct Record {
    pub tree: Tree,
    pub pieces: Vec<Piece>,
    /// The tree's shapes at its finest, as it grew.
    fine: Arc<Vec<Prim>>,
    /// Which fine shape a shape is, by its numbers.
    exact: Arc<HashMap<[u32; 8], u32>>,
    /// The joints the tree has by its growing (`grown_joints`), found when first wanted.
    joints: Arc<std::sync::OnceLock<Vec<Joint>>>,
    /// For each fine shape, the stretches that have come away and with which piece, in order.
    owner: Vec<Vec<(f32, f32, u32)>>,
    /// The shapes of what lies, for each cell size asked for so far, each with its piece
    /// and the shape as it grew.
    lain: Mutex<HashMap<i32, Arc<Vec<(Prim, u32, Prim)>>>>,
    /// A box round all that lies (cm), if anything does.
    bounds: Option<(Vec3, Vec3)>,
}

static ALL: LazyLock<RwLock<HashMap<u64, Arc<Record>>>> = LazyLock::new(Default::default);
static ANY: AtomicBool = AtomicBool::new(false);

/// Has any tree been cut? (Asked for every tree grown: most worlds have none.)
pub fn any() -> bool {
    ANY.load(Ordering::Relaxed)
}

pub fn get(id: u64) -> Option<Arc<Record>> {
    ALL.read().unwrap().get(&id).cloned()
}

fn key(p: &Prim) -> [u32; 8] {
    [p.c.x.to_bits(), p.c.y.to_bits(), p.c.z.to_bits(), p.h.x.to_bits(), p.h.y.to_bits(), p.h.z.to_bits(), p.r.to_bits(), p.shape as u32 | (p.mat as u32) << 8]
}

/// The stretch `a` to `b` of a stick, sawn off flat where it does not end with the stick.
pub fn stretch(p: &Prim, a: f32, b: f32) -> Prim {
    let shape = match (a > 0.0, b < 1.0) {
        (false, false) => p.shape,
        (true, false) => t::STICK_FROM,
        (false, true) => t::STICK_TO,
        (true, true) => t::STICK_BOTH,
    };
    Prim { c: p.c + p.h * a, h: p.h * (b - a), shape, ..*p }
}

/// A shape where a piece's pose puts it. A stick is a stick wherever it lies. The other
/// shapes stand upright by their making (a ball flattened from above, a cone), and what
/// stands for one that has been turned is a ball as wide, deep and high as it then is.
pub fn moved(p: &Prim, pose: &Pose) -> Prim {
    if pose.grown() {
        return *p;
    }
    if t::is_stick(p.shape) {
        return Prim { c: pose.at(p.c), h: pose.rot * p.h, ..*p };
    }
    let (c, radii) = if p.shape == t::CONE { (p.c + Vec3::Y * p.h.y * 0.4, Vec3::new(p.h.x * 0.6, p.h.y * 0.5, p.h.x * 0.6)) } else { (p.c, p.h) };
    let m = Mat3::from_quat(pose.rot);
    let axis = |i: usize| ((m.x_axis[i] * radii.x).powi(2) + (m.y_axis[i] * radii.y).powi(2) + (m.z_axis[i] * radii.z).powi(2)).sqrt();
    Prim { c: pose.at(c), h: Vec3::new(axis(0), axis(1), axis(2)), mat: p.mat, shape: t::SPHERE, r: if p.shape == t::SPHERE { p.r } else { 0.0 } }
}

/// How far `p` is from the axis of the stretch `a` to `b` of a stick, and where along the stick that is.
fn to_axis(stick: &Prim, a: f32, b: f32, p: Vec3) -> (f32, f32) {
    let at = ((p - stick.c).dot(stick.h) / stick.h.length_squared().max(1e-9)).clamp(a, b);
    ((p - stick.c - stick.h * at).length(), at)
}

fn weight(p: &Prim, share: f32) -> f32 {
    if t::is_stick(p.shape) {
        std::f32::consts::PI * p.r * p.r * p.h.length() * share * WOOD
    } else if p.shape == t::CONE {
        std::f32::consts::PI / 3.0 * p.h.x * p.h.x * p.h.y * FOLIAGE
    } else {
        4.19 * p.h.x * p.h.y * p.h.z * FOLIAGE
    }
}

impl Record {
    fn new(tree: Tree, pieces: Vec<Piece>) -> Record {
        let mut fine = Vec::new();
        tree.grow(FINE, &mut fine);
        let exact = fine.iter().enumerate().map(|(i, p)| (key(p), i as u32)).collect();
        Record::with(tree, pieces, Arc::new(fine), Arc::new(exact), Default::default())
    }

    /// The same tree with other pieces.
    fn but(&self, pieces: Vec<Piece>) -> Record {
        Record::with(self.tree, pieces, self.fine.clone(), self.exact.clone(), self.joints.clone())
    }

    fn with(tree: Tree, pieces: Vec<Piece>, fine: Arc<Vec<Prim>>, exact: Arc<HashMap<[u32; 8], u32>>, joints: Arc<std::sync::OnceLock<Vec<Joint>>>) -> Record {
        let mut owner = vec![Vec::new(); fine.len()];
        for (k, piece) in pieces.iter().enumerate() {
            for s in &piece.segs {
                owner[s.prim as usize].push((s.t0, s.t1, k as u32));
            }
        }
        for o in &mut owner {
            o.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        let mut rec = Record { tree, pieces, fine, exact, joints, owner, lain: Default::default(), bounds: None };
        let mut bounds: Option<(Vec3, Vec3)> = None;
        for k in 0..rec.pieces.len() {
            if rec.pieces[k].state == State::Lying {
                let (lo, hi) = rec.piece_box(k, &rec.pieces[k].pose);
                bounds = Some(bounds.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
            }
        }
        rec.bounds = bounds;
        rec
    }

    /// The shapes of piece `k` where it grew, at the tree's finest.
    pub fn piece_fine(&self, k: usize) -> Vec<Prim> {
        self.pieces[k]
            .segs
            .iter()
            .map(|s| {
                let p = &self.fine[s.prim as usize];
                if t::is_stick(p.shape) { stretch(p, s.t0, s.t1) } else { *p }
            })
            .collect()
    }

    /// A box that holds piece `k` when it is where `pose` puts it (cm). With room to
    /// spare: the coarser levels have fewer and larger shapes than the fine ones it is
    /// worked out from.
    pub fn piece_box(&self, k: usize, pose: &Pose) -> (Vec3, Vec3) {
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for s in &self.pieces[k].segs {
            let p = &self.fine[s.prim as usize];
            let p = moved(&if t::is_stick(p.shape) { stretch(p, s.t0, s.t1) } else { *p }, pose);
            let (c, h) = p.bounds();
            (lo, hi) = (lo.min(c - h), hi.max(c + h));
        }
        let spare = Vec3::splat(40.0 + self.tree.reach() * 0.12);
        (lo - spare, hi + spare)
    }

    /// Whose a shape of this tree is, at any level of detail: `f` is given each part of
    /// it with the number of the piece it belongs to (`NONE`: it still stands).
    fn parts(&self, p: &Prim, mut f: impl FnMut(u32, Prim)) {
        if let Some(&i) = self.exact.get(&key(p)) {
            let owner = &self.owner[i as usize];
            if !t::is_stick(p.shape) {
                f(owner.first().map_or(NONE, |o| o.2), *p);
                return;
            }
            let mut from = 0.0;
            for &(a, b, k) in owner {
                if a > from {
                    f(NONE, stretch(p, from, a));
                }
                f(k, stretch(p, a, b));
                from = b;
            }
            if from < 1.0 {
                f(NONE, if from == 0.0 { *p } else { stretch(p, from, 1.0) });
            }
            return;
        }
        // Not one of the fine shapes: it goes with the fine stick nearest to its middle.
        let q = if t::is_stick(p.shape) { p.c + p.h * 0.5 } else if p.shape == t::CONE { p.c + Vec3::Y * p.h.y * 0.3 } else { p.c };
        let mut best = (f32::MAX, NONE);
        for (i, s) in self.fine.iter().enumerate() {
            if !t::is_stick(s.shape) {
                continue;
            }
            let (d, at) = to_axis(s, 0.0, 1.0, q);
            if d - s.r < best.0 {
                best = (d - s.r, self.owner[i].iter().find(|o| o.0 <= at && at <= o.1).map_or(NONE, |o| o.2));
            }
        }
        f(best.1, *p);
    }

    /// The shapes of piece `k` where it grew, for cells `s` cm wide.
    pub fn piece_shapes(&self, k: usize, s: i32) -> Vec<Prim> {
        let mut grown = Vec::new();
        self.tree.grow(s, &mut grown);
        let mut out = Vec::new();
        for p in &grown {
            self.parts(p, |owner, part| {
                if owner == k as u32 {
                    out.push(part);
                }
            });
        }
        out
    }

    /// The shapes of all that lies, where it lies, for cells `s` cm wide.
    fn lain(&self, s: i32) -> Arc<Vec<(Prim, u32, Prim)>> {
        if let Some(l) = self.lain.lock().unwrap().get(&s) {
            return l.clone();
        }
        let mut grown = Vec::new();
        self.tree.grow(s, &mut grown);
        let mut out = Vec::new();
        for p in &grown {
            self.parts(p, |owner, part| {
                if let Some(piece) = self.pieces.get(owner as usize)
                    && piece.state == State::Lying
                {
                    out.push((moved(&part, &piece.pose), owner, part));
                }
            });
        }
        let out = Arc::new(out);
        self.lain.lock().unwrap().insert(s, out.clone());
        out
    }
}

/// Of the shapes of `tree` just grown into `out` (from `first` on), keep what still stands.
pub fn apply(tree: &Tree, out: &mut Vec<Prim>, first: usize) {
    let Some(rec) = get(tree.id) else { return };
    let grown: Vec<Prim> = out.drain(first..).collect();
    for p in &grown {
        rec.parts(p, |owner, part| {
            if owner == NONE {
                out.push(part);
            }
        });
    }
}

/// Add to `out` the shapes of what lies on the ground in the box `lo` to `hi` (cm), for
/// cells `s` cm wide.
pub fn lying(s: i32, lo: Vec3, hi: Vec3, out: &mut Vec<Prim>) {
    let near: Vec<Arc<Record>> = ALL.read().unwrap().values().filter(|r| r.bounds.is_some_and(|(a, b)| b.cmpge(lo).all() && a.cmplt(hi).all())).cloned().collect();
    for rec in near {
        out.extend(rec.lain(s).iter().map(|l| l.0).filter(|p| p.overlaps(lo, hi)));
    }
}

/// A shape `lying` gives, with what the mesher needs to draw it as it was while it fell.
#[derive(Clone, Copy)]
pub struct Rested {
    /// The shape as it lies.
    pub lies: Prim,
    /// The shape as it grew, and the pose that brings it to where it lies (but for
    /// foliage, see `moved`).
    pub grew: Prim,
    pub pose: Pose,
    /// Its piece's number (`rest_number`).
    pub number: u16,
}

/// The shapes `lying` gives, as `Rested`.
pub fn lying_rests(s: i32, lo: Vec3, hi: Vec3, out: &mut Vec<Rested>) {
    if !any() {
        return;
    }
    let near: Vec<Arc<Record>> = ALL.read().unwrap().values().filter(|r| r.bounds.is_some_and(|(a, b)| b.cmpge(lo).all() && a.cmplt(hi).all())).cloned().collect();
    for rec in near {
        for (p, k, grew) in rec.lain(s).iter().filter(|l| l.0.overlaps(lo, hi)) {
            out.push(Rested { lies: *p, grew: *grew, pose: rec.pieces[*k as usize].pose, number: rest_number(rec.tree.id, *k as usize) });
        }
    }
}

/// How many pieces at rest can be told apart in the picture, the first number
/// (0) being none. A piece at rest is voxels like the rest of the world, but its
/// textures are drawn where it grew, like those of a piece on its way down: its
/// vertices carry its number (see `tag_rests` in chunk.rs), and the shading pass
/// finds its pose by it (`rest_poses`). Through the mesh pass it shares 13 bits with
/// the number of a piece on its way down (1 to 15), hence 8191 - 15 numbers; through
/// the G-buffer it goes as the bits of a negative half float (see `rest_to_grass` in
/// common.wgsl). The table of poses is 48 bytes a number.
pub const RESTS: usize = 8192 - 15;

/// The pieces that have been given a number, in order (the first is none).
static RESTED: LazyLock<Mutex<(Vec<(u64, usize)>, HashMap<(u64, usize), u16>)>> = LazyLock::new(|| Mutex::new((vec![(0, usize::MAX)], HashMap::new())));

/// The number of piece `k` of tree `id` among the pieces at rest, given the first time it
/// is asked for and kept: 0 once all are taken (its textures are then the world's).
pub fn rest_number(id: u64, k: usize) -> u16 {
    let mut r = RESTED.lock().unwrap();
    if let Some(&n) = r.1.get(&(id, k)) {
        return n;
    }
    if r.0.len() >= RESTS {
        return 0;
    }
    let n = r.0.len() as u16;
    r.0.push((id, k));
    r.1.insert((id, k), n);
    n
}

/// Where each numbered piece lies, from the camera, as `fall::Falls::poses` gives the
/// pieces on their way down: a point of it that was at `p` from the camera where it
/// grew is at `m * p + d` (the rows of `m`, each followed by its part of `d`, cm).
/// As many as have been numbered; the first is none.
pub fn rest_poses(cam: glam::DVec3) -> Vec<[f32; 12]> {
    let keys = RESTED.lock().unwrap().0.clone();
    let all = ALL.read().unwrap();
    keys.iter()
        .map(|&(id, k)| {
            let Some(piece) = all.get(&id).and_then(|r| r.pieces.get(k)).filter(|p| p.state == State::Lying) else {
                return crate::gpu::STILL_BODY;
            };
            let pose = &piece.pose;
            let o = (pose.pivot.as_dvec3() - cam).as_vec3();
            let m = glam::Mat3::from_quat(pose.rot);
            let d = o + pose.shift - m * o;
            let (r0, r1, r2) = (m.row(0), m.row(1), m.row(2));
            [r0.x, r0.y, r0.z, d.x, r1.x, r1.y, r1.z, d.y, r2.x, r2.y, r2.z, d.z]
        })
        .collect()
}

fn store(rec: Record) {
    ALL.write().unwrap().insert(rec.tree.id, Arc::new(rec));
    ANY.store(true, Ordering::Relaxed);
}

/// Piece `k` of a tree is now in this state, at this pose.
pub fn set(id: u64, k: usize, state: State, pose: Pose) {
    let Some(rec) = get(id) else { return };
    let mut pieces = rec.pieces.clone();
    pieces[k].state = state;
    pieces[k].pose = pose;
    store(rec.but(pieces));
}

/// Every tree that has been cut, as it is now (to save).
pub fn all() -> Vec<(u64, Vec<Piece>)> {
    let mut v: Vec<(u64, Vec<Piece>)> = ALL.read().unwrap().values().map(|r| (r.tree.id, r.pieces.clone())).collect();
    v.sort_by_key(|r| r.0);
    v
}

/// Forget every cut tree and take these instead (from a save). Returns boxes (cm) round
/// all that changes by it: what lay or was missing before, and what lies or is missing now.
pub fn replace(saved: Vec<(u64, Vec<Piece>)>) -> Vec<(Vec3, Vec3)> {
    let whole = |r: &Record| {
        let reach = Vec3::new(r.tree.reach(), 0.0, r.tree.reach());
        let stood = (r.tree.foot - reach - Vec3::Y * 200.0, r.tree.foot + reach + Vec3::Y * 4500.0);
        std::iter::once(stood).chain(r.bounds)
    };
    let mut boxes: Vec<(Vec3, Vec3)> = ALL.read().unwrap().values().flat_map(|r| whole(r)).collect();
    let mut new = HashMap::new();
    for (id, pieces) in saved {
        let Some(tree) = Tree::by_id(id) else { continue };
        let rec = Record::new(tree, Vec::new());
        // (A save from another version of the trees may speak of shapes this one has not.)
        let n = rec.fine.len() as u32;
        if pieces.iter().any(|p| p.segs.iter().any(|s| s.prim >= n)) {
            eprintln!("a cut tree of the save is not the tree that grows there now: left standing");
            continue;
        }
        let rec = rec.but(pieces);
        boxes.extend(whole(&rec));
        new.insert(id, Arc::new(rec));
    }
    ANY.store(!new.is_empty(), Ordering::Relaxed);
    *ALL.write().unwrap() = new;
    boxes
}

// ------------------------------------------------------------- cutting ---

fn inside(op: &Op, p: Vec3) -> bool {
    let d = p - op.c.as_vec3();
    if op.shape == t::SPHERE { d.length_squared() <= op.r * op.r } else { d.abs().max_element() <= op.r }
}

/// Is this point dug away? (The last edit that covers it says.)
pub fn dug(ops: &[Op], p: Vec3) -> bool {
    ops.iter().rev().find(|op| inside(op, p)).is_some_and(|op| op.mat == t::AIR)
}

/// The stretches of a stick that the digging has cut right through, as shares of its
/// length, in order. A stretch is cut through where nothing is left of the stick's
/// section: its middle and two rings of points round it are all dug away.
fn cuts(stick: &Prim, ops: &[Op]) -> Vec<(f32, f32)> {
    let len = stick.h.length();
    let u = stick.h / len.max(1e-6);
    let side = u.cross(if u.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).normalize();
    let other = u.cross(side);
    let n = ((len / 2.0).ceil() as usize).clamp(1, 400);
    let through = |at: f32| {
        let c = stick.c + stick.h * at;
        if !dug(ops, c) {
            return false;
        }
        let rings: &[(f32, usize)] = if stick.r > 10.0 { &[(0.9, 12), (0.5, 6)] } else if stick.r > 3.0 { &[(0.85, 8)] } else { &[] };
        rings.iter().all(|&(share, points)| {
            (0..points).all(|k| {
                let a = k as f32 / points as f32 * std::f32::consts::TAU;
                dug(ops, c + (side * a.cos() + other * a.sin()) * stick.r * share)
            })
        })
    };
    let mut out: Vec<(f32, f32)> = Vec::new();
    for k in 0..n {
        if through((k as f32 + 0.5) / n as f32) {
            let (a, b) = (k as f32 / n as f32, (k + 1) as f32 / n as f32);
            match out.last_mut() {
                Some(last) if last.1 >= a - 1e-6 => last.1 = b,
                _ => out.push((a, b)),
            }
        }
    }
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
    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((b - c) / a).clamp(0.0, 1.0);
    }
    (s, t)
}

/// A stretch of a stick that is still wood, between cuts or ends.
struct Part {
    stick: u32,
    a: f32,
    b: f32,
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

/// Look at a tree after digging near it (`ops`: the edits that can touch it, in order).
/// What no longer holds to anything in the ground becomes new pieces, lying for now
/// where they grew, or gone if they are too slight to follow. Returns the tree's record
/// and the numbers of the new pieces that lie, if there are any.
pub fn cut(tree: &Tree, ops: &[Op]) -> Option<(Arc<Record>, Vec<usize>)> {
    if !ops.iter().any(|op| op.mat == t::AIR) {
        return None;
    }
    let old = get(tree.id);
    let fresh;
    let rec: &Record = match &old {
        Some(r) => r,
        None => {
            fresh = Record::new(*tree, Vec::new());
            &fresh
        }
    };
    let fine = rec.fine.clone();
    let found = come_away(rec, ops, false);
    if found.is_empty() {
        return None;
    }
    let mut all = rec.pieces.clone();
    let mut new = Vec::new();
    let mut slight: Vec<Seg> = Vec::new();
    for segs in found {
        let mass: f32 = segs.iter().map(|s| weight(&fine[s.prim as usize], s.t1 - s.t0)).sum();
        if mass < LEAST {
            slight.extend(segs);
        } else {
            new.push(all.len());
            all.push(Piece { segs, state: State::Lying, pose: Pose::GROWN, mass });
        }
    }
    if !slight.is_empty() {
        all.push(Piece { segs: slight, state: State::Gone, pose: Pose::GROWN, mass: 0.0 });
    }
    store(rec.but(all));
    Some((get(tree.id)?, new))
}

/// The sticks of a tree as what is left of them, and what holds to what.
struct Net<'a> {
    tree: &'a Tree,
    fine: &'a [Prim],
    parts: Vec<Part>,
    /// For each fine shape: its first part and how many it has.
    of_stick: Vec<(u32, u32)>,
    /// The edits near the sticks that have any.
    near: HashMap<u32, Vec<Op>>,
}

impl Net<'_> {
    fn at(&self, part: &Part, share: f32) -> Vec3 {
        let s = &self.fine[part.stick as usize];
        s.c + s.h * share
    }

    fn dug(&self, sticks: [u32; 2], p: Vec3) -> bool {
        sticks.iter().any(|s| self.near.get(s).is_some_and(|ops| dug(ops, p)))
    }

    /// Do two parts touch? Their axes come within their two radii of each other, at a
    /// place that has not been dug away.
    fn touching(&self, p: &Part, q: &Part) -> bool {
        let (sp, sq) = (&self.fine[p.stick as usize], &self.fine[q.stick as usize]);
        let reach = (sp.r + sq.r) * 0.95 + 0.5;
        let (p0, pd) = (self.at(p, p.a), sp.h * (p.b - p.a));
        let (q0, qd) = (self.at(q, q.a), sq.h * (q.b - q.a));
        let (s, u) = nearest(p0, pd, q0, qd);
        let mut pairs = vec![(p0 + pd * s, q0 + qd * u)];
        // (Two sticks that run together touch along a length, and the one nearest pair
        // may be the one place that was dug: try their ends and middles too.)
        for share in [0.0, 0.5, 1.0] {
            let x = p0 + pd * share;
            pairs.push((x, q0 + qd * ((x - q0).dot(qd) / qd.length_squared().max(1e-9)).clamp(0.0, 1.0)));
            let y = q0 + qd * share;
            pairs.push((p0 + pd * ((y - p0).dot(pd) / pd.length_squared().max(1e-9)).clamp(0.0, 1.0), y));
        }
        pairs.into_iter().any(|(x, y)| (x - y).length() <= reach && !self.dug([p.stick, q.stick], (x + y) * 0.5))
    }

    /// The part of a stick that has this place along it, if it is still wood.
    fn part_at(&self, stick: u32, share: f32) -> Option<u32> {
        let (first, n) = self.of_stick[stick as usize];
        (first..first + n).find(|&k| self.parts[k as usize].a <= share && share <= self.parts[k as usize].b)
    }

    /// Which parts hold together: for each the one that stands for its set (see `find`).
    /// `joints`: places where two sticks hold to each other though they do not touch.
    fn sets(&self, joints: &[Joint]) -> Vec<u32> {
        let mut parent: Vec<u32> = (0..self.parts.len() as u32).collect();
        // (Sticks in order of where their boxes begin along x: only those whose boxes overlap are compared.)
        let mut order: Vec<(f32, f32, u32)> = (0..self.fine.len() as u32)
            .filter(|&i| self.of_stick[i as usize].1 > 0)
            .map(|i| {
                let (c, h) = self.fine[i as usize].bounds();
                (c.x - h.x, c.x + h.x, i)
            })
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (n, &(_, x1, i)) in order.iter().enumerate() {
            let (ci, hi) = self.fine[i as usize].bounds();
            for &(x0, _, j) in &order[n + 1..] {
                if x0 > x1 {
                    break;
                }
                let (cj, hj) = self.fine[j as usize].bounds();
                if ((ci - cj).abs() - hi - hj).max_element() > 0.0 {
                    continue;
                }
                let ((fi, ni), (fj, nj)) = (self.of_stick[i as usize], self.of_stick[j as usize]);
                for a in fi..fi + ni {
                    for b in fj..fj + nj {
                        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                        if ra != rb && self.touching(&self.parts[a as usize], &self.parts[b as usize]) {
                            parent[ra as usize] = rb;
                        }
                    }
                }
            }
        }
        for j in joints {
            if let (Some(a), Some(b)) = (self.part_at(j.a, j.at_a), self.part_at(j.b, j.at_b)) {
                let (pa, pb) = (&self.parts[a as usize], &self.parts[b as usize]);
                if !self.dug([j.a, j.b], (self.at(pa, j.at_a) + self.at(pb, j.at_b)) * 0.5) {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    parent[ra as usize] = rb;
                }
            }
        }
        parent
    }

    /// Which sets hold to the ground: those with a part that has a point of its axis under it.
    fn held(&self, parent: &mut [u32]) -> Vec<bool> {
        let low = self.tree.foot.y + 300.0 + self.tree.reach() * 0.6;
        let mut held = vec![false; self.parts.len()];
        for k in 0..self.parts.len() {
            let part = &self.parts[k];
            let grounded = [part.a, (part.a + part.b) * 0.5, part.b].iter().any(|&share| {
                let p = self.at(part, share);
                p.y < low && p.y < t::surface_height(p.x as i32, p.z as i32) + 1.0
            });
            if grounded {
                held[find(parent, k as u32) as usize] = true;
            }
        }
        held
    }
}

/// Two sticks that hold to each other at these places along them (shares of their
/// lengths), whether or not they touch there.
#[derive(Clone, Copy)]
struct Joint {
    a: u32,
    at_a: f32,
    b: u32,
    at_b: f32,
}

/// The joints a tree has by its growing that `Net::touching` does not see. There
/// should be none: every stick starts on the wood it grows from (the rule at the top
/// of trees.rs). This is the guard should a gap come back (a bough a little way off
/// the limb it grows from): each set of sticks that holds to nothing in the ground is
/// joined to the stick nearest to it, until the whole tree holds, so that only a cut
/// parts it.
fn grown_joints(tree: &Tree, fine: &[Prim]) -> Vec<Joint> {
    let mut net = Net { tree, fine, parts: Vec::new(), of_stick: vec![(0, 0); fine.len()], near: HashMap::new() };
    for (i, p) in fine.iter().enumerate() {
        if t::is_stick(p.shape) {
            net.of_stick[i] = (net.parts.len() as u32, 1);
            net.parts.push(Part { stick: i as u32, a: 0.0, b: 1.0 });
        }
    }
    let mut joints: Vec<Joint> = Vec::new();
    let mut parent = net.sets(&[]);
    let mut held = net.held(&mut parent);
    // (A join may leave the larger set still off the ground: as many rounds as it takes.)
    for _ in 0..net.parts.len() {
        let roots: Vec<u32> = (0..net.parts.len() as u32).map(|k| find(&mut parent, k)).collect();
        let Some(&loose) = roots.iter().find(|&&r| !held[r as usize]) else { break };
        let mut best: Option<(f32, Joint, u32)> = None;
        for (_, p) in net.parts.iter().enumerate().filter(|(k, _)| roots[*k] == loose) {
            let sp = &fine[p.stick as usize];
            for (m, q) in net.parts.iter().enumerate().filter(|(m, _)| roots[*m] != loose) {
                let sq = &fine[q.stick as usize];
                let (s, u) = nearest(sp.c, sp.h, sq.c, sq.h);
                let d = (sp.c + sp.h * s - sq.c - sq.h * u).length() - sp.r - sq.r;
                if best.as_ref().is_none_or(|b| d < b.0) {
                    best = Some((d, Joint { a: p.stick, at_a: s, b: q.stick, at_b: u }, m as u32));
                }
            }
        }
        let Some((_, joint, m)) = best else { break };
        joints.push(joint);
        let (was_held, other) = (held[roots[m as usize] as usize], roots[m as usize]);
        parent[loose as usize] = other;
        held[other as usize] = was_held;
    }
    joints
}

/// What of a tree, as its record has it, no longer holds to the ground once `ops` have
/// been dug: the shapes of each set that holds together. `always`: look even if nothing
/// was dug at any stick (the tests do, to see that a whole tree holds).
fn come_away(rec: &Record, ops: &[Op], always: bool) -> Vec<Vec<Seg>> {
    let fine: &[Prim] = &rec.fine;
    // The wood that is left of each stick, and the edits near the sticks that have any.
    let mut net = Net { tree: &rec.tree, fine, parts: Vec::new(), of_stick: vec![(0, 0); fine.len()], near: HashMap::new() };
    for (i, p) in fine.iter().enumerate() {
        if !t::is_stick(p.shape) {
            continue;
        }
        let (c, h) = p.bounds();
        let (lo, hi) = ((c - h).floor().as_ivec3(), (c + h).ceil().as_ivec3());
        let mine: Vec<Op> = ops.iter().copied().filter(|op| op.overlaps(lo, hi)).collect();
        let gaps = if mine.iter().any(|op| op.mat == t::AIR) { cuts(p, &mine) } else { Vec::new() };
        if !mine.is_empty() {
            net.near.insert(i as u32, mine);
        }
        // What has not left with a piece already, stretch by stretch, less the cuts through it.
        let first = net.parts.len();
        let mut from = 0.0f32;
        let gone = rec.owner[i].iter().map(|o| (o.0, o.1)).chain(std::iter::once((1.0, 1.0)));
        for (g0, g1) in gone {
            if g0 > from {
                let mut wood = from;
                for &(c0, c1) in gaps.iter().filter(|c| c.1 > from && c.0 < g0) {
                    if c0 > wood {
                        net.parts.push(Part { stick: i as u32, a: wood, b: c0 });
                    }
                    wood = c1.min(g0);
                }
                if wood < g0 {
                    net.parts.push(Part { stick: i as u32, a: wood, b: g0 });
                }
            }
            from = from.max(g1);
        }
        net.of_stick[i] = (first as u32, (net.parts.len() - first) as u32);
    }
    // (No digging at any stick: nothing new can have come away.)
    if !always && !net.near.values().any(|ops| ops.iter().any(|op| op.mat == t::AIR)) {
        return Vec::new();
    }
    let mut parent = net.sets(rec.joints.get_or_init(|| grown_joints(&rec.tree, fine)));
    let held = net.held(&mut parent);
    // The rest comes away, each set of parts that hold together as a piece.
    let mut pieces: HashMap<u32, Vec<Seg>> = HashMap::new();
    for k in 0..net.parts.len() {
        let root = find(&mut parent, k as u32);
        if !held[root as usize] {
            let part = &net.parts[k];
            pieces.entry(root).or_default().push(Seg { prim: part.stick, t0: part.a, t1: part.b });
        }
    }
    if pieces.is_empty() {
        return Vec::new();
    }
    // Foliage goes with the wood nearest to it.
    for (i, p) in fine.iter().enumerate() {
        if t::is_stick(p.shape) || !rec.owner[i].is_empty() {
            continue;
        }
        let q = if p.shape == t::CONE { p.c + Vec3::Y * p.h.y * 0.3 } else { p.c };
        let mut best = (f32::MAX, 0u32);
        for (k, part) in net.parts.iter().enumerate() {
            let s = &fine[part.stick as usize];
            let d = to_axis(s, part.a, part.b, q).0 - s.r;
            if d < best.0 {
                best = (d, k as u32);
            }
        }
        if best.0 < f32::MAX {
            let root = find(&mut parent, best.1);
            if let Some(segs) = pieces.get_mut(&root) {
                segs.push(Seg { prim: i as u32, t0: 0.0, t1: 1.0 });
            }
        }
    }
    let mut found: Vec<Vec<Seg>> = pieces.into_values().collect();
    found.sort_by_key(|segs| segs.iter().map(|s| s.prim).min());
    for segs in &mut found {
        segs.sort_by(|a, b| (a.prim, a.t0).partial_cmp(&(b.prim, b.t0)).unwrap());
    }
    found
}

// -------------------------------------------------------------- saving ---

/// The cut trees as bytes: for each its number and its pieces; for a piece its state,
/// its pose and its shapes, the whole ones as runs of numbers and the stretches of
/// sticks one by one. (A piece on its way down is saved lying where it has got to.)
pub fn encode(trees: &[(u64, Vec<Piece>)], out: &mut Vec<u8>) {
    let u = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    let f = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&v.to_le_bytes());
    u(out, trees.len() as u32);
    for (id, pieces) in trees {
        out.extend_from_slice(&id.to_le_bytes());
        u(out, pieces.len() as u32);
        for p in pieces {
            out.push((p.state == State::Gone) as u8);
            for v in p.pose.pivot.to_array().into_iter().chain(p.pose.rot.to_array()).chain(p.pose.shift.to_array()) {
                f(out, v);
            }
            f(out, p.mass);
            let whole = |s: &Seg| s.t0 == 0.0 && s.t1 == 1.0;
            let mut runs: Vec<(u32, u32)> = Vec::new();
            for s in p.segs.iter().filter(|s| whole(s)) {
                match runs.last_mut() {
                    Some(r) if r.0 + r.1 == s.prim => r.1 += 1,
                    _ => runs.push((s.prim, 1)),
                }
            }
            u(out, runs.len() as u32);
            for (first, n) in runs {
                u(out, first);
                u(out, n);
            }
            u(out, p.segs.iter().filter(|s| !whole(s)).count() as u32);
            for s in p.segs.iter().filter(|s| !whole(s)) {
                u(out, s.prim);
                f(out, s.t0);
                f(out, s.t1);
            }
        }
    }
}

/// `encode` read back, from `*at` on. `None`: the bytes are not what `encode` writes.
pub fn decode(d: &[u8], at: &mut usize) -> Option<Vec<(u64, Vec<Piece>)>> {
    fn take<const N: usize>(d: &[u8], at: &mut usize) -> Option<[u8; N]> {
        let v = d.get(*at..*at + N)?.try_into().ok()?;
        *at += N;
        Some(v)
    }
    let u = |at: &mut usize| take::<4>(d, at).map(u32::from_le_bytes);
    let f = |at: &mut usize| take::<4>(d, at).map(f32::from_le_bytes).filter(|v| v.is_finite());
    // (No count may ask for more than the bytes that are left could hold.)
    let count = |at: &mut usize, each: usize| u(at).filter(|&n| n as usize * each <= d.len() - *at);
    let mut trees = Vec::new();
    for _ in 0..count(at, 12)? {
        let id = u64::from_le_bytes(take::<8>(d, at)?);
        let mut pieces = Vec::new();
        for _ in 0..count(at, 53)? {
            let gone = take::<1>(d, at)?[0];
            let mut v = [0.0f32; 11];
            for x in &mut v {
                *x = f(at)?;
            }
            let rot = Quat::from_xyzw(v[3], v[4], v[5], v[6]);
            if gone > 1 || (rot.length() - 1.0).abs() > 1e-2 || v.iter().any(|x| x.abs() > 1e7) {
                return None;
            }
            let mut segs = Vec::new();
            for _ in 0..count(at, 8)? {
                let (first, n) = (u(at)?, u(at)?);
                if n > 1 << 20 || first > 1 << 20 {
                    return None;
                }
                segs.extend((first..first + n).map(|prim| Seg { prim, t0: 0.0, t1: 1.0 }));
            }
            for _ in 0..count(at, 12)? {
                let s = Seg { prim: u(at)?, t0: f(at)?, t1: f(at)? };
                if !(0.0 <= s.t0 && s.t0 < s.t1 && s.t1 <= 1.0) {
                    return None;
                }
                segs.push(s);
            }
            segs.sort_by(|a, b| (a.prim, a.t0).partial_cmp(&(b.prim, b.t0)).unwrap());
            let pose = Pose { pivot: Vec3::new(v[0], v[1], v[2]), rot: rot.normalize(), shift: Vec3::new(v[7], v[8], v[9]) };
            pieces.push(Piece { segs, state: if gone == 1 { State::Gone } else { State::Lying }, pose, mass: v[10] });
        }
        trees.push((id, pieces));
    }
    Some(trees)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trees::Species;

    const ALL_SPECIES: [Species; 6] = [Species::Oak, Species::Camphor, Species::Birch, Species::Pine, Species::Fir, Species::Bush];

    fn tree(sp: Species, seed: u32, age: f32) -> Tree {
        let (x, z) = (t::HOUSE_X + 3000, t::HOUSE_Z + 3000);
        Tree { id: seed as u64, sp, foot: Vec3::new(x as f32, t::surface_height(x, z), z as f32), seed, age }
    }

    /// Nothing comes away from a tree that has not been cut: every stick of every
    /// species holds, through the others, to one that is in the ground.
    #[test]
    fn a_whole_tree_holds_together() {
        for sp in ALL_SPECIES {
            for seed in 0..6 {
                for age in [0.3, 1.0] {
                    let rec = Record::new(tree(sp, seed * 7919 + 1, age), Vec::new());
                    let loose = come_away(&rec, &[], true);
                    let sticks: Vec<String> = loose.iter().flatten().filter(|s| t::is_stick(rec.fine[s.prim as usize].shape)).take(4).map(|s| format!("{:?}", rec.fine[s.prim as usize])).collect();
                    assert!(loose.is_empty(), "{sp:?} seed {seed} age {age}: {} sets of shapes hold to nothing, such as {sticks:?}", loose.len());
                }
            }
        }
    }

    /// The thickest stick of a tree that passes `high` cm above its foot, and where its axis is there.
    fn trunk(rec: &Record, high: f32) -> (Prim, Vec3) {
        let y = rec.tree.foot.y + high;
        let p = *rec.fine.iter().filter(|p| t::is_stick(p.shape) && p.c.y.min(p.c.y + p.h.y) <= y && y <= p.c.y.max(p.c.y + p.h.y)).max_by(|a, b| a.r.total_cmp(&b.r)).unwrap();
        (p, p.c + p.h * ((y - p.c.y) / p.h.y))
    }

    /// A hole right through the trunk frees all that is above it, as one piece; a hole
    /// in its side, or one beside it, frees nothing.
    #[test]
    fn a_trunk_cut_through_comes_away_and_a_notch_does_not() {
        for sp in [Species::Oak, Species::Birch, Species::Pine, Species::Fir] {
            // (A young birch: an older one may have two or three stems, whose crowns
            // touch, and one of them cut through still hangs from the others.)
            let rec = Record::new(tree(sp, 4321, if sp == Species::Birch { 0.45 } else { 1.0 }), Vec::new());
            let (stick, c) = trunk(&rec, 150.0);
            let hole = |at: Vec3, r: f32| Op { c: at.as_ivec3(), r, mat: t::AIR, shape: t::SPHERE };
            let r = stick.r * 1.3 + 12.0;
            let through = come_away(&rec, &[hole(c, r)], false);
            let mass = |segs: &Vec<Seg>| segs.iter().map(|s| weight(&rec.fine[s.prim as usize], s.t1 - s.t0)).sum::<f32>();
            let mut through: Vec<Vec<Seg>> = through.into_iter().filter(|segs| mass(segs) >= LEAST).collect();
            through.sort_by(|a, b| mass(b).total_cmp(&mass(a)));
            assert!(!through.is_empty(), "{sp:?}: nothing of some weight came away");
            let heavy: Vec<f32> = through.iter().map(mass).collect();
            // The top comes away as one piece. Another can only be a bough that grows
            // from the trunk inside the hole, cut off at its base by the same hole.
            for (k, segs) in through.iter().enumerate().skip(1) {
                let cut_in_hole = segs.iter().any(|s| {
                    let p = &rec.fine[s.prim as usize];
                    s.t0 > 0.0 && (p.c + p.h * s.t0 - c).length() <= r + p.r + 2.0
                });
                assert!(cut_in_hole && heavy[k] < heavy[0] * 0.25, "{sp:?}: a second piece of {} kg came away (the top is {} kg), and not cut in the hole", heavy[k], heavy[0]);
            }
            // Most of the tree's wood and foliage is above a metre and a half.
            let all: f32 = rec.fine.iter().map(|p| weight(p, 1.0)).sum();
            assert!(heavy[0] > all * 0.35, "{sp:?}: only {} kg of {all} came away", heavy[0]);
            // What came away is above the cut, and what stands of the trunk is below it.
            let segs = &through[0];
            let cut_stick = segs.iter().filter(|s| s.t0 > 0.0 || s.t1 < 1.0).count();
            assert!(cut_stick >= 1, "{sp:?}: no stick was cut in two");
            for s in segs.iter().filter(|s| t::is_stick(rec.fine[s.prim as usize].shape)) {
                let p = &rec.fine[s.prim as usize];
                assert!((p.c + p.h * (s.t0 + s.t1) * 0.5).y > c.y - stick.r * 1.3 - 12.0, "{sp:?}: a stick under the cut came away");
            }
            let side = Vec3::new(stick.r * 1.2, 0.0, 0.0);
            assert!(come_away(&rec, &[hole(c + side, stick.r * 0.9)], false).iter().all(|segs| segs.iter().map(|s| weight(&rec.fine[s.prim as usize], s.t1 - s.t0)).sum::<f32>() < LEAST), "{sp:?}: a notch felled it");
            assert!(come_away(&rec, &[hole(c + side * 4.0, stick.r)], false).is_empty(), "{sp:?}: a hole beside it felled it");
            // A hole through it that was then built full again holds.
            let filled = Op { c: c.as_ivec3(), r: stick.r * 1.3 + 14.0, mat: t::BRICK, shape: t::BOX };
            assert!(come_away(&rec, &[hole(c, stick.r * 1.3 + 12.0), filled], false).is_empty(), "{sp:?}: a filled hole felled it");
        }
    }

    /// What stands and what has come away are, together, the tree: at every level of
    /// detail each shape is in one or the other, whole or in stretches that add up.
    #[test]
    fn standing_and_fallen_make_the_whole_tree() {
        let whole = Record::new(tree(Species::Oak, 4321, 1.0), Vec::new());
        let (stick, c) = trunk(&whole, 150.0);
        let op = Op { c: c.as_ivec3(), r: stick.r * 1.3 + 12.0, mat: t::AIR, shape: t::SPHERE };
        let pieces: Vec<Piece> = come_away(&whole, &[op], false).into_iter().map(|segs| Piece { segs, state: State::Lying, pose: Pose::GROWN, mass: 1.0 }).collect();
        let rec = whole.but(pieces);
        for s in [4, 16, 64, 256] {
            let mut grown = Vec::new();
            rec.tree.grow(s, &mut grown);
            let (mut stands, mut away, mut length) = (0, 0, 0.0f32);
            for p in &grown {
                let mut got = 0.0;
                rec.parts(p, |owner, part| {
                    if owner == NONE { stands += 1 } else { away += 1 }
                    got += if t::is_stick(p.shape) { part.h.length() } else { 1.0 };
                    assert_eq!(part.mat, p.mat);
                });
                length += got - if t::is_stick(p.shape) { p.h.length() } else { 1.0 };
            }
            // (From 2.5 m cells up a tree is one shape, and goes where most of it went.)
            assert!((stands >= 1 || s > 64) && away >= 1, "cells of {s} cm: {stands} shapes stand and {away} came away");
            // (A stick cut in two has lost the stretch that was dug away, and no more.)
            assert!((-2.0 * op.r * 8.0..=0.01).contains(&length), "cells of {s} cm: the parts are {length} cm longer than the shapes");
        }
    }

    #[test]
    fn a_piece_turned_keeps_its_place_and_size() {
        let pose = Pose { pivot: Vec3::new(10.0, 20.0, 30.0), rot: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2), shift: Vec3::new(0.0, -5.0, 0.0) };
        let stick = Prim::capsule(Vec3::new(10.0, 20.0, 30.0), Vec3::new(10.0, 120.0, 30.0), 6.0, t::BARK);
        let lying = moved(&stick, &pose);
        assert!((lying.c - Vec3::new(10.0, 15.0, 30.0)).length() < 1e-3 && (lying.h - Vec3::new(-100.0, 0.0, 0.0)).length() < 1e-3 && lying.r == 6.0);
        // A flattened ball on its side is as high as it was wide.
        let ball = Prim { c: Vec3::new(10.0, 70.0, 30.0), h: Vec3::new(40.0, 10.0, 25.0), mat: t::LEAVES, shape: t::SPHERE, r: 0.0 };
        let lying = moved(&ball, &pose);
        assert!((lying.h - Vec3::new(10.0, 40.0, 25.0)).length() < 1e-3, "{:?}", lying.h);
        assert_eq!(moved(&ball, &Pose::GROWN), ball);
    }

    #[test]
    fn cut_trees_survive_a_save_and_damaged_ones_are_refused() {
        let pose = Pose { pivot: Vec3::new(1.0, 2.0, 3.0), rot: Quat::from_rotation_x(1.0), shift: Vec3::new(-40.0, 5.0, 900.0) };
        let segs = vec![Seg { prim: 3, t0: 0.25, t1: 1.0 }, Seg { prim: 4, t0: 0.0, t1: 1.0 }, Seg { prim: 5, t0: 0.0, t1: 1.0 }, Seg { prim: 9, t0: 0.0, t1: 1.0 }];
        let trees = vec![(77u64, vec![Piece { segs: segs.clone(), state: State::Lying, pose, mass: 812.5 }, Piece { segs: segs[1..2].to_vec(), state: State::Gone, pose: Pose::GROWN, mass: 0.0 }]), (u64::MAX, Vec::new())];
        let mut bytes = Vec::new();
        encode(&trees, &mut bytes);
        let mut at = 0;
        assert_eq!(decode(&bytes, &mut at), Some(trees));
        assert_eq!(at, bytes.len());
        // Cut short anywhere, it is not read; nor with a count or a number that cannot be.
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n], &mut 0).is_none(), "read from its first {n} bytes");
        }
        for (i, v) in [(0usize, u32::MAX.to_le_bytes()), (12, u32::MAX.to_le_bytes()), (17, f32::NAN.to_le_bytes()), (29, 9.0f32.to_le_bytes())] {
            let mut b = bytes.clone();
            b[i..i + 4].copy_from_slice(&v);
            assert!(decode(&b, &mut 0).is_none(), "read with bytes {i}.. damaged");
        }
    }
}
