//! Running water as voxels.
//!
//! Water is an amount (0 to 1, a little more under pressure) in cells of
//! 16 cm, and every tick each cell that holds some passes it on by three
//! rules, in this order: down, as much as the cell below will take;
//! sideways, a fifth of the difference to each neighbour that holds less;
//! and up, what is over a full cell when it is squeezed from above. That is
//! all. A hollow fills and runs over, a block in a stream backs it up, and
//! a channel dug lower leads it away, because each cell only asks which of
//! its six neighbours are solid: the voxels of the world as it is, with
//! boulders, trunks, caves and every edit (`chunk_mask`).
//!
//! It is local. Only the chunk columns within `ACTIVE` chunks of the camera
//! are simulated. Out to `FAR` the generated rivers (water.rs) stand as
//! they were generated, and that standing water is what feeds the moving
//! part at its upper edge; water that leaves the moving part is gone. So is
//! water that reaches the lakes' level. A spring is cells that are always
//! full.
//!
//! It runs on a thread of its own, 240 ticks to a second, and hands the
//! renderer a mesh of its surface (see `Sim::mesh`) ten times a second.

use crate::chunk::{self, Mask, Op, Vert};
use crate::edits::OpLog;
use crate::terrain as t;
use glam::{DVec3, IVec3, Vec3, Vec4};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// The level of detail whose cells the water lives in: 16 cm.
pub const L: u32 = 2;
/// The side of a cell, cm.
const S: i32 = 16;
/// Chunk columns round the camera in which the water moves, and in which there is any.
const ACTIVE: i32 = 8;
const FAR: i32 = 20;
const TICKS: f32 = 240.0;
/// Less than this does not go into an empty cell: a film that thin stays where it is
/// (wet rock) instead of spreading for ever. Less than `MIN` in a cell is nothing (it
/// must be next to nothing: with 0.002 the thin water of a steep stretch lost up to
/// half of itself at every cell, and more dried on the way than the spring gave).
/// Less than `SHOW` is not drawn.
const FILM: f32 = 0.004;
const MIN: f32 = 0.00002;
const SHOW: f32 = 0.05;
/// How much more than its fill a cell holds for each cell of water on top of it.
const SQUEEZE: f32 = 0.02;

/// What rises in each cell of a spring every tick. The brook by the house has 107 such
/// cells: 0.32 cells of water a tick, 77 a second, 315 litres. (Springs kept full gave
/// eight times that, more than the bed carries: it filled to the brim and ran over.)
const SPRING: f32 = 0.003;
/// How far over a floor water looks for the nearest drop, cells.
const REACH: i32 = 16;
/// How far along its surface the top of a pond evens out in one tick, cells.
const FAR_SIDE: i32 = 10;
/// How much of the water on a floor runs on towards the drop each tick.
const RUN: f32 = 0.5;

const DIRS: [IVec3; 6] = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Z, IVec3::Z, IVec3::NEG_Y, IVec3::Y];
const DOWN: u8 = 1 << 4;
const UP: u8 = 1 << 5;

#[derive(Clone, Copy)]
struct Cell {
    m: f32,
    /// Which of the six neighbours are not solid (bit n: `DIRS[n]`).
    open: u8,
    /// Towards which of the four sides the nearest drop lies (see `Sim::geo`); 0: none near.
    dirs: u8,
    /// A spring: this much water rises in it every tick, while it is not full.
    src: f32,
    /// What it passed on sideways lately, cells of water a tick (x, z): for the look of the surface.
    fx: f32,
    fz: f32,
    /// For drawing (see `Sim::mesh`): the amount as it is shown, which follows `m` over about a
    /// third of a second, and whether the cell is drawn at all.
    seen: f32,
    vis: bool,
    /// How far it has come into view, 0 to 1: a cell that begins to be drawn rises
    /// out of the ground (or out of the water under it) over a second and a half, and
    /// one that ceases sinks back as slowly. Popping in and out, it flickered.
    grow: f32,
}

#[derive(Default)]
struct Mul(u64);
impl Hasher for Mul {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, v: u64) {
        let h = v.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 29);
    }
}
type Map<V> = HashMap<u64, V, BuildHasherDefault<Mul>>;

fn key(v: IVec3) -> u64 {
    (((v.x + (1 << 23)) as u64) << 40) | (((v.z + (1 << 23)) as u64) << 16) | (v.y + (1 << 15)) as u64
}
fn unkey(k: u64) -> IVec3 {
    IVec3::new((k >> 40) as i32 - (1 << 23), (k & 0xffff) as i32 - (1 << 15), ((k >> 16) & 0xff_ffff) as i32 - (1 << 23))
}

/// The same for a chunk column.
fn col(cx: i32, cz: i32) -> u64 {
    (((cx + (1 << 23)) as u64) << 32) | (cz + (1 << 23)) as u64
}
fn uncol(k: u64) -> (i32, i32) {
    ((k >> 32) as i32 - (1 << 23), (k & 0xffff_ffff) as i32 - (1 << 23))
}

enum Solid {
    None,
    All,
    Some(Vec<u128>),
}

/// What the renderer draws: vertices as a chunk's, one instance (chunk
/// coordinate, ring) per chunk of water, and for each draw its first index,
/// index count, first vertex and instance.
#[derive(Default)]
pub struct FlowMesh {
    pub verts: Vec<Vert>,
    pub idx: Vec<u16>,
    pub inst: Vec<[i32; 4]>,
    pub draws: Vec<(u32, u32, i32, u32)>,
}

pub struct Sim {
    ops: Arc<RwLock<OpLog>>,
    cells: Map<Cell>,
    /// The chunk columns that hold water: do they move?
    cols: Map<bool>,
    masks: HashMap<IVec3, Solid>,
    /// How far each fall has come into view (by the cell it leaves and the side), 0 to 1: see `mesh`.
    fades: HashMap<(u64, usize), f32>,
    /// How white the water was drawn at each corner of the grid last time: see `mesh`.
    whites: Map<f32>,
    /// What `geo` found for a cell: open sides, and the sides towards the nearest drop << 8.
    geos: Map<u16>,
    /// For the mesh: the floor in a column near a row, if there is one within two rows (see `mesh`). Kept
    /// from one mesh to the next and forgotten with `geos`: asking the ground anew each time took 40 ms.
    floors: Map<Option<i32>>,
    tiles: HashMap<(i32, i32), t::Tile>,
    centre: Option<(i32, i32)>,
    /// Cells below this row are under the lakes' level: water that comes there is the lake's.
    lake: i32,
    /// How long the last tick and the last mesh took, ms.
    pub tick_ms: f32,
    /// Ticks since the mesh was last made.
    since: u32,
    /// Water (cells of it) since the start: from springs, from standing water at the edge,
    /// and lost: dried up, into a lake, over the edge of what moves.
    pub tally: [f32; 5],
    pub mesh_ms: f32,
}

/// How much of `total` (the water of a cell and of the one above it) the lower one holds at rest.
fn stable(total: f32) -> f32 {
    if total <= 1.0 {
        1.0
    } else if total < 2.0 + SQUEEZE {
        (1.0 + total * SQUEEZE) / (1.0 + SQUEEZE)
    } else {
        (total + SQUEEZE) / 2.0
    }
}

impl Sim {
    pub fn new(ops: Arc<RwLock<OpLog>>) -> Self {
        Sim { ops, cells: Map::default(), cols: Map::default(), masks: HashMap::new(), fades: HashMap::new(), whites: Map::default(), floors: Map::default(), geos: Map::default(), tiles: HashMap::new(), centre: None, lake: (t::WATER as i32).div_euclid(S), tick_ms: 0.0, since: 24, tally: [0.0; 5], mesh_ms: 0.0 }
    }

    pub fn cells(&self) -> usize {
        self.cells.len()
    }

    /// Is this cell solid, in the world as it is now?
    fn solid(&mut self, v: IVec3) -> bool {
        if v.y < 0 {
            return true;
        }
        let cc = v.div_euclid(IVec3::splat(t::CHUNK));
        if !self.masks.contains_key(&cc) {
            let tile = self.tiles.entry((cc.x, cc.z)).or_insert_with(|| t::column_tile(L, cc.x, cc.z));
            let (lo, hi) = ((cc * t::CHUNK - 2) * S, (cc * t::CHUNK + t::CHUNK + 2) * S);
            let ops = self.ops.read().unwrap().query(lo, hi);
            let m = match chunk::chunk_mask(L, cc, tile, &ops) {
                Mask::Air => Solid::None,
                Mask::Solid => Solid::All,
                Mask::Mixed(cols, _) => Solid::Some(cols),
            };
            self.masks.insert(cc, m);
        }
        match &self.masks[&cc] {
            Solid::None => false,
            Solid::All => true,
            Solid::Some(cols) => {
                let q = v - cc * t::CHUNK + IVec3::ONE;
                (cols[q.x as usize + q.z as usize * t::PAD] >> q.y) & 1 == 1
            }
        }
    }

    /// What a cell needs to know of the rock round it: which of its six
    /// neighbours are not solid, and, if it stands on a solid floor, towards
    /// which sides the nearest drop lies: the nearest place, within `REACH`
    /// cells over the floor, where the floor ends. Water on a floor runs
    /// that way and no other, as long as it can: so it follows the lowest
    /// line down a slope instead of spreading over it in a sheet. (With
    /// spreading alone the brook by the house left its bed at the spring
    /// and went down the hillside as a film, and its bed below was dry.)
    fn geo(&mut self, v: IVec3) -> (u8, u8) {
        if let Some(g) = self.geos.get(&key(v)) {
            return (*g as u8, (*g >> 8) as u8);
        }
        let mut open = 0;
        for (n, d) in DIRS.iter().enumerate() {
            if !self.solid(v + *d) {
                open |= 1 << n;
            }
        }
        let mut dirs = 0u8;
        if open & DOWN == 0 {
            const W: i32 = 2 * REACH + 1;
            // For each cell of the floor round this one: how far it is, and by which first steps it is reached.
            let mut seen = [(0u8, 0u8); (W * W) as usize];
            let at = |p: IVec3| ((p.x - v.x + REACH) + (p.z - v.z + REACH) * W) as usize;
            let mut queue = std::collections::VecDeque::new();
            for n in 0..4 {
                if open >> n & 1 == 1 {
                    seen[at(v + DIRS[n])] = (1, 1 << n);
                    queue.push_back(v + DIRS[n]);
                }
            }
            seen[at(v)] = (255, 0);
            let mut found = u8::MAX;
            while let Some(p) = queue.pop_front() {
                let (d, first) = seen[at(p)];
                if d > found {
                    break;
                }
                if !self.solid(p - IVec3::Y) {
                    (found, dirs) = (d, dirs | first);
                    continue;
                }
                if d as i32 >= REACH {
                    continue;
                }
                for n in 0..4 {
                    let q = p + DIRS[n];
                    let s = seen[at(q)];
                    if s.0 == d + 1 {
                        seen[at(q)].1 |= first;
                    } else if s.0 == 0 && !self.solid(q) {
                        seen[at(q)] = (d + 1, first);
                        queue.push_back(q);
                    }
                }
            }
        }
        self.geos.insert(key(v), open as u16 | (dirs as u16) << 8);
        (open, dirs)
    }

    fn moving(&self, v: IVec3) -> bool {
        self.cols.get(&col(v.x >> 6, v.z >> 6)).copied().unwrap_or(false)
    }

    fn mass(&self, v: IVec3) -> f32 {
        self.cells.get(&key(v)).map_or(0.0, |c| c.m)
    }

    /// The camera is here (cm): chunk columns that come within reach get
    /// the generated rivers' water, those that leave lose theirs.
    pub fn camera(&mut self, cam: DVec3) {
        let c = (((cam.x / S as f64).floor() as i32) >> 6, ((cam.z / S as f64).floor() as i32) >> 6);
        if self.centre == Some(c) || t::scene() != t::Scene::World {
            return;
        }
        self.centre = Some(c);
        let within = |k: &(i32, i32), r: i32| (k.0 - c.0).abs() <= r && (k.1 - c.1).abs() <= r;
        self.cols.retain(|k, _| within(&uncol(*k), FAR));
        let cols = &self.cols;
        self.cells.retain(|k, _| {
            let v = unkey(*k);
            cols.contains_key(&col(v.x >> 6, v.z >> 6))
        });
        self.masks.retain(|k, _| within(&(k.x, k.z), FAR + 1));
        self.geos.retain(|k, _| { let v = unkey(*k); within(&(v.x >> 6, v.z >> 6), FAR + 1) });
        self.floors.retain(|k, _| { let v = unkey(*k); within(&(v.x >> 6, v.z >> 6), FAR + 1) });
        self.tiles.retain(|k, _| within(k, FAR + 1));
        for cz in c.1 - FAR..=c.1 + FAR {
            for cx in c.0 - FAR..=c.0 + FAR {
                if !self.cols.contains_key(&col(cx, cz)) {
                    self.fill(cx, cz);
                }
                self.cols.insert(col(cx, cz), within(&(cx, cz), ACTIVE));
            }
        }
    }

    /// The generated rivers' water in one chunk column: every cell between
    /// a river's bed and its surface that is not solid.
    fn fill(&mut self, cx: i32, cz: i32) {
        let side = t::CHUNK * S;
        if !crate::water::near_box(cx * side, cz * side, (cx + 1) * side, (cz + 1) * side) {
            return;
        }
        for j in 0..t::CHUNK {
            for i in 0..t::CHUNK {
                let (x, z) = (cx * t::CHUNK + i, cz * t::CHUNK + j);
                let Some(a) = crate::water::at((x * S + S / 2) as f64, (z * S + S / 2) as f64).filter(|a| a.r < a.half && a.top > t::WATER + S as f32) else { continue };
                let top = a.top / S as f32;
                let mut lowest = true;
                for y in (a.bed as i32).div_euclid(S) - 1..=top.floor() as i32 {
                    let v = IVec3::new(x, y, z);
                    let m = (top - y as f32).clamp(0.0, 1.0);
                    if m > MIN && y >= self.lake && !self.solid(v) {
                        let (open, dirs) = self.geo(v);
                        // A spring is the lowest cell of each column of the river's first stretch.
                        let src = if a.k == 0 && lowest { SPRING } else { 0.0 };
                        lowest = false;
                        self.cells.insert(key(v), Cell { m, open, dirs, src, fx: 0.0, fz: 0.0, seen: m, vis: true, grow: 1.0 });
                    }
                }
            }
        }
    }

    /// The world has changed inside this edit: cells that are solid now
    /// lose their water, and the rest look at their neighbours again.
    pub fn edited(&mut self, op: &Op) {
        let r = IVec3::splat(op.r.ceil() as i32 + (REACH + 2) * S);
        let (lo, hi) = ((op.c - r).div_euclid(IVec3::splat(S)), (op.c + r).div_euclid(IVec3::splat(S)));
        let (clo, chi) = ((lo - 1).div_euclid(IVec3::splat(t::CHUNK)), (hi + 1).div_euclid(IVec3::splat(t::CHUNK)));
        self.masks.retain(|k, _| !(k.cmpge(clo).all() && k.cmple(chi).all()));
        self.geos.retain(|k, _| { let v = unkey(*k); !(v.cmpge(lo).all() && v.cmple(hi).all()) });
        self.floors.retain(|k, _| { let v = unkey(*k); !(v.cmpge(lo - 4).all() && v.cmple(hi + 4).all()) });
        let near: Vec<u64> = self.cells.keys().copied().filter(|k| { let v = unkey(*k); v.cmpge(lo).all() && v.cmple(hi).all() }).collect();
        for k in near {
            let v = unkey(k);
            if self.solid(v) {
                self.cells.remove(&k);
            } else {
                let (open, dirs) = self.geo(v);
                let c = self.cells.get_mut(&k).unwrap();
                (c.open, c.dirs) = (open, dirs);
            }
        }
    }

    /// Every edit may have changed (a save was loaded): the water starts again from the generated rivers.
    pub fn reset(&mut self) {
        self.cells.clear();
        self.cols.clear();
        self.masks.clear();
        self.geos.clear();
        self.floors.clear();
        let c = self.centre.take();
        if let Some(c) = c {
            self.camera(DVec3::new(((c.0 << 6) * S) as f64, 0.0, ((c.1 << 6) * S) as f64));
        }
    }

    pub fn tick(&mut self) {
        self.since += 1;
        let began = std::time::Instant::now();
        // What each cell gains or loses, and what it passed sideways.
        let mut gain: Vec<(u64, f32)> = Vec::with_capacity(self.cells.len() * 3);
        let mut went: Vec<(u64, f32, f32)> = Vec::with_capacity(self.cells.len());
        for (&k, c) in &self.cells {
            let v = unkey(k);
            if !self.moving(v) {
                // Standing water at the edge of what moves: it feeds its moving neighbours.
                for n in 0..4 {
                    let q = v + DIRS[n];
                    if c.open >> n & 1 == 1 && self.moving(q) {
                        let f = (c.m.min(1.0) - self.mass(q)) / 5.0;
                        if f > 0.0 {
                            self.tally[1] += f;
                            gain.push((key(q), f));
                        }
                    }
                }
                continue;
            }
            let mut rem = c.m;
            if c.open & DOWN != 0 {
                let below = self.mass(v - IVec3::Y);
                let f = (stable(rem + below) - below).clamp(0.0, rem.min(1.0));
                // (Never less than a cell can hold into an empty one: it would be lost there.
                // Every edge of every wet patch leaked that way, a third of what the spring gave.)
                if f > if below > 0.0 { 0.0 } else { FILM } {
                    gain.push((key(v - IVec3::Y), f));
                    rem -= f;
                }
            }
            let (mut fx, mut fz) = (0.0, 0.0);
            if rem > 0.0 {
                let had = rem;
                // On a floor with a drop near it runs towards the drop: half of what
                // is there every tick, shared among the ways there, into any cell not
                // fuller than itself (by more than a twentieth) and not full. Not by
                // the difference between the two, as water spreads: that moves nothing
                // along a level stretch until it has piled up behind, and with the
                // spring's 0.3 cells a tick the pile stood over the banks.
                let mut went = false;
                if c.dirs != 0 {
                    let share = RUN / c.dirs.count_ones() as f32;
                    for n in 0..4 {
                        if c.dirs >> n & 1 == 0 {
                            continue;
                        }
                        let q = v + DIRS[n];
                        let there = if self.moving(q) { self.mass(q) } else { 0.0 };
                        if there > had + 0.05 {
                            continue;
                        }
                        let f = (had * share).min(1.0 - there).min(rem);
                        if f > if there > 0.0 { 0.0 } else { FILM } {
                            gain.push((key(q), f));
                            rem -= f;
                            fx += f * DIRS[n].x as f32;
                            fz += f * DIRS[n].z as f32;
                            went = true;
                        }
                    }
                }
                // Otherwise, or if none could go that way, it spreads: to every side that holds less.
                // The top of a pond (water lying on water) also evens out with the water up to
                // `FAR_SIDE` cells away along its surface: next cell to next cell, a pond passes
                // on so little that the pool under the first fall rose over its banks before
                // its outlet took what the fall brought.
                let pond = c.open & DOWN != 0 && self.mass(v - IVec3::Y) >= 0.9;
                let part = if pond { 9.0 } else { 5.0 };
                for n in 0..4 {
                    if went || c.open >> n & 1 == 0 {
                        continue;
                    }
                    let q = v + DIRS[n];
                    // (Past the edge of what moves the water is taken as gone.)
                    let there = if self.moving(q) { self.mass(q) } else { 0.0 };
                    let f = ((had - there) / part).min(rem);
                    if f > if there > 0.0 { 0.0 } else { FILM } {
                        gain.push((key(q), f));
                        rem -= f;
                        fx += f * DIRS[n].x as f32;
                        fz += f * DIRS[n].z as f32;
                    }
                    if !pond {
                        continue;
                    }
                    let mut far = q;
                    for _ in 1..FAR_SIDE {
                        let Some(mid) = self.cells.get(&key(far)).filter(|p| p.m >= 0.5 && p.open >> n & 1 == 1) else { break };
                        let _ = mid;
                        if !self.moving(far + DIRS[n]) {
                            break;
                        }
                        far += DIRS[n];
                    }
                    if far != q {
                        let there = self.mass(far);
                        let f = ((had - there) / part).min(rem);
                        if f > if there > 0.0 { 0.0 } else { FILM } {
                            gain.push((key(far), f));
                            rem -= f;
                            fx += f * DIRS[n].x as f32;
                            fz += f * DIRS[n].z as f32;
                        }
                    }
                }
            }
            if rem > 1.0 && c.open & UP != 0 {
                let above = self.mass(v + IVec3::Y);
                let f = (rem - stable(rem + above)).clamp(0.0, rem.min(1.0));
                if f > 0.0 {
                    gain.push((key(v + IVec3::Y), f));
                    rem -= f;
                }
            }
            gain.push((k, rem - c.m));
            went.push((k, fx, fz));
        }
        for (k, fx, fz) in went {
            let c = self.cells.get_mut(&k).unwrap();
            (c.fx, c.fz) = (c.fx * 0.9 + fx * 0.1, c.fz * 0.9 + fz * 0.1);
        }
        let mut new: Map<f32> = Map::default();
        for (k, dm) in gain {
            // (Standing water stays as it is: what is pushed at it has left what moves.
            // Added to it, it grew without end and would have burst out when it came to move.)
            let moving = self.moving(unkey(k));
            match self.cells.get_mut(&k) {
                Some(_) if !moving => self.tally[4] += dm,
                Some(c) => c.m += dm,
                None => *new.entry(k).or_insert(0.0) += dm,
            }
        }
        // (Standing water took what was pushed at it above; it stays as it was.)
        for (k, m) in new {
            let v = unkey(k);
            self.tally[if v.y < self.lake { 3 } else if !self.moving(v) { 4 } else if m <= MIN { 2 } else { 0 }] += if v.y >= self.lake && self.moving(v) && m > MIN { 0.0 } else { m };
            if m > MIN && v.y >= self.lake && self.moving(v) {
                let (open, dirs) = self.geo(v);
                self.cells.insert(k, Cell { m, open, dirs, src: 0.0, fx: 0.0, fz: 0.0, seen: 0.0, vis: false, grow: 0.0 });
            }
        }
        let (cols, lake) = (&self.cols, self.lake);
        let tally = &mut self.tally;
        self.cells.retain(|k, c| {
            let v = unkey(*k);
            if !cols.get(&col(v.x >> 6, v.z >> 6)).copied().unwrap_or(false) {
                return true;
            }
            if c.src > 0.0 && c.m < 1.0 {
                tally[0] += c.src;
                c.m += c.src;
            }
            // (A cell that has run dry stays while it is still drawn: see `mesh`.)
            let stays = (c.m >= MIN || c.grow > 0.0) && v.y >= lake;
            if c.m < MIN && !stays {
                tally[2] += c.m;
            }
            stays
        });
        self.tick_ms = began.elapsed().as_secs_f32() * 1000.0;
    }

    /// The surface to draw.
    ///
    /// - Every cell of resting water (on rock, or on water) with none above
    ///   it has a face on top, at the water's height, smoothed over the
    ///   columns round each corner.
    /// - Where rock stands beside it, the face goes on one cell into the
    ///   rock; where a dry floor lies beside it, it goes on one cell and
    ///   dips under the floor. Either way it is the drawn ground that cuts
    ///   the water's edge, not the squares of the cells.
    /// - Where the floor ends beside it and water goes over, a sheet hangs
    ///   from the lip down to the water or the rock below: a fall. (The
    ///   falling water itself is a little in each cell on the way down, too
    ///   little to draw, which left a fall as a few squares at its top.)
    pub fn mesh(&mut self, ring: u32) -> FlowMesh {
        let began = std::time::Instant::now();
        let mut out = FlowMesh::default();
        // (Lent to the closures below, so that `solid` can be asked meanwhile.)
        let mut cells = std::mem::take(&mut self.cells);
        // Which cells are drawn. Thin water running over ground comes in pulses and
        // in patches: from one tick to the next a cell has enough to draw or has not,
        // and so has every other cell of a sheet of it. Drawn as it is, a path of
        // water blinked, and a sheet was a chessboard of water and holes (each hole
        // with the water's edge drawn round it, dipping into the ground: lozenges).
        // So: the amount that is shown follows the cell's over about two thirds of a
        // second (`seen`; at once when the water was run ahead); a cell once drawn
        // stays drawn until it has half of what it takes to begin; and a cell on a
        // floor with too little is drawn all the same when at least four of the
        // eight columns round it are.
        // (On a floor near a drop, in a cascade, thinner water is drawn than elsewhere: or a fall
        // down a flight of ledges showed as pieces, the water on each ledge being too thin to draw.)
        let follow = 1.0 - 0.85f32.powf(self.since as f32 / 24.0);
        // (How far something comes into view or goes out of it between two meshes: all the way in a second and a half.)
        let step = (self.since as f32 / 24.0 * 0.067).min(1.0);
        let fades = std::cell::RefCell::new(std::mem::take(&mut self.fades));
        // (The foam at a corner follows what the surface there calls for over about half a second.
        // A pool under a fall heaves, and its foam, redone ten times a second, flickered in triangles.)
        let was_white = std::mem::take(&mut self.whites);
        let whiten = 1.0 - 0.8f32.powf(self.since as f32 / 24.0);
        let whites: std::cell::RefCell<Map<f32>> = Default::default();
        self.since = 0;
        for c in cells.values_mut() {
            c.seen += (c.m - c.seen) * follow;
            let needs = if c.dirs != 0 { 0.012 } else { SHOW } * if c.vis { 0.5 } else { 1.0 };
            c.vis = c.seen >= needs;
        }
        let filled: Vec<u64> = cells
            .iter()
            .filter(|(_, c)| !c.vis && c.open & DOWN == 0)
            .filter(|(k, _)| {
                let v = unkey(**k);
                let round = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
                round.iter().filter(|(i, j)| (-1..=1).any(|y| cells.get(&key(v + IVec3::new(*i, y, *j))).is_some_and(|c| c.vis))).count() >= 4
            })
            .map(|(k, _)| *k)
            .collect();
        for k in filled {
            cells.get_mut(&k).unwrap().vis = true;
        }
        for c in cells.values_mut() {
            c.grow = (c.grow + if c.vis { step } else { -step }).clamp(0.0, 1.0);
        }
        let cells = cells;
        let mass = |v: IVec3| cells.get(&key(v)).map_or(0.0, |c| c.m);
        let shown = |v: IVec3| cells.get(&key(v)).filter(|c| c.grow > 0.0 && (c.open & DOWN == 0 || mass(v - IVec3::Y) >= 0.5));
        // How high the water stands in a cell with none above it. On a solid
        // floor never less than half a cell: the ground that is drawn is the
        // smooth surface of voxels four times finer than these, up to half a
        // cell above this floor, and a thinner film would lie hidden under it.
        // (Coming into view it rises to that from a third of a cell under the floor, or from the water under it.)
        // But not beside deeper water (a column whose top cell stands on water): there
        // the level is the pond's, and the shallows have it too. Raised to half a cell,
        // every step of the bed under shallow water was a bump of a third of a cell in
        // the pond's surface, which foamed and flickered as the amounts changed. So:
        // no less than nothing next to deep water, a quarter of a cell two columns
        // from it, half a cell further off.
        let mut deep: Map<()> = Map::default();
        for (&k, c) in &cells {
            let v = unkey(k);
            if c.open & DOWN != 0 && shown(v).is_some() && shown(v + IVec3::Y).is_none() {
                for y in -1..=1 {
                    deep.insert(key(v + IVec3::Y * y), ());
                }
            }
        }
        let level = |v: IVec3, c: &Cell| {
            let g = c.grow * c.grow * (3.0 - 2.0 * c.grow);
            if c.open & DOWN != 0 {
                // (On water: less what the cell under it lacks to be full. The two are one column
                // of water; counted from the top cell's floor, a pond had a bump wherever the cell
                // under the top one was not quite full, and that foamed and flickered too.)
                let lacks = cells.get(&key(v - IVec3::Y)).map_or(0.0, |b| 1.0 - b.seen.clamp(0.0, 1.0));
                return (c.seen.min(1.0) - lacks) * g;
            }
            let off = (1..=2i32).find(|&d| (-d..=d).any(|i: i32| (-d..=d).any(|j: i32| (i.abs() == d || j.abs() == d) && deep.contains_key(&key(v + IVec3::new(i, 0, j)))))).unwrap_or(3);
            -0.35 + (c.seen.clamp(0.25 * (off - 1) as f32, 1.0) + 0.35) * g
        };
        // (Worked out once for every cell that has a surface: it is asked for many times.)
        let mut tops: Map<f32> = Map::default();
        for (&k, c) in &cells {
            let v = unkey(k);
            if shown(v).is_some() && shown(v + IVec3::Y).is_none() {
                tops.insert(k, v.y as f32 + level(v, c));
            }
        }
        let top = |v: IVec3| tops.get(&key(v)).copied();
        // The water's height in a column near row y, if it has a surface there; and its velocity there (x, z; cm/s).
        // (By column, the rows that have a surface, up to four: asked for by far the most often, and
        // row by row it took most of the time the mesh takes.)
        let mut rows_of: Map<[i32; 4]> = Map::default();
        for &k in tops.keys() {
            let v = unkey(k);
            let rows = rows_of.entry(key(v.with_y(0))).or_insert([i32::MIN; 4]);
            if let Some(free) = rows.iter_mut().find(|r| **r == i32::MIN) {
                *free = v.y;
            }
        }
        let within = |x: i32, y: i32, z: i32, rows: i32| {
            let yy = rows_of.get(&key(IVec3::new(x, 0, z)))?.iter().copied().filter(|r| (r - y).abs() <= rows).max()?;
            let k = key(IVec3::new(x, yy, z));
            let c = &cells[&k];
            let per = S as f32 * TICKS / c.m.clamp(0.2, 1.0);
            Some((tops[&k], c.fx * per, c.fz * per, c.grow))
        };
        // (Near: within one row, for whether the water goes on to the next column or falls there.)
        let near = |x: i32, y: i32, z: i32| within(x, y, z, 1).map(|s| (s.0, s.1, s.2));
        let surface = |x: i32, y: i32, z: i32| near(x, y, z).map(|s| s.0);
        // At a corner of the grid: the water's height (the mean of the four columns
        // round it that have a surface), and what the shader is told there: the
        // water's velocity, and how white it is: 0 where the surface lies level or
        // the water is slow, 1 where it drops two cells and more within two cells'
        // distance and runs. Velocity and white are taken over the sixteen columns
        // round the corner and belong to the corner, not to the cell: the water's
        // amounts and speeds differ from one cell to the next in a pattern of squares
        // (it is passed on in steps), and so did the foam, as a chessboard.
        // (The cells water falls from, known once all the falls are, before any corner is asked for.)
        let lips: std::cell::RefCell<Map<()>> = Default::default();
        // (And the cells falls land in, with those next to them.)
        let lands: std::cell::RefCell<Map<()>> = Default::default();
        // (And the squares of 8 by 8 columns with such a cell in or next to them: most corners are far from any.)
        let lips_by: std::cell::RefCell<Map<()>> = Default::default();
        let known: std::cell::RefCell<Map<(Option<f32>, Vec4)>> = Default::default();
        let corner = |x: i32, y: i32, z: i32| {
            let k = key(IVec3::new(x, y, z));
            if let Some(c) = known.borrow().get(&k) {
                return *c;
            }
            let (mut sum, mut n) = (0.0, 0.0);
            let (mut vx, mut vz, mut all) = (0.0, 0.0, 0.0f32);
            let mut wet = 0.0;
            // (For the surface's slope: sums of the heights, the places and their products.)
            let (mut sh, mut sx, mut sz, mut sxx, mut szz, mut sxh, mut szh) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for j in -2..2 {
                for i in -2..2 {
                    // (Within two rows here. Within one, a sheet of water on a slope of one in one had
                    // holes: a cell two rows under the next one up the slope took no part in that one's
                    // corners, nor that one in its own, and it lay flat under the drawn ground.)
                    let Some((h, fx, fz, grown)) = within(x + i, y, z + j, 2) else { continue };
                    wet += grown;
                    if (-1..1).contains(&i) && (-1..1).contains(&j) {
                        sum += h;
                        n += 1.0;
                    }
                    (vx, vz, all) = (vx + fx, vz + fz, all + 1.0);
                    let (px, pz) = (i as f32 + 0.5, j as f32 + 0.5);
                    (sh, sx, sz, sxx, szz, sxh, szh) = (sh + h, sx + px, sz + pz, sxx + px * px, szz + pz * pz, sxh + px * h, szh + pz * h);
                }
            }
            // How much of the ground round the corner is under water, 0 to 1: of the 36
            // columns round it. The shader ends the water where that passes about a third,
            // along a line that noise makes uneven (`fs_water`): a shore rounder and finer
            // than the squares of the cells, which is what it was, and up to a cell
            // further out: the mesh goes on one cell beyond the water for it (below).
            let mut cover = 1.0;
            if wet < 15.99 {
                for j in -3..3 {
                    for i in -3..3 {
                        if !((-2..2).contains(&i) && (-2..2).contains(&j)) {
                            wet += within(x + i, y, z + j, 2).map_or(0.0, |s| s.3);
                        }
                    }
                }
                cover = wet / 36.0;
            }
            let (vx, vz) = (vx / all.max(1.0), vz / all.max(1.0));
            // The slope: of the plane that fits the heights of those columns best. (It was
            // the highest less the lowest of them: on an even slope that is one step or two,
            // by where the corner lies on the stairs of cells, and the foam was in lozenges.)
            let along = |sp: f32, spp: f32, sph: f32| {
                let spread = spp - sp * sp / all.max(1.0);
                if spread > 0.5 { (sph - sp * sh / all) / spread } else { 0.0 }
            };
            let slope = along(sx, sxx, sxh).hypot(along(sz, szz, szh));
            let white = ((slope - 0.3) / 0.5).clamp(0.0, 1.0) * ((vx.hypot(vz) - 10.0) / 40.0).clamp(0.0, 1.0);
            let white = was_white.get(&k).map_or(white, |w| w + (white - w) * whiten);
            whites.borrow_mut().insert(k, white);
            // On a slope the water is drawn higher: the ground that is drawn rises within
            // a cell, by up to the slope, above the floor the water is counted from.
            let lift = 0.4 * slope.min(1.2);
            // The water whitens as it comes to the lip of a fall, over two cells: all
            // white at the lip, as the sheet is. (Clear to the very edge and then a
            // white sheet, the fall began at a ruled line.)
            let white = if !lips_by.borrow().contains_key(&key(IVec3::new(x >> 3, 0, z >> 3))) {
                white
            } else {
                let lips = lips.borrow();
                let mut by = 0.0f32;
                for j in -2..2 {
                    for i in -2..2 {
                        if (y - 1..=y + 1).any(|yy| lips.contains_key(&key(IVec3::new(x + i, yy, z + j)))) {
                            by += if (-1..1).contains(&i) && (-1..1).contains(&j) { 1.0 } else { 0.25 };
                        }
                    }
                }
                // And where a fall lands the water is white, less so further off: the sheet
                // does not end at a line on clear water.
                let lands = lands.borrow();
                let mut under = 0.0f32;
                for j in -2..2 {
                    for i in -2..2 {
                        if lands.contains_key(&key(IVec3::new(x + i, y, z + j))) {
                            under += if (-1..1).contains(&i) && (-1..1).contains(&j) { 0.5 } else { 0.125 };
                        }
                    }
                }
                white.max(by.min(1.0)).max(0.9 * under.min(1.0))
            };
            // (The white of the surface is said as 0 to 0.5; a fall's sheet says 0.5 to 1: how far down it one is.)
            let c = ((n > 0.0).then(|| sum / n + lift), Vec4::new((vx / chunk::WATER_SPEED).clamp(-1.0, 1.0), (vz / chunk::WATER_SPEED).clamp(-1.0, 1.0), white * 0.5, cover));
            known.borrow_mut().insert(k, c);
            c
        };
        // Does water go over the edge of cell v on side n?
        let lip_now = |sim: &mut Sim, v: IVec3, n: usize| {
            let Some(c) = cells.get(&key(v)) else { return false };
            let q = v + DIRS[n];
            if top(v).is_none() || c.open >> n & 1 == 0 || surface(q.x, v.y, q.z).is_some() || sim.solid(q - IVec3::Y) {
                return false;
            }
            // (By what has lately left the cell that way, which is steady; the falling water itself comes and goes.)
            c.fx * DIRS[n].x as f32 + c.fz * (DIRS[n].z as f32) >= 0.0005 || mass(q) + mass(q - IVec3::Y) >= 0.002
        };
        // (One that is in view, as long as the ground and the water round it still allow one.)
        let lip = |sim: &mut Sim, v: IVec3, n: usize| {
            let q = v + DIRS[n];
            fades.borrow().contains_key(&(key(v), n))
                && top(v).is_some()
                && cells.get(&key(v)).is_some_and(|c| c.open >> n & 1 == 1)
                && surface(q.x, v.y, q.z).is_none()
                && !sim.solid(q - IVec3::Y)
        };
        // If it does: how far down it falls (the height of what it lands on), and how
        // far out from this lip that is, cells. Where it lands on a ledge and goes
        // straight on over the ledge's own lip (within two cells), that is the same
        // fall: it goes on to the foot of the next, and the ledge's lip has none of
        // its own (`under`). Each ledge with a fall of its own made a cliff's fall a
        // pile of cushions.
        let under: std::cell::RefCell<std::collections::HashSet<(u64, usize)>> = Default::default();
        let fall = |sim: &mut Sim, v: IVec3, n: usize| {
            if !lip(sim, v, n) {
                return None;
            }
            let (mut from, mut out) = (v, 0.0);
            'ledges: for _ in 0..12 {
                let q = from + DIRS[n];
                for y in (from.y - 60..from.y).rev() {
                    let p = IVec3::new(q.x, y, q.z);
                    if let Some(h) = top(p) {
                        for step in 0..3 {
                            let w = p + DIRS[n] * step;
                            if lip(sim, w, n) {
                                under.borrow_mut().insert((key(w), n));
                                (from, out) = (w, out + step as f32 + 1.0);
                                continue 'ledges;
                            }
                        }
                        return Some((h, out));
                    }
                    if sim.solid(p) {
                        return Some((y as f32 + 1.0, out));
                    }
                }
                return Some(((from.y - 60) as f32, out));
            }
            Some((from.y as f32, out))
        };
        let fallen: std::cell::RefCell<HashMap<(u64, usize), Option<(f32, f32)>>> = Default::default();
        let falls = |sim: &mut Sim, v: IVec3, n: usize| {
            if let Some(f) = fallen.borrow().get(&(key(v), n)) {
                return *f;
            }
            let f = fall(sim, v, n);
            fallen.borrow_mut().insert((key(v), n), f);
            f
        };
        // A fall comes into view over a second and a half and goes out of it as slowly
        // (the shader thins it out to nothing: `fs_water`), like the cells: whether
        // water goes over a lip changes from one moment to the next where little does.
        {
            let mut kept = std::collections::HashSet::new();
            for &k in cells.keys() {
                let v = unkey(k);
                if top(v).is_none() {
                    continue;
                }
                for n in 0..4 {
                    let now = lip_now(self, v, n);
                    let mut fades = fades.borrow_mut();
                    if now || fades.contains_key(&(k, n)) {
                        let f = fades.entry((k, n)).or_insert(0.0);
                        *f = (*f + if now { step } else { -step }).clamp(0.0, 1.0);
                        if *f > 0.0 {
                            kept.insert((k, n));
                        }
                    }
                }
            }
            fades.borrow_mut().retain(|k, _| kept.contains(k));
        }
        let mut by_chunk: HashMap<IVec3, Vec<(IVec3, Cell, f32)>> = HashMap::new();
        for (&k, c) in &cells {
            let v = unkey(k);
            if let Some(t) = top(v) {
                by_chunk.entry(v.div_euclid(IVec3::splat(t::CHUNK))).or_default().push((v, *c, t));
                // (All the falls first: which lips are part of a fall from higher up must be known before any is drawn.)
                for n in 0..4 {
                    if let Some((foot, out)) = falls(self, v, n) {
                        lips.borrow_mut().insert(k, ());
                        let land = (v + DIRS[n] * (1 + out as i32)).with_y((foot - 0.01).floor() as i32);
                        for (i, j) in (-1..=1).flat_map(|i| (-1..=1).map(move |j| (i, j))) {
                            lips_by.borrow_mut().insert(key(IVec3::new((v.x >> 3) + i, 0, (v.z >> 3) + j)), ());
                            lips_by.borrow_mut().insert(key(IVec3::new((land.x >> 3) + i, 0, (land.z >> 3) + j)), ());
                            for y in -1..=1 {
                                lands.borrow_mut().insert(key(land + IVec3::new(i, y, j)), ());
                            }
                        }
                    }
                }
            }
        }
        let mut edged: Map<()> = Map::default();
        // The ground's height at a corner near row y: the mean of the floors of the four columns round it (those that have one within two rows).
        let grounds: std::cell::RefCell<Map<Option<f32>>> = Default::default();
        let floors = std::cell::RefCell::new(std::mem::take(&mut self.floors));
        let floor_of = |sim: &mut Sim, x: i32, y: i32, z: i32| {
            let k = key(IVec3::new(x, y, z));
            if let Some(f) = floors.borrow().get(&k) {
                return *f;
            }
            let f = (y - 2..=y + 2).rev().find(|&f| !sim.solid(IVec3::new(x, f, z)) && sim.solid(IVec3::new(x, f - 1, z)));
            floors.borrow_mut().insert(k, f);
            f
        };
        let ground = |sim: &mut Sim, x: i32, y: i32, z: i32| {
            let k = key(IVec3::new(x, y, z));
            if let Some(g) = grounds.borrow().get(&k) {
                return *g;
            }
            let (mut sum, mut n) = (0.0, 0.0);
            for (i, j) in [(-1, -1), (0, -1), (-1, 0), (0, 0)] {
                if let Some(f) = floor_of(sim, x + i, y, z + j) {
                    (sum, n) = (sum + f as f32, n + 1.0);
                }
            }
            let g = (n > 0.0).then(|| sum / n);
            grounds.borrow_mut().insert(k, g);
            g
        };
        for (cc, tops) in by_chunk {
            // (Counted from the chunk one below and before: a fall hangs down out of its
            // own, and a vertex cannot say a place more than 4 cells before its chunk's corner.)
            let home = (cc - IVec3::ONE) * t::CHUNK;
            let inst = out.inst.len() as u32;
            out.inst.push([cc.x - 1, cc.y - 1, cc.z - 1, ring as i32]);
            let (mut base, mut first) = (out.verts.len(), out.idx.len());
            for (v, c, t) in tops {
                if out.verts.len() - base > 65_000 {
                    out.draws.push((first as u32, (out.idx.len() - first) as u32, base as i32, inst));
                    (base, first) = (out.verts.len(), out.idx.len());
                }
                // A face through four points (in cells; with each what the shader is told there), seen from the side `want` points to.
                let mut quad = |mut p: [(Vec3, Vec4); 4], want: Vec3| {
                    if (p[1].0 - p[0].0).cross(p[2].0 - p[0].0).dot(want) < 0.0 {
                        p.reverse();
                    }
                    let n = (out.verts.len() - base) as u16;
                    out.verts.extend(p.map(|(p, say)| chunk::pack_x(p - home.as_vec3(), say.truncate(), t::WATER_SURFACE, 0, say.w)));
                    out.idx.extend([n, n + 1, n + 2, n, n + 2, n + 3]);
                };
                // The four corners of a column's square, at the water's height (or `other` where there is none round a corner).
                // (Where there is no water round a corner: half a cell over the ground there, as a
                // film is drawn, but no higher than `other`, this cell's water: it does not climb a bank.
                // And where there is no ground either, over a drop: 0.6 of a cell lower, as water bends
                // over an edge.)
                let square = |sim: &mut Sim, x: i32, z: i32, other: f32| {
                    [(0, 0), (0, 1), (1, 1), (1, 0)].map(|(i, j)| {
                        let (h, say) = corner(x + i, v.y, z + j);
                        let h = h.unwrap_or_else(|| ground(sim, x + i, v.y, z + j).map_or(other - 0.6, |g| other.min(g + 0.5)));
                        (Vec3::new((x + i) as f32, h, (z + j) as f32), say)
                    })
                };
                let sq = square(self, v.x, v.z, t);
                quad(sq, Vec3::Y);
                // The mesh goes on one column beyond the water all round, over ground, into
                // rock and out over a drop (the water's edge there was the cells' outline
                // too, and a hole dug in a stream was a sharp square in it): the shader ends
                // the water somewhere on that, and the ground that is drawn cuts it where it
                // stands higher. (Two columns took twice the time: 28 ms of the mesh's.)
                if (-1..=1).any(|i| (-1..=1).any(|j| surface(v.x + i, v.y, v.z + j).is_none())) {
                    for (i, j) in (-1..=1).flat_map(|i| (-1..=1).map(move |j| (i, j))) {
                        let q = v + IVec3::new(i, 0, j);
                        if edged.contains_key(&key(q)) || surface(q.x, v.y, q.z).is_some() {
                            continue;
                        }
                        if edged.insert(key(q), ()).is_none() {
                            let beyond = square(self, q.x, q.z, t);
                            quad(beyond, Vec3::Y);
                        }
                    }
                }
                for n in 0..4 {
                    let q = v + DIRS[n];
                    if c.open >> n & 1 == 1 && surface(q.x, v.y, q.z).is_some() {
                        continue;
                    }
                    let rock = c.open >> n & 1 == 0;
                    if rock || self.solid(q - IVec3::Y) {
                        continue;
                    }
                    // The floor ends here. If water goes over, a fall: from the lip (the edge of
                    // this cell's square on that side) out in a curve and down to what it lands
                    // on; closed at the side where the next cell has no fall. Where the next
                    // cell has one too, the two share their edge: it falls as far, and as far
                    // out, as the longer of them (separate, each cell's fall was a block of
                    // its own, with gaps). A short fall stands out less from the rock.
                    if under.borrow().contains(&(key(v), n)) {
                        continue;
                    }
                    let Some(own) = falls(self, v, n) else { continue };
                    let (a, b) = match n {
                        0 => (sq[0], sq[1]),
                        1 => (sq[3], sq[2]),
                        2 => (sq[0], sq[3]),
                        _ => (sq[1], sq[2]),
                    };
                    let face = DIRS[n].as_vec3();
                    // What a fall does at an end of its lip belongs to that corner of the grid,
                    // not to the cell: every fall that touches the corner (the next cell's along
                    // the lip, or this cell's other side where the lip turns) goes the same way
                    // out from it (between theirs), as far down and as far out as the longest.
                    // So they meet in one line. Each on its own, a lip that runs askew across
                    // the grid, in steps, gave a fall folded like a screen with points on top.
                    let round = |sim: &mut Sim, p: Vec3| {
                        let (cx, cz) = (p.x as i32, p.z as i32);
                        let (mut dir, mut to, mut n_falls) = (Vec3::ZERO, own, 0);
                        for (i, j) in [(-1, -1), (0, -1), (-1, 0), (0, 0)] {
                            for y in v.y - 1..=v.y + 1 {
                                for m in 0..4 {
                                    let (w, d) = (IVec3::new(cx + i, y, cz + j), DIRS[m]);
                                    let touches = if d.x != 0 { w.x + (d.x > 0) as i32 == cx } else { w.z + (d.z > 0) as i32 == cz };
                                    if !touches || under.borrow().contains(&(key(w), m)) {
                                        continue;
                                    }
                                    if let Some(f) = falls(sim, w, m) {
                                        (dir, to, n_falls) = (dir + d.as_vec3(), (to.0.min(f.0), to.1.max(f.1)), n_falls + 1);
                                    }
                                }
                            }
                        }
                        (dir.try_normalize().unwrap_or(face), to, n_falls > 1)
                    };
                    let (round_a, round_b) = (round(self, a.0), round(self, b.0));
                    let fade = fades.borrow().get(&(key(v), n)).copied().unwrap_or(1.0);
                    // (An end no other fall touches reaches half a cell further along the lip, and the shader
                    // frays it there, on every sheet: a fall is wider than the cells say, with no ruled side.)
                    let wider = |end: (Vec3, Vec4), other: (Vec3, Vec4), joined: bool| {
                        if joined { end } else { (end.0 + (end.0 - other.0).with_y(0.0).normalize_or_zero() * 0.5, end.1) }
                    };
                    let (a, b) = (wider(a, b, round_a.2), wider(b, a, round_b.2));
                    const CURVE: [(f32, f32); 4] = [(0.0, 0.0), (0.45, -0.12), (0.8, -0.55), (1.0, -1.3)];
                    // Three sheets, one in front of the other (`shell` 0, 0.5, 1: 6 cm apart
                    // below the lip): the shader cuts holes in the outer two, more in the
                    // outermost and towards a free side (`edge` 0), so the fall has depth
                    // and a ragged outline, and all three dissolve towards the foot.
                    // It is told (edge, (2 * shell + 0.9 * how far the fall is in view) / 3,
                    // 0.51 + 0.49 * how far down) for the velocity.
                    let at = |p: (Vec3, Vec4), (outward, (foot, out), joined): (Vec3, (f32, f32), bool), k: usize, shell: f32| {
                        let far = ((p.0.y - foot) / 4.0).clamp(0.25, 1.0);
                        // (Never further out than 0.7 of its height: where one end of a lip goes on
                        // over ledges and the other does not, the sheet between them was a spike.)
                        let out = out.min(0.7 * (p.0.y - foot).max(0.0));
                        // (It ends a cell under what it lands on: so the pool or the rock cuts its
                        // foot, and not the squares of the cells it happens to land on.)
                        let place = match CURVE.get(k) {
                            Some((o, d)) => p.0 + outward * *o * far + Vec3::Y * (*d * far).max(foot - p.0.y),
                            None => Vec3::new(p.0.x, foot.min(p.0.y) - 1.0, p.0.z) + outward * (far + out),
                        };
                        let down = ((p.0.y - place.y) / (p.0.y - foot).max(0.5)).clamp(0.0, 1.0);
                        let edge = if joined { 1.0 } else { 0.0 };
                        (place + outward * (shell * 0.75 * k.min(2) as f32 / 2.0), Vec4::new(edge, (shell * 2.0 + 0.9 * fade) / 3.0, 0.51 + 0.49 * down, 1.0))
                    };
                    for shell in [0.0, 0.5, 1.0] {
                        for k in 0..4 {
                            quad(
                                [at(a, round_a, k, shell), at(b, round_b, k, shell), at(b, round_b, k + 1, shell), at(a, round_a, k + 1, shell)],
                                Vec3::Y * if k < 3 { 1.0 } else { 0.3 } + face,
                            );
                        }
                    }
                    // (Closed at an end no other fall touches: there it goes straight out.)
                    for (end, other, rounded) in [(a, b, round_a), (b, a, round_b)] {
                        if rounded.2 {
                            continue;
                        }
                        let side = (end.0 - other.0).with_y(0.0).normalize();
                        let back = |p: (Vec3, Vec4)| (p.0 - face * (p.0 - end.0).dot(face), p.1);
                        for k in 0..4 {
                            quad([at(end, rounded, k, 0.0), at(end, rounded, k + 1, 0.0), back(at(end, rounded, k + 1, 0.0)), back(at(end, rounded, k, 0.0))], side);
                        }
                    }
                }
            }
            if out.idx.len() > first {
                out.draws.push((first as u32, (out.idx.len() - first) as u32, base as i32, inst));
            }
        }
        self.cells = cells;
        self.floors = floors.into_inner();
        self.fades = fades.into_inner();
        self.whites = whites.into_inner();
        self.mesh_ms = began.elapsed().as_secs_f32() * 1000.0;
        out
    }
}

// ------------------------------------------------------------ the thread

struct Shared {
    cam: Option<DVec3>,
    edits: Vec<Op>,
    reset: bool,
    mesh: Option<FlowMesh>,
    started: bool,
}
static SHARED: Mutex<Shared> = Mutex::new(Shared { cam: None, edits: Vec::new(), reset: false, mesh: None, started: false });
/// Ticks to do at once, without waiting for the clock (`run`).
static AHEAD: AtomicUsize = AtomicUsize::new(0);

/// Tells the water where the camera is; the first call starts it.
/// `ring` is the ring whose cells are the water's.
pub fn camera(cam: DVec3, ops: &Arc<RwLock<OpLog>>, ring: u32) {
    let mut sh = SHARED.lock().unwrap();
    sh.cam = Some(cam);
    if sh.started || t::scene() != t::Scene::World {
        return;
    }
    sh.started = true;
    let ops = ops.clone();
    std::thread::Builder::new()
        .name("water".into())
        .spawn(move || {
            let mut sim = Sim::new(ops);
            let log = std::env::var("KARST_WATER_LOG").is_ok();
            let mut n = 0u64;
            loop {
                let began = std::time::Instant::now();
                let (cam, edits, reset) = {
                    let mut sh = SHARED.lock().unwrap();
                    (sh.cam, std::mem::take(&mut sh.edits), std::mem::take(&mut sh.reset))
                };
                if let Some(cam) = cam {
                    sim.camera(cam);
                }
                if reset {
                    sim.reset();
                }
                for op in &edits {
                    sim.edited(op);
                }
                sim.tick();
                n += 1;
                let ahead = AHEAD.load(Ordering::SeqCst);
                if ahead <= 1 && (ahead == 1 || n.is_multiple_of(24)) {
                    let mesh = sim.mesh(ring);
                    SHARED.lock().unwrap().mesh = Some(mesh);
                }
                if log && (n.is_multiple_of(120) || ahead == 1) {
                    let (mut moving, mut shown, mut src, mut sum) = (0, 0, 0, 0.0);
                    for (k, c) in &sim.cells {
                        if sim.moving(unkey(*k)) {
                            moving += 1;
                            shown += (c.m >= SHOW) as u32;
                            src += (c.src > 0.0) as u32;
                            sum += c.m;
                        }
                    }
                    eprintln!("water: {} cells, {moving} moving ({shown} to draw, {src} spring, {sum:.0} cells of water), tick {:.2} ms, mesh {:.2} ms; so far {:.0} from springs, {:.0} from the edge, lost {:.0} dried, {:.0} to lakes, {:.0} over the edge", sim.cells(), sim.tick_ms, sim.mesh_ms, sim.tally[0], sim.tally[1], sim.tally[2], sim.tally[3], sim.tally[4]);
                }
                if ahead > 0 {
                    AHEAD.fetch_sub(1, Ordering::SeqCst);
                } else {
                    std::thread::sleep(std::time::Duration::from_secs_f32(1.0 / TICKS).saturating_sub(began.elapsed()));
                }
            }
        })
        .expect("start the water thread");
}

pub fn edited(op: Op) {
    SHARED.lock().unwrap().edits.push(op);
}

pub fn reloaded() {
    SHARED.lock().unwrap().reset = true;
}

/// The newest surface, if there is one the renderer has not had.
pub fn take_mesh() -> Option<FlowMesh> {
    SHARED.lock().unwrap().mesh.take()
}

/// Does `ticks` ticks at once and waits for them (for pictures made without a window).
pub fn run(ticks: usize) {
    if !SHARED.lock().unwrap().started || ticks == 0 {
        return;
    }
    AHEAD.store(ticks, Ordering::SeqCst);
    while AHEAD.load(Ordering::SeqCst) > 0 {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_come_back() {
        for v in [IVec3::new(0, 0, 0), IVec3::new(-3001, 517, 88_000), IVec3::new(123_456, 1, -654_321)] {
            assert_eq!(unkey(key(v)), v);
            assert_eq!(uncol(col(v.x, v.z)), (v.x, v.z));
        }
    }

    /// The brook by the house, left to itself for a while: it neither dries
    /// up nor floods, and no water is inside rock.
    #[test]
    fn the_brook_keeps_running() {
        let mut sim = Sim::new(Arc::new(RwLock::new(OpLog::default())));
        sim.camera(DVec3::new(700.0, 10_000.0, 37_100.0));
        let water = |sim: &Sim| sim.cells.values().map(|c| c.m).sum::<f32>();
        let before = water(&sim);
        assert!(before > 1000.0, "no brook: {before} cells of water");
        for _ in 0..600 {
            sim.tick();
        }
        // (It spreads into a thin film over three times as many cells, but it is the same water:
        // 5560 cells of it to begin with, 6070 after 600 ticks, 6770 after 2400.)
        let after = water(&sim);
        assert!(after > before * 0.5 && after < before * 1.5, "{before} cells of water became {after}");
        let keys: Vec<u64> = sim.cells.keys().copied().collect();
        for k in keys {
            assert!(!sim.solid(unkey(k)), "water in rock at {:?}", unkey(k));
        }
        assert!(!sim.mesh(1).draws.is_empty());
    }

    /// A pit dug beside the water and opened to it fills.
    #[test]
    fn a_hole_dug_under_the_water_fills() {
        let ops = Arc::new(RwLock::new(OpLog::default()));
        let mut sim = Sim::new(ops.clone());
        sim.camera(DVec3::new(700.0, 10_000.0, 37_100.0));
        for _ in 0..200 {
            sim.tick();
        }
        // Under the deepest water there is.
        let v = sim.cells.iter().filter(|(k, c)| c.m > 0.9 && sim.moving(unkey(**k)) && c.src == 0.0).map(|(k, _)| unkey(*k)).min_by_key(|v| v.y).expect("a full cell");
        let op = Op { c: v * S + IVec3::new(S / 2, -40, S / 2), r: 40.0, mat: t::AIR, shape: chunk::SPHERE };
        ops.write().unwrap().push(op);
        sim.edited(&op);
        for _ in 0..1200 {
            sim.tick();
        }
        let bottom = v - IVec3::Y * 3;
        assert!(!sim.solid(bottom), "the hole was not dug");
        assert!(sim.mass(bottom) > 0.9, "the hole holds {} at its bottom", sim.mass(bottom));
    }
}
