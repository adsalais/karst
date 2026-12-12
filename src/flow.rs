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
//! boulders, trunks and every edit (`chunk_mask`).
//!
//! It is local. Only the chunk columns within `ACTIVE` chunks of the camera
//! are simulated. Out to `FAR` the generated rivers (water.rs) stand as
//! they were generated, and that standing water is what feeds the moving
//! part at its upper edge; water that leaves the moving part is gone. So is
//! water that reaches the lakes' level. A spring is cells that are always
//! full.
//!
//! It runs on a thread of its own, 240 ticks to a second, looking each
//! tick only at the cells that have something to do (see `Sim::wake`),
//! and ten times a second hands the renderer a picture of the water round
//! the camera: a volume of cells whose values say where the surface is
//! (see `Sim::volume`, and water_vol.wgsl, which draws it).

use crate::chunk::{self, Mask, Op};
use crate::edits::OpLog;
use crate::terrain as t;
use glam::{DVec3, IVec3, Vec3};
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
/// Less than this is not passed on at all (a hundredth of a millimetre of water over a cell):
/// or water at rest would go on evening itself out for ever in amounts that mean nothing,
/// and no cell would ever have nothing to do (see `Sim::wake`).
const TRICKLE: f32 = 0.00005;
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
/// The share of a tick's flow that goes into a cell's slow average of it (`Cell::ax`): it
/// follows the flow over 360 ticks, a second and a half.
const SLOW: f32 = 1.0 / 360.0;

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
    /// A lake's cell (see `Sim::shore`): the amount it always holds (0: not one), and the lake's level, in cells.
    lake: f32,
    top: f32,
    /// Such a cell in one of the lake's own columns: under the lake's surface, which is drawn over it.
    under_lake: bool,
    /// What it passed on sideways lately, cells of water a tick (x, z): for the look of the surface.
    fx: f32,
    fz: f32,
    /// The same over a second and a half or so (see `SLOW`), and the tick it was last brought
    /// up to date in: what the cell sends on when it stands at the edge of what moves (see
    /// `tick`). Not `fx` and `fz`, which are the last few ticks: a cell left while a stream
    /// was still filling, draining or heaving would send that moment on for good.
    ax: f32,
    az: f32,
    avg_at: u32,
    /// For drawing (see `Sim::volume`): the amount as it is shown, which follows `m` over about a
    /// third of a second, and whether the cell is drawn at all.
    seen: f32,
    vis: bool,
    /// How far it has come into view, 0 to 1: a cell that begins to be drawn rises
    /// out of the ground (or out of the water under it) over a second and a half, and
    /// one that ceases sinks back as slowly. Popping in and out, it flickered.
    grow: f32,
    /// Its amount when its neighbours were last woken for it, and the tick it is next looked at in (see `Sim::wake`).
    /// Is it in a chunk column where water moves (`Sim::cols`)?
    runs: bool,
    last: f32,
    woke: u32,
    /// The tick it was last looked at in.
    done: u32,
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

/// No cell (in place of one's number: see `Cells`).
const NONE: u32 = u32::MAX;

/// A cell as it is kept: with the place it is at, and the numbers of the six cells next to it (`DIRS`; `NONE`: no cell there).
struct Held {
    cell: Cell,
    key: u64,
    near: [u32; 6],
}

/// The cells that hold water, by place.
///
/// They were the values of one table by place, and a cell that is looked at
/// asks for its six neighbours, some of them several times, and adds to them:
/// seventeen searches of the table for each cell, each tick. Now the cells are
/// kept in a row and each has the numbers of its neighbours in it, which are
/// set when a cell comes or goes (rarely, next to how often they are used).
/// The table still says where each cell is, for whoever comes with a place,
/// and it is still gone through in its own order, so that nothing is done in
/// another order than it was.
///
/// By the brook (14 000 cells looked at each tick) a tick takes 1.45 ms
/// instead of 1.9 ms, 240 times a second, and every cell and every picture
/// is what it was to the last bit after 2880 ticks along the brook. Keeping
/// the cells in the order of their places as well, and going through them
/// in it, was tried and gains nothing more (1.44 to 1.51 ms): what is left
/// of a tick is its sums, not the looking up.
#[derive(Default)]
struct Cells {
    at: Map<u32>,
    held: Vec<Held>,
    free: Vec<u32>,
}

impl Cells {
    fn len(&self) -> usize {
        self.at.len()
    }
    /// The number of the cell at a place.
    fn slot(&self, k: u64) -> u32 {
        self.at.get(&k).copied().unwrap_or(NONE)
    }
    /// The cell with this number, if it is a cell's.
    fn cell(&self, s: u32) -> Option<&Cell> {
        (s != NONE).then(|| &self.held[s as usize].cell)
    }
    fn get(&self, k: &u64) -> Option<&Cell> {
        self.at.get(k).map(|&s| &self.held[s as usize].cell)
    }
    fn get_mut(&mut self, k: &u64) -> Option<&mut Cell> {
        self.at.get(k).map(|&s| &mut self.held[s as usize].cell)
    }
    fn insert(&mut self, k: u64, cell: Cell) {
        if let Some(&s) = self.at.get(&k) {
            self.held[s as usize].cell = cell;
            return;
        }
        let v = unkey(k);
        let near: [u32; 6] = std::array::from_fn(|n| self.slot(key(v + DIRS[n])));
        let held = Held { cell, key: k, near };
        let s = match self.free.pop() {
            Some(s) => {
                self.held[s as usize] = held;
                s
            }
            None => {
                self.held.push(held);
                self.held.len() as u32 - 1
            }
        };
        // (`DIRS` come in pairs of opposites: n ^ 1 is the way back.)
        for (n, &o) in near.iter().enumerate().filter(|(_, o)| **o != NONE) {
            self.held[o as usize].near[n ^ 1] = s;
        }
        self.at.insert(k, s);
    }
    /// Takes a cell out of the row (not out of the table): its neighbours no longer have it.
    fn unlink(held: &mut [Held], free: &mut Vec<u32>, s: u32) {
        let near = std::mem::replace(&mut held[s as usize].near, [NONE; 6]);
        for (n, &o) in near.iter().enumerate().filter(|(_, o)| **o != NONE) {
            held[o as usize].near[n ^ 1] = NONE;
        }
        // (No place has this key: whoever kept the number finds the cell is no longer the one meant.)
        held[s as usize].key = u64::MAX;
        free.push(s);
    }
    fn remove(&mut self, k: &u64) {
        if let Some(s) = self.at.remove(k) {
            Self::unlink(&mut self.held, &mut self.free, s);
        }
    }
    fn retain(&mut self, mut keep: impl FnMut(&u64, &mut Cell) -> bool) {
        let (held, free) = (&mut self.held, &mut self.free);
        self.at.retain(|k, s| {
            let stays = keep(k, &mut held[*s as usize].cell);
            if !stays {
                Self::unlink(held, free, *s);
            }
            stays
        });
    }
    fn clear(&mut self) {
        self.at.clear();
        self.held.clear();
        self.free.clear();
    }
    fn iter(&self) -> impl Iterator<Item = (&u64, &Cell)> {
        self.at.iter().map(|(k, &s)| (k, &self.held[s as usize].cell))
    }
    fn keys(&self) -> impl Iterator<Item = &u64> {
        self.at.keys()
    }
    #[cfg(test)]
    fn values(&self) -> impl Iterator<Item = &Cell> {
        self.at.values().map(|&s| &self.held[s as usize].cell)
    }
    /// Every cell, to change it (in the table's order).
    fn each_mut(&mut self, mut f: impl FnMut(u64, &mut Cell)) {
        for (&k, &s) in &self.at {
            f(k, &mut self.held[s as usize].cell);
        }
    }
}

impl std::ops::Index<&u64> for Cells {
    type Output = Cell;
    fn index(&self, k: &u64) -> &Cell {
        &self.held[self.at[k] as usize].cell
    }
}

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

/// What the renderer draws (water_vol.wgsl): a volume of cells round the camera, and
/// a box for each cell of it that holds a piece of the water's surface.
/// (The two pictures are shared with the simulation, which keeps them to steady the next ones.)
#[derive(Default)]
pub struct Volume {
    /// How full each cell of the volume is (0 to 255), x first, then y, then z.
    pub fill: Arc<Vec<u8>>,
    /// For each 2 x 2 x 2 cells: the water's velocity (x, z; 128 is none), how white, how much a fall.
    pub kind: Arc<Vec<u8>>,
    /// The boxes to draw: the middle of each, in cells from the volume's corner.
    pub boxes: Vec<[f32; 4]>,
    /// The volume's corner, in cells of the world.
    pub origin: IVec3,
    /// The rows (y) and the slices (z) of the volume outside of which there is no water:
    /// from, to. Only those are sent to the graphics card (see `Renderer::set_volume`).
    pub used: [[i32; 2]; 2],
}

/// The volume's size, cells: 82 m by 20 m by 82 m round the camera.
/// (It was 41 m across: a fall came into being 20 m ahead of whoever walked up to it. At
/// 82 m working it out takes 17 ms and not 6.5, ten times a second, on the water's own
/// thread, and it is 50 MB and not 12.6, of which only the part that holds water is sent
/// to the graphics card.)
pub const VOL: [i32; 3] = [512, 128, 512];

pub struct Sim {
    ops: Arc<RwLock<OpLog>>,
    cells: Cells,
    /// The cells to look at in the next tick (see `wake`), and the number of the tick that was last done.
    awake: Vec<u64>,
    now: u32,
    /// The chunk columns that hold water: do they move?
    cols: Map<bool>,
    masks: HashMap<IVec3, Solid>,
    /// How far each fall has come into view (by the cell it leaves and the side), 0 to 1: see `volume`.
    fades: HashMap<(u64, usize), f32>,
    /// How white the water was drawn in each column last time: see `volume`.
    whites: Map<f32>,
    /// The volume as it was last given for drawing (its corner, how full, what like), and the
    /// cells a box is drawn round with how many more pictures each is kept for.
    shown: Option<(IVec3, [Picture; 2])>,
    /// The two pictures before those, to be written over once the renderer is done with them.
    spare: Option<[Picture; 2]>,
    boxed: Map<u8>,
    /// What `geo` found for a cell: open sides, and the sides towards the nearest drop << 8.
    geos: Map<u16>,
    /// The cell the camera is in.
    eye: IVec3,
    tiles: HashMap<(i32, i32), t::Tile>,
    centre: Option<(i32, i32)>,
    /// The level of the highest lake that has been opened by digging, in cells (see `shore`); none: no lake is open.
    opened: Option<f32>,
    /// The cells a lake has gone on into (see `shore`), with the lake's level, in cells.
    flooded: Map<f32>,
    /// Cells that joined a lake in this tick, to be made its own at the tick's end.
    joined: Vec<(u64, f32)>,
    /// Cells in a lake's top row that are full and about to be the lake's: when, and its level.
    pending: Map<(u32, f32)>,
    /// Is this the water that is drawn? Then the lake's surface is told where the lake has gone (`FLOOD`).
    public: bool,
    /// How long the last tick and the last volume took, ms.
    pub tick_ms: f32,
    /// How many cells the last tick looked at.
    pub looked: usize,
    /// Ticks since the volume was last made.
    since: u32,
    /// Water (cells of it) since the start: from springs, from standing water at the edge,
    /// and lost: dried up, into a lake, over the edge of what moves.
    pub tally: [f32; 5],
    pub volume_ms: f32,
}

/// What a cell in row y of a lake that stands at `top` (in cells) holds: one cell's worth (less
/// in the lake's top row, if its level is not a whole cell), and a fiftieth more for each
/// cell of water over it, as standing water does (see `stable`).
fn lake_holds(top: f32, y: i32) -> f32 {
    (top - y as f32).min(1.0) + (top.ceil() - 1.0 - y as f32) * SQUEEZE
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
        Sim { ops, cells: Cells::default(), awake: Vec::new(), now: 0, cols: Map::default(), masks: HashMap::new(), fades: HashMap::new(), whites: Map::default(), shown: None, spare: None, boxed: Map::default(), eye: IVec3::ZERO, geos: Map::default(), tiles: HashMap::new(), centre: None, opened: None, flooded: Map::default(), joined: Vec::new(), pending: Map::default(), public: false, tick_ms: 0.0, looked: 0, since: 24, tally: [0.0; 5], volume_ms: 0.0 }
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
                Mask::Mixed(cols) => Solid::Some(cols),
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

    /// How high the lake stands over a column, in cells, if the column is a lake's (`t::lake_level`).
    fn lake_over(&mut self, x: i32, z: i32) -> Option<f32> {
        let (cx, cz) = (x >> 6, z >> 6);
        let tile = self.tiles.entry((cx, cz)).or_insert_with(|| t::column_tile(L, cx, cz));
        t::lake_level(tile.h[(x - (cx << 6) + 1) as usize + (z - (cz << 6) + 1) as usize * t::PAD]).map(|w| w / S as f32)
    }

    /// Is this cell a lake's: under the surface of the lake of its column, and not under the
    /// bed that was made for it? (Rock or not: a boulder in the lake.)
    ///
    /// A lake is not cells of water like a stream: it is the open cells of
    /// its columns from its bed up to its level, all of them full, always.
    /// What is dug under the bed is not the lake's: a gallery that passes
    /// under a lake is dry, until it is opened to the lake and fills like
    /// any hole (see `shore`). (When every open cell of the column was the
    /// lake's, such a gallery was a source of water all along.) Water that
    /// comes into one is the lake's and is gone (see `tick`); it does not
    /// raise the lake. And the lake cannot be drained: where a hole is
    /// opened to it, it gives without end (see `shore`).
    /// (It used to be every cell below one height, the lakes': water that
    /// ran lower than that anywhere, down a shaft or into a cave, was gone.)
    fn in_lake(&mut self, v: IVec3) -> bool {
        self.lake_top(v).is_some()
    }

    /// The level (in cells) of the lake a cell is in, if it is in one: as the lake was made, or where it has gone since.
    fn lake_top(&mut self, v: IVec3) -> Option<f32> {
        self.flooded.get(&key(v)).copied().or_else(|| self.made_lake(v))
    }

    /// The same for a lake as it was made only.
    fn made_lake(&mut self, v: IVec3) -> Option<f32> {
        let (cx, cz) = (v.x >> 6, v.z >> 6);
        let tile = self.tiles.entry((cx, cz)).or_insert_with(|| t::column_tile(L, cx, cz));
        let bed = tile.h[(v.x - (cx << 6) + 1) as usize + (v.z - (cz << 6) + 1) as usize * t::PAD];
        t::lake_level(bed).filter(|top| ((v.y * S) as f32) < *top && ((v.y + 1) * S) as f32 > bed).map(|top| top / S as f32)
    }

    /// Tells the lake's drawn surface that the lake is, or is no longer, in a cell of its top row.
    fn publish(&self, v: IVec3, top: f32, on: bool) {
        if self.public && v.y == top.ceil() as i32 - 1 {
            let mut f = FLOOD.write().unwrap();
            if if on { f.tops.insert(col(v.x, v.z)) } else { f.tops.remove(&col(v.x, v.z)) } {
                let b = f.changed.get_or_insert([v.x, v.z, v.x, v.z]);
                *b = [b[0].min(v.x), b[1].min(v.z), b[2].max(v.x), b[3].max(v.z)];
            }
        }
    }

    /// A cell of water becomes a lake's own (see `shore`).
    fn join(&mut self, k: u64, top: f32) {
        let v = unkey(k);
        self.flooded.insert(k, top);
        self.cells.remove(&k);
        self.publish(v, top, true);
        self.shore(v - 1, v + 1);
    }

    /// After something was built: the cells a lake had gone on into that are
    /// rock now are no lake's, and neither are those no longer joined to a
    /// lake as it was made (through others of them). These are water again,
    /// a pool that can be drained.
    fn cut_off(&mut self) {
        let keys: Vec<u64> = self.flooded.keys().copied().collect();
        let mut reached: Map<()> = Map::default();
        let mut front = Vec::new();
        for &k in &keys {
            let v = unkey(k);
            if self.solid(v) {
                let top = self.flooded.remove(&k).unwrap();
                self.publish(v, top, false);
            } else if (0..6).any(|n| self.made_lake(v + DIRS[n]).is_some() && !self.solid(v + DIRS[n])) {
                reached.insert(k, ());
                front.push(v);
            }
        }
        while let Some(v) = front.pop() {
            for d in DIRS {
                let k = key(v + d);
                if self.flooded.contains_key(&k) && reached.insert(k, ()).is_none() {
                    front.push(v + d);
                }
            }
        }
        for k in keys {
            if reached.contains_key(&k) {
                continue;
            }
            let Some(top) = self.flooded.remove(&k) else { continue };
            let v = unkey(k);
            self.publish(v, top, false);
            self.cells.remove(&k);
            if self.moving(v) {
                let (open, dirs) = self.geo(v);
                let m = (top - v.y as f32).min(1.0);
                self.cells.insert(k, Cell { m, open, dirs, src: 0.0, lake: 0.0, top: 0.0, under_lake: false, fx: 0.0, fz: 0.0, ax: 0.0, az: 0.0, avg_at: self.now, seen: 0.0, vis: false, grow: 0.0, runs: true, last: -1.0, woke: self.now + 1, done: 0 });
                self.wake(k);
            }
        }
    }
    /// Where a lake is open to what is not the lake, the lake's cells there
    /// are made cells of water: in the box of cells `lo` to `hi`, each open
    /// cell of a lake with an open cell beside it that is no lake's (so one
    /// that was dug: beside a lake the ground stands higher than the water).
    ///
    /// Such a cell holds what a cell at its depth holds in standing water
    /// (`lake_holds`), whatever it gives: a source that stops giving only
    /// when what is beside it is as full. What comes back into it is the
    /// lake's.
    ///
    /// And the lake goes on into the hole: a cell of water beside a lake's
    /// cell, under the lake's level and full, is the lake's own from then
    /// on (`flooded`), like the cells the lake was made of: no cell of
    /// water any more, unless it is open to what is not the lake, and then a
    /// source like the first. So the water does not have to be pushed
    /// through the hole from the opening, cell to cell (a shaft joined to
    /// the lake's bed by 10 m of tunnel took 100 s to fill that way): it
    /// rises in the far arm of a U as fast as it runs in, up to the lake's
    /// level. And a hole that has filled is lake: nothing of it is looked at
    /// or drawn as running water, the lake's surface is drawn over it
    /// (`FLOOD`, chunk::water_mesh), from any distance.
    /// (The cells stayed cells of water at first, sources all of them, and
    /// all drawn: a hole 8 m wide dug at the shore was some 30 000 boxes of
    /// water drawn one behind the other, 9 to 11 ms of a frame, with the
    /// curtain of a fall hanging under its surface where it met the lake.)
    ///
    /// A cell in the lake's top row is the water's surface, drawn as running
    /// water until the lake's surface is drawn there: it joins a second and
    /// a half after the lake's surface was told of it (`pending`).
    ///
    /// When something is built, the cells the lake went on into that it has
    /// cut off from the lake are water again (`cut_off`).
    fn shore(&mut self, lo: IVec3, hi: IVec3) {
        for z in lo.z..=hi.z {
            for x in lo.x..=hi.x {
                if !self.cols.contains_key(&col(x >> 6, z >> 6)) {
                    continue;
                }
                for y in lo.y..=hi.y {
                    let v = IVec3::new(x, y, z);
                    let k = key(v);
                    let Some(top) = self.lake_top(v) else { continue };
                    let was = self.cells.get(&k).is_some_and(|c| c.under_lake);
                    // (To the sides, under it: a hole dug in the lake's bed; or over it, under the lake's
                    // level: where the lake is going up a shaft.)
                    let open_to_land = !self.solid(v)
                        && (0..6).any(|n| {
                            let o = v + DIRS[n];
                            (o.y as f32) < top && !self.solid(o) && !self.in_lake(o)
                        });
                    if !open_to_land {
                        if was {
                            self.cells.remove(&k);
                        }
                        continue;
                    }
                    // (Towards the rest of the lake it is shut: the lake is not moved about.)
                    let (mut open, dirs) = self.geo(v);
                    for n in 0..6 {
                        if self.in_lake(v + DIRS[n]) {
                            open &= !(1 << n);
                        }
                    }
                    // (Nor does it run towards a drop that lies that way.)
                    let dirs = dirs & open;
                    let m = lake_holds(top, y);
                    let runs = self.moving(v);
                    self.opened = Some(self.opened.map_or(top, |o| o.max(top)));
                    match self.cells.get_mut(&k) {
                        // (One that is drawn stays as it is drawn.)
                        Some(c) if was => (c.m, c.open, c.dirs, c.lake, c.top, c.last) = (m, open, dirs, m, top, -1.0),
                        _ => self.cells.insert(k, Cell { m, open, dirs, src: 0.0, lake: m, top, under_lake: true, fx: 0.0, fz: 0.0, ax: 0.0, az: 0.0, avg_at: self.now, seen: 0.0, vis: false, grow: 0.0, runs, last: -1.0, woke: 0, done: 0 }),
                    }
                    self.wake(k);
                }
            }
        }
    }

    fn moving(&self, v: IVec3) -> bool {
        self.cols.get(&col(v.x >> 6, v.z >> 6)).copied().unwrap_or(false)
    }

    /// The water in a cell, if the cell is where water moves (one look where `moving` and `mass` are two).
    /// (`s`: the cell's number, as its neighbour has it.)
    fn there(&self, s: u32, v: IVec3) -> Option<f32> {
        match self.cells.cell(s) {
            Some(c) => c.runs.then_some(c.m),
            None => self.moving(v).then_some(0.0),
        }
    }

    /// The water in the cell on side n of a moving cell, for what that cell may send there
    /// sideways. Nothing where no water moves (what goes there is gone). None if nothing is
    /// to be sent there: past the edge of what moves, where standing water sends its own
    /// flow in this way (see `tick`), in that cell or within `BANK` columns of it along the
    /// edge, and up to four rows over it. There the edge is a bank: beyond it the water
    /// stands as high as here, and what comes in must not go back out beside where it came.
    /// (Looking at the one cell only, 0.24 cells a tick went back out of the 0.36 sent in:
    /// the water piled up beside the edge and left one row higher, one to three columns to
    /// the side, where nothing stands.)
    /// (`s`: the number of the cell at q, as its neighbour has it.)
    fn beside(&self, s: u32, q: IVec3, n: usize) -> Option<f32> {
        const BANK: i32 = 4;
        match self.cells.cell(s) {
            Some(c) if c.runs => return Some(c.m),
            None if self.moving(q) => return Some(0.0),
            _ => {}
        }
        // (Along the edge: across the way the water would go.)
        let along = IVec3::new(DIRS[n].z.abs(), 0, DIRS[n].x.abs());
        let sends = |p: IVec3| self.cells.get(&key(p)).is_some_and(|c| !c.runs && -(c.ax * DIRS[n].x as f32 + c.az * DIRS[n].z as f32) > TRICKLE);
        if (-BANK..=BANK).any(|i| (-4..=1).any(|y| sends(q + along * i + IVec3::Y * y))) { None } else { Some(0.0) }
    }

    /// The water in the cell with this number (none if it is no cell's).
    fn mass(&self, s: u32) -> f32 {
        self.cells.cell(s).map_or(0.0, |c| c.m)
    }

    /// The camera is here (cm): chunk columns that come within reach get
    /// the generated rivers' water, those that leave lose theirs.
    pub fn camera(&mut self, cam: DVec3) {
        self.eye = (cam / S as f64).floor().as_ivec3();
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
        self.tiles.retain(|k, _| within(k, FAR + 1));
        for cz in c.1 - FAR..=c.1 + FAR {
            for cx in c.0 - FAR..=c.0 + FAR {
                if !self.cols.contains_key(&col(cx, cz)) {
                    self.fill(cx, cz);
                }
                self.cols.insert(col(cx, cz), within(&(cx, cz), ACTIVE));
            }
        }
        // (Which water moves has changed: every cell looks again.)
        self.wake_all();
    }

    /// The generated rivers' water in one chunk column: every cell between
    /// a river's bed and its surface that is not solid.
    fn fill(&mut self, cx: i32, cz: i32) {
        let side = t::CHUNK * S;
        // Where a lake was opened by digging, earlier: its cells there (see `shore`).
        let (lo, hi) = (IVec3::new(cx * side, 0, cz * side), IVec3::new((cx + 1) * side, i32::MAX / 2, (cz + 1) * side));
        let dug = self.ops.read().unwrap().query(lo, hi);
        if !dug.is_empty() {
            self.cols.entry(col(cx, cz)).or_insert(false);
            for op in dug {
                let r = IVec3::splat(op.r.ceil() as i32 + 2 * S);
                let (a, b) = ((op.c - r).max(lo).div_euclid(IVec3::splat(S)), (op.c + r).min(hi - 1).div_euclid(IVec3::splat(S)));
                self.shore(a, b);
            }
        }
        if !crate::water::near_box(cx * side, cz * side, (cx + 1) * side, (cz + 1) * side) {
            return;
        }
        for j in 0..t::CHUNK {
            for i in 0..t::CHUNK {
                let (x, z) = (cx * t::CHUNK + i, cz * t::CHUNK + j);
                let Some(a) = crate::water::at((x * S + S / 2) as f64, (z * S + S / 2) as f64).filter(|a| a.r < a.half) else { continue };
                let top = a.top / S as f32;
                // (Where the river has come down to its lake, the lake is the water.)
                if self.lake_over(x, z).is_some_and(|lake| top <= lake + 1.0) {
                    continue;
                }
                let mut lowest = true;
                for y in (a.bed as i32).div_euclid(S) - 1..=top.floor() as i32 {
                    let v = IVec3::new(x, y, z);
                    let m = (top - y as f32).clamp(0.0, 1.0);
                    if m > MIN && !self.in_lake(v) && !self.solid(v) {
                        let (open, dirs) = self.geo(v);
                        // A spring is the lowest cell of each column of the river's first stretch.
                        let src = if a.k == 0 && lowest { SPRING } else { 0.0 };
                        lowest = false;
                        // Its slow average of flow starts as what the river has there (its speed along its
                        // course, times the water in the cell; cells of water a tick): what standing water
                        // at the edge of what moves sends on (see `tick`) until the cell has run a while
                        // and has its own.
                        let per = a.speed / (S as f32 * TICKS) * m;
                        self.cells.insert(key(v), Cell { m, open, dirs, src, lake: 0.0, top: 0.0, under_lake: false, fx: 0.0, fz: 0.0, ax: a.dir.0 * per, az: a.dir.1 * per, avg_at: self.now, seen: m, vis: true, grow: 1.0, runs: false, last: -1.0, woke: 0, done: 0 });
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
        let near: Vec<u64> = self.cells.keys().copied().filter(|k| { let v = unkey(*k); v.cmpge(lo).all() && v.cmple(hi).all() }).collect();
        for k in near {
            let v = unkey(k);
            if self.solid(v) {
                self.cells.remove(&k);
            } else if self.cells[&k].under_lake {
                // (A lake's cell keeps the sides it is shut on; `shore`, below, looks at those the edit may have changed.)
                self.wake(k);
            } else {
                let (open, dirs) = self.geo(v);
                let c = self.cells.get_mut(&k).unwrap();
                (c.open, c.dirs) = (open, dirs);
                self.wake(k);
            }
        }
        if op.mat != t::AIR && !self.flooded.is_empty() {
            self.cut_off();
        }
        // Was a lake opened, or shut again? (See `shore`.)
        let r = IVec3::splat(op.r.ceil() as i32 + 2 * S);
        self.shore((op.c - r).div_euclid(IVec3::splat(S)), (op.c + r).div_euclid(IVec3::splat(S)));
    }

    /// Every edit may have changed (a save was loaded): the water starts again from the generated rivers.
    pub fn reset(&mut self) {
        self.cells.clear();
        self.awake.clear();
        self.cols.clear();
        self.masks.clear();
        self.geos.clear();
        for (k, top) in std::mem::take(&mut self.flooded) {
            self.publish(unkey(k), top, false);
        }
        for (k, (_, top)) in std::mem::take(&mut self.pending) {
            self.publish(unkey(k), top, false);
        }
        let c = self.centre.take();
        if let Some(c) = c {
            self.camera(DVec3::new(((c.0 << 6) * S) as f64, 0.0, ((c.1 << 6) * S) as f64));
        }
    }

    /// Has a cell looked at again in the next tick.
    ///
    /// Most cells have nothing to do most of the time: the film a stream left on a
    /// bank, the inside of a pool, the standing water beyond what moves. A cell that
    /// passed nothing on, with neighbours whose amounts have not changed, would pass
    /// nothing on the next tick either, so it is left alone (asleep) until one of them
    /// changes: whatever gives it water wakes it, and a cell whose amount has changed
    /// since its neighbours were last told wakes all six. (A cell in a steady stream
    /// passes water on every tick and so never sleeps: asleep, what it is owed and what
    /// it owes would have to be remembered for it, which costs what looking at it does.)
    fn wake(&mut self, k: u64) {
        self.wake_cell(self.cells.slot(k));
    }

    /// The same for the cell with this number, if it is a cell's.
    fn wake_cell(&mut self, s: u32) {
        if s != NONE {
            let h = &mut self.cells.held[s as usize];
            if h.cell.woke != self.now + 1 {
                h.cell.woke = self.now + 1;
                self.awake.push(h.key);
            }
        }
    }

    /// Every cell looks again, and at whether it is where water moves.
    fn wake_all(&mut self) {
        self.awake.clear();
        for (k, &s) in &self.cells.at {
            let c = &mut self.cells.held[s as usize].cell;
            let v = unkey(*k);
            let runs = self.cols.get(&col(v.x >> 6, v.z >> 6)).copied().unwrap_or(false);
            if c.runs && !runs {
                // It stops moving: its slow average of flow is brought up to date (it may have
                // slept, passing nothing on), to be what it sends on from now.
                let slept = (self.now - c.avg_at).min(100_000) as i32;
                (c.ax, c.az) = (c.ax * (1.0 - SLOW).powi(slept), c.az * (1.0 - SLOW).powi(slept));
            }
            (c.runs, c.avg_at) = (runs, self.now);
            c.woke = self.now + 1;
            self.awake.push(*k);
        }
    }

    pub fn tick(&mut self) {
        self.since += 1;
        self.now += 1;
        let began = std::time::Instant::now();
        // Only the cells that are awake are looked at: see `wake`.
        let list = std::mem::take(&mut self.awake);
        // What each cell gains or loses.
        self.looked = 0;
        // (With the number of the cell that gains, as the one that gives has it: `NONE` if there is no cell there yet.)
        let mut gain: Vec<(u64, u32, f32)> = Vec::with_capacity(list.len() * 3);
        for &k in &list {
            // (Once: a cell that went and came back in one tick is in the list twice.)
            let s = self.cells.slot(k);
            if s == NONE {
                continue;
            }
            let Held { cell: c, near, .. } = &mut self.cells.held[s as usize];
            if c.done == self.now {
                continue;
            }
            let near = *near;
            c.done = self.now;
            self.looked += 1;
            // (Its neighbours go by its amount: when that has changed, they look again.)
            let changed = (c.m - c.last).abs() > TRICKLE * 4.0;
            if changed {
                c.last = c.m;
            }
            let c = *c;
            let v = unkey(k);
            // The lake goes on into a hole that was opened to it (see `shore`): a full cell under
            // the lake's level, beside one of the lake's, is the lake's.
            if c.lake == 0.0 && c.runs && self.opened.is_some_and(|top| (v.y as f32) < top) {
                let top = near.iter().filter_map(|&o| self.cells.cell(o)).filter(|o| o.lake > 0.0).map(|o| o.top).fold(0.0, f32::max);
                if (v.y as f32) < top && c.m >= 0.98 * (top - v.y as f32).min(1.0) {
                    if v.y < top.ceil() as i32 - 1 {
                        self.joined.push((k, top));
                    } else if !self.pending.contains_key(&k) {
                        self.pending.insert(k, (self.now + 360, top));
                        self.publish(v, top, true);
                    }
                }
            }
            if changed {
                for o in near {
                    self.wake_cell(o);
                }
            }
            if !c.runs {
                // Standing water at the edge of what moves sends on what last ran through it:
                // its flow over the last second and a half that it moved, or, if it never has, the generated river's
                // there (see `fill`). It is a source as long as it stands. So a river goes on
                // running where its spring is out of reach, at every place it comes into what
                // moves, and by the way the water last took (a diverted stream stays diverted).
                // (It used to give a fifth of the difference in level, like water spreading:
                // 0.016 cells a tick came into the brook 100 m below its spring, where the
                // spring gives 0.32, and the brook drained to a trickle in two minutes.)
                let mut fed = false;
                for n in 0..4 {
                    let q = v + DIRS[n];
                    let f = c.ax * DIRS[n].x as f32 + c.az * DIRS[n].z as f32;
                    let Some(there) = self.there(near[n], q).filter(|_| c.open >> n & 1 == 1) else { continue };
                    if f > TRICKLE {
                        self.tally[1] += f;
                        gain.push((key(q), near[n], f));
                        fed = true;
                    } else if f < -TRICKLE && there > 0.0 {
                        // Where the flow was the other way, out of what moves now, it takes that
                        // much. (A stream does not cross a line all one way: at its edges and in
                        // its pools some of it runs back. Sending on only what came in, 0.40 cells
                        // a tick came down a brook whose spring gives 0.24.)
                        let t = (-f).min(there * 0.5);
                        self.tally[4] += t;
                        gain.push((key(q), near[n], -t));
                        fed = true;
                    }
                }
                if fed {
                    self.wake_cell(s);
                }
                continue;
            }
            // A cell that has run dry goes, once it is no longer drawn (see `volume`).
            if c.m < MIN && c.grow <= 0.0 && c.src == 0.0 {
                self.tally[2] += c.m;
                self.cells.remove(&k);
                for o in near {
                    self.wake_cell(o);
                }
                continue;
            }
            let sent = gain.len();
            let mut rem = c.m;
            if c.open & DOWN != 0 {
                let below = self.mass(near[4]);
                let f = (stable(rem + below) - below).clamp(0.0, rem.min(1.0));
                // (Never less than a cell can hold into an empty one: it would be lost there.
                // Every edge of every wet patch leaked that way, a third of what the spring gave.)
                if f > if below > 0.0 { TRICKLE } else { FILM } {
                    gain.push((key(v - IVec3::Y), near[4], f));
                    rem -= f;
                }
            }
            let (mut fx, mut fz) = (0.0, 0.0);
            let mut pond = false;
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
                        let Some(there) = self.beside(near[n], q, n) else { continue };
                        if there > had + 0.05 {
                            continue;
                        }
                        let f = (had * share).min(1.0 - there).min(rem);
                        if f > if there > 0.0 { TRICKLE } else { FILM } {
                            gain.push((key(q), near[n], f));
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
                pond = c.open & DOWN != 0 && self.mass(near[4]) >= 0.9;
                let part = if pond { 9.0 } else { 5.0 };
                for n in 0..4 {
                    if went || c.open >> n & 1 == 0 {
                        continue;
                    }
                    let q = v + DIRS[n];
                    // (Past the edge of what moves the water is taken as gone.)
                    let Some(there) = self.beside(near[n], q, n) else { continue };
                    let f = ((had - there) / part).min(rem);
                    if f > if there > 0.0 { TRICKLE } else { FILM } {
                        gain.push((key(q), near[n], f));
                        rem -= f;
                        fx += f * DIRS[n].x as f32;
                        fz += f * DIRS[n].z as f32;
                    }
                    if !pond {
                        continue;
                    }
                    let (mut far, mut far_s) = (q, near[n]);
                    for _ in 1..FAR_SIDE {
                        if self.cells.cell(far_s).filter(|p| p.m >= 0.5 && p.open >> n & 1 == 1).is_none() {
                            break;
                        }
                        if !self.moving(far + DIRS[n]) {
                            break;
                        }
                        far += DIRS[n];
                        far_s = self.cells.held[far_s as usize].near[n];
                    }
                    if far != q {
                        let there = self.mass(far_s);
                        let f = ((had - there) / part).min(rem);
                        if f > if there > 0.0 { TRICKLE } else { FILM } {
                            gain.push((key(far), far_s, f));
                            rem -= f;
                            fx += f * DIRS[n].x as f32;
                            fz += f * DIRS[n].z as f32;
                        }
                    }
                }
            }
            if rem > 1.0 && c.open & UP != 0 {
                let above = self.mass(near[5]);
                let f = (rem - stable(rem + above)).clamp(0.0, rem.min(1.0));
                if f > TRICKLE {
                    gain.push((key(v + IVec3::Y), near[5], f));
                    rem -= f;
                }
            }
            // It stays awake if it passed anything on, or is the top of a pond (which looks
            // further than its neighbours), or a spring, or has not yet forgotten what it passed.
            let still = gain.len() == sent;
            // (A lake's cell loses nothing by giving: see `shore`.)
            if !still && c.lake == 0.0 {
                gain.push((k, s, rem - c.m));
            }
            // (By what is left after it has passed water on: by what it had before, a spring
            // rose only every other tick, full after one and emptied by the next.)
            if c.src > 0.0 && rem < 1.0 {
                self.tally[0] += c.src;
                gain.push((k, s, c.src));
            }
            let e = &mut self.cells.held[s as usize].cell;
            (e.fx, e.fz) = (e.fx * 0.9 + fx * 0.1, e.fz * 0.9 + fz * 0.1);
            // (The ticks it slept through, it passed nothing on.)
            let keep = if self.now - e.avg_at == 1 { 1.0 - SLOW } else { (1.0 - SLOW).powi((self.now - e.avg_at) as i32) };
            (e.ax, e.az, e.avg_at) = (e.ax * keep + fx * SLOW, e.az * keep + fz * SLOW, self.now);
            if still && e.fx.abs() + e.fz.abs() < 1e-6 {
                (e.fx, e.fz) = (0.0, 0.0);
                // (A lake's cell that gives nothing sleeps, top of a pond or not: its neighbours wake it.)
                if (!pond || c.lake > 0.0) && c.src == 0.0 {
                    continue;
                }
            }
            self.wake_cell(s);
        }
        let mut new: Map<f32> = Map::default();
        for (k, s, dm) in gain {
            // (The cell with that number, if it is still the cell at that place: it may have run dry
            // and gone since. Where there was none, there is none yet: they come below.)
            let there = if s != NONE && self.cells.held[s as usize].key == k { Some(&mut self.cells.held[s as usize].cell) } else { None };
            // (Standing water stays as it is: what is pushed at it has left what moves.
            // Added to it, it grew without end and would have burst out when it came to move.)
            match there {
                // (What comes into a lake is the lake's.)
                Some(c) if c.lake > 0.0 => self.tally[3] += dm.max(0.0),
                Some(c) if !c.runs => self.tally[4] += dm,
                Some(c) => {
                    c.m = (c.m + dm).max(0.0);
                    if c.woke != self.now + 1 {
                        c.woke = self.now + 1;
                        self.awake.push(k);
                    }
                }
                None => *new.entry(k).or_insert(0.0) += dm,
            }
        }
        // (Standing water took what was pushed at it above; it stays as it was.)
        for (k, m) in new {
            let v = unkey(k);
            // (Water that comes into a lake's cell is the lake's, and gone.)
            let lake = self.in_lake(v);
            self.tally[if lake { 3 } else if !self.moving(v) { 4 } else if m <= MIN { 2 } else { 0 }] += if !lake && self.moving(v) && m > MIN { 0.0 } else { m };
            if m > MIN && !lake && self.moving(v) {
                let (open, dirs) = self.geo(v);
                self.cells.insert(k, Cell { m, open, dirs, src: 0.0, lake: 0.0, top: 0.0, under_lake: false, fx: 0.0, fz: 0.0, ax: 0.0, az: 0.0, avg_at: self.now, seen: 0.0, vis: false, grow: 0.0, runs: true, last: -1.0, woke: self.now + 1, done: 0 });
                self.awake.push(k);
            }
        }
        for (k, top) in std::mem::take(&mut self.joined) {
            if self.cells.get(&k).is_some_and(|c| c.lake == 0.0) {
                self.join(k, top);
            }
        }
        if self.now % 24 == 0 && !self.pending.is_empty() {
            let due: Vec<(u64, f32)> = self.pending.iter().filter(|(_, (when, _))| *when <= self.now).map(|(k, (_, top))| (*k, *top)).collect();
            for (k, top) in due {
                self.pending.remove(&k);
                let v = unkey(k);
                let full = self.cells.get(&k).is_some_and(|c| c.lake == 0.0 && c.m >= 0.98 * (top - v.y as f32).min(1.0));
                if full && (0..6).any(|n| self.in_lake(v + DIRS[n])) {
                    self.join(k, top);
                } else {
                    self.publish(v, top, false);
                }
            }
        }
        self.tick_ms = began.elapsed().as_secs_f32() * 1000.0;
    }

    /// The water round the camera, to draw (water_vol.wgsl).
    ///
    /// - Every column of resting water (on rock, or on water) has a height:
    ///   its top cell's, steadied in time and evened out with the columns
    ///   round it. The volume holds, in the cells near that height, how far
    ///   under it each is: the shader finds the surface where that passes
    ///   nil. One column beyond the water the surface goes on, a little
    ///   lower: it is the drawn ground that cuts the water's edge, not the
    ///   squares of the cells.
    /// - Where the floor ends beside a column and water goes over, by more
    ///   than two cells, the cells from the lip down to the water or the
    ///   rock below hold a curtain: a fall. (The falling water itself is a
    ///   little in each cell on the way down, too little to draw.)
    /// - A second, coarser volume says what the water is like: its velocity,
    ///   how white, how much a fall.
    pub fn volume(&mut self) -> Volume {
        let began = std::time::Instant::now();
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
        // (How far something comes into view or goes out of it between two volumes: all the way in a second and a half.)
        let step = (self.since as f32 / 24.0 * 0.067).min(1.0);
        let fades = std::cell::RefCell::new(std::mem::take(&mut self.fades));
        // (The foam in a column follows what the surface there calls for over about half a second.
        // A pool under a fall heaves, and its foam, redone ten times a second, flickered.)
        let was_white = std::mem::take(&mut self.whites);
        let whiten = 1.0 - 0.8f32.powf(self.since as f32 / 24.0);
        let whites: std::cell::RefCell<Map<f32>> = Default::default();
        let settle = 1.0 - 0.6f32.powf(self.since as f32 / 24.0);
        self.since = 0;
        cells.each_mut(|k, c| {
            c.seen += (c.m - c.seen) * follow;
            let needs = if c.dirs != 0 { 0.012 } else { SHOW } * if c.vis { 0.5 } else { 1.0 };
            // A cell under a lake's own surface is not drawn, which is drawn over it; but for
            // those in the lake's top row. They are where the water of a hole dug at the
            // shore meets the lake, and with them the hole's surface goes on to the lake's.
            // (Without them it ended a column short, at open water with nothing under it:
            // a lip, and the foam of a fall was drawn along the old shore line, across the hole.)
            c.vis = c.seen >= needs && (!c.under_lake || unkey(k).y as f32 >= c.top - 1.0);
        });
        let filled: Vec<u64> = cells
            .iter()
            .filter(|(_, c)| !c.vis && c.open & DOWN == 0 && !c.under_lake)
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
        cells.each_mut(|_, c| c.grow = (c.grow + if c.vis { step } else { -step }).clamp(0.0, 1.0));
        // (A dry cell was kept while it was still drawn, sinking out of view; it is asleep, so it goes here.)
        cells.retain(|_, c| c.m >= MIN || c.grow > 0.0 || c.src > 0.0);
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
        for (&k, c) in cells.iter() {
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
        // The volume that is drawn: round the camera, its corner on a multiple of 8 cells.
        let size = IVec3::from_array(VOL);
        let origin = (self.eye - size / 2).div_euclid(IVec3::splat(8)) * 8;
        // (Worked out once for every cell that has a surface: it is asked for many times.
        // And only for the cells in the volume and up to 8 cells round it, which is as far as
        // anything below looks: the water moves out to 80 m from the camera, the volume is
        // 20 m of that, and all the rest was worked out ten times a second to be thrown away.)
        let mut tops: Map<f32> = Map::default();
        for (&k, c) in cells.iter() {
            let v = unkey(k);
            if (v - origin).cmplt(IVec3::splat(-8)).any() || (v - origin - size).cmpge(IVec3::splat(8)).any() {
                continue;
            }
            if shown(v).is_some() && shown(v + IVec3::Y).is_none() {
                tops.insert(k, v.y as f32 + level(v, c));
            }
        }
        let top = |v: IVec3| tops.get(&key(v)).copied();
        // The water's height in a column, if it has a surface within `rows` rows of row y.
        // (By column, the rows that have a surface, up to four: asked for by far the most often, and
        // row by row it took most of the time.)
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
            Some(tops[&key(IVec3::new(x, yy, z))])
        };
        // (Within one row: for whether the water goes on to the next column or falls there.)
        let surface = |x: i32, y: i32, z: i32| within(x, y, z, 1);
        // Does water go over the edge of cell v on side n?
        let lip_now = |sim: &mut Sim, v: IVec3, n: usize| {
            let Some(c) = cells.get(&key(v)) else { return false };
            let q = v + DIRS[n];
            // (Nor into a lake, whose cells are not cells of water: no fall where a hole's water meets it.)
            if top(v).is_none() || c.open >> n & 1 == 0 || surface(q.x, v.y, q.z).is_some() || sim.solid(q - IVec3::Y) || sim.in_lake(q) || sim.in_lake(q - IVec3::Y) {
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
                && !sim.in_lake(q)
                && !sim.in_lake(q - IVec3::Y)
        };
        // A fall comes into view over a second and a half and goes out of it as slowly
        // (its curtain thins out to nothing), like the cells: whether
        // water goes over a lip changes from one moment to the next where little does.
        {
            let mut kept = std::collections::HashSet::new();
            for &k in tops.keys() {
                let v = unkey(k);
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
        // ---- The volume: how full each cell near the camera is, and what the water there is like.
        let place = |p: IVec3| {
            let q = p - origin;
            (q.cmpge(IVec3::ZERO).all() && q.cmplt(size).all()).then(|| (q.x + size.x * (q.y + size.y * q.z)) as usize)
        };
        // Row by row (see `Picture`): which rows of each are written to is kept, `wet`.
        let [spare_fill, spare_kind] = self.spare.take().map_or([None, None], |s| s.map(Some));
        let (mut fill, mut wet_fill) = Picture::blank(spare_fill, size, &NO_FILL);
        let (mut kind, mut wet_kind) = Picture::blank(spare_kind, size / 2, &NO_KIND);
        // (A box is drawn for 12 more pictures of the water after the surface left it: the water
        // in it is still fading out, see `ease`.)
        let mut boxed = std::mem::take(&mut self.boxed);
        boxed.retain(|_, life| {
            *life = life.saturating_sub(if settle > 0.9 { 255 } else { 1 });
            *life > 0
        });
        // A column of water up to height h. Not "how full each cell is": half at the surface and
        // half a cell's worth more for each cell of depth (less for each cell above), so that read
        // between the cells the value passes one half at h exactly, and between two columns at a
        // height that goes evenly from one to the other. (With the share of each cell that is
        // filled, the surface read between the cells rose in an S from one cell to the next as the
        // water did evenly: a slope of water was terraces, one per 16 cm of height.)
        let mut column = |x: i32, z: i32, h: f32| {
            let top = h.floor() as i32;
            for y in top - 4..=top + 1 {
                if let Some(i) = place(IVec3::new(x, y, z)) {
                    fill[i] = fill[i].max(((0.5 + (h - (y as f32 + 0.5)) * 0.5).clamp(0.0, 1.0) * 255.0) as u8);
                    wet_fill[i / size.x as usize] = true;
                }
            }
        };
        // What the water is like at p: its velocity (if said), no less white than `white`, no less a fall than `fall`.
        // (A velocity said `true` is the water's own there; said `false` it is a neighbour's, lent
        // to a place that has none of its own.)
        let mut owned = vec![false; kind.len() / 4];
        let mut say = |p: IVec3, vel: Option<(f32, f32, bool)>, white: f32, fall: f32| {
            let Some(_) = place(p) else { return };
            let q = (p - origin) / 2;
            let i = ((q.x + size.x / 2 * (q.y + size.y / 2 * q.z)) * 4) as usize;
            wet_kind[i / 4 / (size.x / 2) as usize] = true;
            if let Some((vx, vz, own)) = vel.filter(|v| v.2 || !owned[i / 4]) {
                kind[i] = (128.0 + 127.0 * (vx / chunk::WATER_SPEED).clamp(-1.0, 1.0)) as u8;
                kind[i + 1] = (128.0 + 127.0 * (vz / chunk::WATER_SPEED).clamp(-1.0, 1.0)) as u8;
                owned[i / 4] |= own;
            }
            kind[i + 2] = kind[i + 2].max((white.clamp(0.0, 1.0) * 255.0) as u8);
            kind[i + 3] = kind[i + 3].max((fall.clamp(0.0, 1.0) * 255.0) as u8);
        };
        // A box to draw round a place where the surface is.
        let mut cube = |c: Vec3| {
            let at = c - origin.as_vec3();
            if at.cmpgt(Vec3::ONE).all() && at.cmplt(size.as_vec3() - 1.0).all() {
                boxed.insert(key(c.floor().as_ivec3()), 12u8);
            }
        };
        // The falls: from each lip, the cell beyond it and those under that one, down to what the
        // water lands on, hold a curtain of water (not full: read between the cells it is two thirds
        // of a cell thick), which the shader frays into strands. White at the lip and where it lands.
        let mut lipped: Map<f32> = Map::default();
        let mut landed: Vec<IVec3> = Vec::new();
        let mut curtains: Vec<(IVec3, f32)> = Vec::new();
        for &k in tops.keys() {
            let v = unkey(k);
            for n in 0..4 {
                if !lip(self, v, n) {
                    continue;
                }
                let fade = fades.borrow().get(&(k, n)).copied().unwrap_or(1.0);
                let q = v + DIRS[n];
                let mut hung = vec![(q, fade)];
                let mut land = None;
                for y in (v.y - 120..v.y).rev() {
                    let p = q.with_y(y);
                    if top(p).is_some() || self.solid(p) {
                        land = Some(p);
                        break;
                    }
                    hung.push((p, fade));
                }
                // (A step of one or two cells is no fall: the surface, evened out, slopes down
                // it already, and its foam is the stream's, which runs with the water. As
                // curtains, a rapid was a string of round white blobs, one per step.)
                // (Nor is its lip made white: on an even slope there is such a step every 16 cm
                // of height, each a line of cells across the stream, and the foam was even
                // white bars across it. The slope of the surface makes a rapid white.)
                if hung.len() <= 2 {
                    continue;
                }
                lipped.insert(k, 1.0);
                landed.extend(land);
                curtains.extend(hung);
            }
        }
        // The surface: each column's height is evened out with the eight round it (those that have a
        // surface within two rows): the cells' own heights are stairs on a slope.
        // The water's velocity, column by column: each cell's own is what went through it in
        // one tick over what it holds, which differs wildly from a cell to the next (one runs
        // at 80 cm/s beside one at 20). The foam and the ripples are carried by this velocity
        // (composite.wgsl): where it changes over 16 cm they are squeezed into bars across the
        // stream. So it is evened out over 5 x 5 columns (80 cm).
        // And with it the surface's slope there, which makes the water white: taken over six
        // columns (the cells' heights are stairs: over two, the slope was nil on each tread
        // and steep at each riser, and the foam was bars across the stream, one per stair),
        // and evened out like the velocity.
        let own_speed: Map<(f32, f32, f32, f32)> = tops.iter().map(|(&k, &own)| {
            let c = &cells[&k];
            let v = unkey(k);
            let per = S as f32 * TICKS / c.m.clamp(0.2, 1.0);
            let at = |i: i32, j: i32| within(v.x + i, v.y, v.z + j, 4).unwrap_or(own);
            (key(v.with_y(0)), (c.fx * per, c.fz * per, (at(3, 0) - at(-3, 0)) / 6.0, (at(0, 3) - at(0, -3)) / 6.0))
        }).collect();
        let mut beyond: Map<f32> = Map::default();
        let mut lent: Vec<(IVec3, f32, f32)> = Vec::new();
        for (&k, _) in &tops {
            let v = unkey(k);
            let (mut sum, mut weight) = (0.0, 0.0);
            for (i, j) in (-1..=1).flat_map(|j| (-1..=1).map(move |i| (i, j))) {
                if let Some(s) = within(v.x + i, v.y, v.z + j, 2) {
                    let w = [1.0, 2.0, 1.0][(i + 1) as usize] * [1.0, 2.0, 1.0][(j + 1) as usize];
                    (sum, weight) = (sum + s * w, weight + w);
                }
            }
            let h = sum / weight;
            column(v.x, v.z, h);
            cube(Vec3::new(v.x as f32 + 0.5, h, v.z as f32 + 0.5));
            // The water goes on one column beyond the last that holds any, 0.4 of a cell lower
            // (as water bends over an edge, and thins out on a shore): the smoothing shows more
            // water than there is, not less; the ground that is drawn cuts it where it stands higher.
            for (i, j) in (-1..=1).flat_map(|j| (-1..=1).map(move |i| (i, j))) {
                if within(v.x + i, v.y, v.z + j, 2).is_none() {
                    let low = h - 0.4;
                    let e = beyond.entry(key(IVec3::new(v.x + i, low.floor() as i32, v.z + j))).or_insert(low);
                    *e = e.max(low);
                }
            }
            // How white: by the slope of the (evened) surface where the water moves; all white at a
            // lip. Followed over half a second: redone ten times a second it flickered.
            let (mut vx, mut vz, mut n, mut sx, mut sz) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for (i, j) in (-2..=2).flat_map(|j| (-2..=2).map(move |i| (i, j))) {
                if let Some(o) = own_speed.get(&key(IVec3::new(v.x + i, 0, v.z + j))) {
                    (vx, vz, n, sx, sz) = (vx + o.0, vz + o.1, n + 1.0, sx + o.2, sz + o.3);
                }
            }
            let (vx, vz, sx, sz) = (vx / n, vz / n, sx / n, sz / n);
            // Which way it runs: down the surface's slope, wherever there is one (above 1 in
            // 100; all of it above 5 in 100), at the speed the cells say. The cells' own
            // direction is what went through each in a tick: side to side as often as
            // downstream in a thin sheet of water, and opposite on the two sides of a line down
            // the middle of a channel. The foam was drawn out across the stream by it.
            let slope = sx.hypot(sz);
            let speed = vx.hypot(vz).min(250.0);
            let turn = ((slope - 0.01) / 0.04).clamp(0.0, 1.0);
            let (vx, vz) = if slope > 0.0 && speed > 0.0 {
                let (dx, dz) = (vx / vx.hypot(vz) * (1.0 - turn) - sx / slope * turn, vz / vx.hypot(vz) * (1.0 - turn) - sz / slope * turn);
                let d = dx.hypot(dz).max(1e-3);
                (dx / d * speed, dz / d * speed)
            } else {
                (vx, vz)
            };
            let white = ((slope - 0.12) / 0.4).clamp(0.0, 1.0) * ((vx.hypot(vz) - 10.0) / 40.0).clamp(0.0, 1.0);
            let white = white.max(lipped.get(&k).copied().unwrap_or(0.0));
            let white = was_white.get(&k).map_or(white, |w| w + (white - w) * whiten);
            whites.borrow_mut().insert(k, white);
            let at = IVec3::new(v.x, h.floor() as i32, v.z);
            for y in -2..=2 {
                say(at + IVec3::Y * y, Some((vx, vz, true)), white, 0.0);
            }
            lent.push((at, vx, vz));
        }
        // The water's velocity is said two columns beyond the water too, and in the falls
        // beside it: read between the cells, the velocity at the water's edge was half the
        // water's and half the nothing beside it, and at the very edge nothing: the foam and
        // the ripples there had no direction to run in, and stood where they were, changing.
        for (at, vx, vz) in lent {
            // (Every other column: the velocity is kept for 2 x 2 x 2 cells at a time.)
            for (i, j) in [-2, 0, 2].into_iter().flat_map(|j| [-2, 0, 2].map(move |i| (i, j))) {
                for y in [-4, -2, 0, 2] {
                    say(at + IVec3::new(i, y, j), Some((vx, vz, false)), 0.0, 0.0);
                }
            }
        }
        for (k, h) in beyond {
            let v = unkey(k);
            // (Not out over a drop: a column of water standing in the air beside a lip is a block. The fall's curtain is there.)
            if !self.solid(v) && !self.solid(v - IVec3::Y) {
                continue;
            }
            column(v.x, v.z, h);
            cube(Vec3::new(v.x as f32 + 0.5, h, v.z as f32 + 0.5));
        }
        for (p, fade) in curtains {
            if let Some(i) = place(p) {
                fill[i] = fill[i].max((0.85 * fade * 255.0) as u8);
                wet_fill[i / size.x as usize] = true;
            }
            say(p, None, 1.0, 1.0);
            cube(p.as_vec3() + 0.5);
        }
        for p in landed {
            // (Less white the further from where it lands: a round patch, not a square.)
            for (i, j) in (-3..=3).flat_map(|j| (-3..=3).map(move |i| (i, j))) {
                for y in 0..=2 {
                    say(p + IVec3::new(i, y, j), None, 0.9 * (1.0 - (i as f32).hypot(j as f32) / 3.6).max(0.0), 0.0);
                }
            }
        }
        // ---- Steadied in time. The volume does not jump to its new state: each value goes
        // four tenths of the way there with each new picture of the water (ten a second), so
        // any change, whatever its cause (a cell that fills or dries, a column that joins the
        // evening out of its neighbours, a fall that starts), is a slide over a third of a
        // second and not a jump. A shore on flat ground flickered without this: a millimetre
        // of water more or less in a cell moves the water's edge by centimetres there, ten
        // times a second. (The cells' own slow following of the water, `seen` and `grow`, did
        // not cover what the evening out between columns adds.)
        let last = self.shown.take();
        if let Some((was, [old_fill, old_kind])) = last.as_ref().filter(|_| settle < 0.9) {
            let d = origin - was;
            old_fill.ease(&mut fill, &mut wet_fill, size, d, &NO_FILL, settle);
            old_kind.ease(&mut kind, &mut wet_kind, size / 2, d / 2, &NO_KIND, settle);
        }
        let fill = Picture::new(fill, wet_fill, size, &NO_FILL);
        let kind = Picture::new(kind, wet_kind, size / 2, &NO_KIND);
        // Where in it there is water: its rows and slices, and 8 cells more each way (what the
        // water is like is said a little beyond it).
        let mut used = [[i32::MAX, i32::MIN]; 2];
        for (i, _) in fill.wet.iter().enumerate().filter(|(_, wet)| **wet) {
            let (y, z) = (i as i32 % size.y, i as i32 / size.y);
            used = [[used[0][0].min(y), used[0][1].max(y + 1)], [used[1][0].min(z), used[1][1].max(z + 1)]];
        }
        let used = if used[0][0] > used[0][1] { [[0, 0]; 2] } else { [0, 1].map(|a| [(used[a][0] - 8).max(0) & !1, (used[a][1] + 9).min(size[a + 1]) & !1]) };
        self.spare = last.map(|(_, pictures)| pictures);
        self.shown = Some((origin, [fill.clone(), kind.clone()]));
        let (fill, kind) = (fill.bytes, kind.bytes);
        let boxes = boxed.keys().filter_map(|&k| {
            let at = unkey(k).as_vec3() + 0.5 - origin.as_vec3();
            (at.cmpgt(Vec3::ONE).all() && at.cmplt(size.as_vec3() - 1.0).all()).then_some([at.x, at.y, at.z, 0.0])
        }).collect();
        self.boxed = boxed;
        let out = Volume { fill, kind, boxes, origin, used };
        self.cells = cells;
        self.fades = fades.into_inner();
        self.whites = whites.into_inner();
        self.volume_ms = began.elapsed().as_secs_f32() * 1000.0;
        out
    }
}

// ------------------------------------------------------------ the thread

struct Shared {
    cam: Option<DVec3>,
    edits: Vec<Op>,
    reset: bool,
    volume: Option<Volume>,
    started: bool,
}
static SHARED: Mutex<Shared> = Mutex::new(Shared { cam: None, edits: Vec::new(), reset: false, volume: None, started: false });
/// Where the lakes have gone since they were made: the columns (of cells of
/// 16 cm) in which a hole opened to a lake has filled to the lake's level
/// (see `Sim::shore`). The lake's surface is drawn over them too
/// (chunk::water_mesh), and one swims there (walk.rs).
struct Flood {
    tops: std::collections::HashSet<u64>,
    /// The columns that have changed since the chunks there were last made again: x and z, lowest and highest.
    changed: Option<[i32; 4]>,
    told: Option<std::time::Instant>,
}
static FLOOD: std::sync::LazyLock<RwLock<Flood>> = std::sync::LazyLock::new(|| RwLock::new(Flood { tops: Default::default(), changed: None, told: None }));

/// The side of one of those columns, cm.
pub const FLOOD_CELL: i32 = S;

/// Those columns in a box (cm): the corner of each.
pub fn flooded_in(x0: i32, z0: i32, x1: i32, z1: i32) -> Vec<(i32, i32)> {
    let f = FLOOD.read().unwrap();
    if f.tops.is_empty() {
        return Vec::new();
    }
    f.tops.iter().map(|k| uncol(*k)).map(|(x, z)| (x * S, z * S)).filter(|(x, z)| *x + S > x0 && *x < x1 && *z + S > z0 && *z < z1).collect()
}

/// Has a lake gone on over this place (cm)?
pub fn flooded_at(x: i32, z: i32) -> bool {
    FLOOD.read().unwrap().tops.contains(&col(x.div_euclid(S), z.div_euclid(S)))
}

/// Where those columns have changed, as a box (cm: x and z, lowest and highest), for the chunks
/// there to be made again. Twice a second at most, while a hole fills; `now`: without waiting.
pub fn flood_changes(now: bool) -> Option<[i32; 4]> {
    if FLOOD.read().unwrap().changed.is_none() {
        return None;
    }
    let mut f = FLOOD.write().unwrap();
    if !now && f.told.is_some_and(|t| t.elapsed().as_millis() < 500) {
        return None;
    }
    f.told = Some(std::time::Instant::now());
    f.changed.take().map(|b| [b[0] * S, b[1] * S, (b[2] + 1) * S, (b[3] + 1) * S])
}

/// How far the lakes must have frozen over (weather.rs, 0 to 1) for the running water to be
/// frozen: about -1 C held. (The shader's `stream_ice` in composite.wgsl goes by the same.)
pub const FREEZES: f32 = 0.16;
/// Is the running water frozen? Then nothing of it moves: no tick is done, so no spring gives
/// water and none runs, falls, dries or reaches a lake, until it thaws and goes on from
/// where it was. It is still drawn (as ice), round wherever the camera goes.
static FROZEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The frozen water round the camera, to walk on: the last picture of how full each cell is
/// (`Volume::fill`) and its corner in cells. None while the water runs.
static ICE: RwLock<Option<(IVec3, Arc<Vec<u8>>)>> = RwLock::new(None);

/// Tells the water how far the lakes have frozen over.
pub fn freeze(ice: f32) {
    FROZEN.store(ice >= FREEZES, Ordering::SeqCst);
}

/// Is this place (cm) inside frozen running water, as it is drawn?
pub fn ice_at(p: DVec3) -> bool {
    let ice = ICE.read().unwrap();
    let Some((origin, fill)) = ice.as_ref() else { return false };
    let size = IVec3::from_array(VOL);
    let q = (p / S as f64).floor().as_ivec3() - *origin;
    q.cmpge(IVec3::ZERO).all() && q.cmplt(size).all() && fill[(q.x + size.x * (q.y + size.y * q.z)) as usize] > 127
}

/// For a test of walking: frozen water in the cells from `lo` to `hi` (cm), and nowhere else.
#[cfg(test)]
pub fn test_ice(lo: IVec3, hi: IVec3) {
    let size = IVec3::from_array(VOL);
    let (lo, hi) = (lo.div_euclid(IVec3::splat(S)), hi.div_euclid(IVec3::splat(S)));
    let origin = (lo + hi) / 2 - size / 2;
    let mut fill = vec![0u8; (size.x * size.y * size.z) as usize];
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let q = IVec3::new(x, y, z) - origin;
                fill[(q.x + size.x * (q.y + size.y * q.z)) as usize] = 255;
            }
        }
    }
    *ICE.write().unwrap() = Some((origin, Arc::new(fill)));
}

/// Ticks to do at once, without waiting for the clock (`run`).
static AHEAD: AtomicUsize = AtomicUsize::new(0);

/// Tells the water where the camera is; the first call starts it.
pub fn camera(cam: DVec3, ops: &Arc<RwLock<OpLog>>) {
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
            sim.public = true;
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
                let frozen = FROZEN.load(Ordering::SeqCst);
                if !frozen {
                    sim.tick();
                }
                n += 1;
                let ahead = AHEAD.load(Ordering::SeqCst);
                if ahead <= 1 && (ahead == 1 || n.is_multiple_of(24)) {
                    let volume = sim.volume();
                    *ICE.write().unwrap() = frozen.then(|| (volume.origin, volume.fill.clone()));
                    SHARED.lock().unwrap().volume = Some(volume);
                }
                if log && (n.is_multiple_of(120) || ahead == 1) {
                    let (mut moving, mut shown, mut src, mut sum) = (0, 0, 0, 0.0);
                    for (k, c) in sim.cells.iter() {
                        if sim.moving(unkey(*k)) {
                            moving += 1;
                            shown += (c.m >= SHOW) as u32;
                            src += (c.src > 0.0) as u32;
                            sum += c.m;
                        }
                    }
                    eprintln!("water: tick {n}: {} cells, {} awake, {moving} moving ({shown} to draw, {src} spring, {sum:.0} cells of water), tick {:.2} ms, volume {:.2} ms; so far {:.0} from springs, {:.0} from the edge, lost {:.0} dried, {:.0} to lakes, {:.0} over the edge", sim.cells(), sim.looked, sim.tick_ms, sim.volume_ms, sim.tally[0], sim.tally[1], sim.tally[2], sim.tally[3], sim.tally[4]);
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

/// What a cell of each of the two pictures holds where there is no water: nothing; no velocity (128, 128), not white, no fall.
const NO_FILL: [u8; 1] = [0];
const NO_KIND: [u8; 4] = [128, 128, 0, 0];

/// One of the two pictures of the water round the camera (see `Volume`), with which of its
/// rows (along x) hold anything: `wet`.
///
/// The pictures are 50 MB together and nearly all of it is air: with a brook in view, one
/// row in forty holds water (1553 of 65536). Making them, easing them from the last ones
/// and finding where the water is went through all of it ten times a second: 12.7 ms each
/// time with no water anywhere (13 % of a processor's time, in the driest wood), 19.4 ms
/// with a brook in view. Now only the rows that hold water in the new picture or in the
/// last one are gone through, and a new picture is written over the one before the last,
/// of which only the wet rows are wiped: 0.35 ms with no water, 5.7 ms with the brook.
/// The pictures are the same, byte for byte (115 of them compared, along the brook, with
/// the corner moving, and away from it).
#[derive(Clone)]
struct Picture {
    bytes: Arc<Vec<u8>>,
    wet: Vec<bool>,
}

impl Picture {
    /// A picture of `size` cells with no water in it, and its rows, none wet: made of `spare` if nobody else holds that still.
    fn blank(spare: Option<Picture>, size: IVec3, empty: &[u8]) -> (Vec<u8>, Vec<bool>) {
        let row = empty.repeat(size.x as usize);
        let rows = (size.y * size.z) as usize;
        let bytes = match spare.map(|p| (Arc::try_unwrap(p.bytes), p.wet)) {
            Some((Ok(mut bytes), wet)) => {
                for (into, _) in bytes.chunks_exact_mut(row.len()).zip(&wet).filter(|(_, wet)| **wet) {
                    into.copy_from_slice(&row);
                }
                bytes
            }
            // (Nothing but zeros is had from the system as it is, and costs nothing until it is written to.)
            _ if empty.iter().all(|b| *b == 0) => vec![0; row.len() * rows],
            _ => row.repeat(rows),
        };
        (bytes, vec![false; rows])
    }

    /// The picture, done: only the rows that hold something count as wet (not those that were only written to).
    fn new(bytes: Vec<u8>, mut wet: Vec<bool>, size: IVec3, empty: &[u8]) -> Picture {
        let none = empty.repeat(size.x as usize);
        for (row, wet) in bytes.chunks_exact(none.len()).zip(&mut wet) {
            *wet = *wet && row != none;
        }
        Picture { bytes: Arc::new(bytes), wet }
    }

    /// Moves `new` only the share `k` of the way from this picture, the last one (by one step
    /// of 255 at least, so it arrives). The last one's corner was `d` cells from the new one's:
    /// what was at p + d in it is at p now.
    fn ease(&self, new: &mut [u8], wet: &mut [bool], size: IVec3, d: IVec3, empty: &[u8], k: f32) {
        let step: [u8; 256] = std::array::from_fn(|d| ((d as f32 * k).ceil() as u8).max(1).min(d as u8));
        let (b, none) = (empty.len(), empty.repeat(size.x as usize));
        let w = none.len();
        // (A row of the last picture, moved along x.)
        let mut moved = none.clone();
        let (x0, x1) = ((-d.x).max(0) as usize, (size.x - d.x).min(size.x).max(0) as usize);
        for z in 0..size.z {
            for y in 0..size.y {
                let r = (y + size.y * z) as usize;
                let (oy, oz) = (y + d.y, z + d.z);
                let old = (oy >= 0 && oy < size.y && oz >= 0 && oz < size.z).then(|| (oy + size.y * oz) as usize).filter(|&o| self.wet[o]);
                if !wet[r] && old.is_none() {
                    continue;
                }
                let old: &[u8] = match old {
                    None => &none,
                    Some(o) if d.x == 0 => &self.bytes[o * w..(o + 1) * w],
                    Some(o) => {
                        moved.copy_from_slice(&none);
                        if x0 < x1 {
                            let from = (o * w) as isize + d.x as isize * b as isize;
                            moved[x0 * b..x1 * b].copy_from_slice(&self.bytes[(from + (x0 * b) as isize) as usize..(from + (x1 * b) as isize) as usize]);
                        }
                        &moved
                    }
                };
                for (n, &o) in new[r * w..(r + 1) * w].iter_mut().zip(old) {
                    *n = if *n >= o { o + step[(*n - o) as usize] } else { o - step[(o - *n) as usize] };
                }
                wet[r] = true;
            }
        }
    }
}

pub fn take_volume() -> Option<Volume> {
    let volume = SHARED.lock().unwrap().volume.take();
    if let Some(v) = &volume {
        *ORIGIN.lock().unwrap() = v.origin;
    }
    volume
}

/// The corner of the volume that was last taken for drawing, in cells of the world.
static ORIGIN: Mutex<IVec3> = Mutex::new(IVec3::ZERO);

/// For the shader: that corner from the camera (cm) with a cell's size, and the corner in cells, wrapped.
pub fn volume_from(cam: DVec3) -> ([f32; 4], [f32; 4]) {
    let o = *ORIGIN.lock().unwrap();
    let rel = (o.as_dvec3() * S as f64 - cam).as_vec3();
    let at = o.rem_euclid(IVec3::splat(4096)).as_vec3();
    ([rel.x, rel.y, rel.z, S as f32], [at.x, at.y, at.z, 0.0])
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
        assert!(!sim.volume().boxes.is_empty());
    }

    /// The water that moves, in cells, and how much of it reaches the lakes in `ticks` ticks.
    fn run(sim: &mut Sim, ticks: usize) -> (f32, f32) {
        let before = sim.tally[3];
        for _ in 0..ticks {
            sim.tick();
        }
        let moving = sim.cells.iter().filter(|(k, _)| sim.moving(unkey(**k))).map(|(_, c)| c.m).sum();
        (moving, sim.tally[3] - before)
    }

    /// 100 m down the brook its spring is out of reach, and no water has ever run at the
    /// edge of what moves: the standing water there sends on the generated river's flow,
    /// and the brook goes on running. (It drained to a quarter in two minutes.)
    #[test]
    fn the_brook_runs_far_below_its_spring() {
        let mut sim = Sim::new(Arc::new(RwLock::new(OpLog::default())));
        sim.camera(DVec3::new(-3770.0, 7000.0, 43_330.0));
        assert!(!sim.cells.values().any(|c| c.runs && c.src > 0.0), "the spring is within reach: the test tests nothing");
        let (first, _) = run(&mut sim, 600);
        let (later, _) = run(&mut sim, 12_000);
        let (last, to_lake) = run(&mut sim, 2400);
        println!("moving water: {first:.0} cells after 600 ticks, {later:.0} after 12 600, {last:.0} after 15 000; {:.3} a tick to the lake", to_lake / 2400.0);
        assert!(last > first * 0.6 && last < first * 1.6, "{first} cells of moving water became {last}");
        assert!(to_lake / 2400.0 > 0.1, "only {} cells a tick reach the lake", to_lake / 2400.0);
    }

    /// Walking down the brook from its spring: the edge of what moves goes down with the
    /// camera, and the cells left behind it send on the flow they had when they last ran.
    #[test]
    fn the_brook_follows_you_down() {
        let mut sim = Sim::new(Arc::new(RwLock::new(OpLog::default())));
        let (from, to) = (DVec3::new(700.0, 10_000.0, 37_100.0), DVec3::new(-3770.0, 7000.0, 43_330.0));
        sim.camera(from);
        // (Until the brook has settled: it begins fuller than its spring keeps it, and what
        // runs while it drains is what would be sent on.)
        run(&mut sim, 12_000);
        let spring = { let t = sim.tally[0]; run(&mut sim, 1200); (sim.tally[0] - t) / 1200.0 };
        for step in 1..=20 {
            sim.camera(from.lerp(to, step as f64 / 20.0));
            run(&mut sim, 240);
        }
        assert!(!sim.cells.values().any(|c| c.runs && c.src > 0.0), "the spring is still within reach");
        let (first, _) = run(&mut sim, 600);
        run(&mut sim, 12_000);
        let (last, to_lake) = run(&mut sim, 2400);
        let to_lake = to_lake / 2400.0;
        println!("moving water: {first:.0} cells on arriving, {last:.0} 15 000 ticks later; {to_lake:.3} a tick to the lake, {spring:.3} from the spring before");
        assert!(last > first * 0.6 && last < first * 1.6, "{first} cells of moving water became {last}");
        assert!(to_lake > spring * 0.6 && to_lake < spring * 1.5, "{to_lake} cells a tick reach the lake, the spring gave {spring}");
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
        let holds = sim.mass(sim.cells.slot(key(bottom)));
        assert!(holds > 0.9, "the hole holds {holds} at its bottom");
    }
    /// A place on a lake's shore near the house, in cm: a point of the lake where it is at
    /// least `deep` cm deep, and a point within 8 m of it along x, on either side, where the
    /// land stands at least 40 cm over the water, with no river near.
    fn shore_place(deep: f32) -> (IVec3, IVec3) {
        for z in (t::HOUSE_Z - 12000..t::HOUSE_Z + 12000).step_by(160) {
            for x in (t::HOUSE_X - 12000..t::HOUSE_X + 12000).step_by(S as usize) {
                if t::surface_height(x, z) > t::WATER - deep {
                    continue;
                }
                for side in [-1, 1] {
                    let land = (1..50).map(|i| x + side * i * S).find(|&lx| t::surface_height(lx, z) > t::WATER + 40.0);
                    if let Some(land) = land.filter(|&lx| !crate::water::near_box(lx.min(x) - 3000, z - 3000, lx.max(x) + 3000, z + 3000)) {
                        return (IVec3::new(x, t::WATER as i32, z), IVec3::new(land, t::WATER as i32, z));
                    }
                }
            }
        }
        panic!("no shore near the house");
    }

    /// The water in the cells within 6 m of a place (cm), in cells of water.
    fn water_near(sim: &Sim, p: IVec3) -> f32 {
        sim.cells.iter().filter(|(k, c)| !c.under_lake && (unkey(**k) * S - p).abs().max_element() < 600).map(|(_, c)| c.m).sum()
    }

    fn dig(sim: &mut Sim, ops: &Arc<RwLock<OpLog>>, c: IVec3, r: f32) {
        let op = Op { c, r, mat: t::AIR, shape: chunk::SPHERE };
        ops.write().unwrap().push(op);
        sim.edited(&op);
    }

    /// The water in the cell at a place (cm).
    fn water_at(sim: &Sim, p: IVec3) -> f32 {
        let v = p.div_euclid(IVec3::splat(S));
        // (A cell a lake has gone on into is no cell of water: it holds what the lake's hold.)
        sim.flooded.get(&key(v)).map_or_else(|| sim.mass(sim.cells.slot(key(v))), |top| lake_holds(*top, v.y))
    }

    /// A gallery dug from the land to under a lake's bed is dry, and fills once it is opened
    /// to the lake from below.
    #[test]
    fn a_gallery_under_a_lake_is_dry_until_it_is_opened_to_it() {
        let ops = Arc::new(RwLock::new(OpLog::default()));
        let mut sim = Sim::new(ops.clone());
        let (lake, land) = shore_place(120.0);
        sim.camera(lake.as_dvec3());
        let back = (land - lake).signum();
        let pit = land + back * 250;
        // 2 m under the lowest of the bed on the way.
        let step = (lake.x - pit.x).signum() * 40;
        let n = (lake.x - pit.x) / step;
        let low = (0..=n).map(|i| t::surface_height(pit.x + i * step, pit.z)).fold(f32::MAX, f32::min) as i32 - 200;
        for y in (low..t::WATER as i32 + 300).step_by(40) {
            dig(&mut sim, &ops, pit.with_y(y), 70.0);
        }
        for i in 0..=n {
            dig(&mut sim, &ops, IVec3::new(pit.x + i * step, low, pit.z), 70.0);
        }
        for _ in 0..600 {
            sim.tick();
        }
        let end = lake.with_y(low);
        assert!(!sim.solid(end.div_euclid(IVec3::splat(S))), "the gallery was not dug");
        assert_eq!(water_near(&sim, end), 0.0, "the gallery under the lake holds water, shut off from it");
        // Up through the bed.
        for y in (low..t::surface_height(lake.x, lake.z) as i32 + 40).step_by(40) {
            dig(&mut sim, &ops, lake.with_y(y), 50.0);
        }
        for _ in 0..2400 {
            sim.tick();
        }
        let (at_end, at_pit) = (water_at(&sim, end - IVec3::Y * 48), water_at(&sim, pit.with_y(t::WATER as i32 - S / 2)));
        let over = water_at(&sim, pit.with_y(t::WATER as i32 + S + S / 2));
        assert!(at_end > 0.95 && at_pit > 0.95 && over < 0.05, "opened to the lake, the gallery holds {at_end} at its end, {at_pit} in the pit under the lake's level and {over} over it");
    }

    /// A pit dug lower than the lake, with rock left between the two, is dry; water put in it
    /// stays (there is no height under which water is the lake's). Opened to the lake, it
    /// fills to the lake's level and no higher.
    #[test]
    fn a_pit_fills_from_the_lake_only_when_opened_to_it() {
        let ops = Arc::new(RwLock::new(OpLog::default()));
        let mut sim = Sim::new(ops.clone());
        let (lake, land) = shore_place(120.0);
        sim.camera(lake.as_dvec3());
        // The pit: 2.5 m back from where the land rises, its floor 1.3 m under the lake's level.
        let back = (land - lake).signum();
        let pit = land + back * 250 - IVec3::Y * 60;
        for up in 0..6 {
            dig(&mut sim, &ops, pit + IVec3::Y * 50 * up, 70.0);
        }
        for _ in 0..600 {
            sim.tick();
        }
        let floor = pit - IVec3::Y * 48;
        assert!(!sim.solid(floor.div_euclid(IVec3::splat(S))), "the pit was not dug");
        assert_eq!(water_near(&sim, pit), 0.0, "water in a pit that is shut off from the lake");
        // A bucket of water in it stays there.
        let k = key(floor.div_euclid(IVec3::splat(S)));
        let (open, dirs) = sim.geo(unkey(k));
        sim.cells.insert(k, Cell { m: 1.0, open, dirs, src: 0.0, lake: 0.0, top: 0.0, under_lake: false, fx: 0.0, fz: 0.0, ax: 0.0, az: 0.0, avg_at: 0, seen: 0.0, vis: false, grow: 0.0, runs: true, last: -1.0, woke: 0, done: 0 });
        sim.wake(k);
        for _ in 0..600 {
            sim.tick();
        }
        let held = water_near(&sim, pit);
        assert!(held > 0.9, "of a cell of water poured into the pit, {held} is left");
        // A trench from the pit to the lake, a little under the water.
        for i in 0..=(lake.x - pit.x).abs() / 40 {
            dig(&mut sim, &ops, IVec3::new(pit.x - back.x * i * 40, t::WATER as i32 - 50, pit.z), 45.0);
        }
        for _ in 0..1200 {
            sim.tick();
        }
        let full = water_at(&sim, floor);
        let top = water_at(&sim, pit.with_y(t::WATER as i32 - S / 2));
        let over = water_at(&sim, pit.with_y(t::WATER as i32 + S + S / 2));
        assert!(full > 0.95 && top > 0.95, "the pit opened to the lake holds {full} at its floor and {top} just under the lake's level");
        assert!(over < 0.05, "the pit holds {over} in the second cell over the lake's level");
        // The trench walled up again, half way: the pit keeps its water, which is no longer the lake's.
        let lakes = |sim: &Sim| sim.flooded.keys().filter(|k| (unkey(**k) * S - pit).abs().max_element() < 100).count();
        assert_eq!(water_near(&sim, pit), 0.0, "the full pit still holds cells of water: it is not all the lake's");
        assert!(lakes(&sim) > 50, "the full pit is not the lake's: {} of its cells are", lakes(&sim));
        let wall = Op { c: IVec3::new((pit.x + land.x) / 2, t::WATER as i32 - 50, pit.z), r: 90.0, mat: t::STONE, shape: chunk::BOX };
        ops.write().unwrap().push(wall);
        sim.edited(&wall);
        for _ in 0..600 {
            sim.tick();
        }
        assert_eq!(lakes(&sim), 0, "the pit is walled off and still the lake's");
        assert!(water_at(&sim, floor) > 0.95, "the walled-off pit lost its water");
    }

    /// A shaft dug down inland and a tunnel from its foot that comes up through the lake's bed:
    /// the water rises in the shaft to the lake's level, like the other arm of a U.
    #[test]
    fn a_shaft_joined_to_the_lakes_bed_fills_to_its_level() {
        let ops = Arc::new(RwLock::new(OpLog::default()));
        let mut sim = Sim::new(ops.clone());
        let (lake, land) = shore_place(150.0);
        sim.camera(lake.as_dvec3());
        let back = (land - lake).signum();
        let shaft = land + back * 250;
        let under = lake - back * 100;
        let foot = t::WATER as i32 - 400;
        // The shaft, from over the lake's level down to 4 m under it; the tunnel at its foot,
        // to under the lake; and up through the bed.
        for y in (foot..t::WATER as i32 + 150).step_by(40) {
            dig(&mut sim, &ops, shaft.with_y(y), 45.0);
        }
        for i in 0..=(under.x - shaft.x).abs() / 40 {
            dig(&mut sim, &ops, IVec3::new(shaft.x - back.x * i * 40, foot, shaft.z), 45.0);
        }
        assert_eq!(water_near(&sim, shaft.with_y(foot)), 0.0, "water before the tunnel reaches the lake");
        for y in (foot..t::WATER as i32 - 100).step_by(40) {
            dig(&mut sim, &ops, under.with_y(y), 45.0);
        }
        for _ in 0..2400 {
            sim.tick();
        }
        assert_eq!(sim.looked, 0, "the water in the full shaft is not at rest");
        let at_foot = water_at(&sim, shaft.with_y(foot));
        let top = water_at(&sim, shaft.with_y(t::WATER as i32 - S / 2));
        let over = water_at(&sim, shaft.with_y(t::WATER as i32 + S + S / 2));
        assert!(at_foot > 0.95 && top > 0.95, "the shaft holds {at_foot} at its foot and {top} just under the lake's level");
        assert!(over < 0.05, "the shaft holds {over} in the second cell over the lake's level");
    }

}
