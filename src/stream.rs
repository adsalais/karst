//! Streaming clipmap.
//!
//! The world is infinite; only a set of nested cubes ("rings") around the
//! camera is ever resident. Ring `l` is `r` chunks wide with cells of 4^l cm,
//! so every ring costs about the same memory and total memory depends on view
//! distance, not world size.
//!
//! * Each ring is a toroidal grid of chunk slots: moving the camera only
//!   generates the slab of chunks that entered the window.
//! * Chunks are generated on worker threads, nearest and coarsest first.
//!   Until a chunk arrives, the tracer falls back to the next coarser ring.
//! * Chunk data lives in GPU pools (tree nodes, materials, mesh vertices, mesh
//!   indices). A finished chunk is written straight into free ranges: uploads
//!   are a few KB per chunk.
//! * For drawing, a coarse chunk is replaced by its 64 finer chunks only once
//!   all of them are ready, so there is never a hole while loading.

use crate::occlusion::Occluders;
use crate::chunk::{self, ChunkData, Node, Op, LEAF_FLAG};
use crate::edits::OpLog;
use crate::gpu::{Draw, Renderer, RingU};
use crate::terrain::{self as t, CHUNK};
use glam::{DVec3, IVec3, Vec3};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::atomic::{AtomicBool, Ordering as Atomic};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

pub const EMPTY: u32 = 0xFFFF_FFFF;
pub const NOT_LOADED: u32 = 0xFFFF_FFFE;
/// What the GPU is sent for an EMPTY slot: this plus the number of layers of
/// chunks around it that are empty too (0 to EMPTY_FAR), so a ray can leave
/// them all in one step.
const EMPTY_NEAR: u32 = 0xFFFF_FF00;
const EMPTY_FAR: u8 = 63;
/// Frames between a chunk turning out EMPTY and the layer counts taking it in.
const NEAR_WAIT: u8 = 30;
pub const MAX_RINGS: usize = 8;
/// Where a ring finer than 4 cm stands in the queue: after every other
/// ring's new chunks (their keys stay well under this), before grass blades
/// (see `priority`).
const FINEST_AFTER: f64 = 500.0;

// ------------------------------------------------------------ allocator ---

/// Best-fit range allocator over a GPU pool. Free ranges are indexed by
/// offset (to merge neighbours) and by length (to find a fit without scanning).
struct RangeAlloc {
    free: BTreeMap<u32, u32>,     // offset -> length
    by_len: BTreeSet<(u32, u32)>, // (length, offset)
    cap: u32,
    used: u32,
    quantum: u32,
}

impl RangeAlloc {
    fn new(cap: u32, quantum: u32) -> Self {
        let mut a = RangeAlloc { free: BTreeMap::new(), by_len: BTreeSet::new(), cap, used: 0, quantum };
        a.add_free(0, cap);
        a
    }
    fn add_free(&mut self, off: u32, len: u32) {
        if len > 0 {
            self.free.insert(off, len);
            self.by_len.insert((len, off));
        }
    }
    fn take_free(&mut self, off: u32, len: u32) {
        self.free.remove(&off);
        self.by_len.remove(&(len, off));
    }
    fn alloc(&mut self, len: u32) -> Option<(u32, u32)> {
        let len = len.div_ceil(self.quantum) * self.quantum;
        let &(flen, off) = self.by_len.range((len, 0)..).next()?;
        self.take_free(off, flen);
        self.add_free(off + len, flen - len);
        self.used += len;
        Some((off, len))
    }
    fn release(&mut self, (mut off, mut len): (u32, u32)) {
        self.used -= len;
        if let Some((&noff, &nlen)) = self.free.range(off + len..).next()
            && noff == off + len
        {
            self.take_free(noff, nlen);
            len += nlen;
        }
        if let Some((&poff, &plen)) = self.free.range(..off).next_back()
            && poff + plen == off
        {
            self.take_free(poff, plen);
            off = poff;
            len += plen;
        }
        self.add_free(off, len);
    }
    fn grow(&mut self, new_cap: u32) {
        let add = (self.cap, new_cap - self.cap);
        self.cap = new_cap;
        self.used += add.1;
        self.release(add);
    }
}

// ----------------------------------------------------------------- jobs ---

/// Generate some chunks of one column (they share the column's height tile).
struct Job {
    key: f32, // lower = sooner
    ring: u32,
    level: u32,
    mesh: bool,
    /// Also scatter real grass blades (only near the camera).
    detail: u8,
    cx: i32,
    cz: i32,
    items: Vec<(i32, u32)>, // (cy, slot version)
    /// Or, if there are any: only make the grass blades of these chunks
    /// again, at level `detail` (cy, slot version, the turf).
    turf: Vec<(i32, u32, Arc<chunk::GrassGround>)>,
    when: When,
}

/// How pressing a job is.
#[derive(Clone, Copy, PartialEq)]
enum When {
    /// An edit: before everything else, so that it shows at once.
    Edit,
    /// Chunks that are not there yet: by distance from the camera.
    New,
    /// Grass blades made again at another density (`update_detail`). The
    /// old ones are on screen meanwhile, so these wait for all that is new.
    /// (This was the whole chunk made again, until the blades became a mesh
    /// of their own: see `chunk::blades`.)
    ///
    /// They used to go by distance like the rest, and being near they went
    /// first: some 70 columns of them for every 2.5 m walked, against 32
    /// new ones at the edge of the finest ring, which is wanted the moment
    /// it is asked for. Running through a wood at 7.2 m/s (`--run 7.2`), the
    /// finest ring had chunks missing within its reach for 87 % of the way,
    /// as near as 12 m, and the coarser ring that stands in for them showed
    /// (trees without their leaves, then leaves all at once). With the
    /// blades last: a third of the way, none nearer than 24 m. At a walk,
    /// 15 % and 26 m before, 4 % and 31 m now.
    Blades,
}

impl PartialEq for Job {
    fn eq(&self, o: &Self) -> bool {
        self.key == o.key
    }
}
impl Eq for Job {}
impl PartialOrd for Job {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Job {
    fn cmp(&self, o: &Self) -> Ordering {
        o.key.total_cmp(&self.key) // reversed: BinaryHeap pops the smallest key
    }
}

struct JobResult {
    ring: u32,
    cx: i32,
    cz: i32,
    /// Generation crashed: these chunks stay "not loaded" (the coarser ring shows instead).
    failed: bool,
    chunks: Vec<(i32, u32, Option<ChunkData>)>,
    /// Grass blades made again: (cy, slot version, level, the mesh).
    blades: Vec<(i32, u32, u8, BladeMesh)>,
}

type BladeMesh = (Vec<chunk::Vert>, Vec<u16>);

struct Shared {
    queue: Mutex<BinaryHeap<Job>>,
    cv: Condvar,
    stop: AtomicBool,
}

fn worker(shared: Arc<Shared>, ops: Arc<RwLock<OpLog>>, tx: Sender<JobResult>) {
    loop {
        let job = {
            let mut q = shared.queue.lock().unwrap();
            loop {
                if shared.stop.load(Atomic::Relaxed) {
                    return;
                }
                if let Some(j) = q.pop() {
                    break j;
                }
                q = shared.cv.wait(q).unwrap();
            }
        };
        if !job.turf.is_empty() {
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.turf.iter().map(|(cy, ver, turf)| (*cy, *ver, job.detail, chunk::blades(turf, job.detail))).collect::<Vec<_>>()));
            let failed = made.is_err();
            if tx.send(JobResult { ring: job.ring, cx: job.cx, cz: job.cz, failed, chunks: Vec::new(), blades: made.unwrap_or_default() }).is_err() {
                return;
            }
            continue;
        }
        // A bug in generation must not kill the thread: the main thread
        // counts on one answer per job.
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let s = t::cell_size(job.level);
            // Edits that can touch this column (any height).
            let lo = IVec3::new((job.cx * CHUNK - 1) * s, i32::MIN / 2, (job.cz * CHUNK - 1) * s);
            let hi = IVec3::new((job.cx * CHUNK + CHUNK + 1) * s, i32::MAX / 2, (job.cz * CHUNK + CHUNK + 1) * s);
            let my_ops = ops.read().unwrap().query(lo, hi);
            let t0 = std::time::Instant::now();
            let tile = t::column_tile(job.level, job.cx, job.cz);
            chunk::STAGE_NS[0].fetch_add(t0.elapsed().as_nanos() as u64, Atomic::Relaxed);
            job.items
                .iter()
                .map(|&(cy, ver)| (cy, ver, chunk::chunk_gen(job.level, IVec3::new(job.cx, cy, job.cz), &tile, &my_ops, job.mesh, job.detail)))
                .collect::<Vec<_>>()
        }));
        let failed = made.is_err();
        if failed {
            eprintln!("generating column ({}, {}) at level {} failed; it stays at coarser detail", job.cx, job.cz, job.level);
        }
        let chunks = made.unwrap_or_else(|_| job.items.iter().map(|&(cy, ver)| (cy, ver, None)).collect());
        if tx.send(JobResult { ring: job.ring, cx: job.cx, cz: job.cz, failed, chunks, blades: Vec::new() }).is_err() {
            return;
        }
    }
}

/// What the camera sees: position (cm), axes, and the tangents of half the
/// field of view.
#[derive(Clone, Copy)]
pub struct View {
    pub pos: DVec3,
    pub fwd: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub tan_x: f32,
    pub tan_y: f32,
}

// ------------------------------------------------------------- streamer ---

#[derive(Clone)]
struct Slot {
    coord: IVec3,
    ver: u32,
    nodes: Option<(u32, u32)>,
    mats: Option<(u32, u32)>,
    verts: Option<(u32, u32)>,
    idx: Option<(u32, u32)>,
    idx_count: u32,
    /// How many of those indices are one-sided triangles (they come first).
    one_sided: u32,
    water: u32,
    /// Drawn with a fade-out toward the camera, because the finer ring covers it there.
    fade: bool,
    /// How far its mesh goes out of its box (cm): see `ChunkData::overhang`.
    overhang: f32,
    /// The turf its grass blades grow on (to make them again at another
    /// density), and the blades it has now: a mesh of their own.
    turf: Option<Arc<chunk::GrassGround>>,
    blade_verts: Option<(u32, u32)>,
    blade_idx: Option<(u32, u32)>,
    blade_count: u32,
    blade_level: u8,
}

/// A mesh that is not a chunk's (see `Streamer::add_loose`): where it is in the GPU pools.
struct Loose {
    verts: (u32, u32),
    idx: (u32, u32),
    idx_count: u32,
    one_sided: u32,
}

/// A chunk that left its ring's window, kept as it was in the GPU pools in
/// case the window comes back over it (see `Streamer::kept`).
struct Kept {
    /// The slot as it was. (Its `ver` and `fade` are not used again.)
    slot: Slot,
    /// Its word in the grid: `EMPTY`, or where its voxels are.
    word: u32,
    bytes: u64,
    /// When it left: the smallest is the first to go.
    stamp: u64,
}

/// How much of the GPU pools the chunks that left may hold.
const KEPT_BYTES: u64 = 512 << 20;
/// And how many of them there may be (most are empty air, and hold nothing but their name).
const KEPT_CHUNKS: usize = 400_000;

/// Chunks whose grass blades are to be made again: by column, (cy, slot version, the turf).
type TurfColumns = HashMap<(i32, i32), Vec<(i32, u32, Arc<chunk::GrassGround>)>>;

type Columns = HashMap<(i32, i32), Vec<(i32, u32)>>;

pub struct Streamer {
    pub num_rings: usize,
    /// Width in chunks of every ring but the finest ...
    pub r: i32,
    /// ... and of the finest (`--fine-ring`): it can be narrower, since
    /// its cells are a quarter of the size and stop showing sooner.
    pub r0: i32,
    /// LOD level of ring 0 (cell size 4^base cm).
    pub base: u32,
    /// Build smooth meshes as well as voxel trees.
    pub mesh: bool,
    origins: Vec<IVec3>,
    inited: bool,
    cam: DVec3,
    slots: Vec<Slot>,
    loose: Vec<Option<Loose>>,
    /// One bit per slot: set while the slot holds a mesh. The draw list is
    /// made every frame, and most slots are empty (air, or deep underground).
    meshed: Vec<u64>,
    /// Per slot: pool pointer of the chunk's tree, or EMPTY / NOT_LOADED.
    /// Only ever changed through `set_grid`, which keeps what follows right.
    grid: Vec<u32>,
    /// The grid as the GPU has it: the same, but for EMPTY slots (see EMPTY_NEAR).
    grid_gpu: Vec<u32>,
    /// Rings where a slot stopped being EMPTY since the last flush: the
    /// layer counts around it are wrong and must be made again at once.
    near_dirty: Vec<bool>,
    /// Rings where a slot became EMPTY: the counts around it are only smaller
    /// than they could be. Frames left until they are made again (0 = none due).
    near_wait: Vec<u8>,
    /// Per 4x4x4 chunk group: how many of its 64 chunks are NOT_LOADED.
    not_loaded: Vec<u8>,
    /// Slots whose grid word has to be sent to the GPU, per ring.
    dirty: Vec<Vec<u32>>,
    /// Rings whose whole grid has to be sent (after a window shift).
    full: Vec<bool>,
    /// Coarse chunks whose fade flag may have changed: (ring, chunk).
    fade_check: Vec<(usize, IVec3)>,
    /// Rings whose every fade flag has to be looked at again.
    fade_rescan: Vec<bool>,
    nodes: RangeAlloc,
    mats: RangeAlloc,
    verts: RangeAlloc,
    idx: RangeAlloc,
    shared: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    rx: Receiver<JobResult>,
    pub ops: Arc<RwLock<OpLog>>,
    /// Jobs queued or running whose results have not been applied yet.
    pub outstanding: usize,
    /// The same, ring by ring.
    pub outstanding_in: Vec<usize>,
    /// The chunks that left the finest ring's window lately, by (ring,
    /// chunk), as they were: up to `KEPT_BYTES` of the GPU pools, the longest
    /// gone given up first. A window that comes back over one takes it as it
    /// is, with nothing to generate: turning back, or pacing up and down,
    /// costs nothing. (Going on in one direction it does nothing: everything
    /// ahead is new.) An edit that touches one throws it away.
    ///
    /// Only the finest ring's: its window moves every 10 m, and it is its
    /// chunks whose late arrival shows, near the camera. The next ring's
    /// moves every 41 m, and the one after every 164 m: they would take a
    /// quarter of the room for something seldom needed and seen from afar.
    kept: HashMap<(usize, IVec3), Kept>,
    kept_order: BTreeMap<u64, (usize, IVec3)>,
    kept_bytes: u64,
    kept_stamp: u64,
    /// Chunks taken back from `kept` by the last move of a window: `pump` gives them their place in the picture.
    taken_back: Vec<usize>,
    /// How many chunks were taken back from `kept` in all (for `--run`).
    pub taken_back_count: u64,
    /// Grass blades came or went since the last `pump`: the picture has changed.
    redraw: bool,
    /// Per ring: its columns that carry real grass blades (those near the
    /// camera). Only rings of 4 cm cells or finer have any.
    detail_cols: Vec<HashMap<(i32, i32), u8>>,
    detail_centre: Vec<Option<(i32, i32)>>,
    pub loaded_chunks: usize,
    /// Triangles currently resident in the mesh pools.
    pub triangles: u64,
    oom_warned: bool,
}

impl Drop for Streamer {
    fn drop(&mut self) {
        self.shared.stop.store(true, Atomic::Relaxed);
        self.shared.queue.lock().unwrap().clear();
        self.shared.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Streamer {
    pub fn new(num_rings: usize, r0: i32, r: i32, base: u32, mesh: bool, gpu: &Renderer) -> Self {
        assert!((1..=MAX_RINGS).contains(&num_rings));
        assert!(r == 16 || r == 32 || r == 64, "ring size must be 16, 32 or 64 chunks");
        assert!((r0 == 16 || r0 == 32 || r0 == 64) && r0 <= r, "the finest ring must be 16, 32 or 64 chunks, and no wider than the others");
        let n = Self::grid_words(num_rings, r0, r);
        let groups = Self::groups(num_rings, r0 / 4, r / 4);
        let shared = Arc::new(Shared { queue: Mutex::new(BinaryHeap::new()), cv: Condvar::new(), stop: AtomicBool::new(false) });
        let ops = Arc::new(RwLock::new(OpLog::default()));
        let (tx, rx) = channel();
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get()).saturating_sub(1).max(2);
        let workers = (0..threads)
            .map(|_| {
                let (s, o, t) = (shared.clone(), ops.clone(), tx.clone());
                std::thread::spawn(move || worker(s, o, t))
            })
            .collect();
        Streamer {
            num_rings,
            r,
            r0,
            base,
            mesh,
            origins: vec![IVec3::ZERO; num_rings],
            inited: false,
            cam: DVec3::ZERO,
            slots: vec![Slot { coord: IVec3::splat(i32::MIN), ver: 0, nodes: None, mats: None, verts: None, idx: None, idx_count: 0, one_sided: 0, water: 0, fade: false, overhang: 0.0, turf: None, blade_verts: None, blade_idx: None, blade_count: 0, blade_level: 0 }; n],
            loose: Vec::new(),
            meshed: vec![0; n.div_ceil(64)],
            // Everything starts "not loaded".
            grid: vec![NOT_LOADED; n],
            grid_gpu: vec![NOT_LOADED; n],
            near_dirty: vec![false; num_rings],
            near_wait: vec![0; num_rings],
            not_loaded: vec![64; groups],
            dirty: vec![Vec::new(); num_rings],
            full: vec![true; num_rings],
            fade_check: Vec::new(),
            fade_rescan: vec![false; num_rings],
            nodes: RangeAlloc::new(gpu.nodes_cap(), 16),
            mats: RangeAlloc::new(gpu.mats_cap(), 64),
            verts: RangeAlloc::new(gpu.verts_cap(), 64),
            idx: RangeAlloc::new(gpu.idx_cap(), 128),
            shared,
            workers,
            rx,
            ops,
            outstanding: 0,
            outstanding_in: vec![0; num_rings],
            kept: HashMap::new(),
            kept_order: BTreeMap::new(),
            kept_bytes: 0,
            kept_stamp: 0,
            taken_back: Vec::new(),
            taken_back_count: 0,
            redraw: false,
            detail_cols: vec![HashMap::new(); num_rings],
            detail_centre: vec![None; num_rings],
            loaded_chunks: 0,
            triangles: 0,
            oom_warned: false,
        }
    }

    /// Grid words (chunk slots) of all the rings together.
    pub fn grid_words(num_rings: usize, r0: i32, r: i32) -> usize {
        Self::groups(num_rings, r0, r)
    }

    /// Cubes of `r0` for the finest ring and `r` for each of the others.
    fn groups(num_rings: usize, r0: i32, r: i32) -> usize {
        (r0 * r0 * r0) as usize + (num_rings - 1) * (r * r * r) as usize
    }

    /// Width of a ring in chunks.
    pub fn width(&self, ring: usize) -> i32 {
        if ring == 0 { self.r0 } else { self.r }
    }

    /// First slot of a ring (in `slots`, `grid` and the GPU's grid).
    fn ring_base(&self, ring: usize) -> usize {
        if ring == 0 { 0 } else { Self::groups(ring, self.r0, self.r) }
    }

    /// The ring a slot belongs to.
    fn ring_of(&self, i: usize) -> usize {
        let fine = (self.r0 * self.r0 * self.r0) as usize;
        if i < fine { 0 } else { 1 + (i - fine) / (self.r * self.r * self.r) as usize }
    }

    /// Cell size of a ring in cm.
    pub fn cell(&self, ring: usize) -> i32 {
        t::cell_size(self.base + ring as u32)
    }

    fn per_ring(&self, ring: usize) -> usize {
        let w = self.width(ring) as usize;
        w * w * w
    }

    fn slot_index(&self, ring: usize, c: IVec3) -> usize {
        let m = self.width(ring) - 1;
        let r = self.width(ring) as usize;
        self.ring_base(ring) + (c.x & m) as usize + r * ((c.z & m) as usize + r * (c.y & m) as usize)
    }

    /// The 4x4x4 chunk group a chunk belongs to (index into the per-group arrays).
    fn group_index(&self, ring: usize, c: IVec3) -> usize {
        let r4 = self.width(ring) / 4;
        let sc: IVec3 = (c >> 2i32) & IVec3::splat(r4 - 1);
        let base = if ring == 0 { 0 } else { Self::groups(ring, self.r0 / 4, self.r / 4) };
        base + (sc.x + r4 * (sc.z + r4 * sc.y)) as usize
    }

    fn in_window(&self, ring: usize, c: IVec3) -> bool {
        let o = self.origins[ring];
        c.cmpge(o).all() && c.cmplt(o + IVec3::splat(self.width(ring))).all()
    }

    /// Is this result (or queued request) still the one the slot is waiting for?
    fn current(&self, ring: usize, c: IVec3, ver: u32) -> bool {
        let slot = &self.slots[self.slot_index(ring, c)];
        slot.coord == c && slot.ver == ver && self.in_window(ring, c)
    }

    /// Change a slot's grid word. Returns true if its group became, or stopped
    /// being, completely loaded.
    fn set_grid(&mut self, i: usize, v: u32) -> bool {
        let old = self.grid[i];
        if old == v {
            return false;
        }
        self.grid[i] = v;
        let ring = self.ring_of(i);
        let g = self.group_index(ring, self.slots[i].coord);
        if !self.full[ring] {
            self.dirty[ring].push(i as u32);
        }
        if (old == EMPTY) != (v == EMPTY) {
            if v == EMPTY {
                if self.near_wait[ring] == 0 {
                    self.near_wait[ring] = NEAR_WAIT;
                }
            } else {
                self.near_dirty[ring] = true;
            }
        }
        if (old == NOT_LOADED) != (v == NOT_LOADED) {
            let before = self.not_loaded[g] == 0;
            if v == NOT_LOADED { self.not_loaded[g] += 1 } else { self.not_loaded[g] -= 1 }
            return before != (self.not_loaded[g] == 0);
        }
        false
    }

    fn free_slot(&mut self, i: usize) {
        if let Some(a) = self.slots[i].nodes.take() {
            self.nodes.release(a);
            self.loaded_chunks -= 1;
        }
        if let Some(a) = self.slots[i].mats.take() {
            self.mats.release(a);
        }
        if let Some(a) = self.slots[i].verts.take() {
            self.verts.release(a);
            self.meshed[i / 64] &= !(1 << (i % 64));
        }
        if let Some(a) = self.slots[i].idx.take() {
            self.idx.release(a);
            self.triangles -= self.slots[i].idx_count as u64 / 3;
        }
        self.slots[i].idx_count = 0;
        self.drop_blades(i);
        self.slots[i].turf = None;
        self.slots[i].blade_level = 0;
    }

    /// Give back a chunk's grass blades.
    fn drop_blades(&mut self, i: usize) {
        if let Some(a) = self.slots[i].blade_verts.take() {
            self.verts.release(a);
        }
        if let Some(a) = self.slots[i].blade_idx.take() {
            self.idx.release(a);
            self.triangles -= self.slots[i].blade_count as u64 / 3;
            self.redraw = true;
        }
        self.slots[i].blade_count = 0;
    }

    /// A chunk leaves its window: keep what it holds (see `kept`), if it had finished loading.
    fn keep(&mut self, ring: usize, i: usize) {
        let word = self.grid[i];
        let c = self.slots[i].coord;
        // (The finest ring only: see `kept`.)
        if ring != 0 || word == NOT_LOADED || c.x == i32::MIN || c.y < 0 {
            self.free_slot(i);
            return;
        }
        // The slot's books are closed as `free_slot` would, but its ranges in the pools stay taken.
        let empty = Slot { coord: c, ver: self.slots[i].ver, nodes: None, mats: None, verts: None, idx: None, idx_count: 0, one_sided: 0, water: 0, fade: false, overhang: 0.0, turf: None, blade_verts: None, blade_idx: None, blade_count: 0, blade_level: 0 };
        let slot = std::mem::replace(&mut self.slots[i], empty);
        if slot.nodes.is_some() {
            self.loaded_chunks -= 1;
        }
        self.meshed[i / 64] &= !(1 << (i % 64));
        self.triangles -= (slot.idx_count + slot.blade_count) as u64 / 3;
        let len = |a: Option<(u32, u32)>| a.map_or(0, |a| a.1 as u64);
        let bytes = len(slot.nodes) * 16 + len(slot.mats) * 4 + (len(slot.verts) + len(slot.blade_verts)) * 12 + (len(slot.idx) + len(slot.blade_idx)) * 2;
        self.kept_stamp += 1;
        self.kept_bytes += bytes;
        self.kept_order.insert(self.kept_stamp, (ring, c));
        if let Some(old) = self.kept.insert((ring, c), Kept { slot, word, bytes, stamp: self.kept_stamp }) {
            self.kept_order.remove(&old.stamp);
            self.give_up(old);
        }
        while self.kept_bytes > KEPT_BYTES || self.kept.len() > KEPT_CHUNKS {
            if !self.give_up_oldest() {
                break;
            }
        }
    }

    /// Release what a kept chunk holds in the pools.
    fn give_up(&mut self, k: Kept) {
        self.kept_bytes -= k.bytes;
        let s = k.slot;
        s.nodes.into_iter().for_each(|a| self.nodes.release(a));
        s.mats.into_iter().for_each(|a| self.mats.release(a));
        s.verts.into_iter().chain(s.blade_verts).for_each(|a| self.verts.release(a));
        s.idx.into_iter().chain(s.blade_idx).for_each(|a| self.idx.release(a));
    }

    fn give_up_oldest(&mut self) -> bool {
        let Some((_, key)) = self.kept_order.pop_first() else { return false };
        if let Some(k) = self.kept.remove(&key) {
            self.give_up(k);
        }
        true
    }

    /// A window comes over chunk `c` (slot `i`, empty, already named `c`):
    /// if it was kept, it is back as it was. Returns whether it was.
    fn take_back(&mut self, ring: usize, i: usize, c: IVec3) -> bool {
        let Some(k) = self.kept.remove(&(ring, c)) else { return false };
        self.kept_order.remove(&k.stamp);
        self.kept_bytes -= k.bytes;
        let ver = self.slots[i].ver;
        self.slots[i] = Slot { ver, ..k.slot };
        if self.slots[i].nodes.is_some() {
            self.loaded_chunks += 1;
        }
        self.triangles += (self.slots[i].idx_count + self.slots[i].blade_count) as u64 / 3;
        // (It is drawn once `pump` has told the GPU where it stands.)
        if self.slots[i].verts.is_some() {
            self.taken_back.push(i);
        }
        if self.set_grid(i, k.word) && ring + 1 < self.num_rings {
            self.fade_check.push((ring + 1, c >> 2i32));
        }
        self.taken_back_count += 1;
        true
    }

    /// How much of the GPU pools the chunks that left a window hold, in bytes.
    pub fn kept_bytes(&self) -> u64 {
        self.kept_bytes
    }

    /// Replace a chunk's grass blades.
    fn set_blades(&mut self, gpu: &mut Renderer, i: usize, level: u8, mesh: &BladeMesh) {
        self.drop_blades(i);
        self.slots[i].blade_level = level;
        if mesh.1.is_empty() {
            return;
        }
        // (Both reserved before either is written: growing replaces a buffer.)
        let va = Self::reserve(&mut self.verts, mesh.0.len(), |n| gpu.grow_verts(n));
        let ia = Self::reserve(&mut self.idx, mesh.1.len(), |n| gpu.grow_idx(n));
        let (Some(va), Some(ia)) = (va, ia) else {
            // No room: this chunk goes without blades.
            for (pool, a) in [(&mut self.verts, va), (&mut self.idx, ia)] {
                if let Some(a) = a {
                    pool.release(a);
                }
            }
            return;
        };
        gpu.write_verts(va.0, &mesh.0);
        gpu.write_idx(ia.0, &mesh.1);
        self.slots[i].blade_verts = Some(va);
        self.slots[i].blade_idx = Some(ia);
        self.slots[i].blade_count = mesh.1.len() as u32;
        self.triangles += mesh.1.len() as u64 / 3;
        self.redraw = true;
    }

    /// The density of grass blades a chunk should have now (see `update_detail`).
    fn blades_wanted(&self, ring: usize, cx: i32, cz: i32) -> u8 {
        self.detail_cols[ring].get(&(cx, cz)).copied().unwrap_or(0)
    }

    fn enqueue_blades(&mut self, ring: usize, cols: TurfColumns) {
        if cols.is_empty() {
            return;
        }
        let shared = self.shared.clone();
        let mut q = shared.queue.lock().unwrap();
        for ((cx, cz), turf) in cols {
            let key = self.priority(ring, cx, cz, When::Blades);
            q.push(Job { key, ring: ring as u32, level: self.base + ring as u32, mesh: self.mesh, detail: self.blades_wanted(ring, cx, cz), cx, cz, items: Vec::new(), turf, when: When::Blades });
            self.outstanding += 1;
            self.outstanding_in[ring] += 1;
        }
        drop(q);
        shared.cv.notify_all();
    }

    /// How soon a column should be generated: its distance from the camera in chunks.
    fn priority(&self, ring: usize, cx: i32, cz: i32, when: When) -> f32 {
        if when == When::Edit {
            // (A ring finer than 4 cm after the others here too: a tree that
            // is cut waits for those, not for it: see `remake_rings`.)
            return -1.0 + ring as f32 * 0.01 + if self.cell(ring) < 4 { 0.5 } else { 0.0 };
        }
        let size = (CHUNK * self.cell(ring)) as f64;
        let dx = (cx as f64 + 0.5) * size - self.cam.x;
        let dz = (cz as f64 + 0.5) * size - self.cam.z;
        let far = (dx * dx + dz * dz).sqrt();
        // A ring finer than 4 cm waits for all the others, nearest first by
        // the 4 cm ring's chunks: it is three times the work of the 4 cm
        // ring for each metre walked, and the 4 cm ring stands in for it and
        // looks alike. Ahead of the others, by its own chunks, it held the
        // 4 cm ring back: running at 7.2 m/s (`--run 7.2 --metres 120`)
        // that ring had chunks missing within its reach for 35 % of the way,
        // as near as 8.3 m, and the 16 cm ring showed in its place. Behind
        // the 4 cm ring's reach only, 35 % still, as near as 17.7 m (a 1 cm
        // job started in a lull holds a thread when the next 4 cm slab comes).
        // Last, 8 %, nearest at 28.6 m: as with 4 cm cells the finest (7 %,
        // 28 m). The 1 cm ring itself then misses 11 % of the way at a walk
        // instead of 9 %.
        let key = if self.cell(ring) < 4 { far / (CHUNK * 4) as f64 + FINEST_AFTER } else { far / size };
        key as f32 + if when == When::Blades { 1000.0 } else { 0.0 }
    }

    fn enqueue(&mut self, ring: usize, cols: Columns, when: When) {
        if cols.is_empty() {
            return;
        }
        let shared = self.shared.clone();
        let mut q = shared.queue.lock().unwrap();
        for ((cx, cz), items) in cols {
            let key = self.priority(ring, cx, cz, when);
            let detail = self.blades_wanted(ring, cx, cz);
            q.push(Job { key, ring: ring as u32, level: self.base + ring as u32, mesh: self.mesh, detail, cx, cz, items, turf: Vec::new(), when });
            self.outstanding += 1;
            self.outstanding_in[ring] += 1;
        }
        drop(q);
        shared.cv.notify_all();
    }

    /// Drop queued work nobody is waiting for any more (the window moved on,
    /// or a newer request replaced it) and re-sort the rest by distance from
    /// where the camera is now. Without this, flying fast leaves the workers
    /// busy with chunks that are thrown away while the ones in view wait.
    fn prune_queue(&mut self) {
        let shared = self.shared.clone();
        let mut q = shared.queue.lock().unwrap();
        let jobs = std::mem::take(&mut *q).into_vec();
        for mut job in jobs {
            let ring = job.ring as usize;
            job.items.retain(|&(cy, ver)| self.current(ring, IVec3::new(job.cx, cy, job.cz), ver));
            job.turf.retain(|&(cy, ver, _)| self.current(ring, IVec3::new(job.cx, cy, job.cz), ver));
            job.detail = self.blades_wanted(ring, job.cx, job.cz);
            // (Blades that are no longer wanted at all were given back at once: see `update_detail`.)
            if job.items.is_empty() && (job.turf.is_empty() || job.detail == 0) {
                self.outstanding -= 1;
                self.outstanding_in[ring] -= 1;
                continue;
            }
            job.key = self.priority(ring, job.cx, job.cz, job.when);
            q.push(job);
        }
    }

    /// Move a ring's window: slots that left are freed, slots that entered are queued.
    fn shift(&mut self, ring: usize, origin: IVec3) {
        self.origins[ring] = origin;
        let mut cols = Columns::new();
        let mut turfs = TurfColumns::new();
        let w = self.width(ring);
        for y in 0..w {
            for z in 0..w {
                for x in 0..w {
                    let c = origin + IVec3::new(x, y, z);
                    let i = self.slot_index(ring, c);
                    if self.slots[i].coord == c {
                        continue;
                    }
                    self.keep(ring, i);
                    self.slots[i].coord = c;
                    self.slots[i].ver = self.slots[i].ver.wrapping_add(1);
                    if c.y < 0 {
                        self.set_grid(i, EMPTY); // below the world floor
                    } else if self.take_back(ring, i, c) {
                        // Its grass may be wanted at another density by now.
                        let want = self.blades_wanted(ring, c.x, c.z);
                        if let Some(turf) = self.slots[i].turf.clone()
                            && self.slots[i].blade_level != want
                        {
                            if want == 0 {
                                self.drop_blades(i);
                                self.slots[i].blade_level = 0;
                            } else {
                                turfs.entry((c.x, c.z)).or_default().push((c.y, self.slots[i].ver, turf));
                            }
                        }
                    } else {
                        self.set_grid(i, NOT_LOADED);
                        cols.entry((c.x, c.z)).or_default().push((c.y, self.slots[i].ver));
                    }
                }
            }
        }
        // Most of the ring changed: send its grid whole, and look at every
        // fade flag that depends on this window again.
        self.full[ring] = true;
        self.dirty[ring].clear();
        if ring + 1 < self.num_rings {
            self.fade_rescan[ring + 1] = true;
        }
        self.enqueue(ring, cols, When::New);
        self.enqueue_blades(ring, turfs);
    }

    /// Recentre the rings on the camera (position in cm).
    pub fn set_camera(&mut self, cam: DVec3) {
        self.cam = cam;
        if self.mesh && self.base <= crate::flow::L {
            crate::flow::camera(cam, &self.ops);
        }
        let mut moved = false;
        for ring in 0..self.num_rings {
            let size = (CHUNK * self.cell(ring)) as f64;
            let cc = (cam / size).floor().as_ivec3();
            let half = IVec3::splat(self.width(ring) / 2);
            let centre = self.origins[ring] + half;
            // Windows move in steps of 4 chunks, with hysteresis, so the
            // coarse occupancy mask stays aligned and nothing thrashes.
            if !self.inited || (cc - centre).abs().max_element() > 2 {
                let origin = (cc - half + IVec3::splat(2)).div_euclid(IVec3::splat(4)) * 4;
                if !self.inited || origin != self.origins[ring] {
                    self.shift(ring, origin);
                    moved = true;
                }
            }
        }
        self.inited = true;
        if self.update_detail() || moved {
            self.prune_queue();
        }
    }

    /// Real grass blades are only worth their memory near the camera, so
    /// only the nearest columns carry them: at full density close by (2),
    /// thinned out with wider blades further off (1). Blades have shrunk into
    /// the ground by the outer distance, so their coming and going does not
    /// show.
    ///
    /// Every ring of 4 cm cells or finer has them, out to the same distances
    /// (in cm), so that where a 1 cm ring hands over to the 4 cm ring the
    /// grass goes on alike. (They were the finest ring's alone, out to a
    /// number of its chunks: with 1 cm cells that was 3 to 8 m, and the
    /// 4 cm ring beyond had none, a square edge in the grass.)
    /// Returns true if any column was queued again.
    fn update_detail(&mut self) -> bool {
        let mut any = false;
        for ring in 0..self.num_rings {
            if self.mesh && self.cell(ring) <= 4 {
                any |= self.update_detail_ring(ring);
            }
        }
        any
    }

    fn update_detail_ring(&mut self, ring: usize) -> bool {
        // In cm: a column gains a level inside the first distance and only
        // loses it again outside the second. (4, 6) and (10, 12) chunks of
        // the 4 cm ring.
        const FULL: (i32, i32) = (1024, 1536);
        const THIN: (i32, i32) = (2560, 3072);
        let size = CHUNK * self.cell(ring);
        let (full, thin) = ((FULL.0 / size, FULL.1 / size), (THIN.0 / size, THIN.1 / size));
        let c = ((self.cam.x / size as f64).floor() as i32, (self.cam.z / size as f64).floor() as i32);
        if self.detail_centre[ring] == Some(c) {
            return false;
        }
        self.detail_centre[ring] = Some(c);
        let mut changed: Vec<(i32, i32)> = Vec::new();
        let mut cols: Vec<(i32, i32)> = self.detail_cols[ring].keys().copied().collect();
        // (No further than the ring's window reaches.)
        let reach = thin.0.min(self.width(ring) / 2 + 1);
        for dz in -reach..=reach {
            for dx in -reach..=reach {
                if !self.detail_cols[ring].contains_key(&(c.0 + dx, c.1 + dz)) {
                    cols.push((c.0 + dx, c.1 + dz));
                }
            }
        }
        for k in cols {
            let d = (k.0 - c.0).abs().max((k.1 - c.1).abs());
            let now = self.detail_cols[ring].get(&k).copied().unwrap_or(0);
            let want = if d <= full.0 || (now == 2 && d <= full.1) {
                2
            } else if d <= thin.0 || (now >= 1 && d <= thin.1) {
                1
            } else {
                0
            };
            if want != now {
                if want == 0 {
                    self.detail_cols[ring].remove(&k);
                } else {
                    self.detail_cols[ring].insert(k, want);
                }
                changed.push(k);
            }
        }
        // Their blades are made again (the old ones stay visible meanwhile),
        // or given back at once where none are wanted any more. Chunks still
        // to come get the level of the moment they are made, and are looked
        // at again when they arrive (`pump`).
        let o = self.origins[ring];
        let mut cols = TurfColumns::new();
        for (cx, cz) in changed {
            let want = self.blades_wanted(ring, cx, cz);
            for y in o.y.max(0)..o.y + self.width(ring) {
                let cc = IVec3::new(cx, y, cz);
                if !self.in_window(ring, cc) {
                    continue;
                }
                let i = self.slot_index(ring, cc);
                let Some(turf) = self.slots[i].turf.clone() else { continue };
                if want == 0 {
                    self.drop_blades(i);
                    self.slots[i].blade_level = 0;
                } else if self.slots[i].blade_level != want {
                    cols.entry((cx, cz)).or_default().push((y, self.slots[i].ver, turf));
                }
            }
        }
        let any = !cols.is_empty();
        self.enqueue_blades(ring, cols);
        any
    }

    /// How far from the camera (cm, measured along the axes) ring `ring` is
    /// always fully inside its window. Rings cross-fade just inside this.
    pub fn fade_radius(&self, ring: usize) -> f32 {
        if ring + 1 >= self.num_rings {
            return 0.0; // the outermost ring never fades out
        }
        ((self.width(ring) / 2 - 3) * CHUNK * self.cell(ring)) as f32 * 0.97
    }

    /// Should this chunk fade out toward the camera? Yes if the finer ring has it covered.
    fn wants_fade(&self, ring: usize, c: IVec3) -> bool {
        ring > 0 && self.in_window(ring - 1, c * 4) && self.group_ready(ring - 1, c * 4)
    }

    /// Per-ring shader constants for a camera position.
    pub fn ring_uniforms(&self, cam: DVec3) -> [RingU; MAX_RINGS] {
        let mut out = [RingU::default(); MAX_RINGS];
        for (l, u) in out.iter_mut().enumerate().take(self.num_rings) {
            let s = self.cell(l) as f64;
            let o = self.origins[l];
            let local = (cam - (o * CHUNK).as_dvec3() * s) / s;
            u.cam = local.as_vec3().to_array();
            u.cell = s as f32;
            u.fade = self.fade_radius(l);
            u.origin = o.to_array();
            u.chunks = self.width(l) as u32;
            if l + 1 < self.num_rings {
                // p(l+1) = p(l) / 4 + to_next
                u.to_next = (o * 16 - self.origins[l + 1] * 64).as_vec3().to_array();
            }
        }
        out
    }

    /// Reserve `len` units in a pool, growing the pool if it is full.
    fn reserve(pool: &mut RangeAlloc, len: usize, mut grow: impl FnMut(u64) -> Option<u32>) -> Option<(u32, u32)> {
        loop {
            if let Some(a) = pool.alloc(len as u32) {
                return Some(a);
            }
            pool.grow(grow(pool.cap as u64 + len as u64)?);
        }
    }

    /// Put a finished chunk into the GPU pools. Returns its grid word, or None
    /// if a pool is full (nothing stays reserved in that case).
    fn upload(&mut self, gpu: &mut Renderer, i: usize, ring: usize, c: IVec3, d: &ChunkData) -> Option<u32> {
        // Reserve everything first (growing replaces a buffer, so it must
        // happen before writing), and give it all back if anything fails.
        let mut got: [Option<(u32, u32)>; 4] = [None; 4];
        let mut ok = true;
        if !d.nodes.is_empty() {
            got[0] = Self::reserve(&mut self.nodes, d.nodes.len(), |n| gpu.grow_nodes(n));
            got[1] = Self::reserve(&mut self.mats, d.mats.len() / 4, |n| gpu.grow_mats(n));
            ok &= got[0].is_some() && got[1].is_some();
        }
        if !d.idx.is_empty() {
            got[2] = Self::reserve(&mut self.verts, d.verts.len(), |n| gpu.grow_verts(n));
            got[3] = Self::reserve(&mut self.idx, d.idx.len(), |n| gpu.grow_idx(n));
            ok &= got[2].is_some() && got[3].is_some();
        }
        if !ok {
            let pools = [&mut self.nodes, &mut self.mats, &mut self.verts, &mut self.idx];
            for (pool, a) in pools.into_iter().zip(got) {
                if let Some(a) = a {
                    pool.release(a);
                }
            }
            return None;
        }
        let mut word = EMPTY;
        if let (Some(na), Some(ma)) = (got[0], got[1]) {
            self.slots[i].nodes = Some(na);
            self.slots[i].mats = Some(ma);
            self.loaded_chunks += 1;
            // Turn chunk-local pointers into pool pointers.
            let fixed: Vec<Node> = d
                .nodes
                .iter()
                .map(|n| {
                    let mut n = *n;
                    n.child += if n.info & LEAF_FLAG != 0 { ma.0 * 4 } else { na.0 };
                    n
                })
                .collect();
            gpu.write_nodes(na.0, &fixed);
            gpu.write_mats(ma.0, &d.mats);
            word = na.0;
        }
        if let (Some(va), Some(ia)) = (got[2], got[3]) {
            self.slots[i].verts = Some(va);
            self.meshed[i / 64] |= 1 << (i % 64);
            self.slots[i].idx = Some(ia);
            self.slots[i].idx_count = d.idx.len() as u32;
            self.slots[i].one_sided = d.one_sided;
            self.slots[i].water = d.water;
            self.slots[i].overhang = d.overhang * self.cell(ring) as f32;
            gpu.write_verts(va.0, &d.verts);
            gpu.write_idx(ia.0, &d.idx);
            if !d.rests.is_empty() {
                gpu.write_rests(i, &d.rests);
            }
            let fade = self.wants_fade(ring, c);
            self.slots[i].fade = fade;
            gpu.write_instance(i, [c.x, c.y, c.z, ring as i32 | (fade as i32) << 8]);
            self.triangles += d.idx.len() as u64 / 3;
            self.slots[i].turf = d.grass.clone();
            self.set_blades(gpu, i, d.blade_level, &d.blades);
        }
        Some(word)
    }

    /// Apply finished chunks (up to a time budget) and upload what changed.
    /// Returns true if the scene changed.
    pub fn pump(&mut self, gpu: &mut Renderer, budget: Duration) -> bool {
        // The running water's surface, when the simulation has a new one (flow.rs).
        if let Some(m) = crate::flow::take_volume() {
            gpu.set_volume(&m.fill, &m.kind, &m.boxes, m.used);
        }
        self.reflood(false);
        let t0 = Instant::now();
        let mut changed = std::mem::take(&mut self.redraw);
        for i in std::mem::take(&mut self.taken_back) {
            // (Unless it left again, or was replaced, before this came round.)
            if self.slots[i].verts.is_some() && self.meshed[i / 64] >> (i % 64) & 1 == 0 {
                let (ring, c) = (self.ring_of(i), self.slots[i].coord);
                let fade = self.wants_fade(ring, c);
                self.slots[i].fade = fade;
                gpu.write_instance(i, [c.x, c.y, c.z, ring as i32 | (fade as i32) << 8]);
                self.meshed[i / 64] |= 1 << (i % 64);
                changed = true;
            }
        }
        let mut late = vec![TurfColumns::new(); self.num_rings];
        while let Ok(res) = self.rx.try_recv() {
            self.outstanding -= 1;
            let ring = res.ring as usize;
            self.outstanding_in[ring] -= 1;
            for (cy, ver, data) in res.chunks {
                let c = IVec3::new(res.cx, cy, res.cz);
                if res.failed || !self.current(ring, c, ver) {
                    continue; // the window moved on, or an edit superseded this result
                }
                let i = self.slot_index(ring, c);
                self.free_slot(i);
                let word = match &data {
                    None => EMPTY,
                    Some(d) => self.upload(gpu, i, ring, c, d).or_else(|| {
                        // No room: not while chunks that left are kept.
                        if self.kept.is_empty() {
                            return None;
                        }
                        while self.give_up_oldest() {}
                        self.upload(gpu, i, ring, c, d)
                    }).unwrap_or_else(|| {
                        if !self.oom_warned {
                            self.oom_warned = true;
                            eprintln!("GPU pool is full: some chunks stay at coarser detail (try --ring 16)");
                        }
                        NOT_LOADED // keep using the coarser ring here
                    }),
                };
                // If this completed (or broke) a group, the coarser chunk over it changes its fade.
                if self.set_grid(i, word) && ring + 1 < self.num_rings {
                    self.fade_check.push((ring + 1, c >> 2i32));
                }
                changed = true;
                // Made for a level of grass that has changed since it was asked for?
                let want = self.blades_wanted(ring, c.x, c.z);
                if let Some(turf) = self.slots[i].turf.clone()
                    && self.slots[i].blade_level != want
                {
                    if want == 0 {
                        self.drop_blades(i);
                        self.slots[i].blade_level = 0;
                    } else {
                        late[ring].entry((c.x, c.z)).or_default().push((cy, ver, turf));
                    }
                }
            }
            for (cy, ver, level, mesh) in res.blades {
                let c = IVec3::new(res.cx, cy, res.cz);
                let i = self.slot_index(ring, c);
                // (Not if the chunk was replaced meanwhile, or another level is wanted by now.)
                if self.current(ring, c, ver) && self.slots[i].verts.is_some() && level == self.blades_wanted(ring, c.x, c.z) && level != self.slots[i].blade_level {
                    self.set_blades(gpu, i, level, &mesh);
                }
            }
            if t0.elapsed() > budget {
                break;
            }
        }
        for (ring, cols) in late.into_iter().enumerate() {
            self.enqueue_blades(ring, cols);
        }
        changed |= std::mem::take(&mut self.redraw);
        self.flush(gpu) || changed
    }

    fn update_fade(&mut self, gpu: &Renderer, ring: usize, i: usize) {
        if self.slots[i].verts.is_none() {
            return;
        }
        let c = self.slots[i].coord;
        let fade = self.wants_fade(ring, c);
        if fade != self.slots[i].fade {
            self.slots[i].fade = fade;
            gpu.write_instance(i, [c.x, c.y, c.z, ring as i32 | (fade as i32) << 8]);
        }
    }

    /// Make a ring's GPU grid words: for each EMPTY slot, how many layers of
    /// chunks around it are EMPTY as well. Beyond the ring's edge counts as
    /// empty: a ray that gets there goes on in the next ring anyway.
    fn fill_grid_gpu(&mut self, ring: usize) {
        let r = self.width(ring) as usize;
        let o = self.origins[ring];
        // King's moves to the nearest chunk that is not EMPTY, for the window
        // with a border of one chunk all round (so no edge tests below).
        let p = r + 2;
        let far = EMPTY_FAR + 1;
        let mut steps = vec![far; p * p * p];
        let mut slot_of = vec![0u32; r * r * r];
        for y in 0..r {
            for z in 0..r {
                let row = self.slot_index(ring, o + IVec3::new(0, y as i32, z as i32)) & !(r - 1);
                let x0 = (o.x & (r as i32 - 1)) as usize;
                for x in 0..r {
                    let i = row + ((x0 + x) & (r - 1));
                    slot_of[x + r * (z + r * y)] = i as u32;
                    if self.grid[i] != EMPTY {
                        steps[(x + 1) + p * ((z + 1) + p * (y + 1))] = 0;
                    }
                }
            }
        }
        // One sweep forward and one back, each looking at the 13 neighbours
        // already visited.
        let mut before = [0usize; 13];
        let mut n = 0;
        for d in 0..27 {
            let off = (d % 3) + p * (d / 3 % 3) + p * p * (d / 9);
            if off < 1 + p + p * p {
                before[n] = 1 + p + p * p - off;
                n += 1;
            }
        }
        for back in [false, true] {
            for y in 1..=r {
                for z in 1..=r {
                    for x in 1..=r {
                        let (x, y, z) = if back { (r + 1 - x, r + 1 - y, r + 1 - z) } else { (x, y, z) };
                        let k = x + p * (z + p * y);
                        let mut best = steps[k];
                        if best == 0 {
                            continue;
                        }
                        for &d in &before {
                            best = best.min(steps[if back { k + d } else { k - d }] + 1);
                        }
                        steps[k] = best;
                    }
                }
            }
        }
        for y in 0..r {
            for z in 0..r {
                for x in 0..r {
                    let i = slot_of[x + r * (z + r * y)] as usize;
                    let v = self.grid[i];
                    let layers = steps[(x + 1) + p * ((z + 1) + p * (y + 1))].saturating_sub(1).min(EMPTY_FAR);
                    self.grid_gpu[i] = if v == EMPTY { EMPTY_NEAR | layers as u32 } else { v };
                }
            }
        }
    }

    /// Send what changed to the GPU: grid words, the occupancy mask, fade flags.
    fn flush(&mut self, gpu: &Renderer) -> bool {
        let mut any = false;
        for ring in 0..self.num_rings {
            let (base, per_ring) = (self.ring_base(ring), self.per_ring(ring));
            let mut dirty = std::mem::take(&mut self.dirty[ring]);
            let due = self.near_wait[ring] == 1;
            self.near_wait[ring] = self.near_wait[ring].saturating_sub(1);
            if self.full[ring] || self.near_dirty[ring] || due {
                self.full[ring] = false;
                self.near_dirty[ring] = false;
                self.near_wait[ring] = 0;
                self.fill_grid_gpu(ring);
                gpu.write_grid(base, &self.grid_gpu[base..base + per_ring]);
                any = true;
            } else if !dirty.is_empty() {
                // None of these stopped being EMPTY, so the layer counts
                // around them still hold.
                for &i in &dirty {
                    let v = self.grid[i as usize];
                    self.grid_gpu[i as usize] = if v == EMPTY { EMPTY_NEAR } else { v };
                }
                if dirty.len() > per_ring / 16 {
                    gpu.write_grid(base, &self.grid_gpu[base..base + per_ring]);
                    dirty.clear();
                }
                // Write runs of neighbouring words together.
                dirty.sort_unstable();
                dirty.dedup();
                let mut k = 0;
                while k < dirty.len() {
                    let mut e = k + 1;
                    while e < dirty.len() && dirty[e] <= dirty[e - 1] + 8 {
                        e += 1;
                    }
                    let (a, b) = (dirty[k] as usize, dirty[e - 1] as usize + 1);
                    gpu.write_grid(a, &self.grid_gpu[a..b]);
                    k = e;
                }
                any = true;
            }
            dirty.clear();
            self.dirty[ring] = dirty; // keep the allocation
        }
        for ring in 1..self.num_rings {
            if std::mem::take(&mut self.fade_rescan[ring]) {
                let base = self.ring_base(ring);
                for i in base..base + self.per_ring(ring) {
                    self.update_fade(gpu, ring, i);
                }
            }
        }
        for (ring, c) in std::mem::take(&mut self.fade_check) {
            if self.in_window(ring, c) {
                self.update_fade(gpu, ring, self.slot_index(ring, c));
            }
        }
        any
    }

    /// Record an edit and regenerate every resident chunk it touches, at every level.
    pub fn edit(&mut self, op: Op) {
        self.ops.write().unwrap().push(op);
        self.invalidate(&[op]);
        crate::flow::edited(op);
    }

    /// Where a lake has gone on into a hole, or left one (flow.rs), the chunks are made again:
    /// the lake's surface is theirs. `now`: without waiting for more to change.
    pub fn reflood(&mut self, now: bool) {
        if let Some([x0, z0, x1, z1]) = crate::flow::flood_changes(now) {
            let r = (x1 - x0).max(z1 - z0) as f32 * 0.5;
            self.invalidate(&[Op { c: IVec3::new((x0 + x1) / 2, t::WATER as i32 - 8, (z0 + z1) / 2), r, mat: t::AIR, shape: crate::chunk::BOX }]);
        }
    }

    /// Regenerate the resident chunks these edits touch. Each chunk is queued
    /// once, however many of the edits touch it.
    fn invalidate(&mut self, ops: &[Op]) {
        let boxes: Vec<(IVec3, IVec3)> = ops
            .iter()
            .map(|op| {
                let r = IVec3::splat(op.r.ceil().min(1e9) as i32);
                (op.c.saturating_sub(r), op.c.saturating_add(r))
            })
            .collect();
        self.remake(&boxes);
    }

    /// Regenerate the resident chunks that these boxes (cm) touch: what is in them is
    /// no longer what the chunks were made from.
    pub fn remake(&mut self, boxes: &[(IVec3, IVec3)]) {
        self.remake_rings(&vec![boxes.to_vec(); self.num_rings], false);
    }

    /// As `remake`, with boxes of each ring's own (`per_ring[ring]`): for a
    /// thing that is not the same shapes at every level (a tree, fall.rs).
    /// With `hide_finest`, the chunks of a ring finer than 4 cm to be made
    /// again are not drawn meanwhile: the 4 cm ring stands in for them, as
    /// it does for those not yet loaded. Something that waits for what is
    /// made again (`coarse_outstanding`) then need not wait for them.
    pub fn remake_rings(&mut self, per_ring: &[Vec<(IVec3, IVec3)>], hide_finest: bool) {
        // The chunks that left a window and that these boxes touch are no longer what they were.
        let stale: Vec<(usize, IVec3)> = self
            .kept
            .keys()
            .filter(|(ring, c)| {
                let s = self.cell(*ring) as i64;
                let size = CHUNK as i64 * s;
                per_ring[*ring].iter().any(|(lo, hi)| (0..3).all(|a| (hi[a] as i64 + 2 * s).div_euclid(size) >= c[a] as i64 && (lo[a] as i64 - 2 * s).div_euclid(size) <= c[a] as i64))
            })
            .copied()
            .collect();
        for key in stale {
            if let Some(k) = self.kept.remove(&key) {
                self.kept_order.remove(&k.stamp);
                self.give_up(k);
            }
        }
        for ring in 0..self.num_rings {
            let s = self.cell(ring) as i64;
            let size = CHUNK as i64 * s;
            let (wlo, whi) = (self.origins[ring].max(IVec3::new(i32::MIN, 0, i32::MIN)), self.origins[ring] + IVec3::splat(self.width(ring) - 1));
            let mut chunks: HashSet<IVec3> = HashSet::new();
            for (lo, hi) in &per_ring[ring] {
                // 64-bit, and clamped to the window: a far-away or huge box costs nothing.
                let axis = |a: usize| (((lo[a] as i64 - 2 * s).div_euclid(size).max(wlo[a] as i64)) as i32, ((hi[a] as i64 + 2 * s).div_euclid(size).min(whi[a] as i64)) as i32);
                let (x, y, z) = (axis(0), axis(1), axis(2));
                for cy in y.0..=y.1 {
                    for cz in z.0..=z.1 {
                        for cx in x.0..=x.1 {
                            chunks.insert(IVec3::new(cx, cy, cz));
                        }
                    }
                }
            }
            let hide = hide_finest && self.cell(ring) < 4 && ring + 1 < self.num_rings;
            let mut cols = Columns::new();
            for c in chunks {
                let i = self.slot_index(ring, c);
                if hide && self.set_grid(i, NOT_LOADED) {
                    self.fade_check.push((ring + 1, c >> 2i32));
                }
                // The old version stays visible until the new one arrives.
                self.slots[i].ver = self.slots[i].ver.wrapping_add(1);
                cols.entry((c.x, c.z)).or_default().push((c.y, self.slots[i].ver));
            }
            self.enqueue(ring, cols, When::Edit);
        }
        self.prune_queue();
    }

    /// Put a mesh that is not a chunk of the world's into the GPU pools, to be drawn
    /// with the chunks: a chunk-sized part of a piece of a tree on its way down
    /// (fall.rs), made as the chunk `c` of the finest ring and drawn with the pose of
    /// body `body` (see `vs` in mesh.wgsl). Returns its number, or None if there is
    /// no room for it.
    /// `c` is a chunk of ring `ring`'s level. The mesh is drawn as that ring's chunks are,
    /// handing over to the finer ring and the coarser by its distance pixel by pixel
    /// (`fs` in mesh.wgsl): where it is now, wherever its pose has taken it.
    #[allow(clippy::too_many_arguments)]
    /// `fade_in`: a finer ring has its own mesh of the same thing near the
    /// camera, and this one gives way to it there, as the world's chunks do.
    pub fn add_loose(&mut self, gpu: &mut Renderer, c: IVec3, ring: usize, fade_in: bool, body: u32, verts: &[chunk::Vert], idx: &[u16], one_sided: u32) -> Option<usize> {
        let k = self.loose.iter().position(Option::is_none).or_else(|| {
            (self.loose.len() < crate::gpu::LOOSE_INSTANCES).then(|| {
                self.loose.push(None);
                self.loose.len() - 1
            })
        })?;
        let va = Self::reserve(&mut self.verts, verts.len(), |n| gpu.grow_verts(n))?;
        let Some(ia) = Self::reserve(&mut self.idx, idx.len(), |n| gpu.grow_idx(n)) else {
            self.verts.release(va);
            return None;
        };
        gpu.write_verts(va.0, verts);
        gpu.write_idx(ia.0, idx);
        gpu.write_instance(self.slots.len() + k, [c.x, c.y, c.z, ring as i32 | (fade_in as i32) << 8 | (body as i32) << 16]);
        self.loose[k] = Some(Loose { verts: va, idx: ia, idx_count: idx.len() as u32, one_sided });
        self.redraw = true;
        Some(k)
    }

    /// Take a mesh given to `add_loose` away again.
    pub fn free_loose(&mut self, k: usize) {
        if let Some(l) = self.loose.get_mut(k).and_then(Option::take) {
            self.verts.release(l.verts);
            self.idx.release(l.idx);
            self.redraw = true;
        }
    }

    /// Replace all edits (after loading a save) and regenerate what they touch.
    pub fn set_ops(&mut self, new_ops: Vec<Op>) {
        let new = OpLog::from_ops(new_ops);
        let mut touched = new.all().to_vec();
        let old = std::mem::replace(&mut *self.ops.write().unwrap(), new);
        touched.extend_from_slice(old.all());
        self.invalidate(&touched);
        crate::flow::reloaded();
    }

    /// Chunk jobs still waiting in the rings of 4 cm and coarser.
    pub fn coarse_outstanding(&self) -> usize {
        (0..self.num_rings).filter(|&r| self.cell(r) >= 4).map(|r| self.outstanding_in[r]).sum()
    }

    pub fn gpu_bytes_used(&self) -> u64 {
        self.nodes.used as u64 * 16 + self.mats.used as u64 * 4 + self.verts.used as u64 * 12 + self.idx.used as u64 * 2
    }

    /// Triangles resident per ring (for diagnostics).
    pub fn ring_triangles(&self) -> Vec<u64> {
        (0..self.num_rings).map(|r| self.slots[self.ring_base(r)..self.ring_base(r) + self.per_ring(r)].iter().map(|s| (s.idx_count + s.blade_count) as u64 / 3).sum()).collect()
    }

    /// How near the camera (cm, along the axes, as the hand-over between
    /// rings measures it) the nearest group of chunks of `ring` is that has
    /// not all loaded, among those within 10 m of the camera's height. Where
    /// that is less than `fade_radius`, the coarser ring is standing in for
    /// this one in view. (For `--run`, which measures how streaming keeps up.)
    pub fn nearest_unready(&self, ring: usize) -> f32 {
        let size = (CHUNK * self.cell(ring)) as f64 * 4.0;
        let o = self.origins[ring] >> 2i32;
        let mut best = f32::MAX;
        let w4 = self.width(ring) / 4;
        for y in 0..w4 {
            for z in 0..w4 {
                for x in 0..w4 {
                    let g = o + IVec3::new(x, y, z);
                    if self.group_ready(ring, g * 4) {
                        continue;
                    }
                    let lo = (g.as_dvec3() * size - self.cam).as_vec3();
                    let hi = lo + Vec3::splat(size as f32);
                    if lo.y > 1000.0 || hi.y < -1000.0 {
                        continue;
                    }
                    best = best.min(lo.max(-hi).max(Vec3::ZERO).max_element());
                }
            }
        }
        best
    }

    fn group_ready(&self, ring: usize, c: IVec3) -> bool {
        self.not_loaded[self.group_index(ring, c)] == 0
    }

    /// Chunk meshes to draw this frame, culled to the view frustum.
    ///
    /// Each ring hands over to the next coarser one at a fixed distance from
    /// the camera, with a cross-fade over the last fifth of that distance
    /// (done per pixel in the mesh shader). So a ring's chunks are drawn out to
    /// its hand-over distance, and the coarser ring's chunks from where the
    /// fade begins. A fine chunk is only used once its whole 4x4x4 group has
    /// loaded; until then the coarser chunk is drawn in full.
    ///
    /// With `occluders`, chunks hidden behind nearer things a frame or two
    /// ago are left out too (see occlusion.rs). Returns how many.
    pub fn draw_list(&self, view: &View, out: &mut Vec<Draw>, occluders: Option<&Occluders>) -> usize {
        let mut hidden = 0;
        let View { pos: cam, fwd, right, up, tan_x, tan_y } = *view;
        out.clear();
        let mut found: Vec<(f32, Draw)> = Vec::new();
        let (sec_x, sec_y) = ((1.0 + tan_x * tan_x).sqrt(), (1.0 + tan_y * tan_y).sqrt());
        for ring in 0..self.num_rings {
            let s = self.cell(ring) as f64;
            let size = CHUNK as f64 * s;
            let radius = (size * 0.9 + 4.0 * s) as f32;
            let outer = self.fade_radius(ring);
            let inner = if ring > 0 { self.fade_radius(ring - 1) * 0.8 } else { 0.0 };
            // Only the slots that hold a mesh, in slot order.
            let (first, end) = (self.ring_base(ring), self.ring_base(ring) + self.per_ring(ring));
            let words = first / 64..end.div_ceil(64);
            let slots_with_mesh = words.flat_map(|w| {
                let mut bits = self.meshed[w];
                std::iter::from_fn(move || {
                    (bits != 0).then(|| {
                        let i = w * 64 + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        i
                    })
                })
            });
            for i in slots_with_mesh.filter(|i| (first..end).contains(i)) {
                let slot = &self.slots[i];
                let (Some(va), Some(ia)) = (slot.verts, slot.idx) else { continue };
                // Its leaf cards can hang out of it: it is drawn if they can be
                // seen. (Judged by its box alone, the leaves of chunks just off
                // the screen, behind something or past the hand-over were not
                // drawn where they hung in view.)
                let out = slot.overhang;
                let c = slot.coord;
                if ring + 1 < self.num_rings && !self.group_ready(ring, c) {
                    continue;
                }
                // Nearest and farthest point of the chunk from the camera, along the axes.
                let lo = (c.as_dvec3() * size - cam).as_vec3();
                let hi = lo + Vec3::splat(size as f32);
                let nearest = lo.max(-hi).max(Vec3::ZERO).max_element();
                let farthest = lo.abs().max(hi.abs()).max_element();
                if (outer > 0.0 && nearest - out > outer) || (slot.fade && farthest + out < inner) {
                    continue;
                }
                let centre = (lo + hi) * 0.5;
                let z = centre.dot(fwd);
                let radius = radius + out;
                if z < -radius || centre.dot(right).abs() - z * tan_x > radius * sec_x || centre.dot(up).abs() - z * tan_y > radius * sec_y {
                    continue;
                }
                // Not the chunks around the camera: they are what hides the rest.
                if let Some(o) = occluders
                    && nearest > size as f32
                {
                    let pad = 4.0 * s + 60.0 + out as f64;
                    let lo = c.as_dvec3() * size;
                    if o.hides(lo - pad, lo + size + pad, cam) {
                        hidden += 1;
                        continue;
                    }
                }
                found.push((z, Draw { first_index: ia.0, index_count: slot.idx_count, one_sided: slot.one_sided, water: slot.water, base_vertex: va.0 as i32, instance: i as u32 }));
                if let (Some(bv), Some(bi)) = (slot.blade_verts, slot.blade_idx) {
                    found.push((z, Draw { first_index: bi.0, index_count: slot.blade_count, one_sided: 0, water: 0, base_vertex: bv.0 as i32, instance: i as u32 }));
                }
            }
        }
        // Nearest first: what is drawn later and lies behind is then rejected
        // by the depth test before any shading work is spent on it.
        found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        out.extend(found.into_iter().map(|(_, d)| d));
        // What is on its way down: few, and never hidden for long.
        for (k, l) in self.loose.iter().enumerate() {
            if let Some(l) = l {
                out.push(Draw { first_index: l.idx.0, index_count: l.idx_count, one_sided: l.one_sided, water: 0, base_vertex: l.verts.0 as i32, instance: (self.slots.len() + k) as u32 });
            }
        }
        hidden
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random allocate / release / grow: ranges never overlap, the books
    /// balance, and when everything is released the pool is one free range again.
    #[test]
    fn allocator_never_overlaps_and_merges_back() {
        let mut a = RangeAlloc::new(4096, 16);
        let mut live: Vec<(u32, u32)> = Vec::new();
        let mut seed = 1u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(747796405).wrapping_add(2891336453);
            seed >> 12
        };
        for step in 0..20000 {
            if rnd() % 5 < 3 {
                match a.alloc(1 + rnd() % 300) {
                    Some(r) => {
                        assert!(r.0 + r.1 <= a.cap && r.0 % 16 == 0 && r.1 % 16 == 0);
                        assert!(live.iter().all(|l| r.0 + r.1 <= l.0 || l.0 + l.1 <= r.0), "step {step}: {r:?} overlaps a live range");
                        live.push(r);
                    }
                    None => a.grow(a.cap + 1024),
                }
            } else if !live.is_empty() {
                let k = rnd() as usize % live.len();
                a.release(live.swap_remove(k));
            }
            assert_eq!(a.used, live.iter().map(|l| l.1).sum::<u32>());
            assert_eq!(a.free.len(), a.by_len.len());
        }
        for r in live.drain(..) {
            a.release(r);
        }
        assert_eq!(a.used, 0);
        assert_eq!(a.free.iter().map(|(&o, &l)| (o, l)).collect::<Vec<_>>(), vec![(0, a.cap)]);
    }

    #[test]
    fn allocator_takes_the_smallest_hole_that_fits() {
        let mut a = RangeAlloc::new(1024, 16);
        let big = a.alloc(256).unwrap();
        let _keep1 = a.alloc(16).unwrap();
        let small = a.alloc(64).unwrap();
        let _keep2 = a.alloc(16).unwrap();
        a.release(big);
        a.release(small);
        assert_eq!(a.alloc(48).unwrap().0, small.0, "should reuse the 64-unit hole, not split the 256-unit one");
    }
}
