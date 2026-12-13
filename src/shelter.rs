//! Where rain and snow cannot fall: a small map, kept round the camera, of
//! how high the topmost solid thing stands in each 32 cm column (a roof,
//! rock, the ground). The display shader draws no drop or flake below it,
//! so it stays dry inside the house and under a built shelter.
//!
//! Trees are not such cover. A tree lets some of the snow through, and
//! what it keeps off it keeps off gradually: under a crown the map says
//! how much of a tree is overhead (0 to 1, blurred over a metre and a
//! half), and the shader leaves out that share of the flakes, each at its
//! own moment. (Trees used to count as roofs: the snow stopped dead at the
//! outline of every crown and bough.)
//!
//! The map covers 20 m square and wraps: a column keeps its slot while the
//! camera moves, and only columns that come into range are looked up. The
//! look-ups use the walker's occupancy (the same voxels you walk on) and are
//! spread over frames, a fraction of a millisecond each.

use crate::edits::OpLog;
use crate::walk::Walker;
use glam::DVec3;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// Columns along one side of the map, and a column's width in cm. (The
/// display shader has the same two numbers: SHELTER_N, SHELTER_COL.)
pub const N: i32 = 64;
pub const COL: i32 = 32;
/// Nothing above: rain falls all the way down.
const OPEN: f32 = -1.0e9;
/// How far above and below the camera a column is searched, and in what steps (cm).
const UP: f64 = 1200.0;
const DOWN: f64 = 400.0;
const STEP: f64 = 16.0;
/// The level of the voxels looked up: 4 cm, whatever the finest ring is.
///
/// With 1 cm rings (`--base 0`) the map used to read 1 cm voxels too: its
/// 20 x 20 x 16 m are some 25 000 chunks of 64 cm, and building it took
/// 6.86 s against 0.37 s at 4 cm, for the same answers (no column differed
/// in being covered or open, none in height by more than 32 cm). 16 cm was
/// tried as well (0.09 s) and is too coarse: it misses the thin shell of the
/// house roof, and some 50 columns under it got the floor as their cover,
/// 3.4 m lower, so that it rained in the room.
const LEVEL: u32 = 1;

pub struct Shelter {
    walker: Walker,
    /// Per slot: the height (cm) below which nothing falls.
    top: Vec<f32>,
    /// Per slot: 1 if a tree stands over it.
    tree: Vec<f32>,
    /// Per slot: the world column it holds (x = i32::MIN: none yet).
    col: Vec<(i32, i32)>,
    next: usize,
}

impl Shelter {
    pub fn new(ops: Arc<RwLock<OpLog>>) -> Self {
        let mut walker = Walker::new(LEVEL, ops);
        walker.mask_cap = 2400; // the map spans some 600 chunks of 4 cm cells
        let n = (N * N) as usize;
        Shelter { walker, top: vec![OPEN; n], tree: vec![0.0; n], col: vec![(i32::MIN, 0); n], next: 0 }
    }

    pub fn share_ops(&mut self, ops: Arc<RwLock<OpLog>>) {
        self.walker.share_ops(ops);
        self.world_changed();
    }

    /// Something was dug or built: every column is looked up again (the old
    /// answers stay in use until then, so nothing blinks).
    pub fn world_changed(&mut self) {
        self.walker.world_changed();
        self.col.fill((i32::MIN, 0));
    }

    /// (the height below which nothing falls, whether a tree stands over the column)
    fn look_up(&mut self, cx: i32, cz: i32, cam_y: f64) -> (f32, f32) {
        let (x, z) = ((cx as f64 + 0.5) * COL as f64, (cz as f64 + 0.5) * COL as f64);
        let mut y = cam_y + UP;
        let mut tree = 0.0;
        while y > cam_y - DOWN {
            let p = DVec3::new(x, y, z);
            if self.walker.solid(p) {
                if !self.walker.in_tree(p) {
                    return ((y + STEP) as f32, tree);
                }
                tree = 1.0;
            }
            y -= STEP;
        }
        (OPEN, tree)
    }

    /// The map as the shader gets it: the heights, then how much tree is
    /// overhead, averaged over seven columns each way (a metre to each
    /// side), so that the snow thins out toward a trunk and does not stop
    /// at a line.
    pub fn for_gpu(&self) -> Vec<f32> {
        let n = N as usize;
        let mut out = self.top.clone();
        let blur = |src: &[f32], step: usize| -> Vec<f32> {
            (0..n * n)
                .map(|slot| {
                    let (i, j) = (slot % n, slot / n);
                    (0..7).map(|k| if step == 1 { src[(i + n + k - 3) % n + j * n] } else { src[i + ((j + n + k - 3) % n) * n] }).sum::<f32>() / 7.0
                })
                .collect()
        };
        out.extend(blur(&blur(&self.tree, 1), n));
        out
    }

    /// Bring the map up to date round `cam`. With a `budget` it stops when
    /// the time is used up and goes on next frame; without, it does all of it.
    pub fn update(&mut self, cam: DVec3, budget: Option<Duration>) {
        let start = Instant::now();
        let first = ((cam.x / COL as f64).floor() as i32 - N / 2, (cam.z / COL as f64).floor() as i32 - N / 2);
        // The world column a slot should hold now.
        let wanted = |slot: usize| {
            let (i, j) = (slot as i32 % N, slot as i32 / N);
            (first.0 + (i - first.0).rem_euclid(N), first.1 + (j - first.1).rem_euclid(N))
        };
        let n = self.top.len();
        // Columns that have just come into range: open until looked up, and looked up first.
        let mut missing = Vec::new();
        for slot in 0..n {
            let w = wanted(slot);
            if self.col[slot] != w {
                if self.col[slot].0 != i32::MIN {
                    self.top[slot] = OPEN;
                    self.tree[slot] = 0.0;
                }
                self.col[slot] = (i32::MIN, 0);
                missing.push(slot);
            }
        }
        let out_of_time = |done: usize| budget.is_some_and(|b| done % 8 == 0 && start.elapsed() > b);
        for (done, slot) in missing.into_iter().enumerate() {
            if out_of_time(done + 1) {
                return;
            }
            let w = wanted(slot);
            (self.top[slot], self.tree[slot]) = self.look_up(w.0, w.1, cam.y);
            self.col[slot] = w;
        }
        // Then the others in turn: the camera's height changes what is within reach.
        let turns = if budget.is_some() { n / 16 } else { 0 };
        for done in 0..turns {
            if out_of_time(done + 1) {
                return;
            }
            let slot = self.next;
            self.next = (self.next + 1) % n;
            let w = wanted(slot);
            (self.top[slot], self.tree[slot]) = self.look_up(w.0, w.1, cam.y);
        }
    }
}
