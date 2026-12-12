//! Rivers: where they run, how wide, deep and fast they are.
//!
//! Like the rest of the world, a river is a pure function of position: the
//! land is cut into squares a kilometre across, each of which may hold one
//! spring (its place and whether it is there come from a hash). From a
//! spring a way down to a lake is found over the land as it would be
//! without rivers (`trace`). Courses are worked out when first asked for
//! and kept.
//!
//! From its course a river gets its shape. It carries more water the longer
//! it has run; where the land is steep it is narrow, shallow and fast (a
//! torrent), where it is nearly level it is wide, deep and slow (Manning's
//! formula, as for a real stream), and on the steepest stretches its bed is
//! cut into steps: pools with a fall from one to the next.
//!
//! Three things read the courses:
//! - the terrain generator cuts the bed and its banks into the land
//!   (`carve`), at every level of detail;
//! - each chunk's mesh gets the water's surface (`top_at`, used by
//!   `chunk::water_mesh`): its height, its velocity, how far across the
//!   stream a point is, which composite.wgsl shades;
//! - walking asks how high the water stands (`level_at`).
//!
//! The lakes are not here: they are still everything below `terrain::WATER`.

use crate::terrain as t;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

/// A square of land that may hold one spring, cm.
const TILE: i32 = 102_400;
/// A course is followed in steps this long, cm, and no further than this many of them.
const STEP: f32 = 400.0;
const MAX_NODES: usize = 800;
/// Tiles this many squares away can send a river here.
const TILES_AWAY: i32 = (ROUTE * ROUTE_REACH + 60_000) / TILE + 1;
/// The bank's crest stands this far outside the water's edge, cm, and this high above the water.
const LEVEE: f32 = 80.0;
// (40 cm, two and a half of the running water's cells (flow.rs): with 7 cm, less
// than one cell, the bank was not there for it and the brook ran out over the meadow.)
const LEVEE_UP: f32 = 40.0;
/// The widest a river and its banks reach from the middle of the stream, cm.
const CORRIDOR: f32 = 2400.0;
/// Segments are filed by squares this wide, cm.
const CELL: i32 = 6400;
/// A spring by the home lake, so that a river is in view from where the
/// program starts: (x, z) in cm.
/// A second river by the house, laid by hand: down the grassy slope east
/// of it and into the lake (metres; x, z).
const HOME_BROOK: [(i32, i32); 7] = [(50, 330), (25, 352), (0, 376), (-25, 402), (-36, 432), (-46, 460), (-58, 495)];
const HOME_SPRING: (i32, i32) = (-30_000, 100_000);

/// A point of a river's course.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub x: f64,
    pub z: f64,
    /// The bed in the middle of the stream, and the water's surface, cm.
    pub bed: f32,
    pub top: f32,
    /// Half the stream's width, cm.
    pub half: f32,
    /// How fast the water runs, cm/s.
    pub speed: f32,
    /// Which river it belongs to, and which of its points it is.
    pub river: u32,
    pub k: u32,
}

/// The river at a point: what `at` returns.
#[derive(Clone, Copy, Debug)]
pub struct At {
    pub bed: f32,
    pub top: f32,
    pub half: f32,
    pub speed: f32,
    /// How far the point is from the middle of the stream, cm.
    pub r: f32,
    /// The way the water runs (x, z), a unit vector.
    #[cfg_attr(not(test), allow(dead_code))]
    pub dir: (f32, f32),
    /// Which stretch of its river (the point at its upper end; 0 is the spring).
    pub k: u32,
    /// Which river.
    pub river: u32,
}

type Seg = (Node, Node);

static TILES: LazyLock<RwLock<HashMap<(i32, i32), Arc<Vec<Vec<Node>>>>>> = LazyLock::new(Default::default);
static CELLS: LazyLock<RwLock<HashMap<(i32, i32), Arc<Vec<Seg>>>>> = LazyLock::new(Default::default);

fn rnd(h: u32, shift: u32) -> f32 {
    ((h >> shift) & 1023) as f32 / 1023.0
}

/// The land without its rivers, cm.
fn land(x: f64, z: f64) -> f32 {
    t::natural_height(x.round() as i32, z.round() as i32)
}

/// The way a river takes is looked for on a grid of squares this wide, cm,
/// no further than this many squares from the spring.
const ROUTE: i32 = 4800;
const ROUTE_REACH: i32 = 50;

/// Follows the water down from a spring to a lake. None if it comes to
/// nothing: no lake within reach, a way that would need a gorge, or one
/// through the house.
///
/// Letting the water run straight downhill does not work on this land: it
/// is full of hollows with no way out, and the stream went round and round
/// in the first one. So the way is planned instead: the cheapest way from
/// the spring to any lake, where every metre climbed costs as much as 30 m
/// of detour (Dijkstra's search over a coarse grid). That follows the
/// valleys and goes round the rises; the few metres it still has to climb
/// are cut through, since the bed only ever goes down.
fn trace(sx: i32, sz: i32, seed: u32) -> Option<Vec<Node>> {
    use std::cmp::Reverse;
    let (ox, oz) = (sx.div_euclid(ROUTE), sz.div_euclid(ROUTE));
    let n = (2 * ROUTE_REACH + 1) as usize;
    let centre = |i: i32, j: i32| (((ox + i - ROUTE_REACH) * ROUTE + ROUTE / 2) as f64, ((oz + j - ROUTE_REACH) * ROUTE + ROUTE / 2) as f64);
    let mut height = vec![f32::NAN; n * n];
    let mut cost = vec![u32::MAX; n * n];
    let mut from = vec![u32::MAX; n * n];
    let mut queue = std::collections::BinaryHeap::new();
    let start = (ROUTE_REACH as usize) * n + ROUTE_REACH as usize;
    cost[start] = 0;
    queue.push(Reverse((0u32, start as u32)));
    let mut mouth = None;
    while let Some(Reverse((c, k))) = queue.pop() {
        let k = k as usize;
        if c > cost[k] {
            continue;
        }
        let (i, j) = ((k % n) as i32, (k / n) as i32);
        let mut h_at = |i: i32, j: i32| {
            let k = j as usize * n + i as usize;
            if height[k].is_nan() {
                let (x, z) = centre(i, j);
                height[k] = land(x, z);
            }
            height[k]
        };
        let h = h_at(i, j);
        if h < t::WATER - 60.0 {
            mouth = Some(k);
            break;
        }
        for (di, dj) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let (a, b) = (i + di, j + dj);
            if a < 0 || b < 0 || a >= n as i32 || b >= n as i32 {
                continue;
            }
            let run = ROUTE as f32 * if di != 0 && dj != 0 { 1.414 } else { 1.0 };
            let step = c + (run + 30.0 * (h_at(a, b) - h).max(0.0)) as u32;
            let q = b as usize * n + a as usize;
            if step < cost[q] {
                cost[q] = step;
                from[q] = k as u32;
                queue.push(Reverse((step, q as u32)));
            }
        }
    }
    // The way found, from the spring down, through the middles of its squares.
    let mut way = Vec::new();
    let mut k = mouth?;
    loop {
        way.push(centre((k % n) as i32, (k / n) as i32));
        if k == start {
            break;
        }
        k = from[k] as usize;
    }
    way.reverse();
    way[0] = (sx as f64, sz as f64);
    course(way, seed)
}

/// A river along a way given as a few points from the spring down to a
/// lake (cm): its bed, its water, its pools and falls.
fn course(mut way: Vec<(f64, f64)>, seed: u32) -> Option<Vec<Node>> {
    // Its corners are rounded off (each corner cut twice over, three times)...
    for _ in 0..3 {
        let mut next = vec![way[0]];
        for w in way.windows(2) {
            next.push((w[0].0 * 0.75 + w[1].0 * 0.25, w[0].1 * 0.75 + w[1].1 * 0.25));
            next.push((w[0].0 * 0.25 + w[1].0 * 0.75, w[0].1 * 0.25 + w[1].1 * 0.75));
        }
        next.push(*way.last().unwrap());
        way = next;
    }
    // ...and it is walked in even steps, wandering a few metres to either
    // side: a stream is never straight.
    let mut path: Vec<(f64, f64, f32, f32)> = Vec::new();   // (x, z, bed, land)
    let (mut along, mut bed) = (0.0f32, f32::MAX);
    let mut left = 0.0f32;
    for w in way.windows(2) {
        let (ex, ez) = ((w[1].0 - w[0].0) as f32, (w[1].1 - w[0].1) as f32);
        let len = (ex * ex + ez * ez).sqrt();
        while left < len {
            let wander = (t::noise2i((along * 0.37) as i32, (seed & 0xFFF) as i32, 2200, seed) * 500.0 + t::noise2i((along * 0.37) as i32, 77, 700, seed ^ 5) * 160.0)
                * t::smoothstep(0.0, 4000.0, along);
            let (x, z) = (w[0].0 + (ex * left / len - ez / len * wander) as f64, w[0].1 + (ez * left / len + ex / len * wander) as f64);
            if t::near_house(x as i32, z as i32, 3500) {
                return None;
            }
            let h = land(x, z);
            // The bed only ever goes down: across a rise it cuts a gorge. (Not too deep a one.)
            bed = (bed - 0.0006 * STEP).min(h - 25.0);
            if h - bed > 1400.0 || path.len() >= MAX_NODES {
                return None;
            }
            path.push((x, z, bed, h));
            left += STEP;
            along += STEP;
        }
        left -= len;
    }
    if path.len() < 40 {
        return None;
    }
    let in_lake = 1;
    let n = path.len();
    // The fall of each stretch, evened out over some 30 m: what the width,
    // the depth and the speed go by.
    let slope: Vec<f32> = (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(4), (i + 4).min(n - 1));
            ((path[a].2 - path[b].2) / ((b - a) as f32 * STEP)).max(0.0015)
        })
        .collect();
    // On the steepest stretches the bed is cut into steps 1.6 m high: pools
    // and falls. (Still only ever going down.)
    let mut low = f32::MAX;
    for (p, s) in path.iter_mut().zip(&slope) {
        let stepped = (p.2 / 160.0).floor() * 160.0;
        low = low.min(t::lerp(p.2, stepped, t::smoothstep(0.07, 0.13, *s)));
        p.2 = low;
    }
    let mut nodes = Vec::with_capacity(n);
    for (i, (p, s)) in path.iter().zip(&slope).enumerate() {
        // How much water (m3/s): a little at the spring, more with every
        // kilometre run. Width from that; depth and speed by Manning's
        // formula for a bed of stones and boulders.
        let q = 0.35 + 3.0 * (i as f32 * STEP / 100_000.0);
        let wide = 2.3 * q.sqrt() * (s / 0.02).powf(-0.16).clamp(0.6, 1.8);   // m
        let deep = (q * 0.08 / (wide * s.sqrt())).powf(0.6);                  // m
        let speed = q / (wide * deep);                                         // m/s
        // The last stretch before a hollow swallows the stream narrows to nothing.
        let end = if in_lake == 0 { t::smoothstep(0.0, 6.0, (n - 1 - i) as f32) } else { 1.0 };
        nodes.push(Node { x: p.0, z: p.1, bed: p.2 - deep * 100.0, top: p.2, half: (wide * 50.0 * end).max(15.0), speed: speed * 100.0, river: 0, k: 0 });
    }
    Some(nodes)
}

/// The rivers that rise in a square of land.
fn tile(tx: i32, tz: i32) -> Arc<Vec<Vec<Node>>> {
    if let Some(r) = TILES.read().unwrap().get(&(tx, tz)) {
        return r.clone();
    }
    let mut out = Vec::new();
    if t::scene() == t::Scene::World {
        let h = t::hash3(tx, 0x51F, tz, t::SEED ^ 0x7A7E5);
        let (sx, sz) = (tx * TILE + (rnd(h, 0) * TILE as f32) as i32, tz * TILE + (rnd(h, 10) * TILE as f32) as i32);
        // A spring rises on a hillside: well above the lakes, below the high snows.
        let up = t::natural_height(sx, sz);
        if rnd(h, 20) < 0.6 && up > t::WATER + 2500.0 && up < 26000.0 {
            out.extend(trace(sx, sz, h));
        }
        let home = HOME_SPRING;
        if (home.0.div_euclid(TILE), home.1.div_euclid(TILE)) == (tx, tz) {
            out.extend(trace(home.0, home.1, 0x40E));
        }
        if ((HOME_BROOK[0].0 * 100).div_euclid(TILE), (HOME_BROOK[0].1 * 100).div_euclid(TILE)) == (tx, tz) {
            out.extend(course(HOME_BROOK.iter().map(|p| (p.0 as f64 * 100.0, p.1 as f64 * 100.0)).collect(), 0xB200C));
        }
    }
    for (n, course) in out.iter_mut().enumerate() {
        let id = t::hash3(tx, n as i32, tz, 0x21FE2);
        for (k, node) in course.iter_mut().enumerate() {
            (node.river, node.k) = (id, k as u32);
        }
    }
    TILES.write().unwrap().entry((tx, tz)).or_insert(Arc::new(out)).clone()
}

/// The stretches of river that come within reach of a filing square.
fn cell(cx: i32, cz: i32) -> Arc<Vec<Seg>> {
    thread_local! {
        static LAST: std::cell::RefCell<Option<((i32, i32), Arc<Vec<Seg>>)>> = const { std::cell::RefCell::new(None) };
    }
    if let Some(hit) = LAST.with(|l| l.borrow().as_ref().filter(|(k, _)| *k == (cx, cz)).map(|(_, v)| v.clone())) {
        return hit;
    }
    let found = CELLS.read().unwrap().get(&(cx, cz)).cloned();
    let segs = found.unwrap_or_else(|| {
        let (lo, hi) = ((cx * CELL) as f64 - CORRIDOR as f64, (cz * CELL) as f64 - CORRIDOR as f64);
        let (lo2, hi2) = (lo + CELL as f64 + 2.0 * CORRIDOR as f64, hi + CELL as f64 + 2.0 * CORRIDOR as f64);
        let (tx, tz) = ((cx * CELL).div_euclid(TILE), (cz * CELL).div_euclid(TILE));
        let mut out = Vec::new();
        for dz in -TILES_AWAY..=TILES_AWAY {
            for dx in -TILES_AWAY..=TILES_AWAY {
                for river in tile(tx + dx, tz + dz).iter() {
                    for w in river.windows(2) {
                        let (a, b) = (w[0], w[1]);
                        if a.x.max(b.x) >= lo && a.x.min(b.x) < lo2 && a.z.max(b.z) >= hi && a.z.min(b.z) < hi2 {
                            out.push((a, b));
                        }
                    }
                }
            }
        }
        CELLS.write().unwrap().entry((cx, cz)).or_insert(Arc::new(out)).clone()
    });
    LAST.with(|l| *l.borrow_mut() = Some(((cx, cz), segs.clone())));
    segs
}

/// The river at (x, z) cm, if one runs within `CORRIDOR` of it.
pub fn at(x: f64, z: f64) -> Option<At> {
    let segs = cell((x as i32).div_euclid(CELL), (z as i32).div_euclid(CELL));
    let mut best: Option<(f32, At)> = None;
    for (a, b) in segs.iter() {
        let (ex, ez) = ((b.x - a.x) as f32, (b.z - a.z) as f32);
        let (px, pz) = ((x - a.x) as f32, (z - a.z) as f32);
        let len2 = ex * ex + ez * ez;
        let u = ((px * ex + pz * ez) / len2).clamp(0.0, 1.0);
        let r = ((px - ex * u).powi(2) + (pz - ez * u).powi(2)).sqrt();
        if r > CORRIDOR {
            continue;
        }
        // Where the bed drops by a step from one point to the next, it does
        // so over a fifth of the way: a fall, not a ramp.
        let v = if a.top - b.top > 60.0 { t::smoothstep(0.4, 0.6, u) } else { u };
        // The banks are not ruled lines: the stream is wider here, narrower there.
        let (xi, zi) = (x as i32, z as i32);
        let half = t::lerp(a.half, b.half, u) * (1.0 + 0.30 * t::noise2i(xi, zi, 230, t::SEED ^ 0x3B1) + 0.14 * t::noise2i(xi, zi, 70, t::SEED ^ 0x3B2));
        let key = r - half;
        if best.as_ref().is_none_or(|(k, _)| key < *k) {
            let len = len2.sqrt();
            best = Some((key, At { bed: t::lerp(a.bed, b.bed, v), top: t::lerp(a.top, b.top, v), half, speed: t::lerp(a.speed, b.speed, u), r, dir: (ex / len, ez / len), k: a.k, river: a.river }));
        }
    }
    best.map(|(_, a)| a)
}

/// The land's height at (x, z) with the river's bed and banks cut into it:
/// `h` is the height without them.
pub fn carve(x: i32, z: i32, h: f32) -> f32 {
    let Some(a) = at(x as f64, z as f64) else { return h };
    // Across the stream: a rounded bed, the water's edge, then a low bank
    // just above the water (so the stream cannot spill where the land beside
    // it is lower), and from its crest a slope up (or down) to the land.
    // (The bed is uneven: shoals and holes, a third of the depth up or down.)
    let uneven = (a.top - a.bed) * (0.34 * t::noise2i(x, z, 120, t::SEED ^ 0x3B3) + 0.2 * t::noise2i(x, z, 41, t::SEED ^ 0x3B4));
    let shape = if a.r < a.half { (a.bed + uneven + (a.top - a.bed - uneven) * (a.r / a.half).powi(2)).min(a.top) } else { a.top + LEVEE_UP * t::smoothstep(a.half, a.half + LEVEE, a.r) };
    let slope = 100.0 + (h - a.top).clamp(0.0, 1300.0);
    t::lerp(shape, h, t::smoothstep(a.half + LEVEE, a.half + LEVEE + slope, a.r))
}

/// Is (x, z) in a river or on its bank? (No tree grows there.)
/// Is (x, z) within `clear` cm of a river's bank?
pub fn near_bed(x: i32, z: i32, clear: f32) -> bool {
    at(x as f64, z as f64).is_some_and(|a| a.r < a.half + LEVEE + clear)
}

pub fn in_bed(x: i32, z: i32) -> bool {
    at(x as f64, z as f64).is_some_and(|a| a.r < a.half + LEVEE + 150.0)
}

/// What the ground is in a river's bed and at the water's edge, if (x, z)
/// is there: bare rock where the water is fast, gravel where it is slow.
pub fn bed_kind(x: i32, z: i32) -> Option<u8> {
    at(x as f64, z as f64).filter(|a| a.r < a.half + 35.0).map(|a| if a.speed > 130.0 { t::K_ROCK } else { t::K_SAND })
}

/// Does a river's generated course run through or near this rectangle (cm)?
pub fn near_box(x0: i32, z0: i32, x1: i32, z1: i32) -> bool {
    (z0.div_euclid(CELL)..=z1.div_euclid(CELL)).any(|cz| (x0.div_euclid(CELL)..=x1.div_euclid(CELL)).any(|cx| !cell(cx, cz).is_empty()))
}

/// Every river that rises within `tiles` squares of (x, z): for the map
/// (`--river-map` in lib.rs).
pub fn courses_near(x: i32, z: i32, tiles: i32) -> Vec<Vec<Node>> {
    let (tx, tz) = (x.div_euclid(TILE), z.div_euclid(TILE));
    let mut out = Vec::new();
    for dz in -tiles..=tiles {
        for dx in -tiles..=tiles {
            out.extend(tile(tx + dx, tz + dz).iter().cloned());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rivers_only_run_downhill() {
        let rivers = courses_near(HOME_SPRING.0, HOME_SPRING.1, 2);
        assert!(!rivers.is_empty(), "no river near the home lake");
        for r in &rivers {
            for w in r.windows(2) {
                assert!(w[1].top <= w[0].top, "a river climbs from {} to {}", w[0].top, w[1].top);
                assert!(w[0].top > w[0].bed && w[0].half > 0.0 && w[0].speed > 0.0);
            }
        }
    }

    #[test]
    fn the_bed_is_under_the_water_and_the_bank_above_it() {
        let rivers = courses_near(HOME_SPRING.0, HOME_SPRING.1, 0);
        let n = rivers[0][rivers[0].len() / 2];
        let a = at(n.x, n.z).expect("the river is not found on its own course");
        assert!(a.r < 1.0);
        let h = carve(n.x as i32, n.z as i32, a.top + 300.0);
        assert!(h < a.top, "the bed ({h}) is not under the water ({})", a.top);
        // Either side there is a bank standing above the water, even where
        // the land beside the stream is lower than it.
        for side in [-1.0f32, 1.0] {
            let crest = (0..150)
                .map(|k| {
                    let d = side * k as f32 * 10.0;
                    carve((n.x + (-a.dir.1 * d) as f64) as i32, (n.z + (a.dir.0 * d) as f64) as i32, a.top - 500.0)
                })
                .fold(f32::MIN, f32::max);
            assert!(crest > a.top, "no bank above the water ({crest} against {})", a.top);
        }
    }
}
