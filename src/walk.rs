//! Walking: gravity and collision against the same voxels the renderer shows.
//!
//! The player is a 1.75 m tall, 36 cm wide column of sample points. Occupancy
//! comes from `chunk_mask` at the finest level, cached per chunk, so walls,
//! trees, dug holes and built blocks all block or carry the player exactly as
//! they appear.

use crate::chunk::{chunk_mask, Mask};
use crate::edits::OpLog;
use crate::terrain::{self as t, Tile, CHUNK, PAD};
use glam::{DVec3, IVec3};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

pub const EYE: f64 = 165.0;
/// The slowest the view goes to its place above the feet, cm/s (see `step`).
const EYE_LEAST: f64 = 20.0;
const RADIUS: f64 = 18.0;
const STEP_UP: f64 = 44.0;
/// The longest move made in one go, cm. Faster movement is split into
/// several such moves, so nothing thinner than the body can be skipped over
/// when falling fast or when a frame takes long.
const MAX_MOVE: f64 = 8.0;

pub struct Walker {
    level: u32,
    tiles: HashMap<(i32, i32), std::sync::Arc<Tile>>,
    masks: HashMap<IVec3, Mask>,
    ops: Arc<RwLock<OpLog>>,
    /// Vertical speed, cm/s.
    pub vy: f64,
    pub on_ground: bool,
    /// True height of the feet. The view follows it smoothly, so 4 cm steps in
    /// the voxels don't shake the camera.
    feet_y: Option<f64>,
    /// How many chunks' occupancy is kept before all of it is thrown away.
    pub mask_cap: usize,
    /// In the water: the speed one wishes to go up (down to dive), cm/s. Nothing: one floats up.
    pub dive: f64,
    /// How far the lakes have frozen over, 0 to 1 (weather.rs).
    pub ice: f32,
    /// Is the lake frozen where the feet are? (Worked out once a frame.)
    frozen: bool,
}

impl Walker {
    /// `ops` is the edit log shared with the streamer.
    pub fn new(level: u32, ops: Arc<RwLock<OpLog>>) -> Self {
        Walker { level, tiles: HashMap::new(), masks: HashMap::new(), ops, vy: 0.0, on_ground: false, feet_y: None, mask_cap: 600, dive: 0.0, ice: 0.0, frozen: false }
    }

    /// Follow another edit log (the streamer's, once it exists).
    pub fn share_ops(&mut self, ops: Arc<RwLock<OpLog>>) {
        self.ops = ops;
        self.masks.clear();
    }

    /// Call when the world was edited: cached occupancy is thrown away.
    pub fn world_changed(&mut self) {
        self.masks.clear();
    }

    /// Is this point in a tree (trunk, bough or mass of foliage)?
    pub fn in_tree(&mut self, p: DVec3) -> bool {
        let size = (CHUNK * t::cell_size(self.level)) as f64;
        let (cx, cz) = ((p.x / size).floor() as i32, (p.z / size).floor() as i32);
        let level = self.level;
        let tile = self.tiles.entry((cx, cz)).or_insert_with(|| t::shared_tile(level, cx, cz));
        let q = p.as_vec3();
        tile.feats.iter().any(|f| matches!(f.mat, t::BARK..=t::NEEDLES | t::TWIG..=t::PINE_BARK) && f.dist(q) < 12.0)
    }

    pub fn solid(&mut self, p: DVec3) -> bool {
        // (Frozen running water carries, as it is drawn: see flow.rs.)
        if self.ice >= crate::flow::FREEZES && crate::flow::ice_at(p) {
            return true;
        }
        let s = t::cell_size(self.level) as f64;
        let v = (p / s).floor().as_ivec3();
        let cc = v.div_euclid(IVec3::splat(CHUNK));
        if self.masks.len() > self.mask_cap {
            self.masks.clear();
            self.tiles.clear();
        }
        let (level, ops) = (self.level, &self.ops);
        let tiles = &mut self.tiles;
        let mask = self.masks.entry(cc).or_insert_with(|| {
            let tile = tiles.entry((cc.x, cc.z)).or_insert_with(|| t::shared_tile(level, cc.x, cc.z));
            let size = CHUNK * t::cell_size(level);
            let near = ops.read().unwrap().query(cc * size - IVec3::splat(size), (cc + IVec3::ONE) * size + IVec3::splat(size));
            chunk_mask(level, cc, tile, &near)
        });
        match mask {
            Mask::Air => false,
            Mask::Solid => true,
            Mask::Mixed(cols) => {
                let q = v - cc * CHUNK + IVec3::ONE;
                (cols[q.x as usize + q.z as usize * PAD] >> q.y) & 1 == 1
            }
        }
    }

    /// Is there room for the body with its feet at `feet`? Checked from knee
    /// height up, so low bumps don't block (they are stepped onto instead).
    fn fits(&mut self, feet: DVec3) -> bool {
        for h in [STEP_UP + 4.0, 80.0, 120.0, 160.0, 174.0] {
            for (ox, oz) in [(0.0, 0.0), (RADIUS, 0.0), (-RADIUS, 0.0), (0.0, RADIUS), (0.0, -RADIUS)] {
                if self.solid(feet + DVec3::new(ox, h, oz)) {
                    return false;
                }
            }
        }
        true
    }

    /// Height of the ground under the feet: the top of the highest solid cell
    /// between knee height and a little below the feet.
    fn ground(&mut self, feet: DVec3) -> Option<f64> {
        let s = t::cell_size(self.level) as f64;
        let mut best: Option<f64> = None;
        for (ox, oz) in [(0.0, 0.0), (RADIUS * 0.6, 0.0), (-RADIUS * 0.6, 0.0), (0.0, RADIUS * 0.6), (0.0, -RADIUS * 0.6)] {
            let mut y = feet.y + STEP_UP;
            while y > feet.y - 6.0 {
                if self.solid(DVec3::new(feet.x + ox, y, feet.z + oz)) {
                    let top = ((y / s).floor() + 1.0) * s;
                    best = Some(best.map_or(top, |b: f64| b.max(top)));
                    break;
                }
                y -= s;
            }
        }
        best
    }

    /// Advance one frame. `eye` is the camera position, `wish` the desired
    /// horizontal velocity (cm/s). Returns the new camera position.
    pub fn step(&mut self, eye: DVec3, wish: DVec3, jump: bool, dt: f64) -> DVec3 {
        let mut feet = DVec3::new(eye.x, self.feet_y.unwrap_or(eye.y - EYE), eye.z);
        // The ground of the columns round this one is made ready on another thread: made
        // here when the feet came into a new column, it was 2.7 ms of that frame.
        let size = (CHUNK * t::cell_size(self.level)) as f64;
        let (cx, cz) = ((feet.x / size).floor() as i32, (feet.z / size).floor() as i32);
        for (dx, dz) in (-1..=1).flat_map(|dz| (-1..=1).map(move |dx| (dx, dz))) {
            if !self.tiles.contains_key(&(cx + dx, cz + dz)) {
                t::want_tile(self.level, cx + dx, cz + dz);
            }
        }
        self.frozen = self.ice > 0.0 && self.frozen_at(feet);
        // (Whoever stood in a stream when it froze is on its ice, not in it.)
        if self.ice >= crate::flow::FREEZES {
            let mut up = 0.0;
            while up < 300.0 && crate::flow::ice_at(feet + DVec3::Y * (up + STEP_UP + 4.0)) {
                up += 4.0;
            }
            feet.y += up;
        }
        let fastest = wish.length().max(self.vy.abs() + 1500.0 * dt);
        let n = ((fastest * dt / MAX_MOVE).ceil() as usize).clamp(1, 64);
        for _ in 0..n {
            feet = self.substep(feet, wish, jump, dt / n as f64);
        }

        // The view follows the feet smoothly, but never slower than EYE_LEAST,
        // so that it arrives. Closing a share of the gap each frame never
        // quite does: after a run the eye was a few cm from its place and
        // crept there for half a second. All that time the camera counted as
        // moving, by far less than a pixel, and the picture, which no longer
        // moved to the eye, kept the shimmer of a moving one (the speckle
        // where one ring hands over to the next, fine foliage); then it went
        // calm all at once. Measured at 144 frames a second on crowns 30 m
        // off, in 4 px blocks, 1.5 % of them changed by more than 4 of 255
        // each frame until the camera stood: for 59 frames after the feet
        // stopped with the eye 4 cm away, and 68 with it 10 cm away. With
        // this, 21 and 30, in which the eye can be seen to move. (At 8 cm/s,
        // 30 and 39. Putting the eye in its place once within 0.1 cm: 38
        // and 47.)
        let first = self.feet_y.is_none();
        self.feet_y = Some(feet.y);
        let target = feet.y + EYE;
        let gap = target - eye.y;
        let view = if first { target } else { eye.y + gap.signum() * (gap.abs() * (dt * 14.0).min(1.0)).max(EYE_LEAST * dt).min(gap.abs()) };
        DVec3::new(feet.x, view, feet.z)
    }

    /// The level of the lake over a place, if there is one: as it was made, or where it has
    /// gone on into a hole opened to it (flow.rs). A hole dug lower than the lakes stand is dry.
    fn lake(feet: DVec3) -> Option<f32> {
        let (x, z) = (feet.x.floor() as i32, feet.z.floor() as i32);
        t::lake_level(t::surface_height(x, z)).or(crate::flow::flooded_at(x, z).then_some(t::WATER))
    }

    /// Is the lake frozen over the feet? As it is drawn (composite.wgsl): where the water is
    /// no deeper than a depth that grows with the cold, the shallows first. The drawn edge
    /// of the ice wanders by a noise that is not known here: this is the least it reaches,
    /// so one never stands on open water, and may go through the last of the ice at its edge.
    fn frozen_at(&mut self, feet: DVec3) -> bool {
        let Some(water) = Self::lake(feet) else { return false };
        let reach = self.ice * self.ice * 900.0 / (1.0 - self.ice).max(0.004) * 0.7 - 15.0;
        let s = t::cell_size(self.level) as f64;
        let mut deep = 0.0;
        while (deep as f32) < reach && deep < 4000.0 {
            if self.solid(DVec3::new(feet.x, water as f64 - deep - s * 0.5, feet.z)) {
                return true;
            }
            deep += s;
        }
        false
    }

    fn substep(&mut self, mut feet: DVec3, wish: DVec3, jump: bool, dt: f64) -> DVec3 {
        // Swimming: float with the head above water instead of falling, or go the way one
        // looks: down to dive (`dive`). On a frozen lake one walks.
        // (The water is the lake's level, or a river's where one stands higher.)
        // (Rivers are voxel water now, see flow.rs: not swum in yet.)
        let river: Option<(f32, (f32, f32))> = None;
        let lake = Self::lake(feet);
        let water = river.map(|(top, _)| top).or(lake).unwrap_or(f32::MIN) as f64;
        // (The ice is a floor to whoever is on it or steps onto it, and a ceiling to whoever is under it.)
        let ice = (self.frozen && lake.is_some()).then_some(water);
        let on_ice = ice.is_some_and(|top| feet.y > top - STEP_UP);
        let swimming = feet.y + 125.0 < water && !on_ice;
        let speed_scale = if swimming { 0.55 } else { 1.0 };
        // A river carries you along: with all its speed when you swim, less
        // the shallower you stand in it (nothing at the ankles).
        if let Some((_, v)) = river {
            let held = ((water - feet.y - 15.0) / 110.0).clamp(0.0, 1.0);
            for d in [DVec3::new(v.0 as f64 * held * dt, 0.0, 0.0), DVec3::new(0.0, 0.0, v.1 as f64 * held * dt)] {
                if held > 0.0 && self.fits(feet + d) {
                    feet += d;
                }
            }
        }

        // Horizontal: each axis on its own, so you slide along walls.
        for axis in 0..2 {
            let mut d = DVec3::ZERO;
            if axis == 0 { d.x = wish.x * dt * speed_scale } else { d.z = wish.z * dt * speed_scale }
            if d != DVec3::ZERO && self.fits(feet + d) {
                feet += d;
            }
        }

        // Vertical.
        if swimming {
            // (Left alone one comes up, at 60 cm/s at most, and floats.)
            let float = ((water - 128.0) - feet.y) * 3.0;
            self.vy = if self.dive != 0.0 { (self.dive * 0.55).min(float.max(0.0)) } else { float.min(60.0) };
            if ice.is_some() {
                self.vy = self.vy.min(((water - 190.0) - feet.y) * 3.0);
            } else if jump {
                self.vy += 60.0;
            }
        } else {
            self.vy -= 1500.0 * dt;
            if jump && self.on_ground {
                self.vy = 430.0;
            }
        }
        self.vy = self.vy.max(-3000.0);
        if self.vy > 0.0 && self.solid(feet + DVec3::Y * (178.0 + self.vy * dt)) {
            self.vy = 0.0; // bumped the head
        }
        feet.y += self.vy * dt;
        self.on_ground = false;
        if (self.vy <= 0.0 || swimming)
            && let Some(g) = self.ground(feet)
            && g >= feet.y - 0.5
        {
            feet.y = g;
            if self.vy < 0.0 {
                self.vy = 0.0;
            }
            self.on_ground = true;
        }
        if on_ice && let Some(top) = ice && feet.y <= top {
            feet.y = top;
            self.vy = self.vy.max(0.0);
            self.on_ground = true;
        }
        feet.y = feet.y.max(4.0);
        feet
    }

    /// Forget the current height (after teleporting or switching modes).
    pub fn reset(&mut self) {
        self.feet_y = None;
        self.vy = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk(w: &mut Walker, mut eye: DVec3, wish: DVec3, seconds: f64) -> DVec3 {
        for _ in 0..(seconds * 60.0) as usize {
            eye = w.step(eye, wish, false, 1.0 / 60.0);
        }
        eye
    }

    #[test]
    fn falls_to_the_ground_and_stands() {
        let (x, z) = (t::HOUSE_X as f64 - 1500.0, t::HOUSE_Z as f64 - 1500.0);
        let ground = t::surface_height(x as i32, z as i32) as f64;
        let mut w = Walker::new(1, Default::default());
        let eye = walk(&mut w, DVec3::new(x, ground + 600.0, z), DVec3::ZERO, 3.0);
        assert!(w.on_ground);
        // Standing on the ground, or on a boulder or root that happens to be there.
        assert!((eye.y - EYE - ground) > -12.0 && (eye.y - EYE - ground) < 200.0, "feet {} vs ground {}", eye.y - EYE, ground);
    }

    #[test]
    fn the_view_comes_to_rest_soon_after_the_feet() {
        // Down a slope at a run, then standing: the eye must be in its place,
        // and stay there, well within half a second (see EYE_LEAST).
        let (x, z) = (t::HOUSE_X as f64 - 1500.0, t::HOUSE_Z as f64 - 1500.0);
        let ground = t::surface_height(x as i32, z as i32) as f64;
        let mut w = Walker::new(1, Default::default());
        let eye = walk(&mut w, DVec3::new(x, ground + 200.0, z), DVec3::ZERO, 2.0);
        let mut eye = walk(&mut w, eye, DVec3::new(720.0, 0.0, 0.0), 2.0);
        let mut moved = 0;
        for k in 0..72 {
            let next = w.step(eye, DVec3::ZERO, false, 1.0 / 144.0);
            if next != eye {
                moved = k + 1;
            }
            eye = next;
        }
        assert!(moved <= 36, "the eye still moved {moved} frames after the feet stopped");
    }

    #[test]
    fn walls_block_and_the_door_lets_you_in() {
        let floor = t::house_floor() as f64;
        let south = t::HOUSE_Z as f64 - 520.0;
        // Straight at the front wall, beside the door: stopped outside.
        let mut w = Walker::new(1, Default::default());
        let eye = walk(&mut w, DVec3::new(t::HOUSE_X as f64 + 120.0, floor + 300.0, south), DVec3::new(0.0, 0.0, 250.0), 4.0);
        assert!(eye.z < t::HOUSE_Z as f64 - 280.0, "walked through the wall: z = {}", eye.z - t::HOUSE_Z as f64);
        // Straight at the door: up the step and inside, standing on the floor.
        let mut w = Walker::new(1, Default::default());
        let eye = walk(&mut w, DVec3::new(t::HOUSE_X as f64, floor + 300.0, south), DVec3::new(0.0, 0.0, 250.0), 4.0);
        assert!(eye.z > t::HOUSE_Z as f64 - 200.0, "did not get through the door: z = {}", eye.z - t::HOUSE_Z as f64);
        assert!((eye.y - EYE - (floor + 8.0)).abs() < 6.0, "not on the floor: {}", eye.y - EYE - floor);
    }

    /// A thin built slab must stop a fall at any speed and any frame length.
    #[test]
    fn a_thin_floor_stops_a_fast_fall_even_at_low_frame_rates() {
        use crate::chunk::Op;
        let (x, z) = (t::HOUSE_X + 3000, t::HOUSE_Z + 3000);
        let ground = t::surface_height(x, z) as i32;
        // An 8 cm thick slab, 20 m up in the air.
        let top = (ground + 2000) / 4 * 4;
        let mut log = OpLog::default();
        for dx in -2..=2 {
            for dz in -2..=2 {
                log.push(Op { c: IVec3::new(x + dx * 8, top - 4, z + dz * 8), r: 4.0, mat: t::BRICK, shape: t::BOX });
            }
        }
        for dt in [1.0 / 60.0, 1.0 / 10.0] {
            let mut w = Walker::new(1, Arc::new(RwLock::new(OpLog::from_ops(log.all().to_vec()))));
            let mut eye = DVec3::new(x as f64, top as f64 + 6000.0 + EYE, z as f64);
            let mut fastest: f64 = 0.0;
            for _ in 0..(8.0 / dt) as usize {
                eye = w.step(eye, DVec3::ZERO, false, dt);
                fastest = fastest.min(w.vy);
            }
            assert!(fastest < -2500.0, "the fall was not fast enough to test anything: {fastest}");
            assert!(w.on_ground && (eye.y - EYE - top as f64).abs() < 6.0, "dt {dt}: ended {} cm from the slab top", eye.y - EYE - top as f64);
        }
    }

    /// Frozen running water carries: a sheet of it 3 m over the ground is stood on in a
    /// frost, and fallen through when it is not freezing.
    #[test]
    fn frozen_running_water_carries() {
        let (x, z) = (t::HOUSE_X - 1500, t::HOUSE_Z - 1500);
        let ground = t::surface_height(x, z);
        let sheet = (ground as i32 + 300).div_euclid(16) * 16;
        crate::flow::test_ice(IVec3::new(x - 200, sheet, z - 200), IVec3::new(x + 200, sheet + 15, z + 200));
        let from = DVec3::new(x as f64 + 0.5, sheet as f64 + 100.0 + EYE, z as f64 + 0.5);
        let mut w = Walker::new(1, Default::default());
        w.ice = 1.0;
        walk(&mut w, from, DVec3::ZERO, 3.0);
        let feet = w.feet_y.unwrap();
        assert!(w.on_ground && (feet - (sheet + 16) as f64).abs() < 0.5, "in a frost the feet are {} cm over the ice", feet - (sheet + 16) as f64);
        w.ice = 0.0;
        w.reset();
        walk(&mut w, from, DVec3::ZERO, 3.0);
        assert!(w.feet_y.unwrap() < sheet as f64 - 50.0, "without frost the water carried");
    }

    /// A place in a lake where the water is at least `deep` cm deep, near the house.
    fn in_lake(deep: f32) -> DVec3 {
        for z in (t::HOUSE_Z - 12000..t::HOUSE_Z + 12000).step_by(200) {
            for x in (t::HOUSE_X - 12000..t::HOUSE_X + 12000).step_by(200) {
                if t::surface_height(x, z) < t::WATER - deep {
                    return DVec3::new(x as f64 + 0.5, t::WATER as f64, z as f64 + 0.5);
                }
            }
        }
        panic!("no lake near the house");
    }

    /// In a lake one floats with the head out, dives when one wishes to go down, comes up
    /// again left alone; and walks on the lake when it is frozen.
    #[test]
    fn one_floats_dives_and_walks_on_the_ice() {
        let p = in_lake(400.0);
        let water = t::WATER as f64;
        let mut w = Walker::new(0, Default::default());
        let after = |w: &mut Walker, eye: DVec3, seconds: f64| {
            walk(w, eye, DVec3::ZERO, seconds);
            w.feet_y.unwrap()
        };
        let eye = p + DVec3::Y * (EYE - 128.0);
        let floats = after(&mut w, eye, 2.0);
        assert!((floats - (water - 128.0)).abs() < 3.0, "floating, the feet are {} cm under the water", water - floats);
        w.dive = -300.0;
        let dived = after(&mut w, eye, 1.5);
        assert!(dived < water - 300.0, "after diving for 1.5 s the feet are {} cm under the water", water - dived);
        w.dive = 0.0;
        let up = after(&mut w, eye, 6.0);
        assert!((up - (water - 128.0)).abs() < 3.0, "left alone, the feet are {} cm under the water", water - up);
        // The shallows freeze first: the deep middle is not frozen with the first ice.
        w.ice = 0.3;
        assert!(!w.frozen_at(p), "4 m of water are frozen over at once");
        // All frozen: dropped from over it, one stands on the ice.
        w.ice = 1.0;
        w.reset();
        let stands = after(&mut w, p + DVec3::Y * (EYE + 50.0), 2.0);
        assert!((stands - water).abs() < 0.5 && w.on_ground, "on the frozen lake the feet are {} cm over the water", stands - water);
        // And from under it one does not come up through it.
        w.reset();
        let under = after(&mut w, p + DVec3::Y * (EYE - 300.0), 4.0);
        assert!(under < water - 180.0, "from under the ice the feet came up to {} cm under the water", water - under);
    }
}

#[cfg(test)]
mod ahead {
    use super::*;

    /// Walking in a straight line for ten seconds, 60 steps a second: the ground of the
    /// column ahead is ready before the feet get there, and no step waits for it (the
    /// slowest step took 0.43 ms; 4.78 ms, and 38 of the 600 more than 1 ms, made on the spot).
    /// (A kept tile is the tile.)
    #[test]
    fn the_ground_ahead_is_ready() {
        let a = t::shared_tile(0, 5, 150);
        let b = t::column_tile(0, 5, 150);
        assert!(a.h == b.h && a.kind == b.kind && a.feats.len() == b.feats.len());
        let mut w = Walker::new(0, Default::default());
        let mut eye = DVec3::new(-3000.0, 9000.0, 40_000.0);
        for _ in 0..240 {
            eye = w.step(eye, DVec3::ZERO, false, 1.0 / 60.0);
        }
        let (mut worst, mut slow) = (0.0f64, 0);
        for _ in 0..600 {
            let t0 = std::time::Instant::now();
            eye = w.step(eye, DVec3::new(400.0, 0.0, 0.0), false, 1.0 / 60.0);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            worst = worst.max(ms);
            slow += (ms > 1.0) as u32;
            std::thread::sleep(std::time::Duration::from_millis(4));
        }
        println!("600 steps over {:.0} m: the slowest took {worst:.2} ms, {slow} took more than 1 ms", (eye.x + 3000.0) / 100.0);
    }
}
