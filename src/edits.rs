//! The player's edits: an ordered log of shapes, with a spatial index.
//!
//! Chunk generation, picking and walking all ask "which edits touch this
//! box?". The log is indexed by 20 m columns so that question does not scan
//! every edit ever made, and an edit that a later one swallows whole is
//! dropped, so digging at one spot for a long time does not grow the log.

use crate::chunk::Op;
use crate::terrain::{self as t, AIR, BOX, SPHERE};
use glam::IVec3;
use std::collections::HashMap;

/// Side of an index column, cm.
const CELL: i32 = 2048;
/// Largest radius an edit may have, cm (also the limit accepted from a save file).
pub const MAX_RADIUS: f32 = 4096.0;

#[derive(Default)]
pub struct OpLog {
    ops: Vec<Op>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

/// Is this an edit the program could have made itself?
pub fn valid(op: &Op) -> bool {
    op.r.is_finite() && op.r >= 1.0 && op.r <= MAX_RADIUS && op.mat <= t::LAMP && (op.shape == SPHERE || op.shape == BOX)
}

/// Does `b` cover every cell `a` changes, and change it in the same direction?
/// Then `a` followed (at any later point) by `b` gives exactly what `b` alone gives.
fn swallows(b: &Op, a: &Op) -> bool {
    if a.shape != b.shape || (a.mat == AIR) != (b.mat == AIR) {
        return false;
    }
    let d = (a.c - b.c).as_vec3().abs();
    match b.shape {
        SPHERE => d.length() + a.r <= b.r,
        _ => d.max_element() + a.r <= b.r,
    }
}

fn cell_range(op: &Op) -> (i32, i32, i32, i32) {
    let r = op.r.ceil() as i64 + 1;
    let f = |v: i32, d: i64| (v as i64 + d).div_euclid(CELL as i64) as i32;
    (f(op.c.x, -r), f(op.c.x, r), f(op.c.z, -r), f(op.c.z, r))
}

impl OpLog {
    pub fn from_ops(ops: Vec<Op>) -> Self {
        let mut log = OpLog::default();
        for op in ops {
            log.push(op);
        }
        log
    }

    pub fn all(&self) -> &[Op] {
        &self.ops
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    fn index(&mut self, i: u32) {
        let (x0, x1, z0, z1) = cell_range(&self.ops[i as usize]);
        for z in z0..=z1 {
            for x in x0..=x1 {
                self.cells.entry((x, z)).or_default().push(i);
            }
        }
    }

    /// Add an edit. Earlier edits it swallows whole are dropped.
    pub fn push(&mut self, op: Op) {
        let r = IVec3::splat(op.r.ceil() as i32 + 1);
        let covered: Vec<u32> = self.indices(op.c.saturating_sub(r), op.c.saturating_add(r)).into_iter().filter(|&i| swallows(&op, &self.ops[i as usize])).collect();
        if !covered.is_empty() {
            let mut k = 0u32;
            self.ops.retain(|_| {
                k += 1;
                covered.binary_search(&(k - 1)).is_err()
            });
            self.cells.clear();
            for i in 0..self.ops.len() as u32 {
                self.index(i);
            }
        }
        self.ops.push(op);
        self.index(self.ops.len() as u32 - 1);
    }

    /// Indices (ascending, so in the order the edits apply) of edits whose
    /// index columns touch the box [lo, hi).
    fn indices(&self, lo: IVec3, hi: IVec3) -> Vec<u32> {
        let (x0, x1) = (lo.x.div_euclid(CELL), hi.x.div_euclid(CELL));
        let (z0, z1) = (lo.z.div_euclid(CELL), hi.z.div_euclid(CELL));
        let columns = (x1 as i64 - x0 as i64 + 1) * (z1 as i64 - z0 as i64 + 1);
        if columns > self.ops.len() as i64 + 16 {
            return (0..self.ops.len() as u32).collect(); // a huge box: looking at every edit is cheaper
        }
        let mut out = Vec::new();
        for z in z0..=z1 {
            for x in x0..=x1 {
                if let Some(v) = self.cells.get(&(x, z)) {
                    out.extend_from_slice(v);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The edits that can touch the box [lo, hi) (cm), in the order they apply.
    pub fn query(&self, lo: IVec3, hi: IVec3) -> Vec<Op> {
        self.indices(lo, hi).into_iter().map(|i| self.ops[i as usize]).filter(|o| o.overlaps(lo, hi)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk;
    use crate::terrain::{BRICK, CHUNK};

    fn rng(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(747796405).wrapping_add(2891336453);
        (*seed >> 8) ^ *seed
    }

    fn random_ops(n: usize, spread: i32) -> Vec<Op> {
        let mut s = 7u32;
        let base = IVec3::new(t::HOUSE_X + 3000, t::surface_height(t::HOUSE_X + 3000, t::HOUSE_Z + 3000) as i32, t::HOUSE_Z + 3000);
        (0..n)
            .map(|_| {
                let d = IVec3::new((rng(&mut s) % spread as u32) as i32, (rng(&mut s) % 120) as i32 - 60, (rng(&mut s) % spread as u32) as i32);
                let build = rng(&mut s).is_multiple_of(3);
                Op { c: (base + d) / 4 * 4, r: (8 + rng(&mut s) % 60) as f32, mat: if build { BRICK } else { AIR }, shape: if build { BOX } else { SPHERE } }
            })
            .collect()
    }

    #[test]
    fn query_matches_a_full_scan() {
        let ops = random_ops(400, 9000);
        let mut log = OpLog { ops: ops.clone(), cells: HashMap::new() };
        for i in 0..ops.len() as u32 {
            log.index(i);
        }
        let mut s = 3u32;
        for _ in 0..200 {
            let lo = ops[(rng(&mut s) % 400) as usize].c - IVec3::splat((rng(&mut s) % 500) as i32);
            let hi = lo + IVec3::splat(1 + (rng(&mut s) % 3000) as i32);
            let want: Vec<Op> = ops.iter().copied().filter(|o| o.overlaps(lo, hi)).collect();
            assert_eq!(log.query(lo, hi), want);
        }
    }

    /// Dropping swallowed edits must not change a single voxel or vertex.
    #[test]
    fn merged_log_builds_the_same_world() {
        let ops = random_ops(120, 300);
        let log = OpLog::from_ops(ops.clone());
        assert!(log.len() < ops.len(), "expected some edits to be swallowed ({} of {})", log.len(), ops.len());
        let l = 1;
        let size = CHUNK * t::cell_size(l);
        let cc0 = ops[0].c.div_euclid(IVec3::splat(size));
        for dy in -1..=1 {
            for dz in 0..=1 {
                for dx in 0..=1 {
                    let cc = cc0 + IVec3::new(dx, dy, dz);
                    let tile = t::column_tile(l, cc.x, cc.z);
                    let a = chunk::chunk_gen(l, cc, &tile, &ops, true, false);
                    let b = chunk::chunk_gen(l, cc, &tile, log.all(), true, false);
                    match (a, b) {
                        (None, None) => {}
                        (Some(a), Some(b)) => {
                            assert!(a.mats == b.mats && a.idx == b.idx, "voxels or triangles differ in chunk {cc}");
                            assert!(bytemuck::cast_slice::<_, u8>(&a.verts) == bytemuck::cast_slice::<_, u8>(&b.verts), "vertices differ in chunk {cc}");
                            assert!(bytemuck::cast_slice::<_, u8>(&a.nodes) == bytemuck::cast_slice::<_, u8>(&b.nodes), "tree differs in chunk {cc}");
                        }
                        _ => panic!("chunk {cc} exists in only one version"),
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_edits_the_program_could_not_have_made() {
        let ok = Op { c: IVec3::ZERO, r: 30.0, mat: AIR, shape: SPHERE };
        assert!(valid(&ok));
        assert!(!valid(&Op { r: f32::NAN, ..ok }));
        assert!(!valid(&Op { r: 1e9, ..ok }));
        assert!(!valid(&Op { mat: 200, ..ok }));
        assert!(!valid(&Op { shape: 9, ..ok }));
    }
}
