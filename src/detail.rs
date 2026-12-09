//! Fine surface detail, finer than the voxels: a small 3D texture that repeats
//! through space and is read where a surface is shaded (never by the rays).
//!
//! The voxels give the shape and the material; these give what is finer:
//! three textures (rock, grain, fibre) that the materials read at their own
//! scale and stretch. Each holds a height (alpha) and the height's slope
//! (rgb), with ready-made coarser versions so a distant surface reads a
//! blurred one instead of shimmering.

/// Texels along each side. With `TILE_CM` in the shader this is 0.25 cm a texel.
pub const SIZE: usize = 128;

fn hash(x: u32, y: u32, z: u32, seed: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ z.wrapping_mul(0xC2B2_AE3D) ^ seed.wrapping_mul(0x27D4_EB2F);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

/// Smooth noise with `period` lattice cells across the texture, so it wraps.
fn noise(p: [f32; 3], period: u32, seed: u32) -> f32 {
    let q = p.map(|v| v * period as f32 / SIZE as f32);
    let i = q.map(|v| v.floor());
    let f = [q[0] - i[0], q[1] - i[1], q[2] - i[2]].map(|t| t * t * (3.0 - 2.0 * t));
    let c = i.map(|v| v as u32 % period);
    let mut acc = 0.0;
    for k in 0..8u32 {
        let d = [k & 1, k >> 1 & 1, k >> 2 & 1];
        let w = (0..3).map(|a| if d[a] == 1 { f[a] } else { 1.0 - f[a] }).product::<f32>();
        acc += w * hash((c[0] + d[0]) % period, (c[1] + d[1]) % period, (c[2] + d[2]) % period, seed);
    }
    acc
}

/// Height of the rock surface detail at a texel, 0..1.
fn height(p: [f32; 3]) -> f32 {
    // Lumps of several sizes, each half as tall as the one before.
    let lumps = 0.50 * noise(p, 4, 1) + 0.25 * noise(p, 8, 2) + 0.15 * noise(p, 16, 3) + 0.10 * noise(p, 32, 4);
    // Hairline creases where a noise field crosses its middle, and small pits.
    // (Only in patches: everywhere, they join up into a maze.)
    let cracked = ((noise(p, 3, 8) - 0.45) / 0.2).clamp(0.0, 1.0);
    let crease = 1.0 - (1.0 - (noise(p, 6, 5) * 2.0 - 1.0).abs()).powi(12) * cracked;
    let pits = 1.0 - ((noise(p, 24, 6) - 0.72) / 0.28).clamp(0.0, 1.0);
    // Grit: the finest grain, texel-sized.
    let grit = noise(p, 64, 7) - 0.5;
    ((0.25 + 0.75 * lumps) * (0.55 + 0.45 * crease) * (0.6 + 0.4 * pits) + 0.12 * grit).clamp(0.0, 1.0)
}

/// The texture and its coarser versions, as RGBA bytes: rgb = slope
/// (0.5 = flat), a = height. First entry is `SIZE` cubed, each next one half.
pub fn rock() -> Vec<Vec<u8>> {
    build(height)
}

/// Grain: packed crumbs and grit, for soil, sand, snow and roof tiles.
pub fn grain() -> Vec<Vec<u8>> {
    build(|p| {
        let crumbs = ((noise(p, 40, 11) - 0.35) / 0.3).clamp(0.0, 1.0);
        let crumbs = crumbs * crumbs * (3.0 - 2.0 * crumbs);
        (0.42 * crumbs + 0.28 * noise(p, 12, 12) + 0.18 * noise(p, 64, 13) + 0.12 * noise(p, 5, 14)).clamp(0.0, 1.0)
    })
}

/// Fibre: ridges and furrows. Read stretched along one axis it gives the
/// furrowed bark of a trunk or the grain of a plank.
pub fn fibre() -> Vec<Vec<u8>> {
    build(|p| {
        let ridge = |period: u32, seed: u32| 1.0 - (noise(p, period, seed) * 2.0 - 1.0).abs();
        let furrow = ridge(7, 21).powi(3);
        (0.50 * (1.0 - furrow) + 0.30 * ridge(18, 22) * 0.8 + 0.20 * noise(p, 48, 23)).clamp(0.0, 1.0)
    })
}

/// Builds a texture and its coarser versions from a height function.
fn build(height: impl Fn([f32; 3]) -> f32 + Sync) -> Vec<Vec<u8>> {
    let height = &height;
    let n = SIZE;
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let mut h = vec![0f32; n * n * n];
    std::thread::scope(|s| {
        for (t, part) in h.chunks_mut(n * n * n.div_ceil(threads)).enumerate() {
            s.spawn(move || {
                let z0 = t * n.div_ceil(threads);
                for (i, v) in part.iter_mut().enumerate() {
                    *v = height([(i % n) as f32, (i / n % n) as f32, (z0 + i / (n * n)) as f32]);
                }
            });
        }
    });
    let at = |x: usize, y: usize, z: usize| h[(z % n * n + y % n) * n + x % n];
    let mut top = vec![0f32; n * n * n * 4];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let o = ((z * n + y) * n + x) * 4;
                top[o] = at(x + 1, y, z) - at(x + n - 1, y, z);
                top[o + 1] = at(x, y + 1, z) - at(x, y + n - 1, z);
                top[o + 2] = at(x, y, z + 1) - at(x, y, z + n - 1);
                top[o + 3] = at(x, y, z);
            }
        }
    }
    // Coarser versions: each texel the average of the eight under it.
    let mut levels = vec![top];
    let mut m = n;
    while m > 1 {
        let prev = levels.last().unwrap();
        let half = m / 2;
        let mut next = vec![0f32; half * half * half * 4];
        for (i, v) in next.iter_mut().enumerate() {
            let (c, t) = (i % 4, i / 4);
            let (x, y, z) = (t % half * 2, t / half % half * 2, t / (half * half) * 2);
            *v = (0..8).map(|k| prev[(((z + (k >> 2)) * m + y + (k >> 1 & 1)) * m + x + (k & 1)) * 4 + c]).sum::<f32>() / 8.0;
        }
        levels.push(next);
        m = half;
    }
    levels
        .iter()
        .map(|l| l.iter().enumerate().map(|(i, &v)| if i % 4 == 3 { v * 255.0 } else { (v * SLOPE_SCALE + 0.5) * 255.0 }.round().clamp(0.0, 255.0) as u8).collect())
        .collect()
}

/// Slopes are stored as `slope * SLOPE_SCALE + 0.5`.
const SLOPE_SCALE: f32 = 2.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rock_wraps_and_has_all_levels() {
        let levels = rock();
        assert_eq!(levels.len(), 8);
        for other in [grain(), fibre()] {
            assert_eq!(other.len(), 8);
            let hs: Vec<u8> = other[0].iter().skip(3).step_by(4).copied().collect();
            assert!(*hs.iter().max().unwrap() > 170 && *hs.iter().min().unwrap() < 80);
        }
        assert_eq!(levels[0].len(), SIZE * SIZE * SIZE * 4);
        assert_eq!(levels[7].len(), 4);
        // Seamless: the step across the edge is no bigger than steps inside.
        let a = |x: usize, y: usize| levels[0][(y * SIZE + x) * 4 + 3] as i32;
        let inside = (0..SIZE).map(|y| (a(60, y) - a(61, y)).abs()).max().unwrap();
        let edge = (0..SIZE).map(|y| (a(SIZE - 1, y) - a(0, y)).abs()).max().unwrap();
        assert!(edge <= inside * 2 + 8, "edge step {edge}, inside {inside}");
        // Heights use a good part of the range, slopes are not clipped much.
        let hs: Vec<u8> = levels[0].iter().skip(3).step_by(4).copied().collect();
        assert!(*hs.iter().max().unwrap() > 180 && *hs.iter().min().unwrap() < 60);
        let clipped = levels[0].iter().enumerate().filter(|(i, v)| i % 4 != 3 && (**v == 0 || **v == 255)).count();
        assert!(clipped * 200 < levels[0].len(), "{clipped} slopes clipped");
    }
}
