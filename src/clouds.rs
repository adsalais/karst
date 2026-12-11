//! The noise the clouds are carved from: one small 3D texture that repeats
//! in every direction, made once at start-up.
//!
//! Its four channels, each 0 to 255:
//! - R: billows. Smooth noise (Perlin) with the round cells of a Worley
//!   noise pressed into it, which is what gives heaped cloud its
//!   cauliflower look. The shape of the clouds.
//! - G: Worley noise at three finer sizes, for eating away their edges.
//! - B: the same, finer still, for wisps up close.
//! - A: plain smooth noise, used large for where the clouds are at all.
//!
//! (A texture, not noise worked out in the shader as the ground's is: a
//! cloud pixel reads it some eighty times.)

/// Texels along each edge.
pub const SIZE: usize = 64;

fn hash(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut v = (x as u32).wrapping_mul(0x8da6b343) ^ (y as u32).wrapping_mul(0xd8163841) ^ (z as u32).wrapping_mul(0xcb1ab31f) ^ seed.wrapping_mul(0x9e3779b9);
    v = (v ^ (v >> 15)).wrapping_mul(0x2c1b3c6d);
    v = (v ^ (v >> 12)).wrapping_mul(0x297a2d39);
    v ^ (v >> 15)
}

/// Gradient noise that repeats every `period` cells; about -1 to 1.
fn perlin(p: [f32; 3], period: i32, seed: u32) -> f32 {
    let i = p.map(|v| v.floor() as i32);
    let f = [p[0] - i[0] as f32, p[1] - i[1] as f32, p[2] - i[2] as f32];
    let u = f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let mut sum = 0.0;
    for c in 0..8 {
        let d = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
        let h = hash((i[0] + d[0]).rem_euclid(period), (i[1] + d[1]).rem_euclid(period), (i[2] + d[2]).rem_euclid(period), seed);
        // One of 12 edge directions, as in Perlin's own.
        let g = [[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1], [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]][(h % 12) as usize];
        let dot = (0..3).map(|k| g[k] as f32 * (f[k] - d[k] as f32)).sum::<f32>();
        let w = (0..3).map(|k| if d[k] == 1 { u[k] } else { 1.0 - u[k] }).product::<f32>();
        sum += dot * w;
    }
    sum
}

/// Worley noise that repeats every `cells`: 1 at a cell's own point, falling to 0 a cell away.
fn worley(p: [f32; 3], cells: i32, seed: u32) -> f32 {
    let q = p.map(|v| v * cells as f32);
    let i = q.map(|v| v.floor() as i32);
    let mut best = f32::MAX;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let c = [i[0] + dx, i[1] + dy, i[2] + dz];
                let h = hash(c[0].rem_euclid(cells), c[1].rem_euclid(cells), c[2].rem_euclid(cells), seed);
                let at = [c[0] as f32 + (h & 1023) as f32 / 1023.0, c[1] as f32 + ((h >> 10) & 1023) as f32 / 1023.0, c[2] as f32 + ((h >> 20) & 1023) as f32 / 1023.0];
                let d2 = (0..3).map(|k| (at[k] - q[k]).powi(2)).sum::<f32>();
                best = best.min(d2);
            }
        }
    }
    1.0 - best.sqrt().min(1.0)
}

/// The texture: SIZE^3 texels of RGBA, x fastest.
pub fn noise() -> Vec<u8> {
    let n = SIZE;
    let mut out = vec![0u8; n * n * n * 4];
    let threads = std::thread::available_parallelism().map_or(4, |v| v.get()).min(16);
    let rows = n.div_ceil(threads);
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(rows * n * n * 4).enumerate() {
            s.spawn(move || {
                for (j, texel) in part.chunks_exact_mut(4).enumerate() {
                    let i = k * rows * n * n + j;
                    let p = [(i % n) as f32 + 0.5, ((i / n) % n) as f32 + 0.5, (i / (n * n)) as f32 + 0.5].map(|v| v / n as f32);
                    let fbm = |freq: i32, seed: u32| {
                        let mut sum = 0.0;
                        for o in 0..3 {
                            let f = freq << o;
                            sum += perlin(p.map(|v| v * f as f32), f, seed + o as u32) * 0.5f32.powi(o);
                        }
                        (sum * 0.62 + 0.5).clamp(0.0, 1.0)
                    };
                    let cells = |a: i32, b: i32, c: i32, seed: u32| worley(p, a, seed) * 0.625 + worley(p, b, seed + 1) * 0.25 + worley(p, c, seed + 2) * 0.125;
                    let smooth = fbm(4, 11);
                    let round = cells(4, 8, 16, 21);
                    // Billows: mostly the round cells, swelled and thinned by the smooth noise.
                    let billow = 0.68 * round + 0.32 * smooth;
                    texel[0] = (billow.clamp(0.0, 1.0) * 255.0) as u8;
                    texel[1] = (cells(6, 12, 24, 31) * 255.0) as u8;
                    texel[2] = (cells(10, 20, 30, 41).clamp(0.0, 1.0) * 255.0) as u8;
                    texel[3] = (fbm(3, 51) * 255.0) as u8;
                }
            });
        }
    });
    // Each channel is spread over the whole range (its 1st to its 99th
    // hundredth): sums of noises huddle round the middle, and the clouds'
    // outlines are cut where the value crosses a level.
    for c in 0..4 {
        let mut count = [0usize; 256];
        for t in out.chunks_exact(4) {
            count[t[c] as usize] += 1;
        }
        let level = |share: f32| {
            let mut left = (n * n * n) as f32 * share;
            count.iter().position(|&k| {
                left -= k as f32;
                left <= 0.0
            }).unwrap_or(255) as f32
        };
        let (lo, hi) = (level(0.01), level(0.99));
        for t in out.chunks_exact_mut(4) {
            t[c] = ((t[c] as f32 - lo) / (hi - lo).max(1.0) * 255.0).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texture repeats: its first and last texels along each axis are neighbours, and differ no more than neighbours inside do.
    #[test]
    fn noise_repeats_without_a_seam() {
        let t = noise();
        let at = |x: usize, y: usize, z: usize, c: usize| t[(x + y * SIZE + z * SIZE * SIZE) * 4 + c] as i32;
        for c in [0, 3] {
            let (mut seam, mut inside) = (0, 0);
            for a in 0..SIZE {
                for b in 0..SIZE {
                    seam += (at(0, a, b, c) - at(SIZE - 1, a, b, c)).abs() + (at(a, 0, b, c) - at(a, SIZE - 1, b, c)).abs() + (at(a, b, 0, c) - at(a, b, SIZE - 1, c)).abs();
                    inside += (at(20, a, b, c) - at(21, a, b, c)).abs() + (at(a, 20, b, c) - at(a, 21, b, c)).abs() + (at(a, b, 20, c) - at(a, b, 21, c)).abs();
                }
            }
            assert!(seam < inside * 2, "channel {c}: seam {seam}, inside {inside}");
        }
        // And each channel uses a fair part of its range.
        for c in 0..4 {
            let (lo, hi) = t.chunks_exact(4).fold((255, 0), |(lo, hi), p| (lo.min(p[c]), hi.max(p[c])));
            assert!(lo < 70 && hi > 180, "channel {c}: {lo} to {hi}");
        }
    }
}
