//! Chunk generation: generator + edits -> occupancy bit columns -> exposed
//! voxels -> sparse 64-tree (for lighting rays) and smooth mesh (for drawing).
//!
//! A chunk is 64^3 cells at some LOD level. Occupancy is held as one `u128`
//! per (x, z) column (bit = y), padded by one cell on every side, so filling,
//! carving, edits and the hidden-voxel test are all a few bit operations per
//! column instead of per-voxel work.

use crate::terrain::{self as t, Prim, Tile, CHUNK, PAD};
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, IVec3, Vec2, Vec3};
use std::collections::{HashMap, HashSet};

/// Node flag: children are voxels (index into the material byte array).
pub const LEAF_FLAG: u32 = 1 << 8;

/// 64-tree node, 16 bytes. Child `i` is at `child + popcount(mask & ((1 << i) - 1))`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Node {
    pub mask_lo: u32,
    pub mask_hi: u32,
    /// First child node index, or byte offset of the first voxel material if LEAF_FLAG.
    pub child: u32,
    /// bits 0..8: representative material (LOD), bit 8: LEAF_FLAG.
    pub info: u32,
}

impl Node {
    fn new(mask: u64, child: u32, info: u32) -> Self {
        Node { mask_lo: mask as u32, mask_hi: (mask >> 32) as u32, child, info }
    }
    #[allow(dead_code)]
    pub fn mask(&self) -> u64 {
        self.mask_lo as u64 | ((self.mask_hi as u64) << 32)
    }
}

/// One chunk: its voxel subtree (chunk-local pointers, `nodes[0]` is the root)
/// for lighting rays, and its smooth mesh for rasterizing. Either may be empty.
pub struct ChunkData {
    pub nodes: Vec<Node>,
    pub mats: Vec<u8>,
    pub verts: Vec<Vert>,
    pub idx: Vec<u16>,
    /// How many of `idx` (from the start) belong to one-sided triangles; see `ChunkMesh`.
    pub one_sided: u32,
    /// How many of `idx` (at the end) are the water's surface; see `water_mesh`.
    pub water: u32,
    /// The ground its grass grows on, if any: what `blades` needs to make
    /// the blades again at another density, without making the chunk again.
    pub grass: Option<std::sync::Arc<GrassGround>>,
    /// Its blades of grass, a mesh of their own (two-sided), at density `blade_level`.
    pub blades: (Vec<Vert>, Vec<u16>),
    pub blade_level: u8,
    /// See `ChunkMesh::rests`.
    pub rests: Vec<u16>,
    /// How far its mesh goes out of its box (cells): its leaf cards can hang
    /// out of it by up to 127.2 cm (see `pack_x`).
    pub overhang: f32,
}

/// The grass-covered part of a chunk's surface, as `blades` wants it: the
/// triangles (corners and their normals, in cells from the chunk's corner)
/// and how well the grass grows over the chunk's columns (`Tile::cover`).
pub struct GrassGround {
    l: u32,
    cc: IVec3,
    cover: Vec<u8>,
    points: Vec<(Vec3, Vec3)>,
    tris: Vec<[u32; 3]>,
}

/// A chunk's smooth mesh.
#[derive(Default)]
pub struct ChunkMesh {
    pub verts: Vec<Vert>,
    pub idx: Vec<u16>,
    /// Number of vertices before skirts, blades and leaves (the tests use it).
    #[cfg_attr(not(test), allow(dead_code))]
    pub n_base: usize,
    /// The first `one_sided` indices are triangles of solid ground, rock and
    /// walls. They face outward (counter-clockwise seen from outside), so the
    /// GPU can drop the ones facing away from the camera. The rest (tree
    /// crowns, which you see into; skirts; blades; leaves) show both sides.
    pub one_sided: u32,
    /// See `ChunkData::grass`.
    pub grass: Option<GrassGround>,
    /// The pieces of felled trees at rest in it whose vertices are marked (`tag_rests`):
    /// their numbers (`felled::rest_number`), by the mark less one.
    pub rests: Vec<u16>,
}

pub use crate::terrain::{BOX, SPHERE};

/// A player edit: every cell whose centre is inside the shape (sphere of
/// radius `r` cm, or cube of half-size `r` cm, around `c`) becomes `mat`
/// (0 = dug out). Edits are stored as this operation log, 18 bytes each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Op {
    pub c: IVec3,
    pub r: f32,
    pub mat: u8,
    pub shape: u8,
}

impl Op {
    /// Does the shape's bounding box touch the box [lo, hi) (cm)?
    pub fn overlaps(&self, lo: IVec3, hi: IVec3) -> bool {
        let r = IVec3::splat(self.r.ceil() as i32 + 1);
        (self.c + r).cmpge(lo).all() && (self.c - r).cmplt(hi).all()
    }
    fn prim(&self) -> Prim {
        Prim { c: self.c.as_vec3(), h: Vec3::splat(self.r), mat: self.mat, shape: self.shape, r: 0.0 }
    }
}

/// The shapes that touch a padded chunk, in the order they apply: generated
/// features (trees, boulders, buildings) first, then player edits.
fn local_prims(l: u32, cc: IVec3, tile: &Tile, ops: &[Op]) -> Vec<Prim> {
    let s = t::cell_size(l);
    let o = cc * CHUNK - IVec3::ONE;
    // Two cells to spare: that is how far outside its box a shape counts (see `density`).
    let (lo, hi) = (((o - 2) * s).as_vec3(), ((o + IVec3::splat(PAD as i32 + 2)) * s).as_vec3());
    tile.feats.iter().copied().chain(ops.iter().map(Op::prim)).filter(|p| p.overlaps(lo, hi)).collect()
}

/// The shapes a chunk's leaf cards come from (`twig_leaves`): its own, and
/// the masses of foliage further off, in the same order. The twigs of a
/// mass's cards end up to 22 cm outside it, and a card is made by the chunk
/// its foot is in. (Known only to the chunks within two cells of it, at 1 cm
/// the chunks just outside a bush did not know of it, and its outermost
/// leaves were not made there: they went as one came near and the 1 cm ring
/// took over. Not in `local_prims`, which decides a chunk's voxels: there
/// the masses further off made a load at `--ring 16` 4.6 to 5.9 s instead
/// of 4.2 to 4.4, for nothing; kept apart, 4.1 to 4.3 against 4.2 to 4.7.)
fn card_prims(l: u32, cc: IVec3, tile: &Tile, ops: &[Op]) -> Vec<Prim> {
    let s = t::cell_size(l);
    let o = cc * CHUNK - IVec3::ONE;
    let (lo, hi) = (((o - 2) * s).as_vec3(), ((o + IVec3::splat(PAD as i32 + 2)) * s).as_vec3());
    let reach = Vec3::splat(CARD_REACH);
    tile.feats
        .iter()
        .copied()
        .chain(ops.iter().map(Op::prim))
        .filter(|p| p.overlaps(lo, hi) || (shade_kind(p.mat).is_some() && p.overlaps(lo - reach, hi + reach)))
        .collect()
}

/// What a chunk's leaf cards are made from: `card_prims`, and the pieces at
/// rest among them (indexed as they are).
struct Cards<'a> {
    ops: &'a [Prim],
    rests: Option<&'a Rests<'a>>,
}

/// Which shapes can matter where in a padded chunk: for each block of
/// `Bins::B`^3 cells, the shapes (by index, in order) whose bounding box
/// comes within two cells of it. A tree is thousands of shapes, and a point
/// is near a handful of them: testing them all for every point was four
/// fifths of the loading time.
struct Bins {
    lists: Vec<Vec<u32>>,
}

impl Bins {
    const B: usize = 6;
    const NB: usize = PAD.div_ceil(Self::B);

    /// `o` = the chunk's first padded cell.
    fn new(l: u32, o: IVec3, ops: &[Prim]) -> Self {
        if ops.is_empty() {
            return Bins { lists: Vec::new() };
        }
        let sf = t::cell_size(l) as f32;
        let mut lists = vec![Vec::new(); Self::NB * Self::NB * Self::NB];
        let last = (PAD - 1) as f32;
        for (i, op) in ops.iter().enumerate() {
            // (A twig with no thickness is not near anything: see `Prim::ghost`.)
            if op.ghost() {
                continue;
            }
            let (bc, bh) = op.bounds();
            // In cells of the chunk, with the two cells of reach and one to spare.
            let lo = ((bc - bh) / sf - o.as_vec3() - 3.5).floor();
            let hi = ((bc + bh) / sf - o.as_vec3() + 2.5).ceil();
            if hi.min_element() < 0.0 || lo.max_element() > last {
                continue;
            }
            let lo = (lo.clamp(Vec3::ZERO, Vec3::splat(last)).as_uvec3() / Self::B as u32).to_array().map(|v| v as usize);
            let hi = (hi.clamp(Vec3::ZERO, Vec3::splat(last)).as_uvec3() / Self::B as u32).to_array().map(|v| v as usize);
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        lists[x + Self::NB * (y + Self::NB * z)].push(i as u32);
                    }
                }
            }
        }
        Bins { lists }
    }

    /// The shapes to test for padded cell (x, y, z).
    #[inline]
    fn at(&self, x: usize, y: usize, z: usize) -> &[u32] {
        if self.lists.is_empty() {
            return &[];
        }
        &self.lists[x / Self::B + Self::NB * (y / Self::B + Self::NB * (z / Self::B))]
    }
}

/// 12-byte mesh vertex: position in fixed point (`POS_UNITS` a cell, offset by
/// `POS_ZERO` cells), material + "hard edge" flag, signed-byte normal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Vert {
    pub pos: [u16; 3],
    pub mat: u16,
    pub n: [i8; 4],
}

pub enum Mask {
    /// Nothing solid in the padded chunk.
    Air,
    /// Entirely solid and hidden (underground).
    Solid,
    /// Padded occupancy columns (index x + z * 66, bit y).
    Mixed(Vec<u128>),
}

#[inline]
fn low_bits(n: i32) -> u128 {
    if n <= 0 {
        0
    } else if n >= 128 {
        !0
    } else {
        (1u128 << n) - 1
    }
}

/// Padded occupancy of a chunk: terrain, with edits applied.
pub fn chunk_mask(l: u32, cc: IVec3, tile: &Tile, ops: &[Op]) -> Mask {
    mask_of(l, cc, tile, &local_prims(l, cc, tile, ops))
}

/// A mass of broadleaf foliage: it falls in autumn (see "seasons" in
/// shaders/common.wgsl), and what it hides must then be there to see.
fn leaf_mass(mat: u8) -> bool {
    t::is_leaf_mass(mat)
}

/// The shapes of a chunk without its masses of broadleaf foliage: the trees
/// as they stand in winter. `None` if there are no such masses.
fn bare_prims(my_ops: &[Prim]) -> Option<Vec<Prim>> {
    my_ops.iter().any(|p| leaf_mass(p.mat)).then(|| my_ops.iter().copied().filter(|p| !leaf_mass(p.mat)).collect())
}

/// `chunk_mask` for a given list of shapes (see `local_prims`).
fn mask_of(l: u32, cc: IVec3, tile: &Tile, my_ops: &[Prim]) -> Mask {
    if cc.y < 0 {
        return Mask::Solid;
    }
    let s = t::cell_size(l);
    let sf = s as f32;
    let o = cc * CHUNK - IVec3::ONE;
    let tuft_max = if l == 0 && t::voxel_grass() { 3 } else { 0 };
    let top_of = |h: f32| (h / sf - 0.5).ceil() as i32; // first cell above the terrain

    if my_ops.is_empty()
        && o.y >= top_of(tile.hmax) + tuft_max {
            return Mask::Air;
        }
    if my_ops.is_empty() && o.y + (PAD as i32) <= top_of(tile.hmin) {
        return Mask::Solid;
    }

    // Level 0 works on a few extra rows below the chunk, so that a grass tuft
    // whose ground is in the chunk below still knows whether that ground exists.
    let ext = tuft_max;
    let o = o - IVec3::new(0, ext, 0);
    let rows = PAD as i32 + ext;

    // 1. Terrain columns.
    let mut cols = vec![0u128; PAD * PAD];
    for (i, c) in cols.iter_mut().enumerate() {
        *c = low_bits(top_of(tile.h[i]) - o.y) & low_bits(rows);
    }

    // 2. Features and edits, in order, as vertical spans per column.
    for op in my_ops.iter().filter(|op| !op.ghost()) {
        let c = op.c;
        let (bc, bh) = op.bounds();
        let x0 = (((bc.x - bh.x) / sf - 0.5).ceil() as i32).max(o.x);
        let x1 = (((bc.x + bh.x) / sf - 0.5).floor() as i32).min(o.x + PAD as i32 - 1);
        let z0 = (((bc.z - bh.z) / sf - 0.5).ceil() as i32).max(o.z);
        let z1 = (((bc.z + bh.z) / sf - 0.5).floor() as i32).min(o.z + PAD as i32 - 1);
        for z in z0..=z1 {
            let dz = (z as f32 + 0.5) * sf - c.z;
            for x in x0..=x1 {
                let dx = (x as f32 + 0.5) * sf - c.x;
                let Some((lo, hi)) = op.span(dx, dz) else { continue };
                let y0 = (lo / sf - 0.5).ceil() as i32 - o.y;
                let y1 = (hi / sf - 0.5).floor() as i32 - o.y;
                if y1 < 0 || y0 >= rows || y0 > y1 {
                    continue;
                }
                let m = low_bits(y1 + 1) & !low_bits(y0) & low_bits(rows);
                let col = &mut cols[(x - o.x) as usize + (z - o.z) as usize * PAD];
                if op.mat == t::AIR {
                    *col &= !m;
                } else {
                    *col |= m;
                }
            }
        }
    }

    // 4. The world floor (y <= 0) can't be removed.
    let floor = low_bits(1 - o.y);
    // 5. Grass tufts stand on terrain that is still there.
    let mut any = false;
    for (i, c) in cols.iter_mut().enumerate() {
        *c |= floor;
        if tile.tuft[i] > 0 {
            let top = top_of(tile.h[i]) - o.y;
            if top >= 1 && top < rows && (*c >> (top - 1)) & 1 == 1 {
                *c |= low_bits(top + tile.tuft[i] as i32) & !low_bits(top);
            }
        }
        *c = (*c >> ext) & low_bits(PAD as i32);
        any |= *c != 0;
    }
    if any { Mask::Mixed(cols) } else { Mask::Air }
}

/// Material of a solid cell: the last build edit covering it, else natural.
fn material(l: u32, p: IVec3, tile: &Tile, ci: usize, ops: &[Prim], near: &[u32]) -> u8 {
    if !near.is_empty() {
        let sf = t::cell_size(l) as f32;
        let centre = (p.as_vec3() + 0.5) * sf;
        for op in near.iter().rev().map(|&i| &ops[i as usize]) {
            if op.mat != t::AIR && op.dist(centre) <= 0.0 {
                return op.mat;
            }
        }
    }
    unclaimed(l, p, tile, ci, ops, near)
}

/// Material of a solid cell that no shape covers by its distance: natural,
/// unless the cell is above the ground. There it is solid only because a
/// shape's span (`mask_of`) holds it, and its centre lies on that shape's
/// surface: the span and the distance, worked out differently (and the
/// distance on the GPU, see `shapes_on_gpu`), do not agree to the last
/// bit there. It is then the nearest shape's. As natural ground above the
/// ground it was grass, and the corner of a boulder's or a trunk's net
/// that took it showed as a dark triangle on the stone or the bark: 61
/// such cells at 1 cm and 11 at 4 cm around one boulder, on the CPU alone.
fn unclaimed(l: u32, p: IVec3, tile: &Tile, ci: usize, ops: &[Prim], near: &[u32]) -> u8 {
    let sf = t::cell_size(l) as f32;
    let centre = (p.as_vec3() + 0.5) * sf;
    if centre.y >= tile.h[ci] && !(l == 0 && t::voxel_grass()) {
        let nearest = near.iter().map(|&i| &ops[i as usize]).filter(|op| op.mat != t::AIR).map(|op| (op.dist(centre), op.mat)).min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, m)) = nearest {
            return m;
        }
    }
    t::natural(l, p.x, p.y, p.z, tile.h[ci], tile.kind[ci], tile.tuft[ci])
}

/// Exposed cells per inner column: bit y (0..64) set if solid with an air neighbour.
/// Hidden cells are never stored: rays can't reach them, and they come back
/// from the generator when a dig exposes them.
pub fn exposed_columns(cols: &[u128]) -> Option<Vec<u64>> {
    let mut ex = vec![0u64; (CHUNK * CHUNK) as usize];
    let mut any = false;
    for z in 1..=CHUNK as usize {
        for x in 1..=CHUNK as usize {
            let i = x + z * PAD;
            let c = cols[i];
            if c == 0 {
                continue;
            }
            let hidden = (c >> 1) & (c << 1) & cols[i - 1] & cols[i + 1] & cols[i - PAD] & cols[i + PAD];
            let e = ((c & !hidden) >> 1) as u64;
            ex[(x - 1) + (z - 1) * CHUNK as usize] = e;
            any |= e != 0;
        }
    }
    any.then_some(ex)
}

/// Build the chunk's 64-tree from its exposed cells.
/// Layout: root, then the root's children (16-cell nodes), then leaf nodes
/// (4-cell nodes pointing at voxel materials), each sibling group contiguous.
/// The cells a chunk's tree stores: the exposed ones, and also those a mass
/// of broadleaf foliage hides (a trunk or twig running through it), which
/// show and cast shade once the leaves have fallen. With them come those
/// cells on their own (empty if there are none) and the shapes without the
/// foliage, which say what they are made of.
pub fn stored_columns(l: u32, cc: IVec3, tile: &Tile, cols: &[u128], my_ops: &[Prim]) -> Option<(Vec<u64>, Vec<u64>, Vec<Prim>)> {
    let mut ex = exposed_columns(cols)?;
    if let Some(bare) = bare_prims(my_ops)
        && let Mask::Mixed(bare_cols) = mask_of(l, cc, tile, &bare)
        && let Some(wood) = exposed_columns(&bare_cols) {
            for (e, w) in ex.iter_mut().zip(&wood) {
                *e |= w;
            }
            return Some((ex, wood, bare));
        }
    Some((ex, Vec::new(), Vec::new()))
}

pub fn tree_build(l: u32, cc: IVec3, tile: &Tile, cols: &[u128], ops: &[Op]) -> Option<(Vec<Node>, Vec<u8>)> {
    let my_ops = local_prims(l, cc, tile, ops);
    let (ex, wood, bare) = stored_columns(l, cc, tile, cols, &my_ops)?;
    let bins = Bins::new(l, cc * CHUNK - IVec3::ONE, &my_ops);
    let bare_bins = Bins::new(l, cc * CHUNK - IVec3::ONE, &bare);
    let c = CHUNK as usize;
    let mut mats: Vec<u8> = Vec::new();
    let mut mids: Vec<Node> = Vec::new();
    let mut leaves: Vec<Node> = Vec::new();
    let mut root_mask = 0u64;
    let mut root_rep = 0u32;
    for my in 0..4usize {
        for mz in 0..4usize {
            for mx in 0..4usize {
                let first_leaf = leaves.len();
                let mut mid_mask = 0u64;
                for ly in 0..4usize {
                    for lz in 0..4usize {
                        for lx in 0..4usize {
                            let (bx, by, bz) = (mx * 16 + lx * 4, my * 16 + ly * 4, mz * 16 + lz * 4);
                            let mut nib = [0u8; 16];
                            let mut any = 0u8;
                            for vz in 0..4 {
                                for vx in 0..4 {
                                    let n = ((ex[bx + vx + (bz + vz) * c] >> by) & 0xF) as u8;
                                    nib[vx + vz * 4] = n;
                                    any |= n;
                                }
                            }
                            if any == 0 {
                                continue;
                            }
                            let first = mats.len() as u32;
                            let mut mask = 0u64;
                            let mut rep = 0u8;
                            for vy in 0..4 {
                                for vz in 0..4 {
                                    for vx in 0..4 {
                                        if (nib[vx + vz * 4] >> vy) & 1 == 1 {
                                            mask |= 1u64 << (vx + vz * 4 + vy * 16);
                                            let p = cc * CHUNK + IVec3::new((bx + vx) as i32, (by + vy) as i32, (bz + vz) as i32);
                                            let ci = (bx + vx + 1) + (bz + vz + 1) * PAD;
                                            // (What stands without the leaves is what it is without them:
                                            // a twig inside a mass of foliage is a twig.)
                                            let is_wood = !wood.is_empty() && (wood[bx + vx + (bz + vz) * c] >> (by + vy)) & 1 == 1;
                                            rep = if is_wood {
                                                material(l, p, tile, ci, &bare, bare_bins.at(bx + vx + 1, by + vy + 1, bz + vz + 1))
                                            } else {
                                                material(l, p, tile, ci, &my_ops, bins.at(bx + vx + 1, by + vy + 1, bz + vz + 1))
                                            };
                                            mats.push(rep);
                                        }
                                    }
                                }
                            }
                            mid_mask |= 1u64 << (lx + lz * 4 + ly * 16);
                            leaves.push(Node::new(mask, first, rep as u32 | LEAF_FLAG));
                        }
                    }
                }
                if mid_mask != 0 {
                    root_mask |= 1u64 << (mx + mz * 4 + my * 16);
                    root_rep = leaves.last().unwrap().info & 0xff;
                    mids.push(Node::new(mid_mask, first_leaf as u32, root_rep));
                }
            }
        }
    }
    let leaf_base = 1 + mids.len() as u32;
    let mut nodes = Vec::with_capacity(1 + mids.len() + leaves.len());
    nodes.push(Node::new(root_mask, 1, root_rep));
    nodes.extend(mids.into_iter().map(|mut m| {
        m.child += leaf_base;
        m
    }));
    nodes.extend(leaves);
    while !mats.len().is_multiple_of(4) {
        mats.push(0);
    }
    Some((nodes, mats))
}


// ------------------------------------------------------------- smooth mesh ---

/// Vertices may move this far (in cells) off the true surface when merged.
const SIMPLIFY_TOLERANCE: f32 = 0.3;
/// How far (in cells) chunk-border skirts reach into the ground.
const SKIRT: f32 = 1.5;

/// Signed "how solid" value at the centre of cell `p`, in cm: positive inside
/// the ground. Its zero crossing is the smooth surface; its sign matches the
/// occupancy bits.
fn density(l: u32, p: IVec3, tile: &Tile, ci: usize, ops: &[Prim], near: &[u32]) -> f32 {
    let sf = t::cell_size(l) as f32;
    let c = (p.as_vec3() + 0.5) * sf;
    let depth = tile.h[ci] - c.y;
    let mut d = depth;
    for op in near.iter().map(|&i| &ops[i as usize]) {
        // A shape only counts within two cells of its bounding box. Without
        // a limit, a shape a chunk never hears of (it lies outside the
        // chunk's margin, see `terrain::features`) could still be the
        // nearest thing to a point in the air, and the chunk and its
        // neighbour would place the surface there differently.
        let (bc, bh) = op.bounds();
        if ((c - bc).abs() - bh).max_element() > 2.0 * sf {
            continue;
        }
        let od = op.dist(c);
        d = if op.mat == t::AIR { d.min(od) } else { d.max(-od) };
    }
    if p.y <= 0 {
        d = d.max(sf);
    }
    d
}

/// Pack a mesh vertex. `flags`: bit 8 = hard edge, bit 9 = blade tip / leaf
/// card. `extra` rides in the normal's spare byte (blade height, in 32nds
/// of a cell).
/// A vertex's place is kept in steps of 1/`POS_UNITS` of a cell, from
/// -`POS_ZERO` cells (`pos` 0) to 512 - `POS_ZERO` (see `vs` in mesh.wgsl).
///
/// The surface is within a cell or two of its chunk, but not the leaf cards
/// (`twig_leaves`): a card belongs to the chunk its foot is in, and its far
/// corner is up to 127.2 cm from there (a side shoot of a mass of foliage
/// runs 69 cm, and its card is up to 55.2 cm long and wide). At 1 cm a chunk
/// is 64 cells, so they need -128 to 192 cells. (In
/// 1/256 of a cell from -4 cells, as it was, a third of the cards of the
/// 1 cm ring had corners brought back to -4 cells, flattened, on a view in a
/// wood; 5 % at 4 cm. The leaves that only the 4 cm ring then had went
/// where it handed over to the 1 cm ring, as one came near.) A 128th of a
/// cell is still 0.08 mm at 1 cm, 0.3 mm at 4 cm.
pub(crate) const POS_UNITS: f32 = 128.0;
pub(crate) const POS_ZERO: f32 = 160.0;

/// A coordinate of `Vert::pos`, in cells.
pub(crate) fn unpack(q: u16) -> f32 {
    q as f32 / POS_UNITS - POS_ZERO
}

pub(crate) fn pack_x(p: Vec3, n: Vec3, mat: u8, flags: u16, extra: f32) -> Vert {
    Vert {
        pos: ((p + POS_ZERO) * POS_UNITS).round().clamp(Vec3::ZERO, Vec3::splat(65535.0)).as_u16vec3().to_array(),
        mat: mat as u16 | flags,
        n: [(n.x * 127.0).round() as i8, (n.y * 127.0).round() as i8, (n.z * 127.0).round() as i8, (extra * 127.0).round().clamp(0.0, 127.0) as i8],
    }
}

fn pack(p: Vec3, n: Vec3, mat: u8, hard: bool) -> Vert {
    pack_x(p, n, mat, (hard as u16) << 8, 0.0)
}

/// Cells and cubes per axis of a padded chunk.
const N: usize = PAD;
const C: usize = PAD - 1;

/// The vertices of a chunk's surface net, with what later steps need to know
/// about each. `outer` and `cubes` cover the net's own vertices only; merged
/// vertices are appended to the other three lists.
#[derive(Default)]
struct Net {
    verts: Vec<Vert>,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    /// On the chunk's border: never merged or dropped, so neighbours match.
    outer: Vec<bool>,
    /// The grid cube each vertex sits in.
    cubes: Vec<[u8; 3]>,
    /// Vertex of each grid cube (u32::MAX if the surface does not pass through it).
    vid: Vec<u32>,
}

/// Set by `--check-gpu-gen`: every chunk the GPU answers is also worked out
/// here, and the differences are counted (see `GPU_CHECK`).
pub static CHECK_GPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Points compared; points whose value differs by more than a hundredth of a
/// cell; points whose material differs; the largest difference, in 1/1000 cell.
pub static GPU_CHECK: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The corners of every cube the surface passes through: the points whose
/// value `net_vertices` needs. Each cube is given as (cx, cy, cz).
fn surface_cubes(cols: &[u128], mut f: impl FnMut(usize, usize, usize)) {
    let cube_bits = low_bits(C as i32);
    for cz in 0..C {
        for cx in 0..C {
            let (a, b) = (cols[cx + cz * N], cols[cx + 1 + cz * N]);
            let (c, d) = (cols[cx + (cz + 1) * N], cols[cx + 1 + (cz + 1) * N]);
            let all = a & b & c & d;
            let any = a | b | c | d;
            // Cubes at height y use bits y and y+1 of the four columns.
            let mut mixed = (any | (any >> 1)) & !(all & (all >> 1)) & cube_bits;
            while mixed != 0 {
                let cy = mixed.trailing_zeros() as usize;
                mixed &= mixed - 1;
                f(cx, cy, cz);
            }
        }
    }
}

/// Fill `dens` (and `shape_mat`) for all the points `net_vertices` will ask
/// for, on the GPU: what `density` and the shape half of `material` do, a
/// hundred times faster. Leaves both untouched if the GPU does not answer.
#[allow(clippy::too_many_arguments)]
fn shapes_on_gpu(l: u32, o: IVec3, tile: &Tile, cols: &[u128], my_ops: &[Prim], bins: &Bins, dens: &mut [f32], shape_mat: &mut Vec<u8>) {
    let sf = t::cell_size(l) as f32;
    let mut asked = vec![false; N * N * N];
    let mut points: Vec<[u32; 2]> = Vec::new();
    surface_cubes(cols, |cx, cy, cz| {
        for k in 0..8 {
            let (x, y, z) = (cx + (k & 1), cy + ((k >> 1) & 1), cz + ((k >> 2) & 1));
            let di = x + N * (z + N * y);
            if !asked[di] {
                asked[di] = true;
                let cy_cm = ((o.y + y as i32) as f32 + 0.5) * sf;
                points.push([(x | y << 7 | z << 14) as u32, (tile.h[x + z * N] - cy_cm).to_bits()]);
            }
        }
    });
    if points.is_empty() {
        return;
    }
    let prims = my_ops
        .iter()
        .map(|p| [p.c.x.to_bits(), p.c.y.to_bits(), p.c.z.to_bits(), p.shape as u32 | (p.mat as u32) << 8, p.h.x.to_bits(), p.h.y.to_bits(), p.h.z.to_bits(), p.r.to_bits()])
        .collect();
    let mut flat = vec![0u32; bins.lists.len() * 2];
    for (i, list) in bins.lists.iter().enumerate() {
        flat[2 * i] = flat.len() as u32;
        flat[2 * i + 1] = list.len() as u32;
        flat.extend_from_slice(list);
    }
    let cells: Vec<u32> = points.iter().map(|p| p[0]).collect();
    let Some(answer) = crate::shapes_gpu::eval(crate::shapes_gpu::Request { o, sf, prims, bins: flat, points }) else { return };
    shape_mat.resize(N * N * N, 0);
    let check = CHECK_GPU.load(std::sync::atomic::Ordering::Relaxed);
    let (mut off, mut wrong_mat, mut worst) = (0u64, 0u64, 0f32);
    for (key, a) in cells.iter().zip(&answer) {
        let (x, y, z) = ((key & 127) as usize, (key >> 7 & 127) as usize, (key >> 14 & 127) as usize);
        let p = o + IVec3::new(x as i32, y as i32, z as i32);
        let mut d = f32::from_bits(a[0]);
        if p.y <= 0 {
            d = d.max(sf);
        }
        let di = x + N * (z + N * y);
        dens[di] = d;
        shape_mat[di] = a[1] as u8;
        if check {
            let near = bins.at(x, y, z);
            let diff = (density(l, p, tile, x + z * N, my_ops, near) - d).abs() / sf;
            off += (diff > 0.01) as u64;
            worst = worst.max(diff);
            let cpu_mat = near.iter().rev().map(|&i| &my_ops[i as usize]).find(|op| op.mat != t::AIR && op.dist((p.as_vec3() + 0.5) * sf) <= 0.0).map_or(0, |op| op.mat);
            wrong_mat += (cpu_mat != a[1] as u8) as u64;
        }
    }
    if check {
        use std::sync::atomic::Ordering::Relaxed;
        GPU_CHECK[0].fetch_add(cells.len() as u64, Relaxed);
        GPU_CHECK[1].fetch_add(off, Relaxed);
        GPU_CHECK[2].fetch_add(wrong_mat, Relaxed);
        GPU_CHECK[3].fetch_max((worst * 1000.0) as u64, Relaxed);
    }
}

/// Step 1: one vertex per grid cube the surface passes through.
fn net_vertices(l: u32, cc: IVec3, tile: &Tile, cols: &[u128], my_ops: &[Prim]) -> Net {
    const EDGES: [(usize, usize); 12] =
        [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
    let o = cc * CHUNK - IVec3::ONE;
    let has_builds = my_ops.iter().any(|op| op.mat != t::AIR);
    let bins = Bins::new(l, o, my_ops);
    let mut dens = vec![f32::NAN; N * N * N];
    // Material of the solid shape covering each point (0: none), when the GPU worked them out.
    let mut shape_mat: Vec<u8> = Vec::new();
    if !my_ops.is_empty() && crate::shapes_gpu::running() {
        shapes_on_gpu(l, o, tile, cols, my_ops, &bins, &mut dens, &mut shape_mat);
    }
    let mut vid = vec![u32::MAX; C * C * C];
    let mut verts: Vec<Vert> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut positions: Vec<Vec3> = Vec::new();
    let mut outer: Vec<bool> = Vec::new();
    let mut cubes: Vec<[u8; 3]> = Vec::new();
    let cube_bits = low_bits(C as i32);
    for cz in 0..C {
        for cx in 0..C {
            let (a, b) = (cols[cx + cz * N], cols[cx + 1 + cz * N]);
            let (c, d) = (cols[cx + (cz + 1) * N], cols[cx + 1 + (cz + 1) * N]);
            let all = a & b & c & d;
            let any = a | b | c | d;
            // Cubes at height y use bits y and y+1 of the four columns.
            let mut mixed = (any | (any >> 1)) & !(all & (all >> 1)) & cube_bits;
            while mixed != 0 {
                let cy = mixed.trailing_zeros() as usize;
                mixed &= mixed - 1;
                let mut solid = [false; 8];
                let mut dv = [0f32; 8];
                for k in 0..8 {
                    let (x, y, z) = (cx + (k & 1), cy + ((k >> 1) & 1), cz + ((k >> 2) & 1));
                    solid[k] = (cols[x + z * N] >> y) & 1 == 1;
                    let di = x + N * (z + N * y);
                    if dens[di].is_nan() {
                        dens[di] = density(l, o + IVec3::new(x as i32, y as i32, z as i32), tile, x + z * N, my_ops, bins.at(x, y, z));
                    }
                    dv[k] = dens[di];
                }
                // Material: the highest solid corner (what you see from above).
                let mut mat = 0u8;
                let mut hard = false;
                for k in [2usize, 3, 6, 7, 0, 1, 4, 5] {
                    if !solid[k] {
                        continue;
                    }
                    let (x, y, z) = (cx + (k & 1), cy + ((k >> 1) & 1), cz + ((k >> 2) & 1));
                    let pc = o + IVec3::new(x as i32, y as i32, z as i32);
                    let m = match shape_mat.get(x + N * (z + N * y)) {
                        Some(&m) if m != 0 => m,
                        Some(_) => unclaimed(l, pc, tile, x + z * N, my_ops, bins.at(x, y, z)),
                        None => material(l, pc, tile, x + z * N, my_ops, bins.at(x, y, z)),
                    };
                    if mat == 0 {
                        mat = m;
                    }
                    if t::is_hard(m) {
                        mat = m;
                        hard = true;
                    }
                    if !has_builds {
                        break;
                    }
                }
                let base = Vec3::new(cx as f32, cy as f32, cz as f32);
                let corner = |k: usize| Vec3::new((k & 1) as f32, ((k >> 1) & 1) as f32, ((k >> 2) & 1) as f32);
                let p = if hard {
                    base
                } else {
                    let mut sum = Vec3::ZERO;
                    let mut count = 0.0;
                    for (i, j) in EDGES {
                        if solid[i] != solid[j] {
                            let mut tt = dv[i] / (dv[i] - dv[j]);
                            if !tt.is_finite() {
                                tt = 0.5;
                            }
                            sum += corner(i).lerp(corner(j), tt.clamp(0.05, 0.95));
                            count += 1.0;
                        }
                    }
                    base + sum / count - 0.5
                };
                let g = Vec3::new(
                    dv[1] + dv[3] + dv[5] + dv[7] - dv[0] - dv[2] - dv[4] - dv[6],
                    dv[2] + dv[3] + dv[6] + dv[7] - dv[0] - dv[1] - dv[4] - dv[5],
                    dv[4] + dv[5] + dv[6] + dv[7] - dv[0] - dv[1] - dv[2] - dv[3],
                );
                let n = (-g).try_normalize().unwrap_or(Vec3::Y);
                vid[cx + C * (cz + C * cy)] = verts.len() as u32;
                verts.push(pack(p, n, mat, hard));
                positions.push(p);
                normals.push(n);
                outer.push(cx == 0 || cy == 0 || cz == 0 || cx == C - 1 || cy == C - 1 || cz == C - 1);
                cubes.push([cx as u8, cy as u8, cz as u8]);
            }
        }
    }
    Net { verts, positions, normals, outer, cubes, vid }
}

/// Step 2: a quad for each grid edge this chunk owns (those starting in its
/// inner cells) that crosses the surface. With each quad comes whether it is
/// `inside_out`: its corners run clockwise seen from the empty side of the
/// surface, rather than counter-clockwise. The voxels on the two ends of the
/// grid edge say which side is empty, so this is exact.
fn net_quads(cols: &[u128], vid: &[u32]) -> (Vec<[u32; 4]>, Vec<bool>) {
    let mut quads: Vec<[u32; 4]> = Vec::new();
    let mut inside_out: Vec<bool> = Vec::new();
    let inner = low_bits(CHUNK + 1) & !1;
    let cube = |x: usize, y: usize, z: usize| vid[x + C * (z + C * y)];
    // `turns_toward_plus`: the corners, in the order given, run
    // counter-clockwise seen from the far end of the grid edge.
    let mut add = |q: [u32; 4], turns_toward_plus: bool, solid_first: bool| {
        if q.iter().all(|&v| v != u32::MAX) {
            quads.push(q);
            inside_out.push(turns_toward_plus != solid_first);
        }
    };
    for z in 1..=CHUNK as usize {
        for x in 1..=CHUNK as usize {
            let a = cols[x + z * N];
            let mut dx = (a ^ cols[x + 1 + z * N]) & inner;
            while dx != 0 {
                let y = dx.trailing_zeros() as usize;
                dx &= dx - 1;
                add([cube(x, y - 1, z - 1), cube(x, y, z - 1), cube(x, y, z), cube(x, y - 1, z)], true, a >> y & 1 == 1);
            }
            let mut dz = (a ^ cols[x + (z + 1) * N]) & inner;
            while dz != 0 {
                let y = dz.trailing_zeros() as usize;
                dz &= dz - 1;
                add([cube(x - 1, y - 1, z), cube(x, y - 1, z), cube(x, y, z), cube(x - 1, y, z)], true, a >> y & 1 == 1);
            }
            let mut dy = (a ^ (a >> 1)) & inner;
            while dy != 0 {
                let y = dy.trailing_zeros() as usize;
                dy &= dy - 1;
                add([cube(x - 1, y, z - 1), cube(x, y, z - 1), cube(x, y, z), cube(x - 1, y, z)], false, a >> y & 1 == 1);
            }
        }
    }
    (quads, inside_out)
}

/// Step 3: simplify, and turn quads into triangles. Vertices in the same
/// 4x4x4 (then 2x2x2) block of cubes are merged into one when they are the
/// same material and lie on a common plane to within a fraction of a cell.
/// Flat and gently curved ground loses most of its triangles; edges, bumps
/// and thin things keep theirs. Border vertices are never touched, so chunks
/// still join exactly.
/// Returns the triangles, and for each whether it is inside out (see `net_quads`).
fn simplify(net: &mut Net, quads: &[[u32; 4]], inside_out: &[bool]) -> (Vec<[u32; 3]>, Vec<bool>) {
    let Net { verts, positions, normals, outer, cubes, .. } = net;
    let nv = verts.len();
    let mut remap: Vec<u32> = (0..nv as u32).collect();
    let mut taken = vec![false; nv];
    for shift in [2u32, 1] {
        let mut groups: HashMap<u32, Vec<u32>> = HashMap::new();
        for v in 0..nv {
            if !outer[v] && !taken[v] {
                let c = cubes[v];
                let key = (c[0] as u32 >> shift) | (c[1] as u32 >> shift) << 8 | (c[2] as u32 >> shift) << 16;
                groups.entry(key).or_default().push(v as u32);
            }
        }
        let mut keys: Vec<u32> = groups.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            let g = &groups[&key];
            if g.len() < 2 || g.iter().any(|&v| verts[v as usize].mat != verts[g[0] as usize].mat) {
                continue;
            }
            let Some(n) = g.iter().map(|&v| normals[v as usize]).sum::<Vec3>().try_normalize() else { continue };
            let c = g.iter().map(|&v| positions[v as usize]).sum::<Vec3>() / g.len() as f32;
            if g.iter().any(|&v| normals[v as usize].dot(n) < 0.80 || (positions[v as usize] - c).dot(n).abs() > SIMPLIFY_TOLERANCE) {
                continue;
            }
            let src = verts[g[0] as usize];
            let id = verts.len() as u32;
            verts.push(pack(c, n, src.mat as u8, src.mat >> 8 & 1 != 0));
            positions.push(c);
            normals.push(n);
            for &v in g {
                remap[v as usize] = id;
                taken[v as usize] = true;
            }
        }
    }
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(quads.len() * 2);
    let mut tri_inside_out: Vec<bool> = Vec::with_capacity(quads.len() * 2);
    for (q, &f) in quads.iter().zip(inside_out) {
        let r = [remap[q[0] as usize], remap[q[1] as usize], remap[q[2] as usize], remap[q[3] as usize]];
        for t in [[r[0], r[1], r[2]], [r[0], r[2], r[3]]] {
            if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                tris.push(t);
                tri_inside_out.push(f);
            }
        }
    }
    (tris, tri_inside_out)
}

/// The masses of leaves need far fewer triangles than the grid gives them.
/// A mass is only drawn from some way off (up close its leaves are drawn
/// instead: see the fragment shader, `pattern >= smoothstep(2.5, 5.5, px_cm)`),
/// where a 4 cm triangle is a pixel or two; and the holes and ragged edge
/// that make it read as foliage are cut by a noise of the position, not by
/// the mesh. Yet `simplify` leaves a mass nearly all its triangles, because
/// it is round everywhere: they were a third of all the triangles of the
/// two finest rings, 18 M of them around a wood.
///
/// So here its vertices are merged by blocks of `LEAF_FACET_CM`: all those of
/// one block (and one material) become one, at their average. Triangles
/// that lose a corner that way go, and so do doubles. The blocks are
/// aligned on the world, so two chunks cut a mass alike; they do not join
/// exactly at the border, which the holes in the foliage hide.
const LEAF_FACET_CM: i32 = 24;
fn coarsen(net: &mut Net, tris: &mut Vec<[u32; 3]>, inside_out: &mut Vec<bool>, s: i32) {
    // Blocks of 6 cells (24 cm) in the finest ring, of 2 (32 cm) in the next; coarser rings are left alone.
    let k = (LEAF_FACET_CM as f32 / s as f32).ceil();
    if s > 16 || k < 2.0 {
        return;
    }
    let Net { verts, positions, normals, .. } = net;
    let mut block: HashMap<(i32, i32, i32, u16), (Vec3, Vec3, f32, u32)> = HashMap::new();
    let key_of = |p: Vec3, mat: u16| {
        let p = (p / k).floor().as_ivec3();
        (p.x, p.y, p.z, mat)
    };
    for &v in tris.iter().flatten() {
        let e = block.entry(key_of(positions[v as usize], verts[v as usize].mat)).or_insert((Vec3::ZERO, Vec3::ZERO, 0.0, u32::MAX));
        // (A vertex counts once per triangle it is in: near enough to an average by area.)
        e.0 += positions[v as usize];
        e.1 += normals[v as usize];
        e.2 += 1.0;
    }
    let mut seen: HashSet<[u32; 3]> = HashSet::new();
    let mut keep = Vec::with_capacity(tris.len());
    for tri in tris.iter_mut() {
        for v in tri.iter_mut() {
            let src = verts[*v as usize];
            let e = block.get_mut(&key_of(positions[*v as usize], src.mat)).unwrap();
            if e.3 == u32::MAX {
                e.3 = verts.len() as u32;
                let (c, n) = (e.0 / e.2, e.1.normalize_or(normals[*v as usize]));
                verts.push(pack_x(c, n, src.mat as u8, src.mat & 0xff00, 0.0));
                positions.push(c);
                normals.push(n);
            }
            *v = e.3;
        }
        let mut sorted = *tri;
        sorted.sort_unstable();
        keep.push(tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2] && seen.insert(sorted));
    }
    let mut it = keep.iter();
    tris.retain(|_| *it.next().unwrap());
    let mut it = keep.iter();
    inside_out.retain(|_| *it.next().unwrap());
}

/// Step 4: skirts. Along the mesh's open border, add a strip reaching into
/// the ground. It is hidden inside the terrain and covers the small gaps
/// where a fine ring meets a coarser one.
fn add_skirts(net: &mut Net, quads: &[[u32; 4]], tris: &mut Vec<[u32; 3]>) {
    let Net { verts, positions, normals, outer, .. } = net;
    let mut edge_use: HashMap<(u32, u32), u8> = HashMap::new();
    for q in quads {
        for e in 0..4 {
            let (a, b) = (q[e], q[(e + 1) % 4]);
            if outer[a as usize] && outer[b as usize] {
                *edge_use.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
    }
    let mut lowered: HashMap<u32, u32> = HashMap::new();
    let mut border: Vec<(u32, u32)> = edge_use.into_iter().filter(|(_, n)| *n == 1).map(|(e, _)| e).collect();
    border.sort_unstable();
    for (a, b) in border {
        let mut low = |v: u32, verts: &mut Vec<Vert>| {
            *lowered.entry(v).or_insert_with(|| {
                let src = verts[v as usize];
                verts.push(pack(positions[v as usize] - normals[v as usize] * SKIRT, normals[v as usize], src.mat as u8, src.mat >> 8 & 1 != 0));
                verts.len() as u32 - 1
            })
        };
        let (la, lb) = (low(a, verts), low(b, verts));
        tris.push([a, b, lb]);
        tris.push([a, lb, la]);
    }
}

/// The grass-covered triangles of a surface, kept for `blades`. None at the
/// levels that have no blades, or where no grass grows.
fn grass_ground(l: u32, cc: IVec3, tile: &Tile, net: &Net, tris: &[[u32; 3]]) -> Option<GrassGround> {
    if t::cell_size(l) > 4 {
        return None;
    }
    let mut new_id: HashMap<u32, u32> = HashMap::new();
    let mut points = Vec::new();
    let mut out = Vec::new();
    for tri in tris {
        if tri.iter().all(|&v| net.verts[v as usize].mat == t::GRASS as u16) {
            out.push(tri.map(|v| {
                *new_id.entry(v).or_insert_with(|| {
                    points.push((net.positions[v as usize], net.normals[v as usize]));
                    points.len() as u32 - 1
                })
            }));
        }
    }
    (!out.is_empty()).then(|| GrassGround { l, cc, cover: tile.cover.clone(), points, tris: out })
}

/// Real blades of grass over a chunk's turf: thin triangles, one a blade.
/// `level`: 2 at full density, 1 thinned out with wider blades (for further
/// away), 0 none. Dig the ground away and its grass goes with it.
///
/// The blades are a mesh of their own, made from the turf's triangles
/// alone. They used to be part of the chunk's mesh, so that every change of
/// level made the whole chunk again, its voxels, its surface and its trees:
/// some 70 columns for every 2.5 m walked, twice the new columns that
/// arrive at the edge of the finest ring meanwhile. Through the wood by the
/// house (`--run`, 120 m), the most columns waiting at one time went from
/// 380 to 280 at a walk and from about 670 to 520 at a run. The picture and
/// the number of triangles are as they were.
pub fn blades(g: &GrassGround, level: u8) -> (Vec<Vert>, Vec<u16>) {
    let (mut verts, mut idx) = (Vec::new(), Vec::new());
    if level == 0 {
        return (verts, idx);
    }
    let sf = t::cell_size(g.l) as f32;
    let world = (g.cc * CHUNK).as_vec3();
    let corners = |t: &[u32; 3]| t.map(|v| g.points[v as usize]);
    let area_of = |c: &[(Vec3, Vec3); 3]| (c[1].0 - c[0].0).cross(c[2].0 - c[0].0).length() * 0.5 * sf * sf;
    // First measure how much grass there is, so a chunk with a lot of it
    // gets evenly thinner cover instead of running out part-way (which
    // showed as bare strips along chunk edges).
    let grass_cm2: f32 = g.tris.iter().map(|t| area_of(&corners(t))).sum();
    // (The share is for a chunk of 4 cm cells: one of 1 cm cells covers a
    // sixteenth of the ground, and gets a sixteenth of the blades.)
    let chunk_share = (sf / 4.0).powi(2);
    // Further off (level 1) a third as many blades, each wider.
    let thin = if level == 1 { 3.2 } else { 1.0 };
    let per_blade = (grass_cm2 / (11500.0 * chunk_share)).max(4.6) * thin;
    let mut blades = 0u32;
    for t in &g.tris {
        let c = corners(t);
        let [(pa, na), (pb, nb), (pc, nc)] = c;
        let mid = (pa + pb + pc) / 3.0 + world;
        let seed = t::hash3((mid.x * 16.0) as i32, (mid.y * 16.0) as i32, (mid.z * 16.0) as i32, 0x6A55);
        let want = area_of(&c) / per_blade;
        let count = want as u32 + ((seed & 1023) as f32 / 1023.0 < want.fract()) as u32;
        for i in 0..count {
            if blades >= 13500 {
                break;
            }
            let h = t::hash3(seed as i32, i as i32, 7, 0xB1ADE);
            let rf = |sh: u32| ((h >> sh) & 255) as f32 / 255.0;
            let (mut u, mut v) = (rf(0), rf(8));
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let p = pa + (pb - pa) * u + (pc - pa) * v;
            let n = (na + (nb - na) * u + (nc - na) * v).normalize_or(Vec3::Y);
            let a = rf(16) * t::TURN;
            let side = n.cross(Vec3::new(a.cos(), 0.3, a.sin())).normalize_or(Vec3::X);
            let fwd = n.cross(side);
            // One thin triangle: two base corners, a leaning tip.
            // Short turf, knee-high meadow or a tussock, by where it grows.
            let wp = (p + world) * sf;
            // Toward bare soil or rock the grass thins out and shortens.
            let cover = cover_at(&g.cover, p.x, p.z);
            if rf(20) > 0.06 + 0.94 * cover {
                continue;
            }
            let tall = t::grass_height(wp.x as i32, wp.z as i32, wp.y) * (0.25 + 0.75 * cover);
            let height = (6.0 + rf(24) * 7.0) * tall / sf;
            let tip = p + n * height + (side * (rf(4) - 0.5) + fwd * (rf(12) - 0.5)) * height * (0.7 / tall.sqrt());
            let w = 0.42 * tall.sqrt() * thin.sqrt() / sf;
            let base = verts.len() as u16;
            verts.push(pack_x(p - side * w, n, t::BLADE, 0, height / 32.0));
            verts.push(pack_x(p + side * w, n, t::BLADE, 0, height / 32.0));
            verts.push(pack_x(tip, n, t::BLADE, 1 << 9, height / 32.0));
            idx.extend([base, base + 1, base + 2]);
            blades += 1;
        }
    }
    (verts, idx)
}

/// Step 5: sprigs of leaves, at the finest levels only: cards scattered
/// over the surfaces of crowns.
fn scatter(l: u32, cc: IVec3, net: &mut Net, tris: &mut Vec<[u32; 3]>, surface_tris: usize, rests: Option<&Rests>) {
    let Net { verts, positions, normals, .. } = net;
    let s = t::cell_size(l);
    if s <= 4 {
        let sf = s as f32;
        let mut leaves = 0u32;
        let world = (cc * CHUNK).as_vec3();
        // First measure how much foliage there is, so a chunk with a lot of
        // it gets evenly thinner cover instead of running out part-way.
        let mut leaf_cm2 = 0f32;
        let leafy = |m: u16| m == t::LEAVES as u16 || m == t::NEEDLES as u16;
        for t in &tris[..surface_tris] {
            let m = verts[t[0] as usize].mat;
            if m == verts[t[1] as usize].mat && m == verts[t[2] as usize].mat && leafy(m) {
                let (pa, pb, pc) = (positions[t[0] as usize], positions[t[1] as usize], positions[t[2] as usize]);
                leaf_cm2 += (pb - pa).cross(pc - pa).length() * 0.5 * sf * sf;
            }
        }
        // (For a chunk of 4 cm cells, as with the grass in `blades`.)
        let per_leaf = (leaf_cm2 / (4200.0 * (sf / 4.0).powi(2))).max(120.0);
        for ti in 0..surface_tris {
            let t = tris[ti];
            let m = verts[t[0] as usize].mat;
            if m != verts[t[1] as usize].mat || m != verts[t[2] as usize].mat || !leafy(m) {
                continue;
            }
            let (pa, pb, pc) = (positions[t[0] as usize], positions[t[1] as usize], positions[t[2] as usize]);
            let (na, nb, nc) = (normals[t[0] as usize], normals[t[1] as usize], normals[t[2] as usize]);
            let area_cm2 = (pb - pa).cross(pc - pa).length() * 0.5 * sf * sf;
            let mid = (pa + pb + pc) / 3.0 + world;
            // On a piece at rest, the sprigs are chosen and turned where it grew, and
            // brought by its pose to where it lies, as they were while it fell (`Rests`).
            let rest = rests.and_then(|r| r.at(mid * sf));
            let chosen_at = rest.map_or(mid, |r| r.pose.back(mid * sf) / sf);
            let to_grown = |v: Vec3| rest.map_or(v, |r| r.pose.rot.inverse() * v);
            let to_lying = |v: Vec3| rest.map_or(v, |r| r.pose.rot * v);
            let seed = t::hash3((chosen_at.x * 16.0) as i32, (chosen_at.y * 16.0) as i32, (chosen_at.z * 16.0) as i32, 0x6A55);
            let want = area_cm2 / per_leaf;
            let count = want as u32 + ((seed & 1023) as f32 / 1023.0 < want.fract()) as u32;
            for i in 0..count {
                if verts.len() > 64500 || leaves >= 4400 {
                    break;
                }
                let h = t::hash3(seed as i32, i as i32, 7, 0xB1ADE);
                let rf = |sh: u32| ((h >> sh) & 255) as f32 / 255.0;
                let (mut u, mut v) = (rf(0), rf(8));
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let p = pa + (pb - pa) * u + (pc - pa) * v;
                let n = (na + (nb - na) * u + (nc - na) * v).normalize_or(Vec3::Y);
                // (Its directions, where the piece grew; `n` stays the surface's.)
                let ng = to_grown(n);
                let a = rf(16) * t::TURN;
                let side = ng.cross(Vec3::new(a.cos(), 0.3, a.sin())).normalize_or(Vec3::X);
                let fwd = ng.cross(side);
                let base = verts.len() as u32;
                // A sprig: a square card that the shader cuts into a twig
                // with leaves along it (see `sprig` in mesh.wgsl). It
                // grows out of the crown, outward and a little downward,
                // and keeps the crown's own normal, so a whole clump of
                // sprigs is shaded as one soft mass.
                let size = if m == t::NEEDLES as u16 { 15.0 } else { 22.0 } * (0.8 + 0.4 * rf(12)) / sf;
                // It lies along the surface, lifting a little, so its
                // leaves face outward like the leaves of a real spray.
                let stem = (ng * (rf(20) * 0.9 - 0.2) + side * 0.90 - Vec3::Y * 0.12).normalize_or(side);
                let across = stem.cross(ng + fwd * (rf(4) - 0.5) * 1.4).normalize_or(fwd);
                let (stem, across) = (to_lying(stem), to_lying(across));
                let root = p - n * (2.0 / sf) - stem * size * 0.15;
                for corner in 0..4u16 {
                    let (u, v) = ((corner & 1) as f32, (corner >> 1) as f32);
                    verts.push(pack_x(root + across * (u - 0.5) * size + stem * v * size, n, m as u8, 1 << 9 | corner << 10, 0.0));
                }
                tris.push([base, base + 1, base + 2]);
                tris.push([base + 2, base + 1, base + 3]);
                leaves += 1;
            }
        }
    }
}

/// How a mass of foliage (`terrain::SHADE` and its kin) is filled with
/// leaves: the material of its leaf cards, the bits that tell the shader
/// which leaf to draw (bits 14 and 15), where in the mass its twigs start
/// (-1 = bottom, 1 = top), the three elevations (radians) they leave at,
/// and the size of its cards.
fn shade_kind(mat: u8) -> Option<(u8, u16, f32, [f32; 3], f32)> {
    Some(match mat {
        t::SHADE => (t::LEAVES, 0, -0.35, [0.05, 0.45, 0.95], 1.0),
        // A birch's twigs hang: they start near the top and fall.
        t::BIRCH_SHADE => (t::LEAVES, 1 << 14, 0.75, [-0.45, -0.95, -1.35], 1.0),
        t::CAMPHOR_SHADE => (t::LEAVES, 1 << 15, -0.35, [0.10, 0.50, 1.00], 1.0),
        // A pine's shoots stand up out of its flat pads.
        t::PINE_SHADE => (t::NEEDLES, 0, -0.5, [0.45, 0.85, 1.25], 1.0),
        // A fir's sprays lie flat along the branch.
        t::FIR_SHADE => (t::NEEDLES, 1 << 14, 0.0, [-0.20, 0.0, 0.22], 0.8),
        _ => return None,
    })
}

/// Leaves on the leafy twigs (`terrain::TWIG`) that run through this chunk.
/// Each twig carries a row of cards along its length. A card lies along the
/// twig, with the twig up its middle, and the shader draws leaves leaving
/// the twig on either side, angled toward its tip (see `shoot` in
/// mesh.wgsl): the leaves are attached where real ones are.
/// How far outside a mass of foliage the feet of its leaf cards go (cm):
/// its twigs end 22 cm outside it, and a little to spare.
const CARD_REACH: f32 = 24.0;

/// A chunk's leaf cards alone (`twig_leaves`), for a chunk with no surface of
/// its own: air beside a bush, or round a crown, can hold the feet of its
/// cards. (They were made only with a chunk's surface: at 4 cm a chunk is
/// 2.56 m and nearly always has some, at 1 cm it is 64 cm, and the leaves at
/// the edge of a bush went missing near the camera.)
fn card_mesh(l: u32, cc: IVec3, cards: &Cards) -> ChunkMesh {
    let mut net = Net::default();
    let mut tris = Vec::new();
    timed(8, || twig_leaves(l, cc, cards.ops, cards.rests, &mut net, &mut tris));
    if tris.is_empty() {
        return ChunkMesh::default();
    }
    timed(9, || compact(&net, 0, &tris, &[], false))
}

/// The leaf cards of a chunk of air (`card_mesh`).
fn air_cards(l: u32, cc: IVec3, ops: &[Op], tile: &Tile) -> ChunkMesh {
    let card_ops = timed(3, || card_prims(l, cc, tile, ops));
    if !card_ops.iter().any(|p| p.mat == t::TWIG || p.mat == t::BIRCH_TWIG || shade_kind(p.mat).is_some()) {
        return ChunkMesh::default();
    }
    let rests = Rests::new(l, cc, &card_ops);
    let mut mesh = card_mesh(l, cc, &Cards { ops: &card_ops, rests: rests.as_ref() });
    if let Some(rests) = &rests
        && !mesh.verts.is_empty()
    {
        tag_rests(cc, rests, &mut mesh);
    }
    mesh
}

fn twig_leaves(l: u32, cc: IVec3, my_ops: &[Prim], rests: Option<&Rests>, net: &mut Net, tris: &mut Vec<[u32; 3]>) {
    let s = t::cell_size(l);
    if s > 4 {
        return;
    }
    const CARD: f32 = 46.0; // cm, along and across the twig
    const STEP: f32 = 15.0; // cm between cards
    let sf = s as f32;
    let origin = (cc * CHUNK * s).as_vec3();
    let size = (CHUNK * s) as f32;
    let verts = &mut net.verts;
    for (ti, twig) in my_ops.iter().enumerate().filter(|(_, p)| p.mat == t::TWIG || p.mat == t::BIRCH_TWIG) {
        // A twig of a piece at rest has its leaves made where it grew, then brought by
        // the piece's pose to where it lies: the leaves it had while it fell (`Rests`).
        let rest = rests.and_then(|r| r.of_op(ti));
        let twig = rest.map_or(twig, |r| &r.grew);
        let place = |p: Vec3| rest.map_or(p, |r| r.pose.at(p));
        let turn = |v: Vec3| rest.map_or(v, |r| r.pose.rot * v);
        let kind: u16 = if twig.mat == t::BIRCH_TWIG { 1 << 14 } else { 0 };
        let len = twig.h.length();
        let axis = twig.h / len.max(1.0);
        let level = axis.cross(Vec3::Y).normalize_or(Vec3::X);
        let n = ((len - CARD * 0.35) / STEP).ceil().max(1.0) as u32;
        for k in 0..n {
            // The last card overhangs the tip, for the leaves at the end.
            let foot = twig.c + axis * (len - CARD * 0.65) * (k as f32 + 0.5) / n as f32;
            let local = place(foot) - origin;
            // Each card belongs to the chunk its foot is in.
            if local.min_element() < 0.0 || local.max_element() >= size || verts.len() > 64500 {
                continue;
            }
            // Not where the twig was cut away.
            if my_ops[ti + 1..].iter().any(|o| o.mat == t::AIR && o.dist(place(foot)) < 0.0) {
                continue;
            }
            let h = t::hash3(foot.x as i32, foot.y as i32, foot.z as i32, 0x7A16);
            let rf = |sh: u32| ((h >> sh) & 255) as f32 / 255.0;
            // Rolled about the twig, alternately one way and the other, so
            // the leaves do not all lie in one plane.
            let roll = (rf(0) - 0.5) * t::TURN * 0.5 + if k % 2 == 0 { 0.8 } else { -0.8 };
            let across = (level * roll.cos() + axis.cross(level) * roll.sin()).normalize_or(level);
            let mut up = across.cross(axis);
            if up.y < 0.0 {
                up = -up;
            }
            let normal = (up + Vec3::Y * 0.6).normalize_or(Vec3::Y);
            let scale = 0.8 + 0.4 * rf(8);
            let mut card = |axis: Vec3, across: Vec3, len: f32| {
                let base = verts.len() as u32;
                for corner in 0..4u16 {
                    let (u, v) = ((corner & 1) as f32, (corner >> 1) as f32);
                    let p = foot + across * (u - 0.5) * len + axis * v * len;
                    verts.push(pack_x((place(p) - origin) / sf, turn(normal), t::LEAVES, 1 << 9 | corner << 10 | 1 << 13 | kind, 0.0));
                }
                tris.push([base, base + 1, base + 2]);
                tris.push([base + 2, base + 1, base + 3]);
            };
            card(axis, across, CARD * scale);
            // A side shoot too fine to be a voxel twig: it leaves the twig
            // here, to one side and then the other, forward and a little up
            // or down, and is drawn on its card with its own leaves.
            let to_side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let shoot = (axis * 0.55 + level * to_side * (0.7 + 0.3 * rf(16)) + Vec3::Y * (rf(24) * 0.7 - 0.25)).normalize_or(axis);
            let flat = shoot.cross(Vec3::Y + axis * (rf(4) - 0.5) * 0.8).normalize_or(axis);
            card(shoot, flat, CARD * 1.25 * scale);
        }
    }
    // The leaves of each mass of foliage. Virtual twigs (too fine for
    // voxels) fan out from its foot through the whole mass, in tiers, and
    // each carries leaf cards along its length with a side shoot at every
    // step: layers of leaves that follow twigs. The mass lets sunlight
    // through (see the shadow ray in light_pass.wgsl), so they are lit.
    for (bi, blob) in my_ops.iter().enumerate() {
        let Some((leaf, kind, hub_at, tiers, card_scale)) = shade_kind(blob.mat) else { continue };
        // (A mass of a piece at rest: as for the twigs above.)
        let rest = rests.and_then(|r| r.of_op(bi));
        let blob = rest.map_or(blob, |r| &r.grew);
        let place = |p: Vec3| rest.map_or(p, |r| r.pose.at(p));
        let turn = |v: Vec3| rest.map_or(v, |r| r.pose.rot * v);
        let seed = t::hash3(blob.c.x as i32, blob.c.y as i32, blob.c.z as i32, 0xB10B);
        let hub = blob.c + Vec3::Y * blob.h.y * hub_at;
        let twigs = ((blob.h.x + blob.h.z) / 13.0) as u32; // about 23 for a mass 3 m across
        for ti in 0..twigs {
            let h = t::hash3(seed as i32, ti as i32, 3, 0xB10C);
            let rf = |sh: u32| ((h >> sh) & 255) as f32 / 255.0;
            // Evenly round the hub, in three tiers: nearly level, rising, steep.
            let az = (ti as f32 + rf(0)) * 2.399_963;
            let el = tiers[(ti % 3) as usize] + (rf(8) - 0.5) * 0.3;
            let dir = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos());
            let level = dir.cross(Vec3::Y).normalize_or(Vec3::X);
            for k in 0..18u32 {
                let foot = hub + dir * (10.0 + k as f32 * STEP * 1.25);
                // The twig ends a little outside the mass.
                if blob.dist(foot) > 22.0 || verts.len() > 64500 {
                    break;
                }
                let local = place(foot) - origin;
                if local.min_element() < 0.0 || local.max_element() >= size {
                    continue;
                }
                if my_ops[bi + 1..].iter().any(|o| o.mat == t::AIR && o.dist(place(foot)) < 0.0) {
                    continue;
                }
                let hk = t::hash3(h as i32, k as i32, 5, 0xB10D);
                let rk = |sh: u32| ((hk >> sh) & 255) as f32 / 255.0;
                let out = (foot - blob.c).normalize_or(Vec3::Y);
                let normal = (out + Vec3::Y * 0.6).normalize_or(Vec3::Y);
                let mut card = |axis: Vec3, across: Vec3, len: f32| {
                    let base = verts.len() as u32;
                    for corner in 0..4u16 {
                        let (u, v) = ((corner & 1) as f32, (corner >> 1) as f32);
                        let p = foot + across * (u - 0.5) * len + axis * v * len;
                        verts.push(pack_x((place(p) - origin) / sf, turn(normal), leaf, 1 << 9 | corner << 10 | 1 << 13 | kind, 0.0));
                    }
                    tris.push([base, base + 1, base + 2]);
                    tris.push([base + 2, base + 1, base + 3]);
                };
                // Along the twig, rolled a little one way or the other.
                let roll = (rk(0) - 0.5) * 1.8;
                let across = (level * roll.cos() + dir.cross(level) * roll.sin()).normalize_or(level);
                let scale = (0.8 + 0.4 * rk(8)) * card_scale;
                card(dir, across, CARD * scale);
                // And a side shoot, left then right, tilted up or down.
                let to_side = if k % 2 == 0 { 1.0 } else { -1.0 };
                let shoot = (dir * 0.5 + level * to_side * (0.6 + 0.4 * rk(16)) + Vec3::Y * (rk(24) * 1.1 - 0.4)).normalize_or(dir);
                let flat = shoot.cross(Vec3::Y + dir * (rk(4) - 0.5) + level * (rk(12) - 0.5) * 1.4).normalize_or(dir);
                card(shoot, flat, CARD * 1.15 * scale);
                // Every third step the side shoot is a longer twig of its
                // own, with two more sets of leaves further along it: in a
                // big mass the foliage branches, it does not just radiate.
                if k % 3 == 1 {
                    let _ = &mut card;
                    for step in 1..3u32 {
                        let at = foot + shoot * (CARD * 0.75 * step as f32);
                        if blob.dist(at) > 22.0 {
                            break;
                        }
                        let twist = (rk(20) - 0.5) * 1.6 + step as f32;
                        let across2 = (flat * twist.cos() + shoot.cross(flat) * twist.sin()).normalize_or(flat);
                        let base = verts.len() as u32;
                        let len = CARD * scale;
                        for corner in 0..4u16 {
                            let (u, v) = ((corner & 1) as f32, (corner >> 1) as f32);
                            let p = at + across2 * (u - 0.5) * len + shoot * v * len;
                            verts.push(pack_x((place(p) - origin) / sf, turn(normal), leaf, 1 << 9 | corner << 10 | 1 << 13 | kind, 0.0));
                        }
                        tris.push([base, base + 1, base + 2]);
                        tris.push([base + 2, base + 1, base + 3]);
                    }
                }
            }
        }
    }
}

/// Step 6: drop the vertices that merging left unused, switch to 16-bit
/// indices, and put the one-sided triangles first. `nv` is the number of
/// vertices the net started with.
fn compact(net: &Net, nv: usize, tris: &[[u32; 3]], inside_out: &[bool], keep_border: bool) -> ChunkMesh {
    let surface_tris = inside_out.len(); // the triangles after these are skirts, blades and leaves
    let Net { verts, outer, .. } = net;
    let mut new_id = vec![u32::MAX; verts.len()];
    let mut out: Vec<Vert> = Vec::new();
    let mut idx: Vec<u16> = Vec::with_capacity(tris.len() * 3);
    let mut both_sides: Vec<u16> = Vec::new();
    let foliage = |v: u32| {
        let m = verts[v as usize].mat as u8;
        m == t::LEAVES || m == t::NEEDLES
    };
    // Border vertices are always kept (neighbouring chunks rely on them matching).
    for v in 0..nv {
        if outer[v] && keep_border {
            new_id[v] = out.len() as u32;
            out.push(verts[v]);
        }
    }
    let mut n_base = 0;
    for (ti, t) in tris.iter().enumerate() {
        if ti == surface_tris {
            n_base = out.len(); // everything after this is skirts, blades and leaves
        }
        if t.iter().any(|&v| new_id[v as usize] == u32::MAX) && out.len() + 3 > 65535 {
            continue;
        }
        let mut t = *t;
        let list = if ti < surface_tris && !t.iter().any(|&v| foliage(v)) {
            // Wind every one-sided triangle counter-clockwise seen from
            // outside, so that the GPU can tell the far side of a hill from
            // the near side.
            if inside_out[ti] {
                t.swap(1, 2);
            }
            // A triangle is drawn as the material of its first corner. Where
            // grass meets other ground, that is to be the other ground: its
            // shading knows both sides and can draw the border inside the
            // triangle (see "Soft, ragged borders" in composite.wgsl), while
            // a grass triangle cannot tell what it borders on. Taken as they
            // came, the border between turf and rock ran along triangle
            // edges, in saw teeth, and so did the one between soil and rock. (Turning a triangle keeps its winding.)
            // Likewise rock comes before soil, and soil before grass.
            let rank = |v: u32| match verts[v as usize].mat as u8 {
                t::GRASS => 0,
                t::DIRT => 1,
                t::STONE | t::DEEPSLATE => 3,
                _ => 2,
            };
            if rank(t[0]) < 2 {
                let k = (0..3).max_by_key(|&k| (rank(t[k]), 3 - k)).unwrap();
                t.rotate_left(k);
            }
            &mut idx
        } else {
            &mut both_sides
        };
        for &v in &t {
            if new_id[v as usize] == u32::MAX {
                new_id[v as usize] = out.len() as u32;
                out.push(verts[v as usize]);
            }
            list.push(new_id[v as usize] as u16);
        }
    }
    if tris.len() == surface_tris {
        n_base = out.len();
    }
    // (The triangles stay in the order they came. Put in the order a graphics card's memory
    // of vertices likes (Forsyth's), 0.68 vertices were worked out per triangle and not 1.02,
    // and the mesh pass was 3.42 ms and not 3.47: nothing. It cost 42 s of the 265 s of work
    // of loading in a wood, and chunks, foliage with them, came that much later to a runner.)
    let one_sided = idx.len() as u32;
    idx.extend(both_sides);
    ChunkMesh { verts: out, idx, n_base, one_sided, grass: None, rests: Vec::new() }
}

/// Surface nets: one vertex per grid cube that the surface passes through,
/// placed at the average of the surface crossings on the cube's edges, and
/// one quad per grid edge that crosses the surface.
///
/// * Terrain vertices slide to the true surface, so the result is smooth.
/// * Vertices touching a built (brick) cell stay at the cube centre instead,
///   so built blocks and walls keep flat faces and sharp edges.
/// * Each chunk owns the grid edges that start in its own 64^3 cells and
///   recomputes the shared border vertices identically, so neighbouring
///   chunks join without gaps.
///
/// Time spent in each stage of generation, summed over all threads
/// (nanoseconds), for `--profile-load`.
pub static STAGE_NS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
pub const STAGES: [&str; 10] = ["column tile", "mask", "ray-tracing tree", "shapes near", "surface points", "quads", "simplify", "skirts + grass + sprigs", "twig leaves", "pack"];

fn timed<T>(stage: usize, f: impl FnOnce() -> T) -> T {
    let t0 = std::time::Instant::now();
    let out = f();
    STAGE_NS[stage].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

pub fn mesh_chunk(l: u32, cc: IVec3, tile: &Tile, cols: &[u128], ops: &[Op]) -> ChunkMesh {
    let my_ops = timed(3, || local_prims(l, cc, tile, ops));
    let rests = Rests::new(l, cc, &my_ops);
    let card_ops = if t::cell_size(l) <= 4 { timed(3, || card_prims(l, cc, tile, ops)) } else { Vec::new() };
    let card_rests = if card_ops.len() == my_ops.len() { None } else { Rests::new(l, cc, &card_ops) };
    // (The same shapes as the chunk's, most often: then its pieces at rest too.)
    let cards = Cards { ops: if card_ops.len() == my_ops.len() { &my_ops } else { &card_ops }, rests: if card_ops.len() == my_ops.len() { rests.as_ref() } else { card_rests.as_ref() } };
    let mut mesh = mesh_shapes(l, cc, tile, cols, &my_ops, &cards, rests.as_ref());
    if let Some(rests) = &rests
        && !mesh.verts.is_empty()
    {
        tag_rests(cc, rests, &mut mesh);
    }
    mesh
}

/// How many pieces at rest one chunk's vertices can tell apart (see `tag_rests`); any
/// more are drawn with the world's textures.
pub const RESTS_PER_CHUNK: usize = 8;

/// The pieces of felled trees at rest in a chunk: which of its shapes are theirs,
/// and which a point is part of (the one whose shape is nearest). A piece at rest
/// is drawn as it was while it fell: its textures where it grew (`tag_rests`), and
/// its leaves made where it grew and brought by its pose to where it lies
/// (`twig_leaves`, `scatter`), so that they stay as they were when it stops.
pub(crate) struct Rests<'a> {
    ops: &'a [Prim],
    of: Vec<Option<crate::felled::Rested>>,
    bins: Bins,
    o: IVec3,
    sf: f32,
}

impl<'a> Rests<'a> {
    fn new(l: u32, cc: IVec3, my_ops: &'a [Prim]) -> Option<Self> {
        if !crate::felled::any() {
            return None;
        }
        let s = t::cell_size(l);
        let o = cc * CHUNK - IVec3::ONE;
        let (lo, hi) = (((o - 2) * s).as_vec3(), ((o + IVec3::splat(PAD as i32 + 2)) * s).as_vec3());
        let mut rests = Vec::new();
        crate::felled::lying_rests(s, lo, hi, &mut rests);
        if rests.is_empty() {
            return None;
        }
        let of: Vec<_> = my_ops.iter().map(|p| rests.iter().find(|r| r.lies == *p).copied()).collect();
        if of.iter().all(Option::is_none) {
            return None;
        }
        Some(Rests { ops: my_ops, of, bins: Bins::new(l, o, my_ops), o, sf: s as f32 })
    }

    /// The piece at rest shape `i` of the chunk is of.
    fn of_op(&self, i: usize) -> Option<&crate::felled::Rested> {
        self.of[i].as_ref()
    }

    /// The piece at rest the point `p` (cm) is part of, if any.
    fn at(&self, p: Vec3) -> Option<&crate::felled::Rested> {
        let cell = ((p / self.sf).floor() - self.o.as_vec3()).clamp(Vec3::ZERO, Vec3::splat((PAD - 1) as f32)).as_uvec3();
        let (_, i) = self
            .bins
            .at(cell.x as usize, cell.y as usize, cell.z as usize)
            .iter()
            .filter(|&&i| self.ops[i as usize].mat != t::AIR)
            .map(|&i| (self.ops[i as usize].dist(p), i))
            .min_by(|a, b| a.0.total_cmp(&b.0))?;
        self.of_op(i as usize)
    }
}

/// Mark the vertices of the felled trees that lie in the chunk, so that their textures
/// are drawn where they grew, as they were while they fell: lying, a trunk's furrows run
/// along it and not up. Each tree vertex of a piece at rest gets the place of that piece
/// in the chunk's list (`ChunkMesh::rests`), from 1, in the spare number of its normal
/// (which only the ground, grass and water use). See `felled::rest_number` and `vs` in
/// mesh.wgsl.
fn tag_rests(cc: IVec3, rests: &Rests, mesh: &mut ChunkMesh) {
    let corner = (cc * CHUNK).as_vec3();
    for v in mesh.verts.iter_mut() {
        if !matches!(v.mat as u8, t::BARK | t::LEAVES | t::NEEDLES | t::TWIG | t::BIRCH | t::BIRCH_TWIG | t::PINE_BARK) {
            continue;
        }
        let p = Vec3::from_array(v.pos.map(unpack));
        let Some(r) = rests.at((corner + p) * rests.sf) else { continue };
        let k = match mesh.rests.iter().position(|&n| n == r.number) {
            Some(k) => k,
            None if mesh.rests.len() < RESTS_PER_CHUNK => {
                mesh.rests.push(r.number);
                mesh.rests.len() - 1
            }
            None => continue,
        };
        v.n[3] = k as i8 + 1;
    }
}

fn mesh_shapes(l: u32, cc: IVec3, tile: &Tile, cols: &[u128], my_ops: &[Prim], cards: &Cards, rests: Option<&Rests>) -> ChunkMesh {
    // Where there are masses of broadleaf foliage, the mesh is made in two
    // parts: everything without them (so that the trunk, boughs and twigs
    // they hide have a surface of their own, to be seen when the leaves have
    // fallen), then the masses.
    let Some(bare) = bare_prims(&my_ops) else { return mesh_part(l, cc, tile, cols, &my_ops, cards, rests, false) };
    let mut mesh = match mask_of(l, cc, tile, &bare) {
        Mask::Mixed(bare_cols) => mesh_part(l, cc, tile, &bare_cols, &bare, cards, rests, false),
        _ => card_mesh(l, cc, cards),
    };
    let leaves = mesh_part(l, cc, tile, cols, &my_ops, cards, rests, true);
    // Indices are 16 bits: leaves that would not fit are left out.
    let mut new_id = vec![u32::MAX; leaves.verts.len()];
    for tri in leaves.idx.chunks_exact(3) {
        if mesh.verts.len() + 3 > 65535 {
            break;
        }
        for &v in tri {
            if new_id[v as usize] == u32::MAX {
                new_id[v as usize] = mesh.verts.len() as u32;
                mesh.verts.push(leaves.verts[v as usize]);
            }
            mesh.idx.push(new_id[v as usize] as u16);
        }
    }
    mesh
}

/// Give every grass vertex how well the grass grows there (see
/// `terrain::grass_cover`), in the vertex's spare number: the shader lets
/// the soil show through by it, so grass gives way to bare ground over a
/// band and not at a line.
fn mark_cover(tile: &Tile, net: &mut Net) {
    for v in net.verts.iter_mut() {
        if v.mat as u8 == t::GRASS && v.mat >> 9 & 1 == 0 {
            v.n[3] = (cover_at(&tile.cover, unpack(v.pos[0]), unpack(v.pos[2])) * 127.0).round() as i8;
        }
    }
}

/// How well the grass grows (0 to 1) at a place given in cells from the
/// chunk's corner: the tile's number for the four columns around, blended
/// (taken from the nearest one, the steps showed as squares in the turf).
fn cover_at(cover: &[u8], x: f32, z: f32) -> f32 {
    // (Column i of the padded tile is centred on cell i - 1 + 0.5.)
    let (fx, fz) = ((x + 0.5).clamp(0.0, PAD as f32 - 1.001), (z + 0.5).clamp(0.0, PAD as f32 - 1.001));
    let (ix, iz) = (fx as usize, fz as usize);
    let (u, v) = (fx - ix as f32, fz - iz as f32);
    let c = |dx: usize, dz: usize| cover[ix + dx + (iz + dz) * PAD] as f32 / 255.0;
    (c(0, 0) * (1.0 - u) + c(1, 0) * u) * (1.0 - v) + (c(0, 1) * (1.0 - u) + c(1, 1) * u) * v
}

/// The mark on a vertex (not a card's, whose bits 10 and 11 say which corner
/// it is) that is a lake's or its shore's: see `mark_shore`.
pub const SHORE_FLAG: u16 = 1 << 10;

/// Mark what is a lake's or its shore's. The shaders make the ground dark
/// and glossy just over the lakes' level, and dim with ripples of light
/// under it, by height alone; they did so in any hole dug that low, where
/// there is no water (a bright ring around a dry pit at the lake's level,
/// and the look of a lake's bed under it). So they now ask for this mark.
///
/// Marked: all of a lake's columns (`terrain::lake_level`), dug or not,
/// and of the columns whose ground was made within 28 cm over a lake's
/// level, where the wet band is, what is not under that ground (3 cells
/// are allowed, for a slope within a column). So a pit's walls are not,
/// but for a lake's own.
fn mark_shore(l: u32, cc: IVec3, tile: &Tile, net: &mut Net) {
    if tile.hmin >= t::WATER + 28.0 {
        return;
    }
    let sf = t::cell_size(l) as f32;
    // (The padded chunk starts one cell before.)
    let at = |q: u16| ((unpack(q) + 1.0).round().max(0.0) as usize).min(PAD - 1);
    for v in net.verts.iter_mut().filter(|v| v.mat & 1 << 9 == 0) {
        let ground = tile.h[at(v.pos[0]) + at(v.pos[2]) * PAD];
        let y = ((cc.y * CHUNK) as f32 + unpack(v.pos[1])) * sf;
        if t::lake_level(ground).is_some() || (ground < t::WATER + 28.0 && y > ground - 3.0 * sf) {
            v.mat |= SHORE_FLAG;
        }
    }
}

/// Mark the ground that lies under broadleaf crowns: bits 14 and 15 of a
/// ground vertex say how far under (0 = in the open, 3 = well under). That
/// is where the leaves fall in autumn (see `leaf_carpet` in materials.wgsl).
/// `nv`: the number of surface vertices.
fn mark_canopy(l: u32, cc: IVec3, tile: &Tile, net: &mut Net, nv: usize) {
    let masses = &tile.crowns;
    if masses.is_empty() {
        return;
    }
    // How far under a crown each column of the padded chunk is.
    let sf = t::cell_size(l) as f32;
    let o = cc * CHUNK - IVec3::ONE;
    let mut cover = vec![0f32; PAD * PAD];
    // And whose crown covers it most: 1 oak, 2 birch, 3 camphor (its fallen
    // leaves are mostly of that tree).
    let mut whose = vec![0u16; PAD * PAD];
    for m in masses {
        let code = match m.mat {
            t::SHADE => 1u16,
            t::BIRCH_SHADE => 2,
            t::CAMPHOR_SHADE => 3,
            _ => 0,
        };
        // Leaves drift: they lie somewhat beyond the crown's edge too.
        let (c, h) = t::leaf_drift(m);
        let x0 = (((c.x - h.x) / sf).floor() as i32 - o.x).max(0);
        let x1 = (((c.x + h.x) / sf).ceil() as i32 - o.x).min(PAD as i32 - 1);
        let z0 = (((c.z - h.z) / sf).floor() as i32 - o.z).max(0);
        let z1 = (((c.z + h.z) / sf).ceil() as i32 - o.z).min(PAD as i32 - 1);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let d = Vec2::new((((x + o.x) as f32 + 0.5) * sf - c.x) / h.x, (((z + o.z) as f32 + 0.5) * sf - c.z) / h.z);
                let w = ((1.0 - d.length_squared()) * 1.8).clamp(0.0, 1.0);
                let i = x as usize + z as usize * PAD;
                if w > cover[i] {
                    cover[i] = w;
                    whose[i] = code;
                }
            }
        }
    }
    let _ = nv;
    for v in net.verts.iter_mut() {
        // The ground, and the grass blades standing on it (leaves lie on those too).
        let ground = matches!(v.mat as u8, t::GRASS | t::DIRT | t::STONE | t::SAND | t::PEBBLE | t::LITTER | t::BLADE);
        if ground && v.mat >> 14 == 0 {
            // (The padded chunk starts one cell before.)
            let at = |q: u16| ((unpack(q) + 1.0).round().max(0.0) as usize).min(PAD - 1);
            let i = at(v.pos[0]) + at(v.pos[2]) * PAD;
            // (Bits 11 and 13 are a card's or a mass of leaves', never the ground's.)
            v.mat |= ((cover[i] * 3.0).round() as u16) << 14 | (whose[i] & 1) << 11 | (whose[i] >> 1) << 13;
        }
    }
}

/// The mesh of a chunk holding the shapes `my_ops`, whose solid cells are
/// `cols`. With `leaves_only`, just the surface of its masses of broadleaf
/// foliage. `card_ops`: the shapes that carry leaf cards (twigs, and all
/// masses of foliage, whether `my_ops` has them or not).
#[allow(clippy::too_many_arguments)]
/// `card_ops` are the chunk's shapes, all of them (`rests` is of those).
#[allow(clippy::too_many_arguments)]
fn mesh_part(l: u32, cc: IVec3, tile: &Tile, cols: &[u128], my_ops: &[Prim], cards: &Cards, rests: Option<&Rests>, leaves_only: bool) -> ChunkMesh {
    // (No surface: its leaf cards still, if it is not the masses' part.)
    let none = || if leaves_only { ChunkMesh::default() } else { card_mesh(l, cc, cards) };
    let mut net = timed(4, || net_vertices(l, cc, tile, cols, my_ops));
    if net.verts.is_empty() {
        return none();
    }
    let (quads, inside_out) = timed(5, || net_quads(cols, &net.vid));
    if quads.is_empty() {
        return none();
    }
    let nv = net.verts.len();
    let (mut tris, mut inside_out) = timed(6, || simplify(&mut net, &quads, &inside_out));
    // The masses of leaves round twig sprays are drawn as a veil (see
    // `terrain::SHADE`): as foliage, marked.
    // (Bit 14 marks birch foliage: other leaves, another colour.)
    for v in net.verts.iter_mut() {
        match v.mat as u8 {
            m if shade_kind(m).is_some() => {
                let (leaf, kind, ..) = shade_kind(m).unwrap();
                v.mat = leaf as u16 | (v.mat & 0xff00) | 1 << 13 | kind;
            }
            _ => {}
        }
    }
    if leaves_only {
        let leafy = |v: u32| {
            let m = net.verts[v as usize].mat;
            m as u8 == t::LEAVES && (m >> 13) & 1 == 1
        };
        let keep: Vec<bool> = tris.iter().map(|tri| tri.iter().any(|&v| leafy(v))).collect();
        let mut k = keep.iter();
        tris.retain(|_| *k.next().unwrap());
        let mut k = keep.iter();
        inside_out.retain(|_| *k.next().unwrap());
    }
    if leaves_only {
        coarsen(&mut net, &mut tris, &mut inside_out, t::cell_size(l));
    }
    let surface_tris = tris.len();
    let grass = if leaves_only { None } else { grass_ground(l, cc, tile, &net, &tris) };
    timed(7, || {
        if !leaves_only {
            add_skirts(&mut net, &quads, &mut tris);
        }
        scatter(l, cc, &mut net, &mut tris, surface_tris, rests);
    });
    if !leaves_only {
        timed(8, || {
            mark_cover(tile, &mut net);
            mark_canopy(l, cc, tile, &mut net, nv);
            mark_shore(l, cc, tile, &mut net);
            twig_leaves(l, cc, cards.ops, cards.rests, &mut net, &mut tris)
        });
    }
    let mut mesh = timed(9, || compact(&net, nv, &tris, &inside_out, !leaves_only));
    mesh.grass = grass;
    mesh
}

/// Generate one chunk. `mesh` = also build the smooth mesh.
/// `detail` = also make real grass blades for it (see `blades`): 2 at full density, 1 thinned out (for further away).
pub fn chunk_gen(l: u32, cc: IVec3, tile: &Tile, ops: &[Op], mesh: bool, detail: u8) -> Option<ChunkData> {
    // (A chunk of nothing but air may still hold the surface of a lake.)
    let cols = match timed(1, || chunk_mask(l, cc, tile, ops)) {
        Mask::Mixed(cols) => Some(cols),
        Mask::Air => None,
        Mask::Solid => return None,
    };
    let (nodes, mats) = cols.as_ref().and_then(|cols| timed(2, || tree_build(l, cc, tile, cols, ops))).unwrap_or_default();
    let ChunkMesh { mut verts, mut idx, one_sided, grass, rests, .. } = match &cols {
        Some(cols) if mesh => mesh_chunk(l, cc, tile, cols, ops),
        // Air, but perhaps the feet of leaf cards (see `card_mesh`).
        None if mesh && t::cell_size(l) <= 4 => air_cards(l, cc, ops, tile),
        _ => Default::default(),
    };
    let grass = grass.map(std::sync::Arc::new);
    let blades = grass.as_ref().map(|g| timed(7, || blades(g, detail))).unwrap_or_default();
    let mut water = 0;
    if mesh {
        let (wv, wi) = water_mesh(l, cc, tile, cols.as_deref());
        // (Indices are 16 bits: in the rare chunk with no room left, no water.)
        if !wi.is_empty() && verts.len() + wv.len() <= 65535 {
            let base = verts.len() as u16;
            verts.extend(wv);
            idx.extend(wi.iter().map(|i| i + base));
            water = wi.len() as u32;
        }
    }
    let overhang = verts.iter().flat_map(|v| v.pos).map(|q| (-unpack(q)).max(unpack(q) - CHUNK as f32)).fold(0.0, f32::max);
    (!nodes.is_empty() || !idx.is_empty()).then_some(ChunkData { nodes, mats, verts, idx, one_sided, water, grass, blades, blade_level: detail, rests, overhang })
}

/// The generated river over one column of chunks, at the corners of its
/// cells: the surface's height and what the water is like there (none: no
/// river near), and whether the corner is in the water.
///
/// It is the same for every chunk of the column, and a column is some
/// thirty chunks high, made one after the other by one thread. Each of them
/// used to work it out again (4225 look-ups of the river, three times that
/// where it is in reach), to find in most cases that the river runs at some
/// other height: 27 s of the 200 s of work of a load at the start, which the
/// load profile did not count. So the last column is kept, per thread.
struct RiverTop {
    top: Vec<Option<(f32, [f32; 4])>>,
    inside: Vec<bool>,
    /// `top` with how much it is a fall (see `with_falls`): worked out when first wanted.
    falls: std::cell::OnceCell<Vec<Option<(f32, [f32; 4])>>>,
}

fn river_of_column(l: u32, cx: i32, cz: i32) -> std::rc::Rc<RiverTop> {
    thread_local! {
        static LAST: std::cell::RefCell<Option<((u32, i32, i32), std::rc::Rc<RiverTop>)>> = const { std::cell::RefCell::new(None) };
    }
    LAST.with(|last| {
        let mut last = last.borrow_mut();
        if let Some((key, river)) = last.as_ref()
            && *key == (l, cx, cz)
        {
            return river.clone();
        }
        let s = t::cell_size(l);
        let n = CHUNK as usize + 1;
        let (x0, z0) = (cx * CHUNK * s, cz * CHUNK * s);
        let mut inside = vec![false; n * n];
        let top = (0..n * n)
            .map(|v| {
                let (x, z) = ((x0 + (v % n) as i32 * s) as f64, (z0 + (v / n) as i32 * s) as f64);
                let a = crate::water::at(x, z)?;
                // (Where it has reached the lake, the lake's surface is the water.)
                if a.top <= t::WATER + 2.0 {
                    return None;
                }
                inside[v] = a.r < a.half;
                // (Last: how far across the stream, 0.5 at the water's edge. See `fs_water`.)
                Some((a.top, [a.dir.0 * a.speed, a.dir.1 * a.speed, 0.0, (a.r / (2.0 * a.half)).min(1.0)]))
            })
            .collect();
        let river = std::rc::Rc::new(RiverTop { top, inside, falls: Default::default() });
        *last = Some(((l, cx, cz), river.clone()));
        river
    })
}

impl RiverTop {
    /// How much it is a fall: by how steeply the surface drops the way the water runs.
    fn with_falls(&self, s: i32, x0: i32, z0: i32) -> &[Option<(f32, [f32; 4])>] {
        let n = CHUNK as usize + 1;
        let sf = s as f32;
        self.falls.get_or_init(|| {
            self.top
                .iter()
                .enumerate()
                .map(|(v, t)| {
                    let (w, f) = (*t)?;
                    let (x, z) = ((x0 + (v % n) as i32 * s) as f64, (z0 + (v / n) as i32 * s) as f64);
                    let speed = (f[0] * f[0] + f[1] * f[1]).sqrt().max(1e-3);
                    let d = sf.max(48.0);
                    let (dx, dz) = ((f[0] / speed * d) as f64, (f[1] / speed * d) as f64);
                    let drop = match (crate::water::at(x - dx, z - dz), crate::water::at(x + dx, z + dz)) {
                        (Some(up), Some(down)) => (up.top - down.top) / (2.0 * d),
                        _ => 0.0,
                    };
                    let fall = t::smoothstep(0.5, 1.2, drop);
                    Some((w, [f[0], f[1], if fall > 0.0 { 0.5 + 0.5 * fall } else { 0.0 }, f[3]]))
                })
                .collect()
        })
    }
}

/// The surface of the water in a chunk, as triangles: drawn after the
/// ground, into a picture of their own (how far off the water is in each
/// pixel), which the lighting and shading read.
///
/// A lake's surface is over the columns that are a lake's (`t::lake_level`)
/// and one column into its shore; not over a hole dug lower than the lake
/// somewhere else. (It used to be wherever a cell just under the lakes'
/// height was open: a pit dug anywhere down to that height had water in it.
/// A pit opened to a lake does fill: with running water, see flow.rs.)
/// A river's surface is the generated one
/// (`water::at`): near the camera the running water is voxels of its own,
/// drawn from a volume (flow.rs), and there these triangles are not drawn
/// (`fs_water` in mesh.wgsl); beyond it they are the river, at every level
/// of detail like the ground.
///
/// There is a surface in a column if the cell just under its height is not
/// solid: in this column or in one beside it, so that the surface reaches a
/// cell into the shore and the ground's own mesh, which is smooth, cuts the
/// waterline. `cols`: the chunk's padded occupancy (none: all air).
///
/// A vertex carries the water's velocity and what it is like where a normal
/// would be (see `fs_water` in mesh.wgsl): -1 for still water; for a river
/// 0, or from 0.5 to 1 as it is a fall; and for a river how far across the
/// stream it is, from the middle (0) to the water's edge (0.5) and beyond.
pub fn water_mesh(l: u32, cc: IVec3, tile: &Tile, cols: Option<&[u128]>) -> (Vec<Vert>, Vec<u16>) {
    let none = (Vec::new(), Vec::new());
    if t::scene() != t::Scene::World {
        return none;
    }
    let s = t::cell_size(l);
    let sf = s as f32;
    let oc = cc * CHUNK;
    let rows = oc.y..oc.y + CHUNK;
    // The cell just under a surface at height `w`.
    let under = |w: f32| (w / sf).ceil() as i32 - 1;
    let n = CHUNK as usize + 1;
    // (Padded by a cell on every side: column (i, j) is at (i + 1, j + 1), row y at bit y + 1.)
    let open = |i: i32, j: i32, y: i32| match cols {
        Some(cols) => cols[(i + 1) as usize + (j + 1) as usize * PAD] >> (y - oc.y + 1) & 1 == 0,
        None => true,
    };
    let beside = |i: i32, j: i32, y: i32| open(i, j, y) || open(i - 1, j, y) || open(i + 1, j, y) || open(i, j - 1, y) || open(i, j + 1, y);
    let (mut verts, mut idx) = (Vec::new(), Vec::new());
    // The squares of the surface `top` (its height and what the water is like, at each corner
    // of the chunk's columns; none: no water) that pass `wet`.
    let mut lay = |top: &[Option<(f32, [f32; 4])>], wet: &dyn Fn(i32, i32, [f32; 4]) -> bool| {
        let mut id = vec![u16::MAX; n * n];
        for j in 0..CHUNK {
            for i in 0..CHUNK {
                let k = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)].map(|(a, b)| a as usize + b as usize * n);
                let [Some(a), Some(b), Some(c), Some(d)] = k.map(|v| top[v]) else { continue };
                if !wet(i, j, [a.0, b.0, c.0, d.0]) {
                    continue;
                }
                for &v in &k {
                    if id[v] == u16::MAX {
                        id[v] = verts.len() as u16;
                        let (w, f) = top[v].unwrap();
                        let p = Vec3::new((v % n) as f32, w / sf - oc.y as f32, (v / n) as f32);
                        verts.push(pack_x(p, Vec3::new((f[0] / WATER_SPEED).clamp(-1.0, 1.0), (f[1] / WATER_SPEED).clamp(-1.0, 1.0), f[2]), t::WATER_SURFACE, 0, f[3]));
                    }
                }
                idx.extend([id[k[0]], id[k[2]], id[k[1]], id[k[1]], id[k[2]], id[k[3]]]);
            }
        }
    };
    // The lakes.
    // (As they were made, and where they have gone since: the holes opened to a lake that have filled, see flow.rs.)
    let mut flooded = vec![false; PAD * PAD];
    let cell = crate::flow::FLOOD_CELL;
    for (x, z) in crate::flow::flooded_in((oc.x - 1) * s, (oc.z - 1) * s, (oc.x + CHUNK + 1) * s, (oc.z + CHUNK + 1) * s) {
        for j in (z.div_euclid(s) - oc.z + 1).max(0)..=((z + cell - 1).div_euclid(s) - oc.z + 1).min(PAD as i32 - 1) {
            for i in (x.div_euclid(s) - oc.x + 1).max(0)..=((x + cell - 1).div_euclid(s) - oc.x + 1).min(PAD as i32 - 1) {
                flooded[i as usize + j as usize * PAD] = true;
            }
        }
    }
    let level = |i: i32, j: i32| {
        let at = (i + 1) as usize + (j + 1) as usize * PAD;
        t::lake_level(tile.h[at]).or(flooded[at].then_some(t::WATER))
    };
    let levels: Vec<Option<f32>> = (0..n * n).map(|v| [(0, 0), (-1, 0), (0, -1), (-1, -1)].iter().find_map(|(a, b)| level((v % n) as i32 + a, (v / n) as i32 + b))).collect();
    if levels.iter().flatten().any(|w| rows.contains(&under(*w))) {
        let top: Vec<Option<(f32, [f32; 4])>> = (0..n * n)
            .map(|v| {
                // (A corner one column into the shore has the level of the lake beside it.)
                let (i, j) = ((v % n) as i32, (v / n) as i32);
                let w = levels[v].or_else(|| [(-2, -1), (1, -1), (-2, 0), (1, 0), (-1, -2), (-1, 1), (0, -2), (0, 1)].iter().find_map(|(a, b)| level((i + a).clamp(-1, CHUNK), (j + b).clamp(-1, CHUNK))))?;
                Some((w, [0.0, 0.0, -1.0, 0.0]))
            })
            .collect();
        let is_lake = |i: i32, j: i32| level(i, j).is_some();
        lay(&top, &|i, j, h| {
            let y = under(h[0]);
            rows.contains(&y) && beside(i, j, y) && (is_lake(i, j) || is_lake(i - 1, j) || is_lake(i + 1, j) || is_lake(i, j - 1) || is_lake(i, j + 1))
        });
    }
    // The rivers. (Not at the coarsest levels, whose cells are wider than a stream.)
    let (x0, z0) = (oc.x * s, oc.z * s);
    if s <= RIVER_CELL && crate::water::near_box(x0 - s, z0 - s, x0 + (CHUNK + 1) * s, z0 + (CHUNK + 1) * s) {
        let river = river_of_column(l, cc.x, cc.z);
        let inside = &river.inside;
        let (lo, hi) = ((rows.start * s) as f32 - sf, (rows.end * s) as f32 + sf);
        let any = river.top.iter().zip(inside).any(|(t, &inside)| inside && t.is_some_and(|(w, _)| w >= lo && w <= hi));
        if any {
            let top = river.with_falls(s, x0, z0);
            lay(top, &|i, j, h| {
                let k = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)].map(|(a, b)| a as usize + b as usize * n);
                if !k.iter().any(|&v| inside[v]) || !rows.contains(&under(0.25 * (h[0] + h[1] + h[2] + h[3]))) {
                    return false;
                }
                // (In a fall the square stands on end and passes many rows: any of them.)
                let (lo, hi) = (under(h.iter().copied().fold(f32::MAX, f32::min)), under(h.iter().copied().fold(f32::MIN, f32::max)));
                (lo.max(rows.start - 1)..=hi.min(rows.end)).any(|y| beside(i, j, y))
            });
        }
    }
    (verts, idx)
}

/// Levels whose cells are wider than this, cm, have no rivers in their meshes.
const RIVER_CELL: i32 = 256;

/// The fastest water a vertex can say (cm/s): mesh.wgsl has the same number.
pub(crate) const WATER_SPEED: f32 = 508.0;

/// Find the first solid cell of level `l` along a ray, using exactly the
/// occupancy the renderer was given. Returns (hit cell, empty cell before it).
pub fn pick(l: u32, ro_cm: DVec3, rd: Vec3, max_cm: f32, ops: &[Op]) -> Option<(IVec3, IVec3)> {
    let s = t::cell_size(l) as f64;
    let ro = ro_cm / s;
    let max = max_cm / s as f32;
    let mut tiles: HashMap<(i32, i32), Tile> = HashMap::new();
    let mut masks: HashMap<IVec3, Mask> = HashMap::new();
    let mut v = ro.floor().as_ivec3();
    let step = IVec3::new(rd.x.signum() as i32, rd.y.signum() as i32, rd.z.signum() as i32);
    let inv = Vec3::new(1.0 / rd.x.abs().max(1e-9), 1.0 / rd.y.abs().max(1e-9), 1.0 / rd.z.abs().max(1e-9));
    let frac = (ro - ro.floor()).as_vec3();
    let first = |f: f32, s: i32| if s > 0 { 1.0 - f } else { f };
    let mut tmax = Vec3::new(first(frac.x, step.x), first(frac.y, step.y), first(frac.z, step.z)) * inv;
    let mut prev = v;
    loop {
        let cc = v.div_euclid(IVec3::splat(CHUNK));
        let mask = masks.entry(cc).or_insert_with(|| {
            let tile = tiles.entry((cc.x, cc.z)).or_insert_with(|| t::column_tile(l, cc.x, cc.z));
            chunk_mask(l, cc, tile, ops)
        });
        let solid = match mask {
            Mask::Air => false,
            Mask::Solid => true,
            Mask::Mixed(cols) => {
                let q = v - cc * CHUNK + IVec3::ONE;
                (cols[q.x as usize + q.z as usize * PAD] >> q.y) & 1 == 1
            }
        };
        if solid {
            return Some((v, prev));
        }
        prev = v;
        let tt;
        if tmax.x < tmax.y && tmax.x < tmax.z {
            v.x += step.x;
            tt = tmax.x;
            tmax.x += inv.x;
        } else if tmax.y < tmax.z {
            v.y += step.y;
            tt = tmax.y;
            tmax.y += inv.y;
        } else {
            v.z += step.z;
            tt = tmax.z;
            tmax.z += inv.z;
        }
        if tt > max {
            return None;
        }
    }
}

// ------------------------------------------------------------------ tests ---

#[cfg(test)]
mod tests {
    use super::*;

    fn cols_of(l: u32, cc: IVec3, ops: &[Op]) -> Vec<u128> {
        let tile = t::column_tile(l, cc.x, cc.z);
        match chunk_mask(l, cc, &tile, ops) {
            Mask::Mixed(c) => c,
            Mask::Air => vec![0; PAD * PAD],
            Mask::Solid => vec![low_bits(PAD as i32); PAD * PAD],
        }
    }

    fn surface_chunk(l: u32, x: i32, z: i32) -> IVec3 {
        let s = t::cell_size(l);
        let h = t::base_height(x, z);
        IVec3::new(x.div_euclid(CHUNK * s), (h as i32).div_euclid(CHUNK * s), z.div_euclid(CHUNK * s))
    }

    fn test_ops() -> [Op; 2] {
        [
            Op { c: IVec3::new(40, t::base_height(40, 40) as i32, 40), r: 45.0, mat: t::AIR, shape: SPHERE },
            Op { c: IVec3::new(256, t::base_height(256, 20) as i32 + 20, 20), r: 32.0, mat: t::BRICK, shape: BOX },
        ]
    }

    /// Chunks are generated independently, so what a chunk believes about its
    /// neighbour's border cells must equal what the neighbour generates.
    #[test]
    fn neighbours_agree() {
        let ops = test_ops();
        let mut compared = 0u64;
        let mut differ = 0u64;
        for l in 0..5u32 {
            let base = surface_chunk(l, 0, 0);
            for (dx, dy, dz) in [(0, 0, 0), (1, 0, 0), (0, -1, 0), (3, -2, 5), (-4, -6, 2), (7, -9, -3)] {
                let a = base + IVec3::new(dx, dy, dz);
                let ca = cols_of(l, a, &ops);
                let cb = cols_of(l, a + IVec3::X, &ops);
                let cu = cols_of(l, a + IVec3::Y, &ops);
                let inner = low_bits(65) & !1;
                for z in 1..=64usize {
                    for (p, q) in [(ca[65 + z * PAD], cb[1 + z * PAD]), (ca[64 + z * PAD], cb[z * PAD])] {
                        compared += 64;
                        differ += ((p ^ q) & inner).count_ones() as u64;
                    }
                    for x in 1..=64usize {
                        compared += 1;
                        differ += (((ca[x + z * PAD] >> 65) ^ (cu[x + z * PAD] >> 1)) & 1) as u64;
                    }
                }
            }
        }
        println!("compared {compared} border cells, {differ} differ");
        assert_eq!(differ, 0);
    }

    /// Walk the built tree the way the shader does and compare with the mask.
    #[test]
    fn tree_matches_mask() {
        let mut solid_seen = 0;
        for l in 0..3u32 {
            let base = surface_chunk(l, 5000, -3000);
            for dy in [0, -1, -3] {
                let cc = base + IVec3::new(0, dy, 0);
                let tile = t::column_tile(l, cc.x, cc.z);
                let Mask::Mixed(cols) = chunk_mask(l, cc, &tile, &[]) else { continue };
                let ex = stored_columns(l, cc, &tile, &cols, &local_prims(l, cc, &tile, &[])).map(|s| s.0);
                let tree = tree_build(l, cc, &tile, &cols, &[]);
                assert_eq!(ex.is_some(), tree.is_some());
                let (Some(ex), Some((nodes, mats))) = (ex, tree) else { continue };
                for y in 0..64i32 {
                    for z in 0..64i32 {
                        for x in 0..64i32 {
                            let want = (ex[(x + z * 64) as usize] >> y) & 1 == 1;
                            let mut node = nodes[0];
                            let mut size = 64;
                            let mut org = IVec3::ZERO;
                            let got = loop {
                                let cs = size / 4;
                                let c = (IVec3::new(x, y, z) - org) / cs;
                                let b = (c.x + c.z * 4 + c.y * 16) as u32;
                                if node.mask() & (1u64 << b) == 0 {
                                    break false;
                                }
                                let rank = (node.mask() & ((1u64 << b) - 1)).count_ones();
                                if node.info & LEAF_FLAG != 0 {
                                    assert_ne!(mats[(node.child + rank) as usize], 0);
                                    break true;
                                }
                                node = nodes[(node.child + rank) as usize];
                                org += c * cs;
                                size = cs;
                            };
                            assert_eq!(got, want, "level {l} chunk {cc:?} cell {x},{y},{z}");
                            solid_seen += want as u32;
                        }
                    }
                }
            }
        }
        assert!(solid_seen > 5000, "too few solid cells: {solid_seen}");
    }

    #[test]
    fn pick_hits_ground_and_edits_remove_it() {
        for l in 0..2u32 {
            let s = t::cell_size(l);
            let h = t::surface_height(1000, 1000) as f64;
            let ro = DVec3::new(1000.5, h + 150.0, 1000.5);
            let (hit, prev) = pick(l, ro, Vec3::NEG_Y, 1000.0, &[]).expect("ground below");
            assert_eq!(prev.y, hit.y + 1);
            // At the ground, or on top of a boulder or tree standing there.
            assert!((hit.y * s) as f64 > h - 30.0 && ((hit.y * s) as f64) < h + 1500.0);
            let ops = [Op { c: hit * s, r: 30.0, mat: t::AIR, shape: SPHERE }];
            let (hit2, _) = pick(l, ro, Vec3::NEG_Y, 1000.0, &ops).expect("ground below crater");
            assert!(hit2.y * s <= hit.y * s - 24, "dig should lower the ground: {} -> {}", hit.y, hit2.y);
        }
    }

    /// Two neighbouring chunks must produce identical vertices along their
    /// shared border, otherwise the mesh would have gaps.
    #[test]
    fn meshes_join_without_gaps() {
        let ops = test_ops();
        let mut shared = 0;
        for l in 1..4u32 {
            let base = surface_chunk(l, 0, 0);
            for (dx, dy, dz) in [(0, 0, 0), (-1, 0, 0), (0, 0, 1), (3, -1, 5)] {
                let border = |cc: IVec3, lo: f32, hi: f32, shift: f32| {
                    let tile = t::column_tile(l, cc.x, cc.z);
                    let Mask::Mixed(cols) = chunk_mask(l, cc, &tile, &ops) else { return Vec::new() };
                    let ChunkMesh { verts, idx, n_base, .. } = mesh_chunk(l, cc, &tile, &cols, &ops);
                    assert!(idx.iter().all(|&i| (i as usize) < verts.len()));
                    let mut v: Vec<[i32; 3]> = verts[..n_base]
                        .iter()
                        .map(|v| v.pos.map(|q| q as i32 - (POS_ZERO * POS_UNITS) as i32))
                        .filter(|p| p[0] as f32 >= lo * POS_UNITS && p[0] as f32 <= hi * POS_UNITS)
                        // only the cubes both chunks build: y and z within the shared face
                        .filter(|p| [p[1], p[2]].iter().all(|&q| q as f32 >= -0.5 * POS_UNITS && q as f32 <= (64.0 + 0.5) * POS_UNITS))
                        .map(|p| [p[0] + (shift * POS_UNITS) as i32, p[1], p[2]])
                        .collect();
                    v.sort();
                    v
                };
                let a = base + IVec3::new(dx, dy, dz);
                // a's last cube layer (x in 63.5..64.5) is b's first (x in -0.5..0.5).
                let va = border(a, 63.5, 64.5, -64.0);
                let vb = border(a + IVec3::X, -0.5, 0.5, 0.0);
                assert_eq!(va, vb, "level {l} chunk {a:?}");
                shared += va.len();
            }
        }
        println!("{shared} shared border vertices match");
        assert!(shared > 200);
    }
}
