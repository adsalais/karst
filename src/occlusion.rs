//! Occlusion culling: chunks wholly hidden behind nearer things are not drawn.
//!
//! After the chunk meshes are drawn, a small compute pass reduces the frame's
//! depth to one number per 16x16 pixel tile: the distance (along the view) of
//! the farthest thing seen in the tile. That grid is read back; it arrives a
//! frame or two later. A chunk is then left out of the draw list when its
//! whole bounding box, seen from the camera the grid was made with, lies on
//! tiles whose farthest point is nearer than the box's nearest corner.
//!
//! It errs toward drawing: a box that reaches outside that older view, or
//! close to the camera, is drawn; boxes are padded for what sticks out of a
//! chunk (leaves, grass) and for how far the camera has moved since; and a
//! tile with a hole in it (sky between leaves, a dissolving edge) takes the
//! far distance seen through the hole. Lighting is traced through the
//! voxels, not the meshes, so shadows do not change.

use crate::stream::View;
use glam::{DVec3, Vec3};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Pixels per tile, each way.
const TILE: u32 = 16;

/// The farthest distance seen in each tile of one frame, with coarser levels
/// (each texel the farthest of the four under it).
pub struct Occluders {
    view: View,
    /// Picture size in pixels.
    size: (f32, f32),
    /// (width, height, distances) per level, finest first.
    levels: Vec<(usize, usize, Vec<f32>)>,
}

impl Occluders {
    fn new(view: View, (w, h): (u32, u32), tiles: &[f32]) -> Self {
        let (tw, th) = (w.div_ceil(TILE) as usize, h.div_ceil(TILE) as usize);
        let mut levels = vec![(tw, th, tiles[..tw * th].to_vec())];
        while levels.last().is_some_and(|l| l.0 > 1 || l.1 > 1) {
            let (pw, ph, prev) = levels.last().unwrap();
            let (nw, nh) = (pw.div_ceil(2), ph.div_ceil(2));
            let mut next = vec![0f32; nw * nh];
            for y in 0..*ph {
                for x in 0..*pw {
                    let d = &mut next[x / 2 + (y / 2) * nw];
                    *d = d.max(prev[x + y * pw]);
                }
            }
            levels.push((nw, nh, next));
        }
        Occluders { view, size: (w as f32, h as f32), levels }
    }

    /// Is the box `lo`..`hi` (world, cm) hidden, for a camera now at `cam`?
    pub fn hides(&self, lo: DVec3, hi: DVec3, cam: DVec3) -> bool {
        let v = &self.view;
        // The grid was seen from where the camera was then: allow for the move.
        let moved = (cam - v.pos).length() + 2.0;
        let (lo, hi) = (lo - moved, hi + moved);
        let (mut x0, mut x1, mut y0, mut y1, mut near) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN, f32::MAX);
        for k in 0..8 {
            let corner = DVec3::new(if k & 1 == 0 { lo.x } else { hi.x }, if k & 2 == 0 { lo.y } else { hi.y }, if k & 4 == 0 { lo.z } else { hi.z });
            let rel: Vec3 = (corner - v.pos).as_vec3();
            let z = rel.dot(v.fwd);
            if z < 20.0 {
                return false;
            }
            let (x, y) = (rel.dot(v.right) / (z * v.tan_x), rel.dot(v.up) / (z * v.tan_y));
            (x0, x1, y0, y1, near) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y), near.min(z));
        }
        // Partly outside what was seen then: nothing is known there.
        if x0 < -1.0 || x1 > 1.0 || y0 < -1.0 || y1 > 1.0 {
            return false;
        }
        let (tw, th, _) = self.levels[0];
        let tile = |p: f32, n: usize| ((p / TILE as f32) as usize).min(n - 1);
        let (mut tx0, mut tx1) = (tile((x0 * 0.5 + 0.5) * self.size.0, tw), tile((x1 * 0.5 + 0.5) * self.size.0, tw));
        let (mut ty0, mut ty1) = (tile((0.5 - y1 * 0.5) * self.size.1, th), tile((0.5 - y0 * 0.5) * self.size.1, th));
        // The level at which the box covers at most 2x2 texels.
        let mut level = 0;
        while tx1 - tx0 > 1 || ty1 - ty0 > 1 {
            (tx0, tx1, ty0, ty1) = (tx0 / 2, tx1 / 2, ty0 / 2, ty1 / 2);
            level += 1;
        }
        let (w, _, far) = &self.levels[level];
        (ty0..=ty1).all(|y| (tx0..=tx1).all(|x| far[x + y * w] < near - 1.0))
    }
}

/// The GPU side: the reducing pass and its read-back.
pub struct DepthReduce {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    tiles: wgpu::Buffer,
    /// Two read-back buffers, so a new frame can be captured while the last is on its way.
    read: [wgpu::Buffer; 2],
    /// Per buffer: 0 = free, 1 = on its way, 2 = ready to read.
    state: [Arc<AtomicU8>; 2],
    views: [Cell<Option<View>>; 2],
    /// The buffer this frame was captured into, until the frame is submitted.
    pending: Cell<Option<usize>>,
    size: (u32, u32),
}

impl DepthReduce {
    pub fn new(device: &wgpu::Device, gpos: &wgpu::TextureView, w: u32, h: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("occlusion"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/occlusion.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("occlusion"),
            layout: None,
            module: &module,
            entry_point: Some("reduce"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bytes = (w.div_ceil(TILE) * h.div_ceil(TILE)) as u64 * 4;
        let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let uniform = buffer("occlusion view", 32, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let tiles = buffer("occlusion tiles", bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = [0, 1].map(|_| buffer("occlusion read", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(gpos) },
                wgpu::BindGroupEntry { binding: 1, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tiles.as_entire_binding() },
            ],
        });
        DepthReduce { pipeline, bind, uniform, tiles, read, state: [0, 1].map(|_| Arc::new(AtomicU8::new(0))), views: [Cell::new(None), Cell::new(None)], pending: Cell::new(None), size: (w, h) }
    }

    /// Add the reducing pass for the frame being encoded (seen with `view`),
    /// if a read-back buffer is free.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, view: View) {
        let Some(i) = (0..2).find(|&i| self.state[i].load(Ordering::Acquire) == 0) else { return };
        let (w, h) = self.size;
        let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
        let mut data = [0u8; 32];
        data[..12].copy_from_slice(bytemuck::bytes_of(&view.fwd.to_array()));
        data[16..].copy_from_slice(bytemuck::bytes_of(&[tw, th, w, h]));
        queue.write_buffer(&self.uniform, 0, &data);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("occlusion"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(tw.div_ceil(8), th.div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(&self.tiles, 0, &self.read[i], 0, self.tiles.size());
        self.views[i].set(Some(view));
        self.pending.set(Some(i));
    }

    /// Call once the frame has been submitted.
    pub fn submitted(&self) {
        if let Some(i) = self.pending.take() {
            self.state[i].store(1, Ordering::Release);
            let state = self.state[i].clone();
            self.read[i].slice(..).map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { 2 } else { 0 }, Ordering::Release);
            });
        }
    }

    /// A grid that has arrived since the last call, if any.
    pub fn collect(&self) -> Option<Occluders> {
        let mut out = None;
        for i in 0..2 {
            if self.state[i].load(Ordering::Acquire) == 2 {
                if let (Ok(data), Some(view)) = (self.read[i].slice(..).get_mapped_range(), self.views[i].get()) {
                    out = Some(Occluders::new(view, self.size, bytemuck::cast_slice(&data)));
                }
                self.read[i].unmap();
                self.state[i].store(0, Ordering::Release);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view() -> View {
        View { pos: DVec3::ZERO, fwd: Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_x: 1.0, tan_y: 1.0 }
    }

    /// A wall 10 m away hides a box behind it and not one in front of it, and
    /// a hole in the wall shows what is behind the hole.
    #[test]
    fn a_wall_hides_what_is_behind_it() {
        let (w, h) = (320, 160);
        let (tw, th) = (20, 10);
        let mut tiles = vec![1000.0f32; tw * th];
        let o = Occluders::new(view(), (w, h), &tiles);
        let behind = (DVec3::new(-100.0, -100.0, 3000.0), DVec3::new(100.0, 100.0, 3200.0));
        let before = (DVec3::new(-100.0, -100.0, 500.0), DVec3::new(100.0, 100.0, 700.0));
        assert!(o.hides(behind.0, behind.1, DVec3::ZERO));
        assert!(!o.hides(before.0, before.1, DVec3::ZERO));
        // Partly out of view, or reaching behind the camera: drawn.
        assert!(!o.hides(DVec3::new(2900.0, -100.0, 3000.0), DVec3::new(3300.0, 100.0, 3200.0), DVec3::ZERO));
        assert!(!o.hides(DVec3::new(-100.0, -100.0, -50.0), DVec3::new(100.0, 100.0, 3200.0), DVec3::ZERO));
        // A hole (sky) in the middle of the wall.
        tiles[tw / 2 + (th / 2) * tw] = 1e30;
        let o = Occluders::new(view(), (w, h), &tiles);
        assert!(!o.hides(behind.0, behind.1, DVec3::ZERO));
        // Off to the side, away from the hole, still hidden. (Up in the picture is +y.)
        assert!(o.hides(DVec3::new(1500.0, 1200.0, 3000.0), DVec3::new(1700.0, 1400.0, 3200.0), DVec3::ZERO));
    }
}
