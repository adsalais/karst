//! Chunk generation's hottest loop, on the GPU: for every surface point of a
//! chunk, apply the shapes near it (tree parts, boulders, walls, edits) to
//! the ground's own value. See `shaders/shapes.wgsl`.
//!
//! The generation threads hand their chunks to one service thread, which
//! packs whatever is waiting into a single compute pass, reads the answer
//! back and hands each chunk its part. A thread waits a few milliseconds for
//! work that took it a hundred times longer to do itself.
//!
//! Without a GPU (unit tests) or with `--cpu-gen`, nothing is started and
//! `eval` returns None: the caller then does the work itself, as before.

use glam::IVec3;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

/// One chunk's question.
pub struct Request {
    /// The chunk's first padded cell, and the cell size in cm.
    pub o: IVec3,
    pub sf: f32,
    /// Shapes, 8 words each: centre, shape | material << 8, extent, radius.
    pub prims: Vec<[u32; 8]>,
    /// `Bins`, flattened: (start, count) per block, then the lists; starts
    /// count from the beginning of this vector.
    pub bins: Vec<u32>,
    /// Per point: cell (7 bits per axis), and the ground's own value (f32 bits).
    pub points: Vec<[u32; 2]>,
}

/// Per point: the value with shapes applied (f32 bits), and the material of
/// the last solid shape covering it (0: none).
pub type Answer = Vec<[u32; 2]>;

static SERVICE: OnceLock<Sender<(Request, Sender<Answer>)>> = OnceLock::new();
/// Chunks answered, batches run: for `--profile-load`.
pub static CHUNKS: AtomicU64 = AtomicU64::new(0);
pub static BATCHES: AtomicU64 = AtomicU64::new(0);

/// Most points, shapes and list words in one pass (the job id has 11 bits;
/// one chunk alone has at most 66^3 = 287 496 points).
const MAX_POINTS: usize = 2_000_000;
const MAX_PRIMS: usize = 1_000_000;
const MAX_BINS: usize = 12_000_000;
const MAX_JOBS: usize = 2047;
/// Service threads, each with its own buffers. (Three were no faster than
/// one: the time goes in waiting for the GPU's answer, not in packing.)
const SERVERS: usize = 1;

/// Start the service. Call once, before any chunk is generated.
pub fn start(device: &wgpu::Device, queue: &wgpu::Queue) {
    let (tx, rx) = channel();
    if SERVICE.set(tx).is_err() {
        return;
    }
    let (device, queue) = (device.clone(), queue.clone());
    let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
    for _ in 0..SERVERS {
        let (device, queue, rx) = (device.clone(), queue.clone(), rx.clone());
        std::thread::Builder::new().name("shapes on GPU".into()).spawn(move || serve(device, queue, rx)).expect("start thread");
    }
}

/// Ask the GPU. None if there is no service (or it has stopped): do the work yourself.
pub fn eval(req: Request) -> Option<Answer> {
    let service = SERVICE.get()?;
    let (tx, rx) = channel();
    service.send((req, tx)).ok()?;
    rx.recv().ok()
}

pub fn running() -> bool {
    SERVICE.get().is_some()
}

/// A storage buffer that is replaced by a larger one when it is too small.
struct Grow {
    buf: wgpu::Buffer,
    usage: wgpu::BufferUsages,
    label: &'static str,
}

impl Grow {
    fn new(device: &wgpu::Device, label: &'static str, usage: wgpu::BufferUsages) -> Self {
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 1 << 16, usage, mapped_at_creation: false });
        Grow { buf, usage, label }
    }

    /// Make room for `bytes`. True if the buffer was replaced.
    fn fit(&mut self, device: &wgpu::Device, bytes: u64) -> bool {
        if bytes <= self.buf.size() {
            return false;
        }
        let size = bytes.next_power_of_two();
        self.buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some(self.label), size, usage: self.usage, mapped_at_creation: false });
        true
    }
}

/// The waiting questions, shared by the service threads.
type Asked = std::sync::Arc<std::sync::Mutex<Receiver<(Request, Sender<Answer>)>>>;

fn serve(device: wgpu::Device, queue: wgpu::Queue, rx: Asked) {
    use wgpu::BufferUsages as U;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shapes"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shapes.wgsl").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("shapes"),
        layout: None,
        module: &module,
        entry_point: Some("shapes"),
        compilation_options: Default::default(),
        cache: None,
    });
    let input = U::STORAGE | U::COPY_DST;
    let mut jobs = Grow::new(&device, "shapes jobs", input);
    let mut prims = Grow::new(&device, "shapes prims", input);
    let mut bins = Grow::new(&device, "shapes bins", input);
    let mut points = Grow::new(&device, "shapes points", input);
    let mut result = Grow::new(&device, "shapes result", U::STORAGE | U::COPY_SRC);
    let mut read = Grow::new(&device, "shapes read", U::MAP_READ | U::COPY_DST);
    let info = device.create_buffer(&wgpu::BufferDescriptor { label: Some("shapes info"), size: 16, usage: U::UNIFORM | U::COPY_DST, mapped_at_creation: false });
    let mut bind: Option<wgpu::BindGroup> = None;
    let seeds = [crate::terrain::SEED ^ 0x10B0, crate::terrain::SEED ^ 0x10B1];

    let mut carry: Option<(Request, Sender<Answer>)> = None;
    loop {
        // Everything that is waiting, up to the limits of one pass.
        let mut batch = Vec::new();
        if let Some(c) = carry.take() {
            batch.push(c);
        }
        let Ok(rx) = rx.lock() else { return };
        if batch.is_empty() {
            let Ok(first) = rx.recv() else { return };
            batch.push(first);
        }
        let (mut np, mut nprims, mut nbins) = (batch[0].0.points.len(), batch[0].0.prims.len(), batch[0].0.bins.len());
        while batch.len() < MAX_JOBS {
            let Ok(next) = rx.try_recv() else { break };
            let r = &next.0;
            if np + r.points.len() > MAX_POINTS || nprims + r.prims.len() > MAX_PRIMS || nbins + r.bins.len() > MAX_BINS {
                carry = Some(next);
                break;
            }
            np += r.points.len();
            nprims += r.prims.len();
            nbins += r.bins.len();
            batch.push(next);
        }
        drop(rx);

        let mut job_words: Vec<u32> = Vec::with_capacity(batch.len() * 8);
        let mut prim_words: Vec<[u32; 8]> = Vec::with_capacity(nprims);
        let mut bin_words: Vec<u32> = Vec::with_capacity(nbins);
        let mut point_words: Vec<[u32; 2]> = Vec::with_capacity(np);
        for (j, (r, _)) in batch.iter().enumerate() {
            job_words.extend_from_slice(&[r.o.x as u32, r.o.y as u32, r.o.z as u32, r.sf.to_bits(), prim_words.len() as u32, bin_words.len() as u32, 0, 0]);
            prim_words.extend_from_slice(&r.prims);
            bin_words.extend_from_slice(&r.bins);
            point_words.extend(r.points.iter().map(|p| [p[0] | (j as u32) << 21, p[1]]));
        }
        // (Never bind an empty range.)
        if prim_words.is_empty() {
            prim_words.push([0; 8]);
        }
        if bin_words.is_empty() {
            bin_words.push(0);
        }
        let out_bytes = (np.max(1) * 8) as u64;
        let mut fresh = bind.is_none();
        fresh |= jobs.fit(&device, job_words.len() as u64 * 4);
        fresh |= prims.fit(&device, prim_words.len() as u64 * 32);
        fresh |= bins.fit(&device, bin_words.len() as u64 * 4);
        fresh |= points.fit(&device, out_bytes);
        fresh |= result.fit(&device, out_bytes);
        read.fit(&device, out_bytes);
        if fresh {
            bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shapes"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: jobs.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: prims.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: bins.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: points.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: result.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: info.as_entire_binding() },
                ],
            }));
        }
        queue.write_buffer(&jobs.buf, 0, bytemuck::cast_slice(&job_words));
        queue.write_buffer(&prims.buf, 0, bytemuck::cast_slice(&prim_words));
        queue.write_buffer(&bins.buf, 0, bytemuck::cast_slice(&bin_words));
        if np > 0 {
            queue.write_buffer(&points.buf, 0, bytemuck::cast_slice(&point_words));
        }
        queue.write_buffer(&info, 0, bytemuck::cast_slice(&[np as u32, seeds[0], seeds[1], 0]));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shapes") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("shapes"), timestamp_writes: None });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, bind.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups((np as u32).div_ceil(64).max(1), 1, 1);
        }
        enc.copy_buffer_to_buffer(&result.buf, 0, &read.buf, 0, out_bytes);
        let submitted = queue.submit([enc.finish()]);

        let (done_tx, done_rx) = channel();
        read.buf.slice(..out_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = done_tx.send(r.is_ok());
        });
        // (Whoever polls the device runs the callback: this thread or the one drawing.)
        let ok = loop {
            // (This pass, not whatever was submitted last: the drawing thread
            // keeps sending chunks to the GPU, and waiting behind those made
            // every answer late.)
            let _ = device.poll(wgpu::PollType::Wait { submission_index: submitted.clone(), timeout: None });
            match done_rx.recv_timeout(std::time::Duration::from_millis(1)) {
                Ok(ok) => break ok,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(_) => break false,
            }
        };
        if !ok {
            // Dropping the reply channels sends every caller back to its own CPU.
            eprintln!("reading shapes back from the GPU failed; generating on the CPU");
            return;
        }
        {
            let Ok(data) = read.buf.slice(..out_bytes).get_mapped_range() else {
                eprintln!("reading shapes back from the GPU failed; generating on the CPU");
                return;
            };
            let all: &[[u32; 2]] = bytemuck::cast_slice(&data);
            let mut at = 0;
            for (r, reply) in &batch {
                let n = r.points.len();
                let _ = reply.send(all[at..at + n].to_vec());
                at += n;
            }
        }
        read.buf.unmap();
        CHUNKS.fetch_add(batch.len() as u64, Ordering::Relaxed);
        BATCHES.fetch_add(1, Ordering::Relaxed);
    }
}
