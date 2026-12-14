//! Destructible voxel terrain, hybrid renderer: the voxels are turned into a
//! smooth mesh that is rasterized, and lit by rays traced through the voxel
//! trees (sun shadows + bounce light). Streamed clipmap, edits-only saves.
//!
//! Controls
//!   Click or Tab   turn mouse look on      Esc or Tab  release the mouse
//!   WASD           walk (Space jumps, Shift runs; in a lake one swims the way one looks, C sinks). F switches to flying:
//!                  Space/C up/down, Shift = 10x faster, Ctrl = 100x faster
//!   K              run the day and night cycle     H / J  one hour forward / back
//!   O / P          weather: fairer / worse         U / I  colder / warmer     Y  both back to themselves
//!   F1             readout (frame time, GPU time per pass, triangles, memory)
//!   F3 F4 F6       switch parallax grass / contact shadows / glossy reflections
//!   F7             lighting detail: automatic / full / half / a third of the resolution
//!   Left click     dig (smooth sphere, 50 cm radius to start with)   Right click  build a brick block (sharp edges)
//!   V              switch between the smooth hybrid view and the pure voxel view
//!   N              denoiser on / off     G  wind on / off (it only moves what is near you)
//!   T              pause time (water, clouds, wind); paused + still = image refines to a clean still
//!   Mouse wheel    brush radius       B  cycle bounces (0-3)
//!   Arrows         move the sun       F5 / F9  save / load edits (edits.bin)
//!
//! Options
//!   --ring 16|32|64     ring width in chunks (detail distance vs memory), default 32
//!   --fine-ring 16|32|64  width of the finest ring alone, at most --ring. Default: 16 with
//!                       --base 0 (1 cm cells, under a pixel from 5 m), otherwise as --ring
//!   --rings N           number of rings (view distance). Default: out to the 10 m cells, 6 from 1 cm
//!   --base 0|1|2        finest cell size: 1, 4 or 16 cm. Default 0 (1 cm)
//!   --voxels            the previous demo: 1 cm voxels, ray traced only, no mesh
//!   --cam x,y,z,yaw,pitch   start position in metres (y = height above ground)
//!   --sun azimuth,elevation
//!   --tod H             time of day in hours (e.g. 22 for night); overrides --sun
//!   --month M           time of year: 0 = the start of January, 5.5 = mid-June (default)
//!   --weather W         hold the weather: 0 clear, 0.15 fair, 0.5 cloudy, 0.65 grey, 0.8 rain, 1 thunderstorm
//!                       (left out, it changes by itself in the window; pictures get fair weather)
//!   --temp C            the temperature at the lake now, degrees C (left out: the season's and the hour's)
//!   --flash             (pictures) a stroke of lightning ahead, at its brightest
//!   --mist M, --fog F, --rays R   (pictures) mist over the low ground, fog and sun rays held at 0 to 1
//!   --snow CM           (pictures) that much snow lying everywhere, whatever the cold has left
//!   --ui                (pictures) with the clock and the sliders drawn, as on screen
//!
//! Headless screenshot:
//!   voxel_terrain --screenshot out.png [--width 1280 --height 720 --spp 64]
//!                 [--dig N --radius cm --build] [--smiley cm] [--dam cm] [--trench M] [--fly metres] [--voxel-view]
//!                 [--film seasons|weather|day --dump DIR --frames N --sub K]   (see tools/readme-media.sh)
//!                 [--run M_PER_S --metres M]    (go forward in real time; says how streaming kept up)
//!                 [--back]                      (with --run: then come back the same way)
//!                 [--moving N] [--no-denoise]   (N frames with a moving camera; saves the last one)
//!                 [--settle M]                  (the camera stands still for the last M of them)
//!                 [--strafe CM | --turn RAD]    (per frame: step sideways only, or look around on the spot)
//!                 [--plot N]                    (the `viewer`: start at sample N;
//!                 [--orbit " m,yaw,pitch"]       seen from this far, in this direction)
//!                 [--dump DIR --dump-last K]    (also save the last K frames, 24 if not said, as DIR/f0000.png ...:
//!                                                for measuring what flickers from frame to frame)

mod chunk;
mod clouds;
mod detail;
mod edits;
mod fall;
mod felled;
mod flow;
mod gpu;
mod occlusion;
mod showcase;
mod shapes_gpu;
mod shelter;
mod sky;
mod stream;
mod terrain;
mod trees;
mod walk;
mod water;
mod weather;

use chunk::Op;
pub use showcase::Scene;
use gpu::Draw;
use glam::{DVec3, IVec3, Vec3};
use gpu::{Params, Renderer};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};
use stream::Streamer;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

/// The animation clock starts again after this many seconds (single-precision
/// time gets coarse beyond that). Clouds and waves jump once when it does.
const CLOCK_WRAP: f64 = 6.0 * 3600.0;
const EDITS_FILE: &str = "edits.bin";
const PICK_RANGE_CM: f32 = 6000.0;
/// How much wider than the brush a hole is dug (the brush itself is the half-size of a built block).
const DIG_WIDER: f32 = 2.5;

#[derive(Clone, Copy)]
struct Camera {
    /// Position in cm. f64 on the CPU; the GPU only ever sees ring-local floats.
    pos: DVec3,
    yaw: f32,
    pitch: f32,
    fov_y: f32,
}

impl Camera {
    fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let fwd = Vec3::new(self.pitch.cos() * self.yaw.sin(), self.pitch.sin(), self.pitch.cos() * self.yaw.cos());
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd);
        (fwd, right, up)
    }
}

struct Settings {
    sun_az: f32,
    sun_el: f32,
    bounces: u32,
    exposure: f32,
    rings: usize,
    ring_chunks: i32,
    /// Width of the finest ring in chunks (`--fine-ring`).
    fine_chunks: i32,
    base: u32,
    mesh: bool,
    /// Show the pure voxel view instead of the smooth mesh.
    voxel_view: bool,
    /// Reuse and filter lighting across frames.
    denoise: bool,
    /// Feature switches: (1 unused,) 2 parallax grass, 4 contact shadows, 8 glossy reflections.
    features: u32,
    /// Time of day in hours. None = the sun is placed by hand (arrow keys).
    tod: Option<f32>,
    /// Let the time of day run (a full day takes 8 minutes).
    cycle: bool,
    /// Time of year in months: 0 = the start of January. It runs on past 12
    /// (see `season`), and eases toward `month_target` when a key moves that.
    month: f32,
    month_target: f32,
    /// Walk with gravity and collision (otherwise fly).
    walk: bool,
    overlay: bool,
    /// 1 = lighting traced for every pixel, 2 = at half resolution (4x fewer
    /// rays), and so on; 0 = chosen by the program (see `light_scale_for`).
    light_scale: u32,
    /// Leave out chunks hidden behind nearer ones (see occlusion.rs).
    occlusion: bool,
    /// What the program has chosen, from the frame rate (0 = nothing yet).
    auto_scale: u32,
    /// World position of the lamp in the house (cm).
    lamp: DVec3,
    /// The sky, the temperature and what they leave on the ground.
    weather: weather::Weather,
}

impl Settings {
    /// The main light: (direction to it, whether it is the moon, sine of the sun's height).
    /// By day it is the sun; once the sun has set the moon takes over.
    fn sky_light(&self) -> (Vec3, bool, f32) {
        let dir = |az: f32, el: f32| Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos());
        let Some(h) = self.tod else { return (dir(self.sun_az, self.sun_el), false, self.sun_el.sin()) };
        let pi = std::f32::consts::PI;
        // The sun's course follows the time of year: at midsummer it rises at
        // 6, sets at 18 and climbs to 60 degrees; at midwinter it is up from
        // 7:30 to 16:30 and no higher than 24 degrees.
        let summer = self.summer();
        let (peak, rise, len) = (0.735 + 0.315 * summer, 6.75 - 0.75 * summer, 10.5 + 1.5 * summer);
        let since = (h - rise).rem_euclid(24.0);
        let sun_el = if since < len { peak * (since / len * pi).sin() } else { -1.05 * ((since - len) / (24.0 - len) * pi).sin() };
        let sun_az = 1.3 + (h - 17.2) / 12.0 * pi;
        if sun_el > -0.04 {
            (dir(sun_az, sun_el), false, sun_el.sin())
        } else {
            // The moon, wherever it is tonight (sky.rs). Below the horizon it
            // gives no light: it is then handed on as lying just under it,
            // which is all the shaders need to know.
            let m = sky::at(self.month, h).moon;
            (Vec3::new(m.x, m.y.max(-0.05), m.z).normalize(), true, sun_el.sin())
        }
    }
}

impl Settings {
    /// 1 at midsummer (mid-June), -1 at midwinter.
    fn summer(&self) -> f32 {
        ((self.month - 5.5) / 12.0 * std::f32::consts::TAU).cos()
    }

    /// What the shaders are told of the time of year: the month (0 to 12),
    /// the sun's strength (a little less in winter), how much longer its
    /// light stays golden (the lower the sun's course, the more), and, for
    /// the clock, the hour (-1 when the sun is placed by hand).
    fn season(&self) -> [f32; 4] {
        let winter = 0.5 - 0.5 * self.summer();
        [self.month.rem_euclid(12.0), 1.0 - 0.18 * winter, winter, self.tod.unwrap_or(-1.0)]
    }
}

/// How many past frames of lighting a pixel may keep.
/// Short right after the light or the scene changed, so stale light fades fast;
/// longer while only the camera moves; unlimited once everything is still.
fn history_cap(s: &Settings, still_frames: u32, light_changed: bool) -> f32 {
    if !s.denoise {
        0.0
    } else if light_changed {
        6.0
    } else {
        (32 + still_frames).min(4096) as f32
    }
}

/// Has the camera stayed where it was (to within what walking's settling leaves)?
fn camera_still(cam: &Camera, prev: &Camera) -> bool {
    (cam.pos - prev.pos).length_squared() < 1e-6 && cam.yaw == prev.yaw && cam.pitch == prev.pitch && cam.fov_y == prev.fov_y
}

/// `motion` counts the frames in which the camera moved. It picks which of
/// its 2x2 screen pixels each half-resolution lighting pixel looks at, so
/// that pattern only changes while the camera moves.
/// Lighting resolution as a divisor of the picture's. Left to choose (0), it
/// is half, or a third for pictures above about full HD's worth of pixels
/// at half: the number of rays, and their cost, grows with the pixels, and
/// on a big screen a third is still as many lighting pixels as a small
/// window has at half.
/// "MID JUN" for 5.5, "JUL" for 6.0.
fn month_name(month: f32) -> String {
    const NAMES: [&str; 12] = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
    let m = month.rem_euclid(12.0);
    let part = match m.fract() {
        f if f < 0.17 => "",
        f if f < 0.5 => "EARLY ",
        f if f < 0.83 => "MID ",
        _ => "LATE ",
    };
    format!("{part}{}", NAMES[m as usize % 12])
}

fn light_scale_for(s: &Settings, w: u32, h: u32) -> u32 {
    match s.light_scale {
        0 if s.auto_scale != 0 => s.auto_scale,
        0 => if w * h > 1_500_000 { 3 } else { 2 },
        n => n,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_params(cam: &Camera, prev: &Camera, history: f32, time: f32, s: &Settings, st: &Streamer, w: u32, h: u32, frame: u32, motion: u32, samples: u32, display_flags: u32) -> Params {
    let still = camera_still(cam, prev);
    let phase = motion & 3;
    let prev_phase = if still { phase } else { motion.wrapping_sub(1) & 3 };
    let pattern = (phase | prev_phase << 2 | (still as u32) << 4) as f32;
    let (pf, pr, pu) = prev.basis();
    let delta = (cam.pos - prev.pos).as_vec3();
    let (f, r, u) = cam.basis();
    let tan_half = (cam.fov_y * 0.5).tan();
    let (sun, moon, sun_h) = s.sky_light();
    let (wx, snow) = s.weather.uniforms(cam.pos, terrain::WATER as f64);
    // (With the sun placed by hand the sky is that of the hour the clock would start from.)
    let k = sky::at(s.month, s.tod.unwrap_or(17.2));
    let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
    // Is the eye in a lake's water? (Not merely lower than the lakes stand: a hole dug there is dry.)
    let (ex, ez) = (cam.pos.x.floor() as i32, cam.pos.z.floor() as i32);
    let dived = cam.pos.y < terrain::WATER as f64 && (terrain::lake_level(terrain::surface_height(ex, ez)).is_some() || flow::flooded_at(ex, ez));
    let sky = [v4(k.axes[0], k.lit), v4(k.axes[1], k.shower), v4(k.axes[2], k.which), v4(k.moon, k.moon_size), v4(k.sun, dived as u32 as f32)];
    let lamp = (s.lamp - cam.pos).as_vec3();
    // The lamp flame flickers a little.
    let flame = 0.9 + 0.06 * (time * 9.0).sin() + 0.04 * (time * 23.0).sin();
    // Sub-pixel jitter for anti-aliasing, in clip units: every frame the
    // picture is drawn shifted by a different fraction of a pixel, and the
    // frames are blended. The shifts come from a sequence that covers the
    // pixel evenly (Halton, bases 2 and 3).
    let halton = |mut n: u32, base: u32| {
        let (mut f, mut r) = (1.0f32, 0.0f32);
        while n > 0 {
            f /= base as f32;
            r += f * (n % base) as f32;
            n /= base;
        }
        r
    };
    let k = frame % 1024 + 1;
    let jitter = if samples == 0 && s.features & 64 == 0 { [0.0, 0.0] } else { [(halton(k, 2) - 0.5) * 2.0 / w as f32, (halton(k, 3) - 0.5) * 2.0 / h as f32] };
    Params {
        width: w,
        height: h,
        frame,
        samples,
        // bit 0: target needs gamma applied by the shader, bit 1: hide the crosshair,
        // bit 2: loading screen, with its progress in bits 8-15 and its strength in bits 16-23,
        // bit 5: the mouse is free, so show the time and date sliders,
        // bit 6: no crosshair (the viewer)
        gamma_correct: display_flags,
        exposure: s.exposure,
        num_rings: st.num_rings as u32,
        ring_chunks: st.r as u32,
        // A tree node is drawn as one block once it covers about 1.5 pixels.
        lod_primary: 1.5 * 2.0 * tan_half / h as f32,
        // Bounce and shadow rays can use much coarser geometry.
        lod_secondary: 0.02,
        max_bounces: s.bounces,
        mode: (s.voxel_view || !s.mesh) as u32,
        cam_right: [r.x, r.y, r.z, jitter[0]],
        cam_up: [u.x, u.y, u.z, jitter[1]],
        cam_fwd: [f.x, f.y, f.z, tan_half],
        sun_dir: [sun.x, sun.y, sun.z, (terrain::WATER as f64 - cam.pos.y) as f32],
        prev_right: [pr.x, pr.y, pr.z, time],
        prev_up: [pu.x, pu.y, pu.z, pattern],
        prev_fwd: [pf.x, pf.y, pf.z, (prev.fov_y * 0.5).tan()],
        cam_delta: [delta.x, delta.y, delta.z, history],
        // The pure voxel view traces its camera rays in the same pass, so it stays at full resolution.
        misc: [s.features as f32, moon as u32 as f32, sun_h, if s.voxel_view || !s.mesh { 1.0 } else { light_scale_for(s, w, h) as f32 }],
        lamp: [lamp.x, lamp.y, lamp.z, flame],
        season: s.season(),
        wx,
        snow,
        sky,
        vol: flow::volume_from(cam.pos).0,
        vol_at: flow::volume_from(cam.pos).1,
        rings: st.ring_uniforms(cam.pos),
        // (The renderer's own: see `Renderer::write_bodies`.)
        bodies: [gpu::STILL_BODY; gpu::BODIES],
        prev_bodies: [gpu::STILL_BODY; gpu::BODIES],
    }
}

/// Chunk meshes visible from the camera (none in the pure voxel view).
///
/// With `occlusion`, chunks hidden behind nearer ones are left out, going
/// by what the renderer saw a frame or two ago, and this frame is captured
/// for the frames to come. Returns how many were left out.
fn visible(cam: &Camera, s: &Settings, st: &Streamer, r: &mut Renderer, occlusion: bool, out: &mut Vec<Draw>) -> usize {
    out.clear();
    r.occl_view = None;
    if s.mesh && !s.voxel_view {
        let (f, right, u) = cam.basis();
        let tan_y = (cam.fov_y * 0.5).tan();
        let view = stream::View { pos: cam.pos, fwd: f, right, up: u, tan_x: tan_y * r.width as f32 / r.height as f32, tan_y };
        r.occl_view = occlusion.then_some(view);
        return st.draw_list(&view, out, if occlusion { r.occluders() } else { None });
    }
    0
}

/// The cut trees of a save: for each its number and its pieces (felled.rs).
type CutTrees = Vec<(u64, Vec<felled::Piece>)>;

fn save_ops(ops: &[Op], path: &str) -> std::io::Result<usize> {
    save_edits(ops, &Vec::new(), path)
}

/// A save: the edits, 18 bytes each, and after them the trees that have been cut, if
/// there are any (`felled::encode`).
fn save_edits(ops: &[Op], cut: &CutTrees, path: &str) -> std::io::Result<usize> {
    let mut buf = Vec::with_capacity(12 + ops.len() * 18);
    buf.extend_from_slice(b"VXO2");
    buf.extend_from_slice(&terrain::SEED.to_le_bytes()); // edits only make sense on the terrain they were made on
    buf.extend_from_slice(&(ops.len() as u32).to_le_bytes());
    for op in ops {
        for v in op.c.to_array() {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&op.r.to_le_bytes());
        buf.push(op.mat);
        buf.push(op.shape);
    }
    if !cut.is_empty() {
        buf.extend_from_slice(b"FELL");
        felled::encode(cut, &mut buf);
    }
    // Write beside the file and swap it in, so a crash mid-save cannot destroy the old save.
    let tmp = format!("{path}.tmp");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(&buf)?;
    f.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(buf.len())
}

fn load_ops(path: &str) -> std::io::Result<Vec<Op>> {
    load_edits(path).map(|(ops, _)| ops)
}

fn load_edits(path: &str) -> std::io::Result<(Vec<Op>, CutTrees)> {
    let mut d = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut d)?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    if d.len() < 12 || &d[0..4] != b"VXO2" {
        return Err(bad("not an edits file"));
    }
    let u32_at = |i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap());
    if u32_at(4) != terrain::SEED {
        return Err(bad("edits were made on a different terrain seed"));
    }
    let n = u32_at(8) as usize;
    let end = 12 + n.saturating_mul(18);
    if d.len() < end {
        return Err(bad("truncated edits file"));
    }
    let ops: Vec<Op> = (0..n)
        .map(|k| {
            let i = 12 + k * 18;
            Op {
                c: IVec3::new(u32_at(i) as i32, u32_at(i + 4) as i32, u32_at(i + 8) as i32),
                r: f32::from_bits(u32_at(i + 12)),
                mat: d[i + 16],
                shape: d[i + 17],
            }
        })
        .collect();
    // A damaged file must not be able to ask for a planet-sized edit.
    if let Some(k) = ops.iter().position(|o| !edits::valid(o)) {
        return Err(bad(&format!("edit {k} is damaged (radius {}, material {}, shape {})", ops[k].r, ops[k].mat, ops[k].shape)));
    }
    // After the edits: nothing, or the cut trees, to the last byte.
    let mut cut = Vec::new();
    if d.len() > end {
        let mut at = end + 4;
        cut = (d.get(end..end + 4) == Some(b"FELL")).then(|| felled::decode(&d, &mut at)).flatten().filter(|_| at == d.len()).ok_or_else(|| bad("truncated edits file"))?;
    }
    Ok((ops, cut))
}

/// Take in a save: the edits, and the trees that were cut.
fn take_edits(st: &mut Streamer, falls: &mut fall::Falls, (ops, cut): (Vec<Op>, CutTrees)) {
    falls.clear(st);
    let boxes: Vec<(IVec3, IVec3)> = felled::replace(cut).into_iter().map(|(lo, hi)| (lo.floor().as_ivec3(), hi.ceil().as_ivec3())).collect();
    terrain::forget_tiles();
    st.set_ops(ops);
    st.remake(&boxes);
}

/// The edit a click makes: dig a smooth sphere at the surface, or build a
/// brick block resting on it. Blocks snap to the finest grid so their faces
/// are exactly flat.
fn click_op(st: &Streamer, cam: &Camera, brush: f32, build: bool) -> Option<Op> {
    let (fwd, _, _) = cam.basis();
    // Only the edits near the ray matter.
    let reach = IVec3::splat(PICK_RANGE_CM as i32 + 300);
    let at = cam.pos.as_ivec3();
    let ops = st.ops.read().unwrap().query(at - reach, at + reach);
    let (hit, prev) = chunk::pick(st.base, cam.pos, fwd, PICK_RANGE_CM, &ops)?;
    let s = st.cell(0);
    Some(if build {
        let half = ((brush / s as f32).round().max(1.0) as i32) * s;
        // Centre on a grid corner, sitting on the face that was hit.
        let dir = prev - hit;
        let c = IVec3::select(dir.cmpne(IVec3::ZERO), hit.max(prev) * s + dir * half, hit * s);
        Op { c, r: half as f32, mat: terrain::BRICK, shape: chunk::BOX }
    } else {
        Op { c: hit * s + IVec3::splat(s / 2), r: brush, mat: terrain::AIR, shape: chunk::SPHERE }
    })
}

// --------------------------------------------------------------- viewer ---

/// The viewer (`Scene::Viewer`): a list of the samples down the left of the
/// window, and a camera that turns round the chosen one in the rest of it.
/// (blit.wgsl draws the list: `menu_panel`.)
struct Viewer {
    /// The sample looked at (see showcase.rs).
    plot: usize,
    /// The camera looks at the sample from this far (cm), in this direction.
    dist: f32,
    yaw: f32,
    pitch: f32,
    /// The list's first line in view.
    scroll: usize,
    /// The year is running (a line of the list switches it).
    playing: bool,
}

/// What a line of the viewer's list does when clicked.
#[derive(Clone, Copy, PartialEq)]
enum Line {
    Heading,
    Play,
    Sample(usize),
}

impl Viewer {
    fn new(plot: usize) -> Viewer {
        let mut v = Viewer { plot: 0, dist: 0.0, yaw: 0.0, pitch: 0.0, scroll: 0, playing: false };
        v.choose(plot);
        v
    }

    /// Look at sample `plot`, from the front and a little above.
    fn choose(&mut self, plot: usize) {
        self.plot = plot;
        (self.dist, self.yaw, self.pitch) = (showcase::subject(plot).1, 0.0, -0.12);
    }

    /// The whole list, top to bottom.
    fn lines(&self) -> Vec<(String, Line)> {
        let mut out = vec![(if self.playing { "STOP THE YEAR" } else { "PLAY THE YEAR" }.to_string(), Line::Play), (String::new(), Line::Heading)];
        let mut i = 0;
        for (heading, n) in showcase::GROUPS {
            out.push((heading.to_string(), Line::Heading));
            for _ in 0..n {
                out.push((format!(" {}", showcase::name(i)), Line::Sample(i)));
                i += 1;
            }
            out.push((String::new(), Line::Heading));
        }
        out.pop();
        out
    }

    /// A dot of the lettering in pixels, and how many lines fit in a window `h` pixels high.
    fn measure(h: u32) -> (f64, usize) {
        let sc = (h / 360).max(1);
        (sc as f64, ((h / sc).saturating_sub(gpu::MENU_TOP) / gpu::MENU_LINE).min(gpu::MENU_ROWS as u32) as usize)
    }

    /// The panel's width in pixels.
    fn width(h: u32) -> f64 {
        Self::measure(h).0 * gpu::MENU_WIDTH as f64
    }

    /// Keeps the scrolling within the list, and returns the scroll bar's
    /// top and length as parts of the panel's height (length 1: all in view).
    fn bar(&mut self, h: u32) -> (f32, f32) {
        let (all, fit) = (self.lines().len(), Self::measure(h).1);
        self.scroll = self.scroll.min(all.saturating_sub(fit));
        if all <= fit { (0.0, 1.0) } else { (self.scroll as f32 / all as f32, fit as f32 / all as f32) }
    }

    /// The line of the list under the mouse (counted from the top of the
    /// whole list), if the mouse is on one.
    fn line_at(&self, h: u32, x: f64, y: f64) -> Option<usize> {
        let (sc, fit) = Self::measure(h);
        let row = ((y / sc - gpu::MENU_TOP as f64) / gpu::MENU_LINE as f64).floor();
        (x < Self::width(h) && row >= 0.0 && (row as usize) < fit && row as usize + self.scroll < self.lines().len()).then(|| row as usize + self.scroll)
    }

    /// Is the mouse on the scroll bar (when there is one)?
    fn on_bar(&mut self, h: u32, x: f64) -> bool {
        let sc = Self::measure(h).0;
        self.bar(h).1 < 1.0 && x >= (gpu::MENU_BAR.0 as f64 - 3.0) * sc && x < Self::width(h)
    }

    /// The scroll bar is dragged: its middle goes to the mouse.
    fn drag_bar(&mut self, h: u32, y: f64) {
        let (all, fit) = (self.lines().len(), Self::measure(h).1);
        self.scroll = ((y / h as f64 * all as f64 - fit as f64 / 2.0).round().max(0.0) as usize).min(all.saturating_sub(fit));
    }

    /// Hands the list to the renderer.
    fn draw(&mut self, r: &Renderer, h: u32, mouse: Option<(f64, f64)>) {
        let bar = self.bar(h);
        let lines = self.lines();
        let fit = Self::measure(h).1;
        let shown: Vec<(&str, bool)> = lines.iter().skip(self.scroll).take(fit).map(|(t, l)| (t.as_str(), *l == Line::Heading)).collect();
        let chosen = lines.iter().position(|(_, l)| *l == Line::Sample(self.plot)).and_then(|k| k.checked_sub(self.scroll)).filter(|k| *k < fit);
        let hover = mouse.and_then(|(x, y)| self.line_at(h, x, y)).map(|k| k - self.scroll);
        r.write_menu(&shown, chosen, hover, bar);
    }

    /// Where the camera is: turned about the sample, and stepped aside so
    /// that the sample stands in the middle of the part of the window the
    /// list leaves free. It stays above the lawn.
    fn camera(&mut self, cam: &mut Camera, w: u32, h: u32) {
        let (target, _) = showcase::subject(self.plot);
        self.dist = self.dist.clamp(40.0, 60000.0);
        // (Looking down at it from above is a negative pitch; looking up
        // from below, only as far as the lawn allows.)
        let lowest = ((target.y as f32 - showcase::GROUND - 15.0) / self.dist).clamp(-1.0, 1.0).asin();
        self.pitch = self.pitch.clamp(-1.5, lowest.min(1.5));
        (cam.yaw, cam.pitch) = (self.yaw, self.pitch);
        let (fwd, right, _) = cam.basis();
        let aside = Self::width(h) as f32 / w as f32 * (cam.fov_y * 0.5).tan() * w as f32 / h as f32 * self.dist;
        cam.pos = target - (fwd * self.dist + right * aside).as_dvec3();
    }
}

// ------------------------------------------------------------------ app ---

struct App {
    /// The world, or the viewer of materials and trees.
    scene: Scene,
    viewer: Viewer,
    /// (Viewer) the right button is held: the mouse turns the camera round
    /// the sample. The scroll bar of the list is being dragged.
    turning: bool,
    bar_drag: bool,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    streamer: Option<Streamer>,
    cam: Camera,
    /// Camera of the previous frame, to find where each surface point was on screen.
    prev_cam: Camera,
    /// The sun, the scene or a setting changed: old lighting should fade quickly.
    light_changed: bool,
    /// For this many frames after an edit, arriving chunks restart the lighting history.
    relight_frames: u32,
    /// Loading screen: still waiting for the first chunks, the most that were
    /// ever outstanding (for the progress bar), and how strongly the screen
    /// shows (1 while loading, then fading to 0).
    loading: bool,
    /// Space was pressed on the finished loading screen: the game is on.
    entered: bool,
    load_peak: usize,
    load_veil: f32,
    /// Frames since the camera or the scene last changed (lighting keeps refining).
    still_frames: u32,
    /// Frames in which the camera moved (see `make_params`).
    motion: u32,
    /// World clock in seconds: drives water, clouds and wind. T pauses it.
    /// Animation clock, seconds.
    time: f64,
    paused: bool,
    settings: Settings,
    walker: walk::Walker,
    shelter: shelter::Shelter,
    /// What has been cut loose and is on its way down (fall.rs).
    falls: fall::Falls,
    /// Smoothed frame time (ms) for the readout.
    frame_ms: f32,
    /// Automatic lighting resolution: seconds spent too slow, seconds with
    /// room to spare, and seconds to wait after a change.
    /// Chunks left out of the last frame as hidden.
    hidden: usize,
    auto_slow: f32,
    auto_fast: f32,
    auto_wait: f32,
    keys: HashSet<KeyCode>,
    draws: Vec<Draw>,
    grabbed: bool,
    /// Raw mouse motion has been received at least once (preferred over cursor positions).
    raw_motion: bool,
    last_cursor: Option<(f64, f64)>,
    /// The slider the mouse is dragging (0 = time of day, 1 = date, 2 = weather, 3 = temperature).
    drag: Option<usize>,
    brush: f32,
    frame: u32,
    samples: u32,
    last_frame: Instant,
    title_timer: Instant,
    frames_since_title: u32,
}

/// The four sliders at the bottom of the screen (drawn by blit.wgsl, which
/// uses the same numbers): which one is at this point of a `w` x `h`
/// picture (0 = time of day, 1 = date, 2 = weather, 3 = temperature), if
/// `only` allows it, and how far along it (0 to 1).
/// The temperature slider runs from `TEMP_LO` to `TEMP_HI` degrees.
const TEMP_LO: f32 = -25.0;
const TEMP_HI: f32 = 40.0;
fn slider_at(w: u32, h: u32, x: f64, y: f64, only: Option<usize>) -> Option<(usize, f32)> {
    let sc = (h / 360).max(1) as f64;
    let (x0, x1) = ((w / 5) as f64, (w * 4 / 5) as f64);
    let along = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0) as f32;
    if let Some(k) = only {
        return Some((k, along));
    }
    if x < x0 - 4.0 * sc || x > x1 + 4.0 * sc {
        return None;
    }
    [h as f64 - 14.0 * sc, h as f64 - 28.0 * sc, h as f64 - 42.0 * sc, h as f64 - 56.0 * sc].iter().position(|ty| (y - ty).abs() <= 6.0 * sc).map(|k| (k, along))
}

impl App {
    /// The mouse is on a slider (or dragging one): set what it stands for.
    /// Time of day goes by minutes, the date by days (30 to a month).
    fn slide(&mut self, press: bool) -> bool {
        let (Some(w), Some((x, y))) = (&self.window, self.last_cursor) else { return false };
        let size = w.inner_size();
        let Some((k, along)) = slider_at(size.width, size.height, x, y, if press { None } else { self.drag }) else { return false };
        if k == 0 {
            self.settings.tod = Some((along * 1440.0).round().min(1439.0) / 60.0);
        } else if k == 1 {
            self.settings.month = (along * 360.0).round().min(359.0) / 30.0;
            self.settings.month_target = self.settings.month;
        } else if k == 2 {
            // The weather is held where it is put (Y lets it go again).
            self.settings.weather.manual = Some(along);
        } else {
            self.settings.weather.set_temp((TEMP_LO + along * (TEMP_HI - TEMP_LO)).round());
        }
        self.drag = Some(k);
        self.light_changed = true;
        self.samples = 0;
        true
    }

    fn set_grab(&mut self, grab: bool) {
        let Some(w) = &self.window else { return };
        if grab {
            let ok = w.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| w.set_cursor_grab(CursorGrabMode::Confined));
            if ok.is_err() {
                // Mouse look still works, the cursor just isn't held inside the window.
                println!("note: this system did not allow capturing the cursor");
            }
        } else {
            let _ = w.set_cursor_grab(CursorGrabMode::None);
        }
        w.set_cursor_visible(!grab);
        self.grabbed = grab;
        self.last_cursor = None;
        println!("mouse look {}", if grab { "ON (Esc or Tab to release)" } else { "off (click or Tab to turn on)" });
    }

    /// (Viewer) show sample `plot`, and bring its line of the list into view.
    fn choose(&mut self, plot: usize) {
        self.viewer.choose(plot);
        if let Some(w) = &self.window {
            let fit = Viewer::measure(w.inner_size().height).1;
            let at = self.viewer.lines().iter().position(|(_, l)| *l == Line::Sample(plot)).unwrap_or(0);
            if at < self.viewer.scroll + 1 {
                self.viewer.scroll = at.saturating_sub(1);
            } else if at + 1 >= self.viewer.scroll + fit {
                self.viewer.scroll = at + 2 - fit.min(at + 2);
            }
        }
        self.place();
        // (The sample's surroundings are new to the lighting.)
        self.light_changed = true;
        println!("{} ({} of {})", showcase::name(plot), plot + 1, showcase::count());
    }

    /// (Viewer) put the camera where the viewer has it.
    fn place(&mut self) {
        let Some(w) = &self.window else { return };
        let size = w.inner_size();
        self.viewer.camera(&mut self.cam, size.width.max(1), size.height.max(1));
        self.samples = 0;
    }

    /// (Viewer) the left button went down on the list. Returns whether it did.
    fn menu_click(&mut self) -> bool {
        let (Some(w), Some((x, y))) = (&self.window, self.last_cursor) else { return false };
        let h = w.inner_size().height;
        if x >= Viewer::width(h) {
            return false;
        }
        if self.viewer.on_bar(h, x) {
            self.bar_drag = true;
            self.viewer.drag_bar(h, y);
        } else if let Some(k) = self.viewer.line_at(h, x, y) {
            match self.viewer.lines()[k].1 {
                Line::Sample(i) => self.choose(i),
                Line::Play => {
                    self.viewer.playing = !self.viewer.playing;
                    println!("the year is {}", if self.viewer.playing { "running: twelve months in 40 seconds (the DATE slider, or M / L, set it by hand)" } else { "stopped" });
                }
                Line::Heading => {}
            }
        }
        true
    }

    fn look(&mut self, dx: f32, dy: f32) {
        self.cam.yaw -= dx * 0.0025;
        self.cam.pitch = (self.cam.pitch - dy * 0.0025).clamp(-1.55, 1.55);
        self.samples = 0;
    }

    fn edit(&mut self, build: bool) {
        let Some(st) = &mut self.streamer else { return };
        let t0 = Instant::now();
        // (A hole is dug two and a half times as wide as a block is built: 50 cm to begin with.)
        let Some(op) = click_op(st, &self.cam, if build { self.brush } else { (self.brush * DIG_WIDER).min(400.0) }, build) else {
            println!("nothing within {} m of the crosshair", PICK_RANGE_CM / 100.0);
            return;
        };
        st.edit(op);
        self.falls.dug(st, op);
        self.relight_frames = 45;
        self.walker.world_changed();
        self.shelter.world_changed();
        println!(
            "{} {:.0} cm at {:?} (picked in {:.1} ms)",
            if build { "build block, half-size" } else { "dig sphere, radius" },
            op.r,
            op.c,
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }

    fn update(&mut self, dt: f32) {
        if !self.entered {
            return;
        }
        let (fwd, right, _) = self.cam.basis();
        let flat = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
        let mut v = Vec3::ZERO;
        let k = |c| self.keys.contains(&c);
        if k(KeyCode::KeyW) { v += flat; }
        if k(KeyCode::KeyS) { v -= flat; }
        if k(KeyCode::KeyD) { v += right; }
        if k(KeyCode::KeyA) { v -= right; }
        if k(KeyCode::Space) { v += Vec3::Y; }
        if k(KeyCode::KeyC) { v -= Vec3::Y; }
        let mut speed = 300.0; // cm/s
        if k(KeyCode::ShiftLeft) { speed *= if self.settings.walk { 2.4 } else { 10.0 }; }
        if k(KeyCode::ControlLeft) && !self.settings.walk { speed *= 100.0; }
        let mut changed = false;
        if self.scene == Scene::Viewer {
            if self.viewer.playing {
                // The year runs: twelve months in 40 seconds.
                self.settings.month = (self.settings.month + dt * 12.0 / 40.0).rem_euclid(12.0);
                self.settings.month_target = self.settings.month;
                self.light_changed = true;
                changed = true;
            }
        } else if self.settings.walk {
            // On foot: gravity, collision, Space jumps.
            let wish = Vec3::new(v.x, 0.0, v.z).normalize_or_zero() * speed;
            let before = self.cam.pos;
            // (In the water one swims the way one looks, down to dive; C sinks. On the lake's ice one walks.)
            let ahead = k(KeyCode::KeyW) as i32 - k(KeyCode::KeyS) as i32;
            self.walker.dive = ((fwd.y * ahead as f32 - k(KeyCode::KeyC) as i32 as f32) * speed) as f64;
            self.walker.ice = self.settings.weather.ice;
            self.cam.pos = self.walker.step(before, wish.as_dvec3(), k(KeyCode::Space), dt as f64);
            changed = (self.cam.pos - before).length_squared() > 1e-6;
        } else if v != Vec3::ZERO {
            self.cam.pos += (v.normalize() * speed * dt).as_dvec3();
            self.cam.pos.y = self.cam.pos.y.max(20.0);
            changed = true;
        }
        if self.settings.cycle {
            let h = self.settings.tod.unwrap_or(17.2);
            let next = h + dt * 24.0 / 480.0;
            if next >= 24.0 {
                // Midnight: the calendar moves on a day (a month has 30).
                self.settings.month += 1.0 / 30.0;
                self.settings.month_target += 1.0 / 30.0;
            }
            self.settings.tod = Some(next % 24.0);
        }
        if self.settings.month != self.settings.month_target {
            // The year moves on smoothly: a month in about four seconds, faster
            // when several are asked for.
            let left = self.settings.month_target - self.settings.month;
            let step = dt * left.abs().max(1.0) / 4.0;
            self.settings.month = if left.abs() <= step { self.settings.month_target } else { self.settings.month + step * left.signum() };
            self.light_changed = true;
            changed = true;
        }
        let sun_speed = 0.6 * dt;
        if k(KeyCode::ArrowLeft) { self.settings.sun_az -= sun_speed; changed = true; }
        if k(KeyCode::ArrowRight) { self.settings.sun_az += sun_speed; changed = true; }
        if k(KeyCode::ArrowUp) { self.settings.sun_el = (self.settings.sun_el + sun_speed).min(1.55); changed = true; }
        if k(KeyCode::ArrowDown) { self.settings.sun_el = (self.settings.sun_el - sun_speed).max(-0.3); changed = true; }
        if [KeyCode::ArrowLeft, KeyCode::ArrowRight, KeyCode::ArrowUp, KeyCode::ArrowDown].iter().any(|c| self.keys.contains(c)) {
            self.light_changed = true;
            self.settings.tod = None; // the arrows place the sun by hand
            self.settings.cycle = false;
        }
        if changed {
            self.samples = 0;
        }
    }

    fn on_key(&mut self, code: KeyCode) {
        if !self.entered {
            // The loading screen: only Space does anything, once it is ready.
            if code == KeyCode::Space && !self.loading {
                self.entered = true;
                if self.scene == Scene::Viewer {
                    self.place();
                } else {
                    self.set_grab(true);
                }
            }
            return;
        }
        match code {
            // The viewer: the mouse stays free, and there is no walking.
            KeyCode::Tab | KeyCode::Escape | KeyCode::KeyF if self.scene == Scene::Viewer => {}
            KeyCode::Tab => self.set_grab(!self.grabbed),
            KeyCode::Escape => self.set_grab(false),
            KeyCode::KeyF => {
                self.settings.walk = !self.settings.walk;
                self.walker.reset();
                println!("{}", if self.settings.walk { "walking (Space jumps, Shift runs)" } else { "flying" });
            }
            KeyCode::KeyK => {
                self.settings.cycle = !self.settings.cycle;
                println!("day and night cycle {}", if self.settings.cycle { "running: a day takes 8 minutes" } else { "stopped" });
            }
            KeyCode::KeyH | KeyCode::KeyJ => {
                // Jump an hour forward or back.
                let h = self.settings.tod.unwrap_or(17.2) + if code == KeyCode::KeyH { 1.0 } else { 23.0 };
                self.settings.tod = Some(h % 24.0);
                self.light_changed = true;
                println!("time of day: {:.1} h", h % 24.0);
            }
            KeyCode::PageDown | KeyCode::PageUp | KeyCode::Enter | KeyCode::Backspace if self.scene == Scene::Viewer => {
                // On to the next sample, or back.
                let n = showcase::count();
                self.choose((self.viewer.plot + if matches!(code, KeyCode::PageDown | KeyCode::Enter) { 1 } else { n - 1 }) % n);
            }
            KeyCode::KeyO | KeyCode::KeyP => {
                let w = &mut self.settings.weather;
                let to = (w.manual.unwrap_or(w.now) + if code == KeyCode::KeyP { 0.1 } else { -0.1 }).clamp(0.0, 1.0);
                w.manual = Some(to);
                println!("weather held at {to:.2} (Y lets it go)");
            }
            KeyCode::KeyU | KeyCode::KeyI => {
                let w = &mut self.settings.weather;
                w.temp_offset += if code == KeyCode::KeyI { 2.0 } else { -2.0 };
                println!("temperature {:+.0} degrees from the season's (Y: back to it)", w.temp_offset);
            }
            KeyCode::KeyY => {
                self.settings.weather.manual = None;
                self.settings.weather.temp_offset = 0.0;
                println!("weather and temperature left to themselves");
            }
            KeyCode::KeyM | KeyCode::KeyL => {
                // A month on, or back. The world follows over a few seconds.
                self.settings.month_target += if code == KeyCode::KeyM { 1.0 } else { -1.0 };
                println!("time of year: {}", month_name(self.settings.month_target));
            }
            KeyCode::F1 => self.settings.overlay = !self.settings.overlay,
            KeyCode::F7 => {
                self.settings.light_scale = (self.settings.light_scale + 1) % 4;
                self.settings.auto_scale = 0;
                println!("lighting at {} resolution", ["automatic", "full", "half", "a third of the"][self.settings.light_scale as usize]);
                self.samples = 0;
                self.light_changed = true;
            }
            KeyCode::F3 | KeyCode::F4 | KeyCode::F6 | KeyCode::F8 | KeyCode::F10 | KeyCode::F11 | KeyCode::F12 | KeyCode::KeyX | KeyCode::KeyZ | KeyCode::KeyG => {
                let (bit, name) = match code {
                    KeyCode::F3 => (2, "parallax grass"),
                    KeyCode::F4 => (4, "contact shadows"),
                    KeyCode::F6 => (8, "glossy reflections"),
                    KeyCode::F8 => (16, "tracing settled pixels every 4th frame only"),
                    KeyCode::F11 => (64, "temporal anti-aliasing"),
                    KeyCode::F12 => (128, "automatic exposure"),
                    KeyCode::KeyX => (256, "fine detail textures"),
                    KeyCode::KeyZ => (512, "sharpening"),
                    KeyCode::KeyG => (1024, "wind"),
                    _ => (32, "showing skipped pixels (blue) and traced ones (red)"),
                };
                self.settings.features ^= bit;
                println!("{name} {}", if self.settings.features & bit != 0 { "on" } else { "off" });
                self.samples = 0;
            }
            KeyCode::KeyT => {
                self.paused = !self.paused;
                println!("time {}", if self.paused { "paused: the image now refines into a clean still" } else { "running" });
            }
            KeyCode::KeyN => {
                self.settings.denoise = !self.settings.denoise;
                println!("denoiser {}", if self.settings.denoise { "on" } else { "off" });
                self.samples = 0;
            }
            KeyCode::KeyV => {
                self.settings.voxel_view = !self.settings.voxel_view;
                println!("view: {}", if self.settings.voxel_view { "pure voxels" } else { "smooth mesh + voxel lighting" });
                self.samples = 0;
            }
            KeyCode::KeyB => {
                self.settings.bounces = (self.settings.bounces + 1) % 4;
                println!("bounces: {}", self.settings.bounces);
                self.samples = 0;
                self.light_changed = true;
            }
            KeyCode::F5 => {
                let (Some(st), Some(r)) = (&mut self.streamer, &mut self.renderer) else { return };
                // (What is on its way down is saved where it will lie: it is brought there now.)
                self.falls.finish(st, r, |st, r| {
                    st.pump(r, Duration::from_millis(4));
                });
                self.walker.world_changed();
                self.shelter.world_changed();
                let log = st.ops.read().unwrap();
                match save_edits(log.all(), &felled::all(), EDITS_FILE) {
                    Ok(bytes) => println!("saved {} edits to {EDITS_FILE} ({bytes} bytes)", log.len()),
                    Err(e) => println!("save failed: {e}"),
                }
            }
            KeyCode::F9 => match load_edits(EDITS_FILE) {
                Ok(saved) => {
                    println!("loaded {} edits and {} cut trees", saved.0.len(), saved.1.len());
                    if let Some(st) = &mut self.streamer {
                        take_edits(st, &mut self.falls, saved);
                        self.relight_frames = 180;
                    }
                    self.walker.world_changed();
                    self.shelter.world_changed();
                }
                Err(e) => println!("load failed: {e}"),
            },
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("voxel terrain")
            .with_inner_size(winit::dpi::LogicalSize::new(1280, 720));
        let window = Arc::new(el.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        let instance = make_instance(|| wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(el.owned_display_handle())));
        let (n, r0, r) = (self.settings.rings, self.settings.fine_chunks, self.settings.ring_chunks);
        let renderer = pollster::block_on(Renderer::new(
            instance,
            Some(window.clone()),
            size.width.max(1),
            size.height.max(1),
            Streamer::grid_words(n, r0, r),
        ));
        start_gpu_gen(&renderer);
        let streamer = Streamer::new(n, r0, r, self.settings.base, self.settings.mesh, &renderer);
        self.walker.share_ops(streamer.ops.clone());
        self.shelter.share_ops(streamer.ops.clone());
        self.streamer = Some(streamer);
        self.renderer = Some(renderer);
        self.window = Some(window);
        println!("F1 readout, F walk/fly, K day-night cycle, H/J hour forward/back, F2-F10 feature switches");
        println!("CLICK in the window (or press Tab) for mouse look; Esc releases. WASD/Space/C = move (Shift/Ctrl = faster), LMB dig, RMB build block, wheel = brush, V = voxel view, N = denoiser, T = pause time, B = bounces, arrows = sun, F5/F9 = save/load edits");
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(s.width, s.height);
                }
                self.samples = 0;
                if self.scene == Scene::Viewer {
                    self.place();
                }
            }
            WindowEvent::Focused(false) => self.keys.clear(),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            let playing = self.entered;
                            if !event.repeat {
                                self.on_key(code);
                            }
                            if playing {
                                self.keys.insert(code);
                            }
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button, .. } => match button {
                // The first click only turns mouse look on.
                _ if !self.entered => {}
                // The viewer: the left button chooses from the list and moves the
                // sliders; held, the right button turns the camera round the sample.
                _ if self.scene == Scene::Viewer => {
                    let on_list = self.last_cursor.is_some_and(|(x, _)| self.window.as_ref().is_some_and(|w| x < Viewer::width(w.inner_size().height)));
                    if button == MouseButton::Left {
                        let _ = self.menu_click() || self.slide(true);
                    } else if button == MouseButton::Right && !on_list {
                        self.turning = true;
                    }
                }
                // With the mouse free, the sliders can be dragged.
                _ if !self.grabbed && button == MouseButton::Left && self.slide(true) => {}
                _ if !self.grabbed => self.set_grab(true),
                MouseButton::Left => self.edit(false),
                MouseButton::Right => self.edit(true),
                _ => {}
            },
            WindowEvent::MouseInput { state: ElementState::Released, .. } => {
                self.drag = None;
                self.turning = false;
                self.bar_drag = false;
            }
            WindowEvent::CursorMoved { position, .. } => {
                // Fallback for systems that don't deliver raw mouse motion.
                if self.grabbed && !self.raw_motion
                    && let Some((lx, ly)) = self.last_cursor {
                        self.look((position.x - lx) as f32, (position.y - ly) as f32);
                    }
                if self.turning
                    && let Some((lx, ly)) = self.last_cursor {
                        self.viewer.yaw += (position.x - lx) as f32 * 0.006;
                        self.viewer.pitch += (position.y - ly) as f32 * 0.006;
                        self.place();
                    }
                if self.bar_drag
                    && let Some(w) = &self.window {
                        self.viewer.drag_bar(w.inner_size().height, position.y);
                    }
                self.last_cursor = Some((position.x, position.y));
                if self.drag.is_some() && !self.grabbed {
                    self.slide(false);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 40.0) as f32,
                };
                if self.scene == Scene::Viewer {
                    // Over the list the wheel scrolls it; elsewhere it brings
                    // the sample nearer or takes it further off.
                    let on_list = self.last_cursor.is_some_and(|(x, _)| self.window.as_ref().is_some_and(|w| x < Viewer::width(w.inner_size().height)));
                    if on_list {
                        self.viewer.scroll = (self.viewer.scroll as f32 - d.signum() * 3.0).max(0.0) as usize;
                    } else if self.entered {
                        self.viewer.dist *= 0.88f32.powf(d.clamp(-4.0, 4.0));
                        self.place();
                    }
                    return;
                }
                self.brush = (self.brush * if d > 0.0 { 1.25 } else { 0.8 }).clamp(3.0, 400.0);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let real_dt = (now - self.last_frame).as_secs_f32();
                let dt = real_dt.min(0.1);
                self.last_frame = now;
                self.update(dt);
                let (Some(r), Some(st)) = (&mut self.renderer, &mut self.streamer) else { return };
                st.set_camera(self.cam.pos);
                if self.falls.any() {
                    if self.falls.update(dt, st, r) {
                        self.walker.world_changed();
                        self.shelter.world_changed();
                        self.relight_frames = self.relight_frames.max(45);
                    }
                    // No frames are averaged while something moves. (The light is not
                    // said to have changed: that kept 6 frames of history for the
                    // whole picture, and blurred all of it while a tree fell. What
                    // moves finds its own history where it was: see `reuse_history`.)
                    self.samples = 0;
                }
                r.write_bodies(&self.falls.poses(self.cam.pos));
                // Loading screen: from the start until everything first asked
                // for has arrived, then it fades away.
                if self.loading {
                    self.load_peak = self.load_peak.max(st.outstanding);
                    if st.outstanding == 0 && self.frame > 2 {
                        self.loading = false;
                        self.light_changed = true;
                    }
                } else if self.entered {
                    self.load_veil = (self.load_veil - real_dt / 0.7).max(0.0);
                }
                let load_flags = if self.load_veil > 0.0 {
                    let done = 1.0 - st.outstanding as f32 / self.load_peak.max(1) as f32;
                    // (8: ready, waiting for Space.)
                    4 | if self.loading { 0 } else { 8 } | ((done.clamp(0.0, 1.0) * 255.0) as u32) << 8 | ((self.load_veil * 255.0) as u32) << 16
                } else {
                    0
                };
                // (While it loads, nearly all of each frame goes to taking in
                // chunks: the world is not drawn until it is all there.)
                if st.pump(r, Duration::from_millis(if self.loading { 40 } else { 4 })) {
                    self.samples = 0;
                    // Chunks arriving while you walk only refine what is
                    // already lit, so the lighting history is kept. (Dropping
                    // it here made every shadow blur and go pale whenever the
                    // camera moved.) Only the player's own edits change the
                    // light enough to need a fresh start.
                    if self.relight_frames > 0 {
                        self.light_changed = true;
                    }
                }
                self.relight_frames = self.relight_frames.saturating_sub(1);
                // Lighting keeps refining while the camera and scene are still, even
                // though water, clouds and wind keep moving. Whole frames are only
                // averaged when time is paused too.
                self.still_frames = if self.samples == 0 { 0 } else { self.still_frames + 1 };
                if !self.paused {
                    self.time = (self.time + dt as f64) % CLOCK_WRAP;
                }
                let out_samples = if self.paused { self.samples } else { 0 };
                if !self.paused {
                    let sun_h = self.settings.sky_light().2;
                    let (month, hour) = (self.settings.month, self.settings.tod);
                    self.settings.weather.update(dt, month, hour, sun_h, self.cam.pos, self.cam.yaw);
                    flow::freeze(self.settings.weather.ice);
                }
                if !self.loading {
                    // Where it is dry (shelter.rs). Less time for it while nothing falls.
                    let raining = self.settings.weather.precip() > 0.0;
                    self.shelter.update(self.cam.pos, Some(Duration::from_micros(if raining { 400 } else { 100 })));
                    r.write_shelter(&self.shelter.for_gpu());
                }
                // While the clouds are closing in or clearing, the light
                // changes with them: the lighting's memory is kept short
                // enough to follow (four seconds), however long you stand still.
                let mut history = history_cap(&self.settings, self.still_frames, self.light_changed);
                if self.settings.weather.light_moving && history > 0.0 {
                    history = history.min(240.0);
                }
                if !camera_still(&self.cam, &self.prev_cam) {
                    self.motion = self.motion.wrapping_add(1);
                }
                let p = make_params(&self.cam, &self.prev_cam, history, self.time as f32, &self.settings, st, r.width, r.height, self.frame, self.motion, out_samples, r.gamma_correct() as u32 | load_flags | if self.entered && !self.grabbed { 32 } else { 0 } | if self.scene == Scene::Viewer { 64 } else { 0 });
                if self.scene == Scene::Viewer && self.entered {
                    self.viewer.draw(r, r.height, self.last_cursor);
                }
                if self.loading {
                    // Only the sky, behind the loading screen: drawing and
                    // lighting a half-built world took time from building it.
                    self.draws.clear();
                    self.hidden = 0;
                } else {
                    self.hidden = visible(&self.cam, &self.settings, st, r, self.settings.occlusion, &mut self.draws);
                }
                r.write_rest_poses(&felled::rest_poses(self.cam.pos));
                r.render(&p, &self.draws);
                self.prev_cam = self.cam;
                self.light_changed = false;
                self.frame = self.frame.wrapping_add(1);
                self.samples += 1;
                self.frames_since_title += 1;
                self.frame_ms += (real_dt * 1000.0 - self.frame_ms) * 0.15;
                // Lighting resolution follows the frame rate (when left to
                // choose): coarser after a second under about 55 frames a
                // second; finer again once the GPU's own timings say the
                // finer lighting would still fit in a frame with room to
                // spare, for four seconds. Each change restarts the
                // lighting's history, so they are kept few and far between.
                // (Going by the GPU's own time, not the frame's: a frame can
                // be slow because new terrain is being built while you run,
                // and coarser lighting does nothing for that.)
                if self.settings.light_scale == 0 && !self.loading {
                    let now_scale = light_scale_for(&self.settings, r.width, r.height);
                    self.auto_wait = (self.auto_wait - real_dt).max(0.0);
                    let gpu = r.gpu_ms().map(|ms| (ms.iter().sum::<f32>(), ms[1] + ms[2]));
                    let too_slow = match gpu {
                        Some((all, _)) => all > 16.0,
                        None => self.frame_ms > 18.2 && st.outstanding == 0,
                    };
                    self.auto_slow = if too_slow { self.auto_slow + real_dt } else { 0.0 };
                    let finer_fits = now_scale > 2 && gpu.is_some_and(|(all, light)| {
                        let k = (now_scale as f32 / (now_scale - 1) as f32).powi(2);
                        all + light * (k - 1.0) < 12.5
                    });
                    self.auto_fast = if finer_fits { self.auto_fast + real_dt } else { 0.0 };
                    let next = if self.auto_wait > 0.0 {
                        now_scale
                    } else if self.auto_slow > 2.0 && now_scale < 3 {
                        now_scale + 1
                    } else if self.auto_fast > 4.0 {
                        now_scale - 1
                    } else {
                        now_scale
                    };
                    if next != now_scale {
                        self.settings.auto_scale = next;
                        (self.auto_slow, self.auto_fast, self.auto_wait) = (0.0, 0.0, 3.0);
                        self.samples = 0;
                        self.light_changed = true;
                    }
                }
                if self.frame.is_multiple_of(8) {
                    if self.settings.overlay {
                        let f = self.settings.features;
                        let mut lines = vec![format!("FPS {:.0} / {:.1} MS", 1000.0 / self.frame_ms.max(0.01), self.frame_ms)];
                        match r.gpu_ms() {
                            Some(ms) => {
                                lines.push(format!("MESH {:.2} POST {:.2}", ms[0], ms[5]));
                                lines.push(format!("LIGHT {:5.2} MS SK{}", ms[1] + ms[2] + ms[3] + ms[4], f >> 4 & 1));
                                lines.push(format!(" TRACE {:.1} BLUR {:.1}", ms[1], ms[2]));
                                lines.push(format!(" SHADE {:.1} BLOOM {:.1}", ms[3], ms[4]));
                            }
                            None => lines.push("NO GPU PASS TIMERS".into()),
                        }
                        lines.push(format!("TRIS {:.2}M IN {}-{}", self.draws.iter().map(|d| d.index_count as f64 / 3e6).sum::<f64>(), self.draws.len() + self.hidden, self.hidden));
                        lines.push(format!("SH{} GR{} AO{} RF{} L1/{}", f & 1, f >> 1 & 1, f >> 2 & 1, f >> 3 & 1, light_scale_for(&self.settings, r.width, r.height)));
                        let hour = self.settings.tod.map_or("BY HAND".to_string(), |h| format!("{:.1}H", h));
                        lines.push(format!("{:.0}MB {} {}", st.gpu_bytes_used() as f64 / 1e6, if self.settings.walk { "WALK" } else { "FLY" }, hour));
                        // Where you stand and look, in the order --cam takes them:
                        // x, height above the ground, z (metres), then yaw and pitch.
                        let p = self.cam.pos;
                        let ground = terrain::column_tile(0, (p.x as i32).div_euclid(64), (p.z as i32).div_euclid(64)).hmax as f64;
                        lines.push(format!("{:.1} {:.1} {:.1}", p.x / 100.0, (p.y - ground) / 100.0, p.z / 100.0));
                        lines.push(format!("DIR {:.2} {:.2}", self.cam.yaw, self.cam.pitch));
                        let wz = &self.settings.weather;
                        let above = (p.y - terrain::WATER as f64) as f32;
                        lines.push(format!("{} {} {:.0}C", month_name(self.settings.month), weather::name(wz.now, wz.precip(), wz.snowing_at(above), wz.fog()), wz.temp - weather::LAPSE * above));
                        r.write_overlay(Some(&lines));
                    } else {
                        r.write_overlay(None);
                    }
                }
                let el_t = self.title_timer.elapsed().as_secs_f32();
                if el_t > 0.5 {
                    if let Some(w) = &self.window {
                        w.set_title(&format!(
                            "voxel terrain | {:.0} fps | {} spp | brush {:.0} cm | {} edits | {} chunks drawn, {:.1} M triangles loaded, {:.0} MB GPU | loading {}",
                            self.frames_since_title as f32 / el_t,
                            self.samples,
                            self.brush,
                            st.ops.read().unwrap().len(),
                            self.draws.len(),
                            st.triangles as f64 / 1e6,
                            st.gpu_bytes_used() as f64 / 1e6,
                            st.outstanding,
                        ));
                    }
                    self.title_timer = Instant::now();
                    self.frames_since_title = 0;
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event
            && self.grabbed {
                self.raw_motion = true;
                self.look(delta.0 as f32, delta.1 as f32);
            }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

// ----------------------------------------------------------------- main ---

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    let i = args.iter().position(|a| a == name)?;
    args.get(i + 1)?.parse().ok()
}

fn floats(args: &[String], name: &str) -> Option<Vec<f64>> {
    let i = args.iter().position(|a| a == name)?;
    args.get(i + 1)?.split(',').map(|s| s.trim().parse().ok()).collect()
}

/// Run the program: the world, or the viewer of materials and trees (see showcase.rs).
pub fn run(scene: Scene) {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();
    terrain::set_scene(scene);

    // Default: standing eye height on the ground, looking across the terrain.
    let mut cam = Camera { pos: DVec3::ZERO, yaw: -0.62, pitch: 0.03, fov_y: 70f32.to_radians() };
    // On the slope above the lake, facing the house.
    let (mut x, mut z, mut above) = (-92.0, 461.0, 1.8);
    if let Some(c) = floats(&args, "--cam")
        && c.len() == 5 {
            (x, above, z) = (c[0], c[1], c[2]);
            cam.yaw = c[3] as f32;
            cam.pitch = c[4] as f32;
        }
    let ground = terrain::column_tile(0, ((x * 100.0) as i32).div_euclid(64), ((z * 100.0) as i32).div_euclid(64)).hmax as f64;
    cam.pos = DVec3::new(x * 100.0, ground + above * 100.0, z * 100.0);
    // The viewer starts at its first sample (or at sample `--plot N`); `--orbit
    // " distance,yaw,pitch"` (metres, radians) says from where it is seen.
    let plot = arg::<usize>(&args, "--plot").unwrap_or(0).min(showcase::count() - 1);
    if scene == Scene::Viewer {
        let mut v = Viewer::new(plot);
        if let Some(o) = floats(&args, "--orbit").filter(|o| o.len() == 3) {
            (v.dist, v.yaw, v.pitch) = (o[0] as f32 * 100.0, o[1] as f32, o[2] as f32);
        }
        v.camera(&mut cam, arg(&args, "--width").unwrap_or(1280), arg(&args, "--height").unwrap_or(720));
    }

    let mut settings = Settings {
        // Late afternoon: low warm sun, long shadows.
        sun_az: 1.3,
        sun_el: 0.36,
        bounces: arg(&args, "--bounces").unwrap_or(1),
        exposure: 0.7,
        rings: 0,
        ring_chunks: 0,
        fine_chunks: 0,
        base: 0,
        mesh: !args.iter().any(|a| a == "--voxels"),
        voxel_view: args.iter().any(|a| a == "--voxel-view"),
        denoise: !args.iter().any(|a| a == "--no-denoise"),
        // All on but the diagnostic view (32) and the wind (1024, key G):
        // with few leaves left on a tree, in autumn and spring, leaves
        // swaying a pixel or two read as flicker, not as wind.
        features: arg(&args, "--features").unwrap_or(991),
        tod: arg(&args, "--tod"),
        cycle: false,
        month: arg(&args, "--month").unwrap_or(5.5),
        month_target: arg(&args, "--month").unwrap_or(5.5),
        walk: scene == Scene::World && !args.iter().any(|a| a == "--fly-mode"),
        overlay: true,
        light_scale: arg(&args, "--light-scale").unwrap_or(0),
        auto_scale: 0,
        occlusion: !args.iter().any(|a| a == "--no-occlusion"),
        lamp: DVec3::new(
            (terrain::HOUSE_X as f32 + terrain::LAMP_POS[0]) as f64,
            (terrain::house_floor() + terrain::LAMP_POS[1]) as f64,
            (terrain::HOUSE_Z as f32 + terrain::LAMP_POS[2]) as f64,
        ),
        // In the window the weather changes by itself unless `--weather` holds it;
        // a picture gets fair weather unless told otherwise, so that two
        // pictures of the same thing are alike.
        weather: weather::Weather::new(
            arg(&args, "--month").unwrap_or(5.5),
            arg(&args, "--tod"),
            arg::<f32>(&args, "--weather").or(arg::<String>(&args, "--screenshot").map(|_| 0.15)),
            arg(&args, "--temp"),
        ),
    };
    settings.weather.held = [arg(&args, "--mist"), arg(&args, "--fog"), arg(&args, "--rays")];
    settings.weather.hold();
    // `--snow CM`: that much snow lying, at every height, whatever the cold
    // has left (0: a frozen lake with its ice bare).
    if let Some(cm) = arg::<f32>(&args, "--snow") {
        settings.weather.snow = [cm; weather::BANDS];
    }
    // (Before the water starts: in a frost it stands still from the first.)
    flow::freeze(settings.weather.ice);
    // 1 cm cells near the camera, then 4 cm and coarser, smoothed (--voxels:
    // the earlier ray traced demo, 1 cm as well). The rings go out to cells
    // of 10.24 m whatever the finest is, so the view reaches as far.
    settings.base = arg(&args, "--base").unwrap_or(0);
    terrain::set_voxel_grass(!settings.mesh);
    settings.rings = arg(&args, "--rings").unwrap_or(6usize.saturating_sub(settings.base as usize).max(1));
    settings.ring_chunks = arg(&args, "--ring").unwrap_or(32);
    // A 1 cm finest ring as wide as the others (±10 m) holds some 5 000
    // chunks and 21 M triangles, for cells that are under a pixel from 5 m
    // on: in the mesh view it is 16 chunks wide (±5 m) unless told otherwise.
    let fine_default = if settings.mesh && settings.base == 0 { 16.min(settings.ring_chunks) } else { settings.ring_chunks };
    settings.fine_chunks = arg(&args, "--fine-ring").unwrap_or(fine_default);
    assert!(settings.base + settings.rings as u32 <= 7, "--base + --rings must be at most 7");
    if let Some(s) = floats(&args, "--sun")
        && s.len() == 2 {
            settings.sun_az = s[0] as f32;
            settings.sun_el = s[1] as f32;
        }

    if let Some(out) = arg::<String>(&args, "--river-map") {
        // A map of the land round the camera with its rivers, 8 m to the
        // pixel (north-up as x right, z down): for placing and judging them.
        let (n, px) = (1024i32, 800i32);
        let (cx, cz) = (cam.pos.x as i32, cam.pos.z as i32);
        let mut img = vec![0u8; (n * n * 3) as usize];
        for j in 0..n {
            for i in 0..n {
                let (x, z) = (cx + (i - n / 2) * px, cz + (j - n / 2) * px);
                let h = terrain::natural_height(x, z);
                let v = ((h - terrain::WATER) / 30000.0).clamp(0.0, 1.0).sqrt();
                let c = if h < terrain::WATER { [20, 60, 140] } else { [(60.0 + 190.0 * v) as u8, (90.0 + 150.0 * v) as u8, (50.0 + 190.0 * v) as u8] };
                img[((j * n + i) * 3) as usize..][..3].copy_from_slice(&c);
            }
        }
        for r in water::courses_near(cx, cz, 5) {
            let (a, b) = (r[0], r[r.len() - 1]);
            let fastest = r.iter().map(|k| k.speed).fold(0.0, f32::max);
            println!("river from ({:.0}, {:.0}) m at {:.0} m to ({:.0}, {:.0}) at {:.0} m: {:.0} m long, {:.1} to {:.1} m wide, up to {:.1} m/s",
                a.x / 100.0, a.z / 100.0, (a.top - terrain::WATER) / 100.0, b.x / 100.0, b.z / 100.0, (b.top - terrain::WATER) / 100.0, r.len() as f32 * 4.0, a.half / 50.0, r.iter().map(|k| k.half).fold(0.0, f32::max) / 50.0, fastest / 100.0);
            if args.iter().any(|a| a == "--river-nodes") {
                // (Every fifth point: where it is, the water's height above the lake, width, depth, speed.)
                for k in r.iter().step_by(5) {
                    println!("   {:7.1} {:7.1}   {:5.1} m up, {:4.1} m wide, {:3.0} cm deep, {:3.1} m/s", k.x / 100.0, k.z / 100.0, (k.top - terrain::WATER) / 100.0, k.half / 50.0, k.top - k.bed, k.speed / 100.0);
                }
            }
            for k in &r {
                let (i, j) = (((k.x as i32 - cx) / px + n / 2), ((k.z as i32 - cz) / px + n / 2));
                if i >= 0 && j >= 0 && i < n && j < n {
                    img[((j * n + i) * 3) as usize..][..3].copy_from_slice(&[255, (k.speed * 0.6).min(255.0) as u8, 0]);
                }
            }
        }
        let mut enc = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(&out).expect("create the map")), n as u32, n as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.write_header().unwrap().write_image_data(&img).unwrap();
        println!("wrote {out}: {} m across, the camera in the middle", n * px / 100);
        return;
    }
    if let Some(out) = arg::<String>(&args, "--screenshot") {
        screenshot(cam, settings, &args, &out);
        return;
    }

    let walker = walk::Walker::new(settings.base, Default::default());
    let shelter = shelter::Shelter::new(Default::default());
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        window: None,
        renderer: None,
        streamer: None,
        falls: Default::default(),
        scene,
        viewer: Viewer::new(plot),
        turning: false,
        bar_drag: false,
        cam,
        prev_cam: cam,
        light_changed: true,
        relight_frames: 0,
        loading: true,
        entered: false,
        load_peak: 0,
        load_veil: 1.0,
        still_frames: 0,
        motion: 0,
        time: arg(&args, "--time").unwrap_or(0.0),
        paused: false,
        settings,
        keys: HashSet::new(),
        walker,
        shelter,
        frame_ms: 16.0,
        hidden: 0,
        auto_slow: 0.0,
        auto_fast: 0.0,
        auto_wait: 0.0,
        draws: Vec::new(),
        grabbed: false,
        raw_motion: false,
        last_cursor: None,
        drag: None,
        brush: 20.0,
        frame: 0,
        samples: 0,
        last_frame: Instant::now(),
        title_timer: Instant::now(),
        frames_since_title: 0,
    };
    event_loop.run_app(&mut app).expect("run");
}

/// The graphics instance. On Windows: Vulkan if the machine has it, DirectX 12
/// otherwise (unless `WGPU_BACKEND` names one). Elsewhere: the usual choice.
fn make_instance(desc: impl Fn() -> wgpu::InstanceDescriptor) -> wgpu::Instance {
    if cfg!(windows) && std::env::var_os("WGPU_BACKEND").is_none() {
        for backends in [wgpu::Backends::VULKAN, wgpu::Backends::DX12] {
            let mut d = desc();
            d.backends = backends;
            let instance = wgpu::Instance::new(d);
            if !pollster::block_on(instance.enumerate_adapters(backends)).is_empty() {
                return instance;
            }
        }
    }
    wgpu::Instance::new(desc())
}

fn wait_loaded(st: &mut Streamer, r: &mut Renderer) {
    loop {
        st.pump(r, Duration::from_millis(50));
        if st.outstanding == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Chunk generation's shape tests go to the GPU (see `shapes_gpu`), unless
/// `--cpu-gen` asks otherwise. `--check-gpu-gen` also does them on the CPU
/// and reports how the two differ.
fn start_gpu_gen(r: &Renderer) {
    let has = |name: &str| std::env::args().any(|a| a == name);
    if !has("--cpu-gen") {
        shapes_gpu::start(&r.device, &r.queue);
        chunk::CHECK_GPU.store(has("--check-gpu-gen"), std::sync::atomic::Ordering::Relaxed);
    }
}

fn screenshot(mut cam: Camera, mut settings: Settings, args: &[String], out: &str) {
    let w: u32 = arg(args, "--width").unwrap_or(1280);
    let h: u32 = arg(args, "--height").unwrap_or(720);
    let spp: u32 = arg(args, "--spp").unwrap_or(64);
    let (n, r0, rc) = (settings.rings, settings.fine_chunks, settings.ring_chunks);

    let instance = make_instance(wgpu::InstanceDescriptor::new_without_display_handle_from_env);
    let mut r = pollster::block_on(Renderer::new(instance, None, w, h, Streamer::grid_words(n, r0, rc)));
    start_gpu_gen(&r);
    let mut st = Streamer::new(n, r0, rc, settings.base, settings.mesh, &r);

    let t0 = Instant::now();
    st.set_camera(cam.pos);
    wait_loaded(&mut st, &mut r);
    if std::env::args().any(|a| a == "--profile-load") {
        // Where the loading time went: per stage, summed over the worker
        // threads, and what that is in seconds of waiting.
        let wall = t0.elapsed().as_secs_f64();
        let ns: Vec<f64> = chunk::STAGE_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9).collect();
        let total: f64 = ns.iter().sum();
        println!("load profile: {wall:.1} s of waiting, {total:.0} s of work on the generation threads");
        for (name, t) in chunk::STAGES.iter().zip(&ns) {
            println!("  {name:<26}{:5.1} %  {t:7.1} s", 100.0 * t / total);
        }
        use std::sync::atomic::Ordering::Relaxed;
        let (chunks, batches) = (shapes_gpu::CHUNKS.load(Relaxed), shapes_gpu::BATCHES.load(Relaxed));
        if batches > 0 {
            println!("  shapes on the GPU: {chunks} chunks in {batches} passes");
        }
        let c: Vec<u64> = chunk::GPU_CHECK.iter().map(|a| a.load(Relaxed)).collect();
        if c[0] > 0 {
            println!("  GPU against CPU: {} points, {} differ by over 1/100 cell (worst {:.3} cell), {} materials differ", c[0], c[1], c[3] as f64 / 1000.0, c[2]);
        }
    }
    println!(
        "loaded {} rings of {}^3 chunks ({} cm cells) in {:.1} s: {} chunks, {:.2} M triangles, {:.0} MB used on GPU ({:.0} MB reserved)",
        n,
        rc,
        st.cell(0),
        t0.elapsed().as_secs_f64(),
        st.loaded_chunks,
        st.triangles as f64 / 1e6,
        st.gpu_bytes_used() as f64 / 1e6,
        r.pool_bytes() as f64 / 1e6
    );

    println!("triangles per ring (fine to coarse): {:?}", st.ring_triangles());

    // Optional: fly forward first, in 1.5 m steps, to exercise streaming.
    if let Some(metres) = arg::<f64>(args, "--fly") {
        let (fwd, _, _) = cam.basis();
        let dir = DVec3::new(fwd.x as f64, 0.0, fwd.z as f64).normalize();
        let steps = (metres / 1.5).ceil() as usize;
        let t = Instant::now();
        for _ in 0..steps {
            cam.pos += dir * (metres * 100.0 / steps as f64);
            st.set_camera(cam.pos);
            st.pump(&mut r, Duration::from_millis(2));
        }
        wait_loaded(&mut st, &mut r);
        println!("flew {metres} m in {:.1} s: {} chunks, {:.0} MB used on GPU", t.elapsed().as_secs_f64(), st.loaded_chunks, st.gpu_bytes_used() as f64 / 1e6);
    }

    // Optional: `--run SPEED --metres M`: go forward at SPEED m/s, in real
    // time at 60 steps a second as the window does, and say how streaming
    // kept up: for how much of the way a coarser ring had to stand in for
    // the finest one inside its reach, and how near that came.
    if let Some(speed) = arg::<f64>(args, "--run") {
        let metres: f64 = arg(args, "--metres").unwrap_or(100.0);
        let (fwd, _, _) = cam.basis();
        let dir = DVec3::new(fwd.x as f64, 0.0, fwd.z as f64).normalize();
        let frame = Duration::from_secs_f64(1.0 / 60.0);
        let steps = (metres / speed * 60.0).ceil() as usize;
        let reach = st.fade_radius(0);
        let (mut late, mut nearest, mut backlog) = (0usize, f32::MAX, 0usize);
        // With 1 cm cells, the 4 cm ring too: it is what stands in for the
        // finest one when that is late, and is in view out to some 30 m.
        let ring4 = (1..st.num_rings).find(|&k| st.cell(k) == 4);
        let reach4 = ring4.map_or(0.0, |k| st.fade_radius(k));
        let (mut late4, mut nearest4) = (0usize, f32::MAX);
        for _ in 0..steps {
            let t = Instant::now();
            cam.pos += dir * (speed * 100.0 / 60.0);
            st.set_camera(cam.pos);
            st.pump(&mut r, Duration::from_millis(4));
            let d = st.nearest_unready(0);
            late += (d < reach) as usize;
            nearest = nearest.min(d);
            if let Some(k) = ring4 {
                let d = st.nearest_unready(k);
                late4 += (d < reach4) as usize;
                nearest4 = nearest4.min(d);
            }
            backlog = backlog.max(st.outstanding);
            std::thread::sleep(frame.saturating_sub(t.elapsed()));
        }
        println!(
            "ran {metres} m at {speed} m/s: fine chunks missing within their reach ({:.0} m) for {:.0} % of the way, nearest at {:.1} m; up to {backlog} columns waiting",
            reach / 100.0,
            100.0 * late as f64 / steps as f64,
            nearest.min(reach) / 100.0
        );
        if ring4.is_some() {
            println!(
                "  the 4 cm ring: missing within its reach ({:.0} m) for {:.0} % of the way, nearest at {:.1} m",
                reach4 / 100.0,
                100.0 * late4 as f64 / steps as f64,
                nearest4.min(reach4) / 100.0
            );
        }
        wait_loaded(&mut st, &mut r);
        // `--back`: then turn round and go back the same way.
        if args.iter().any(|a| a == "--back") {
            let (before, t) = (st.taken_back_count, Instant::now());
            let (mut late, mut backlog) = (0usize, 0usize);
            for _ in 0..steps {
                let t = Instant::now();
                cam.pos -= dir * (speed * 100.0 / 60.0);
                st.set_camera(cam.pos);
                st.pump(&mut r, Duration::from_millis(4));
                late += (st.nearest_unready(0) < reach) as usize;
                backlog = backlog.max(st.outstanding);
                std::thread::sleep(frame.saturating_sub(t.elapsed()));
            }
            wait_loaded(&mut st, &mut r);
            println!(
                "and back: fine chunks missing within their reach for {:.0} % of the way; up to {backlog} columns waiting; {} chunks taken back as they were, {:.0} MB kept; {:.1} s",
                100.0 * late as f64 / steps as f64,
                st.taken_back_count - before,
                st.kept_bytes() as f64 / 1e6,
                t.elapsed().as_secs_f64()
            );
        }
    }

    // Optional: dig at the crosshair to show edits (alternating dig / build with --build).
    let digs: u32 = arg(args, "--dig").unwrap_or(0);
    let radius: f32 = arg(args, "--radius").unwrap_or(25.0);
    for i in 0..digs {
        let t = Instant::now();
        // With --build, the last edit builds a block inside the hole.
        let build = args.iter().any(|a| a == "--build") && i == digs - 1;
        let Some(op) = click_op(&st, &cam, if build { radius * 0.5 } else { radius }, build) else { break };
        let pick_ms = t.elapsed().as_secs_f64() * 1000.0;
        st.edit(op);
        wait_loaded(&mut st, &mut r);
        println!("edit r={:.0} cm: picked in {pick_ms:.1} ms, all levels rebuilt in {:.1} ms", op.r, t.elapsed().as_secs_f64() * 1000.0 - pick_ms);
    }
    // Optional: `--fell S`: the tree nearest the camera is cut through, a metre and a
    // half up, and given S seconds to fall before the picture (`--fell rest`: as long
    // as it takes to come to rest). `--fell-save FILE` then saves, and loads the save again.
    let mut falls = fall::Falls::default();
    if let Some(wait) = arg::<String>(args, "--fell") {
        // (`--fell-at " x,z"`, metres: the tree nearest that place and not the camera.)
        let to = floats(args, "--fell-at").filter(|c| c.len() == 2).map_or(cam.pos, |c| DVec3::new(c[0] * 100.0, cam.pos.y, c[1] * 100.0));
        let at = (to.x as i32, to.z as i32);
        let mut nearest: Option<trees::Tree> = None;
        // (`each_tree` gives the trees whose crowns can reach a box: a box of 60 m, then.)
        trees::each_tree(4, (at.0 - 3000, at.1 - 3000), (at.0 + 3000, at.1 + 3000), |tree| {
            let d = |t: &trees::Tree| (t.foot.as_dvec3() - to).length();
            if tree.sp != trees::Species::Bush && nearest.is_none_or(|n| d(&tree) < d(&n)) {
                nearest = Some(tree);
            }
        });
        let tree = nearest.expect("--fell: no tree within 30 m of the camera");
        let mut shapes = Vec::new();
        tree.grow(4, &mut shapes);
        // The trunk at that height: the thickest stick that passes it.
        let high = tree.foot.y + arg::<f32>(args, "--fell-height").unwrap_or(150.0);
        let trunk = shapes
            .iter()
            .filter(|p| terrain::is_stick(p.shape) && p.c.y.min(p.c.y + p.h.y) <= high && high <= p.c.y.max(p.c.y + p.h.y))
            .max_by(|a, b| a.r.total_cmp(&b.r))
            .expect("--fell: the tree has no trunk at that height");
        let c = trunk.c + trunk.h * ((high - trunk.c.y) / trunk.h.y);
        let op = Op { c: c.as_ivec3(), r: trunk.r * 1.3 + 12.0, mat: terrain::AIR, shape: chunk::SPHERE };
        println!("--fell: a {:?} of age {:.2} at {:?} m, its trunk {:.0} cm thick, cut with a hole of radius {:.0} cm", tree.sp, tree.age, (tree.foot / 100.0).round(), trunk.r * 2.0, op.r);
        let t = Instant::now();
        st.edit(op);
        falls.dug(&st, op);
        let seconds = wait.parse::<f32>().unwrap_or(f32::MAX);
        falls.run(seconds, &mut st, &mut r, |st, r| {
            st.pump(r, Duration::from_millis(4));
        });
        wait_loaded(&mut st, &mut r);
        // (Twice: the picture's frames all have this pose, and so had the one before them.)
        r.write_bodies(&falls.poses(cam.pos));
        r.write_bodies(&falls.poses(cam.pos));
        println!("--fell: {:.1} s; {} still on its way down", t.elapsed().as_secs_f64(), if falls.any() { "something is" } else { "nothing is" });
        if let Some(path) = arg::<String>(args, "--fell-save") {
            let ops = st.ops.read().unwrap().all().to_vec();
            let cut = felled::all();
            let bytes = save_edits(&ops, &cut, &path).expect("save");
            let saved = load_edits(&path).expect("load");
            assert!(saved.0 == ops && saved.1 == cut, "the save does not read back as it was written");
            take_edits(&mut st, &mut falls, saved);
            wait_loaded(&mut st, &mut r);
            println!("--fell-save: {} edits and {} cut trees in {bytes} bytes, loaded again", ops.len(), cut.len());
        }
    }
    // Optional: `--smiley CM`: a smiling face of that radius dug into the
    // ground at the crosshair, upright as seen from the camera. (For the
    // README's picture of what the digging tool does.)
    if let Some(size) = arg::<f32>(args, "--smiley") {
        let Some(first) = click_op(&st, &cam, 10.0, false) else { panic!("--smiley: no ground at the crosshair") };
        let (fwd, right, _) = cam.basis();
        let away = Vec3::new(fwd.x, 0.0, fwd.z).normalize();
        let right = Vec3::new(right.x, 0.0, right.z).normalize();
        // (across, away, radius), in parts of the face's radius.
        let mut dots: Vec<(f32, f32, f32)> = Vec::new();
        for k in 0..44 {
            let a = k as f32 / 44.0 * std::f32::consts::TAU;
            dots.push((a.cos(), a.sin(), 0.10));
        }
        for side in [-1.0f32, 1.0] {
            dots.push((0.36 * side, 0.30, 0.17));
        }
        for k in 0..13 {
            let a = (205.0 + 130.0 * k as f32 / 12.0).to_radians();
            dots.push((0.58 * a.cos(), 0.58 * a.sin() + 0.08, 0.11));
        }
        let s = st.cell(0);
        for (x, y, rad) in dots {
            let at = first.c.as_vec3() + (right * x + away * y) * size;
            let from = DVec3::new(at.x as f64, first.c.y as f64 + size as f64 + 400.0, at.z as f64);
            let ops = st.ops.read().unwrap().query(from.as_ivec3() - IVec3::splat(2000), from.as_ivec3() + IVec3::splat(2000));
            if let Some((hit, _)) = chunk::pick(st.base, from, Vec3::NEG_Y, size * 2.0 + 800.0, &ops) {
                // (Sunk a little, so that each makes a hole down to the soil and not a dimple in the grass.)
                st.edit(Op { c: hit * s + IVec3::splat(s / 2) - IVec3::Y * (rad * size * 0.35) as i32, r: rad * size * 1.2, mat: terrain::AIR, shape: chunk::SPHERE });
            }
        }
        wait_loaded(&mut st, &mut r);
        println!("dug a smiley of radius {size:.0} cm at {:?}", first.c);
    }
    // Optional, for trying what a river does: `--dam CM` builds a block of
    // that half-size at the crosshair; `--trench M` digs a channel M metres
    // long from the crosshair straight away from the camera, its bottom
    // `--radius` cm under the ground there and falling steadily from it.
    // `--edits FILE`: the edits saved with F5, as they were, before the picture.
    if let Some(path) = arg::<String>(args, "--edits") {
        let ops = load_ops(&path).unwrap_or_else(|e| panic!("--edits {path}: {e}"));
        println!("loaded {} edits from {path}", ops.len());
        st.set_ops(ops);
        wait_loaded(&mut st, &mut r);
    }
    if let Some(half) = arg::<f32>(args, "--dam") {
        let Some(first) = click_op(&st, &cam, 10.0, false) else { panic!("--dam: no ground at the crosshair") };
        st.edit(Op { c: first.c, r: half, mat: terrain::STONE, shape: chunk::BOX });
        wait_loaded(&mut st, &mut r);
        println!("built a block of half-size {half:.0} cm at {:?}", first.c);
    }
    if let Some(long) = arg::<f32>(args, "--trench") {
        let Some(first) = click_op(&st, &cam, 10.0, false) else { panic!("--trench: no ground at the crosshair") };
        let (fwd, _, _) = cam.basis();
        let away = Vec3::new(fwd.x, 0.0, fwd.z).normalize();
        let deep = arg::<f32>(args, "--radius").unwrap_or(70.0);
        let mut along = 0.0;
        while along <= long * 100.0 {
            let at = first.c.as_vec3() + away * along;
            // The bottom falls 6 cm in a metre, whatever the ground does: water will run down it.
            let bottom = first.c.y as f32 - deep - along * 0.06;
            let r = ((terrain::surface_height(at.x as i32, at.z as i32) - bottom) * 0.75).clamp(deep, 400.0);
            st.edit(Op { c: IVec3::new(at.x as i32, (bottom + r) as i32, at.z as i32), r, mat: terrain::AIR, shape: chunk::SPHERE });
            along += r * 0.5;
        }
        wait_loaded(&mut st, &mut r);
        println!("dug a trench of {long:.0} m from {:?}", first.c);
    }
    if digs > 0 {
        let ops = st.ops.read().unwrap().all().to_vec();
        let path = std::env::temp_dir().join("vx_edits_check.bin");
        let bytes = save_ops(&ops, path.to_str().unwrap()).expect("save");
        assert_eq!(load_ops(path.to_str().unwrap()).expect("load"), ops);
        println!("{} edits save to {bytes} bytes", ops.len());
    }

    if args.iter().any(|a| a == "--overlay") {
        r.write_overlay(Some(&["FPS 60 / 16.6 MS".to_string(), format!("TRIS {:.2}M", st.triangles as f64 / 1e6), "ABCDEFGHIJKLMNOPQRST".into(), "UVWXYZ 0123456789.:/-".into()]));
    } else {
        r.write_overlay(None);
    }
    // The running water is given time to find its level (`--water TICKS`, 240 to a second).
    st.set_camera(cam.pos);
    flow::freeze(settings.weather.ice);
    flow::run(arg(args, "--water").unwrap_or(2400));
    // (Where a lake has gone on into a hole, its surface is the chunks': made again.)
    st.reflood(true);
    wait_loaded(&mut st, &mut r);
    st.pump(&mut r, Duration::from_millis(2));
    let t0 = Instant::now();
    let mut draws = Vec::new();
    let mut hidden = 0usize;
    let moving: u32 = arg(args, "--moving").unwrap_or(0);
    let time: f32 = arg(args, "--time").unwrap_or(0.0);
    // (Display flags: 2 hides the clock and the crosshair; 32 draws the sliders.)
    let ui: u32 = if args.iter().any(|a| a == "--ui") { 32 } else { 2 };
    if ui == 32 && terrain::scene() == Scene::Viewer {
        // The viewer's list, as on screen (`--scroll N`: from its line N on).
        let mut v = Viewer::new(arg::<usize>(args, "--plot").unwrap_or(0).min(showcase::count() - 1));
        v.scroll = arg(args, "--scroll").unwrap_or(0);
        v.draw(&r, h, None);
    }
    // (64: no crosshair, as in the viewer's window.)
    let ui = ui | if terrain::scene() == Scene::Viewer { 64 } else { 0 };
    let mut shelter = shelter::Shelter::new(st.ops.clone());
    shelter.update(cam.pos, None);
    r.write_shelter(&shelter.for_gpu());
    // `--film seasons|weather|day --dump DIR [--frames N] [--sub K]`: the
    // pictures of an animation for the README, the camera still and the
    // world moving on a script (see `Weather::film`). Each picture is the
    // last of K rendered frames, so that light and anti-aliasing keep up.
    if let Some(film) = arg::<String>(args, "--film") {
        let dir: String = arg(args, "--dump").expect("--film needs --dump DIR");
        std::fs::create_dir_all(&dir).expect("create the --dump folder");
        let frames: u32 = arg(args, "--frames").unwrap_or(120);
        let sub: u32 = arg(args, "--sub").unwrap_or(8);
        let mut n = 0u32;
        for f in 0..frames {
            let (month, hour) = settings.weather.film(&film, f as f32 / frames as f32);
            settings.month = month;
            settings.tod = Some(hour);
            // (The very first picture gets more frames: there is no history yet.)
            for _ in 0..if f == 0 { 60 } else { sub } {
                st.pump(&mut r, Duration::from_millis(2));
                visible(&cam, &settings, &st, &mut r, settings.occlusion, &mut draws);
                let p = make_params(&cam, &cam, history_cap(&settings, 0, false).min(if f == 0 { 32.0 } else { 14.0 }), time + n as f32 / 60.0, &settings, &st, w, h, n, 0, 0, ui);
                r.write_rest_poses(&felled::rest_poses(cam.pos));
                r.trace_only(&p, &draws);
                r.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
                n += 1;
            }
            let file = std::fs::File::create(format!("{dir}/f{f:04}.png")).expect("create the frame's png");
            let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&r.read_image()).unwrap();
        }
        println!("wrote {frames} pictures of the film '{film}' to {dir} in {:.1} s", t0.elapsed().as_secs_f64());
        return;
    }
    // `--fell-film DIR [--frames N]`: after `--fell`, the camera still, a picture every
    // thirtieth of a second of the fall from there on (each the second of two frames
    // rendered at its pose, as the window would show it).
    if let Some(dir) = arg::<String>(args, "--fell-film") {
        std::fs::create_dir_all(&dir).expect("create the --fell-film folder");
        let frames: u32 = arg(args, "--frames").unwrap_or(60);
        let mut n = 0u32;
        for f in 0..frames {
            falls.run(1.0 / 30.0, &mut st, &mut r, |st, r| {
                st.pump(r, Duration::from_millis(4));
            });
            for _ in 0..2 {
                st.pump(&mut r, Duration::from_millis(2));
                r.write_bodies(&falls.poses(cam.pos));
                visible(&cam, &settings, &st, &mut r, settings.occlusion, &mut draws);
                let p = make_params(&cam, &cam, history_cap(&settings, 0, false), time + n as f32 / 60.0, &settings, &st, w, h, n, 0, 0, ui);
                r.write_rest_poses(&felled::rest_poses(cam.pos));
                r.trace_only(&p, &draws);
                r.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
                n += 1;
            }
            let file = std::fs::File::create(format!("{dir}/f{f:04}.png")).expect("create the frame's png");
            let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&r.read_image()).unwrap();
        }
        println!("wrote {frames} pictures of the fall to {dir}");
        return;
    }
    if moving > 0 {
        // Simulate walking and turning: every frame the camera moves, so each
        // frame gets one new sample per pixel. The image saved is the last frame.
        let mut prev = cam;
        let mut pass_ms = [0.0f64; 5];
        // `--freeze`: the clock stands still (no wind, ripples or drifting
        // clouds), to tell animation apart from rendering noise.
        let freeze = args.iter().any(|a| a == "--freeze");
        let dump: Option<String> = arg(args, "--dump");
        let dump_last: u32 = arg(args, "--dump-last").unwrap_or(24);
        if let Some(dir) = &dump {
            std::fs::create_dir_all(dir).expect("create the --dump folder");
        }
        for i in 0..moving {
            let (fwd, right, _) = cam.basis();
            // With --hold the camera stays put and only time advances: what
            // changes between frames is then pure animation and flicker.
            // Like the window does, lighting history grows while nothing moves.
            // `--settle M`: the last M frames stand still, to compare "just
            // stopped" with "still moving" at the same camera position.
            let settle: u32 = arg(args, "--settle").unwrap_or(0);
            let hold = args.iter().any(|a| a == "--hold") || i + settle >= moving;
            if !hold {
                if let Some(rad) = arg::<f32>(args, "--turn") {
                    // Look around only, `rad` per frame, standing on the spot.
                    cam.yaw += rad;
                } else if let Some(cm) = arg::<f32>(args, "--strafe") {
                    // Step sideways only, `cm` per frame, looking the same way.
                    cam.pos += (right * cm * Vec3::new(1.0, 0.0, 1.0)).as_dvec3();
                } else {
                    cam.pos += ((fwd * 4.0 + right * 3.0) * Vec3::new(1.0, 0.0, 1.0)).as_dvec3();
                    cam.yaw += 0.004;
                }
            }
            st.set_camera(cam.pos);
            st.pump(&mut r, Duration::from_millis(2));
            if !freeze {
                let sun_h = settings.sky_light().2;
                let (month, hour) = (settings.month, settings.tod);
                settings.weather.update(1.0 / 60.0, month, hour, sun_h, cam.pos, cam.yaw);
            }
            if !hold {
                shelter.update(cam.pos, Some(Duration::from_micros(400)));
                r.write_shelter(&shelter.for_gpu());
            }
            if args.iter().any(|a| a == "--flash") {
                settings.weather.strike(cam.pos, cam.yaw);
            }
            hidden = visible(&cam, &settings, &st, &mut r, settings.occlusion, &mut draws);
            let p = make_params(&cam, &prev, history_cap(&settings, if hold { i.saturating_sub(moving - settle.min(moving)) } else { 0 }, false), time + if freeze { 0.0 } else { i as f32 / 60.0 }, &settings, &st, w, h, i, if hold { moving - settle.min(moving) } else { i }, 0, ui);
            r.write_rest_poses(&felled::rest_poses(cam.pos));
            r.trace_only(&p, &draws);
            r.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            if let Some(dir) = &dump
                && i + dump_last >= moving {
                    let file = std::fs::File::create(format!("{dir}/f{i:04}.png")).expect("create the frame's png");
                    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
                    enc.set_color(png::ColorType::Rgb);
                    enc.set_depth(png::BitDepth::Eight);
                    enc.write_header().unwrap().write_image_data(&r.read_image()).unwrap();
                }
            if let Some(ms) = r.gpu_ms() {
                for (a, b) in pass_ms.iter_mut().zip(ms) {
                    *a += b as f64 / moving as f64;
                }
            }
            prev = cam;
        }
        if r.gpu_ms().is_some() {
            println!("GPU ms per frame: mesh {:.2}, trace {:.2}, blur {:.2}, shade {:.2}, bloom {:.2}, display {:.2}", pass_ms[0], pass_ms[1], pass_ms[2], pass_ms[3], pass_ms[4], r.time_display(200));
        }
        if settings.occlusion {
            println!("occlusion: {hidden} chunks hidden, {} drawn, {:.2} M triangles", draws.len(), draws.iter().map(|d| d.index_count as f64 / 3e6).sum::<f64>());
        } else {
            println!("no occlusion: {} drawn, {:.2} M triangles", draws.len(), draws.iter().map(|d| d.index_count as f64 / 3e6).sum::<f64>());
        }
        println!("rendered {moving} moving frames at {w}x{h} in {:.2} s (denoiser {})", t0.elapsed().as_secs_f64(), if settings.denoise { "on" } else { "off" });
    } else {
        if args.iter().any(|a| a == "--flash") {
            settings.weather.strike(cam.pos, cam.yaw);
        }
        visible(&cam, &settings, &st, &mut r, false, &mut draws);
        println!("drawing {} chunk meshes, {:.2} M triangles", draws.len(), draws.iter().map(|d| d.index_count as f64 / 3e6).sum::<f64>());
        for i in 0..spp {
            let p = make_params(&cam, &cam, history_cap(&settings, i, i == 0), time, &settings, &st, w, h, i, 0, i, ui);
            r.write_rest_poses(&felled::rest_poses(cam.pos));
            r.trace_only(&p, &draws);
            if i % 4 == 3 {
                r.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            }
        }
        println!("traced {spp} spp at {w}x{h} in {:.2} s", t0.elapsed().as_secs_f64());
    }
    let pixels = r.read_image();
    let file = std::fs::File::create(out).expect("create png");
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&pixels).unwrap();
    println!("wrote {out}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> String {
        std::env::temp_dir().join(format!("voxel_test_{}_{name}", std::process::id())).to_str().unwrap().to_string()
    }

    #[test]
    fn edits_survive_a_save_and_load() {
        let ops = vec![
            Op { c: IVec3::new(-10700, 5731, 47412), r: 37.5, mat: terrain::AIR, shape: chunk::SPHERE },
            Op { c: IVec3::new(i32::MIN + 5, 0, i32::MAX - 5), r: 16.0, mat: terrain::BRICK, shape: chunk::BOX },
        ];
        let path = temp("roundtrip.bin");
        assert_eq!(save_ops(&ops, &path).unwrap(), 12 + 18 * 2);
        assert_eq!(load_ops(&path).unwrap(), ops);
        // Saving again replaces the file in one step and leaves nothing behind.
        save_ops(&ops[..1], &path).unwrap();
        assert_eq!(load_ops(&path).unwrap(), ops[..1]);
        assert!(!std::path::Path::new(&format!("{path}.tmp")).exists());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn damaged_saves_are_refused() {
        let good = Op { c: IVec3::new(1, 2, 3), r: 30.0, mat: terrain::AIR, shape: chunk::SPHERE };
        let path = temp("damaged.bin");
        save_ops(&[good], &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let write = |b: &[u8]| std::fs::write(&path, b).unwrap();

        write(&bytes[..bytes.len() - 3]); // cut short
        assert!(load_ops(&path).is_err());
        let mut b = bytes.clone();
        b[0] = b'X'; // not our file
        write(&b);
        assert!(load_ops(&path).is_err());
        let mut b = bytes.clone();
        b[4] ^= 1; // another terrain seed
        write(&b);
        assert!(load_ops(&path).is_err());
        let mut b = bytes.clone();
        b[24..28].copy_from_slice(&1e30f32.to_le_bytes()); // a planet-sized radius
        write(&b);
        assert!(load_ops(&path).is_err());
        let mut b = bytes.clone();
        b[24..28].copy_from_slice(&f32::NAN.to_le_bytes());
        write(&b);
        assert!(load_ops(&path).is_err());
        let mut b = bytes.clone();
        b[28] = 250; // no such material
        write(&b);
        assert!(load_ops(&path).is_err());
        write(&bytes);
        assert_eq!(load_ops(&path).unwrap(), vec![good]);
        std::fs::remove_file(&path).unwrap();
    }
}
