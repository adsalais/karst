// --------------------------------------------------------------- bloom ---
// Glow around very bright light (the sun, the lamp, glints), as in
// a real lens. Done properly so the glow is smooth and round:
//   bloom_down  keep only the light above a threshold, at quarter resolution
//   bloom_h/v   blur it with a wide bell-shaped (Gaussian) kernel, twice
// The display pass adds the result back. Stored after the readout text in
// the work buffer: two sections of quarter-resolution pixels.

// ------------------------------------------------------- auto-exposure ---
// Like an eye or a camera: the exposure follows how bright the view is, so a
// room lit by its windows or a moonlit night is not just black, and stepping
// out into the sun is not just white. It only goes part of the way (night
// stays darker than day) and it takes a moment, quicker toward dark-adapted
// than a real eye but slow enough not to pump.
const METER_KEY: f32 = 0.30;        // average brightness at which the exposure is left alone, by night
const METER_KEY_DAY: f32 = 0.20;    // and by day: a sunlit meadow is bright already, and at 0.30 it was pushed toward white
const METER_STRENGTH: f32 = 0.4;    // 0 = fixed exposure, 1 = every view ends up equally bright
const METER_MIN: f32 = 0.5;
const METER_MAX: f32 = 4.0;

// Runs once per frame (only the first thread does anything): measures the
// finished picture on a coarse grid and eases the exposure toward its goal.
@compute @workgroup_size(8, 8)
fn meter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u || gid.y != 0u) {
        return;
    }
    let cell = exposure_cell();
    if (!feat(F_AUTO_EXPOSURE)) {
        work[cell] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        return;
    }
    // Average of the logarithm: a few very bright pixels (the sun) then
    // count for little, as they do for the eye.
    var sum = 0.0;
    for (var j = 0u; j < 9u; j++) {
        for (var k = 0u; k < 16u; k++) {
            let p = vec2<u32>((2u * k + 1u) * params.width / 32u, (2u * j + 1u) * params.height / 18u);
            sum += log(max(lum(work[image_base(0u) + p.y * params.width + p.x].rgb), 1e-4));
        }
    }
    let key = mix(METER_KEY, METER_KEY_DAY, smoothstep(-0.05, 0.3, params.misc.z));
    let goal = clamp(pow(key / exp(sum / 144.0), METER_STRENGTH), METER_MIN, METER_MAX);
    let old = work[cell];
    if (params.wx5.w > 0.0 && old.y > 0.5) {
        return;   // lightning: the eye does not adapt to a flash (it would leave the picture dark after it)
    }
    var e = goal;
    if (old.y > 0.5) {
        // Getting used to the dark takes longer than to the light. But only
        // for a real change of light (out of the sun into a room, a factor
        // of two or more): small changes, such as the view filling with
        // leaves as one walks in under a tree, are followed at once. At the
        // slow rate the exposure lagged behind them, and the picture
        // brightened for a second after one stopped. Walking in under a
        // broadleaf at 5 cm a frame, the difference between the picture
        // walking and 300 frames after stopping (mean over 50 px, of 255)
        // went from 3.16 to 1.75 (2.1 cm a frame: 1.46 to 1.32); the
        // brightness pumps by 0.12 of a level from frame to frame while
        // walking, instead of 0.04.
        let slow = select(0.025, 0.06, goal < old.x);
        e = mix(old.x, goal, mix(0.15, slow, smoothstep(0.2, 0.7, abs(log(goal / old.x)))));
    }
    work[cell] = vec4<f32>(e, 1.0, 0.0, 0.0);
}

fn bloom_dims() -> vec2<u32> {
    return vec2<u32>((params.width + 3u) / 4u, (params.height + 3u) / 4u);
}

fn bloom_base() -> u32 {
    return 3u * params.width * params.height + 55u;
}

@compute @workgroup_size(8, 8)
fn bloom_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bd = bloom_dims();
    if (gid.x >= bd.x || gid.y >= bd.y) {
        return;
    }
    var sum = vec3<f32>(0.0);
    for (var k = 0u; k < 16u; k++) {
        let p = min(gid.xy * 4u + vec2<u32>(k & 3u, k >> 2u), vec2<u32>(params.width - 1u, params.height - 1u));
        let a = work[image_base(0u) + p.y * params.width + p.x];
        let c = a.rgb / max(a.w, 1.0) * params.exposure * work[exposure_cell()].x;
        // Only what is brighter than white glows; one extreme pixel can't flood the screen.
        sum += min(max(c - vec3<f32>(1.3), vec3<f32>(0.0)), vec3<f32>(24.0));
    }
    work[bloom_base() + gid.y * bd.x + gid.x] = vec4<f32>(sum / 16.0, 1.0);
}

fn bloom_blur(px: vec2<u32>, dir: vec2<i32>, from_b: bool) {
    let bd = bloom_dims();
    if (px.x >= bd.x || px.y >= bd.y) {
        return;
    }
    let base = bloom_base();
    let n = bd.x * bd.y;
    let src = base + select(0u, n, from_b);
    let dst = base + select(n, 0u, from_b);
    var sum = vec3<f32>(0.0);
    var ws = 0.0;
    for (var k = -9; k <= 9; k++) {
        let q = clamp(vec2<i32>(px) + dir * k, vec2<i32>(0), vec2<i32>(bd) - 1);
        let w = exp(-f32(k * k) / 32.0);     // bell curve, about 16 screen pixels wide
        sum += work[src + u32(q.y) * bd.x + u32(q.x)].rgb * w;
        ws += w;
    }
    work[dst + px.y * bd.x + px.x] = vec4<f32>(sum / ws, 1.0);
}

@compute @workgroup_size(8, 8)
fn bloom_h(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_blur(gid.xy, vec2<i32>(1, 0), false); }
@compute @workgroup_size(8, 8)
fn bloom_v(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_blur(gid.xy, vec2<i32>(0, 1), true); }
