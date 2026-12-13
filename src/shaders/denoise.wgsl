// ------------------------------------------- pass 2: edge-aware blur ---

fn lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.3, 0.6, 0.1));
}

fn filt_read(pass_id: u32, j: u32) -> vec4<f32> {
    let n = params.width * params.height;
    if (pass_id == 0u) { return hist_cur[j * HS]; }
    if (pass_id == 2u) { return work[n + j]; }
    return work[j];
}

// How much of the snow gets to this lighting pixel, smoothed over the 7 x 7
// round it on the same surface, into its history's .z (.w = 1 says it is
// there). Its own (.x) is the average of its last rays up into the weather,
// each all or nothing: under a tree that wobbles by a tenth from one
// lighting pixel to the next, and the snow's edge is where it crosses a
// threshold, so without this the edge was decided pixel by pixel: grain
// standing still, a smear moving, a flicker always. (Done for each screen
// pixel in composite, it took 1.0 ms more of the shading pass on a snowy
// view; here a quarter as many pixels ask.) Only under cover: in the open
// every ray finds the sky, and there is nothing to smooth.
fn open_prefilter(px: vec2<u32>, i: u32, g1: vec4<f32>) {
    let o = hist_cur[i * HS + 5u];
    if (g1.w <= 0.0 || o.x >= 0.9 || snow_depth(g1.y - params.sun_dir.w) <= 0.0) {
        return;
    }
    let ld = light_dims();
    let n = hist_cur[i * HS + 2u].xyz;
    var sum = 0.0;
    var ws = 0.0;
    for (var k = 0; k < 49; k++) {
        let q = vec2<i32>(px) + vec2<i32>(k % 7, k / 7) - 3;
        if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(ld))) {
            continue;
        }
        let j = u32(q.y) * ld.x + u32(q.x);
        let t1 = hist_cur[j * HS + 1u];
        // Only on the same surface: not the trunk's, nor the ground beyond a
        // ledge, which stand off this one's plane. (Not weighed by how alike
        // the normals are, as the light is: the 1 cm relief would make the
        // weights differ from pixel to pixel.)
        if (t1.w <= 0.0 || abs(dot(n, t1.xyz - g1.xyz)) > 0.03 * g1.w + 6.0) {
            continue;
        }
        let d = 1.0 - length(vec2<f32>(q - vec2<i32>(px))) / 3.6;
        sum += hist_cur[j * HS + 5u].x * d * d;
        ws += d * d;
    }
    hist_cur[i * HS + 5u].z = sum / ws;
    hist_cur[i * HS + 5u].w = 1.0;
}

// One "a-trous" iteration: a 3x3 blur whose taps are `stride` pixels apart.
// A tap only counts if it lies on the same surface (plane and facing) and has
// similar brightness and shadowing. Pixels with a long history are barely
// blurred at all.
fn atrous(px: vec2<u32>, stride: i32, pass_id: u32) {
    let ld = light_dims();
    if (px.x >= ld.x || px.y >= ld.y) {
        return;
    }
    let n_px = params.width * params.height;
    let i = px.y * ld.x + px.x;
    let c = filt_read(pass_id, i);
    let g1 = hist_cur[i * HS + 1u];
    if (pass_id == 0u) {
        open_prefilter(px, i, g1);
    }
    var out = c;
    if (g1.w > 0.0 && params.cam_delta.w > 0.0) {
        let g2c = hist_cur[i * HS + 2u];
        let n = g2c.xyz;
        let mc = u32(g2c.w) & 0xffu;
        let slack = select(0.0, 12.0, mc == 10u || mc == 1u);   // blades and the grass under them share light
        let count = hist_cur[i * HS + 3u].x;
        let strength = clamp(12.0 / count, 0.0, 1.0);
        let sigma_l = 0.25 + 4.0 / sqrt(count);
        // Sun shadow is nearly noise-free (only its soft edge is grainy), so
        // taps on the other side of a shadow edge are refused almost at once.
        // A loose limit here blurred shadows 20 pixels wide whenever the
        // camera moved, which made them look pale until you stood still.
        let sigma_v = 0.07 + 0.5 / sqrt(count);
        let lc = lum(c.rgb);
        var sum = c;
        var ws = 1.0;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let p = vec2<i32>(px) + vec2<i32>(dx, dy) * stride;
                if ((dx == 0 && dy == 0) || p.x < 0 || p.y < 0 || p.x >= i32(ld.x) || p.y >= i32(ld.y)) {
                    continue;
                }
                let j = u32(p.y) * ld.x + u32(p.x);
                let t1 = hist_cur[j * HS + 1u];
                if (t1.w <= 0.0) {
                    continue;
                }
                let v = filt_read(pass_id, j);
                let wn = pow(max(dot(n, hist_cur[j * HS + 2u].xyz), 0.0), 32.0);
                let wz = exp(-abs(dot(n, t1.xyz - g1.xyz)) / (0.005 * g1.w + 1.0 + slack));
                let wl = exp(-abs(lum(v.rgb) - lc) / sigma_l - abs(v.w - c.w) / sigma_v);
                let w = select(0.25, 0.5, dx == 0 || dy == 0) * wn * wz * wl * strength;
                sum += v * w;
                ws += w;
            }
        }
        out = sum / ws;
    }
    if (pass_id == 0u || pass_id == 2u) {
        work[i] = out;
    } else {
        work[n_px + i] = out;
    }
}

@compute @workgroup_size(8, 8)
fn atrous0(@builtin(global_invocation_id) gid: vec3<u32>) { atrous(gid.xy, 1, 0u); }
@compute @workgroup_size(8, 8)
fn atrous1(@builtin(global_invocation_id) gid: vec3<u32>) { atrous(gid.xy, 2, 1u); }
@compute @workgroup_size(8, 8)
fn atrous2(@builtin(global_invocation_id) gid: vec3<u32>) { atrous(gid.xy, 4, 2u); }
@compute @workgroup_size(8, 8)
fn atrous3(@builtin(global_invocation_id) gid: vec3<u32>) { atrous(gid.xy, 8, 3u); }
