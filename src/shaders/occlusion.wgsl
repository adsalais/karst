// Occlusion culling, GPU side (see occlusion.rs): for each tile of 16x16
// pixels, how far along the view the farthest thing in it is. Sky is
// infinitely far.

struct View {
    fwd: vec4<f32>,
    dims: vec4<u32>,   // tiles across, tiles down, picture width, picture height
};

@group(0) @binding(0) var gpos: texture_2d<f32>;   // camera-relative position (cm), w < 0 = sky
@group(0) @binding(1) var<uniform> view: View;
@group(0) @binding(2) var<storage, read_write> tiles: array<f32>;

@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= view.dims.x || gid.y >= view.dims.y) {
        return;
    }
    var far = 0.0;
    for (var y = 0u; y < 16u; y++) {
        for (var x = 0u; x < 16u; x++) {
            let p = min(gid.xy * 16u + vec2<u32>(x, y), view.dims.zw - vec2<u32>(1u));
            let g = textureLoad(gpos, vec2<i32>(p), 0);
            far = max(far, select(dot(g.xyz, view.fwd.xyz), 1e30, g.w < 0.0));
        }
    }
    tiles[gid.y * view.dims.x + gid.x] = far;
}
