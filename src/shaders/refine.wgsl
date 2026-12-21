// Per-pixel flow refinement.
//
// Takes the smoothed 8x8 block flow and refines it to a dense full-resolution
// flow field: each pixel searches its 3x3 integer neighbourhood around the
// block's displacement using a 3x3 window SAD. This snaps flow boundaries to
// real object edges instead of 8x8 block edges.
//
// a = (dims.x, dims.y, cells.x, cells.y)
struct RefineParams {
    a: vec4<i32>,
};

@group(0) @binding(0) var luma_a: texture_2d<f32>;
@group(0) @binding(1) var luma_b: texture_2d<f32>;
@group(0) @binding(2) var block_flow: texture_2d<f32>;
@group(0) @binding(3) var out_flow: texture_storage_2d<rg32float, write>;
@group(0) @binding(4) var<uniform> params: RefineParams;

fn luma_at(tex: texture_2d<f32>, p: vec2<i32>) -> f32 {
    let hi = params.a.xy - vec2<i32>(1, 1);
    let q = clamp(p, vec2<i32>(0, 0), hi);
    return textureLoad(tex, q, 0).r;
}

// 3x3 window SAD around pixel p with displacement d
fn window_sad(p: vec2<i32>, d: vec2<i32>) -> f32 {
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = p + vec2<i32>(dx, dy);
            sum += abs(luma_at(luma_a, q) - luma_at(luma_b, q + d));
        }
    }
    return sum;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = params.a.xy;
    let px = vec2<i32>(gid.xy);
    if (px.x >= dims.x || px.y >= dims.y) {
        return;
    }
    let cells = params.a.zw;
    let cell = clamp(px / 8, vec2<i32>(0, 0), cells - vec2<i32>(1, 1));
    let pf = textureLoad(block_flow, cell, 0).xy;
    let base = vec2<i32>(i32(round(pf.x)), i32(round(pf.y)));

    var best = base;
    var best_cost = window_sad(px, base);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let d = base + vec2<i32>(dx, dy);
            let cost = window_sad(px, d) + 0.002 * f32(abs(dx) + abs(dy));
            if (cost < best_cost) {
                best_cost = cost;
                best = d;
            }
        }
    }
    textureStore(out_flow, px, vec4<f32>(vec2<f32>(best), 0.0, 0.0));
}