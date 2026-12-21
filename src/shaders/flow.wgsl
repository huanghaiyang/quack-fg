// Hierarchical block-matching motion estimation.
// One invocation per 8x8 block "cell". Every cell gets an integer displacement
// in *source level pixels*; it is scaled on output so the stored flow is always
// in full-resolution pixels.
//
// Uniform layout (vec4 packed to keep alignment trivial):
//   a = (dims.x, dims.y, search_radius, mode)   mode: 0 = full search around 0, 1 = refine around predictor
//   b = (prev_cells.x, prev_cells.y, cells.x, cells.y)
//   c = (pred_div, out_scale, 0, 0)
struct FlowParams {
    a: vec4<i32>,
    b: vec4<i32>,
    c: vec4<f32>,
};

@group(0) @binding(0) var luma_a: texture_2d<f32>;
@group(0) @binding(1) var luma_b: texture_2d<f32>;
@group(0) @binding(2) var prev_flow: texture_2d<f32>;
@group(0) @binding(3) var out_flow: texture_storage_2d<rg32float, write>;
@group(0) @binding(4) var<uniform> params: FlowParams;

fn luma_at(tex: texture_2d<f32>, p: vec2<i32>) -> f32 {
    let hi = params.a.xy - vec2<i32>(1, 1);
    let q = clamp(p, vec2<i32>(0, 0), hi);
    return textureLoad(tex, q, 0).r;
}

fn block_sad(origin: vec2<i32>, disp: vec2<i32>) -> f32 {
    var sum = 0.0;
    for (var y = 0; y < 8; y++) {
        for (var x = 0; x < 8; x++) {
            let p = origin + vec2<i32>(x, y);
            sum += abs(luma_at(luma_a, p) - luma_at(luma_b, p + disp));
        }
    }
    return sum;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cells = params.b.zw;
    let cell = vec2<i32>(gid.xy);
    if (cell.x >= cells.x || cell.y >= cells.y) {
        return;
    }

    let origin = cell * 8;
    let radius = params.a.z;
    let mode = params.a.w;

    var center = vec2<i32>(0, 0);
    if (mode != 0) {
        let prev_cells = params.b.xy;
        let pc = clamp(cell / 2, vec2<i32>(0, 0), prev_cells - vec2<i32>(1, 1));
        let pf = textureLoad(prev_flow, pc, 0).xy;
        center = vec2<i32>(i32(round(pf.x / params.c.x)), i32(round(pf.y / params.c.x)));
    }

    var best = center;
    var best_cost = 1.0e30;
    for (var dy = -radius; dy <= radius; dy += 1) {
        for (var dx = -radius; dx <= radius; dx += 1) {
            let d = center + vec2<i32>(dx, dy);
            // SAD over the 8x8 block plus a tiny penalty for leaving the predictor
            let cost = block_sad(origin, d) + 0.004 * f32(abs(dx) + abs(dy));
            if (cost < best_cost) {
                best_cost = cost;
                best = d;
            }
        }
    }

    let outv = vec2<f32>(best) * params.c.y;
    textureStore(out_flow, cell, vec4<f32>(outv, 0.0, 0.0));
}