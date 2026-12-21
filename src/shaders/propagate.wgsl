// Per-pixel flow propagation (consensus PatchMatch-style refinement).
//
// Starting from the per-pixel flow produced by refine.wgsl, each pixel tries its
// own displacement plus the displacements of its 8 neighbours. Every candidate
// is scored by a 5-tap luminance cross SAD. Among candidates that fit equally
// well (many motions fit perfectly inside flat-coloured regions and along
// straight edges), the one with the most supporters among the 9 candidates wins,
// which propagates the dominant, edge-anchored motion into flat areas instead of
// letting flows slide arbitrarily. Running several passes grows accurate object
// flow right up to object boundaries where the 8x8 block flow is unreliable.
//
// Uniform: a = (dims.x, dims.y, 0, 0)
struct PropParams {
    a: vec4<i32>,
};

@group(0) @binding(0) var luma_a: texture_2d<f32>;
@group(0) @binding(1) var luma_b: texture_2d<f32>;
@group(0) @binding(2) var flow_in: texture_2d<f32>;
@group(0) @binding(3) var flow_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(4) var<uniform> params: PropParams;

fn la(p: vec2<i32>) -> f32 {
    let hi = params.a.xy - vec2<i32>(1, 1);
    return textureLoad(luma_a, clamp(p, vec2<i32>(0, 0), hi), 0).r;
}
fn lb(p: vec2<i32>) -> f32 {
    let hi = params.a.xy - vec2<i32>(1, 1);
    return textureLoad(luma_b, clamp(p, vec2<i32>(0, 0), hi), 0).r;
}
fn disp(p: vec2<i32>) -> vec2<i32> {
    let hi = params.a.xy - vec2<i32>(1, 1);
    let f = textureLoad(flow_in, clamp(p, vec2<i32>(0, 0), hi), 0).xy;
    return vec2<i32>(i32(round(f.x)), i32(round(f.y)));
}

fn diff_at(q: vec2<i32>, d: vec2<i32>) -> f32 {
    return abs(la(q) - lb(q + d));
}

// 5-tap cross around p: centre + 4-neighbours.
fn patch_cost(p: vec2<i32>, d: vec2<i32>) -> f32 {
    return diff_at(p, d)
        + diff_at(p + vec2<i32>(-1, 0), d)
        + diff_at(p + vec2<i32>(1, 0), d)
        + diff_at(p + vec2<i32>(0, -1), d)
        + diff_at(p + vec2<i32>(0, 1), d);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = params.a.xy;
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let nbr = array<vec2<i32>, 9>(
        vec2<i32>(0, 0),
        vec2<i32>(-1, -1), vec2<i32>(0, -1), vec2<i32>(1, -1),
        vec2<i32>(-1, 0), vec2<i32>(1, 0),
        vec2<i32>(-1, 1), vec2<i32>(0, 1), vec2<i32>(1, 1),
    );
    var cand: array<vec2<i32>, 9>;
    var cost: array<f32, 9>;
    for (var i = 0; i < 9; i++) {
        cand[i] = disp(p + nbr[i]);
    }
    for (var i = 0; i < 9; i++) {
        var dup = -1;
        for (var j = 0; j < i; j++) {
            if (cand[j].x == cand[i].x && cand[j].y == cand[i].y) {
                dup = j;
            }
        }
        if (dup >= 0) {
            cost[i] = cost[dup];
        } else {
            cost[i] = patch_cost(p, cand[i]);
        }
    }
    var best_cost = 1.0e30;
    for (var i = 0; i < 9; i++) {
        best_cost = min(best_cost, cost[i]);
    }
    var best = cand[0];
    var best_support = 0;
    for (var i = 0; i < 9; i++) {
        if (cost[i] <= best_cost + 0.001) {
            var sup = 0;
            for (var j = 0; j < 9; j++) {
                if (cand[j].x == cand[i].x && cand[j].y == cand[i].y) {
                    sup += 1;
                }
            }
            if (sup > best_support) {
                best_support = sup;
                best = cand[i];
            }
        }
    }
    textureStore(flow_out, p, vec4<f32>(vec2<f32>(best), 0.0, 0.0));
}