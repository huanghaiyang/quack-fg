// Per-pixel motion validity masks for forward mesh warping.
//
// For every pixel of frame A we check whether its forward flow f is trustworthy:
//   * finite and within max_flow
//   * forward-backward consistent: flow_b2a(p + f) ~= -f
//   * photometrically consistent: 3x3 patch SAD of luma_a vs. luma_b shifted by f <= patch_tol
// mask_a(p) = 1 when all hold. mask_b(p) is the symmetric check for frame B's
// backward flow g: flow_a2b(p + g) ~= -g and luma_b vs. luma_a shifted by g.
//
// Uniform: a = (dims.x, dims.y, 0, 0), b = (fb_abs, fb_rel, patch_tol, max_flow)
struct ValidateParams {
    a: vec4<i32>,
    b: vec4<f32>,
};

@group(0) @binding(0) var flow_a2b: texture_2d<f32>;
@group(0) @binding(1) var flow_b2a: texture_2d<f32>;
@group(0) @binding(2) var luma_a: texture_2d<f32>;
@group(0) @binding(3) var luma_b: texture_2d<f32>;
@group(0) @binding(4) var mask_a: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var mask_b: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var<uniform> params: ValidateParams;

fn la(p: vec2<i32>) -> f32 {
    return textureLoad(luma_a, p, 0).r;
}
fn lb(p: vec2<i32>) -> f32 {
    return textureLoad(luma_b, p, 0).r;
}
fn fa2b(p: vec2<i32>) -> vec2<i32> {
    let f = textureLoad(flow_a2b, p, 0).xy;
    return vec2<i32>(i32(round(f.x)), i32(round(f.y)));
}
fn fb2a(p: vec2<i32>) -> vec2<i32> {
    let g = textureLoad(flow_b2a, p, 0).xy;
    return vec2<i32>(i32(round(g.x)), i32(round(g.y)));
}

// Sum of absolute luminance differences over a 3x3 patch comparing A(q) with B(q + f).
// A patch test is far more selective than a single pixel: random/noisy background
// mismatches accumulate across 9 pixels, genuine matches stay close to zero.
fn patch_sad_a(p: vec2<i32>, f: vec2<i32>) -> f32 {
    var s = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = p + vec2<i32>(dx, dy);
            s += abs(la(q) - lb(q + f));
        }
    }
    return s;
}

fn patch_sad_b(p: vec2<i32>, g: vec2<i32>) -> f32 {
    var s = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = p + vec2<i32>(dx, dy);
            s += abs(lb(q) - la(q + g));
        }
    }
    return s;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = params.a.xy;
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let hi = dims - vec2<i32>(1, 1);
    let fb_abs = params.b.x;
    let fb_rel = params.b.y;
    let patch_tol = params.b.z;
    let max_flow = i32(params.b.w);

    // ---- A pixel p ----
    var va = 0.0;
    let f = fa2b(p);
    let pf = p + f;
    if (abs(f.x) <= max_flow && abs(f.y) <= max_flow && pf.x >= 0 && pf.y >= 0 && pf.x <= hi.x && pf.y <= hi.y) {
        let g = fb2a(pf);
        let fb_err = length(vec2<f32>(f + g));
        let flen = length(vec2<f32>(f));
        if (fb_err <= fb_abs + fb_rel * flen && patch_sad_a(p, f) <= patch_tol) {
            va = 1.0;
        }
    }

    // ---- B pixel p ----
    var vb = 0.0;
    let g = fb2a(p);
    let pg = p + g;
    if (abs(g.x) <= max_flow && abs(g.y) <= max_flow && pg.x >= 0 && pg.y >= 0 && pg.x <= hi.x && pg.y <= hi.y) {
        let f2 = fa2b(pg);
        let fb_err = length(vec2<f32>(g + f2));
        let glen = length(vec2<f32>(g));
        if (fb_err <= fb_abs + fb_rel * glen && patch_sad_b(p, g) <= patch_tol) {
            vb = 1.0;
        }
    }

    textureStore(mask_a, p, vec4<f32>(va, 0.0, 0.0, 0.0));
    textureStore(mask_b, p, vec4<f32>(vb, 0.0, 0.0, 0.0));
}