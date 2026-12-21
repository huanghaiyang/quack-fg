// Resolve pass: turn the additive splat accumulation buffer into the final
// interpolated frame.
//
//   * coverage > 0 : normalize by accumulated weight -> (t * warpA + (1-t) * warpB)
//   * hole         : no valid splat reached this pixel (disocclusion, failed
//                    motion). Choose the frame where the pixel is NOT part of
//                    moving content (the background that is being uncovered or
//                    not yet covered):
//                      A moving here, B static -> take B(p)
//                      B moving here, A static -> take A(p)
//                      neither moving, A ~= B   -> cross-fade
//                      otherwise                -> nearest real frame endpoint
//                    "A/B moving here" = this pixel's own motion mask is valid, or
//                    valid *moving* pixels of that frame exist within 4 px (the
//                    interior of a moving object is always valid even where its
//                    boundary pixels failed the strict mask).
//
// Uniform: a = (dims.x, dims.y, 0, 0), b = (t, 0, 0, 0), c = (mode, 0, 0, 0)
//          mode: 0 flow, 1 blend, 2 copy A, 3 copy B
struct ResolveParams {
    a: vec4<i32>,
    b: vec4<f32>,
    c: vec4<u32>,
};

@group(0) @binding(0) var accum: texture_2d<f32>;
@group(0) @binding(1) var tex_a: texture_2d<f32>;
@group(0) @binding(2) var tex_b: texture_2d<f32>;
@group(0) @binding(3) var flow_fwd: texture_2d<f32>;
@group(0) @binding(4) var flow_bwd: texture_2d<f32>;
@group(0) @binding(5) var mask_a: texture_2d<f32>;
@group(0) @binding(6) var mask_b: texture_2d<f32>;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var<uniform> params: ResolveParams;

fn luma_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

/// True when a valid (mask > 0.5) pixel with significant motion exists within 4 px of p.
fn has_moving_near(mask: texture_2d<f32>, flow: texture_2d<f32>, p: vec2<i32>, hi: vec2<i32>) -> bool {
    for (var dy = -4; dy <= 4; dy++) {
        for (var dx = -4; dx <= 4; dx++) {
            let q = clamp(p + vec2<i32>(dx, dy), vec2<i32>(0, 0), hi);
            if (textureLoad(mask, q, 0).r > 0.5 && length(textureLoad(flow, q, 0).xy) > 1.5) {
                return true;
            }
        }
    }
    return false;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = params.a.xy;
    let px = vec2<i32>(gid.xy);
    if (px.x >= dims.x || px.y >= dims.y) {
        return;
    }
    let hi = dims - vec2<i32>(1, 1);
    let a0 = textureLoad(tex_a, px, 0).rgb;
    let b0 = textureLoad(tex_b, px, 0).rgb;
    let mode = params.c.x;
    let t = params.b.x;

    if (mode == 2u || (mode == 0u && t <= 0.0)) {
        textureStore(out_tex, px, vec4<f32>(a0, 1.0));
        return;
    }
    if (mode == 3u || (mode == 0u && t >= 1.0)) {
        textureStore(out_tex, px, vec4<f32>(b0, 1.0));
        return;
    }
    if (mode == 1u) {
        textureStore(out_tex, px, vec4<f32>(mix(a0, b0, t), 1.0));
        return;
    }

    let acc = textureLoad(accum, px, 0);
    if (acc.a > 0.002) {
        textureStore(out_tex, px, vec4<f32>(acc.rgb / acc.a, 1.0));
        return;
    }

    // ---- hole fallback ----
    let moving_a = has_moving_near(mask_a, flow_fwd, px, hi);
    let moving_b = has_moving_near(mask_b, flow_bwd, px, hi);

    var out: vec3<f32>;
    if (moving_a && !moving_b) {
        out = b0;
    } else if (moving_b && !moving_a) {
        out = a0;
    } else if (abs(luma_of(a0) - luma_of(b0)) < 0.06) {
        out = mix(a0, b0, t);
    } else {
        out = select(a0, b0, t >= 0.5);
    }
    textureStore(out_tex, px, vec4<f32>(out, 1.0));
}