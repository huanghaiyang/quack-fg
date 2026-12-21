// Forward per-pixel splat ("scatter") into the accumulation buffer.
//
// Every pixel of the source frame is drawn as one point at its future position
//   dest = src + 0.5 + s * flow(src)
// (pixel-edge coordinates), so content moves *forward* in time. Each source
// pixel is moved independently, which keeps moving objects exactly shaped and
// avoids stretched mesh triangles at motion boundaries.
//
// Vertex   : one point per source pixel, displaced by its dense flow.
// Fragment : discards pixels whose motion was rejected by validate.wgsl and
//            emits premultiplied (color * weight, weight) with additive blend.
//
// Two passes add into the same target (A with s = t, weight = t; B with
// s = 1 - t, weight = 1 - t). resolve.wgsl normalizes by the accumulated weight,
// which yields the exact t / (1 - t) cross-fade where both frames cover a pixel
// and a single-frame result where only one does.
//
// Uniform: a = (s, weight, width, height)
struct SplatParams {
    a: vec4<f32>,
};

@group(0) @binding(0) var flow_tex: texture_2d<f32>;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var mask_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> params: SplatParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) src: vec2<i32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VsOut {
    let w = u32(params.a.z);
    let h = u32(params.a.w);
    let q = vec2<i32>(i32(vid % w), i32(vid / w));
    let f = textureLoad(flow_tex, q, 0).xy;
    let src = vec2<f32>(q) + vec2<f32>(0.5, 0.5);
    let dest = src + f * params.a.x;

    var o: VsOut;
    o.pos = vec4<f32>(
        dest.x / params.a.z * 2.0 - 1.0,
        1.0 - dest.y / params.a.w * 2.0,
        0.0,
        1.0,
    );
    o.src = q;
    return o;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    if (textureLoad(mask_tex, in.src, 0).r < 0.5) {
        discard;
    }
    let col = textureLoad(color_tex, in.src, 0).rgb;
    let w = params.a.y;
    return vec4<f32>(col * w, w);
}