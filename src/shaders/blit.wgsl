// Fullscreen-triangle blit to the swapchain with optional lite sharpening.
// a = (sharpen_strength, texel_x, texel_y, unused)
struct BlitParams {
    a: vec4<f32>,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: BlitParams;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) idx: u32) -> VsOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = corners[idx];
    var o: VsOut;
    o.clip = vec4<f32>(p, 0.0, 1.0);
    o.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src, samp, in.uv);
    let k = params.a.x;
    if (k <= 0.0) {
        return vec4<f32>(c.rgb, 1.0);
    }
    let dx = vec2<f32>(params.a.y, 0.0);
    let dy = vec2<f32>(0.0, params.a.z);
    let l = textureSample(src, samp, in.uv - dx).rgb;
    let r = textureSample(src, samp, in.uv + dx).rgb;
    let u = textureSample(src, samp, in.uv - dy).rgb;
    let d = textureSample(src, samp, in.uv + dy).rgb;
    let blur = (l + r + u + d) * 0.25;
    let sharp = clamp(c.rgb + (c.rgb - blur) * k, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(sharp, 1.0);
}