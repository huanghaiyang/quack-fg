// 2x2 box downsample of a luminance (R32Float) texture.
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(dst));
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let sd = vec2<i32>(textureDimensions(src));
    let hi = sd - vec2<i32>(1, 1);
    let base = p * 2;
    var sum = 0.0;
    for (var dy = 0; dy < 2; dy++) {
        for (var dx = 0; dx < 2; dx++) {
            let q = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0, 0), hi);
            sum += textureLoad(src, q, 0).r;
        }
    }
    textureStore(dst, p, vec4<f32>(sum * 0.25, 0.0, 0.0, 0.0));
}