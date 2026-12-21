// Color (BGRA8/RGBA8) -> luminance (R32Float) at full resolution.
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(dst));
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let c = textureLoad(src, p, 0).rgb;
    let y = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    textureStore(dst, p, vec4<f32>(y, 0.0, 0.0, 0.0));
}