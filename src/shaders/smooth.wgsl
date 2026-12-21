// 3x3 component-wise median filter over the flow cell grid.
// a = (cells.x, cells.y, 0, 0)
struct SmoothParams {
    a: vec4<i32>,
};

@group(0) @binding(0) var in_flow: texture_2d<f32>;
@group(0) @binding(1) var out_flow: texture_storage_2d<rg32float, write>;
@group(0) @binding(2) var<uniform> params: SmoothParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cells = params.a.xy;
    let cell = vec2<i32>(gid.xy);
    if (cell.x >= cells.x || cell.y >= cells.y) {
        return;
    }
    let hi = cells - vec2<i32>(1, 1);

    var xs: array<f32, 9>;
    var ys: array<f32, 9>;
    var k = 0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = clamp(cell + vec2<i32>(dx, dy), vec2<i32>(0, 0), hi);
            let f = textureLoad(in_flow, q, 0).xy;
            xs[k] = f.x;
            ys[k] = f.y;
            k = k + 1;
        }
    }

    for (var i = 1; i < 9; i++) {
        let kx = xs[i];
        var j = i;
        loop {
            if (j <= 0) {
                break;
            }
            if (xs[j - 1] <= kx) {
                break;
            }
            xs[j] = xs[j - 1];
            j = j - 1;
        }
        xs[j] = kx;

        let ky = ys[i];
        j = i;
        loop {
            if (j <= 0) {
                break;
            }
            if (ys[j - 1] <= ky) {
                break;
            }
            ys[j] = ys[j - 1];
            j = j - 1;
        }
        ys[j] = ky;
    }

    textureStore(out_flow, cell, vec4<f32>(xs[4], ys[4], 0.0, 0.0));
}