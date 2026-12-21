//! GPU self-test and benchmark on synthetic frames (no window / capture needed).

use std::time::Instant;

use anyhow::{anyhow, bail, Result};

use crate::gpu::frame_gen::{FrameGen, InterpMode};
use crate::gpu::{self, Gpu};

fn readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
    bpp: u32,
) -> Result<Vec<u8>> {
    let bytes_per_row = (w * bpp).div_ceil(256) * 256;
    let size = (bytes_per_row * h) as u64;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow!("device.poll failed: {e}"))?;
    rx.recv()
        .map_err(|_| anyhow!("map callback dropped"))?
        .map_err(|e| anyhow!("buffer map failed: {e}"))?;
    let mapped = slice.get_mapped_range().map_err(|e| anyhow!("mapped range: {e}"))?;
    let row_bytes = (w * bpp) as usize;
    let mut out = vec![0u8; row_bytes * h as usize];
    for y in 0..h as usize {
        let src = &mapped[y * bytes_per_row as usize..y * bytes_per_row as usize + row_bytes];
        out[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src);
    }
    drop(mapped);
    buf.unmap();
    Ok(out)
}

fn luma(r: u8, g: u8, b: u8) -> f32 {
    0.2126 * r as f32 / 255.0 + 0.7152 * g as f32 / 255.0 + 0.0722 * b as f32 / 255.0
}

/// Decode an IEEE 754 binary16 value to f32.
fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            0.0
        } else {
            (frac as f32) * 2.0f32.powi(-24)
        }
    } else if exp == 31 {
        if frac == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + frac as f32 / 1024.0) * 2.0f32.powi(exp as i32 - 15)
    };
    if sign == 1 { -out } else { out }
}

/// Centroid (and pixel count) of pixels brighter than `thresh`.
fn bright_centroid(rgba: &[u8], w: u32, h: u32, thresh: f32) -> (f64, f64, u64) {
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut n = 0u64;
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            if luma(rgba[i], rgba[i + 1], rgba[i + 2]) > thresh {
                sx += x as f64 + 0.5;
                sy += y as f64 + 0.5;
                n += 1;
            }
        }
    }
    if n == 0 {
        (0.0, 0.0, 0)
    } else {
        (sx / n as f64, sy / n as f64, n)
    }
}

fn pixel_rgba(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
    let i = ((y * w + x) * 4) as usize;
    [buf[i], buf[i + 1], buf[i + 2]]
}

fn hash_u8(x: u32, y: u32) -> u8 {
    let mut v = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA6B);
    v ^= v >> 13;
    v = v.wrapping_mul(0xC2B2_AE35);
    ((v >> 24) & 0xFF) as u8
}

/// Synthetic 320x240 test scene: textured dark background, one static cyan
/// square, and one bright orange square that moves between variants 0 and 1.
fn synth_frame(w: u32, h: u32, variant: u32) -> Vec<u8> {
    let (sx, sy): (i32, i32) = match variant {
        0 => (80, 100),
        1 => (128, 76),
        _ => (-1000, -1000),
    };
    synth_with_square(w, h, sx, sy)
}

fn synth_mid(w: u32, h: u32, sx: i32, sy: i32) -> Vec<u8> {
    synth_with_square(w, h, sx, sy)
}

fn synth_with_square(w: u32, h: u32, sx: i32, sy: i32) -> Vec<u8> {
    let mut img = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let xi = x as i32;
            let yi = y as i32;
            let checker = ((x / 8 + y / 8) % 2) as u8;
            let noise = hash_u8(x, y) / 8;
            let base = 24u8
                .saturating_add(checker * 14)
                .saturating_add(noise)
                .saturating_add(((x + y) % 32) as u8 / 2);
            let (mut r, mut g, mut b) = (base, base, base.saturating_add(12));

            // static cyan square
            if (220..268).contains(&x) && (140..188).contains(&y) {
                r = 16;
                g = 170;
                b = 170;
            }
            // moving orange square (40x40) with a bright border
            if xi >= sx && xi < sx + 40 && yi >= sy && yi < sy + 40 {
                let edge = (xi - sx) < 3 || (sx + 40 - xi) <= 3 || (yi - sy) < 3 || (sy + 40 - yi) <= 3;
                if edge {
                    r = 255;
                    g = 255;
                    b = 220;
                } else {
                    r = 255;
                    g = 190;
                    b = 40;
                }
            }
            let i = ((y * w + x) * 4) as usize;
            img[i] = r;
            img[i + 1] = g;
            img[i + 2] = b;
            img[i + 3] = 255;
        }
    }
    img
}

pub fn run_selftest(gpu_filter: Option<&str>) -> Result<()> {
    let instance = gpu::create_instance();
    let gpu: Gpu = gpu::init_gpu(&instance, None, gpu_filter)?;
    println!("adapter : {}", gpu.info.name);
    println!("backend : {:?}", gpu.info.backend);
    println!();

    let (w, h) = (320u32, 240u32);
    let a = synth_frame(w, h, 0);
    let b = synth_frame(w, h, 1);
    let no_square = synth_frame(w, h, 2);
    let mut failures = 0u32;

    // ================= Test 1: moving square, flow interpolation at t = 0.5 =================
    {
        let fg = FrameGen::new(&gpu, w, h, wgpu::TextureFormat::Rgba8Unorm);
        fg.upload(0, &a);
        fg.upload(1, &b);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        fg.record_flow(&mut enc, 0);
        fg.record_interp(&mut enc, 0, 0.5, InterpMode::Flow);
        gpu.queue.submit(Some(enc.finish()));
        let out = readback(&gpu.device, &gpu.queue, fg.out_texture(), w, h, 4)?;

        let (ax, ay, an) = bright_centroid(&a, w, h, 0.72);
        let (bx, by, bn) = bright_centroid(&b, w, h, 0.72);
        let (ix, iy, inn) = bright_centroid(&out, w, h, 0.72);
        let ex = (ax + bx) * 0.5;
        let ey = (ay + by) * 0.5;
        let err = ((ix - ex).powi(2) + (iy - ey).powi(2)).sqrt();
        let ok = err < 2.0 && inn > an / 2 && ax > 0.0 && bx > 0.0;
        println!(
            "[1] moving square interpolation @ t=0.5 : {}",
            if ok { "PASS" } else { "FAIL" }
        );
        println!(
            "    centroid A=({ax:.2},{ay:.2}) B=({bx:.2},{by:.2}) interp=({ix:.2},{iy:.2}) expected=({ex:.2},{ey:.2}) err={err:.3}px pixels={an}/{bn}/{inn}"
        );
        if !ok || std::env::var("QUACK_DIAG").is_ok() {
            failures += if ok { 0 } else { 1 };
            // diagnostics: compare against the ideal intermediate frame (square at the midpoint)
            let ideal = synth_mid(w, h, 104, 88);
            let mut bad = 0u32;
            let mut first_bad = Vec::new();
            let mut bad_min = (u32::MAX, u32::MAX);
            let mut bad_max = (0u32, 0u32);
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    let d = (0..3)
                        .map(|k| (out[i + k] as i32 - ideal[i + k] as i32).abs())
                        .max()
                        .unwrap();
                    if d > 40 {
                        bad += 1;
                        bad_min.0 = bad_min.0.min(x);
                        bad_min.1 = bad_min.1.min(y);
                        bad_max.0 = bad_max.0.max(x);
                        bad_max.1 = bad_max.1.max(y);
                        if first_bad.len() < 12 {
                            first_bad.push(format!("({x},{y})={:?}", pixel_rgba(&out, w, x, y)));
                        }
                    }
                }
            }
            println!("    diag: pixels far from ideal midpoint frame: {bad}, bbox=({},{})-({},{})", bad_min.0, bad_min.1, bad_max.0, bad_max.1);
            println!("    diag: samples {}", first_bad.join(" "));
        }

        // flow sanity on the smoothed forward flow texture (RG32Float, cells of 8x8)
        let (cw, ch) = fg.fine_cells();
        let flow_bytes = readback(&gpu.device, &gpu.queue, fg.flow_texture(true), cw, ch, 8)?;
        let cell = |cx: usize, cy: usize| -> (f32, f32) {
            let i = (cy * cw as usize + cx) * 8;
            (
                f32::from_le_bytes(flow_bytes[i..i + 4].try_into().unwrap()),
                f32::from_le_bytes(flow_bytes[i + 4..i + 8].try_into().unwrap()),
            )
        };
        let (fx, fy) = cell(12, 14); // block fully inside the moving square (frame A)
        let (zx, zy) = cell(2, 2); // static background
        let bwd_bytes = readback(&gpu.device, &gpu.queue, fg.flow_texture(false), cw, ch, 8)?;
        let bcell = |cx: usize, cy: usize| -> (f32, f32) {
            let i = (cy * cw as usize + cx) * 8;
            (
                f32::from_le_bytes(bwd_bytes[i..i + 4].try_into().unwrap()),
                f32::from_le_bytes(bwd_bytes[i + 4..i + 8].try_into().unwrap()),
            )
        };
        let (bx2, by2) = bcell(16, 12); // block fully inside the square in frame B (x 128..168, y 76..116)
        println!("    diag: flow B->A at B square cell = ({bx2:.1},{by2:.1}) expected (-48.0,24.0)");
        let pf = readback(&gpu.device, &gpu.queue, fg.pixel_flow_texture(true), w, h, 8)?;
        let pb = readback(&gpu.device, &gpu.queue, fg.pixel_flow_texture(false), w, h, 8)?;
        let pfl = |buf: &[u8], x: usize, y: usize| -> (f32, f32) {
            let i = (y * w as usize + x) * 8;
            (
                f32::from_le_bytes(buf[i..i + 4].try_into().unwrap()),
                f32::from_le_bytes(buf[i + 4..i + 8].try_into().unwrap()),
            )
        };
        let ma_b = readback(&gpu.device, &gpu.queue, fg.mask_texture(true), w, h, 4)?;
        let mb_b = readback(&gpu.device, &gpu.queue, fg.mask_texture(false), w, h, 4)?;
        let acc_b = readback(&gpu.device, &gpu.queue, fg.accum_texture(), w, h, 8)?;
        for &(x, y) in &[
            (136usize, 76usize),
            (140, 78),
            (150, 80),
            (130, 78),
            (90, 130),
            (100, 120),
            (112, 88),
            (124, 108),
            (136, 100),
            (160, 64),
            (92, 102),
            (94, 104),
            (100, 104),
            (110, 104),
            (132, 78),
            (140, 79),
            (150, 79),
            (124, 96),
            (124, 126),
            (106, 108),
            (110, 108),
            (116, 108),
            (120, 108),
            (128, 108),
            (132, 108),
            (110, 92),
            (130, 120),
            (20, 20),
        ] {
            let (f1, f2) = pfl(&pf, x, y);
            let (g1, g2) = pfl(&pb, x, y);
            let i = ((y * w as usize + x) * 4) as usize;
            let mi = (y * w as usize + x) * 4;
            let ma = f32::from_le_bytes(ma_b[mi..mi + 4].try_into().unwrap());
            let mb = f32::from_le_bytes(mb_b[mi..mi + 4].try_into().unwrap());
            let ai = (y * w as usize + x) * 8;
            let h16 = |k: usize| half_to_f32(u16::from_le_bytes(acc_b[ai + k * 2..ai + k * 2 + 2].try_into().unwrap()));
            println!(
                "    diag: ({x},{y}) fwd=({f1:.1},{f2:.1}) bwd=({g1:.1},{g2:.1}) maskA={ma:.0} maskB={mb:.0} accum=({:.0},{:.0},{:.0},a={:.2}) out=[{}, {}, {}]",
                h16(0) * 255.0, h16(1) * 255.0, h16(2) * 255.0, h16(3),
                out[i], out[i + 1], out[i + 2]
            );
        }
        let flow_ok = (fx - 48.0).abs() <= 2.0 && (fy + 24.0).abs() <= 2.0 && zx.abs() <= 1.0 && zy.abs() <= 1.0;
        println!(
            "[2] optical flow A->B : {}  (square cell flow=({fx:.1},{fy:.1}) expected=(48.0,-24.0); static cell=({zx:.1},{zy:.1}) expected=(0,0))",
            if flow_ok { "PASS" } else { "FAIL" }
        );
        if !flow_ok {
            failures += 1;
        }
    }

    // ================= Test 3: static identity, A == B =================
    {
        let fg = FrameGen::new(&gpu, w, h, wgpu::TextureFormat::Rgba8Unorm);
        fg.upload(0, &a);
        fg.upload(1, &a);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        fg.record_flow(&mut enc, 0);
        fg.record_interp(&mut enc, 0, 0.5, InterpMode::Flow);
        gpu.queue.submit(Some(enc.finish()));
        let out = readback(&gpu.device, &gpu.queue, fg.out_texture(), w, h, 4)?;
        let mut max_diff = 0i32;
        let mut big = 0u64;
        for (p, q) in a.iter().zip(out.iter()) {
            let d = (*p as i32 - *q as i32).abs();
            max_diff = max_diff.max(d);
            if d > 8 {
                big += 1;
            }
        }
        let frac_big = big as f64 / a.len() as f64;
        let ok = frac_big < 0.005;
        println!(
            "[3] static identity (A==B, t=0.5) : {}  (max diff={max_diff}, pixels off by >8: {:.4}%)",
            if ok { "PASS" } else { "FAIL" },
            frac_big * 100.0
        );
        if !ok {
            failures += 1;
        }
    }

    // ================= Test 4: t = 1.0 returns exactly B; occlusion fallback =================
    {
        let fg = FrameGen::new(&gpu, w, h, wgpu::TextureFormat::Rgba8Unorm);
        fg.upload(0, &a);
        fg.upload(1, &b);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        fg.record_flow(&mut enc, 0);
        fg.record_interp(&mut enc, 0, 1.0, InterpMode::Flow);
        gpu.queue.submit(Some(enc.finish()));
        let out = readback(&gpu.device, &gpu.queue, fg.out_texture(), w, h, 4)?;
        let max_diff = a.len().min(b.len());
        let mut dmax = 0i32;
        for i in 0..max_diff {
            dmax = dmax.max((b[i] as i32 - out[i] as i32).abs());
        }
        let ok = dmax == 0;
        println!("[4] endpoint t=1.0 equals frame B : {}  (max diff={dmax})", if ok { "PASS" } else { "FAIL" });
        if !ok {
            failures += 1;
        }

        // Object disappears in B (disocclusion). Must not crash and must pick A or B, never garbage.
        let fg2 = FrameGen::new(&gpu, w, h, wgpu::TextureFormat::Rgba8Unorm);
        fg2.upload(0, &a);
        fg2.upload(1, &no_square);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        fg2.record_flow(&mut enc, 0);
        fg2.record_interp(&mut enc, 0, 0.5, InterpMode::Flow);
        gpu.queue.submit(Some(enc.finish()));
        let out2 = readback(&gpu.device, &gpu.queue, fg2.out_texture(), w, h, 4)?;
        let p = pixel_rgba(&out2, w, 100, 120);
        let pa = pixel_rgba(&a, w, 100, 120);
        let pb = pixel_rgba(&no_square, w, 100, 120);
        let ok2 = p == pa || p == pb;
        println!(
            "[5] disocclusion fallback (object vanishes) : {}  (pixel={p:?} A={pa:?} B={pb:?})",
            if ok2 { "PASS" } else { "FAIL" }
        );
        if !ok2 {
            failures += 1;
        }
    }

    println!();
    if failures == 0 {
        println!("ALL TESTS PASSED");
        Ok(())
    } else {
        bail!("{failures} test(s) failed");
    }
}

fn bench_frame(w: u32, h: u32, variant: u32) -> Vec<u8> {
    let mut img = vec![0u8; (w * h * 4) as usize];
    // moving square: from (w/4, h/3) to (w/4 + w/16, h/3 - h/24)
    let sx = (w / 4) as i32 + if variant == 0 { 0 } else { (w / 16) as i32 };
    let sy = (h / 3) as i32 - if variant == 0 { 0 } else { (h / 24) as i32 };
    let ss = (h / 6).max(16) as i32;
    for y in 0..h {
        for x in 0..w {
            let checker = ((x / 8 + y / 8) % 2) as u8;
            let noise = hash_u8(x, y) / 10;
            let base = 22u8.saturating_add(checker * 14).saturating_add(noise);
            let (mut r, mut g, mut b) = (base, base, base.saturating_add(14));
            let xi = x as i32;
            let yi = y as i32;
            if xi >= sx && xi < sx + ss && yi >= sy && yi < sy + ss {
                r = 255;
                g = 190;
                b = 40;
            }
            // a second, static block
            if xi >= (w as i32 * 3 / 4) && xi < (w as i32 * 3 / 4 + ss) && yi >= (h as i32 / 2) && yi < (h as i32 / 2 + ss) {
                r = 40;
                g = 180;
                b = 200;
            }
            let i = ((y * w + x) * 4) as usize;
            img[i] = r;
            img[i + 1] = g;
            img[i + 2] = b;
            img[i + 3] = 255;
        }
    }
    img
}

pub fn run_bench(gpu_filter: Option<&str>, w: u32, h: u32, iters: usize) -> Result<()> {
    let iters = iters.max(3);
    let instance = gpu::create_instance();
    let gpu: Gpu = gpu::init_gpu(&instance, None, gpu_filter)?;
    println!("adapter : {}", gpu.info.name);
    println!("backend : {:?}", gpu.info.backend);
    println!("size    : {w}x{h}, iterations: {iters}");
    println!();

    let a = bench_frame(w, h, 0);
    let b = bench_frame(w, h, 1);
    let mut fg = FrameGen::new(&gpu, w, h, wgpu::TextureFormat::Rgba8Unorm);
    fg.upload(0, &a);
    fg.upload(1, &b);
    let dev = &gpu.device;
    let q = &gpu.queue;

    // warm-up (compiles pipelines / touches all textures)
    for _ in 0..3 {
        let mut enc = dev.create_command_encoder(&Default::default());
        fg.record_flow(&mut enc, 0);
        fg.record_interp(&mut enc, 0, 0.5, InterpMode::Flow);
        q.submit(Some(enc.finish()));
    }
    dev.poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow!("poll: {e}"))?;
    let _ = &mut fg;

    // flow (luma pyramids + forward/backward coarse→mid→fine + medians)
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut enc = dev.create_command_encoder(&Default::default());
        fg.record_flow(&mut enc, 0);
        q.submit(Some(enc.finish()));
    }
    dev.poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow!("poll: {e}"))?;
    let flow_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // interpolation (one generated frame)
    let t1 = Instant::now();
    for _ in 0..iters {
        let mut enc = dev.create_command_encoder(&Default::default());
        fg.record_interp(&mut enc, 0, 0.5, InterpMode::Flow);
        q.submit(Some(enc.finish()));
    }
    dev.poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow!("poll: {e}"))?;
    let interp_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // upload (CPU->GPU copy of one captured frame)
    let t2 = Instant::now();
    for _ in 0..iters {
        fg.upload(1, &b);
        q.submit(std::iter::empty::<wgpu::CommandBuffer>());
    }
    dev.poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow!("poll: {e}"))?;
    let upload_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let frame_budget = flow_ms + 2.0 * interp_ms;
    println!("flow  (per captured frame, fwd+bwd) : {flow_ms:8.3} ms");
    println!("interp(per generated frame)        : {interp_ms:8.3} ms");
    println!("upload(per captured frame)         : {upload_ms:8.3} ms");
    println!();
    println!(
        "2x frame-gen GPU cost per captured frame ≈ {:.3} ms  => GPU headroom for {:.0} captured fps",
        frame_budget,
        1000.0 / frame_budget.max(0.001)
    );
    Ok(())
}
