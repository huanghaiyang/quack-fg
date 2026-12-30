//! Live pipeline: window capture (thread) -> FrameGen (GPU) -> overlay swapchain.
//!
//! [`run_with`] 同时把阶段、实时帧率与耗时写入 [`LiveMonitor`]，
//! CPUI 控制台（`src/gui.rs`）只读取监控快照，不直接接触 GPU / 捕获资源。

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use windows::core::HSTRING;
use windows::Win32::UI::WindowsAndMessaging::FindWindowW;
use windows_capture::capture::GraphicsCaptureApiHandler;
use windows_capture::settings::{
    ColorFormat, CursorCaptureSettings, DirtyRegionSettings, DrawBorderSettings,
    MinimumUpdateIntervalSettings, SecondaryWindowSettings, Settings,
};
use windows_capture::window::Window;

use crate::capture::{FrameData, Mailbox, WindowCapture};
use crate::cli::RunArgs;
use crate::gpu::frame_gen::{FrameGen, InterpMode};
use crate::gpu::presenter::Presenter;
use crate::gpu::{self, Gpu};
use crate::monitor::{FpsSample, LiveMonitor, LivePhase, LiveStats, HISTORY_CAP, SAMPLE_SECS};
use crate::overlay::{self, OverlayWindow};

/// windows-capture is told to deliver BGRA8.
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;

/// 一个可捕获的可见顶层窗口（GUI 窗口列表 / `list-windows` 共用）。
#[derive(Clone, Debug)]
pub struct WindowInfo {
    pub pid: u32,
    pub width: i32,
    pub height: i32,
    pub title: String,
}

/// 枚举带标题、尺寸为正的可见顶层窗口。
pub fn enumerate_windows() -> Result<Vec<WindowInfo>> {
    let windows = Window::enumerate().map_err(|e| anyhow!("enumerate windows: {e}"))?;
    let mut out = Vec::new();
    for w in windows {
        let title = w.title().unwrap_or_default();
        if title.trim().is_empty() {
            continue;
        }
        let (wd, hd) = (w.width().unwrap_or(0), w.height().unwrap_or(0));
        if wd <= 0 || hd <= 0 {
            continue;
        }
        out.push(WindowInfo {
            pid: w.process_id().unwrap_or(0),
            width: wd,
            height: hd,
            title,
        });
    }
    Ok(out)
}

pub fn list_windows() -> Result<()> {
    println!("{:<8} {:<12} {}", "PID", "SIZE", "TITLE");
    for w in enumerate_windows()? {
        println!("{:<8} {:<12} {}", w.pid, format!("{}x{}", w.width, w.height), w.title);
    }
    Ok(())
}

fn publish(mon: &Option<Arc<LiveMonitor>>, f: impl FnOnce(&mut LiveStats)) {
    if let Some(m) = mon {
        m.update(f);
    }
}

struct PairState {
    /// index into `FrameGen::dirs`: A = dir, B = 1 - dir
    dir: usize,
    /// remaining phases t in (0, 1] for this pair
    pending: VecDeque<f32>,
}

/// 命令行实时模式入口（无监控对象）。
pub fn run(args: RunArgs) -> Result<()> {
    run_with(args, None)
}

/// 带监控的实时会话：无论成功或失败，退出时都会把最终阶段写进 `monitor`。
pub fn run_with(args: RunArgs, monitor: Option<Arc<LiveMonitor>>) -> Result<()> {
    let res = run_inner(args, monitor.clone());
    match &res {
        Ok(()) => publish(&monitor, |s| {
            s.phase = LivePhase::Stopped;
            if s.detail.is_empty() {
                s.detail = "已停止".into();
            }
        }),
        Err(e) => {
            let msg = format!("{e:#}");
            log::error!("{msg}");
            publish(&monitor, |s| {
                s.phase = LivePhase::Failed;
                s.detail = msg;
            });
        }
    }
    res
}

fn run_inner(args: RunArgs, monitor: Option<Arc<LiveMonitor>>) -> Result<()> {
    overlay::enable_dpi_awareness();
    publish(&monitor, |s| {
        s.phase = LivePhase::Starting;
        s.detail = "正在定位目标窗口…".into();
    });

    // ---------- resolve capture target ----------
    let target = match &args.target {
        Some(sub) => Window::from_contains_name(sub).map_err(|_| {
            anyhow!(
                "no visible window whose title contains \"{}\" (run `quack-fg list-windows`)",
                sub
            )
        })?,
        None => Window::foreground()
            .context("could not read the foreground window; pass --target <title substring>")?,
    };
    let title = target.title().unwrap_or_default();
    if title.contains(overlay::overlay_title()) {
        bail!("the foreground window is my own overlay; pass --target <title substring>");
    }
    let pid = target.process_id().unwrap_or(0);
    log::info!("target window: \"{}\" (pid {})", title, pid);
    publish(&monitor, |s| {
        s.target_title = title.clone();
        s.target_pid = pid;
        s.detail = "正在创建覆盖窗口…".into();
    });

    // Raw HWND of the same window (by exact title) for accurate DWM geometry.
    let target_hwnd = unsafe { FindWindowW(None, &HSTRING::from(title.as_str())) }
        .ok()
        .filter(|h| !h.is_invalid());

    let interp_mode = match args.mode.to_lowercase().as_str() {
        "flow" => InterpMode::Flow,
        "blend" => InterpMode::Blend,
        other => bail!("unknown --mode \"{other}\" (expected \"flow\" or \"blend\")"),
    };
    let sharp = args.sharp.clamp(0.0, 1.0);
    let multiplier = args.multiplier.clamp(1, 4);

    // ---------- overlay geometry ----------
    let mut target_rect = overlay::window_bounds(target_hwnd, &target);
    let mut out_size = if args.fullscreen {
        let (mx, my, mw, mh, _hz) = overlay::monitor_info(target_hwnd);
        target_rect = (mx, my, mw, mh);
        (mw as u32, mh as u32)
    } else {
        (target_rect.2 as u32, target_rect.3 as u32)
    };
    if out_size.0 < 16 || out_size.1 < 16 {
        bail!("target window is too small ({}x{})", out_size.0, out_size.1);
    }

    // ---------- overlay window + swapchain ----------
    let overlay_box: &'static OverlayWindow =
        Box::leak(Box::new(OverlayWindow::create(target_rect, overlay::overlay_title())?));
    let (_mx, _my, _mw, _mh, refresh_hz) = overlay::monitor_info(Some(overlay_box.hwnd()));
    let tick = Duration::from_secs_f64(1.0 / refresh_hz.max(30) as f64);
    log::info!(
        "overlay: {} ({}x{}), display refresh {} Hz",
        if args.fullscreen { "fullscreen on monitor" } else { "over target window" },
        out_size.0,
        out_size.1,
        refresh_hz
    );
    publish(&monitor, |s| {
        s.out_w = out_size.0;
        s.out_h = out_size.1;
        s.refresh_hz = refresh_hz;
        s.multiplier = multiplier;
        s.flow_mode = matches!(interp_mode, InterpMode::Flow);
        s.fullscreen = args.fullscreen;
        s.cursor = args.cursor;
        s.sharp = sharp;
        s.detail = "正在初始化 GPU…".into();
    });

    let instance = gpu::create_instance();
    let surface = instance
        .create_surface(overlay_box)
        .context("failed to create a DXGI swapchain surface for the overlay window")?;
    let gpu: Gpu = gpu::init_gpu(&instance, Some(&surface), args.gpu.as_deref())?;
    publish(&monitor, |s| {
        s.gpu_name = gpu.info.name.clone();
        s.detail = "正在等待首帧捕获…".into();
    });

    // ---------- start capture thread ----------
    let mailbox = Arc::new(Mailbox::new());
    let cursor = if args.cursor {
        CursorCaptureSettings::WithCursor
    } else {
        CursorCaptureSettings::WithoutCursor
    };
    let settings = Settings::new(
        target,
        cursor,
        DrawBorderSettings::WithoutBorder,
        SecondaryWindowSettings::Exclude,
        MinimumUpdateIntervalSettings::Default,
        DirtyRegionSettings::Default,
        ColorFormat::Bgra8,
        mailbox.clone(),
    );
    let capture = WindowCapture::start_free_threaded(settings)
        .map_err(|e| anyhow!("failed to start Windows Graphics Capture: {e}"))?;

    // ---------- wait for the first frame ----------
    let first: FrameData = loop {
        if let Some(f) = mailbox.take() {
            break f;
        }
        if monitor.as_ref().is_some_and(|m| m.stop_requested()) {
            let _ = capture.stop();
            publish(&monitor, |s| s.detail = "已停止".into());
            return Ok(());
        }
        if !overlay::pump_messages() {
            let _ = capture.stop();
            publish(&monitor, |s| s.detail = "已停止（热键 Ctrl+Alt+Q 或覆盖窗关闭）".into());
            return Ok(());
        }
        if capture.is_finished() || !mailbox.alive.load(Ordering::Relaxed) {
            bail!("capture ended before the first frame (is the window minimized?)");
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    log::info!("capturing {}x{} BGRA8", first.width, first.height);
    publish(&monitor, |s| {
        s.capture_w = first.width;
        s.capture_h = first.height;
    });

    let mut frame_gen = FrameGen::new(&gpu, first.width, first.height, COLOR_FORMAT);
    frame_gen.upload(0, &first.data);
    let mut presenter = Presenter::new(
        &gpu,
        surface,
        frame_gen.out_view(),
        first.width,
        first.height,
        sharp,
        out_size.0,
        out_size.1,
    )?;

    // ---------- pacing state ----------
    let mut latest_slot: usize = 0; // slot holding the newest uploaded frame
    let mut latest_ts: Instant = first.ts;
    let mut pair: Option<PairState> = None;
    let mut pending_flow_dir: Option<usize> = None;

    let mut last_rect_poll = Instant::now();
    let mut last_topmost = Instant::now();
    let mut stat_t = Instant::now();
    let mut captured: u32 = 0;
    let mut presented: u32 = 0;

    // ---------- 监控采样状态 ----------
    let run_t0 = Instant::now();
    let mut sample_t = Instant::now();
    let mut c_cap: u32 = 0;
    let mut c_pres: u32 = 0;
    let mut c_flow: u32 = 0;
    let mut c_gen: u32 = 0;
    let mut upload_ms_sum = 0.0f32;
    let mut upload_n: u32 = 0;
    let mut tick_ms_sum = 0.0f32;
    let mut tick_n: u32 = 0;
    let mut total_captured: u64 = 0;
    let mut total_presented: u64 = 0;
    let mut total_gen: u64 = 0;
    let mut total_flow: u64 = 0;

    publish(&monitor, |s| {
        s.phase = LivePhase::Running;
        s.detail = "帧生成管线运行中".into();
        s.run_secs = 0.0;
    });

    loop {
        if monitor.as_ref().is_some_and(|m| m.stop_requested()) {
            log::info!("stop requested");
            publish(&monitor, |s| s.detail = "已停止".into());
            break;
        }
        if !overlay::pump_messages() {
            log::info!("quit requested");
            publish(&monitor, |s| s.detail = "已停止（热键 Ctrl+Alt+Q 或覆盖窗关闭）".into());
            break;
        }
        if capture.is_finished() || !mailbox.alive.load(Ordering::Relaxed) {
            log::info!("capture source closed");
            publish(&monitor, |s| s.detail = "捕获源已关闭（目标窗口已退出）".into());
            break;
        }

        // Keep the overlay glued to the target window (windowed mode only).
        if !args.fullscreen && last_rect_poll.elapsed() >= Duration::from_millis(300) {
            last_rect_poll = Instant::now();
            let r = overlay::window_bounds(target_hwnd, &target);
            if r != target_rect && r.2 > 0 && r.3 > 0 {
                target_rect = r;
                overlay_box.set_rect(r.0, r.1, r.2, r.3);
                out_size = (r.2 as u32, r.3 as u32);
                presenter.resize(&gpu.device, out_size.0, out_size.1);
                publish(&monitor, |s| {
                    s.out_w = out_size.0;
                    s.out_h = out_size.1;
                });
            }
        }
        if last_topmost.elapsed() >= Duration::from_secs(1) {
            last_topmost = Instant::now();
            overlay_box.reassert_topmost();
        }

        // ---------- ingest the newest captured frame ----------
        if let Some(f) = mailbox.take() {
            captured += 1;
            c_cap += 1;
            total_captured += 1;
            if f.width != frame_gen.width || f.height != frame_gen.height {
                log::info!("capture size changed to {}x{}; rebuilding GPU pipeline", f.width, f.height);
                frame_gen = FrameGen::new(&gpu, f.width, f.height, COLOR_FORMAT);
                frame_gen.upload(0, &f.data);
                let surf = presenter.into_surface();
                presenter = Presenter::new(
                    &gpu,
                    surf,
                    frame_gen.out_view(),
                    f.width,
                    f.height,
                    sharp,
                    out_size.0,
                    out_size.1,
                )?;
                latest_slot = 0;
                latest_ts = f.ts;
                pair = None;
                pending_flow_dir = None;
                publish(&monitor, |s| {
                    s.capture_w = f.width;
                    s.capture_h = f.height;
                    s.pair_active = false;
                    s.pending = 0;
                });
            } else {
                let new_slot = 1 - latest_slot;
                let up_t = Instant::now();
                frame_gen.upload(new_slot, &f.data);
                upload_ms_sum += up_t.elapsed().as_secs_f32() * 1000.0;
                upload_n += 1;
                let dt = f.ts.saturating_duration_since(latest_ts);
                let ratio = (dt.as_secs_f64() / tick.as_secs_f64()).round() as i64;
                let n_eff = ratio.clamp(1, multiplier as i64) as u32;
                if n_eff <= 1 {
                    // Game is already delivering frames at (or above) display rate: pass through.
                    pair = None;
                    pending_flow_dir = None;
                } else {
                    let mut pending = VecDeque::new();
                    for k in 1..n_eff {
                        pending.push_back(k as f32 / n_eff as f32);
                    }
                    pending.push_back(1.0); // final item: frame B itself
                    pair = Some(PairState {
                        dir: latest_slot,
                        pending,
                    });
                    pending_flow_dir = Some(latest_slot);
                }
                latest_slot = new_slot;
                latest_ts = f.ts;
            }
        }

        // ---------- choose what to draw on this display tick ----------
        let mut interp_cmd: Option<(usize, f32, InterpMode)> = None;
        match pair.as_mut() {
            Some(p) => {
                if let Some(t) = p.pending.pop_front() {
                    interp_cmd = Some((p.dir, t, interp_mode));
                }
                // else: pair exhausted, out texture already holds B -> just re-blit
            }
            None => {
                // single frame or pass-through: show newest frame as-is
                interp_cmd = Some((latest_slot, 1.0, InterpMode::CopyA));
            }
        }

        let tick_t = Instant::now();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tick"),
                ..Default::default()
            });
        if let Some(dir) = pending_flow_dir.take() {
            frame_gen.record_flow(&mut encoder, dir);
            c_flow += 1;
            total_flow += 1;
        }
        if let Some((dir, t, mode)) = interp_cmd {
            frame_gen.record_interp(&mut encoder, dir, t, mode);
            let generated = !matches!(mode, InterpMode::CopyA) && t < 0.999;
            if generated {
                c_gen += 1;
                total_gen += 1;
            }
            if !matches!(mode, InterpMode::CopyA) {
                let pending = pair.as_ref().map(|p| p.pending.len()).unwrap_or(0) as u32;
                let pair_active = pair.is_some();
                publish(&monitor, |s| {
                    s.last_t = t;
                    s.pending = pending;
                    s.pair_active = pair_active;
                });
            }
        }

        let surface_tex = match presenter.acquire() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                presenter.reconfigure(&gpu.device);
                continue;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                continue;
            }
            wgpu::CurrentSurfaceTexture::Validation => bail!("swapchain surface validation error"),
        };
        let view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        presenter.blit(&mut encoder, &view);
        gpu.queue.submit(Some(encoder.finish()));
        tick_ms_sum += tick_t.elapsed().as_secs_f32() * 1000.0;
        tick_n += 1;
        gpu.queue.present(surface_tex);
        presented += 1;
        c_pres += 1;
        total_presented += 1;

        if stat_t.elapsed() >= Duration::from_secs(1) {
            let s = stat_t.elapsed().as_secs_f32();
            log::info!(
                "capture {:.1} fps | present {:.1} fps | multiplier {} | {}",
                captured as f32 / s,
                presented as f32 / s,
                multiplier,
                match interp_mode {
                    InterpMode::Flow => "flow",
                    _ => "blend",
                }
            );
            captured = 0;
            presented = 0;
            stat_t = Instant::now();
        }

        // ---------- 250 ms 监控采样 ----------
        if sample_t.elapsed().as_secs_f32() >= SAMPLE_SECS {
            let dt = sample_t.elapsed().as_secs_f32().max(0.001);
            sample_t = Instant::now();
            let sample = FpsSample {
                t: run_t0.elapsed().as_secs_f32(),
                capture_fps: c_cap as f32 / dt,
                present_fps: c_pres as f32 / dt,
                flow_fps: c_flow as f32 / dt,
                gen_fps: c_gen as f32 / dt,
            };
            let upload_avg = if upload_n > 0 { upload_ms_sum / upload_n as f32 } else { 0.0 };
            let tick_avg = if tick_n > 0 { tick_ms_sum / tick_n as f32 } else { 0.0 };
            let secs = run_t0.elapsed().as_secs_f32();
            publish(&monitor, |s| {
                s.capture_fps = sample.capture_fps;
                s.present_fps = sample.present_fps;
                s.flow_fps = sample.flow_fps;
                s.gen_fps = sample.gen_fps;
                s.upload_ms = upload_avg;
                s.tick_ms = tick_avg;
                s.captured_total = total_captured;
                s.presented_total = total_presented;
                s.gen_total = total_gen;
                s.flow_total = total_flow;
                s.run_secs = secs;
                s.history.push(sample);
                if s.history.len() > HISTORY_CAP {
                    let drop = s.history.len() - HISTORY_CAP;
                    s.history.drain(0..drop);
                }
            });
            c_cap = 0;
            c_pres = 0;
            c_flow = 0;
            c_gen = 0;
            upload_ms_sum = 0.0;
            upload_n = 0;
            tick_ms_sum = 0.0;
            tick_n = 0;
        }
    }

    let _ = capture.stop();
    Ok(())
}