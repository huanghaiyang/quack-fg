//! CPUI 原生控制台（CPU 软件渲染的界面本体）。
//!
//! 裸启动 `quack-fg` 或 `quack-fg gui` 时进入这里：
//! - 侧栏 + 顶栏 + 5 个页面：控制台 / 管线 / 窗口 / 测试台 / 关于；
//! - 实时帧生成管线在单独的工作线程里运行（[`crate::app::run_with`]），
//!   通过 [`LiveMonitor`] 每 250 ms 把指标写入共享快照，界面只读快照；
//! - GPU 自测与基准也在后台线程运行，结果通过 channel 回传，界面不卡顿。

use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cpui::{
    Align, App, Bitmap, Color, FillRule, Font, IconName, Options, Painter, Path, Rect, Scrollbar,
    Sizing, Theme, Ui,
};

use crate::cli::{Autorun, GuiTab, RunArgs};
use crate::gpu;
use crate::logbus;
use crate::monitor::{FpsSample, LiveMonitor, LivePhase, LiveStats, HISTORY_CAP, SAMPLE_SECS};
use crate::selftest::{self, BenchReport, SelftestReport};
use crate::{app, overlay};

/// 主窗口标题（截图 / 置前时按它定位）。
pub const APP_TITLE: &str = "quack-fg 控制台";
const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

const SIDEBAR_W: i32 = 232;
const TOPBAR_H: i32 = 70;

// ---------------------------------------------------------------------------
// 配色
// ---------------------------------------------------------------------------

pub const BG: u32 = 0x0A1120;
pub const SIDEBAR: u32 = 0x0C1526;
pub const SURFACE: u32 = 0x101B2E;
pub const SURFACE_2: u32 = 0x16243A;
pub const LINE: u32 = 0x22334F;
pub const LINE_STRONG: u32 = 0x35496E;
pub const TEXT: u32 = 0xECF2FF;
pub const TEXT_SOFT: u32 = 0xC3D0E8;
pub const MUTED: u32 = 0x8A9CB9;
pub const ACCENT: u32 = 0xF5B942;
pub const ACCENT_HOVER: u32 = 0xFFCB63;
pub const ACCENT_ACTIVE: u32 = 0xD99B2B;
pub const TEAL: u32 = 0x4FD1C5;
pub const BLUE: u32 = 0x6FAEFF;
pub const VIOLET: u32 = 0xA78BFA;
pub const RED: u32 = 0xFF6B7A;
pub const GREEN: u32 = 0x4ADE80;
pub const AMBER: u32 = 0xF59E0B;
const INK: u32 = 0x1B1302;

pub fn c(hex: u32) -> Color {
    Color::hex(hex)
}

pub fn quack_theme() -> Theme {
    let mut t = Theme::dark();
    t.background = c(BG);
    t.foreground = c(TEXT);
    t.surface = c(SURFACE);
    t.muted = c(SURFACE_2);
    t.muted_foreground = c(MUTED);
    t.border = c(LINE);
    t.border_strong = c(LINE_STRONG);
    t.accent = c(ACCENT);
    t.accent_hover = c(ACCENT_HOVER);
    t.accent_active = c(ACCENT_ACTIVE);
    t.accent_foreground = c(INK);
    t.secondary = c(0x1A2A44);
    t.secondary_foreground = c(0xDDE8FA);
    t.ring = c(ACCENT);
    t.selection = c(0x3A2F14);
    t.danger = c(RED);
    t.success = c(GREEN);
    t.warning = c(AMBER);
    t.font_size = 14.0;
    t.font_size_sm = 12.0;
    t.font_size_heading = 20.0;
    t.font_size_title = 24.0;
    t.radius_sm = 8.0;
    t.radius = 10.0;
    t.radius_lg = 14.0;
    t.spacing = 10.0;
    t
}

// ---------------------------------------------------------------------------
// 配置
// ---------------------------------------------------------------------------

/// 控制台里可编辑的会话配置；点「开始帧生成」时转成 [`RunArgs`]。
#[derive(Clone, Debug)]
pub struct Config {
    pub target: Option<String>,
    pub multiplier: u32,
    /// true = 光流插值（flow），false = 交叉淡入（blend）
    pub flow_mode: bool,
    pub fullscreen: bool,
    pub gpu: Option<String>,
    pub cursor: bool,
    pub sharp: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            target: None,
            multiplier: 2,
            flow_mode: true,
            fullscreen: false,
            gpu: None,
            cursor: false,
            sharp: 0.15,
        }
    }
}

impl Config {
    /// 从命令行 `RunArgs` 带入初始配置（`quack-fg gui --target ...`）。
    pub fn from_args(args: &RunArgs) -> Self {
        Self {
            target: args.target.clone().filter(|s| !s.trim().is_empty()),
            multiplier: args.multiplier.clamp(1, 4),
            flow_mode: !args.mode.eq_ignore_ascii_case("blend"),
            fullscreen: args.fullscreen,
            gpu: args.gpu.clone().filter(|s| !s.trim().is_empty()),
            cursor: args.cursor,
            sharp: args.sharp.clamp(0.0, 1.0),
        }
    }

    pub fn to_run_args(&self) -> RunArgs {
        RunArgs {
            target: self.target.clone().filter(|s| !s.trim().is_empty()),
            multiplier: self.multiplier.clamp(1, 4),
            mode: if self.flow_mode { "flow".into() } else { "blend".into() },
            fullscreen: self.fullscreen,
            gpu: self.gpu.clone().filter(|s| !s.trim().is_empty()),
            cursor: self.cursor,
            sharp: self.sharp.clamp(0.0, 1.0),
        }
    }
}

// ---------------------------------------------------------------------------
// 应用状态
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Console,
    Pipeline,
    Windows,
    Lab,
    About,
}

impl From<GuiTab> for Tab {
    fn from(t: GuiTab) -> Self {
        match t {
            GuiTab::Console => Tab::Console,
            GuiTab::Pipeline => Tab::Pipeline,
            GuiTab::Windows => Tab::Windows,
            GuiTab::Lab => Tab::Lab,
            GuiTab::About => Tab::About,
        }
    }
}

#[derive(Clone, Copy)]
enum ToastKind {
    Info,
    Success,
    Warn,
    Danger,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TestJob {
    SelfTest,
    Bench,
}

enum TestDone {
    SelfTest(Result<SelftestReport, String>),
    Bench(Result<BenchReport, String>),
}

pub struct QuackApp {
    tab: Tab,
    cfg: Config,
    /// 分段控件绑定的插值模式（"flow" / "blend"），改动后同步回 `cfg.flow_mode`。
    mode_sel: String,

    // 窗口列表
    windows: Vec<app::WindowInfo>,
    windows_loaded: bool,
    window_filter: String,

    // GPU 适配器名称
    gpus: Vec<String>,

    // 实时会话
    monitor: Option<std::sync::Arc<LiveMonitor>>,
    worker: Option<JoinHandle<()>>,
    snap: LiveStats,

    // 界面节奏与管线脉冲
    last_ui: Instant,
    pulse_capture: f32,
    pulse_flow: f32,
    pulse_present: f32,
    prev_cap_total: u64,
    prev_flow_total: u64,
    prev_pres_total: u64,

    // 测试台
    test_job: Option<TestJob>,
    test_rx: Option<Receiver<TestDone>>,
    selftest: Option<SelftestReport>,
    bench: Option<BenchReport>,
    test_error: Option<String>,
    bench_w: u32,
    bench_h: u32,
    bench_iters: u32,

    icon: Option<Bitmap>,
    toasts: Vec<(String, ToastKind)>,

    // 命令行启动时的自动动作（首帧执行一次）
    pending_autostart: bool,
    pending_autorun: Option<Autorun>,
}

impl QuackApp {
    fn new(cfg: Config, tab: Tab, autostart: bool, autorun: Option<Autorun>) -> Self {
        let icon = Bitmap::from_png(include_bytes!("../assets/icon_256.png")).ok();
        let gpus = gpu::enumerate_adapters();
        let mode_sel = if cfg.flow_mode { "flow".to_string() } else { "blend".to_string() };
        let mut app = Self {
            tab,
            cfg,
            mode_sel,
            windows: Vec::new(),
            windows_loaded: false,
            window_filter: String::new(),
            gpus,
            monitor: None,
            worker: None,
            snap: LiveStats::default(),
            last_ui: Instant::now(),
            pulse_capture: 0.0,
            pulse_flow: 0.0,
            pulse_present: 0.0,
            prev_cap_total: 0,
            prev_flow_total: 0,
            prev_pres_total: 0,
            test_job: None,
            test_rx: None,
            selftest: None,
            bench: None,
            test_error: None,
            bench_w: 1920,
            bench_h: 1080,
            bench_iters: 30,
            icon,
            toasts: Vec::new(),
            pending_autostart: autostart,
            pending_autorun: autorun,
        };
        app.refresh_windows();
        app
    }

    fn push_toast(&mut self, msg: impl Into<String>, kind: ToastKind) {
        self.toasts.push((msg.into(), kind));
    }

    fn window_icon(&self) -> Option<Bitmap> {
        self.icon.clone()
    }

    // ------------------------------------------------------------------
    // 后台任务
    // ------------------------------------------------------------------

    fn refresh_windows(&mut self) {
        match app::enumerate_windows() {
            Ok(mut list) => {
                list.retain(|w| {
                    w.title != APP_TITLE
                        && w.title != overlay::overlay_title()
                        && !w.title.contains(APP_TITLE)
                });
                list.sort_by(|a, b| a.title.to_lowercase().cmp(&b.title.to_lowercase()));
                self.windows = list;
                self.windows_loaded = true;
            }
            Err(e) => {
                log::warn!("枚举窗口失败：{e:#}");
                self.toasts.push((truncate_chars(&format!("枚举窗口失败：{e:#}"), 90), ToastKind::Danger));
            }
        }
    }

    fn start_live(&mut self) {
        if self.worker.is_some() {
            return;
        }
        if self.test_job.is_some() {
            self.push_toast("请等待测试运行结束再开始帧生成", ToastKind::Warn);
            return;
        }
        if self.cfg.target.is_none() {
            self.push_toast("请先选择目标窗口：在「窗口」页点「设为目标」", ToastKind::Warn);
            self.tab = Tab::Windows;
            self.refresh_windows();
            return;
        }
        let args = self.cfg.to_run_args();
        let monitor = LiveMonitor::new(LiveStats::for_args(&args));
        self.snap = monitor.snapshot();
        self.prev_cap_total = 0;
        self.prev_flow_total = 0;
        self.prev_pres_total = 0;
        self.pulse_capture = 0.0;
        self.pulse_flow = 0.0;
        self.pulse_present = 0.0;
        self.monitor = Some(monitor.clone());
        self.worker = Some(std::thread::spawn(move || {
            // 结果（Stopped / Failed 与 detail）已经写进 monitor，GUI 在 tick() 里读取。
            let _ = app::run_with(args, Some(monitor));
        }));
        log::info!("从控制台开始帧生成");
        self.push_toast("已开始帧生成：覆盖窗会在目标窗口上出现，Ctrl+Alt+Q 可结束", ToastKind::Success);
    }

    fn stop_live(&mut self) {
        if let Some(mon) = &self.monitor {
            mon.update(|s| {
                if s.phase.is_active() && s.phase != LivePhase::Stopping {
                    s.phase = LivePhase::Stopping;
                    s.detail = "正在停止…".into();
                }
            });
            mon.request_stop();
            self.snap = mon.snapshot();
            self.push_toast("正在停止帧生成…", ToastKind::Info);
        }
    }

    fn start_selftest(&mut self) {
        if self.test_job.is_some() {
            return;
        }
        let gpu = self.cfg.gpu.clone();
        let (tx, rx) = mpsc::channel::<TestDone>();
        self.test_job = Some(TestJob::SelfTest);
        self.test_rx = Some(rx);
        self.test_error = None;
        std::thread::spawn(move || {
            let r = selftest::selftest_report(gpu.as_deref()).map_err(|e| format!("{e:#}"));
            let _ = tx.send(TestDone::SelfTest(r));
        });
        self.push_toast("开始运行 GPU 自测…", ToastKind::Info);
    }

    fn start_bench(&mut self) {
        if self.test_job.is_some() {
            return;
        }
        let gpu = self.cfg.gpu.clone();
        let (w, h, iters) = (self.bench_w, self.bench_h, self.bench_iters);
        let (tx, rx) = mpsc::channel::<TestDone>();
        self.test_job = Some(TestJob::Bench);
        self.test_rx = Some(rx);
        self.test_error = None;
        std::thread::spawn(move || {
            let r = selftest::bench_report(gpu.as_deref(), w, h, iters as usize)
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(TestDone::Bench(r));
        });
        self.push_toast(format!("开始运行基准（{w}×{h} × {iters}）…"), ToastKind::Info);
    }

    // ------------------------------------------------------------------
    // 每帧开始时推进状态（不碰 Ui）
    // ------------------------------------------------------------------

    fn tick(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_ui).as_secs_f32().clamp(0.0, 0.25);
        self.last_ui = now;

        // 1) 实时会话：读取共享快照
        if let Some(mon) = &self.monitor {
            self.snap = mon.snapshot();
        }

        // 2) 工作线程退出：收尾并记一条提示
        let mut finished: Option<(LivePhase, String)> = None;
        if self.worker.as_ref().is_some_and(|h| h.is_finished()) {
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
            if let Some(mon) = self.monitor.take() {
                self.snap = mon.snapshot();
            }
            finished = Some((self.snap.phase, self.snap.detail.clone()));
        }

        // 3) 阶段脉冲：计数增长时点亮，随后按时间衰减
        self.pulse_capture = (self.pulse_capture - dt * 3.2).max(0.0);
        self.pulse_flow = (self.pulse_flow - dt * 3.2).max(0.0);
        self.pulse_present = (self.pulse_present - dt * 3.4).max(0.0);
        if self.snap.captured_total > self.prev_cap_total {
            self.prev_cap_total = self.snap.captured_total;
            self.pulse_capture = 1.0;
        }
        if self.snap.flow_total > self.prev_flow_total {
            self.prev_flow_total = self.snap.flow_total;
            self.pulse_flow = 1.0;
        }
        if self.snap.presented_total > self.prev_pres_total {
            self.prev_pres_total = self.snap.presented_total;
            self.pulse_present = 1.0;
        }

        if let Some((phase, detail)) = finished {
            self.pulse_capture = 0.0;
            self.pulse_flow = 0.0;
            self.pulse_present = 0.0;
            match phase {
                LivePhase::Failed => {
                    let msg = if detail.is_empty() {
                        "帧生成失败".to_string()
                    } else {
                        format!("帧生成失败：{detail}")
                    };
                    self.toasts.push((truncate_chars(&msg, 90), ToastKind::Danger));
                }
                _ => {
                    let msg = if detail.is_empty() {
                        "帧生成已结束".to_string()
                    } else {
                        format!("帧生成已结束（{detail}）")
                    };
                    self.toasts.push((truncate_chars(&msg, 90), ToastKind::Info));
                }
            }
        }

        // 4) 后台测试结果
        let mut done: Option<TestDone> = None;
        let mut disconnected = false;
        if let Some(rx) = &self.test_rx {
            match rx.try_recv() {
                Ok(d) => done = Some(d),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => disconnected = true,
            }
        }
        if done.is_some() || disconnected {
            self.test_rx = None;
            self.test_job = None;
        }
        if disconnected {
            self.toasts
                .push(("测试线程意外退出，未拿到结果".to_string(), ToastKind::Danger));
        }
        if let Some(done) = done {
            match done {
                TestDone::SelfTest(Ok(r)) => {
                    let ok = r.passed();
                    self.toasts.push((
                        if ok {
                            format!("GPU 自测通过：{} 项检查全部通过", r.checks.len())
                        } else {
                            format!("GPU 自测失败：{} 项未通过", r.failures)
                        },
                        if ok { ToastKind::Success } else { ToastKind::Danger },
                    ));
                    self.selftest = Some(r);
                }
                TestDone::SelfTest(Err(e)) => {
                    let msg = truncate_chars(&format!("自测出错：{e}"), 90);
                    self.toasts.push((msg, ToastKind::Danger));
                    self.test_error = Some(e);
                }
                TestDone::Bench(Ok(b)) => {
                    self.toasts.push((
                        format!("基准完成：2× 帧生成每捕获帧 {:.2} ms", b.frame_budget_ms()),
                        ToastKind::Success,
                    ));
                    self.bench = Some(b);
                }
                TestDone::Bench(Err(e)) => {
                    let msg = truncate_chars(&format!("基准出错：{e}"), 90);
                    self.toasts.push((msg, ToastKind::Danger));
                    self.test_error = Some(e);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // 配置项的可选值
    // ------------------------------------------------------------------

    fn target_options(&self) -> Vec<(Option<String>, String)> {
        let mut opts: Vec<(Option<String>, String)> = vec![(
            None,
            if self.windows_loaded {
                "— 未选择：请选择一个目标窗口 —".to_string()
            } else {
                "— 未选择 —".to_string()
            },
        )];
        for w in &self.windows {
            let label = if w.width > 0 && w.height > 0 {
                let t = truncate_chars(&w.title, 46);
                format!("{t}  ·  {}×{}", w.width, w.height)
            } else {
                truncate_chars(&w.title, 52)
            };
            opts.push((Some(w.title.clone()), label));
        }
        if let Some(cur) = &self.cfg.target {
            if !cur.is_empty() && !opts.iter().any(|(v, _)| v.as_deref() == Some(cur.as_str())) {
                opts.push((Some(cur.clone()), format!("{}（不在当前列表中）", truncate_chars(cur, 44))));
            }
        }
        opts
    }

    fn gpu_options(&self) -> Vec<(String, String)> {
        let mut opts: Vec<(String, String)> = vec![(
            String::new(),
            "自动（优先 NVIDIA / 独显）".to_string(),
        )];
        for g in &self.gpus {
            opts.push((g.clone(), g.clone()));
        }
        if let Some(cur) = &self.cfg.gpu {
            let cur = cur.trim();
            if !cur.is_empty() && !opts.iter().any(|(v, _)| v == cur) {
                opts.push((cur.to_string(), format!("{cur}（自定义子串）")));
            }
        }
        opts
    }

    // ------------------------------------------------------------------
    // 侧栏
    // ------------------------------------------------------------------

    fn render_sidebar(&mut self, ui: &mut Ui<'_>) {
        let phase = self.snap.phase;
        let pcol = phase_color(phase);
        let ptitle = phase_title(phase);
        let psub = match phase {
            LivePhase::Running => format!("输出 {:.1} fps · {}× 插帧", self.snap.present_fps, self.snap.multiplier),
            LivePhase::Starting | LivePhase::Stopping => self.snap.detail.clone(),
            LivePhase::Failed => "查看控制台错误".to_string(),
            LivePhase::Stopped => "等待开始".to_string(),
        };
        let win_count = self.windows.len();

        let mut nav = self.tab;
        let icon = self.icon.clone();
        ui.column()
            .w(SIDEBAR_W)
            .h_fill()
            .bg(c(SIDEBAR))
            .gap(0)
            .children(|ui| {
                // 品牌
                ui.row()
                    .w_fill()
                    .h(84)
                    .px(16)
                    .items_center()
                    .gap(11)
                    .children(|ui| {
                        if let Some(ic) = &icon {
                            ui.image(ic).size(44, 44);
                        }
                        ui.column().gap(1).children(|ui| {
                            ui.text("quack-fg").text_size(18.0).font_bold();
                            ui.text("实时帧生成叠加层").text_size(10.5).muted();
                        });
                    });
                ui.column().w_fill().h(1).bg(c(LINE)).children(|_| {});
                ui.scroll()
                    .w_fill()
                    .h_fill()
                    .scrollbar(Scrollbar::Auto)
                    .px(10)
                    .py(12)
                    .children(|ui| {
                        ui.column().w_fill().gap(2).children(|ui| {
                            ui.sidebar_label("控制台");
                            ui.sidebar_item(&mut nav, Tab::Console, "控制台")
                                .icon(IconName::Play);
                            ui.sidebar_item(&mut nav, Tab::Pipeline, "管线")
                                .icon(IconName::Diagram);
                            ui.sidebar_label("目标");
                            ui.sidebar_item(&mut nav, Tab::Windows, "窗口")
                                .icon(IconName::FloatingWindow)
                                .badge(win_count);
                            ui.sidebar_label("验证");
                            ui.sidebar_item(&mut nav, Tab::Lab, "测试台")
                                .icon(IconName::Flask);
                            ui.sidebar_label("关于");
                            ui.sidebar_item(&mut nav, Tab::About, "关于")
                                .icon(IconName::Info);
                        });
                    });
                ui.column().w_fill().h(1).bg(c(LINE)).children(|_| {});
                // 底部：会话状态
                ui.column().w_fill().p(12).children(|ui| {
                    ui.column()
                        .w_fill()
                        .p(12)
                        .rounded(12)
                        .bg(c(SURFACE))
                        .gap(8)
                        .children(|ui| {
                            ui.row().w_fill().items_center().gap(8).children(|ui| {
                                dot(ui, pcol, 8.0);
                                ui.column().w_fill().gap(1).children(|ui| {
                                    ui.text(ptitle).text_size(12.0).font_semibold();
                                    ui.text(psub.clone())
                                        .text_size(10.5)
                                        .muted()
                                        .truncate();
                                });
                            });
                            ui.row().w_fill().gap(6).children(|ui| {
                                pill(ui, "CPU 渲染", c(BLUE));
                                pill(ui, "CPUI 0.4.3", c(VIOLET));
                            });
                        });
                });
            });

        if nav != self.tab {
            self.tab = nav;
            if self.tab == Tab::Windows {
                self.refresh_windows();
            }
        }
    }

    // ------------------------------------------------------------------
    // 顶栏
    // ------------------------------------------------------------------

    fn render_topbar(&mut self, ui: &mut Ui<'_>) {
        let (title, subtitle) = page_meta(self.tab);
        let phase = self.snap.phase;
        let present = self.snap.present_fps;
        let mult = self.snap.multiplier;
        ui.row()
            .w_fill()
            .h(TOPBAR_H)
            .px(24)
            .gap(10)
            .items_center()
            .bg(c(SIDEBAR))
            .children(|ui| {
                ui.column().w_fill().gap(2).children(|ui| {
                    ui.text(title).text_size(19.0).font_bold().truncate();
                    ui.text(subtitle).text_size(11.5).muted().truncate();
                });
                ui.row()
                    .h(30)
                    .px(10)
                    .gap(6)
                    .items_center()
                    .rounded(15)
                    .bg(c(SURFACE))
                    .children(|ui| {
                        dot(ui, phase_color(phase), 7.0);
                        ui.text(phase_title(phase)).text_size(11.5).muted();
                    });
                if phase == LivePhase::Running {
                    pill(ui, &format!("{present:.1} fps 输出"), c(TEAL));
                    pill(ui, &format!("{mult}× 插帧"), c(ACCENT));
                }
                if ui
                    .button("刷新")
                    .icon(IconName::Refresh)
                    .small()
                    .outline()
                    .clicked()
                {
                    self.refresh_windows();
                    ui.toast("已刷新窗口列表").primary();
                }
            });
    }

    // ------------------------------------------------------------------
    // 页面：控制台
    // ------------------------------------------------------------------

    fn page_console(&mut self, ui: &mut Ui<'_>, snap: &LiveStats) {
        let phase = snap.phase;
        let active = phase.is_active();
        let pcol = phase_color(phase);

        // ---- 主状态条 ----
        ui.row()
            .w_fill()
            .p(20)
            .rounded(18)
            .bg(c(0x0F1C31))
            .gap(16)
            .items_center()
            .children(|ui| {
                ui.row()
                    .w(56)
                    .h(56)
                    .rounded(14)
                    .items_center()
                    .justify_center()
                    .bg(pcol.alpha(0.16))
                    .children(|ui| {
                        ui.icon(phase_icon(phase)).size(27.0).text_color(pcol);
                    });
                ui.column().w_fill().gap(4).children(|ui| {
                    ui.row().w_fill().items_center().gap(8).children(|ui| {
                        pill(ui, phase_title(phase), pcol);
                        ui.text(hero_title(snap))
                            .text_size(19.0)
                            .font_bold()
                            .truncate();
                    });
                    ui.text(hero_sub(snap)).text_size(12.0).muted().truncate();
                });
                if active {
                    let stopping = phase == LivePhase::Stopping;
                    if ui
                        .button(if stopping { "正在停止…" } else { "停止帧生成" })
                        .large()
                        .danger()
                        .icon(IconName::Stop)
                        .disabled(stopping)
                        .clicked()
                    {
                        self.stop_live();
                    }
                } else if ui
                    .button("开始帧生成")
                    .large()
                    .primary()
                    .icon(IconName::Play)
                    .disabled(self.test_job.is_some())
                    .clicked()
                {
                    self.start_live();
                }
            });

        if phase == LivePhase::Failed && !snap.detail.is_empty() {
            ui.alert(snap.detail.clone())
                .danger()
                .title("帧生成启动失败");
        }

        // ---- 4 个统计卡 ----
        let idle = !active && snap.history.is_empty();
        let disp_mult = if idle { self.cfg.multiplier } else { snap.multiplier };
        let disp_flow = if idle { self.cfg.flow_mode } else { snap.flow_mode };
        let disp_sharp = if idle { self.cfg.sharp } else { snap.sharp };
        ui.row().w_fill().gap(12).children(|ui| {
            stat_card(
                ui,
                IconName::Video,
                c(AMBER),
                "捕获帧率",
                if idle { "—".to_string() } else { format!("{:.1}", snap.capture_fps) },
                format!("每秒抓取 · 累计 {} 帧", fmt_count(snap.captured_total)),
            );
            stat_card(
                ui,
                IconName::Monitor,
                c(TEAL),
                "输出帧率",
                if idle { "—".to_string() } else { format!("{:.1}", snap.present_fps) },
                format!("写入覆盖层 · 累计 {} 帧", fmt_count(snap.presented_total)),
            );
            stat_card(
                ui,
                IconName::Sparkle,
                c(VIOLET),
                "生成帧率",
                if idle { "—".to_string() } else { format!("{:.1}", snap.gen_fps) },
                if disp_flow {
                    format!("光流 {:.1} 次/秒 · 已生成 {} 帧", snap.flow_fps, fmt_count(snap.gen_total))
                } else {
                    format!("交叉淡入模式 · 已生成 {} 帧", fmt_count(snap.gen_total))
                },
            );
            stat_card(
                ui,
                IconName::Layers,
                c(BLUE),
                "插帧倍率",
                format!("{disp_mult}×"),
                format!(
                    "{} · 锐化 {:.2} · 运行 {}",
                    if disp_flow { "光流插值" } else { "交叉淡入" },
                    disp_sharp,
                    fmt_duration(snap.run_secs)
                ),
            );
        });

        // ---- 帧率曲线 ----
        let refresh = snap.refresh_hz;
        let history = snap.history.clone();
        ui.column()
            .w_fill()
            .p(16)
            .rounded(16)
            .bg(c(SURFACE))
            .gap(10)
            .children(|ui| {
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    ui.text("帧率曲线").text_size(14.0).font_bold();
                    ui.text(format!("最近 {:.0} 秒 · 每 {:.2} s 一个采样点", HISTORY_CAP as f32 * SAMPLE_SECS, SAMPLE_SECS))
                        .text_size(11.0)
                        .muted();
                    ui.spacer();
                    legend_dot(ui, c(AMBER), "捕获");
                    legend_dot(ui, c(TEAL), "输出");
                    legend_dot(ui, c(VIOLET), "生成");
                    if refresh > 0 {
                        ui.spacer();
                        legend_dash(ui, &format!("{refresh} Hz 刷新率"));
                    }
                });
                ui.canvas(Sizing::FILL, 200.0)
                    .paint(move |p| paint_fps_chart(p, &history, refresh));
            });

        // ---- 会话配置 ----
        let running = phase.is_active();
        ui.column()
            .w_fill()
            .p(16)
            .rounded(16)
            .bg(c(SURFACE))
            .gap(12)
            .disabled(running)
            .children(|ui| {
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    ui.text("会话配置").text_size(14.0).font_bold();
                    ui.text(if running {
                        "会话进行中：停止后才能修改配置"
                    } else {
                        "选择捕获目标与插帧参数，点击上方「开始帧生成」生效"
                    })
                    .text_size(11.0)
                    .muted();
                });

                // 目标窗口
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.column().w(84.0).children(|ui| {
                        ui.text("目标窗口").text_size(12.0).text_color(c(TEXT_SOFT));
                    });
                    let opts = self.target_options();
                    ui.select(&mut self.cfg.target, &opts).w(340.0);
                    if ui
                        .button("刷新列表")
                        .small()
                        .outline()
                        .icon(IconName::Refresh)
                        .clicked()
                    {
                        self.refresh_windows();
                        ui.toast("已刷新窗口列表").primary();
                    }
                    if ui
                        .button("浏览窗口")
                        .small()
                        .outline()
                        .icon(IconName::FloatingWindow)
                        .clicked()
                    {
                        self.tab = Tab::Windows;
                        self.refresh_windows();
                    }
                    ui.text(format!("共 {} 个可见窗口", self.windows.len()))
                        .text_size(11.0)
                        .muted();
                });

                // 插帧倍率
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.column().w(84.0).children(|ui| {
                        ui.text("插帧倍率").text_size(12.0).text_color(c(TEXT_SOFT));
                    });
                    ui.segmented(&mut self.cfg.multiplier).children(|g| {
                        g.item(1u32, "1× 直通");
                        g.item(2u32, "2×");
                        g.item(3u32, "3×");
                        g.item(4u32, "4×");
                    });
                    ui.text(format!("每捕获 1 帧最多输出 {} 帧（含原帧）", self.cfg.multiplier))
                        .text_size(11.0)
                        .muted();
                });

                // 插值模式
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.column().w(84.0).children(|ui| {
                        ui.text("插值模式").text_size(12.0).text_color(c(TEXT_SOFT));
                    });
                    if ui.segmented(&mut self.mode_sel).children(|g| {
                        g.item("flow".to_string(), "光流插值（运动补偿）");
                        g.item("blend".to_string(), "交叉淡入（更省算力）");
                    }) {
                        self.cfg.flow_mode = self.mode_sel == "flow";
                    }
                    ui.text(if self.cfg.flow_mode {
                        "双向光流 + 加窗 splat，运动画面更平滑"
                    } else {
                        "A/B 帧直接按相位混合，快速但有重影"
                    })
                    .text_size(11.0)
                    .muted();
                });

                // 覆盖与捕获
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.column().w(84.0).children(|ui| {
                        ui.text("显示与捕获").text_size(12.0).text_color(c(TEXT_SOFT));
                    });
                    ui.switch(&mut self.cfg.fullscreen, "全屏覆盖（按显示器等比铺满）");
                    ui.switch(&mut self.cfg.cursor, "捕获鼠标指针");
                    ui.text("半透明置顶覆盖窗，鼠标点击直接穿透").text_size(11.0).muted();
                });

                // 锐化
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.column().w(84.0).children(|ui| {
                        ui.text("锐化强度").text_size(12.0).text_color(c(TEXT_SOFT));
                    });
                    ui.slider(&mut self.cfg.sharp, 0.0..=1.0).step(0.01).w(220.0);
                    ui.text(format!("{:.2}", self.cfg.sharp))
                        .text_size(11.5)
                        .mono()
                        .text_color(c(ACCENT))
                        .w(40.0);
                    ui.text("轻度 USM 锐化，0 = 关闭").text_size(11.0).muted();
                });

                // GPU
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.column().w(84.0).children(|ui| {
                        ui.text("GPU").text_size(12.0).text_color(c(TEXT_SOFT));
                    });
                    let mut sel = self.cfg.gpu.clone().unwrap_or_default();
                    let opts = self.gpu_options();
                    if ui.select(&mut sel, &opts).w(340.0).changed() {
                        let sel = sel.trim().to_string();
                        self.cfg.gpu = if sel.is_empty() { None } else { Some(sel) };
                    }
                    ui.text(if self.gpus.is_empty() {
                        "未枚举到 DX12 适配器，将按默认规则选择".to_string()
                    } else {
                        format!("检测到 {} 个 DX12 适配器", self.gpus.len())
                    })
                    .text_size(11.0)
                    .muted();
                });
            });

        // ---- 运行日志 ----
        let lines = logbus::snapshot();
        ui.column()
            .w_fill()
            .p(16)
            .rounded(16)
            .bg(c(SURFACE))
            .gap(10)
            .children(|ui| {
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    ui.text("运行日志").text_size(14.0).font_bold();
                    ui.text("控制台与实时管线共用的 log 输出（最多保留 400 行）")
                        .text_size(11.0)
                        .muted();
                });
                if lines.is_empty() {
                    ui.text("暂无日志：开始帧生成或运行测试后，这里会出现事件记录。")
                        .text_size(11.5)
                        .muted();
                } else {
                    ui.scroll().w_fill().h(170).stick_to_end().children(|ui| {
                        ui.column().w_fill().gap(3).children(|ui| {
                            for line in lines {
                                let lc = level_color(line.level);
                                ui.row().w_fill().gap(8).children(|ui| {
                                    ui.text(line.time)
                                        .text_size(10.5)
                                        .mono()
                                        .text_color(c(MUTED));
                                    ui.text(format!("{:<5}", line.level))
                                        .text_size(10.5)
                                        .mono()
                                        .text_color(lc);
                                    ui.text(line.message)
                                        .text_size(11.0)
                                        .text_color(c(TEXT_SOFT))
                                        .w_fill();
                                });
                            }
                        });
                    });
                }
            });
    }

    // ------------------------------------------------------------------
    // 页面：管线
    // ------------------------------------------------------------------

    fn page_pipeline(&mut self, ui: &mut Ui<'_>, snap: &LiveStats) {
        // 说明
        ui.row()
            .w_fill()
            .p(16)
            .rounded(16)
            .bg(c(SURFACE))
            .gap(12)
            .items_center()
            .children(|ui| {
                ui.row()
                    .w(36)
                    .h(36)
                    .rounded(10)
                    .items_center()
                    .justify_center()
                    .bg(c(ACCENT).alpha(0.14))
                    .children(|ui| {
                        ui.icon(IconName::Diagram).size(18.0).text_color(c(ACCENT));
                    });
                ui.column().w_fill().gap(2).children(|ui| {
                    ui.text("一帧捕获帧在 GPU 里的完整旅程").text_size(14.0).font_bold();
                    ui.text(
                        "按行从左到右读：第一行把帧送进 GPU 并生成亮度金字塔，第二行用双向光流算出每个像素的运动，第三行按相位 t 合成中间帧并呈现到覆盖窗。亮起的卡片表示该阶段正在工作。",
                    )
                    .text_size(11.5)
                    .muted();
                });
            });

        // 管线图
        let (cap_p, flow_p, comp_p) = if snap.phase == LivePhase::Running {
            (self.pulse_capture, self.pulse_flow, self.pulse_present)
        } else {
            (0.0, 0.0, 0.0)
        };
        ui.column()
            .w_fill()
            .p(12)
            .rounded(16)
            .bg(c(0x0B1525))
            .children(|ui| {
                ui.canvas(Sizing::FILL, PIPELINE_H)
                    .paint(move |p| paint_pipeline(p, flow_p, cap_p, comp_p));
            });

        // 调度状态
        let live = snap.phase == LivePhase::Running;
        let t_txt = if snap.pair_active {
            format!("{:.2}", snap.last_t)
        } else {
            "直通（无配对）".to_string()
        };
        let pend_txt = if snap.pair_active {
            format!("{} 项待输出", snap.pending)
        } else {
            "—".to_string()
        };
        ui.column()
            .w_fill()
            .p(16)
            .rounded(16)
            .bg(c(SURFACE))
            .gap(12)
            .children(|ui| {
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    ui.text("调度状态").text_size(14.0).font_bold();
                    ui.text("实时会话每 250 ms 采样一次，以下为最新快照")
                        .text_size(11.0)
                        .muted();
                    ui.spacer();
                    if live {
                        pill(ui, "实时更新中", c(TEAL));
                    } else {
                        pill(ui, phase_title(snap.phase), phase_color(snap.phase));
                    }
                });
                ui.row().w_fill().gap(10).children(|ui| {
                    mini_metric(ui, "当前相位 t", t_txt, c(AMBER));
                    mini_metric(ui, "配对队列", pend_txt, c(TEAL));
                    mini_metric(
                        ui,
                        "光流频率",
                        if live { format!("{:.1} 次/秒", snap.flow_fps) } else { "—".to_string() },
                        c(VIOLET),
                    );
                    mini_metric(
                        ui,
                        "生成帧率",
                        if live { format!("{:.1} 帧/秒", snap.gen_fps) } else { "—".to_string() },
                        c(BLUE),
                    );
                });
                ui.row().w_fill().gap(10).children(|ui| {
                    mini_metric(
                        ui,
                        "上传耗时",
                        if live { format!("{:.2} ms/帧", snap.upload_ms) } else { "—".to_string() },
                        c(AMBER),
                    );
                    mini_metric(
                        ui,
                        "录制+提交",
                        if live { format!("{:.2} ms/帧", snap.tick_ms) } else { "—".to_string() },
                        c(TEAL),
                    );
                    mini_metric(
                        ui,
                        "捕获 → 输出尺寸",
                        if snap.out_w > 0 {
                            format!("{}×{} → {}×{}", snap.capture_w, snap.capture_h, snap.out_w, snap.out_h)
                        } else {
                            "—".to_string()
                        },
                        c(VIOLET),
                    );
                    mini_metric(
                        ui,
                        "显示刷新率",
                        if snap.refresh_hz > 0 { format!("{} Hz", snap.refresh_hz) } else { "—".to_string() },
                        c(BLUE),
                    );
                });
                ui.row().w_fill().items_center().gap(8).children(|ui| {
                    ui.icon(IconName::Cpu).size(14.0).text_color(c(MUTED));
                    ui.text(if snap.gpu_name.is_empty() {
                        "GPU：尚未初始化（开始帧生成后显示）".to_string()
                    } else {
                        format!("GPU：{}", snap.gpu_name)
                    })
                    .text_size(11.5)
                    .muted()
                    .truncate();
                });
            });

        // 分阶段说明
        ui.column().w_fill().pt(4).children(|ui| {
            ui.text("分阶段说明").text_size(14.0).font_bold();
        });
        let groups: [(&[Stage], Color); 3] = [
            (&ROW1[..], c(ACCENT)),
            (&ROW2[..], c(TEAL)),
            (&ROW3[..], c(VIOLET)),
        ];
        let mut no = 1usize;
        for (row, color) in groups {
            for st in row {
                stage_detail_row(ui, no, st, color);
                no += 1;
            }
        }
    }

    // ------------------------------------------------------------------
    // 页面：窗口
    // ------------------------------------------------------------------

    fn page_windows(&mut self, ui: &mut Ui<'_>) {
        let current = self.cfg.target.clone();
        let total = self.windows.len();

        ui.row().w_fill().items_center().gap(8).children(|ui| {
            ui.column().w_fill().gap(2).children(|ui| {
                ui.text(format!("可见顶层窗口（{total} 个）")).text_size(15.0).font_bold();
                ui.text("点「设为目标」把它设为捕获对象；覆盖层会按该窗口的屏幕矩形对齐。")
                    .text_size(11.5)
                    .muted();
            });
            ui.text_input(&mut self.window_filter)
                .placeholder("按标题或 PID 过滤…")
                .icon(IconName::Search)
                .clearable()
                .w(240.0);
            if ui.button("刷新").small().outline().icon(IconName::Refresh).clicked() {
                self.refresh_windows();
                ui.toast("已刷新窗口列表").primary();
            }
        });

        let filter = self.window_filter.trim().to_lowercase();
        let rows: Vec<(String, u32, i32, i32, bool)> = self
            .windows
            .iter()
            .filter(|w| {
                filter.is_empty()
                    || w.title.to_lowercase().contains(&filter)
                    || w.pid.to_string().contains(&filter)
            })
            .map(|w| {
                (
                    w.title.clone(),
                    w.pid,
                    w.width,
                    w.height,
                    current.as_deref() == Some(w.title.as_str()),
                )
            })
            .collect();

        if rows.is_empty() {
            if self.windows.is_empty() {
                ui.empty("没有找到可见窗口")
                    .icon(IconName::Search)
                    .description("点右上角「刷新」重新枚举；最小化的窗口不会出现，请先恢复它。");
            } else {
                ui.empty("没有匹配的窗口")
                    .icon(IconName::Search)
                    .description("换一个关键词，或清空过滤框查看全部可见窗口。");
            }
            return;
        }

        ui.column().w_fill().gap(8).children(|ui| {
            for (title, pid, w, h, selected) in rows {
                let accent = if selected { c(ACCENT) } else { c(BLUE) };
                ui.row()
                    .w_fill()
                    .p(12)
                    .rounded(12)
                    .bg(if selected { c(SURFACE_2) } else { c(SURFACE) })
                    .gap(12)
                    .items_center()
                    .children(|ui| {
                        ui.row()
                            .w(34)
                            .h(34)
                            .rounded(9)
                            .items_center()
                            .justify_center()
                            .bg(accent.alpha(0.14))
                            .children(|ui| {
                                ui.icon(IconName::FloatingWindow).size(17.0).text_color(accent);
                            });
                        ui.column().w_fill().gap(2).children(|ui| {
                            ui.text(title.clone()).text_size(13.0).font_semibold().truncate();
                            ui.text(if w > 0 && h > 0 {
                                format!("{w}×{h} · PID {pid}")
                            } else {
                                format!("PID {pid}")
                            })
                            .text_size(11.0)
                            .muted();
                        });
                        if selected {
                            pill(ui, "当前目标", c(ACCENT));
                        } else if ui.button("设为目标").small().outline().clicked() {
                            self.cfg.target = Some(title.clone());
                            ui.toast(format!("已选择目标窗口：{}", truncate_chars(&title, 30)))
                                .success();
                        }
                    });
            }
        });
    }

    // ------------------------------------------------------------------
    // 页面：测试台
    // ------------------------------------------------------------------

    fn page_lab(&mut self, ui: &mut Ui<'_>, snap: &LiveStats) {
        let live_active = snap.phase.is_active();
        let busy = self.test_job.is_some();
        let can_run = !busy && !live_active;

        // ---- GPU 自测 ----
        ui.column()
            .w_fill()
            .p(16)
            .rounded(16)
            .bg(c(SURFACE))
            .gap(12)
            .children(|ui| {
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.row()
                        .w(32)
                        .h(32)
                        .rounded(9)
                        .items_center()
                        .justify_center()
                        .bg(c(TEAL).alpha(0.14))
                        .children(|ui| {
                            ui.icon(IconName::Flask).size(16.0).text_color(c(TEAL));
                        });
                    ui.column().w_fill().gap(2).children(|ui| {
                        ui.text("GPU 自测（合成帧）").text_size(14.0).font_bold();
                        ui.text("5 项固定检查：中点插值精度、双向光流、静态同帧恒等、端点精确等于 B 帧、遮挡兜底；320×240 合成帧，不依赖窗口捕获。")
                            .text_size(11.0)
                            .muted();
                    });
                    if ui
                        .button("运行自测")
                        .small()
                        .primary()
                        .icon(IconName::Play)
                        .disabled(!can_run)
                        .clicked()
                    {
                        self.start_selftest();
                    }
                });
                if matches!(self.test_job, Some(TestJob::SelfTest)) {
                    ui.row().items_center().gap(8).children(|ui| {
                        ui.icon(IconName::Loader).size(14.0).text_color(c(ACCENT));
                        ui.text("正在后台线程运行自测（首次会初始化 GPU，需要几秒）…")
                            .text_size(11.5)
                            .text_color(c(TEXT_SOFT));
                    });
                }
                if live_active && !busy {
                    ui.text("实时帧生成会话进行中：停止后才能运行 GPU 测试，避免两个负载争用同一块显卡。")
                        .text_size(11.0)
                        .muted();
                }
                if let Some(r) = &self.selftest {
                    render_selftest(ui, r);
                }
            });

        // ---- GPU 基准 ----
        ui.column()
            .w_fill()
            .p(16)
            .rounded(16)
            .bg(c(SURFACE))
            .gap(12)
            .children(|ui| {
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.row()
                        .w(32)
                        .h(32)
                        .rounded(9)
                        .items_center()
                        .justify_center()
                        .bg(c(VIOLET).alpha(0.14))
                        .children(|ui| {
                            ui.icon(IconName::Timer).size(16.0).text_color(c(VIOLET));
                        });
                    ui.column().w_fill().gap(2).children(|ui| {
                        ui.text("GPU 基准（合成帧）").text_size(14.0).font_bold();
                        ui.text("分别测量每个捕获帧的双向光流、每生成帧的插值（splat + resolve）与 CPU 上传耗时，估算 2× 帧生成的 GPU 吞吐上限。")
                            .text_size(11.0)
                            .muted();
                    });
                });
                ui.row().w_fill().items_center().gap(10).children(|ui| {
                    ui.text("分辨率").text_size(12.0).muted();
                    ui.number_input(&mut self.bench_w, 320..=3840).w(96.0);
                    ui.text("×").text_size(12.0).muted();
                    ui.number_input(&mut self.bench_h, 240..=2160).w(96.0);
                    ui.text("迭代次数").text_size(12.0).muted();
                    ui.number_input(&mut self.bench_iters, 3..=200).w(84.0);
                    ui.spacer();
                    if ui
                        .button("运行基准")
                        .small()
                        .primary()
                        .icon(IconName::Play)
                        .disabled(!can_run)
                        .clicked()
                    {
                        self.start_bench();
                    }
                });
                if matches!(self.test_job, Some(TestJob::Bench)) {
                    ui.row().items_center().gap(8).children(|ui| {
                        ui.icon(IconName::Loader).size(14.0).text_color(c(ACCENT));
                        ui.text(format!(
                            "正在后台线程运行基准（{}×{} × {} 次迭代）…",
                            self.bench_w, self.bench_h, self.bench_iters
                        ))
                        .text_size(11.5)
                        .text_color(c(TEXT_SOFT));
                    });
                }
                if let Some(b) = &self.bench {
                    render_bench(ui, b);
                }
            });

        if let Some(err) = &self.test_error {
            ui.alert(err.clone()).danger().title("测试出错");
        }
    }

    // ------------------------------------------------------------------
    // 页面：关于
    // ------------------------------------------------------------------

    fn page_about(&mut self, ui: &mut Ui<'_>) {
        ui.row()
            .w_fill()
            .p(20)
            .rounded(18)
            .bg(c(0x0F1C31))
            .gap(18)
            .items_center()
            .children(|ui| {
                if let Some(icon) = &self.icon {
                    ui.image(icon).size(96, 96);
                }
                ui.column().w_fill().gap(5).children(|ui| {
                    ui.row().items_center().gap(8).children(|ui| {
                        ui.text("quack-fg").text_size(24.0).font_bold();
                        pill(ui, &format!("v{APP_VERSION}"), c(BLUE));
                        pill(ui, "CPUI 0.4.3", c(ACCENT));
                        pill(ui, "Windows 10 / 11", c(TEAL));
                    });
                    ui.text("Windows 实时帧生成叠加层：抓取目标窗口，用 GPU 双向光流做运动补偿插帧，再把生成的中间帧呈现到置顶透明覆盖窗。")
                        .text_size(12.5)
                        .muted();
                    ui.text("这只橡皮鸭被「插」了两帧：图标里的青色残影就是光流中间帧的隐喻。界面本体用 CPUI（CPU 软件渲染的原生 GUI 框架）实现，GPU 只服务于帧生成管线。")
                        .text_size(12.0)
                        .muted();
                });
            });

        ui.row().w_fill().gap(14).children(|ui| {
            // 功能一览
            ui.column()
                .w_fill()
                .p(16)
                .rounded(16)
                .bg(c(SURFACE))
                .gap(8)
                .children(|ui| {
                    ui.text("功能一览").text_size(14.0).font_bold();
                    let bullets = [
                        "捕获：Windows Graphics Capture（WGC），只保留最新帧，旧帧不排队",
                        "光流：分层块匹配 → 中值滤波 → 逐像素细化 → 传播 → 一致性校验",
                        "合成：按相位 t 加窗 splat + 加权 resolve，可选锐化与交叉淡入",
                        "覆盖层：置顶、鼠标穿透、跟随目标窗口；Ctrl+Alt+Q 随时结束",
                        "控制台：实时帧率曲线、管线图、窗口选择、GPU 自测与基准",
                    ];
                    for b in bullets {
                        ui.row().w_fill().gap(6).items_start().children(|ui| {
                            dot(ui, c(ACCENT), 6.0);
                            ui.text(b).text_size(11.5).text_color(c(TEXT_SOFT)).w_fill();
                        });
                    }
                });
            // 命令行
            ui.column()
                .w_fill()
                .p(16)
                .rounded(16)
                .bg(c(SURFACE))
                .gap(8)
                .children(|ui| {
                    ui.text("命令行").text_size(14.0).font_bold();
                    let cmds = [
                        ("quack-fg", "打开本控制台（双击 exe 同理）"),
                        ("quack-fg gui --target 记事本", "带初始配置打开控制台"),
                        ("quack-fg --target 记事本 -m 2", "不经过界面，直接用 CLI 启动实时叠加"),
                        ("quack-fg selftest", "GPU 自测（5 项合成帧检查）"),
                        ("quack-fg bench --width 1920 --height 1080", "GPU 基准"),
                        ("quack-fg list-windows", "列出可见窗口标题"),
                    ];
                    for (cmd, desc) in cmds {
                        ui.column().w_fill().gap(1).children(|ui| {
                            ui.text(cmd).text_size(11.0).mono().text_color(c(ACCENT));
                            ui.text(desc).text_size(10.5).muted();
                        });
                    }
                });
        });

        hint_box(
            ui,
            IconName::Info,
            "使用提示",
            "选择目标窗口后点击「开始帧生成」；覆盖窗运行在独立工作线程，关闭覆盖窗或按 Ctrl+Alt+Q 即可结束。测试台的 GPU 自测与基准同样在后台线程运行，不会卡住界面。",
        );
    }

    // ------------------------------------------------------------------
    // 整体布局
    // ------------------------------------------------------------------

    fn render(&mut self, ui: &mut Ui<'_>) {
        ui.row().w_fill().h_fill().bg(c(BG)).gap(0).children(|ui| {
            self.render_sidebar(ui);
            ui.column().w_fill().h_fill().gap(0).children(|ui| {
                self.render_topbar(ui);
                ui.column().w_fill().h_fill().p(22).gap(0).children(|ui| {
                    let snap = self.snap.clone();
                    ui.scroll()
                        .w_fill()
                        .h_fill()
                        .scrollbar(Scrollbar::Auto)
                        .children(|ui| {
                            ui.column()
                                .w_fill()
                                .gap(14)
                                .pr(6)
                                .pb(10)
                                .children(|ui| match self.tab {
                                    Tab::Console => self.page_console(ui, &snap),
                                    Tab::Pipeline => self.page_pipeline(ui, &snap),
                                    Tab::Windows => self.page_windows(ui),
                                    Tab::Lab => self.page_lab(ui, &snap),
                                    Tab::About => self.page_about(ui),
                                });
                        });
                });
            });
        });
    }
}

impl App for QuackApp {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        self.tick();

        // 命令行 `gui --autostart / --autorun`：首帧执行一次
        if self.pending_autostart {
            self.pending_autostart = false;
            self.start_live();
        }
        if let Some(a) = self.pending_autorun.take() {
            match a {
                Autorun::Selftest => self.start_selftest(),
                Autorun::Bench => self.start_bench(),
            }
        }

        self.render(ui);

        for (msg, kind) in std::mem::take(&mut self.toasts) {
            let t = ui.toast(msg);
            match kind {
                ToastKind::Info => {
                    t.primary();
                }
                ToastKind::Success => {
                    t.success();
                }
                ToastKind::Warn => {
                    t.warning();
                }
                ToastKind::Danger => {
                    t.danger();
                }
            }
        }

        let active = self.snap.phase.is_active() || self.test_job.is_some();
        ui.request_repaint_after(Duration::from_millis(if active { 50 } else { 300 }));
    }
}

/// 启动 CPUI 控制台。
///
/// `start_tab` 决定首屏页面；`autostart` 在控制台打开后立即开始实时帧生成（需要 target）；
/// `autorun` 在控制台打开后立即在后台线程运行 GPU 自测或基准。
pub fn run(
    cfg: Config,
    start_tab: GuiTab,
    autostart: bool,
    autorun: Option<Autorun>,
) -> anyhow::Result<()> {
    logbus::install();
    detach_console_if_owned();
    let app = QuackApp::new(cfg, Tab::from(start_tab), autostart, autorun);
    // 期望 1280×860 逻辑像素；在缩放较大的小屏（如 1080p@150%）上自动收进工作区，避免窗口超出屏幕底部。
    let (w, h) = fitted_size(1280.0, 860.0);
    let min_w = 1000.0f32.min(w);
    let min_h = 660.0f32.min(h);
    let mut options = Options::new(APP_TITLE)
        .size(w, h)
        .min_size(min_w, min_h)
        .centered()
        .theme(quack_theme());
    if let Some(icon) = app.window_icon() {
        options = options.icon(icon);
    }
    cpui::run(options, app).map_err(|e| anyhow::anyhow!("CPUI 窗口运行失败：{e}"))
}

/// 双击 exe（或从资源管理器启动）时本进程会自带一个控制台窗口，进入 GUI 后把它关掉；
/// 只有当控制台是本进程独占时才分离，从已有终端里 `quack-fg gui` 启动时不打断该终端。
fn detach_console_if_owned() {
    #[cfg(windows)]
    {
        use windows::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
        // SAFETY: 只查询挂在本控制台上的进程数；数组在调用期间有效。
        unsafe {
            let mut pids = [0u32; 8];
            let n = GetConsoleProcessList(&mut pids);
            if n > 0 && (n as usize) <= pids.len() {
                let _ = FreeConsole();
            }
        }
    }
}

/// 把期望的逻辑像素尺寸收进当前显示器工作区（留 24px 边距）。
fn fitted_size(desired_w: f32, desired_h: f32) -> (f32, f32) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::UI::HiDpi::GetDpiForSystem;
        use windows::Win32::UI::WindowsAndMessaging::{
            SystemParametersInfoW, SPI_GETWORKAREA, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
        };
        // SAFETY: 只做查询；传入的 RECT 指针在调用期间有效，API 只写入该结构。
        unsafe {
            let mut rc = RECT::default();
            let ok = SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                Some(&mut rc as *mut RECT as *mut core::ffi::c_void),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            );
            if ok.is_ok() {
                let dpi = GetDpiForSystem();
                let scale = if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 };
                let ww = (rc.right - rc.left) as f32 / scale;
                let wh = (rc.bottom - rc.top) as f32 / scale;
                if ww > 200.0 && wh > 200.0 {
                    let w = desired_w.min((ww - 24.0).max(900.0));
                    let h = desired_h.min((wh - 24.0).max(600.0));
                    return (w, h);
                }
            }
        }
    }
    (desired_w, desired_h)
}

// ---------------------------------------------------------------------------
// 管线阶段数据
// ---------------------------------------------------------------------------

struct Stage {
    title: &'static str,
    tag: &'static str,
    /// 卡片内短描述（每行 ≤ ~10 个全角字，窄窗下自动省略）。
    desc: &'static [&'static str],
    /// 「分阶段说明」里的完整说明。
    detail: &'static str,
}

const ROW1: [Stage; 4] = [
    Stage {
        title: "窗口捕获",
        tag: "capture.rs",
        desc: &["WGC 抓取目标窗口，", "只留最新一帧，", "积压直接丢弃。"],
        detail: "通过 Windows Graphics Capture 抓取目标窗口画面；新帧到达即覆盖单槽邮箱，来不及消费的旧帧被直接丢弃，延迟保持有界。",
    },
    Stage {
        title: "单槽邮箱",
        tag: "mailbox",
        desc: &["只保存最新一帧，", "抓取与消费互不阻塞。"],
        detail: "邮箱只保留最新一帧：帧生成线程来不及消费时，中间帧被直接替换掉，不会出现排队越跑越慢的积压。",
    },
    Stage {
        title: "上传双槽",
        tag: "FrameGen::upload",
        desc: &["A/B 两帧交替上传，", "记录 CPU 上传耗时。"],
        detail: "每个捕获帧按 A/B 双槽交替上传到 GPU 纹理（CPU → GPU 拷贝），同时记录上传耗时；新帧成为 B 帧、上一帧成为 A 帧，组成插值对。",
    },
    Stage {
        title: "亮度金字塔",
        tag: "luma_*.wgsl",
        desc: &["生成亮度图与", "两级降采样缩略图。"],
        detail: "先把 A/B 颜色帧转为亮度图，再逐级降采样出 1/2 与 1/4 分辨率缩略图，供块匹配从粗到细搜索大位移。",
    },
];

const ROW2: [Stage; 5] = [
    Stage {
        title: "分层块匹配",
        tag: "flow.wgsl",
        desc: &["粗→中→细块匹配，", "解前向与后向光流。"],
        detail: "在 1/4 分辨率做全搜索（±16 格 ≈ 全分辨率 ±64 像素），再在 1/2 分辨率（±4）与全分辨率（±2）逐级细化；A→B 与 B→A 各算一遍。",
    },
    Stage {
        title: "中值滤波",
        tag: "smooth.wgsl",
        desc: &["3×3 中值去掉", "孤立错误矢量。"],
        detail: "对全分辨率块光流做 3×3 中值滤波，去掉孤立的错误矢量，同时不把运动边界糊掉。",
    },
    Stage {
        title: "逐像素细化",
        tag: "refine.wgsl",
        desc: &["每像素在 ±1 邻域", "重搜更优矢量。"],
        detail: "把块光流展开到逐像素：每个像素在平滑后的矢量附近做 ±1 像素的小窗口搜索，挑代价最低的位移，输出稠密 W×H 光流场。",
    },
    Stage {
        title: "矢量传播",
        tag: "propagate.wgsl",
        desc: &["把邻域可靠矢量", "移植到物体边缘。"],
        detail: "4 组、每组两次的往返传播：把邻近像素更准确的矢量接枝到物体边缘与纹理稀疏处，提升边界处的光流精度。",
    },
    Stage {
        title: "有效性掩码",
        tag: "validate.wgsl",
        desc: &["前后向一致性 +", "光度校验定遮挡。"],
        detail: "用前向/后向一致性误差与光度误差判断每个像素的运动是否可靠，生成 A 侧与 B 侧的遮挡/失效掩码。",
    },
];

const ROW3: [Stage; 4] = [
    Stage {
        title: "加窗 splat",
        tag: "splat.wgsl",
        desc: &["按相位 t 加窗，", "把 A、B 像素撒入", "累积缓冲。"],
        detail: "按相位 t 与前反向光流，把 A 帧（权重 t）和 B 帧（权重 1−t）的像素用可分离窗函数散布（splat）进累积缓冲；仅光流模式运行。",
    },
    Stage {
        title: "解析合成",
        tag: "resolve.wgsl",
        desc: &["归一化累积缓冲，", "遮挡取有效一侧，", "全失效回退淡入。"],
        detail: "累积颜色除以累积权重得到中间帧；遮挡像素只用有效一侧，两侧都不可靠时回退到 A/B 交叉淡入（或最近帧）；淡入模式整帧走回退。",
    },
    Stage {
        title: "锐化 blit",
        tag: "blit.wgsl",
        desc: &["可选 USM 锐化，", "等比送进交换链。"],
        detail: "按锐化强度做轻度 USM 锐化，并按等比（aspect-fit）blit 到覆盖窗交换链；锐化为 0 时等价于纯拷贝。",
    },
    Stage {
        title: "覆盖层呈现",
        tag: "overlay.rs",
        desc: &["置顶、点击穿透、", "跟随目标窗口对齐。"],
        detail: "无边框置顶的透明覆盖窗，鼠标点击穿透到下层；按目标窗口的 DWM 扩展边框对齐并随窗口移动/缩放跟随，关闭覆盖窗或按热键即结束会话。",
    },
];

const PIPELINE_H: f32 = 392.0;

fn paint_pipeline(p: &mut Painter<'_>, flow_pulse: f32, cap_pulse: f32, comp_pulse: f32) {
    let (w, _h) = p.size();
    if w < 80.0 {
        return;
    }
    let pad = 4.0f32;
    let card_h = 96.0f32;
    let row_gap = 46.0f32;
    let gap_x = 16.0f32;
    let inner_w = (w - pad * 2.0).max(120.0);

    // 每张卡片的矩形
    let counts = [ROW1.len(), ROW2.len(), ROW3.len()];
    let mut rects: Vec<Vec<Rect>> = Vec::with_capacity(3);
    for (r, &n) in counts.iter().enumerate() {
        let nf = n as f32;
        let cw = ((inner_w - gap_x * (nf - 1.0)) / nf).max(10.0);
        let y = pad + r as f32 * (card_h + row_gap);
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(Rect::new(pad + i as f32 * (cw + gap_x), y, cw, card_h));
        }
        rects.push(v);
    }

    let rows: [(&[Stage], f32, Color); 3] = [
        (&ROW1[..], cap_pulse, c(ACCENT)),
        (&ROW2[..], flow_pulse, c(TEAL)),
        (&ROW3[..], comp_pulse, c(VIOLET)),
    ];
    let arrow_base = c(0x3A4E73);

    // 先画连接线与箭头（在卡片下层），再画卡片
    let mut no = 1usize;
    for (r, (row, pulse, color)) in rows.iter().enumerate() {
        let pulse = *pulse;
        let color = *color;
        let rs = &rects[r];
        let col = arrow_base.mix(color, 0.18 + 0.62 * pulse.clamp(0.0, 1.0));
        // 行内箭头
        for i in 0..rs.len() {
            let a = rs[i];
            if i + 1 < rs.len() {
                let b = rs[i + 1];
                arrow(
                    p,
                    (a.x + a.w, a.y + a.h * 0.5),
                    (b.x - 2.0, b.y + b.h * 0.5),
                    col,
                );
            } else if r + 1 < rows.len() {
                // 行尾折返：向下 → 向左 → 向下进入下一行第一张卡片
                let b = rects[r + 1][0];
                let x1 = a.x + a.w * 0.5;
                let mid_y = a.y + a.h + row_gap * 0.5;
                let x2 = b.x + b.w * 0.5;
                p.line((x1, a.y + a.h), (x1, mid_y), 1.6, col);
                p.line((x1, mid_y), (x2, mid_y), 1.6, col);
                arrow(p, (x2, mid_y), (x2, b.y - 2.0), col);
            }
        }
        for (i, st) in row.iter().enumerate() {
            paint_stage_card(p, rs[i], no + i, st, pulse, color);
        }
        no += row.len();
    }
}

fn paint_stage_card(p: &mut Painter<'_>, r: Rect, no: usize, st: &Stage, glow: f32, color: Color) {
    let g = glow.clamp(0.0, 1.0);
    let border = c(LINE).mix(color, 0.20 + 0.72 * g);
    let fill = c(SURFACE).mix(color, 0.02 + 0.11 * g);
    p.rounded(r, 10.0, border);
    p.rounded(
        Rect::new(r.x + 1.0, r.y + 1.0, r.w - 2.0, r.h - 2.0),
        9.0,
        fill,
    );

    // 序号徽标
    let badge = Rect::new(r.x + 9.0, r.y + 9.0, 18.0, 18.0);
    p.rounded(badge, 5.0, color.alpha(0.20 + 0.25 * g));
    let num = format!("{no}");
    let nf = Font::ui(10.5).bold();
    let nw = p.measure(nf, &num);
    p.text(nf, (badge.x + (18.0 - nw) * 0.5, badge.y + 2.6), num, color);

    // 右上角着色器标签
    let tag_font = Font::mono(8.5);
    let tag = fit_text(p, tag_font, st.tag, (r.w * 0.5).max(24.0));
    let tw = p.measure(tag_font, &tag);
    p.text(tag_font, (r.x + r.w - 9.0 - tw, r.y + 15.0), tag, c(MUTED));

    // 标题
    let title_font = Font::ui(12.5).bold();
    let title = fit_text(p, title_font, st.title, (r.w - 33.0 - 9.0 - tw - 8.0).max(20.0));
    p.text(title_font, (r.x + 33.0, r.y + 11.0), title, c(TEXT));

    // 分隔线
    p.line(
        (r.x + 9.0, r.y + 33.0),
        (r.x + r.w - 9.0, r.y + 33.0),
        1.0,
        c(LINE),
    );

    // 描述行
    let df = Font::ui(10.0);
    let max_w = (r.w - 18.0).max(10.0);
    for (k, line) in st.desc.iter().enumerate() {
        let t = fit_text(p, df, line, max_w);
        p.text(df, (r.x + 9.0, r.y + 39.0 + k as f32 * 14.0), t, c(TEXT_SOFT));
    }
}

/// 按测量宽度截断文本并加 “…”（全角/半角都按实际像素宽度判断）。
fn fit_text(p: &Painter<'_>, font: Font, text: &str, max_w: f32) -> String {
    if p.measure(font, text) <= max_w {
        return text.to_string();
    }
    let mut out = String::new();
    for ch in text.chars() {
        let mut trial = out.clone();
        trial.push(ch);
        trial.push('…');
        if p.measure(font, &trial) > max_w {
            break;
        }
        out.push(ch);
    }
    out.push('…');
    out
}

fn arrow(p: &mut Painter<'_>, from: (f32, f32), to: (f32, f32), color: Color) {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let len = (dx * dx + dy * dy).sqrt();
    if len < 0.5 {
        return;
    }
    let (ux, uy) = (dx / len, dy / len);
    p.line(from, to, 1.6, color);
    let head = 6.0f32;
    for s in [-1.0f32, 1.0] {
        let a = s * 0.55;
        let (ca, sa) = (a.cos(), a.sin());
        let hx = (-ux * ca + uy * sa) * head;
        let hy = (-ux * sa - uy * ca) * head;
        p.line(to, (to.0 + hx, to.1 + hy), 1.6, color);
    }
}

// ---------------------------------------------------------------------------
// 帧率曲线
// ---------------------------------------------------------------------------

fn paint_fps_chart(p: &mut Painter<'_>, history: &[FpsSample], refresh_hz: u32) {
    let (w, h) = p.size();
    if w < 60.0 || h < 40.0 {
        return;
    }
    p.rect(Rect::new(0.0, 0.0, w, h), c(0x0B1424));
    let (pl, pr, pt, pb) = (42.0f32, 10.0f32, 12.0f32, 20.0f32);
    let cw = (w - pl - pr).max(1.0);
    let ch = (h - pt - pb).max(1.0);
    let grid = c(0x1A2942);
    let muted = c(MUTED);
    let font = Font::ui(9.5);

    let span = HISTORY_CAP as f32 * SAMPLE_SECS;
    let t_end = history.last().map(|s| s.t).unwrap_or(span);
    let mut peak = 10.0f32;
    for s in history {
        peak = peak.max(s.capture_fps).max(s.present_fps).max(s.gen_fps);
    }
    let y_max = nice_ceil(peak * 1.15);

    // 水平网格 + y 轴刻度
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let y = pt + ch * (1.0 - frac);
        p.line((pl, y), (pl + cw, y), 1.0, grid);
        let label = format!("{:.0}", y_max * frac);
        let lw = p.measure(font, &label);
        p.text(font, (pl - lw - 6.0, y - 5.5), label, muted);
    }

    // 刷新率参考虚线
    if refresh_hz > 0 && (refresh_hz as f32) < y_max {
        let y = pt + ch * (1.0 - refresh_hz as f32 / y_max);
        let mut x = pl + 2.0;
        while x < pl + cw - 2.0 {
            p.line((x, y), ((x + 4.0).min(pl + cw), y), 1.0, c(0x50658F));
            x += 9.0;
        }
        let label = format!("{refresh_hz} Hz");
        let lw = p.measure(font, &label);
        p.text(font, (pl + cw - lw - 4.0, y - 12.0), label, c(0x8CA2CC));
    }

    // x 轴两端标注
    p.text(font, (pl, h - 16.0), "60 秒前", muted);
    let nowl = p.measure(font, "现在");
    p.text(font, (pl + cw - nowl, h - 16.0), "现在", muted);

    if history.is_empty() {
        let msg = "开始帧生成后，这里显示 捕获 / 输出 / 生成帧率 的实时曲线";
        let f = Font::ui(11.5);
        let mw = p.measure(f, msg);
        p.text(f, (pl + (cw - mw) * 0.5, pt + ch * 0.5 - 7.0), msg, muted);
        return;
    }

    let x_of = |t: f32| pl + ((t - (t_end - span)) / span).clamp(0.0, 1.0) * cw;
    let y_of = |v: f32| pt + ch * (1.0 - (v / y_max).clamp(0.0, 1.0));

    // 输出帧率下方淡填充
    if history.len() >= 2 {
        let mut path = Path::new();
        let x0 = x_of(history[0].t);
        path.move_to(x0, pt + ch);
        let mut last_x = x0;
        for s in history {
            let x = x_of(s.t);
            path.line_to(x, y_of(s.present_fps));
            last_x = x;
        }
        path.line_to(last_x, pt + ch);
        path.close();
        let teal = c(TEAL);
        p.fill_path(&path, FillRule::NonZero, teal.alpha(0.10));
    }

    // 三条折线：生成（紫）、捕获（琥珀）、输出（青）
    let series: [(fn(&FpsSample) -> f32, Color, f32); 3] = [
        (|s| s.gen_fps, c(VIOLET), 1.4),
        (|s| s.capture_fps, c(AMBER), 1.6),
        (|s| s.present_fps, c(TEAL), 1.8),
    ];
    for (get, color, width) in series {
        let mut prev: Option<(f32, f32)> = None;
        for s in history {
            let pt2 = (x_of(s.t), y_of(get(s)));
            if let Some(pv) = prev {
                p.line(pv, pt2, width, color);
            }
            prev = Some(pt2);
        }
    }
}

fn nice_ceil(v: f32) -> f32 {
    if !v.is_finite() || v <= 1.0 {
        return 1.0;
    }
    let exp = v.log10().floor();
    let base = 10f32.powf(exp);
    let f = v / base;
    let m = if f <= 1.0 {
        1.0
    } else if f <= 2.0 {
        2.0
    } else if f <= 2.5 {
        2.5
    } else if f <= 5.0 {
        5.0
    } else {
        10.0
    };
    m * base
}

// ---------------------------------------------------------------------------
// 测试台渲染
// ---------------------------------------------------------------------------

fn render_selftest(ui: &mut Ui<'_>, r: &SelftestReport) {
    ui.column().w_fill().gap(8).children(|ui| {
        ui.row().w_fill().items_center().gap(8).children(|ui| {
            if r.passed() {
                pill(ui, "全部通过", c(GREEN));
            } else {
                pill(ui, &format!("{} 项未通过", r.failures), c(RED));
            }
            ui.text(format!("{} · {}", r.adapter, r.backend))
                .text_size(11.0)
                .muted()
                .truncate();
        });
        for ck in &r.checks {
            ui.row()
                .w_fill()
                .p(10)
                .rounded(10)
                .bg(c(SURFACE_2))
                .gap(10)
                .items_center()
                .children(|ui| {
                    let (ic, col) = if ck.pass {
                        (IconName::Check, c(GREEN))
                    } else {
                        (IconName::Close, c(RED))
                    };
                    ui.row()
                        .w(22)
                        .h(22)
                        .rounded(11)
                        .items_center()
                        .justify_center()
                        .bg(col.alpha(0.16))
                        .children(|ui| {
                            ui.icon(ic).size(13.0).text_color(col);
                        });
                    ui.text(format!("#{}", ck.id))
                        .text_size(11.0)
                        .mono()
                        .muted()
                        .w(24.0);
                    ui.text(ck.name).text_size(12.5).font_semibold().w(250.0);
                    ui.text(ck.detail.clone())
                        .text_size(11.0)
                        .muted()
                        .w_fill()
                        .truncate();
                });
        }
        ui.text("控制台输出")
            .text_size(11.5)
            .font_semibold()
            .text_color(c(TEXT_SOFT));
        ui.scroll().w_fill().h(150).children(|ui| {
            ui.column().w_fill().gap(3).children(|ui| {
                for line in &r.log {
                    ui.text(line.clone())
                        .text_size(10.5)
                        .mono()
                        .text_color(c(TEXT_SOFT))
                        .w_fill();
                }
            });
        });
    });
}

fn render_bench(ui: &mut Ui<'_>, b: &BenchReport) {
    ui.column().w_fill().gap(10).pt(2).children(|ui| {
        ui.text(format!(
            "{} · {} · {}×{} · {} 次迭代",
            b.adapter, b.backend, b.width, b.height, b.iters
        ))
        .text_size(11.0)
        .muted()
        .truncate();

        let budget = b.frame_budget_ms();
        let max_ms = b.flow_ms.max(b.interp_ms).max(b.upload_ms).max(budget).max(0.001);
        let rows: [(&str, f64, u32); 4] = [
            ("光流 flow（每捕获帧，A→B + B→A）", b.flow_ms, TEAL),
            ("插值 interp（每生成帧，splat + resolve）", b.interp_ms, VIOLET),
            ("上传 upload（每捕获帧）", b.upload_ms, ACCENT),
            ("2× 帧生成合计（flow + 2·interp）", budget, BLUE),
        ];
        for (label, ms, hex) in rows {
            ui.row().w_fill().items_center().gap(10).children(|ui| {
                ui.text(label)
                    .text_size(11.5)
                    .text_color(c(TEXT_SOFT))
                    .w(270.0);
                let frac = ((ms / max_ms) as f32).clamp(0.004, 1.0);
                let color = c(hex);
                ui.canvas(Sizing::FILL, 8.0).paint(move |p| {
                    let (w, h) = p.size();
                    p.rounded(Rect::new(0.0, 0.0, w, h), 4.0, c(0x16243A));
                    p.rounded(
                        Rect::new(0.0, 0.0, (w * frac).max(4.0), h),
                        4.0,
                        color,
                    );
                });
                ui.text(format!("{ms:.3} ms"))
                    .text_size(11.5)
                    .font_semibold()
                    .tabular_nums(true)
                    .w(84.0)
                    .text_align(Align::End);
            });
        }

        ui.row()
            .w_fill()
            .p(10)
            .rounded(10)
            .bg(c(SURFACE_2))
            .gap(8)
            .items_center()
            .children(|ui| {
                ui.icon(IconName::Zap).size(15.0).text_color(c(ACCENT));
                ui.text(format!(
                    "2× 帧生成每捕获帧 GPU 成本 ≈ {:.3} ms → 理论上限 ≈ {:.0} 捕获帧/秒（{:.0} 输出帧/秒）",
                    budget,
                    b.max_capture_fps(),
                    b.max_capture_fps() * 2.0
                ))
                .text_size(12.0)
                .font_semibold();
            });
        ui.text("参考：60 Hz 显示器每输出帧预算约 16.7 ms，144 Hz 约 6.9 ms。成本高于预算时插帧会拖慢输出，需要降低捕获分辨率或插帧倍率。")
            .text_size(10.5)
            .muted();
    });
}

// ---------------------------------------------------------------------------
// 小部件与工具函数
// ---------------------------------------------------------------------------

fn page_meta(tab: Tab) -> (&'static str, &'static str) {
    match tab {
        Tab::Console => ("控制台", "实时帧生成状态、帧率曲线、运行日志，以及目标窗口与插帧参数配置。"),
        Tab::Pipeline => ("管线", "从捕获到覆盖层呈现的 13 个 GPU 阶段，以及实时调度状态。"),
        Tab::Windows => ("窗口", "当前桌面上的可见顶层窗口：挑选一个作为捕获目标。"),
        Tab::Lab => ("测试台", "在后台线程运行 GPU 自测与基准，验证光流与插值质量、估算吞吐上限。"),
        Tab::About => ("关于", "quack-fg 是什么、怎么用命令行启动，以及界面所用的技术。"),
    }
}

fn dot(ui: &mut Ui<'_>, color: Color, size: f32) {
    ui.canvas(size, size).paint(move |p| {
        p.rounded(Rect::new(0.0, 0.0, size, size), size * 0.5, color);
    });
}

fn pill(ui: &mut Ui<'_>, text: &str, color: Color) {
    ui.row()
        .px(8)
        .h(21)
        .items_center()
        .rounded(10)
        .bg(color.alpha(0.16))
        .children(|ui| {
            ui.text(text.to_string()).text_size(10.5).font_medium().text_color(color);
        });
}

fn legend_dot(ui: &mut Ui<'_>, color: Color, label: &str) {
    ui.row().items_center().gap(5).children(|ui| {
        dot(ui, color, 8.0);
        ui.text(label).text_size(11.0).muted();
    });
}

fn legend_dash(ui: &mut Ui<'_>, label: &str) {
    ui.row().items_center().gap(5).children(|ui| {
        ui.canvas(18.0, 8.0).paint(|p| {
            for k in 0..3 {
                let x = k as f32 * 6.0;
                p.line((x, 4.0), (x + 4.0, 4.0), 1.2, c(0x8CA2CC));
            }
        });
        ui.text(label.to_string()).text_size(11.0).muted();
    });
}

fn stat_card(ui: &mut Ui<'_>, icon: IconName, color: Color, label: &str, value: String, sub: String) {
    ui.column()
        .w_fill()
        .p(15)
        .rounded(14)
        .bg(c(SURFACE))
        .gap(7)
        .children(|ui| {
            ui.row().w_fill().items_center().gap(8).children(|ui| {
                ui.row()
                    .w(28)
                    .h(28)
                    .items_center()
                    .justify_center()
                    .rounded(8)
                    .bg(color.alpha(0.14))
                    .children(|ui| {
                        ui.icon(icon).size(15.0).text_color(color);
                    });
                ui.text(label).text_size(12.0).muted();
            });
            ui.text(value).text_size(22.0).font_bold().tabular_nums(true);
            ui.text(sub).text_size(11.0).muted().truncate();
        });
}

fn mini_metric(ui: &mut Ui<'_>, label: &str, value: String, color: Color) {
    ui.column()
        .w_fill()
        .p(12)
        .rounded(12)
        .bg(c(SURFACE_2))
        .gap(3)
        .children(|ui| {
            ui.row().items_center().gap(6).children(|ui| {
                dot(ui, color, 6.0);
                ui.text(label).text_size(10.5).muted();
            });
            ui.text(value)
                .text_size(15.0)
                .font_bold()
                .tabular_nums(true)
                .truncate();
        });
}

fn hint_box(ui: &mut Ui<'_>, icon: IconName, title: &str, desc: &str) {
    ui.row()
        .w_fill()
        .p(14)
        .rounded(12)
        .bg(c(0x0E192B))
        .gap(10)
        .items_center()
        .children(|ui| {
            ui.icon(icon).size(20.0).text_color(c(MUTED));
            ui.column().w_fill().gap(2).children(|ui| {
                ui.text(title).text_size(12.5).font_semibold().text_color(c(TEXT_SOFT));
                ui.text(desc).text_size(11.0).muted();
            });
        });
}

fn stage_detail_row(ui: &mut Ui<'_>, no: usize, st: &Stage, color: Color) {
    ui.row()
        .w_fill()
        .p(12)
        .rounded(12)
        .bg(c(SURFACE))
        .gap(12)
        .children(|ui| {
            ui.row()
                .w(26)
                .h(26)
                .rounded(8)
                .items_center()
                .justify_center()
                .bg(color.alpha(0.16))
                .children(|ui| {
                    ui.text(format!("{no:02}"))
                        .text_size(11.0)
                        .font_bold()
                        .text_color(color)
                        .tabular_nums(true);
                });
            ui.column().w_fill().gap(2).children(|ui| {
                ui.row().items_center().gap(8).children(|ui| {
                    ui.text(st.title).text_size(12.5).font_semibold();
                    ui.text(st.tag).text_size(10.5).mono().text_color(c(MUTED));
                });
                ui.text(st.detail).text_size(11.5).muted();
            });
        });
}

fn phase_color(p: LivePhase) -> Color {
    match p {
        LivePhase::Starting | LivePhase::Stopping => c(AMBER),
        LivePhase::Running => c(TEAL),
        LivePhase::Stopped => c(MUTED),
        LivePhase::Failed => c(RED),
    }
}

fn phase_title(p: LivePhase) -> &'static str {
    match p {
        LivePhase::Starting => "启动中",
        LivePhase::Running => "运行中",
        LivePhase::Stopping => "正在停止",
        LivePhase::Stopped => "未运行",
        LivePhase::Failed => "失败",
    }
}

fn phase_icon(p: LivePhase) -> IconName {
    match p {
        LivePhase::Starting | LivePhase::Stopping => IconName::Loader,
        LivePhase::Running => IconName::Play,
        LivePhase::Stopped => IconName::Monitor,
        LivePhase::Failed => IconName::Warning,
    }
}

fn level_color(level: log::Level) -> Color {
    match level {
        log::Level::Error => c(RED),
        log::Level::Warn => c(AMBER),
        log::Level::Info => c(TEAL),
        log::Level::Debug | log::Level::Trace => c(MUTED),
    }
}

fn hero_title(snap: &LiveStats) -> String {
    match snap.phase {
        LivePhase::Starting => "正在启动帧生成…".to_string(),
        LivePhase::Running => format!("正在为「{}」生成插帧", short_title(&snap.target_title)),
        LivePhase::Stopping => "正在停止帧生成…".to_string(),
        LivePhase::Stopped => "待机 — 选择目标窗口与参数后开始".to_string(),
        LivePhase::Failed => "帧生成未能启动".to_string(),
    }
}

fn hero_sub(snap: &LiveStats) -> String {
    match snap.phase {
        LivePhase::Starting | LivePhase::Stopping => snap.detail.clone(),
        LivePhase::Running => format!(
            "{}×{} → {}×{} @ {} Hz · {}× {} · 锐化 {:.2} · {}",
            snap.capture_w,
            snap.capture_h,
            snap.out_w,
            snap.out_h,
            snap.refresh_hz,
            snap.multiplier,
            if snap.flow_mode { "光流插值" } else { "交叉淡入" },
            snap.sharp,
            if snap.gpu_name.is_empty() {
                "GPU 初始化中".to_string()
            } else {
                truncate_chars(&snap.gpu_name, 34)
            },
        ),
        LivePhase::Stopped => {
            if snap.detail.is_empty() {
                "覆盖窗按 Ctrl+Alt+Q 可随时结束；开始后可在「管线」页看每一帧的流动过程。".to_string()
            } else {
                format!("{} · 可调整配置后再次开始", snap.detail)
            }
        }
        LivePhase::Failed => snap.detail.clone(),
    }
}

fn short_title(t: &str) -> String {
    let t = t.trim();
    if t.is_empty() {
        return "未命名窗口".to_string();
    }
    truncate_chars(t, 24)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn fmt_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2} M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1} k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn fmt_duration(secs: f32) -> String {
    let s = secs.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
    } else {
        format!("{:02}:{:02}", s / 60, s % 60)
    }
}