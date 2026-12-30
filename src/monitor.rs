//! 运行期监控数据：实时帧生成线程与 CPUI 控制台之间唯一的共享状态。
//!
//! 实时管线（[`crate::app`]）在每个阶段与每 250 ms 采样点更新 [`LiveStats`]；
//! CPUI 界面只做 `snapshot()` 读取，不直接接触 GPU / 捕获资源。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::cli::RunArgs;

/// 实时曲线的采样间隔（秒）与环形缓冲容量（240 × 0.25 s = 60 s）。
pub const SAMPLE_SECS: f32 = 0.25;
pub const HISTORY_CAP: usize = 240;

/// 实时管线所处阶段。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LivePhase {
    /// 已启动：正在定位目标窗口 / 创建覆盖窗 / 初始化 GPU。
    Starting,
    /// 正在捕获并呈现插帧输出。
    Running,
    /// 已请求停止，等待工作线程退出。
    Stopping,
    /// 已停止（正常退出、热键结束或目标窗口关闭）。
    #[default]
    Stopped,
    /// 启动或运行失败，原因见 [`LiveStats::detail`]。
    Failed,
}

impl LivePhase {
    /// 是否处于"会话进行中"（含启动与正在停止）。
    pub fn is_active(self) -> bool {
        matches!(self, LivePhase::Starting | LivePhase::Running | LivePhase::Stopping)
    }
}

/// 250 ms 一次的性能采样点，用于在控制台绘制实时曲线。
#[derive(Clone, Copy, Debug, Default)]
pub struct FpsSample {
    /// 距本次会话开始的秒数。
    pub t: f32,
    /// 每秒新捕获帧数。
    pub capture_fps: f32,
    /// 每秒呈现帧数（写入覆盖窗交换链）。
    pub present_fps: f32,
    /// 每秒光流计算次数（每捕获帧一次，前向 + 后向）。
    pub flow_fps: f32,
    /// 每秒真正生成的中间帧数（0 < t < 1）。
    pub gen_fps: f32,
}

/// 实时帧生成会话的完整快照（可克隆，供 GUI 每帧读取）。
#[derive(Clone, Debug)]
pub struct LiveStats {
    pub phase: LivePhase,
    /// 当前阶段说明，或失败时的错误原因。
    pub detail: String,

    // ---------- 会话配置 / 环境 ----------
    pub target_title: String,
    pub target_pid: u32,
    /// 捕获帧尺寸（首帧到达后才有值）。
    pub capture_w: u32,
    pub capture_h: u32,
    /// 覆盖层输出尺寸。
    pub out_w: u32,
    pub out_h: u32,
    /// 覆盖层所在显示器的刷新率（Hz）。
    pub refresh_hz: u32,
    pub gpu_name: String,
    pub multiplier: u32,
    /// true = 光流插值，false = 交叉淡入。
    pub flow_mode: bool,
    pub fullscreen: bool,
    pub cursor: bool,
    pub sharp: f32,

    // ---------- 最近一个采样窗口的指标 ----------
    pub capture_fps: f32,
    pub present_fps: f32,
    pub flow_fps: f32,
    /// 生成帧率（真正插入的中间帧）。
    pub gen_fps: f32,
    /// 每捕获帧的平均上传耗时（CPU → GPU，毫秒）。
    pub upload_ms: f32,
    /// 每输出帧的平均 CPU 录制 + 提交耗时（毫秒）。
    pub tick_ms: f32,
    /// 最近一次插值使用的相位 t（0..1）。
    pub last_t: f32,
    /// 当前配对的待输出队列长度（含最后一项 B 帧）。
    pub pending: u32,
    /// 当前是否存在 A/B 帧配对（false 表示直通输出）。
    pub pair_active: bool,

    // ---------- 会话累计 ----------
    pub captured_total: u64,
    pub presented_total: u64,
    pub gen_total: u64,
    pub flow_total: u64,
    pub run_secs: f32,
    /// 最近 60 秒的性能采样（每 250 ms 一个）。
    pub history: Vec<FpsSample>,
}

impl Default for LiveStats {
    fn default() -> Self {
        Self {
            phase: LivePhase::Stopped,
            detail: String::new(),
            target_title: String::new(),
            target_pid: 0,
            capture_w: 0,
            capture_h: 0,
            out_w: 0,
            out_h: 0,
            refresh_hz: 0,
            gpu_name: String::new(),
            multiplier: 2,
            flow_mode: true,
            fullscreen: false,
            cursor: false,
            sharp: 0.15,
            capture_fps: 0.0,
            present_fps: 0.0,
            flow_fps: 0.0,
            gen_fps: 0.0,
            upload_ms: 0.0,
            tick_ms: 0.0,
            last_t: 1.0,
            pending: 0,
            pair_active: false,
            captured_total: 0,
            presented_total: 0,
            gen_total: 0,
            flow_total: 0,
            run_secs: 0.0,
            history: Vec::new(),
        }
    }
}

impl LiveStats {
    /// 按将要启动的命令行参数预填一份 `Starting` 状态的初始快照。
    pub fn for_args(args: &RunArgs) -> Self {
        Self {
            phase: LivePhase::Starting,
            detail: "准备启动…".into(),
            target_title: args.target.clone().unwrap_or_default(),
            multiplier: args.multiplier.clamp(1, 4),
            flow_mode: !args.mode.eq_ignore_ascii_case("blend"),
            fullscreen: args.fullscreen,
            cursor: args.cursor,
            sharp: args.sharp.clamp(0.0, 1.0),
            ..Default::default()
        }
    }
}

/// 帧生成线程写、GUI 读的共享监控对象。
pub struct LiveMonitor {
    stats: Mutex<LiveStats>,
    stop: AtomicBool,
}

impl LiveMonitor {
    pub fn new(initial: LiveStats) -> Arc<Self> {
        Arc::new(Self {
            stats: Mutex::new(initial),
            stop: AtomicBool::new(false),
        })
    }

    /// 原地修改快照（帧生成线程使用）。
    pub fn update(&self, f: impl FnOnce(&mut LiveStats)) {
        let mut guard = self.stats.lock();
        f(&mut guard);
    }

    /// 克隆一份当前快照（GUI 使用）。
    pub fn snapshot(&self) -> LiveStats {
        self.stats.lock().clone()
    }

    /// 请求停止实时会话（GUI 的"停止"按钮）。
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    pub fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}