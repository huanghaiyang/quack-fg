use clap::{Args, Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "quack-fg",
    version,
    about = "Frame generation overlay for Windows: captures a window and inserts GPU-interpolated frames (motion-compensated optical flow, NVIDIA friendly)",
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,

    #[command(flatten)]
    pub run: RunArgs,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Run the GPU pipeline self-test on synthetic frames
    Selftest,
    /// Benchmark optical flow + interpolation on the GPU
    Bench {
        /// Frame width
        #[arg(long, default_value_t = 1920)]
        width: u32,
        /// Frame height
        #[arg(long, default_value_t = 1080)]
        height: u32,
        /// Number of timed iterations
        #[arg(long, default_value_t = 30)]
        iters: usize,
        /// Prefer a GPU whose adapter name contains this substring
        #[arg(long)]
        gpu: Option<String>,
    },
    /// Open the CPUI control panel (also what a bare `quack-fg` launch does)
    Gui {
        #[command(flatten)]
        run: RunArgs,
        /// Open the control panel on this page
        #[arg(long, value_enum, default_value_t = GuiTab::Console)]
        tab: GuiTab,
        /// Start frame generation as soon as the control panel opens (requires --target)
        #[arg(long)]
        autostart: bool,
        /// Run a GPU check as soon as the control panel opens
        #[arg(long, value_enum)]
        autorun: Option<Autorun>,
    },
    /// List visible top-level windows (for --target)
    ListWindows,
}

/// 控制台打开时显示哪一页（`quack-fg gui --tab ...`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum GuiTab {
    /// 控制台：实时状态、帧率曲线、会话配置与运行日志
    Console,
    /// 管线：13 个 GPU 阶段与实时调度状态
    Pipeline,
    /// 窗口：挑选捕获目标
    Windows,
    /// 测试台：GPU 自测与基准
    Lab,
    /// 关于
    About,
}

/// 控制台打开后立即在后台线程运行的 GPU 检查。
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Autorun {
    /// 5 项合成帧自测
    Selftest,
    /// 合成帧光流 / 插值 / 上传基准
    Bench,
}

#[derive(Args, Debug, Clone)]
pub struct RunArgs {
    /// Window title substring to capture (default: the current foreground window)
    #[arg(long)]
    pub target: Option<String>,

    /// Maximum generated frames per captured frame (2 = double, 3 = triple, 4 = quadruple)
    #[arg(short = 'm', long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..=4))]
    pub multiplier: u32,

    /// Interpolation mode: "flow" (motion compensated) or "blend" (plain cross-fade)
    #[arg(long, default_value = "flow")]
    pub mode: String,

    /// Stretch the overlay over the whole monitor (aspect fit) instead of the window rect
    #[arg(long)]
    pub fullscreen: bool,

    /// Prefer a GPU whose adapter name contains this substring (e.g. nvidia, amd, intel)
    #[arg(long)]
    pub gpu: Option<String>,

    /// Include the mouse cursor inside captured frames (the OS cursor is already drawn on top)
    #[arg(long)]
    pub cursor: bool,

    /// Post sharpening strength, 0 disables (0..=1)
    #[arg(long, default_value_t = 0.15)]
    pub sharp: f32,
}