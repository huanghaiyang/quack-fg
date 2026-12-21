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
    /// List visible top-level windows (for --target)
    ListWindows,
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