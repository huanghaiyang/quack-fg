#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "console")]

mod app;
mod capture;
mod cli;
mod gpu;
mod overlay;
mod selftest;

use clap::Parser;

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    let cli = cli::Cli::parse();
    match cli.command {
        Some(cli::Command::Selftest) => selftest::run_selftest(cli.run.gpu.as_deref()),
        Some(cli::Command::Bench {
            width,
            height,
            iters,
            gpu,
        }) => selftest::run_bench(gpu.as_deref(), width, height, iters),
        Some(cli::Command::ListWindows) => app::list_windows(),
        None => run_live(cli.run),
    }
}

fn run_live(args: cli::RunArgs) -> anyhow::Result<()> {
    app::run(args)
}