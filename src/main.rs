#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "console")]

mod app;
mod capture;
mod cli;
mod gpu;
mod gui;
mod logbus;
mod monitor;
mod overlay;
mod selftest;

use clap::Parser;

fn main() -> anyhow::Result<()> {
    // 不带任何参数启动（双击 exe）：打开 CPUI 控制台。
    // 带参数时保持原有命令行行为：`quack-fg --target ... -m 2` 直接进入实时叠加模式。
    if std::env::args_os().len() <= 1 {
        return gui::run(gui::Config::default(), cli::GuiTab::Console, false, None);
    }

    let cli = cli::Cli::parse();
    if let Some(cli::Command::Gui {
        run,
        tab,
        autostart,
        autorun,
    }) = &cli.command
    {
        return gui::run(gui::Config::from_args(run), *tab, *autostart, *autorun);
    }

    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    match cli.command {
        Some(cli::Command::Selftest) => selftest::run_selftest(cli.run.gpu.as_deref()),
        Some(cli::Command::Bench {
            width,
            height,
            iters,
            gpu,
        }) => selftest::run_bench(gpu.as_deref(), width, height, iters),
        Some(cli::Command::ListWindows) => app::list_windows(),
        Some(cli::Command::Gui { .. }) => unreachable!("handled above"),
        None => run_live(cli.run),
    }
}

fn run_live(args: cli::RunArgs) -> anyhow::Result<()> {
    app::run(args)
}