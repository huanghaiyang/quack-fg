//! 日志环形缓冲：让 CPUI 控制台的"运行日志"面板直接看到 `log` 宏的输出。
//!
//! 只在 GUI 模式下由 [`crate::gui::run`] 安装；命令行模式保持 env_logger 的默认终端输出。

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::Instant;

use log::{Level, LevelFilter, Log, Metadata, Record};
use parking_lot::Mutex;

const CAPACITY: usize = 400;

/// 一条日志记录。
#[derive(Clone, Debug)]
pub struct LogLine {
    /// 距日志系统安装的耗时，形如 `00:12.4`。
    pub time: String,
    pub level: Level,
    pub target: String,
    pub message: String,
}

struct Bus {
    start: Instant,
    lines: Mutex<VecDeque<LogLine>>,
}

fn bus() -> &'static Bus {
    static BUS: OnceLock<Bus> = OnceLock::new();
    BUS.get_or_init(|| Bus {
        start: Instant::now(),
        lines: Mutex::new(VecDeque::with_capacity(CAPACITY)),
    })
}

/// 拷贝当前所有日志行（旧的在前）。
pub fn snapshot() -> Vec<LogLine> {
    bus().lines.lock().iter().cloned().collect()
}

/// 安装环形缓冲日志器。级别取 `RUST_LOG`（缺省 `info`）。
pub fn install() {
    let level = std::env::var("RUST_LOG")
        .ok()
        .and_then(|s| s.trim().parse::<LevelFilter>().ok())
        .unwrap_or(LevelFilter::Info);
    if log::set_boxed_logger(Box::new(BusLogger)).is_ok() {
        log::set_max_level(level);
    }
}

fn format_elapsed() -> String {
    let secs = bus().start.elapsed().as_secs_f32();
    format!("{:02}:{:04.1}", (secs / 60.0) as u32, secs % 60.0)
}

struct BusLogger;

impl Log for BusLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let line = LogLine {
            time: format_elapsed(),
            level: record.level(),
            target: record.target().to_string(),
            message: record.args().to_string(),
        };
        // 控制台可见时同步打印一份（GUI 从双击启动时控制台不可见，不影响）。
        eprintln!("[{} {:<5} {}] {}", line.time, line.level, line.target, line.message);
        let bus = bus();
        let mut lines = bus.lines.lock();
        if lines.len() >= CAPACITY {
            lines.pop_front();
        }
        lines.push_back(line);
    }

    fn flush(&self) {}
}