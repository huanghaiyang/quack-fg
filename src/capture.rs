//! Windows Graphics Capture source. A background thread captures a single
//! window (independent of occlusion, excludes the overlay itself) and drops
//! the newest BGRA8 frame into a one-slot mailbox.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use windows_capture::capture::{Context, GraphicsCaptureApiHandler};
use windows_capture::frame::Frame;
use windows_capture::graphics_capture_api::InternalCaptureControl;

pub struct FrameData {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
    pub ts: Instant,
}

/// Latest-frame mailbox: producers overwrite, the consumer takes. Old frames
/// are intentionally dropped to keep latency low.
pub struct Mailbox {
    slot: Mutex<Option<FrameData>>,
    pub alive: AtomicBool,
}

impl Mailbox {
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(None),
            alive: AtomicBool::new(true),
        }
    }

    pub fn put(&self, frame: FrameData) {
        *self.slot.lock() = Some(frame);
    }

    pub fn take(&self) -> Option<FrameData> {
        self.slot.lock().take()
    }
}

pub struct WindowCapture {
    mailbox: Arc<Mailbox>,
    scratch: Vec<u8>,
}

impl GraphicsCaptureApiHandler for WindowCapture {
    type Flags = Arc<Mailbox>;
    type Error = Box<dyn std::error::Error + Send + Sync>;

    fn new(ctx: Context<Self::Flags>) -> Result<Self, Self::Error> {
        Ok(Self {
            mailbox: ctx.flags,
            scratch: Vec::new(),
        })
    }

    fn on_frame_arrived(
        &mut self,
        frame: &mut Frame,
        _capture_control: InternalCaptureControl,
    ) -> Result<(), Self::Error> {
        let width = frame.width();
        let height = frame.height();
        if width == 0 || height == 0 {
            return Ok(());
        }
        let data = {
            let fb = frame.buffer()?;
            let bytes = fb.as_nopadding_buffer(&mut self.scratch);
            bytes.to_vec()
        };
        if data.len() != (width * height * 4) as usize {
            return Ok(());
        }
        self.mailbox.put(FrameData {
            width,
            height,
            data,
            ts: Instant::now(),
        });
        Ok(())
    }

    fn on_closed(&mut self) -> Result<(), Self::Error> {
        self.mailbox.alive.store(false, Ordering::Relaxed);
        Ok(())
    }
}