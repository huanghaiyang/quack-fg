//! Win32 overlay window: borderless, topmost, never activated and
//! click-through (WM_NCHITTEST -> HTTRANSPARENT), so the game underneath keeps
//! receiving all mouse and keyboard input.

use std::ffi::c_void;
use std::mem::size_of;
use std::num::NonZeroIsize;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, Win32WindowHandle, WindowHandle, WindowsDisplayHandle,
};
use windows::core::{w, HSTRING, PCWSTR};
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
use windows::Win32::Graphics::Gdi::{
    EnumDisplaySettingsW, GetMonitorInfoW, MonitorFromWindow, DEVMODEW, ENUM_CURRENT_SETTINGS,
    HBRUSH, MONITORINFO, MONITORINFOEXW, MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    RegisterHotKey, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetWindowRect, PeekMessageW,
    PostQuitMessage, RegisterClassExW, SetWindowPos, ShowWindow, TranslateMessage, HCURSOR, HICON,
    HWND_TOPMOST, MSG, PM_REMOVE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW,
    SW_SHOWNOACTIVATE, WM_CLOSE, WM_DESTROY, WM_ERASEBKGND, WM_HOTKEY, WM_NCHITTEST, WM_QUIT,
    WNDCLASSEXW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP, WS_VISIBLE,
};
use windows_capture::window::Window;

const OVERLAY_CLASS: PCWSTR = w!("QuackFgOverlay");
const HOTKEY_ID: i32 = 0x51AC;
const OVERLAY_TITLE: &str = "quack-fg overlay";

pub struct OverlayWindow {
    hwnd: HWND,
}

// The window handle is only touched from the thread that created it.
unsafe impl Send for OverlayWindow {}
unsafe impl Sync for OverlayWindow {}

impl HasWindowHandle for OverlayWindow {
    fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
        let raw = self.hwnd.0 as isize;
        let nz = NonZeroIsize::new(raw).ok_or(HandleError::Unavailable)?;
        let mut handle = Win32WindowHandle::new(nz);
        handle.hinstance = NonZeroIsize::new(
            unsafe { GetModuleHandleW(None) }
                .map(|m| m.0 as isize)
                .unwrap_or(0),
        );
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Win32(handle)) })
    }
}

impl HasDisplayHandle for OverlayWindow {
    fn display_handle(&self) -> std::result::Result<DisplayHandle<'_>, HandleError> {
        let raw = RawDisplayHandle::Windows(WindowsDisplayHandle::new());
        Ok(unsafe { DisplayHandle::borrow_raw(raw) })
    }
}

/// Call once before creating any window so every coordinate is in physical pixels.
pub fn enable_dpi_awareness() {
    unsafe {
        let _ = windows::Win32::UI::HiDpi::SetProcessDpiAwarenessContext(
            windows::Win32::UI::HiDpi::DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        );
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        // Click-through: mouse input goes to the window below (the game).
        WM_NCHITTEST => LRESULT(-1), // HTTRANSPARENT
        WM_ERASEBKGND => LRESULT(1),
        WM_CLOSE | WM_DESTROY | WM_HOTKEY => {
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

impl OverlayWindow {
    pub fn create(rect: (i32, i32, i32, i32), title: &str) -> Result<Arc<Self>> {
        unsafe {
            let hinstance: HINSTANCE = GetModuleHandleW(None)?.into();
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: windows::Win32::UI::WindowsAndMessaging::CS_HREDRAW
                    | windows::Win32::UI::WindowsAndMessaging::CS_VREDRAW,
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: HICON::default(),
                hCursor: HCURSOR::default(),
                hbrBackground: HBRUSH::default(),
                lpszMenuName: PCWSTR::null(),
                lpszClassName: OVERLAY_CLASS,
                hIconSm: HICON::default(),
            };
            // ERROR_CLASS_ALREADY_EXISTS is fine (second instance in same process).
            let _ = RegisterClassExW(&wc);

            let hwnd = CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                OVERLAY_CLASS,
                &HSTRING::from(title),
                WS_POPUP | WS_VISIBLE,
                rect.0,
                rect.1,
                rect.2,
                rect.3,
                None,
                None,
                Some(hinstance),
                None,
            )
            .map_err(|e| anyhow!("CreateWindowExW failed: {e}"))?;

            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            let _ = SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                rect.0,
                rect.1,
                rect.2,
                rect.3,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            // Ctrl+Alt+Q quits.
            let _ = RegisterHotKey(Some(hwnd), HOTKEY_ID, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'Q' as u32);

            Ok(Arc::new(Self { hwnd }))
        }
    }

    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    pub fn set_rect(&self, x: i32, y: i32, w: i32, h: i32) {
        unsafe {
            let _ = SetWindowPos(
                self.hwnd,
                Some(HWND_TOPMOST),
                x,
                y,
                w.max(1),
                h.max(1),
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
        }
    }

    pub fn reassert_topmost(&self) {
        unsafe {
            let _ = SetWindowPos(
                self.hwnd,
                Some(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
    }
}

/// Pump pending window messages. Returns `false` once a quit was requested
/// (window closed or Ctrl+Alt+Q).
pub fn pump_messages() -> bool {
    unsafe {
        let mut msg = MSG::default();
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            if msg.message == WM_QUIT {
                return false;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    true
}

/// Bounding rect of a top-level window in screen pixels, preferring the DWM
/// extended frame bounds (no invisible resize borders).
pub fn window_bounds(hwnd: Option<HWND>, fallback: &Window) -> (i32, i32, i32, i32) {
    unsafe {
        if let Some(h) = hwnd {
            if !h.is_invalid() {
                let mut r = RECT::default();
                if DwmGetWindowAttribute(
                    h,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    &mut r as *mut RECT as *mut c_void,
                    size_of::<RECT>() as u32,
                )
                .is_ok()
                {
                    let w = r.right - r.left;
                    let hh = r.bottom - r.top;
                    if w > 0 && hh > 0 {
                        return (r.left, r.top, w, hh);
                    }
                }
                let mut r2 = RECT::default();
                if GetWindowRect(h, &mut r2).is_ok() {
                    let w = r2.right - r2.left;
                    let hh = r2.bottom - r2.top;
                    if w > 0 && hh > 0 {
                        return (r2.left, r2.top, w, hh);
                    }
                }
            }
        }
    }
    match fallback.rect() {
        Ok(r) => (r.left, r.top, (r.right - r.left).max(1), (r.bottom - r.top).max(1)),
        Err(_) => (100, 100, 1280, 720),
    }
}

/// Monitor rect (x, y, w, h) and current display refresh rate in Hz.
pub fn monitor_info(hwnd: Option<HWND>) -> (i32, i32, i32, i32, u32) {
    unsafe {
        let mon = match hwnd {
            Some(h) if !h.is_invalid() => MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST),
            _ => MonitorFromWindow(HWND::default(), MONITOR_DEFAULTTOPRIMARY),
        };
        let mut mi = MONITORINFOEXW::default();
        mi.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        if GetMonitorInfoW(mon, &mut mi as *mut MONITORINFOEXW as *mut MONITORINFO).as_bool() {
            let r = mi.monitorInfo.rcMonitor;
            let mut hz = 60u32;
            let mut dm = DEVMODEW {
                dmSize: size_of::<DEVMODEW>() as u16,
                ..Default::default()
            };
            if EnumDisplaySettingsW(PCWSTR(mi.szDevice.as_ptr()), ENUM_CURRENT_SETTINGS, &mut dm)
                .as_bool()
                && dm.dmDisplayFrequency >= 30
            {
                hz = dm.dmDisplayFrequency;
            }
            return (r.left, r.top, r.right - r.left, r.bottom - r.top, hz);
        }
        (0, 0, 1280, 720, 60)
    }
}

pub fn overlay_title() -> &'static str {
    OVERLAY_TITLE
}