pub mod frame_gen;
pub mod presenter;

use anyhow::{anyhow, Result};

pub struct Gpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
}

pub fn create_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    // DX12 gives us the native NVIDIA driver path on Windows.
    desc.backends = wgpu::Backends::DX12;
    wgpu::Instance::new(desc)
}

/// 列出可用于计算的硬件适配器名称（DX12 后端，去重）。
/// CPU 软件适配器（WARP）会被跳过，与 [`init_gpu`] 的选择规则一致。
pub fn enumerate_adapters() -> Vec<String> {
    let instance = create_instance();
    let mut names: Vec<String> = Vec::new();
    for adapter in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::DX12)) {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            continue;
        }
        if !names.contains(&info.name) {
            names.push(info.name);
        }
    }
    names
}

/// Pick a hardware adapter. Default preference: NVIDIA first (then whatever is
/// left). `gpu_filter` matches a substring of the adapter name.
pub fn init_gpu(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
    gpu_filter: Option<&str>,
) -> Result<Gpu> {
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::DX12));
    let mut available = Vec::new();
    let mut chosen: Option<wgpu::Adapter> = None;
    let mut fallback: Option<wgpu::Adapter> = None;

    for adapter in adapters {
        let info = adapter.get_info();
        available.push(format!("{} ({:?})", info.name, info.device_type));
        if info.device_type == wgpu::DeviceType::Cpu {
            continue;
        }
        if let Some(surface) = surface {
            if !adapter.is_surface_supported(surface) {
                continue;
            }
        }
        let name = info.name.to_lowercase();
        match gpu_filter {
            Some(filter) => {
                if chosen.is_none() && name.contains(&filter.to_lowercase()) {
                    chosen = Some(adapter);
                }
            }
            None => {
                let is_nvidia = name.contains("nvidia")
                    || name.contains("geforce")
                    || name.contains("rtx");
                if chosen.is_none() && is_nvidia {
                    chosen = Some(adapter);
                } else if fallback.is_none() {
                    fallback = Some(adapter);
                }
            }
        }
    }

    let adapter = chosen.or(fallback).ok_or_else(|| {
        anyhow!(
            "no usable GPU adapter found (available: {})",
            if available.is_empty() {
                "none".to_string()
            } else {
                available.join(", ")
            }
        )
    })?;
    let info = adapter.get_info();
    log::info!("GPU: {} ({:?}, {:?})", info.name, info.device_type, info.backend);

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("quack-fg"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    }))?;

    Ok(Gpu {
        adapter,
        device,
        queue,
        info,
    })
}