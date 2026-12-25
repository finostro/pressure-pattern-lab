pub mod model;
pub mod sim;
pub mod ui;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_arm50_no_c2;
#[cfg(test)]
mod tests_arm50_opt;
#[cfg(test)]
mod tests_contact;
#[cfg(test)]
mod tests_gpu_containers;
#[cfg(test)]
mod tests_gpu_perf;
#[cfg(test)]
mod tests_gpu_vbd;
#[cfg(test)]
mod tests_newton_ipc;
#[cfg(test)]
mod tests_patch;
#[cfg(test)]
mod tests_robustness;
#[cfg(test)]
mod tests_seam_diag;
#[cfg(test)]
mod tests_shoulder;
#[cfg(test)]
mod tests_vbd;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(ref mut create_new) = wgpu_options.wgpu_setup {
        create_new.power_preference = eframe::wgpu::PowerPreference::HighPerformance;
        create_new.device_descriptor =
            std::sync::Arc::new(|adapter| eframe::wgpu::DeviceDescriptor {
                label: Some("inflatacad_gui_gpu"),
                required_features: eframe::wgpu::Features::empty(),
                required_limits: sim::GpuContext::preferred_limits(adapter),
                ..Default::default()
            });
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Pressure Pattern Lab — 2D Pattern CAD & 3D Pneumatic Simulator")
            .with_inner_size([1440.0, 880.0])
            .with_min_inner_size([960.0, 600.0]),
        depth_buffer: 24,
        multisampling: 4,
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };

    eframe::run_native(
        "Pressure Pattern Lab",
        options,
        Box::new(|cc| Ok(Box::new(ui::PressurePatternLabApp::new(cc)))),
    )
}
