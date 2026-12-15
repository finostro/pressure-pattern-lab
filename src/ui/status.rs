use std::collections::VecDeque;
use std::time::Instant;

use eframe::egui::{self, Color32, RichText};

use crate::ui::icons::{self, IconKind};
use crate::ui::theme;

const MAX_LOG_ENTRIES: usize = 50;
const TOAST_DURATION_SECS: f32 = 6.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Info,
    Success,
    Warn,
    Error,
}

impl Severity {
    pub fn icon_kind(self) -> IconKind {
        match self {
            Severity::Info => IconKind::Info,
            Severity::Success => IconKind::Success,
            Severity::Warn => IconKind::Warning,
            Severity::Error => IconKind::Error,
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Severity::Info => "[i]",
            Severity::Success => "[OK]",
            Severity::Warn => "[!]",
            Severity::Error => "[X]",
        }
    }

    pub fn color(self, pal: &theme::Palette) -> Color32 {
        match self {
            Severity::Info => pal.info,
            Severity::Success => pal.ok,
            Severity::Warn => pal.warn,
            Severity::Error => pal.err,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StatusMsg {
    pub text: String,
    pub severity: Severity,
    pub at: Instant,
}

impl StatusMsg {
    pub fn new(severity: Severity, text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            severity,
            at: Instant::now(),
        }
    }

    pub fn info(text: impl Into<String>) -> Self {
        Self::new(Severity::Info, text)
    }

    pub fn success(text: impl Into<String>) -> Self {
        Self::new(Severity::Success, text)
    }

    pub fn warn(text: impl Into<String>) -> Self {
        Self::new(Severity::Warn, text)
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self::new(Severity::Error, text)
    }
}

pub struct StatusLog {
    pub entries: VecDeque<StatusMsg>,
    pub active_toast: Option<StatusMsg>,
    pub log_open: bool,
    pub started_at: Instant,
}

impl Default for StatusLog {
    fn default() -> Self {
        Self {
            entries: VecDeque::with_capacity(MAX_LOG_ENTRIES),
            active_toast: None,
            log_open: false,
            started_at: Instant::now(),
        }
    }
}

impl StatusLog {
    pub fn push(&mut self, msg: StatusMsg) {
        if matches!(msg.severity, Severity::Warn | Severity::Error) {
            self.active_toast = Some(msg.clone());
        }
        if self.entries.len() >= MAX_LOG_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back(msg);
    }

    pub fn latest(&self) -> Option<&StatusMsg> {
        self.entries.back()
    }

    pub fn render_toast(&mut self, ctx: &egui::Context, anchor_rect: egui::Rect) {
        let Some(toast) = self.active_toast.clone() else {
            return;
        };
        let elapsed = toast.at.elapsed().as_secs_f32();
        if elapsed >= TOAST_DURATION_SECS {
            self.active_toast = None;
            return;
        }
        let fade = ((TOAST_DURATION_SECS - elapsed) / 0.8).clamp(0.0, 1.0);
        let pal = theme::palette_for_mode(ctx.theme() == egui::Theme::Dark);
        let accent = toast.severity.color(pal);
        let mut dismiss = false;

        let pos = egui::pos2(
            (anchor_rect.right() - 14.0).max(anchor_rect.left() + 80.0),
            anchor_rect.top() + 46.0,
        );
        egui::Area::new(egui::Id::unique("status_toast_overlay"))
            .order(egui::Order::Foreground)
            .pivot(egui::Align2::RIGHT_TOP)
            .fixed_pos(pos)
            .show(ctx, |ui| {
                let bg = pal.vp_hud_bg.gamma_multiply(fade);
                let border = accent.gamma_multiply(fade);
                egui::Frame::popup(ui.style())
                    .fill(bg)
                    .stroke(egui::Stroke::new(1.5, border))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(10, 7))
                    .show(ui, |ui| {
                        ui.set_max_width(360.0);
                        ui.horizontal(|ui| {
                            icons::icon_inline(
                                ui,
                                toast.severity.icon_kind(),
                                14.0,
                                accent.gamma_multiply(fade),
                            );
                            ui.label(
                                RichText::new(&toast.text)
                                    .color(accent.gamma_multiply(fade))
                                    .strong(),
                            );
                            ui.add_space(6.0);
                            if icons::icon_button(ui, IconKind::Close, egui::vec2(20.0, 20.0))
                                .on_hover_text("Dismiss notification")
                                .clicked()
                            {
                                dismiss = true;
                            }
                        });
                    });
            });

        if dismiss {
            self.active_toast = None;
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }

    pub fn render_log_window(&mut self, ctx: &egui::Context) {
        if !self.log_open {
            return;
        }
        let mut open = self.log_open;
        let pal = theme::palette_for_mode(ctx.theme() == egui::Theme::Dark);
        egui::Window::new("Message Log")
            .open(&mut open)
            .default_size([480.0, 280.0])
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("Last {} messages", self.entries.len()))
                            .small()
                            .color(pal.text_muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Clear").clicked() {
                            self.entries.clear();
                            self.active_toast = None;
                        }
                    });
                });
                ui.separator();
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        if self.entries.is_empty() {
                            ui.label(
                                RichText::new("No messages yet.")
                                    .italics()
                                    .color(pal.text_muted),
                            );
                        } else {
                            for entry in &self.entries {
                                let secs = entry
                                    .at
                                    .saturating_duration_since(self.started_at)
                                    .as_secs();
                                let mins = secs / 60;
                                let rem = secs % 60;
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format!("[{mins:02}:{rem:02}]"))
                                            .monospace()
                                            .small()
                                            .color(pal.text_weak),
                                    );
                                    icons::icon_inline(
                                        ui,
                                        entry.severity.icon_kind(),
                                        13.0,
                                        entry.severity.color(pal),
                                    );
                                    ui.label(
                                        RichText::new(&entry.text)
                                            .color(entry.severity.color(pal)),
                                    );
                                });
                            }
                        }
                    });
            });
        self.log_open = open;
    }
}
