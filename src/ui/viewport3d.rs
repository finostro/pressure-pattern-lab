use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2 as EguiVec2};
use eframe::egui_wgpu;
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;
use glam::{DVec3, Mat4, Quat, Vec3, Vec4};

use crate::model::types::{InflatableProject, Init3DHint};
use crate::sim::gpu_solver::{GpuInflatableSolver, LineVertexGpu, RenderVertexGpu};
use crate::sim::mesher::{
    SimMesh, infer_piece_init3d_hint, piece_init_centroid_cm, rotate_init3d_hint,
    translate_init3d_hint,
};
use crate::sim::solver::BoundWeight;
use crate::sim::{InflatableSolver, SimFieldSnapshot, SimTelemetry};
use crate::ui::colormap::{
    ColormapKind, RIP_RGB, heat_rgb, nice_max, parse_hex_color32, parse_hex_rgb, safety_factor_rgb,
    scalar_to_rgb_with,
};
use crate::ui::outcome::{Selection, UiOutcome};
use crate::ui::status::StatusMsg;
use crate::ui::theme;

/// Maximum camera pitch (exact FRAC_PI_2; basis() is non-degenerate at ±π/2 — B1).
const MAX_PITCH: f32 = std::f32::consts::FRAC_PI_2;

pub const ISECT_BASE_RGB: [f32; 3] = [0.62, 0.65, 0.70];
pub const ISECT_HIT_RGB: [f32; 3] = [1.0, 0.0, 0.85];

/// Vertical field of view (42 degrees in radians), shared by camera projection & pan math (B1).
pub const FOV_Y: f32 = 42.0_f32 * std::f32::consts::PI / 180.0;
const CAMERA_ANIM_SECS: f32 = 0.15;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum ColorMode3D {
    #[default]
    Chamber,
    Strain,
    Tension,
    SafetyFactor,
    Intersections,
}

impl ColorMode3D {
    pub fn as_u32(self) -> u32 {
        match self {
            ColorMode3D::Chamber => 0,
            ColorMode3D::Strain => 1,
            ColorMode3D::Tension => 2,
            ColorMode3D::SafetyFactor => 3,
            ColorMode3D::Intersections => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Projection {
    #[default]
    Perspective,
    Orthographic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraPreset {
    Iso,
    Front,
    Back,
    Right,
    Left,
    Top,
    Bottom,
}

#[derive(Debug, Clone, Copy)]
struct CameraPose {
    yaw: f32,
    pitch: f32,
    distance: f32,
    target: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct CameraAnim {
    from: CameraPose,
    to: CameraPose,
    started_at: Instant,
}

pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub projection: Projection,
    pub mesh_radius: f32,
    anim: Option<CameraAnim>,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.65,
            pitch: 0.28,
            distance: 1.55,
            target: Vec3::ZERO,
            projection: Projection::Perspective,
            mesh_radius: 0.5,
            anim: None,
        }
    }
}

impl OrbitCamera {
    fn pose(&self) -> CameraPose {
        CameraPose {
            yaw: self.yaw,
            pitch: self.pitch,
            distance: self.distance,
            target: self.target,
        }
    }

    pub fn min_distance(&self) -> f32 {
        (0.1 * self.mesh_radius).max(0.01)
    }

    pub fn max_distance(&self) -> f32 {
        (20.0 * self.mesh_radius).max(6.0)
    }

    pub fn preset_angles(preset: CameraPreset) -> (f32, f32) {
        use std::f32::consts::{FRAC_PI_2, PI};
        match preset {
            CameraPreset::Iso => (0.65, 0.28),
            CameraPreset::Front => (0.0, 0.0),
            CameraPreset::Back => (PI, 0.0),
            CameraPreset::Right => (FRAC_PI_2, 0.0),
            CameraPreset::Left => (-FRAC_PI_2, 0.0),
            CameraPreset::Top => (0.0, FRAC_PI_2),
            CameraPreset::Bottom => (0.0, -FRAC_PI_2),
        }
    }

    pub fn apply_preset(&mut self, preset: CameraPreset) {
        let (yaw, pitch) = Self::preset_angles(preset);
        self.animate_to(yaw, pitch, self.distance, self.target);
    }

    pub fn apply_preset_immediate(&mut self, preset: CameraPreset) {
        let (yaw, pitch) = Self::preset_angles(preset);
        self.yaw = yaw;
        self.pitch = pitch;
        self.anim = None;
    }

    pub fn animate_to(&mut self, yaw: f32, pitch: f32, distance: f32, target: Vec3) {
        self.anim = Some(CameraAnim {
            from: self.pose(),
            to: CameraPose {
                yaw,
                pitch: pitch.clamp(-MAX_PITCH, MAX_PITCH),
                distance: distance.clamp(self.min_distance(), self.max_distance()),
                target,
            },
            started_at: Instant::now(),
        });
    }

    /// Advance ease-out animation; returns true while animation is still active.
    pub fn tick_animation(&mut self) -> bool {
        let Some(anim) = self.anim else {
            return false;
        };
        let elapsed = anim.started_at.elapsed().as_secs_f32();
        let raw_t = (elapsed / CAMERA_ANIM_SECS).clamp(0.0, 1.0);
        // Cubic ease-out
        let t = 1.0 - (1.0 - raw_t).powi(3);
        let mut dyaw = (anim.to.yaw - anim.from.yaw) % std::f32::consts::TAU;
        if dyaw > std::f32::consts::PI {
            dyaw -= std::f32::consts::TAU;
        } else if dyaw < -std::f32::consts::PI {
            dyaw += std::f32::consts::TAU;
        }
        self.yaw = anim.from.yaw + dyaw * t;
        self.pitch = anim.from.pitch + (anim.to.pitch - anim.from.pitch) * t;
        self.distance = anim.from.distance + (anim.to.distance - anim.from.distance) * t;
        self.target = anim.from.target.lerp(anim.to.target, t);
        if raw_t >= 1.0 {
            self.anim = None;
            false
        } else {
            true
        }
    }

    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * cp * self.yaw.cos(),
        );
        self.target + offset
    }

    /// Non-degenerate camera basis `(right, up, forward)` even at exact pitch = ±π/2 (B1).
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let sy = self.yaw.sin();
        let cy = self.yaw.cos();
        let f = Vec3::new(-cp * sy, -sp, -cp * cy).normalize();
        let s = Vec3::new(cy, 0.0, -sy).normalize();
        let u = s.cross(f).normalize();
        (s, u, f)
    }

    /// Pan target by `(dx_px, dy_px)` screen pixels so the model tracks 1:1 under the cursor (B1).
    pub fn pan_by_pixels(&mut self, dx_px: f32, dy_px: f32, viewport_height_px: f32) {
        self.anim = None;
        let (s, u, _f) = self.basis();
        let world_per_px = 2.0 * self.distance * (FOV_Y * 0.5).tan() / viewport_height_px.max(1.0);
        self.target -= s * (dx_px * world_per_px);
        self.target += u * (dy_px * world_per_px);
    }

    /// Right-handed perspective or orthographic projection for `wgpu` NDC Z in `[0, 1]` (V2).
    pub fn view_proj(&self, aspect: f32) -> (Mat4, Vec3) {
        let eye = self.eye();
        let (s, u, f) = self.basis();
        let view = Mat4::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        );
        let a = aspect.max(0.1);
        let proj = match self.projection {
            Projection::Perspective => {
                let t = 1.0 / (FOV_Y * 0.5).tan();
                let near = (self.distance * 0.005).clamp(0.002, 0.05);
                let far = (self.distance * 25.0).max(50.0);
                Mat4::from_cols(
                    Vec4::new(t / a, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, t, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, far / (near - far), -1.0),
                    Vec4::new(0.0, 0.0, (far * near) / (near - far), 0.0),
                )
            }
            Projection::Orthographic => {
                let half_h = (self.distance * (FOV_Y * 0.5).tan()).max(0.005);
                let half_w = half_h * a;
                let near = -(self.distance * 8.0 + 10.0);
                let far = self.distance * 8.0 + 30.0;
                let rcp_z = 1.0 / (near - far);
                Mat4::from_cols(
                    Vec4::new(1.0 / half_w, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, 1.0 / half_h, 0.0, 0.0),
                    Vec4::new(0.0, 0.0, rcp_z, 0.0),
                    Vec4::new(0.0, 0.0, near * rcp_z, 1.0),
                )
            }
        };
        (proj * view, eye)
    }

    pub fn fit_aabb(&mut self, mn: Vec3, mx: Vec3, aspect: f32, animate: bool) {
        if !mn.is_finite() || !mx.is_finite() {
            return;
        }
        let target = (mn + mx) * 0.5;
        let radius = ((mx - mn).length() * 0.5).max(0.04);
        self.mesh_radius = radius;
        let fov_x = 2.0 * ((FOV_Y * 0.5).tan() * aspect.max(0.15)).atan();
        let min_fov = FOV_Y.min(fov_x);
        let dist =
            (radius / (min_fov * 0.5).sin() * 1.15).clamp(self.min_distance(), self.max_distance());
        if animate {
            self.animate_to(self.yaw, self.pitch, dist, target);
        } else {
            self.target = target;
            self.distance = dist;
            self.anim = None;
        }
    }

    pub fn fit_mesh(&mut self, positions: &[f64]) {
        if positions.len() < 3 {
            *self = Self::default();
            return;
        }
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for c in positions.as_chunks::<3>().0 {
            let p = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32);
            mn = mn.min(p);
            mx = mx.max(p);
        }
        self.fit_aabb(mn, mx, 1.35, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fit_visible_mesh(
        &mut self,
        mesh: &SimMesh,
        positions: &[f64],
        hidden_piece_ids: &HashSet<String>,
        hidden_chamber_ids: &HashSet<i32>,
        only_piece_id: Option<&str>,
        aspect: f32,
        animate: bool,
    ) {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for range in &mesh.piece_ranges {
            if let Some(pid) = only_piece_id {
                if range.piece_id != pid {
                    continue;
                }
            } else {
                if hidden_piece_ids.contains(&range.piece_id) {
                    continue;
                }
                let cin_hid = range
                    .chamber_in
                    .is_some_and(|c| hidden_chamber_ids.contains(&c));
                let cout_hid = range
                    .chamber_out
                    .is_some_and(|c| hidden_chamber_ids.contains(&c));
                if cin_hid && (range.chamber_out.is_none() || cout_hid) {
                    continue;
                }
            }
            for vi in range.vert_start..range.vert_end {
                let i3 = vi * 3;
                if i3 + 2 < positions.len() {
                    let p = Vec3::new(
                        positions[i3] as f32,
                        positions[i3 + 1] as f32,
                        positions[i3 + 2] as f32,
                    );
                    mn = mn.min(p);
                    mx = mx.max(p);
                }
            }
        }
        if mn.x.is_finite() {
            self.fit_aabb(mn, mx, aspect, animate);
        } else {
            self.fit_mesh(positions);
        }
    }
}

// ============================================================================
// WGSL 3D Viewport Shaders (V7 pose preview transform + V8 camera key light & X-ray wire)
// ============================================================================

pub(crate) const VIEWPORT_WGSL: &str = r#"
struct ClothUniforms {
    mvp: mat4x4<f32>,
    preview_mat: mat4x4<f32>,
    eye: vec3<f32>,
    alpha: f32,
    wire_color: vec4<f32>,
    wire_override: u32,
    preview_v_start: u32,
    preview_v_end: u32,
    _pad0: u32,
};

struct LineUniforms {
    mvp: mat4x4<f32>,
    depth_bias: f32,
    half_width_px: f32,
    vp_px: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u_cloth: ClothUniforms;
@group(0) @binding(0) var<uniform> u_line: LineUniforms;

struct ClothIn {
    @location(0) pos: vec3<f32>,
    @location(1) norm: vec3<f32>,
    @location(2) col: vec3<f32>,
};

struct ClothOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) w_pos: vec3<f32>,
    @location(1) w_norm: vec3<f32>,
    @location(2) col: vec3<f32>,
};

@vertex
fn vs_cloth(@builtin(vertex_index) vid: u32, v: ClothIn) -> ClothOut {
    var out: ClothOut;
    var p = v.pos;
    var n = v.norm;
    if (vid >= u_cloth.preview_v_start && vid < u_cloth.preview_v_end) {
        p = (u_cloth.preview_mat * vec4<f32>(v.pos, 1.0)).xyz;
        n = normalize((u_cloth.preview_mat * vec4<f32>(v.norm, 0.0)).xyz);
    }
    out.w_pos = p;
    out.w_norm = n;
    out.col = v.col;
    var clip = u_cloth.mvp * vec4<f32>(p, 1.0);
    if (u_cloth.wire_override == 1u) {
        clip.z = clip.z - 0.0004 * clip.w;
    }
    out.clip_pos = clip;
    return out;
}

@fragment
fn fs_cloth(inp: ClothOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if (u_cloth.wire_override == 1u) {
        return u_cloth.wire_color;
    }
    var n = normalize(inp.w_norm);
    if (!is_front) {
        n = -n;
    }
    let v = normalize(u_cloth.eye - inp.w_pos);
    // Camera-following key light + world-space fill lights (V8)
    let l_cam = normalize(v + vec3<f32>(0.22, 0.42, 0.12));
    let l1 = normalize(vec3<f32>(0.55, 0.85, 0.65));
    let l2 = normalize(vec3<f32>(-0.65, 0.35, -0.55));
    let l3 = normalize(vec3<f32>(0.0, -0.8, 0.4));

    let diff_cam = max(dot(n, l_cam), 0.0);
    let diff1 = max(dot(n, l1), 0.0);
    let diff2 = max(dot(n, l2), 0.0);
    let diff3 = max(dot(n, l3), 0.0);
    let h1 = normalize(l_cam + v);
    let spec = pow(max(dot(n, h1), 0.0), 28.0) * 0.16;

    let base = select(inp.col * 0.78 + vec3<f32>(0.04), inp.col, is_front);
    let lit = base * (0.26 + 0.38 * diff_cam + 0.34 * diff1 + 0.18 * diff2 + 0.10 * diff3) + vec3<f32>(spec);
    return vec4<f32>(lit, u_cloth.alpha);
}

struct LineIn {
    @location(0) pos: vec3<f32>,
    @location(1) col: vec3<f32>,
};

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) col: vec3<f32>,
};

@vertex
fn vs_line(v: LineIn) -> LineOut {
    var out: LineOut;
    out.col = v.col;
    var clip = u_line.mvp * vec4<f32>(v.pos, 1.0);
    clip.z = clip.z - u_line.depth_bias * clip.w;
    out.clip_pos = clip;
    return out;
}

// Screen-space wide segment: one instance per (a, b) vertex pair, 6 vertices per quad.
@vertex
fn vs_wide_line(
    @builtin(vertex_index) vid: u32,
    @location(0) a_pos: vec3<f32>,
    @location(1) a_col: vec3<f32>,
    @location(2) b_pos: vec3<f32>,
    @location(3) b_col: vec3<f32>,
) -> LineOut {
    var corners = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let c = corners[vid];
    let is_b = (c & 1u) == 1u;
    let side = select(1.0, -1.0, (c & 2u) == 2u);
    let ca = u_line.mvp * vec4<f32>(a_pos, 1.0);
    let cb = u_line.mvp * vec4<f32>(b_pos, 1.0);
    let half_vp = 0.5 * u_line.vp_px;
    let sa = ca.xy / max(ca.w, 1e-6) * half_vp;
    let sb = cb.xy / max(cb.w, 1e-6) * half_vp;
    let d = sb - sa;
    let len = length(d);
    let dir = select(vec2<f32>(1.0, 0.0), d / len, len > 1e-6);
    let nrm = vec2<f32>(-dir.y, dir.x);
    var clip = select(ca, cb, is_b);
    clip = vec4<f32>(clip.xy + nrm * side * u_line.half_width_px / half_vp * clip.w, clip.z, clip.w);
    clip.z = clip.z - u_line.depth_bias * clip.w;
    var out: LineOut;
    out.clip_pos = clip;
    out.col = select(a_col, b_col, is_b);
    // Zero-length segments (hidden/highlight placeholders) collapse to zero area
    if (len <= 1e-6) {
        out.clip_pos = select(ca, cb, is_b);
    }
    return out;
}

@fragment
fn fs_line(inp: LineOut) -> @location(0) vec4<f32> {
    return vec4<f32>(inp.col, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClothUniformsGpu {
    mvp: [f32; 16],
    preview_mat: [f32; 16],
    eye: [f32; 3],
    alpha: f32,
    wire_color: [f32; 4],
    wire_override: u32,
    preview_v_start: u32,
    preview_v_end: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniformsGpu {
    mvp: [f32; 16],
    depth_bias: f32,
    half_width_px: f32,
    vp_px: [f32; 2],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct IndexCacheKey {
    mesh_gen: u64,
    xray_mode: bool,
    visibility_hash: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CpuGeomCacheKey {
    mesh_gen: u64,
    step_count: usize,
    color_mode: ColorMode3D,
    colormap: ColormapKind,
    show_seams: bool,
    highlighted_seam_idx: Option<usize>,
    high_strain_bits: u32,
    cloth_break_bits: u32,
    seam_break_bits: u32,
}

fn ensure_buffer_capacity(
    device: &wgpu::Device,
    buf: &mut wgpu::Buffer,
    cap_bytes: &mut u64,
    needed_bytes: u64,
    label: &str,
    usage: wgpu::BufferUsages,
) {
    if needed_bytes > *cap_bytes {
        let new_cap = needed_bytes.next_power_of_two().max(256);
        *buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: new_cap,
            usage,
            mapped_at_creation: false,
        });
        *cap_bytes = new_cap;
    }
}

/// Persistent wgpu 3D render resources stored inside `egui_wgpu::Renderer::callback_resources`.
pub struct WgpuViewportResources {
    cloth_opaque_pipe: wgpu::RenderPipeline,
    /// Two-pass X-ray pipelines: back faces first, then front faces (V8).
    cloth_translucent_back_pipe: wgpu::RenderPipeline,
    cloth_translucent_front_pipe: wgpu::RenderPipeline,
    cloth_wire_pipe: wgpu::RenderPipeline,
    line_depth_pipe: wgpu::RenderPipeline,
    wide_line_depth_pipe: wgpu::RenderPipeline,
    wide_line_overlay_pipe: wgpu::RenderPipeline,

    u_cloth_opaque: wgpu::Buffer,
    bg_cloth_opaque: wgpu::BindGroup,
    u_cloth_translucent: wgpu::Buffer,
    bg_cloth_translucent: wgpu::BindGroup,
    u_cloth_wire_opaque: wgpu::Buffer,
    bg_cloth_wire_opaque: wgpu::BindGroup,
    u_cloth_wire_xray: wgpu::Buffer,
    bg_cloth_wire_xray: wgpu::BindGroup,

    u_line_grid: wgpu::Buffer,
    bg_line_grid: wgpu::BindGroup,
    u_line_seam: wgpu::Buffer,
    bg_line_seam: wgpu::BindGroup,
    u_line_hl: wgpu::Buffer,
    bg_line_hl: wgpu::BindGroup,
    u_line_outline: wgpu::Buffer,
    bg_line_outline: wgpu::BindGroup,

    index_cache_key: Option<IndexCacheKey>,
    opaque_ebo: wgpu::Buffer,
    opaque_count: u32,
    translucent_ebo: wgpu::Buffer,
    translucent_count: u32,
    opaque_wire_ebo: wgpu::Buffer,
    opaque_wire_count: u32,
    translucent_wire_ebo: wgpu::Buffer,
    translucent_wire_count: u32,

    grid_line_vbo: wgpu::Buffer,
    grid_line_cap: u64,
    grid_line_vert_count: u32,

    outline_line_vbo: wgpu::Buffer,
    outline_line_cap: u64,
    outline_line_vert_count: u32,

    cpu_cloth_vbo: wgpu::Buffer,
    cpu_cloth_cap: u64,
    cpu_seam_vbo: wgpu::Buffer,
    cpu_seam_cap: u64,
    cpu_hl_vbo: wgpu::Buffer,
    cpu_hl_cap: u64,

    active_cloth_vbo: Option<wgpu::Buffer>,
    active_seam_vbo: Option<wgpu::Buffer>,
    active_seam_vert_count: u32,
    active_hl_vbo: Option<wgpu::Buffer>,
    active_hl_vert_count: u32,
    active_show_wireframe: bool,
}

impl WgpuViewportResources {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Self {
        let device = &render_state.device;
        let target_format = render_state.target_format;
        let depth_format = wgpu::TextureFormat::Depth24Plus;
        let msaa_samples = 4u32;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inflatacad_viewport_3d_wgsl"),
            source: wgpu::ShaderSource::Wgsl(VIEWPORT_WGSL.into()),
        });

        let u_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vp_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vp_pipe_layout"),
            bind_group_layouts: &[Some(&u_bgl)],
            immediate_size: 0,
        });

        let cloth_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<RenderVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 24,
                    shader_location: 2,
                },
            ],
        };

        let line_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
            ],
        };

        let cloth_opaque_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cloth_opaque_pipe"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_cloth"),
                compilation_options: Default::default(),
                buffers: &[Some(cloth_vbuf_layout.clone())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_cloth"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 1,
                    slope_scale: 1.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let make_translucent_pipe = |label: &str, cull: Option<wgpu::Face>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipe_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_cloth"),
                    compilation_options: Default::default(),
                    buffers: &[Some(cloth_vbuf_layout.clone())],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_cloth"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: msaa_samples,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        // Two-pass X-ray (back faces first, then front faces) reduces ordering artifacts (V8)
        let cloth_translucent_back_pipe =
            make_translucent_pipe("cloth_translucent_back_pipe", Some(wgpu::Face::Front));
        let cloth_translucent_front_pipe =
            make_translucent_pipe("cloth_translucent_front_pipe", Some(wgpu::Face::Back));

        let cloth_wire_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cloth_wire_pipe"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_cloth"),
                compilation_options: Default::default(),
                buffers: &[Some(cloth_vbuf_layout)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_cloth"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let line_depth_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line_depth_pipe"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                compilation_options: Default::default(),
                buffers: &[Some(line_vbuf_layout.clone())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let wide_line_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: 2 * std::mem::size_of::<LineVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 24,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 36,
                    shader_location: 3,
                },
            ],
        };
        let make_wide_line_pipe =
            |label: &str, depth_write: bool, compare: wgpu::CompareFunction| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipe_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_wide_line"),
                        compilation_options: Default::default(),
                        buffers: &[Some(wide_line_vbuf_layout.clone())],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_line"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(depth_write),
                        depth_compare: Some(compare),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: msaa_samples,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    multiview_mask: None,
                    cache: None,
                })
            };
        let wide_line_depth_pipe =
            make_wide_line_pipe("wide_line_depth_pipe", true, wgpu::CompareFunction::Less);
        let wide_line_overlay_pipe = make_wide_line_pipe(
            "wide_line_overlay_pipe",
            false,
            wgpu::CompareFunction::Always,
        );

        let make_ubuf = |label: &str, bytes: &[u8]| -> (wgpu::Buffer, wgpu::BindGroup) {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &u_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            (buf, bg)
        };

        let zero_c = ClothUniformsGpu::zeroed();
        let zero_l = LineUniformsGpu::zeroed();
        let (u_cloth_opaque, bg_cloth_opaque) =
            make_ubuf("u_cloth_opaque", bytemuck::bytes_of(&zero_c));
        let (u_cloth_translucent, bg_cloth_translucent) =
            make_ubuf("u_cloth_translucent", bytemuck::bytes_of(&zero_c));
        let (u_cloth_wire_opaque, bg_cloth_wire_opaque) =
            make_ubuf("u_cloth_wire_opaque", bytemuck::bytes_of(&zero_c));
        let (u_cloth_wire_xray, bg_cloth_wire_xray) =
            make_ubuf("u_cloth_wire_xray", bytemuck::bytes_of(&zero_c));
        let (u_line_grid, bg_line_grid) = make_ubuf("u_line_grid", bytemuck::bytes_of(&zero_l));
        let (u_line_seam, bg_line_seam) = make_ubuf("u_line_seam", bytemuck::bytes_of(&zero_l));
        let (u_line_hl, bg_line_hl) = make_ubuf("u_line_hl", bytemuck::bytes_of(&zero_l));
        let (u_line_outline, bg_line_outline) =
            make_ubuf("u_line_outline", bytemuck::bytes_of(&zero_l));

        let dummy_idx = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let dummy_vbo = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 256,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        Self {
            cloth_opaque_pipe,
            cloth_translucent_back_pipe,
            cloth_translucent_front_pipe,
            cloth_wire_pipe,
            line_depth_pipe,
            wide_line_depth_pipe,
            wide_line_overlay_pipe,
            u_cloth_opaque,
            bg_cloth_opaque,
            u_cloth_translucent,
            bg_cloth_translucent,
            u_cloth_wire_opaque,
            bg_cloth_wire_opaque,
            u_cloth_wire_xray,
            bg_cloth_wire_xray,
            u_line_grid,
            bg_line_grid,
            u_line_seam,
            bg_line_seam,
            u_line_hl,
            bg_line_hl,
            u_line_outline,
            bg_line_outline,
            index_cache_key: None,
            opaque_ebo: dummy_idx("opaque_ebo"),
            opaque_count: 0,
            translucent_ebo: dummy_idx("translucent_ebo"),
            translucent_count: 0,
            opaque_wire_ebo: dummy_idx("opaque_wire_ebo"),
            opaque_wire_count: 0,
            translucent_wire_ebo: dummy_idx("translucent_wire_ebo"),
            translucent_wire_count: 0,
            grid_line_vbo: dummy_vbo("grid_line_vbo"),
            grid_line_cap: 256,
            grid_line_vert_count: 0,
            outline_line_vbo: dummy_vbo("outline_line_vbo"),
            outline_line_cap: 256,
            outline_line_vert_count: 0,
            cpu_cloth_vbo: dummy_vbo("cpu_cloth_vbo"),
            cpu_cloth_cap: 256,
            cpu_seam_vbo: dummy_vbo("cpu_seam_vbo"),
            cpu_seam_cap: 256,
            cpu_hl_vbo: dummy_vbo("cpu_hl_vbo"),
            cpu_hl_cap: 256,
            active_cloth_vbo: None,
            active_seam_vbo: None,
            active_seam_vert_count: 0,
            active_hl_vbo: None,
            active_hl_vert_count: 0,
            active_show_wireframe: false,
        }
    }
}

enum FrameGeometry {
    GpuZeroCopy {
        cloth_vbo: wgpu::Buffer,
        seam_vbo: wgpu::Buffer,
        seam_vert_count: u32,
        hl_vbo: wgpu::Buffer,
        hl_vert_count: u32,
    },
    CpuUpload {
        cloth_verts: Vec<RenderVertexGpu>,
        seam_verts: Vec<LineVertexGpu>,
        hl_verts: Vec<LineVertexGpu>,
    },
    /// Reuse already-uploaded CPU VBOs when nothing changed (C3!).
    CpuCached,
}

struct PendingIndices {
    key: IndexCacheKey,
    opaque: Vec<u32>,
    translucent: Vec<u32>,
    opaque_wire: Vec<u32>,
    translucent_wire: Vec<u32>,
}

/// Half width (logical points) of 3D seam strips.
const SEAM_HALF_WIDTH_PT: f32 = 1.5;

struct ViewportPaintCallback {
    mvp: [f32; 16],
    vp_px: [f32; 2],
    pixels_per_point: f32,
    preview_mat: [f32; 16],
    preview_v_range: (u32, u32),
    eye: [f32; 3],
    wire_color: [f32; 4],
    xray_wire_color: [f32; 4],
    show_wireframe: bool,
    grid_lines: Vec<LineVertexGpu>,
    outline_lines: Vec<LineVertexGpu>,
    geometry: FrameGeometry,
    updated_indices: Option<PendingIndices>,
}

impl egui_wgpu::CallbackTrait for ViewportPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<WgpuViewportResources>() else {
            return Vec::new();
        };

        let make_cloth_u =
            |alpha: f32, wire_override: u32, wire_color: [f32; 4]| ClothUniformsGpu {
                mvp: self.mvp,
                preview_mat: self.preview_mat,
                eye: self.eye,
                alpha,
                wire_color,
                wire_override,
                preview_v_start: self.preview_v_range.0,
                preview_v_end: self.preview_v_range.1,
                _pad0: 0,
            };
        queue.write_buffer(
            &res.u_cloth_opaque,
            0,
            bytemuck::bytes_of(&make_cloth_u(1.0, 0, self.wire_color)),
        );
        queue.write_buffer(
            &res.u_cloth_translucent,
            0,
            bytemuck::bytes_of(&make_cloth_u(0.26, 0, self.xray_wire_color)),
        );
        queue.write_buffer(
            &res.u_cloth_wire_opaque,
            0,
            bytemuck::bytes_of(&make_cloth_u(self.wire_color[3], 1, self.wire_color)),
        );
        queue.write_buffer(
            &res.u_cloth_wire_xray,
            0,
            bytemuck::bytes_of(&make_cloth_u(
                self.xray_wire_color[3],
                1,
                self.xray_wire_color,
            )),
        );

        let write_lu = |buf: &wgpu::Buffer, bias: f32, half_width_pt: f32| {
            let u = LineUniformsGpu {
                mvp: self.mvp,
                depth_bias: bias,
                half_width_px: half_width_pt * self.pixels_per_point,
                vp_px: self.vp_px,
            };
            queue.write_buffer(buf, 0, bytemuck::bytes_of(&u));
        };
        write_lu(&res.u_line_grid, 0.0, 0.0);
        write_lu(&res.u_line_seam, 0.0008, SEAM_HALF_WIDTH_PT);
        write_lu(&res.u_line_hl, 0.0015, SEAM_HALF_WIDTH_PT + 0.5);
        write_lu(&res.u_line_outline, 0.0012, 0.0);

        if let Some(upd) = &self.updated_indices
            && res.index_cache_key != Some(upd.key)
        {
            let make_idx = |label: &str, data: &[u32]| -> (wgpu::Buffer, u32) {
                if data.is_empty() {
                    (
                        device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some(label),
                            size: 64,
                            usage: wgpu::BufferUsages::INDEX,
                            mapped_at_creation: false,
                        }),
                        0,
                    )
                } else {
                    (
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(label),
                            contents: bytemuck::cast_slice(data),
                            usage: wgpu::BufferUsages::INDEX,
                        }),
                        data.len() as u32,
                    )
                }
            };
            let (b, c) = make_idx("opaque_ebo", &upd.opaque);
            res.opaque_ebo = b;
            res.opaque_count = c;
            let (b, c) = make_idx("translucent_ebo", &upd.translucent);
            res.translucent_ebo = b;
            res.translucent_count = c;
            let (b, c) = make_idx("opaque_wire_ebo", &upd.opaque_wire);
            res.opaque_wire_ebo = b;
            res.opaque_wire_count = c;
            let (b, c) = make_idx("translucent_wire_ebo", &upd.translucent_wire);
            res.translucent_wire_ebo = b;
            res.translucent_wire_count = c;
            res.index_cache_key = Some(upd.key);
        }

        res.grid_line_vert_count = self.grid_lines.len() as u32;
        if !self.grid_lines.is_empty() {
            let bytes = bytemuck::cast_slice(&self.grid_lines);
            ensure_buffer_capacity(
                device,
                &mut res.grid_line_vbo,
                &mut res.grid_line_cap,
                bytes.len() as u64,
                "grid_line_vbo",
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            );
            queue.write_buffer(&res.grid_line_vbo, 0, bytes);
        }

        res.outline_line_vert_count = self.outline_lines.len() as u32;
        if !self.outline_lines.is_empty() {
            let bytes = bytemuck::cast_slice(&self.outline_lines);
            ensure_buffer_capacity(
                device,
                &mut res.outline_line_vbo,
                &mut res.outline_line_cap,
                bytes.len() as u64,
                "outline_line_vbo",
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            );
            queue.write_buffer(&res.outline_line_vbo, 0, bytes);
        }

        res.active_show_wireframe = self.show_wireframe;
        match &self.geometry {
            FrameGeometry::GpuZeroCopy {
                cloth_vbo,
                seam_vbo,
                seam_vert_count,
                hl_vbo,
                hl_vert_count,
            } => {
                res.active_cloth_vbo = Some(cloth_vbo.clone());
                res.active_seam_vbo = Some(seam_vbo.clone());
                res.active_seam_vert_count = *seam_vert_count;
                res.active_hl_vbo = Some(hl_vbo.clone());
                res.active_hl_vert_count = *hl_vert_count;
            }
            FrameGeometry::CpuUpload {
                cloth_verts,
                seam_verts,
                hl_verts,
            } => {
                if !cloth_verts.is_empty() {
                    let bytes = bytemuck::cast_slice(cloth_verts);
                    ensure_buffer_capacity(
                        device,
                        &mut res.cpu_cloth_vbo,
                        &mut res.cpu_cloth_cap,
                        bytes.len() as u64,
                        "cpu_cloth_vbo",
                        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    );
                    queue.write_buffer(&res.cpu_cloth_vbo, 0, bytes);
                    res.active_cloth_vbo = Some(res.cpu_cloth_vbo.clone());
                } else {
                    res.active_cloth_vbo = None;
                }
                if !seam_verts.is_empty() {
                    let bytes = bytemuck::cast_slice(seam_verts);
                    ensure_buffer_capacity(
                        device,
                        &mut res.cpu_seam_vbo,
                        &mut res.cpu_seam_cap,
                        bytes.len() as u64,
                        "cpu_seam_vbo",
                        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    );
                    queue.write_buffer(&res.cpu_seam_vbo, 0, bytes);
                    res.active_seam_vbo = Some(res.cpu_seam_vbo.clone());
                    res.active_seam_vert_count = seam_verts.len() as u32;
                } else {
                    res.active_seam_vbo = None;
                    res.active_seam_vert_count = 0;
                }
                if !hl_verts.is_empty() {
                    let bytes = bytemuck::cast_slice(hl_verts);
                    ensure_buffer_capacity(
                        device,
                        &mut res.cpu_hl_vbo,
                        &mut res.cpu_hl_cap,
                        bytes.len() as u64,
                        "cpu_hl_vbo",
                        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    );
                    queue.write_buffer(&res.cpu_hl_vbo, 0, bytes);
                    res.active_hl_vbo = Some(res.cpu_hl_vbo.clone());
                    res.active_hl_vert_count = hl_verts.len() as u32;
                } else {
                    res.active_hl_vbo = None;
                    res.active_hl_vert_count = 0;
                }
            }
            FrameGeometry::CpuCached => {
                // Keep existing active CPU VBOs without re-uploading (C3!)
            }
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<WgpuViewportResources>() else {
            return;
        };

        // 1. Adaptive floor grid, origin axes, floor shadow cue, press plate, mounted weights
        if res.grid_line_vert_count > 0 {
            render_pass.set_pipeline(&res.line_depth_pipe);
            render_pass.set_bind_group(0, &res.bg_line_grid, &[]);
            render_pass.set_vertex_buffer(0, res.grid_line_vbo.slice(..));
            render_pass.draw(0..res.grid_line_vert_count, 0..1);
        }

        // 2. Cloth mesh (opaque pass, optional wireframe, two-pass translucent X-ray pass)
        if let Some(cloth_vbo) = &res.active_cloth_vbo {
            if res.opaque_count > 0 {
                render_pass.set_pipeline(&res.cloth_opaque_pipe);
                render_pass.set_bind_group(0, &res.bg_cloth_opaque, &[]);
                render_pass.set_vertex_buffer(0, cloth_vbo.slice(..));
                render_pass.set_index_buffer(res.opaque_ebo.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..res.opaque_count, 0, 0..1);

                if res.active_show_wireframe && res.opaque_wire_count > 0 {
                    render_pass.set_pipeline(&res.cloth_wire_pipe);
                    render_pass.set_bind_group(0, &res.bg_cloth_wire_opaque, &[]);
                    render_pass.set_vertex_buffer(0, cloth_vbo.slice(..));
                    render_pass
                        .set_index_buffer(res.opaque_wire_ebo.slice(..), wgpu::IndexFormat::Uint32);
                    render_pass.draw_indexed(0..res.opaque_wire_count, 0, 0..1);
                }
            }

            if res.translucent_count > 0 {
                // Two-pass X-ray: back faces first, then front faces (V8)
                render_pass.set_pipeline(&res.cloth_translucent_back_pipe);
                render_pass.set_bind_group(0, &res.bg_cloth_translucent, &[]);
                render_pass.set_vertex_buffer(0, cloth_vbo.slice(..));
                render_pass
                    .set_index_buffer(res.translucent_ebo.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..res.translucent_count, 0, 0..1);

                render_pass.set_pipeline(&res.cloth_translucent_front_pipe);
                render_pass.set_bind_group(0, &res.bg_cloth_translucent, &[]);
                render_pass.set_vertex_buffer(0, cloth_vbo.slice(..));
                render_pass
                    .set_index_buffer(res.translucent_ebo.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..res.translucent_count, 0, 0..1);

                if res.active_show_wireframe && res.translucent_wire_count > 0 {
                    render_pass.set_pipeline(&res.cloth_wire_pipe);
                    render_pass.set_bind_group(0, &res.bg_cloth_wire_xray, &[]);
                    render_pass.set_vertex_buffer(0, cloth_vbo.slice(..));
                    render_pass.set_index_buffer(
                        res.translucent_wire_ebo.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    render_pass.draw_indexed(0..res.translucent_wire_count, 0, 0..1);
                }
            }
        }

        // 3. Seam lines
        if res.active_seam_vert_count > 0
            && let Some(seam_vbo) = &res.active_seam_vbo
        {
            render_pass.set_pipeline(&res.wide_line_depth_pipe);
            render_pass.set_bind_group(0, &res.bg_line_seam, &[]);
            render_pass.set_vertex_buffer(0, seam_vbo.slice(..));
            render_pass.draw(0..6, 0..res.active_seam_vert_count / 2);
        }

        // 4. Selection / Hover piece boundary outlines (V6)
        if res.outline_line_vert_count > 0 {
            render_pass.set_pipeline(&res.line_depth_pipe);
            render_pass.set_bind_group(0, &res.bg_line_outline, &[]);
            render_pass.set_vertex_buffer(0, res.outline_line_vbo.slice(..));
            render_pass.draw(0..res.outline_line_vert_count, 0..1);
        }

        // 5. Highlighted seam on top
        if res.active_hl_vert_count > 0
            && let Some(hl_vbo) = &res.active_hl_vbo
        {
            render_pass.set_pipeline(&res.wide_line_overlay_pipe);
            render_pass.set_bind_group(0, &res.bg_line_hl, &[]);
            render_pass.set_vertex_buffer(0, hl_vbo.slice(..));
            render_pass.draw(0..6, 0..res.active_hl_vert_count / 2);
        }
    }
}

#[derive(Clone, Copy)]
pub enum ViewportSolverRef<'a> {
    Gpu(&'a GpuInflatableSolver),
    Cpu(&'a InflatableSolver),
}

fn compute_visibility_hash(
    hidden_piece_ids: &HashSet<String>,
    hidden_chamber_ids: &HashSet<i32>,
) -> u64 {
    let mut ps: Vec<&String> = hidden_piece_ids.iter().collect();
    ps.sort();
    let mut cs: Vec<i32> = hidden_chamber_ids.iter().copied().collect();
    cs.sort();
    let mut h = DefaultHasher::new();
    ps.hash(&mut h);
    cs.hash(&mut h);
    h.finish()
}

fn build_indices_for_mesh(
    mesh: &SimMesh,
    xray_mode: bool,
    hidden_piece_ids: &HashSet<String>,
    hidden_chamber_ids: &HashSet<i32>,
    key: IndexCacheKey,
) -> PendingIndices {
    let piece_hidden: Vec<bool> = mesh
        .piece_ranges
        .iter()
        .map(|r| hidden_piece_ids.contains(&r.piece_id))
        .collect();
    let n_t = mesh.num_triangles;
    let mut opaque = Vec::with_capacity(n_t * 3);
    let mut translucent = Vec::new();
    let mut opaque_wire = Vec::with_capacity(n_t * 6);
    let mut translucent_wire = Vec::new();

    for t in 0..n_t {
        let p_idx = mesh.tri_piece_idx[t];
        if piece_hidden.get(p_idx).copied().unwrap_or(false) {
            continue;
        }
        let cin = mesh.tri_chamber_in[t];
        let cout = mesh.tri_chamber_out[t];
        let is_divider = cin >= 0 && cout >= 0;
        let ch_hidden = if is_divider {
            hidden_chamber_ids.contains(&cin) && hidden_chamber_ids.contains(&cout)
        } else if cin >= 0 {
            hidden_chamber_ids.contains(&cin)
        } else if cout >= 0 {
            hidden_chamber_ids.contains(&cout)
        } else {
            false
        };
        if ch_hidden {
            continue;
        }
        let i0 = mesh.triangles[t * 3] as u32;
        let i1 = mesh.triangles[t * 3 + 1] as u32;
        let i2 = mesh.triangles[t * 3 + 2] as u32;
        if xray_mode && !is_divider {
            translucent.extend_from_slice(&[i0, i1, i2]);
            translucent_wire.extend_from_slice(&[i0, i1, i1, i2, i2, i0]);
        } else {
            opaque.extend_from_slice(&[i0, i1, i2]);
            opaque_wire.extend_from_slice(&[i0, i1, i1, i2, i2, i0]);
        }
    }
    PendingIndices {
        key,
        opaque,
        translucent,
        opaque_wire,
        translucent_wire,
    }
}

/// Adaptive 3D floor grid spacing (m) based on camera distance (V8): 1, 5, 10, or 50 cm.
pub fn adaptive_floor_grid_step_m(camera_distance: f32) -> f32 {
    if camera_distance < 0.35 {
        0.01 // 1 cm
    } else if camera_distance < 1.1 {
        0.05 // 5 cm
    } else if camera_distance < 3.5 {
        0.10 // 10 cm
    } else {
        0.50 // 50 cm
    }
}

#[allow(clippy::too_many_arguments)]
fn build_grid_and_gizmo_lines(
    floor_y: f64,
    press_plate_y: f64,
    plate_center_xz: [f64; 2],
    camera_distance: f32,
    mesh_aabb: ([f32; 3], [f32; 3]),
    project: &InflatableProject,
    bound_weights: &[BoundWeight],
    weight_centroids: &[[f64; 3]],
    pal: &theme::Palette,
) -> (Vec<LineVertexGpu>, f32) {
    let mut out = Vec::with_capacity(512);
    let push_line = |buf: &mut Vec<LineVertexGpu>, a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        buf.push(LineVertexGpu {
            px: a[0],
            py: a[1],
            pz: a[2],
            r: c[0],
            g: c[1],
            b: c[2],
        });
        buf.push(LineVertexGpu {
            px: b[0],
            py: b[1],
            pz: b[2],
            r: c[0],
            g: c[1],
            b: c[2],
        });
    };

    let gy = floor_y as f32;
    let step = adaptive_floor_grid_step_m(camera_distance);
    let half_lines: i32 = 12;
    let span = step * (half_lines as f32);

    // Distinct floor-on vs floor-off palette (V8)
    let minor_col = if project.sim_settings.floor_enabled {
        pal.vp_grid_minor
    } else {
        [
            pal.vp_grid_minor[0] * 0.72,
            pal.vp_grid_minor[1] * 0.72,
            pal.vp_grid_minor[2] * 0.72,
        ]
    };
    let major_col = if project.sim_settings.floor_enabled {
        pal.vp_grid_major
    } else {
        pal.vp_grid_minor
    };

    let major_every = 5;
    for s in -half_lines..=half_lines {
        if s == 0 {
            continue; // Origin X/Z drawn in red/blue below
        }
        let t = (s as f32) * step;
        let col = if s.rem_euclid(major_every) == 0 {
            major_col
        } else {
            minor_col
        };
        push_line(&mut out, [-span, gy, t], [span, gy, t], col);
        push_line(&mut out, [t, gy, -span], [t, gy, span], col);
    }

    // World origin X (red) and Z (blue) lines (V8)
    let x_col = [0.85, 0.28, 0.28];
    let z_col = [0.28, 0.52, 0.92];
    push_line(&mut out, [-span, gy, 0.0], [span, gy, 0.0], x_col);
    push_line(&mut out, [0.0, gy, -span], [0.0, gy, span], z_col);

    // Floor contact cue: soft shadow footprint rings under the mesh AABB when floor is ON (V8)
    if project.sim_settings.floor_enabled {
        let cx = (mesh_aabb.0[0] + mesh_aabb.1[0]) * 0.5;
        let cz = (mesh_aabb.0[2] + mesh_aabb.1[2]) * 0.5;
        let rx = ((mesh_aabb.1[0] - mesh_aabb.0[0]) * 0.52).clamp(0.03, span);
        let rz = ((mesh_aabb.1[2] - mesh_aabb.0[2]) * 0.52).clamp(0.03, span);
        let clearance = (mesh_aabb.0[1] - gy).max(0.0);
        let contact_alpha = (1.0 - clearance / 0.35).clamp(0.15, 1.0);
        let segs = 28usize;
        for ring in 0..3 {
            let scale = 0.55 + (ring as f32) * 0.22;
            let fade = contact_alpha * (1.0 - (ring as f32) * 0.28);
            let sc = if pal.dark {
                [
                    0.05 + 0.06 * (1.0 - fade),
                    0.07 + 0.08 * (1.0 - fade),
                    0.10 + 0.10 * (1.0 - fade),
                ]
            } else {
                [
                    0.52 + 0.28 * (1.0 - fade),
                    0.56 + 0.28 * (1.0 - fade),
                    0.64 + 0.24 * (1.0 - fade),
                ]
            };
            let sy = gy + 0.0005;
            for k in 0..segs {
                let a0 = (k as f32) * std::f32::consts::TAU / (segs as f32);
                let a1 = ((k + 1) as f32) * std::f32::consts::TAU / (segs as f32);
                push_line(
                    &mut out,
                    [cx + rx * scale * a0.cos(), sy, cz + rz * scale * a0.sin()],
                    [cx + rx * scale * a1.cos(), sy, cz + rz * scale * a1.sin()],
                    sc,
                );
            }
        }
    }

    if project.sim_settings.press_plate_enabled {
        let py = press_plate_y as f32;
        let pcx = plate_center_xz[0] as f32;
        let pcz = plate_center_xz[1] as f32;
        let ps = if project.sim_settings.press_plate_size_cm > 1e-4 {
            (project.sim_settings.press_plate_size_cm * 0.005) as f32
        } else {
            let rx = (mesh_aabb.1[0] - mesh_aabb.0[0]) * 0.65;
            let rz = (mesh_aabb.1[2] - mesh_aabb.0[2]) * 0.65;
            rx.max(rz).clamp(0.16, 1.5)
        };
        let pc = [0.95, 0.55, 0.15];
        push_line(
            &mut out,
            [pcx - ps, py, pcz - ps],
            [pcx + ps, py, pcz - ps],
            pc,
        );
        push_line(
            &mut out,
            [pcx + ps, py, pcz - ps],
            [pcx + ps, py, pcz + ps],
            pc,
        );
        push_line(
            &mut out,
            [pcx + ps, py, pcz + ps],
            [pcx - ps, py, pcz + ps],
            pc,
        );
        push_line(
            &mut out,
            [pcx - ps, py, pcz + ps],
            [pcx - ps, py, pcz - ps],
            pc,
        );
        push_line(
            &mut out,
            [pcx - ps, py, pcz - ps],
            [pcx + ps, py, pcz + ps],
            pc,
        );
        push_line(
            &mut out,
            [pcx + ps, py, pcz - ps],
            [pcx - ps, py, pcz + ps],
            pc,
        );
    }

    for (idx, bw) in bound_weights.iter().enumerate() {
        let c = weight_centroids.get(idx).copied().unwrap_or(bw.init_pos_m);
        let (cx, cy, cz) = (c[0] as f32, c[1] as f32, c[2] as f32);
        let col = if bw.enabled {
            [1.0_f32, 0.62, 0.15]
        } else {
            [0.45_f32, 0.50, 0.58]
        };
        let r = (bw.radius_m as f32).clamp(0.012, 0.15);
        let ring_segs = 16usize;
        for k in 0..ring_segs {
            let a0 = (k as f32) * std::f32::consts::TAU / (ring_segs as f32);
            let a1 = ((k + 1) as f32) * std::f32::consts::TAU / (ring_segs as f32);
            push_line(
                &mut out,
                [cx + r * a0.cos(), cy, cz + r * a0.sin()],
                [cx + r * a1.cos(), cy, cz + r * a1.sin()],
                col,
            );
        }
        push_line(&mut out, [cx - r, cy, cz], [cx + r, cy, cz], col);
        push_line(&mut out, [cx, cy, cz - r], [cx, cy, cz + r], col);

        if bw.enabled && bw.mass_kg > 0.0 {
            let arrow_len = (0.06 + 0.035 * (1.0 + bw.mass_kg as f32).ln()).clamp(0.06, 0.20);
            let tip_y = cy - arrow_len;
            push_line(&mut out, [cx, cy, cz], [cx, tip_y, cz], col);
            let ah = 0.014_f32;
            push_line(&mut out, [cx, tip_y, cz], [cx - ah, tip_y + ah, cz], col);
            push_line(&mut out, [cx, tip_y, cz], [cx + ah, tip_y + ah, cz], col);
            push_line(&mut out, [cx, tip_y, cz], [cx, tip_y + ah, cz - ah], col);
            push_line(&mut out, [cx, tip_y, cz], [cx, tip_y + ah, cz + ah], col);

            let bs = (0.016 + 0.008 * (1.0 + bw.mass_kg as f32).ln()).clamp(0.016, 0.045);
            let y0 = tip_y - bs * 2.0;
            let y1 = tip_y;
            let bcol = [0.98_f32, 0.45, 0.12];
            let corners = [
                [cx - bs, y0, cz - bs],
                [cx + bs, y0, cz - bs],
                [cx + bs, y0, cz + bs],
                [cx - bs, y0, cz + bs],
                [cx - bs, y1, cz - bs],
                [cx + bs, y1, cz - bs],
                [cx + bs, y1, cz + bs],
                [cx - bs, y1, cz + bs],
            ];
            for &(i, j) in &[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ] {
                push_line(&mut out, corners[i], corners[j], bcol);
            }
        }
    }

    (out, step)
}

/// Build boundary outline lines for selected and hovered pieces (V6).
fn build_piece_outline_lines(
    mesh: &SimMesh,
    positions: &[f64],
    selected_pieces: &[String],
    hovered_piece_id: Option<&str>,
    preview_piece_id: Option<&str>,
    preview_mat: Mat4,
    pal: &theme::Palette,
) -> Vec<LineVertexGpu> {
    let mut out = Vec::new();
    let mut emit_piece_outline = |piece_id: &str, color: [f32; 3]| {
        let Some(range) = mesh.piece_ranges.iter().find(|r| r.piece_id == piece_id) else {
            return;
        };
        let use_preview = preview_piece_id == Some(piece_id);
        let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for t in range.tri_start..range.tri_end {
            let v0 = mesh.triangles[t * 3];
            let v1 = mesh.triangles[t * 3 + 1];
            let v2 = mesh.triangles[t * 3 + 2];
            for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        for ((a, b), cnt) in edge_counts {
            if cnt == 1 {
                let a3 = a * 3;
                let b3 = b * 3;
                if a3 + 2 < positions.len() && b3 + 2 < positions.len() {
                    let mut pa = Vec3::new(
                        positions[a3] as f32,
                        positions[a3 + 1] as f32,
                        positions[a3 + 2] as f32,
                    );
                    let mut pb = Vec3::new(
                        positions[b3] as f32,
                        positions[b3 + 1] as f32,
                        positions[b3 + 2] as f32,
                    );
                    if use_preview {
                        pa = preview_mat.transform_point3(pa);
                        pb = preview_mat.transform_point3(pb);
                    }
                    out.push(LineVertexGpu {
                        px: pa.x,
                        py: pa.y,
                        pz: pa.z,
                        r: color[0],
                        g: color[1],
                        b: color[2],
                    });
                    out.push(LineVertexGpu {
                        px: pb.x,
                        py: pb.y,
                        pz: pb.z,
                        r: color[0],
                        g: color[1],
                        b: color[2],
                    });
                }
            }
        }
    };

    if let Some(hpid) = hovered_piece_id
        && !selected_pieces.iter().any(|s| s == hpid)
    {
        emit_piece_outline(hpid, pal.vp_hover_outline);
    }
    for spid in selected_pieces {
        emit_piece_outline(spid, pal.vp_selection_outline);
    }
    out
}

fn build_cpu_geometry(
    solver: &InflatableSolver,
    project: &InflatableProject,
    color_mode: ColorMode3D,
    colormap: ColormapKind,
    show_seams: bool,
    highlighted_seam_idx: Option<usize>,
) -> FrameGeometry {
    let n_v = solver.mesh.num_vertices;
    let mut cloth_verts = Vec::with_capacity(n_v);

    let high_strain = project.material.high_strain_pct.max(1.0) as f32;
    let cloth_break = project.material.cloth_break_strength_n_per_cm.max(10.0) as f32;
    let mut ch_colors = [[0.55_f32, 0.60, 0.68]; 32];
    for ch in &project.chambers {
        if ch.id >= 0 && (ch.id as usize) < ch_colors.len() {
            ch_colors[ch.id as usize] = parse_hex_rgb(&ch.color);
        }
    }

    let isect = (color_mode == ColorMode3D::Intersections).then(|| {
        InflatableSolver::mesh_intersection_vertex_flags(
            &solver.mesh,
            &project.material,
            &solver.positions,
        )
    });
    for i in 0..n_v {
        let i3 = i * 3;
        let col = match color_mode {
            ColorMode3D::Intersections if isect.as_ref().is_some_and(|f| f[i]) => ISECT_HIT_RGB,
            ColorMode3D::Intersections => ISECT_BASE_RGB,
            ColorMode3D::Chamber => {
                let cin = solver.mesh.vert_chamber_in[i];
                let cout = solver.mesh.vert_chamber_out[i];
                if cin >= 0 && cout >= 0 {
                    [0.92, 0.58, 0.18]
                } else if cin >= 0 && (cin as usize) < ch_colors.len() {
                    ch_colors[cin as usize]
                } else if cout >= 0 && (cout as usize) < ch_colors.len() {
                    ch_colors[cout as usize]
                } else {
                    [0.55, 0.60, 0.68]
                }
            }
            ColorMode3D::Strain => {
                scalar_to_rgb_with(solver.vert_strain[i] as f32 / high_strain, colormap)
            }
            ColorMode3D::Tension if solver.vert_util[i] >= 1.0 => RIP_RGB,
            ColorMode3D::Tension => scalar_to_rgb_with(
                (solver.vert_tension_n_per_cm[i] as f32 / cloth_break).min(0.999),
                colormap,
            ),
            ColorMode3D::SafetyFactor => safety_factor_rgb(solver.vert_util[i] as f32),
        };
        cloth_verts.push(RenderVertexGpu {
            px: solver.positions[i3] as f32,
            py: solver.positions[i3 + 1] as f32,
            pz: solver.positions[i3 + 2] as f32,
            nx: solver.vert_normals[i3] as f32,
            ny: solver.vert_normals[i3 + 1] as f32,
            nz: solver.vert_normals[i3 + 2] as f32,
            r: col[0],
            g: col[1],
            b: col[2],
            _pad: 0.0,
        });
    }

    let mut seam_verts = Vec::new();
    let mut hl_verts = Vec::new();
    if show_seams || highlighted_seam_idx.is_some() {
        let seam_break_default = project.material.seam_break_strength_n_per_cm.max(10.0) as f32;
        let cloth_break_default = project.material.cloth_break_strength_n_per_cm.max(10.0) as f32;
        for se in &solver.mesh.seam_render_edges {
            let is_hl = highlighted_seam_idx == Some(se.seam_idx);
            if !show_seams && !is_hl {
                continue;
            }
            let a3 = se.v0 * 3;
            let b3 = se.v1 * 3;
            let pa = [
                solver.positions[a3] as f32,
                solver.positions[a3 + 1] as f32,
                solver.positions[a3 + 2] as f32,
            ];
            let pb = [
                solver.positions[b3] as f32,
                solver.positions[b3 + 1] as f32,
                solver.positions[b3 + 2] as f32,
            ];
            if is_hl {
                let c = [0.13, 0.83, 0.93]; // Cyan highlight matching 2D theme
                hl_verts.push(LineVertexGpu {
                    px: pa[0],
                    py: pa[1],
                    pz: pa[2],
                    r: c[0],
                    g: c[1],
                    b: c[2],
                });
                hl_verts.push(LineVertexGpu {
                    px: pb[0],
                    py: pb[1],
                    pz: pb[2],
                    r: c[0],
                    g: c[1],
                    b: c[2],
                });
                continue;
            }
            let col = match color_mode {
                ColorMode3D::Tension | ColorMode3D::Strain | ColorMode3D::SafetyFactor => {
                    let t0 = solver
                        .stitch_tension_n_per_cm
                        .get(se.stitch_idx0)
                        .copied()
                        .unwrap_or(0.0) as f32;
                    let t1 = solver
                        .stitch_tension_n_per_cm
                        .get(se.stitch_idx1)
                        .copied()
                        .unwrap_or(0.0) as f32;
                    let b0 = solver
                        .mat_table
                        .stitch_break_n_per_cm
                        .get(se.stitch_idx0)
                        .copied()
                        .unwrap_or(seam_break_default as f64) as f32;
                    let b1 = solver
                        .mat_table
                        .stitch_break_n_per_cm
                        .get(se.stitch_idx1)
                        .copied()
                        .unwrap_or(seam_break_default as f64) as f32;
                    let c0 = solver
                        .mat_table
                        .stitch_cloth_break_n_per_cm
                        .get(se.stitch_idx0)
                        .copied()
                        .unwrap_or(cloth_break_default as f64) as f32;
                    let c1 = solver
                        .mat_table
                        .stitch_cloth_break_n_per_cm
                        .get(se.stitch_idx1)
                        .copied()
                        .unwrap_or(cloth_break_default as f64) as f32;
                    let eff0 = if b0 <= 0.0 { c0 } else { b0 };
                    let eff1 = if b1 <= 0.0 { c1 } else { b1 };
                    let u_seam = (t0 / eff0.max(1.0)).max(t1 / eff1.max(1.0));
                    if color_mode == ColorMode3D::SafetyFactor {
                        safety_factor_rgb(u_seam)
                    } else {
                        heat_rgb(u_seam, colormap)
                    }
                }
                ColorMode3D::Chamber | ColorMode3D::Intersections => solver
                    .mesh
                    .seam_colors
                    .get(se.seam_idx)
                    .map(|h| parse_hex_rgb(h))
                    .unwrap_or([0.95, 0.35, 0.2]),
            };
            seam_verts.push(LineVertexGpu {
                px: pa[0],
                py: pa[1],
                pz: pa[2],
                r: col[0],
                g: col[1],
                b: col[2],
            });
            seam_verts.push(LineVertexGpu {
                px: pb[0],
                py: pb[1],
                pz: pb[2],
                r: col[0],
                g: col[1],
                b: col[2],
            });
        }
    }

    FrameGeometry::CpuUpload {
        cloth_verts,
        seam_verts,
        hl_verts,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoseGizmoMode {
    Move,
    Rotate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GizmoHandle {
    X,
    Y,
    Z,
    Center,
}

impl GizmoHandle {
    fn vec3(self) -> Vec3 {
        match self {
            GizmoHandle::X => Vec3::X,
            GizmoHandle::Y => Vec3::Y,
            GizmoHandle::Z => Vec3::Z,
            GizmoHandle::Center => Vec3::ZERO,
        }
    }

    fn dvec3(self) -> DVec3 {
        match self {
            GizmoHandle::X => DVec3::X,
            GizmoHandle::Y => DVec3::Y,
            GizmoHandle::Z => DVec3::Z,
            GizmoHandle::Center => DVec3::ZERO,
        }
    }

    fn label(self) -> &'static str {
        match self {
            GizmoHandle::X => "X",
            GizmoHandle::Y => "Y",
            GizmoHandle::Z => "Z",
            GizmoHandle::Center => "XYZ",
        }
    }

    fn color(self, pal: &theme::Palette, highlighted: bool, faded: bool) -> Color32 {
        let base = match (self, highlighted) {
            (GizmoHandle::X, false) => pal.axis_x,
            (GizmoHandle::X, true) => pal.axis_x_hl,
            (GizmoHandle::Y, false) => pal.axis_y,
            (GizmoHandle::Y, true) => pal.axis_y_hl,
            (GizmoHandle::Z, false) => pal.axis_z,
            (GizmoHandle::Z, true) => pal.axis_z_hl,
            (GizmoHandle::Center, false) => pal.vertex_fill,
            (GizmoHandle::Center, true) => pal.accent,
        };
        if faded {
            Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 60)
        } else {
            base
        }
    }
}

struct ActiveGizmoDrag {
    piece_id: String,
    mode: PoseGizmoMode,
    handle: GizmoHandle,
    pivot_m: Vec3,
    start_hint: Init3DHint,
    pre_drag_snapshot: InflatableProject,
    start_param: f64,
    start_plane_hit: Vec3,
    last_screen_angle: f64,
    accum_angle_rad: f64,
    current_delta_m: Vec3,
    current_angle_rad: f32,
    live_label: String,
}

pub struct Viewport3DCache {
    last_index_key: Option<IndexCacheKey>,
    last_cpu_geom_key: Option<CpuGeomCacheKey>,
    pub pose_edit_enabled: bool,
    pub pose_gizmo_mode: PoseGizmoMode,
    active_drag: Option<ActiveGizmoDrag>,
    /// Stored HUD rects from previous frame for exact click blocking (B3 + V8).
    pub last_hud_rect: Option<Rect>,
    pub last_legend_rect: Option<Rect>,
    pub last_triad_rect: Option<Rect>,
    /// Legend popup state for Strain Scale Max & Auto (V4 + L6).
    pub strain_scale_popup_open: bool,
    pub auto_strain_scale: bool,
    /// Numeric pose entry popup when clicking the gizmo pill (V5).
    pub numeric_pose_open: bool,
    pub numeric_pose_delta_cm: [f64; 3],
    pub numeric_pose_rot_deg: f64,
    /// Last hovered piece id (V6).
    hovered_piece_id: Option<String>,
    /// Last clicked triad axis to toggle opposite view on repeat click (V2).
    last_triad_preset: Option<CameraPreset>,
}

impl Default for Viewport3DCache {
    fn default() -> Self {
        Self {
            last_index_key: None,
            last_cpu_geom_key: None,
            pose_edit_enabled: false,
            pose_gizmo_mode: PoseGizmoMode::Move,
            active_drag: None,
            last_hud_rect: None,
            last_legend_rect: None,
            last_triad_rect: None,
            strain_scale_popup_open: false,
            auto_strain_scale: false,
            numeric_pose_open: false,
            numeric_pose_delta_cm: [0.0; 3],
            numeric_pose_rot_deg: 0.0,
            hovered_piece_id: None,
            last_triad_preset: None,
        }
    }
}

pub fn project_world_to_screen(p: Vec3, mvp: Mat4, rect: Rect) -> Option<Pos2> {
    let clip = mvp * Vec4::new(p.x, p.y, p.z, 1.0);
    if clip.w <= 0.001 {
        return None;
    }
    let ndc_x = clip.x / clip.w;
    let ndc_y = clip.y / clip.w;
    let sx = rect.min.x + (ndc_x * 0.5 + 0.5) * rect.width();
    let sy = rect.min.y + (0.5 - ndc_y * 0.5) * rect.height();
    Some(Pos2::new(sx, sy))
}

fn screen_to_world_ray(pos: Pos2, inv_mvp: Mat4, rect: Rect) -> (Vec3, Vec3) {
    let ndc_x = ((pos.x - rect.min.x) / rect.width().max(1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((pos.y - rect.min.y) / rect.height().max(1.0)) * 2.0;
    let near_h = inv_mvp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let far_h = inv_mvp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    let p_near = near_h.truncate() / near_h.w.abs().max(1e-6) * near_h.w.signum();
    let p_far = far_h.truncate() / far_h.w.abs().max(1e-6) * far_h.w.signum();
    let dir = (p_far - p_near).normalize_or_zero();
    (p_near, dir)
}

fn ray_plane_intersect(
    ray_origin: Vec3,
    ray_dir: Vec3,
    plane_pt: Vec3,
    plane_normal: Vec3,
) -> Option<Vec3> {
    let denom = ray_dir.dot(plane_normal);
    if denom.abs() < 1e-5 {
        return None;
    }
    let t = (plane_pt - ray_origin).dot(plane_normal) / denom;
    if t >= 0.0 {
        Some(ray_origin + ray_dir * t)
    } else {
        None
    }
}

fn dist_pt_to_seg_2d(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn ray_axis_closest_param(ray_origin: Vec3, ray_dir: Vec3, pivot: Vec3, axis: Vec3) -> Option<f64> {
    let w0 = pivot - ray_origin;
    let b = axis.dot(ray_dir);
    let denom = 1.0 - b * b;
    if denom < 0.01 {
        return None;
    }
    let d = axis.dot(w0);
    let e = ray_dir.dot(w0);
    Some(((b * e - d) / denom) as f64)
}

fn wrap_angle_pi(mut a: f64) -> f64 {
    while a > std::f64::consts::PI {
        a -= 2.0 * std::f64::consts::PI;
    }
    while a < -std::f64::consts::PI {
        a += 2.0 * std::f64::consts::PI;
    }
    a
}

fn ring_axes_for_hint(hint: &Option<Init3DHint>) -> [bool; 3] {
    match hint {
        None | Some(Init3DHint::Plane { .. }) | Some(Init3DHint::LensCurved { .. }) => {
            [true, true, true]
        }
        Some(Init3DHint::Cylinder { .. }) => [false, true, false],
        Some(Init3DHint::CylinderX { .. }) => [true, false, false],
    }
}

fn axis_ring_points(pivot: Vec3, axis: GizmoHandle, radius: f32) -> [Vec3; 48] {
    let (u, v) = match axis {
        GizmoHandle::X => (Vec3::Y, Vec3::Z),
        GizmoHandle::Y => (Vec3::Z, Vec3::X),
        _ => (Vec3::X, Vec3::Y),
    };
    let mut pts = [Vec3::ZERO; 48];
    for (i, pt) in pts.iter_mut().enumerate() {
        let th = (i as f32 / 48.0) * std::f32::consts::TAU;
        *pt = pivot + (u * th.cos() + v * th.sin()) * radius;
    }
    pts
}

fn is_axis_degenerate(axis: Vec3, view_dir: Vec3) -> bool {
    // Within ~10 degrees of view direction: cos(10°) ≈ 0.9848 (V5)
    axis.dot(view_dir).abs() > 0.985
}

#[allow(clippy::too_many_arguments)]
fn hit_test_gizmo(
    ptr: Pos2,
    pivot: Vec3,
    view_dir: Vec3,
    gizmo_scale: f32,
    mode: PoseGizmoMode,
    enabled_rot_axes: [bool; 3],
    mvp: Mat4,
    rect: Rect,
) -> Option<GizmoHandle> {
    let mut best: Option<(GizmoHandle, f32)> = None;
    let axes = [GizmoHandle::X, GizmoHandle::Y, GizmoHandle::Z];
    match mode {
        PoseGizmoMode::Move => {
            let p0 = project_world_to_screen(pivot, mvp, rect)?;
            // Center dot for free camera-plane move (V5)
            let dc = ptr.distance(p0);
            if dc <= 9.0 {
                return Some(GizmoHandle::Center);
            }
            for ax in axes {
                if is_axis_degenerate(ax.vec3(), view_dir) {
                    continue;
                }
                if let Some(p1) =
                    project_world_to_screen(pivot + ax.vec3() * gizmo_scale, mvp, rect)
                {
                    let d = dist_pt_to_seg_2d(ptr, p0, p1).min(ptr.distance(p1));
                    if d <= 12.0 && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((ax, d));
                    }
                }
            }
        }
        PoseGizmoMode::Rotate => {
            for (idx, ax) in axes.into_iter().enumerate() {
                if !enabled_rot_axes[idx] {
                    continue;
                }
                let pts = axis_ring_points(pivot, ax, gizmo_scale * 0.85);
                let mut min_d = f32::INFINITY;
                for i in 0..pts.len() {
                    let a = pts[i];
                    let b = pts[(i + 1) % pts.len()];
                    if let (Some(sa), Some(sb)) = (
                        project_world_to_screen(a, mvp, rect),
                        project_world_to_screen(b, mvp, rect),
                    ) {
                        min_d = min_d.min(dist_pt_to_seg_2d(ptr, sa, sb));
                    }
                }
                if min_d <= 10.0 && best.is_none_or(|(_, bd)| min_d < bd) {
                    best = Some((ax, min_d));
                }
            }
        }
    }
    best.map(|(ax, _)| ax)
}

#[derive(Clone)]
struct HoverPickHit {
    piece_id: String,
    piece_name: String,
    tri_idx: usize,
    bary: [f32; 3],
    world_pos: Vec3,
}

/// Raycast against live vertex positions; returns hit piece, triangle index, barycentric weights, and world point.
fn raycast_pick_piece_hit(
    ray_origin: Vec3,
    ray_dir: Vec3,
    mesh: &SimMesh,
    positions: &[f64],
    hidden_piece_ids: &HashSet<String>,
    hidden_chamber_ids: &HashSet<i32>,
) -> Option<HoverPickHit> {
    let mut best_t = f32::INFINITY;
    let mut best_hit: Option<(&str, &str, usize, [f32; 3])> = None;

    for range in &mesh.piece_ranges {
        if hidden_piece_ids.contains(&range.piece_id) {
            continue;
        }
        let cin_hid = range
            .chamber_in
            .is_some_and(|c| hidden_chamber_ids.contains(&c));
        let cout_hid = range
            .chamber_out
            .is_some_and(|c| hidden_chamber_ids.contains(&c));
        if cin_hid && (range.chamber_out.is_none() || cout_hid) {
            continue;
        }

        for t in range.tri_start..range.tri_end {
            let i0 = mesh.triangles[t * 3] * 3;
            let i1 = mesh.triangles[t * 3 + 1] * 3;
            let i2 = mesh.triangles[t * 3 + 2] * 3;
            if i0 + 2 >= positions.len() || i1 + 2 >= positions.len() || i2 + 2 >= positions.len() {
                continue;
            }
            let v0 = Vec3::new(
                positions[i0] as f32,
                positions[i0 + 1] as f32,
                positions[i0 + 2] as f32,
            );
            let v1 = Vec3::new(
                positions[i1] as f32,
                positions[i1 + 1] as f32,
                positions[i1 + 2] as f32,
            );
            let v2 = Vec3::new(
                positions[i2] as f32,
                positions[i2 + 1] as f32,
                positions[i2 + 2] as f32,
            );
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let h = ray_dir.cross(e2);
            let a = e1.dot(h);
            if a.abs() < 1e-7 {
                continue;
            }
            let f = 1.0 / a;
            let s = ray_origin - v0;
            let u = f * s.dot(h);
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = f * ray_dir.dot(q);
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let dist = f * e2.dot(q);
            if dist > 0.002 && dist < best_t {
                best_t = dist;
                best_hit = Some((
                    range.piece_id.as_str(),
                    range.piece_name.as_str(),
                    t,
                    [1.0 - u - v, u, v],
                ));
            }
        }
    }

    best_hit.map(|(pid, pname, tri_idx, bary)| HoverPickHit {
        piece_id: pid.to_string(),
        piece_name: pname.to_string(),
        tri_idx,
        bary,
        world_pos: ray_origin + ray_dir * best_t,
    })
}

fn paint_vertical_gradient(
    painter: &egui::Painter,
    rect: Rect,
    top_rgb: [f32; 3],
    bot_rgb: [f32; 3],
) {
    let top = theme::rgb_f32_to_color32(top_rgb);
    let bot = theme::rgb_f32_to_color32(bot_rgb);
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), top);
    mesh.colored_vertex(rect.right_top(), top);
    mesh.colored_vertex(rect.right_bottom(), bot);
    mesh.colored_vertex(rect.left_bottom(), bot);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(egui::Shape::mesh(mesh));
}

#[allow(clippy::too_many_arguments)]
pub fn render_viewport_3d(
    ui: &mut egui::Ui,
    cache: &mut Viewport3DCache,
    mesh_gen: u64,
    source: ViewportSolverRef<'_>,
    project: &mut InflatableProject,
    selection: &mut Selection,
    camera: &mut OrbitCamera,
    color_mode: &mut ColorMode3D,
    colormap: &mut ColormapKind,
    show_wireframe: &mut bool,
    show_seams: &mut bool,
    xray_mode: &mut bool,
    hidden_piece_ids: &HashSet<String>,
    hidden_chamber_ids: &HashSet<i32>,
    highlighted_seam_idx: Option<usize>,
    telemetry: &SimTelemetry,
    field_snapshot: Option<&SimFieldSnapshot>,
) -> UiOutcome {
    let mut out = UiOutcome::default();
    let pal = theme::palette(ui);

    // Tick smooth camera animation (V2)
    if camera.tick_animation() {
        ui.ctx().request_repaint();
    }

    // 99th-percentile Auto strain scale rounded to clean ticks (avoids 1-corner outlier washout)
    if cache.auto_strain_scale && *color_mode == ColorMode3D::Strain {
        let base_p99 = field_snapshot
            .filter(|s| s.mesh_gen == mesh_gen && s.strain_p99_pct > 1e-4)
            .map(|s| s.strain_p99_pct)
            .unwrap_or(telemetry.max_cloth_strain_pct);
        let target = nice_max(base_p99.max(0.5)).clamp(1.0, 50.0);
        if (project.material.high_strain_pct - target).abs() > 0.05 {
            project.material.high_strain_pct = target;
            out.live_sim_update = true;
        }
    }

    let rect = ui.available_rect_before_wrap();
    let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
    let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
    let (mvp, eye) = camera.view_proj(aspect);
    let inv_mvp = mvp.inverse();

    let (
        mesh,
        pick_positions,
        mesh_aabb,
        floor_y,
        press_plate_y,
        bound_weights,
        weight_centroids_owned,
    ) = match source {
        ViewportSolverRef::Gpu(g) => {
            let live_pos = if !cache.pose_edit_enabled
                && let Some(snap) = field_snapshot
                && snap.mesh_gen == mesh_gen
                && snap.positions.len() == g.mesh.num_vertices * 3
            {
                snap.positions.as_slice()
            } else {
                g.mesh.init_positions.as_slice()
            };
            (
                &g.mesh,
                live_pos,
                g.cached_aabb,
                g.floor_y,
                g.press_plate_y,
                &g.bound_weights,
                g.weight_centroids_3d().to_vec(),
            )
        }
        ViewportSolverRef::Cpu(c) => {
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for ch in c.positions.as_chunks::<3>().0 {
                for k in 0..3 {
                    let v = ch[k] as f32;
                    mn[k] = mn[k].min(v);
                    mx[k] = mx[k].max(v);
                }
            }
            let aabb = if mn[0].is_finite() {
                (mn, mx)
            } else {
                ([-0.2; 3], [0.2; 3])
            };
            (
                &c.mesh,
                c.positions.as_slice(),
                aabb,
                c.floor_y,
                c.press_plate_y,
                &c.bound_weights,
                c.bound_weights
                    .iter()
                    .map(|bw| c.weight_centroid_3d(bw))
                    .collect(),
            )
        }
    };

    // Real previous-frame HUD exclusion rects (fixes B3!)
    let fallback_hud = Rect::from_min_size(
        rect.min + EguiVec2::new(10.0, 10.0),
        EguiVec2::new((rect.width() - 20.0).clamp(200.0, 740.0), 32.0),
    );
    let hud_excl = cache.last_hud_rect.unwrap_or(fallback_hud);
    let legend_excl = cache.last_legend_rect.unwrap_or(Rect::NOTHING);
    let triad_excl = cache.last_triad_rect.unwrap_or(Rect::NOTHING);

    let pointer_pos = response.interact_pointer_pos().or_else(|| {
        if response.hovered() {
            ui.input(|i| i.pointer.hover_pos())
        } else {
            None
        }
    });
    let press_origin = ui.input(|i| i.pointer.press_origin());
    let is_over_ui =
        |p: Pos2| hud_excl.contains(p) || legend_excl.contains(p) || triad_excl.contains(p);
    let pointer_over_hud = pointer_pos.is_some_and(is_over_ui);
    let press_over_hud = press_origin.or(pointer_pos).is_some_and(is_over_ui);

    // 3D Viewport keyboard shortcuts when hovered (V1, V2, V5)
    if response.hovered() && !ui.ctx().egui_wants_keyboard_input() {
        let ctrl = ui.input(|i| i.modifiers.command || i.modifiers.ctrl);
        // Cancel active gizmo drag with Esc (V5)
        if cache.active_drag.is_some()
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
            && let Some(drag) = cache.active_drag.take()
        {
            *project = drag.pre_drag_snapshot;
            out.set_status(StatusMsg::info("Cancelled 3D pose drag."));
        }
        // F -> focus selected piece or fit all visible (V1 + V3)
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::F)) {
            if let Some(sel) = selection.primary() {
                camera.fit_visible_mesh(
                    mesh,
                    pick_positions,
                    hidden_piece_ids,
                    hidden_chamber_ids,
                    Some(sel),
                    aspect,
                    true,
                );
            } else {
                fit_viewport_camera(
                    camera,
                    source,
                    mesh_aabb,
                    hidden_piece_ids,
                    hidden_chamber_ids,
                    aspect,
                    true,
                );
            }
        }
        // Ortho/Persp toggle: Numpad5 or Key O (V2)
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::O)) {
            camera.projection = match camera.projection {
                Projection::Perspective => Projection::Orthographic,
                Projection::Orthographic => Projection::Perspective,
            };
        }
        // Home -> Iso view (V2)
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Home)) {
            camera.apply_preset(CameraPreset::Iso);
        }
        // Ctrl+Shift or bare view presets via F-less numpad keys if available (also via HUD)
        let _ = ctrl;
    }

    // Selected piece 3D pivot (in meters) & gizmo scale
    let selected_piece_idx = selection
        .primary()
        .and_then(|pid| project.pieces.iter().position(|p| p.id == pid));
    let selected_pivot_m = selected_piece_idx.map(|idx| {
        let c = piece_init_centroid_cm(&project.pieces[idx], mesh);
        Vec3::new(
            (c[0] * 0.01) as f32,
            (c[1] * 0.01) as f32,
            (c[2] * 0.01) as f32,
        )
    });
    let gizmo_scale = (camera.distance * 0.16).clamp(0.05, 0.55);
    let enabled_rot_axes = selected_piece_idx
        .map(|idx| ring_axes_for_hint(&project.pieces[idx].init3d))
        .unwrap_or([true, true, true]);
    let (_, _, cam_fwd) = camera.basis();

    let hovered_handle = if cache.pose_edit_enabled
        && cache.active_drag.is_none()
        && !pointer_over_hud
        && let (Some(ptr), Some(pivot)) = (pointer_pos, selected_pivot_m)
    {
        hit_test_gizmo(
            ptr,
            pivot,
            -cam_fwd,
            gizmo_scale,
            cache.pose_gizmo_mode,
            enabled_rot_axes,
            mvp,
            rect,
        )
    } else {
        None
    };

    // Single raycast per frame for hover pre-highlight & point stress inspector (V6)
    let mut cached_hover_hit: Option<HoverPickHit> = None;
    if response.hovered()
        && !pointer_over_hud
        && cache.active_drag.is_none()
        && hovered_handle.is_none()
        && let Some(ptr) = pointer_pos
    {
        let (ray_o, ray_d) = screen_to_world_ray(ptr, inv_mvp, rect);
        cached_hover_hit = raycast_pick_piece_hit(
            ray_o,
            ray_d,
            mesh,
            pick_positions,
            hidden_piece_ids,
            hidden_chamber_ids,
        );
        cache.hovered_piece_id = cached_hover_hit.as_ref().map(|h| h.piece_id.clone());
    } else if !response.hovered() {
        cache.hovered_piece_id = None;
    }

    // Start gizmo drag from `press_origin` (V5)
    if cache.pose_edit_enabled
        && cache.active_drag.is_none()
        && response.drag_started_by(egui::PointerButton::Primary)
        && !press_over_hud
        && let (Some(ptr), Some(idx), Some(pivot)) = (
            press_origin.or(pointer_pos),
            selected_piece_idx,
            selected_pivot_m,
        )
        && let Some(handle) = hit_test_gizmo(
            ptr,
            pivot,
            -cam_fwd,
            gizmo_scale,
            cache.pose_gizmo_mode,
            enabled_rot_axes,
            mvp,
            rect,
        )
    {
        let pre_snap = project.clone();
        let start_hint = infer_piece_init3d_hint(&project.pieces[idx], project, mesh);
        let (ray_o, ray_d) = screen_to_world_ray(ptr, inv_mvp, rect);
        let start_param = if handle != GizmoHandle::Center {
            ray_axis_closest_param(ray_o, ray_d, pivot, handle.vec3()).unwrap_or(0.0)
        } else {
            0.0
        };
        let start_plane_hit = ray_plane_intersect(ray_o, ray_d, pivot, -cam_fwd).unwrap_or(pivot);
        let start_angle = project_world_to_screen(pivot, mvp, rect)
            .map(|sc| ((ptr.y - sc.y) as f64).atan2((ptr.x - sc.x) as f64))
            .unwrap_or(0.0);
        cache.active_drag = Some(ActiveGizmoDrag {
            piece_id: project.pieces[idx].id.clone(),
            mode: cache.pose_gizmo_mode,
            handle,
            pivot_m: pivot,
            start_hint,
            pre_drag_snapshot: pre_snap,
            start_param,
            start_plane_hit,
            last_screen_angle: start_angle,
            accum_angle_rad: 0.0,
            current_delta_m: Vec3::ZERO,
            current_angle_rad: 0.0,
            live_label: String::new(),
        });
        out.pause_sim = true;
    }

    // Update active gizmo drag — V7 render-only preview during drag (rebuild_mesh ONLY on release!)
    let mut finished_drag = false;
    let mut cancelled_drag = false;
    let ctrl_snap = ui.input(|i| i.modifiers.command || i.modifiers.ctrl);
    if let Some(drag) = cache.active_drag.as_mut() {
        // Right-click during drag cancels without history entry (V5)
        if ui.input(|i| i.pointer.secondary_pressed()) {
            cancelled_drag = true;
        } else if response.dragged_by(egui::PointerButton::Primary)
            && let Some(ptr) = response.interact_pointer_pos()
            && let Some(idx) = project.pieces.iter().position(|p| p.id == drag.piece_id)
        {
            match drag.mode {
                PoseGizmoMode::Move => {
                    let (ray_o, ray_d) = screen_to_world_ray(ptr, inv_mvp, rect);
                    if drag.handle == GizmoHandle::Center {
                        if let Some(hit) = ray_plane_intersect(ray_o, ray_d, drag.pivot_m, -cam_fwd)
                        {
                            let mut delta_m = hit - drag.start_plane_hit;
                            if ctrl_snap {
                                delta_m = Vec3::new(
                                    (delta_m.x * 200.0).round() / 200.0,
                                    (delta_m.y * 200.0).round() / 200.0,
                                    (delta_m.z * 200.0).round() / 200.0,
                                );
                            }
                            drag.current_delta_m = delta_m;
                            let mut hint = drag.start_hint.clone();
                            translate_init3d_hint(
                                &mut hint,
                                [
                                    (delta_m.x * 100.0) as f64,
                                    (delta_m.y * 100.0) as f64,
                                    (delta_m.z * 100.0) as f64,
                                ],
                            );
                            project.pieces[idx].init3d = Some(hint);
                            drag.live_label = format!(
                                "Δ({:+.1}, {:+.1}, {:+.1}) cm{}",
                                delta_m.x * 100.0,
                                delta_m.y * 100.0,
                                delta_m.z * 100.0,
                                if ctrl_snap { " [0.5 cm]" } else { "" }
                            );
                            out.project_changed = true;
                            out.pause_sim = true;
                        }
                    } else if let Some(cur_s) =
                        ray_axis_closest_param(ray_o, ray_d, drag.pivot_m, drag.handle.vec3())
                    {
                        let mut delta_cm = ((cur_s - drag.start_param).clamp(-5.0, 5.0)) * 100.0;
                        if ctrl_snap {
                            delta_cm = (delta_cm / 0.5).round() * 0.5;
                        }
                        let delta_m = (delta_cm * 0.01) as f32;
                        drag.current_delta_m = drag.handle.vec3() * delta_m;
                        let mut hint = drag.start_hint.clone();
                        let dv = drag.handle.dvec3() * delta_cm;
                        translate_init3d_hint(&mut hint, dv.to_array());
                        project.pieces[idx].init3d = Some(hint);
                        drag.live_label = format!(
                            "Δ{}: {:+.1} cm{}",
                            drag.handle.label(),
                            delta_cm,
                            if ctrl_snap { " [snap]" } else { "" }
                        );
                        out.project_changed = true;
                        out.pause_sim = true;
                    }
                }
                PoseGizmoMode::Rotate => {
                    if let Some(sc) = project_world_to_screen(drag.pivot_m, mvp, rect) {
                        let cur_ang = ((ptr.y - sc.y) as f64).atan2((ptr.x - sc.x) as f64);
                        let raw_step = wrap_angle_pi(cur_ang - drag.last_screen_angle);
                        drag.last_screen_angle = cur_ang;
                        let view_dir = (eye - drag.pivot_m).normalize_or_zero();
                        let sign = if drag.handle.vec3().dot(view_dir) >= 0.0 {
                            -1.0
                        } else {
                            1.0
                        };
                        drag.accum_angle_rad += raw_step * sign;
                        let eff_rad = if ctrl_snap {
                            let deg = (drag.accum_angle_rad.to_degrees() / 15.0).round() * 15.0;
                            deg.to_radians()
                        } else {
                            drag.accum_angle_rad
                        };
                        drag.current_angle_rad = eff_rad as f32;
                        let mut hint = drag.start_hint.clone();
                        let piece_snap = project.pieces[idx].clone();
                        rotate_init3d_hint(&piece_snap, &mut hint, drag.handle.dvec3(), eff_rad);
                        project.pieces[idx].init3d = Some(hint);
                        drag.live_label = format!(
                            "Rot {}: {:+.1}°{}",
                            drag.handle.label(),
                            eff_rad.to_degrees(),
                            if ctrl_snap { " [15°]" } else { "" }
                        );
                        out.project_changed = true;
                        out.pause_sim = true;
                    }
                }
            }
        }
        if response.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
            finished_drag = true;
        }
    }
    if cancelled_drag && let Some(drag) = cache.active_drag.take() {
        *project = drag.pre_drag_snapshot;
        out.set_status(StatusMsg::info("Cancelled 3D pose drag."));
    } else if finished_drag && let Some(drag) = cache.active_drag.take() {
        out.history_snapshot = Some(drag.pre_drag_snapshot);
        out.commit_history = true;
        out.rebuild_mesh = true; // Rebuild solver ONCE on release (V7!)
        if !drag.live_label.is_empty() {
            out.set_status(StatusMsg::info(format!(
                "Updated 3D starting pose ({}).",
                drag.live_label
            )));
        }
    }

    // Double-click mesh -> focus camera smoothly on hit point (V1)
    if !pointer_over_hud
        && cache.active_drag.is_none()
        && response.double_clicked_by(egui::PointerButton::Primary)
    {
        if let Some(hit) = &cached_hover_hit {
            camera.animate_to(camera.yaw, camera.pitch, camera.distance, hit.world_pos);
        }
    }
    // Single-click selection in BOTH normal AND pose modes; click empty space to deselect (V6!)
    else if cache.active_drag.is_none()
        && hovered_handle.is_none()
        && !pointer_over_hud
        && response.clicked_by(egui::PointerButton::Primary)
    {
        if let Some(hit) = &cached_hover_hit {
            if let Some(p) = project.pieces.iter().find(|p| p.id == hit.piece_id) {
                out.set_status(StatusMsg::info(format!("Selected '{}'.", p.name)));
            }
            selection.select_single(Some(hit.piece_id.clone()));
        } else {
            selection.clear();
        }
    }

    // Orbit, fixed camera-basis Pan (B1), and Zoom-to-cursor + Trackpad pinch (V1)
    let is_panning = response.dragged_by(egui::PointerButton::Secondary)
        || response.dragged_by(egui::PointerButton::Middle);
    if cache.active_drag.is_none()
        && !press_over_hud
        && response.dragged_by(egui::PointerButton::Primary)
    {
        let d = response.drag_delta();
        camera.anim = None;
        camera.yaw -= d.x * 0.008;
        camera.pitch = (camera.pitch + d.y * 0.008).clamp(-MAX_PITCH, MAX_PITCH);
    }
    if is_panning && !press_over_hud {
        let d = response.drag_delta();
        camera.pan_by_pixels(d.x, d.y, rect.height());
    }
    if response.hovered() && !pointer_over_hud {
        let (scroll_y, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let factor = if (pinch - 1.0).abs() > 1e-4 {
            1.0 / pinch
        } else if scroll_y.abs() > 0.1 {
            1.0 - scroll_y * 0.0015
        } else {
            1.0
        };
        if (factor - 1.0).abs() > 1e-4 {
            camera.anim = None;
            let old_d = camera.distance;
            let new_d = (old_d * factor).clamp(camera.min_distance(), camera.max_distance());
            if let Some(ptr) = pointer_pos {
                let hit_pt = cached_hover_hit
                    .as_ref()
                    .map(|h| h.world_pos)
                    .unwrap_or_else(|| {
                        let (ray_o, ray_d) = screen_to_world_ray(ptr, inv_mvp, rect);
                        ray_plane_intersect(ray_o, ray_d, camera.target, -cam_fwd)
                            .unwrap_or(ray_o + ray_d * old_d)
                    });
                let k = 1.0 - new_d / old_d;
                camera.target += (hit_pt - camera.target) * k;
            }
            camera.distance = new_d;
        }
    }

    // Recompute MVP after camera interaction so overlays & 3D render share exact frame transform
    let (mvp, eye) = camera.view_proj(aspect);

    // Subtle vertical background gradient (theme-aware, V8 + A1)
    let painter = ui.painter_at(rect);
    paint_vertical_gradient(&painter, rect, pal.vp_bg_top, pal.vp_bg_bottom);

    let idx_key = IndexCacheKey {
        mesh_gen,
        xray_mode: *xray_mode,
        visibility_hash: compute_visibility_hash(hidden_piece_ids, hidden_chamber_ids),
    };
    let updated_indices = if cache.last_index_key != Some(idx_key) {
        cache.last_index_key = Some(idx_key);
        Some(build_indices_for_mesh(
            mesh,
            *xray_mode,
            hidden_piece_ids,
            hidden_chamber_ids,
            idx_key,
        ))
    } else {
        None
    };

    // Render-only preview matrix during active pose drag (V7!)
    let (preview_mat, preview_v_range, preview_piece_id) = if let Some(drag) = &cache.active_drag {
        let m = match drag.mode {
            PoseGizmoMode::Move => Mat4::from_translation(drag.current_delta_m),
            PoseGizmoMode::Rotate => {
                let q = Quat::from_axis_angle(drag.handle.vec3(), drag.current_angle_rad);
                Mat4::from_translation(drag.pivot_m)
                    * Mat4::from_quat(q)
                    * Mat4::from_translation(-drag.pivot_m)
            }
        };
        let vr = mesh
            .piece_ranges
            .iter()
            .find(|r| r.piece_id == drag.piece_id)
            .map(|r| (r.vert_start as u32, r.vert_end as u32))
            .unwrap_or((0, 0));
        (m, vr, Some(drag.piece_id.as_str()))
    } else {
        (Mat4::IDENTITY, (0, 0), None)
    };

    let (grid_lines, grid_step_m) = build_grid_and_gizmo_lines(
        floor_y,
        press_plate_y,
        telemetry.plate_center_xz,
        camera.distance,
        mesh_aabb,
        project,
        bound_weights,
        &weight_centroids_owned,
        pal,
    );

    let outline_lines = build_piece_outline_lines(
        mesh,
        pick_positions,
        &selection.pieces,
        cache.hovered_piece_id.as_deref(),
        preview_piece_id,
        preview_mat,
        pal,
    );

    let geometry = match source {
        ViewportSolverRef::Gpu(g) => {
            cache.last_cpu_geom_key = None;
            let n_seam_v = (g.mesh.seam_render_edges.len() * 2) as u32;
            FrameGeometry::GpuZeroCopy {
                cloth_vbo: g.render_verts_buffer().clone(),
                seam_vbo: g.seam_line_verts_buffer().clone(),
                seam_vert_count: if *show_seams { n_seam_v } else { 0 },
                hl_vbo: g.highlight_line_verts_buffer().clone(),
                hl_vert_count: if highlighted_seam_idx.is_some() {
                    n_seam_v
                } else {
                    0
                },
            }
        }
        ViewportSolverRef::Cpu(c) => {
            let ckey = CpuGeomCacheKey {
                mesh_gen,
                step_count: c.step_count,
                color_mode: *color_mode,
                colormap: *colormap,
                show_seams: *show_seams,
                highlighted_seam_idx,
                high_strain_bits: (project.material.high_strain_pct as f32).to_bits(),
                cloth_break_bits: (project.material.cloth_break_strength_n_per_cm as f32).to_bits(),
                seam_break_bits: (project.material.seam_break_strength_n_per_cm as f32).to_bits(),
            };
            if cache.last_cpu_geom_key == Some(ckey) {
                FrameGeometry::CpuCached
            } else {
                cache.last_cpu_geom_key = Some(ckey);
                build_cpu_geometry(
                    c,
                    project,
                    *color_mode,
                    *colormap,
                    *show_seams,
                    highlighted_seam_idx,
                )
            }
        }
    };

    let cb = egui_wgpu::Callback::new_paint_callback(
        rect,
        ViewportPaintCallback {
            mvp: mvp.to_cols_array(),
            vp_px: [
                rect.width() * painter.pixels_per_point(),
                rect.height() * painter.pixels_per_point(),
            ],
            pixels_per_point: painter.pixels_per_point(),
            preview_mat: preview_mat.to_cols_array(),
            preview_v_range,
            eye: eye.to_array(),
            wire_color: pal.vp_wire,
            xray_wire_color: pal.vp_xray_wire,
            show_wireframe: *show_wireframe,
            grid_lines,
            outline_lines,
            geometry,
            updated_indices,
        },
    );
    painter.add(cb);

    // Mounted weight screen badges (collision-avoidant & >= 11 px font — V8 + A4)
    for (idx, bw) in bound_weights.iter().enumerate() {
        if !bw.enabled || bw.mass_kg <= 0.0 {
            continue;
        }
        let c = weight_centroids_owned
            .get(idx)
            .copied()
            .unwrap_or(bw.init_pos_m);
        let lift_cm = (c[1] - bw.init_pos_m[1]) * 100.0;
        if let Some(sp) =
            project_world_to_screen(Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32), mvp, rect)
        {
            let txt = format!("{:.1} kg · ΔY: {lift_cm:+.1} cm", bw.mass_kg);
            let galley = painter.layout_no_wrap(txt, theme::font_mono_small(), pal.weight);
            let bsize = galley.size() + EguiVec2::new(12.0, 6.0);
            let mut bpos = Pos2::new(
                (sp.x + 12.0).clamp(
                    rect.min.x + 8.0,
                    (rect.max.x - bsize.x - 8.0).max(rect.min.x + 8.0),
                ),
                (sp.y - bsize.y * 0.5).clamp(
                    (hud_excl.max.y + 6.0).min(rect.max.y - bsize.y - 8.0),
                    (rect.max.y - bsize.y - 8.0).max(rect.min.y + 8.0),
                ),
            );
            let mut badge = Rect::from_min_size(bpos, bsize);
            if badge.intersects(legend_excl) {
                bpos.y = (legend_excl.min.y - bsize.y - 6.0).max(hud_excl.max.y + 6.0);
                badge = Rect::from_min_size(bpos, bsize);
            }
            if badge.intersects(triad_excl) {
                bpos.x = (triad_excl.min.x - bsize.x - 8.0).max(rect.min.x + 8.0);
                badge = Rect::from_min_size(bpos, bsize);
            }
            painter.rect_filled(badge, 4.0, pal.vp_hud_bg);
            painter.rect_stroke(
                badge,
                4.0,
                Stroke::new(1.0, pal.weight),
                egui::StrokeKind::Inside,
            );
            painter.galley(badge.min + EguiVec2::new(6.0, 3.0), galley, pal.weight);
        }
    }

    // Interactive 3D Pose Gizmo overlay (drawn at LIVE position during drag — V5!)
    if cache.pose_edit_enabled
        && let (Some(idx), Some(pivot)) = (selected_piece_idx, selected_pivot_m)
    {
        let active_h = cache
            .active_drag
            .as_ref()
            .map(|d| d.handle)
            .or(hovered_handle);
        let draw_pivot = cache
            .active_drag
            .as_ref()
            .map(|d| match d.mode {
                PoseGizmoMode::Move => d.pivot_m + d.current_delta_m,
                PoseGizmoMode::Rotate => d.pivot_m,
            })
            .unwrap_or(pivot);
        let rot_axes = ring_axes_for_hint(&project.pieces[idx].init3d);
        let axes = [GizmoHandle::X, GizmoHandle::Y, GizmoHandle::Z];
        let mut hovered_disabled_ring = false;

        match cache.pose_gizmo_mode {
            PoseGizmoMode::Move => {
                if let Some(p0) = project_world_to_screen(draw_pivot, mvp, rect) {
                    for ax in axes {
                        let faded = is_axis_degenerate(ax.vec3(), -cam_fwd);
                        let hl = active_h == Some(ax);
                        let col = ax.color(pal, hl, faded);
                        let width = if hl { 3.5 } else { 2.4 };
                        if let Some(p1) =
                            project_world_to_screen(draw_pivot + ax.vec3() * gizmo_scale, mvp, rect)
                        {
                            painter.line_segment([p0, p1], Stroke::new(width, col));
                            let dir = (p1 - p0).normalized();
                            let perp = EguiVec2::new(-dir.y, dir.x);
                            let tip = p1 + dir * 2.0;
                            let left = p1 - dir * 8.5 + perp * 4.5;
                            let right = p1 - dir * 8.5 - perp * 4.5;
                            painter.add(egui::Shape::convex_polygon(
                                vec![tip, left, right],
                                col,
                                Stroke::NONE,
                            ));
                            painter.text(
                                tip + dir * 10.0,
                                egui::Align2::CENTER_CENTER,
                                ax.label(),
                                theme::font_mono_small(),
                                col,
                            );
                        }
                    }
                    let c_hl = active_h == Some(GizmoHandle::Center);
                    painter.circle_filled(
                        p0,
                        if c_hl { 6.0 } else { 5.0 },
                        GizmoHandle::Center.color(pal, c_hl, false),
                    );
                    painter.circle_stroke(
                        p0,
                        if c_hl { 6.0 } else { 5.0 },
                        Stroke::new(1.5, pal.vertex_stroke),
                    );
                }
            }
            PoseGizmoMode::Rotate => {
                for (i, ax) in axes.into_iter().enumerate() {
                    let enabled = rot_axes[i];
                    let hl = enabled && active_h == Some(ax);
                    let col = if enabled {
                        ax.color(pal, hl, false)
                    } else {
                        Color32::from_rgba_unmultiplied(
                            pal.text_weak.r(),
                            pal.text_weak.g(),
                            pal.text_weak.b(),
                            90,
                        )
                    };
                    let width = if hl {
                        3.2
                    } else if enabled {
                        2.0
                    } else {
                        1.2
                    };
                    let pts = axis_ring_points(draw_pivot, ax, gizmo_scale * 0.85);
                    for k in 0..pts.len() {
                        if let (Some(sa), Some(sb)) = (
                            project_world_to_screen(pts[k], mvp, rect),
                            project_world_to_screen(pts[(k + 1) % pts.len()], mvp, rect),
                        ) {
                            painter.line_segment([sa, sb], Stroke::new(width, col));
                            if !enabled
                                && let Some(ptr) = pointer_pos
                                && dist_pt_to_seg_2d(ptr, sa, sb) <= 8.0
                            {
                                hovered_disabled_ring = true;
                            }
                        }
                    }
                    if enabled && let Some(lbl_pt) = project_world_to_screen(pts[6], mvp, rect) {
                        painter.text(
                            lbl_pt + EguiVec2::new(8.0, -8.0),
                            egui::Align2::CENTER_CENTER,
                            ax.label(),
                            theme::font_mono_small(),
                            col,
                        );
                    }
                }
                if let Some(p0) = project_world_to_screen(draw_pivot, mvp, rect) {
                    painter.circle_filled(p0, 3.5, pal.vertex_fill);
                }
                if hovered_disabled_ring && let Some(ptr) = pointer_pos {
                    let g = painter.layout_no_wrap(
                        "Cylinder pieces rotate about their primary axis only".into(),
                        theme::font_small(),
                        pal.text_muted,
                    );
                    let tip_rect = Rect::from_min_size(
                        Pos2::new(
                            (ptr.x + 12.0).min(rect.max.x - g.size().x - 16.0),
                            (ptr.y - 28.0).max(rect.min.y + 8.0),
                        ),
                        g.size() + EguiVec2::new(12.0, 6.0),
                    );
                    painter.rect_filled(tip_rect, 4.0, pal.vp_hud_bg);
                    painter.rect_stroke(
                        tip_rect,
                        4.0,
                        Stroke::new(1.0, pal.vp_hud_border),
                        egui::StrokeKind::Inside,
                    );
                    painter.galley(tip_rect.min + EguiVec2::new(6.0, 3.0), g, pal.text_muted);
                }
            }
        }

        // Clickable gizmo status pill (opens numeric X/Y/Z/angle entry popup — V5!)
        if let Some(p0) = project_world_to_screen(draw_pivot, mvp, rect) {
            let txt = if let Some(drag) = &cache.active_drag
                && !drag.live_label.is_empty()
            {
                format!("{} · {}", project.pieces[idx].name, drag.live_label)
            } else {
                format!("Pose: {} (click for exact)", project.pieces[idx].name)
            };
            let galley = painter.layout_no_wrap(txt, theme::font_mono_small(), pal.accent);
            let bsize = galley.size() + EguiVec2::new(14.0, 6.0);
            let badge = Rect::from_min_size(
                Pos2::new(
                    (p0.x - bsize.x * 0.5).clamp(
                        rect.min.x + 8.0,
                        (rect.max.x - bsize.x - 8.0).max(rect.min.x + 8.0),
                    ),
                    (p0.y - 38.0).clamp(
                        hud_excl.max.y + 6.0,
                        (rect.max.y - 30.0).max(rect.min.y + 8.0),
                    ),
                ),
                bsize,
            );
            painter.rect_filled(badge, 4.0, pal.vp_hud_bg);
            painter.rect_stroke(
                badge,
                4.0,
                Stroke::new(1.0, pal.accent),
                egui::StrokeKind::Inside,
            );
            painter.galley(badge.min + EguiVec2::new(7.0, 3.0), galley, pal.accent);

            if cache.active_drag.is_none()
                && response.clicked_by(egui::PointerButton::Primary)
                && pointer_pos.is_some_and(|p| badge.contains(p))
            {
                cache.numeric_pose_open = !cache.numeric_pose_open;
                cache.numeric_pose_delta_cm = [0.0; 3];
                cache.numeric_pose_rot_deg = 0.0;
            }
        }

        // Numeric pose entry popup (V5)
        if cache.numeric_pose_open {
            egui::Area::new(egui::Id::unique("vp_numeric_pose_popup"))
                .order(egui::Order::Foreground)
                .fixed_pos(Pos2::new(rect.min.x + 12.0, hud_excl.max.y + 8.0))
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style())
                        .fill(pal.vp_hud_bg)
                        .stroke(Stroke::new(1.0, pal.accent))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new("Exact Pose Offset").strong());
                            let mut apply = false;
                            ui.horizontal(|ui| {
                                ui.label("ΔX");
                                let rx = ui.add(
                                    egui::DragValue::new(&mut cache.numeric_pose_delta_cm[0])
                                        .speed(0.5)
                                        .suffix(" cm"),
                                );
                                ui.label("ΔY");
                                let ry = ui.add(
                                    egui::DragValue::new(&mut cache.numeric_pose_delta_cm[1])
                                        .speed(0.5)
                                        .suffix(" cm"),
                                );
                                ui.label("ΔZ");
                                let rz = ui.add(
                                    egui::DragValue::new(&mut cache.numeric_pose_delta_cm[2])
                                        .speed(0.5)
                                        .suffix(" cm"),
                                );
                                if (rx.lost_focus() || ry.lost_focus() || rz.lost_focus())
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                {
                                    apply = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label("Rot Y");
                                let rr = ui.add(
                                    egui::DragValue::new(&mut cache.numeric_pose_rot_deg)
                                        .speed(1.0)
                                        .suffix("°"),
                                );
                                if rr.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                {
                                    apply = true;
                                }
                                if ui.button("Apply").clicked() {
                                    apply = true;
                                }
                                if ui.button("Close").clicked() {
                                    cache.numeric_pose_open = false;
                                }
                            });
                            if apply {
                                let pre = project.clone();
                                let mut hint =
                                    infer_piece_init3d_hint(&project.pieces[idx], project, mesh);
                                translate_init3d_hint(&mut hint, cache.numeric_pose_delta_cm);
                                if cache.numeric_pose_rot_deg.abs() > 1e-4 {
                                    let p_snap = project.pieces[idx].clone();
                                    rotate_init3d_hint(
                                        &p_snap,
                                        &mut hint,
                                        DVec3::Y,
                                        cache.numeric_pose_rot_deg.to_radians(),
                                    );
                                }
                                project.pieces[idx].init3d = Some(hint);
                                out.history_snapshot = Some(pre);
                                out.project_changed = true;
                                out.commit_history = true;
                                out.rebuild_mesh = true;
                                out.pause_sim = true;
                                out.set_status(StatusMsg::info("Applied exact 3D pose offset."));
                                cache.numeric_pose_open = false;
                            }
                        });
                });
        }
    }

    // Distinct cursors: Grab on hover, Grabbing on drag, Move on pan (V5)
    if cache.active_drag.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if is_panning {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Move);
    } else if hovered_handle.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }

    // --- HUD Overlays (B3: record exact rects from Frame::show().response.rect) ---
    // 1. Top-left 3D Toolbar
    let toolbar_avail = Rect::from_min_max(
        rect.min + EguiVec2::new(10.0, 10.0),
        Pos2::new(
            (rect.max.x - 10.0).max(rect.min.x + 120.0),
            rect.max.y - 10.0,
        ),
    );
    let mut actual_hud_rect = fallback_hud;
    ui.scope_builder(egui::UiBuilder::new().max_rect(toolbar_avail), |ui| {
        let fr = egui::Frame::new()
            .fill(pal.vp_hud_bg)
            .stroke(Stroke::new(1.0, pal.vp_hud_border))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(6, 3))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    if ui.small_button("Iso").on_hover_text("Isometric view (Home)").clicked() {
                        camera.apply_preset(CameraPreset::Iso);
                    }
                    if ui.small_button("Front").on_hover_text("Front view (+Z)").clicked() {
                        camera.apply_preset(CameraPreset::Front);
                    }
                    if ui.small_button("Right").on_hover_text("Right view (+X)").clicked() {
                        camera.apply_preset(CameraPreset::Right);
                    }
                    if ui.small_button("Top").on_hover_text("Top view (+Y)").clicked() {
                        camera.apply_preset(CameraPreset::Top);
                    }
                    ui.menu_button("More", |ui| {
                        if ui.button("Back (-Z)").clicked() {
                            camera.apply_preset(CameraPreset::Back);
                            ui.close();
                        }
                        if ui.button("Left (-X)").clicked() {
                            camera.apply_preset(CameraPreset::Left);
                            ui.close();
                        }
                        if ui.button("Bottom (-Y)").clicked() {
                            camera.apply_preset(CameraPreset::Bottom);
                            ui.close();
                        }
                    });
                    let is_ortho = camera.projection == Projection::Orthographic;
                    if ui
                        .selectable_label(is_ortho, if is_ortho { "Ortho" } else { "Persp" })
                        .on_hover_text("Toggle Perspective / Orthographic projection (O)")
                        .clicked()
                    {
                        camera.projection = if is_ortho {
                            Projection::Perspective
                        } else {
                            Projection::Orthographic
                        };
                    }
                    if ui
                        .small_button("Fit")
                        .on_hover_text("Fit visible model into view (F)")
                        .clicked()
                    {
                        fit_viewport_camera(
                            camera,
                            source,
                            mesh_aabb,
                            hidden_piece_ids,
                            hidden_chamber_ids,
                            aspect,
                            true,
                        );
                    }
                    ui.separator();
                    ui.selectable_value(color_mode, ColorMode3D::Chamber, "Chambers");
                    ui.selectable_value(color_mode, ColorMode3D::Strain, "Strain");
                    ui.selectable_value(color_mode, ColorMode3D::Tension, "Tension");
                    ui.selectable_value(color_mode, ColorMode3D::SafetyFactor, "Safety")
                        .on_hover_text(
                            "Unified Safety Factor across cloth & seams (accounts for per-piece fabric, warp/weft strength, and Reversed / Top-Stitched / Joined Fold seam construction)",
                        );
                    ui.selectable_value(color_mode, ColorMode3D::Intersections, "Intersections")
                        .on_hover_text(
                            "Highlight self-intersecting cloth: vertices of any edge that passes through a non-adjacent triangle, and of that triangle",
                        );
                    ui.separator();
                    ui.toggle_value(show_wireframe, "Wire");
                    ui.toggle_value(show_seams, "Seams");
                    ui.toggle_value(xray_mode, "X-Ray");
                    ui.separator();
                    let was_pose = cache.pose_edit_enabled;
                    let pose_btn = ui
                        .toggle_value(&mut cache.pose_edit_enabled, "Pose 3D")
                        .on_hover_text(
                            "Edit starting positions. Entering this mode resets the simulation.",
                        );
                    if pose_btn.changed() {
                        if cache.pose_edit_enabled && !was_pose {
                            out.pause_sim = true;
                            out.reset_sim = true;
                            out.set_status(StatusMsg::info(
                                "Pose 3D enabled (simulation reset). Click a piece and drag X/Y/Z handles.",
                            ));
                        } else {
                            cache.active_drag = None;
                            cache.numeric_pose_open = false;
                        }
                    }
                    if cache.pose_edit_enabled {
                        ui.selectable_value(&mut cache.pose_gizmo_mode, PoseGizmoMode::Move, "Move");
                        ui.selectable_value(
                            &mut cache.pose_gizmo_mode,
                            PoseGizmoMode::Rotate,
                            "Rotate",
                        );
                    }
                });
            });
        actual_hud_rect = fr.response.rect;
    });
    cache.last_hud_rect = Some(actual_hud_rect);

    // 2. Bottom-left Legend for ALL 3 color modes + Strain Scale Max + Colormap picker (V4 + L6 + A3)
    let leg_rect = render_legend(
        ui,
        &painter,
        rect,
        project,
        cache,
        *color_mode,
        colormap,
        telemetry,
        pal,
        &mut out,
    );
    cache.last_legend_rect = Some(leg_rect);

    // Press Plate height pill stacked cleanly above the bottom-left legend (no collision with toolbar — V8!)
    if project.sim_settings.press_plate_enabled {
        let gap_cm = (press_plate_y - floor_y) * 100.0;
        let txt = format!("Plate height: {:.1} cm", gap_cm);
        let galley = painter.layout_no_wrap(txt, theme::font_mono_small(), pal.weight);
        let psize = galley.size() + EguiVec2::new(14.0, 6.0);
        let pill_y = if leg_rect.is_positive() {
            (leg_rect.min.y - psize.y - 6.0).max(actual_hud_rect.max.y + 6.0)
        } else {
            rect.max.y - psize.y - 12.0
        };
        let pill = Rect::from_min_size(Pos2::new(rect.min.x + 12.0, pill_y), psize);
        painter.rect_filled(pill, 4.0, pal.vp_hud_bg);
        painter.rect_stroke(
            pill,
            4.0,
            Stroke::new(1.0, pal.weight),
            egui::StrokeKind::Inside,
        );
        painter.galley(pill.min + EguiVec2::new(7.0, 3.0), galley, pal.weight);
    }

    // 3. Bottom-right Clickable 3D Orientation Triad + Adaptive Grid Scale Label (V2 + V8)
    let triad_rect = render_clickable_triad(
        &painter,
        &response,
        rect,
        camera,
        cache,
        grid_step_m,
        pointer_pos,
        pal,
    );
    cache.last_triad_rect = triad_rect;

    // 4. Interactive 3D Hover Telemetry Tooltip (Point Stress/Strain/SF Inspector)
    if response.hovered()
        && !pointer_over_hud
        && !is_panning
        && !response.dragged()
        && cache.active_drag.is_none()
        && !cache.pose_edit_enabled
        && let (Some(hit), Some(ptr), Some(snap)) = (
            cached_hover_hit.as_ref(),
            pointer_pos,
            field_snapshot.filter(|s| s.mesh_gen == mesh_gen),
        )
        && hit.tri_idx * 3 + 2 < mesh.triangles.len()
    {
        let i0 = mesh.triangles[hit.tri_idx * 3];
        let i1 = mesh.triangles[hit.tri_idx * 3 + 1];
        let i2 = mesh.triangles[hit.tri_idx * 3 + 2];
        if i0 < snap.vert_strain_pct.len()
            && i1 < snap.vert_strain_pct.len()
            && i2 < snap.vert_strain_pct.len()
            && i0 < snap.vert_tension_n_per_cm.len()
            && i1 < snap.vert_tension_n_per_cm.len()
            && i2 < snap.vert_tension_n_per_cm.len()
            && i0 < snap.vert_util.len()
            && i1 < snap.vert_util.len()
            && i2 < snap.vert_util.len()
        {
            let [b0, b1, b2] = hit.bary;
            let strain = snap.vert_strain_pct[i0] * b0
                + snap.vert_strain_pct[i1] * b1
                + snap.vert_strain_pct[i2] * b2;
            let tension = snap.vert_tension_n_per_cm[i0] * b0
                + snap.vert_tension_n_per_cm[i1] * b1
                + snap.vert_tension_n_per_cm[i2] * b2;
            let util = snap.vert_util[i0] * b0 + snap.vert_util[i1] * b1 + snap.vert_util[i2] * b2;
            let util_pct = (util * 100.0).max(0.0);
            let sf = if util > 1e-4 {
                (1.0 / util).min(99.9)
            } else {
                99.9
            };
            let sf_col = if sf < 1.0 {
                pal.err
            } else if sf < 1.5 {
                pal.warn
            } else {
                pal.ok
            };
            let sf_str = if sf >= 99.0 {
                "Local SF: >99×".to_string()
            } else {
                format!("Local SF: {sf:.2}× ({util_pct:.0}% break)")
            };
            let line1 = painter.layout_no_wrap(
                hit.piece_name.clone(),
                theme::font_small(),
                pal.text_primary,
            );
            let line2 = painter.layout_no_wrap(
                format!("Strain {strain:.2}% · {tension:.1} N/cm"),
                theme::font_mono_small(),
                pal.text_muted,
            );
            let line3 = painter.layout_no_wrap(sf_str, theme::font_mono_small(), sf_col);

            let pad = EguiVec2::new(8.0, 5.0);
            let line_gap = 2.0;
            let w = line1.size().x.max(line2.size().x).max(line3.size().x) + pad.x * 2.0;
            let h = line1.size().y + line2.size().y + line3.size().y + line_gap * 2.0 + pad.y * 2.0;
            let mut tip_pos = Pos2::new(ptr.x + 14.0, ptr.y + 14.0);
            if tip_pos.x + w > rect.max.x - 8.0 {
                tip_pos.x = (ptr.x - w - 12.0).max(rect.min.x + 8.0);
            }
            if tip_pos.y + h > rect.max.y - 8.0 {
                tip_pos.y = (ptr.y - h - 12.0).max(rect.min.y + 8.0);
            }
            let tip_rect = Rect::from_min_size(tip_pos, EguiVec2::new(w, h));
            painter.rect_filled(tip_rect, 5.0, pal.vp_hud_bg);
            painter.rect_stroke(
                tip_rect,
                5.0,
                Stroke::new(1.0, pal.vp_hud_border),
                egui::StrokeKind::Inside,
            );
            let mut y = tip_rect.min.y + pad.y;
            let x = tip_rect.min.x + pad.x;
            painter.galley(Pos2::new(x, y), line1.clone(), pal.text_primary);
            y += line1.size().y + line_gap;
            painter.galley(Pos2::new(x, y), line2.clone(), pal.text_muted);
            y += line2.size().y + line_gap;
            painter.galley(Pos2::new(x, y), line3, sf_col);
        }
    }

    out
}

fn fit_viewport_camera(
    camera: &mut OrbitCamera,
    source: ViewportSolverRef<'_>,
    mesh_aabb: ([f32; 3], [f32; 3]),
    hidden_piece_ids: &HashSet<String>,
    hidden_chamber_ids: &HashSet<i32>,
    aspect: f32,
    animate: bool,
) {
    let has_hidden = !hidden_piece_ids.is_empty() || !hidden_chamber_ids.is_empty();
    match source {
        ViewportSolverRef::Gpu(g) => {
            if has_hidden {
                camera.fit_visible_mesh(
                    &g.mesh,
                    &g.mesh.init_positions,
                    hidden_piece_ids,
                    hidden_chamber_ids,
                    None,
                    aspect,
                    animate,
                );
            } else {
                // Zero-stall fit using asynchronously updated GPU AABB (V3!)
                camera.fit_aabb(
                    Vec3::from_array(mesh_aabb.0),
                    Vec3::from_array(mesh_aabb.1),
                    aspect,
                    animate,
                );
            }
        }
        ViewportSolverRef::Cpu(c) => {
            camera.fit_visible_mesh(
                &c.mesh,
                &c.positions,
                hidden_piece_ids,
                hidden_chamber_ids,
                None,
                aspect,
                animate,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_legend(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    rect: Rect,
    project: &mut InflatableProject,
    cache: &mut Viewport3DCache,
    color_mode: ColorMode3D,
    colormap: &mut ColormapKind,
    telemetry: &SimTelemetry,
    pal: &theme::Palette,
    out: &mut UiOutcome,
) -> Rect {
    let compact = rect.width() <= 280.0;
    let max_w = if compact {
        (rect.width() - 24.0).max(140.0)
    } else {
        244.0
    };

    if color_mode == ColorMode3D::Intersections {
        let mut leg_rect = Rect::NOTHING;
        let area_rect = Rect::from_min_max(
            Pos2::new(
                rect.min.x + 12.0,
                (rect.max.y - 120.0).max(rect.min.y + 48.0),
            ),
            Pos2::new(rect.min.x + 12.0 + max_w, rect.max.y - 12.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(area_rect), |ui| {
            ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                let fr = egui::Frame::new()
                    .fill(pal.vp_hud_bg)
                    .stroke(Stroke::new(1.0, pal.vp_hud_border))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                            ui.label(
                                egui::RichText::new("Self-Intersections")
                                    .small()
                                    .strong()
                                    .color(pal.text_primary),
                            );
                            for (rgb, text) in [
                                (
                                    ISECT_HIT_RGB,
                                    format!(
                                        "Intersecting ({} edge-triangle hits)",
                                        telemetry.intersection_count
                                    ),
                                ),
                                (ISECT_BASE_RGB, "Clear".to_string()),
                            ] {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    let (sr, _) = ui.allocate_exact_size(
                                        EguiVec2::splat(10.0),
                                        egui::Sense::hover(),
                                    );
                                    let c = Color32::from_rgb(
                                        (rgb[0] * 255.0) as u8,
                                        (rgb[1] * 255.0) as u8,
                                        (rgb[2] * 255.0) as u8,
                                    );
                                    ui.painter().rect_filled(sr, 2.0, c);
                                    ui.label(
                                        egui::RichText::new(text).small().color(pal.text_primary),
                                    );
                                });
                            }
                        });
                    });
                leg_rect = fr.response.rect;
            });
        });
        return leg_rect;
    }

    if color_mode == ColorMode3D::Chamber {
        // Chamber mode swatch legend + orange Divider wall (V4)
        let mut leg_rect = Rect::NOTHING;
        let area_rect = Rect::from_min_max(
            Pos2::new(
                rect.min.x + 12.0,
                (rect.max.y - 160.0).max(rect.min.y + 48.0),
            ),
            Pos2::new(rect.min.x + 12.0 + max_w, rect.max.y - 12.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(area_rect), |ui| {
            ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                let fr = egui::Frame::new()
                    .fill(pal.vp_hud_bg)
                    .stroke(Stroke::new(1.0, pal.vp_hud_border))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                            ui.label(
                                egui::RichText::new("Chambers")
                                    .small()
                                    .strong()
                                    .color(pal.text_primary),
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = EguiVec2::new(8.0, 3.0);
                                for ch in &project.chambers {
                                    let col = parse_hex_color32(&ch.color, 255);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        let (sr, _) = ui.allocate_exact_size(
                                            EguiVec2::splat(10.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().rect_filled(sr, 2.0, col);
                                        ui.label(
                                            egui::RichText::new(&ch.name)
                                                .small()
                                                .color(pal.text_primary),
                                        );
                                    });
                                }
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    let (sr, _) = ui.allocate_exact_size(
                                        EguiVec2::splat(10.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().rect_filled(sr, 2.0, pal.divider_wall);
                                    ui.label(
                                        egui::RichText::new("Divider")
                                            .small()
                                            .color(pal.text_muted),
                                    );
                                });
                            });
                        });
                    });
                leg_rect = fr.response.rect;
            });
        });
        return leg_rect;
    }

    if color_mode == ColorMode3D::SafetyFactor {
        let mut leg_rect = Rect::NOTHING;
        let area_rect = Rect::from_min_max(
            Pos2::new(
                rect.min.x + 12.0,
                (rect.max.y - 210.0).max(rect.min.y + 48.0),
            ),
            Pos2::new(rect.min.x + 12.0 + max_w, rect.max.y - 12.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(area_rect), |ui| {
            ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                let fr = egui::Frame::new()
                    .fill(pal.vp_hud_bg)
                    .stroke(Stroke::new(1.0, pal.vp_hud_border))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                            ui.label(
                                egui::RichText::new("Safety Factor (Cloth & Seams)")
                                    .small()
                                    .strong()
                                    .color(pal.text_primary),
                            );

                            let bar_w = (max_w - 20.0).max(110.0);
                            let (bar_rect, bar_resp) = ui.allocate_exact_size(
                                EguiVec2::new(bar_w, 12.0),
                                egui::Sense::hover(),
                            );
                            bar_resp.on_hover_text(
                                "Unified Safety Factor (SF = Break / Load)\n\
                                 • Cloth: per-piece fabric warp/weft break strength\n\
                                 • Reversed seams: 1.0× base seam break\n\
                                 • Top-Stitched seams: 1.25× seam break (≤ cloth)\n\
                                 • Joined / Fold seams: continuous cloth break\n\
                                 • Magenta: SF < 1.0× (will rip)",
                            );

                            let rip_w = 26.0;
                            let grad_rect = Rect::from_min_max(
                                bar_rect.min,
                                Pos2::new(bar_rect.max.x - rip_w, bar_rect.max.y),
                            );
                            let segs = 36;
                            let seg_w = grad_rect.width() / (segs as f32);
                            for s in 0..segs {
                                let u = (s as f32 + 0.5) / (segs as f32);
                                let rgb = safety_factor_rgb(u.min(0.999));
                                let col = theme::rgb_f32_to_color32(rgb);
                                let sr = Rect::from_min_size(
                                    Pos2::new(
                                        grad_rect.min.x + (s as f32) * seg_w,
                                        grad_rect.min.y,
                                    ),
                                    EguiVec2::new(seg_w + 0.6, grad_rect.height()),
                                );
                                ui.painter().rect_filled(sr, 0.0, col);
                            }
                            let rr = Rect::from_min_max(
                                Pos2::new(grad_rect.max.x + 2.0, bar_rect.min.y),
                                bar_rect.max,
                            );
                            ui.painter()
                                .rect_filled(rr, 0.0, theme::rgb_f32_to_color32(RIP_RGB));
                            ui.painter().text(
                                rr.center(),
                                egui::Align2::CENTER_CENTER,
                                "RIP",
                                theme::font_mono_small(),
                                egui::Color32::WHITE,
                            );
                            ui.painter().rect_stroke(
                                bar_rect,
                                1.0,
                                Stroke::new(0.8, pal.vp_hud_border),
                                egui::StrokeKind::Outside,
                            );

                            let min_sf = telemetry.overall_safety_factor as f32;
                            let peak_x = if min_sf < 1.0 {
                                bar_rect.max.x - rip_w * 0.5
                            } else {
                                let u = (1.0 / min_sf.max(0.01)).clamp(0.0, 1.0);
                                grad_rect.min.x + u * grad_rect.width()
                            };
                            ui.painter().line_segment(
                                [
                                    Pos2::new(peak_x, bar_rect.min.y - 2.0),
                                    Pos2::new(peak_x, bar_rect.max.y + 2.0),
                                ],
                                Stroke::new(2.0, pal.notch),
                            );

                            let ticks: &[(f32, &str)] = if compact {
                                &[(0.0, "≥5×"), (0.5, "2×"), (1.0, "1×")]
                            } else {
                                &[
                                    (0.0, "≥5×"),
                                    (1.0 / 3.0, "3×"),
                                    (0.5, "2×"),
                                    (2.0 / 3.0, "1.5×"),
                                    (1.0, "1.0×"),
                                ]
                            };
                            let (tick_rect, _) = ui.allocate_exact_size(
                                EguiVec2::new(bar_w, 14.0),
                                egui::Sense::hover(),
                            );
                            let tick_rect = Rect::from_min_max(
                                tick_rect.min,
                                Pos2::new(tick_rect.max.x - rip_w, tick_rect.max.y),
                            );
                            for &(f, lbl) in ticks {
                                let align = if f <= 0.01 {
                                    egui::Align2::LEFT_CENTER
                                } else if f >= 0.99 {
                                    egui::Align2::RIGHT_CENTER
                                } else {
                                    egui::Align2::CENTER_CENTER
                                };
                                let x = tick_rect.min.x + f * tick_rect.width();
                                ui.painter().text(
                                    Pos2::new(x, tick_rect.center().y),
                                    align,
                                    lbl,
                                    theme::font_mono_small(),
                                    if f >= 0.99 && min_sf < 1.0 {
                                        pal.err
                                    } else {
                                        pal.text_muted
                                    },
                                );
                            }

                            let sf_col = if min_sf < 1.0 {
                                pal.err
                            } else if min_sf < 1.5 {
                                pal.warn
                            } else {
                                pal.ok
                            };
                            let sf_txt = if compact {
                                format!("Min SF: {min_sf:.2}×")
                            } else {
                                format!(
                                    "Min SF: {min_sf:.2}× (Cloth {:.1}× · Seam {:.1}×)",
                                    telemetry.cloth_safety_factor, telemetry.seam_safety_factor
                                )
                            };
                            ui.label(
                                egui::RichText::new(sf_txt)
                                    .monospace()
                                    .small()
                                    .color(sf_col),
                            );
                        });
                    });
                leg_rect = fr.response.rect;
            });
        });
        return leg_rect;
    }

    // Strain & Tension modes: full ticks with units, live peak marker, over-range cap,
    // clickable Strain Scale Max + Auto, colormap dropdown, and second thin seam bar (V4 + A3)!
    let (title, scale_max, unit, live_peak, seam_max) = match color_mode {
        ColorMode3D::Strain => (
            "Cloth Strain",
            project.material.high_strain_pct.max(1.0) as f32,
            "%",
            telemetry.max_cloth_strain_pct as f32,
            project.material.seam_break_strength_n_per_cm.max(10.0) as f32,
        ),
        ColorMode3D::Tension => (
            "Membrane Tension",
            project.material.cloth_break_strength_n_per_cm.max(1.0) as f32,
            " N/cm",
            telemetry.max_cloth_tension_n_per_cm as f32,
            project.material.seam_break_strength_n_per_cm.max(1.0) as f32,
        ),
        ColorMode3D::Chamber | ColorMode3D::SafetyFactor | ColorMode3D::Intersections => {
            unreachable!()
        }
    };

    let mut leg_rect = Rect::NOTHING;
    let area_rect = Rect::from_min_max(
        Pos2::new(
            rect.min.x + 12.0,
            (rect.max.y - 210.0).max(rect.min.y + 48.0),
        ),
        Pos2::new(rect.min.x + 12.0 + max_w, rect.max.y - 12.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(area_rect), |ui| {
        ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
            let fr = egui::Frame::new()
                .fill(pal.vp_hud_bg)
                .stroke(Stroke::new(1.0, pal.vp_hud_border))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                        // Header row: title + clickable max/auto + colormap picker
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(title).small().strong().color(pal.text_primary));
                            if !compact {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    egui::ComboBox::from_id_salt("vp_colormap_combo")
                                        .selected_text(match colormap {
                                            ColormapKind::Turbo => "Turbo",
                                            ColormapKind::Viridis => "Viridis",
                                            ColormapKind::Cividis => "Cividis",
                                        })
                                        .width(66.0)
                                        .show_ui(ui, |ui| {
                                            for cm in ColormapKind::ALL {
                                                ui.selectable_value(colormap, cm, cm.label());
                                            }
                                        });
                                });
                            }
                        });

                        // Gradient bar + live peak tick + over-range cap ▲
                        let bar_w = (max_w - 20.0).max(110.0);
                        let (bar_rect, bar_resp) = ui.allocate_exact_size(
                            EguiVec2::new(bar_w, 12.0),
                            egui::Sense::hover(),
                        );
                        if color_mode == ColorMode3D::Tension {
                            bar_resp.on_hover_text(format!(
                                "Membrane scale = cloth break ({:.0} N/cm)\nSeam scale = seam break ({:.0} N/cm)\nMagenta = at/above break strength (will rip)",
                                project.material.cloth_break_strength_n_per_cm,
                                project.material.seam_break_strength_n_per_cm
                            ));
                        }
                        // Tension mode reserves the right end of the bar for the "will rip" color
                        let rip_w = if color_mode == ColorMode3D::Tension { 26.0 } else { 0.0 };
                        let grad_rect = Rect::from_min_max(
                            bar_rect.min,
                            Pos2::new(bar_rect.max.x - rip_w, bar_rect.max.y),
                        );
                        let segs = 36;
                        let seg_w = grad_rect.width() / (segs as f32);
                        for s in 0..segs {
                            let t = (s as f32 + 0.5) / (segs as f32);
                            let rgb = scalar_to_rgb_with(t, *colormap);
                            let col = theme::rgb_f32_to_color32(rgb);
                            let sr = Rect::from_min_size(
                                Pos2::new(grad_rect.min.x + (s as f32) * seg_w, grad_rect.min.y),
                                EguiVec2::new(seg_w + 0.6, grad_rect.height()),
                            );
                            ui.painter().rect_filled(sr, 0.0, col);
                        }
                        if rip_w > 0.0 {
                            let rr = Rect::from_min_max(
                                Pos2::new(grad_rect.max.x + 2.0, bar_rect.min.y),
                                bar_rect.max,
                            );
                            ui.painter().rect_filled(rr, 0.0, theme::rgb_f32_to_color32(RIP_RGB));
                            ui.painter().text(
                                rr.center(),
                                egui::Align2::CENTER_CENTER,
                                "RIP",
                                theme::font_mono_small(),
                                egui::Color32::WHITE,
                            );
                        }
                        ui.painter().rect_stroke(
                            bar_rect,
                            1.0,
                            Stroke::new(0.8, pal.vp_hud_border),
                            egui::StrokeKind::Outside,
                        );

                        // Live peak marker on bar (inside the RIP block when at/above break)
                        let peak_x = if rip_w > 0.0 && live_peak >= scale_max {
                            bar_rect.max.x - rip_w * 0.5
                        } else {
                            grad_rect.min.x
                                + (live_peak / scale_max.max(1e-4)).clamp(0.0, 1.0) * grad_rect.width()
                        };
                        ui.painter().line_segment(
                            [
                                Pos2::new(peak_x, bar_rect.min.y - 2.0),
                                Pos2::new(peak_x, bar_rect.max.y + 2.0),
                            ],
                            Stroke::new(2.0, pal.notch),
                        );
                        if rip_w == 0.0 && live_peak > scale_max {
                            // Over-range ▲ cap
                            ui.painter().text(
                                Pos2::new(bar_rect.max.x + 1.0, bar_rect.center().y),
                                egui::Align2::RIGHT_CENTER,
                                "▲",
                                theme::font_small(),
                                pal.err,
                            );
                        }

                        // Ticks at 0, 25, 50, 75, 100% with units (compact shows 0, 50%, 100%)
                        let tick_fracs: &[f32] = if compact {
                            &[0.0, 0.5, 1.0]
                        } else {
                            &[0.0, 0.25, 0.5, 0.75, 1.0]
                        };
                        let (tick_rect, _) =
                            ui.allocate_exact_size(EguiVec2::new(bar_w, 14.0), egui::Sense::hover());
                        let tick_rect = Rect::from_min_max(
                            tick_rect.min,
                            Pos2::new(tick_rect.max.x - rip_w, tick_rect.max.y),
                        );
                        for &f in tick_fracs {
                            let val = scale_max * f;
                            let lbl = if color_mode == ColorMode3D::Strain {
                                format!("{val:.1}{unit}")
                            } else {
                                format!("{val:.0}{unit}")
                            };
                            let align = if f <= 0.01 {
                                egui::Align2::LEFT_CENTER
                            } else if f >= 0.99 {
                                egui::Align2::RIGHT_CENTER
                            } else {
                                egui::Align2::CENTER_CENTER
                            };
                            let x = tick_rect.min.x + f * tick_rect.width();
                            ui.painter().text(
                                Pos2::new(x, tick_rect.center().y),
                                align,
                                lbl,
                                theme::font_mono_small(),
                                if f >= 0.99 && live_peak > scale_max {
                                    pal.err
                                } else {
                                    pal.text_muted
                                },
                            );
                        }

                        // Live peak readout + clickable Strain Scale Max editor (L6 + V4)
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("Peak: {live_peak:.1}{unit}"))
                                    .monospace()
                                    .small()
                                    .color(if live_peak > scale_max {
                                        pal.err
                                    } else {
                                        pal.text_primary
                                    }),
                            );
                            if color_mode == ColorMode3D::Strain {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui
                                        .small_button(if cache.strain_scale_popup_open {
                                            "Scale -"
                                        } else {
                                            "Scale +"
                                        })
                                        .on_hover_text("Adjust Strain Scale Max or enable Auto-range")
                                        .clicked()
                                    {
                                        cache.strain_scale_popup_open = !cache.strain_scale_popup_open;
                                    }
                                });
                            }
                        });

                        if color_mode == ColorMode3D::Strain && cache.strain_scale_popup_open {
                            ui.horizontal(|ui| {
                                ui.checkbox(&mut cache.auto_strain_scale, "Auto");
                                ui.add_enabled_ui(!cache.auto_strain_scale, |ui| {
                                    let r = ui.add(
                                        egui::DragValue::new(&mut project.material.high_strain_pct)
                                            .range(1.0..=50.0)
                                            .speed(0.2)
                                            .prefix("Max: ")
                                            .suffix("%"),
                                    );
                                    if r.changed() {
                                        out.project_changed = true;
                                        out.live_sim_update = true;
                                    }
                                });
                            });
                        }

                        // Second thin bar for Seams in Strain mode (V4)
                        if color_mode == ColorMode3D::Strain && !compact {
                            ui.add_space(2.0);
                            ui.label(
                                egui::RichText::new(format!(
                                    "Seams: % of break ({seam_max:.0} N/cm), magenta = rip"
                                ))
                                .small()
                                .color(pal.text_muted),
                            );
                            let (sbar, _) = ui.allocate_exact_size(
                                EguiVec2::new(bar_w, 6.0),
                                egui::Sense::hover(),
                            );
                            let sw = sbar.width() / 24.0;
                            for s in 0..24 {
                                let t = (s as f32 + 0.5) / 24.0;
                                let rgb = scalar_to_rgb_with(t, *colormap);
                                let col = theme::rgb_f32_to_color32(rgb);
                                ui.painter().rect_filled(
                                    Rect::from_min_size(
                                        Pos2::new(sbar.min.x + (s as f32) * sw, sbar.min.y),
                                        EguiVec2::new(sw + 0.6, sbar.height()),
                                    ),
                                    0.0,
                                    col,
                                );
                            }
                        }
                    });
                });
            leg_rect = fr.response.rect;
        });
    });

    let _ = painter;
    leg_rect
}

#[allow(clippy::too_many_arguments)]
fn render_clickable_triad(
    painter: &egui::Painter,
    response: &egui::Response,
    rect: Rect,
    camera: &mut OrbitCamera,
    cache: &mut Viewport3DCache,
    grid_step_m: f32,
    pointer_pos: Option<Pos2>,
    pal: &theme::Palette,
) -> Option<Rect> {
    if rect.width() <= 140.0 || rect.height() <= 120.0 {
        return None;
    }
    let center = Pos2::new(rect.max.x - 44.0, rect.max.y - 44.0);
    let radius = 32.0;
    let triad_rect = Rect::from_center_size(center, EguiVec2::splat(radius * 2.0 + 4.0));

    painter.circle_filled(center, radius, pal.vp_hud_bg);
    painter.circle_stroke(center, radius, Stroke::new(1.0, pal.vp_hud_border));

    let (s, u, _f) = camera.basis();
    let axes = [
        (
            Vec3::X,
            "X",
            pal.axis_x,
            CameraPreset::Right,
            CameraPreset::Left,
        ),
        (
            Vec3::Y,
            "Y",
            pal.axis_y,
            CameraPreset::Top,
            CameraPreset::Bottom,
        ),
        (
            Vec3::Z,
            "Z",
            pal.axis_z,
            CameraPreset::Front,
            CameraPreset::Back,
        ),
    ];
    let r = 20.0_f32;
    for (axis, lbl, col, pos_preset, neg_preset) in axes {
        let sx = axis.dot(s);
        let sy = axis.dot(u);
        let tip = center + EguiVec2::new(sx * r, -sy * r);
        let lbl_pos = center + EguiVec2::new(sx * (r + 7.0), -sy * (r + 7.0));
        let hovered =
            pointer_pos.is_some_and(|p| p.distance(tip) <= 10.0 || p.distance(lbl_pos) <= 10.0);
        painter.line_segment(
            [center, tip],
            Stroke::new(if hovered { 3.0 } else { 2.0 }, col),
        );
        if hovered {
            painter.circle_filled(tip, 6.0, col);
        }
        painter.text(
            lbl_pos,
            egui::Align2::CENTER_CENTER,
            lbl,
            theme::font_mono_small(),
            col,
        );
        if hovered && response.clicked_by(egui::PointerButton::Primary) {
            let target_preset = if cache.last_triad_preset == Some(pos_preset) {
                neg_preset
            } else {
                pos_preset
            };
            camera.apply_preset(target_preset);
            cache.last_triad_preset = Some(target_preset);
        }
    }

    // Adaptive floor grid spacing label next to triad (V8)
    let grid_cm = grid_step_m * 100.0;
    let grid_txt = format!("Grid: {grid_cm:.0} cm");
    let g = painter.layout_no_wrap(grid_txt, theme::font_mono_small(), pal.text_muted);
    let gsize = g.size() + EguiVec2::new(10.0, 4.0);
    let g_rect = Rect::from_min_size(
        Pos2::new(
            triad_rect.min.x - gsize.x - 8.0,
            rect.max.y - gsize.y - 12.0,
        ),
        gsize,
    );
    painter.rect_filled(g_rect, 4.0, pal.vp_hud_bg);
    painter.rect_stroke(
        g_rect,
        4.0,
        Stroke::new(1.0, pal.vp_hud_border),
        egui::StrokeKind::Inside,
    );
    painter.galley(g_rect.min + EguiVec2::new(5.0, 2.0), g, pal.text_muted);

    Some(triad_rect.union(g_rect))
}
