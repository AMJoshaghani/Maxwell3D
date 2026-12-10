/*
In this file, all front-ends and back-ends come together to form the App. For math and algebra
you need to check the algebra.rs file and all physical calculations are in physics.rs. All those
workers are placed as a mod to this file, and are indeed included in math/mod.rs, and therefore
they are added here.
*/
use macroquad::prelude::*;
use macroquad::ui::{hash, root_ui, Skin};
mod math;
use math::*;
use math::em::{self, Kind, LoopSrc, Particle, PointSrc, System, V3};

// Global Variables
const WINDOW: (i32, i32) = (1280, 720);

/// A point charge on a prescribed straight line  r(t) = pos0 + β c t.
/// `position` is its CURRENT position (updated every frame from `pos0`, `beta` and the sim clock).
#[derive(Debug)]
struct Charge {
    charge: f64,
    position: (f32, f32, f32),
    pos0: (f32, f32, f32),
    beta: (f32, f32, f32), // v/c
    color: (f32, f32, f32, f32),
}

/// Snapshot of every source at time `t` for the physics engine.
fn build_system(charges: &[Charge], loops: &[LoopSrc], t: f64) -> System {
    System {
        points: charges
            .iter()
            .map(|c| PointSrc { q: c.charge, pos0: V3::from_f32(c.pos0), beta: V3::from_f32(c.beta) })
            .collect(),
        loops: loops.to_vec(),
        t,
    }
}

// ── Error dialog ─────────────────────────────────────────────────────────────

struct ErrorDialog {
    rect: Rect,
    message: String,
    ok_button: Rect,
    is_open: bool,
}

impl ErrorDialog {
    fn new() -> Self {
        let dialog_width  = 400.0;
        let dialog_height = 200.0;
        let cx = screen_width()  / 2.0;
        let cy = screen_height() / 2.0;
        Self {
            rect: Rect::new(cx - dialog_width / 2.0, cy - dialog_height / 2.0, dialog_width, dialog_height),
            message: String::new(),
            ok_button: Rect::new(cx - 50.0, cy + 50.0, 100.0, 40.0),
            is_open: false,
        }
    }

    fn show(&mut self, message: &str) {
        self.message = message.to_string();
        self.is_open = true;
    }

    fn update(&mut self) -> bool {
        if self.is_open && is_mouse_button_pressed(MouseButton::Left) {
            let mp = mouse_position();
            if self.ok_button.contains(mp.into()) {
                self.is_open = false;
                return true;
            }
        }
        false
    }

    fn draw(&self) {
        if !self.is_open { return; }
        draw_rectangle(self.rect.x, self.rect.y, self.rect.w, self.rect.h, LIGHTGRAY);
        draw_rectangle_lines(self.rect.x, self.rect.y, self.rect.w, self.rect.h, 2.0, DARKGRAY);

        let text_size = measure_text(&self.message, None, 24, 1.0);
        let tx = self.rect.x + (self.rect.w - text_size.width) / 5.0 + 80.0;
        let ty = self.rect.y + 50.0;
        draw_multiline_text(&self.message, tx, ty, 20.0, Some(1.0), BLACK);

        draw_rectangle(self.ok_button.x, self.ok_button.y, self.ok_button.w, self.ok_button.h, BLUE);
        draw_text("OK", self.ok_button.x + 35.0, self.ok_button.y + 25.0, 24.0, WHITE);
    }
}

// ── Bounding cube wireframe ───────────────────────────────────────────────────

/// Draw the 12 edges of an axis-aligned cube centred at the origin with half-size `b`.
fn draw_bounds_cube(b: f32, col: Color) {
    let c = [
        vec3(-b, -b, -b), vec3( b, -b, -b), vec3( b,  b, -b), vec3(-b,  b, -b),
        vec3(-b, -b,  b), vec3( b, -b,  b), vec3( b,  b,  b), vec3(-b,  b,  b),
    ];
    let edges: [(usize, usize); 12] = [
        (0,1),(1,2),(2,3),(3,0), // bottom face
        (4,5),(5,6),(6,7),(7,4), // top face
        (0,4),(1,5),(2,6),(3,7), // verticals
    ];
    for (i, j) in edges {
        draw_line_3d(c[i], c[j], col);
    }
}

// ── Maxwell3D drawing helpers ─────────────────────────────────────────────────

fn v3_to_vec3(v: V3) -> Vec3 { vec3(v.x as f32, v.y as f32, v.z as f32) }

/// Blue → yellow → red colour ramp for t ∈ [0, 1].
fn heat(t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    Color::new((2.0 * t).min(1.0), 1.0 - (2.0 * t - 1.0).abs(), (1.0 - 2.0 * t).max(0.0), 0.95)
}

/// Arrow from `p` along the UNIT vector `d`, length `len`, with four barbs.
fn draw_arrow(p: Vec3, d: Vec3, len: f32, col: Color) {
    let tip = p + d * len;
    draw_line_3d(p, tip, col);
    let h = len * 0.28;
    let helper = if d.y.abs() < 0.95 { vec3(0.0, 1.0, 0.0) } else { vec3(1.0, 0.0, 0.0) };
    let u = d.cross(helper).normalize();
    let w = d.cross(u);
    for s in [u, -u, w, -w] {
        draw_line_3d(tip, tip - d * h + s * (h * 0.45), col);
    }
}

/// 7×7×7 grid of arrows for E (mode 1), B (mode 2) or the Poynting vector S (mode 3).
/// If `boost` is Some(β), the fields are first Lorentz-transformed to the frame S' moving at βc.
fn draw_field_grid(sys: &System, mode: usize, boost: Option<V3>) {
    const N: usize = 7;
    const HALF: f64 = 3.0;
    let step = 2.0 * HALF / (N - 1) as f64;
    let mut samples: Vec<(V3, V3)> = Vec::with_capacity(N * N * N);
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                // small offset so grid points never sit exactly on a charge
                let p = V3::new(
                    -HALF + i as f64 * step + 0.137,
                    3.0 - HALF + j as f64 * step + 0.211,
                    -HALF + k as f64 * step + 0.173,
                );
                let (mut e, mut b) = sys.fields(p);
                if let Some(bv) = boost {
                    let t = em::boost_fields(e, b, bv);
                    e = t.0;
                    b = t.1;
                }
                let f = match mode {
                    1 => e,
                    2 => b,
                    _ => em::poynting(e, b),
                };
                samples.push((p, f));
            }
        }
    }
    let max = samples.iter().map(|s| s.1.norm()).fold(0.0f64, f64::max);
    if max <= 0.0 { return; }
    for (p, f) in samples {
        let m = f.norm();
        if m < max * 1e-6 { continue; }
        // colour & length follow log-magnitude over six decades below the maximum
        let t = (((m / max).log10() + 6.0) / 6.0).clamp(0.0, 1.0) as f32;
        let len = (0.25 + 0.65 * t) * step as f32;
        draw_arrow(v3_to_vec3(p), v3_to_vec3(f * (1.0 / m)), len, heat(t));
    }
}

fn draw_loop(l: &LoopSrc) {
    let (u, w, _) = em::loop_basis(l.axis);
    const SEG: usize = 64;
    let pt = |th: f32| {
        let (s, c) = th.sin_cos();
        v3_to_vec3(l.center + (u * c as f64 + w * s as f64) * l.radius)
    };
    for k in 0..SEG {
        let a = k as f32 / SEG as f32 * std::f32::consts::TAU;
        let b = (k + 1) as f32 / SEG as f32 * std::f32::consts::TAU;
        draw_line_3d(pt(a), pt(b), Color::new(1.0, 0.55, 0.0, 1.0));
    }
    // arrows showing the direction of the current
    for k in 0..4 {
        let a = k as f32 * std::f32::consts::FRAC_PI_2;
        let tangent = v3_to_vec3(u * (-(a.sin()) as f64) + w * (a.cos() as f64));
        let dir = if l.current >= 0.0 { tangent } else { -tangent };
        draw_arrow(pt(a), dir, 0.3, Color::new(1.0, 0.55, 0.0, 1.0));
    }
}

fn fmt_v(v: V3, unit: &str) -> String {
    format!("({:.3e}, {:.3e}, {:.3e}) {}", v.x, v.y, v.z, unit)
}

// ── Presets ───────────────────────────────────────────────────────────────────

/// View settings a preset wants switched on.
struct PresetView {
    view_mode: usize,
    e_lines: bool,
    b_lines: bool,
    boost_axis: usize,
    boost_beta: f32,
    boosted: bool,
    running: bool,
}

const POS_COL: (f32, f32, f32, f32) = (0.9, 0.2, 0.2, 1.0);
const NEG_COL: (f32, f32, f32, f32) = (0.2, 0.3, 0.9, 1.0);

fn charge_at(q: f64, p: (f32, f32, f32), beta: (f32, f32, f32)) -> Charge {
    Charge { charge: q, position: p, pos0: p, beta, color: if q >= 0.0 { POS_COL } else { NEG_COL } }
}

/// Ready-made scenes, one per theme of the course:
///  0  charge + current loop            (ch. 8: Poynting vector in static fields, hidden field momentum)
///  1  relativistic fly-by              (ch. 10/12: pancake fields, test electron)
///  2  cyclotron motion inside a loop   (ch. 12.1: relativistic Lorentz force)
///  3  moving magnet                    (ch. 12.3: B in one frame is E in another)
fn load_preset(n: usize, charges: &mut Vec<Charge>, loops: &mut Vec<LoopSrc>, particles: &mut Vec<Particle>) -> PresetView {
    charges.clear();
    loops.clear();
    particles.clear();
    let still = (0.0, 0.0, 0.0);
    let mut v = PresetView { view_mode: 0, e_lines: false, b_lines: false, boost_axis: 0, boost_beta: 0.0, boosted: false, running: false };
    match n {
        0 => {
            charges.push(charge_at(2e-5, (1.0, 3.0, 1.2), still));
            loops.push(LoopSrc { center: V3::new(0.0, 3.0, 0.0), axis: V3::new(0.0, 1.0, 0.0), radius: 1.5, current: 1000.0 });
            v.view_mode = 3;
            v.b_lines = true;
        }
        1 => {
            // static charge INSIDE the default stress sphere (R = 1.5 m at the origin); the flyer stays outside it
            charges.push(charge_at(-1e-5, (0.0, 0.8, 0.0), still));
            charges.push(charge_at(1e-5, (-5.0, 1.5, 1.8), (0.9, 0.0, 0.0)));
            particles.push(Particle::from_beta(-em::E_CHARGE, em::M_ELECTRON, V3::new(0.0, 3.0, -1.0), V3::ZERO));
            v.view_mode = 1;
            v.e_lines = true;
            v.running = true;
        }
        2 => {
            loops.push(LoopSrc { center: V3::new(0.0, 3.0, 0.0), axis: V3::new(0.0, 1.0, 0.0), radius: 2.0, current: 2000.0 });
            particles.push(Particle::from_beta(-em::E_CHARGE, em::M_ELECTRON, V3::new(0.5, 3.0, 0.0), V3::new(0.0, 0.0, 0.3)));
            v.view_mode = 2;
            v.b_lines = true;
            v.running = true;
        }
        _ => {
            loops.push(LoopSrc { center: V3::new(0.0, 3.0, 0.0), axis: V3::new(0.0, 1.0, 0.0), radius: 1.5, current: 3000.0 });
            v.view_mode = 1;
            v.boost_axis = 0;
            v.boost_beta = 0.6;
            v.boosted = true;
            v.b_lines = true;
        }
    }
    v
}

// ── Window config ─────────────────────────────────────────────────────────────

fn window_conf() -> Conf {
    Conf {
        window_title: String::from("Coulomb3D · Maxwell3D"),
        fullscreen: false,
        window_resizable: false,
        window_width:  WINDOW.0,
        window_height: WINDOW.1,
        sample_count: 8,
        ..Default::default()
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

#[macroquad::main(window_conf)]
async fn main() {
    const FONT_BYTES: &[u8] = include_bytes!("static/Lato-Light.ttf");

    // Camera parameters
    let mut camera_yaw:      f32 = 0.0;
    let mut camera_pitch:    f32 = 0.0;
    let mut camera_distance: f32 = 10.0;
    let target = Vec3::new(0.0, 3.0, 0.0);

    let mut is_dragging   = false;
    let mut last_mouse_pos = Vec2::ZERO;

    // Charge configuration
    let mut charges: Vec<Charge> = Vec::new();
    let mut reference_string = String::from("(0,0,0)");
    let mut reference: (f32, f32, f32) = (0.0, 0.0, 0.0);
    let mut charge_value    = String::from("0.00001");
    let mut charge_position = String::from("(1,1,1)");
    let mut charge_beta     = String::from("(0,0,0)"); // v/c of a new charge

    // Calculation results
    let mut phi: String;
    let mut p:   String;
    let mut e:   String;
    let mut b:   String;
    let mut diag: String;

    // Error dialog
    let mut error_dialog = ErrorDialog::new();
    let mut show_error   = false;
    let mut err_text     = String::new();

    // ── Field line state ──────────────────────────────────────────────────────
    // `show_field_lines` / `show_b_lines` toggle the visualisations.
    // `field_lines_dirty` signals that lines must be recomputed next frame.
    let mut show_field_lines: bool = false;
    let mut show_b_lines:     bool = false;
    let mut field_lines: Vec<Vec<(f32, f32, f32)>> = Vec::new();
    let mut b_lines:     Vec<Vec<(f32, f32, f32)>> = Vec::new();
    let mut field_line_bounds: f32 = 0.0;
    let mut field_lines_dirty: bool = false;

    // ── Maxwell3D state ───────────────────────────────────────────────────────
    let mut loops: Vec<LoopSrc> = Vec::new();
    let mut particles: Vec<Particle> = Vec::new();
    let mut sim_time: f64 = 0.0;          // seconds
    let mut running = false;
    let mut dt_exp: f32 = -10.0;          // log10 of the time advanced per frame [s]

    let mut loop_center  = String::from("(0,3,0)");
    let mut loop_normal  = String::from("(0,1,0)");
    let mut loop_radius  = String::from("1.5");
    let mut loop_current = String::from("1000");

    let mut species: usize = 0;           // 0 = electron, 1 = proton
    let mut part_pos  = String::from("(2,3,0)");
    let mut part_beta = String::from("(0,0,0.3)");

    let mut view_mode: usize = 0;         // 0 off · 1 E · 2 B · 3 Poynting S
    let mut boost_axis: usize = 0;        // 0 x · 1 y · 2 z
    let mut boost_beta: f32 = 0.0;        // speed of frame S' in units of c
    let mut view_boosted = false;
    let mut show_stress = true;
    let mut stress_radius: f32 = 1.5;
    let mut show_diag = true;
    // a preset can be requested from the UI (or via MAXWELL3D_PRESET=0..3 at start-up)
    let mut pending_preset: Option<usize> = std::env::var("MAXWELL3D_PRESET").ok().and_then(|v| v.parse().ok());

    // ── UI skin ───────────────────────────────────────────────────────────────
    let window_style = root_ui()
        .style_builder()
        .margin(RectOffset::new(0.0, -40.0, 0.0, 0.0))
        .build();

    let label_style = root_ui()
        .style_builder()
        .font(&FONT_BYTES).unwrap()
        .font_size(13)
        .build();

    let button_style = root_ui()
        .style_builder()
        .background_margin(RectOffset::new(16.0, 16.0, 16.0, 16.0))
        .margin(RectOffset::new(16.0, 16.0, -8.0, -8.0))
        .color(LIGHTGRAY)
        .font(&FONT_BYTES).unwrap()
        .text_color(BLACK)
        .font_size(12)
        .build();

    let ui_skin = Skin { window_style, button_style, label_style, ..root_ui().default_skin() };
    root_ui().push_skin(&ui_skin);

    // ── Main loop ─────────────────────────────────────────────────────────────
    loop {
        clear_background(LIGHTGRAY);

        // ── Physics snapshot, and time evolution ──────────────────────────────
        // Charges move on straight lines at constant β; light test particles are
        // integrated (relativistic Boris) in the total E, B of all sources.
        let mut sys = build_system(&charges, &loops, sim_time);
        if running {
            let dt = 10f64.powf(dt_exp as f64);
            if !particles.is_empty() {
                const SUB: usize = 40;
                let h = dt / SUB as f64;
                for k in 0..SUB {
                    sys.t = sim_time + h * (k as f64 + 0.5); // sources at mid-step time
                    for part in particles.iter_mut() {
                        let (ef, bf) = sys.fields(part.pos);
                        part.step(ef, bf, h);
                    }
                }
                for part in particles.iter_mut() {
                    part.trail.push(part.pos.to_f32());
                    if part.trail.len() > 600 { part.trail.remove(0); }
                }
                particles.retain(|q| q.pos.norm() < 60.0 && q.pos.x.is_finite());
            }
            sim_time += dt;
            sys.t = sim_time;
            field_lines_dirty = true;
        }
        for (i, c) in charges.iter_mut().enumerate() {
            c.position = sys.pos_of(&sys.points[i]).to_f32();
        }

        // ── Recompute field lines if the configuration changed ────────────────
        if field_lines_dirty {
            if show_field_lines {
                let (lines, bounds) = em::field_lines(&sys, Kind::E);
                field_lines = lines;
                field_line_bounds = bounds;
            } else {
                field_lines.clear();
            }
            if show_b_lines {
                let (lines, bounds) = em::field_lines(&sys, Kind::B);
                b_lines = lines;
                field_line_bounds = field_line_bounds.max(bounds);
            } else {
                b_lines.clear();
            }
            field_lines_dirty = false;
        }

        // ── Electrodynamic calculations at the reference point r' ─────────────
        let ref_v = V3::from_f32(reference);
        let axis_unit = match boost_axis { 0 => V3::new(1.0, 0.0, 0.0), 1 => V3::new(0.0, 1.0, 0.0), _ => V3::new(0.0, 0.0, 1.0) };
        let boost_vec = axis_unit * boost_beta as f64;

        let (mut f_stress, mut f_direct, mut t_scale) = (V3::ZERO, V3::ZERO, 0.0f64);
        if !charges.is_empty() || !loops.is_empty() {
            let (ef, bf) = sys.fields(ref_v);
            let mm   = multipole_moments(&charges, &reference);
            let _phi = sys.potential(ref_v);

            let (px, py, pz) = mm.dipole.components();
            let q = &mm.quadrupole;

            phi = format!("Phi = {:.4e} V\n(Lienard-Wiechert, uniform motion)", _phi);

            // Multipole panel: monopole + dipole + quadrupole upper triangle
            // (lower triangle mirrors it; Qzz = -Qxx - Qyy by tracelessness)
            // NB: computed from the instantaneous positions of the point charges.
            p = format!(
                "Q   = {:.4e} C\n\n\
                 p   = ({:.3e},\n      {:.3e},\n      {:.3e}) C·m\n\
                 |p| = {:.4e} C·m\n\n\
                 Quadrupole tensor [C·m²]\n\
                 (traceless: Qxx+Qyy+Qzz=0)\n\
                 Qxx={:.4e}\n\
                 Qyy={:.4e}\n\
                 Qzz={:.4e}\n\
                 Qxy={:.4e}\n\
                 Qxz={:.4e}\n\
                 Qyz={:.4e}",
                mm.monopole,
                px, py, pz, mm.dipole.magnitude(),
                q[0][0], q[1][1], q[2][2],
                q[0][1], q[0][2], q[1][2],
            );

            e = format!(
                "E = ({:.3e},\n     {:.3e},\n     {:.3e}) N/C\n\
                 |E| = {:.4e} N/C",
                ef.x, ef.y, ef.z, ef.norm()
            );
            b = format!(
                "B = ({:.3e},\n     {:.3e},\n     {:.3e}) T\n\
                 |B| = {:.4e} T",
                bf.x, bf.y, bf.z, bf.norm()
            );

            // ── Diagnostics: ch. 8 (conservation laws) and ch. 12 (relativity) ──
            if show_diag || show_stress {
                let (fs, sc) = em::stress_force_and_scale(&sys, ref_v, stress_radius as f64, 3000);
                f_stress = fs;
                t_scale = sc;
                f_direct = em::lorentz_force_inside(&sys, ref_v, stress_radius as f64);
            }
            if show_diag {
                let s_vec = em::poynting(ef, bf);
                let (e2, b2) = em::boost_fields(ef, bf, boost_vec);
                let (i1, i2) = em::invariants(ef, bf);
                let (j1, j2) = em::invariants(e2, b2);
                let dp = f_stress - f_direct;
                // the editbox font has no Greek letters, so the diagnostics are plain ASCII
                diag = format!(
                    "t = {:.3e} s (ct = {:.3} m)     S' = frame moving at beta = {:.3} along {}, gamma = {:.4}\n\
                     S = ExB/mu0 = {}   u = {:.3e} J/m3\n\
                     E' = {}\n\
                     B' = {}\n\
                     E.B     : S {:.4e} -> S' {:.4e}    E2-c2B2 : S {:.4e} -> S' {:.4e}\n\
                     F_stress = (closed integral of T.da, R = {:.2} m) = {}\n\
                     F_Lorentz (direct, inside)   = {}\n\
                     dP_field/dt = F_stress - F_Lorentz = {}   [noise ~{:.0e} N]",
                    sim_time, em::C * sim_time, boost_beta, ["x", "y", "z"][boost_axis], em::gamma_of(boost_vec),
                    fmt_v(s_vec, "W/m2"), em::energy_density(ef, bf),
                    fmt_v(e2, "V/m"),
                    fmt_v(b2, "T"),
                    i1, j1, i2, j2,
                    stress_radius, fmt_v(f_stress, "N"),
                    fmt_v(f_direct, "N"),
                    fmt_v(dp, "N"), t_scale * 1e-3,
                );
            } else {
                diag = String::new();
            }
        } else {
            phi  = String::from("Not Calculated");
            p    = String::from("Not Calculated");
            e    = String::from("Not Calculated");
            b    = String::from("Not Calculated");
            diag = String::from("Add charges or a current loop to see diagnostics.");
        }

        // ── Camera drag (ignored when the press started on the UI) ────────────
        if is_mouse_button_down(MouseButton::Left) {
            let mouse_pos: Vec2 = mouse_position().into();
            if !is_dragging {
                if !root_ui().is_mouse_over(mouse_pos) {
                    is_dragging    = true;
                    last_mouse_pos = mouse_pos;
                }
            } else {
                let delta  = mouse_pos - last_mouse_pos;
                last_mouse_pos = mouse_pos;
                camera_yaw   -= delta.x * 0.01;
                camera_pitch -= delta.y * 0.01;
                camera_pitch  = camera_pitch.clamp(-1.5, 1.5);
            }
        } else {
            is_dragging = false;
        }

        let (_, wheel_y) = mouse_wheel();
        camera_distance -= wheel_y * 0.5;
        camera_distance  = camera_distance.clamp(2.0, 20.0);

        let camera_position = Vec3::new(
            camera_distance * camera_yaw.cos() * camera_pitch.cos(),
            camera_distance * camera_pitch.sin(),
            camera_distance * camera_yaw.sin() * camera_pitch.cos(),
        ) + target;

        set_camera(&Camera3D {
            position: camera_position,
            target,
            up: Vec3::new(0.0, 1.0, 0.0),
            ..Default::default()
        });

        // ── 3-D objects ───────────────────────────────────────────────────────
        draw_grid(20, 1.0, WHITE, WHITE);
        draw_sphere(vec3(reference.0, reference.1, reference.2), 0.1, None, BLACK);

        for charge in &charges {
            let (px, py, pz) = charge.position;
            let (cr, cg, cb, ca) = charge.color;
            draw_sphere(
                vec3(px, py, pz),
                charge_to_radius(charge.charge) as f32,
                None,
                Color::new(cr, cg, cb, ca),
            );
            // velocity vector (length grows with β)
            let bv = V3::from_f32(charge.beta);
            if let Some(dir) = bv.unit() {
                draw_arrow(vec3(px, py, pz), v3_to_vec3(dir), 0.5 + 1.5 * bv.norm() as f32, Color::new(0.1, 0.1, 0.1, 0.9));
            }
        }

        // Lines between charges
        for i in 0..charges.len() {
            for j in (i + 1)..charges.len() {
                let (ax, ay, az) = charges[i].position;
                let (bx, by, bz) = charges[j].position;
                draw_line_3d(vec3(ax, ay, az), vec3(bx, by, bz), Color::new(1.0, 0.3, 0.5, 0.9));
            }
        }

        for l in &loops { draw_loop(l); }

        // Test particles with trails
        for part in &particles {
            let col = if part.q < 0.0 { Color::new(0.0, 0.6, 0.9, 1.0) } else { Color::new(0.9, 0.35, 0.0, 1.0) };
            for seg in part.trail.windows(2) {
                draw_line_3d(vec3(seg[0].0, seg[0].1, seg[0].2), vec3(seg[1].0, seg[1].1, seg[1].2), col);
            }
            draw_sphere(v3_to_vec3(part.pos), 0.07, None, col);
        }

        // ── Field lines ───────────────────────────────────────────────────────
        if (show_field_lines && !field_lines.is_empty()) || (show_b_lines && !b_lines.is_empty()) {
            // Faint bounding cube so the user sees the computation volume
            draw_bounds_cube(field_line_bounds, Color::new(0.35, 0.35, 1.0, 0.18));
        }
        if show_field_lines {
            for line in &field_lines {
                for seg in line.windows(2) {
                    draw_line_3d(
                        vec3(seg[0].0, seg[0].1, seg[0].2),
                        vec3(seg[1].0, seg[1].1, seg[1].2),
                        Color::new(0.05, 0.88, 0.3, 0.82),
                    );
                }
            }
        }
        if show_b_lines {
            for line in &b_lines {
                for seg in line.windows(2) {
                    draw_line_3d(
                        vec3(seg[0].0, seg[0].1, seg[0].2),
                        vec3(seg[1].0, seg[1].1, seg[1].2),
                        Color::new(0.55, 0.1, 0.85, 0.85),
                    );
                }
            }
        }

        // ── Field arrows (E / B / S, optionally in the boosted frame) ─────────
        if view_mode > 0 && (!charges.is_empty() || !loops.is_empty()) {
            draw_field_grid(&sys, view_mode, if view_boosted { Some(boost_vec) } else { None });
        }

        // ── Stress-tensor sphere and net-force arrow (ch. 8) ──────────────────
        if show_stress && (!charges.is_empty() || !loops.is_empty()) {
            let c = vec3(reference.0, reference.1, reference.2);
            draw_sphere_wires(c, stress_radius, None, Color::new(0.2, 0.2, 0.2, 0.35));
            if let Some(dir) = f_stress.unit() {
                // length: logarithmic so tiny and huge forces are both visible
                let len = (0.4 + 0.25 * (f_stress.norm().max(1e-12).log10() + 12.0).max(0.0) as f32 / 3.0).min(3.0);
                draw_arrow(c, v3_to_vec3(dir), len, Color::new(0.9, 0.0, 0.6, 1.0));
            }
        }

        // ── UI ────────────────────────────────────────────────────────────────
        root_ui().label(vec2(1065., 20.), "Settings & Configurations");
        root_ui().window(
            hash!(),
            vec2(screen_width() / 2.0 + WINDOW.0 as f32 / 3.5 - 50.0, 40.0),
            vec2(WINDOW.0 as f32 / 5.0 + 50.0, WINDOW.1 as f32 / 5.0 + 180.0),
            |ui| {
                // Reference point
                ui.input_text(hash!(), ": r' (Reference point)", &mut reference_string);
                if ui.button(None, "Set") {
                    match string_to_tuple(&reference_string) {
                        Err(e) => { err_text = String::from(e); show_error = true; }
                        Ok(v)  => reference = v,
                    }
                }

                ui.separator(); ui.separator();
                ui.label(None, "** Add Charges to Configuration:");
                ui.input_text(hash!(), "Charge value (in C)", &mut charge_value);
                ui.input_text(hash!(), "Charge position",     &mut charge_position);
                ui.input_text(hash!(), "Velocity β = v/c",    &mut charge_beta);

                if ui.button(None, "add charge") {
                    let p  = string_to_tuple(&charge_position);
                    let bt = string_to_tuple(&charge_beta);
                    if charge_value.parse::<f32>().is_err() {
                        err_text = String::from("Charge value is not a number");
                        show_error = true;
                    } else if let Err(e) = p {
                        err_text = String::from(e);
                        show_error = true;
                    } else if let Err(e) = bt {
                        err_text = String::from(e);
                        show_error = true;
                    } else if V3::from_f32(*bt.as_ref().unwrap()).norm() >= 0.999 {
                        err_text = String::from("|β| must be < 1 (v < c)");
                        show_error = true;
                    } else if !is_position_unique(&charge_position, &charges) {
                        err_text = String::from("Position is not unique");
                        show_error = true;
                    } else {
                        let position = p.unwrap();
                        let beta     = bt.unwrap();
                        // the entered position is where the charge is NOW (at sim time t)
                        let pos0 = V3::from_f32(position) - V3::from_f32(beta) * (em::C * sim_time);
                        charges.push(Charge {
                            charge:   charge_value.parse::<f64>().unwrap(),
                            position,
                            pos0:     pos0.to_f32(),
                            beta,
                            color:    generate_random_rgba(),
                        });
                        // Mark field lines for recomputation
                        field_lines_dirty = true;
                    }
                }

                ui.separator(); ui.separator();
                ui.label(None, "** Charges:");

                let mut idx = 1;
                for charge in &charges {
                    let bn = V3::from_f32(charge.beta).norm();
                    if bn > 0.0 {
                        ui.label(None, &format!("{idx}- c: {:.?}, p0: {:?}, β: {:.3}", charge.charge, charge.pos0, bn));
                    } else {
                        ui.label(None, &format!("{idx}- c: {:.?}, p: {:?}", charge.charge, charge.position));
                    }
                    idx += 1;
                }

                if charges.is_empty() && loops.is_empty() {
                    ui.separator();
                    ui.label(None, "No charge has been defined yet.");
                    ui.separator();
                } else if ui.button(None, "Reset") {
                    charges.clear();
                    loops.clear();
                    particles.clear();
                    sim_time = 0.0;
                    running = false;
                    field_lines.clear();
                    b_lines.clear();
                    field_line_bounds = 0.0;
                    field_lines_dirty = false;
                }
            },
        );

        // ── Maxwell3D control window (tabs) ──────────────────────────────────
        root_ui().label(vec2(1085., 380.), "Maxwell3D");
        root_ui().window(
            hash!(),
            vec2(screen_width() / 2.0 + WINDOW.0 as f32 / 3.5 - 50.0, 400.0),
            vec2(WINDOW.0 as f32 / 5.0 + 50.0, 310.0),
            |ui| {
                let tab = ui.tabbar(hash!(), vec2(WINDOW.0 as f32 / 5.0 + 20.0, 20.0), &["Sources", "Fields", "Dynamics", "Presets"]);
                match tab {
                    // ── Sources: current loops ─────────────────────────────
                    0 => {
                        ui.label(None, "** Add a steady current loop:");
                        ui.input_text(hash!(), "Center",       &mut loop_center);
                        ui.input_text(hash!(), "Normal",       &mut loop_normal);
                        ui.input_text(hash!(), "Radius (m)",   &mut loop_radius);
                        ui.input_text(hash!(), "Current (A)",  &mut loop_current);
                        if ui.button(None, "add loop") {
                            let c  = string_to_tuple(&loop_center);
                            let n  = string_to_tuple(&loop_normal);
                            let r  = loop_radius.parse::<f64>();
                            let i0 = loop_current.parse::<f64>();
                            if let Err(e) = c { err_text = String::from(e); show_error = true; }
                            else if let Err(e) = n { err_text = String::from(e); show_error = true; }
                            else if V3::from_f32(*n.as_ref().unwrap()).unit().is_none() {
                                err_text = String::from("Normal vector must be non-zero"); show_error = true;
                            } else if r.as_ref().map(|r| *r <= 0.0).unwrap_or(true) {
                                err_text = String::from("Radius must be a positive number"); show_error = true;
                            } else if i0.is_err() {
                                err_text = String::from("Current is not a number"); show_error = true;
                            } else {
                                loops.push(LoopSrc {
                                    center:  V3::from_f32(c.unwrap()),
                                    axis:    V3::from_f32(n.unwrap()).unit().unwrap(),
                                    radius:  r.unwrap(),
                                    current: i0.unwrap(),
                                });
                                field_lines_dirty = true;
                            }
                        }
                        ui.separator();
                        ui.label(None, "** Loops:");
                        for (k, l) in loops.iter().enumerate() {
                            ui.label(None, &format!("L{}- I: {} A, R: {} m", k + 1, l.current, l.radius));
                        }
                        if loops.is_empty() { ui.label(None, "None. Charges: set β in Settings."); }
                    }
                    // ── Fields: arrows, lines, boost, stress sphere ────────
                    1 => {
                        let modes = ["[OFF] Field arrows", "[E] Electric field", "[B] Magnetic field", "[S] Poynting vector"];
                        if ui.button(None, modes[view_mode]) { view_mode = (view_mode + 1) % 4; }

                        let (a0, a1) = (show_field_lines, show_b_lines);
                        ui.checkbox(hash!(), "E field lines", &mut show_field_lines);
                        ui.checkbox(hash!(), "B field lines", &mut show_b_lines);
                        if a0 != show_field_lines || a1 != show_b_lines { field_lines_dirty = true; }

                        ui.separator();
                        ui.label(None, "** Lorentz boost (frame S'):");
                        let ax = ["x", "y", "z"];
                        if ui.button(None, format!("boost axis: {}", ax[boost_axis]).as_str()) { boost_axis = (boost_axis + 1) % 3; }
                        ui.slider(hash!(), "beta of S'", -0.99..0.99, &mut boost_beta);
                        ui.checkbox(hash!(), "Draw arrows in S'", &mut view_boosted);

                        ui.separator();
                        ui.label(None, "** Maxwell stress tensor (at r'):");
                        ui.checkbox(hash!(), "Show sphere & force", &mut show_stress);
                        ui.slider(hash!(), "sphere R (m)", 0.5..5.0, &mut stress_radius);
                        ui.checkbox(hash!(), "Show diagnostics", &mut show_diag);
                    }
                    // ── Dynamics: clock and test particles ─────────────────
                    2 => {
                        let run_label = if running { "[||] Pause" } else { "[>] Run" };
                        if ui.button(None, run_label) { running = !running; }
                        if ui.button(None, "Reset time") {
                            sim_time = 0.0;
                            for part in particles.iter_mut() { part.trail.clear(); }
                            field_lines_dirty = true;
                        }
                        ui.slider(hash!(), "log10(dt/frame [s])", -12.0..-8.0, &mut dt_exp);

                        ui.separator();
                        ui.label(None, "** Launch a test particle:");
                        let names = ["electron", "proton"];
                        if ui.button(None, format!("species: {}", names[species]).as_str()) { species = (species + 1) % 2; }
                        ui.input_text(hash!(), "Position", &mut part_pos);
                        ui.input_text(hash!(), "Velocity β", &mut part_beta);
                        if ui.button(None, "launch") {
                            let pp = string_to_tuple(&part_pos);
                            let pb = string_to_tuple(&part_beta);
                            if let Err(e) = pp { err_text = String::from(e); show_error = true; }
                            else if let Err(e) = pb { err_text = String::from(e); show_error = true; }
                            else if V3::from_f32(*pb.as_ref().unwrap()).norm() >= 0.999 {
                                err_text = String::from("|β| must be < 1 (v < c)"); show_error = true;
                            } else {
                                let (q, m) = if species == 0 { (-em::E_CHARGE, em::M_ELECTRON) } else { (em::E_CHARGE, em::M_PROTON) };
                                particles.push(Particle::from_beta(q, m, V3::from_f32(pp.unwrap()), V3::from_f32(pb.unwrap())));
                            }
                        }
                        if ui.button(None, "clear particles") { particles.clear(); }
                        let gmax = particles.iter().map(|q| q.gamma()).fold(1.0, f64::max);
                        ui.label(None, &format!("{} particle(s), max γ = {:.3}", particles.len(), gmax));
                        if let Some(q) = particles.first() {
                            ui.label(None, &format!("#1: β = {:.4}, KE = {:.3e} J", q.beta(), q.kinetic_energy()));
                        }
                    }
                    // ── Presets ────────────────────────────────────────────
                    _ => {
                        ui.label(None, "** One-click demo scenes:");
                        ui.separator();
                        ui.label(None, "ch. 8: charge + loop, Poynting vector");
                        if ui.button(None, "1  Hidden field momentum") { pending_preset = Some(0); }
                        ui.label(None, "ch. 10/12: pancake fields, fly-by");
                        if ui.button(None, "2  Relativistic fly-by") { pending_preset = Some(1); }
                        ui.label(None, "ch. 12.1: relativistic gyration");
                        if ui.button(None, "3  Cyclotron inside a loop") { pending_preset = Some(2); }
                        ui.label(None, "ch. 12.3: B in S is E in S'");
                        if ui.button(None, "4  Moving magnet") { pending_preset = Some(3); }
                    }
                }
            },
        );

        root_ui().label(vec2(75., 20.), "Calculations & Properties");
        root_ui().window(
            hash!(),
            vec2(20., 40.),
            vec2(WINDOW.0 as f32 / 5.0, WINDOW.1 as f32 / 1.35 + 80.0),
            |ui| {
                ui.label(None, "** Multipole Moments:");
                ui.editbox(hash!(), vec2(WINDOW.0 as f32 / 5.0 - 6., 220.), &mut p);
                ui.separator(); ui.separator();
                ui.label(None, "** Electric Potential (V):");
                ui.editbox(hash!(), vec2(WINDOW.0 as f32 / 5.0 - 6., 50.), &mut phi);
                ui.separator(); ui.separator();
                ui.label(None, "** Electric Field (N/C):");
                ui.editbox(hash!(), vec2(WINDOW.0 as f32 / 5.0 - 6., 90.), &mut e);
                ui.separator(); ui.separator();
                ui.label(None, "** Magnetic Field (T):");
                ui.editbox(hash!(), vec2(WINDOW.0 as f32 / 5.0 - 6., 90.), &mut b);
            },
        );

        // ── Diagnostics window (ch. 8 / ch. 12) ──────────────────────────────
        if show_diag {
            root_ui().window(
                hash!(),
                vec2(290., 560.),
                vec2(650., 155.),
                |ui| {
                    ui.editbox(hash!(), vec2(640., 150.), &mut diag);
                },
            );
        }

        // ── Apply a requested preset (between frames, so no UI borrows are live) ──
        if let Some(n) = pending_preset.take() {
            sim_time = 0.0;
            let v = load_preset(n, &mut charges, &mut loops, &mut particles);
            view_mode        = v.view_mode;
            show_field_lines = v.e_lines;
            show_b_lines     = v.b_lines;
            boost_axis       = v.boost_axis;
            boost_beta       = v.boost_beta;
            view_boosted     = v.boosted;
            running          = v.running;
            field_lines_dirty = true;
        }

        // ── Overlays ──────────────────────────────────────────────────────────
        set_default_camera();
        root_ui().label(vec2((WINDOW.0 / 2) as f32 - 60.0, 20.0), "Maxwell3D (Coulomb3D v0.2)");

        if show_error {
            error_dialog.show(&format!("{}:\nplease check your input.", err_text));
            show_error = false;
        }
        if error_dialog.update() {}
        error_dialog.draw();

        next_frame().await
    }
}
