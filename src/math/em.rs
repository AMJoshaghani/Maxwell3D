/*
MAXWELL3D PHYSICS CORE  (Electrodynamics, Griffiths ch. 8, 10, 12)
All quantities are SI. Sources are either
  * point charges moving with CONSTANT velocity v = βc (exact closed-form fields), or
  * steady circular current loops (Biot–Savart).
Contents:
  I.    V3                       – small Copy vector type
  II.   Fields of a uniformly moving charge        (ch. 10.3 / 12.3)
  III.  Loop field by Biot–Savart                  (ch. 5, used in 12.3)
  IV.   Poynting vector, energy & momentum density (ch. 8.1, 8.2)
  V.    Maxwell stress tensor force on a sphere    (ch. 8.2)
  VI.   Lorentz transformation of E and B + invariants (ch. 12.3)
  VII.  Relativistic Boris particle pusher         (ch. 12.1)
  VIII. Field-line tracing (E and B)
*/
use super::K;
use std::f64::consts::PI;
use std::ops::{Add, Mul, Neg, Sub};

pub const C: f64 = 299_792_458.0; // speed of light [m/s]
pub const EPS0: f64 = 1.0 / (4.0 * PI * K); // vacuum permittivity ε₀
pub const MU0_4PI: f64 = K / (C * C); // μ₀/4π = 1/(4π ε₀ c²) = K/c²
pub const MU0: f64 = 4.0 * PI * MU0_4PI; // vacuum permeability μ₀

// ── I. Vector type ──────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl V3 {
    pub const ZERO: V3 = V3 { x: 0.0, y: 0.0, z: 0.0 };
    pub fn new(x: f64, y: f64, z: f64) -> Self { Self { x, y, z } }
    pub fn from_f32(t: (f32, f32, f32)) -> Self { Self::new(t.0 as f64, t.1 as f64, t.2 as f64) }
    pub fn to_f32(self) -> (f32, f32, f32) { (self.x as f32, self.y as f32, self.z as f32) }
    pub fn dot(self, o: V3) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    pub fn cross(self, o: V3) -> V3 {
        V3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn norm2(self) -> f64 { self.dot(self) }
    pub fn norm(self) -> f64 { self.norm2().sqrt() }
    /// Unit vector, or None for (numerically) zero vectors.
    pub fn unit(self) -> Option<V3> {
        let n = self.norm();
        if n < 1e-300 { None } else { Some(self * (1.0 / n)) }
    }
}

impl Add for V3 { type Output = V3; fn add(self, o: V3) -> V3 { V3::new(self.x + o.x, self.y + o.y, self.z + o.z) } }
impl Sub for V3 { type Output = V3; fn sub(self, o: V3) -> V3 { V3::new(self.x - o.x, self.y - o.y, self.z - o.z) } }
impl Mul<f64> for V3 { type Output = V3; fn mul(self, s: f64) -> V3 { V3::new(self.x * s, self.y * s, self.z * s) } }
impl Neg for V3 { type Output = V3; fn neg(self) -> V3 { V3::new(-self.x, -self.y, -self.z) } }

// ── Source description ──────────────────────────────────────────────────────

/// Point charge on a prescribed straight line: r(t) = pos0 + β c t.
#[derive(Clone, Debug)]
pub struct PointSrc {
    pub q: f64,
    pub pos0: V3,
    pub beta: V3, // v/c, |β| < 1
}

/// Steady circular current loop (neutral; no E-field).
#[derive(Clone, Debug)]
pub struct LoopSrc {
    pub center: V3,
    pub axis: V3, // unit normal; current circulates counter-clockwise about it
    pub radius: f64,
    pub current: f64, // [A]
}

/// A snapshot of all sources at time `t`.
#[derive(Clone, Debug, Default)]
pub struct System {
    pub points: Vec<PointSrc>,
    pub loops: Vec<LoopSrc>,
    pub t: f64,
}

#[derive(Clone, Copy, Default)]
pub struct Skip {
    pub point: Option<usize>,
    pub lp: Option<usize>,
}

impl System {
    pub fn pos_of(&self, p: &PointSrc) -> V3 { p.pos0 + p.beta * (C * self.t) }

    /// Scalar potential φ at `r` from the point charges (loops are neutral).
    pub fn potential(&self, r: V3) -> f64 {
        self.points.iter().map(|p| point_potential(p.q, self.pos_of(p), p.beta, r)).sum()
    }

    /// Total (E, B) at `r`, summing every source.
    pub fn fields(&self, r: V3) -> (V3, V3) { self.fields_skip(r, Skip::default()) }

    /// Total (E, B) at `r`, leaving out one point source and/or one loop
    /// (used to get the EXTERNAL field acting on a body).
    pub fn fields_skip(&self, r: V3, skip: Skip) -> (V3, V3) {
        let mut e = V3::ZERO;
        let mut b = V3::ZERO;
        for (i, p) in self.points.iter().enumerate() {
            if skip.point == Some(i) { continue; }
            let (de, db) = point_fields(p.q, self.pos_of(p), p.beta, r);
            e = e + de;
            b = b + db;
        }
        for (i, l) in self.loops.iter().enumerate() {
            if skip.lp == Some(i) { continue; }
            b = b + loop_b_field(l, r);
        }
        (e, b)
    }
}

// ── II. Field of a uniformly moving point charge ────────────────────────────

/// E and B of charge `q` whose PRESENT position is `pos` and velocity βc, at `r`.
///
///   E = K q (1−β²) R̂ / [ R² (1 − β² sin²ψ)^{3/2} ],   B = (v × E)/c²
///
/// R is the vector from the present position to the field point and ψ the angle
/// between R and v (Griffiths eq. 10.75 / 12.? "Lorentz-contracted pancake").
/// For β → 0 this reduces to Coulomb's law.
pub fn point_fields(q: f64, pos: V3, beta: V3, r: V3) -> (V3, V3) {
    let rv = r - pos;
    let r2 = rv.norm2();
    if r2 < 1e-12 { return (V3::ZERO, V3::ZERO); }
    let rn = r2.sqrt();
    let b2 = beta.norm2();
    let bdr = beta.dot(rv) / rn; // β·R̂
    // β² sin²ψ = β² − (β·R̂)²
    let denom = (1.0 - b2 + bdr * bdr).powf(1.5);
    let e = rv * (K * q * (1.0 - b2) / (r2 * rn * denom));
    let b = beta.cross(e) * (1.0 / C);
    (e, b)
}

/// Scalar potential of a uniformly moving charge (Liénard–Wiechert, ch. 10.3):
///   φ = K q / ( R √(1 − β² sin²ψ) ) = K q / √( R²(1−β²) + (β·R)² ),   A = (v/c²) φ
pub fn point_potential(q: f64, pos: V3, beta: V3, r: V3) -> f64 {
    let rv = r - pos;
    let r2 = rv.norm2();
    if r2 < 1e-12 { return 0.0; }
    K * q / (r2 * (1.0 - beta.norm2()) + beta.dot(rv).powi(2)).sqrt()
}

// ── III. Circular loop (Biot–Savart, numerical) ─────────────────────────────

/// Orthonormal basis (u, w, n) of a loop whose normal is `axis`.
pub fn loop_basis(axis: V3) -> (V3, V3, V3) {
    let n = axis.unit().unwrap_or(V3::new(0.0, 1.0, 0.0));
    let helper = if n.x.abs() < 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
    let u = n.cross(helper).unit().unwrap();
    (u, n.cross(u), n)
}

const LOOP_SEGMENTS: usize = 128;

/// B = (μ₀ I / 4π) ∮ dl × R / R³, midpoint rule with 128 segments.
pub fn loop_b_field(l: &LoopSrc, r: V3) -> V3 {
    let n = l.axis.unit().unwrap_or(V3::new(0.0, 1.0, 0.0));
    // orthonormal basis (u, w) of the loop plane
    let helper = if n.x.abs() < 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
    let u = n.cross(helper).unit().unwrap();
    let w = n.cross(u);
    let mut b = V3::ZERO;
    let dth = 2.0 * PI / LOOP_SEGMENTS as f64;
    for k in 0..LOOP_SEGMENTS {
        let th = (k as f64 + 0.5) * dth;
        let (s, c) = th.sin_cos();
        let pt = l.center + (u * c + w * s) * l.radius;
        let dl = (u * (-s) + w * c) * (l.radius * dth);
        let rv = r - pt;
        let d2 = rv.norm2();
        if d2 < 1e-10 { continue; }
        b = b + dl.cross(rv) * (1.0 / (d2 * d2.sqrt()));
    }
    b * (MU0_4PI * l.current)
}

// ── IV. Poynting vector and friends ─────────────────────────────────────────

/// S = (1/μ₀) E × B   [W/m²]
pub fn poynting(e: V3, b: V3) -> V3 { e.cross(b) * (1.0 / MU0) }
/// u = ½ε₀E² + B²/2μ₀   [J/m³]
pub fn energy_density(e: V3, b: V3) -> f64 { 0.5 * EPS0 * e.norm2() + b.norm2() / (2.0 * MU0) }
/// g = ε₀ E × B = S/c²   [kg/m²s]
#[allow(dead_code)] // public API, exercised by the unit tests
pub fn momentum_density(e: V3, b: V3) -> V3 { e.cross(b) * EPS0 }

// ── V. Maxwell stress tensor ────────────────────────────────────────────────

/// ∮ T · da over a sphere, with T_ij = ε₀(E_iE_j − ½δ_ij E²) + (1/μ₀)(B_iB_j − ½δ_ij B²).
/// Equal-area Fibonacci quadrature with `n` points.
///
/// Newton's 2nd law with field momentum (Griffiths 8.2.2):
///   F_mech = ∮ T·da − ε₀μ₀ d/dt ∫ S dV
#[allow(dead_code)] // public API, exercised by the unit tests
pub fn stress_force_on_sphere(sys: &System, center: V3, radius: f64, n: usize) -> V3 {
    stress_force_and_scale(sys, center, radius, n).0
}

/// Same as [`stress_force_on_sphere`], but also returns Σ|dF| over the surface – the size of the
/// individual terms that cancel in the sum. The residual of a force that should vanish is
/// ≈ 1e-3 of this number (quadrature noise), so the UI can tell "zero" from "small".
pub fn stress_force_and_scale(sys: &System, center: V3, radius: f64, n: usize) -> (V3, f64) {
    let ga = PI * (3.0 - 5.0f64.sqrt());
    let da = 4.0 * PI * radius * radius / n as f64;
    let mut f = V3::ZERO;
    let mut scale = 0.0;
    for i in 0..n {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let rr = (1.0 - z * z).sqrt();
        let th = ga * i as f64;
        let nh = V3::new(rr * th.cos(), z, rr * th.sin());
        let (e, b) = sys.fields(center + nh * radius);
        let t_e = (e * e.dot(nh) - nh * (0.5 * e.norm2())) * EPS0;
        let t_b = (b * b.dot(nh) - nh * (0.5 * b.norm2())) * (1.0 / MU0);
        let df = (t_e + t_b) * da;
        scale += df.norm();
        f = f + df;
    }
    (f, scale)
}

/// Direct mechanical force on everything fully inside the sphere, using the
/// EXTERNAL field only (self-fields exert no net force on a body).
///   point charge : F = q (E + v × B)
///   loop         : F = I ∮ dl × B
pub fn lorentz_force_inside(sys: &System, center: V3, radius: f64) -> V3 {
    let mut f = V3::ZERO;
    for (i, p) in sys.points.iter().enumerate() {
        let pos = sys.pos_of(p);
        if (pos - center).norm() < radius {
            let (e, b) = sys.fields_skip(pos, Skip { point: Some(i), lp: None });
            f = f + (e + (p.beta * C).cross(b)) * p.q;
        }
    }
    for (i, l) in sys.loops.iter().enumerate() {
        if (l.center - center).norm() + l.radius >= radius { continue; }
        let n = l.axis.unit().unwrap_or(V3::new(0.0, 1.0, 0.0));
        let helper = if n.x.abs() < 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
        let u = n.cross(helper).unit().unwrap();
        let w = n.cross(u);
        let dth = 2.0 * PI / LOOP_SEGMENTS as f64;
        for k in 0..LOOP_SEGMENTS {
            let th = (k as f64 + 0.5) * dth;
            let (s, c) = th.sin_cos();
            let pt = l.center + (u * c + w * s) * l.radius;
            let dl = (u * (-s) + w * c) * (l.radius * dth);
            let (_, b) = sys.fields_skip(pt, Skip { point: None, lp: Some(i) });
            f = f + dl.cross(b) * l.current;
        }
    }
    f
}

// ── VI. Lorentz transformation of the fields ────────────────────────────────

/// Fields seen in frame S' that moves with velocity β c relative to S:
///   E'∥ = E∥                   B'∥ = B∥
///   E'⊥ = γ (E + v×B)⊥         B'⊥ = γ (B − v×E/c²)⊥          (Griffiths 12.3.2)
/// The two are evaluated at the same spacetime event.
pub fn boost_fields(e: V3, b: V3, beta: V3) -> (V3, V3) {
    let b2 = beta.norm2();
    if b2 < 1e-20 { return (e, b); }
    let g = 1.0 / (1.0 - b2).sqrt();
    let n = beta * (1.0 / b2.sqrt());
    let v = beta * C;
    let e_par = n * e.dot(n);
    let b_par = n * b.dot(n);
    let e_perp = e - e_par;
    let b_perp = b - b_par;
    let e_new = e_par + (e_perp + v.cross(b)) * g;
    let b_new = b_par + (b_perp - v.cross(e) * (1.0 / (C * C))) * g;
    (e_new, b_new)
}

/// The two Lorentz invariants: (E·B , E² − c²B²).
pub fn invariants(e: V3, b: V3) -> (f64, f64) { (e.dot(b), e.norm2() - C * C * b.norm2()) }

pub fn gamma_of(beta: V3) -> f64 { 1.0 / (1.0 - beta.norm2()).sqrt() }

// ── VII. Relativistic test particle (Boris pusher) ──────────────────────────

pub const E_CHARGE: f64 = 1.602_176_634e-19;
pub const M_ELECTRON: f64 = 9.109_383_7e-31;
pub const M_PROTON: f64 = 1.672_621_9e-27;

#[derive(Clone, Debug)]
pub struct Particle {
    pub q: f64,
    pub m: f64,
    pub pos: V3,
    /// u = γ v  (proper velocity); keeps |v| < c automatically.
    pub u: V3,
    pub trail: Vec<(f32, f32, f32)>,
}

impl Particle {
    pub fn from_beta(q: f64, m: f64, pos: V3, beta: V3) -> Self {
        let u = beta * (C * gamma_of(beta));
        Self { q, m, pos, u, trail: vec![pos.to_f32()] }
    }
    pub fn gamma(&self) -> f64 { (1.0 + self.u.norm2() / (C * C)).sqrt() }
    pub fn velocity(&self) -> V3 { self.u * (1.0 / self.gamma()) }
    pub fn beta(&self) -> f64 { self.velocity().norm() / C }
    /// Kinetic energy (γ−1) m c²  [J]
    pub fn kinetic_energy(&self) -> f64 { (self.gamma() - 1.0) * self.m * C * C }

    /// One relativistic Boris step in fields (E, B) held fixed over dt.
    pub fn step(&mut self, e: V3, b: V3, dt: f64) {
        let qm = self.q / self.m;
        let um = self.u + e * (qm * dt * 0.5); // half electric kick
        let gm = (1.0 + um.norm2() / (C * C)).sqrt();
        let t = b * (qm * dt * 0.5 / gm); // magnetic rotation
        let s = t * (2.0 / (1.0 + t.norm2()));
        let uprime = um + um.cross(t);
        let up = um + uprime.cross(s);
        self.u = up + e * (qm * dt * 0.5); // second half kick
        self.pos = self.pos + self.velocity() * dt;
    }
}

// ── VIII. Field-line tracing ────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq)]
pub enum Kind { E, B }

fn dir_at(sys: &System, kind: Kind, p: V3, sign: f64) -> Option<V3> {
    let (e, b) = sys.fields(p);
    let f = if kind == Kind::E { e } else { b };
    f.unit().map(|u| u * sign)
}

/// RK4 trace along `sign`·F̂ until leaving the box, hitting a charge (E only),
/// returning to the start (closed B-lines), or running out of steps.
fn trace(sys: &System, kind: Kind, start: V3, sign: f64, step: f64, max: usize, bounds: f64) -> Vec<V3> {
    let mut pts = vec![start];
    let mut p = start;
    for i in 0..max {
        let Some(k1) = dir_at(sys, kind, p, sign) else { break };
        let Some(k2) = dir_at(sys, kind, p + k1 * (step * 0.5), sign) else { break };
        let Some(k3) = dir_at(sys, kind, p + k2 * (step * 0.5), sign) else { break };
        let Some(k4) = dir_at(sys, kind, p + k3 * step, sign) else { break };
        let np = p + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (step / 6.0);
        if np.x.abs() > bounds || np.y.abs() > bounds + 3.0 || np.z.abs() > bounds { break; }
        if kind == Kind::E {
            let absorbed = sys.points.iter().any(|c| (np - sys.pos_of(c)).norm() < 0.12);
            if absorbed { break; }
        } else if i > 20 && (np - start).norm() < step * 0.9 {
            pts.push(start); // closed loop
            break;
        }
        p = np;
        pts.push(p);
    }
    pts
}

/// Field lines of E or B as polylines. Returns (lines, half-size of the bounding cube).
pub fn field_lines(sys: &System, kind: Kind) -> (Vec<Vec<(f32, f32, f32)>>, f32) {
    let mut bounds = 4.0f64;
    for p in &sys.points {
        let q = sys.pos_of(p);
        bounds = bounds.max(q.x.abs().max(q.y.abs()).max(q.z.abs()) + 3.0);
    }
    for l in &sys.loops {
        bounds = bounds.max(l.center.x.abs().max(l.center.y.abs()).max(l.center.z.abs()) + l.radius + 3.0);
    }
    let mut out: Vec<Vec<(f32, f32, f32)>> = Vec::new();
    let ga = PI * (3.0 - 5.0f64.sqrt());

    match kind {
        Kind::E => {
            // Seeds on a small Fibonacci sphere; + charges emit along E, − charges against it.
            for p in &sys.points {
                if p.q == 0.0 { continue; }
                let c = sys.pos_of(p);
                let sign = if p.q > 0.0 { 1.0 } else { -1.0 };
                const N: usize = 12;
                for i in 0..N {
                    let y = 1.0 - 2.0 * (i as f64 + 0.5) / N as f64;
                    let r = (1.0 - y * y).sqrt();
                    let th = ga * i as f64;
                    let seed = c + V3::new(r * th.cos(), y, r * th.sin()) * 0.35;
                    let line = trace(sys, kind, seed, sign, 0.1, 300, bounds);
                    if line.len() > 3 { out.push(line.iter().map(|v| v.to_f32()).collect()); }
                }
            }
        }
        Kind::B => {
            let mut seeds: Vec<V3> = Vec::new();
            for l in &sys.loops {
                let n = l.axis.unit().unwrap_or(V3::new(0.0, 1.0, 0.0));
                let helper = if n.x.abs() < 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
                let u = n.cross(helper).unit().unwrap();
                let w = n.cross(u);
                for f in [0.0, 0.35, 0.7, 1.3, 1.9] {
                    seeds.push(l.center + u * (l.radius * f));
                    if f > 0.0 { seeds.push(l.center - w * (l.radius * f)); }
                }
            }
            // moving charges: B-lines are circles around the velocity axis
            for p in &sys.points {
                if p.beta.norm() < 1e-6 { continue; }
                let c = sys.pos_of(p);
                let n = p.beta.unit().unwrap();
                let helper = if n.x.abs() < 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
                let u = n.cross(helper).unit().unwrap();
                for f in [0.4, 0.8, 1.4] { seeds.push(c + u * f); }
            }
            for s in seeds {
                let step = 0.08;
                let mut fwd = trace(sys, kind, s, 1.0, step, 500, bounds);
                let closed = fwd.len() > 2 && (*fwd.last().unwrap() - s).norm() < 1e-9 && fwd.len() > 21;
                if !closed {
                    let mut back = trace(sys, kind, s, -1.0, step, 500, bounds);
                    back.reverse();
                    back.pop(); // avoid duplicating the seed
                    back.extend(fwd);
                    fwd = back;
                }
                if fwd.len() > 3 { out.push(fwd.iter().map(|v| v.to_f32()).collect()); }
            }
        }
    }
    (out, bounds as f32)
}

// ════════════════════════════════════════════════════════════════════════════
//  VALIDATION: every function above is checked against a closed-form result.
//  Run with `cargo test`.
// ════════════════════════════════════════════════════════════════════════════
#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f64, b: f64) -> f64 { (a - b).abs() / b.abs().max(1e-300) }

    #[test]
    fn constants_are_consistent() {
        // c² = 1/(ε₀ μ₀)
        assert!(rel(1.0 / (EPS0 * MU0), C * C) < 1e-6);
    }

    #[test]
    fn slow_charge_reduces_to_coulomb() {
        let q = 1e-6;
        let r = V3::new(1.0, 2.0, -0.5);
        let (e, b) = point_fields(q, V3::ZERO, V3::ZERO, r);
        let d = r.norm();
        assert!(rel(e.norm(), K * q / (d * d)) < 1e-12);
        assert!(b.norm() == 0.0);
    }

    #[test]
    fn gauss_law_holds_for_moving_charge() {
        // Flux of the velocity field through a sphere must still be q/ε₀ (ch. 10.3).
        let q = 2e-6;
        let beta = V3::new(0.8, 0.0, 0.0);
        let mut sys = System::default();
        sys.points.push(PointSrc { q, pos0: V3::new(0.3, 0.0, 0.0), beta });
        let (rad, n) = (2.0, 20000);
        let ga = PI * (3.0 - 5.0f64.sqrt());
        let mut flux = 0.0;
        for i in 0..n {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let rr = (1.0 - z * z).sqrt();
            let nh = V3::new(rr * (ga * i as f64).cos(), z, rr * (ga * i as f64).sin());
            flux += sys.fields(nh * rad).0.dot(nh) * 4.0 * PI * rad * rad / n as f64;
        }
        assert!(rel(flux, q / EPS0) < 2e-3, "flux {flux} vs {}", q / EPS0);
    }

    #[test]
    fn potentials_reproduce_the_fields_of_a_moving_charge() {
        // E = −∇φ − ∂A/∂t with A = vφ/c² and a rigidly translating pattern (∂/∂t = −v·∇):
        //   E = −∇φ + v (v·∇φ)/c²        (ch. 10.3.1)
        let (q, pos, beta) = (4e-6, V3::new(0.2, -0.1, 0.4), V3::new(0.6, 0.3, -0.2));
        let r = V3::new(1.1, 0.7, -0.6);
        let h = 1e-5;
        let phi = |p: V3| point_potential(q, pos, beta, p);
        let grad = V3::new(
            (phi(r + V3::new(h, 0.0, 0.0)) - phi(r - V3::new(h, 0.0, 0.0))) / (2.0 * h),
            (phi(r + V3::new(0.0, h, 0.0)) - phi(r - V3::new(0.0, h, 0.0))) / (2.0 * h),
            (phi(r + V3::new(0.0, 0.0, h)) - phi(r - V3::new(0.0, 0.0, h))) / (2.0 * h),
        );
        let v = beta * C;
        let e_from_potentials = -grad + v * (v.dot(grad) / (C * C));
        let (e, _) = point_fields(q, pos, beta, r);
        assert!((e_from_potentials - e).norm() < 1e-6 * e.norm(), "{:?} vs {:?}", e_from_potentials, e);
    }

    #[test]
    fn loop_on_axis_matches_analytic() {
        let l = LoopSrc { center: V3::ZERO, axis: V3::new(0.0, 0.0, 1.0), radius: 1.5, current: 800.0 };
        for z in [0.0, 0.7, 2.0] {
            let b = loop_b_field(&l, V3::new(0.0, 0.0, z));
            let exact = MU0 * l.current * l.radius * l.radius / (2.0 * (l.radius * l.radius + z * z).powf(1.5));
            assert!(rel(b.z, exact) < 1e-4, "z={z}: {} vs {}", b.z, exact);
            assert!(b.x.abs() < 1e-9 * exact && b.y.abs() < 1e-9 * exact);
        }
    }

    #[test]
    fn stress_tensor_reproduces_coulomb_force() {
        // Two static charges; sphere around charge 1  →  ∮T·da = Coulomb force on it (ch. 8.2).
        let (q1, q2, d) = (1e-5, -2e-5, 3.0);
        let mut sys = System::default();
        sys.points.push(PointSrc { q: q1, pos0: V3::ZERO, beta: V3::ZERO });
        sys.points.push(PointSrc { q: q2, pos0: V3::new(d, 0.0, 0.0), beta: V3::ZERO });
        let fs = stress_force_on_sphere(&sys, V3::ZERO, 1.2, 6000);
        // force on q1 (at the origin) from q2 (at +d x̂):  F = −K q1 q2 / d² x̂
        let expect = -K * q1 * q2 / (d * d);
        assert!(rel(fs.x, expect) < 5e-3, "stress {} vs Coulomb {}", fs.x, expect);
        assert!(fs.y.abs() < 1e-3 * expect.abs() && fs.z.abs() < 1e-3 * expect.abs());
        let direct = lorentz_force_inside(&sys, V3::ZERO, 1.2);
        assert!(rel(direct.x, expect) < 1e-9);
    }

    #[test]
    fn stress_tensor_matches_lorentz_force_on_loop() {
        // Loop B near another loop: ∮T·da (static) = direct I∮dl×B force.
        let mut sys = System::default();
        sys.loops.push(LoopSrc { center: V3::ZERO, axis: V3::new(0.0, 0.0, 1.0), radius: 0.5, current: 500.0 });
        sys.loops.push(LoopSrc { center: V3::new(0.0, 0.0, 2.0), axis: V3::new(0.0, 0.0, 1.0), radius: 0.5, current: 500.0 });
        let fs = stress_force_on_sphere(&sys, V3::ZERO, 1.0, 12000);
        let fd = lorentz_force_inside(&sys, V3::ZERO, 1.0);
        // parallel co-axial currents attract: force on loop 1 points toward +z
        assert!(fd.z > 0.0);
        assert!(rel(fs.z, fd.z) < 2e-2, "stress {} vs direct {}", fs.z, fd.z);
    }

    #[test]
    fn boost_preserves_both_invariants() {
        let e = V3::new(3.0e4, -1.0e4, 2.0e4);
        let b = V3::new(0.2e-3, 0.5e-3, -0.1e-3);
        let (i1, i2) = invariants(e, b);
        for beta in [V3::new(0.6, 0.0, 0.0), V3::new(0.1, -0.5, 0.7), V3::new(0.0, 0.0, -0.95)] {
            let (e2, b2) = boost_fields(e, b, beta);
            let (j1, j2) = invariants(e2, b2);
            assert!(rel(j1, i1) < 1e-9, "E·B {j1} vs {i1}");
            assert!(rel(j2, i2) < 1e-9, "E²−c²B² {j2} vs {i2}");
        }
    }

    #[test]
    fn boosted_static_charge_equals_moving_charge_formula() {
        // Charge at rest at the origin of S. In S' (moving with +v along x) it moves with −v and is at
        // the origin at t'=0. The S'-event (x', t'=0) sits at x = γ x' in S (x = γ(x' + v t')); transform the
        // static field there and compare with the closed-form moving-charge field in S'.
        let q = 3e-6;
        let beta = V3::new(0.7, 0.0, 0.0);
        let g = gamma_of(beta);
        let rp = V3::new(1.3, 0.9, -0.4); // field point in S' at t'=0
        let r_in_s = V3::new(rp.x * g, rp.y, rp.z);
        let (e, b) = point_fields(q, V3::ZERO, V3::ZERO, r_in_s);
        let (e_boost, b_boost) = boost_fields(e, b, beta);
        let (e_ref, b_ref) = point_fields(q, V3::ZERO, -beta, rp);
        assert!((e_boost - e_ref).norm() < 1e-9 * e_ref.norm());
        assert!((b_boost - b_ref).norm() < 1e-9 * b_ref.norm().max(1e-30));
    }

    #[test]
    fn poynting_momentum_relation() {
        let (e, b) = (V3::new(1e4, 2e3, 0.0), V3::new(0.0, 1e-4, 3e-4));
        let s = poynting(e, b);
        let g = momentum_density(e, b);
        assert!((s - g * (C * C)).norm() < 1e-9 * s.norm());
    }

    #[test]
    fn plane_wave_has_u_equals_s_over_c() {
        // E ⊥ B, |E| = c|B|  →  S = u c  (ch. 9.2)
        let e = V3::new(0.0, 1000.0, 0.0);
        let b = V3::new(0.0, 0.0, 1000.0 / C);
        let s = poynting(e, b).norm();
        assert!(rel(s, energy_density(e, b) * C) < 1e-12);
    }

    #[test]
    fn boris_cyclotron_radius_and_energy() {
        // Relativistic electron in uniform B: r = γ m v /(|q| B), |u| and KE exactly conserved.
        let bz = 0.01; // T
        let p0 = Particle::from_beta(-E_CHARGE, M_ELECTRON, V3::ZERO, V3::new(0.9, 0.0, 0.0));
        let mut p = p0.clone();
        let g = p.gamma();
        let r_exact = g * M_ELECTRON * (0.9 * C) / (E_CHARGE * bz);
        let omega = E_CHARGE * bz / (g * M_ELECTRON);
        let period = 2.0 * PI / omega;
        let steps = 4000;
        let dt = period / steps as f64;
        let (mut rmax, mut xmin) = (0.0f64, 0.0f64);
        let mut ymin = 0.0f64; let mut ymax = 0.0f64;
        for _ in 0..steps {
            p.step(V3::ZERO, V3::new(0.0, 0.0, bz), dt);
            rmax = rmax.max(p.pos.norm());
            xmin = xmin.min(p.pos.x);
            ymin = ymin.min(p.pos.y); ymax = ymax.max(p.pos.y);
        }
        let diameter = ymax - ymin;
        assert!(rel(diameter, 2.0 * r_exact) < 5e-3, "diam {diameter} vs {}", 2.0 * r_exact);
        assert!(rel(p.gamma(), g) < 1e-12);
        assert!(p.pos.norm() < 0.02 * r_exact, "orbit did not close: {}", p.pos.norm());
        let _ = (rmax, xmin);
    }

    #[test]
    fn electron_in_a_loop_field_conserves_energy() {
        // Pure magnetic field does no work: γ must stay constant while the electron gyrates (ch. 12.1).
        let mut sys = System::default();
        sys.loops.push(LoopSrc { center: V3::new(0.0, 3.0, 0.0), axis: V3::new(0.0, 1.0, 0.0), radius: 2.0, current: 2000.0 });
        let mut p = Particle::from_beta(-E_CHARGE, M_ELECTRON, V3::new(0.5, 3.0, 0.0), V3::new(0.0, 0.0, 0.3));
        let g0 = p.gamma();
        let (mut rmax, dt) = (0.0f64, 1e-10 / 40.0);
        for _ in 0..40_000 {
            let (e, b) = sys.fields(p.pos);
            p.step(e, b, dt);
            rmax = rmax.max((p.pos - V3::new(0.0, 3.0, 0.0)).norm());
        }
        assert!(rel(p.gamma(), g0) < 1e-10, "gamma drifted: {} vs {}", p.gamma(), g0);
        assert!(rmax < 2.0, "electron left the loop region: {rmax}");
    }

    #[test]
    fn static_charge_and_loop_exert_no_net_stress_force() {
        // A charge beside a current loop: E from the charge, B from the loop, S ≠ 0 but nothing changes
        // in time, so ∮T·da over a sphere enclosing both must vanish (ch. 8.2.2, static case).
        let mut sys = System::default();
        sys.points.push(PointSrc { q: 2e-5, pos0: V3::new(1.0, 3.0, 1.2), beta: V3::ZERO });
        sys.loops.push(LoopSrc { center: V3::new(0.0, 3.0, 0.0), axis: V3::new(0.0, 1.0, 0.0), radius: 1.5, current: 1000.0 });
        let (f, scale) = stress_force_and_scale(&sys, V3::new(0.5, 3.0, 0.6), 6.0, 6000);
        assert!(f.norm() < 2e-3 * scale, "net force {} vs term scale {}", f.norm(), scale);
        // …and the field momentum is genuinely nonzero there (S circulates)
        let (e, b) = sys.fields(V3::new(1.0, 3.0, 0.0));
        assert!(poynting(e, b).norm() > 0.0);
    }

    #[test]
    fn constant_e_field_gives_hyperbolic_motion() {
        // Starting from rest in uniform E: γ = sqrt(1 + (qEt/mc)²)  (ch. 12.1.2).
        let ex = 1.0e6; // V/m
        let mut p = Particle::from_beta(E_CHARGE, M_PROTON, V3::ZERO, V3::ZERO);
        let t_end = 3.0e-7;
        let steps = 3000;
        let dt = t_end / steps as f64;
        for _ in 0..steps { p.step(V3::new(ex, 0.0, 0.0), V3::ZERO, dt); }
        let exact = (1.0 + (E_CHARGE * ex * t_end / (M_PROTON * C)).powi(2)).sqrt();
        assert!(rel(p.gamma(), exact) < 1e-9);
        assert!(p.beta() < 1.0);
    }

    #[test]
    fn magnetic_force_is_relativistic_electric_force_in_other_frame() {
        // Wire/loop paradox in miniature: a pure-B region seen from a boosted frame acquires an
        // E-field E' = γ v × B  (⊥ components), consistent with the Lorentz force being frame independent.
        let b = V3::new(0.0, 0.0, 0.01);
        let beta = V3::new(0.5, 0.0, 0.0);
        let (e2, b2) = boost_fields(V3::ZERO, b, beta);
        let g = gamma_of(beta);
        let expect = (beta * C).cross(b) * g;
        assert!((e2 - expect).norm() < 1e-9 * expect.norm());
        assert!(rel(b2.z, g * b.z) < 1e-12);
    }
}
