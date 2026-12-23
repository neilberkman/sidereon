//! Analytical SGP4 window bounds for provably lossless catalog screening.
//!
//! Every margin in this module is derived directly from the equations of
//! Vallado's SGP4/SDP4 propagator in [`crate::astro::sgp4::vallado`]:
//!
//! - **Drag and secular gravity**: exact polynomial enclosures of `tempa(t)`,
//!   `tempe(t)`, `templ(t)`, `nodem(t)`, `delomg(t)` and `delm(t)` over the
//!   padded window `[t_lo, t_hi]` in minutes since TLE epoch.
//! - **Deep-space lunisolar secular and periodic terms (`dsinit` / `dpper`)**:
//!   exact linear envelopes for `(dedt, didt, dmdt, dnodt, domdt)` and exact
//!   amplitude + local-Lipschitz enclosures of the solar and lunar harmonic
//!   combinations `(pe, pinc, pl, pgh, ph)` and their first and second time
//!   derivatives.
//! - **Deep-space resonance (`dspace`, 12 h and 24 h)**: stepping the exact
//!   720-minute Euler-Maclaurin recurrence over the segments intersecting the
//!   window yields exact piecewise-quadratic bounds on `nm(t)` and `xl(t)`.
//! - **Long-period J3 and short-period J2 terms**: exact bounds on the
//!   equinoctial shift `aynl - ep*sin(argpp) = aycof / (am * (1 - ep^2))`, the
//!   mean-longitude shift `xlcof * axnl / (am * (1 - ep^2))`, and the
//!   short-period updates to `(mrt, su, xnode, xinc)` together with their
//!   first and second time derivatives via second-order upper-bound jet
//!   arithmetic ([`Jet2`]).
//! - **Discontinuities and non-bounds**: near-equatorial Lyddane orbits,
//!   satellites crossing the `0.2` rad Lyddane threshold, orbits with extreme
//!   eccentricity (`el >= 0.95`), retrograde equatorial inclinations near
//!   `pi`, extreme epochs, or excessive resonance steps either add an explicit
//!   discontinuity jump bound or mark the affected filter stage unbounded so
//!   the satellite skips that filter and is never dropped.

use crate::astro::sgp4::vallado::ElsetRec;
use crate::astro::sgp4::{JulianDate, Satellite};
use crate::constants::{SECONDS_PER_DAY, SECONDS_PER_MINUTE};
use core::f64::consts::{PI, TAU};

const MINUTES_PER_DAY: f64 = SECONDS_PER_DAY / SECONDS_PER_MINUTE;
const MAX_ABS_TSINCE_MINUTES: f64 = 1.0e8;
const MAX_RESONANCE_STEPS: usize = 2_000;
const MAX_BOUNDED_EL: f64 = 0.95;
const MIN_BOUNDED_TEMPA: f64 = 0.05;
const MAX_BOUNDED_TEMPA: f64 = 100.0;
const MIN_BOUNDED_AM_RE: f64 = 0.5;
const MAX_BOUNDED_AM_RE: f64 = 1_000.0;
const MIN_BOUNDED_PL_RE: f64 = 0.5;
const LYDDANE_INCL_RAD: f64 = 0.2;
const RPTIM_RAD_PER_MIN: f64 = 4.375_269_088_011_3e-3;

// `dpper` constants from `vallado.rs`.
const ZNS: f64 = 1.194_59e-5;
const ZES: f64 = 0.016_75;
const ZNL: f64 = 1.583_521_8e-4;
const ZEL: f64 = 0.054_90;

// `dspace` constants from `vallado.rs`.
const FASX2: f64 = 0.131_309_08;
const FASX4: f64 = 2.884_319_8;
const FASX6: f64 = 0.374_480_87;
const G22: f64 = 5.768_639_6;
const G32: f64 = 0.952_408_98;
const G44: f64 = 1.801_499_8;
const G52: f64 = 1.050_833_0;
const G54: f64 = 4.410_889_8;
const STEPP: f64 = 720.0;
const STEPN: f64 = -720.0;
const STEP2: f64 = 259_200.0;

/// Non-negative upper bounds on `(|f|, |f'|, |f''|)` over a time interval.
///
/// Operations preserve soundness by the triangle inequality, the product rule,
/// and submultiplicativity of the Euclidean / spectral 2-norm.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Jet2 {
    pub(crate) val: f64,
    pub(crate) d1: f64,
    pub(crate) d2: f64,
}

impl Jet2 {
    pub(crate) const fn constant(val: f64) -> Self {
        Self {
            val: val.abs(),
            d1: 0.0,
            d2: 0.0,
        }
    }

    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            val: self.val + other.val,
            d1: self.d1 + other.d1,
            d2: self.d2 + other.d2,
        }
    }

    pub(crate) fn scale(self, factor: f64) -> Self {
        let f = factor.abs();
        Self {
            val: self.val * f,
            d1: self.d1 * f,
            d2: self.d2 * f,
        }
    }

    pub(crate) fn mul(self, other: Self) -> Self {
        Self {
            val: self.val * other.val,
            d1: self.d1 * other.val + self.val * other.d1,
            d2: self.d2 * other.val + 2.0 * self.d1 * other.d1 + self.val * other.d2,
        }
    }

    /// Upper bounds on `(1/x, |(1/x)'|, |(1/x)''|)` when `x(t) >= x_min > 0`.
    pub(crate) fn inv_pos(x_min: f64, x_d1: f64, x_d2: f64) -> Self {
        let inv = 1.0 / x_min;
        let inv2 = inv * inv;
        let inv3 = inv2 * inv;
        Self {
            val: inv,
            d1: x_d1 * inv2,
            d2: x_d2 * inv2 + 2.0 * x_d1 * x_d1 * inv3,
        }
    }

    /// Upper bounds on `(|sqrt(x)|, |(sqrt(x))'|, |(sqrt(x))''|)` when `0 < x_min <= x <= x_max`.
    pub(crate) fn sqrt_pos(x_min: f64, x_max: f64, x_d1: f64, x_d2: f64) -> Self {
        let s_min = x_min.sqrt();
        let s_max = x_max.sqrt();
        let d1 = 0.5 * x_d1 / s_min;
        let d2 = 0.5 * x_d2 / s_min + 0.25 * x_d1 * x_d1 / (x_min * s_min);
        Self { val: s_max, d1, d2 }
    }

    /// Operator 2-norm bounds on `(||R(theta)||, ||R'(theta)||, ||R''(theta)||)`
    /// for a single-axis 3D rotation matrix.
    pub(crate) fn rot(theta_d1: f64, theta_d2: f64) -> Self {
        Self {
            val: 1.0,
            d1: theta_d1,
            d2: theta_d2 + theta_d1 * theta_d1,
        }
    }

    /// Operator 2-norm bounds on `(||R(phi) - I||, ||(R(phi) - I)'||, ||(R(phi) - I)''||)`.
    pub(crate) fn rot_minus_id(phi: Self) -> Self {
        Self {
            val: phi.val,
            d1: phi.d1,
            d2: phi.d2 + phi.d1 * phi.d1,
        }
    }

    /// Bounds on `(|sin(2u)|, |(sin 2u)'|, |(sin 2u)''|)` (identical for `cos(2u)`).
    pub(crate) fn trig_2u(u_d1: f64, u_d2: f64) -> Self {
        Self {
            val: 1.0,
            d1: 2.0 * u_d1,
            d2: 2.0 * u_d2 + 4.0 * u_d1 * u_d1,
        }
    }
}

/// Optional margin-scaling knobs used exclusively by margin-tightness tests.
/// Production calls always use [`MarginControls::EXACT`] (all scales `1.0`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MarginControls {
    pub(crate) radial_margin_scale: f64,
    pub(crate) plane_margin_scale: f64,
    pub(crate) time_margin_scale: f64,
    pub(crate) grid_motion_scale: f64,
    #[cfg(test)]
    pub(crate) skip_stage0b_decay_verify: bool,
}

impl MarginControls {
    pub(crate) const EXACT: Self = Self {
        radial_margin_scale: 1.0,
        plane_margin_scale: 1.0,
        time_margin_scale: 1.0,
        grid_motion_scale: 1.0,
        #[cfg(test)]
        skip_stage0b_decay_verify: false,
    };
}

/// Stage-1 radial shell and Stage-2/3/4 analytical bounds for one satellite over
/// one time window `[win_start, win_end]`.
#[derive(Debug, Clone)]
pub(crate) struct SatelliteWindowBounds {
    /// Whether `[r_min_km, r_max_km]` provably encloses `||r_SGP4(t)||` on the window.
    pub(crate) radial_valid: bool,
    /// Whether the unscaled analytical bounds rule out every in-window
    /// [`Satellite::propagate_jd_checked_decay`] failure across the padded
    /// window:
    /// - `mrt(t) > 1.0` (`exact_r_min_km > earth_r`),
    /// - `tempa(t) > 0.0` (already required by `tempa.min >= MIN_BOUNDED_TEMPA`),
    /// - `|cc1 * t| < 1.0` on the full drag branch (`isimp == 0`),
    /// - `am(t) > 1.0` (`am_min > 1.0 + am_fp_eps`), covering both
    ///   `mean_semi_major_axis_decayed_at` (near-Earth) and the post-kernel
    ///   `satrec.am < 1.0` rejection (all orbits), because high-inclination J2
    ///   short-period terms (`con41 < 0`) can lift `mrt(t)` above `1.0` even
    ///   when `am(t) < 1.0`,
    /// - eccentricity and deep-space bounds stay strictly inside Vallado's
    ///   error thresholds and no resonance step budget is active.
    pub(crate) propagation_safe: bool,
    pub(crate) r_min_km: f64,
    pub(crate) r_max_km: f64,

    /// Whether the reference plane normal `w_ref` and out-of-plane drift bounds hold.
    pub(crate) plane_valid: bool,
    /// Whether the node argument-of-latitude window `su_0 in [u_K - alpha_0, u_K + alpha_0]` holds.
    pub(crate) node_angle_valid: bool,
    pub(crate) w_ref: [f64; 3],
    pub(crate) p_ref: [f64; 3],
    pub(crate) q_ref: [f64; 3],
    /// Linear nodal precession rate at the window midpoint, rad/min.
    pub(crate) node_rate_rad_per_min: f64,
    /// Maximum deviation of `xnode(t)` from `node_ref + node_rate*(t - t_mid)`, rad.
    pub(crate) node_nonlin_rad: f64,
    /// Maximum deviation of `xinc(t)` from `inc_ref`, rad.
    pub(crate) delta_inc_rad: f64,
    /// `|sin(inc_ref)|` (`0.0` when `w_ref = [0, 0, 1]` for near-equatorial Lyddane).
    pub(crate) sin_inc_ref_abs: f64,
    /// Half-width of the window in minutes (`>= 0`).
    pub(crate) dt_half_min: f64,

    // Stage-2 polar-radius parameters near mutual nodes.
    pub(crate) pl_min_re: f64,
    pub(crate) pl_max_re: f64,
    pub(crate) ep_min: f64,
    pub(crate) ep_max: f64,
    pub(crate) el_min: f64,
    pub(crate) el_max: f64,
    pub(crate) argp_ref_rad: f64,
    pub(crate) delta_argp_rad: f64,
    pub(crate) delta_y_min: f64,
    pub(crate) delta_y_max: f64,
    pub(crate) f_sp_min: f64,
    pub(crate) f_sp_max: f64,
    pub(crate) dr_sp2_re: f64,
    pub(crate) delta_su_sp_rad: f64,
    pub(crate) earth_radius_km: f64,
    pub(crate) radial_fp_eps_km: f64,

    // Stage-3 Hoots time-window parameters.
    pub(crate) time_valid: bool,
    pub(crate) is_near_circular: bool,
    pub(crate) max_nu_minus_m_rad: f64,
    pub(crate) delta_phi_rad: f64,
    /// Linearized mean argument of latitude `L_lin(window_start)`, rad.
    pub(crate) l_start_rad: f64,
    /// Positive linear rate of `L(t) = mp(t) + argpp(t)`, rad/s.
    pub(crate) n_eff_rad_per_sec: f64,
    /// `1.0 / n_eff_rad_per_sec`, s/rad.
    pub(crate) inv_n_eff_sec_per_rad: f64,
    /// `TAU / n_eff_rad_per_sec`, s.
    pub(crate) period_sec: f64,
    /// Maximum deviation `|u_mean(t) - L_lin(t)|` over the padded window, rad.
    pub(crate) delta_l_rad: f64,

    // Stage-4 shared-grid motion bounds.
    pub(crate) grid_valid: bool,
    pub(crate) v_max_km_s: f64,
    pub(crate) c2_smooth: bool,
    pub(crate) a_max_km_s2: f64,
    /// Exact-evaluation discontinuity / solver tolerance slack, km.
    pub(crate) grid_jump_km: f64,
    /// Additional `[f32; 3]` storage quantization slack, km.
    pub(crate) f32_quant_km: f64,
}

impl SatelliteWindowBounds {
    fn unbounded() -> Self {
        Self {
            radial_valid: false,
            propagation_safe: false,
            r_min_km: 0.0,
            r_max_km: f64::INFINITY,
            plane_valid: false,
            node_angle_valid: false,
            w_ref: [0.0, 0.0, 1.0],
            p_ref: [1.0, 0.0, 0.0],
            q_ref: [0.0, 1.0, 0.0],
            node_rate_rad_per_min: 0.0,
            node_nonlin_rad: PI,
            delta_inc_rad: PI,
            sin_inc_ref_abs: 1.0,
            dt_half_min: 0.0,
            pl_min_re: 0.0,
            pl_max_re: f64::INFINITY,
            ep_min: 0.0,
            ep_max: 1.0,
            el_min: 0.0,
            el_max: 1.0,
            argp_ref_rad: 0.0,
            delta_argp_rad: PI,
            delta_y_min: 0.0,
            delta_y_max: 0.0,
            f_sp_min: 1.0,
            f_sp_max: 1.0,
            dr_sp2_re: 0.0,
            delta_su_sp_rad: 0.0,
            earth_radius_km: 6378.135,
            radial_fp_eps_km: 0.0,
            time_valid: false,
            is_near_circular: true,
            max_nu_minus_m_rad: PI,
            delta_phi_rad: PI,
            l_start_rad: 0.0,
            n_eff_rad_per_sec: 0.0,
            inv_n_eff_sec_per_rad: f64::INFINITY,
            period_sec: f64::INFINITY,
            delta_l_rad: PI,
            grid_valid: false,
            v_max_km_s: f64::INFINITY,
            c2_smooth: false,
            a_max_km_s2: f64::INFINITY,
            grid_jump_km: 0.0,
            f32_quant_km: 0.0,
        }
    }
}

/// Exact enclosure of a degree-<=5 polynomial `c0 + c1*t + ... + c5*t^5`
/// over `[t_mid - h, t_mid + h]`.
#[derive(Debug, Clone, Copy)]
struct PolyBounds {
    mid: f64,
    slope_mid: f64,
    min: f64,
    max: f64,
    /// Max `|P(t) - (mid + slope_mid*(t - t_mid))|` on `[t_mid - h, t_mid + h]`.
    nonlin: f64,
    d1_max: f64,
    d2_max: f64,
}

fn enclose_poly5(coeffs: [f64; 6], t_mid: f64, h: f64) -> PolyBounds {
    // Shift polynomial to u = t - t_mid via synthetic division (exact Taylor
    // coefficients at t_mid).
    let mut p = coeffs;
    for k in 0..6 {
        for j in (k..5).rev() {
            p[j] += p[j + 1] * t_mid;
        }
    }
    let h2 = h * h;
    let h3 = h2 * h;
    let h4 = h3 * h;
    let h5 = h4 * h;

    // Exact extrema of quadratic p0 + p1*u + p2*u^2 on [-h, h].
    let q_lo = p[0] - p[1] * h + p[2] * h2;
    let q_hi = p[0] + p[1] * h + p[2] * h2;
    let mut q_min = q_lo.min(q_hi);
    let mut q_max = q_lo.max(q_hi);
    if p[2] != 0.0 {
        let u_star = -p[1] / (2.0 * p[2]);
        if u_star.is_finite() && u_star.abs() < h {
            let q_v = p[0] + u_star * (p[1] + p[2] * u_star);
            q_min = q_min.min(q_v);
            q_max = q_max.max(q_v);
        }
    }

    let rem = p[3].abs() * h3 + p[4].abs() * h4 + p[5].abs() * h5;
    let scale = p[0].abs()
        + p[1].abs() * h
        + p[2].abs() * h2
        + p[3].abs() * h3
        + p[4].abs() * h4
        + p[5].abs() * h5;
    let fp_pad = 1.0e-12 * scale;

    let nonlin = p[2].abs() * h2 + rem + fp_pad;
    let d1_max = p[1].abs()
        + 2.0 * p[2].abs() * h
        + 3.0 * p[3].abs() * h2
        + 4.0 * p[4].abs() * h3
        + 5.0 * p[5].abs() * h4
        + 1.0e-12
            * (p[1].abs()
                + 2.0 * p[2].abs() * h
                + 3.0 * p[3].abs() * h2
                + 4.0 * p[4].abs() * h3
                + 5.0 * p[5].abs() * h4);
    let d2_max = 2.0 * p[2].abs()
        + 6.0 * p[3].abs() * h
        + 12.0 * p[4].abs() * h2
        + 20.0 * p[5].abs() * h3
        + 1.0e-12
            * (2.0 * p[2].abs()
                + 6.0 * p[3].abs() * h
                + 12.0 * p[4].abs() * h2
                + 20.0 * p[5].abs() * h3);

    PolyBounds {
        mid: p[0],
        slope_mid: p[1],
        min: q_min - rem - fp_pad,
        max: q_max + rem + fp_pad,
        nonlin,
        d1_max,
        d2_max,
    }
}

/// Bounds for one solar+lunar periodic quantity `c2*f2 + c3*f3 + c4*sin(zf) - c0`
/// in `dpper` over `[t_mid - h, t_mid + h]`.
#[derive(Debug, Clone, Copy)]
struct DpperTermBounds {
    mid: f64,
    min: f64,
    max: f64,
    d1_max: f64,
    d2_max: f64,
}

fn eval_dpper_half(
    zm_mid: f64,
    rate: f64,
    ecc: f64,
    h: f64,
    c2: f64,
    c3: f64,
    c4: f64,
) -> DpperTermBounds {
    let zf_mid = zm_mid + 2.0 * ecc * libm::sin(zm_mid);
    let sinzf = libm::sin(zf_mid);
    let coszf = libm::cos(zf_mid);
    let f2 = 0.5 * sinzf * sinzf - 0.25;
    let f3 = -0.5 * sinzf * coszf;
    let mid = c2 * f2 + c3 * f3 + c4 * sinzf;

    let r23 = libm::hypot(c2, c3);
    let amp_glob = 0.25 * r23 + c4.abs();
    let g1 = 0.5 * r23 + c4.abs();
    let g2 = r23 + c4.abs();

    let dzf_dt = rate * (1.0 + 2.0 * ecc);
    let d2zf_dt2 = 2.0 * ecc * rate * rate;
    let d1_max = g1 * dzf_dt;
    let d2_max = g2 * dzf_dt * dzf_dt + g1 * d2zf_dt2;
    let delta_loc = d1_max * h + 1.0e-12 * amp_glob;

    DpperTermBounds {
        mid,
        min: (-amp_glob).max(mid - delta_loc),
        max: amp_glob.min(mid + delta_loc),
        d1_max,
        d2_max,
    }
}

fn enclose_dpper_term(
    s: &ElsetRec,
    t_mid: f64,
    h: f64,
    solar: [f64; 3],
    lunar: [f64; 3],
    epoch_offset: f64,
) -> DpperTermBounds {
    let sol = eval_dpper_half(
        s.zmos + ZNS * t_mid,
        ZNS,
        ZES,
        h,
        solar[0],
        solar[1],
        solar[2],
    );
    let lun = eval_dpper_half(
        s.zmol + ZNL * t_mid,
        ZNL,
        ZEL,
        h,
        lunar[0],
        lunar[1],
        lunar[2],
    );
    let pad = 1.0e-12 * (sol.max.abs() + lun.max.abs() + epoch_offset.abs());
    DpperTermBounds {
        mid: sol.mid + lun.mid - epoch_offset,
        min: sol.min + lun.min - epoch_offset - pad,
        max: sol.max + lun.max - epoch_offset + pad,
        d1_max: sol.d1_max + lun.d1_max,
        d2_max: sol.d2_max + lun.d2_max,
    }
}

#[derive(Debug, Clone, Copy)]
struct ResonanceSegment {
    seg_lo: f64,
    seg_hi: f64,
    atime: f64,
    xli: f64,
    xni: f64,
    xldot: f64,
    xndt: f64,
    xnddt: f64,
}

#[derive(Debug, Clone, Copy)]
struct ResonanceBounds {
    nm_min: f64,
    nm_max: f64,
    dnm_max: f64,
    d2nm_max: f64,
    /// Unwrapped `L_res(t_mid)` (replacing `mm + argpm` before `templ` and `dpper`).
    l_mid: f64,
    /// Linear slope of `L_res` across `[t_lo, t_hi]`, rad/min.
    l_slope: f64,
    /// Max `|L_res(t) - (l_mid + l_slope*(t - t_mid))|` on `[t_lo, t_hi]`, rad.
    l_nonlin: f64,
    /// Max `|d(L_res)/dt|` on `[t_lo, t_hi]`, rad/min.
    dl_max: f64,
    /// Max `|d^2(L_res)/dt^2|` on `[t_lo, t_hi]`, rad/min^2.
    d2l_max: f64,
    /// True if `[t_lo, t_hi]` contains a 720-minute Euler-Maclaurin boundary.
    crosses_boundary: bool,
}

fn dspace_dots(s: &ElsetRec, atime: f64, xli: f64, xni: f64) -> (f64, f64, f64) {
    if s.irez != 2 {
        let xndt = s.del1 * libm::sin(xli - FASX2)
            + s.del2 * libm::sin(2.0 * (xli - FASX4))
            + s.del3 * libm::sin(3.0 * (xli - FASX6));
        let xldot = xni + s.xfact;
        let xnddt = (s.del1 * libm::cos(xli - FASX2)
            + 2.0 * s.del2 * libm::cos(2.0 * (xli - FASX4))
            + 3.0 * s.del3 * libm::cos(3.0 * (xli - FASX6)))
            * xldot;
        (xldot, xndt, xnddt)
    } else {
        let xomi = s.argpo + s.argpdot * atime;
        let x2omi = xomi + xomi;
        let x2li = xli + xli;
        let xndt = s.d2201 * libm::sin(x2omi + xli - G22)
            + s.d2211 * libm::sin(xli - G22)
            + s.d3210 * libm::sin(xomi + xli - G32)
            + s.d3222 * libm::sin(-xomi + xli - G32)
            + s.d4410 * libm::sin(x2omi + x2li - G44)
            + s.d4422 * libm::sin(x2li - G44)
            + s.d5220 * libm::sin(xomi + xli - G52)
            + s.d5232 * libm::sin(-xomi + xli - G52)
            + s.d5421 * libm::sin(xomi + x2li - G54)
            + s.d5433 * libm::sin(-xomi + x2li - G54);
        let xldot = xni + s.xfact;
        let xnddt = (s.d2201 * libm::cos(x2omi + xli - G22)
            + s.d2211 * libm::cos(xli - G22)
            + s.d3210 * libm::cos(xomi + xli - G32)
            + s.d3222 * libm::cos(-xomi + xli - G32)
            + s.d5220 * libm::cos(xomi + xli - G52)
            + s.d5232 * libm::cos(-xomi + xli - G52)
            + 2.0
                * (s.d4410 * libm::cos(x2omi + x2li - G44)
                    + s.d4422 * libm::cos(x2li - G44)
                    + s.d5421 * libm::cos(xomi + x2li - G54)
                    + s.d5433 * libm::cos(-xomi + x2li - G54)))
            * xldot;
        (xldot, xndt, xnddt)
    }
}

fn collect_resonance_segments(
    s: &ElsetRec,
    t_lo: f64,
    t_hi: f64,
) -> Option<(Vec<ResonanceSegment>, bool)> {
    let max_steps = (t_lo.abs().max(t_hi.abs()) / STEPP).ceil() as usize + 2;
    if max_steps > MAX_RESONANCE_STEPS {
        return None;
    }

    let mut segments = Vec::new();
    let mut crosses_boundary = false;

    // Step positive branch [0, +inf) if t_hi >= 0.
    if t_hi >= 0.0 {
        let mut atime = 0.0;
        let mut xli = s.xlamo;
        let mut xni = s.no_unkozai;
        let mut steps = 0usize;
        loop {
            let (xldot, xndt, xnddt) = dspace_dots(s, atime, xli, xni);
            let seg_start = atime;
            let seg_end = atime + STEPP;
            let lo = seg_start.max(t_lo);
            let hi = seg_end.min(t_hi);
            if lo <= hi {
                if seg_start > t_lo {
                    crosses_boundary = true;
                }
                segments.push(ResonanceSegment {
                    seg_lo: lo,
                    seg_hi: hi,
                    atime,
                    xli,
                    xni,
                    xldot,
                    xndt,
                    xnddt,
                });
            }
            if seg_end > t_hi {
                break;
            }
            steps += 1;
            if steps > MAX_RESONANCE_STEPS {
                return None;
            }
            xli += xldot * STEPP + xndt * STEP2;
            xni += xndt * STEPP + xnddt * STEP2;
            atime += STEPP;
        }
    }

    // Step negative branch (-inf, 0] if t_lo < 0.
    if t_lo < 0.0 {
        let mut atime = 0.0;
        let mut xli = s.xlamo;
        let mut xni = s.no_unkozai;
        let mut steps = 0usize;
        loop {
            let (xldot, xndt, xnddt) = dspace_dots(s, atime, xli, xni);
            let seg_end = atime;
            let seg_start = atime + STEPN;
            let lo = seg_start.max(t_lo);
            let hi = seg_end.min(t_hi);
            if lo <= hi {
                if seg_end < t_hi && seg_end != 0.0 {
                    crosses_boundary = true;
                }
                segments.push(ResonanceSegment {
                    seg_lo: lo,
                    seg_hi: hi,
                    atime,
                    xli,
                    xni,
                    xldot,
                    xndt,
                    xnddt,
                });
            }
            if seg_start < t_lo {
                break;
            }
            steps += 1;
            if steps > MAX_RESONANCE_STEPS {
                return None;
            }
            xli += xldot * STEPN + xndt * STEP2;
            xni += xndt * STEPN + xnddt * STEP2;
            atime += STEPN;
        }
    }

    if segments.is_empty() {
        return None;
    }
    segments.sort_by(|a, b| a.seg_lo.total_cmp(&b.seg_lo));
    Some((segments, crosses_boundary))
}

fn eval_l_res_quad(s: &ElsetRec, seg: &ResonanceSegment) -> (f64, f64, f64) {
    // Express unwrapped L_res(t) = c0 + c1*t + c2*t^2 on this segment.
    // xl(t) = xli + xldot*(t - atime) + 0.5*xndt*(t - atime)^2
    let a = seg.atime;
    let xl0 = seg.xli - seg.xldot * a + 0.5 * seg.xndt * a * a;
    let xl1 = seg.xldot - seg.xndt * a;
    let xl2 = 0.5 * seg.xndt;

    // nodem(t) = nodeo + (nodedot + dnodt)*t + nodecf*t^2
    let n0 = s.nodeo;
    let n1 = s.nodedot + s.dnodt;
    let n2 = s.nodecf;

    // theta(t) = gsto + rptim*t (unwrapped)
    let th0 = s.gsto;
    let th1 = RPTIM_RAD_PER_MIN;

    if s.irez == 1 {
        // mm + argpm = xl - nodem + theta
        (xl0 - n0 + th0, xl1 - n1 + th1, xl2 - n2)
    } else {
        // irez == 2: mm + argpm = xl + (argpo + (argpdot + domdt)*t) - 2*nodem + 2*theta
        let arg0 = s.argpo;
        let arg1 = s.argpdot + s.domdt;
        (
            xl0 + arg0 - 2.0 * n0 + 2.0 * th0,
            xl1 + arg1 - 2.0 * n1 + 2.0 * th1,
            xl2 - 2.0 * n2,
        )
    }
}

fn compute_resonance_bounds(s: &ElsetRec, t_lo: f64, t_hi: f64) -> Option<ResonanceBounds> {
    let (segments, crosses_boundary) = collect_resonance_segments(s, t_lo, t_hi)?;
    let t_mid = 0.5 * (t_lo + t_hi);

    let mut nm_min = f64::INFINITY;
    let mut nm_max = f64::NEG_INFINITY;
    let mut dnm_max = 0.0_f64;
    let mut d2nm_max = 0.0_f64;
    let mut dl_max = 0.0_f64;
    let mut d2l_max = 0.0_f64;

    // First find L_res at t_lo, t_mid, t_hi to choose a tight linear reference.
    let eval_l_at = |t: f64| -> Option<f64> {
        let seg = segments
            .iter()
            .find(|seg| t >= seg.seg_lo - 1.0e-12 && t <= seg.seg_hi + 1.0e-12)?;
        let (c0, c1, c2) = eval_l_res_quad(s, seg);
        Some(c0 + t * (c1 + t * c2))
    };
    let l_lo = eval_l_at(t_lo)?;
    let l_mid = eval_l_at(t_mid)?;
    let l_hi = eval_l_at(t_hi)?;
    let l_slope = if t_hi > t_lo {
        (l_hi - l_lo) / (t_hi - t_lo)
    } else {
        let (_, c1, c2) = eval_l_res_quad(s, &segments[0]);
        c1 + 2.0 * c2 * t_mid
    };

    let mut l_nonlin = 0.0_f64;

    for seg in &segments {
        let ft_lo = seg.seg_lo - seg.atime;
        let ft_hi = seg.seg_hi - seg.atime;
        let ft_mid = 0.5 * (ft_lo + ft_hi);
        let ft_h = 0.5 * (ft_hi - ft_lo);
        let nm_b = enclose_poly5(
            [seg.xni, seg.xndt, 0.5 * seg.xnddt, 0.0, 0.0, 0.0],
            ft_mid,
            ft_h,
        );
        if !nm_b.min.is_finite() || !nm_b.max.is_finite() {
            return None;
        }
        nm_min = nm_min.min(nm_b.min);
        nm_max = nm_max.max(nm_b.max);
        dnm_max = dnm_max.max(nm_b.d1_max);
        d2nm_max = d2nm_max.max(nm_b.d2_max);

        let (c0, c1, c2) = eval_l_res_quad(s, seg);
        let seg_mid = 0.5 * (seg.seg_lo + seg.seg_hi);
        let seg_h = 0.5 * (seg.seg_hi - seg.seg_lo);
        let l_seg = enclose_poly5([c0, c1, c2, 0.0, 0.0, 0.0], seg_mid, seg_h);
        dl_max = dl_max.max(l_seg.d1_max);
        d2l_max = d2l_max.max(l_seg.d2_max);

        // Bound L_res(t) - (l_mid + l_slope*(t - t_mid)) = (c0 - l_mid + l_slope*t_mid) + (c1 - l_slope)*t + c2*t^2.
        let diff_b = enclose_poly5(
            [
                c0 - l_mid + l_slope * t_mid,
                c1 - l_slope,
                c2,
                0.0,
                0.0,
                0.0,
            ],
            seg_mid,
            seg_h,
        );
        l_nonlin = l_nonlin.max(diff_b.min.abs()).max(diff_b.max.abs());
    }

    if nm_min <= 0.0 || !l_slope.is_finite() || !l_nonlin.is_finite() {
        return None;
    }

    Some(ResonanceBounds {
        nm_min,
        nm_max,
        dnm_max,
        d2nm_max,
        l_mid,
        l_slope,
        l_nonlin,
        dl_max,
        d2l_max,
        crosses_boundary,
    })
}

/// Exact maximum of `|nu - M(nu, e)|` over all true anomalies `nu` for
/// eccentricity `e in [0, 1)`.
///
/// The derivative of `g(E) = nu(E) - (E - e*sin(E))` vanishes where
/// `(1 - e*cos(E))^2 = sqrt(1 - e^2)`.
pub(crate) fn max_equation_of_center_rad(e: f64) -> f64 {
    if e <= 0.0 {
        return 0.0;
    }
    if e >= 1.0 {
        return PI;
    }
    let one_m_e2 = 1.0 - e * e;
    let beta = one_m_e2.sqrt();
    let cos_e = ((1.0 - beta.sqrt()) / e).clamp(-1.0, 1.0);
    let sin_e = (1.0 - cos_e * cos_e).max(0.0).sqrt();
    let ecc_anom = libm::acos(cos_e);
    let true_anom = libm::atan2(beta * sin_e, cos_e - e);
    let mean_anom = ecc_anom - e * sin_e;
    (true_anom - mean_anom).abs() + 1.0e-12
}

/// Convert true anomaly `nu` (unwrapped, continuous) and eccentricity `e in [0, 1)`
/// to the corresponding unwrapped Kepler mean anomaly `M(nu, e)`.
///
/// `M(nu, e)` is strictly increasing in `nu` for fixed `e`, and monotone in `e`
/// for fixed `nu` (decreasing on `(0, pi)` mod `2*pi`, increasing on `(-pi, 0)`).
///
/// Evaluates the exact branch-cut-free equation of center
/// `M - nu = -2 * atan2(alpha * sin(nu), 1 + alpha * cos(nu)) - e * beta * sin(nu) / (1 + e * cos(nu))`,
/// where `beta = sqrt(1 - e^2)` and `alpha = e / (1 + beta) in [0, 1)`. Because
/// `1 + alpha * cos(nu) >= 1 - alpha > 0` for every real `nu`, `atan2` stays
/// strictly inside `(-pi/2, pi/2)` and never crosses the negative real axis.
pub(crate) fn true_to_mean_unwrapped(nu: f64, e: f64) -> f64 {
    if e <= 0.0 || e >= 1.0 || !nu.is_finite() || !e.is_finite() {
        return nu;
    }
    let beta = ((1.0 - e) * (1.0 + e)).max(0.0).sqrt();
    let alpha = e / (1.0 + beta);
    let sin_nu = libm::sin(nu);
    let cos_nu = libm::cos(nu);
    let denom = 1.0 + e * cos_nu;
    if denom <= 0.0 {
        return nu;
    }
    let e_minus_nu = -2.0 * libm::atan2(alpha * sin_nu, 1.0 + alpha * cos_nu);
    let e_sin_e = (e * beta * sin_nu) / denom;
    nu + e_minus_nu - e_sin_e
}

/// Exact `[min, max]` of `cos(theta)` over `[lo, hi]`.
pub(crate) fn cos_range(lo: f64, hi: f64) -> (f64, f64) {
    if hi - lo >= TAU {
        return (-1.0, 1.0);
    }
    let c_lo = libm::cos(lo);
    let c_hi = libm::cos(hi);
    let mut mn = c_lo.min(c_hi);
    let mut mx = c_lo.max(c_hi);
    // Max (+1) at 2*pi*k; min (-1) at pi + 2*pi*k.
    let k_max = libm::ceil(lo / TAU);
    if k_max * TAU <= hi {
        mx = 1.0;
    }
    let k_min = libm::ceil((lo - PI) / TAU);
    if k_min * TAU + PI <= hi {
        mn = -1.0;
    }
    (mn, mx)
}

/// Exact `[min, max]` of `sin(theta)` over `[lo, hi]`.
pub(crate) fn sin_range(lo: f64, hi: f64) -> (f64, f64) {
    cos_range(lo - 0.5 * PI, hi - 0.5 * PI)
}

/// Exact `[min, max]` of `|sin(theta)|` over `[lo, hi]`.
fn abs_sin_range(lo: f64, hi: f64) -> (f64, f64) {
    let (s_min, s_max) = sin_range(lo, hi);
    if s_min <= 0.0 && s_max >= 0.0 {
        (0.0, s_min.abs().max(s_max.abs()))
    } else {
        let a = s_min.abs();
        let b = s_max.abs();
        (a.min(b), a.max(b))
    }
}

/// Exact `[min, max]` of `cos^2(theta)` over `[lo, hi]`.
fn cos2_range(lo: f64, hi: f64) -> (f64, f64) {
    let (c_min, c_max) = cos_range(lo, hi);
    if c_min <= 0.0 && c_max >= 0.0 {
        (0.0, (c_min * c_min).max(c_max * c_max))
    } else {
        let a = c_min * c_min;
        let b = c_max * c_max;
        (a.min(b), a.max(b))
    }
}

/// Compute all analytical SGP4 bounds for `satellite` over `[window_start, window_end]`.
pub(crate) fn compute_satellite_bounds(
    satellite: &Satellite,
    window_start: JulianDate,
    window_end: JulianDate,
    controls: MarginControls,
) -> SatelliteWindowBounds {
    let s = satellite.satrec();
    let t_start_raw = (window_start.0 - s.jdsatepoch) * MINUTES_PER_DAY
        + (window_start.1 - s.jdsatepochF) * MINUTES_PER_DAY;
    let t_end_raw = (window_end.0 - s.jdsatepoch) * MINUTES_PER_DAY
        + (window_end.1 - s.jdsatepochF) * MINUTES_PER_DAY;
    if !t_start_raw.is_finite()
        || !t_end_raw.is_finite()
        || t_end_raw < t_start_raw
        || t_start_raw.abs().max(t_end_raw.abs()) > MAX_ABS_TSINCE_MINUTES
    {
        return SatelliteWindowBounds::unbounded();
    }

    // Pad [t_start_raw, t_end_raw] to cover split-JD rounding at window ends.
    let t_pad = 1.0e-3 + 1.0e-11 * t_start_raw.abs().max(t_end_raw.abs());
    let t_lo = t_start_raw - t_pad;
    let t_hi = t_end_raw + t_pad;
    let t_mid = 0.5 * (t_lo + t_hi);
    let h = 0.5 * (t_hi - t_lo);
    let is_deep = s.method == 'd';
    let is_simp = s.isimp == 1;

    // 1. Secular gravity & atmospheric drag polynomials (`vallado.rs` lines 2504-2532).
    let tempa_coeffs = if is_simp {
        [1.0, -s.cc1, 0.0, 0.0, 0.0, 0.0]
    } else {
        [1.0, -s.cc1, -s.d2, -s.d3, -s.d4, 0.0]
    };
    let tempa = enclose_poly5(tempa_coeffs, t_mid, h);
    if !tempa.min.is_finite()
        || !tempa.max.is_finite()
        || tempa.min < MIN_BOUNDED_TEMPA
        || tempa.max > MAX_BOUNDED_TEMPA
    {
        return SatelliteWindowBounds::unbounded();
    }

    let templ_coeffs = if is_simp {
        [0.0, 0.0, s.t2cof, 0.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, s.t2cof, s.t3cof, s.t4cof, s.t5cof]
    };
    let templ = enclose_poly5(templ_coeffs, t_mid, h);

    let dnodt_sec = if is_deep { s.dnodt } else { 0.0 };
    let domdt_sec = if is_deep { s.domdt } else { 0.0 };
    let dmdt_sec = if is_deep { s.dmdt } else { 0.0 };
    let dedt_sec = if is_deep { s.dedt } else { 0.0 };
    let didt_sec = if is_deep { s.didt } else { 0.0 };

    let nodem_poly = enclose_poly5(
        [s.nodeo, s.nodedot + dnodt_sec, s.nodecf, 0.0, 0.0, 0.0],
        t_mid,
        h,
    );

    // `delm` and `delomg` (present only when `isimp != 1`).
    let (delm_mid, delm_half_span, ddelm_max, d2delm_max, omgcof_eff) = if is_simp {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let eta_abs = s.eta.abs();
        let lo_c = 1.0 - eta_abs;
        let hi_c = 1.0 + eta_abs;
        let d_lo = s.xmcof * (lo_c * lo_c * lo_c - s.delmo);
        let d_hi = s.xmcof * (hi_c * hi_c * hi_c - s.delmo);
        let dm_min = d_lo.min(d_hi);
        let dm_max = d_lo.max(d_hi);
        let mdot_abs = s.mdot.abs();
        let d1 = 3.0 * s.xmcof.abs() * hi_c * hi_c * eta_abs * mdot_abs;
        let d2 = 3.0
            * s.xmcof.abs()
            * mdot_abs
            * mdot_abs
            * (2.0 * hi_c * eta_abs * eta_abs + hi_c * hi_c * eta_abs);
        (
            0.5 * (dm_min + dm_max),
            0.5 * (dm_max - dm_min),
            d1,
            d2,
            s.omgcof,
        )
    };

    // `tempe(t) = bstar*cc4*t + [bstar*cc5*(sin(mm) - sinmao)]`.
    let bcc4 = s.bstar * s.cc4;
    let tempe_lin_lo = bcc4 * t_lo;
    let tempe_lin_hi = bcc4 * t_hi;
    let mut tempe_min = tempe_lin_lo.min(tempe_lin_hi);
    let mut tempe_max = tempe_lin_lo.max(tempe_lin_hi);
    let mut dtempe_max = bcc4.abs();
    let mut d2tempe_max = 0.0;
    if !is_simp {
        let bcc5 = s.bstar * s.cc5;
        let osc_a = bcc5 * (-1.0 - s.sinmao);
        let osc_b = bcc5 * (1.0 - s.sinmao);
        tempe_min += osc_a.min(osc_b);
        tempe_max += osc_a.max(osc_b);
        let dmm_pre = s.mdot.abs() + omgcof_eff.abs() + ddelm_max;
        dtempe_max += bcc5.abs() * dmm_pre;
        d2tempe_max += bcc5.abs() * (dmm_pre * dmm_pre + d2delm_max);
    }

    // 2. Deep-space resonance (`dspace`).
    let mut c2_smooth = true;
    let (nm_min, nm_max, dnm_max, d2nm_max, res_l) = if is_deep && s.irez != 0 {
        let Some(rb) = compute_resonance_bounds(s, t_lo, t_hi) else {
            return SatelliteWindowBounds::unbounded();
        };
        if rb.crosses_boundary {
            c2_smooth = false;
        }
        (rb.nm_min, rb.nm_max, rb.dnm_max, rb.d2nm_max, Some(rb))
    } else {
        if s.no_unkozai <= 0.0 || !s.no_unkozai.is_finite() {
            return SatelliteWindowBounds::unbounded();
        }
        (s.no_unkozai, s.no_unkozai, 0.0, 0.0, None)
    };

    // 3. Mean semi-major axis `am = (xke / nm)^(2/3) * tempa^2`.
    let a0_min = libm::pow(s.xke / nm_max, 2.0 / 3.0);
    let a0_max = libm::pow(s.xke / nm_min, 2.0 / 3.0);
    let am_min = a0_min * tempa.min * tempa.min;
    let am_max = a0_max * tempa.max * tempa.max;
    if !am_min.is_finite()
        || !am_max.is_finite()
        || am_min < MIN_BOUNDED_AM_RE
        || am_max > MAX_BOUNDED_AM_RE
    {
        return SatelliteWindowBounds::unbounded();
    }

    // Exact Jet2 for `am = (xke / nm)^(2/3) * tempa^2`.
    let nm_inv = 1.0 / nm_min;
    let a0_jet = Jet2 {
        val: a0_max,
        d1: (2.0 / 3.0) * a0_max * dnm_max * nm_inv,
        d2: (2.0 / 3.0)
            * a0_max
            * (d2nm_max * nm_inv + (5.0 / 3.0) * dnm_max * dnm_max * nm_inv * nm_inv),
    };
    let tempa_jet = Jet2 {
        val: tempa.max,
        d1: tempa.d1_max,
        d2: tempa.d2_max,
    };
    let am_jet = a0_jet.mul(tempa_jet.mul(tempa_jet));

    // 4. Mean eccentricity `em = ecco + dedt*t - tempe(t)`, clamped below at `1e-6`.
    let em_sec_lo = s.ecco + dedt_sec * t_lo;
    let em_sec_hi = s.ecco + dedt_sec * t_hi;
    let em_raw_min = em_sec_lo.min(em_sec_hi) - tempe_max;
    let em_raw_max = em_sec_lo.max(em_sec_hi) - tempe_min;
    if em_raw_max >= 1.0
        || em_raw_min < -0.001
        || !em_raw_min.is_finite()
        || !em_raw_max.is_finite()
    {
        return SatelliteWindowBounds::unbounded();
    }
    if em_raw_min < 1.0e-6 && em_raw_max > 1.0e-6 {
        // Clamping `em` at `1e-6` introduces a slope corner.
        c2_smooth = false;
    }
    let em_min = em_raw_min.max(1.0e-6);
    let em_max = em_raw_max.max(1.0e-6);
    let dem_max = dedt_sec.abs() + dtempe_max;
    let d2em_max = d2tempe_max;

    // 5. Deep-space lunisolar periodics (`dpper`).
    let (pe_b, pinc_b, pl_b, pgh_b, ph_b) = if is_deep {
        (
            enclose_dpper_term(s, t_mid, h, [s.se2, s.se3, 0.0], [s.ee2, s.e3, 0.0], s.peo),
            enclose_dpper_term(
                s,
                t_mid,
                h,
                [s.si2, s.si3, 0.0],
                [s.xi2, s.xi3, 0.0],
                s.pinco,
            ),
            enclose_dpper_term(
                s,
                t_mid,
                h,
                [s.sl2, s.sl3, s.sl4],
                [s.xl2, s.xl3, s.xl4],
                s.plo,
            ),
            enclose_dpper_term(
                s,
                t_mid,
                h,
                [s.sgh2, s.sgh3, s.sgh4],
                [s.xgh2, s.xgh3, s.xgh4],
                s.pgho,
            ),
            enclose_dpper_term(s, t_mid, h, [s.sh2, s.sh3, 0.0], [s.xh2, s.xh3, 0.0], s.pho),
        )
    } else {
        let zero = DpperTermBounds {
            mid: 0.0,
            min: 0.0,
            max: 0.0,
            d1_max: 0.0,
            d2_max: 0.0,
        };
        (zero, zero, zero, zero, zero)
    };

    // Perturbed eccentricity `ep = em + pe`.
    let ep_min = em_min + pe_b.min;
    let ep_max = em_max + pe_b.max;
    if ep_min < 0.0 || ep_max >= MAX_BOUNDED_EL || !ep_min.is_finite() || !ep_max.is_finite() {
        return SatelliteWindowBounds::unbounded();
    }
    let dep_max = dem_max + pe_b.d1_max;
    let d2ep_max = d2em_max + pe_b.d2_max;

    // Perturbed inclination `xincp = inclo + didt*t + pinc`.
    let inc_sec_lo = s.inclo + didt_sec * t_lo;
    let inc_sec_hi = s.inclo + didt_sec * t_hi;
    let inc_raw_min = inc_sec_lo.min(inc_sec_hi) + pinc_b.min;
    let inc_raw_max = inc_sec_lo.max(inc_sec_hi) + pinc_b.max;
    if !inc_raw_min.is_finite()
        || !inc_raw_max.is_finite()
        || inc_raw_max > PI - 0.01
        || inc_raw_min < -(PI - 0.01)
    {
        return SatelliteWindowBounds::unbounded();
    }

    // After `if xincp < 0.0 { xincp = -xincp; ... }`, `xincp` lies in `[inc_abs_min, inc_abs_max]`.
    let (inc_abs_min, inc_abs_max) = if inc_raw_min <= 0.0 && inc_raw_max >= 0.0 {
        (0.0, inc_raw_min.abs().max(inc_raw_max.abs()))
    } else {
        let a = inc_raw_min.abs();
        let b = inc_raw_max.abs();
        (a.min(b), a.max(b))
    };

    let (sin_inc_min, sin_inc_max) = abs_sin_range(inc_abs_min, inc_abs_max);
    let (cosip_sq_min, cosip_sq_max) = cos2_range(inc_abs_min, inc_abs_max);
    let (cos_inc_min, cos_inc_max) = cos_range(inc_abs_min, inc_abs_max);
    let cos_inc_abs_max = cos_inc_min.abs().max(cos_inc_max.abs());

    // 6. Long-period J3 terms (`aycof`, `delta_y`, `el`, `pl`) and Stage-1 radial shell.
    let (aycof_min, aycof_max) = if is_deep {
        let a = -0.5 * s.j3oj2 * sin_inc_min;
        let b = -0.5 * s.j3oj2 * sin_inc_max;
        (a.min(b), a.max(b))
    } else {
        (s.aycof, s.aycof)
    };
    let aycof_abs_max = aycof_min.abs().max(aycof_max.abs());
    let temp_min = 1.0 / (am_max * (1.0 - ep_min * ep_min));
    let temp_max = 1.0 / (am_min * (1.0 - ep_max * ep_max));
    let dy_corners = [
        aycof_min * temp_min,
        aycof_min * temp_max,
        aycof_max * temp_min,
        aycof_max * temp_max,
    ];
    let delta_y_min = dy_corners.into_iter().fold(f64::INFINITY, f64::min);
    let delta_y_max = dy_corners.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let delta_y_abs_max = aycof_abs_max * temp_max;

    let el_max = ep_max + delta_y_abs_max;
    let el_min = (ep_min - delta_y_abs_max).max(0.0);
    if el_max >= MAX_BOUNDED_EL || !el_max.is_finite() {
        return SatelliteWindowBounds::unbounded();
    }

    let pl_min = am_min * (1.0 - el_max * el_max);
    let pl_max = am_max * (1.0 - el_min * el_min);
    if pl_min < MIN_BOUNDED_PL_RE || !pl_max.is_finite() {
        return SatelliteWindowBounds::unbounded();
    }

    let betal_min = (1.0 - el_max * el_max).sqrt();
    let betal_max = (1.0 - el_min * el_min).sqrt();
    let temp1_max = 0.5 * s.j2 / pl_min;
    let temp2_min = 0.5 * s.j2 / (pl_max * pl_max);
    let temp2_max = 0.5 * s.j2 / (pl_min * pl_min);

    let (con41_min, con41_max, x1mth2_max, x7thm1_abs_max) = if is_deep {
        let c_min = 3.0 * cosip_sq_min - 1.0;
        let c_max = 3.0 * cosip_sq_max - 1.0;
        let x7_min = 7.0 * cosip_sq_min - 1.0;
        let x7_max = 7.0 * cosip_sq_max - 1.0;
        (
            c_min,
            c_max,
            1.0 - cosip_sq_min,
            x7_min.abs().max(x7_max.abs()),
        )
    } else {
        (s.con41, s.con41, s.x1mth2, s.x7thm1.abs())
    };

    let f_sp_min = 1.0
        - 1.5
            * if con41_max > 0.0 {
                temp2_max * betal_max * con41_max
            } else {
                temp2_min * betal_min * con41_max
            };
    let f_sp_max = 1.0
        - 1.5
            * if con41_min < 0.0 {
                temp2_max * betal_max * con41_min
            } else {
                temp2_min * betal_min * con41_min
            };
    let dr_sp2_re = 0.5 * temp1_max * x1mth2_max;

    let rl_min = am_min * (1.0 - el_max);
    let rl_max = am_max * (1.0 + el_max);
    let mrt_min_raw = rl_min * f_sp_min - dr_sp2_re;
    let mrt_max_raw = rl_max * f_sp_max + dr_sp2_re;
    let earth_r = s.radiusearthkm;
    let radial_fp_eps_km = 1.0e-9 * (mrt_max_raw * earth_r) + 1.0e-6;

    // Apply test-only radial margin scaling (1.0 in production) around the
    // nominal unperturbed `[am_mid*(1 - ep_mid), am_mid*(1 + ep_mid)]` shell.
    let exact_r_min_km = (mrt_min_raw * earth_r - radial_fp_eps_km).max(0.0);
    let exact_r_max_km = mrt_max_raw * earth_r + radial_fp_eps_km;
    let (r_min_km, r_max_km) = if controls.radial_margin_scale == 1.0 {
        (exact_r_min_km, exact_r_max_km)
    } else {
        let am_nom = 0.5 * (am_min + am_max);
        let ep_nom = 0.5 * (ep_min + ep_max);
        let nom_min = am_nom * (1.0 - ep_nom) * earth_r;
        let nom_max = am_nom * (1.0 + ep_nom) * earth_r;
        let lo_margin = (nom_min - exact_r_min_km).max(0.0) * controls.radial_margin_scale;
        let hi_margin = (exact_r_max_km - nom_max).max(0.0) * controls.radial_margin_scale;
        ((nom_min - lo_margin).max(0.0), nom_max + hi_margin)
    };

    // `propagate_jd_checked_decay` also refuses epochs where the mean
    // semi-major axis has reached or passed through decay (`tempa <= 0`,
    // `|cc1 * t| >= 1` on `isimp == 0`, or `am < 1` Earth radius). Because
    // `tempa.min >= MIN_BOUNDED_TEMPA > 0` already holds here and concavity
    // prevents `tempa` from rebounding above zero after crossing it, checking
    // `|cc1 * t| < 1` on `isimp == 0` and `am_min > 1 + am_fp_eps` directly
    // rules out every checked-decay refusal without relying on `mrt(t)` (which
    // J2 short-period terms with `con41 < 0` can lift above `1` when `am < 1`).
    let x_abs_max = (s.cc1 * t_lo).abs().max((s.cc1 * t_hi).abs());
    let am_fp_eps = 1.0e-9 * am_max + 1.0e-12;
    let am_safe = (is_simp || x_abs_max < 1.0 - 1.0e-12) && am_min > 1.0 + am_fp_eps;

    let mut out = SatelliteWindowBounds::unbounded();
    out.radial_valid = true;
    out.propagation_safe = exact_r_min_km > earth_r
        && am_safe
        && s.resonance_step_budget.is_none()
        && em_raw_min > -0.001 + 1.0e-9
        && (!is_deep || ep_min > 1.0e-12);
    out.r_min_km = r_min_km;
    out.r_max_km = r_max_km;
    out.dt_half_min = h;
    out.pl_min_re = pl_min;
    out.pl_max_re = pl_max;
    out.ep_min = ep_min;
    out.ep_max = ep_max;
    out.el_min = el_min;
    out.el_max = el_max;
    out.delta_y_min = delta_y_min;
    out.delta_y_max = delta_y_max;
    out.f_sp_min = f_sp_min;
    out.f_sp_max = f_sp_max;
    out.dr_sp2_re = dr_sp2_re;
    out.delta_su_sp_rad = 0.25 * temp2_max * x7thm1_abs_max;
    out.earth_radius_km = earth_r;
    out.radial_fp_eps_km = radial_fp_eps_km;
    out.f32_quant_km = 1.732_050_808 * f64::from(f32::EPSILON) * r_max_km + 1.0e-9;

    // 7. Classify inclination / Lyddane regime for Stages 2, 3, 4.
    let crosses_lyddane =
        is_deep && inc_raw_min < LYDDANE_INCL_RAD && inc_raw_max >= LYDDANE_INCL_RAD;
    if crosses_lyddane {
        // Stage 1 radial bound still holds; skip Stages 2-4 across the jump.
        return out;
    }

    let in_lyddane = is_deep && inc_raw_max < LYDDANE_INCL_RAD;
    let ph_abs_max = ph_b.min.abs().max(ph_b.max.abs());
    let pinc_abs_max = pinc_b.min.abs().max(pinc_b.max.abs());
    let sin_2inc_max = abs_sin_range(2.0 * inc_abs_min, 2.0 * inc_abs_max).1;
    let dinc_sp_max = 0.75 * temp2_max * sin_2inc_max;
    let dnode_sp_max = 1.5 * temp2_max * cos_inc_abs_max;
    let dxincp_max = didt_sec.abs() + pinc_b.d1_max;
    let d2xincp_max = pinc_b.d2_max;

    // Reference orbital plane and angle-rate bounds.
    let mut grid_jump_km = 1.0e-6 * r_max_km + 1.0e-9; // Kepler 1e-12 + FP rounding
    let (dnodep_max, d2nodep_max, dargpp_max, d2argpp_max, dmp_argpp_max, d2mp_argpp_max) =
        if !in_lyddane {
            // Direct branch: near-Earth or deep-space with `xincp >= 0.2`.
            let inc_ref = s.inclo + didt_sec * t_mid + pinc_b.mid;
            let inc_dpper_dev = (pinc_b.max - pinc_b.mid).max(pinc_b.mid - pinc_b.min);
            let delta_inc =
                (didt_sec.abs() * h + inc_dpper_dev + dinc_sp_max) * controls.plane_margin_scale;

            let (
                node_dpper_mid,
                node_dpper_dev,
                dnode_dpper,
                d2node_dpper,
                argp_dpper_mid,
                argp_dpper_dev,
                dargp_dpper,
                d2argp_dpper,
            ) = if is_deep {
                let sin_ref = libm::sin(inc_ref);
                let cos_ref = libm::cos(inc_ref);
                let inv_sin = Jet2::inv_pos(sin_inc_min, dxincp_max, d2xincp_max);
                let ph_jet = Jet2 {
                    val: ph_abs_max,
                    d1: ph_b.d1_max,
                    d2: ph_b.d2_max,
                };
                let node_per_jet = ph_jet.mul(inv_sin);
                let ph_lo = (ph_b.min / sin_inc_min).min(ph_b.min / sin_inc_max);
                let ph_hi = (ph_b.max / sin_inc_min).max(ph_b.max / sin_inc_max);
                let node_mid = ph_b.mid / sin_ref;
                let node_dev = (ph_hi - node_mid).max(node_mid - ph_lo);

                // `argpp` shift: `pgh - cosip * (ph / sinip)`.
                let cos_jet = Jet2 {
                    val: cos_inc_abs_max,
                    d1: dxincp_max,
                    d2: d2xincp_max + dxincp_max * dxincp_max,
                };
                let c_ph_jet = cos_jet.mul(node_per_jet);
                let c_lo = (cos_inc_min * ph_lo)
                    .min(cos_inc_min * ph_hi)
                    .min(cos_inc_max * ph_lo)
                    .min(cos_inc_max * ph_hi);
                let c_hi = (cos_inc_min * ph_lo)
                    .max(cos_inc_min * ph_hi)
                    .max(cos_inc_max * ph_lo)
                    .max(cos_inc_max * ph_hi);
                let argp_mid = pgh_b.mid - cos_ref * node_mid;
                let argp_min = pgh_b.min - c_hi;
                let argp_max = pgh_b.max - c_lo;
                let argp_dev = (argp_max - argp_mid).max(argp_mid - argp_min);
                (
                    node_mid,
                    node_dev,
                    node_per_jet.d1,
                    node_per_jet.d2,
                    argp_mid,
                    argp_dev,
                    pgh_b.d1_max + c_ph_jet.d1,
                    pgh_b.d2_max + c_ph_jet.d2,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

            let node_ref = nodem_poly.mid + node_dpper_mid;
            let node_nonlin =
                (nodem_poly.nonlin + node_dpper_dev + dnode_sp_max) * controls.plane_margin_scale;
            let (sn, cn) = (libm::sin(node_ref), libm::cos(node_ref));
            let (si, ci) = (libm::sin(inc_ref), libm::cos(inc_ref));
            out.plane_valid = true;
            out.node_angle_valid = true;
            out.w_ref = [sn * si, -cn * si, ci];
            out.p_ref = [cn, sn, 0.0];
            out.q_ref = [-sn * ci, cn * ci, si];
            out.node_rate_rad_per_min = nodem_poly.slope_mid;
            out.node_nonlin_rad = node_nonlin;
            out.delta_inc_rad = delta_inc;
            out.sin_inc_ref_abs = si.abs();

            // `argpp(t)` enclosure around midpoint.
            let argp_lin_rate = s.argpdot + domdt_sec - omgcof_eff;
            out.argp_ref_rad = s.argpo + argp_lin_rate * t_mid - delm_mid + argp_dpper_mid;
            out.delta_argp_rad = argp_lin_rate.abs() * h + delm_half_span + argp_dpper_dev;

            // `L(t) = mp(t) + argpp(t)` linearized for Stage 3.
            let (l_base_mid, l_base_slope, l_base_nonlin, dl_base, d2l_base) = match res_l {
                Some(rb) => (rb.l_mid, rb.l_slope, rb.l_nonlin, rb.dl_max, rb.d2l_max),
                None => {
                    let rate = s.mdot + s.argpdot + dmdt_sec + domdt_sec;
                    (s.mo + s.argpo + rate * t_mid, rate, 0.0, rate.abs(), 0.0)
                }
            };
            let templ_scale = s.no_unkozai;
            let l_mid_total = l_base_mid + templ_scale * templ.mid + pl_b.mid + argp_dpper_mid;
            let l_slope_rad_per_min = l_base_slope + templ_scale * templ.slope_mid;
            let pl_dev = (pl_b.max - pl_b.mid).max(pl_b.mid - pl_b.min);

            // Long-period J3 `xlcof * axnl / (am * (1 - ep^2))` bound.
            let xlcof_abs_max = if is_deep {
                0.25 * s.j3oj2.abs() * sin_inc_max * (3.0 + 5.0 * cos_inc_abs_max)
                    / (1.0 + cos_inc_min)
            } else {
                s.xlcof.abs()
            };
            let delta_xl = xlcof_abs_max * ep_max * temp_max;

            let l_nonlin_total = l_base_nonlin
                + templ_scale.abs() * templ.nonlin
                + pl_dev
                + argp_dpper_dev
                + delta_xl
                + l_slope_rad_per_min.abs() * t_pad
                + 1.0e-9;

            if l_slope_rad_per_min > 0.0 && l_nonlin_total.is_finite() {
                out.time_valid = true;
                out.n_eff_rad_per_sec = l_slope_rad_per_min / SECONDS_PER_MINUTE;
                out.inv_n_eff_sec_per_rad = 1.0 / out.n_eff_rad_per_sec;
                out.period_sec = TAU * out.inv_n_eff_sec_per_rad;
                // Linearized L at `window_start` (`t_start_raw = t_mid - (h - t_pad)`).
                out.l_start_rad = l_mid_total + l_slope_rad_per_min * (t_start_raw - t_mid);
                out.delta_l_rad = l_nonlin_total * controls.time_margin_scale;
                if ep_min <= 2.0 * delta_y_abs_max {
                    out.is_near_circular = true;
                    out.max_nu_minus_m_rad =
                        max_equation_of_center_rad(el_max) * controls.time_margin_scale;
                } else {
                    out.is_near_circular = false;
                    out.delta_phi_rad =
                        out.delta_argp_rad + libm::asin((delta_y_abs_max / ep_min).min(1.0));
                }
            }

            (
                nodem_poly.d1_max + dnode_dpper,
                nodem_poly.d2_max + d2node_dpper,
                argp_lin_rate.abs() + ddelm_max + dargp_dpper,
                d2delm_max + d2argp_dpper,
                dl_base + templ_scale.abs() * templ.d1_max + pl_b.d1_max + dargp_dpper,
                d2l_base + templ_scale.abs() * templ.d2_max + pl_b.d2_max + d2argp_dpper,
            )
        } else {
            // Deep-space Lyddane branch (`xincp < 0.2`).
            c2_smooth = false;
            // Check whether `nodem` can cross a multiple of `2*pi` inside the window
            // (where `dls = pl + pgh - pinc * nodep * sinip` jumps by `2*pi*pinc*sinip`).
            let node_k_min = libm::floor(nodem_poly.min / TAU);
            let node_k_max = libm::floor(nodem_poly.max / TAU);
            if node_k_min != node_k_max {
                grid_jump_km += TAU * pinc_abs_max * sin_inc_max * r_max_km;
            }

            let rho_lyd_min = (if inc_raw_min > 0.0 {
                libm::sin(inc_raw_min)
            } else {
                0.0
            }) - (ph_abs_max + pinc_abs_max);

            if rho_lyd_min > 1.0e-3 {
                // Smooth Lyddane (e.g. THEMIS, inclined GEO `i in [1°, 11°]`):
                // `hypot(alfdp, betdp) >= rho_lyd_min` everywhere in the window.
                let node_shift_max = libm::asin(
                    ((ph_abs_max + pinc_abs_max)
                        / (if inc_raw_min > 0.0 {
                            libm::sin(inc_raw_min)
                        } else {
                            1.0
                        }))
                    .min(1.0),
                );
                let inc_ref = s.inclo + didt_sec * t_mid + pinc_b.mid;
                let inc_dpper_dev = (pinc_b.max - pinc_b.mid).max(pinc_b.mid - pinc_b.min);
                let delta_inc = (didt_sec.abs() * h + inc_dpper_dev + dinc_sp_max)
                    * controls.plane_margin_scale;
                let node_ref = nodem_poly.mid;
                let node_nonlin = (nodem_poly.nonlin + node_shift_max + dnode_sp_max)
                    * controls.plane_margin_scale;
                let (sn, cn) = (libm::sin(node_ref), libm::cos(node_ref));
                let (si, ci) = (libm::sin(inc_ref), libm::cos(inc_ref));
                out.plane_valid = true;
                out.node_angle_valid = true;
                out.w_ref = [sn * si, -cn * si, ci];
                out.p_ref = [cn, sn, 0.0];
                out.q_ref = [-sn * ci, cn * ci, si];
                out.node_rate_rad_per_min = nodem_poly.slope_mid;
                out.node_nonlin_rad = node_nonlin;
                out.delta_inc_rad = delta_inc;
                out.sin_inc_ref_abs = si.abs();

                let dls_wrap = if node_k_min != node_k_max {
                    TAU * pinc_abs_max * sin_inc_max
                } else {
                    0.0
                };
                let argp_lin_rate = s.argpdot + domdt_sec;
                let argp_lyd_dev = pgh_b.min.abs().max(pgh_b.max.abs())
                    + TAU * pinc_abs_max * sin_inc_max
                    + cos_inc_abs_max * node_shift_max;
                out.argp_ref_rad = s.argpo + argp_lin_rate * t_mid;
                out.delta_argp_rad = argp_lin_rate.abs() * h + argp_lyd_dev;

                // Derivative of `alfdp, betdp`:
                let d_alf_bet = dxincp_max * cos_inc_abs_max
                    + sin_inc_max * nodem_poly.d1_max
                    + ph_b.d1_max
                    + ph_abs_max * nodem_poly.d1_max
                    + pinc_b.d1_max
                    + pinc_abs_max * (dxincp_max + nodem_poly.d1_max);
                let dnodep = (d_alf_bet / rho_lyd_min).max(nodem_poly.d1_max);

                let (l_base_mid, l_base_slope, l_base_nonlin, dl_base) = match res_l {
                    Some(rb) => (rb.l_mid, rb.l_slope, rb.l_nonlin, rb.dl_max),
                    None => {
                        let rate = s.mdot + s.argpdot + dmdt_sec + domdt_sec;
                        (s.mo + s.argpo + rate * t_mid, rate, 0.0, rate.abs())
                    }
                };
                let templ_scale = s.no_unkozai;
                let l_mid_total = l_base_mid + templ_scale * templ.mid;
                let l_slope_rad_per_min = l_base_slope + templ_scale * templ.slope_mid;
                let xlcof_abs_max =
                    0.25 * s.j3oj2.abs() * sin_inc_max * (3.0 + 5.0 * cos_inc_abs_max)
                        / (1.0 + cos_inc_min);
                let delta_xl = xlcof_abs_max * ep_max * temp_max;
                let l_nonlin_total = l_base_nonlin
                    + templ_scale.abs() * templ.nonlin
                    + pl_b.min.abs().max(pl_b.max.abs())
                    + argp_lyd_dev
                    + dls_wrap
                    + delta_xl
                    + l_slope_rad_per_min.abs() * t_pad
                    + 1.0e-9;

                if l_slope_rad_per_min > 0.0 && l_nonlin_total.is_finite() {
                    out.time_valid = true;
                    out.n_eff_rad_per_sec = l_slope_rad_per_min / SECONDS_PER_MINUTE;
                    out.inv_n_eff_sec_per_rad = 1.0 / out.n_eff_rad_per_sec;
                    out.period_sec = TAU * out.inv_n_eff_sec_per_rad;
                    out.l_start_rad = l_mid_total + l_slope_rad_per_min * (t_start_raw - t_mid);
                    out.delta_l_rad = l_nonlin_total * controls.time_margin_scale;
                    if ep_min <= 2.0 * delta_y_abs_max {
                        out.is_near_circular = true;
                        out.max_nu_minus_m_rad =
                            max_equation_of_center_rad(el_max) * controls.time_margin_scale;
                    } else {
                        out.is_near_circular = false;
                        out.delta_phi_rad =
                            out.delta_argp_rad + libm::asin((delta_y_abs_max / ep_min).min(1.0));
                    }
                }

                // `d(argpp + mp)/dt` in Lyddane: `d(xls)/dt - d(cosip * nodep)/dt`
                // `d(argpp)/dt`: bounded via `d(xls - mp)/dt + d(cosip*nodep)/dt`.
                let d_xls_extra = pl_b.d1_max
                    + pgh_b.d1_max
                    + (pinc_b.d1_max * TAU + pinc_abs_max * nodem_poly.d1_max) * sin_inc_max
                    + pinc_abs_max * TAU * dxincp_max
                    + dxincp_max * TAU
                    + cos_inc_abs_max * nodem_poly.d1_max;
                let d_mp_argpp = dl_base
                    + templ_scale.abs() * templ.d1_max
                    + d_xls_extra
                    + dnodep
                    + dxincp_max * TAU;
                let d_argpp = argp_lin_rate.abs() + d_xls_extra + dnodep + dxincp_max * TAU;
                (dnodep, 0.0, d_argpp, 0.0, d_mp_argpp, 0.0)
            } else if inc_abs_max < 0.02 {
                // Near-equatorial Lyddane (e.g. geostationary satellites with `i < 1°`):
                // Reference plane is the equator `[0, 0, 1]`. Any rapid `nodep` rotation
                // only shifts 3D position by `O(inc_abs_max * r_max)`.
                out.plane_valid = true;
                out.node_angle_valid = false;
                out.w_ref = [0.0, 0.0, 1.0];
                out.p_ref = [1.0, 0.0, 0.0];
                out.q_ref = [0.0, 1.0, 0.0];
                out.node_rate_rad_per_min = 0.0;
                out.node_nonlin_rad = 0.0;
                out.delta_inc_rad = (inc_abs_max + dinc_sp_max) * controls.plane_margin_scale;
                out.sin_inc_ref_abs = 0.0;

                // Bound `r_SGP4(t)` against the smooth equatorial projection
                // `r_eq(t) = rl * R_z(xls(t) + (su_0 - argpp - mp)) e_1`.
                let eq_err_rad = inc_abs_max
                    + dinc_sp_max
                    + 1.5 * PI * inc_abs_max * inc_abs_max
                    + 3.0 * delta_y_abs_max
                    + 2.0 * (dnode_sp_max + out.delta_su_sp_rad);
                grid_jump_km += 2.0 * r_max_km * eq_err_rad;

                let dl_base = match res_l {
                    Some(rb) => rb.dl_max,
                    None => (s.mdot + s.argpdot + dmdt_sec + domdt_sec).abs(),
                };
                let d_xls_rate = dl_base
                    + s.no_unkozai.abs() * templ.d1_max
                    + nodem_poly.d1_max
                    + pl_b.d1_max
                    + pgh_b.d1_max
                    + (pinc_b.d1_max * TAU + pinc_abs_max * nodem_poly.d1_max) * sin_inc_max
                    + pinc_abs_max * TAU * dxincp_max
                    + dxincp_max * TAU;
                // In the equatorial projection, `e_vec` rotates at rate `d_argp_lon = |argpdot + domdt + nodedot + dnodt|`.
                let d_argp_lon = (s.argpdot + domdt_sec).abs()
                    + nodem_poly.d1_max
                    + pgh_b.d1_max
                    + (pinc_b.d1_max * TAU + pinc_abs_max * nodem_poly.d1_max) * sin_inc_max
                    + (sin_inc_max + pinc_abs_max) * TAU * dxincp_max;
                (0.0, 0.0, d_argp_lon, 0.0, d_xls_rate, 0.0)
            } else {
                // Rare deep-space satellite with `0.02 <= inc < 0.2` and `rho_lyd_min <= 1e-3`:
                // Stage 1 radial bound holds; skip Stages 2-4.
                return out;
            }
        };

    // 8. Stage-4 velocity (`v_max_km_s`) and acceleration (`a_max_km_s2`) bounds via `Jet2`.
    let one_m_ep2_min = 1.0 - ep_max * ep_max;
    let inv_am = Jet2::inv_pos(am_min, am_jet.d1, am_jet.d2);
    let inv_one_m_ep2 = Jet2::inv_pos(
        one_m_ep2_min,
        2.0 * ep_max * dep_max,
        2.0 * dep_max * dep_max + 2.0 * ep_max * d2ep_max,
    );
    let temp_jet = inv_am.mul(inv_one_m_ep2);

    let sin_inc_jet = Jet2 {
        val: sin_inc_max,
        d1: dxincp_max,
        d2: d2xincp_max + dxincp_max * dxincp_max,
    };
    let cos_inc_jet = Jet2 {
        val: cos_inc_abs_max,
        d1: dxincp_max,
        d2: d2xincp_max + dxincp_max * dxincp_max,
    };
    let aycof_jet = if is_deep {
        sin_inc_jet.scale(0.5 * s.j3oj2.abs())
    } else {
        Jet2::constant(s.aycof)
    };
    let xlcof_jet = if is_deep {
        let num = sin_inc_jet.mul(Jet2 {
            val: 3.0 + 5.0 * cos_inc_abs_max,
            d1: 5.0 * cos_inc_jet.d1,
            d2: 5.0 * cos_inc_jet.d2,
        });
        let den_inv = Jet2::inv_pos(1.0 + cos_inc_min, cos_inc_jet.d1, cos_inc_jet.d2);
        num.mul(den_inv).scale(0.25 * s.j3oj2.abs())
    } else {
        Jet2::constant(s.xlcof)
    };

    let delta_y_jet = temp_jet.mul(aycof_jet);

    // Equinoctial eccentricity vector `e_vec = ep*(cos argpp, sin argpp) + (0, delta_y)`.
    let v_e = libm::hypot(dep_max, ep_max * dargpp_max) + delta_y_jet.d1;
    let a_e = d2ep_max
        + ep_max * dargpp_max * dargpp_max
        + 2.0 * dep_max * dargpp_max
        + ep_max * d2argpp_max
        + delta_y_jet.d2;

    // `u = mp + argpp + temp * xlcof * axnl`.
    let axnl_jet = Jet2 {
        val: ep_max,
        d1: dep_max + ep_max * dargpp_max,
        d2: d2ep_max
            + 2.0 * dep_max * dargpp_max
            + ep_max * (d2argpp_max + dargpp_max * dargpp_max),
    };
    let u_extra_jet = temp_jet.mul(xlcof_jet).mul(axnl_jet);
    let v_u = dmp_argpp_max + u_extra_jet.d1;
    let a_u = d2mp_argpp_max + u_extra_jet.d2;

    // Exact 2D Keplerian vector `p_unit(axnl, aynl, u)` velocity & acceleration bounds.
    let s_e = 1.0 - el_max;
    let beta = betal_min;
    let one_p_b = 1.0 + beta;
    let cq1 = 1.0 / (beta * one_p_b);
    let cq2 = 3.0 * el_max / (beta * one_p_b * one_p_b)
        + (el_max * el_max * el_max * (1.0 + 3.0 * beta))
            / (beta * beta * beta * one_p_b * one_p_b * one_p_b);

    let p_v = v_u * ((1.0 + el_max) / s_e).sqrt()
        + (1.0 + el_max / one_p_b) * (v_e / s_e)
        + v_e
        + el_max * cq1 * v_e;
    let vu_s = v_u / s_e;
    let ve_s = v_e / s_e;
    let e2_rem =
        (a_u + el_max * (2.0 * vu_s * ve_s + ve_s * ve_s) + 2.0 * v_e * (vu_s + ve_s) + a_e) / s_e;
    let p_a = vu_s * vu_s
        + (2.0 * vu_s * ve_s + ve_s * ve_s)
        + (1.0 + el_max / one_p_b) * e2_rem
        + a_e
        + (el_max / one_p_b) * a_u
        + 2.0 * (el_max * (v_u + v_e) / s_e + v_e) * cq1 * v_e
        + el_max * (cq1 * a_e + cq2 * v_e * v_e);

    // `q_l = am * p_unit` (in-plane long-period position vector, Earth radii).
    let p_jet = Jet2 {
        val: 1.0 + el_max,
        d1: p_v,
        d2: p_a,
    };
    let ql_jet = am_jet.mul(p_jet);

    // Long-period 3D position `r_l = R_z(nodep) R_x(xincp) q_l`.
    let r_nodep = Jet2::rot(dnodep_max, d2nodep_max);
    let r_xincp = Jet2::rot(dxincp_max, d2xincp_max);
    let rot_lp = r_nodep.mul(r_xincp);
    let rl_3d = rot_lp.mul(ql_jet);

    // Short-period J2 perturbation `delta_r = (r / R_E) - r_l`.
    // First bound `su_0'` and `su_0''` from `q_l`.
    let su0_d1 = ql_jet.d1 / rl_min;
    let su0_d2 = ql_jet.d2 / rl_min + 2.0 * su0_d1 * su0_d1;
    let trig2u = Jet2::trig_2u(su0_d1, su0_d2);

    // `el2 = axnl^2 + aynl^2`, `1 - el2 >= 1 - el_max^2`.
    let el2_d1 = 2.0 * el_max * v_e;
    let el2_d2 = 2.0 * (v_e * v_e + el_max * a_e);
    let one_m_el2_jet = Jet2 {
        val: 1.0 - el_min * el_min,
        d1: el2_d1,
        d2: el2_d2,
    };
    let pl_jet = am_jet.mul(one_m_el2_jet);
    let inv_pl = Jet2::inv_pos(pl_min, pl_jet.d1, pl_jet.d2);
    let temp1_jet = inv_pl.scale(0.5 * s.j2);
    let temp2_jet = temp1_jet.mul(inv_pl);
    let betal_jet = Jet2::sqrt_pos(1.0 - el_max * el_max, 1.0 - el_min * el_min, el2_d1, el2_d2);

    let (con41_jet, x1mth2_jet, x7thm1_jet) = if is_deep {
        let cos2 = cos_inc_jet.mul(cos_inc_jet);
        (
            Jet2 {
                val: con41_min.abs().max(con41_max.abs()),
                d1: 3.0 * cos2.d1,
                d2: 3.0 * cos2.d2,
            },
            Jet2 {
                val: x1mth2_max,
                d1: cos2.d1,
                d2: cos2.d2,
            },
            Jet2 {
                val: x7thm1_abs_max,
                d1: 7.0 * cos2.d1,
                d2: 7.0 * cos2.d2,
            },
        )
    } else {
        (
            Jet2::constant(s.con41),
            Jet2::constant(s.x1mth2),
            Jet2::constant(s.x7thm1),
        )
    };

    // `dnode_sp = 1.5 * temp2 * cosip * sin2u`, `dinc_sp = 1.5 * temp2 * cosip * sinip * cos2u`.
    let dnode_sp = temp2_jet.mul(cos_inc_jet).mul(trig2u).scale(1.5);
    let dinc_sp = temp2_jet
        .mul(cos_inc_jet)
        .mul(sin_inc_jet)
        .mul(trig2u)
        .scale(1.5);
    let dsu_sp = temp2_jet.mul(x7thm1_jet).mul(trig2u).scale(0.25);

    // `M_sp = R_z(nodep) * [ (R_z(dnode_sp) - I)*R_x(xinc) + R_x(xincp)*(R_x(dinc_sp) - I) ]`.
    let r_xinc = Jet2::rot(dxincp_max + dinc_sp.d1, d2xincp_max + dinc_sp.d2);
    let r_xnode = Jet2::rot(dnodep_max + dnode_sp.d1, d2nodep_max + dnode_sp.d2);
    let m_sp = r_nodep.mul(
        Jet2::rot_minus_id(dnode_sp)
            .mul(r_xinc)
            .add(r_xincp.mul(Jet2::rot_minus_id(dinc_sp))),
    );
    let delta_1 = m_sp.mul(ql_jet);

    // `delta_2 = R_z(xnode) R_x(xinc) * [ (R_z(dsu_sp) - I)*q_l + f_r*R_z(dsu_sp)*q_l + f_c*R_z(dsu_sp)*e_u0 ]`.
    let r_dsu = Jet2::rot(dsu_sp.d1, dsu_sp.d2);
    let f_r = temp2_jet.mul(betal_jet).mul(con41_jet).scale(1.5);
    let f_c = temp1_jet.mul(x1mth2_jet).mul(trig2u).scale(0.5);
    let e_u0 = Jet2::rot(su0_d1, su0_d2);
    let q_diff = Jet2::rot_minus_id(dsu_sp)
        .mul(ql_jet)
        .add(f_r.mul(r_dsu).mul(ql_jet))
        .add(f_c.mul(r_dsu).mul(e_u0));
    let delta_2 = r_xnode.mul(r_xinc).mul(q_diff);

    let total_r_re = rl_3d.add(delta_1).add(delta_2);

    // Convert Earth-radii/min and Earth-radii/min^2 to km/s and km/s^2.
    let v_scale = earth_r / SECONDS_PER_MINUTE;
    let a_scale = earth_r / (SECONDS_PER_MINUTE * SECONDS_PER_MINUTE);
    let v_max_km_s = total_r_re.d1 * v_scale * (1.0 + 1.0e-12) * controls.grid_motion_scale;
    let a_max_km_s2 = total_r_re.d2 * a_scale * (1.0 + 1.0e-12) * controls.grid_motion_scale;

    if v_max_km_s.is_finite() && v_max_km_s > 0.0 {
        out.grid_valid = true;
        out.v_max_km_s = v_max_km_s;
        out.grid_jump_km = grid_jump_km * controls.grid_motion_scale;
        if c2_smooth && a_max_km_s2.is_finite() && a_max_km_s2 >= 0.0 {
            out.c2_smooth = true;
            out.a_max_km_s2 = a_max_km_s2;
        }
    }

    out
}

/// Evaluate exact Stage-2 radial bounds `[(r_pos_lo, r_pos_hi), (r_neg_lo, r_neg_hi)]`
/// for both opposite mutual nodes `u_center` (`+K`) and `u_center + pi` (`-K`).
///
/// Reuses `cos(theta + pi) = -cos(theta)` and `sin(theta + pi) = -sin(theta)`
/// so both nodes share a single set of trigonometric evaluations.
pub(crate) fn both_node_radial_bounds_km(
    b: &SatelliteWindowBounds,
    u_center: f64,
    alpha_0: f64,
) -> [(f64, f64); 2] {
    if alpha_0 >= PI {
        return [(b.r_min_km, b.r_max_km); 2];
    }
    let nu_lo = u_center - b.argp_ref_rad - (alpha_0 + b.delta_argp_rad);
    let nu_hi = u_center - b.argp_ref_rad + (alpha_0 + b.delta_argp_rad);
    let (c_min, c_max) = cos_range(nu_lo, nu_hi);
    let (s_min, s_max) = sin_range(u_center - alpha_0, u_center + alpha_0);

    [
        radial_bounds_from_trig(b, c_min, c_max, s_min, s_max),
        radial_bounds_from_trig(b, -c_max, -c_min, -s_max, -s_min),
    ]
}

fn radial_bounds_from_trig(
    b: &SatelliteWindowBounds,
    c_min: f64,
    c_max: f64,
    s_min: f64,
    s_max: f64,
) -> (f64, f64) {
    let ep_c_lo = (b.ep_min * c_min).min(b.ep_max * c_min);
    let ep_c_hi = (b.ep_min * c_max).max(b.ep_max * c_max);
    let dy_s_corners = [
        b.delta_y_min * s_min,
        b.delta_y_min * s_max,
        b.delta_y_max * s_min,
        b.delta_y_max * s_max,
    ];
    let dy_s_lo = dy_s_corners.into_iter().fold(f64::INFINITY, f64::min);
    let dy_s_hi = dy_s_corners.into_iter().fold(f64::NEG_INFINITY, f64::max);

    let q_min = (ep_c_lo + dy_s_lo).max(-b.el_max);
    let q_max = (ep_c_hi + dy_s_hi).min(b.el_max);
    if 1.0 + q_min <= 0.0 || 1.0 + q_max <= 0.0 {
        return (b.r_min_km, b.r_max_km);
    }

    let rl_lo = b.pl_min_re / (1.0 + q_max);
    let rl_hi = b.pl_max_re / (1.0 + q_min);
    let r_lo = (rl_lo * b.f_sp_min - b.dr_sp2_re) * b.earth_radius_km - b.radial_fp_eps_km;
    let r_hi = (rl_hi * b.f_sp_max + b.dr_sp2_re) * b.earth_radius_km + b.radial_fp_eps_km;
    (r_lo.max(b.r_min_km), r_hi.min(b.r_max_km))
}

/// Map a true argument-of-latitude interval `[u_center - alpha_0, u_center + alpha_0]`
/// to a linearized mean-argument-of-latitude window `(u_mean_center, u_mean_half_width)`.
///
/// Returns `None` if the resulting angular window spans at least a full revolution (`>= pi`).
pub(crate) fn node_mean_angle_window(
    b: &SatelliteWindowBounds,
    u_center: f64,
    alpha_0: f64,
) -> Option<(f64, f64)> {
    if !b.time_valid || alpha_0 >= PI {
        return None;
    }
    let (center, half) = if b.is_near_circular {
        (u_center, alpha_0 + b.max_nu_minus_m_rad + b.delta_l_rad)
    } else {
        let half_nu = alpha_0 + b.delta_phi_rad;
        if half_nu >= PI {
            return None;
        }
        let nu_lo = u_center - b.argp_ref_rad - half_nu;
        let nu_hi = u_center - b.argp_ref_rad + half_nu;
        // `M(nu, el)` is strictly increasing in `nu`, and monotone in `el` at fixed `nu`.
        let m_min =
            true_to_mean_unwrapped(nu_lo, b.el_min).min(true_to_mean_unwrapped(nu_lo, b.el_max));
        let m_max =
            true_to_mean_unwrapped(nu_hi, b.el_min).max(true_to_mean_unwrapped(nu_hi, b.el_max));
        let u_mean_lo = (b.argp_ref_rad - b.delta_phi_rad) + m_min - b.delta_l_rad;
        let u_mean_hi = (b.argp_ref_rad + b.delta_phi_rad) + m_max + b.delta_l_rad;
        (0.5 * (u_mean_lo + u_mean_hi), 0.5 * (u_mean_hi - u_mean_lo))
    };

    if !(0.0..PI).contains(&half) || !center.is_finite() {
        None
    } else {
        Some((center, half))
    }
}

/// Split-JD span in seconds (`(end - start) * 86400`), matching `astro::tca`.
pub(crate) fn window_span_seconds(start: JulianDate, end: JulianDate) -> f64 {
    (end.0 - start.0) * SECONDS_PER_DAY + (end.1 - start.1) * SECONDS_PER_DAY
}
