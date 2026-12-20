//! `ppp_res`, `model_phw`, `varerr`, `pppos` and `update_stat` for GPS
//! ionosphere-free carrier phase and code with an estimated zenith delay,
//! satellite and receiver antenna models and phase wind-up enabled.

use super::{
    bias_index, clock_index, corr_meas, GTime, PointSolution, PppObservation, RtklibPpp, CLIGHT,
    IT, NX, PI,
};
use crate::astro::math::vec3::{cross3_ref, dot3_ref};
use crate::estimation::substrate::frames::{rtklib_ecef2pos, rtklib_geodist, rtklib_satazel};
use crate::frame::Wgs84Geodetic;
use crate::precise_positioning::rtklib_filter::ppp_filter_update;
use crate::tropo::{niell_mapping, rtklib_tropmodel_m};

const OMGE: f64 = 7.292_115_146_7e-5;
const MAX_ITER: usize = 8;
const MIN_NSAT_SOL: usize = 4;
const THRES_REJECT: f64 = 4.0;
const MAX_VAR_EPH: f64 = 300.0 * 300.0;

/// The antenna and Sun models `ppp_res` evaluates for each satellite.
pub(crate) trait PppModels {
    /// `antmodel_s`: satellite antenna phase centre variation of satellite
    /// number `sat` at nadir angle `nadir_rad`, metres, first two frequencies.
    fn satellite_antenna(&mut self, sat: usize, nadir_rad: f64) -> [f64; 2];
    /// `antmodel`: receiver antenna offset and variation at `azel`, metres.
    fn receiver_antenna(&mut self, azel: [f64; 2]) -> [f64; 2];
    /// `sunmoonpos`: the Sun's ECEF position, metres, at UTC `utc`.
    fn sun_position(&mut self, utc: GTime) -> [f64; 3];
}

/// One satellite's `satposs` result.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SatelliteEphemeris {
    /// Position and velocity, ECEF metres and metres per second (`rs`).
    pub(crate) rs: [f64; 6],
    /// Clock bias and drift, seconds and seconds per second (`dts`).
    pub(crate) dts: [f64; 2],
    /// Orbit and clock variance, square metres (`var`).
    pub(crate) var: f64,
    /// Health flag, negative without an ephemeris (`svh`).
    pub(crate) svh: i32,
}

/// The inputs of one `pppos` call besides the filter state.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EpochInputs<'a> {
    /// Observation time (`obs[0].time`).
    pub(crate) obs_time: GTime,
    pub(crate) sol: PointSolution,
    pub(crate) obs: &'a [PppObservation],
    /// `pntpos` validity flag of each observed satellite (`ssat.vs`).
    pub(crate) vs: &'a [bool],
    pub(crate) ephemerides: &'a [SatelliteEphemeris],
    /// Earth tide displacement, ECEF metres (`tidedisp`).
    pub(crate) tide_m: [f64; 3],
}

/// RTKLIB solution quality of a PPP epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SolutionStatus {
    /// `SOLQ_NONE`: no PPP solution.
    None,
    /// `SOLQ_PPP`: float PPP solution.
    Ppp,
}

/// The linearized measurements of one pre-fit `ppp_res` call.
#[derive(Clone, Debug)]
pub(crate) struct PrefitMeasurements {
    pub(crate) h: Vec<f64>,
    pub(crate) v: Vec<f64>,
    pub(crate) r: Vec<f64>,
    /// Wind-up phase of each observed satellite after the call, cycles.
    pub(crate) phw: Vec<f64>,
}

/// The result of one `pppos` call.
#[derive(Clone, Debug)]
pub(crate) struct EpochOutcome {
    pub(crate) status: SolutionStatus,
    /// Number of satellites in the solution (`sol.ns`).
    pub(crate) ns: usize,
    /// The pre-fit measurements of each filter iteration.
    pub(crate) trials: Vec<PrefitMeasurements>,
}

/// RTKLIB `dot`: the products summed from the last element to the first.
///
/// Kept local: `vec3::dot3_ref` sums from the first element, so the two
/// round differently.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).rev().fold(0.0, |c, (x, y)| c + x * y)
}

/// RTKLIB `norm`: the square root of the reverse-order `dot` above, kept local
/// for the same reason.
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn normv3(a: &[f64; 3]) -> Option<[f64; 3]> {
    let r = norm(a);
    (r > 0.0).then(|| [a[0] / r, a[1] / r, a[2] / r])
}

/// `xyz2enu`, column major.
fn xyz2enu(geo: Wgs84Geodetic) -> [f64; 9] {
    let (sinp, cosp) = (libm::sin(geo.lat_rad), libm::cos(geo.lat_rad));
    let (sinl, cosl) = (libm::sin(geo.lon_rad), libm::cos(geo.lon_rad));
    [
        -sinl,
        -sinp * cosl,
        cosp * cosl,
        cosl,
        -sinp * sinl,
        cosp * sinl,
        0.0,
        cosp,
        sinp,
    ]
}

/// `sat_yaw` with the nominal yaw angle: the satellite body x and y axes.
fn sat_yaw(rs: &[f64; 6], rsun: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
    let mut ri = *rs;
    ri[3] -= OMGE * ri[1];
    ri[4] += OMGE * ri[0];
    let n = cross3_ref(&[ri[0], ri[1], ri[2]], &[ri[3], ri[4], ri[5]]);
    let p = cross3_ref(&rsun, &n);
    let es = normv3(&[rs[0], rs[1], rs[2]])?;
    let esun = normv3(&rsun)?;
    let en = normv3(&n)?;
    let ep = normv3(&p)?;
    let beta = PI / 2.0 - libm::acos(dot3_ref(&esun, &en));
    let e = libm::acos(dot3_ref(&es, &ep));
    let mut mu = PI / 2.0 + if dot3_ref(&es, &esun) <= 0.0 { -e } else { e };
    if mu < -PI / 2.0 {
        mu += 2.0 * PI;
    } else if mu >= PI / 2.0 {
        mu -= 2.0 * PI;
    }
    let yaw = if beta.abs() < 1e-12 && mu.abs() < 1e-12 {
        PI
    } else {
        libm::atan2(-libm::tan(beta), libm::sin(mu)) + PI
    };
    let ex = cross3_ref(&en, &es);
    let (cosy, siny) = (libm::cos(yaw), libm::sin(yaw));
    let exs = core::array::from_fn(|i| -siny * en[i] + cosy * ex[i]);
    let eys = core::array::from_fn(|i| -cosy * en[i] - siny * ex[i]);
    Some((exs, eys))
}

/// `model_phw`: update the wind-up phase `phw` (cycles); `false` where
/// RTKLIB has no attitude or line of sight.
fn model_phw(rs: &[f64; 6], rr: [f64; 3], rsun: [f64; 3], phw: &mut f64) -> bool {
    let Some((exs, eys)) = sat_yaw(rs, rsun) else {
        return false;
    };
    let Some(ek) = normv3(&core::array::from_fn(|i| rr[i] - rs[i])) else {
        return false;
    };
    let e = xyz2enu(rtklib_ecef2pos(rr));
    let exr = [e[1], e[4], e[7]];
    let eyr = [-e[0], -e[3], -e[6]];
    let eks = cross3_ref(&ek, &eys);
    let ekr = cross3_ref(&ek, &eyr);
    let (kxs, kxr) = (dot3_ref(&ek, &exs), dot3_ref(&ek, &exr));
    let ds: [f64; 3] = core::array::from_fn(|i| exs[i] - ek[i] * kxs - eks[i]);
    let dr: [f64; 3] = core::array::from_fn(|i| exr[i] - ek[i] * kxr + ekr[i]);
    let cosp = (dot3_ref(&ds, &dr) / norm(&ds) / norm(&dr)).clamp(-1.0, 1.0);
    let mut ph = libm::acos(cosp) / 2.0 / PI;
    if dot3_ref(&ek, &cross3_ref(&ds, &dr)) < 0.0 {
        ph = -ph;
    }
    *phw = ph + libm::floor(*phw - ph + 0.5);
    true
}

impl RtklibPpp {
    /// `varerr` for GPS signal `j` (carrier phase, code) on the first
    /// frequency, for the ionosphere-free combination.
    fn varerr(&self, el: f64, j: usize) -> f64 {
        let opt = &self.options;
        let (frq, code) = (j / 2, j % 2 == 1);
        let mut fact = if code { opt.eratio[frq] } else { 1.0 };
        if fact <= 0.0 {
            fact = opt.eratio[0];
        }
        // EFACT_GPS is 1.
        let sinel = libm::sin(el);
        let a = fact * opt.err[1];
        let b = fact * opt.err[2];
        let var = a * a + b * b / sinel / sinel;
        var * (3.0 * 3.0)
    }

    /// `trop_model_prec` for an estimated zenith delay without gradients:
    /// the slant delay and its partial derivative.
    fn trop_model_prec(time: GTime, geo: Wgs84Geodetic, azel: [f64; 2], ztd: f64) -> (f64, f64) {
        let zhd = rtklib_tropmodel_m(PI / 2.0, geo, 0.0);
        let mapping = niell_mapping(azel[1], geo.lat_rad, geo.height_m, time.time2doy());
        let (m_h, mut m_w) = (mapping.mh, mapping.mw);
        if azel[1] > 0.0 {
            let cotz = 1.0 / libm::tan(azel[1]);
            let grad_n = m_w * cotz * libm::cos(azel[0]);
            let grad_e = m_w * cotz * libm::sin(azel[0]);
            m_w += grad_n * 0.0 + grad_e * 0.0;
        }
        (m_h * zhd + m_w * (ztd - zhd), m_w)
    }

    /// `ppp_res`. Returns the measurement count of a pre-fit call
    /// (`post == 0`) with its measurements, or whether a post-fit call
    /// rejected nothing.
    #[allow(clippy::too_many_arguments)]
    fn ppp_res(
        &mut self,
        post: usize,
        inputs: &EpochInputs<'_>,
        exc: &mut [bool],
        x: &[f64],
        models: &mut dyn PppModels,
        azel: &mut [[f64; 2]],
    ) -> (usize, bool, Option<PrefitMeasurements>) {
        let obs = inputs.obs;
        let mut h = Vec::new();
        let mut v = Vec::new();
        let mut var = Vec::new();
        let mut large: Vec<(usize, usize, f64)> = Vec::new();
        let mut stat = true;
        for ssat in &mut self.ssat {
            ssat.vsat = false;
        }
        let rr: [f64; 3] = core::array::from_fn(|i| x[i] + inputs.tide_m[i]);
        let geo = rtklib_ecef2pos(rr);
        let mut dants = [0.0; 2];
        for (i, o) in obs.iter().enumerate() {
            let sat = o.sat;
            let eph = &inputs.ephemerides[i];
            let rs = [eph.rs[0], eph.rs[1], eph.rs[2]];
            let Some((r, e)) = rtklib_geodist(rr, rs) else {
                exc[i] = true;
                continue;
            };
            azel[i] = rtklib_satazel(geo, e);
            if azel[i][1] < self.options.elmin_rad {
                exc[i] = true;
                continue;
            }
            // GPS is the only selected system; `satexclude`.
            let excluded = eph.svh < 0 || eph.svh != 0 || eph.var > MAX_VAR_EPH;
            if !self.ssat[sat - 1].vs || excluded || exc[i] {
                exc[i] = true;
                continue;
            }
            let (dtrp, dtdx) = Self::trop_model_prec(inputs.obs_time, geo, azel[i], x[IT]);
            let vart = 0.01 * 0.01;
            // `satantpcv`: a satellite without a nadir angle keeps the previous terms.
            let ru: [f64; 3] = core::array::from_fn(|k| rr[k] - rs[k]);
            let rz: [f64; 3] = core::array::from_fn(|k| -rs[k]);
            if let (Some(eu), Some(ez)) = (normv3(&ru), normv3(&rz)) {
                let nadir = libm::acos(dot3_ref(&eu, &ez).clamp(-1.0, 1.0));
                dants = models.satellite_antenna(sat, nadir);
            }
            let dantr = models.receiver_antenna(azel[i]);
            let rsun = models.sun_position(inputs.sol.time.gpst_to_utc());
            if !model_phw(&eph.rs, rr, rsun, &mut self.ssat[sat - 1].phw) {
                continue;
            }
            let corrected = corr_meas(o, dantr, dants, self.ssat[sat - 1].phw);
            for j in 0..2 {
                let code = j % 2 == 1;
                let y = if code {
                    corrected.code_if_m
                } else {
                    corrected.phase_if_m
                };
                if y == 0.0 {
                    continue;
                }
                let column = v.len();
                if post == 0 {
                    h.resize((column + 1) * NX, 0.0);
                    let hc = &mut h[column * NX..];
                    hc.fill(0.0);
                    for k in 0..3 {
                        hc[k] = -e[k];
                    }
                    hc[clock_index(0)] = 1.0;
                    hc[IT] = dtdx;
                }
                let cdtr = x[clock_index(0)];
                let mut bias = 0.0;
                if !code {
                    bias = x[bias_index(sat)];
                    if bias == 0.0 {
                        continue;
                    }
                    if post == 0 {
                        h[column * NX + bias_index(sat)] = 1.0;
                    }
                }
                let (c, dion, dcb) = (0.0, 0.0, 0.0);
                let res = y - (r + cdtr - CLIGHT * eph.dts[0] + dtrp + c * dion + dcb + bias);
                if code {
                    self.ssat[sat - 1].resp = res;
                } else {
                    self.ssat[sat - 1].resc = res;
                }
                let vari = 0.0;
                let variance = self.varerr(azel[i][1], j) + (vart + c * c * vari + eph.var);
                let limit = self.options.maxinno[usize::from(code)];
                if post == 0 && limit > 0.0 && res.abs() > limit {
                    exc[i] = true;
                    self.ssat[sat - 1].rejc[0] += 1;
                    continue;
                }
                if post != 0 && res.abs() > variance.sqrt() * THRES_REJECT {
                    large.push((i, j, res));
                }
                if !code {
                    self.ssat[sat - 1].vsat = true;
                }
                v.push(res);
                var.push(variance);
            }
        }
        if post != 0 && !large.is_empty() {
            let mut worst = large[0];
            for &candidate in &large[1..] {
                if worst.2.abs() >= candidate.2.abs() {
                    continue;
                }
                worst = candidate;
            }
            let (i, j, _) = worst;
            exc[i] = true;
            self.ssat[obs[i].sat - 1].rejc[j % 2] += 1;
            stat = false;
        }
        let nv = v.len();
        if post != 0 {
            return (nv, stat, None);
        }
        h.truncate(nv * NX);
        let mut r = vec![0.0; nv * nv];
        for (k, &variance) in var.iter().enumerate() {
            r[k + k * nv] = variance;
        }
        let phw = obs.iter().map(|o| self.ssat[o.sat - 1].phw).collect();
        (nv, stat, Some(PrefitMeasurements { h, v, r, phw }))
    }

    /// `pppos` after `udstate_ppp`, `satposs` and `tidedisp`, whose
    /// results `inputs` carries, with ambiguity resolution as the stub
    /// `ppp_ar` of this revision leaves it: never fixed.
    pub(crate) fn epoch(
        &mut self,
        inputs: &EpochInputs<'_>,
        models: &mut dyn PppModels,
    ) -> EpochOutcome {
        for (o, &vs) in inputs.obs.iter().zip(inputs.vs) {
            self.ssat[o.sat - 1].vs = vs;
        }
        self.time_update(&inputs.sol, inputs.obs);
        let n = inputs.obs.len();
        let mut exc = vec![false; n];
        let mut azel = vec![[0.0; 2]; n];
        let mut trials = Vec::new();
        let mut status = SolutionStatus::None;
        let mut solved = false;
        for iteration in 0..MAX_ITER {
            let mut xp = self.x.clone();
            let mut pp = self.p.clone();
            let (nv, _, prefit) = self.ppp_res(0, inputs, &mut exc, &xp, models, &mut azel);
            let prefit = prefit.unwrap_or_else(|| unreachable!());
            if nv == 0 {
                break;
            }
            let update = ppp_filter_update(&mut xp, &mut pp, &prefit.h, &prefit.v, &prefit.r);
            trials.push(prefit);
            if update.is_err() {
                break;
            }
            let (_, accepted, _) =
                self.ppp_res(iteration + 1, inputs, &mut exc, &xp, models, &mut azel);
            if accepted {
                self.x = xp;
                self.p = pp;
                solved = true;
                break;
            }
        }
        let mut ns = 0;
        if solved {
            // `update_stat`.
            for o in inputs.obs {
                let ssat = &mut self.ssat[o.sat - 1];
                if !ssat.vsat {
                    continue;
                }
                ssat.lock += 1;
                ssat.outc = 0;
                ns += 1;
            }
            status = if ns < MIN_NSAT_SOL {
                SolutionStatus::None
            } else {
                SolutionStatus::Ppp
            };
        }
        EpochOutcome { status, ns, trials }
    }
}
