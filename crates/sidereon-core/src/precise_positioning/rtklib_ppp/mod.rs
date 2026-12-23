//! RTKLIB demo5 PPP state for GPS ionosphere-free carrier phase and code.
//!
//! The time update follows `udstate_ppp`, `udpos_ppp`, `udclk_ppp`,
//! `udtrop_ppp`, `udbias_ppp`, `corr_meas` and the slip detectors in `ppp.c`,
//! `sbstropcorr` in `sbas.c` and `readbiaf` in `preceph.c` at 75a2e562 (see
//! RTKLIB-LICENSE.txt). The measurement model and epoch follow `ppp_res`,
//! `model_phw`, `varerr`, `pppos` and `update_stat` (`residuals`), and the
//! antenna terms follow `antmodel_s` and `antmodel` (`antenna`), and the
//! Sun's position `sunmoonpos` (`sun`). The state vector has RTKLIB's layout for three
//! position states, six system clocks, one zenith delay and one carrier
//! bias per satellite number, as RTKLIB builds it with GLONASS, Galileo,
//! QZSS, BeiDou and NavIC enabled.

use crate::astro::constants::time::{SECONDS_PER_DAY, SECONDS_PER_DAY_I64};
use crate::estimation::substrate::frames::rtklib_ecef2pos;

mod antenna;
mod residuals;
mod sun;

/// RTKLIB's number of systems (`NSYS`) with every optional system enabled.
pub(crate) const NSYS: usize = 6;
/// RTKLIB's number of satellite numbers (`MAXSAT`) in the same build.
pub(crate) const MAXSAT: usize = 204;
/// Number of GPS satellite numbers (`NSATGPS`), the first in RTKLIB's order.
pub(crate) const NSATGPS: usize = 32;
/// Position states without receiver dynamics (`NP`).
const NP: usize = 3;
/// Index of the zenith total delay state (`IT`).
pub(crate) const IT: usize = NP + NSYS;
/// Number of states before the carrier biases (`NR`).
const NR: usize = IT + 1;
/// Full state dimension (`NX`).
pub(crate) const NX: usize = NR + MAXSAT;

const CLIGHT: f64 = 299_792_458.0;
const PI: f64 = core::f64::consts::PI;
const R2D: f64 = 180.0 / PI;
const VAR_POS: f64 = 60.0 * 60.0;
const VAR_CLK: f64 = 60.0 * 60.0;
const VAR_BIAS: f64 = 60.0 * 60.0;
const THRES_MW_JUMP: f64 = 10.0;
const LLI_SLIP: u8 = 0x01;
const LLI_HALFC: u8 = 0x02;

/// State index of the system clock `system` (`IC`).
pub(crate) const fn clock_index(system: usize) -> usize {
    NP + system
}

/// State index of the ionosphere-free carrier bias of satellite number `sat` (`IB`).
pub(crate) const fn bias_index(sat: usize) -> usize {
    NR + sat - 1
}

/// RTKLIB PPP positioning mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PppMode {
    /// `PMODE_PPP_KINEMA` without receiver dynamics.
    Kinematic,
    /// `PMODE_PPP_STATIC`.
    Static,
}

/// The processing options `pppos` reads, with `prcopt_default` values.
#[derive(Clone, Debug)]
pub(crate) struct PppOptions {
    pub(crate) mode: PppMode,
    /// Bias reset outage count (`maxout`).
    pub(crate) maxout: u32,
    /// Geometry-free slip threshold, metres (`thresslip`).
    pub(crate) thresslip: f64,
    /// Process noise standard deviations (`prn`): bias, ionosphere,
    /// troposphere, horizontal and vertical acceleration, position.
    pub(crate) prn: [f64; 6],
    /// Elevation mask, radians (`elmin`).
    pub(crate) elmin_rad: f64,
    /// Code to carrier error ratios (`eratio`).
    pub(crate) eratio: [f64; 4],
    /// Measurement error terms (`err`).
    pub(crate) err: [f64; 8],
    /// Pre-fit residual limits for carrier phase and code, metres (`maxinno`).
    pub(crate) maxinno: [f64; 2],
}

impl PppOptions {
    pub(crate) fn new(mode: PppMode) -> Self {
        Self {
            mode,
            maxout: 20,
            thresslip: 0.05,
            prn: [1e-4, 1e-3, 1e-4, 1e-1, 1e-2, 0.0],
            elmin_rad: 15.0 * (PI / 180.0),
            eratio: [300.0; 4],
            err: [100.0, 0.003, 0.003, 0.0, 1.0, 52.0, 0.0, 0.0],
            maxinno: [5.0, 30.0],
        }
    }
}

/// An RTKLIB `gtime_t`: whole `time_t` seconds and a fraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GTime {
    pub(crate) time: i64,
    pub(crate) sec: f64,
}

impl GTime {
    /// `timeadd`.
    pub(crate) fn add(self, seconds: f64) -> Self {
        let sec = self.sec + seconds;
        let whole = libm::floor(sec);
        Self {
            time: self.time + whole as i64,
            sec: sec - whole,
        }
    }

    /// `gpst2utc` for a time after the leap second of 2017-01-01.
    pub(crate) fn gpst_to_utc(self) -> Self {
        self.add(-18.0)
    }

    /// `time2doy`: day of year, from 1.0 at the start of 1 January.
    fn time2doy(self) -> f64 {
        let days = self.time.div_euclid(SECONDS_PER_DAY_I64);
        let start = days_from_civil(civil_year(days)) * SECONDS_PER_DAY_I64;
        ((self.time - start) as f64 + self.sec) / SECONDS_PER_DAY + 1.0
    }
}

// Year of a day count from 1970-01-01 (proleptic Gregorian).
fn civil_year(days: i64) -> i64 {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    yoe + era * 400 + i64::from(mp >= 10)
}

// Day count of 1 January of `year` from 1970-01-01.
fn days_from_civil(year: i64) -> i64 {
    let y = year - 1;
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = 306;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// One satellite's observations on the first two frequencies, as `obsd_t`
/// holds them, with the code bias `corr_meas` adds to each pseudorange.
#[derive(Clone, Debug)]
pub(crate) struct PppObservation {
    /// RTKLIB satellite number.
    pub(crate) sat: usize,
    /// Carrier frequency of each signal (`sat2freq`), zero when unknown.
    pub(crate) freq_hz: [f64; 2],
    /// Carrier phase, cycles; zero when missing.
    pub(crate) carrier_cycles: [f64; 2],
    /// Pseudorange, metres; zero when missing.
    pub(crate) pseudorange_m: [f64; 2],
    /// Loss-of-lock indicators.
    pub(crate) lli: [u8; 2],
    /// `nav->cbias` entry for a signal whose code bias index is positive.
    pub(crate) code_bias_m: [Option<f64>; 2],
}

/// The solution `pppos` receives from `rtkpos` after `pntpos`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PointSolution {
    /// Solution time (`sol.time`).
    pub(crate) time: GTime,
    /// Interval from the previous solution time, seconds (`tt`).
    pub(crate) tt: f64,
    /// Receiver position, ECEF metres (`sol.rr`).
    pub(crate) rr: [f64; 3],
    /// GPS receiver clock, seconds (`sol.dtr[0]`).
    pub(crate) dtr: f64,
}

/// Per-satellite filter bookkeeping (`ssat_t`).
#[derive(Clone, Debug, Default)]
pub(crate) struct SatelliteState {
    pub(crate) gf: f64,
    pub(crate) mw: f64,
    pub(crate) outc: u32,
    pub(crate) slip: [u8; 2],
    /// Whether `pntpos` used the satellite (`vs`).
    pub(crate) vs: bool,
    /// Whether the last `ppp_res` call kept its carrier phase (`vsat[0]`).
    pub(crate) vsat: bool,
    /// Last carrier phase and code residuals, metres (`resc`, `resp`).
    pub(crate) resc: f64,
    pub(crate) resp: f64,
    /// Carrier phase wind-up, cycles (`phw`).
    pub(crate) phw: f64,
    pub(crate) rejc: [u32; 2],
    pub(crate) lock: u32,
}

/// RTKLIB PPP filter state (`rtk_t`).
#[derive(Clone, Debug)]
pub(crate) struct RtklibPpp {
    pub(crate) options: PppOptions,
    pub(crate) x: Vec<f64>,
    pub(crate) p: Vec<f64>,
    pub(crate) ssat: Vec<SatelliteState>,
}

/// Antenna- and bias-corrected ionosphere-free measurements (`corr_meas`),
/// metres; zero where `corr_meas` forms none.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CorrectedMeasurements {
    pub(crate) phase_if_m: f64,
    pub(crate) code_if_m: f64,
}

/// `corr_meas` with the SNR mask disabled and code biases from a file.
pub(crate) fn corr_meas(
    obs: &PppObservation,
    dantr: [f64; 2],
    dants: [f64; 2],
    phw: f64,
) -> CorrectedMeasurements {
    let mut l = [0.0; 2];
    let mut p = [0.0; 2];
    let freq = obs.freq_hz;
    for i in 0..2 {
        if freq[i] == 0.0 || obs.carrier_cycles[i] == 0.0 || obs.pseudorange_m[i] == 0.0 {
            continue;
        }
        l[i] =
            obs.carrier_cycles[i] * CLIGHT / freq[i] - dants[i] - dantr[i] - phw * CLIGHT / freq[i];
        p[i] = obs.pseudorange_m[i] - dants[i] - dantr[i];
        if let Some(bias) = obs.code_bias_m[i] {
            p[i] += bias;
        }
    }
    let mut out = CorrectedMeasurements {
        phase_if_m: 0.0,
        code_if_m: 0.0,
    };
    // With two frequencies, a missing second phase selects the absent third
    // frequency, whose frequency is zero.
    if freq[0] == 0.0 || l[1] == 0.0 || freq[1] == 0.0 {
        return out;
    }
    let (f1, f2) = (freq[0], freq[1]);
    let c1 = f1 * f1 / (f1 * f1 - f2 * f2);
    let c2 = -(f2 * f2) / (f1 * f1 - f2 * f2);
    if l[0] != 0.0 && l[1] != 0.0 {
        out.phase_if_m = c1 * l[0] + c2 * l[1];
    }
    if p[0] != 0.0 && p[1] != 0.0 {
        out.code_if_m = c1 * p[0] + c2 * p[1];
    }
    out
}

fn gfmeas(obs: &PppObservation) -> f64 {
    let [f1, f2] = obs.freq_hz;
    let [l1, l2] = obs.carrier_cycles;
    if f1 == 0.0 || f2 == 0.0 || l1 == 0.0 || l2 == 0.0 {
        return 0.0;
    }
    (l1 / f1 - l2 / f2) * CLIGHT
}

fn mwmeas(obs: &PppObservation) -> f64 {
    let [f1, f2] = obs.freq_hz;
    let [l1, l2] = obs.carrier_cycles;
    let [p1, p2] = obs.pseudorange_m;
    if f1 == 0.0 || f2 == 0.0 || l1 == 0.0 || l2 == 0.0 || p1 == 0.0 || p2 == 0.0 {
        return 0.0;
    }
    (l1 - l2) * CLIGHT / (f1 - f2) - (f1 * p1 + f2 * p2) / (f1 + f2)
}

/// `sbstropcorr` at the zenith: the MOPS slant delay and its variance at
/// `pos` (latitude, longitude, radians; height, metres), evaluated without
/// the previous call's cached zenith delays.
pub(crate) fn sbstropcorr_zenith(time: GTime, pos: [f64; 3]) -> (f64, f64) {
    const K1: f64 = 77.604;
    const K2: f64 = 382_000.0;
    const RD: f64 = 287.054;
    const GM: f64 = 9.784;
    const G: f64 = 9.80665;
    let elevation = PI / 2.0;
    if pos[2] < -100.0 || 10_000.0 < pos[2] || elevation <= 0.0 {
        return (0.0, 0.0);
    }
    let mut met = getmet(pos[0] * R2D);
    let day0 = if pos[0] >= 0.0 { 28.0 } else { 211.0 };
    let c = libm::cos(2.0 * PI * (time.time2doy() - day0) / 365.25);
    for i in 0..5 {
        met[i] -= met[i + 5] * c;
    }
    let mut zh = 1e-6 * K1 * RD * met[0] / GM;
    let mut zw = 1e-6 * K2 * RD / (GM * (met[4] + 1.0) - met[3] * RD) * met[2] / met[1];
    let h = pos[2];
    zh *= libm::pow(1.0 - met[3] * h / met[1], G / (RD * met[3]));
    zw *= libm::pow(
        1.0 - met[3] * h / met[1],
        (met[4] + 1.0) * G / (RD * met[3]) - 1.0,
    );
    let sinel = libm::sin(elevation);
    let m = 1.001 / libm::sqrt(0.002001 + sinel * sinel);
    (((zh + zw) * m), 0.12 * 0.12 * m * m)
}

fn getmet(lat_deg: f64) -> [f64; 10] {
    const METPRM: [[f64; 10]; 5] = [
        [
            1013.25, 299.65, 26.31, 6.30E-3, 2.77, 0.00, 0.00, 0.00, 0.00E-3, 0.00,
        ],
        [
            1017.25, 294.15, 21.79, 6.05E-3, 3.15, -3.75, 7.00, 8.85, 0.25E-3, 0.33,
        ],
        [
            1015.75, 283.15, 11.66, 5.58E-3, 2.57, -2.25, 11.00, 7.24, 0.32E-3, 0.46,
        ],
        [
            1011.75, 272.15, 6.78, 5.39E-3, 1.81, -1.75, 15.00, 5.36, 0.81E-3, 0.74,
        ],
        [
            1013.00, 263.65, 4.11, 4.53E-3, 1.55, -0.50, 14.50, 3.39, 0.62E-3, 0.30,
        ],
    ];
    let lat = lat_deg.abs();
    if lat <= 15.0 {
        return METPRM[0];
    }
    if lat >= 75.0 {
        return METPRM[4];
    }
    // `lat` lies in (15, 75), so the row index is 1 to 4.
    let j = (lat / 15.0) as usize;
    let a = (lat - j as f64 * 15.0) / 15.0;
    core::array::from_fn(|i| (1.0 - a) * METPRM[j - 1][i] + a * METPRM[j][i])
}

impl RtklibPpp {
    pub(crate) fn new(options: PppOptions) -> Self {
        Self {
            options,
            x: vec![0.0; NX],
            p: vec![0.0; NX * NX],
            ssat: vec![SatelliteState::default(); MAXSAT],
        }
    }

    fn initx(&mut self, xi: f64, var: f64, i: usize) {
        self.x[i] = xi;
        for j in 0..NX {
            self.p[i + j * NX] = 0.0;
        }
        for j in 0..NX {
            self.p[j + i * NX] = 0.0;
        }
        self.p[i + i * NX] = var;
    }

    /// `udstate_ppp`: the time update before an epoch's measurement update.
    pub(crate) fn time_update(&mut self, sol: &PointSolution, obs: &[PppObservation]) {
        self.udpos(sol);
        self.udclk(sol);
        self.udtrop(sol);
        self.udbias(sol, obs);
    }

    fn udpos(&mut self, sol: &PointSolution) {
        let norm = (0..3)
            .fold(0.0, |sum, i| sum + self.x[i] * self.x[i])
            .sqrt();
        if norm <= 0.0 {
            for i in 0..3 {
                self.initx(sol.rr[i], VAR_POS, i);
            }
        }
        match self.options.mode {
            PppMode::Static => {
                let prn = self.options.prn[5];
                for i in 0..3 {
                    self.p[i * (1 + NX)] += prn * prn * sol.tt.abs();
                }
            }
            PppMode::Kinematic => {
                for i in 0..3 {
                    self.initx(sol.rr[i], VAR_POS, i);
                }
            }
        }
    }

    fn udclk(&mut self, sol: &PointSolution) {
        // Precise ephemerides are in GPS time; every system takes the GPS clock.
        for i in 0..NSYS {
            self.initx(CLIGHT * sol.dtr, VAR_CLK, clock_index(i));
        }
    }

    fn udtrop(&mut self, sol: &PointSolution) {
        if self.x[IT] == 0.0 {
            let geo = rtklib_ecef2pos(sol.rr);
            let (ztd, var) = sbstropcorr_zenith(sol.time, [geo.lat_rad, geo.lon_rad, geo.height_m]);
            self.initx(ztd, var, IT);
        } else {
            let prn = self.options.prn[2];
            self.p[IT + IT * NX] += prn * prn * sol.tt.abs();
        }
    }

    fn detect_slips(&mut self, obs: &[PppObservation]) {
        for ssat in &mut self.ssat {
            ssat.slip = [0; 2];
        }
        for o in obs {
            for j in 0..2 {
                if o.carrier_cycles[j] == 0.0 || o.lli[j] & (LLI_SLIP | LLI_HALFC) == 0 {
                    continue;
                }
                self.ssat[o.sat - 1].slip[j] = LLI_SLIP;
            }
        }
        let thresslip = self.options.thresslip;
        for o in obs {
            let g1 = gfmeas(o);
            if g1 == 0.0 {
                continue;
            }
            let ssat = &mut self.ssat[o.sat - 1];
            let g0 = core::mem::replace(&mut ssat.gf, g1);
            if g0 != 0.0 && (g1 - g0).abs() > thresslip {
                ssat.slip.iter_mut().for_each(|s| *s |= LLI_SLIP);
            }
        }
        for o in obs {
            let w1 = mwmeas(o);
            if w1 == 0.0 {
                continue;
            }
            let ssat = &mut self.ssat[o.sat - 1];
            let w0 = core::mem::replace(&mut ssat.mw, w1);
            if w0 != 0.0 && (w1 - w0).abs() > THRES_MW_JUMP {
                ssat.slip.iter_mut().for_each(|s| *s |= LLI_SLIP);
            }
        }
    }

    fn udbias(&mut self, sol: &PointSolution, obs: &[PppObservation]) {
        self.detect_slips(obs);
        for sat in 1..=MAXSAT {
            let ssat = &mut self.ssat[sat - 1];
            ssat.outc = ssat.outc.wrapping_add(1);
            if ssat.outc > self.options.maxout {
                self.initx(0.0, 0.0, bias_index(sat));
            }
        }
        let mut offset = 0.0;
        let mut k = 0_u32;
        let mut bias = Vec::with_capacity(obs.len());
        let mut slip = Vec::with_capacity(obs.len());
        for o in obs {
            let j = bias_index(o.sat);
            let corrected = corr_meas(o, [0.0; 2], [0.0; 2], 0.0);
            let b = corrected.phase_if_m - corrected.code_if_m;
            let s = self.ssat[o.sat - 1].slip.iter().any(|&s| s != 0);
            bias.push(b);
            slip.push(s);
            if self.x[j] == 0.0 || s || b == 0.0 {
                continue;
            }
            offset += b - self.x[j];
            k += 1;
        }
        if k >= 2 && (offset / f64::from(k)).abs() > 0.0005 * CLIGHT {
            for sat in 1..=MAXSAT {
                let j = bias_index(sat);
                if self.x[j] != 0.0 {
                    self.x[j] += offset / f64::from(k);
                }
            }
        }
        let prn = self.options.prn[0];
        for (i, o) in obs.iter().enumerate() {
            let j = bias_index(o.sat);
            self.p[j + j * NX] += prn * prn * sol.tt.abs();
            if bias[i] == 0.0 || (self.x[j] != 0.0 && !slip[i]) {
                continue;
            }
            self.initx(bias[i], VAR_BIAS, j);
        }
    }
}

/// GPS code biases as RTKLIB `readbiaf` accumulates them in `nav->cbias`
/// for satellite numbers 1 to 32: two frequencies by three code indices.
///
/// Lines are read as `fgets` reads them into a 256-byte buffer. A line that
/// names a code RTKLIB has no table entry for, or a differential bias whose
/// target is the reference code, is skipped; `readbiaf` writes such a value
/// before the start of its row.
pub(crate) fn read_gps_code_biases(text: &[u8]) -> [[[f64; 3]; 2]; NSATGPS] {
    let mut cbias = [[[0.0; 3]; 2]; NSATGPS];
    for chunk in fgets_chunks(text, 255) {
        let Some([bias, _svn, prn, obs1, obs2]) = scan_tokens(chunk, [4, 5, 4, 4, 4]) else {
            continue;
        };
        if obs1.first() != Some(&b'C') {
            continue;
        }
        let value = str2num(chunk, 70, 21);
        if value == 0.0 {
            continue;
        }
        let Some(sat) = gps_satellite_number(prn) else {
            continue;
        };
        let freq = match obs1.get(1) {
            Some(b'1') => 0,
            Some(b'2') => 1,
            _ => continue,
        };
        let Some(ix1) = gps_code_bias_index(&obs1[1..]) else {
            continue;
        };
        let row = &mut cbias[sat - 1][freq];
        match bias {
            b"OSB" => {
                if ix1 == 0 {
                    for entry in row.iter_mut() {
                        *entry += value * 1e-9 * CLIGHT;
                    }
                } else {
                    row[ix1 - 1] -= value * 1e-9 * CLIGHT;
                }
            }
            b"DSB" => {
                if obs1.get(1) != obs2.get(1) {
                    continue;
                }
                let Some(ix2) = gps_code_bias_index(&obs2[1..]) else {
                    continue;
                };
                if ix1 == 0 && ix2 > 0 {
                    row[ix2 - 1] = value * 1e-9 * CLIGHT;
                } else if ix2 == 0 && ix1 > 0 {
                    row[ix1 - 1] = -value * 1e-9 * CLIGHT;
                }
            }
            _ => {}
        }
    }
    cbias
}

/// RTKLIB's GPS `code_bias_ix` entry for a two-character code, where it has one.
pub(crate) fn gps_code_bias_index(code: &[u8]) -> Option<usize> {
    match code {
        b"1W" | b"2W" => Some(0),
        b"1C" | b"2L" => Some(1),
        b"1L" | b"2S" => Some(2),
        b"1X" | b"2X" => Some(3),
        _ => None,
    }
}

fn gps_satellite_number(id: &[u8]) -> Option<usize> {
    let digits = match id.first() {
        Some(b'G') => &id[1..],
        _ => id,
    };
    let text = core::str::from_utf8(digits).ok()?;
    let prn: usize = scan_int(text)?;
    (1..=NSATGPS).contains(&prn).then_some(prn)
}

// `sscanf("%d")`: optional leading whitespace, sign and the longest digit run.
fn scan_int(text: &str) -> Option<usize> {
    let text = text.trim_start();
    let end = text
        .char_indices()
        .find(|&(i, c)| !(c.is_ascii_digit() || (i == 0 && c == '+')))
        .map_or(text.len(), |(i, _)| i);
    text[..end].trim_start_matches('+').parse().ok()
}

// The pieces `fgets` returns for a buffer of `capacity + 1` bytes.
fn fgets_chunks(bytes: &[u8], capacity: usize) -> impl Iterator<Item = &[u8]> {
    let mut rest = bytes;
    core::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let line_end = rest
            .iter()
            .position(|&b| b == b'\n')
            .map_or(rest.len(), |i| i + 1);
        let end = line_end.min(capacity);
        let (chunk, tail) = rest.split_at(end);
        rest = tail;
        Some(chunk)
    })
}

// `sscanf` with a sequence of `%Ns` conversions separated by spaces.
fn scan_tokens<const N: usize>(line: &[u8], widths: [usize; N]) -> Option<[&[u8]; N]> {
    let mut pos = 0;
    let mut tokens = [&line[..0]; N];
    for (token, width) in tokens.iter_mut().zip(widths) {
        while pos < line.len() && line[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start = pos;
        while pos < line.len() && pos - start < width && !line[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos == start {
            return None;
        }
        *token = &line[start..pos];
    }
    Some(tokens)
}

// RTKLIB `str2num`: `n` characters from column `i`, `d` and `D` read as `E`.
fn str2num(line: &[u8], i: usize, n: usize) -> f64 {
    if line.len() < i {
        return 0.0;
    }
    let field: String = line[i..]
        .iter()
        .take(n)
        .take_while(|&&b| b != 0)
        .map(|&b| {
            if b == b'd' || b == b'D' {
                'E'
            } else {
                b as char
            }
        })
        .collect();
    scan_double(&field).unwrap_or(0.0)
}

// `sscanf("%lf")` for a decimal field: the longest prefix that parses.
fn scan_double(text: &str) -> Option<f64> {
    let text = text.trim_start();
    let end = text
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(text.len());
    let token = &text[..end];
    (1..=token.len())
        .rev()
        .find_map(|len| token.get(..len)?.parse::<f64>().ok())
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests;
