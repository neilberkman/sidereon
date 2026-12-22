//! Regression and binary64 exponent-range sweep tests for SPK segment types
//! 1, 5, 8, 9, 12, 13, 14, 15, 17, 18 and 19.
//!
//! Polynomial and MDA types (1, 8, 9, 12, 13, 14, 18, 19) are verified against
//! exact `BigRational` evaluation of the stored segment records. Conic and
//! two-body types (5, 15, 17) are verified against an independent 128-bit
//! extended-exponent floating-point (`Hp`) reference implementation.

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

type EvalFn =
    fn(&[u8], DafByteOrder, &SpkSegmentDescriptor, f64) -> Result<SpkStateVector, SpkError>;

fn pow2(exp: i32) -> f64 {
    libm::ldexp(1.0, exp)
}
use sidereon_core::astro::spk::{
    evaluate_type12_state, evaluate_type13_state, evaluate_type14_state, evaluate_type15_state,
    evaluate_type17_state, evaluate_type18_state, evaluate_type19_state, evaluate_type1_state,
    evaluate_type21_state, evaluate_type5_state, evaluate_type8_state, evaluate_type9_state,
    DafByteOrder, SpkError, SpkSegmentDescriptor, SpkStateVector,
};

// ============================================================================
// Segment builders (in-memory DAF word slices + descriptor)
// ============================================================================

fn encode_words(words: &[f64], order: DafByteOrder) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 8);
    for &word in words {
        match order {
            DafByteOrder::LittleEndian => bytes.extend_from_slice(&word.to_le_bytes()),
            DafByteOrder::BigEndian => bytes.extend_from_slice(&word.to_be_bytes()),
        }
    }
    bytes
}

fn make_descriptor(
    data_type: i32,
    start_et: f64,
    stop_et: f64,
    word_count: usize,
) -> SpkSegmentDescriptor {
    SpkSegmentDescriptor {
        name: format!("SYNTH TYPE {data_type}"),
        start_et,
        stop_et,
        target: 71001,
        center: 0,
        frame: 1,
        data_type,
        start_address: 1,
        end_address: i32::try_from(word_count).expect("word count fits i32"),
    }
}

fn build_type1(
    lines: &[[f64; 71]],
    epochs: &[f64],
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    assert_eq!(lines.len(), epochs.len());
    let n = epochs.len();
    let mut words = Vec::with_capacity(n * 72 + n / 100 + 1);
    for line in lines {
        words.extend_from_slice(line);
    }
    words.extend_from_slice(epochs);
    for idx in (99..n).step_by(100) {
        words.push(epochs[idx]);
    }
    words.push(n as f64);
    let desc = make_descriptor(1, start_et, stop_et, words.len());
    (encode_words(&words, order), desc)
}

fn build_type5(
    gm: f64,
    states: &[[f64; 6]],
    epochs: &[f64],
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    assert_eq!(states.len(), epochs.len());
    let n = states.len();
    let mut words = Vec::with_capacity(n * 7 + n / 100 + 2);
    for s in states {
        words.extend_from_slice(s);
    }
    words.extend_from_slice(epochs);
    for idx in (99..n).step_by(100) {
        words.push(epochs[idx]);
    }
    words.push(gm);
    words.push(n as f64);
    let desc = make_descriptor(5, start_et, stop_et, words.len());
    (encode_words(&words, order), desc)
}

#[allow(clippy::too_many_arguments)]
fn build_type8_or_12(
    data_type: i32,
    start: f64,
    step: f64,
    degree_word: usize,
    states: &[[f64; 6]],
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    let mut words = Vec::with_capacity(states.len() * 6 + 4);
    for s in states {
        words.extend_from_slice(s);
    }
    words.push(start);
    words.push(step);
    words.push(degree_word as f64);
    words.push(states.len() as f64);
    let desc = make_descriptor(data_type, start_et, stop_et, words.len());
    (encode_words(&words, order), desc)
}

fn build_type9_or_13(
    data_type: i32,
    degree_word: usize,
    states: &[[f64; 6]],
    epochs: &[f64],
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    assert_eq!(states.len(), epochs.len());
    let n = states.len();
    let ndir = (n - 1) / 100;
    let mut words = Vec::with_capacity(n * 7 + ndir + 2);
    for s in states {
        words.extend_from_slice(s);
    }
    words.extend_from_slice(epochs);
    for idx in 0..ndir {
        words.push(epochs[(idx + 1) * 100 - 1]);
    }
    words.push(degree_word as f64);
    words.push(n as f64);
    let desc = make_descriptor(data_type, start_et, stop_et, words.len());
    (encode_words(&words, order), desc)
}

fn build_type14(
    ncoeff: usize,
    packets: &[Vec<f64>],
    ref_epochs: &[f64],
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    let npkt = packets.len();
    assert_eq!(npkt, ref_epochs.len());
    let pktsz = 6 * ncoeff + 2;
    let nrdr = (npkt - 1) / 100;
    let mut words = Vec::new();
    words.push(ncoeff as f64);
    for pkt in packets {
        assert_eq!(pkt.len(), pktsz);
        words.extend_from_slice(pkt);
    }
    let refbas = words.len();
    words.extend_from_slice(ref_epochs);
    let rdrbas = words.len();
    for idx in 0..nrdr {
        words.push(ref_epochs[(idx + 1) * 100 - 1]);
    }
    // 17-word SPICE generic segment metadata (1-based offsets relative to start - 1).
    let meta: [usize; 17] = [
        0,      // CONBAS
        1,      // NCON
        rdrbas, // RDRBAS
        nrdr,   // NRDR
        3,      // RDRTYP (explicit, lower-bound inclusive)
        refbas, // REFBAS
        npkt,   // NREF
        0,      // PDRBAS
        0,      // NPDR
        0,      // PDRTYP (fixed packet size)
        1,      // PKTBAS
        npkt,   // NPKT
        0,      // RSV1
        0,      // RSV2
        pktsz,  // PKTSZ
        0,      // PKTOFF
        17,     // METASZ
    ];
    for m in meta {
        words.push(m as f64);
    }
    let desc = make_descriptor(14, start_et, stop_et, words.len());
    (encode_words(&words, order), desc)
}

fn build_type15(
    rec: [f64; 16],
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    let desc = make_descriptor(15, start_et, stop_et, 16);
    (encode_words(&rec, order), desc)
}

fn build_type17(
    rec: [f64; 12],
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    let desc = make_descriptor(17, start_et, stop_et, 12);
    (encode_words(&rec, order), desc)
}

fn build_type18(
    subtype: usize,
    window: usize,
    packets: &[Vec<f64>],
    epochs: &[f64],
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    let n = packets.len();
    assert_eq!(n, epochs.len());
    let ndir = (n - 1) / 100;
    let mut words = Vec::new();
    for pkt in packets {
        words.extend_from_slice(pkt);
    }
    words.extend_from_slice(epochs);
    for idx in 0..ndir {
        words.push(epochs[(idx + 1) * 100 - 1]);
    }
    words.push(subtype as f64);
    words.push(window as f64);
    words.push(n as f64);
    let desc = make_descriptor(18, start_et, stop_et, words.len());
    (encode_words(&words, order), desc)
}

struct Type19Mini<'a> {
    subtype: usize,
    window: usize,
    packets: &'a [Vec<f64>],
    epochs: &'a [f64],
}

fn build_type19(
    minis: &[Type19Mini<'_>],
    bounds: &[f64],
    select_last: bool,
    start_et: f64,
    stop_et: f64,
    order: DafByteOrder,
) -> (Vec<u8>, SpkSegmentDescriptor) {
    assert_eq!(bounds.len(), minis.len() + 1);
    let mut words = Vec::new();
    let mut ptrs = Vec::with_capacity(minis.len() + 1);
    for mini in minis {
        ptrs.push(words.len() + 1);
        let npkt = mini.packets.len();
        assert_eq!(npkt, mini.epochs.len());
        let ndir = (npkt - 1) / 100;
        for pkt in mini.packets {
            words.extend_from_slice(pkt);
        }
        words.extend_from_slice(mini.epochs);
        for idx in 0..ndir {
            words.push(mini.epochs[(idx + 1) * 100 - 1]);
        }
        words.push(mini.subtype as f64);
        words.push(mini.window as f64);
        words.push(npkt as f64);
    }
    ptrs.push(words.len() + 1);
    let n = minis.len();
    let ndir = n / 100;
    words.extend_from_slice(bounds);
    for idx in 0..ndir {
        words.push(bounds[(idx + 1) * 100 - 1]);
    }
    for p in ptrs {
        words.push(p as f64);
    }
    words.push(if select_last { 1.0 } else { -1.0 });
    words.push(n as f64);
    let desc = make_descriptor(19, start_et, stop_et, words.len());
    (encode_words(&words, order), desc)
}

// ============================================================================
// Independent exact BigRational polynomial references
// ============================================================================

fn rat(v: f64) -> BigRational {
    BigRational::from_float(v).expect("finite f64")
}

/// Independent Lagrange interpolant via direct barycentric/Lagrange basis sum in Q.
fn ref_lagrange_exact(times: &[BigRational], ys: &[f64], x: &BigRational) -> f64 {
    if let Some(i) = times.iter().position(|t| t == x) {
        return ys[i];
    }
    let n = times.len();
    let mut sum = BigRational::zero();
    for i in 0..n {
        let mut basis = BigRational::from_integer(1.into());
        for j in 0..n {
            if i != j {
                basis *= (x - &times[j]) / (&times[i] - &times[j]);
            }
        }
        sum += rat(ys[i]) * basis;
    }
    sum.to_f64().unwrap_or(f64::NAN)
}

/// Independent Hermite interpolant via explicit Hermite basis functions H_i, K_i in Q.
fn ref_hermite_exact(times: &[BigRational], ys: &[[f64; 2]], x: &BigRational) -> (f64, f64) {
    if let Some(i) = times.iter().position(|t| t == x) {
        return (ys[i][0], ys[i][1]);
    }
    let n = times.len();
    let two = BigRational::from_integer(2.into());
    let one = BigRational::from_integer(1.into());
    let mut val = BigRational::zero();
    let mut der = BigRational::zero();
    for i in 0..n {
        let mut li = one.clone();
        let mut si = BigRational::zero();
        let mut ui = BigRational::zero();
        for j in 0..n {
            if i != j {
                let num = x - &times[j];
                let den = &times[i] - &times[j];
                li *= &num / &den;
                si += &one / &den;
                ui += &one / &num;
            }
        }
        let li2 = &li * &li;
        let dx = x - &times[i];
        let factor = &one - &two * &dx * &si;
        let hi = &factor * &li2;
        let ki = &dx * &li2;
        let dhi = (&two * &factor * &ui - &two * &si) * &li2;
        let dki = (&one + &two * &dx * &ui) * &li2;
        let yi = rat(ys[i][0]);
        let dyi = rat(ys[i][1]);
        val += &yi * hi + &dyi * ki;
        der += yi * dhi + dyi * dki;
    }
    (
        val.to_f64().unwrap_or(f64::NAN),
        der.to_f64().unwrap_or(f64::NAN),
    )
}

/// Direct binary64 `LGRINT` recurrence returning `None` if any intermediate overflows.
fn ref_lagrange_unequal_f64(times: &[f64], ys: &[f64], x: f64) -> Option<f64> {
    let n = times.len();
    let mut work = ys.to_vec();
    for j in 1..n {
        for i in 0..n - j {
            let denom = times[i] - times[i + j];
            let c1 = x - times[i + j];
            let c2 = times[i] - x;
            let p1 = c1 * work[i];
            let p2 = c2 * work[i + 1];
            let num = p1 + p2;
            let next = num / denom;
            if denom == 0.0
                || ![denom, c1, c2, p1, p2, num, next]
                    .iter()
                    .all(|v| v.is_finite())
            {
                return None;
            }
            work[i] = next;
        }
    }
    Some(work[0])
}

/// Direct binary64 `HRMINT` recurrence returning `None` if any active intermediate overflows.
fn ref_hermite_unequal_f64(
    times: &[f64],
    ys: &[[f64; 2]],
    x: f64,
    need_derivative: bool,
) -> Option<(f64, f64)> {
    let n = times.len();
    let mut val = vec![0.0; 2 * n];
    let mut der = vec![0.0; 2 * n];
    for (i, &[y, dy]) in ys.iter().enumerate() {
        val[2 * i] = y;
        val[2 * i + 1] = dy;
    }
    for i in 0..n - 1 {
        let left = 2 * i;
        let c1 = times[i + 1] - x;
        let c2 = x - times[i];
        let denom = times[i + 1] - times[i];
        let vl = val[left];
        let vn = val[left + 2];
        let p1 = c1 * vl;
        let p2 = c2 * vn;
        let blend = p1 + p2;
        let v1 = blend / denom;
        der[left] = val[left + 1];
        if denom == 0.0
            || ![denom, c1, c2, p1, p2, blend, v1]
                .iter()
                .all(|v| v.is_finite())
        {
            return None;
        }
        val[left + 1] = v1;
        if need_derivative {
            let diff = vn - vl;
            let d1 = diff / denom;
            if ![diff, d1].iter().all(|v| v.is_finite()) {
                return None;
            }
            der[left + 1] = d1;
        }
        let dv = der[left] * c2;
        let v0 = vl + dv;
        if ![dv, v0].iter().all(|v| v.is_finite()) {
            return None;
        }
        val[left] = v0;
    }
    let last = 2 * n - 2;
    der[last] = val[last + 1];
    let dx = x - times[n - 1];
    let dv = der[last] * dx;
    let vl = val[last] + dv;
    if ![dx, dv, vl].iter().all(|v| v.is_finite()) {
        return None;
    }
    val[last] = vl;
    for j in 2..2 * n {
        for i in 0..2 * n - j {
            let left = times[i / 2];
            let right = times[(i + j) / 2];
            let c1 = right - x;
            let c2 = x - left;
            let denom = right - left;
            let v0 = val[i];
            let v1 = val[i + 1];
            if need_derivative {
                let pd1 = c1 * der[i];
                let pd2 = c2 * der[i + 1];
                let pd_sum = pd1 + pd2;
                let vdiff = v1 - v0;
                let d_num = pd_sum + vdiff;
                let d_next = d_num / denom;
                if denom == 0.0
                    || ![denom, c1, c2, pd1, pd2, pd_sum, vdiff, d_num, d_next]
                        .iter()
                        .all(|v| v.is_finite())
                {
                    return None;
                }
                der[i] = d_next;
            }
            let pv1 = c1 * v0;
            let pv2 = c2 * v1;
            let v_num = pv1 + pv2;
            let v_next = v_num / denom;
            if denom == 0.0
                || ![denom, c1, c2, pv1, pv2, v_num, v_next]
                    .iter()
                    .all(|v| v.is_finite())
            {
                return None;
            }
            val[i] = v_next;
        }
    }
    Some((val[0], if need_derivative { der[0] } else { 0.0 }))
}

/// Direct binary64 `CHBVAL` recurrence returning `None` if any intermediate overflows.
fn ref_chebyshev_f64(coeffs: &[f64], mid: f64, radius: f64, et: f64) -> Option<f64> {
    let diff = et - mid;
    let s = diff / radius;
    let s2 = 2.0 * s;
    if ![diff, s, s2].iter().all(|v| v.is_finite()) {
        return None;
    }
    let (mut w0, mut w1) = (0.0, 0.0);
    for &c in coeffs[1..].iter().rev() {
        let prod = s2 * w0;
        let sub = prod - w1;
        let next = c + sub;
        if ![prod, sub, next].iter().all(|v| v.is_finite()) {
            return None;
        }
        (w0, w1) = (next, w0);
    }
    let prod = s * w0;
    let sub = prod - w1;
    let out = sub + coeffs[0];
    if ![prod, sub, out].iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(out)
}

/// Direct binary64 `VHATIP`, returning `None` when `vnorm` overflows.
fn ref_vhatip_f64(v: [f64; 3]) -> Option<[f64; 3]> {
    let vmax = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if vmax == 0.0 {
        return Some([0.0; 3]);
    }
    let d = [v[0] / vmax, v[1] / vmax, v[2] / vmax];
    let mag = vmax * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if !mag.is_finite() {
        return None;
    }
    Some([v[0] / mag, v[1] / mag, v[2] / mag])
}

/// Independent Chebyshev evaluation via direct T_k(s) forward recurrence in Q.
fn ref_chebyshev_exact(coeffs: &[f64], mid: f64, radius: f64, et: f64) -> f64 {
    let s = (rat(et) - rat(mid)) / rat(radius);
    let two = BigRational::from_integer(2.into());
    let mut t_prev = BigRational::from_integer(1.into());
    let mut sum = rat(coeffs[0]);
    if coeffs.len() > 1 {
        let mut t_curr = s.clone();
        sum += rat(coeffs[1]) * &t_curr;
        for &c in &coeffs[2..] {
            let t_next = &two * &s * &t_curr - &t_prev;
            sum += rat(c) * &t_next;
            t_prev = t_curr;
            t_curr = t_next;
        }
    }
    sum.to_f64().unwrap_or(f64::NAN)
}

fn state6(s: SpkStateVector) -> [f64; 6] {
    [
        s.position_km[0],
        s.position_km[1],
        s.position_km[2],
        s.velocity_km_s[0],
        s.velocity_km_s[1],
        s.velocity_km_s[2],
    ]
}

fn ulp_distance(a: f64, b: f64) -> u64 {
    if a == b {
        return 0;
    }
    let key = |x: f64| -> i64 {
        let bits = x.to_bits() as i64;
        if bits < 0 {
            i64::MIN - bits
        } else {
            bits
        }
    };
    key(a).abs_diff(key(b))
}

fn assert_state_close(actual: [f64; 6], expected: [f64; 6], rel_tol: f64, label: &str) {
    let pos_norm = expected[0]
        .abs()
        .max(expected[1].abs())
        .max(expected[2].abs());
    let vel_norm = expected[3]
        .abs()
        .max(expected[4].abs())
        .max(expected[5].abs());
    for i in 0..6 {
        assert!(
            actual[i].is_finite(),
            "{label}[{i}]: non-finite actual {}",
            actual[i]
        );
        let scale = if i < 3 { pos_norm } else { vel_norm };
        let diff = (actual[i] - expected[i]).abs();
        let ulp_floor = if expected[i] == 0.0 {
            f64::from_bits(1)
        } else {
            (expected[i].next_up() - expected[i]).abs() * 16.0
        };
        let bound = (scale * rel_tol).max(ulp_floor);
        assert!(
            diff <= bound,
            "{label}[{i}]: actual={:e} expected={:e} diff={diff:e} bound={bound:e}",
            actual[i],
            expected[i]
        );
    }
}

// ============================================================================
// Independent 128-bit extended-exponent arithmetic (`Hp`) for conic sweeps
// ============================================================================

/// 128-bit binary floating-point value `(-1)^neg * mant * 2^exp` with `mant == 0`
/// or `mant >= 2^127` and unbounded `i64` exponent (~38.5 decimal digits).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Hp {
    neg: bool,
    mant: u128,
    exp: i64,
}

fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let (mid1, c1) = (p0 >> 64).overflowing_add(p1 as u64 as u128);
    let (mid2, c2) = mid1.overflowing_add(p2 as u64 as u128);
    let lo = (p0 & 0xffff_ffff_ffff_ffff) | (mid2 << 64);
    let carry = (mid2 >> 64) + u128::from(c1) + u128::from(c2);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + carry;
    (hi, lo)
}

impl Hp {
    const ZERO: Self = Self {
        neg: false,
        mant: 0,
        exp: 0,
    };
    const ONE: Self = Self {
        neg: false,
        mant: 1u128 << 127,
        exp: -127,
    };

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::ZERO
        } else {
            let m = u128::from(v);
            let lz = m.leading_zeros();
            Self {
                neg: false,
                mant: m << lz,
                exp: -i64::from(lz),
            }
        }
    }

    fn from_f64(x: f64) -> Self {
        assert!(x.is_finite(), "Hp::from_f64 requires finite f64, got {x}");
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let bexp = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1u64 << 52) - 1);
        if bexp == 0 {
            if frac == 0 {
                Self::ZERO
            } else {
                let v = u128::from(frac);
                let lz = v.leading_zeros();
                Self {
                    neg,
                    mant: v << lz,
                    exp: -1074 - i64::from(lz),
                }
            }
        } else {
            let sig = u128::from((1u64 << 52) | frac);
            Self {
                neg,
                mant: sig << 75,
                exp: bexp - 1150,
            }
        }
    }

    fn pi() -> Self {
        // 128-bit mantissa of pi = 3.141592653589793238462643383279502884197...
        Self {
            neg: false,
            mant: 0xc90f_daa2_2168_c234_c4c6_628b_80dc_1cd1,
            exp: -126,
        }
    }

    fn twopi() -> Self {
        let p = Self::pi();
        Self {
            exp: p.exp + 1,
            ..p
        }
    }

    fn is_zero(self) -> bool {
        self.mant == 0
    }

    fn neg(self) -> Self {
        if self.is_zero() {
            Self::ZERO
        } else {
            Self {
                neg: !self.neg,
                ..self
            }
        }
    }

    fn abs(self) -> Self {
        Self { neg: false, ..self }
    }

    fn scale_pow2(self, k: i64) -> Self {
        if self.is_zero() {
            Self::ZERO
        } else {
            Self {
                exp: self.exp + k,
                ..self
            }
        }
    }

    fn cmp_mag(self, rhs: Self) -> core::cmp::Ordering {
        match (self.is_zero(), rhs.is_zero()) {
            (true, true) => core::cmp::Ordering::Equal,
            (true, false) => core::cmp::Ordering::Less,
            (false, true) => core::cmp::Ordering::Greater,
            (false, false) => self
                .exp
                .cmp(&rhs.exp)
                .then_with(|| self.mant.cmp(&rhs.mant)),
        }
    }

    fn cmp_val(self, rhs: Self) -> core::cmp::Ordering {
        if self.is_zero() && rhs.is_zero() {
            return core::cmp::Ordering::Equal;
        }
        match (self.neg, rhs.neg) {
            (true, false) => core::cmp::Ordering::Less,
            (false, true) => core::cmp::Ordering::Greater,
            (false, false) => self.cmp_mag(rhs),
            (true, true) => rhs.cmp_mag(self),
        }
    }

    fn add(self, rhs: Self) -> Self {
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        let (hi, lo) = if self.cmp_mag(rhs) != core::cmp::Ordering::Less {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let shift = hi.exp - lo.exp;
        if shift >= 128 {
            return hi;
        }
        let lo_shifted = lo.mant >> shift;
        let round_bit = if shift > 0 {
            (lo.mant >> (shift - 1)) & 1
        } else {
            0
        };
        if hi.neg == lo.neg {
            let (mut sum, carry) = hi.mant.overflowing_add(lo_shifted);
            let mut exp = hi.exp;
            if carry {
                let lsb = sum & 1;
                sum = (sum >> 1) | (1u128 << 127);
                exp += 1;
                if lsb != 0 && sum < u128::MAX {
                    sum += 1;
                }
            } else if round_bit != 0 {
                let (s2, c2) = sum.overflowing_add(1);
                if c2 {
                    sum = 1u128 << 127;
                    exp += 1;
                } else {
                    sum = s2;
                }
            }
            Self {
                neg: hi.neg,
                mant: sum,
                exp,
            }
        } else {
            let mut diff = hi.mant - lo_shifted;
            if round_bit != 0 && diff > 0 {
                diff -= 1;
            }
            if diff == 0 {
                return Self::ZERO;
            }
            let lz = diff.leading_zeros();
            Self {
                neg: hi.neg,
                mant: diff << lz,
                exp: hi.exp - i64::from(lz),
            }
        }
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    fn mul(self, rhs: Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::ZERO;
        }
        let (hi, lo) = mul_u128_wide(self.mant, rhs.mant);
        let (mant, exp) = if (hi >> 127) != 0 {
            let r = (lo >> 127) != 0;
            let (m, c) = hi.overflowing_add(u128::from(r));
            if c {
                (1u128 << 127, self.exp + rhs.exp + 129)
            } else {
                (m, self.exp + rhs.exp + 128)
            }
        } else {
            let shifted = (hi << 1) | (lo >> 127);
            let r = ((lo >> 126) & 1) != 0;
            let (m, c) = shifted.overflowing_add(u128::from(r));
            if c {
                (1u128 << 127, self.exp + rhs.exp + 128)
            } else {
                (m, self.exp + rhs.exp + 127)
            }
        };
        Self {
            neg: self.neg ^ rhs.neg,
            mant,
            exp,
        }
    }

    fn div(self, rhs: Self) -> Self {
        assert!(!rhs.is_zero(), "Hp division by zero");
        if self.is_zero() {
            return Self::ZERO;
        }
        // Binary long division producing 128 normalized quotient bits.
        let d = rhs.mant;
        let mut exp = self.exp - rhs.exp - 127;
        let (mut r_lo, mut q, start_bit) = if self.mant >= d {
            (self.mant - d, 1u128 << 127, 127)
        } else {
            exp -= 1;
            (self.mant, 0u128, 128)
        };
        let mut r_hi = 0u8;
        for bit in (0..start_bit).rev() {
            r_hi = ((r_hi << 1) | ((r_lo >> 127) as u8)) & 3;
            r_lo <<= 1;
            if r_hi > 0 || r_lo >= d {
                let (sub_lo, borrow) = r_lo.overflowing_sub(d);
                r_lo = sub_lo;
                r_hi -= u8::from(borrow);
                q |= 1u128 << bit;
            }
        }
        Self {
            neg: self.neg ^ rhs.neg,
            mant: q,
            exp,
        }
    }

    fn sqrt(self) -> Self {
        assert!(!self.neg || self.is_zero(), "Hp::sqrt of negative");
        if self.is_zero() {
            return Self::ZERO;
        }
        // Normalize exponent `self.exp + 127` to even via Newton iteration from f64 seed.
        let top = self.exp + 127;
        let half_top = top.div_euclid(2);
        let rem = top - 2 * half_top;
        let seed_f = libm::ldexp((self.mant >> 75) as f64, rem as i32 - 52).sqrt();
        let mut y = Self::from_f64(seed_f).scale_pow2(half_top);
        for _ in 0..4 {
            y = y.add(self.div(y)).scale_pow2(-1);
        }
        y
    }

    fn to_f64(self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let msb_exp = self.exp + 127;
        if msb_exp < -1075 {
            return 0.0;
        }
        if msb_exp > 1023 {
            return if self.neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let target_exp = (msb_exp - 52).max(-1074);
        let shift = (target_exp - self.exp) as u32;
        let mut sig = if shift >= 128 {
            0u64
        } else {
            (self.mant >> shift) as u64
        };
        if shift == 128 {
            if self.mant > (1u128 << 127) {
                sig = 1;
            }
        } else if shift > 0 {
            let half = 1u128 << (shift - 1);
            let low = self.mant & ((1u128 << shift) - 1);
            if low > half || (low == half && (sig & 1) != 0) {
                sig += 1;
            }
        }
        let val = libm::ldexp(sig as f64, target_exp as i32);
        if self.neg {
            -val
        } else {
            val
        }
    }

    /// Reduce `self` modulo `2*pi` into `[-pi, pi]` and evaluate `(sin, cos)`
    /// to ~115 bits via argument reduction into `[-pi/4, pi/4]` and Taylor series.
    fn sin_cos(self) -> (Self, Self) {
        if self.is_zero() {
            return (Self::ZERO, Self::ONE);
        }
        let msb_exp = self.exp + 127;
        if msb_exp < -60 {
            return (self, Self::ONE);
        }
        let twopi = Self::twopi();
        let pi = Self::pi();
        let half_pi = pi.scale_pow2(-1);
        // Reduce to [-pi, pi] using integer quotient if |self| <= 2^50.
        let mut a = self;
        if a.abs().cmp_mag(pi) == core::cmp::Ordering::Greater {
            let q = a.div(twopi);
            let q_f = q.to_f64();
            let k = if q_f >= 0.0 {
                (q_f + 0.5).floor()
            } else {
                -(0.5 - q_f).floor()
            };
            a = a.sub(Self::from_f64(k).mul(twopi));
        }
        // Further reduce to [-pi/2, pi/2] and record cos sign.
        let mut flip_cos = false;
        if a.cmp_val(half_pi) == core::cmp::Ordering::Greater {
            a = pi.sub(a);
            flip_cos = true;
        } else if a.cmp_val(half_pi.neg()) == core::cmp::Ordering::Less {
            a = pi.neg().sub(a);
            flip_cos = true;
        }
        // Halve 3 times so |t| <= pi/16 < 0.2, Taylor converges to 128 bits in 16 terms.
        let t = a.scale_pow2(-3);
        let t2 = t.mul(t);
        let mut s = t;
        let mut term_s = t;
        let mut c = Self::ONE;
        let mut term_c = Self::ONE;
        for k in 1u64..=18 {
            term_c = term_c
                .mul(t2)
                .neg()
                .div(Self::from_u64((2 * k - 1) * (2 * k)));
            c = c.add(term_c);
            term_s = term_s
                .mul(t2)
                .neg()
                .div(Self::from_u64((2 * k) * (2 * k + 1)));
            s = s.add(term_s);
        }
        // Double angle 3 times.
        for _ in 0..3 {
            let new_s = s.mul(c).scale_pow2(1);
            let new_c = c.mul(c).sub(s.mul(s));
            s = new_s;
            c = new_c;
        }
        if flip_cos {
            c = c.neg();
        }
        (s, c)
    }

    fn cosh_sinh(self) -> (Self, Self) {
        // Convergent for |self| <= 60 using halving + Taylor series.
        let mut halvings = 0u32;
        let mut t = self;
        while t.exp + 127 > -2 {
            t = t.scale_pow2(-1);
            halvings += 1;
        }
        let t2 = t.mul(t);
        let mut ch = Self::ONE;
        let mut sh = t;
        let mut tc = Self::ONE;
        let mut ts = t;
        for k in 1u64..=20 {
            tc = tc.mul(t2).div(Self::from_u64((2 * k - 1) * (2 * k)));
            ch = ch.add(tc);
            ts = ts.mul(t2).div(Self::from_u64((2 * k) * (2 * k + 1)));
            sh = sh.add(ts);
        }
        for _ in 0..halvings {
            let new_sh = sh.mul(ch).scale_pow2(1);
            let new_ch = ch.mul(ch).add(sh.mul(sh));
            sh = new_sh;
            ch = new_ch;
        }
        (ch, sh)
    }
}

fn hp_dot(a: [Hp; 3], b: [Hp; 3]) -> Hp {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

fn hp_cross(a: [Hp; 3], b: [Hp; 3]) -> [Hp; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

fn hp_norm(v: [Hp; 3]) -> Hp {
    hp_dot(v, v).sqrt()
}

fn hp_unit(v: [Hp; 3]) -> [Hp; 3] {
    let n = hp_norm(v);
    [v[0].div(n), v[1].div(n), v[2].div(n)]
}

fn hp_stumpff(z: Hp) -> [Hp; 4] {
    if z.is_zero() || z.exp + 127 < -60 {
        return [
            Hp::ONE,
            Hp::ONE,
            Hp::ONE.scale_pow2(-1),
            Hp::ONE.div(Hp::from_u64(6)),
        ];
    }
    if z.exp + 127 < 0 {
        let mut c2 = Hp::ONE.scale_pow2(-1);
        let mut c3 = Hp::ONE.div(Hp::from_u64(6));
        let mut t2 = c2;
        let mut t3 = c3;
        for k in 1u64..=24 {
            t2 = t2.mul(z).neg().div(Hp::from_u64((2 * k + 1) * (2 * k + 2)));
            c2 = c2.add(t2);
            t3 = t3.mul(z).neg().div(Hp::from_u64((2 * k + 2) * (2 * k + 3)));
            c3 = c3.add(t3);
        }
        return [Hp::ONE.sub(z.mul(c2)), Hp::ONE.sub(z.mul(c3)), c2, c3];
    }
    if !z.neg {
        let w = z.sqrt();
        let (sw, cw) = w.sin_cos();
        let c1 = sw.div(w);
        let c2 = Hp::ONE.sub(cw).div(z);
        let c3 = Hp::ONE.sub(c1).div(z);
        [cw, c1, c2, c3]
    } else {
        let nz = z.neg();
        let w = nz.sqrt();
        let (ch, sh) = w.cosh_sinh();
        let c1 = sh.div(w);
        let c2 = ch.sub(Hp::ONE).div(nz);
        let c3 = c1.sub(Hp::ONE).div(nz);
        [ch, c1, c2, c3]
    }
}

/// Independent 128-bit universal-variable two-body propagator using Newton
/// iteration on the exact Kepler equation in `Hp`.
fn hp_prop2b(gm: Hp, pos: [Hp; 3], vel: [Hp; 3], dt: Hp) -> ([Hp; 3], [Hp; 3]) {
    if dt.is_zero() {
        return (pos, vel);
    }
    let r0 = hp_norm(pos);
    let rv = hp_dot(pos, vel);
    let v2 = hp_dot(vel, vel);
    let h = hp_cross(pos, vel);
    let h2 = hp_dot(h, h);
    let tmp = hp_cross(vel, h);
    let eq = [
        tmp[0].div(gm).sub(pos[0].div(r0)),
        tmp[1].div(gm).sub(pos[1].div(r0)),
        tmp[2].div(gm).sub(pos[2].div(r0)),
    ];
    let e = hp_norm(eq);
    let q = h2.div(gm.mul(e.add(Hp::ONE)));
    let f = q.mul(Hp::from_u64(2).div(r0).sub(v2.div(gm)));
    let b = q.div(gm).sqrt();
    let br0 = b.mul(r0);
    let b2rv = b.mul(b).mul(rv);
    let bq = b.mul(q);
    let qovr0 = q.div(r0);

    let eval = |x: Hp| -> (Hp, Hp, [Hp; 4]) {
        let c = hp_stumpff(f.mul(x).mul(x));
        let kfun = x.mul(
            br0.mul(c[1])
                .add(x.mul(b2rv.mul(c[2]).add(x.mul(bq.mul(c[3]))))),
        );
        let kprime = br0
            .mul(c[0])
            .add(x.mul(b2rv.mul(c[1]).add(x.mul(bq.mul(c[2])))));
        (kfun, kprime, c)
    };

    // Bracket via doubling/halving then Newton-safeguarded bisection to 120 bits.
    let neg = dt.neg;
    let mut x = dt.div(br0);
    let (k0, _, _) = eval(x);
    let (mut lo, mut hi) = if neg {
        if k0.cmp_val(dt) == core::cmp::Ordering::Greater {
            let mut hi = x;
            let mut lo = x;
            loop {
                lo = lo.scale_pow2(1);
                if eval(lo).0.cmp_val(dt) != core::cmp::Ordering::Greater {
                    break;
                }
                hi = lo;
            }
            (lo, hi)
        } else {
            let mut lo = x;
            let hi = loop {
                let next = lo.scale_pow2(-1);
                if eval(next).0.cmp_val(dt) == core::cmp::Ordering::Greater {
                    break next;
                }
                lo = next;
            };
            (lo, hi)
        }
    } else if k0.cmp_val(dt) == core::cmp::Ordering::Less {
        let mut lo = x;
        let mut hi = x;
        loop {
            hi = hi.scale_pow2(1);
            if eval(hi).0.cmp_val(dt) != core::cmp::Ordering::Less {
                break;
            }
            lo = hi;
        }
        (lo, hi)
    } else {
        let mut hi = x;
        let lo = loop {
            let next = hi.scale_pow2(-1);
            if eval(next).0.cmp_val(dt) == core::cmp::Ordering::Less {
                break next;
            }
            hi = next;
        };
        (lo, hi)
    };

    x = lo.add(hi).scale_pow2(-1);
    for _ in 0..160 {
        let (k, kp, _) = eval(x);
        let res = k.sub(dt);
        if res.is_zero() {
            break;
        }
        if res.neg {
            lo = x;
        } else {
            hi = x;
        }
        let newton = x.sub(res.div(kp));
        let next = if newton.cmp_val(lo) == core::cmp::Ordering::Greater
            && newton.cmp_val(hi) == core::cmp::Ordering::Less
        {
            newton
        } else {
            lo.add(hi).scale_pow2(-1)
        };
        if next == x || lo.add(hi).scale_pow2(-1) == lo {
            x = next;
            break;
        }
        x = next;
    }
    let (_, br, c) = eval(x);
    let x2 = x.mul(x);
    let pc = Hp::ONE.sub(qovr0.mul(x2).mul(c[2]));
    let vc = x.mul(br0.mul(c[1]).add(x.mul(b2rv.mul(c[2]))));
    let pcdot = qovr0.div(br).mul(x).mul(c[1]).neg();
    let vcdot = Hp::ONE.sub(bq.div(br).mul(x2).mul(c[2]));
    let out_pos = [
        pc.mul(pos[0]).add(vc.mul(vel[0])),
        pc.mul(pos[1]).add(vc.mul(vel[1])),
        pc.mul(pos[2]).add(vc.mul(vel[2])),
    ];
    let out_vel = [
        pcdot.mul(pos[0]).add(vcdot.mul(vel[0])),
        pcdot.mul(pos[1]).add(vcdot.mul(vel[1])),
        pcdot.mul(pos[2]).add(vcdot.mul(vel[2])),
    ];
    (out_pos, out_vel)
}

fn hp_vrotv(v: [Hp; 3], axis: [Hp; 3], theta: Hp) -> [Hp; 3] {
    let u = hp_unit(axis);
    let proj_s = hp_dot(v, u);
    let p = [proj_s.mul(u[0]), proj_s.mul(u[1]), proj_s.mul(u[2])];
    let n = [v[0].sub(p[0]), v[1].sub(p[1]), v[2].sub(p[2])];
    let cr = hp_cross(u, n);
    let (s, c) = theta.sin_cos();
    [
        c.mul(n[0]).add(s.mul(cr[0])).add(p[0]),
        c.mul(n[1]).add(s.mul(cr[1])).add(p[1]),
        c.mul(n[2]).add(s.mul(cr[2])).add(p[2]),
    ]
}

fn hp_type17(rec: [f64; 12], et: f64) -> [f64; 6] {
    let [epoch, a, h0, k0, lon, p0, q0, pr, lr, nr, ra, dec] = rec.map(Hp::from_f64);
    let dt = Hp::from_f64(et).sub(epoch);
    let (sa, ca) = ra.sin_cos();
    let (sd, cd) = dec.sin_cos();
    let transform = [
        [sa.neg(), ca.neg().mul(sd), ca.mul(cd)],
        [ca, sa.neg().mul(sd), sa.mul(cd)],
        [Hp::ZERO, cd, sd],
    ];
    let (san, can) = dt.mul(pr).sin_cos();
    let h = h0.mul(can).add(k0.mul(san));
    let k = k0.mul(can).sub(h0.mul(san));
    let (sn, cn) = dt.mul(nr).sin_cos();
    let p = p0.mul(cn).add(q0.mul(sn));
    let q = q0.mul(cn).sub(p0.mul(sn));
    let prate = pr.sub(nr);
    let h2 = h.mul(h);
    let k2 = k.mul(k);
    let b = Hp::ONE.div(Hp::ONE.sub(h2).sub(k2).sqrt().add(Hp::ONE));
    let p2 = p.mul(p);
    let q2 = q.mul(q);
    let den = p2.add(Hp::ONE).add(q2);
    let two_pq = p.mul(q).scale_pow2(1).div(den);
    let f = [
        Hp::ONE.sub(p2).add(q2).div(den),
        two_pq,
        p.scale_pow2(1).neg().div(den),
    ];
    let g = [
        two_pq,
        p2.add(Hp::ONE).sub(q2).div(den),
        q.scale_pow2(1).div(den),
    ];
    let ml = lon.add(lr.mul(dt));
    // Solve F + h cos F - k sin F = ml via Newton iteration in Hp.
    let (sh, ch) = ml.sin_cos();
    let hr = h.neg().mul(ch).add(k.mul(sh));
    let kr = h.mul(sh).add(k.mul(ch));
    let mut x = hr.div(Hp::ONE.sub(kr));
    for _ in 0..12 {
        let (sx, cx) = x.sin_cos();
        let res = x.sub(hr.mul(cx)).sub(kr.mul(sx));
        let slope = hr.mul(sx).add(Hp::ONE).sub(kr.mul(cx));
        x = x.sub(res.div(slope));
    }
    let (sf, cf) = ml.add(x).sin_cos();
    let hkb = h.mul(k).mul(b);
    let x1 = a.mul(Hp::ONE.sub(b.mul(h2)).mul(cf).add(hkb.mul(sf).sub(k)));
    let y1 = a.mul(Hp::ONE.sub(b.mul(k2)).mul(sf).add(hkb.mul(cf).sub(h)));
    let rb = h.mul(sf).add(k.mul(cf));
    let eff_speed = lr.sub(pr).mul(a).div(Hp::ONE.sub(rb));
    let dx = eff_speed
        .mul(sf.neg().add(h.mul(b).mul(rb)))
        .sub(prate.mul(y1));
    let dy = eff_speed.mul(cf.sub(k.mul(b).mul(rb))).add(prate.mul(x1));
    let pos_eq = [
        x1.mul(f[0]).add(y1.mul(g[0])),
        x1.mul(f[1]).add(y1.mul(g[1])),
        x1.mul(f[2]).add(y1.mul(g[2])),
    ];
    let temp = [nr.neg().mul(pos_eq[1]), nr.mul(pos_eq[0]), Hp::ZERO];
    let vel_eq = [
        temp[0].add(dx.mul(f[0])).add(dy.mul(g[0])),
        temp[1].add(dx.mul(f[1])).add(dy.mul(g[1])),
        temp[2].add(dx.mul(f[2])).add(dy.mul(g[2])),
    ];
    [
        hp_dot(transform[0], pos_eq).to_f64(),
        hp_dot(transform[1], pos_eq).to_f64(),
        hp_dot(transform[2], pos_eq).to_f64(),
        hp_dot(transform[0], vel_eq).to_f64(),
        hp_dot(transform[1], vel_eq).to_f64(),
        hp_dot(transform[2], vel_eq).to_f64(),
    ]
}

// ============================================================================
// Targeted extreme-scale and reader-limit regression tests
// ============================================================================

#[test]
fn types_8_and_12_wide_epoch_spans_select_exact_window_and_state() {
    let s = pow2(1022);
    let start = -2.5 * s;
    let step = 0.9 * s;
    let stop = 3.8 * s;
    let et = 1.55 * s; // exact midpoint of epochs 4 and 5; true window [3, 4, 5, 6]

    let states_t8: Vec<[f64; 6]> = (0..8)
        .map(|i| {
            let x = if i == 7 { 99_999.0 } else { 100.0 * i as f64 };
            [x, 0.0, 0.0, 0.0, 0.0, 0.0]
        })
        .collect();
    let (bytes8, desc8) = build_type8_or_12(
        8,
        start,
        step,
        3,
        &states_t8,
        start,
        stop,
        DafByteOrder::LittleEndian,
    );
    let out8 = evaluate_type8_state(&bytes8, DafByteOrder::LittleEndian, &desc8, et).unwrap();
    assert_eq!(out8.position_km[0].to_bits(), 450.0_f64.to_bits());

    let states_t12: Vec<[f64; 6]> = (0..8)
        .map(|i| {
            let x = if i == 7 { 99_999.0 } else { 100.0 };
            [x, 0.0, 0.0, 0.0, 0.0, 0.0]
        })
        .collect();
    let (bytes12, desc12) = build_type8_or_12(
        12,
        start,
        step,
        3,
        &states_t12,
        start,
        stop,
        DafByteOrder::LittleEndian,
    );
    let out12 = evaluate_type12_state(&bytes12, DafByteOrder::LittleEndian, &desc12, et).unwrap();
    assert_eq!(out12.position_km[0].to_bits(), 100.0_f64.to_bits());
    assert_eq!(out12.velocity_km_s[0].to_bits(), 0.0_f64.to_bits());

    // `first as f64 * step = 4 * 2^1022 = +inf`, while epoch 4 = +2^1022 is finite.
    let states7: Vec<[f64; 6]> = (0..7)
        .map(|i| [10.0 * i as f64, 0.0, 0.0, 0.0, 0.0, 0.0])
        .collect();
    for (dtype, eval) in [
        (8, evaluate_type8_state as EvalFn),
        (12, evaluate_type12_state as EvalFn),
    ] {
        let (bytes, desc) = build_type8_or_12(
            dtype,
            -3.0 * s,
            s,
            1,
            &states7,
            -3.0 * s,
            3.0 * s,
            DafByteOrder::LittleEndian,
        );
        let out = eval(&bytes, DafByteOrder::LittleEndian, &desc, s).unwrap();
        assert_eq!(out.position_km[0].to_bits(), 40.0_f64.to_bits());
    }

    // Odd-window tie-break in Types 9 & 13 when `et - t_low` overflows.
    let epochs = [-1.7e308, -0.4e308, 1.5e308, 1.7e308];
    let states_u: Vec<[f64; 6]> = [1000.0, 10.0, 20.0, 30.0]
        .into_iter()
        .map(|x| [x, 0.0, 0.0, 0.0, 0.0, 0.0])
        .collect();
    let (bytes9, desc9) = build_type9_or_13(
        9,
        2, // window = 3 (odd)
        &states_u,
        &epochs,
        epochs[0],
        epochs[3],
        DafByteOrder::LittleEndian,
    );
    // et = 0.6e308 is closer to 1.5e308 (dist 0.9e308) than to -0.4e308 (dist 1.0e308),
    // so true window is [1, 2, 3] (excluding x_0 = 1000.0).
    let q_et = 0.6e308;
    let out9 = evaluate_type9_state(&bytes9, DafByteOrder::LittleEndian, &desc9, q_et).unwrap();
    let expected9 = ref_lagrange_exact(
        &epochs[1..4].iter().copied().map(rat).collect::<Vec<_>>(),
        &[10.0, 20.0, 30.0],
        &rat(q_et),
    );
    assert_eq!(out9.position_km[0].to_bits(), expected9.to_bits());
}

#[test]
fn polynomial_interpolation_recovers_overflowing_intermediates() {
    let times = [-1.0e308, 1.0e308];
    let pos = [0.25, -0.5, 0.75];
    let st6 = [pos[0], pos[1], pos[2], 0.0, 0.0, 0.0];
    let st12 = [
        pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];

    let (b9, d9) = build_type9_or_13(
        9,
        1,
        &[st6, st6],
        &times,
        times[0],
        times[1],
        DafByteOrder::LittleEndian,
    );
    let (b13, d13) = build_type9_or_13(
        13,
        1,
        &[st6, st6],
        &times,
        times[0],
        times[1],
        DafByteOrder::LittleEndian,
    );
    let (b18_0, d18_0) = build_type18(
        0,
        2,
        &[st12.to_vec(), st12.to_vec()],
        &times,
        times[0],
        times[1],
        DafByteOrder::LittleEndian,
    );
    let (b18_1, d18_1) = build_type18(
        1,
        2,
        &[st6.to_vec(), st6.to_vec()],
        &times,
        times[0],
        times[1],
        DafByteOrder::LittleEndian,
    );
    let p6 = [st6.to_vec(), st6.to_vec()];
    let p12 = [st12.to_vec(), st12.to_vec()];
    let (b19_0, d19_0) = build_type19(
        &[Type19Mini {
            subtype: 0,
            window: 2,
            packets: &p12,
            epochs: &times,
        }],
        &times,
        false,
        times[0],
        times[1],
        DafByteOrder::LittleEndian,
    );
    let (b19_1, d19_1) = build_type19(
        &[Type19Mini {
            subtype: 1,
            window: 2,
            packets: &p6,
            epochs: &times,
        }],
        &times,
        false,
        times[0],
        times[1],
        DafByteOrder::LittleEndian,
    );
    let (b19_2, d19_2) = build_type19(
        &[Type19Mini {
            subtype: 2,
            window: 2,
            packets: &p6,
            epochs: &times,
        }],
        &times,
        false,
        times[0],
        times[1],
        DafByteOrder::LittleEndian,
    );

    let cases: [(&str, &[u8], &SpkSegmentDescriptor, EvalFn); 7] = [
        ("type 9", &b9, &d9, evaluate_type9_state),
        ("type 13", &b13, &d13, evaluate_type13_state),
        ("type 18.0", &b18_0, &d18_0, evaluate_type18_state),
        ("type 18.1", &b18_1, &d18_1, evaluate_type18_state),
        ("type 19.0", &b19_0, &d19_0, evaluate_type19_state),
        ("type 19.1", &b19_1, &d19_1, evaluate_type19_state),
        ("type 19.2", &b19_2, &d19_2, evaluate_type19_state),
    ];
    for (name, bytes, desc, eval) in cases {
        for et in [times[0], 0.0, times[1]] {
            let out = eval(bytes, DafByteOrder::LittleEndian, desc, et)
                .unwrap_or_else(|e| panic!("{name} at {et:e} failed: {e:?}"));
            assert_eq!(out.position_km, pos, "{name} at {et:e}");
            assert_eq!(out.velocity_km_s, [0.0; 3], "{name} vel at {et:e}");
        }
    }

    // Constant `f64::MAX` on ordinary epochs `[0.0, 4.0]` / `[0.0, 1.0, 2.0]`.
    let huge = [f64::MAX, -f64::MAX, f64::MIN_POSITIVE, 0.0, 0.0, 0.0];
    let (b8, d8) = build_type8_or_12(
        8,
        0.0,
        1.0,
        2,
        &[huge, huge, huge],
        0.0,
        2.0,
        DafByteOrder::LittleEndian,
    );
    let out8 = evaluate_type8_state(&b8, DafByteOrder::LittleEndian, &d8, 0.5).unwrap();
    assert_eq!(out8.position_km, [f64::MAX, -f64::MAX, f64::MIN_POSITIVE]);

    let (b12, d12) = build_type8_or_12(
        12,
        0.0,
        1.0,
        2,
        &[huge, huge, huge],
        0.0,
        2.0,
        DafByteOrder::LittleEndian,
    );
    let out12 = evaluate_type12_state(&b12, DafByteOrder::LittleEndian, &d12, 0.5).unwrap();
    assert_eq!(out12.position_km, [f64::MAX, -f64::MAX, f64::MIN_POSITIVE]);

    let (b9m, d9m) = build_type9_or_13(
        9,
        1,
        &[huge, huge],
        &[0.0, 4.0],
        0.0,
        4.0,
        DafByteOrder::LittleEndian,
    );
    let out9m = evaluate_type9_state(&b9m, DafByteOrder::LittleEndian, &d9m, 1.0).unwrap();
    assert_eq!(out9m.position_km, [f64::MAX, -f64::MAX, f64::MIN_POSITIVE]);

    // True binary64 overflow returns a typed error.
    let (b_ovf, d_ovf) = build_type9_or_13(
        9,
        1,
        &[
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [f64::MAX, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        &[0.0, 1.0],
        0.0,
        2.0,
        DafByteOrder::LittleEndian,
    );
    assert!(matches!(
        evaluate_type9_state(&b_ovf, DafByteOrder::LittleEndian, &d_ovf, 2.0),
        Err(SpkError::InvalidDoubleField { .. })
    ));
}

#[test]
fn type19_subtype2_accepts_window_sizes_up_to_28() {
    // Bit-exact CSPICE N0067 SPKGEO values for DAF-written Type 19 subtype 2
    // segments with window sizes 16 and 28 (mxwnsz[2] = 28 in SPKR19).
    type ProbeBits = (f64, [u64; 6]);
    let cspice_cases: [(usize, &[ProbeBits]); 2] = [
        (
            16,
            &[
                (
                    0.0,
                    [
                        0x0000_0000_0000_0000,
                        0x0000_0000_0000_0000,
                        0x0000_0000_0000_0000,
                        0x0000_0000_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0xbff0_0000_0000_0000,
                    ],
                ),
                (
                    3.25,
                    [
                        0x402d_b500_0000_0000,
                        0x3ffa_0000_0000_0000,
                        0xbfe3_8000_0000_0000,
                        0x4024_ec00_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0x3fe4_0000_0000_0000,
                    ],
                ),
                (
                    7.5,
                    [
                        0x405b_3f00_0000_0000,
                        0x400e_0000_0000_0000,
                        0x401a_4000_0000_0000,
                        0x4042_0c00_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0x4006_0000_0000_0000,
                    ],
                ),
                (
                    14.75,
                    [
                        0x4083_558c_0000_0000,
                        0x401d_8000_0000_0000,
                        0x4043_d200_0000_0000,
                        0x405b_c580_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0x4019_8000_0000_0000,
                    ],
                ),
                (
                    15.0,
                    [
                        0x4084_3700_0000_0000,
                        0x401e_0000_0000_0000,
                        0x4044_a000_0000_0000,
                        0x405c_9800_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0x401a_0000_0000_0000,
                    ],
                ),
            ],
        ),
        (
            28,
            &[
                (
                    0.0,
                    [
                        0x0000_0000_0000_0000,
                        0x0000_0000_0000_0000,
                        0x0000_0000_0000_0000,
                        0x0000_0000_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0xbff0_0000_0000_0000,
                    ],
                ),
                (
                    3.25,
                    [
                        0x402d_b500_0000_0000,
                        0x3ffa_0000_0000_0000,
                        0xbfe3_8000_0000_0000,
                        0x4024_ec00_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0x3fe4_0000_0000_0000,
                    ],
                ),
                (
                    13.5,
                    [
                        0x407e_9cc0_0000_0000,
                        0x401b_0000_0000_0000,
                        0x4040_0800_0000_0000,
                        0x4057_d600_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0x4017_0000_0000_0000,
                    ],
                ),
                (
                    26.75,
                    [
                        0x40a8_4873_0000_0000,
                        0x402a_c000_0000_0000,
                        0x4063_0480_0000_0000,
                        0x4074_1d60_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0x4028_c000_0000_0000,
                    ],
                ),
                (
                    27.0,
                    [
                        0x40a8_eac0_0000_0000,
                        0x402b_0000_0000_0000,
                        0x4063_6800_0000_0000,
                        0x4074_7600_0000_0000,
                        0x3fe0_0000_0000_0000,
                        0x4029_0000_0000_0000,
                    ],
                ),
            ],
        ),
    ];

    for (wndsiz, probes) in cspice_cases {
        let epochs: Vec<f64> = (0..wndsiz).map(|k| k as f64).collect();
        let packets: Vec<Vec<f64>> = epochs
            .iter()
            .map(|&t| {
                vec![
                    t * t + 0.125 * t * t * t,
                    0.5 * t,
                    -t + 0.25 * t * t,
                    2.0 * t + 0.375 * t * t,
                    0.5,
                    -1.0 + 0.5 * t,
                ]
            })
            .collect();
        let (bytes, desc) = build_type19(
            &[Type19Mini {
                subtype: 2,
                window: wndsiz,
                packets: &packets,
                epochs: &epochs,
            }],
            &[0.0, (wndsiz - 1) as f64],
            false,
            0.0,
            (wndsiz - 1) as f64,
            DafByteOrder::LittleEndian,
        );
        for &(et, expected) in probes {
            let out = evaluate_type19_state(&bytes, DafByteOrder::LittleEndian, &desc, et).unwrap();
            assert_eq!(
                state6(out).map(f64::to_bits),
                expected,
                "type-19 subtype 2 wndsiz={wndsiz} at et={et}"
            );
        }
    }

    // Reject window size > 28 and odd window size for subtype 2.
    let epochs: Vec<f64> = (0..30).map(|k| k as f64).collect();
    let packets: Vec<Vec<f64>> = epochs
        .iter()
        .map(|&t| vec![t, 0.0, 0.0, 1.0, 0.0, 0.0])
        .collect();
    for bad_window in [15, 30] {
        let (bytes, desc) = build_type19(
            &[Type19Mini {
                subtype: 2,
                window: bad_window,
                packets: &packets,
                epochs: &epochs,
            }],
            &[0.0, 29.0],
            false,
            0.0,
            29.0,
            DafByteOrder::LittleEndian,
        );
        assert!(matches!(
            evaluate_type19_state(&bytes, DafByteOrder::LittleEndian, &desc, 5.0),
            Err(SpkError::InvalidSegmentLayout {
                context: "type-19 window size"
            })
        ));
    }
}

#[test]
fn type15_handles_overflowing_and_subnormal_pole_and_periapsis_vectors() {
    let base_rec = [
        100.0, 1.0, 1.0, 1.0, 1.0, -1.0, 0.0, 12000.0, 0.2, 0.0, 0.0, 0.0, 1.0, 398600.43,
        0.00108263, 6378.0,
    ];
    let (b_base, d_base) = build_type15(base_rec, 0.0, 2000.0, DafByteOrder::LittleEndian);
    let ref_out =
        state6(evaluate_type15_state(&b_base, DafByteOrder::LittleEndian, &d_base, 450.0).unwrap());

    // Overflowing vector norm (`1.5e308`): CSPICE `vhatip_` overflows `vnorm_`
    // to `+inf`; rescaling recovers the exact finite unit-vector orbit.
    let big = 1.5e308_f64;
    let big_rec = [
        100.0, big, big, big, big, -big, 0.0, 12000.0, 0.2, 0.0, 0.0, 0.0, big, 398600.43,
        0.00108263, 6378.0,
    ];
    let (b_big, d_big) = build_type15(big_rec, 0.0, 2000.0, DafByteOrder::LittleEndian);
    let out_big =
        state6(evaluate_type15_state(&b_big, DafByteOrder::LittleEndian, &d_big, 450.0).unwrap());
    assert_state_close(out_big, ref_out, 1e-13, "type15 vector scale 1.5e308");

    // Subnormal vector norm (`2^-1060`): CSPICE `SPKE15` stays finite with
    // IEEE subnormal rounding inside `vnorm_`/`vhatip_`; match CSPICE bits.
    let sub = pow2(-1060);
    let sub_rec = [
        100.0, sub, sub, sub, sub, -sub, 0.0, 12000.0, 0.2, 0.0, 0.0, 0.0, sub, 398600.43,
        0.00108263, 6378.0,
    ];
    let (b_sub, d_sub) = build_type15(sub_rec, 0.0, 2000.0, DafByteOrder::LittleEndian);
    let out_sub =
        state6(evaluate_type15_state(&b_sub, DafByteOrder::LittleEndian, &d_sub, 450.0).unwrap());
    // Pinned against CSPICE N0067 `spke15_` with portable libm 0.2.16.
    assert_eq!(
        out_sub.map(f64::to_bits),
        [
            0x40be_c7a7_09ee_d3ba,
            0xc0b7_1fbf_759e_334c,
            0xc09e_a325_5588_5edb,
            0x3ffc_81b3_043b_cdd3,
            0x400d_d551_6b87_8a28,
            0xc016_0af4_d601_bbfd,
        ]
    );
}

#[test]
fn type17_handles_large_pq_and_large_semimajor_axis_with_finite_speed() {
    // 1. Large p0 = 1e200, q0 = 0.0 -> basis f = [-1, 0, 0], g = [0, 1, 0].
    let rec_pq = [
        100.0, 10000.0, 0.1, -0.05, 0.5, 1.0e200, 0.0, 1e-5, 1e-3, 1e-6, 0.4, 0.9,
    ];
    let (b_pq, d_pq) = build_type17(rec_pq, 0.0, 500.0, DafByteOrder::LittleEndian);
    let out_pq =
        state6(evaluate_type17_state(&b_pq, DafByteOrder::LittleEndian, &d_pq, 250.0).unwrap());
    let exp_pq = hp_type17(rec_pq, 250.0);
    assert_state_close(out_pq, exp_pq, 1e-12, "type17 large p0=1e200");

    // 2. Overflowing rotated (p, q): p0 = q0 = 1.5e308 with non-zero node rotation.
    let rec_pq_rot = [
        0.0,
        10000.0,
        0.1,
        0.0,
        0.3,
        1.5e308,
        1.5e308,
        0.0,
        1e-3,
        core::f64::consts::FRAC_PI_4,
        0.2,
        0.7,
    ];
    let (b_pqr, d_pqr) = build_type17(rec_pq_rot, 0.0, 10.0, DafByteOrder::LittleEndian);
    let out_pqr =
        state6(evaluate_type17_state(&b_pqr, DafByteOrder::LittleEndian, &d_pqr, 1.0).unwrap());
    let exp_pqr = hp_type17(rec_pq_rot, 1.0);
    assert_state_close(out_pqr, exp_pqr, 1e-12, "type17 overflowing rotated p,q");

    // 3. Large semi-major axis a = 1e200 with finite orbital speed `lr * a = 1e150`.
    let rec_a = [
        0.0, 1.0e200, 0.2, -0.1, 0.7, 0.3, -0.2, 0.0, 1.0e-50, 0.0, 0.45, 1.05,
    ];
    let (b_a, d_a) = build_type17(rec_a, 0.0, 100.0, DafByteOrder::LittleEndian);
    let out_a =
        state6(evaluate_type17_state(&b_a, DafByteOrder::LittleEndian, &d_a, 42.0).unwrap());
    let exp_a = hp_type17(rec_a, 42.0);
    assert_state_close(out_a, exp_a, 1e-12, "type17 a=1e200 lr=1e-50");

    // 4. Zero longitude rate (stationary) and overflowing `periapse_rate / longitude_rate`.
    let rec_zero_lr = [
        0.0, 1000.0, 0.1, 0.2, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let (b_zl, d_zl) = build_type17(rec_zero_lr, 0.0, 10.0, DafByteOrder::LittleEndian);
    let out_zl =
        state6(evaluate_type17_state(&b_zl, DafByteOrder::LittleEndian, &d_zl, 5.0).unwrap());
    assert_state_close(out_zl, hp_type17(rec_zero_lr, 5.0), 1e-12, "type17 lr=0");

    let rec_ratio = [
        0.0, 1.0e-100, 0.1, 0.0, 0.4, 0.0, 0.0, 1.0e100, 1.0e-300, 0.0, 0.0, 0.0,
    ];
    let (b_rr, d_rr) = build_type17(rec_ratio, 0.0, 1e-100, DafByteOrder::LittleEndian);
    let out_rr =
        state6(evaluate_type17_state(&b_rr, DafByteOrder::LittleEndian, &d_rr, 1e-101).unwrap());
    assert_state_close(
        out_rr,
        hp_type17(rec_ratio, 1e-101),
        1e-12,
        "type17 pr/lr overflow",
    );
}

#[test]
fn esoc_subtype0_ignores_overflowing_discarded_hermite_derivative() {
    // Subtype 0 interpolates position and velocity in separate Hermite calls and
    // discards each call's derivative output. On `[0.0, 1e-200]` with
    // `x = 0 -> 1e200`, the discarded derivative `1.5e400` overflows binary64
    // while the state is finite and CSPICE N0067 `spkgeo` evaluates it cleanly.
    let pkts_normal = vec![
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        vec![1e200, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
    ];
    let epochs_normal = [0.0, 1e-200];
    // Pinned against CSPICE N0067 `spkgeo` with portable libm 0.2.16.
    let expected_bits: [u64; 6] = [
        0x6964_e718_d7d7_625a,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0x4008_0000_0000_0000,
    ];
    let (b18, d18) = build_type18(
        0,
        2,
        &pkts_normal,
        &epochs_normal,
        0.0,
        1e-200,
        DafByteOrder::LittleEndian,
    );
    let out18 =
        state6(evaluate_type18_state(&b18, DafByteOrder::LittleEndian, &d18, 0.5e-200).unwrap());
    assert_eq!(out18.map(f64::to_bits), expected_bits);

    let mini_normal = [Type19Mini {
        subtype: 0,
        window: 2,
        packets: &pkts_normal,
        epochs: &epochs_normal,
    }];
    let (b19, d19) = build_type19(
        &mini_normal,
        &epochs_normal,
        true,
        0.0,
        1e-200,
        DafByteOrder::BigEndian,
    );
    let out19 =
        state6(evaluate_type19_state(&b19, DafByteOrder::BigEndian, &d19, 0.5e-200).unwrap());
    assert_eq!(out19.map(f64::to_bits), expected_bits);

    // Extreme scale forcing exact rational fallback (`denom = 2^-1050` is
    // subnormal and the discarded derivative `1.5e300 * 2^1050` overflows
    // binary64, while exact position at the midpoint is `0.5 * 1e300`).
    let pkts_ext = vec![
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        vec![1e300, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
    ];
    let step_sub = pow2(-1050);
    let epochs_ext = [0.0, step_sub];
    let et_ext = 0.5 * step_sub;
    let (b18_e, d18_e) = build_type18(
        0,
        2,
        &pkts_ext,
        &epochs_ext,
        0.0,
        step_sub,
        DafByteOrder::LittleEndian,
    );
    let out18_e =
        state6(evaluate_type18_state(&b18_e, DafByteOrder::LittleEndian, &d18_e, et_ext).unwrap());
    assert_eq!(out18_e, [0.5 * 1e300_f64, 0.0, 0.0, 1.0, 2.0, 3.0]);

    let mini_ext = [Type19Mini {
        subtype: 0,
        window: 2,
        packets: &pkts_ext,
        epochs: &epochs_ext,
    }];
    let (b19_e, d19_e) = build_type19(
        &mini_ext,
        &epochs_ext,
        false,
        0.0,
        step_sub,
        DafByteOrder::LittleEndian,
    );
    let out19_e =
        state6(evaluate_type19_state(&b19_e, DafByteOrder::LittleEndian, &d19_e, et_ext).unwrap());
    assert_eq!(out19_e, [0.5 * 1e300_f64, 0.0, 0.0, 1.0, 2.0, 3.0]);

    // 8-packet window on subnormal steps (`2^-1050`): all value intermediates
    // are finite in binary64 `HRMINT` while the discarded derivative overflows.
    // Match CSPICE N0067 `spkgeo` bit for bit.
    let epochs8: Vec<f64> = (0..8).map(|i| i as f64 * step_sub).collect();
    let pkts8: Vec<Vec<f64>> = (0..8)
        .map(|i| {
            let x = if i >= 4 { 1e300 } else { 0.0 };
            vec![x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
        })
        .collect();
    let (b18_8, d18_8) = build_type18(
        0,
        8,
        &pkts8,
        &epochs8,
        epochs8[0],
        epochs8[7],
        DafByteOrder::LittleEndian,
    );
    let et8 = 3.5 * step_sub;
    let out18_8 =
        state6(evaluate_type18_state(&b18_8, DafByteOrder::LittleEndian, &d18_8, et8).unwrap());
    assert_eq!(
        out18_8.map(f64::to_bits),
        [
            0x7e27_e43c_8800_759b,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3ff0_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x4008_0000_0000_0000,
        ]
    );

    // 8-packet window (> 6) exercising `hermite_unequal_interval(..., false)`
    // when epoch differences overflow `f64::MAX` (`denom = +inf`) while the
    // exact position is finite.
    let epochs8_ovf: Vec<f64> = (-4..4).map(|k| (k as f64 + 0.5) * 0.4e308).collect();
    let (b18_ovf, d18_ovf) = build_type18(
        0,
        8,
        &pkts8,
        &epochs8_ovf,
        epochs8_ovf[0],
        epochs8_ovf[7],
        DafByteOrder::LittleEndian,
    );
    let out18_ovf =
        state6(evaluate_type18_state(&b18_ovf, DafByteOrder::LittleEndian, &d18_ovf, 0.0).unwrap());
    assert_eq!(out18_ovf, [0.5 * 1e300_f64, 0.0, 0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn type15_dmdt_matches_cspice_operation_order_on_normal_orbits() {
    // CSPICE N0067 `spke15.c:515` evaluates `(oneme2 / p) * sqrt((gm * oneme2) / p)`,
    // NOT `(oneme2 / p) * sqrt(gm * (oneme2 / p))`. At `dt = 0x410254462c6d6633`
    // (10.5 orbits), a 1-ULP shift in `dmdt` flips `k2pi` by `2*pi`; at
    // `dt = 0x43145267ddaba0c4`, all six components diverge by ~3 m.
    let rec = [
        0.0, 0.0, -0.37, 0.87, 1.0, 0.0, 0.0, 12000.26, 0.24, 0.0, 0.023, -0.035, 0.99, 398600.43,
        0.00108263, 6378.0,
    ];
    let (bytes, desc) = build_type15(rec, -2e15, 2e15, DafByteOrder::LittleEndian);

    // Pinned against CSPICE N0067 `spkgeo` with portable libm 0.2.16.
    let cases: [(u64, [u64; 6]); 2] = [
        (
            0x4102_5446_2c6d_6633,
            [
                0xc0ce_d427_662d_9afa,
                0xc072_4423_1a55_6e06,
                0xc072_97b0_6703_e646,
                0x3fbb_5b51_fbb1_633e,
                0xc010_2014_12b6_5a67,
                0xbffb_5a4a_0cf1_4a44,
            ],
        ),
        (
            0x4314_5267_ddab_a0c4,
            [
                0xc0c9_1691_da5d_a8d3,
                0xc0c0_ec1e_d319_ad4c,
                0xc0a7_c34a_3bc9_8132,
                0x4001_5ff5_86b0_eacb,
                0xc00c_ffcd_673e_7597,
                0x3ff2_7161_2760_ee30,
            ],
        ),
    ];
    for (et_bits, expected) in cases {
        let et = f64::from_bits(et_bits);
        let out =
            state6(evaluate_type15_state(&bytes, DafByteOrder::LittleEndian, &desc, et).unwrap());
        assert_eq!(
            out.map(f64::to_bits),
            expected,
            "type-15 dt=0x{et_bits:016x}"
        );
    }
}

#[test]
fn angles_from_1e10_to_f64_max_and_above_match_cspice_and_exact() {
    // 1. Type 17 normal path: finite angles from `1e10` through `f64::MAX` use
    //    `libm::sin`/`libm::cos` directly without pre-reduction, matching
    //    CSPICE N0067 `spkgeo` bit for bit.
    let normal_cases: [(f64, [u64; 6]); 5] = [
        (
            1e10,
            [
                0xc05f_bd45_3f42_e720,
                0x40c3_8a72_26be_71a3,
                0xc092_28db_e2ac_ba44,
                0xc020_be59_bff7_7219,
                0xbfe2_af96_9515_d46e,
                0x4015_9078_94a6_4792,
            ],
        ),
        (
            1e17,
            [
                0x40c0_7f47_4a29_b1cd,
                0xc0b4_f3bc_2daf_6500,
                0xc092_28db_e2ac_ba44,
                0x4010_5a57_6078_9aa8,
                0x401d_50e2_7af7_f35e,
                0x4015_9078_94a6_4792,
            ],
        ),
        (
            1e100,
            [
                0xc094_7d39_dafe_98aa,
                0x40c3_5fb2_ec6c_e4d1,
                0xc092_28db_e2ac_ba44,
                0xc020_7cbf_7c60_7540,
                0xbff9_2542_1d7e_63eb,
                0x4015_9078_94a6_4792,
            ],
        ),
        (
            pow2(1023),
            [
                0xc087_d13e_07ce_9e98,
                0xc0c3_7c50_5409_6fe5,
                0xc092_28db_e2ac_ba44,
                0x4020_c7f6_f6dc_2d15,
                0xbfc4_ba4b_8ace_ef98,
                0x4015_9078_94a6_4792,
            ],
        ),
        (
            f64::MAX,
            [
                0x40b3_5131_d79a_3b74,
                0xc0c0_fd1c_225b_fe0e,
                0xc092_28db_e2ac_ba44,
                0x401c_30ba_b3a5_bd1e,
                0x4012_3992_89ce_e0ef,
                0x4015_9078_94a6_4792,
            ],
        ),
    ];
    for (ra, expected) in normal_cases {
        let rec = [
            0.0, 10000.0, 0.1, -0.05, 0.5, 0.2, -0.3, 1e-5, 1e-3, -2e-5, ra, 0.5,
        ];
        let (bytes, desc) = build_type17(rec, -100.0, 100.0, DafByteOrder::LittleEndian);
        let out =
            state6(evaluate_type17_state(&bytes, DafByteOrder::LittleEndian, &desc, 10.0).unwrap());
        assert_eq!(out.map(f64::to_bits), expected, "type-17 normal ra={ra:e}");
    }

    // 2. Type 17 scaled path (`p0 = 1e200`): finite angles from `1e10` to `f64::MAX`
    //    verified against 1200-digit mpmath (relative tolerance 1e-13).
    let scaled_cases: [(f64, [f64; 6]); 4] = [
        (
            1e10,
            [
                -5903.410252700789,
                -7768.453957451841,
                2502.6706776735505,
                -1.9499123388019026,
                5.5043042929946875,
                8.028314557950711,
            ],
        ),
        (
            1e17,
            [
                -3276.956015982568,
                9190.249657656621,
                2502.6706776735505,
                5.674868632304968,
                -1.3767315951095158,
                8.028314557950711,
            ],
        ),
        (
            pow2(1023),
            [
                6570.055164583817,
                7213.425305294808,
                2502.6706776735505,
                1.453326773075407,
                -5.655737367448552,
                8.028314557950711,
            ],
        ),
        (
            f64::MAX,
            [
                1415.134534742325,
                9653.834665526523,
                2502.6706776735505,
                4.3667043056303045,
                -3.877037191733065,
                8.028314557950711,
            ],
        ),
    ];
    for (ra, expected) in scaled_cases {
        let rec = [
            0.0, 10000.0, 0.1, -0.05, 0.5, 1e200, 0.0, 0.0, 1e-3, 0.0, ra, 0.5,
        ];
        let (bytes, desc) = build_type17(rec, -100.0, 100.0, DafByteOrder::BigEndian);
        let out =
            state6(evaluate_type17_state(&bytes, DafByteOrder::BigEndian, &desc, 10.0).unwrap());
        assert_state_close(out, expected, 1e-13, &format!("type17 scaled ra={ra:e}"));
    }

    // 3. Type 17 above `f64::MAX`: `dt = 1e308, lr = 1e10` (`ml_dt = 1e318`) reduced
    //    exactly against true `pi`, verified against 1200-digit mpmath.
    let rec_above = [
        0.0, 10000.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1e10, 0.0, 0.0, 0.0,
    ];
    let (b_above, d_above) = build_type17(rec_above, 0.0, 1e308, DafByteOrder::LittleEndian);
    let out_above = state6(
        evaluate_type17_state(&b_above, DafByteOrder::LittleEndian, &d_above, 1e308).unwrap(),
    );
    assert_state_close(
        out_above,
        [
            0.0,
            -6989.688867539123,
            -8116.934530123222,
            0.0,
            66_107_758_584_069.01,
            -65_581_615_638_913.07,
        ],
        1e-13,
        "type17 ml_dt=1e318",
    );

    // 4. Type 15 with overflowing raw pole/periapsis vectors `[0, 1.5e308, 1.5e308]`
    //    and `[1.5e308, 0, 0]` at `et = 1e17`: after rescaling to unit vectors,
    //    all orbital intermediates are normal and match CSPICE N0067 bit for bit.
    let rec15 = [
        0.0, 0.0, 1.5e308, 1.5e308, 1.5e308, 0.0, 0.0, 10000.0, 0.0, 0.0, 0.0, 0.0, 1.0, 10000.0,
        0.1, 5000.0,
    ];
    let (b15, d15) = build_type15(rec15, 0.0, 2e17, DafByteOrder::LittleEndian);
    let out15 =
        state6(evaluate_type15_state(&b15, DafByteOrder::LittleEndian, &d15, 1e17).unwrap());
    assert_eq!(
        out15.map(f64::to_bits),
        [
            0xc0b2_546b_a16c_bd4d,
            0xc0c0_bfa8_26ef_7e21,
            0x40a0_7da3_bf4d_5184,
            0x3fe6_8c6b_8a26_6f45,
            0xbfcc_1119_d29e_1e36,
            0x3fe5_983d_2b4e_7d2e,
        ]
    );
}

#[test]
fn type17_scaled_kepler_preserves_tiny_hr_at_moderate_eccentricity() {
    // 1. With `p0 = 0`, every intermediate in CSPICE `EQNCPV` stays finite
    //    (including `hr = 0.4 * 2^-1074` underflowing to `0.0` in binary64),
    //    so the native path matches CSPICE N0067 `eqncpv_` bit for bit.
    let rec_native = [
        0.0,
        1e308,
        0.0,
        0.4,
        f64::from_bits(1),
        0.0,
        0.0,
        0.0,
        1e-308,
        0.0,
        0.0,
        0.0,
    ];
    let (bn, dn) = build_type17(rec_native, -1.0, 1.0, DafByteOrder::LittleEndian);
    let out_native =
        state6(evaluate_type17_state(&bn, DafByteOrder::LittleEndian, &dn, 0.0).unwrap());
    assert_eq!(
        out_native.map(f64::to_bits),
        [
            0x0000_0000_0000_0000,
            0x7fd5_5c57_6d81_5726,
            0x3cc1_ccf3_85eb_c8a0,
            0x0000_0000_0000_0000,
            0x8000_0000_0000_0002,
            0x3ff8_70be_4c1c_28b1,
        ]
    );

    // 2. With `p0 = 1e200`, `p * p` overflows binary64 so `type17_scaled` runs.
    //    With moderate eccentricity `k0 = 0.4` and smallest subnormal `ml = 2^-1074`,
    //    `hr_s = 0.4 * 2^-1074` must stay in `ScaledF64` rather than underflowing
    //    through `to_f64()`, yielding `z = y1 = 7.546977401149188e-16` directly.
    let rec_scaled = [
        0.0,
        1e308,
        0.0,
        0.4,
        f64::from_bits(1),
        1e200,
        0.0,
        0.0,
        1e-308,
        0.0,
        0.0,
        0.0,
    ];
    let (bs, ds) = build_type17(rec_scaled, -1.0, 1.0, DafByteOrder::LittleEndian);
    let out_scaled =
        state6(evaluate_type17_state(&bs, DafByteOrder::LittleEndian, &ds, 0.0).unwrap());
    let expected_z = 7.546_977_401_149_188e-16;
    assert!(
        ((out_scaled[2] - expected_z) / expected_z).abs() < 1e-13,
        "type17 scaled tiny hr z: got={:e} expected={expected_z:e}",
        out_scaled[2]
    );
    assert_eq!(out_scaled[1], -6e307);

    // Also test tiny normal `ml = 2^-50` and `2^-100` on the scaled path (`p0 = 1e200`).
    for exp in [-50i32, -100] {
        let ml = pow2(exp);
        let rec_small = [
            0.0, 1e308, 0.0, 0.4, ml, 1e200, 0.0, 0.0, 1e-308, 0.0, 0.0, 0.0,
        ];
        let (b, d) = build_type17(rec_small, -1.0, 1.0, DafByteOrder::BigEndian);
        let got = state6(evaluate_type17_state(&b, DafByteOrder::BigEndian, &d, 0.0).unwrap());
        let exp_z = 1e308 * (1.0 - 0.16_f64).sqrt() * (ml / 0.6);
        assert!(
            ((got[2] - exp_z) / exp_z).abs() < 1e-13,
            "exp={exp}: got={} expected={exp_z}",
            got[2]
        );
    }
}

#[test]
fn type17_subnormal_ml_matches_cspice_and_scaled_handles_nonzero_x() {
    // 1. Subnormal mean longitude with `h != 0` stays on the native path when
    //    all CSPICE `EQNCPV` values are finite, matching CSPICE N0067 bits.
    let native_cases: [(&str, [f64; 12], f64, [u64; 6]); 3] = [
        (
            "h=0.8 lon=2^-1074",
            [
                0.0,
                10000.0,
                0.8,
                0.0,
                f64::from_bits(1),
                0.0,
                0.0,
                0.0,
                1e-3,
                0.0,
                0.0,
                0.0,
            ],
            0.0,
            [
                0x0000_0000_0000_0000,
                0x40b2_c881_d2b0_428e,
                0xc0cb_4e86_38aa_0571,
                0x0000_0000_0000_0000,
                0x4003_6afa_a704_eb6c,
                0x4015_aea1_973d_93d2,
            ],
        ),
        (
            "h=0.5 k=0.3 lon=2^-1050",
            [
                0.0,
                10000.0,
                0.5,
                0.3,
                pow2(-1050),
                0.1,
                -0.2,
                1e-5,
                1e-3,
                -1e-5,
                0.45,
                1.05,
            ],
            0.0,
            [
                0x40b9_9267_76e8_dd10,
                0x40bd_dbba_4b11_479c,
                0xc09e_0738_3cb6_ba4c,
                0xc023_703a_1f98_0fe2,
                0x3fe9_31b6_c43e_909a,
                0x3fa1_f5d5_276e_dac0,
            ],
        ),
        (
            "lon+dt*lr in (0, 2^-1021)",
            [
                0.0,
                10000.0,
                0.5,
                0.3,
                pow2(-1050),
                0.1,
                -0.2,
                0.0,
                1.0,
                0.0,
                0.45,
                1.05,
            ],
            pow2(-1050),
            [
                0x40b9_9267_76e8_dd10,
                0x40bd_dbba_4b11_479c,
                0xc09e_0738_3cb6_ba4c,
                0xc0c3_00b3_503c_8228,
                0x4086_dbfb_ecba_d426,
                0x4054_5b81_2687_e860,
            ],
        ),
    ];
    for (label, rec, et, expected_bits) in native_cases {
        let (b, d) = build_type17(rec, -1.0, 1.0, DafByteOrder::LittleEndian);
        let out = state6(evaluate_type17_state(&b, DafByteOrder::LittleEndian, &d, et).unwrap());
        assert_eq!(out.map(f64::to_bits), expected_bits, "{label}");
    }

    // 2. When `p0 = 1e200` overflows `p * p` and triggers `type17_scaled`,
    //    `0 < |ml| < 2^-1021` with `h != 0` has `O(h)` Kepler root `x_s`, so
    //    `(sin(ml + x_s), cos(ml + x_s))` must evaluate trig on `ml + x_s`
    //    rather than linearizing `(ml + x_s, 1.0)`.
    let scaled_cases: [(&str, [f64; 12], f64); 3] = [
        (
            "scaled h=0.8 lon=2^-1074",
            [
                0.0,
                10000.0,
                0.8,
                0.0,
                f64::from_bits(1),
                1e200,
                0.0,
                0.0,
                1e-3,
                0.0,
                0.0,
                0.0,
            ],
            0.0,
        ),
        (
            "scaled h=0.5 k=0.3 lon=2^-1050",
            [
                0.0,
                10000.0,
                0.5,
                0.3,
                pow2(-1050),
                1e200,
                -0.2,
                1e-5,
                1e-3,
                -1e-5,
                0.45,
                1.05,
            ],
            0.0,
        ),
        (
            "scaled lon+dt*lr in (0, 2^-1021)",
            [
                0.0,
                10000.0,
                0.5,
                0.3,
                pow2(-1050),
                1e200,
                -0.2,
                0.0,
                1.0,
                0.0,
                0.45,
                1.05,
            ],
            pow2(-1050),
        ),
    ];
    for (label, rec, et) in scaled_cases {
        let (b, d) = build_type17(rec, -1.0, 1.0, DafByteOrder::BigEndian);
        let out = state6(evaluate_type17_state(&b, DafByteOrder::BigEndian, &d, et).unwrap());
        let expected = hp_type17(rec, et);
        assert_state_close(out, expected, 1e-13, label);
    }
}

#[test]
fn types_5_and_15_ordinary_orbits_with_subnormals_or_unused_fields_match_cspice() {
    // 1. Type 5 ordinary LEO orbits (1 day and 100 years) with near-underflow
    //    and subnormal coordinates match CSPICE N0067 `prop2b_` bit for bit.
    let t5_cases: [(&str, [f64; 6], f64, [u64; 6]); 4] = [
        (
            "t5 vx=1e-307 dt=1d",
            [7000.0, 0.0, 0.0, 1e-307, 7.546, 0.0],
            86400.0,
            [
                0x40a8_8436_118f_2727,
                0xc0b8_711e_5238_d817,
                0x0000_0000_0000_0000,
                0x401a_fb35_7b1c_769a,
                0x400b_1011_48dc_3acf,
                0x0000_0000_0000_0000,
            ],
        ),
        (
            "t5 vx=1e-307 dt=100y",
            [7000.0, 0.0, 0.0, 1e-307, 7.546, 0.0],
            3.15e9,
            [
                0xc0a8_e700_1b9c_0c9c,
                0xc0b8_5800_2ba3_5811,
                0x8000_0000_0000_0000,
                0x401a_df91_b11e_c595,
                0xc00b_7da5_54b6_5168,
                0x0000_0000_0000_0000,
            ],
        ),
        (
            "t5 z=1e-310 dt=1d",
            [7000.0, 0.0, 1e-310, 0.0, 7.546, 0.0],
            86400.0,
            [
                0x40a8_8436_118f_2727,
                0xc0b8_711e_5238_d817,
                0x0000_0840_a336_f038,
                0x401a_fb35_7b1c_769a,
                0x400b_1011_48dc_3acf,
                0x0000_0004_8a84_da18,
            ],
        ),
        (
            "t5 z=1e-310 dt=100y",
            [7000.0, 0.0, 1e-310, 0.0, 7.546, 0.0],
            3.15e9,
            [
                0xc0a8_e700_1b9c_0c9c,
                0xc0b8_5800_2ba3_5811,
                0x8000_0861_e41a_6ad8,
                0x401a_df91_b11e_c595,
                0xc00b_7da5_54b6_5168,
                0x0000_0004_85dd_f5c8,
            ],
        ),
    ];
    for (label, s0, dt, expected) in t5_cases {
        let (b, d) = build_type5(
            398600.43,
            &[s0],
            &[0.0],
            0.0,
            dt,
            DafByteOrder::LittleEndian,
        );
        let out = state6(evaluate_type5_state(&b, DafByteOrder::LittleEndian, &d, dt).unwrap());
        assert_eq!(out.map(f64::to_bits), expected, "{label}");
    }

    // 2. Type 15 ordinary LEO orbits (1 day and 10 years) with underflowing
    //    squares, subnormal components, and unused fields under flags 1/2/3,
    //    `j2 == 0`, `ecc >= 1`, and `periapsis <= radius` match CSPICE N0067
    //    `spke15_` bit for bit.
    let sub1 = f64::from_bits(1);
    let t15_cases: [(&str, [f64; 16], f64, [u64; 6]); 12] = [
        (
            "t15 ecc=1e-200 1d",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 1e-200, 0.0, 0.0, 0.3, 0.95, 398600.43,
                0.00108263, 6378.0,
            ],
            86400.0,
            [
                0x40ad_8d68_9b6b_29f9,
                0xc0b7_000d_78c9_6dc9,
                0x4062_88ae_d4e0_9808,
                0x4019_5fd1_8d2d_4615,
                0x4010_52d3_bf7d_75db,
                0x3fcc_26f2_7ca6_c988,
            ],
        ),
        (
            "t15 ecc=1e-200 10y",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 1e-200, 0.0, 0.0, 0.3, 0.95, 398600.43,
                0.00108263, 6378.0,
            ],
            3.15e8,
            [
                0xc0af_ffe9_b0e1_ae16,
                0x40b1_d147_2acd_1866,
                0xc0aa_6612_6878_b15e,
                0xc018_72ea_209a_f4a3,
                0xc00e_15e2_dbde_7d10,
                0x4002_a91d_1774_727c,
            ],
        ),
        (
            "t15 j2=1e-308",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.01, 0.0, 0.0, 0.3, 0.95, 398600.43,
                1e-308, 6378.0,
            ],
            86400.0,
            [
                0x40a6_bde3_b39a_3fb2,
                0xc0b8_be03_3b1b_b01a,
                0x0000_0000_0000_0000,
                0x401b_6d2f_9ddc_ef69,
                0x4009_d00b_cace_e8b2,
                0x0000_0000_0000_0000,
            ],
        ),
        (
            "t15 radius=1e-160",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.01, 0.0, 0.0, 0.3, 0.95, 398600.43,
                0.00108263, 1e-160,
            ],
            86400.0,
            [
                0x40a6_bde3_b39a_3fb2,
                0xc0b8_be03_3b1b_b01a,
                0x0000_0000_0000_0000,
                0x401b_6d2f_9ddc_ef69,
                0x4009_d00b_cace_e8b2,
                0x0000_0000_0000_0000,
            ],
        ),
        (
            "t15 pole=[0,1,1e-200]",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.01, 0.0, 0.0, 1.0, 1e-200, 398600.43,
                0.00108263, 6378.0,
            ],
            86400.0,
            [
                0x40a3_97df_2478_cd43,
                0xc0b9_681e_a445_4364,
                0x16ee_1f0d_aa8c_eda0,
                0x401c_2e98_2f15_61ba,
                0x4006_5247_9177_f32a,
                0x1665_a99b_d4d5_6bb4,
            ],
        ),
        (
            "t15 tp=[0,1e-310,1]",
            [
                0.0, 0.0, 1e-310, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.01, 0.0, 0.0, 0.3, 0.95, 398600.43,
                0.00108263, 6378.0,
            ],
            86400.0,
            [
                0x40ab_f1a2_9737_2ab8,
                0xc0b7_5d9f_6957_4b70,
                0x4061_a002_f753_cd80,
                0x4019_da3a_d89d_2c46,
                0x400f_9975_7297_3ca1,
                0x3fcc_ba56_d120_9f68,
            ],
        ),
        (
            "t15 flag=1",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.01, 1.0, 0.0, 0.3, 0.95, 398600.43,
                0.00108263, 6378.0,
            ],
            86400.0,
            [
                0x40a0_f1b9_5907_08ee,
                0xc0b9_e045_152b_abf0,
                0x4056_ea40_5f93_e1b0,
                0x401c_b32d_244d_b5ec,
                0x4003_660b_d0ac_2f84,
                0x3fd0_3435_d63c_c65a,
            ],
        ),
        (
            "t15 flag=2",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.01, 2.0, 0.0, 0.3, 0.95, 398600.43,
                0.00108263, 6378.0,
            ],
            86400.0,
            [
                0x40b0_8d6c_0288_0fbd,
                0xc0b5_9f1f_1e33_006e,
                0x0000_0000_0000_0000,
                0x4017_e690_b3dc_31e2,
                0x4012_a480_a5fd_836d,
                0x0000_0000_0000_0000,
            ],
        ),
        (
            "t15 flag=3 unused subnormals",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.01, 3.0, 0.0, 0.0, sub1, 398600.43,
                sub1, sub1,
            ],
            86400.0,
            [
                0x40a6_bde3_b39a_3fb2,
                0xc0b8_be03_3b1b_b01b,
                0x0000_0000_0000_0000,
                0x401b_6d2f_9ddc_ef69,
                0x4009_d00b_cace_e8b2,
                0x0000_0000_0000_0000,
            ],
        ),
        (
            "t15 j2=0 unused subnormals",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.01, 0.0, 0.0, 0.0, sub1, 398600.43,
                0.0, sub1,
            ],
            86400.0,
            [
                0x40a6_bde3_b39a_3fb2,
                0xc0b8_be03_3b1b_b01b,
                0x0000_0000_0000_0000,
                0x401b_6d2f_9ddc_ef69,
                0x4009_d00b_cace_e8b2,
                0x0000_0000_0000_0000,
            ],
        ),
        (
            "t15 ecc>=1 unused subnormals",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 1.2, 0.0, 0.0, 0.0, sub1, 398600.43,
                sub1, sub1,
            ],
            86400.0,
            [
                0xc118_0bcc_619e_4bf7,
                0x4110_b5fc_27c2_5708,
                0x0000_0000_0000_0000,
                0xc011_39b6_34c0_190c,
                0x4006_de7c_d485_d8b2,
                0x0000_0000_0000_0000,
            ],
        ),
        (
            "t15 periapsis<=radius unused subnormals",
            [
                0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 7000.0, 0.2, 0.0, 0.0, 0.0, sub1, 398600.43,
                sub1, 6500.0,
            ],
            86400.0,
            [
                0x40b4_0b00_7bb0_5982,
                0xc0a7_e687_9d69_fd3f,
                0x0000_0000_0000_0000,
                0x400e_ea5e_385c_82bf,
                0x401f_f66c_a64c_404a,
                0x0000_0000_0000_0000,
            ],
        ),
    ];
    for (label, rec, dt, expected) in t15_cases {
        let (b, d) = build_type15(rec, 0.0, dt, DafByteOrder::LittleEndian);
        let out = state6(evaluate_type15_state(&b, DafByteOrder::LittleEndian, &d, dt).unwrap());
        assert_eq!(out.map(f64::to_bits), expected, "{label}");
    }

    // 3. Well-conditioned overflowing scaled orbits (circular w=70, parabolic
    //    x~18.2, hyperbolic w~50) succeed and match the exact power-of-2
    //    dimensionally equivalent unit-scale `PROP2B` orbit.
    let r_sc = pow2(600);
    let v_sc = pow2(200);
    let gm_sc = pow2(1000);
    let t_sc = pow2(400);
    let scaled_orbits: [(&str, f64, f64); 3] = [
        ("scaled circular w=70", 1.0, 70.0),
        ("scaled parabolic x~18.2", 2.0_f64.sqrt(), 1000.0),
        ("scaled hyperbolic w~50", 3.0_f64.sqrt(), 1e21),
    ];
    for (label, v_mul, dt_unit) in scaled_orbits {
        let s0_unit = [1.0, 0.0, 0.0, 0.0, v_mul, 0.0];
        let (bu, du) = build_type5(
            1.0,
            &[s0_unit],
            &[0.0],
            0.0,
            dt_unit,
            DafByteOrder::BigEndian,
        );
        let unit_out =
            state6(evaluate_type5_state(&bu, DafByteOrder::BigEndian, &du, dt_unit).unwrap());
        let exp = [
            unit_out[0] * r_sc,
            unit_out[1] * r_sc,
            unit_out[2] * r_sc,
            unit_out[3] * v_sc,
            unit_out[4] * v_sc,
            unit_out[5] * v_sc,
        ];
        let s0 = [r_sc, 0.0, 0.0, 0.0, v_mul * v_sc, 0.0];
        let dt = dt_unit * t_sc;
        let (b, d) = build_type5(gm_sc, &[s0], &[0.0], 0.0, dt, DafByteOrder::BigEndian);
        let out = state6(evaluate_type5_state(&b, DafByteOrder::BigEndian, &d, dt).unwrap());
        assert_state_close(out, exp, 1e-12, label);
    }
}

#[test]
fn extreme_uncertifiable_scaled_conics_return_typed_error() {
    // Type 5 extreme scaled circular orbit (`r0 = 1e-200, v0 = 1e100, gm = 1,
    // dt = 1e-283`) accumulates ~1e17 radians of orbital phase; 53-bit
    // extended-exponent arithmetic cannot certify phase and must return a typed
    // error rather than a wrong finite state.
    let s0 = [1e-200, 0.0, 0.0, 0.0, 1e100, 0.0];
    let (b5, d5) = build_type5(1.0, &[s0], &[0.0], 0.0, 1e-283, DafByteOrder::LittleEndian);
    assert!(matches!(
        evaluate_type5_state(&b5, DafByteOrder::LittleEndian, &d5, 1e-283),
        Err(SpkError::InvalidDoubleField { .. })
    ));

    // At the exact second record epoch `et == t2` on an extreme span where the
    // unused left propagation is uncertifiable, the scaled path returns the
    // exact right state without failing on the discarded left branch.
    let (b5_end, d5_end) = build_type5(
        1.0,
        &[s0, s0],
        &[0.0, 1e-283],
        0.0,
        1e-283,
        DafByteOrder::LittleEndian,
    );
    let at_t2 =
        state6(evaluate_type5_state(&b5_end, DafByteOrder::LittleEndian, &d5_end, 1e-283).unwrap());
    assert_eq!(at_t2, s0);

    // Type 15 extreme scaled precession (`j2 = 1e100` on tiny scale) cannot
    // certify precession phase in 53-bit `ScaledF64` and returns a typed error.
    let rec15 = [
        0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1e-300, 0.0, 0.0, 0.0, 1.0, 1.0, 1e-300, 1e100, 0.5e-300,
    ];
    let (b15, d15) = build_type15(rec15, 0.0, 1e-300, DafByteOrder::LittleEndian);
    assert!(matches!(
        evaluate_type15_state(&b15, DafByteOrder::LittleEndian, &d15, 1e-300),
        Err(SpkError::InvalidDoubleField { .. })
    ));
}

#[test]
fn type21_preserves_subnormal_binary64_bits_and_recovers_overflow() {
    let build_type21 = |line: &[f64; 71], epoch: f64, start_et: f64, stop_et: f64| {
        let mut words = Vec::with_capacity(74);
        words.extend_from_slice(line);
        words.push(epoch);
        words.push(15.0); // MAXDIM
        words.push(1.0); // record count
        let bytes = encode_words(&words, DafByteOrder::LittleEndian);
        let desc = make_descriptor(21, start_et, stop_et, words.len());
        (bytes, desc)
    };

    // 1. Subnormal intermediate `dt[0][0] * w[0]` where binary64 `SPKE21`
    //    underflows to zero while exact rational arithmetic gives a non-zero
    //    value: pin exact 4.6.0 / CSPICE N0067 `spke21_` bits.
    let mut line_sub5 = [0.0; 71];
    line_sub5[0] = 0.0; // tl
    line_sub5[1..16].fill(1.0);
    line_sub5[22] = f64::from_bits(5); // dt(1, 1) = 5 * 2^-1074
    line_sub5[67] = 2.0; // KQMAX1
    line_sub5[68] = 1.0; // KQ(1)
    let (b_sub5, d_sub5) = build_type21(&line_sub5, 1.0, 0.0, 1.0);
    let out_sub5 =
        state6(evaluate_type21_state(&b_sub5, DafByteOrder::LittleEndian, &d_sub5, 0.5).unwrap());
    // Binary64 SPKE21: `5 * 2^-1074 * 0.5` rounds to `2 * 2^-1074`, times `0.5`
    // -> `1 * 2^-1074`, times `0.5` -> `0.0` (`0x0`), whereas exact rational
    // gives `1.25 * 2^-1074` -> `2^-1074` (`0x1`).
    assert_eq!(
        out_sub5.map(f64::to_bits),
        [
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0002,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
        ]
    );

    let mut line_sub1 = [0.0; 71];
    line_sub1[0] = 0.0;
    line_sub1[1..16].fill(1.0);
    line_sub1[22] = f64::from_bits(1); // dt(1, 1) = 2^-1074
    line_sub1[67] = 2.0;
    line_sub1[68] = 1.0;
    let (b_sub1, d_sub1) = build_type21(&line_sub1, 1e300, 0.0, 1e300);
    let out_sub1 =
        state6(evaluate_type21_state(&b_sub1, DafByteOrder::LittleEndian, &d_sub1, 1e300).unwrap());
    // Binary64 SPKE21: `2^-1074 * 0.5` underflows to `0.0` so `pos = 0x0`
    // (whereas exact rational gives ~2.47e276); `vel = 1e300 * 2^-1074`.
    assert_eq!(
        out_sub1.map(f64::to_bits),
        [
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3b17_e43c_8800_759c,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
        ]
    );

    // 2. Overflowing `delta = et - tl` (`2^1023 - (-2^1023) = +inf`) where the
    //    exact state `refpos + delta * refvel = 2.0` is finite: recovered
    //    exactly via rational arithmetic instead of returning `Err`.
    let big = pow2(1023);
    let inv_big = pow2(-1023);
    let mut line_ovf = [0.0; 71];
    line_ovf[0] = -big; // tl
    for j in 0..15 {
        line_ovf[1 + j] = 1.0;
    }
    line_ovf[17] = inv_big; // refvel x
    line_ovf[67] = 1.0; // KQMAX1
    let (b_ovf, d_ovf) = build_type21(&line_ovf, big, -big, big);
    let out_ovf =
        state6(evaluate_type21_state(&b_ovf, DafByteOrder::LittleEndian, &d_ovf, big).unwrap());
    assert_eq!(out_ovf, [2.0, 0.0, 0.0, inv_big, 0.0, 0.0]);
}

#[test]
fn mda_types_1_and_21_preserve_cspice_bits_when_unused_intermediates_overflow() {
    let build_type21 =
        |line: &[f64; 71], epoch: f64, start_et: f64, stop_et: f64, order: DafByteOrder| {
            let mut words = Vec::with_capacity(74);
            words.extend_from_slice(line);
            words.push(epoch);
            words.push(15.0); // MAXDIM
            words.push(1.0); // record count
            let bytes = encode_words(&words, order);
            let desc = make_descriptor(21, start_et, stop_et, words.len());
            (bytes, desc)
        };

    // 1. Standard `KQMAX1 = max(KQ) + 1 = 3` (`mq2 = 1`) where the unused final
    //    `tp = delta + g[0] = 2e308` overflows while every consumed term is
    //    finite. Exact CSPICE N0067 `spke01_`/`spke21_` bits must be preserved
    //    (`0x7fea67b3bbddfeba` rather than exact rational `0x7fea67b3bbddfeb9`).
    let mut line_tp = [0.0; 71];
    line_tp[0] = 0.0; // tl
    line_tp[1] = 1e308; // g[0]
    line_tp[2..16].fill(1.0);
    line_tp[23] = pow2(-1020); // dt(2, 1)
    line_tp[67] = 3.0; // KQMAX1
    line_tp[68] = 2.0; // KQ(1)
    line_tp[69] = 2.0; // KQ(2)
    line_tp[70] = 2.0; // KQ(3)
    let expected_tp: [u64; 6] = [
        0x7fea_67b3_bbdd_feba,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x4011_ccf3_85eb_c8a0,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
    ];

    // 2. Unused higher-order `fc[2] = 1.5 / 1e-309 = +inf` with `kqmax1 = 4`,
    //    `kq = [1, 1, 1]`. Every component reads only `w[1]` / `w[0]` and
    //    produces finite CSPICE N0067 `spke01_`/`spke21_` bits (`pos[0] = 0x0`,
    //    `vel[0] = 0x2`), rather than rational `pos[0] = 0x1`.
    let mut line_fc = [0.0; 71];
    line_fc[0] = 0.0; // tl
    line_fc[1..16].fill(1.0);
    line_fc[2] = 1e-309; // g[1]
    line_fc[22] = f64::from_bits(5); // dt(1, 1) = 5 * 2^-1074
    line_fc[67] = 4.0; // KQMAX1
    line_fc[68] = 1.0; // KQ(1)
    line_fc[69] = 1.0; // KQ(2)
    line_fc[70] = 1.0; // KQ(3)
    let expected_fc: [u64; 6] = [
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0002,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
    ];

    // 3. Mixed `kq = [3, 1, 1]` with `g[1] = 1e-309`: component 0 consumes the
    //    overflowing `fc[2]`/`w` terms (NaN in CSPICE) and recovers exact
    //    rational values `(5/192) * 2^-1050 / g[1]` and `(1/6) * 2^-1050 / g[1]`,
    //    while component 1 stays finite and keeps CSPICE's exact binary64 bits.
    let mut line_mixed = [0.0; 71];
    line_mixed[0] = 0.0; // tl
    line_mixed[1..16].fill(1.0);
    line_mixed[2] = 1e-309; // g[1]
    line_mixed[24] = pow2(-1050); // dt(3, 1)
    line_mixed[37] = f64::from_bits(5); // dt(1, 2) = 5 * 2^-1074
    line_mixed[67] = 4.0; // KQMAX1
    line_mixed[68] = 3.0; // KQ(1)
    line_mixed[69] = 1.0; // KQ(2)
    line_mixed[70] = 1.0; // KQ(3)
    let dt3 = rat(pow2(-1050));
    let g1 = rat(1e-309);
    let expected_mixed_pos0 = (BigRational::new(5.into(), 192.into()) * &dt3 / &g1)
        .to_f64()
        .unwrap();
    let expected_mixed_vel0 = (BigRational::new(1.into(), 6.into()) * &dt3 / &g1)
        .to_f64()
        .unwrap();
    let expected_mixed: [u64; 6] = [
        expected_mixed_pos0.to_bits(),
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
        expected_mixed_vel0.to_bits(),
        0x0000_0000_0000_0002,
        0x0000_0000_0000_0000,
    ];

    for order in [DafByteOrder::LittleEndian, DafByteOrder::BigEndian] {
        let (b1_tp, d1_tp) = build_type1(&[line_tp], &[1e308], 0.0, 1e308, order);
        let out1_tp = state6(evaluate_type1_state(&b1_tp, order, &d1_tp, 1e308).unwrap());
        assert_eq!(out1_tp.map(f64::to_bits), expected_tp);

        let (b21_tp, d21_tp) = build_type21(&line_tp, 1e308, 0.0, 1e308, order);
        let out21_tp = state6(evaluate_type21_state(&b21_tp, order, &d21_tp, 1e308).unwrap());
        assert_eq!(out21_tp.map(f64::to_bits), expected_tp);

        let (b1_fc, d1_fc) = build_type1(&[line_fc], &[1.0], 0.0, 1.0, order);
        let out1_fc = state6(evaluate_type1_state(&b1_fc, order, &d1_fc, 0.5).unwrap());
        assert_eq!(out1_fc.map(f64::to_bits), expected_fc);

        let (b21_fc, d21_fc) = build_type21(&line_fc, 1.0, 0.0, 1.0, order);
        let out21_fc = state6(evaluate_type21_state(&b21_fc, order, &d21_fc, 0.5).unwrap());
        assert_eq!(out21_fc.map(f64::to_bits), expected_fc);

        let (b1_mix, d1_mix) = build_type1(&[line_mixed], &[1.0], 0.0, 1.0, order);
        let out1_mix = state6(evaluate_type1_state(&b1_mix, order, &d1_mix, 0.5).unwrap());
        assert_eq!(out1_mix.map(f64::to_bits), expected_mixed);

        let (b21_mix, d21_mix) = build_type21(&line_mixed, 1.0, 0.0, 1.0, order);
        let out21_mix = state6(evaluate_type21_state(&b21_mix, order, &d21_mix, 0.5).unwrap());
        assert_eq!(out21_mix.map(f64::to_bits), expected_mixed);
    }
}

// ============================================================================
// Binary64 exponent-range sweep tests (one sweep per SPK segment type)
// ============================================================================

/// Shared binary64 state scales from smallest subnormal (`2^-1074`) to `f64::MAX`.
fn state_scales() -> [f64; 9] {
    [
        f64::from_bits(1), // 2^-1074 (smallest subnormal)
        pow2(-1050),       // mid subnormal
        f64::MIN_POSITIVE, // 2^-1022 (smallest normal)
        pow2(-500),
        1.0,
        pow2(500),
        pow2(950),
        pow2(1020),
        f64::MAX * 0.5,
    ]
}

/// Shared epoch configurations covering subnormal steps, mid scales, large scales,
/// and spans exceeding `f64::MAX`.
fn equal_epoch_grids() -> [(f64, f64); 8] {
    [
        (0.0, pow2(-1070)),          // subnormal step
        (-pow2(-1060), pow2(-1062)), // subnormal start and step
        (0.0, f64::MIN_POSITIVE),    // smallest normal step
        (-pow2(-500), pow2(-502)),
        (-10.0, 2.5), // ordinary scale (SPICELIB path)
        (pow2(500), pow2(498)),
        (-pow2(1020), pow2(1019)),
        (-2.5 * pow2(1022), 0.9 * pow2(1022)), // span > f64::MAX
    ]
}

fn exact_grid_epochs(start: f64, step: f64, count: usize) -> Vec<BigRational> {
    let s = rat(start);
    let h = rat(step);
    (0..count)
        .map(|k| &s + BigRational::from_integer(k.into()) * &h)
        .collect()
}

fn query_points(t_lo: f64, t_hi: f64) -> [f64; 5] {
    let mid = (rat(t_lo) + rat(t_hi)) / BigRational::from_integer(2.into());
    let q1 = (rat(t_lo) * BigRational::from_integer(3.into()) + rat(t_hi))
        / BigRational::from_integer(4.into());
    let q3 = (rat(t_lo) + rat(t_hi) * BigRational::from_integer(3.into()))
        / BigRational::from_integer(4.into());
    [
        t_lo,
        q1.to_f64().unwrap(),
        mid.to_f64().unwrap(),
        q3.to_f64().unwrap(),
        t_hi,
    ]
}

#[test]
fn sweep_type1_binary64_range() {
    // Sweep epochs (subnormal to overflow span), step-size vectors `g`, state
    // scales (`2^-1074 .. f64::MAX/2`), and orders `kqmax1 in {1, 2, 4, 15}`.
    // Derived bound: exact rational MDA recovery gives 0 ULP when outside normal
    // range; on normal SPICELIB path, <= 256 ULP relative to exact rational MDA.
    let mut cases = 0usize;
    let grids: [(f64, f64, f64); 7] = [
        (0.0, pow2(-1070), pow2(-1069)), // subnormal
        (-pow2(-1050), pow2(-1050), pow2(-1050)),
        (0.0, f64::MIN_POSITIVE, f64::MIN_POSITIVE),
        (0.0, 1.0, 1.0), // normal SPICELIB
        (0.0, pow2(400), pow2(400)),
        (-1.5e308, 1.5e308, 1.0e308),  // delta overflows f64
        (-1.0e200, 1.0e200, 1.0e-200), // delta/g overflows f64
    ];
    let scales = [
        f64::from_bits(1),
        pow2(-1040),
        f64::MIN_POSITIVE,
        1.0,
        pow2(500),
        f64::MAX * 0.5,
    ];
    for (gi, &(t0, t1, g_step)) in grids.iter().enumerate() {
        let order = if gi % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let epochs = [t0, t1];
        let orders: &[usize] = if gi == 6 {
            &[1, 2, 4, 8]
        } else {
            &[1, 2, 4, 15]
        };
        for &scale in &scales {
            for &kqmax1 in orders {
                let mut line = [0.0_f64; 71];
                line[0] = t1; // TL
                for j in 0..15 {
                    line[1 + j] = g_step;
                }
                // Constant position `scale` on x, `-scale` on y, `0.5 * scale` on z;
                // zero velocity and zero DT so result is finite at every epoch scale.
                line[16] = scale;
                line[18] = -scale;
                line[20] = (rat(scale) / BigRational::from_integer(2.into()))
                    .to_f64()
                    .unwrap();
                // For moderate scales also exercise non-zero quadratic DT on x.
                let dt_val = if scale == 1.0 && g_step == 1.0 {
                    0.25
                } else {
                    0.0
                };
                line[22] = dt_val;
                line[67] = kqmax1 as f64;
                line[68] = (kqmax1 - 1) as f64;
                line[69] = (kqmax1 - 1).min(2) as f64;
                line[70] = 0.0;

                let mut line0 = line;
                line0[0] = t0;
                let (bytes, desc) = build_type1(&[line0, line], &epochs, t0, t1, order);
                for &et in &query_points(t0, t1) {
                    let out = state6(evaluate_type1_state(&bytes, order, &desc, et).unwrap());
                    let tl = if et <= t0 { t0 } else { t1 };
                    let delta = rat(et) - rat(tl);
                    let exp_x = if dt_val != 0.0 && kqmax1 >= 2 {
                        (rat(scale)
                            + &delta * &delta * rat(dt_val) / BigRational::from_integer(2.into()))
                        .to_f64()
                        .unwrap()
                    } else {
                        scale
                    };
                    let exp_vx = if dt_val != 0.0 && kqmax1 >= 2 {
                        (&delta * rat(dt_val)).to_f64().unwrap()
                    } else {
                        0.0
                    };
                    assert!(
                        ulp_distance(out[0], exp_x) <= 4,
                        "type1 g={gi} scale={scale:e} kq={kqmax1} et={et:e}: {} vs {}",
                        out[0],
                        exp_x
                    );
                    assert_eq!(out[1].to_bits(), (-scale).to_bits());
                    assert!(
                        ulp_distance(out[3], exp_vx) <= 4,
                        "type1 vx g={gi} kq={kqmax1}: {} vs {}",
                        out[3],
                        exp_vx
                    );
                    cases += 1;
                }
            }
        }
    }
    // Verify true overflow produces a typed error.
    let mut ovf = [0.0_f64; 71];
    ovf[0] = 0.0;
    ovf[1..16].fill(1.0);
    ovf[16] = f64::MAX;
    ovf[17] = f64::MAX;
    ovf[67] = 1.0;
    let (b_ovf, d_ovf) = build_type1(&[ovf], &[2.0], 0.0, 2.0, DafByteOrder::LittleEndian);
    assert!(matches!(
        evaluate_type1_state(&b_ovf, DafByteOrder::LittleEndian, &d_ovf, 2.0),
        Err(SpkError::InvalidDoubleField { .. })
    ));
    assert!(
        cases >= 600,
        "expected >= 600 type-1 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type8_binary64_range() {
    let mut cases = 0usize;
    let grids = equal_epoch_grids();
    let scales = state_scales();
    for (gi, &(start, step)) in grids.iter().enumerate() {
        let order = if gi % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let count = 8usize;
        let exact_epochs = exact_grid_epochs(start, step, count);
        let stop_et = exact_epochs[count - 1].to_f64().unwrap();
        for &degree in &[1usize, 2, 3, 5] {
            for &scale in &scales {
                // Exact linear function in grid index `k`: `x_k = scale * (0.25 + 0.125 * k)`
                // (never overflows `f64::MAX` since max factor is `1.125` and max scale is `0.5 * MAX`).
                let states: Vec<[f64; 6]> = (0..count)
                    .map(|k| {
                        let v = (rat(scale)
                            * (BigRational::new(1.into(), 4.into())
                                + BigRational::new(k.into(), 8.into())))
                        .to_f64()
                        .unwrap();
                        [v, scale, -v, 0.0, 0.0, 0.0]
                    })
                    .collect();
                let (bytes, desc) =
                    build_type8_or_12(8, start, step, degree, &states, start, stop_et, order);
                let probes = [
                    start,
                    exact_epochs[1].to_f64().unwrap(),
                    ((&exact_epochs[3] + &exact_epochs[4]) / BigRational::from_integer(2.into()))
                        .to_f64()
                        .unwrap(),
                    stop_et,
                ];
                for &et in &probes {
                    let out = state6(evaluate_type8_state(&bytes, order, &desc, et).unwrap());
                    // Recompute exact expected window and Lagrange value in BigRational.
                    let window = degree + 1;
                    let off = (rat(et) - rat(start)) / rat(step);
                    let idx_rat = if window % 2 == 1 {
                        let half = BigRational::new(1.into(), 2.into());
                        if off < BigRational::zero() {
                            -(half - off).floor().to_integer()
                        } else {
                            (off + half).floor().to_integer()
                        }
                    } else {
                        off.trunc().to_integer()
                    };
                    let first = idx_rat
                        .to_isize()
                        .unwrap()
                        .saturating_sub((degree / 2) as isize)
                        .clamp(0, (count - window) as isize)
                        as usize;
                    let win_t = &exact_epochs[first..first + window];
                    let win_x: Vec<f64> =
                        states[first..first + window].iter().map(|s| s[0]).collect();
                    let exp_x = ref_lagrange_exact(win_t, &win_x, &rat(et));
                    let ulps = ulp_distance(out[0], exp_x);
                    assert!(
                        ulps <= 64,
                        "type8 g={gi} deg={degree} scale={scale:e} et={et:e}: {} vs {} ({ulps} ulp)",
                        out[0],
                        exp_x
                    );
                    assert!(
                        ulp_distance(out[1], scale) <= 64,
                        "type8 const y g={gi} deg={degree} scale={scale:e}: {} vs {}",
                        out[1],
                        scale
                    );
                    cases += 1;
                }
            }
        }
    }
    assert!(
        cases >= 900,
        "expected >= 900 type-8 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type9_binary64_range() {
    let mut cases = 0usize;
    let grids: [Vec<f64>; 6] = [
        vec![
            0.0,
            pow2(-1070),
            pow2(-1068),
            pow2(-1067),
            pow2(-1065),
            pow2(-1064),
        ],
        vec![
            0.0,
            f64::MIN_POSITIVE,
            3.0 * f64::MIN_POSITIVE,
            6.0 * f64::MIN_POSITIVE,
            10.0 * f64::MIN_POSITIVE,
            15.0 * f64::MIN_POSITIVE,
        ],
        vec![-10.0, -4.0, 0.0, 3.0, 8.0, 15.0],
        vec![
            pow2(500),
            pow2(500) + pow2(498),
            pow2(500) + pow2(499),
            pow2(501),
            pow2(501) + pow2(499),
            pow2(502),
        ],
        vec![-1.5e308, -0.75e308, -0.1e308, 0.25e308, 0.9e308, 1.5e308],
        // Large window (degree 7, 8 points) exercising BigInterval path
        vec![
            -1.6e308, -1.2e308, -0.7e308, -0.2e308, 0.3e308, 0.8e308, 1.3e308, 1.7e308,
        ],
    ];
    let scales = [
        f64::from_bits(1),
        pow2(-1045),
        f64::MIN_POSITIVE,
        1.0,
        pow2(500),
        f64::MAX * 0.5,
    ];
    for (gi, epochs) in grids.iter().enumerate() {
        let order = if gi % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let n = epochs.len();
        let degrees: &[usize] = if n >= 8 { &[1, 2, 7] } else { &[1, 2, 3] };
        let exact_t: Vec<BigRational> = epochs.iter().copied().map(rat).collect();
        for &degree in degrees {
            for &scale in &scales {
                let states: Vec<[f64; 6]> = (0..n)
                    .map(|k| {
                        let frac = BigRational::new((k + 1).into(), (2 * n).into());
                        let v = (rat(scale) * frac).to_f64().unwrap();
                        [v, scale, -scale, 0.0, 0.0, 0.0]
                    })
                    .collect();
                let (bytes, desc) =
                    build_type9_or_13(9, degree, &states, epochs, epochs[0], epochs[n - 1], order);
                let mid = ((rat(epochs[n / 2 - 1]) + rat(epochs[n / 2]))
                    / BigRational::from_integer(2.into()))
                .to_f64()
                .unwrap();
                for &et in &[epochs[0], epochs[1], mid, epochs[n - 1]] {
                    let out = state6(evaluate_type9_state(&bytes, order, &desc, et).unwrap());
                    let window = degree + 1;
                    let rank = epochs.partition_point(|&e| e < et);
                    let low = rank.saturating_sub(1);
                    let mut middle = low;
                    if window % 2 == 1
                        && rank > 0
                        && rank < n
                        && (rat(et) - rat(epochs[rank])).abs() <= (rat(et) - rat(epochs[low])).abs()
                    {
                        middle = rank;
                    }
                    let first = middle.saturating_sub(degree / 2).min(n - window);
                    let win_t = &epochs[first..first + window];
                    let win_x: Vec<f64> =
                        states[first..first + window].iter().map(|s| s[0]).collect();
                    let win_y: Vec<f64> =
                        states[first..first + window].iter().map(|s| s[1]).collect();
                    if let Some(exp_x) = ref_lagrange_unequal_f64(win_t, &win_x, et) {
                        assert_eq!(
                            out[0].to_bits(),
                            exp_x.to_bits(),
                            "type9 native g={gi} deg={degree} scale={scale:e} et={et:e}"
                        );
                    } else {
                        let exp_x =
                            ref_lagrange_exact(&exact_t[first..first + window], &win_x, &rat(et));
                        assert_eq!(
                            out[0].to_bits(),
                            exp_x.to_bits(),
                            "type9 overflow g={gi} deg={degree} scale={scale:e} et={et:e}"
                        );
                    }
                    if let Some(exp_y) = ref_lagrange_unequal_f64(win_t, &win_y, et) {
                        assert_eq!(out[1].to_bits(), exp_y.to_bits());
                    } else {
                        assert_eq!(out[1].to_bits(), scale.to_bits());
                    }
                    cases += 1;
                }
            }
        }
    }
    assert!(
        cases >= 400,
        "expected >= 400 type-9 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type12_binary64_range() {
    let mut cases = 0usize;
    let grids = equal_epoch_grids();
    let scales = [
        f64::from_bits(1),
        pow2(-1045),
        f64::MIN_POSITIVE,
        1.0,
        pow2(500),
        f64::MAX * 0.5,
    ];
    for (gi, &(start, step)) in grids.iter().enumerate() {
        let order = if gi % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let count = 6usize;
        let exact_epochs = exact_grid_epochs(start, step, count);
        let stop_et = exact_epochs[count - 1].to_f64().unwrap();
        for &degree_word in &[0usize, 1, 2, 3] {
            for &scale in &scales {
                // Constant position `scale` and zero velocity -> exact Hermite solution is
                // `(scale, 0.0)` everywhere, plus non-zero linear slope on normal scales.
                let slope = if step == 2.5 && scale == 1.0 {
                    0.5
                } else {
                    0.0
                };
                let states: Vec<[f64; 6]> = (0..count)
                    .map(|k| {
                        let x = (rat(scale) + rat(slope) * (&exact_epochs[k] - rat(start)))
                            .to_f64()
                            .unwrap();
                        [x, -scale, 0.0, slope, 0.0, 0.0]
                    })
                    .collect();
                let (bytes, desc) =
                    build_type8_or_12(12, start, step, degree_word, &states, start, stop_et, order);
                let mid = ((&exact_epochs[2] + &exact_epochs[3])
                    / BigRational::from_integer(2.into()))
                .to_f64()
                .unwrap();
                for &et in &[start, exact_epochs[2].to_f64().unwrap(), mid, stop_et] {
                    let out = state6(evaluate_type12_state(&bytes, order, &desc, et).unwrap());
                    let exp_x = (rat(scale) + rat(slope) * (rat(et) - rat(start)))
                        .to_f64()
                        .unwrap();
                    assert!(
                        ulp_distance(out[0], exp_x) <= 64,
                        "type12 g={gi} dw={degree_word} scale={scale:e} et={et:e}: {} vs {}",
                        out[0],
                        exp_x
                    );
                    assert!(ulp_distance(out[1], -scale) <= 64);
                    // On the normal SPICELIB path, binary64 Hermite differentiation has
                    // forward error bounded by `O(eps) * scale / step`; on recovery paths
                    // (subnormal/overflowing) exact rational evaluation has 0 ULP error.
                    let der_tol = if step.is_normal()
                        && scale.is_normal()
                        && (et - start).is_finite()
                        && (scale / step).is_finite()
                    {
                        (scale / step) * 1e-12
                    } else {
                        0.0
                    };
                    assert!(
                        ulp_distance(out[3], slope) <= 64
                            || (out[3] - slope).abs() <= der_tol,
                        "type12 vel g={gi} dw={degree_word} scale={scale:e} et={et:e}: {} vs {slope}",
                        out[3]
                    );
                    cases += 1;
                }
            }
        }
    }
    assert!(
        cases >= 600,
        "expected >= 600 type-12 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type13_binary64_range() {
    let mut cases = 0usize;
    let grids: [Vec<f64>; 5] = [
        vec![0.0, pow2(-1070), pow2(-1068), pow2(-1065)],
        vec![
            0.0,
            f64::MIN_POSITIVE,
            4.0 * f64::MIN_POSITIVE,
            9.0 * f64::MIN_POSITIVE,
        ],
        vec![-10.0, -3.0, 4.0, 12.0],
        vec![-1.5e308, -0.5e308, 0.5e308, 1.5e308],
        // 8 points (window 8) exercising certified BigInterval Hermite path
        vec![
            -1.6e308, -1.1e308, -0.6e308, -0.1e308, 0.4e308, 0.9e308, 1.3e308, 1.7e308,
        ],
    ];
    let scales = [
        f64::from_bits(1),
        pow2(-1045),
        f64::MIN_POSITIVE,
        1.0,
        pow2(500),
        f64::MAX * 0.5,
    ];
    for (gi, epochs) in grids.iter().enumerate() {
        let order = if gi % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let n = epochs.len();
        let exact_t: Vec<BigRational> = epochs.iter().copied().map(rat).collect();
        let dws: &[usize] = if n >= 8 { &[0, 1, 7] } else { &[0, 1, 2, 3] };
        for &dw in dws {
            for &scale in &scales {
                // Exact constant state `scale` on y, plus linear in `t` when span is moderate.
                let slope = if gi == 2 && scale == 1.0 { 0.25 } else { 0.0 };
                let states: Vec<[f64; 6]> = (0..n)
                    .map(|k| {
                        let x = (rat(scale) + rat(slope) * (&exact_t[k] - &exact_t[0]))
                            .to_f64()
                            .unwrap();
                        [x, scale, -scale, slope, 0.0, 0.0]
                    })
                    .collect();
                let (bytes, desc) =
                    build_type9_or_13(13, dw, &states, epochs, epochs[0], epochs[n - 1], order);
                let mid = ((&exact_t[n / 2 - 1] + &exact_t[n / 2])
                    / BigRational::from_integer(2.into()))
                .to_f64()
                .unwrap();
                for &et in &[epochs[0], epochs[1], mid, epochs[n - 1]] {
                    let out = state6(evaluate_type13_state(&bytes, order, &desc, et).unwrap());
                    let window = dw + 1;
                    let rank = epochs.partition_point(|&e| e < et);
                    let low = rank.saturating_sub(1);
                    let mut middle = low;
                    if window % 2 == 1
                        && rank > 0
                        && rank < n
                        && (rat(et) - rat(epochs[rank])).abs() <= (rat(et) - rat(epochs[low])).abs()
                    {
                        middle = rank;
                    }
                    let first = middle.saturating_sub(dw / 2).min(n - window);
                    let win_t = &epochs[first..first + window];
                    let win_x: Vec<[f64; 2]> = states[first..first + window]
                        .iter()
                        .map(|s| [s[0], s[3]])
                        .collect();
                    let win_y: Vec<[f64; 2]> = states[first..first + window]
                        .iter()
                        .map(|s| [s[1], s[4]])
                        .collect();
                    if let Some((exp_x, exp_vx)) = ref_hermite_unequal_f64(win_t, &win_x, et, true)
                    {
                        assert_eq!(
                            out[0].to_bits(),
                            exp_x.to_bits(),
                            "type13 native x g={gi} dw={dw} scale={scale:e} et={et:e}"
                        );
                        assert_eq!(
                            out[3].to_bits(),
                            exp_vx.to_bits(),
                            "type13 native vx g={gi} dw={dw} scale={scale:e} et={et:e}"
                        );
                    } else {
                        let exp_x = (rat(scale) + rat(slope) * (rat(et) - &exact_t[0]))
                            .to_f64()
                            .unwrap();
                        assert_eq!(
                            out[0].to_bits(),
                            exp_x.to_bits(),
                            "type13 overflow x g={gi} dw={dw} scale={scale:e} et={et:e}"
                        );
                        assert_eq!(out[3].to_bits(), slope.to_bits());
                    }
                    if let Some((exp_y, _)) = ref_hermite_unequal_f64(win_t, &win_y, et, true) {
                        assert_eq!(out[1].to_bits(), exp_y.to_bits());
                    } else {
                        assert_eq!(out[1].to_bits(), scale.to_bits());
                    }
                    cases += 1;
                }
            }
        }
    }
    // Check non-trivial Hermite derivative on an overflowing span directly against ref_hermite_exact.
    let ovf_t = [-1.5e308, -0.5e308, 1.5e308];
    let ovf_st = [
        [0.0, 0.0, 0.0, 1e-308, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1e-308, 0.0, 0.0],
        [3.0, 0.0, 0.0, 1e-308, 0.0, 0.0],
    ];
    let (bs, ds) = build_type9_or_13(
        13,
        2,
        &ovf_st,
        &ovf_t,
        ovf_t[0],
        ovf_t[2],
        DafByteOrder::LittleEndian,
    );
    let q = 0.25e308;
    let outs = state6(evaluate_type13_state(&bs, DafByteOrder::LittleEndian, &ds, q).unwrap());
    let (ex_v, ex_d) = ref_hermite_exact(&ovf_t.map(rat), &ovf_st.map(|s| [s[0], s[3]]), &rat(q));
    assert_eq!(outs[0].to_bits(), ex_v.to_bits());
    assert_eq!(outs[3].to_bits(), ex_d.to_bits());
    assert!(
        cases >= 400,
        "expected >= 400 type-13 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type14_binary64_range() {
    let mut cases = 0usize;
    let intervals: [(f64, f64, f64, f64); 7] = [
        (0.0, pow2(-1069), pow2(-1070), pow2(-1070)), // subnormal radius
        (
            0.0,
            2.0 * f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
        ),
        (-10.0, 10.0, 0.0, 10.0), // ordinary SPICELIB
        (pow2(500), pow2(501), 1.5 * pow2(500), pow2(499)),
        (-1.5e308, 1.5e308, 0.0, 1.5e308), // span overflows f64
        (-1.5e308, 1.5e308, -1.5e308, 1.5e308), // et - mid overflows f64
        (0.0, 1.0e-200, 0.0, 1.0e200),     // s = (et-mid)/radius underflows
    ];
    let scales = [
        f64::from_bits(1),
        pow2(-1045),
        f64::MIN_POSITIVE,
        1.0,
        pow2(500),
        f64::MAX * 0.25,
    ];
    for (gi, &(t_lo, t_hi, mid, radius)) in intervals.iter().enumerate() {
        let order = if gi % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let ncoeffs: &[usize] = if gi == 6 { &[1, 2, 4] } else { &[1, 2, 4, 8] };
        for &ncoeff in ncoeffs {
            for &scale in &scales {
                let mut pkt = vec![mid, radius];
                for axis in 0..6 {
                    for k in 0..ncoeff {
                        let c = if gi == 6 && axis == 0 && k == 1 {
                            // `s = 1e-200 / 1e200 = 1e-400` underflows to 0 in f64 while `c1 * s` is normal!
                            1.0e300
                        } else if k == 0 {
                            if axis % 2 == 0 {
                                scale
                            } else {
                                -scale
                            }
                        } else if k == 1 && gi < 5 {
                            (rat(scale) / BigRational::from_integer(4.into()))
                                .to_f64()
                                .unwrap()
                        } else {
                            0.0
                        };
                        pkt.push(c);
                    }
                }
                let (bytes, desc) =
                    build_type14(ncoeff, &[pkt.clone()], &[t_lo], t_lo, t_hi, order);
                for &et in &query_points(t_lo, t_hi) {
                    let out = state6(evaluate_type14_state(&bytes, order, &desc, et).unwrap());
                    for axis in 0..6 {
                        let coeffs = &pkt[2 + axis * ncoeff..2 + (axis + 1) * ncoeff];
                        if let Some(exp) = ref_chebyshev_f64(coeffs, mid, radius, et) {
                            assert_eq!(
                                out[axis].to_bits(),
                                exp.to_bits(),
                                "type14 native g={gi} nc={ncoeff} scale={scale:e} axis={axis} et={et:e}"
                            );
                        } else {
                            let exp = ref_chebyshev_exact(coeffs, mid, radius, et);
                            assert_eq!(
                                out[axis].to_bits(),
                                exp.to_bits(),
                                "type14 overflow g={gi} nc={ncoeff} scale={scale:e} axis={axis} et={et:e}"
                            );
                        }
                    }
                    cases += 1;
                }
            }
        }
    }
    assert!(
        cases >= 800,
        "expected >= 800 type-14 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type18_binary64_range() {
    let mut cases = 0usize;
    let grids: [Vec<f64>; 5] = [
        vec![0.0, pow2(-1070), pow2(-1068), pow2(-1066)],
        vec![
            0.0,
            f64::MIN_POSITIVE,
            3.0 * f64::MIN_POSITIVE,
            7.0 * f64::MIN_POSITIVE,
        ],
        vec![-8.0, -2.0, 3.0, 11.0],
        vec![-1.5e308, -0.5e308, 0.5e308, 1.5e308],
        // 10 points exercising BigInterval recovery for window=10 (subtype 1) and window=8 (subtype 0)
        vec![
            -1.6e308, -1.3e308, -0.9e308, -0.5e308, -0.1e308, 0.2e308, 0.6e308, 1.0e308, 1.4e308,
            1.7e308,
        ],
    ];
    let scales = [
        f64::from_bits(1),
        pow2(-1045),
        f64::MIN_POSITIVE,
        1.0,
        pow2(500),
        f64::MAX * 0.5,
    ];
    for (gi, epochs) in grids.iter().enumerate() {
        let order = if gi % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let n = epochs.len();
        let exact_t: Vec<BigRational> = epochs.iter().copied().map(rat).collect();
        for &(subtype, window) in &[(0usize, 2usize), (0, 8), (1, 2), (1, 16)] {
            for &scale in &scales {
                let packets: Vec<Vec<f64>> = (0..n)
                    .map(|k| {
                        let x = (rat(scale) * BigRational::new((k + 1).into(), (2 * n).into()))
                            .to_f64()
                            .unwrap();
                        if subtype == 0 {
                            vec![
                                scale, -scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, 0.0,
                            ]
                        } else {
                            vec![x, scale, -scale, 0.0, 0.0, 0.0]
                        }
                    })
                    .collect();
                let (bytes, desc) = build_type18(
                    subtype,
                    window,
                    &packets,
                    epochs,
                    epochs[0],
                    epochs[n - 1],
                    order,
                );
                let mid = ((&exact_t[n / 2 - 1] + &exact_t[n / 2])
                    / BigRational::from_integer(2.into()))
                .to_f64()
                .unwrap();
                for &et in &[epochs[0], epochs[1], mid, epochs[n - 1]] {
                    let out = state6(evaluate_type18_state(&bytes, order, &desc, et).unwrap());
                    let low = epochs.partition_point(|&e| e < et).max(1);
                    let left = (window / 2).min(low);
                    let right = (window / 2).min(n - low);
                    let first = low - left;
                    let win_n = left + right;
                    let win_t = &epochs[first..first + win_n];
                    if subtype == 0 {
                        for (axis, exp_exact) in [(0usize, scale), (1, -scale), (3, scale)] {
                            let off = if axis < 3 { axis } else { axis + 3 };
                            let win_p: Vec<[f64; 2]> = packets[first..first + win_n]
                                .iter()
                                .map(|p| [p[off], p[off + 3]])
                                .collect();
                            if let Some((exp, _)) =
                                ref_hermite_unequal_f64(win_t, &win_p, et, false)
                            {
                                assert_eq!(
                                    out[axis].to_bits(),
                                    exp.to_bits(),
                                    "type18.0 native g={gi} w={window} scale={scale:e} axis={axis} et={et:e}"
                                );
                            } else {
                                assert_eq!(out[axis].to_bits(), exp_exact.to_bits());
                            }
                        }
                    } else {
                        let win_x: Vec<f64> =
                            packets[first..first + win_n].iter().map(|p| p[0]).collect();
                        let win_y: Vec<f64> =
                            packets[first..first + win_n].iter().map(|p| p[1]).collect();
                        if let Some(exp_x) = ref_lagrange_unequal_f64(win_t, &win_x, et) {
                            assert_eq!(out[0].to_bits(), exp_x.to_bits());
                        } else {
                            let exp_x = ref_lagrange_exact(
                                &exact_t[first..first + win_n],
                                &win_x,
                                &rat(et),
                            );
                            assert_eq!(out[0].to_bits(), exp_x.to_bits());
                        }
                        if let Some(exp_y) = ref_lagrange_unequal_f64(win_t, &win_y, et) {
                            assert_eq!(out[1].to_bits(), exp_y.to_bits());
                        } else {
                            assert_eq!(out[1].to_bits(), scale.to_bits());
                        }
                    }
                    cases += 1;
                }
            }
        }
    }
    assert!(
        cases >= 400,
        "expected >= 400 type-18 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type19_binary64_range() {
    let mut cases = 0usize;
    let grids: [(Vec<f64>, Vec<f64>, [f64; 3]); 5] = [
        (
            vec![0.0, pow2(-1070), pow2(-1069)],
            vec![pow2(-1069), pow2(-1068), pow2(-1067)],
            [0.0, pow2(-1069), pow2(-1067)],
        ),
        (
            vec![0.0, f64::MIN_POSITIVE, 2.0 * f64::MIN_POSITIVE],
            vec![
                2.0 * f64::MIN_POSITIVE,
                4.0 * f64::MIN_POSITIVE,
                6.0 * f64::MIN_POSITIVE,
            ],
            [0.0, 2.0 * f64::MIN_POSITIVE, 6.0 * f64::MIN_POSITIVE],
        ),
        (
            vec![-10.0, -5.0, 0.0],
            vec![0.0, 5.0, 10.0],
            [-10.0, 0.0, 10.0],
        ),
        (
            vec![-1.5e308, -0.5e308, 0.0],
            vec![0.0, 0.5e308, 1.5e308],
            [-1.5e308, 0.0, 1.5e308],
        ),
        // 16-packet mini-segment for subtype 2 window=16 across an overflow span
        (
            (-8..=7).map(|k| k as f64 * pow2(1020)).collect(),
            (7..=22).map(|k| k as f64 * pow2(1019)).collect(),
            [-8.0 * pow2(1020), 7.0 * pow2(1020), 11.0 * pow2(1020)],
        ),
    ];
    let scales = [
        f64::from_bits(1),
        pow2(-1045),
        f64::MIN_POSITIVE,
        1.0,
        pow2(500),
        f64::MAX * 0.5,
    ];
    for (gi, (ep0, ep1, bounds)) in grids.iter().enumerate() {
        let order = if gi % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let configs: &[(usize, usize)] = if gi == 4 {
            &[(2, 16), (1, 16)]
        } else {
            &[(0, 2), (1, 2), (2, 2), (2, 16)]
        };
        for &(subtype, window) in configs {
            for &select_last in &[false, true] {
                for &scale in &scales {
                    let s0 = scale;
                    let s1 = -scale;
                    let make_pkts = |ep: &[f64], val: f64| -> Vec<Vec<f64>> {
                        ep.iter()
                            .map(|_| {
                                if subtype == 0 {
                                    vec![val, 0.0, 0.0, 0.0, 0.0, 0.0, val, 0.0, 0.0, 0.0, 0.0, 0.0]
                                } else {
                                    vec![val, 0.0, 0.0, 0.0, 0.0, 0.0]
                                }
                            })
                            .collect()
                    };
                    let pkts0 = make_pkts(ep0, s0);
                    let pkts1 = make_pkts(ep1, s1);
                    let minis = [
                        Type19Mini {
                            subtype,
                            window,
                            packets: &pkts0,
                            epochs: ep0,
                        },
                        Type19Mini {
                            subtype,
                            window,
                            packets: &pkts1,
                            epochs: ep1,
                        },
                    ];
                    let (bytes, desc) =
                        build_type19(&minis, bounds, select_last, bounds[0], bounds[2], order);
                    let mid0 = ((rat(bounds[0]) + rat(bounds[1]))
                        / BigRational::from_integer(2.into()))
                    .to_f64()
                    .unwrap();
                    let mid1 = ((rat(bounds[1]) + rat(bounds[2]))
                        / BigRational::from_integer(2.into()))
                    .to_f64()
                    .unwrap();
                    let probes = [
                        (bounds[0], s0, ep0, &pkts0),
                        (mid0, s0, ep0, &pkts0),
                        (
                            bounds[1],
                            if select_last { s1 } else { s0 },
                            if select_last { ep1 } else { ep0 },
                            if select_last { &pkts1 } else { &pkts0 },
                        ),
                        (mid1, s1, ep1, &pkts1),
                        (bounds[2], s1, ep1, &pkts1),
                    ];
                    for (et, exp_x, ep, pkts) in probes {
                        let out = state6(evaluate_type19_state(&bytes, order, &desc, et).unwrap());
                        let low = ep.partition_point(|&e| e < et).max(1);
                        let left = (window / 2).min(low);
                        let right = (window / 2).min(ep.len() - low);
                        let first = low - left;
                        let win_n = left + right;
                        let win_t = &ep[first..first + win_n];
                        let native_exp = match subtype {
                            0 => {
                                let win_p: Vec<[f64; 2]> = pkts[first..first + win_n]
                                    .iter()
                                    .map(|p| [p[0], p[3]])
                                    .collect();
                                ref_hermite_unequal_f64(win_t, &win_p, et, false).map(|(v, _)| v)
                            }
                            1 => {
                                let win_v: Vec<f64> =
                                    pkts[first..first + win_n].iter().map(|p| p[0]).collect();
                                ref_lagrange_unequal_f64(win_t, &win_v, et)
                            }
                            _ => {
                                let win_p: Vec<[f64; 2]> = pkts[first..first + win_n]
                                    .iter()
                                    .map(|p| [p[0], p[3]])
                                    .collect();
                                ref_hermite_unequal_f64(win_t, &win_p, et, true).map(|(v, _)| v)
                            }
                        };
                        if let Some(exp) = native_exp {
                            assert_eq!(
                                out[0].to_bits(),
                                exp.to_bits(),
                                "type19.{subtype} native w={window} sel={select_last} g={gi} scale={scale:e} et={et:e}"
                            );
                        } else {
                            assert_eq!(
                                out[0].to_bits(),
                                exp_x.to_bits(),
                                "type19.{subtype} overflow w={window} sel={select_last} g={gi} scale={scale:e} et={et:e}"
                            );
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(
        cases >= 600,
        "expected >= 600 type-19 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type5_binary64_range() {
    // Sweep length scale `L = 2^e_L`, time scale `T = 2^e_T`, and conic regime
    // (circular e=0, elliptic e=0.5, parabolic e=1, hyperbolic e=1.5), including
    // subnormal epoch steps, subnormal positions/velocities, huge positions/GMs,
    // and overflowing epoch spans (`t1 = -1.5e308, t2 = 1.5e308`).
    //
    // Derived bound: `ScaledF64` propagates universal anomaly to 1 ULP and
    // evaluates Lagrange f,g,fdot,gdot in 53-bit extended-exponent arithmetic,
    // keeping relative error <= 1e-11 (or 16 ULP for subnormal outputs) against
    // independent 128-bit `Hp` propagation + cosine blending.
    let mut cases = 0usize;
    // (e_L, e_T) pairs where L, L/T, L^3/T^2 all lie in finite binary64 (including subnormals).
    let scale_pairs: [(i32, i32); 10] = [
        (-1040, -1040), // subnormal r, v=1, tiny gm (2^-1040)
        (-600, -400),   // small r=2^-600, v=2^-200, gm=2^-1000
        (-300, -150),   // r=2^-300, v=2^-150, gm=2^-600
        (-100, -100),
        (0, 0), // unit normal (SPICELIB path)
        (100, 100),
        (300, 150),   // r=2^300, v=2^150, gm=2^600
        (600, 400),   // r=2^600, v=2^200, gm=2^1000
        (1000, 1000), // huge r=2^1000, v=1, huge gm=2^1000
        (680, 1020),  // r=2^680, v=2^-340, gm=2^0, T=2^1020 (overflowing epoch span)
    ];
    let eccs = [0.0_f64, 0.5, 1.0, 1.5];
    for (si, &(e_l, e_t)) in scale_pairs.iter().enumerate() {
        let order = if si % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let l = libm::ldexp(1.0, e_l);
        let v_scale = libm::ldexp(1.0, e_l - e_t);
        let gm = libm::ldexp(1.0, 3 * e_l - 2 * e_t);
        let t_scale = libm::ldexp(1.0, e_t);
        for &ecc in &eccs {
            let speed_factor = (1.0 + ecc).sqrt();
            // State 0 at periapsis along +x, velocity along +y.
            let s0 = [l, 0.0, 0.0, 0.0, speed_factor * v_scale, 0.0];
            // State 1 propagated to `t2` in 128-bit Hp, with a slight perturbation so
            // blending exercises the cosine derivative term `rate * (s1 - s2)` too.
            let (t1, t2, start_et, stop_et) = if e_t >= 1020 {
                // Span `t2 - t1 = 2 * 1.5 * 2^1022 > f64::MAX`!
                let half = 1.5 * pow2(1022);
                (-half, half, -half, half)
            } else {
                let dt_seg = 0.5 * t_scale;
                (0.0, dt_seg, -0.125 * t_scale, 0.625 * t_scale)
            };
            let gm_hp = Hp::from_f64(gm);
            let pos0_hp = [Hp::from_f64(s0[0]), Hp::ZERO, Hp::ZERO];
            let vel0_hp = [Hp::ZERO, Hp::from_f64(s0[4]), Hp::ZERO];
            let dt_seg_hp = Hp::from_f64(t2).sub(Hp::from_f64(t1));
            let (p1_hp, v1_hp) = hp_prop2b(gm_hp, pos0_hp, vel0_hp, dt_seg_hp);
            let s1 = [
                p1_hp[0].to_f64(),
                p1_hp[1].to_f64(),
                p1_hp[2].to_f64(),
                v1_hp[0].to_f64(),
                v1_hp[1].to_f64(),
                v1_hp[2].to_f64(),
            ];
            if !s1.iter().all(|v| v.is_finite()) {
                continue;
            }
            let (bytes, desc) = build_type5(gm, &[s0, s1], &[t1, t2], start_et, stop_et, order);
            let mid = ((rat(t1) + rat(t2)) / BigRational::from_integer(2.into()))
                .to_f64()
                .unwrap();
            let q1 = ((rat(t1) * BigRational::from_integer(3.into()) + rat(t2))
                / BigRational::from_integer(4.into()))
            .to_f64()
            .unwrap();
            let probes = [start_et, t1, q1, mid, t2, stop_et];
            for &et in &probes {
                let out = state6(evaluate_type5_state(&bytes, order, &desc, et).unwrap());
                // Independent 128-bit Hp Type-5 evaluation of the stored `(s0, s1)` records.
                let et_hp = Hp::from_f64(et);
                let t1_hp = Hp::from_f64(t1);
                let t2_hp = Hp::from_f64(t2);
                let s1_pos_hp = [
                    Hp::from_f64(s1[0]),
                    Hp::from_f64(s1[1]),
                    Hp::from_f64(s1[2]),
                ];
                let s1_vel_hp = [
                    Hp::from_f64(s1[3]),
                    Hp::from_f64(s1[4]),
                    Hp::from_f64(s1[5]),
                ];
                let expected = if et <= t1 {
                    let (ep, ev) = hp_prop2b(gm_hp, pos0_hp, vel0_hp, et_hp.sub(t1_hp));
                    [
                        ep[0].to_f64(),
                        ep[1].to_f64(),
                        ep[2].to_f64(),
                        ev[0].to_f64(),
                        ev[1].to_f64(),
                        ev[2].to_f64(),
                    ]
                } else if et >= t2 {
                    let (ep, ev) = hp_prop2b(gm_hp, s1_pos_hp, s1_vel_hp, et_hp.sub(t2_hp));
                    [
                        ep[0].to_f64(),
                        ep[1].to_f64(),
                        ep[2].to_f64(),
                        ev[0].to_f64(),
                        ev[1].to_f64(),
                        ev[2].to_f64(),
                    ]
                } else {
                    let (p_a, v_a) = hp_prop2b(gm_hp, pos0_hp, vel0_hp, et_hp.sub(t1_hp));
                    let (p_b, v_b) = hp_prop2b(gm_hp, s1_pos_hp, s1_vel_hp, et_hp.sub(t2_hp));
                    let denom = t2_hp.sub(t1_hp);
                    let arg = et_hp.sub(t1_hp).mul(Hp::pi()).div(denom);
                    let dargdt = Hp::pi().div(denom);
                    let (sa, ca) = arg.sin_cos();
                    let w = ca.scale_pow2(-1).add(Hp::ONE.scale_pow2(-1));
                    let omw = Hp::ONE.sub(w);
                    let rate = sa.scale_pow2(-1).neg().mul(dargdt);
                    let mut exp6 = [0.0; 6];
                    for i in 0..3 {
                        exp6[i] = w.mul(p_a[i]).add(omw.mul(p_b[i])).to_f64();
                        exp6[i + 3] = w
                            .mul(v_a[i])
                            .add(omw.mul(v_b[i]))
                            .add(rate.mul(p_a[i].sub(p_b[i])))
                            .to_f64();
                    }
                    exp6
                };
                assert_state_close(
                    out,
                    expected,
                    1e-11,
                    &format!("type5 eL={e_l} eT={e_t} ecc={ecc} et={et:e}"),
                );
                cases += 1;
            }
        }
    }

    // Subnormal epoch step `t2 - t1 = 2^-1060` with identical stored states `[s0, s0]`.
    // At the midpoint `0.5 * sub_dt`, propagating `s0` forward/backward by `+-0.5 * sub_dt`
    // separates y by `sub_dt`, so the cosine blending rate `(-pi / (2 * sub_dt)) * sub_dt`
    // contributes `-pi / 2` to `vy`, giving `vy = 1 - pi / 2` exactly.
    let sub_dt = pow2(-1060);
    let s0 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let (b_sub, d_sub) = build_type5(
        1.0,
        &[s0, s0],
        &[0.0, sub_dt],
        0.0,
        sub_dt,
        DafByteOrder::LittleEndian,
    );
    let mid_expected = [1.0, 0.0, 0.0, 0.0, 1.0 - core::f64::consts::FRAC_PI_2, 0.0];
    for &(et, expected) in &[(0.0, s0), (sub_dt * 0.5, mid_expected), (sub_dt, s0)] {
        let out =
            state6(evaluate_type5_state(&b_sub, DafByteOrder::LittleEndian, &d_sub, et).unwrap());
        assert_state_close(out, expected, 1e-12, "type5 subnormal step");
        cases += 1;
    }

    // Overflowing propagated state returns a typed error.
    let s_ovf = [f64::MAX * 0.5, 0.0, 0.0, 0.0, f64::MAX * 0.5, 0.0];
    let (b_ovf, d_ovf) = build_type5(1.0, &[s_ovf], &[0.0], 0.0, 10.0, DafByteOrder::LittleEndian);
    assert!(matches!(
        evaluate_type5_state(&b_ovf, DafByteOrder::LittleEndian, &d_ovf, 10.0),
        Err(SpkError::InvalidDoubleField { .. })
    ));
    assert!(
        cases >= 200,
        "expected >= 200 type-5 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type15_binary64_range() {
    // Sweep semi-latus rectum `p`, `gm`, eccentricity (circular, elliptic,
    // parabolic, hyperbolic), J2 flags `{0, 1, 2, 3}`, vector norms (subnormal
    // to overflowing `1.5e308`), and epoch spans (subnormal `dt` to overflowing
    // `et - epoch = 3e308`).
    let mut cases = 0usize;
    let scale_pairs: [(i32, i32); 8] = [
        (-1040, -1040), // subnormal p, v=1, tiny gm
        (-500, -300),
        (-100, -100),
        (0, 0), // ordinary SPICELIB path
        (200, 100),
        (600, 400),
        (1000, 1000), // huge p, huge gm
        (680, 1020),  // huge period -> overflowing `et - epoch`!
    ];
    let configs: [(f64, f64, f64, f64); 5] = [
        (0.0, 0.0, 0.001, 0.25),  // circular + J2 both
        (0.25, 1.0, 0.001, 0.25), // elliptic + J2 node only
        (0.25, 2.0, 0.001, 0.25), // elliptic + J2 peri only
        (1.0, 0.0, 0.0, 0.0),     // parabolic
        (1.5, 3.0, 0.0, 0.0),     // hyperbolic
    ];
    for (si, &(e_l, e_t)) in scale_pairs.iter().enumerate() {
        let order = if si % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let p = libm::ldexp(1.0, e_l);
        let gm = libm::ldexp(1.0, 3 * e_l - 2 * e_t);
        let t_scale = libm::ldexp(1.0, e_t);
        let v_mag = match si % 3 {
            0 => 1.0,
            1 => 1.5e308,
            _ => pow2(-1055),
        };
        // tp along (0, 0, 1), pa along (1, 0, 0), pole tilted 45 deg in y-z plane.
        let tp_raw = [0.0, 0.0, v_mag];
        let pa_raw = [v_mag, 0.0, 0.0];
        let pole_raw = [0.0, v_mag, v_mag];
        // Match CSPICE `vhatip_` when the native binary64 path runs (including
        // subnormal `vnorm` rounding), and exact unit normalization when
        // `prop2b` or `vnorm` overflows into `type15_scaled`.
        let native_scale = e_l.abs() < 300 && e_t.abs() < 300;
        let unit_for_hp = |raw: [f64; 3]| -> [Hp; 3] {
            if native_scale {
                if let Some(u) = ref_vhatip_f64(raw) {
                    return u.map(Hp::from_f64);
                }
            }
            hp_unit(raw.map(Hp::from_f64))
        };
        let tp_hp = unit_for_hp(tp_raw);
        let pa_hp = unit_for_hp(pa_raw);
        let pole_hp = unit_for_hp(pole_raw);
        let vdir_hp = hp_cross(tp_hp, pa_hp);
        for &(ecc, flag, j2, rad_ratio) in &configs {
            let radius = p * rad_ratio;
            let (epoch, start_et, stop_et, probes) = if e_t >= 1020 {
                let half = 1.5 * pow2(1022);
                (-half, -half, half, [-half, 0.0, half])
            } else {
                let sub = pow2(-1060);
                let dt = 0.25 * t_scale;
                (0.0, -dt, dt, [-dt, sub.min(dt), dt])
            };
            let rec = [
                epoch,
                tp_raw[0],
                tp_raw[1],
                tp_raw[2],
                pa_raw[0],
                pa_raw[1],
                pa_raw[2],
                p,
                ecc,
                flag,
                pole_raw[0],
                pole_raw[1],
                pole_raw[2],
                gm,
                j2,
                radius,
            ];
            let (bytes, desc) = build_type15(rec, start_et, stop_et, order);
            let p_hp = Hp::from_f64(p);
            let ecc_hp = Hp::from_f64(ecc);
            let gm_hp = Hp::from_f64(gm);
            let ep1 = ecc_hp.add(Hp::ONE);
            let peri = p_hp.div(ep1);
            let spd = gm_hp.div(p_hp).sqrt().mul(ep1);
            let pos0_hp = [peri.mul(pa_hp[0]), peri.mul(pa_hp[1]), peri.mul(pa_hp[2])];
            let vel0_hp = [
                spd.mul(vdir_hp[0]),
                spd.mul(vdir_hp[1]),
                spd.mul(vdir_hp[2]),
            ];
            for &et in &probes {
                let out = state6(evaluate_type15_state(&bytes, order, &desc, et).unwrap());
                let dt_hp = Hp::from_f64(et).sub(Hp::from_f64(epoch));
                let (mut rp, mut rv) = hp_prop2b(gm_hp, pos0_hp, vel0_hp, dt_hp);
                let flag_i = flag as i32;
                if flag_i != 3
                    && j2 != 0.0
                    && ecc < 1.0
                    && peri.cmp_val(Hp::from_f64(radius)) == core::cmp::Ordering::Greater
                {
                    let oneme2 = Hp::ONE.sub(ecc_hp.mul(ecc_hp));
                    let op = oneme2.div(p_hp);
                    let dmdt = op.mul(gm_hp.mul(op).sqrt());
                    let mean = dmdt.mul(dt_hp);
                    let twopi = Hp::twopi();
                    let pi = Hp::pi();
                    let q_f = mean.div(twopi).to_f64();
                    let k_rev = if q_f >= 0.0 {
                        (q_f + 0.5).floor()
                    } else {
                        -(0.5 - q_f).floor()
                    };
                    let k2pi = Hp::from_f64(k_rev).mul(twopi);
                    let mut theta = mean.sub(k2pi);
                    if theta.abs().cmp_mag(pi) == core::cmp::Ordering::Greater {
                        if theta.neg {
                            theta = theta.add(twopi);
                        } else {
                            theta = theta.sub(twopi);
                        }
                    }
                    let u_pos = hp_unit(rp);
                    let diff_n = hp_norm([
                        pa_hp[0].sub(u_pos[0]),
                        pa_hp[1].sub(u_pos[1]),
                        pa_hp[2].sub(u_pos[2]),
                    ]);
                    let angle = if diff_n.is_zero() {
                        Hp::ZERO
                    } else {
                        let target = diff_n.scale_pow2(-1);
                        let mut a = target;
                        for _ in 0..8 {
                            let (sa, ca) = a.sin_cos();
                            a = a.sub(sa.sub(target).div(ca));
                        }
                        a.scale_pow2(1)
                    };
                    let signed_angle = if theta.neg { angle.neg() } else { angle };
                    let anomaly = signed_angle.add(mean.sub(theta));
                    let cosinc = hp_dot(pole_hp, tp_hp);
                    let ratio = Hp::from_f64(radius).div(p_hp);
                    let rate = anomaly
                        .mul(Hp::from_f64(1.5))
                        .mul(Hp::from_f64(j2))
                        .mul(ratio.mul(ratio));
                    let dnode = rate.neg().mul(cosinc);
                    let dperi = rate.mul(
                        cosinc
                            .mul(cosinc)
                            .mul(Hp::from_f64(2.5))
                            .sub(Hp::ONE.scale_pow2(-1)),
                    );
                    if flag_i != 1 {
                        rp = hp_vrotv(rp, tp_hp, dperi);
                        rv = hp_vrotv(rv, tp_hp, dperi);
                    }
                    if flag_i != 2 {
                        rp = hp_vrotv(rp, pole_hp, dnode);
                        rv = hp_vrotv(rv, pole_hp, dnode);
                    }
                }
                let expected = [
                    rp[0].to_f64(),
                    rp[1].to_f64(),
                    rp[2].to_f64(),
                    rv[0].to_f64(),
                    rv[1].to_f64(),
                    rv[2].to_f64(),
                ];
                assert_state_close(
                    out,
                    expected,
                    1e-11,
                    &format!("type15 eL={e_l} eT={e_t} ecc={ecc} flag={flag} et={et:e}"),
                );
                cases += 1;
            }
        }
    }
    assert!(
        cases >= 120,
        "expected >= 120 type-15 sweep cases, ran {cases}"
    );
}

#[test]
fn sweep_type17_binary64_range() {
    // Sweep semi-major axis `a` (`2^-1055 .. 2^1020`), `(h0, k0)` (0, subnormal,
    // moderate, high eccentricity 0.85), `(p0, q0)` (`0, subnormal, 1, 1e200, 1.5e308`),
    // rates `(0, tiny, normal, large)`, and `dt` (0, subnormal, normal, overflow span).
    let mut cases = 0usize;
    let a_lr_pairs: [(f64, f64); 8] = [
        (pow2(-1055), 1.0), // subnormal a
        (f64::MIN_POSITIVE, pow2(500)),
        (1.0e-200, 1.0e200),       // a^2 underflows while lr*a = 1
        (1.0, 1.0e-3),             // ordinary SPICELIB path
        (1.0e4, 0.0),              // zero longitude rate
        (1.0e200, 1.0e-50),        // lr*a*a overflows while speed is finite
        (pow2(1020), pow2(-1020)), // near f64::MAX radius
        (1.0e4, 1.0e-308),         // tiny lr paired with overflowing epoch span
    ];
    let hk_pairs: [(f64, f64); 4] = [
        (0.0, 0.0),
        (pow2(-1060), -pow2(-1060)),
        (0.2, -0.15),
        (0.6, 0.6), // ecc ~ 0.8485 < 0.9
    ];
    let pq_pairs: [(f64, f64); 5] = [
        (0.0, 0.0),
        (pow2(-1060), pow2(-1060)),
        (0.3, -0.4),
        (1.0e200, -0.5e200),
        (1.5e308, 1.0e308),
    ];

    for (ai, &(a, lr)) in a_lr_pairs.iter().enumerate() {
        let order = if ai % 2 == 0 {
            DafByteOrder::LittleEndian
        } else {
            DafByteOrder::BigEndian
        };
        let (epoch, start_et, stop_et, probes) = if ai == 7 {
            let half = 1.5 * pow2(1022);
            (-half, -half, half, [-half, 0.0, half])
        } else {
            let dt = if lr == 0.0 {
                1.0
            } else {
                (0.25 / lr).clamp(pow2(-1060), 100.0)
            };
            (0.0, -dt, dt, [-dt, pow2(-1060).min(dt), dt])
        };
        for &(h0, k0) in &hk_pairs {
            for &(p0, q0) in &pq_pairs {
                let pr = if lr == 0.0 || ai == 6 { 0.0 } else { lr * 0.05 };
                let nr = if lr == 0.0 || ai == 6 {
                    0.0
                } else {
                    -lr * 0.02
                };
                let rec = [epoch, a, h0, k0, 0.65, p0, q0, pr, lr, nr, 0.45, 1.05];
                let (bytes, desc) = build_type17(rec, start_et, stop_et, order);
                for &et in &probes {
                    let expected = hp_type17(rec, et);
                    if !expected.iter().all(|v| v.is_finite()) {
                        assert!(matches!(
                            evaluate_type17_state(&bytes, order, &desc, et),
                            Err(SpkError::InvalidDoubleField { .. })
                        ));
                    } else {
                        let out = state6(evaluate_type17_state(&bytes, order, &desc, et).unwrap());
                        // When `(lr * a) * a` underflows to `0.0` in finite binary64
                        // `EQNCPV` (without `p, q` or `dt` overflowing), CSPICE
                        // itself returns a finite state with zero Keplerian speed
                        // scale; verify finite agreement on position and check full
                        // 6-state agreement against `hp_type17` whenever the native
                        // path does not underflow `ra2` (or takes `type17_scaled`).
                        let pq_overflows = !(p0 * p0 + 1.0 + q0 * q0).is_finite();
                        let ra2_underflows = !pq_overflows
                            && lr != 0.0
                            && (lr * a * a) == 0.0
                            && (et - epoch).is_finite();
                        if ra2_underflows {
                            assert_state_close(
                                [out[0], out[1], out[2], 0.0, 0.0, 0.0],
                                [expected[0], expected[1], expected[2], 0.0, 0.0, 0.0],
                                1e-11,
                                &format!(
                                    "type17 pos ai={ai} hk=({h0:e},{k0:e}) pq=({p0:e},{q0:e}) et={et:e}"
                                ),
                            );
                        } else {
                            assert_state_close(
                                out,
                                expected,
                                1e-11,
                                &format!(
                                    "type17 ai={ai} hk=({h0:e},{k0:e}) pq=({p0:e},{q0:e}) et={et:e}"
                                ),
                            );
                        }
                    }
                    cases += 1;
                }
            }
        }
    }
    assert!(
        cases >= 400,
        "expected >= 400 type-17 sweep cases, ran {cases}"
    );
}

// ============================================================================
// Records whose native recurrence leaves the binary64 range
// ============================================================================

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A signed value of magnitude between `2^low` and `2^(high + 1)`.
    fn wide(&mut self, low: i32, high: i32) -> f64 {
        let exponent = low + (self.next() % (high - low + 1) as u64) as i32;
        let fraction = 1.0 + (self.next() >> 12) as f64 * pow2(-52);
        let value = libm::ldexp(fraction, exponent);
        if self.next().is_multiple_of(2) {
            value
        } else {
            -value
        }
    }
}

/// The component of a state, or the overflowing value of the reported error.
fn check_exact(
    actual: &Result<SpkStateVector, SpkError>,
    expected: &[f64],
    native_ok: &[bool],
    label: &str,
) -> usize {
    match actual {
        Ok(state) => {
            let state = state6(*state);
            let mut recovered = 0;
            for (i, (&want, &ok)) in expected.iter().zip(native_ok).enumerate() {
                if !ok {
                    assert_eq!(state[i], want, "{label}, component {i}");
                    recovered += 1;
                }
            }
            recovered
        }
        Err(error) => {
            assert!(
                matches!(error, SpkError::InvalidDoubleField { .. }),
                "{label}: {error}"
            );
            assert!(
                expected.iter().any(|value| !value.is_finite()),
                "{label}: {error} for {expected:?}"
            );
            0
        }
    }
}

#[test]
fn chebyshev_records_of_any_magnitude_are_rounded_once() {
    let mut random = Random(14);
    let mut recovered = 0;
    for case in 0..600 {
        let count = 1 + (random.next() % 6) as usize;
        let (mid, radius, et) = if case % 2 == 0 {
            // The offset from the midpoint overflows.
            let mid = random.wide(1022, 1023);
            let et = -mid.signum() * random.wide(1022, 1023).abs();
            (mid, random.wide(1019, 1023).abs(), et)
        } else {
            let radius = random.wide(-1000, 1000).abs();
            (0.0, radius, radius * random.wide(-60, 0) * 0.5)
        };
        let mut packet = vec![mid, radius];
        for _ in 0..6 * count {
            packet.push(match random.next() % 4 {
                0 => 0.0,
                1 => random.wide(-1020, 1023),
                2 => random.wide(1021, 1023),
                _ => random.wide(-20, 20),
            });
        }
        let (start, stop) = (et.min(mid), et.max(mid).max(et.min(mid) + 1.0));
        let (bytes, segment) = build_type14(
            count,
            std::slice::from_ref(&packet),
            &[start],
            start,
            stop,
            DafByteOrder::LittleEndian,
        );
        let expansions: Vec<_> = packet[2..].chunks_exact(count).collect();
        let expected: Vec<_> = expansions
            .iter()
            .map(|c| ref_chebyshev_exact(c, mid, radius, et))
            .collect();
        let native: Vec<_> = expansions
            .iter()
            .map(|c| ref_chebyshev_f64(c, mid, radius, et).is_some())
            .collect();
        let actual = evaluate_type14_state(&bytes, DafByteOrder::LittleEndian, &segment, et);
        recovered += check_exact(&actual, &expected, &native, &format!("case {case}"));
    }
    assert!(recovered > 100, "{recovered}");
}

/// `SPKE21` in rational arithmetic, from the definition of its recurrence.
fn ref_difference_line_exact(line: &[f64; 71], et: f64) -> [f64; 6] {
    const DIM: usize = 15;
    let delta = rat(et) - rat(line[0]);
    let order = line[4 * DIM + 7] as usize;
    let step = |j: usize| rat(line[j]);
    let mut fc = vec![BigRational::from_integer(1.into()); order + 1];
    let mut wc = vec![BigRational::zero(); order + 1];
    for j in 1..order.saturating_sub(1) {
        let numerator = if j == 1 {
            delta.clone()
        } else {
            &delta + step(j - 1)
        };
        fc[j] = numerator / step(j);
        wc[j] = &delta / step(j);
    }
    let mut w = vec![BigRational::zero(); order + 1];
    for (k, slot) in w.iter_mut().enumerate().skip(1) {
        *slot = BigRational::new(1.into(), k.into());
    }
    let update = |w: &mut Vec<BigRational>, shift: usize| {
        for j in 1..=order - shift.max(2) {
            w[j + shift] = &fc[j] * &w[j + shift - 1] - &wc[j] * &w[j + shift];
        }
    };
    let sum = |w: &[BigRational], shift: usize, axis: usize| {
        (1..=line[4 * DIM + 8 + axis] as usize)
            .map(|j| rat(line[DIM * (axis + 1) + 6 + j]) * &w[j + shift])
            .sum::<BigRational>()
    };
    for shift in (2..order).rev() {
        update(&mut w, shift);
    }
    let mut state = [0.0; 6];
    for axis in 0..3 {
        let (position, velocity) = (rat(line[DIM + 1 + 2 * axis]), rat(line[DIM + 2 + 2 * axis]));
        let value = position + &delta * (velocity + &delta * sum(&w, 1, axis));
        state[axis] = value.to_f64().unwrap();
    }
    if order > 2 {
        // The last update runs over `KQMAX1 - 2` entries.
        update(&mut w, 1);
    }
    for axis in 0..3 {
        let value = rat(line[DIM + 2 + 2 * axis]) + &delta * sum(&w, 0, axis);
        state[axis + 3] = value.to_f64().unwrap();
    }
    state
}

#[test]
fn difference_lines_of_any_magnitude_are_rounded_once() {
    let mut random = Random(21);
    let mut recovered = 0;
    for case in 0..600 {
        let mut line = [0.0; 71];
        let order = 1 + (random.next() % 7) as usize;
        line[0] = random.wide(1023, 1023);
        let et = -line[0].signum() * random.wide(1023, 1023).abs();
        for step in &mut line[1..16] {
            *step = if case % 2 == 0 {
                random.wide(1020, 1023)
            } else {
                random.wide(-1000, 1023)
            };
        }
        for axis in 0..3 {
            line[16 + 2 * axis] = random.wide(-20, 20);
            line[17 + 2 * axis] = random.wide(-1040, -1000);
            line[68 + axis] = (random.next() % order as u64) as f64;
            for difference in &mut line[22 + 15 * axis..37 + 15 * axis] {
                *difference = random.wide(-1074, -1060);
            }
        }
        line[67] = order as f64;
        let (start, stop) = (et.min(line[0]), et.max(line[0]));
        let (bytes, segment) =
            build_type1(&[line], &[stop], start, stop, DafByteOrder::LittleEndian);
        let actual = evaluate_type1_state(&bytes, DafByteOrder::LittleEndian, &segment, et);
        let expected = ref_difference_line_exact(&line, et);
        // `et - line[0]` overflows, and with it every component.
        recovered += check_exact(&actual, &expected, &[false; 6], &format!("case {case}"));
    }
    assert!(recovered > 100, "{recovered}");
}

#[test]
fn interpolation_windows_of_any_magnitude_are_rounded_once() {
    let mut random = Random(8);
    let mut recovered = 0;
    for case in 0..300 {
        let window = 2 + (random.next() % 5) as usize;
        let high = pow2(1023);
        // Nodes across the whole range, so that every span overflows.
        let start = -high * 1.5;
        let half_step = high * 1.5 / (window - 1) as f64;
        let times: Vec<f64> = (0..window)
            .map(|i| (0..i).fold(start, |t, _| (t + half_step) + half_step))
            .collect();
        let et = random.wide(1015, 1022);
        let states: Vec<[f64; 6]> = (0..window)
            .map(|_| {
                std::array::from_fn(|i| {
                    if i < 3 {
                        random.wide(-30, 30)
                    } else {
                        random.wide(-1074, -1000)
                    }
                })
            })
            .collect();
        let nodes: Vec<_> = times.iter().copied().map(rat).collect();
        let (first, last) = (times[0], times[window - 1]);
        let label = format!("case {case}");
        for hermite in [false, true] {
            let (bytes, segment) = build_type9_or_13(
                if hermite { 13 } else { 9 },
                window - 1,
                &states,
                &times,
                first,
                last,
                DafByteOrder::LittleEndian,
            );
            let mut expected = [0.0; 6];
            for axis in 0..3 {
                if hermite {
                    let samples: Vec<_> = states.iter().map(|s| [s[axis], s[axis + 3]]).collect();
                    (expected[axis], expected[axis + 3]) =
                        ref_hermite_exact(&nodes, &samples, &rat(et));
                } else {
                    for i in [axis, axis + 3] {
                        let samples: Vec<_> = states.iter().map(|s| s[i]).collect();
                        expected[i] = ref_lagrange_exact(&nodes, &samples, &rat(et));
                    }
                }
            }
            let evaluate = if hermite {
                evaluate_type13_state
            } else {
                evaluate_type9_state
            };
            let actual = evaluate(&bytes, DafByteOrder::LittleEndian, &segment, et);
            recovered += check_exact(&actual, &expected, &[false; 6], &label);
        }
    }
    assert!(recovered > 1000, "{recovered}");
}

/// Coefficients or steps of extreme magnitude must not make one evaluation
/// expensive. The limits are thousands of times the expected time.
#[test]
fn damaged_records_are_evaluated_in_bounded_time() {
    let order = DafByteOrder::LittleEndian;
    let mut random = Random(5);
    let begin = std::time::Instant::now();

    // 1,500 coefficients per component and a tiny radius.
    let count = 1500;
    let mut packet = vec![0.0, 1e-300];
    packet.extend((0..6 * count).map(|_| random.wide(-1070, 1000)));
    let (bytes, segment) = build_type14(count, &[packet], &[0.0], 0.0, 10.0, order);
    assert!(matches!(
        evaluate_type14_state(&bytes, order, &segment, 5.0),
        Err(SpkError::InvalidDoubleField {
            field: "type-14 state",
            ..
        })
    ));

    // Full difference tables of the largest size.
    const DIM: usize = 25;
    for case in 0..50 {
        let mut words: Vec<f64> = (0..4 * DIM + 7).map(|_| random.wide(-1000, 1000)).collect();
        words[0] = 0.0;
        words.extend([(DIM + 1) as f64, DIM as f64, DIM as f64, DIM as f64]);
        words.extend([10.0, DIM as f64, 1.0]);
        let segment = make_descriptor(21, 0.0, 10.0, words.len());
        assert!(
            evaluate_type21_state(&encode_words(&words, order), order, &segment, 5.0).is_err(),
            "case {case}"
        );
    }

    // The widest interpolation windows.
    for data_type in [8, 12, 9, 13] {
        let window = if data_type == 8 || data_type == 9 {
            28
        } else {
            14
        };
        for case in 0..10 {
            let states: Vec<[f64; 6]> = (0..window)
                .map(|_| std::array::from_fn(|_| random.wide(-1000, 1023)))
                .collect();
            let (bytes, segment) = if data_type == 8 || data_type == 12 {
                build_type8_or_12(
                    data_type,
                    0.0,
                    1.1,
                    window - 1,
                    &states,
                    0.0,
                    1.1 * (window - 1) as f64,
                    order,
                )
            } else {
                let times: Vec<f64> = (0..window)
                    .map(|i| i as f64 * (i + 7) as f64 / 9.0)
                    .collect();
                let last = times[window - 1];
                build_type9_or_13(data_type, window - 1, &states, &times, 0.0, last, order)
            };
            let evaluate = match data_type {
                8 => evaluate_type8_state,
                12 => evaluate_type12_state,
                9 => evaluate_type9_state,
                _ => evaluate_type13_state,
            };
            // Most of these states are out of range, but not all.
            if let Ok(state) = evaluate(&bytes, order, &segment, 3.3) {
                assert!(state6(state).iter().all(|v| v.is_finite()), "case {case}");
            }
        }
    }
    assert!(begin.elapsed().as_secs() < 60, "{:?}", begin.elapsed());
}
