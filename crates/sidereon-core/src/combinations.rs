//! GNSS observable linear combinations.
//!
//! The ionosphere-free code and carrier-phase combinations are pure
//! frequency-domain algebra. Each squared carrier contributes its own weight
//! over the difference of the two squared frequencies.

use std::collections::{BTreeMap, BTreeSet};

use crate::astro::math::dyadic::{scale_exact, sum_products, BINARY64_SHIFT};
use crate::constants::C_M_S;
use crate::frequencies;
pub use crate::frequencies::{CarrierBand, CarrierFrequency, CarrierPair};
use crate::validate;
use crate::GnssSystem;
use num_rational::BigRational;
use num_traits::ToPrimitive;

/// Error produced by ionosphere-free combination helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IonosphereFreeError {
    /// The constellation has no standard ionosphere-free carrier pair.
    UnknownSystem(char),
    /// The requested band is not known for the constellation.
    UnknownBand {
        /// The constellation letter associated with the failed carrier-band lookup; the error formatter includes it when identifying the affected constellation.
        system: char,
        /// The exact band string supplied to the lookup or override. The error retains this text for the formatter, whether parsing the token failed or the recognized band is unavailable for that constellation.
        band: String,
    },
    /// Equal carrier frequencies make the denominator vanish.
    EqualFrequencies,
    /// Cycle-to-meter conversion requires positive carrier frequencies.
    InvalidFrequency,
    /// Observation values must be finite, and the combined result must remain finite.
    InvalidObservation,
}

impl core::fmt::Display for IonosphereFreeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnknownSystem(system) => {
                write!(f, "unknown ionosphere-free constellation {system}")
            }
            Self::UnknownBand { system, band } => {
                write!(f, "unknown carrier band {band} for constellation {system}")
            }
            Self::EqualFrequencies => write!(f, "equal carrier frequencies"),
            Self::InvalidFrequency => write!(f, "carrier frequencies must be positive"),
            Self::InvalidObservation => write!(f, "observations must be finite"),
        }
    }
}

impl std::error::Error for IonosphereFreeError {}

/// Reason a satellite was not included in a paired pseudorange result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PseudorangeDropReason {
    /// Present in band 2 only.
    MissingBand1,
    /// Present in band 1 only.
    MissingBand2,
    /// The satellite appeared more than once within at least one band.
    DuplicateObservation,
    /// The satellite's constellation or requested band pair is unsupported.
    UnknownSystem,
}

/// A satellite-tokened pseudorange observation in meters.
pub type PseudorangeObservation = (String, f64);

/// Ionosphere-free pseudoranges paired by satellite token.
pub type CombinedPseudoranges = Vec<PseudorangeObservation>;

/// Per-satellite reasons for dropped pseudorange combinations.
pub type DroppedPseudoranges = Vec<(String, PseudorangeDropReason)>;

/// Result returned by [`ionosphere_free_pseudoranges`].
pub type PseudorangeCombinationResult =
    Result<(CombinedPseudoranges, DroppedPseudoranges), IonosphereFreeError>;

/// The full carrier-frequency table for the supported standard pairs.
pub const fn carrier_frequencies() -> [CarrierFrequency; 6] {
    frequencies::iono_free_carrier_frequencies()
}

/// The standard carrier frequency in hertz for a constellation and band.
pub fn carrier_frequency_hz(system: GnssSystem, band: CarrierBand) -> Option<f64> {
    frequencies::frequency_hz(system, band)
}

/// Carrier frequency lookup by RINEX/IGS system letter and lower-case band name.
pub fn frequency_hz(system: char, band: &str) -> Result<f64, IonosphereFreeError> {
    let Some(system_id) = GnssSystem::from_letter(system) else {
        return Err(IonosphereFreeError::UnknownSystem(system));
    };
    let Some(carrier_band) = CarrierBand::from_iono_free_name(band) else {
        return Err(IonosphereFreeError::UnknownBand {
            system,
            band: band.to_owned(),
        });
    };
    carrier_frequency_hz(system_id, carrier_band).ok_or_else(|| IonosphereFreeError::UnknownBand {
        system,
        band: band.to_owned(),
    })
}

/// Standard dual-frequency ionosphere-free carrier pair for a constellation.
pub fn default_pair(system: char) -> Result<CarrierPair, IonosphereFreeError> {
    match GnssSystem::from_letter(system).and_then(frequencies::default_iono_free_pair) {
        Some(pair) => Ok(pair),
        None => Err(IonosphereFreeError::UnknownSystem(system)),
    }
}

/// Ionosphere-free coefficient `gamma = f1^2 / (f1^2 - f2^2)`.
pub fn gamma(f1_hz: f64, f2_hz: f64) -> Result<f64, IonosphereFreeError> {
    let (f1_hz, f2_hz) = validate_distinct_frequencies(f1_hz, f2_hz)?;
    let (f1sq, _, denominator) = frequency_squares(f1_hz, f2_hz);
    if denominator == 0.0 {
        return Err(IonosphereFreeError::EqualFrequencies);
    }
    let gamma = f1sq / denominator;
    validate::finite(gamma, "gamma").map_err(|_| IonosphereFreeError::InvalidFrequency)
}

/// Equal-variance noise amplification of the ionosphere-free combination.
pub fn noise_amplification(f1_hz: f64, f2_hz: f64) -> Result<f64, IonosphereFreeError> {
    let g = gamma(f1_hz, f2_hz)?;
    let mut amplification = (g * g + (g - 1.0) * (g - 1.0)).sqrt();
    if !amplification.is_finite() {
        amplification = libm::hypot(g, g - 1.0);
    }
    validate::finite(amplification, "noise_amplification")
        .map_err(|_| IonosphereFreeError::InvalidFrequency)
}

/// Ionosphere-free code or meter-valued phase combination.
pub fn ionosphere_free(
    obs1_m: f64,
    obs2_m: f64,
    f1_hz: f64,
    f2_hz: f64,
) -> Result<f64, IonosphereFreeError> {
    let (f1_hz, f2_hz) = validate_distinct_frequencies(f1_hz, f2_hz)?;
    let obs1_m = validate_observation(obs1_m, "obs1_m")?;
    let obs2_m = validate_observation(obs2_m, "obs2_m")?;
    validate_observation(
        combine_observations(obs1_m, obs2_m, f1_hz, f2_hz, false)?,
        "ionosphere_free_m",
    )
}

/// Ionosphere-free carrier-phase combination from meter-valued phase inputs.
pub fn ionosphere_free_phase_m(
    phase1_m: f64,
    phase2_m: f64,
    f1_hz: f64,
    f2_hz: f64,
) -> Result<f64, IonosphereFreeError> {
    ionosphere_free(phase1_m, phase2_m, f1_hz, f2_hz)
}

/// Ionosphere-free carrier-phase combination from cycle-valued phase inputs.
/// A zero phase is a valid measurement. RTKLIB reserves zero for missing
/// data, so pairs containing zero keep the wavelength-first conversion.
pub fn ionosphere_free_phase_cycles(
    phi1_cycles: f64,
    phi2_cycles: f64,
    f1_hz: f64,
    f2_hz: f64,
) -> Result<f64, IonosphereFreeError> {
    let (f1_hz, f2_hz) = validate_distinct_frequencies(f1_hz, f2_hz)?;
    let phi1_cycles = validate_observation(phi1_cycles, "phi1_cycles")?;
    let phi2_cycles = validate_observation(phi2_cycles, "phi2_cycles")?;
    let result = combine_observations(phi1_cycles, phi2_cycles, f1_hz, f2_hz, true)?;
    validate_observation(result, "ionosphere_free_phase_m")
}

/// RTKLIB `zdres_sat` applies the IF coefficients directly to the cycles.
pub(crate) fn ionosphere_free_rtk_phase_cycles(
    phi1_cycles: f64,
    phi2_cycles: f64,
    f1_hz: f64,
    f2_hz: f64,
) -> Result<f64, IonosphereFreeError> {
    if phi1_cycles == 0.0 || phi2_cycles == 0.0 {
        return ionosphere_free_phase_cycles(phi1_cycles, phi2_cycles, f1_hz, f2_hz);
    }
    let (f1_hz, f2_hz) = validate_distinct_frequencies(f1_hz, f2_hz)?;
    let phi1_cycles = validate_observation(phi1_cycles, "phi1_cycles")?;
    let phi2_cycles = validate_observation(phi2_cycles, "phi2_cycles")?;
    let (c1, c2) = ionosphere_free_weights(f1_hz, f2_hz);
    let phase = c1 * phi1_cycles * C_M_S / f1_hz + c2 * phi2_cycles * C_M_S / f2_hz;
    finish_phase_cycles(phase, phi1_cycles, phi2_cycles, f1_hz, f2_hz)
}

fn finish_phase_cycles(
    phase: f64,
    l1: f64,
    l2: f64,
    f1_hz: f64,
    f2_hz: f64,
) -> Result<f64, IonosphereFreeError> {
    if phase.is_finite() {
        return Ok(phase);
    }

    exact_observation_combination(l1, l2, f1_hz, f2_hz, true)
        .filter(|v| v.is_finite())
        .ok_or(IonosphereFreeError::InvalidObservation)
}

pub(crate) fn validate_distinct_frequencies(
    f1_hz: f64,
    f2_hz: f64,
) -> Result<(f64, f64), IonosphereFreeError> {
    let f1_hz = validate_frequency(f1_hz, "f1_hz")?;
    let f2_hz = validate_frequency(f2_hz, "f2_hz")?;
    if f1_hz == f2_hz {
        Err(IonosphereFreeError::EqualFrequencies)
    } else {
        Ok((f1_hz, f2_hz))
    }
}

fn validate_frequency(f_hz: f64, field: &'static str) -> Result<f64, IonosphereFreeError> {
    validate::finite_positive(f_hz, field).map_err(|_| IonosphereFreeError::InvalidFrequency)
}

fn validate_observation(value: f64, field: &'static str) -> Result<f64, IonosphereFreeError> {
    validate::finite(value, field).map_err(|_| IonosphereFreeError::InvalidObservation)
}

fn ionosphere_free_weights(f1_hz: f64, f2_hz: f64) -> (f64, f64) {
    let f1sq = f1_hz * f1_hz;
    let f2sq = f2_hz * f2_hz;
    let difference = f1sq - f2sq;
    (f1sq / difference, -f2sq / difference)
}

#[cfg(all(test, sidereon_repo_tests))]
#[test]
fn ionosphere_free_measurements_match_rtklib_corr_meas() {
    use crate::measurement_oracle::{fixture, numbers};
    let fixture = fixture();
    for case in fixture["measurements"]["combinations"].as_array().unwrap() {
        let [f1, f2] = numbers(&case["frequencies"]);
        let [l1, l2] = numbers(&case["cycles"]);
        let [p1, p2] = numbers(&case["code_m"]);
        let [_, _, _, phase, code] = numbers(&case["ppp_gf_mw_narrow_if_phase_code"]);
        assert_eq!(
            ionosphere_free(p1, p2, f1, f2).unwrap().to_bits(),
            code.to_bits()
        );
        assert_eq!(
            ionosphere_free_phase_m(p1, p2, f1, f2).unwrap().to_bits(),
            code.to_bits()
        );
        assert_eq!(
            ionosphere_free_phase_cycles(l1, l2, f1, f2)
                .unwrap()
                .to_bits(),
            phase.to_bits()
        );
    }
}

#[cfg(test)]
#[test]
fn finite_if_cycles_survive_phase_overflow() {
    // Regression lock for c (f1 L1 - f2 L2) / (f1² - f2²) with a first
    // phase in meters larger than MAX.
    let l1 = f64::from_bits(0x7fe5_e1bd_f2ff_bb0a);
    let phase = ionosphere_free_phase_cycles(l1, 1.0, 205_000_000.0, 1_500_000_000.0).unwrap();
    assert_eq!(phase.to_bits(), 0xff93_7d75_9aae_d33e);
    assert_eq!(
        ionosphere_free_phase_cycles(l1, 1.0, 205_000_000.0, 210_000_000.0),
        Err(IonosphereFreeError::InvalidObservation)
    );
}

#[cfg(test)]
#[test]
fn zero_cycles_survive_wavelength_overflow() {
    for combine in [
        ionosphere_free_phase_cycles,
        ionosphere_free_rtk_phase_cycles,
    ] {
        for (a, b, f, g) in [
            (1.0, 0.0, C_M_S, f64::MIN_POSITIVE),
            (0.0, 1.0, f64::MIN_POSITIVE, C_M_S),
        ] {
            assert_eq!(combine(a, b, f, g).unwrap().to_bits(), 1.0_f64.to_bits());
        }
    }
}

#[cfg(test)]
#[test]
fn finite_if_code_survives_cancellation_of_overflowing_products() {
    // Regression lock for (f1² P1 - f2² P2) / (f1² - f2²).
    let p1 = f64::from_bits(0x7fc5_bdd1_aba0_5627);
    let p2 = f64::from_bits(0x7fd5_bdd1_aba0_5627);
    for combine in [ionosphere_free, ionosphere_free_phase_m] {
        let result = combine(p1, p2, 1_268_520_000.0, 1_561_098_000.0).unwrap();
        assert_eq!(result.to_bits(), 0x7fe5_6f74_6ae8_1588);
        assert_eq!(
            combine(-f64::MAX, f64::MAX, 2.0, 1.0),
            Err(IonosphereFreeError::InvalidObservation)
        );
    }
}

#[cfg(test)]
#[test]
fn finite_phase_survives_an_overflowing_cycle_product() {
    // At 2c and c, the first coefficient is 4/3 and its wavelength is 1/2.
    // A first phase of 3 * 2^1022 contributes exactly 2^1023 m. The second
    // phase contributes -1/3 m, below half the spacing at this magnitude.
    let cycles = f64::from_bits(0x7fe8_0000_0000_0000);
    for combine in [
        ionosphere_free_phase_cycles,
        ionosphere_free_rtk_phase_cycles,
    ] {
        assert_eq!(
            combine(cycles, 1.0, 2.0 * C_M_S, C_M_S).unwrap().to_bits(),
            0x7fe0_0000_0000_0000
        );
    }
}

#[cfg(test)]
#[test]
fn ionosphere_free_combinations_accept_zero_measurements() {
    let f1 = crate::constants::F_L1_HZ;
    let f2 = crate::constants::F_L2_HZ;
    assert_eq!(ionosphere_free(0.0, 0.0, f1, f2).unwrap().to_bits(), 0);
    assert_ne!(ionosphere_free(0.0, 2.0, f1, f2).unwrap().to_bits(), 0);
    for combine in [
        ionosphere_free_phase_cycles,
        ionosphere_free_rtk_phase_cycles,
    ] {
        // Regression lock for G01 in the no-mask RTK arc.
        assert_eq!(
            combine(2.0, 0.0, f1, f2).unwrap().to_bits(),
            0x3fef_00ff_6350_ab24
        );
        // At 3 Hz and 1 Hz, the second weight is -1/8.
        assert_eq!(
            combine(0.0, 2.0, 3.0, 1.0).unwrap().to_bits(),
            (-74_948_114.5_f64).to_bits()
        );
    }
}

#[cfg(test)]
#[test]
fn zero_second_band_keeps_wavelength_first_phase_bits() {
    for combine in [
        ionosphere_free_phase_cycles,
        ionosphere_free_rtk_phase_cycles,
    ] {
        // Regression lock for the wavelength-first first-band product.
        assert_eq!(
            combine(100.0, 0.0, 1e9, 1e5).unwrap().to_bits(),
            0x403d_faaf_df55_581b
        );
    }
}

#[cfg(test)]
#[test]
fn zero_first_band_keeps_wavelength_first_phase_bits() {
    for combine in [
        ionosphere_free_phase_cycles,
        ionosphere_free_rtk_phase_cycles,
    ] {
        // Regression lock for the wavelength-first second-band product.
        assert_eq!(
            combine(0.0, 100.0, 1e9, 1e5).unwrap().to_bits(),
            0xbf68_8f1a_8782_0d40
        );
    }
}

pub(crate) fn frequency_squares(f1_hz: f64, f2_hz: f64) -> (f64, f64, f64) {
    let squares = |a, b| (a * a, b * b);
    let (a, b): (f64, f64) = squares(f1_hz, f2_hz);
    if a.is_normal() && b.is_normal() && a != b {
        return (a, b, a - b);
    }
    let (_, exponent) = libm::frexp(f1_hz.max(f2_hz));
    let u = libm::scalbn(f1_hz, -exponent);
    let v = libm::scalbn(f2_hz, -exponent);
    let scale = u.max(v);
    let (a, b) = squares(u / scale, v / scale);
    // The factored difference retains the separation of adjacent frequencies.
    let denominator = ((u - v) / scale) * ((u + v) / scale);
    (a, b, denominator)
}

fn combine_observations(
    obs1: f64,
    obs2: f64,
    f1: f64,
    f2: f64,
    cycles: bool,
) -> Result<f64, IonosphereFreeError> {
    let (c1, c2) = ionosphere_free_weights(f1, f2);
    let zero_cycle = cycles && (obs1 == 0.0 || obs2 == 0.0);
    let meters = |obs, f| {
        if zero_cycle {
            C_M_S / f * obs
        } else if cycles {
            obs * C_M_S / f
        } else {
            obs
        }
    };
    let m1 = meters(obs1, f1);
    let m2 = meters(obs2, f2);
    let a = c1 * m1;
    let (b, result) = if zero_cycle {
        let b = (c1 - 1.0) * m2;
        (b, a - b)
    } else {
        let b = c2 * m2;
        (b, a + b)
    };
    // When the frequency squares need scaling, combining already
    // narrowed coefficients can destroy even an exact cancellation.
    if (f1 * f1).is_normal()
        && (f2 * f2).is_normal()
        && result.is_finite()
        && (obs1 == 0.0 || (m1.is_normal() && a.is_normal()))
        && (obs2 == 0.0 || (m2.is_normal() && b.is_normal()))
    {
        return Ok(result);
    }
    exact_observation_combination(obs1, obs2, f1, f2, cycles)
        .ok_or(IonosphereFreeError::InvalidObservation)
}

fn exact_observation_combination(
    obs1: f64,
    obs2: f64,
    f1: f64,
    f2: f64,
    cycles: bool,
) -> Option<f64> {
    // Form the quotient from exact products. For cycles a wavelength
    // cancels one frequency in each term, leaving c (f1 phi1 - f2 phi2).
    // Both numerators have one more binary64 factor than the denominator.
    let denominator = sum_products([f1, -f2], [f1, f2])? << BINARY64_SHIFT;
    let numerator = if cycles {
        scale_exact(sum_products([f1, -f2], [obs1, obs2])?, C_M_S)?
    } else {
        scale_exact(sum_products([f1], [f1])?, obs1)?
            - scale_exact(sum_products([f2], [f2])?, obs2)?
    };
    BigRational::new_raw(numerator, denominator).to_f64()
}

/// Combine two satellite-keyed pseudorange bands into ionosphere-free ranges.
///
/// `overrides` is a list of `(system_letter, band1_name, band2_name)` entries.
/// An invalid override band is treated the same way the original Sidereon wrapper
/// treated a failed combination for a paired satellite: that satellite is
/// reported as [`PseudorangeDropReason::UnknownSystem`].
pub fn ionosphere_free_pseudoranges(
    band1: &[PseudorangeObservation],
    band2: &[PseudorangeObservation],
    overrides: &[(char, String, String)],
) -> PseudorangeCombinationResult {
    let (m1, dups1) = map_and_duplicates(band1)?;
    let (m2, dups2) = map_and_duplicates(band2)?;

    let dups = dups1.union(&dups2).cloned().collect::<BTreeSet<_>>();
    let ids1 = m1.keys().cloned().collect::<BTreeSet<_>>();
    let ids2 = m2.keys().cloned().collect::<BTreeSet<_>>();

    let mut combined = Vec::new();
    let mut dropped = Vec::new();

    for sat in ids1.intersection(&ids2) {
        if dups.contains(sat) {
            continue;
        }
        match combine_satellite(sat, m1[sat], m2[sat], overrides) {
            Ok(range_m) => combined.push((sat.clone(), range_m)),
            Err(IonosphereFreeError::UnknownSystem(_))
            | Err(IonosphereFreeError::UnknownBand { .. }) => {
                dropped.push((sat.clone(), PseudorangeDropReason::UnknownSystem))
            }
            Err(error) => return Err(error),
        }
    }

    for sat in ids1.difference(&ids2) {
        if !dups.contains(sat) {
            dropped.push((sat.clone(), PseudorangeDropReason::MissingBand2));
        }
    }

    for sat in ids2.difference(&ids1) {
        if !dups.contains(sat) {
            dropped.push((sat.clone(), PseudorangeDropReason::MissingBand1));
        }
    }

    for sat in dups {
        dropped.push((sat, PseudorangeDropReason::DuplicateObservation));
    }

    dropped.sort();
    Ok((combined, dropped))
}

fn map_and_duplicates(
    observations: &[(String, f64)],
) -> Result<(BTreeMap<String, f64>, BTreeSet<String>), IonosphereFreeError> {
    let mut counts = BTreeMap::<String, usize>::new();
    let mut map = BTreeMap::<String, f64>::new();
    for (sat, range_m) in observations {
        let range_m = validate_observation(*range_m, "pseudorange_m")?;
        *counts.entry(sat.clone()).or_insert(0) += 1;
        map.insert(sat.clone(), range_m);
    }
    let dups = counts
        .into_iter()
        .filter_map(|(sat, count)| (count > 1).then_some(sat))
        .collect();
    Ok((map, dups))
}

fn combine_satellite(
    sat: &str,
    pr1_m: f64,
    pr2_m: f64,
    overrides: &[(char, String, String)],
) -> Result<f64, IonosphereFreeError> {
    let system = sat
        .chars()
        .next()
        .ok_or(IonosphereFreeError::UnknownSystem('\0'))?;
    let pair = pair_for(system, overrides)?;
    let f1 = frequency_hz(system, pair.band1.name())?;
    let f2 = frequency_hz(system, pair.band2.name())?;
    ionosphere_free(pr1_m, pr2_m, f1, f2)
}

fn pair_for(
    system: char,
    overrides: &[(char, String, String)],
) -> Result<CarrierPair, IonosphereFreeError> {
    if let Some((_system, band1, band2)) = overrides.iter().find(|(s, _, _)| *s == system) {
        let Some(band1) = CarrierBand::from_iono_free_name(band1) else {
            return Err(IonosphereFreeError::UnknownBand {
                system,
                band: band1.clone(),
            });
        };
        let Some(band2) = CarrierBand::from_iono_free_name(band2) else {
            return Err(IonosphereFreeError::UnknownBand {
                system,
                band: band2.clone(),
            });
        };
        Ok(CarrierPair::new(band1, band2))
    } else {
        default_pair(system)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{F_B1I_HZ, F_B3I_HZ, F_E1_HZ, F_E5A_HZ, F_L1_HZ, F_L2_HZ};

    struct OracleCase {
        f1_hz: u64,
        f2_hz: u64,
        pr1_m: u64,
        pr2_m: u64,
        gamma: u64,
        noise: u64,
        iono_free_m: u64,
        phi1_cycles: u64,
        phi2_cycles: u64,
        phase1_m: u64,
        phase2_m: u64,
        phase_if_m: u64,
        phase_if_cycles_m: u64,
    }

    fn f(bits: u64) -> f64 {
        f64::from_bits(bits)
    }

    #[test]
    fn frequency_table_matches_standard_carriers() {
        assert_eq!(frequency_hz('G', "l1"), Ok(F_L1_HZ));
        assert_eq!(frequency_hz('G', "l2"), Ok(F_L2_HZ));
        assert_eq!(frequency_hz('E', "e1"), Ok(F_E1_HZ));
        assert_eq!(frequency_hz('E', "e5a"), Ok(F_E5A_HZ));
        assert_eq!(frequency_hz('C', "b1i"), Ok(F_B1I_HZ));
        assert_eq!(frequency_hz('C', "b3i"), Ok(F_B3I_HZ));
        assert_eq!(carrier_frequencies().len(), 6);
    }

    #[test]
    fn frequency_lookup_classifies_system_and_band_errors() {
        assert_eq!(
            frequency_hz('X', "l1"),
            Err(IonosphereFreeError::UnknownSystem('X'))
        );
        assert_eq!(
            frequency_hz('G', "bad"),
            Err(IonosphereFreeError::UnknownBand {
                system: 'G',
                band: "bad".to_owned(),
            })
        );
        assert_eq!(frequency_hz('G', "l1"), Ok(F_L1_HZ));
    }

    #[test]
    fn default_pairs_match_supported_systems() {
        assert_eq!(
            default_pair('G'),
            Ok(CarrierPair::new(CarrierBand::L1, CarrierBand::L2))
        );
        assert_eq!(
            default_pair('E'),
            Ok(CarrierPair::new(CarrierBand::E1, CarrierBand::E5a))
        );
        assert_eq!(
            default_pair('C'),
            Ok(CarrierPair::new(CarrierBand::B1i, CarrierBand::B3i))
        );
        assert_eq!(
            default_pair('X'),
            Err(IonosphereFreeError::UnknownSystem('X'))
        );
    }

    #[test]
    fn ionosphere_free_regression_bits() {
        let cases = [
            OracleCase {
                f1_hz: 0x41d779c018000000,
                f2_hz: 0x41d24aec20000000,
                pr1_m: 0x4175ef3c40772a36,
                pr2_m: 0x4175ef3c6a2bcbb5,
                gamma: 0x40045da686c28e3c,
                noise: 0x4007d3777c503ebc,
                iono_free_m: 0x4175ef3c00000000,
                phi1_cycles: 0x419cd8990a6a993b,
                phi2_cycles: 0x419682ad3bea73b9,
                phase1_m: 0x4175f4f80ddd7ecd,
                phase2_m: 0x4175fd37d057d184,
                phase_if_m: 0x4175e837d93b3cba,
                phase_if_cycles_m: 0x4175e837d93b3cba,
            },
            OracleCase {
                f1_hz: 0x41d779c018000000,
                f2_hz: 0x41d187ccf4000000,
                pr1_m: 0x41775d7280ee546c,
                pr2_m: 0x41775d72e7354588,
                gamma: 0x400215b7b8bf1d8d,
                noise: 0x4004b4e6a9e28198,
                iono_free_m: 0x41775d71ffffffff,
                phi1_cycles: 0x419eb9b5c28924dd,
                phi2_cycles: 0x4196fa6edb5f553e,
                phase1_m: 0x4177632debd8c260,
                phase2_m: 0x41776c09259441ae,
                phase_if_m: 0x41775803d8d388ae,
                phase_if_cycles_m: 0x41775803d8d388aa,
            },
            OracleCase {
                f1_hz: 0x41d7431dc4000000,
                f2_hz: 0x41d2e70510000000,
                pr1_m: 0x41753821627b0be3,
                pr2_m: 0x417538219525d0a5,
                gamma: 0x40078ca90724ddf1,
                noise: 0x400c384adb005afd,
                iono_free_m: 0x4175382100000000,
                phi1_cycles: 0x419ba72a23131776,
                phi2_cycles: 0x419680982c673023,
                phase1_m: 0x41753deaa1cd1743,
                phase2_m: 0x417545a9733bf939,
                phase_if_m: 0x41752edcaa262836,
                phase_if_cycles_m: 0x41752edcaa262836,
            },
        ];

        for case in cases {
            let f1 = f(case.f1_hz);
            let f2 = f(case.f2_hz);
            assert_eq!(gamma(f1, f2).unwrap().to_bits(), case.gamma);
            assert_eq!(noise_amplification(f1, f2).unwrap().to_bits(), case.noise);
            assert_eq!(
                ionosphere_free(f(case.pr1_m), f(case.pr2_m), f1, f2)
                    .unwrap()
                    .to_bits(),
                case.iono_free_m
            );
            assert_eq!(
                ionosphere_free_phase_m(f(case.phase1_m), f(case.phase2_m), f1, f2)
                    .unwrap()
                    .to_bits(),
                case.phase_if_m
            );
            assert_eq!(
                ionosphere_free_phase_cycles(f(case.phi1_cycles), f(case.phi2_cycles), f1, f2)
                    .unwrap()
                    .to_bits(),
                case.phase_if_cycles_m
            );
        }
    }

    #[test]
    fn ionosphere_free_recovers_extreme_frequencies_and_observations() {
        for (f1, f2) in [(2e200, 1e200), (2e-200, 1e-200)] {
            // Regression lock for coefficients 4/3 and -1/3 at the exact ratio 2.
            let g = (4.0_f64 / 3.0).to_bits();
            assert_eq!(gamma(f1, f2).unwrap().to_bits(), g);
            let (a, b) = crate::bias::ionosphere_free_coefficients(f1, f2).unwrap();
            assert_eq!([a.to_bits(), b.to_bits()], [g, (-1.0_f64 / 3.0).to_bits()]);
            let noise = noise_amplification(f1, f2).unwrap();
            // Regression lock for sqrt(17)/3. Two coefficient perturbations
            // and the norm contribute at most five units of relative error.
            assert!((noise - 17.0_f64.sqrt() / 3.0).abs() <= 5.0 * f64::EPSILON);
        }
        assert_eq!(
            gamma(1e200, 1e200),
            Err(IonosphereFreeError::EqualFrequencies)
        );
        assert_eq!(
            crate::bias::ionosphere_free_coefficients(1e200, 1e200),
            None
        );
        // Regression lock for gamma at MAX and L2. The squared ratio is
        // below 2^-1900, so gamma differs from 1 by less than half an ulp.
        assert_eq!(
            gamma(f64::MAX, F_L2_HZ).unwrap().to_bits(),
            1.0_f64.to_bits()
        );
        let same = 1e308_f64;
        for combined in [
            ionosphere_free(same, same, F_L1_HZ, F_L2_HZ).unwrap(),
            ionosphere_free_phase_m(same, same, F_L1_HZ, F_L2_HZ).unwrap(),
            ionosphere_free_pseudoranges(&[("G01".into(), same)], &[("G01".into(), same)], &[])
                .unwrap()
                .0[0]
                .1,
        ] {
            // Regression lock for identical observations, whose weights sum to one.
            assert_eq!(combined.to_bits(), same.to_bits());
        }
        for (f1, f2) in [(2e-200, 1e-200), (2e-310, 1e-310)] {
            // Regression lock for one second of cycles on each band, or one light-second.
            assert_eq!(
                ionosphere_free_phase_cycles(f1, f2, f1, f2)
                    .unwrap()
                    .to_bits(),
                C_M_S.to_bits(),
            );
        }
    }

    #[test]
    fn extreme_pairs_keep_the_smaller_coefficient() {
        // mpmath 1.4.1 on the binary64 inputs. Exact products and one
        // quotient give the nearest binary64, within half an ulp.
        assert_eq!(
            ionosphere_free(0.0, 1e300, 1e200, 1e191).unwrap().to_bits(),
            0xfa7b_8b8a_6038_ad71
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn cycle_combination_recovers_a_subnormal_phase_before_amplification() {
        let f1 = 2.0_f64.powi(510);
        let phase = 2.0_f64.powi(-590);
        // Regression lock for pinning the phase before amplification.
        // f2 = f1 (1 - 2^-53), so the exact result is
        // c * 2^-1048 / (1 - 2^-54). The correction is below half an ulp.
        let expected = C_M_S * f64::from_bits(1 << 26);
        let actual = ionosphere_free_phase_cycles(phase, 0.0, f1, f1.next_down()).unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[test]
    fn tiny_frequencies_cancel_equal_cycle_products() {
        // Regression lock for exact cancellation. The frequency and phase
        // pairs each have a ratio of two.
        assert_eq!(
            ionosphere_free_phase_cycles(1e99, 2e99, 2e-200, 1e-200)
                .unwrap()
                .to_bits(),
            0
        );
    }

    #[test]
    fn cycle_combination_keeps_both_frequency_products() {
        // Regression lock for c/(1 + 1e-310), within half an ulp of c.
        assert_eq!(
            ionosphere_free_phase_cycles(1.0, 1.0, 1.0, 1e-310)
                .unwrap()
                .to_bits(),
            C_M_S.to_bits()
        );
        // The magnitude exceeds c * 1e288 / 1e-20.
        assert_eq!(
            ionosphere_free_phase_cycles(0.0, 1e308, 1e-10, 1e-20),
            Err(IonosphereFreeError::InvalidObservation)
        );
        // Regression lock for -c / (1 - f2^2), within half an ulp of -c
        // even when gamma loses the second coefficient.
        let value = ionosphere_free_phase_cycles(0.0, 1e20, 1.0, 1e-20).unwrap();
        assert_eq!(value.to_bits(), (-C_M_S).to_bits());
    }

    #[test]
    fn partially_underflowed_frequency_squares_keep_the_ratio() {
        let (a, b) = (2e-162, 1e-162);
        // Regression lock for a 2:1 pair. Its coefficients are 4/3 and -1/3.
        assert_eq!(gamma(a, b).unwrap().to_bits(), (4.0_f64 / 3.0).to_bits());
        assert_eq!(
            crate::bias::ionosphere_free_coefficients(a, b).unwrap(),
            (4.0 / 3.0, -1.0 / 3.0)
        );
        assert_eq!(
            ionosphere_free(3.0, 0.0, a, b).unwrap().to_bits(),
            4.0_f64.to_bits()
        );
        // Regression lock for sqrt(17)/3. Two coefficients, two products
        // and a square root give at most five relative units of error.
        assert!(
            (noise_amplification(a, b).unwrap() - 17.0_f64.sqrt() / 3.0).abs()
                <= 5.0 * f64::EPSILON
        );
    }

    #[test]
    fn invalid_frequency_modes_are_tagged() {
        assert_eq!(
            gamma(F_L1_HZ, F_L1_HZ),
            Err(IonosphereFreeError::EqualFrequencies)
        );
        assert_eq!(
            gamma(f64::NAN, F_L2_HZ),
            Err(IonosphereFreeError::InvalidFrequency)
        );
        assert_eq!(
            gamma(f64::INFINITY, F_L2_HZ),
            Err(IonosphereFreeError::InvalidFrequency)
        );
        assert_eq!(
            noise_amplification(F_L1_HZ, f64::INFINITY),
            Err(IonosphereFreeError::InvalidFrequency)
        );
        assert_eq!(
            ionosphere_free(1.0, 2.0, F_L1_HZ, 0.0),
            Err(IonosphereFreeError::InvalidFrequency)
        );
        assert_eq!(
            ionosphere_free_phase_cycles(1.0, 2.0, F_L1_HZ, F_L1_HZ),
            Err(IonosphereFreeError::EqualFrequencies)
        );
        assert_eq!(
            ionosphere_free_phase_cycles(1.0, 2.0, 0.0, F_L2_HZ),
            Err(IonosphereFreeError::InvalidFrequency)
        );
        assert_eq!(
            ionosphere_free_phase_cycles(1.0, 2.0, -F_L1_HZ, F_L2_HZ),
            Err(IonosphereFreeError::InvalidFrequency)
        );
    }

    #[test]
    fn invalid_observations_are_rejected() {
        assert_eq!(
            ionosphere_free(f64::NAN, 2.0, F_L1_HZ, F_L2_HZ),
            Err(IonosphereFreeError::InvalidObservation)
        );
        assert_eq!(
            ionosphere_free_phase_m(1.0, f64::INFINITY, F_L1_HZ, F_L2_HZ),
            Err(IonosphereFreeError::InvalidObservation)
        );
        assert_eq!(
            ionosphere_free_phase_cycles(f64::NAN, 2.0, F_L1_HZ, F_L2_HZ),
            Err(IonosphereFreeError::InvalidObservation)
        );
        assert_eq!(
            ionosphere_free(f64::MAX, -f64::MAX, F_L1_HZ, F_L2_HZ),
            Err(IonosphereFreeError::InvalidObservation)
        );
    }

    #[test]
    fn pseudorange_pairing_reports_missing_unknown_and_duplicate_satellites() {
        let band1 = vec![
            ("G01".to_string(), 23_000_000.0),
            ("G01".to_string(), 23_000_010.0),
            ("G02".to_string(), 22_000_000.0),
            ("G03".to_string(), 21_000_000.0),
            ("X01".to_string(), 20_000_000.0),
        ];
        let band2 = vec![
            ("G01".to_string(), 23_000_000.0),
            ("G02".to_string(), 22_000_000.0),
            ("G04".to_string(), 24_000_000.0),
            ("X01".to_string(), 20_000_000.0),
        ];

        let (combined, dropped) =
            ionosphere_free_pseudoranges(&band1, &band2, &[]).expect("valid pseudoranges");

        assert_eq!(combined.len(), 1);
        assert_eq!(combined[0].0, "G02");
        assert_eq!(
            dropped,
            vec![
                (
                    "G01".to_string(),
                    PseudorangeDropReason::DuplicateObservation
                ),
                ("G03".to_string(), PseudorangeDropReason::MissingBand2),
                ("G04".to_string(), PseudorangeDropReason::MissingBand1),
                ("X01".to_string(), PseudorangeDropReason::UnknownSystem),
            ]
        );
    }

    #[test]
    fn pseudorange_pairing_rejects_non_finite_values() {
        let band1 = vec![("G01".to_string(), f64::NAN)];
        let band2 = vec![("G01".to_string(), 23_000_000.0)];

        assert_eq!(
            ionosphere_free_pseudoranges(&band1, &band2, &[]),
            Err(IonosphereFreeError::InvalidObservation)
        );
    }
}
