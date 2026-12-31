//! DO-229 SBAS range-error model.

use crate::araim::{AraimError, AraimRow, ProtectionModel};
use crate::constants::F_L1_HZ;
use crate::dop::ecef_to_enu_rotation;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::ionex::pierce_point;
use crate::sbas::store::{without_whole_turns, SBAS_EARTH_RADIUS_KM, SBAS_SHELL_HEIGHT_KM};
use crate::sbas::SbasCorrectionStore;
pub use crate::sbas::{give_variance_m2_for_givei, udre_variance_m2_for_udrei};

use super::{ProtectionGeometry, SbasPlError};

/// SBAS ionospheric shell height used by DO-229, in kilometers.
pub const SBAS_IONOSPHERE_SHELL_HEIGHT_KM: f64 = SBAS_SHELL_HEIGHT_KM;

/// Addition to the UDRE sigma where the degradation parameters are not applied, meters.
const DEGRADATION_NOT_APPLIED_M: f64 = 8.0;

/// Highest GLONASS L1 carrier, of channel +6: 1605.375 MHz.
const GLONASS_HIGHEST_L1_HZ: f64 = 1_605_375_000.0;

/// One satellite's DO-229 one-sigma range-error budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SbasSisError {
    /// Satellite identity matching a protection geometry row.
    pub id: GnssSatelliteId,
    /// Fast and long-term correction residual sigma, meters.
    pub sigma_flt_m: f64,
    /// User ionospheric range-error sigma, meters.
    pub sigma_uire_m: f64,
    /// Airborne receiver noise, divergence, and multipath sigma, meters.
    pub sigma_air_m: f64,
    /// Tropospheric residual sigma, meters.
    pub sigma_tropo_m: f64,
}

impl SbasSisError {
    /// Sum-of-squares range variance for this satellite, in square meters.
    pub fn variance_m2(self) -> Option<f64> {
        if !valid_nonnegative_finite(self.sigma_flt_m)
            || !valid_nonnegative_finite(self.sigma_uire_m)
            || !valid_nonnegative_finite(self.sigma_air_m)
            || !valid_nonnegative_finite(self.sigma_tropo_m)
        {
            return None;
        }
        let variance_m2 = self.sigma_flt_m * self.sigma_flt_m
            + self.sigma_uire_m * self.sigma_uire_m
            + self.sigma_air_m * self.sigma_air_m
            + self.sigma_tropo_m * self.sigma_tropo_m;
        (variance_m2.is_finite() && variance_m2 > 0.0).then_some(variance_m2)
    }

    /// Total one-sigma range error, meters.
    pub fn sigma_m(self) -> Option<f64> {
        self.variance_m2().map(f64::sqrt)
    }
}

/// Index-aligned SBAS error model for protection-level geometry rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SbasErrorModel {
    /// Per-satellite range-error rows.
    pub rows: Vec<SbasSisError>,
}

impl SbasErrorModel {
    /// Construct an SBAS error model from supplied per-satellite rows.
    pub fn new(rows: Vec<SbasSisError>) -> Self {
        Self { rows }
    }

    /// Build an SBAS error model from decoded SBAS correction storage.
    ///
    /// `epoch_j2000_s` is the receive epoch used for freshness checks. A fast
    /// correction is fresh under the store's staleness policy, 360 s from its
    /// epoch with the system latency added unless
    /// [`SbasCorrectionStore::with_policy`] replaced it; the 30 s RTKLIB age that
    /// the corrected ephemeris applies by default does not apply here. A
    /// satellite the active PRN mask does not list has no fast correction.
    /// Missing fast corrections, a latest UDREI of 14 or 15, missing GIVE
    /// variance, stale corrections, or invalid degradation inputs return
    /// [`SbasPlError::InvalidErrorModel`].
    ///
    /// The ionospheric sigma is that of
    /// [`SbasIonoGrid::variance_at_ipp`](crate::sbas::SbasIonoGrid::variance_at_ipp) with
    /// `eps_iono_m` added to the GIVE sigma of each selected grid point, times the
    /// obliquity factor. Its grid points are selected from the IGP mask, so a satellite is
    /// refused where one of them is "do not use" or has no delay so far. They can differ
    /// from the points of
    /// [`SbasIonoGrid::slant_delay_m`](crate::sbas::SbasIonoGrid::slant_delay_m), which
    /// follow RTKLIB `searchigp`:
    ///
    /// - Between 55 and 75 degrees of latitude RTKLIB takes cells of 10 by 10 degrees, from
    ///   55 to 65 and 65 to 75 degrees. Here a cell of 5 by 5 degrees (up to 60 degrees) or
    ///   5 by 10 comes first where the mask has one.
    /// - Up to 55 degrees RTKLIB takes cells of 5 by 5 degrees only. Here a cell of 10 by 10
    ///   follows where the mask has no smaller one.
    /// - Between 75 and 85 degrees RTKLIB takes points at 85 degrees that are 90 degrees
    ///   apart, here 30 where band 9 or 10 is used. Beyond 85 degrees it gives no delay.
    /// - RTKLIB skips an unusable point whatever the reason and interpolates over the other
    ///   three. Here that is so only for one that is not monitored, up to 75 degrees.
    ///
    /// The sigma belongs to a delay formed from the points selected here. Where they differ
    /// from those of `slant_delay_m`, a protection level from this model does not cover a
    /// solution corrected with `slant_delay_m`, as single-point positioning corrects it.
    ///
    /// The ionospheric sigma of a GLONASS satellite is multiplied by the square of
    /// the ratio of its L1 carrier to that of GPS. The store does not hold the
    /// frequency channel, so the highest channel, +6 at 1605.375 MHz, is taken for
    /// every GLONASS satellite: a factor of 1.0384, an upper bound for the others.
    pub fn from_store(
        store: &SbasCorrectionStore,
        geo: GnssSatelliteId,
        geometry: &ProtectionGeometry,
        airborne: &AirborneModel,
        epoch_j2000_s: f64,
        degradation: &DegradationParams,
    ) -> Result<Self, SbasPlError> {
        if geo.system != GnssSystem::Sbas || !epoch_j2000_s.is_finite() || !degradation.is_valid() {
            return Err(SbasPlError::InvalidErrorModel);
        }
        let iono_grid = store
            .fresh_iono_grid(geo, epoch_j2000_s)
            .ok_or(SbasPlError::InvalidErrorModel)?;
        let mut rows = Vec::with_capacity(geometry.rows.len());
        for row in &geometry.rows {
            let fast = store
                .fast_within_policy(geo, row.id, epoch_j2000_s)
                .ok_or(SbasPlError::InvalidErrorModel)?;
            let sigma_flt_m = sigma_flt_m_for_udrei(fast.udrei, degradation)
                .ok_or(SbasPlError::InvalidErrorModel)?;
            let (ipp_lat_deg, ipp_lon_deg, mapping) =
                pierce_point_for_row(geometry, row).ok_or(SbasPlError::InvalidErrorModel)?;
            let uive_variance_m2 = iono_grid
                .degraded_variance_at_ipp(ipp_lat_deg, ipp_lon_deg, degradation.eps_iono_m)
                .ok_or(SbasPlError::InvalidErrorModel)?;
            let mut sigma_uire_m = mapping * uive_variance_m2.sqrt();
            if row.id.system == GnssSystem::Glonass {
                let ratio = GLONASS_HIGHEST_L1_HZ / F_L1_HZ;
                sigma_uire_m *= ratio * ratio;
            }
            let sigma_air_m = airborne
                .sigma_air_m(row.elevation_rad)
                .ok_or(SbasPlError::InvalidErrorModel)?;
            let sigma_tropo_m =
                sigma_tropo_m(row.elevation_rad).ok_or(SbasPlError::InvalidErrorModel)?;
            let sis = SbasSisError {
                id: row.id,
                sigma_flt_m,
                sigma_uire_m,
                sigma_air_m,
                sigma_tropo_m,
            };
            if sis.sigma_m().is_none() {
                return Err(SbasPlError::InvalidErrorModel);
            }
            rows.push(sis);
        }
        Ok(Self { rows })
    }

    /// Return the range-error row for one satellite.
    pub fn row_for(&self, id: GnssSatelliteId) -> Option<&SbasSisError> {
        self.rows.iter().find(|row| row.id == id)
    }
}

impl ProtectionModel for SbasErrorModel {
    fn sigma_int_m(&self, row: &AraimRow) -> Result<f64, AraimError> {
        self.row_for(row.id)
            .and_then(|sis| sis.sigma_m())
            .ok_or(AraimError::InvalidIsm)
    }

    fn sigma_acc_m(&self, row: &AraimRow) -> Result<f64, AraimError> {
        self.sigma_int_m(row)
    }
}

/// Airborne receiver and multipath contribution model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirborneModel {
    /// Receiver noise and code-carrier divergence sigma, meters.
    pub sigma_noise_divergence_m: f64,
}

impl AirborneModel {
    /// Construct an airborne model from a supplied receiver noise term.
    pub const fn new(sigma_noise_divergence_m: f64) -> Self {
        Self {
            sigma_noise_divergence_m,
        }
    }

    /// DO-229 AAD-A airborne model.
    pub const fn aad_a() -> Self {
        Self::new(0.36)
    }

    /// Airborne receiver, divergence, and multipath sigma at an elevation.
    pub fn sigma_air_m(self, elevation_rad: f64) -> Option<f64> {
        if !valid_nonnegative_finite(self.sigma_noise_divergence_m) {
            return None;
        }
        let sigma_mp_m = sigma_air_multipath_m(elevation_rad)?;
        let sigma_air_m = (self.sigma_noise_divergence_m * self.sigma_noise_divergence_m
            + sigma_mp_m * sigma_mp_m)
            .sqrt();
        sigma_air_m.is_finite().then_some(sigma_air_m)
    }
}

impl Default for AirborneModel {
    fn default() -> Self {
        Self::aad_a()
    }
}

/// DO-229 degradation terms, which the caller supplies.
///
/// They follow from the broadcast factors and the age of the corrections: `eps_fc_m`
/// from message type 7 (degradation factor and system latency), the other `eps` terms
/// from message type 10 (`eps_rrc_m` together with the degradation factor and time-out
/// interval of type 7), `delta_udre` from type 27 or 28, and `rss_udre` from type 10.
/// [`SbasErrorModel::from_store`] does not derive them from the store.
///
/// The names are those of DO-229: `delta_udre` is its factor of the UDRE sigma, and
/// `rss_udre` its flag `RSS_UDRE`. The fast and long-term sigma is
/// `delta_udre * sigma_udre + eps_fc_m + eps_rrc_m + eps_ltc_m + eps_er_m` with
/// `rss_udre` false, and the root sum square of the same five terms with it true.
///
/// [`DegradationParams::default`] is the case without degradation parameters, 8 m on the
/// UDRE sigma; [`DegradationParams::none`] states that every term is zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DegradationParams {
    /// Factor of the UDRE sigma from MT27 or MT28, 1 without either message.
    pub delta_udre: f64,
    /// Fast-correction degradation term, meters.
    pub eps_fc_m: f64,
    /// Range-rate-correction degradation term, meters.
    pub eps_rrc_m: f64,
    /// Long-term-correction degradation term, meters.
    pub eps_ltc_m: f64,
    /// En-route degradation term, meters.
    pub eps_er_m: f64,
    /// Ionospheric degradation term, meters. It is added to the GIVE sigma of each grid
    /// point before the interpolation and the obliquity factor, as DO-229 does with
    /// `RSS_iono` 0; with `RSS_iono` 1 the result is an upper bound.
    pub eps_iono_m: f64,
    /// True when the UDRE sigma and its degradation terms are combined by root sum
    /// square, false when they are added.
    pub rss_udre: bool,
}

impl DegradationParams {
    /// Degradation applied, with every term zero and `delta_udre` 1: the explicit statement
    /// that the caller knows the terms, and that they are zero.
    ///
    /// Without any knowledge of the terms take [`DegradationParams::default`], which adds
    /// 8 m.
    pub const fn none() -> Self {
        Self {
            delta_udre: 1.0,
            eps_fc_m: 0.0,
            eps_rrc_m: 0.0,
            eps_ltc_m: 0.0,
            eps_er_m: 0.0,
            eps_iono_m: 0.0,
            rss_udre: false,
        }
    }

    /// True when every supplied degradation term is finite and non-negative.
    pub fn is_valid(self) -> bool {
        valid_positive_finite(self.delta_udre)
            && valid_nonnegative_finite(self.eps_fc_m)
            && valid_nonnegative_finite(self.eps_rrc_m)
            && valid_nonnegative_finite(self.eps_ltc_m)
            && valid_nonnegative_finite(self.eps_er_m)
            && valid_nonnegative_finite(self.eps_iono_m)
    }
}

impl Default for DegradationParams {
    /// Degradation parameters not applied: 8 m are added to the UDRE sigma, as ICAO Annex 10
    /// (Volume I, Appendix B, 3.5.5.6.2) does for a receiver that applies the corrections
    /// without them. `eps_fc_m` is 8, the other terms are zero, `delta_udre` is 1 and
    /// `rss_udre` false.
    ///
    /// A caller who computes the terms sets all of them, `eps_fc_m` too. The 8 m stand in
    /// `eps_fc_m` and are used with `rss_udre` true as well, as one term of the root sum
    /// square, which the Annex does not provide for. If you set `rss_udre` or any term, start
    /// from [`DegradationParams::none`].
    fn default() -> Self {
        Self {
            eps_fc_m: DEGRADATION_NOT_APPLIED_M,
            ..Self::none()
        }
    }
}

/// Compute fast and long-term residual sigma from a UDREI and degradation terms, as
/// [`DegradationParams`] says.
pub fn sigma_flt_m_for_udrei(udrei: u8, degradation: &DegradationParams) -> Option<f64> {
    if !degradation.is_valid() {
        return None;
    }
    let udre_variance_m2 = udre_variance_m2_for_udrei(udrei)?;
    let sigma_udre_m = degradation.delta_udre * udre_variance_m2.sqrt();
    let sigma_flt_m = if degradation.rss_udre {
        root_sum_square([
            sigma_udre_m,
            degradation.eps_fc_m,
            degradation.eps_rrc_m,
            degradation.eps_ltc_m,
            degradation.eps_er_m,
        ])
    } else {
        sigma_udre_m
            + (degradation.eps_fc_m
                + degradation.eps_rrc_m
                + degradation.eps_ltc_m
                + degradation.eps_er_m)
    };
    sigma_flt_m.is_finite().then_some(sigma_flt_m)
}

/// Root sum square of non-negative terms, summed in their order. Where the square of the
/// largest term is near the ends of the range of binary64, the terms are scaled by a power
/// of two first.
fn root_sum_square(terms: [f64; 5]) -> f64 {
    let largest = terms.into_iter().fold(0.0, f64::max);
    let scale = if largest > 1.0e150 {
        f64::from_bits((1023 - 600) << 52)
    } else if largest < 1.0e-140 {
        f64::from_bits((1023 + 600) << 52)
    } else {
        1.0
    };
    let sum = terms.iter().fold(0.0, |sum, term| {
        let scaled = term * scale;
        sum + scaled * scaled
    });
    sum.sqrt() / scale
}

/// DO-229 tropospheric residual sigma at an elevation angle, meters.
///
/// The mapping function is stated for elevations of 5 degrees and more. A lower elevation
/// is not refused, but its sigma is outside the range of the model.
pub fn sigma_tropo_m(elevation_rad: f64) -> Option<f64> {
    if !elevation_rad.is_finite() {
        return None;
    }
    let sin_el = libm::sin(elevation_rad);
    let sigma_m = 0.12 * 1.001 / (0.002001 + sin_el * sin_el).sqrt();
    sigma_m.is_finite().then_some(sigma_m)
}

/// DO-229 SBAS obliquity factor at an elevation angle: a shell 350 km above a sphere of
/// 6378.1363 km, the factor [`SbasIonoGrid`](crate::sbas::SbasIonoGrid) applies for a
/// receiver of height zero.
pub fn sbas_obliquity_factor(elevation_rad: f64) -> Option<f64> {
    if !elevation_rad.is_finite() {
        return None;
    }
    let s = SBAS_EARTH_RADIUS_KM / (SBAS_EARTH_RADIUS_KM + SBAS_SHELL_HEIGHT_KM)
        * libm::cos(elevation_rad);
    let denominator = 1.0 - s * s;
    (denominator.is_finite() && denominator > 0.0).then_some(1.0 / libm::sqrt(denominator))
}

/// DO-229 airborne multipath sigma at an elevation angle, meters.
pub fn sigma_air_multipath_m(elevation_rad: f64) -> Option<f64> {
    if !elevation_rad.is_finite() {
        return None;
    }
    let elevation_deg = elevation_rad.to_degrees();
    let sigma_m = 0.13 + 0.53 * libm::exp(-elevation_deg / 10.0);
    sigma_m.is_finite().then_some(sigma_m)
}

fn pierce_point_for_row(geometry: &ProtectionGeometry, row: &AraimRow) -> Option<(f64, f64, f64)> {
    let azimuth_rad = azimuth_for_row(geometry, row)?;
    let ipp = pierce_point(
        geometry.receiver.lat_rad,
        geometry.receiver.lon_rad,
        azimuth_rad,
        row.elevation_rad,
        SBAS_EARTH_RADIUS_KM,
        SBAS_SHELL_HEIGHT_KM,
    );
    let mapping = sbas_obliquity_factor(row.elevation_rad)?;
    Some((
        ipp.phi_ipp_deg,
        normalize_lon_deg(ipp.lambda_ipp_deg),
        mapping,
    ))
}

fn azimuth_for_row(geometry: &ProtectionGeometry, row: &AraimRow) -> Option<f64> {
    let los = row.line_of_sight;
    if !los.e_x.is_finite() || !los.e_y.is_finite() || !los.e_z.is_finite() {
        return None;
    }
    let r = ecef_to_enu_rotation(geometry.receiver.lat_rad, geometry.receiver.lon_rad);
    let east = r[0][0] * los.e_x + r[0][1] * los.e_y + r[0][2] * los.e_z;
    let north = r[1][0] * los.e_x + r[1][1] * los.e_y + r[1][2] * los.e_z;
    let horizontal = libm::hypot(east, north);
    if !horizontal.is_finite() {
        return None;
    }
    if horizontal <= f64::EPSILON {
        Some(0.0)
    } else {
        Some(libm::atan2(east, north))
    }
}

fn valid_nonnegative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn valid_positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn normalize_lon_deg(lon_deg: f64) -> f64 {
    let mut lon_deg = without_whole_turns(lon_deg);
    while lon_deg < -180.0 {
        lon_deg += 360.0;
    }
    while lon_deg > 180.0 {
        lon_deg -= 360.0;
    }
    lon_deg
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::dop::LineOfSight;
    use crate::frame::Wgs84Geodetic;

    /// The corrections and the error model take one shell: for a receiver of height zero
    /// both give the same factor, 1.45203 at 0.7 rad.
    #[test]
    fn the_obliquity_factor_is_that_of_the_corrections() {
        let receiver = Wgs84Geodetic::new(0.8, 0.2, 0.0).expect("receiver");
        for step in 0..=157 {
            let elevation = f64::from(step) * 0.01;
            let (_, _, factor) =
                crate::sbas::store::rtklib_sbas_pierce_point(receiver, 1.0, elevation)
                    .expect("pierce point");
            let modeled = sbas_obliquity_factor(elevation).expect("factor");
            assert_eq!(modeled.to_bits(), factor.to_bits(), "{elevation}");
        }
        let factor = sbas_obliquity_factor(0.7).expect("factor");
        assert!((factor - 1.452_029_703_493_964).abs() < 1.0e-14);
    }

    #[test]
    fn longitude_reduction_keeps_the_bits_of_single_turns() {
        for index in -200_000..=200_000 {
            let lon_deg = f64::from(index) * 11.25;
            for lon_deg in [lon_deg.next_down(), lon_deg, lon_deg.next_up()] {
                let mut single = lon_deg;
                while single < -180.0 {
                    single += 360.0;
                }
                while single > 180.0 {
                    single -= 360.0;
                }
                assert_eq!(
                    normalize_lon_deg(lon_deg).to_bits(),
                    single.to_bits(),
                    "{lon_deg:e}"
                );
            }
        }
    }

    /// The remainders on division by 360 of the longitudes in degrees are 24, 176
    /// and 314.487827058183, with the sign of the longitude.
    #[test]
    fn pierce_points_of_receivers_many_turns_away_are_reduced() {
        let row = AraimRow {
            id: GnssSatelliteId::new(GnssSystem::Gps, 1).expect("satellite"),
            line_of_sight: LineOfSight::new(1.0, 0.0, 0.0),
            system: GnssSystem::Gps,
            elevation_rad: core::f64::consts::FRAC_PI_2,
        };
        let longitude = |lon_rad: f64| {
            let mut receiver = Wgs84Geodetic::new(0.0, 0.0, 0.0).expect("receiver");
            receiver.lon_rad = lon_rad;
            let geometry = ProtectionGeometry {
                rows: vec![row],
                receiver,
                clock_systems: vec![GnssSystem::Gps],
                ut1_degraded: None,
            };
            pierce_point_for_row(&geometry, &row)
                .expect("pierce point")
                .1
        };
        for (lon_rad, expected) in [
            (1.0e155, 24.0),
            (1.0e300, 176.0),
            (25_000.0, 314.487_827_058_183_03 - 360.0),
        ] {
            assert!(
                (longitude(lon_rad) - expected).abs() < 1.0e-9,
                "{lon_rad:e}"
            );
            assert!(
                (longitude(-lon_rad) + expected).abs() < 1.0e-9,
                "-{lon_rad:e}"
            );
        }
        assert!(longitude(1.0e307).is_nan());
    }
}
