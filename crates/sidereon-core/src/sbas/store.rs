use std::collections::{BTreeMap, BTreeSet};

use crate::astro::math::wide::{Real, Wide};
use crate::astro::time::model::GnssWeekTow;
use crate::constants::{F_L1_HZ, GPS_EPOCH_TO_J2000_S, SECONDS_PER_DAY};
use crate::error::{Error, Result};
use crate::frame::Wgs84Geodetic;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::staleness::StalenessPolicy;
use crate::tolerances::SBAS_IGP_COORD_EPS_DEG;

use super::grid_points::{self, GridPoint};
use super::message::{
    SbasGeoNav, SbasIgpMask, SbasIntegrity, SbasIonoDelays, SbasLongTermHalf, SbasLongTermRecord,
    SbasMessage, SbasMixedCorrections,
};
use super::point_index::{Place, PointIndex};

const FAST_PRC_SCALE_M: f64 = 0.125;
const IONO_DELAY_SCALE_M: f64 = 0.125;
/// The all-ones nine-bit IGP vertical delay, which DO-229 defines as "do not
/// use".
const IGP_DELAY_DO_NOT_USE: u16 = 511;
/// The GIVEI value DO-229 defines as "not monitored".
const GIVEI_NOT_MONITORED: u8 = 15;
const LONG_POS_SCALE_M: f64 = 0.125;
/// RTKLIB `decode_longcorr1` scales the long-term velocity deltas by `P2_11`.
const LONG_RATE_SCALE_M_S: f64 = 1.0 / 2048.0;
const LONG_AF0_SCALE_S: f64 = 1.0 / 2_147_483_648.0;
/// RTKLIB `P2_39`, the binary64 nearest its decimal literal 1.818989403545856e-12,
/// which is two units in the last place below 2^-39. RTKLIB `decode_longcorr1`
/// scales the long-term clock-drift delta by it.
const RTKLIB_P2_39: f64 = 1.818_989_403_545_856e-12;
const LONG_AF1_SCALE_S_S: f64 = RTKLIB_P2_39;
const GEO_XY_POS_SCALE_M: f64 = 0.08;
const GEO_Z_POS_SCALE_M: f64 = 0.4;
const GEO_XY_RATE_SCALE_M_S: f64 = 0.000625;
const GEO_Z_RATE_SCALE_M_S: f64 = 0.004;
const GEO_XY_ACCEL_SCALE_M_S2: f64 = 0.0000125;
const GEO_Z_ACCEL_SCALE_M_S2: f64 = 0.0000625;
const GEO_AF0_SCALE_S: f64 = 1.0 / 2_147_483_648.0;
/// RTKLIB `decode_sbstype9` scales the GEO clock drift by `P2_39 / 2`, exactly half
/// of [`RTKLIB_P2_39`].
const GEO_AF1_SCALE_S_S: f64 = RTKLIB_P2_39 / 2.0;
const GEO_DISABLED_TIMEOUT_S: f64 = 60.0;
/// Height of the SBAS ionospheric shell (km), of DO-229 and RTKLIB `sbsioncorr`.
pub(crate) const SBAS_SHELL_HEIGHT_KM: f64 = 350.0;
/// Radius of the Earth (km) under the SBAS ionospheric shell, of DO-229 and RTKLIB
/// `sbsioncorr`. The corrections and the range-error model both take it.
pub(crate) const SBAS_EARTH_RADIUS_KM: f64 = 6378.1363;
/// RTKLIB `D2R`, `PI / 180.0`.
const RTKLIB_D2R: f64 = core::f64::consts::PI / 180.0;
/// RTKLIB `R2D`, `180.0 / PI`.
const RTKLIB_R2D: f64 = 180.0 / core::f64::consts::PI;

/// DO-229 UDRE variance table, in square meters, for UDREI values 0 through 13.
pub const SBAS_UDRE_VARIANCE_M2: [f64; 14] = [
    0.0520, 0.0924, 0.1444, 0.2830, 0.4678, 0.8315, 1.2992, 1.8709, 2.5465, 3.3260, 5.1968,
    20.7870, 230.9661, 2078.695,
];

/// RTKLIB `sbsioncorr` factor (per second) on a grid point's GIVE variance times its
/// age.
const RTKLIB_IONO_VARIANCE_AGE_FACTOR_PER_S: f64 = 9e-8;

/// DO-229 GIVE variance table, in square meters, for GIVEI values 0 through 14.
pub const SBAS_GIVE_VARIANCE_M2: [f64; 15] = [
    0.0084, 0.0333, 0.0749, 0.1331, 0.2079, 0.2994, 0.4075, 0.5322, 0.6735, 0.8315, 1.1974, 1.8709,
    3.3260, 20.7870, 187.0826,
];

/// Return the DO-229 UDRE variance for one UDREI value.
pub fn udre_variance_m2_for_udrei(udrei: u8) -> Option<f64> {
    SBAS_UDRE_VARIANCE_M2.get(usize::from(udrei)).copied()
}

/// Return the DO-229 GIVE variance for one GIVEI value.
pub fn give_variance_m2_for_givei(givei: u8) -> Option<f64> {
    SBAS_GIVE_VARIANCE_M2.get(usize::from(givei)).copied()
}

#[derive(Clone, Debug, PartialEq)]
/// Fast SBAS range correction retained for one monitored satellite.
///
/// [`SbasCorrectionStore::ingest`] derives the rate term from consecutive
/// corrections. The corrected ephemeris adds the range correction to the
/// satellite clock as RTKLIB `sbssatcorr` adds it, `prc / c`, without the rate
/// term, which RTKLIB applies only when built with `RRCENA`.
pub struct SbasFastCorrection {
    /// Current fast range correction in meters, after the signed message value
    /// is multiplied by the 0.125-meter scale factor.
    pub prc_m: f64,
    /// Rate derived from consecutive same-issue range corrections, in meters per second.
    pub rrc_m_s: f64,
    /// Current four-bit fast-correction integrity index; values at or above 14 withdraw the satellite.
    ///
    /// A correction broadcast with 14 or 15 is stored like any other, as RTKLIB
    /// `decode_sbstype2` stores it. A message type 6 index of the same IODF
    /// replaces this value, and an index below 14 restores the satellite with
    /// this correction, as RTKLIB `decode_sbstype6` does.
    pub udrei: u8,
    /// Correction application epoch, including system latency, in seconds since J2000.
    pub t_of_j2000_s: f64,
    /// Fast-correction issue used for rate derivation and integrity matching.
    pub iodf: u8,
}

impl SbasFastCorrection {
    /// DO-229 UDRE variance, in square meters, for this fast correction.
    pub fn udre_variance_m2(&self) -> Option<f64> {
        udre_variance_m2_for_udrei(self.udrei)
    }
}

#[derive(Clone, Debug, PartialEq)]
/// Long-term SBAS correction retained for a GPS satellite.
///
/// The store uses `iode` to select the broadcast state and advances the
/// position and clock deltas from [`SbasLongTermCorrection::t0_j2000_s`].
pub struct SbasLongTermCorrection {
    /// Broadcast ephemeris issue selected before applying this correction.
    pub iode: u8,
    /// ECEF position delta in meters at [`SbasLongTermCorrection::t0_j2000_s`],
    /// from the signed record coordinates multiplied by 0.125.
    pub delta_ecef_m: [f64; 3],
    /// ECEF position-delta rate in meters per second, from signed record rates
    /// multiplied by 2^-11.
    pub delta_ecef_rate_m_s: [f64; 3],
    /// Clock offset delta at the reference epoch, in seconds, from the signed
    /// record value multiplied by 1/2^31.
    pub delta_af0_s: f64,
    /// Clock-drift delta, in seconds per second, from the signed record value
    /// multiplied by 2^-39 as RTKLIB `decode_longcorr1` writes it (`P2_39`, the
    /// binary64 nearest 1.818989403545856e-12, two units in the last place below
    /// 2^-39).
    pub delta_af1_s_s: f64,
    /// Reference epoch for the position and clock deltas, in seconds since J2000.
    pub t0_j2000_s: f64,
}

#[derive(Clone, Debug, PartialEq)]
/// One accepted SBAS ionospheric grid point.
///
/// [`SbasCorrectionStore::ingest`] obtains the coordinates from the DO-229
/// band table. Entries whose vertical delay is 511 or whose GIVEI is 15 are
/// not grid points; they are listed by [`SbasIonoGrid::unavailable_igps`].
pub struct SbasIgp {
    /// Grid latitude in degrees from the DO-229 band table, matched with the
    /// IGP coordinate tolerance during interpolation.
    pub lat_deg: f64,
    /// Grid longitude in degrees; lookup normalizes it to the [-180, 180] interval.
    pub lon_deg: f64,
    /// Vertical ionospheric delay in meters, from the message value multiplied
    /// by the 0.125-meter scale factor; interpolation uses this value.
    pub vertical_delay_m: f64,
    /// DO-229 GIVE variance in square meters, or None when no usable variance was supplied.
    pub give_variance_m2: Option<f64>,
    /// Epoch, seconds since J2000, of the message that gave the point its delay and
    /// GIVEI, which RTKLIB `decode_sbstype26` keeps as the point's `t0`.
    pub t0_j2000_s: f64,
}

/// Ionospheric slant-delay variance model for [`SbasIonoGrid::slant_variance_m2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SbasIonoVarianceModel {
    /// RTKLIB `sbsioncorr` age-scaled variance: multiplies each covering grid
    /// point's DO-229 GIVE variance by `9e-8 * |t - t0|`, maps by the squared
    /// obliquity factor, and scales to `frequency_hz` by `(f_L1 / f)⁴`.
    ///
    /// Known defect: RTCA DO-229D Appendix A §A.4.4.10.2 defines
    /// `σ²_UIRE = F_pp² · Σ W_k σ²_GIVE,k` directly without the `9e-8 · |t - t0|`
    /// multiplier (RTKLIB#370). That factor produces `0.0` m² at `t = t0` and
    /// `1.61676e-6` m² instead of `0.2994` m² after 60 s at zenith for GIVEI 5
    /// (more than five orders of magnitude too small), overweighting
    /// SBAS-corrected pseudoranges in SPP. For reproducing RTKLIB output.
    RtklibAgeScaled,
    /// RTCA DO-229D Appendix A §A.4.4.10.2 ionospheric variance:
    /// `σ²_UIRE = F_pp² · (f_L1 / f)⁴ · Σ W_k σ²_GIVE,k` using linear
    /// interpolation weights `W_k` over the covering grid points. Returns `None`
    /// if any covering grid point lacks a finite non-negative GIVE variance.
    /// The default.
    #[default]
    Do229,
}

#[derive(Clone, PartialEq, Default)]
/// IGP records from the ionospheric delay messages of each band's IGP mask.
///
/// Ingestion replaces an existing coordinate match or appends a new point, so
/// the returned slice preserves the grid's update order. A point that two bands
/// carry (the 65 and 75 degree rows and four of the 85 degree points of each
/// hemisphere, in bands 0 to 8 and again in band 9 or 10) is listed once, with
/// its latest entry from either band, and that entry is the one interpolation takes.
/// Each band's entry is kept, as RTKLIB `sbsupdatecorr` keeps one table per band.
///
/// A band takes the delay messages that carry the IODI of its latest mask, as
/// RTKLIB `decode_sbstype26` takes them, so bands can hold entries of different
/// IODIs. Each band keeps its entries by their index among the masked points, as
/// RTKLIB keeps its table, each with the point the band's mask placed at that
/// index when the entry's delay message arrived. An entry is read while the
/// band's latest mask places that same point at its index. A mask that places another point
/// at the index, or has fewer points than the index, sets the entry aside, and a
/// later mask that places its point at its index again brings it back, until a
/// delay message for that index replaces it. RTKLIB reads an entry whose index a
/// mask gives to another point at that point, with the delay, GIVE and epoch sent
/// for its own point; such an entry is not read here. A point listed with an
/// entry set aside is then listed with the latest entry another band reads for
/// it, if any, and a point whose entry comes back is listed with that entry when
/// it is the latest one read for the point.
pub struct SbasIonoGrid {
    igps: Vec<SbasIgp>,
    unavailable: Vec<SbasUnavailableIgp>,
    /// Each band's latest entry at each index among its masked points, ordered
    /// by band and then by index. Empty for a grid built by [`SbasIonoGrid::new`].
    band_entries: Vec<SbasBandIgp>,
    /// The points of each band's latest mask, sorted. Empty for a grid built by
    /// [`SbasIonoGrid::new`], whose listed points are its mask.
    band_masks: BTreeMap<u8, Vec<GridPoint>>,
    /// The place of each point in `igps` or `unavailable`.
    index: PointIndex,
    /// For a grid built by [`SbasIonoGrid::new`], whether a point is listed that only band
    /// 9 has, and whether one that only band 10 has.
    lists_polar_band: [bool; 2],
    /// Number of band entries written so far, which orders them by arrival.
    entries_written: u64,
    /// IODI of the latest ionospheric delay message the grid took entries from.
    /// On a grid whose bands share one IODI, that IODI; a band whose mask
    /// carries another IODI keeps its own entries.
    pub iodi: u8,
    /// Variance model applied by [`SbasIonoGrid::slant_variance_m2`].
    variance_model: SbasIonoVarianceModel,
}

/// The lists and settings of the grid, without the index and the flags that follow from
/// them.
impl core::fmt::Debug for SbasIonoGrid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SbasIonoGrid")
            .field("igps", &self.igps)
            .field("unavailable", &self.unavailable)
            .field("band_entries", &self.band_entries)
            .field("band_masks", &self.band_masks)
            .field("entries_written", &self.entries_written)
            .field("iodi", &self.iodi)
            .field("variance_model", &self.variance_model)
            .finish()
    }
}

/// One band's latest entry at one index among its masked points, RTKLIB's
/// `sbsion[band].igp[index]`.
#[derive(Clone, Debug, PartialEq)]
struct SbasBandIgp {
    band: u8,
    index: usize,
    /// Mask position of the point the band's mask placed at `index` when the
    /// entry's delay message arrived.
    position: usize,
    /// Whether the band's latest mask places that point at `index`.
    read: bool,
    /// Arrival order among the grid's band entries.
    written: u64,
    entry: SbasBandEntry,
}

/// A band entry: a grid point, or the raw values of an unusable one.
#[derive(Clone, Debug, PartialEq)]
enum SbasBandEntry {
    Usable(SbasIgp),
    Unavailable(SbasUnavailableIgp),
}

impl SbasBandEntry {
    fn location(&self) -> (f64, f64) {
        match self {
            Self::Usable(point) => (point.lat_deg, point.lon_deg),
            Self::Unavailable(point) => (point.lat_deg, point.lon_deg),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Why the latest ionospheric delay entry for a grid point makes it unusable.
pub enum SbasIgpUnavailableReason {
    /// The nine-bit vertical delay is 511, which DO-229 defines as "do not
    /// use". RTKLIB `decode_sbstype26` reads it as a zero delay instead.
    DoNotUse,
    /// The GIVEI is 15, which DO-229 defines as "not monitored".
    NotMonitored,
}

#[derive(Clone, Debug, PartialEq)]
/// A grid point whose latest delay entry makes it unusable, with the entry's
/// raw values.
pub struct SbasUnavailableIgp {
    /// Grid latitude in degrees from the DO-229 band table.
    pub lat_deg: f64,
    /// Grid longitude in degrees from the DO-229 band table.
    pub lon_deg: f64,
    /// The nine-bit vertical delay as broadcast.
    pub vertical_delay: u16,
    /// The four-bit GIVEI as broadcast.
    pub givei: u8,
    /// Why the point is unusable. A delay of 511 is reported as
    /// [`SbasIgpUnavailableReason::DoNotUse`] whatever its GIVEI.
    pub reason: SbasIgpUnavailableReason,
}

impl SbasIonoGrid {
    /// Construct an ionospheric grid from IGP records and the IODI value,
    /// with no unavailable points. For the interpolation the records are the
    /// points of the IGP mask. A grid made from the [`Self::igps`] of another one does not
    /// know that grid's points that are not monitored or "do not use", so it can give a
    /// delay and a variance where the other gives none. Of several records for one point
    /// the first is taken.
    pub fn new(igps: Vec<SbasIgp>, iodi: u8) -> Self {
        let index = PointIndex::of_usable(igps.iter().map(|p| grid_point(p.lat_deg, p.lon_deg)));
        let lists_polar_band =
            [false, true].map(|south| igps.iter().any(|p| only_in_polar_band(p, south)));
        Self {
            igps,
            unavailable: Vec::new(),
            band_entries: Vec::new(),
            band_masks: BTreeMap::new(),
            index,
            lists_polar_band,
            entries_written: 0,
            iodi,
            variance_model: SbasIonoVarianceModel::default(),
        }
    }

    /// The variance model used by [`Self::slant_variance_m2`].
    pub const fn variance_model(&self) -> SbasIonoVarianceModel {
        self.variance_model
    }

    /// Set the variance model used by [`Self::slant_variance_m2`].
    pub fn set_variance_model(&mut self, model: SbasIonoVarianceModel) {
        self.variance_model = model;
    }

    /// Return this grid configured to use `model` in [`Self::slant_variance_m2`].
    pub const fn with_variance_model(mut self, model: SbasIonoVarianceModel) -> Self {
        self.variance_model = model;
        self
    }

    /// Ionospheric grid points in storage order.
    pub fn igps(&self) -> &[SbasIgp] {
        &self.igps
    }

    /// Grid points whose latest delay entry makes them unusable, in update
    /// order. Interpolation never uses that entry; a later usable entry for the
    /// same point, from any band that carries it, moves it back to
    /// [`SbasIonoGrid::igps`].
    pub fn unavailable_igps(&self) -> &[SbasUnavailableIgp] {
        &self.unavailable
    }

    /// The slant ionospheric delay (m) at a receiver look direction, scaled to
    /// `frequency_hz` by `(f_L1 / f)²`: the vertical delays of the grid points that
    /// [`Self::variance_at_ipp`] selects for the pierce point, times their weights and the
    /// obliquity factor. The variances of this grid and the error model of the SBAS
    /// protection levels take the same points and weights.
    ///
    /// The pierce point is that of RTKLIB `ionppp` on a 350 km shell over a sphere of
    /// radius 6378.1363 km, raised by the receiver height. Where rounding carries the sine
    /// of its latitude, or of its longitude offset, past 1 in magnitude, RTKLIB takes a NaN
    /// arcsine; here it is held at 1, an offset of exactly 90 degrees, within the square
    /// root of twice the rounding of the exact offset.
    ///
    /// The grid points are those of ICAO Annex 10 and DO-229 and not always those of RTKLIB
    /// `sbsioncorr`, which takes cells of 10 by 10 degrees from 55 degrees of latitude on,
    /// interpolates over three points whatever makes the fourth one unusable, does not
    /// interpolate the points at 85 degrees to the longitudes of those at 75, and gives no
    /// delay beyond 85 degrees. It reads a point that two bands have from the lower band,
    /// where this grid takes the latest entry. Where both take the same points with the same
    /// entries up to 75 degrees, the delay is that of `sbsioncorr`.
    ///
    /// RTKLIB `sbsioncorr` returns zero for a receiver more than 100 m below the
    /// ellipsoid or a satellite at or below its horizon; the SPP model applies
    /// that gate itself. For a receiver at or above the 350 km shell, where the
    /// line of sight does not cross the shell ahead of the receiver, RTKLIB
    /// `ionppp` places the pierce point behind the receiver and `sbsioncorr` gives
    /// a delay; here there is none.
    ///
    /// `None` where [`Self::variance_at_ipp`] selects no points or refuses one that is
    /// not usable, for a receiver at or above the shell, for a frequency that is not
    /// positive and finite, or where the delay is beyond the range of binary64. A delay
    /// within it is given also where `(f_L1 / f)²` is beyond it.
    pub fn slant_delay_m(
        &self,
        receiver: Wgs84Geodetic,
        elevation_rad: f64,
        azimuth_rad: f64,
        frequency_hz: f64,
    ) -> Option<f64> {
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return None;
        }
        self.stencil(receiver, elevation_rad, azimuth_rad)?
            .delay_m(frequency_hz)
    }

    /// [`Self::slant_delay_m`] and [`Self::slant_variance_m2`], `None` where either is
    /// `None`. The grid points are selected once.
    pub(crate) fn slant_delay_and_variance(
        &self,
        receiver: Wgs84Geodetic,
        elevation_rad: f64,
        azimuth_rad: f64,
        frequency_hz: f64,
        t_j2000_s: f64,
    ) -> Option<(f64, f64)> {
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 || !t_j2000_s.is_finite() {
            return None;
        }
        let stencil = self.stencil(receiver, elevation_rad, azimuth_rad)?;
        let delay_m = stencil.delay_m(frequency_hz)?;
        let variance_m2 = stencil.variance_m2(frequency_hz, t_j2000_s, self.variance_model)?;
        Some((delay_m, variance_m2))
    }

    /// Variance (m²) of [`Self::slant_delay_m`] at a receiver look direction at
    /// `t_j2000_s`, using [`Self::variance_model`].
    ///
    /// By default ([`SbasIonoVarianceModel::Do229`]), this is
    /// [`Self::slant_variance_do229_m2`], which does not depend on the epoch.
    ///
    /// With [`SbasIonoVarianceModel::RtklibAgeScaled`] ([`Self::with_variance_model`])
    /// it is formed as RTKLIB `sbsioncorr` does: the sum, over the covering points, of each
    /// point's weight times its GIVE variance times `9e-8 |t - t0|`, its age from
    /// [`SbasIgp::t0_j2000_s`] in seconds, times the square of the obliquity
    /// factor, and scaled to `frequency_hz` by the square of the delay's
    /// `(f_L1 / f)²` scaling, as RTKLIB `rescode` scales it. A point without a
    /// GIVE variance contributes none.
    ///
    /// Known defect of that model: RTCA DO-229D Appendix A §A.4.4.10.2 has no
    /// `9e-8 |t - t0|` factor (RTKLIB#370). It yields `0.0` m² at `t = t0` and
    /// `1.61676e-6` m² instead of `0.2994` m² at `t0 + 60` s for GIVEI 5 at zenith
    /// (more than five orders of magnitude too small), overweighting
    /// SBAS-corrected pseudoranges in SPP.
    ///
    /// `None` where [`Self::slant_delay_m`] gives no delay, for an epoch that is
    /// not finite, where a covering point's variance is missing under
    /// [`SbasIonoVarianceModel::Do229`], or where the variance is beyond the range
    /// of binary64.
    pub fn slant_variance_m2(
        &self,
        receiver: Wgs84Geodetic,
        elevation_rad: f64,
        azimuth_rad: f64,
        frequency_hz: f64,
        t_j2000_s: f64,
    ) -> Option<f64> {
        self.slant_variance_m2_with_model(
            receiver,
            elevation_rad,
            azimuth_rad,
            frequency_hz,
            t_j2000_s,
            self.variance_model,
        )
    }

    /// Variance (m²) of [`Self::slant_delay_m`] under an explicit
    /// [`SbasIonoVarianceModel`].
    pub fn slant_variance_m2_with_model(
        &self,
        receiver: Wgs84Geodetic,
        elevation_rad: f64,
        azimuth_rad: f64,
        frequency_hz: f64,
        t_j2000_s: f64,
        model: SbasIonoVarianceModel,
    ) -> Option<f64> {
        if !t_j2000_s.is_finite() || !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return None;
        }
        self.stencil(receiver, elevation_rad, azimuth_rad)?
            .variance_m2(frequency_hz, t_j2000_s, model)
    }

    /// RTCA DO-229D Appendix A §A.4.4.10.2 slant ionospheric delay variance (m²):
    /// `F_pp² · (f_L1 / f)⁴ · Σ W_k σ²_GIVE,k`, using the covering points, linear
    /// weights `W_k`, and obliquity factor `F_pp` of [`Self::slant_delay_m`].
    ///
    /// Returns `None` where [`Self::slant_delay_m`] gives no delay, where any
    /// covering grid point has no finite non-negative GIVE variance, or where
    /// the variance is beyond the range of binary64.
    pub fn slant_variance_do229_m2(
        &self,
        receiver: Wgs84Geodetic,
        elevation_rad: f64,
        azimuth_rad: f64,
        frequency_hz: f64,
    ) -> Option<f64> {
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return None;
        }
        self.stencil(receiver, elevation_rad, azimuth_rad)?
            .do229_variance_m2(frequency_hz)
    }

    /// The grid points, their weights and the obliquity factor for a receiver look
    /// direction.
    fn stencil(
        &self,
        receiver: Wgs84Geodetic,
        elevation_rad: f64,
        azimuth_rad: f64,
    ) -> Option<SbasIonoStencil<'_>> {
        let (lat_deg, lon_deg, obliquity) =
            sbas_pierce_point_deg(receiver, azimuth_rad, elevation_rad)?;
        let CoveringPoints { points, weights } = self.covering_points(lat_deg, lon_deg)?;
        // The order in which RTKLIB `sbsioncorr` sums: south-west, north-west,
        // south-east, north-east.
        let order = [0, 2, 1, 3];
        Some(SbasIonoStencil {
            points: order.map(|corner| points[corner]),
            weights: order.map(|corner| weights[corner]),
            obliquity,
        })
    }

    /// Store `band`'s entry at `index` among its masked points, written for the
    /// point at mask position `position`, in place of the entry held there, as
    /// RTKLIB `decode_sbstype26` writes `igp[index]`, and list its point.
    fn set_band_entry(&mut self, band: u8, index: usize, position: usize, entry: SbasBandEntry) {
        let (lat_deg, lon_deg) = entry.location();
        self.list_point(lat_deg, lon_deg, Some(&entry));
        self.entries_written += 1;
        let entry = SbasBandIgp {
            band,
            index,
            position,
            read: true,
            written: self.entries_written,
            entry,
        };
        match self
            .band_entries
            .binary_search_by_key(&(band, index), |e| (e.band, e.index))
        {
            Ok(slot) => self.band_entries[slot] = entry,
            Err(slot) => self.band_entries.insert(slot, entry),
        }
    }

    /// The latest entry read for the point at `lat_deg`, `lon_deg` across
    /// bands.
    fn latest_read_entry(&self, lat_deg: f64, lon_deg: f64) -> Option<&SbasBandEntry> {
        self.band_entries
            .iter()
            .filter(|e| {
                let (lat, lon) = e.entry.location();
                e.read
                    && (lat - lat_deg).abs() < SBAS_IGP_COORD_EPS_DEG
                    && (normalize_lon(lon) - normalize_lon(lon_deg)).abs() < SBAS_IGP_COORD_EPS_DEG
            })
            .max_by_key(|e| e.written)
            .map(|e| &e.entry)
    }

    /// List the point at `lat_deg`, `lon_deg` with `entry`: a usable entry
    /// replaces the point in [`Self::igps`] or is appended there, an unusable one
    /// is appended to [`Self::unavailable_igps`], and `None` lists it in neither.
    fn list_point(&mut self, lat_deg: f64, lon_deg: f64, entry: Option<&SbasBandEntry>) {
        let Some(point) = grid_point(lat_deg, lon_deg) else {
            return;
        };
        let place = self.index.get(point);
        if let (Some(Place::Usable(at)), Some(SbasBandEntry::Usable(igp))) = (place, entry) {
            self.igps[at] = igp.clone();
            return;
        }
        match place {
            Some(Place::Usable(at)) => drop(self.igps.remove(at)),
            Some(Place::Unavailable(at)) => drop(self.unavailable.remove(at)),
            None => {}
        }
        self.index.remove(point);
        match entry {
            Some(SbasBandEntry::Usable(igp)) => {
                self.index.insert(point, Place::Usable(self.igps.len()));
                self.igps.push(igp.clone());
            }
            Some(SbasBandEntry::Unavailable(igp)) => {
                let place = Place::Unavailable(self.unavailable.len());
                self.index.insert(point, place);
                self.unavailable.push(igp.clone());
            }
            None => {}
        }
    }

    /// Read each entry of `band` whose point `positions`, the mask positions of
    /// the band's latest mask in index order, places at its index, and set the
    /// others aside. Each point whose latest entry read changes is listed with
    /// its new latest entry, or not at all.
    fn apply_band_mask(&mut self, band: u8, positions: &[usize]) {
        self.band_masks.insert(band, mask_points(band, positions));
        let changed: Vec<usize> = self
            .band_entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.band == band && e.read != (positions.get(e.index) == Some(&e.position))
            })
            .map(|(slot, _)| slot)
            .collect();
        let listed: Vec<((f64, f64), Option<SbasBandEntry>)> = changed
            .iter()
            .map(|&slot| {
                let (lat_deg, lon_deg) = self.band_entries[slot].entry.location();
                (
                    (lat_deg, lon_deg),
                    self.latest_read_entry(lat_deg, lon_deg).cloned(),
                )
            })
            .collect();
        for &slot in &changed {
            let entry = &mut self.band_entries[slot];
            entry.read = !entry.read;
        }
        for ((lat_deg, lon_deg), before) in listed {
            let after = self.latest_read_entry(lat_deg, lon_deg).cloned();
            if after != before {
                self.list_point(lat_deg, lon_deg, after.as_ref());
            }
        }
    }

    /// Variance (m²) of the vertical ionospheric delay at a pierce point, in degrees: the
    /// GIVE variances of the grid points that ICAO Annex 10 (Volume I, Appendix B,
    /// 3.5.5.5.4) and DO-229 select, times their interpolation weights.
    ///
    /// The points are selected from the IGP mask alone, the latest one of each band; for a
    /// grid built by [`Self::new`] the points of [`Self::igps`] are the mask:
    ///
    /// - Up to 60 degrees of latitude: a cell of 5 by 5 degrees, or three of its corners
    ///   whose triangle holds the pierce point, or else a cell of 10 by 10 degrees, or
    ///   three of its corners.
    /// - Up to 75 degrees: the same with cells of 5 degrees of latitude by 10 of longitude,
    ///   and then 10 by 10.
    /// - Up to 85 degrees: the two nearest points at 75 degrees and the two nearest at 85,
    ///   which are 30 degrees of longitude apart where band 9 or 10 is used, and else 90.
    ///   In a grid built by [`Self::new`] that band is used where a point is listed that
    ///   only it has.
    /// - Beyond: the four points at 85 N and 180 W, 90 W, 0 and 90 E, or at 85 S and 140 W,
    ///   50 W, 40 E and 130 E.
    ///
    /// Where one of four selected points is not monitored and the pierce point is not
    /// beyond 75 degrees, the other three are used if their triangle holds it.
    ///
    /// `None` where no points are selected, where a selected point is "do not use" (delay
    /// 511) or had no delay so far, where a selected point is not monitored and the other
    /// three cannot be used, or where a point that is used has no finite, non-negative GIVE
    /// variance.
    ///
    /// [`Self::slant_delay_m`] takes the same points and weights.
    ///
    /// One departure from ICAO Annex 10, 3.5.8.1.2.3, which allows a delay and GIVEI only
    /// while their IODI is that of the band's mask: under a new mask they stay in use for
    /// the point they were sent for, as [`SbasIonoGrid`] states, until a delay message
    /// replaces them.
    pub fn variance_at_ipp(&self, lat_deg: f64, lon_deg: f64) -> Option<f64> {
        self.degraded_variance_at_ipp(lat_deg, lon_deg, 0.0)
    }

    /// [`Self::variance_at_ipp`] with `eps_iono_m` added to the GIVE sigma of every
    /// selected point first.
    pub(crate) fn degraded_variance_at_ipp(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        eps_iono_m: f64,
    ) -> Option<f64> {
        let covering = self.covering_points(lat_deg, lon_deg)?;
        let mut variance_m2 = 0.0;
        for (point, weight) in covering.points.iter().zip(covering.weights) {
            let Some(point) = point else { continue };
            let give_variance_m2 = point
                .give_variance_m2
                .filter(|value| value.is_finite() && *value >= 0.0)?;
            variance_m2 += weight
                * if eps_iono_m == 0.0 {
                    give_variance_m2
                } else {
                    let sigma_m = give_variance_m2.sqrt() + eps_iono_m;
                    sigma_m * sigma_m
                };
        }
        variance_m2.is_finite().then_some(variance_m2)
    }

    /// The obliquity factor times the root of [`Self::degraded_variance_at_ipp`] at the
    /// pierce point of [`Self::slant_delay_m`].
    pub(crate) fn degraded_slant_sigma_m(
        &self,
        receiver: Wgs84Geodetic,
        elevation_rad: f64,
        azimuth_rad: f64,
        eps_iono_m: f64,
    ) -> Option<f64> {
        let (lat_deg, lon_deg, obliquity) =
            sbas_pierce_point_deg(receiver, azimuth_rad, elevation_rad)?;
        let variance_m2 = self.degraded_variance_at_ipp(lat_deg, lon_deg, eps_iono_m)?;
        Some(obliquity * variance_m2.sqrt())
    }

    /// The grid points that the IGP mask selects for a pierce point, with their weights.
    /// `None` without a selection, or where a selected point leaves no correction.
    fn covering_points(&self, lat_deg: f64, lon_deg: f64) -> Option<CoveringPoints<'_>> {
        if !(-90.0..=90.0).contains(&lat_deg) || !lon_deg.is_finite() {
            return None;
        }
        let mut selected = grid_points::select(
            lat_deg,
            grid_lon(lon_deg),
            |point| self.masks_point(point),
            self.uses_polar_band(lat_deg < 0.0),
        )?;
        let mut points = [None; 4];
        for (corner, entry) in points.iter_mut().enumerate() {
            let Some(point) = selected.points[corner] else {
                continue;
            };
            match self.index.get(point)? {
                Place::Usable(at) => *entry = Some(self.igps.get(at)?),
                Place::Unavailable(at) => {
                    if self.unavailable.get(at)?.reason != SbasIgpUnavailableReason::NotMonitored {
                        return None;
                    }
                    selected = selected.without(corner)?;
                }
            }
        }
        Some(CoveringPoints {
            points,
            weights: selected.weights,
        })
    }

    /// Whether the latest mask of a band holds `point`.
    fn masks_point(&self, point: GridPoint) -> bool {
        if self.band_masks.is_empty() {
            self.index.get(point).is_some()
        } else {
            self.band_masks
                .values()
                .any(|points| points.binary_search(&point).is_ok())
        }
    }

    /// Whether band 10 (`south`) or band 9 is used: its latest mask holds a point, or, for
    /// a grid built by [`Self::new`], a point is listed that only this band has.
    fn uses_polar_band(&self, south: bool) -> bool {
        if !self.band_masks.is_empty() {
            let band = if south { 10 } else { 9 };
            return self
                .band_masks
                .get(&band)
                .is_some_and(|points| !points.is_empty());
        }
        self.lists_polar_band[usize::from(south)]
    }
}

/// Whether `igp` is a point that band 10 (`south`) or band 9 has and bands 0 to 8 do not.
fn only_in_polar_band(igp: &SbasIgp, south: bool) -> bool {
    let (sign, first) = if south { (-1, 40) } else { (1, 0) };
    let on_row = |row: i32| (igp.lat_deg - f64::from(sign * row)).abs() < SBAS_IGP_COORD_EPS_DEG;
    let shared = |quarter: i32| {
        let point = (sign * 85, grid_points::wrapped(first + 90 * quarter));
        grid_point(igp.lat_deg, igp.lon_deg) == Some(point)
    };
    on_row(60) || on_row(70) || (on_row(85) && !(0..4).any(shared))
}

/// The point of whole degrees at a listed position, whole turns of longitude apart or not.
/// `None` where the position is on none.
fn grid_point(lat_deg: f64, lon_deg: f64) -> Option<GridPoint> {
    let lon_deg = grid_lon(lon_deg);
    let (lat, lon) = (libm::round(lat_deg), libm::round(lon_deg));
    ((lat_deg - lat).abs() < SBAS_IGP_COORD_EPS_DEG
        && (lon_deg - lon).abs() < SBAS_IGP_COORD_EPS_DEG)
        .then(|| (lat as i32, grid_points::wrapped(lon as i32)))
}

#[derive(Clone, Debug, PartialEq)]
/// Propagated-state parameters decoded from an SBAS GEO navigation message.
///
/// The state is expressed in ECEF meters and seconds relative to its J2000
/// reference epoch; [`SbasGeoState::state_at`] applies the stored rates.
pub struct SbasGeoState {
    /// GEO ECEF position at [`SbasGeoState::t0_j2000_s`], in meters, after X/Y
    /// message values are scaled by 0.08 and Z by 0.4.
    pub position_ecef_m: [f64; 3],
    /// GEO ECEF velocity at the reference epoch, in meters per second, after
    /// X/Y message rates are scaled by 0.000625 and Z by 0.004.
    pub velocity_ecef_m_s: [f64; 3],
    /// GEO ECEF acceleration, in meters per second squared, after X/Y message
    /// accelerations are scaled by 0.0000125 and Z by 0.0000625.
    pub acceleration_ecef_m_s2: [f64; 3],
    /// GEO clock offset at the reference epoch, in seconds, after the message
    /// value is scaled by 1/2^31.
    pub clock_offset_s: f64,
    /// GEO clock drift, in seconds per second, after the message value is
    /// scaled by 2^-40 as RTKLIB `decode_sbstype9` writes it (`P2_39 / 2`, two
    /// units in the last place below 2^-40).
    pub clock_drift_s_s: f64,
    /// Reference epoch for position and clock propagation, in seconds since J2000.
    pub t0_j2000_s: f64,
    /// URA index from the message, which RTKLIB `decode_sbstype9` keeps as the GEO
    /// ephemeris `sva`.
    pub ura_index: u8,
}

impl SbasGeoState {
    /// Propagate the ECEF position and clock to a J2000-seconds epoch.
    ///
    /// Position uses the stored velocity and half the stored acceleration times
    /// elapsed time squared; clock uses offset plus drift times elapsed time.
    pub fn state_at(&self, t_j2000_s: f64) -> ([f64; 3], f64) {
        self.state_after(t_j2000_s - self.t0_j2000_s)
    }

    /// Propagate from the stored reference epoch using the exact epoch difference.
    pub fn state_at_exact_epoch(
        &self,
        epoch: crate::astro::time::ExactEpoch,
    ) -> Option<([f64; 3], f64)> {
        self.state_at_epoch_query(&epoch.query())
    }

    /// Propagate from the stored binary reference epoch to an exact epoch query.
    pub fn state_at_epoch_query(
        &self,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Option<([f64; 3], f64)> {
        let reference = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(self.t0_j2000_s)?;
        Some(self.state_after(epoch.seconds_since_query(&reference)))
    }

    /// Propagate the ECEF position and clock `dt` seconds from the reference epoch.
    pub(crate) fn state_after(&self, dt: f64) -> ([f64; 3], f64) {
        let dt2 = dt * dt;
        let position = [
            self.position_ecef_m[0]
                + self.velocity_ecef_m_s[0] * dt
                + 0.5 * self.acceleration_ecef_m_s2[0] * dt2,
            self.position_ecef_m[1]
                + self.velocity_ecef_m_s[1] * dt
                + 0.5 * self.acceleration_ecef_m_s2[1] * dt2,
            self.position_ecef_m[2]
                + self.velocity_ecef_m_s[2] * dt
                + 0.5 * self.acceleration_ecef_m_s2[2] * dt2,
        ];
        let clock = self.clock_offset_s + self.clock_drift_s_s * dt;
        (position, clock)
    }
}

#[derive(Debug, Clone)]
/// In-memory SBAS correction state partitioned by source GEO.
///
/// The store retains the latest masks, corrections, navigation, ionospheric
/// data, withdrawal state, and policies used by the corrected-source lookups.
pub struct SbasCorrectionStore {
    partitions: BTreeMap<GnssSatelliteId, GeoPartition>,
    policy: StalenessPolicy,
    /// Whether fast and long-term corrections expire at RTKLIB's ages rather than
    /// under `policy`; set until [`SbasCorrectionStore::with_policy`] replaces the
    /// policy.
    rtklib_correction_ages: bool,
    allow_partial: bool,
}

/// RTKLIB `MAXSBSAGEF`: a fast correction is not used more than this many seconds
/// from its message, its age counted with the system latency added.
const RTKLIB_FAST_MAX_AGE_S: f64 = 30.0;
/// RTKLIB `MAXSBSAGEL`: a long-term correction is not used more than this many
/// seconds from its reference epoch.
const RTKLIB_LONG_TERM_MAX_AGE_S: f64 = 1800.0;

impl Default for SbasCorrectionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SbasCorrectionStore {
    /// Create an empty correction store.
    ///
    /// The initial freshness cap is 360 seconds for ionospheric grids and GEO
    /// navigation. Until [`SbasCorrectionStore::with_policy`] replaces it, fast and
    /// long-term corrections expire as RTKLIB `sbsfastcorr` and `sbslongcorr`
    /// expire them: a fast correction more than 30 s from its message, the age
    /// counted with the message type 7 system latency added, and a long-term
    /// correction more than 1800 s from its reference epoch. Those ages apply to
    /// the corrected ephemeris; `SbasErrorModel::from_store` keeps fast corrections
    /// to the policy. Partial corrections are disabled until
    /// [`SbasCorrectionStore::allow_partial`] is enabled.
    pub fn new() -> Self {
        Self {
            partitions: BTreeMap::new(),
            policy: StalenessPolicy::seconds(360.0),
            rtklib_correction_ages: true,
            allow_partial: false,
        }
    }

    /// Ingest one decoded [`SbasMessage`] for a source GEO at a GNSS epoch.
    ///
    /// A non-SBAS `geo` returns [`Error::InvalidInput`]. A message the wire
    /// form cannot carry as held returns [`Error::SbasEncode`] and changes
    /// nothing: ingest applies [`SbasMessage::validate`], the validation the
    /// encoder applies, so a hand-built message cannot address a mask block
    /// no message type names, supply a long-term half with a record count its
    /// velocity code does not carry, or give a non-velocity record a rate,
    /// clock drift or time of day that no message could deliver. The decoder
    /// only produces messages that pass. Supported messages update their
    /// corresponding masks, corrections, navigation, ionosphere, disable
    /// interval, or withdrawal state; unsupported variants are ignored.
    ///
    /// A PRN mask becomes the active mask, and the corrections already held stay
    /// with the satellites they were sent for. While it is active, the corrected
    /// ephemeris and the protection-level error model take no fast or long-term
    /// correction for a satellite it does not list, as RTKLIB `sbsfastcorr` and
    /// `sbslongcorr` find none, and such a satellite is not withdrawn. A satellite
    /// it lists keeps its own fast correction, type 6 index, type 7 degradation
    /// indicator and long-term correction until messages under the new IODP
    /// replace them. Where the new mask moves a satellite to another slot this
    /// departs from RTKLIB, which is defective there: it keeps corrections by
    /// slot, so until messages under the new IODP arrive it applies the fast
    /// correction, degradation indicator and long-term correction (with its
    /// IODE) that the slot held for another satellite to the one the mask moved
    /// there.
    pub fn ingest(
        &mut self,
        message: &SbasMessage,
        geo: GnssSatelliteId,
        epoch: GnssWeekTow,
    ) -> Result<()> {
        if geo.system != GnssSystem::Sbas {
            return Err(Error::InvalidInput(
                "SBAS source GEO must be an SBAS id".to_string(),
            ));
        }
        message.validate()?;
        let epoch_j2000_s = epoch_to_j2000_s(epoch);
        let partition = self.partitions.entry(geo).or_default();
        partition.last_update_j2000_s = epoch_j2000_s;
        match message {
            SbasMessage::DoNotUse(_) => {
                partition.disabled_until_j2000_s = Some(epoch_j2000_s + GEO_DISABLED_TIMEOUT_S);
            }
            SbasMessage::PrnMask(mask) => {
                // Corrections stay keyed by satellite. While this mask is
                // active, `GeoPartition::lists` withholds those of a satellite
                // it leaves out.
                partition.active_iodp = Some(mask.iodp);
                partition
                    .masks
                    .insert(mask.iodp, resolve_prn_mask(&mask.mask));
            }
            SbasMessage::FastCorrections(fast) => {
                ingest_fast(
                    partition,
                    fast.message_type,
                    fast.iodf,
                    fast.iodp,
                    &fast.prc,
                    &fast.udrei,
                    epoch_j2000_s,
                );
            }
            SbasMessage::Integrity(integrity) => {
                ingest_integrity(partition, integrity);
            }
            SbasMessage::FastDegradation(degradation) => {
                if Some(degradation.iodp) == partition.active_iodp {
                    partition.system_latency_s = f64::from(degradation.system_latency_s);
                    ingest_degradation_factors(partition, degradation.iodp, &degradation.ai);
                }
            }
            SbasMessage::GeoNav(geo_nav) => {
                partition.geo_nav = Some(Timed {
                    value: geo_state_from_message(geo_nav, epoch),
                    epoch_j2000_s,
                });
            }
            SbasMessage::IgpMask(mask) => {
                ingest_igp_mask(partition, mask);
            }
            SbasMessage::IonoDelays(delays) => {
                ingest_iono(partition, delays, epoch_j2000_s);
            }
            SbasMessage::MixedCorrections(mixed) => {
                ingest_mixed(partition, mixed, epoch, epoch_j2000_s);
            }
            SbasMessage::LongTermCorrections(long) => {
                for half in &long.halves {
                    ingest_long_half(partition, half, epoch, epoch_j2000_s);
                }
            }
            SbasMessage::NetworkTime(_)
            | SbasMessage::GeoAlmanac(_)
            | SbasMessage::Unsupported(_) => {}
        }
        Ok(())
    }

    /// List source GEOs eligible for corrected-ephemeris selection at an epoch.
    ///
    /// A GEO must be enabled, have an active PRN mask, and contain fast
    /// corrections, an ionospheric grid, or GEO navigation. Results are ordered
    /// by newest partition update first.
    pub fn ready_geos(&self, t_j2000_s: f64) -> Vec<GnssSatelliteId> {
        let mut geos: Vec<(GnssSatelliteId, f64)> = self
            .partitions
            .iter()
            .filter(|(_, p)| !p.is_disabled(t_j2000_s))
            .filter(|(_, p)| p.active_iodp.is_some())
            .filter(|(_, p)| p.iono_grid.is_some() || p.geo_nav.is_some() || !p.fast.is_empty())
            .map(|(&geo, p)| (geo, p.last_update_j2000_s))
            .collect();
        geos.sort_by(|a, b| f64_total_cmp(&b.1, &a.1));
        geos.into_iter().map(|(geo, _)| geo).collect()
    }

    /// Return the latest stored fast correction for a source GEO and satellite.
    ///
    /// `None` means that the partition or satellite has no fast correction; this
    /// public getter applies neither the internal freshness check nor the active
    /// PRN mask, so it still returns the correction of a satellite a later mask
    /// leaves out, which the corrected ephemeris does not use.
    pub fn fast(&self, geo: GnssSatelliteId, sat: GnssSatelliteId) -> Option<&SbasFastCorrection> {
        self.partitions.get(&geo)?.fast.get(&sat).map(|t| &t.value)
    }

    /// Count the corrections a source GEO addressed to active PRN-mask bits that
    /// name no satellite held here, per 1-based PRN mask number.
    ///
    /// Such a bit - a future-GNSS or unassigned mask number - keeps its place
    /// among the active bits, so the corrections after it still reach their own
    /// satellites. The corrections addressed to it are applied to no satellite
    /// and are counted here instead of being dropped silently. `None` means the
    /// GEO has no partition.
    pub fn unassigned_mask_corrections(&self, geo: GnssSatelliteId) -> Option<&BTreeMap<u8, u64>> {
        self.partitions
            .get(&geo)
            .map(|partition| &partition.unassigned_corrections)
    }

    /// Return the latest stored long-term correction for a source GEO and satellite.
    ///
    /// `None` means that no correction is stored for the pair; this public
    /// getter applies neither the internal freshness check nor the active PRN
    /// mask, so it still returns the correction of a satellite a later mask
    /// leaves out, which the corrected ephemeris does not use.
    pub fn long_term(
        &self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
    ) -> Option<&SbasLongTermCorrection> {
        self.partitions
            .get(&geo)?
            .long_term
            .get(&sat)
            .map(|t| &t.value)
    }

    /// Return the stored ionospheric grid unless the GEO is currently disabled.
    ///
    /// The disable check evaluates the partition's latest ingested epoch, so a
    /// grid is hidden immediately after a `DoNotUse` message.
    pub fn iono_grid(&self, geo: GnssSatelliteId) -> Option<&SbasIonoGrid> {
        let partition = self.partitions.get(&geo)?;
        if partition.is_disabled(partition.last_update_j2000_s) {
            return None;
        }
        partition.iono_grid.as_ref().map(|t| &t.value)
    }

    /// Whether the store holds an ionospheric grid of `geo` that a solve at `t_j2000_s`,
    /// seconds since J2000 in GPS time, can use.
    ///
    /// The GEO is not disabled at that time, its latest ionospheric delay message is
    /// within the freshness policy, 360 seconds unless [`Self::with_policy`] sets
    /// another, and the grid has at least one usable point. Whether the points cover a
    /// satellite depends on its line of sight.
    pub fn has_usable_iono_grid(&self, geo: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.usable_iono_grid(geo, t_j2000_s).is_some()
    }

    /// The grid [`Self::has_usable_iono_grid`] answers for.
    pub(crate) fn usable_iono_grid(
        &self,
        geo: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&SbasIonoGrid> {
        self.fresh_iono_grid(geo, t_j2000_s)
            .filter(|grid| !grid.igps().is_empty())
    }

    /// Return the latest stored GEO navigation state for a source GEO.
    ///
    /// `None` means that no GEO navigation message has been ingested; this
    /// public getter does not apply freshness filtering.
    pub fn geo_nav(&self, geo: GnssSatelliteId) -> Option<&SbasGeoState> {
        self.partitions
            .get(&geo)?
            .geo_nav
            .as_ref()
            .map(|t| &t.value)
    }

    /// Replace the freshness policy used by internal correction lookups.
    ///
    /// A source is accepted when the absolute query/source epoch difference is
    /// no greater than the policy's `max_staleness_s` value. The policy then also
    /// governs fast and long-term corrections, in place of the RTKLIB ages
    /// [`SbasCorrectionStore::new`] starts with.
    pub fn with_policy(mut self, policy: StalenessPolicy) -> Self {
        self.policy = policy;
        self.rtklib_correction_ages = false;
        self
    }

    /// Set whether corrected ephemeris may use only one available correction.
    ///
    /// When enabled, the corrected source may use a fast-only or long-term-only
    /// correction; the default is disabled.
    pub fn allow_partial(mut self, yes: bool) -> Self {
        self.allow_partial = yes;
        self
    }

    pub(crate) fn fresh_fast(
        &self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&SbasFastCorrection> {
        let p = self.partitions.get(&geo)?;
        let timed = p.listed_fast(sat)?;
        let fresh = if self.rtklib_correction_ages {
            let message_epoch_j2000_s = *p.fast_message_epoch_j2000_s.get(&sat)?;
            (t_j2000_s - message_epoch_j2000_s + p.system_latency_s).abs() <= RTKLIB_FAST_MAX_AGE_S
        } else {
            self.fresh(timed.epoch_j2000_s, t_j2000_s)
        };
        fresh.then_some(&timed.value)
    }

    /// The fast correction for `sat` that the store's staleness policy accepts at
    /// `t_j2000_s`, whatever the RTKLIB ages: the policy's limit from the
    /// correction epoch, the system latency included. The protection-level error
    /// model follows DO-229 rather than RTKLIB and keeps to the policy.
    pub(crate) fn fast_within_policy(
        &self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&SbasFastCorrection> {
        let timed = self.partitions.get(&geo)?.listed_fast(sat)?;
        self.fresh(timed.epoch_j2000_s, t_j2000_s)
            .then_some(&timed.value)
    }

    pub(crate) fn fresh_fast_at_epoch_query(
        &self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Option<&SbasFastCorrection> {
        let p = self.partitions.get(&geo)?;
        let timed = p.listed_fast(sat)?;
        let fresh = if self.rtklib_correction_ages {
            let message_epoch = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(
                *p.fast_message_epoch_j2000_s.get(&sat)?,
            )?;
            (epoch.seconds_since_query(&message_epoch) + p.system_latency_s).abs()
                <= RTKLIB_FAST_MAX_AGE_S
        } else {
            self.fresh_at_epoch_query(timed.epoch_j2000_s, epoch)
        };
        fresh.then_some(&timed.value)
    }

    /// Variance (m²) of the fresh fast correction for `sat` at `t_j2000_s`, as RTKLIB
    /// `sbsfastcorr` states it: `varfcorr` of the UDREI (the DO-229 UDRE variance) plus
    /// the degradation `degfcorr(ai) t² / 2`, with `t` the time since the correction's
    /// message plus the system latency and `ai` the message type 7 degradation indicator
    /// of the satellite's mask slot. Without a type 7 indicator `ai` is 0, which
    /// `degfcorr` reads as the largest factor, 0.0058 m/s², as RTKLIB does. `None`
    /// without a fresh fast correction.
    pub(crate) fn fast_correction_variance_m2(
        &self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<f64> {
        let fast = self.fresh_fast(geo, sat, t_j2000_s)?;
        let p = self.partitions.get(&geo)?;
        let message_epoch_j2000_s = p
            .fast_message_epoch_j2000_s
            .get(&sat)
            .copied()
            .unwrap_or(fast.t_of_j2000_s - p.system_latency_s);
        let t = t_j2000_s - message_epoch_j2000_s + p.system_latency_s;
        let ai = p.fast_degradation_ai.get(&sat).copied().unwrap_or(0);
        let udre_variance_m2 = udre_variance_m2_for_udrei(fast.udrei).unwrap_or(0.0);
        Some(udre_variance_m2 + fast_degradation_factor(ai) * t * t / 2.0)
    }

    pub(crate) fn fast_correction_variance_at_epoch_query(
        &self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Option<f64> {
        let fast = self.fresh_fast_at_epoch_query(geo, sat, epoch)?;
        let partition = self.partitions.get(&geo)?;
        let message_epoch_j2000_s = partition
            .fast_message_epoch_j2000_s
            .get(&sat)
            .copied()
            .unwrap_or(fast.t_of_j2000_s - partition.system_latency_s);
        let message_epoch =
            crate::astro::time::ExactEpoch::from_binary_j2000_seconds(message_epoch_j2000_s)?;
        let elapsed_s = epoch.seconds_since_query(&message_epoch) + partition.system_latency_s;
        let ai = partition
            .fast_degradation_ai
            .get(&sat)
            .copied()
            .unwrap_or(0);
        let udre_variance_m2 = udre_variance_m2_for_udrei(fast.udrei).unwrap_or(0.0);
        Some(udre_variance_m2 + fast_degradation_factor(ai) * elapsed_s * elapsed_s / 2.0)
    }

    pub(crate) fn fresh_long_term(
        &self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&SbasLongTermCorrection> {
        let p = self.partitions.get(&geo)?;
        let timed = p.listed_long_term(sat)?;
        let fresh = if self.rtklib_correction_ages {
            (t_j2000_s - timed.value.t0_j2000_s).abs() <= RTKLIB_LONG_TERM_MAX_AGE_S
        } else {
            self.fresh(timed.epoch_j2000_s, t_j2000_s)
        };
        fresh.then_some(&timed.value)
    }

    pub(crate) fn fresh_long_term_at_epoch_query(
        &self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Option<&SbasLongTermCorrection> {
        let timed = self.partitions.get(&geo)?.listed_long_term(sat)?;
        let fresh = if self.rtklib_correction_ages {
            let reference =
                crate::astro::time::ExactEpoch::from_binary_j2000_seconds(timed.value.t0_j2000_s)?;
            epoch.seconds_since_query(&reference).abs() <= RTKLIB_LONG_TERM_MAX_AGE_S
        } else {
            self.fresh_at_epoch_query(timed.epoch_j2000_s, epoch)
        };
        fresh.then_some(&timed.value)
    }

    pub(crate) fn fresh_iono_grid(
        &self,
        geo: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&SbasIonoGrid> {
        let p = self.partitions.get(&geo)?;
        let timed = p.iono_grid.as_ref()?;
        (!p.is_disabled(t_j2000_s) && self.fresh(timed.epoch_j2000_s, t_j2000_s))
            .then_some(&timed.value)
    }

    pub(crate) fn fresh_geo_nav(
        &self,
        geo: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&SbasGeoState> {
        let timed = self.partitions.get(&geo)?.geo_nav.as_ref()?;
        self.fresh(timed.epoch_j2000_s, t_j2000_s)
            .then_some(&timed.value)
    }

    pub(crate) fn fresh_geo_nav_at_epoch_query(
        &self,
        geo: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Option<&SbasGeoState> {
        let timed = self.partitions.get(&geo)?.geo_nav.as_ref()?;
        self.fresh_at_epoch_query(timed.epoch_j2000_s, epoch)
            .then_some(&timed.value)
    }

    pub(crate) fn is_disabled(&self, geo: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.partitions
            .get(&geo)
            .is_some_and(|p| p.is_disabled(t_j2000_s))
    }

    pub(crate) fn is_disabled_at_epoch_query(
        &self,
        geo: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> bool {
        let Some(deadline) = self
            .partitions
            .get(&geo)
            .and_then(|partition| partition.disabled_until_j2000_s)
        else {
            return false;
        };
        let Some(deadline) = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(deadline)
        else {
            return false;
        };
        matches!(
            epoch.compare_interval_query(&deadline, 0.0),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        )
    }

    /// Whether the latest UDREI of `sat`'s fast correction, 14 ("not monitored")
    /// or 15 ("do not use"), withdraws it. A satellite the active PRN mask does not
    /// list has no fast correction to withdraw it, as RTKLIB `sbsfastcorr` finds
    /// no slot for it.
    pub(crate) fn is_withdrawn(&self, geo: GnssSatelliteId, sat: GnssSatelliteId) -> bool {
        self.partitions
            .get(&geo)
            .is_some_and(|p| p.lists(sat) && p.withdrawn.contains(&sat))
    }

    pub(crate) fn allow_partial_corrections(&self) -> bool {
        self.allow_partial
    }

    #[cfg(test)]
    pub(crate) fn insert_long_term_for_test(
        &mut self,
        geo: GnssSatelliteId,
        sat: GnssSatelliteId,
        correction: SbasLongTermCorrection,
        epoch_j2000_s: f64,
    ) {
        self.partitions.entry(geo).or_default().long_term.insert(
            sat,
            Timed {
                value: correction,
                epoch_j2000_s,
            },
        );
    }

    fn fresh(&self, source_j2000_s: f64, t_j2000_s: f64) -> bool {
        (t_j2000_s - source_j2000_s).abs() <= self.policy.max_staleness_s
    }

    fn fresh_at_epoch_query(
        &self,
        source_j2000_s: f64,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> bool {
        let Some(source) =
            crate::astro::time::ExactEpoch::from_binary_j2000_seconds(source_j2000_s)
        else {
            return false;
        };
        let interval_s = self.policy.max_staleness_s;
        matches!(
            epoch.compare_interval_query(&source, interval_s),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        ) && matches!(
            source.compare_interval_query(epoch, interval_s),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        )
    }
}

#[derive(Debug, Clone, Default)]
struct GeoPartition {
    active_iodp: Option<u8>,
    masks: BTreeMap<u8, Vec<MaskSlot>>,
    /// Corrections addressed to a mask slot that names no satellite held here,
    /// counted per 1-based PRN mask number.
    unassigned_corrections: BTreeMap<u8, u64>,
    fast: BTreeMap<GnssSatelliteId, Timed<SbasFastCorrection>>,
    previous_fast: BTreeMap<GnssSatelliteId, SbasFastCorrection>,
    long_term: BTreeMap<GnssSatelliteId, Timed<SbasLongTermCorrection>>,
    /// Each band's latest IGP mask.
    igp_masks: BTreeMap<u8, SbasIgpMask>,
    iono_grid: Option<Timed<SbasIonoGrid>>,
    geo_nav: Option<Timed<SbasGeoState>>,
    withdrawn: BTreeSet<GnssSatelliteId>,
    /// Epoch of the message each satellite's current fast correction came in.
    fast_message_epoch_j2000_s: BTreeMap<GnssSatelliteId, f64>,
    /// Message type 7 fast-correction degradation indicator of each satellite.
    fast_degradation_ai: BTreeMap<GnssSatelliteId, u8>,
    system_latency_s: f64,
    disabled_until_j2000_s: Option<f64>,
    last_update_j2000_s: f64,
}

impl GeoPartition {
    fn is_disabled(&self, t_j2000_s: f64) -> bool {
        self.disabled_until_j2000_s
            .is_some_and(|until| t_j2000_s <= until)
    }

    /// Whether the active PRN mask lists `sat`. RTKLIB `sbsfastcorr` and
    /// `sbslongcorr` look for the satellite among the slots of the latest mask
    /// only, so a satellite that mask leaves out has no fast or long-term
    /// correction, whatever corrections an earlier mask's slots carried for it.
    /// Before any PRN mask is ingested, no mask restricts the satellites.
    fn lists(&self, sat: GnssSatelliteId) -> bool {
        match self.active_iodp.and_then(|iodp| self.masks.get(&iodp)) {
            Some(mask) => mask.contains(&MaskSlot::Satellite(sat)),
            None => self.active_iodp.is_none(),
        }
    }

    /// `sat`'s stored fast correction while the active PRN mask lists it.
    fn listed_fast(&self, sat: GnssSatelliteId) -> Option<&Timed<SbasFastCorrection>> {
        self.lists(sat).then(|| self.fast.get(&sat)).flatten()
    }

    /// `sat`'s stored long-term correction while the active PRN mask lists it.
    fn listed_long_term(&self, sat: GnssSatelliteId) -> Option<&Timed<SbasLongTermCorrection>> {
        self.lists(sat).then(|| self.long_term.get(&sat)).flatten()
    }
}

#[derive(Debug, Clone)]
struct Timed<T> {
    value: T,
    epoch_j2000_s: f64,
}

fn ingest_fast(
    partition: &mut GeoPartition,
    message_type: u8,
    iodf: u8,
    iodp: u8,
    prc: &[i16],
    udrei: &[u8],
    epoch_j2000_s: f64,
) {
    if Some(iodp) != partition.active_iodp {
        return;
    }
    // `ingest` validates the message type, 2 through 5, before this point.
    let start = usize::from(message_type.saturating_sub(2)) * 13;
    for (i, (&prc_raw, &udrei)) in prc.iter().zip(udrei.iter()).enumerate() {
        let Some(sat) = monitored_sat(partition, iodp, start + i) else {
            continue;
        };
        // A correction with UDREI 14 or 15 is kept with its range correction,
        // epoch and IODF, as RTKLIB `decode_sbstype2` keeps it, so a type 6
        // index of the same IODF can restore the satellite.
        let t_of_j2000_s = epoch_j2000_s + partition.system_latency_s;
        let prc_m = f64::from(prc_raw) * FAST_PRC_SCALE_M;
        let rrc_m_s = partition
            .previous_fast
            .get(&sat)
            .filter(|prev| prev.iodf == iodf)
            .and_then(|prev| {
                let dt = t_of_j2000_s - prev.t_of_j2000_s;
                (dt > 0.0).then_some((prc_m - prev.prc_m) / dt)
            })
            .unwrap_or(0.0);
        let correction = SbasFastCorrection {
            prc_m,
            rrc_m_s,
            udrei,
            t_of_j2000_s,
            iodf,
        };
        partition.previous_fast.insert(sat, correction.clone());
        partition
            .fast_message_epoch_j2000_s
            .insert(sat, epoch_j2000_s);
        partition.fast.insert(
            sat,
            Timed {
                value: correction,
                epoch_j2000_s: t_of_j2000_s,
            },
        );
        set_withdrawn(partition, sat, udrei);
    }
}

/// Withdraw `sat` for a UDREI of 14 ("not monitored") or 15 ("do not use"), and
/// restore it for any other, as RTKLIB `sbsfastcorr` reads the latest UDREI.
fn set_withdrawn(partition: &mut GeoPartition, sat: GnssSatelliteId, udrei: u8) {
    if udrei >= 14 {
        partition.withdrawn.insert(sat);
    } else {
        partition.withdrawn.remove(&sat);
    }
}

/// RTKLIB `degfcorr` fast-correction degradation factors (m/s²) of the type 7 indicators
/// 1 through 15.
const FAST_DEGRADATION_FACTORS_M_S2: [f64; 16] = [
    0.00000, 0.00005, 0.00009, 0.00012, 0.00015, 0.00020, 0.00030, 0.00045, 0.00060, 0.00090,
    0.00150, 0.00210, 0.00270, 0.00330, 0.00460, 0.00580,
];

/// RTKLIB `degfcorr`: the factor of indicator `ai` 1 through 15, and 0.0058 m/s² for
/// indicator 0, which is also the value of a satellite no type 7 message has reached.
fn fast_degradation_factor(ai: u8) -> f64 {
    if (1..=15).contains(&ai) {
        FAST_DEGRADATION_FACTORS_M_S2[usize::from(ai)]
    } else {
        0.0058
    }
}

/// Record the message type 7 degradation indicator of each satellite in the PRN mask of
/// issue `iodp`, by mask slot, as RTKLIB `decode_sbstype7` records them.
fn ingest_degradation_factors(partition: &mut GeoPartition, iodp: u8, ai: &[u8]) {
    let Some(mask) = partition.masks.get(&iodp) else {
        return;
    };
    for (slot, &indicator) in mask.iter().zip(ai) {
        if let MaskSlot::Satellite(sat) = *slot {
            partition.fast_degradation_ai.insert(sat, indicator);
        }
    }
}

fn ingest_integrity(partition: &mut GeoPartition, integrity: &SbasIntegrity) {
    let Some(iodp) = partition.active_iodp else {
        return;
    };
    for (idx, &udrei) in integrity.udrei.iter().enumerate() {
        let Some(sat) = monitored_sat(partition, iodp, idx) else {
            continue;
        };
        let block = idx / 13;
        let Some(fast) = partition.fast.get_mut(&sat) else {
            continue;
        };
        if integrity.iodf[block] != fast.value.iodf {
            continue;
        }
        fast.value.udrei = udrei;
        set_withdrawn(partition, sat, udrei);
    }
}

fn ingest_mixed(
    partition: &mut GeoPartition,
    mixed: &SbasMixedCorrections,
    epoch: GnssWeekTow,
    epoch_j2000_s: f64,
) {
    ingest_fast(
        partition,
        2 + mixed.fast.block_id,
        mixed.fast.iodf,
        mixed.fast.iodp,
        &mixed.fast.prc,
        &mixed.fast.udrei,
        epoch_j2000_s,
    );
    ingest_long_half(partition, &mixed.long_term, epoch, epoch_j2000_s);
}

fn ingest_long_half(
    partition: &mut GeoPartition,
    half: &SbasLongTermHalf,
    epoch: GnssWeekTow,
    epoch_j2000_s: f64,
) {
    if Some(half.iodp) != partition.active_iodp {
        return;
    }
    for record in &half.records {
        // Mask index 0 is the fill value of an unused record slot, not the
        // first monitored satellite.
        let Some(zero_based_index) = record.monitored_index.checked_sub(1) else {
            continue;
        };
        let Some(sat) = monitored_sat(partition, half.iodp, usize::from(zero_based_index)) else {
            continue;
        };
        if sat.system != GnssSystem::Gps {
            continue;
        }
        let t0_j2000_s = record
            .time_of_day_s
            .map(|tod| lift_time_of_day(epoch, f64::from(tod) * 16.0))
            .unwrap_or(epoch_j2000_s);
        let correction = long_record_to_correction(record, t0_j2000_s);
        partition.long_term.insert(
            sat,
            Timed {
                value: correction,
                epoch_j2000_s,
            },
        );
    }
}

/// RTKLIB `decode_sbstype18`: a band's latest mask replaces its earlier one.
/// RTKLIB keeps the band's entries at their index among the masked points and
/// reads each one at the point the latest mask places at its index. An entry
/// whose index that mask gives to the point the entry was written for is read
/// here, as RTKLIB reads it, whatever masks came between; an entry whose index
/// it gives to another point, which RTKLIB reads at that point with the delay,
/// GIVE and epoch of its own, is set aside until a mask places its point there
/// again.
fn ingest_igp_mask(partition: &mut GeoPartition, mask: &SbasIgpMask) {
    partition.igp_masks.insert(mask.band_number, mask.clone());
    let Some(grid) = partition.iono_grid.as_mut() else {
        return;
    };
    grid.value
        .apply_band_mask(mask.band_number, &active_igp_positions(mask));
}

/// The points at `positions` of a band's mask, sorted.
fn mask_points(band: u8, positions: &[usize]) -> Vec<GridPoint> {
    let mut points: Vec<GridPoint> = positions
        .iter()
        .filter_map(|&position| igp_location(band, position))
        .map(|(lat_deg, lon_deg)| (lat_deg as i32, lon_deg as i32))
        .collect();
    points.sort_unstable();
    points
}

/// The mask positions an IGP mask sets, in increasing order.
fn active_igp_positions(mask: &SbasIgpMask) -> Vec<usize> {
    mask.mask
        .iter()
        .enumerate()
        .filter_map(|(idx, active)| active.then_some(idx))
        .collect()
}

fn ingest_iono(partition: &mut GeoPartition, delays: &SbasIonoDelays, epoch_j2000_s: f64) {
    // RTKLIB `decode_sbstype26` takes a delay message only under the IODI of its
    // band's latest mask, and changes no other band's entries.
    let Some(mask) = partition
        .igp_masks
        .get(&delays.band_number)
        .filter(|mask| mask.iodi == delays.iodi)
    else {
        return;
    };
    let active_positions = active_igp_positions(mask);
    let start = usize::from(delays.block_id) * delays.entries.len();
    let mut grid = partition
        .iono_grid
        .take()
        .map(|timed| timed.value)
        .unwrap_or_else(|| SbasIonoGrid {
            band_masks: partition
                .igp_masks
                .iter()
                .map(|(&band, mask)| (band, mask_points(band, &active_igp_positions(mask))))
                .collect(),
            ..SbasIonoGrid::default()
        });
    for (slot, entry) in delays.entries.iter().enumerate() {
        let index = start + slot;
        let Some(&position) = active_positions.get(index) else {
            continue;
        };
        let Some((lat_deg, lon_deg)) = igp_location(delays.band_number, position) else {
            continue;
        };
        let reason = if entry.vertical_delay == IGP_DELAY_DO_NOT_USE {
            Some(SbasIgpUnavailableReason::DoNotUse)
        } else if entry.givei == GIVEI_NOT_MONITORED {
            Some(SbasIgpUnavailableReason::NotMonitored)
        } else {
            None
        };
        let band_entry = match reason {
            // An earlier delay for this point no longer holds. For GIVEI 15
            // RTKLIB `decode_sbstype26` agrees, setting the GIVE to 0, which marks
            // the point as not monitored.
            Some(reason) => SbasBandEntry::Unavailable(SbasUnavailableIgp {
                lat_deg,
                lon_deg,
                vertical_delay: entry.vertical_delay,
                givei: entry.givei,
                reason,
            }),
            None => SbasBandEntry::Usable(SbasIgp {
                lat_deg,
                lon_deg,
                vertical_delay_m: f64::from(entry.vertical_delay) * IONO_DELAY_SCALE_M,
                give_variance_m2: give_variance_m2_for_givei(entry.givei),
                t0_j2000_s: epoch_j2000_s,
            }),
        };
        grid.set_band_entry(delays.band_number, index, position, band_entry);
    }
    grid.iodi = delays.iodi;
    partition.iono_grid = Some(Timed {
        value: grid,
        epoch_j2000_s,
    });
}

fn long_record_to_correction(
    record: &SbasLongTermRecord,
    t0_j2000_s: f64,
) -> SbasLongTermCorrection {
    SbasLongTermCorrection {
        iode: record.iode,
        delta_ecef_m: [
            f64::from(record.delta_x) * LONG_POS_SCALE_M,
            f64::from(record.delta_y) * LONG_POS_SCALE_M,
            f64::from(record.delta_z) * LONG_POS_SCALE_M,
        ],
        delta_ecef_rate_m_s: [
            f64::from(record.delta_x_rate) * LONG_RATE_SCALE_M_S,
            f64::from(record.delta_y_rate) * LONG_RATE_SCALE_M_S,
            f64::from(record.delta_z_rate) * LONG_RATE_SCALE_M_S,
        ],
        delta_af0_s: f64::from(record.delta_a_f0) * LONG_AF0_SCALE_S,
        delta_af1_s_s: f64::from(record.delta_a_f1) * LONG_AF1_SCALE_S_S,
        t0_j2000_s,
    }
}

fn geo_state_from_message(message: &SbasGeoNav, epoch: GnssWeekTow) -> SbasGeoState {
    SbasGeoState {
        position_ecef_m: [
            f64::from(message.x_m) * GEO_XY_POS_SCALE_M,
            f64::from(message.y_m) * GEO_XY_POS_SCALE_M,
            f64::from(message.z_m) * GEO_Z_POS_SCALE_M,
        ],
        velocity_ecef_m_s: [
            f64::from(message.x_rate_m_s) * GEO_XY_RATE_SCALE_M_S,
            f64::from(message.y_rate_m_s) * GEO_XY_RATE_SCALE_M_S,
            f64::from(message.z_rate_m_s) * GEO_Z_RATE_SCALE_M_S,
        ],
        acceleration_ecef_m_s2: [
            f64::from(message.x_accel_m_s2) * GEO_XY_ACCEL_SCALE_M_S2,
            f64::from(message.y_accel_m_s2) * GEO_XY_ACCEL_SCALE_M_S2,
            f64::from(message.z_accel_m_s2) * GEO_Z_ACCEL_SCALE_M_S2,
        ],
        clock_offset_s: f64::from(message.a_gf0_s) * GEO_AF0_SCALE_S,
        clock_drift_s_s: f64::from(message.a_gf1_s_s) * GEO_AF1_SCALE_S_S,
        t0_j2000_s: lift_time_of_day(epoch, f64::from(message.time_of_day_s) * 16.0),
        ura_index: message.ura,
    }
}

/// One active bit of a PRN mask, in set-bit order.
///
/// Corrections address the monitored satellites by their position among the
/// active bits, so every active bit keeps its place whether or not it names a
/// satellite held here. Dropping an unassigned bit would move every later
/// correction onto the next satellite in the mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskSlot {
    /// The bit names this satellite.
    Satellite(GnssSatelliteId),
    /// The bit names no satellite held here; the value is its 1-based PRN mask
    /// number.
    Unassigned(u8),
}

/// The satellite a correction at `zero_based_index` of the `iodp` mask
/// addresses. `None` when the index is past the mask's active bits or names an
/// unassigned mask number, in which case the correction is counted against
/// that mask number and applied to no satellite.
fn monitored_sat(
    partition: &mut GeoPartition,
    iodp: u8,
    zero_based_index: usize,
) -> Option<GnssSatelliteId> {
    let slot = *partition.masks.get(&iodp)?.get(zero_based_index)?;
    match slot {
        MaskSlot::Satellite(sat) => Some(sat),
        MaskSlot::Unassigned(mask_number) => {
            *partition
                .unassigned_corrections
                .entry(mask_number)
                .or_insert(0) += 1;
            None
        }
    }
}

fn resolve_prn_mask(mask: &[bool; 210]) -> Vec<MaskSlot> {
    mask.iter()
        .enumerate()
        .filter(|(_, active)| **active)
        .map(|(position, _)| match mask_position_to_sat(position) {
            Some(sat) => MaskSlot::Satellite(sat),
            // 210 positions, so the 1-based mask number always fits a u8.
            None => MaskSlot::Unassigned(u8::try_from(position + 1).unwrap_or(u8::MAX)),
        })
        .collect()
}

/// Map a zero-based PRN-mask position to a satellite id.
///
/// The mask is a fixed 210-position table whose assignments are RTCA DO-229's
/// PRN mask table. With `n` the 1-based mask number, `position + 1`:
///
/// - `n` 1..=37 are GPS PRN `n` (positions 0..=36);
/// - `n` 38..=61 are GLONASS slot `n - 37`, slots 1..=24 (positions 37..=60);
/// - `n` 62..=119 are future GNSS, unassigned;
/// - `n` 120..=158 are SBAS broadcast PRN `n` (positions 119..=157);
/// - `n` 159..=210 are unassigned.
///
/// Those bounds belong to the mask definition, not to the shared
/// satellite-token range, so no extended GLONASS slot such as `R28` has a mask
/// position. RTKLIB `decode_sbstype1` agrees only for `n` 1..=61 and
/// 120..=138: it reads 139..=182 as reserved, and 183..=202 as QZSS L1S and
/// QZSS PRNs from the QZSS interface specification. That QZSS assignment is not
/// DO-229's and is not read here, so those positions stay unassigned.
fn mask_position_to_sat(position: usize) -> Option<GnssSatelliteId> {
    let mask_number = position + 1;
    match mask_number {
        1..=37 => GnssSatelliteId::new(GnssSystem::Gps, u8::try_from(mask_number).ok()?).ok(),
        38..=61 => {
            GnssSatelliteId::new(GnssSystem::Glonass, u8::try_from(mask_number - 37).ok()?).ok()
        }
        120..=158 => sbas_prn_to_sat(u16::try_from(mask_number).ok()?),
        _ => None,
    }
}

/// The SBAS broadcast PRN window, and the stored slot window it maps onto.
///
/// These two are the same 39 satellites written two ways: the broadcast PRN as
/// it appears in the SBAS signal and in the WAAS/EGNOS message definitions, and
/// the `S20`..`S58` slot form the IGS product formats use. The pairing, not the
/// shared `S01`..`S99` token range, is what bounds these converters.
const SBAS_BROADCAST_PRN_RANGE: core::ops::RangeInclusive<u16> = 120..=158;
/// The stored slot form of [`SBAS_BROADCAST_PRN_RANGE`].
const SBAS_SLOT_RANGE: core::ops::RangeInclusive<u16> = 20..=58;
/// The fixed offset between the two windows.
const SBAS_PRN_MINUS_SLOT: u16 = 100;

/// Convert an SBAS broadcast PRN to the library's slot-form satellite id.
///
/// Broadcast PRNs 120 through 158 map to SBAS slots 20 through 58; values
/// outside that interval return `None`.
pub fn sbas_prn_to_sat(broadcast_prn: u16) -> Option<GnssSatelliteId> {
    if !SBAS_BROADCAST_PRN_RANGE.contains(&broadcast_prn) {
        return None;
    }
    let slot = broadcast_prn.checked_sub(SBAS_PRN_MINUS_SLOT)?;
    GnssSatelliteId::new(GnssSystem::Sbas, u8::try_from(slot).ok()?).ok()
}

/// Convert an SBAS slot-form satellite id to its broadcast PRN.
///
/// Only the SBAS slots that a broadcast PRN exists for convert: slot 20 through
/// 58, giving PRN 120 through 158. Every other input returns `None` - an id from
/// another constellation, an SBAS slot outside the window (`S01`, `S19`, `S59`,
/// `S99` are all spellable satellite tokens but name no broadcast PRN), and a
/// `prn` that bypassed [`GnssSatelliteId::new`] through the public fields (`0`,
/// `100`, `255`). The shared satellite-token range is `1..=99` for every
/// constellation, so this check is the only thing standing between a widened id
/// and an invented PRN such as 101 or 355.
pub fn sat_to_sbas_prn(sat: GnssSatelliteId) -> Option<u16> {
    if sat.system != GnssSystem::Sbas {
        return None;
    }
    let slot = u16::from(sat.prn);
    if !SBAS_SLOT_RANGE.contains(&slot) {
        return None;
    }
    slot.checked_add(SBAS_PRN_MINUS_SLOT)
}

fn epoch_to_j2000_s(epoch: GnssWeekTow) -> f64 {
    f64::from(epoch.week) * crate::constants::SECONDS_PER_WEEK + epoch.tow_s - GPS_EPOCH_TO_J2000_S
}

/// Place a message time of day in time, as RTKLIB `decode_sbstype9` and
/// `decode_longcorr1` place it. RTKLIB `readmsgs` rounds the message time of
/// week to a whole second, `(int)(tow+0.5)`; the decoders form
/// `t = tod - tow % 86400`, move `t` into (-43200, 43200] by a day, and add it
/// to the rounded time of week.
/// The day is decided on that rounded second, and the result is the start of
/// the chosen day plus the time of day, exactly. A time of day exactly half a
/// day from the rounded epoch falls half a day after it.
fn lift_time_of_day(epoch: GnssWeekTow, time_of_day_s: f64) -> f64 {
    let half_day = SECONDS_PER_DAY / 2.0;
    let rounded_tow_s = (epoch.tow_s + 0.5).floor();
    let second_of_day_s = rounded_tow_s.rem_euclid(SECONDS_PER_DAY);
    let mut offset = time_of_day_s - second_of_day_s;
    if offset <= -half_day {
        offset += SECONDS_PER_DAY;
    } else if offset > half_day {
        offset -= SECONDS_PER_DAY;
    }
    f64::from(epoch.week) * crate::constants::SECONDS_PER_WEEK + rounded_tow_s + offset
        - GPS_EPOCH_TO_J2000_S
}

#[derive(Clone, Copy)]
struct IgpBandSegment {
    fixed_deg: i16,
    variable_deg: &'static [i16],
    first_bit: usize,
    last_bit: usize,
}

const IGP_X1: [i16; 28] = [
    -75, -65, -55, -50, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35,
    40, 45, 50, 55, 65, 75, 85,
];
const IGP_X2: [i16; 23] = [
    -55, -50, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
    55,
];
const IGP_X3: [i16; 27] = [
    -75, -65, -55, -50, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35,
    40, 45, 50, 55, 65, 75,
];
const IGP_X4: [i16; 28] = [
    -85, -75, -65, -55, -50, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30,
    35, 40, 45, 50, 55, 65, 75,
];
const IGP_X5: [i16; 72] = [
    -180, -175, -170, -165, -160, -155, -150, -145, -140, -135, -130, -125, -120, -115, -110, -105,
    -100, -95, -90, -85, -80, -75, -70, -65, -60, -55, -50, -45, -40, -35, -30, -25, -20, -15, -10,
    -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105,
    110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160, 165, 170, 175,
];
const IGP_X6: [i16; 36] = [
    -180, -170, -160, -150, -140, -130, -120, -110, -100, -90, -80, -70, -60, -50, -40, -30, -20,
    -10, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170,
];
const IGP_X7: [i16; 12] = [-180, -150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150];
const IGP_X8: [i16; 12] = [-170, -140, -110, -80, -50, -20, 10, 40, 70, 100, 130, 160];

const IGP_BANDS_LOW: [[IgpBandSegment; 8]; 9] = [
    [
        IgpBandSegment {
            fixed_deg: -180,
            variable_deg: &IGP_X1,
            first_bit: 1,
            last_bit: 28,
        },
        IgpBandSegment {
            fixed_deg: -175,
            variable_deg: &IGP_X2,
            first_bit: 29,
            last_bit: 51,
        },
        IgpBandSegment {
            fixed_deg: -170,
            variable_deg: &IGP_X3,
            first_bit: 52,
            last_bit: 78,
        },
        IgpBandSegment {
            fixed_deg: -165,
            variable_deg: &IGP_X2,
            first_bit: 79,
            last_bit: 101,
        },
        IgpBandSegment {
            fixed_deg: -160,
            variable_deg: &IGP_X3,
            first_bit: 102,
            last_bit: 128,
        },
        IgpBandSegment {
            fixed_deg: -155,
            variable_deg: &IGP_X2,
            first_bit: 129,
            last_bit: 151,
        },
        IgpBandSegment {
            fixed_deg: -150,
            variable_deg: &IGP_X3,
            first_bit: 152,
            last_bit: 178,
        },
        IgpBandSegment {
            fixed_deg: -145,
            variable_deg: &IGP_X2,
            first_bit: 179,
            last_bit: 201,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: -140,
            variable_deg: &IGP_X4,
            first_bit: 1,
            last_bit: 28,
        },
        IgpBandSegment {
            fixed_deg: -135,
            variable_deg: &IGP_X2,
            first_bit: 29,
            last_bit: 51,
        },
        IgpBandSegment {
            fixed_deg: -130,
            variable_deg: &IGP_X3,
            first_bit: 52,
            last_bit: 78,
        },
        IgpBandSegment {
            fixed_deg: -125,
            variable_deg: &IGP_X2,
            first_bit: 79,
            last_bit: 101,
        },
        IgpBandSegment {
            fixed_deg: -120,
            variable_deg: &IGP_X3,
            first_bit: 102,
            last_bit: 128,
        },
        IgpBandSegment {
            fixed_deg: -115,
            variable_deg: &IGP_X2,
            first_bit: 129,
            last_bit: 151,
        },
        IgpBandSegment {
            fixed_deg: -110,
            variable_deg: &IGP_X3,
            first_bit: 152,
            last_bit: 178,
        },
        IgpBandSegment {
            fixed_deg: -105,
            variable_deg: &IGP_X2,
            first_bit: 179,
            last_bit: 201,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: -100,
            variable_deg: &IGP_X3,
            first_bit: 1,
            last_bit: 27,
        },
        IgpBandSegment {
            fixed_deg: -95,
            variable_deg: &IGP_X2,
            first_bit: 28,
            last_bit: 50,
        },
        IgpBandSegment {
            fixed_deg: -90,
            variable_deg: &IGP_X1,
            first_bit: 51,
            last_bit: 78,
        },
        IgpBandSegment {
            fixed_deg: -85,
            variable_deg: &IGP_X2,
            first_bit: 79,
            last_bit: 101,
        },
        IgpBandSegment {
            fixed_deg: -80,
            variable_deg: &IGP_X3,
            first_bit: 102,
            last_bit: 128,
        },
        IgpBandSegment {
            fixed_deg: -75,
            variable_deg: &IGP_X2,
            first_bit: 129,
            last_bit: 151,
        },
        IgpBandSegment {
            fixed_deg: -70,
            variable_deg: &IGP_X3,
            first_bit: 152,
            last_bit: 178,
        },
        IgpBandSegment {
            fixed_deg: -65,
            variable_deg: &IGP_X2,
            first_bit: 179,
            last_bit: 201,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: -60,
            variable_deg: &IGP_X3,
            first_bit: 1,
            last_bit: 27,
        },
        IgpBandSegment {
            fixed_deg: -55,
            variable_deg: &IGP_X2,
            first_bit: 28,
            last_bit: 50,
        },
        IgpBandSegment {
            fixed_deg: -50,
            variable_deg: &IGP_X4,
            first_bit: 51,
            last_bit: 78,
        },
        IgpBandSegment {
            fixed_deg: -45,
            variable_deg: &IGP_X2,
            first_bit: 79,
            last_bit: 101,
        },
        IgpBandSegment {
            fixed_deg: -40,
            variable_deg: &IGP_X3,
            first_bit: 102,
            last_bit: 128,
        },
        IgpBandSegment {
            fixed_deg: -35,
            variable_deg: &IGP_X2,
            first_bit: 129,
            last_bit: 151,
        },
        IgpBandSegment {
            fixed_deg: -30,
            variable_deg: &IGP_X3,
            first_bit: 152,
            last_bit: 178,
        },
        IgpBandSegment {
            fixed_deg: -25,
            variable_deg: &IGP_X2,
            first_bit: 179,
            last_bit: 201,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: -20,
            variable_deg: &IGP_X3,
            first_bit: 1,
            last_bit: 27,
        },
        IgpBandSegment {
            fixed_deg: -15,
            variable_deg: &IGP_X2,
            first_bit: 28,
            last_bit: 50,
        },
        IgpBandSegment {
            fixed_deg: -10,
            variable_deg: &IGP_X3,
            first_bit: 51,
            last_bit: 77,
        },
        IgpBandSegment {
            fixed_deg: -5,
            variable_deg: &IGP_X2,
            first_bit: 78,
            last_bit: 100,
        },
        IgpBandSegment {
            fixed_deg: 0,
            variable_deg: &IGP_X1,
            first_bit: 101,
            last_bit: 128,
        },
        IgpBandSegment {
            fixed_deg: 5,
            variable_deg: &IGP_X2,
            first_bit: 129,
            last_bit: 151,
        },
        IgpBandSegment {
            fixed_deg: 10,
            variable_deg: &IGP_X3,
            first_bit: 152,
            last_bit: 178,
        },
        IgpBandSegment {
            fixed_deg: 15,
            variable_deg: &IGP_X2,
            first_bit: 179,
            last_bit: 201,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: 20,
            variable_deg: &IGP_X3,
            first_bit: 1,
            last_bit: 27,
        },
        IgpBandSegment {
            fixed_deg: 25,
            variable_deg: &IGP_X2,
            first_bit: 28,
            last_bit: 50,
        },
        IgpBandSegment {
            fixed_deg: 30,
            variable_deg: &IGP_X3,
            first_bit: 51,
            last_bit: 77,
        },
        IgpBandSegment {
            fixed_deg: 35,
            variable_deg: &IGP_X2,
            first_bit: 78,
            last_bit: 100,
        },
        IgpBandSegment {
            fixed_deg: 40,
            variable_deg: &IGP_X4,
            first_bit: 101,
            last_bit: 128,
        },
        IgpBandSegment {
            fixed_deg: 45,
            variable_deg: &IGP_X2,
            first_bit: 129,
            last_bit: 151,
        },
        IgpBandSegment {
            fixed_deg: 50,
            variable_deg: &IGP_X3,
            first_bit: 152,
            last_bit: 178,
        },
        IgpBandSegment {
            fixed_deg: 55,
            variable_deg: &IGP_X2,
            first_bit: 179,
            last_bit: 201,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: 60,
            variable_deg: &IGP_X3,
            first_bit: 1,
            last_bit: 27,
        },
        IgpBandSegment {
            fixed_deg: 65,
            variable_deg: &IGP_X2,
            first_bit: 28,
            last_bit: 50,
        },
        IgpBandSegment {
            fixed_deg: 70,
            variable_deg: &IGP_X3,
            first_bit: 51,
            last_bit: 77,
        },
        IgpBandSegment {
            fixed_deg: 75,
            variable_deg: &IGP_X2,
            first_bit: 78,
            last_bit: 100,
        },
        IgpBandSegment {
            fixed_deg: 80,
            variable_deg: &IGP_X3,
            first_bit: 101,
            last_bit: 127,
        },
        IgpBandSegment {
            fixed_deg: 85,
            variable_deg: &IGP_X2,
            first_bit: 128,
            last_bit: 150,
        },
        IgpBandSegment {
            fixed_deg: 90,
            variable_deg: &IGP_X1,
            first_bit: 151,
            last_bit: 178,
        },
        IgpBandSegment {
            fixed_deg: 95,
            variable_deg: &IGP_X2,
            first_bit: 179,
            last_bit: 201,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: 100,
            variable_deg: &IGP_X3,
            first_bit: 1,
            last_bit: 27,
        },
        IgpBandSegment {
            fixed_deg: 105,
            variable_deg: &IGP_X2,
            first_bit: 28,
            last_bit: 50,
        },
        IgpBandSegment {
            fixed_deg: 110,
            variable_deg: &IGP_X3,
            first_bit: 51,
            last_bit: 77,
        },
        IgpBandSegment {
            fixed_deg: 115,
            variable_deg: &IGP_X2,
            first_bit: 78,
            last_bit: 100,
        },
        IgpBandSegment {
            fixed_deg: 120,
            variable_deg: &IGP_X3,
            first_bit: 101,
            last_bit: 127,
        },
        IgpBandSegment {
            fixed_deg: 125,
            variable_deg: &IGP_X2,
            first_bit: 128,
            last_bit: 150,
        },
        IgpBandSegment {
            fixed_deg: 130,
            variable_deg: &IGP_X4,
            first_bit: 151,
            last_bit: 178,
        },
        IgpBandSegment {
            fixed_deg: 135,
            variable_deg: &IGP_X2,
            first_bit: 179,
            last_bit: 201,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: 140,
            variable_deg: &IGP_X3,
            first_bit: 1,
            last_bit: 27,
        },
        IgpBandSegment {
            fixed_deg: 145,
            variable_deg: &IGP_X2,
            first_bit: 28,
            last_bit: 50,
        },
        IgpBandSegment {
            fixed_deg: 150,
            variable_deg: &IGP_X3,
            first_bit: 51,
            last_bit: 77,
        },
        IgpBandSegment {
            fixed_deg: 155,
            variable_deg: &IGP_X2,
            first_bit: 78,
            last_bit: 100,
        },
        IgpBandSegment {
            fixed_deg: 160,
            variable_deg: &IGP_X3,
            first_bit: 101,
            last_bit: 127,
        },
        IgpBandSegment {
            fixed_deg: 165,
            variable_deg: &IGP_X2,
            first_bit: 128,
            last_bit: 150,
        },
        IgpBandSegment {
            fixed_deg: 170,
            variable_deg: &IGP_X3,
            first_bit: 151,
            last_bit: 177,
        },
        IgpBandSegment {
            fixed_deg: 175,
            variable_deg: &IGP_X2,
            first_bit: 178,
            last_bit: 200,
        },
    ],
];

const IGP_BANDS_POLAR: [[IgpBandSegment; 5]; 2] = [
    [
        IgpBandSegment {
            fixed_deg: 60,
            variable_deg: &IGP_X5,
            first_bit: 1,
            last_bit: 72,
        },
        IgpBandSegment {
            fixed_deg: 65,
            variable_deg: &IGP_X6,
            first_bit: 73,
            last_bit: 108,
        },
        IgpBandSegment {
            fixed_deg: 70,
            variable_deg: &IGP_X6,
            first_bit: 109,
            last_bit: 144,
        },
        IgpBandSegment {
            fixed_deg: 75,
            variable_deg: &IGP_X6,
            first_bit: 145,
            last_bit: 180,
        },
        IgpBandSegment {
            fixed_deg: 85,
            variable_deg: &IGP_X7,
            first_bit: 181,
            last_bit: 192,
        },
    ],
    [
        IgpBandSegment {
            fixed_deg: -60,
            variable_deg: &IGP_X5,
            first_bit: 1,
            last_bit: 72,
        },
        IgpBandSegment {
            fixed_deg: -65,
            variable_deg: &IGP_X6,
            first_bit: 73,
            last_bit: 108,
        },
        IgpBandSegment {
            fixed_deg: -70,
            variable_deg: &IGP_X6,
            first_bit: 109,
            last_bit: 144,
        },
        IgpBandSegment {
            fixed_deg: -75,
            variable_deg: &IGP_X6,
            first_bit: 145,
            last_bit: 180,
        },
        IgpBandSegment {
            fixed_deg: -85,
            variable_deg: &IGP_X8,
            first_bit: 181,
            last_bit: 192,
        },
    ],
];

fn igp_location(band_number: u8, position: usize) -> Option<(f64, f64)> {
    let one_based = position + 1;
    if band_number <= 8 {
        let segment = IGP_BANDS_LOW[usize::from(band_number)]
            .iter()
            .find(|segment| (segment.first_bit..=segment.last_bit).contains(&one_based))?;
        let lat = segment.variable_deg[one_based - segment.first_bit];
        return Some((f64::from(lat), f64::from(segment.fixed_deg)));
    }
    if (9..=10).contains(&band_number) {
        let segment = IGP_BANDS_POLAR[usize::from(band_number - 9)]
            .iter()
            .find(|segment| (segment.first_bit..=segment.last_bit).contains(&one_based))?;
        let lon = segment.variable_deg[one_based - segment.first_bit];
        return Some((f64::from(segment.fixed_deg), f64::from(lon)));
    }
    None
}

fn normalize_lon(lon_deg: f64) -> f64 {
    let mut lon_deg = without_whole_turns(lon_deg);
    while lon_deg < -180.0 {
        lon_deg += 360.0;
    }
    while lon_deg > 180.0 {
        lon_deg -= 360.0;
    }
    lon_deg
}

fn f64_total_cmp(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.total_cmp(b)
}

/// The grid points of a pierce point in the order of
/// [`grid_points::SelectedPoints`], with their weights.
struct CoveringPoints<'a> {
    points: [Option<&'a SbasIgp>; 4],
    weights: [f64; 4],
}

/// The grid points of a pierce point, their weights and the obliquity factor.
struct SbasIonoStencil<'a> {
    /// For a cell the south-west, north-west, south-east and north-east corners.
    points: [Option<&'a SbasIgp>; 4],
    /// The weight of each corner; a missing corner's weight is unused.
    weights: [f64; 4],
    /// `1 / sqrt(1 - rp²)`, the slant factor of the pierce point.
    obliquity: f64,
}

impl SbasIonoStencil<'_> {
    /// The slant delay at `frequency_hz`, which is positive and finite.
    fn delay_m(&self, frequency_hz: f64) -> Option<f64> {
        finite_result(
            || slant_delay::<f64>(self, frequency_hz),
            || slant_delay::<Wide>(self, frequency_hz),
        )
    }

    /// The variance of the slant delay at `frequency_hz` and the finite epoch `t_j2000_s`.
    fn variance_m2(
        &self,
        frequency_hz: f64,
        t_j2000_s: f64,
        model: SbasIonoVarianceModel,
    ) -> Option<f64> {
        match model {
            SbasIonoVarianceModel::RtklibAgeScaled => finite_result(
                || rtklib_slant_variance::<f64>(self, frequency_hz, t_j2000_s),
                || rtklib_slant_variance::<Wide>(self, frequency_hz, t_j2000_s),
            ),
            SbasIonoVarianceModel::Do229 => self.do229_variance_m2(frequency_hz),
        }
    }

    /// `None` also where a point has no finite non-negative GIVE variance.
    fn do229_variance_m2(&self, frequency_hz: f64) -> Option<f64> {
        for point in self.points.iter().flatten() {
            let give_variance_m2 = point.give_variance_m2?;
            if !give_variance_m2.is_finite() || give_variance_m2 < 0.0 {
                return None;
            }
        }
        finite_result(
            || do229_slant_variance::<f64>(self, frequency_hz),
            || do229_slant_variance::<Wide>(self, frequency_hz),
        )
        .filter(|&variance_m2| variance_m2 >= 0.0)
    }

    /// The sum over the covering points of the weight times `term`.
    fn sum<T: Real>(&self, term: impl Fn(T, &SbasIgp) -> T) -> T {
        self.points
            .iter()
            .zip(self.weights)
            .filter_map(|(point, weight)| point.map(|point| term(T::from(weight), point)))
            .fold(T::from(0.0), |sum, term| sum + term)
    }
}

/// `in_binary64` where it is finite. Where one of its operations overflows, the
/// same operations with an unbounded exponent range, if their result is within
/// binary64.
fn finite_result(
    in_binary64: impl FnOnce() -> f64,
    unbounded: impl FnOnce() -> Wide,
) -> Option<f64> {
    let finite = |value: f64| value.is_finite().then_some(value);
    finite(in_binary64()).or_else(|| finite(unbounded().to_f64()))
}

/// `(f_L1 / f)²`, by which a delay is carried from L1.
fn delay_frequency_scale<T: Real>(frequency_hz: f64) -> T {
    let ratio = T::from(F_L1_HZ) / T::from(frequency_hz);
    ratio * ratio
}

/// The variance on L1 mapped to the slant and carried to `frequency_hz`.
fn carried_variance<T: Real>(variance: T, obliquity: f64, frequency_hz: f64) -> T {
    let obliquity = T::from(obliquity);
    let scale = delay_frequency_scale::<T>(frequency_hz);
    variance * (obliquity * obliquity) * (scale * scale)
}

fn slant_delay<T: Real>(stencil: &SbasIonoStencil<'_>, frequency_hz: f64) -> T {
    let delay = stencil.sum(|weight: T, point| weight * T::from(point.vertical_delay_m));
    delay * T::from(stencil.obliquity) * delay_frequency_scale(frequency_hz)
}

/// RTKLIB `sbsioncorr`. A point without a GIVE variance contributes none.
fn rtklib_slant_variance<T: Real>(
    stencil: &SbasIonoStencil<'_>,
    frequency_hz: f64,
    t_j2000_s: f64,
) -> T {
    let variance = stencil.sum(|weight: T, point| {
        let age = T::from(t_j2000_s) - T::from(point.t0_j2000_s);
        let age = if age.to_f64() < 0.0 { -age } else { age };
        weight
            * T::from(point.give_variance_m2.unwrap_or(0.0))
            * T::from(RTKLIB_IONO_VARIANCE_AGE_FACTOR_PER_S)
            * age
    });
    carried_variance(variance, stencil.obliquity, frequency_hz)
}

/// RTCA DO-229D Appendix A §A.4.4.10.2, for points that have a GIVE variance.
fn do229_slant_variance<T: Real>(stencil: &SbasIonoStencil<'_>, frequency_hz: f64) -> T {
    let variance = stencil
        .sum(|weight: T, point| weight * T::from(point.give_variance_m2.unwrap_or(f64::NAN)));
    carried_variance(variance, stencil.obliquity, frequency_hz)
}

/// RTKLIB `ionppp` as `sbsioncorr` calls it: the pierce-point latitude and
/// longitude (radians) and the obliquity factor for a receiver look direction,
/// on a 350 km shell over a sphere of 6378.1363 km raised by the receiver
/// height.
///
/// The two `asin` arguments of the pierce-point latitude and longitude are held
/// inside [-1, 1], where rounding can carry them past it and RTKLIB's `asin`
/// gives NaN; an argument inside the interval is used unchanged. Each argument
/// is the sine of an angle whose exact value lies in [-1, 1], so a held
/// argument is within rounding of the exact one, and the held arcsine of ±π/2
/// within the square root of twice that rounding of the exact angle.
///
/// `None` when the receiver is at or above the shell, where the line of sight
/// does not cross the shell ahead of the receiver at any elevation: RTKLIB
/// computes a pierce point behind the receiver there, at an angle `ap` that is
/// negative at high elevations. `None` also when `rp` is not below one in
/// magnitude or is NaN.
pub(crate) fn rtklib_sbas_pierce_point(
    receiver: Wgs84Geodetic,
    azimuth_rad: f64,
    elevation_rad: f64,
) -> Option<(f64, f64, f64)> {
    use core::f64::consts::PI;
    if receiver.height_m.is_nan() || receiver.height_m >= SBAS_SHELL_HEIGHT_KM * 1000.0 {
        return None;
    }
    let (lat, lon) = (receiver.lat_rad, receiver.lon_rad);
    let r = SBAS_EARTH_RADIUS_KM + receiver.height_m / 1000.0;
    let rp = r / (SBAS_EARTH_RADIUS_KM + SBAS_SHELL_HEIGHT_KM) * libm::cos(elevation_rad);
    if rp.is_nan() || rp.abs() >= 1.0 {
        return None;
    }
    let ap = PI / 2.0 - elevation_rad - libm::asin(rp);
    let sinap = libm::sin(ap);
    let tanap = libm::tan(ap);
    let cosaz = libm::cos(azimuth_rad);
    let ipp_lat = libm::asin(unit_interval(
        libm::sin(lat) * libm::cos(ap) + libm::cos(lat) * sinap * cosaz,
    ));
    let across_pole = (lat > 70.0 * RTKLIB_D2R && tanap * cosaz > libm::tan(PI / 2.0 - lat))
        || (lat < -70.0 * RTKLIB_D2R && -tanap * cosaz > libm::tan(PI / 2.0 + lat));
    let lon_offset = libm::asin(unit_interval(
        sinap * libm::sin(azimuth_rad) / libm::cos(ipp_lat),
    ));
    let ipp_lon = if across_pole {
        lon + PI - lon_offset
    } else {
        lon + lon_offset
    };
    Some((ipp_lat, ipp_lon, 1.0 / libm::sqrt(1.0 - rp * rp)))
}

/// [`rtklib_sbas_pierce_point`] with latitude and longitude in degrees, the longitude in
/// [-180, 180). The corrections and the error model of the protection levels take their
/// grid points here. `None` also for a longitude beyond the range of binary64 in degrees.
pub(crate) fn sbas_pierce_point_deg(
    receiver: Wgs84Geodetic,
    azimuth_rad: f64,
    elevation_rad: f64,
) -> Option<(f64, f64, f64)> {
    let (lat_rad, lon_rad, obliquity) =
        rtklib_sbas_pierce_point(receiver, azimuth_rad, elevation_rad)?;
    let lon_deg = grid_lon(lon_rad * RTKLIB_R2D);
    lon_deg
        .is_finite()
        .then_some((lat_rad * RTKLIB_R2D, lon_deg, obliquity))
}

/// `value` held inside [-1, 1] by two comparisons, so a value already inside
/// is returned unchanged.
#[allow(clippy::manual_clamp)]
fn unit_interval(value: f64) -> f64 {
    if value > 1.0 {
        1.0
    } else if value < -1.0 {
        -1.0
    } else {
        value
    }
}

/// A longitude of many turns reduced to less than one. The remainder is exact, as
/// taking off one turn after the other is while a turn is above the spacing of
/// the doubles; beyond that only the remainder ends. Whole turns leave a positive
/// zero, as the additions and subtractions do. A longitude that is not finite
/// gives NaN.
pub(crate) fn without_whole_turns(lon_deg: f64) -> f64 {
    if lon_deg.abs() < 720.0 {
        lon_deg
    } else {
        lon_deg % 360.0 + 0.0
    }
}

/// A grid longitude in [-180, 180), the interval RTKLIB's band tables use.
fn grid_lon(lon_deg: f64) -> f64 {
    let mut lon_deg = without_whole_turns(lon_deg);
    while lon_deg >= 180.0 {
        lon_deg -= 360.0;
    }
    while lon_deg < -180.0 {
        lon_deg += 360.0;
    }
    lon_deg
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::astro::time::model::TimeScale;

    /// One turn after the other, as the reductions take off the last ones.
    fn turn_by_turn(mut lon_deg: f64, inside: impl Fn(f64) -> bool) -> f64 {
        while !inside(lon_deg) {
            lon_deg -= 360.0_f64.copysign(lon_deg);
        }
        lon_deg
    }

    /// Longitudes through 5,000 turns either way, with their neighbours at the
    /// multiples of half a turn.
    fn longitudes() -> impl Iterator<Item = f64> {
        let edges = (-10_000..=10_000).flat_map(|half_turns| {
            let edge = f64::from(half_turns) * 180.0;
            [edge.next_down(), edge, edge.next_up()]
        });
        let between = (-200_000..=200_000).map(|index| f64::from(index) * 8.999_123_4);
        edges.chain(between)
    }

    #[test]
    fn longitude_reductions_keep_the_bits_of_single_turns() {
        for lon_deg in longitudes() {
            let closed = turn_by_turn(lon_deg, |lon| (-180.0..=180.0).contains(&lon));
            assert_eq!(
                normalize_lon(lon_deg).to_bits(),
                closed.to_bits(),
                "{lon_deg:e}"
            );
            let half_open = turn_by_turn(lon_deg, |lon| (-180.0..180.0).contains(&lon));
            assert_eq!(
                grid_lon(lon_deg).to_bits(),
                half_open.to_bits(),
                "{lon_deg:e}"
            );
        }
    }

    #[test]
    fn longitudes_beyond_the_spacing_of_a_turn_give_the_exact_remainder() {
        for (lon_deg, remainder) in [(1.0e155, 304.0), (1.0e300, 0.0), (1_432_394.25, 314.25)] {
            assert_eq!(without_whole_turns(lon_deg), remainder);
            assert_eq!(without_whole_turns(-lon_deg), -remainder);
        }
        assert_eq!(normalize_lon(1.0e155), -56.0);
        assert_eq!(normalize_lon(-1.0e155), 56.0);
        assert_eq!(grid_lon(1.0e155), -56.0);
        assert!(normalize_lon(f64::INFINITY).is_nan());
    }
    use crate::sbas::message::{
        SbasFastCorrections, SbasGeoNav, SbasIgpDelay, SbasIgpMask, SbasIntegrity, SbasIonoDelays,
        SbasLongTermCorrections, SbasMixedFastCorrections, SbasPrnMask, SpareBits,
    };

    fn epoch(tow_s: f64) -> GnssWeekTow {
        GnssWeekTow::new(TimeScale::Gpst, 2400, tow_s).expect("valid epoch")
    }

    fn geo() -> GnssSatelliteId {
        sbas_prn_to_sat(120).expect("valid SBAS PRN")
    }

    fn gps(prn: u8) -> GnssSatelliteId {
        GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS PRN")
    }

    #[test]
    fn geo_exact_query_preserves_binary_reference_epoch() {
        let t0_j2000_s = 123_456_789.123_456_79;
        let state = SbasGeoState {
            position_ecef_m: [1.0, 2.0, 3.0],
            velocity_ecef_m_s: [4.0, 5.0, 6.0],
            acceleration_ecef_m_s2: [0.0; 3],
            clock_offset_s: 7.0,
            clock_drift_s_s: 1.0,
            t0_j2000_s,
            ura_index: 0,
        };
        let epoch = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t0_j2000_s)
            .expect("finite binary epoch");

        let (position, clock) = state
            .state_at_epoch_query(&epoch)
            .expect("binary reference epoch is finite");

        assert_eq!(position, state.position_ecef_m);
        assert_eq!(clock, state.clock_offset_s);
    }

    #[test]
    fn exact_freshness_covers_fast_long_term_and_geo_with_sub_ulp_queries() {
        let reference_seconds = 646_272_000_i64;
        let reference_j2000_s = reference_seconds as f64;
        let geo = geo();
        let sat = gps(1);
        let mut store = SbasCorrectionStore::new()
            .with_policy(crate::staleness::StalenessPolicy::seconds(90.0));
        let partition = store.partitions.entry(geo).or_default();
        partition.fast.insert(
            sat,
            Timed {
                value: SbasFastCorrection {
                    prc_m: 1.0,
                    rrc_m_s: 0.0,
                    udrei: 0,
                    t_of_j2000_s: reference_j2000_s,
                    iodf: 0,
                },
                epoch_j2000_s: reference_j2000_s,
            },
        );
        partition.long_term.insert(
            sat,
            Timed {
                value: SbasLongTermCorrection {
                    iode: 0,
                    delta_ecef_m: [0.0; 3],
                    delta_ecef_rate_m_s: [0.0; 3],
                    delta_af0_s: 0.0,
                    delta_af1_s_s: 0.0,
                    t0_j2000_s: reference_j2000_s,
                },
                epoch_j2000_s: reference_j2000_s,
            },
        );
        partition.geo_nav = Some(Timed {
            value: SbasGeoState {
                position_ecef_m: [1.0, 2.0, 3.0],
                velocity_ecef_m_s: [0.0; 3],
                acceleration_ecef_m_s2: [0.0; 3],
                clock_offset_s: 0.0,
                clock_drift_s_s: 0.0,
                t0_j2000_s: reference_j2000_s,
                ura_index: 0,
            },
            epoch_j2000_s: reference_j2000_s,
        });

        let at_limit = crate::astro::time::ExactEpoch::new(reference_seconds + 90, 0)
            .expect("valid limit epoch")
            .query();
        let twenty_ns_past = crate::astro::time::ExactEpoch::new(reference_seconds + 90, 0)
            .expect("valid 20 ns boundary")
            .query()
            .checked_add_binary_seconds(20.0e-9)
            .expect("finite offset");
        let one_attosecond_past = crate::astro::time::ExactEpoch::new(reference_seconds + 90, 1)
            .expect("valid one-attosecond boundary")
            .query();
        let twenty_ns_before = crate::astro::time::ExactEpoch::new(reference_seconds - 90, 0)
            .expect("valid 20 ns boundary")
            .query()
            .checked_sub_binary_seconds(20.0e-9)
            .expect("finite offset");
        assert_eq!(twenty_ns_past.j2000_seconds(), at_limit.j2000_seconds());
        assert_eq!(twenty_ns_before.j2000_seconds(), reference_j2000_s - 90.0);
        assert!(store
            .fresh_fast_at_epoch_query(geo, sat, &at_limit)
            .is_some());
        assert!(store
            .fresh_long_term_at_epoch_query(geo, sat, &at_limit)
            .is_some());
        assert!(store.fresh_geo_nav_at_epoch_query(geo, &at_limit).is_some());
        for query in [&twenty_ns_past, &one_attosecond_past] {
            assert!(store.fresh_fast_at_epoch_query(geo, sat, query).is_none());
            assert!(store
                .fresh_long_term_at_epoch_query(geo, sat, query)
                .is_none());
            assert!(store.fresh_geo_nav_at_epoch_query(geo, query).is_none());
        }
        assert!(store
            .fresh_fast_at_epoch_query(geo, sat, &twenty_ns_before)
            .is_none());
        assert!(store
            .fresh_long_term_at_epoch_query(geo, sat, &twenty_ns_before)
            .is_none());
        assert!(store
            .fresh_geo_nav_at_epoch_query(geo, &twenty_ns_before)
            .is_none());

        let twenty_seconds_before = crate::astro::time::ExactEpoch::new(reference_seconds - 20, 0)
            .expect("valid earlier query")
            .query();
        assert!(store
            .fresh_fast_at_epoch_query(geo, sat, &twenty_seconds_before)
            .is_some());
        assert!(store
            .fresh_long_term_at_epoch_query(geo, sat, &twenty_seconds_before)
            .is_some());
        assert!(store
            .fresh_geo_nav_at_epoch_query(geo, &twenty_seconds_before)
            .is_some());
    }

    #[test]
    fn disabled_deadline_uses_exact_inclusive_comparison() {
        let deadline_seconds = 646_272_000_i64;
        let deadline =
            crate::astro::time::ExactEpoch::new(deadline_seconds, 0).expect("valid deadline");
        let geo = geo();
        let mut store = SbasCorrectionStore::new();
        store
            .partitions
            .entry(geo)
            .or_default()
            .disabled_until_j2000_s = Some(deadline.j2000_seconds());

        let exactly_at_deadline = deadline.query();
        let one_attosecond_after = crate::astro::time::ExactEpoch::new(deadline_seconds, 1)
            .expect("valid offset query")
            .query();
        assert_eq!(
            exactly_at_deadline.j2000_seconds(),
            one_attosecond_after.j2000_seconds()
        );
        assert!(store.is_disabled_at_epoch_query(geo, &exactly_at_deadline));
        assert!(!store.is_disabled_at_epoch_query(geo, &one_attosecond_after));
    }

    fn mask_message() -> SbasMessage {
        let mut mask = [false; 210];
        mask[0] = true;
        mask[1] = true;
        SbasMessage::PrnMask(SbasPrnMask {
            preamble: 0x53,
            iodp: 1,
            mask,
            reserved: SpareBits::new(),
        })
    }

    #[test]
    fn sbas_prn_helpers_map_broadcast_to_slot_form() {
        assert_eq!(sbas_prn_to_sat(120), Some(geo()));
        assert_eq!(sat_to_sbas_prn(geo()), Some(120));
        assert_eq!(sbas_prn_to_sat(119), None);
    }

    /// Every broadcast PRN in the window round-trips to its slot and back, and
    /// the two values sitting just outside either end do not.
    #[test]
    fn sbas_prn_window_round_trips_and_stops_at_its_edges() {
        for broadcast_prn in 120..=158u16 {
            let sat = sbas_prn_to_sat(broadcast_prn)
                .unwrap_or_else(|| panic!("PRN {broadcast_prn} is inside the SBAS window"));
            assert_eq!(sat.system, GnssSystem::Sbas);
            assert_eq!(u16::from(sat.prn) + 100, broadcast_prn);
            assert_eq!(sat_to_sbas_prn(sat), Some(broadcast_prn));
        }
        for outside in [0u16, 1, 100, 119, 159, 160, 255, 355, u16::MAX] {
            assert_eq!(sbas_prn_to_sat(outside), None, "{outside}");
        }
    }

    /// The shared satellite-token range is 1..=99 for every constellation, so
    /// `S01`, `S19`, `S59` and `S99` are all now constructible identifiers. None
    /// of them names a broadcast PRN, and `sat_to_sbas_prn` must say so rather
    /// than return 101, 119, 159 or 199.
    #[test]
    fn sat_to_sbas_prn_rejects_slots_outside_the_broadcast_window() {
        for slot in [1u8, 2, 19, 59, 60, 99] {
            let sat = GnssSatelliteId::new(GnssSystem::Sbas, slot)
                .expect("the shared token range accepts S01..S99");
            assert_eq!(sat_to_sbas_prn(sat), None, "S{slot:02}");
        }
        for slot in 20..=58u8 {
            let sat = GnssSatelliteId::new(GnssSystem::Sbas, slot).expect("valid SBAS slot");
            assert_eq!(sat_to_sbas_prn(sat), Some(u16::from(slot) + 100));
        }
    }

    /// Other constellations never convert, however the id was built.
    #[test]
    fn sat_to_sbas_prn_rejects_other_constellations() {
        for system in [
            GnssSystem::Gps,
            GnssSystem::Glonass,
            GnssSystem::Galileo,
            GnssSystem::BeiDou,
            GnssSystem::Qzss,
            GnssSystem::Navic,
        ] {
            for prn in [1u8, 20, 30, 58, 99] {
                let sat = GnssSatelliteId::new(system, prn).expect("valid satellite token");
                assert_eq!(sat_to_sbas_prn(sat), None, "{system:?} {prn}");
            }
        }
    }

    /// `system` and `prn` are public and the derived `Deserialize` writes them
    /// straight through, so an id that never passed the constructor can reach
    /// this converter. Slot 0 would otherwise alias PRN 100, slot 100 would
    /// alias PRN 200 and slot 255 would alias PRN 355 - none of which exists.
    #[test]
    fn sat_to_sbas_prn_rejects_constructor_bypassing_struct_literals() {
        for prn in [0u8, 100, 255] {
            let bypass = GnssSatelliteId {
                system: GnssSystem::Sbas,
                prn,
            };
            assert!(
                GnssSatelliteId::new(GnssSystem::Sbas, prn).is_err(),
                "prn {prn} must not be constructible through new()"
            );
            assert_eq!(sat_to_sbas_prn(bypass), None, "prn {prn}");
        }
        // The same bypass on another constellation is refused by the system
        // check before the slot check ever runs.
        assert_eq!(
            sat_to_sbas_prn(GnssSatelliteId {
                system: GnssSystem::Gps,
                prn: 255,
            }),
            None
        );
    }

    /// The PRN mask layout is DO-229's: mask numbers 1..=37 are GPS, 38..=61
    /// GLONASS slot `n - 37` (R01..R24), 62..=119 future GNSS, 120..=158 SBAS.
    /// Position is `n - 1`. RTKLIB `decode_sbstype1` agrees only for 1..=61 and
    /// 120..=138; it reads 139..=182 as reserved and 183..=202 as QZSS. Widening
    /// the shared token range adds no position, so no extended slot such as
    /// `R28` has one, and position 63 is future GNSS, not `R27`.
    #[test]
    fn prn_mask_layout_follows_do_229() {
        let glonass =
            |slot| GnssSatelliteId::new(GnssSystem::Glonass, slot).expect("valid GLONASS slot");
        assert_eq!(mask_position_to_sat(0), Some(gps(1)));
        assert_eq!(mask_position_to_sat(31), Some(gps(32)));
        assert_eq!(mask_position_to_sat(32), Some(gps(33)));
        assert_eq!(mask_position_to_sat(36), Some(gps(37)));
        assert_eq!(mask_position_to_sat(37), Some(glonass(1)));
        assert_eq!(mask_position_to_sat(60), Some(glonass(24)));
        for position in [61, 62, 63, 64, 100, 118] {
            assert_eq!(mask_position_to_sat(position), None, "position {position}");
        }
        assert_eq!(mask_position_to_sat(119), Some(geo()));
        assert_eq!(
            mask_position_to_sat(157),
            Some(GnssSatelliteId::new(GnssSystem::Sbas, 58).expect("valid SBAS slot"))
        );
        for position in [158, 182, 192, 201, 209] {
            assert_eq!(mask_position_to_sat(position), None, "position {position}");
        }
    }

    /// An active mask bit that names no satellite keeps its place among the
    /// active bits. Corrections address satellites by that order, so dropping
    /// the bit would hand the correction after it to the wrong satellite.
    #[test]
    fn unassigned_mask_bits_keep_later_corrections_on_their_own_satellites() {
        let mut mask = [false; 210];
        mask[0] = true; // G01
        mask[70] = true; // mask number 71, future GNSS
        mask[119] = true; // SBAS PRN 120
        let mut store = SbasCorrectionStore::new();
        store
            .ingest(
                &SbasMessage::PrnMask(SbasPrnMask {
                    preamble: 0x53,
                    iodp: 1,
                    mask,
                    reserved: SpareBits::new(),
                }),
                geo(),
                epoch(10.0),
            )
            .unwrap();
        let mut prc = [0i16; 13];
        prc[0] = 8;
        prc[1] = 16;
        prc[2] = 24;
        store
            .ingest(
                &SbasMessage::FastCorrections(SbasFastCorrections {
                    preamble: 0x53,
                    message_type: 2,
                    iodf: 1,
                    iodp: 1,
                    prc,
                    udrei: [0u8; 13],
                    reserved: SpareBits::new(),
                }),
                geo(),
                epoch(20.0),
            )
            .unwrap();

        let g01 = store.fast(geo(), gps(1)).expect("G01 correction");
        assert_eq!(g01.prc_m.to_bits(), 1.0_f64.to_bits());
        let s20 = store.fast(geo(), geo()).expect("S20 correction");
        assert_eq!(
            s20.prc_m.to_bits(),
            3.0_f64.to_bits(),
            "the third active bit's correction reaches the third bit's satellite"
        );
        assert_eq!(
            store
                .unassigned_mask_corrections(geo())
                .and_then(|counts| counts.get(&71).copied()),
            Some(1),
            "the correction for mask number 71 is counted, not applied"
        );
    }

    /// A long-term record with mask index 0 is the fill of an unused record
    /// slot; it must not overwrite the first monitored satellite's correction.
    #[test]
    fn long_term_record_with_mask_index_zero_is_fill() {
        let mut store = SbasCorrectionStore::new();
        store.ingest(&mask_message(), geo(), epoch(10.0)).unwrap();
        let record = |monitored_index, delta_x| SbasLongTermRecord {
            monitored_index,
            iode: 7,
            delta_x,
            delta_y: 0,
            delta_z: 0,
            delta_x_rate: 0,
            delta_y_rate: 0,
            delta_z_rate: 0,
            delta_a_f0: 0,
            delta_a_f1: 0,
            time_of_day_s: None,
        };
        let half = |records| SbasLongTermHalf {
            velocity_code: false,
            iodp: 1,
            records,
            reserved: SpareBits(vec![(0, 1)]),
        };
        store
            .ingest(
                &SbasMessage::LongTermCorrections(SbasLongTermCorrections {
                    preamble: 0x53,
                    halves: [
                        half(vec![record(1, 8), record(0, 0)]),
                        half(vec![record(0, 0), record(0, 0)]),
                    ],
                }),
                geo(),
                epoch(20.0),
            )
            .unwrap();
        let g01 = store
            .long_term(geo(), gps(1))
            .expect("G01 long-term correction");
        assert_eq!(g01.delta_ecef_m[0].to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn fast_corrections_scale_and_derive_rrc_for_same_issue() {
        let mut store = SbasCorrectionStore::new();
        store.ingest(&mask_message(), geo(), epoch(10.0)).unwrap();
        let mut prc = [0i16; 13];
        let udrei = [0u8; 13];
        prc[0] = 8;
        let first = SbasMessage::FastCorrections(SbasFastCorrections {
            preamble: 0x53,
            message_type: 2,
            iodf: 1,
            iodp: 1,
            prc,
            udrei,
            reserved: SpareBits::new(),
        });
        store.ingest(&first, geo(), epoch(20.0)).unwrap();
        prc[0] = 16;
        let second = SbasMessage::FastCorrections(SbasFastCorrections {
            preamble: 0x9A,
            message_type: 2,
            iodf: 1,
            iodp: 1,
            prc,
            udrei,
            reserved: SpareBits::new(),
        });
        store.ingest(&second, geo(), epoch(28.0)).unwrap();
        let fast = store.fast(geo(), gps(1)).expect("fast correction");
        assert_eq!(fast.prc_m.to_bits(), 2.0_f64.to_bits());
        assert!((fast.rrc_m_s - 0.125).abs() < 1.0e-12);
    }

    #[test]
    fn udrei_withdraws_satellite() {
        let mut store = SbasCorrectionStore::new();
        store.ingest(&mask_message(), geo(), epoch(10.0)).unwrap();
        let prc = [0i16; 13];
        let mut udrei = [0u8; 13];
        udrei[0] = 15;
        let msg = SbasMessage::FastCorrections(SbasFastCorrections {
            preamble: 0x53,
            message_type: 2,
            iodf: 1,
            iodp: 1,
            prc,
            udrei,
            reserved: SpareBits::new(),
        });
        store.ingest(&msg, geo(), epoch(20.0)).unwrap();
        assert!(store.is_withdrawn(geo(), gps(1)));
    }

    fn fast_message(udrei0: u8, prc0: i16) -> SbasMessage {
        let mut prc = [0i16; 13];
        let mut udrei = [0u8; 13];
        prc[0] = prc0;
        udrei[0] = udrei0;
        SbasMessage::FastCorrections(SbasFastCorrections {
            preamble: 0x53,
            message_type: 2,
            iodf: 1,
            iodp: 1,
            prc,
            udrei,
            reserved: SpareBits::new(),
        })
    }

    fn integrity_message(iodf0: u8, udrei0: u8) -> SbasMessage {
        let mut udrei = [0u8; 51];
        udrei[0] = udrei0;
        SbasMessage::Integrity(SbasIntegrity {
            preamble: 0x53,
            iodf: [iodf0, 0, 0, 0],
            udrei,
            reserved: SpareBits::new(),
        })
    }

    /// RTKLIB `decode_sbstype2` keeps a UDREI 14 or 15 correction's range
    /// correction, epoch and IODF, and `decode_sbstype6` replaces its UDREI when
    /// the IODF matches, so `sbsfastcorr` corrects the satellite again with that
    /// range correction. A type 6 index of 14 or 15 withdraws it, and a later one
    /// below 14 restores it; one of another IODF changes nothing.
    #[test]
    fn integrity_index_restores_a_withdrawn_satellite() {
        let mut store = SbasCorrectionStore::new();
        store.ingest(&mask_message(), geo(), epoch(10.0)).unwrap();
        store
            .ingest(&fast_message(0, 8), geo(), epoch(20.0))
            .unwrap();
        store
            .ingest(&fast_message(14, 24), geo(), epoch(22.0))
            .unwrap();
        assert!(store.is_withdrawn(geo(), gps(1)));
        let kept = store
            .fast(geo(), gps(1))
            .expect("withdrawn correction kept");
        assert_eq!(kept.prc_m.to_bits(), 3.0_f64.to_bits());
        assert_eq!(kept.udrei, 14);
        assert_eq!(kept.t_of_j2000_s.to_bits(), epoch_j2000(22.0).to_bits());

        store
            .ingest(&integrity_message(2, 3), geo(), epoch(23.0))
            .unwrap();
        assert!(store.is_withdrawn(geo(), gps(1)), "another IODF");
        store
            .ingest(&integrity_message(1, 3), geo(), epoch(24.0))
            .unwrap();
        assert!(!store.is_withdrawn(geo(), gps(1)));
        let fast = store
            .fresh_fast(geo(), gps(1), epoch_j2000(25.0))
            .expect("restored correction");
        assert_eq!(fast.prc_m.to_bits(), 3.0_f64.to_bits());
        assert_eq!(fast.udrei, 3);

        store
            .ingest(&integrity_message(1, 15), geo(), epoch(26.0))
            .unwrap();
        assert!(store.is_withdrawn(geo(), gps(1)));
        store
            .ingest(&integrity_message(1, 0), geo(), epoch(27.0))
            .unwrap();
        assert!(!store.is_withdrawn(geo(), gps(1)));
    }

    fn epoch_j2000(tow_s: f64) -> f64 {
        epoch_to_j2000_s(epoch(tow_s))
    }

    /// A PRN mask of issue `iodp` that lists the GPS satellites `prns`.
    fn gps_mask(iodp: u8, prns: &[u8]) -> SbasMessage {
        let mut mask = [false; 210];
        for &prn in prns {
            mask[usize::from(prn) - 1] = true;
        }
        SbasMessage::PrnMask(SbasPrnMask {
            preamble: 0x53,
            iodp,
            mask,
            reserved: SpareBits::new(),
        })
    }

    /// A type 2 message of issues `iodf` and `iodp` whose leading slots carry
    /// the range corrections `prc` (in eighths of a metre) and UDREIs `udrei`.
    fn block0_fast(iodf: u8, iodp: u8, prc: &[i16], udrei: &[u8]) -> SbasMessage {
        let mut prc_all = [0i16; 13];
        let mut udrei_all = [0u8; 13];
        prc_all[..prc.len()].copy_from_slice(prc);
        udrei_all[..udrei.len()].copy_from_slice(udrei);
        SbasMessage::FastCorrections(SbasFastCorrections {
            preamble: 0x53,
            message_type: 2,
            iodf,
            iodp,
            prc: prc_all,
            udrei: udrei_all,
            reserved: SpareBits::new(),
        })
    }

    /// A type 7 message of issue `iodp`, no system latency, whose leading slots
    /// carry the degradation indicators `ai`.
    fn degradation(iodp: u8, ai: &[u8]) -> SbasMessage {
        let mut ai_all = [0u8; 51];
        ai_all[..ai.len()].copy_from_slice(ai);
        SbasMessage::FastDegradation(crate::sbas::message::SbasFastDegradation {
            preamble: 0x53,
            system_latency_s: 0,
            iodp,
            ai: ai_all,
            reserved: SpareBits(vec![(0, 2)]),
        })
    }

    /// A type 25 message of issue `iodp` with records for mask indices 1 to 4,
    /// record `i` carrying the IODE `iodes[i]`; indices past `iodes` are fill.
    fn long_term_message(iodp: u8, iodes: &[u8]) -> SbasMessage {
        let record = |index: usize| match iodes.get(index) {
            Some(&iode) => SbasLongTermRecord {
                monitored_index: u8::try_from(index + 1).unwrap(),
                iode,
                delta_x: i32::from(iode),
                delta_y: 0,
                delta_z: 0,
                delta_x_rate: 0,
                delta_y_rate: 0,
                delta_z_rate: 0,
                delta_a_f0: 0,
                delta_a_f1: 0,
                time_of_day_s: None,
            },
            None => SbasLongTermRecord {
                monitored_index: 0,
                iode: 0,
                delta_x: 0,
                delta_y: 0,
                delta_z: 0,
                delta_x_rate: 0,
                delta_y_rate: 0,
                delta_z_rate: 0,
                delta_a_f0: 0,
                delta_a_f1: 0,
                time_of_day_s: None,
            },
        };
        let half = |first: usize| SbasLongTermHalf {
            velocity_code: false,
            iodp,
            records: vec![record(first), record(first + 1)],
            reserved: SpareBits(vec![(0, 1)]),
        };
        SbasMessage::LongTermCorrections(SbasLongTermCorrections {
            preamble: 0x53,
            halves: [half(0), half(2)],
        })
    }

    /// RTKLIB `sbsfastcorr` and `sbslongcorr` look for a satellite among the
    /// slots of the latest PRN mask only. After a mask under a new IODP leaves
    /// G02 out, G02 has no fast or long-term correction, at the exact epoch too,
    /// is not withdrawn, and is not corrected on the long-term-only path either,
    /// while G01, which keeps its slot, keeps both. The stored corrections stay.
    #[test]
    fn a_satellite_the_new_prn_mask_leaves_out_has_no_correction() {
        let mut store = SbasCorrectionStore::new().allow_partial(true);
        store
            .ingest(&gps_mask(1, &[1, 2]), geo(), epoch(10.0))
            .unwrap();
        store
            .ingest(&block0_fast(1, 1, &[8, 16], &[0, 0]), geo(), epoch(20.0))
            .unwrap();
        store
            .ingest(&long_term_message(1, &[11, 12]), geo(), epoch(21.0))
            .unwrap();
        for sat in [gps(1), gps(2)] {
            assert!(store.fresh_fast(geo(), sat, epoch_j2000(24.0)).is_some());
            assert!(store
                .fresh_long_term(geo(), sat, epoch_j2000(24.0))
                .is_some());
        }

        store
            .ingest(&gps_mask(2, &[1]), geo(), epoch(25.0))
            .unwrap();
        let at_30 =
            crate::astro::time::ExactEpoch::from_binary_j2000_seconds(epoch_j2000(30.0)).unwrap();
        assert!(store.fresh_fast(geo(), gps(2), epoch_j2000(30.0)).is_none());
        assert!(store
            .fresh_fast_at_epoch_query(geo(), gps(2), &at_30)
            .is_none());
        assert!(store
            .fast_within_policy(geo(), gps(2), epoch_j2000(30.0))
            .is_none());
        assert!(store
            .fast_correction_variance_m2(geo(), gps(2), epoch_j2000(30.0))
            .is_none());
        assert!(store
            .fresh_long_term(geo(), gps(2), epoch_j2000(30.0))
            .is_none());
        assert!(store
            .fresh_long_term_at_epoch_query(geo(), gps(2), &at_30)
            .is_none());
        assert!(store
            .fresh_long_term(geo(), gps(2), epoch_j2000(1000.0))
            .is_none());
        assert!(!store.is_withdrawn(geo(), gps(2)));

        let fast = store
            .fresh_fast(geo(), gps(1), epoch_j2000(30.0))
            .expect("G01 keeps its slot");
        assert_eq!(fast.prc_m.to_bits(), 1.0_f64.to_bits());
        assert!(store
            .fresh_fast_at_epoch_query(geo(), gps(1), &at_30)
            .is_some());
        let long = store
            .fresh_long_term(geo(), gps(1), epoch_j2000(1000.0))
            .expect("G01 keeps its slot");
        assert_eq!(long.iode, 11);

        assert_eq!(
            store.fast(geo(), gps(2)).map(|fast| fast.prc_m.to_bits()),
            Some(2.0_f64.to_bits())
        );
        assert_eq!(
            store.long_term(geo(), gps(2)).map(|long| long.iode),
            Some(12)
        );
    }

    /// Departure from RTKLIB, a model defect there. RTKLIB keeps fast and
    /// long-term corrections and type 7 indicators by PRN-mask slot, so after a
    /// mask under a new IODP drops G02 and moves G03 from slot 2 to slot 1, it
    /// corrects G03 with slot 1's G02 correction (2 m with UDREI 14, which it
    /// refuses), G02's type 7 indicator and G02's long-term correction and IODE
    /// until corrections under the new IODP arrive. The store keeps G03's own:
    /// 3 m with UDREI 3, indicator 3 and IODE 13. A type 6 index applies to the
    /// satellite the new mask places at its slot, and to its own correction where
    /// the IODF matches. Corrections under the new IODP then replace G03's.
    #[test]
    fn a_satellite_the_new_prn_mask_moves_keeps_its_own_corrections() {
        let mut store = SbasCorrectionStore::new();
        store
            .ingest(&gps_mask(1, &[1, 2, 3]), geo(), epoch(10.0))
            .unwrap();
        store
            .ingest(&degradation(1, &[1, 2, 3]), geo(), epoch(11.0))
            .unwrap();
        store
            .ingest(
                &block0_fast(1, 1, &[8, 16, 24], &[0, 14, 3]),
                geo(),
                epoch(20.0),
            )
            .unwrap();
        store
            .ingest(&long_term_message(1, &[11, 12, 13]), geo(), epoch(21.0))
            .unwrap();
        assert!(store.is_withdrawn(geo(), gps(2)));

        store
            .ingest(&gps_mask(2, &[1, 3]), geo(), epoch(25.0))
            .unwrap();
        let t = epoch_j2000(30.0);
        assert!(!store.is_withdrawn(geo(), gps(2)), "G02 is not listed");
        assert!(!store.is_withdrawn(geo(), gps(3)));
        let fast = store.fresh_fast(geo(), gps(3), t).expect("G03's own");
        assert_eq!(fast.prc_m.to_bits(), 3.0_f64.to_bits());
        assert_eq!(fast.udrei, 3);
        assert_eq!(store.fresh_long_term(geo(), gps(3), t).unwrap().iode, 13);
        // `varfcorr(4) + degfcorr(3) t^2 / 2` with G03's indicator 3, 10 s after
        // its message.
        let variance: f64 = 0.2830 + 0.00012 * 10.0 * 10.0 / 2.0;
        assert_eq!(
            store
                .fast_correction_variance_m2(geo(), gps(3), t)
                .map(f64::to_bits),
            Some(variance.to_bits())
        );

        // Slot 1 is G03's under the new mask; IODF 1 is G03's own correction's.
        let mut udrei = [0u8; 51];
        udrei[1] = 15;
        store
            .ingest(
                &SbasMessage::Integrity(SbasIntegrity {
                    preamble: 0x53,
                    iodf: [1, 0, 0, 0],
                    udrei,
                    reserved: SpareBits::new(),
                }),
                geo(),
                epoch(26.0),
            )
            .unwrap();
        assert!(store.is_withdrawn(geo(), gps(3)));
        assert!(store.fresh_fast(geo(), gps(1), t).is_some());

        store
            .ingest(&block0_fast(2, 2, &[40, 48], &[1, 2]), geo(), epoch(27.0))
            .unwrap();
        store
            .ingest(&long_term_message(2, &[21, 23]), geo(), epoch(28.0))
            .unwrap();
        assert!(!store.is_withdrawn(geo(), gps(3)));
        let fast = store.fresh_fast(geo(), gps(3), t).expect("new correction");
        assert_eq!(fast.prc_m.to_bits(), 6.0_f64.to_bits());
        assert_eq!(fast.udrei, 2);
        assert_eq!(store.fresh_long_term(geo(), gps(3), t).unwrap().iode, 23);
    }

    /// A satellite a later mask lists again at the slot it had is corrected with
    /// its own corrections again while they are fresh, as RTKLIB reads that slot,
    /// which no message wrote while the mask that left the satellite out was
    /// active.
    #[test]
    fn a_satellite_a_later_prn_mask_lists_again_has_its_corrections_again() {
        let mut store = SbasCorrectionStore::new();
        store
            .ingest(&gps_mask(1, &[1, 2]), geo(), epoch(10.0))
            .unwrap();
        store
            .ingest(&block0_fast(1, 1, &[8, 16], &[0, 0]), geo(), epoch(20.0))
            .unwrap();
        store
            .ingest(&gps_mask(2, &[1]), geo(), epoch(21.0))
            .unwrap();
        assert!(store.fresh_fast(geo(), gps(2), epoch_j2000(22.0)).is_none());
        store
            .ingest(&gps_mask(3, &[1, 2]), geo(), epoch(23.0))
            .unwrap();
        let fast = store
            .fresh_fast(geo(), gps(2), epoch_j2000(24.0))
            .expect("G02 listed again");
        assert_eq!(fast.prc_m.to_bits(), 2.0_f64.to_bits());
    }

    /// Regression lock: the held arcsine of the pierce-point longitude, which
    /// RTKLIB cannot compute.
    ///
    /// A receiver at 80 N looking 5 degrees above its horizon, at the azimuth
    /// where `ionppp` turns to its across-the-pole branch, pierces the shell 90
    /// degrees of longitude away. There the exact sine of the longitude offset,
    /// `sin(ap) sin(az) / cos(lat_ipp)`, is 1 less a term of second order in the
    /// azimuth's distance from the turn, and rounding carries the computed sine
    /// one unit in the last place past 1: RTKLIB `ionppp` takes the arcsine of
    /// `1 + 2^-52`, a NaN longitude. The sine is held at 1 here, an offset of
    /// exactly π/2 on either branch. With the computed sine within `d` of the
    /// exact one, which is at most 1, the exact offset lies within
    /// `π/2 - asin(1 - d) = sqrt(2d) (1 + O(d))` of π/2, 2.1e-8 rad for `d` of
    /// one unit in the last place. The bits of the pierce point below are this
    /// library's result.
    #[test]
    fn pierce_longitude_is_held_where_rounding_carries_its_sine_past_one() {
        use core::f64::consts::{FRAC_PI_2, PI};
        let receiver = Wgs84Geodetic::new(80.0 * RTKLIB_D2R, -97.0 * RTKLIB_D2R, 0.0).unwrap();
        let elevation = 5.0 * RTKLIB_D2R;
        let azimuth = f64::from_bits(0x3fe9_9885_375b_4edc);
        let (ipp_lat, ipp_lon, obliquity) =
            rtklib_sbas_pierce_point(receiver, azimuth, elevation).expect("pierce point");

        // The arcsine argument as RTKLIB `ionppp` forms it.
        let rp = SBAS_EARTH_RADIUS_KM / (SBAS_EARTH_RADIUS_KM + SBAS_SHELL_HEIGHT_KM)
            * libm::cos(elevation);
        let ap = PI / 2.0 - elevation - libm::asin(rp);
        let sine = libm::sin(ap) * libm::sin(azimuth) / libm::cos(ipp_lat);
        assert_eq!(sine.to_bits(), (1.0 + f64::EPSILON).to_bits());
        assert!(libm::asin(sine).is_nan());

        assert_eq!(ipp_lon.to_bits(), (receiver.lon_rad + FRAC_PI_2).to_bits());
        assert_eq!(ipp_lat.to_bits(), 0x3ff6_4d7b_842f_214e);
        assert_eq!(ipp_lon.to_bits(), 0xbfbf_46bb_9c10_9320);
        assert_eq!(obliquity.to_bits(), 0x4008_533a_1ac8_1b4f);

        let point = |lat_deg: f64, lon_deg: f64, vertical_delay_m: f64| SbasIgp {
            lat_deg,
            lon_deg,
            vertical_delay_m,
            give_variance_m2: Some(0.5),
            t0_j2000_s: 0.0,
        };
        let grid = SbasIonoGrid::new(
            vec![
                point(75.0, -10.0, 2.0),
                point(75.0, 0.0, 3.0),
                point(85.0, -90.0, 5.0),
                point(85.0, 0.0, 7.0),
            ],
            0,
        )
        .with_variance_model(SbasIonoVarianceModel::RtklibAgeScaled);
        let delay = grid
            .slant_delay_m(receiver, elevation, azimuth, F_L1_HZ)
            .expect("delay");
        let variance = grid
            .slant_variance_m2(receiver, elevation, azimuth, F_L1_HZ, 100.0)
            .expect("variance");
        // The pierce point is at 7 W: 2.3 m on the row at 75 N, and 5 + 2 * 83 / 90 m on
        // the one at 85 N. All GIVE variances are 0.5 m^2.
        let north = (ipp_lat.to_degrees() - 75.0) / 10.0;
        let vertical = 2.3 * (1.0 - north) + (5.0 + 166.0 / 90.0) * north;
        assert!((delay / (obliquity * vertical) - 1.0).abs() < 1.0e-14);
        let expected = obliquity * obliquity * 0.5 * 9.0e-8 * 100.0;
        assert!((variance / expected - 1.0).abs() < 1.0e-14);
    }

    #[test]
    fn igp_givei_15_is_not_added_to_grid() {
        let mut store = SbasCorrectionStore::new();
        let mut mask = [false; 201];
        mask[0] = true;
        mask[1] = true;
        let igp_mask = SbasMessage::IgpMask(SbasIgpMask {
            preamble: 0x53,
            band_number: 0,
            iodi: 2,
            mask,
            reserved: SpareBits(vec![(0, 4), (0, 1)]),
        });
        store.ingest(&igp_mask, geo(), epoch(0.0)).unwrap();
        let mut entries: [SbasIgpDelay; 15] = core::array::from_fn(|_| SbasIgpDelay::default());
        entries[0] = SbasIgpDelay {
            vertical_delay: 8,
            givei: 0,
        };
        entries[1] = SbasIgpDelay {
            vertical_delay: 16,
            givei: 15,
        };
        let delays = SbasMessage::IonoDelays(SbasIonoDelays {
            preamble: 0x53,
            band_number: 0,
            block_id: 0,
            iodi: 2,
            entries,
            reserved: SpareBits(vec![(0, 7)]),
        });
        store.ingest(&delays, geo(), epoch(1.0)).unwrap();
        assert_eq!(store.iono_grid(geo()).unwrap().igps().len(), 1);
    }

    #[test]
    fn igp_locations_match_do229_fixture() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            band: u8,
            position: usize,
            lat_deg: Option<f64>,
            lon_deg: Option<f64>,
        }

        let fixtures: Vec<Fixture> =
            serde_json::from_str(include_str!("../../tests/fixtures/sbas_igp_locations.json"))
                .expect("valid IGP fixture");
        for fixture in fixtures {
            let got = igp_location(fixture.band, fixture.position);
            match (fixture.lat_deg, fixture.lon_deg) {
                (Some(lat), Some(lon)) => {
                    assert_eq!(got, Some((lat, lon)));
                }
                (None, None) => {
                    assert_eq!(got, None);
                }
                _ => panic!("fixture must contain both coordinates or neither"),
            }
        }
    }

    #[test]
    fn iono_grid_interpolates_four_points() {
        let grid = SbasIonoGrid::new(
            vec![
                SbasIgp {
                    lat_deg: 0.0,
                    lon_deg: 0.0,
                    vertical_delay_m: 1.0,
                    give_variance_m2: None,
                    t0_j2000_s: 0.0,
                },
                SbasIgp {
                    lat_deg: 0.0,
                    lon_deg: 5.0,
                    vertical_delay_m: 2.0,
                    give_variance_m2: None,
                    t0_j2000_s: 0.0,
                },
                SbasIgp {
                    lat_deg: 5.0,
                    lon_deg: 0.0,
                    vertical_delay_m: 3.0,
                    give_variance_m2: None,
                    t0_j2000_s: 0.0,
                },
                SbasIgp {
                    lat_deg: 5.0,
                    lon_deg: 5.0,
                    vertical_delay_m: 4.0,
                    give_variance_m2: None,
                    t0_j2000_s: 0.0,
                },
            ],
            0,
        );
        // A zenith look from the centre of the cell pierces the shell within an
        // ulp of the receiver, where each corner weighs a quarter. The bits of
        // this path are pinned to RTKLIB `sbsioncorr` by
        // `tests/sbas_rtklib_corrections.rs`.
        let receiver = Wgs84Geodetic::new(2.5_f64.to_radians(), 2.5_f64.to_radians(), 0.0).unwrap();
        let delay = grid
            .slant_delay_m(receiver, core::f64::consts::FRAC_PI_2, 0.0, F_L1_HZ)
            .unwrap();
        assert!((delay - 2.5).abs() < 1e-12, "{delay}");
    }

    /// RTKLIB `sbsioncorr`: each covering point's GIVE variance times `9e-8 |t - t0|`,
    /// interpolated with the delay's weights and mapped by the square of the obliquity
    /// factor. At a zenith look the obliquity factor is 1, and the pierce point is the
    /// receiver's, the centre of the cell, where each point weighs a quarter.
    #[test]
    fn iono_grid_variance_grows_with_each_point_age_as_rtklib_states_it() {
        let point = |lat_deg: f64, lon_deg: f64, givei: u8, t0_j2000_s: f64| SbasIgp {
            lat_deg,
            lon_deg,
            vertical_delay_m: 1.0,
            give_variance_m2: give_variance_m2_for_givei(givei),
            t0_j2000_s,
        };
        let grid = SbasIonoGrid::new(
            vec![
                point(0.0, 0.0, 3, 1000.0),
                point(0.0, 5.0, 5, 1100.0),
                point(5.0, 0.0, 7, 1200.0),
                point(5.0, 5.0, 9, 1300.0),
            ],
            0,
        )
        .with_variance_model(SbasIonoVarianceModel::RtklibAgeScaled);
        let receiver = Wgs84Geodetic::new(2.5_f64.to_radians(), 2.5_f64.to_radians(), 0.0).unwrap();
        let t_j2000_s = 1400.0;
        let got = grid
            .slant_variance_m2(
                receiver,
                core::f64::consts::FRAC_PI_2,
                0.0,
                F_L1_HZ,
                t_j2000_s,
            )
            .expect("the grid covers the pierce point");
        let expected = [(3, 1000.0), (5, 1100.0), (7, 1200.0), (9, 1300.0)]
            .iter()
            .map(|&(givei, t0_j2000_s)| {
                0.25 * give_variance_m2_for_givei(givei).unwrap() * 9e-8 * (t_j2000_s - t0_j2000_s)
            })
            .sum::<f64>();
        assert!(
            (got - expected).abs() <= 1e-12 * expected,
            "variance {got} m², RTKLIB {expected} m²"
        );
        // Points just given their delays state no variance yet.
        let fresh = SbasIonoGrid::new(
            vec![
                point(0.0, 0.0, 3, t_j2000_s),
                point(0.0, 5.0, 5, t_j2000_s),
                point(5.0, 0.0, 7, t_j2000_s),
                point(5.0, 5.0, 9, t_j2000_s),
            ],
            0,
        )
        .with_variance_model(SbasIonoVarianceModel::RtklibAgeScaled)
        .slant_variance_m2(
            receiver,
            core::f64::consts::FRAC_PI_2,
            0.0,
            F_L1_HZ,
            t_j2000_s,
        )
        .expect("covered");
        assert_eq!(fresh, 0.0);
    }

    /// RTKLIB `decode_longcorr1` scales the velocity deltas by `P2_11` and the
    /// clock drift by `P2_39`, and places the 13-bit time of day in 16 s units
    /// on the message day.
    #[test]
    fn velocity_code_long_term_record_uses_rtklib_scales() {
        let mut store = SbasCorrectionStore::new();
        store.ingest(&mask_message(), geo(), epoch(10.0)).unwrap();
        let record = SbasLongTermRecord {
            monitored_index: 1,
            iode: 7,
            delta_x: 8,
            delta_y: -8,
            delta_z: 0,
            delta_x_rate: 1,
            delta_y_rate: -128,
            delta_z_rate: 127,
            delta_a_f0: 1,
            delta_a_f1: -1,
            time_of_day_s: Some(2),
        };
        let half = SbasLongTermHalf {
            velocity_code: true,
            iodp: 1,
            records: vec![record],
            reserved: SpareBits::new(),
        };
        store
            .ingest(
                &SbasMessage::LongTermCorrections(SbasLongTermCorrections {
                    preamble: 0x53,
                    halves: [half.clone(), half],
                }),
                geo(),
                epoch(40.0),
            )
            .unwrap();
        let long = store.long_term(geo(), gps(1)).expect("G01 long-term");
        let p2_11 = 1.0 / 2048.0;
        assert_eq!(
            long.delta_ecef_rate_m_s.map(f64::to_bits),
            [p2_11, -128.0 * p2_11, 127.0 * p2_11].map(f64::to_bits)
        );
        assert_eq!(long.delta_ecef_m, [1.0, -1.0, 0.0]);
        assert_eq!(
            long.delta_af0_s.to_bits(),
            (1.0 / 2_147_483_648.0_f64).to_bits()
        );
        // RTKLIB's `P2_39` literal, 1.818989403545856E-12, is two units in the
        // last place below 2^-39.
        assert_eq!(RTKLIB_P2_39.to_bits(), 0x3d7f_ffff_ffff_fffe);
        assert_eq!(long.delta_af1_s_s.to_bits(), (-RTKLIB_P2_39).to_bits());
        assert_eq!(long.t0_j2000_s, epoch_to_j2000_s(epoch(32.0)));
    }

    /// RTKLIB moves `t = tod - tow % 86400` into (-43200, 43200]: a time of
    /// day exactly half a day before the epoch is placed half a day after it.
    #[test]
    fn geo_time_of_day_half_a_day_away_falls_after_the_epoch() {
        let mut store = SbasCorrectionStore::new();
        let nav = |time_of_day_s| {
            SbasMessage::GeoNav(SbasGeoNav {
                preamble: 0x9A,
                time_of_day_s,
                ura: 0,
                x_m: 0,
                y_m: 0,
                z_m: 0,
                x_rate_m_s: 0,
                y_rate_m_s: 0,
                z_rate_m_s: 0,
                x_accel_m_s2: 0,
                y_accel_m_s2: 0,
                z_accel_m_s2: 0,
                a_gf0_s: 0,
                a_gf1_s_s: 0,
                reserved: SpareBits(vec![(0, 8)]),
            })
        };
        // Noon of the week's first day; time of day 0 is midnight before and
        // after, both half a day away.
        let noon = epoch(43_200.0);
        store.ingest(&nav(0), geo(), noon).unwrap();
        let t0 = store.geo_nav(geo()).expect("GEO nav").t0_j2000_s;
        assert_eq!(t0, epoch_to_j2000_s(noon) + 43_200.0);

        // 16 s units: 2700 * 16 = 43200, noon itself.
        store.ingest(&nav(2700), geo(), noon).unwrap();
        let t0 = store.geo_nav(geo()).expect("GEO nav").t0_j2000_s;
        assert_eq!(t0, epoch_to_j2000_s(noon));

        // RTKLIB rounds the time of week first: 11:59:59.6 is decided as
        // noon, so time of day 0 falls at the next midnight, exactly, where
        // the unrounded epoch would have kept it at the midnight before.
        let almost_noon = epoch(43_199.6);
        store.ingest(&nav(0), geo(), almost_noon).unwrap();
        let t0 = store.geo_nav(geo()).expect("GEO nav").t0_j2000_s;
        assert_eq!(t0, epoch_to_j2000_s(epoch(86_400.0)));

        // 23:59:44 read one second after midnight is the day before.
        let after_midnight = epoch(86_401.0);
        store.ingest(&nav(5399), geo(), after_midnight).unwrap();
        let t0 = store.geo_nav(geo()).expect("GEO nav").t0_j2000_s;
        assert_eq!(t0, epoch_to_j2000_s(after_midnight) - 17.0);
    }

    #[test]
    fn igp_givei_15_withdraws_an_earlier_delay_for_the_point() {
        let mut store = SbasCorrectionStore::new();
        let mut mask = [false; 201];
        mask[0] = true;
        mask[1] = true;
        store
            .ingest(
                &SbasMessage::IgpMask(SbasIgpMask {
                    preamble: 0x53,
                    band_number: 0,
                    iodi: 2,
                    mask,
                    reserved: SpareBits(vec![(0, 4), (0, 1)]),
                }),
                geo(),
                epoch(0.0),
            )
            .unwrap();
        let delays = |givei: u8| {
            let mut entries: [SbasIgpDelay; 15] = core::array::from_fn(|_| SbasIgpDelay::default());
            entries[0] = SbasIgpDelay {
                vertical_delay: 8,
                givei: 0,
            };
            entries[1] = SbasIgpDelay {
                vertical_delay: 16,
                givei,
            };
            SbasMessage::IonoDelays(SbasIonoDelays {
                preamble: 0x53,
                band_number: 0,
                block_id: 0,
                iodi: 2,
                entries,
                reserved: SpareBits(vec![(0, 7)]),
            })
        };
        store.ingest(&delays(3), geo(), epoch(1.0)).unwrap();
        assert_eq!(store.iono_grid(geo()).unwrap().igps().len(), 2);
        store.ingest(&delays(15), geo(), epoch(2.0)).unwrap();
        let grid = store.iono_grid(geo()).unwrap();
        assert_eq!(grid.igps().len(), 1);
        assert_eq!(grid.igps()[0].vertical_delay_m, 1.0);
    }

    #[test]
    fn corrections_addressing_no_mask_block_are_refused() {
        let mut store = SbasCorrectionStore::new();
        store.ingest(&mask_message(), geo(), epoch(10.0)).unwrap();
        for message_type in [0, 1, 6, 63] {
            let fast = SbasMessage::FastCorrections(SbasFastCorrections {
                preamble: 0x53,
                message_type,
                iodf: 1,
                iodp: 1,
                prc: [8; 13],
                udrei: [0; 13],
                reserved: SpareBits::new(),
            });
            assert!(matches!(
                store.ingest(&fast, geo(), epoch(20.0)),
                Err(Error::SbasEncode(_))
            ));
        }
        assert!(store.fast(geo(), gps(1)).is_none());

        let mixed = SbasMessage::MixedCorrections(SbasMixedCorrections {
            preamble: 0x53,
            fast: SbasMixedFastCorrections {
                iodf: 1,
                iodp: 1,
                block_id: 4,
                prc: [8; 6],
                udrei: [0; 6],
                reserved: SpareBits(vec![(0, 4)]),
            },
            long_term: SbasLongTermHalf {
                velocity_code: false,
                iodp: 1,
                records: Vec::new(),
                reserved: SpareBits(vec![(0, 1)]),
            },
        });
        assert!(matches!(
            store.ingest(&mixed, geo(), epoch(20.0)),
            Err(Error::SbasEncode(_))
        ));
        assert!(store.fast(geo(), gps(1)).is_none());
    }

    /// An IGP mask over the band's points for which `set` holds.
    fn band_mask(band: u8, iodi: u8, set: impl Fn(usize) -> bool) -> SbasMessage {
        let mut mask = [false; 201];
        for (position, bit) in mask.iter_mut().enumerate() {
            *bit = igp_location(band, position).is_some() && set(position);
        }
        SbasMessage::IgpMask(SbasIgpMask {
            preamble: 0x53,
            band_number: band,
            iodi,
            mask,
            reserved: SpareBits(vec![(0, 4), (0, 1)]),
        })
    }

    /// The delay messages for every point of `mask`, entry `k` from `entry(k)`.
    fn band_delays(
        mask: &SbasMessage,
        iodi: u8,
        entry: impl Fn(usize) -> SbasIgpDelay,
    ) -> Vec<SbasMessage> {
        let SbasMessage::IgpMask(mask) = mask else {
            panic!("an IGP mask");
        };
        let count = mask.mask.iter().filter(|bit| **bit).count();
        (0..count.div_ceil(15))
            .map(|block| {
                let entries = core::array::from_fn(|i| {
                    let k = block * 15 + i;
                    if k < count {
                        entry(k)
                    } else {
                        SbasIgpDelay::default()
                    }
                });
                SbasMessage::IonoDelays(SbasIonoDelays {
                    preamble: 0x53,
                    band_number: mask.band_number,
                    block_id: u8::try_from(block).unwrap(),
                    iodi,
                    entries,
                    reserved: SpareBits(vec![(0, 7)]),
                })
            })
            .collect()
    }

    fn delay_entry(vertical_delay: u16, givei: u8) -> SbasIgpDelay {
        SbasIgpDelay {
            vertical_delay,
            givei,
        }
    }

    fn ingest_all(store: &mut SbasCorrectionStore, messages: &[SbasMessage], tow_s: f64) {
        for message in messages {
            store.ingest(message, geo(), epoch(tow_s)).unwrap();
        }
    }

    fn zenith_delay_m(store: &SbasCorrectionStore, lat_deg: f64, lon_deg: f64) -> Option<f64> {
        let receiver = Wgs84Geodetic::new(lat_deg * RTKLIB_D2R, lon_deg * RTKLIB_D2R, 0.0).unwrap();
        store
            .iono_grid(geo())?
            .slant_delay_m(receiver, core::f64::consts::FRAC_PI_2, 0.0, F_L1_HZ)
    }

    fn listed(points: &[SbasIgp], lat_deg: f64, lon_deg: f64) -> Option<&SbasIgp> {
        points
            .iter()
            .find(|p| p.lat_deg == lat_deg && p.lon_deg == lon_deg)
    }

    /// RTKLIB `decode_sbstype18` sets the IODI of its own band only, and
    /// `decode_sbstype26` writes only the table of its band: delays of band 1
    /// under its IODI 2 leave band 0's delays under IODI 1 in use. The cell
    /// around 2.5 N 167.5 W has its four corners in band 0.
    #[test]
    fn bands_keep_their_delays_under_their_own_iodi() {
        let mut store = SbasCorrectionStore::new();
        let band0 = band_mask(0, 1, |_| true);
        let band1 = band_mask(1, 2, |_| true);
        store.ingest(&band0, geo(), epoch(10.0)).unwrap();
        store.ingest(&band1, geo(), epoch(11.0)).unwrap();
        ingest_all(
            &mut store,
            &band_delays(&band0, 1, |_| delay_entry(16, 3)),
            20.0,
        );
        let before = zenith_delay_m(&store, 2.5, -167.5).expect("band 0 delay");
        assert!((before - 2.0).abs() < 1e-12, "{before}");

        ingest_all(
            &mut store,
            &band_delays(&band1, 2, |_| delay_entry(24, 3)),
            30.0,
        );
        let after = zenith_delay_m(&store, 2.5, -167.5).expect("band 0 delay after band 1");
        assert_eq!(after.to_bits(), before.to_bits());
        let band1_delay = zenith_delay_m(&store, 2.5, -127.5).expect("band 1 delay");
        assert!((band1_delay - 3.0).abs() < 1e-12, "{band1_delay}");
        let grid = store.iono_grid(geo()).unwrap();
        assert_eq!(grid.iodi, 2);
        assert_eq!(
            listed(grid.igps(), 0.0, -170.0).unwrap().vertical_delay_m,
            2.0
        );
        assert!(grid.variance_at_ipp(2.5, -167.5).is_some());
        assert_eq!(
            listed(grid.igps(), 0.0, -130.0).unwrap().vertical_delay_m,
            3.0
        );

        // Band 0's delays under IODI 1 are still taken.
        ingest_all(
            &mut store,
            &band_delays(&band0, 1, |_| delay_entry(32, 3)),
            40.0,
        );
        let band0_delay = zenith_delay_m(&store, 2.5, -167.5).unwrap();
        assert!((band0_delay - 4.0).abs() < 1e-12, "{band0_delay}");
        assert_eq!(
            zenith_delay_m(&store, 2.5, -127.5).unwrap().to_bits(),
            band1_delay.to_bits()
        );
        assert_eq!(store.iono_grid(geo()).unwrap().iodi, 1);
    }

    /// A band's new mask keeps reading the entries whose point keeps its index
    /// among the masked points, as RTKLIB `decode_sbstype18` keeps them, and sets
    /// the others aside, which RTKLIB reads at the point now at their index.
    /// Delays under the band's earlier IODI are refused, as RTKLIB
    /// `decode_sbstype26` refuses them.
    #[test]
    fn a_new_mask_keeps_the_entries_whose_point_keeps_its_index() {
        let last = (0..201)
            .rev()
            .find(|&p| igp_location(0, p).is_some())
            .unwrap();
        let mut store = SbasCorrectionStore::new();
        let first = band_mask(0, 1, |p| p != last);
        store.ingest(&first, geo(), epoch(10.0)).unwrap();
        ingest_all(
            &mut store,
            &band_delays(&first, 1, |_| delay_entry(16, 3)),
            20.0,
        );
        let delay = zenith_delay_m(&store, 2.5, -167.5).unwrap();

        // Adding the last point leaves every earlier point at its index.
        let grown = band_mask(0, 2, |_| true);
        store.ingest(&grown, geo(), epoch(30.0)).unwrap();
        assert_eq!(
            zenith_delay_m(&store, 2.5, -167.5).unwrap().to_bits(),
            delay.to_bits()
        );
        ingest_all(
            &mut store,
            &band_delays(&first, 1, |_| delay_entry(40, 3)),
            40.0,
        );
        assert_eq!(
            zenith_delay_m(&store, 2.5, -167.5).unwrap().to_bits(),
            delay.to_bits()
        );
        let count = store.iono_grid(geo()).unwrap().igps().len();

        // Removing the first point moves every other point to the index before
        // its own.
        let shifted = band_mask(0, 3, |p| p != 0);
        store.ingest(&shifted, geo(), epoch(50.0)).unwrap();
        let grid = store.iono_grid(geo()).unwrap();
        assert!(count > 150);
        assert!(grid.igps().is_empty() && grid.unavailable_igps().is_empty());
        assert_eq!(zenith_delay_m(&store, 2.5, -167.5), None);
        ingest_all(
            &mut store,
            &band_delays(&grown, 2, |_| delay_entry(40, 3)),
            60.0,
        );
        assert_eq!(zenith_delay_m(&store, 2.5, -167.5), None);
        ingest_all(
            &mut store,
            &band_delays(&shifted, 3, |_| delay_entry(24, 3)),
            70.0,
        );
        let delay = zenith_delay_m(&store, 2.5, -167.5).unwrap();
        assert!((delay - 3.0).abs() < 1e-12, "{delay}");
    }

    /// A point that band 0 and band 9 both carry is listed with band 9's entry,
    /// usable or not, once a mask change sets band 0's later entry aside; a point
    /// only band 0 carries is listed nowhere.
    #[test]
    fn a_removed_entry_leaves_the_point_to_the_other_band() {
        let mut store = SbasCorrectionStore::new();
        let band9 = band_mask(9, 0, |_| true);
        let band0 = band_mask(0, 1, |_| true);
        store.ingest(&band9, geo(), epoch(1.0)).unwrap();
        store.ingest(&band0, geo(), epoch(2.0)).unwrap();
        let SbasMessage::IgpMask(mask9) = &band9 else {
            unreachable!()
        };
        let band9_points: Vec<(f64, f64)> = (0..201)
            .filter(|&p| mask9.mask[p])
            .map(|p| igp_location(9, p).unwrap())
            .collect();
        let withheld = band9_points
            .iter()
            .position(|&point| point == (65.0, -180.0))
            .expect("band 9 carries 65 N 180 W");
        ingest_all(
            &mut store,
            &band_delays(&band9, 0, |k| {
                if k == withheld {
                    delay_entry(8, 15)
                } else {
                    delay_entry(8, 2)
                }
            }),
            10.0,
        );
        ingest_all(
            &mut store,
            &band_delays(&band0, 1, |_| delay_entry(16, 3)),
            20.0,
        );
        let grid = store.iono_grid(geo()).unwrap();
        assert_eq!(
            listed(grid.igps(), 65.0, -170.0).unwrap().vertical_delay_m,
            2.0
        );
        assert_eq!(
            listed(grid.igps(), 65.0, -180.0).unwrap().vertical_delay_m,
            2.0
        );
        assert!(grid.unavailable_igps().is_empty());

        store
            .ingest(&band_mask(0, 2, |p| p != 0), geo(), epoch(30.0))
            .unwrap();
        let grid = store.iono_grid(geo()).unwrap();
        let kept = listed(grid.igps(), 65.0, -170.0).expect("band 9's entry");
        assert_eq!(kept.vertical_delay_m, 1.0);
        assert_eq!(kept.t0_j2000_s, epoch_to_j2000_s(epoch(10.0)));
        assert!(listed(grid.igps(), 65.0, -180.0).is_none());
        let unavailable = grid.unavailable_igps();
        assert_eq!(unavailable.len(), 1);
        assert_eq!(
            (unavailable[0].lat_deg, unavailable[0].lon_deg),
            (65.0, -180.0)
        );
        assert_eq!(
            (unavailable[0].vertical_delay, unavailable[0].givei),
            (8, 15)
        );
        assert!(listed(grid.igps(), 0.0, -170.0).is_none());
        assert_eq!(grid.igps().len(), band9_points.len() - 1);
    }

    /// The index names the place of every listed point and of no other, after random masks
    /// and delays, in a frozen copy and in a grid built from the list.
    #[test]
    fn the_index_follows_the_lists_through_masks_and_delays() {
        let check = |grid: &SbasIonoGrid| {
            let mut listed = 0;
            for lat in (-85..=85).step_by(5) {
                for lon in (-180..180).step_by(5) {
                    let at =
                        |lat_deg, lon_deg| (lat_deg, lon_deg) == (f64::from(lat), f64::from(lon));
                    let usable = grid.igps.iter().position(|p| at(p.lat_deg, p.lon_deg));
                    let other = grid
                        .unavailable
                        .iter()
                        .position(|p| at(p.lat_deg, p.lon_deg));
                    let place = usable.map(Place::Usable).or(other.map(Place::Unavailable));
                    assert_eq!(grid.index.get((lat, lon)), place);
                    listed += usize::from(place.is_some());
                }
            }
            assert_eq!(listed, grid.igps.len() + grid.unavailable.len());
        };
        let mut state = 88_172_645_463_325_252_u64;
        let mut below = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % bound
        };
        let mut store = SbasCorrectionStore::new();
        let mut masked = [0; 11];
        let mut unavailable = 0;
        for step in 0..600 {
            let band = below(11) as u8;
            let message = if step < 11 || below(12) == 0 {
                let band = if step < 11 { step as u8 } else { band };
                let keep = 40 + below(61);
                let mask: [bool; 201] = core::array::from_fn(|position| {
                    igp_location(band, position).is_some() && below(100) < keep
                });
                masked[usize::from(band)] = mask.iter().filter(|&&set| set).count() as u64;
                SbasMessage::IgpMask(SbasIgpMask {
                    preamble: 0x53,
                    band_number: band,
                    iodi: 0,
                    mask,
                    reserved: SpareBits(vec![(0, 4), (0, 1)]),
                })
            } else {
                let blocks = masked[usize::from(band)].div_ceil(15).max(1);
                SbasMessage::IonoDelays(SbasIonoDelays {
                    preamble: 0x53,
                    band_number: band,
                    block_id: below(blocks) as u8,
                    iodi: 0,
                    entries: core::array::from_fn(|_| SbasIgpDelay {
                        vertical_delay: if below(9) == 0 {
                            511
                        } else {
                            below(500) as u16
                        },
                        givei: below(16) as u8,
                    }),
                    reserved: SpareBits(vec![(0, 7)]),
                })
            };
            store.ingest(&message, geo(), epoch(step as f64)).unwrap();
            if let Some(grid) = store.iono_grid(geo()) {
                if step % 7 == 0 {
                    check(grid);
                    check(&grid.clone());
                    check(&SbasIonoGrid::new(grid.igps.clone(), 0));
                    unavailable = unavailable.max(grid.unavailable.len());
                }
            }
        }
        assert!(unavailable > 50, "{unavailable}");
    }

    /// The first of two entries for one point counts, longitudes may be whole turns apart,
    /// and points off the grid are not found. Equality and `Debug` show the lists alone.
    #[test]
    fn a_grid_from_a_list_finds_its_points_by_whole_degrees() {
        let point = |lat_deg: f64, lon_deg: f64, vertical_delay_m: f64| SbasIgp {
            lat_deg,
            lon_deg,
            vertical_delay_m,
            give_variance_m2: Some(0.5),
            t0_j2000_s: 0.0,
        };
        let grid = SbasIonoGrid::new(
            vec![
                point(f64::NAN, 5.0, 9.0),
                point(0.0, 2.5, 9.0),
                point(0.0, 360.0 * 40.0, 1.0),
                point(0.0, 0.0, 9.0),
                point(0.0, -355.0, 2.0),
                point(5.0, 0.0, 3.0),
                point(5.0, 5.0, 4.0),
            ],
            0,
        );
        assert_eq!(grid.index.get((0, 0)), Some(Place::Usable(2)));
        assert_eq!(grid.index.get((0, 5)), Some(Place::Usable(4)));
        let receiver = Wgs84Geodetic::new(2.5_f64.to_radians(), 2.5_f64.to_radians(), 0.0).unwrap();
        let delay = grid
            .slant_delay_m(receiver, core::f64::consts::FRAC_PI_2, 0.0, F_L1_HZ)
            .unwrap();
        assert!((delay - 2.5).abs() < 1.0e-12, "{delay}");

        let one = SbasIonoGrid::new(vec![point(0.0, 0.0, 1.0)], 3);
        let mut other = one.clone();
        other.index = PointIndex::default();
        assert_eq!(one, other);
        assert_eq!(
            format!("{one:?}"),
            "SbasIonoGrid { igps: [SbasIgp { lat_deg: 0.0, lon_deg: 0.0, vertical_delay_m: 1.0, \
             give_variance_m2: Some(0.5), t0_j2000_s: 0.0 }], unavailable: [], band_entries: [], \
             band_masks: {}, entries_written: 0, iodi: 3, variance_model: Do229 }"
        );
    }

    /// A band's mask that drops points and is restored before the band's delays
    /// are sent again. RTKLIB `decode_sbstype18` leaves every entry in the band's
    /// table, and once the restored mask places each entry's point at its index
    /// again, reads the entry there with its delay, GIVE and epoch.
    /// The smaller mask leaves out band 0's first point, which gives every other
    /// entry's index to another point, and its 145 W column, whose entries it
    /// leaves past its points. Band 9 also carries 65 N 170 W, and lists it
    /// while band 0's entry is set aside.
    #[test]
    fn a_mask_that_shrinks_and_is_restored_reads_the_band_entries_again() {
        let mut store = SbasCorrectionStore::new();
        let band9 = band_mask(9, 0, |_| true);
        let full = band_mask(0, 1, |_| true);
        store.ingest(&band9, geo(), epoch(1.0)).unwrap();
        store.ingest(&full, geo(), epoch(2.0)).unwrap();
        ingest_all(
            &mut store,
            &band_delays(&band9, 0, |_| delay_entry(8, 2)),
            10.0,
        );
        ingest_all(
            &mut store,
            &band_delays(&full, 1, |k| {
                if k == 50 {
                    delay_entry(8, 15)
                } else {
                    delay_entry(16 + u16::try_from(k % 7).unwrap(), 3)
                }
            }),
            20.0,
        );
        let cells = [
            (2.5, -167.5),
            (52.5, -147.5),
            (-52.5, -177.5),
            (70.0, -175.0),
        ];
        let zenith_bits = |store: &SbasCorrectionStore| -> Vec<Option<u64>> {
            cells
                .iter()
                .map(|&(lat, lon)| zenith_delay_m(store, lat, lon).map(f64::to_bits))
                .collect()
        };
        let before = zenith_bits(&store);
        assert!(before.iter().all(Option::is_some));
        let grid = store.iono_grid(geo()).unwrap();
        let listed_before = grid.igps().to_vec();
        let unavailable_before = grid.unavailable_igps().to_vec();
        assert_eq!(
            unavailable_before
                .iter()
                .map(|p| (p.lat_deg, p.lon_deg))
                .collect::<Vec<_>>(),
            [(55.0, -175.0)]
        );

        let smaller = band_mask(0, 2, |p| {
            p != 0 && igp_location(0, p).is_some_and(|(_, lon)| lon != -145.0)
        });
        store.ingest(&smaller, geo(), epoch(30.0)).unwrap();
        assert_eq!(zenith_delay_m(&store, 2.5, -167.5), None);
        assert_eq!(zenith_delay_m(&store, 52.5, -147.5), None);
        let band9_delay = zenith_delay_m(&store, 70.0, -175.0).expect("band 9's delay");
        assert!((band9_delay - 1.0).abs() < 1e-12, "{band9_delay}");
        let grid = store.iono_grid(geo()).unwrap();
        let kept = listed(grid.igps(), 65.0, -170.0).expect("band 9's entry");
        assert_eq!(kept.t0_j2000_s, epoch_to_j2000_s(epoch(10.0)));
        assert!(listed(grid.igps(), 0.0, -170.0).is_none());
        assert!(grid.unavailable_igps().is_empty());

        store
            .ingest(&band_mask(0, 3, |_| true), geo(), epoch(40.0))
            .unwrap();
        assert_eq!(zenith_bits(&store), before);
        let grid = store.iono_grid(geo()).unwrap();
        assert_eq!(grid.igps().len(), listed_before.len());
        for point in &listed_before {
            assert_eq!(
                listed(grid.igps(), point.lat_deg, point.lon_deg),
                Some(point)
            );
        }
        assert_eq!(grid.unavailable_igps(), unavailable_before.as_slice());
    }

    /// A band's mask that is changed and reverted before the band's delays are
    /// sent again. The first mask leaves out band 0's point at position 5; the
    /// second leaves out the first mask's point at index 100 instead, which
    /// gives the indices 5 to 99 to other points, and one block of delays
    /// follows under it. Once the first mask is back, RTKLIB reads every entry
    /// the first mask's delays left at the point they were sent for again. The
    /// block's entries at indices 0 to 4 are for the points the first mask
    /// places there; those at 5 to 14 are for the points the second mask placed
    /// there, and RTKLIB reads them at the point the first mask places at their
    /// index, which is not done here.
    #[test]
    fn a_mask_that_changes_and_is_reverted_reads_the_band_entries_again() {
        let mut store = SbasCorrectionStore::new();
        let first = band_mask(0, 1, |p| p != 5);
        store.ingest(&first, geo(), epoch(10.0)).unwrap();
        ingest_all(
            &mut store,
            &band_delays(&first, 1, |k| {
                delay_entry(16 + u16::try_from(k % 5).unwrap(), 3)
            }),
            20.0,
        );
        // The cell's corners are at positions 39, 40, 64 and 65.
        let delay = zenith_delay_m(&store, 2.5, -172.5).expect("first delays");
        assert!(zenith_delay_m(&store, 2.5, -177.5).is_some());
        let SbasMessage::IgpMask(first_mask) = &first else {
            unreachable!()
        };
        let dropped = active_igp_positions(first_mask)[100];
        let changed = band_mask(0, 2, |p| p != dropped);
        store.ingest(&changed, geo(), epoch(30.0)).unwrap();
        assert_eq!(zenith_delay_m(&store, 2.5, -172.5), None);
        let block = band_delays(&changed, 2, |_| delay_entry(40, 3));
        ingest_all(&mut store, &block[..1], 40.0);

        store
            .ingest(&band_mask(0, 3, |p| p != 5), geo(), epoch(50.0))
            .unwrap();
        assert_eq!(
            zenith_delay_m(&store, 2.5, -172.5).map(f64::to_bits),
            Some(delay.to_bits())
        );
        let grid = store.iono_grid(geo()).unwrap();
        let (lat, lon) = igp_location(0, 39).unwrap();
        let restored = listed(grid.igps(), lat, lon).expect("restored entry");
        assert_eq!(restored.t0_j2000_s, epoch_to_j2000_s(epoch(20.0)));
        for position in 0..5 {
            let (lat, lon) = igp_location(0, position).unwrap();
            let point = listed(grid.igps(), lat, lon).expect("second mask's delay");
            assert_eq!(point.vertical_delay_m, 5.0);
            assert_eq!(point.t0_j2000_s, epoch_to_j2000_s(epoch(40.0)));
        }
        // Positions 13 and 14, 0 and 5 N at 180 W, are among the points whose
        // index holds an entry for another point.
        for position in 5..=15 {
            let (lat, lon) = igp_location(0, position).unwrap();
            assert!(listed(grid.igps(), lat, lon).is_none(), "{position}");
        }
        assert_eq!(zenith_delay_m(&store, 2.5, -177.5), None);
    }

    /// DO-229 defines a vertical delay of 511 as "do not use": the point is
    /// not stored as 63.875 m, an earlier delay for it is withdrawn, the raw
    /// entry is kept with its reason, and a later usable entry restores it.
    #[test]
    fn igp_vertical_delay_511_is_do_not_use() {
        let mut store = SbasCorrectionStore::new();
        let mut mask = [false; 201];
        mask[0] = true;
        mask[1] = true;
        store
            .ingest(
                &SbasMessage::IgpMask(SbasIgpMask {
                    preamble: 0x53,
                    band_number: 0,
                    iodi: 2,
                    mask,
                    reserved: SpareBits(vec![(0, 4), (0, 1)]),
                }),
                geo(),
                epoch(0.0),
            )
            .unwrap();
        let delays = |second: SbasIgpDelay| {
            let mut entries: [SbasIgpDelay; 15] = core::array::from_fn(|_| SbasIgpDelay::default());
            entries[0] = SbasIgpDelay {
                vertical_delay: 8,
                givei: 0,
            };
            entries[1] = second;
            SbasMessage::IonoDelays(SbasIonoDelays {
                preamble: 0x53,
                band_number: 0,
                block_id: 0,
                iodi: 2,
                entries,
                reserved: SpareBits(vec![(0, 7)]),
            })
        };
        let usable = SbasIgpDelay {
            vertical_delay: 16,
            givei: 3,
        };
        store
            .ingest(&delays(usable.clone()), geo(), epoch(1.0))
            .unwrap();
        assert_eq!(store.iono_grid(geo()).unwrap().igps().len(), 2);

        for (entry, reason) in [
            (
                SbasIgpDelay {
                    vertical_delay: 511,
                    givei: 3,
                },
                SbasIgpUnavailableReason::DoNotUse,
            ),
            (
                SbasIgpDelay {
                    vertical_delay: 511,
                    givei: 15,
                },
                SbasIgpUnavailableReason::DoNotUse,
            ),
            (
                SbasIgpDelay {
                    vertical_delay: 16,
                    givei: 15,
                },
                SbasIgpUnavailableReason::NotMonitored,
            ),
        ] {
            store
                .ingest(&delays(usable.clone()), geo(), epoch(1.0))
                .unwrap();
            store
                .ingest(&delays(entry.clone()), geo(), epoch(2.0))
                .unwrap();
            let grid = store.iono_grid(geo()).unwrap();
            assert_eq!(grid.igps().len(), 1);
            assert_eq!(grid.igps()[0].vertical_delay_m, 1.0);
            assert!(grid.igps().iter().all(|p| p.vertical_delay_m != 63.875));
            let unavailable = grid.unavailable_igps();
            assert_eq!(unavailable.len(), 1);
            assert_eq!(unavailable[0].vertical_delay, entry.vertical_delay);
            assert_eq!(unavailable[0].givei, entry.givei);
            assert_eq!(unavailable[0].reason, reason);
        }

        store.ingest(&delays(usable), geo(), epoch(3.0)).unwrap();
        let grid = store.iono_grid(geo()).unwrap();
        assert_eq!(grid.igps().len(), 2);
        assert!(grid.unavailable_igps().is_empty());
    }

    /// Ingest applies the encoder's validation, so a hand-built long-term
    /// half the wire cannot carry changes nothing: no rate, clock drift or
    /// time of day from a record without the velocity code, no invented
    /// reference time for a velocity record without one, and no record count
    /// the velocity code does not carry.
    #[test]
    fn long_term_halves_the_wire_cannot_carry_are_refused() {
        let record = |monitored_index| SbasLongTermRecord {
            monitored_index,
            iode: 7,
            delta_x: 8,
            delta_y: 0,
            delta_z: 0,
            delta_x_rate: 0,
            delta_y_rate: 0,
            delta_z_rate: 0,
            delta_a_f0: 0,
            delta_a_f1: 0,
            time_of_day_s: None,
        };
        let half = |velocity_code, records| SbasLongTermHalf {
            velocity_code,
            iodp: 1,
            records,
            reserved: if velocity_code {
                SpareBits::new()
            } else {
                SpareBits(vec![(0, 1)])
            },
        };
        let good = || half(false, vec![record(0), record(0)]);

        let mut with_rate = record(1);
        with_rate.delta_x_rate = 4;
        let mut with_drift = record(1);
        with_drift.delta_a_f1 = 1;
        let mut with_time = record(1);
        with_time.time_of_day_s = Some(2);
        let refused = [
            half(false, vec![with_rate, record(0)]),
            half(false, vec![with_drift, record(0)]),
            half(false, vec![with_time, record(0)]),
            half(true, vec![record(1)]),
            half(false, vec![record(1)]),
            half(false, vec![record(1), record(0), record(0)]),
            half(true, Vec::new()),
        ];
        for bad in refused {
            let mut store = SbasCorrectionStore::new();
            store.ingest(&mask_message(), geo(), epoch(10.0)).unwrap();
            let message = SbasMessage::LongTermCorrections(SbasLongTermCorrections {
                preamble: 0x53,
                halves: [bad.clone(), good()],
            });
            assert!(
                matches!(
                    store.ingest(&message, geo(), epoch(20.0)),
                    Err(Error::SbasEncode(_))
                ),
                "expected {bad:?} to be refused"
            );
            assert!(store.long_term(geo(), gps(1)).is_none());
        }
    }

    /// DO-229D Appendix A §A.4.4.10.2 slant ionospheric variance pinned to
    /// 50-digit mpmath references and is the default, while `RtklibAgeScaled`
    /// keeps RTKLIB `sbsioncorr`'s exact bits.
    #[test]
    fn do229_slant_variance_is_the_default_and_matches_mpmath() {
        use crate::constants::F_L2_HZ;

        let point = |lat_deg: f64, lon_deg: f64, givei: u8, t0_j2000_s: f64| SbasIgp {
            lat_deg,
            lon_deg,
            vertical_delay_m: 1.0,
            give_variance_m2: give_variance_m2_for_givei(givei),
            t0_j2000_s,
        };

        // Case 1: Zenith look, 4 corners all GIVEI 5 (0.2994 m^2) on GPS L1.
        let zenith_grid = SbasIonoGrid::new(
            vec![
                point(0.0, 0.0, 5, 1000.0),
                point(0.0, 5.0, 5, 1000.0),
                point(5.0, 0.0, 5, 1000.0),
                point(5.0, 5.0, 5, 1000.0),
            ],
            0,
        );
        let zenith_rx =
            Wgs84Geodetic::new(2.5_f64.to_radians(), 2.5_f64.to_radians(), 0.0).unwrap();
        assert_eq!(zenith_grid.variance_model(), SbasIonoVarianceModel::Do229);
        let zenith_rtklib = zenith_grid
            .clone()
            .with_variance_model(SbasIonoVarianceModel::RtklibAgeScaled);
        // RTKLIB model: 0.0 at t = t0 and 1.61676e-6 m^2 at t0 + 60 s.
        assert_eq!(
            zenith_rtklib
                .slant_variance_m2(
                    zenith_rx,
                    core::f64::consts::FRAC_PI_2,
                    0.0,
                    F_L1_HZ,
                    1000.0
                )
                .unwrap(),
            0.0
        );
        let rtk_60 = zenith_rtklib
            .slant_variance_m2(
                zenith_rx,
                core::f64::consts::FRAC_PI_2,
                0.0,
                F_L1_HZ,
                1060.0,
            )
            .unwrap();
        assert!((rtk_60 - 1.61676e-6).abs() <= 1e-18);

        // DO-229D model returns 0.2994 m^2 at both t = t0 and t = t0 + 60 s.
        let zenith_do229 = zenith_grid;
        for t in [1000.0, 1060.0] {
            let v = zenith_do229
                .slant_variance_m2(zenith_rx, core::f64::consts::FRAC_PI_2, 0.0, F_L1_HZ, t)
                .unwrap();
            assert!((v - 0.2994).abs() <= 1e-12 * 0.2994, "got {v}");
        }
        assert!(zenith_do229
            .slant_variance_m2(
                zenith_rx,
                core::f64::consts::FRAC_PI_2,
                0.0,
                F_L1_HZ,
                f64::NAN
            )
            .is_none());

        // Case 2: Oblique look (37 N, -122 E, h = 50 m; el = 25 deg, az = 135 deg)
        // over 4 corners with GIVEI 3, 5, 7, 9 on GPS L1 and L2.
        // Derived error bound: <= 5000 * f64::EPSILON * expected (~1e-12 relative)
        // covering pierce-point trig, cell-fraction subtraction, and (f_L1/f)^4 scaling.
        let oblique_rx =
            Wgs84Geodetic::new(37.0_f64.to_radians(), (-122.0_f64).to_radians(), 50.0).unwrap();
        let oblique_grid = SbasIonoGrid::new(
            vec![
                point(30.0, -120.0, 3, 1000.0),
                point(35.0, -120.0, 5, 1000.0),
                point(30.0, -115.0, 7, 1000.0),
                point(35.0, -115.0, 9, 1000.0),
            ],
            0,
        )
        .with_variance_model(SbasIonoVarianceModel::Do229);
        let mp_l1 = 1.900_509_866_860_510_6;
        let mp_l2 = 5.154_992_381_994_758;
        let got_l1 = oblique_grid
            .slant_variance_do229_m2(
                oblique_rx,
                25.0_f64.to_radians(),
                135.0_f64.to_radians(),
                F_L1_HZ,
            )
            .unwrap();
        let got_l2 = oblique_grid
            .slant_variance_m2(
                oblique_rx,
                25.0_f64.to_radians(),
                135.0_f64.to_radians(),
                F_L2_HZ,
                1060.0,
            )
            .unwrap();
        assert!(
            (got_l1 - mp_l1).abs() <= 5_000.0 * f64::EPSILON * mp_l1,
            "L1 got {got_l1}, mp {mp_l1}"
        );
        assert!(
            (got_l2 - mp_l2).abs() <= 5_000.0 * f64::EPSILON * mp_l2,
            "L2 got {got_l2}, mp {mp_l2}"
        );

        // Case 3: 3-corner triangle (SW, NW, SE) at el = 45 deg, az = 230 deg.
        let tri_grid = SbasIonoGrid::new(
            vec![
                point(35.0, -125.0, 4, 1000.0),
                point(40.0, -125.0, 6, 1000.0),
                point(35.0, -120.0, 8, 1000.0),
            ],
            0,
        )
        .with_variance_model(SbasIonoVarianceModel::Do229);
        let mp_tri = 0.431_735_264_824_643_5;
        let got_tri = tri_grid
            .slant_variance_do229_m2(
                oblique_rx,
                45.0_f64.to_radians(),
                230.0_f64.to_radians(),
                F_L1_HZ,
            )
            .unwrap();
        assert!(
            (got_tri - mp_tri).abs() <= 5_000.0 * f64::EPSILON * mp_tri,
            "3-corner got {got_tri}, mp {mp_tri}"
        );

        // Case 4: Missing or negative GIVE variance on a covering corner returns None
        // under Do229 while RtklibAgeScaled preserves its 0-contribution behavior.
        let mut missing_give = vec![
            point(0.0, 0.0, 5, 1000.0),
            point(0.0, 5.0, 5, 1000.0),
            point(5.0, 0.0, 5, 1000.0),
            point(5.0, 5.0, 5, 1000.0),
        ];
        missing_give[2].give_variance_m2 = None;
        let missing_grid = SbasIonoGrid::new(missing_give, 0)
            .with_variance_model(SbasIonoVarianceModel::RtklibAgeScaled);
        assert!(missing_grid
            .slant_variance_do229_m2(zenith_rx, core::f64::consts::FRAC_PI_2, 0.0, F_L1_HZ)
            .is_none());
        assert!(missing_grid
            .slant_variance_m2(
                zenith_rx,
                core::f64::consts::FRAC_PI_2,
                0.0,
                F_L1_HZ,
                1060.0
            )
            .is_some());
    }
}
