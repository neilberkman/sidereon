//! Satellite state, pseudorange code and broadcast ionosphere types that readers and models share.
use crate::frame::Wgs84Geodetic;
use crate::id::GnssSystem;
use crate::ionex::GalileoNequickCoeffs;

/// Which code an SPP solve's pseudoranges are, which decides whether the broadcast
/// single-frequency group delay (TGD, BGD) applies. RTKLIB `pntpos` `prange` subtracts it
/// from a single-frequency pseudorange. For BeiDou the broadcast clock refers
/// to B3I, so the ionosphere-free code also needs its combined group delay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PseudorangeCode {
    /// A single-frequency code (L1 C/A, E1, B1I): the group delay applies.
    #[default]
    SingleFrequency,
    /// The ionosphere-free combination, using B1I/B3I for BeiDou by default.
    IonosphereFree,
}

impl PseudorangeCode {
    /// Delay of the standard code relative to the source clock, in the same
    /// units as its stated first-frequency delay. BeiDou B3I defines the
    /// broadcast clock datum and has zero delay.
    pub(crate) fn group_delay(self, system: GnssSystem, delay: Option<f64>) -> Option<f64> {
        match self {
            Self::SingleFrequency => delay,
            Self::IonosphereFree if system == GnssSystem::BeiDou => delay.map(|b1| {
                let ratio = crate::constants::F_B1I_HZ / crate::constants::F_B3I_HZ;
                let gamma = ratio * ratio;
                gamma * b1 / (gamma - 1.0)
            }),
            Self::IonosphereFree => None,
        }
    }
}

/// Broadcast Klobuchar coefficients for the ionosphere term.
///
/// Eight zeros state no set: a solve then takes that of the navigation product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlobucharCoeffs {
    /// Cosine-amplitude polynomial coefficients (a0..a3).
    pub alpha: [f64; 4],
    /// Period polynomial coefficients (b0..b3).
    pub beta: [f64; 4],
}

impl KlobucharCoeffs {
    /// No set: eight zeros, as in [`SolveInputs::default`](crate::positioning::SolveInputs::default).
    pub const UNSTATED: Self = Self {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };

    /// The GPS coefficients of 2004-01-01, which RTKLIB `ionmodel` uses where it has no
    /// set. For a solve without a navigation product they are an average ionosphere,
    /// not that of the day: at three stations they moved the position by up to 7.2 m
    /// from the solve with the broadcast set.
    pub const GPS_2004_01_01: Self = Self {
        alpha: crate::ionex::GPS_KLOBUCHAR_2004_01_01.alpha,
        beta: crate::ionex::GPS_KLOBUCHAR_2004_01_01.beta,
    };

    /// Whether this is no set: eight zeros, or values whose squares are all zero.
    pub(crate) fn is_unstated(&self) -> bool {
        crate::ionex::is_zero_klobuchar(&self.alpha, &self.beta)
    }
}

/// The area a broadcast Klobuchar set is for, by the geodetic position of the receiver.
/// The limits belong to the area.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct KlobucharArea {
    /// The least and the greatest longitude, degrees.
    pub longitude_deg: [f64; 2],
    /// The least and the greatest latitude, degrees.
    pub latitude_deg: [f64; 2],
}

impl KlobucharArea {
    /// The area between these longitudes and latitudes, each the least and the greatest
    /// in degrees.
    pub const fn new(longitude_deg: [f64; 2], latitude_deg: [f64; 2]) -> Self {
        Self {
            longitude_deg,
            latitude_deg,
        }
    }

    /// Whether `receiver` is in the area.
    pub fn contains(&self, receiver: Wgs84Geodetic) -> bool {
        let within = |[least, greatest]: [f64; 2], angle_rad: f64| {
            (least..=greatest).contains(&angle_rad.to_degrees())
        };
        within(self.latitude_deg, receiver.lat_rad) && within(self.longitude_deg, receiver.lon_rad)
    }
}

/// The Klobuchar set of the NavIC L1 message (`> ION I   L1NV KLOB`) with its area.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct NavicL1Klobuchar {
    /// The set, whose delay is that on L5.
    pub coefficients: KlobucharCoeffs,
    /// The area the message states for it.
    pub area: KlobucharArea,
}

impl NavicL1Klobuchar {
    /// A set for receivers in `area`.
    pub const fn new(coefficients: KlobucharCoeffs, area: KlobucharArea) -> Self {
        Self { coefficients, area }
    }
}

/// The broadcast ionosphere coefficients a source states for one epoch
/// ([`EphemerisSource::broadcast_ionosphere_at_gpst_j2000_s`](crate::positioning::EphemerisSource::broadcast_ionosphere_at_gpst_j2000_s)).
///
/// A Klobuchar set of eight zeros counts as not stated.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct BroadcastIonosphere {
    /// The GPS set (`GPSA`/`GPSB`).
    pub gps: Option<KlobucharCoeffs>,
    /// The BeiDou set (`BDSA`/`BDSB`), for the model of BDS-SIS-ICD-B1I-3.0, 5.2.4.7,
    /// whose delay is that on B1I.
    pub beidou: Option<KlobucharCoeffs>,
    /// The Galileo NeQuick-G coefficients (`GAL`).
    pub galileo: Option<GalileoNequickCoeffs>,
    /// The QZSS set for the wide area: receivers from 60° S to 60° N and from 90° E
    /// to 180° E (IS-QZSS-PNT-005, 5.9.3).
    pub qzss_wide_area: Option<KlobucharCoeffs>,
    /// The QZSS set for the area around Japan: receivers from 22° N to 50° N and from
    /// 110° E to 160° E (IS-QZSS-PNT-005, 5.9.3).
    pub qzss_japan_area: Option<KlobucharCoeffs>,
    /// The NavIC set, whose delay is that on L5, for receivers from the equator to
    /// 40° N and from 60° E to 105° E: the grid points IRNSS SPS ICD 1.1 lists for its
    /// service area (table 26).
    pub navic: Option<KlobucharCoeffs>,
    /// The NavIC set of the L1 message, whose delay is that on L5 too. Inside its area
    /// it is taken before [`navic`](Self::navic).
    pub navic_l1: Option<NavicL1Klobuchar>,
}

impl BroadcastIonosphere {
    /// Whether a set is stated. Eight zeros are not one.
    pub(crate) fn states_any(&self) -> bool {
        self.galileo.is_some()
            || stated_l1(self.navic_l1).is_some()
            || [
                self.gps,
                self.beidou,
                self.qzss_wide_area,
                self.qzss_japan_area,
                self.navic,
            ]
            .into_iter()
            .any(|set| stated(set).is_some())
    }

    /// These sets, and those of `other` where these state none.
    #[must_use]
    pub fn or(self, other: Self) -> Self {
        let first = |a: Option<KlobucharCoeffs>, b| stated(a).or(b);
        Self {
            gps: first(self.gps, other.gps),
            beidou: first(self.beidou, other.beidou),
            galileo: self.galileo.or(other.galileo),
            qzss_wide_area: first(self.qzss_wide_area, other.qzss_wide_area),
            qzss_japan_area: first(self.qzss_japan_area, other.qzss_japan_area),
            navic: first(self.navic, other.navic),
            navic_l1: stated_l1(self.navic_l1).or(other.navic_l1),
        }
    }
}

/// `set`, where it is not eight zeros.
pub(crate) fn stated(set: Option<KlobucharCoeffs>) -> Option<KlobucharCoeffs> {
    set.filter(|set| !set.is_unstated())
}

/// `set`, where its coefficients are not eight zeros.
pub(crate) fn stated_l1(set: Option<NavicL1Klobuchar>) -> Option<NavicL1Klobuchar> {
    set.filter(|set| !set.coefficients.is_unstated())
}

/// The relativistic clock term a positioning model applies to a source's satellite clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClockRelativity {
    /// The clock needs no term here: it carries one already (broadcast, SSR- and
    /// SBAS-corrected clocks) or the source defines none.
    NotApplicable,
    /// Add this term, seconds, to the clock: `-2 r·v / c²` for a precise product clock,
    /// as RTKLIB `peph2pos` forms it.
    Term(f64),
    /// The clock needs the term and it cannot be formed: the position 1 ms later, or the
    /// state itself, is outside the product's coverage. RTKLIB `peph2pos` returns no state
    /// there, and the positioning models decline the satellite.
    Unavailable,
}

impl ClockRelativity {
    /// The term, seconds, when there is one to add.
    pub const fn term(self) -> Option<f64> {
        match self {
            Self::Term(term_s) => Some(term_s),
            Self::NotApplicable | Self::Unavailable => None,
        }
    }
}

/// ECEF position (m) and satellite clock offset (s) at one transmit epoch.
pub type PositionClock = ([f64; 3], f64);

/// ECEF position (m), satellite clock offset (s) and single-frequency group delay (s,
/// `None` for none) at one transmit epoch, from one evaluation.
pub type PositionClockGroupDelay = ([f64; 3], f64, Option<f64>);

/// ECEF position (m) at one epoch with the satellite clock offset (s) where the
/// source has one, `None` for a position stated without a clock.
pub type PositionOptionalClock = ([f64; 3], Option<f64>);

/// A satellite as RTKLIB `satposs` places it for one first-frequency pseudorange,
/// with the delay RTKLIB `prange` subtracts from that code. Built by sources that
/// reproduce RTKLIB's broadcast selection, health and group-delay rules themselves.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtklibPlacedSatellite {
    pub(crate) position_m: [f64; 3],
    pub(crate) clock_s: f64,
    pub(crate) used_fallback_clock: bool,
    pub(crate) variance_m2: f64,
    pub(crate) unhealthy: bool,
    pub(crate) code_delay_m: f64,
    pub(crate) beidou_if_code_delay_m: f64,
    pub(crate) carrier_hz: f64,
}

/// A satellite state from RTKLIB `peph2pos` at the GPST transmission epoch.
#[doc(hidden)]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtklibPreciseState {
    pub(crate) position_m: [f64; 3],
    /// Relativity-corrected product clock, or zero when the clock is absent.
    pub(crate) clock_s: f64,
    pub(crate) variance_m2: f64,
}
