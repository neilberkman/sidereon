//! Ionospheric delay models.
//!
//! This module exposes the single-frequency ionospheric group-delay models used
//! to correct GNSS pseudoranges. The GPS broadcast Klobuchar model and the IONEX
//! vertical-TEC grid path are both reached through the same [`ionosphere_delay`]
//! entry, and the IONEX grid parser is exposed directly as [`Ionex`].
//!
//! All delays returned are group delays and are positive: they increase the
//! measured pseudorange (the carrier-phase advance is the negation of this
//! value). The ionosphere is dispersive, so a delay reported on a carrier other
//! than the model's native L1 is the L1 delay scaled by `(f_l1 / f)^2`.

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

mod carrier;
mod grid;
mod header;
mod klobuchar;
mod nequick_g;
mod nequick_g_data;
mod samples;
mod slant;
mod tec_grid;
mod write;

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;

use crate::astro::constants::time::{
    DAYS_PER_JULIAN_YEAR, SECONDS_PER_DAY, SECONDS_PER_DAY_I64, SECONDS_PER_HOUR,
};
use crate::astro::time::civil::{
    advance_split, civil_clock_instant, fractional_day_of_year_from_instant,
    julian_date_from_instant, second_of_day_from_instant, split_julian_date_from_j2000_seconds,
    StatedEpoch, J2000_JULIAN_DAY_NUMBER,
};
use crate::astro::time::exact::ExactSeconds;
use crate::astro::time::model::{Instant, InstantRepr, JulianDateSplit, TimeScale};
use crate::astro::time::{whole_and_fraction, RtklibEpoch};

use crate::constants::{DEG_TO_RAD, MEAN_EARTH_RADIUS_M, RAD_TO_DEG};
use crate::error::{Error, Result};
use crate::frame::Wgs84Geodetic;
use crate::validate;

pub use grid::Ionex;
pub use header::{
    IonexAssumedMapping, IonexHeader, IonexMappingDeclaration, IonexMappingFunction, IonexWarning,
};
pub use nequick_g::{
    nequick_g_delay_m, nequick_g_delay_m_with_arithmetic, nequick_g_stec_tecu,
    nequick_g_stec_tecu_with_arithmetic, NequickGArithmetic, NequickGRayEval,
};
pub use samples::{TecGridSamples, TecSample, TecSamplesError};
pub use tec_grid::{
    iono_delay_xyz as regular_tec_grid_delay_xyz,
    iono_delay_xyz_with_policy as regular_tec_grid_delay_xyz_with_policy,
    tec_xyz as regular_tec_xyz, tec_xyz_with_policy as regular_tec_xyz_with_policy, TecGrid,
    TecGridDelayXyzConversion, TecGridDelayXyzStep, TecGridEpoch, TecGridError, TecGridEvalOptions,
    TecGridEvaluation, TecGridShellGeometry, TecGridXyzConversion, TecGridXyzStep,
    TecGridXyzTarget,
};

/// Policy applied when an IONEX query lands outside the product's coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IonexCoveragePolicy {
    /// Return a typed error before exposing a held value.
    #[default]
    Strict,
    /// Hold the nearest map or grid edge and return a status marker.
    Hold,
}

impl IonexCoveragePolicy {
    /// The label of this choice: `strict` or `hold`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Hold => "hold",
        }
    }

    /// The choice with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "strict" => Some(Self::Strict),
            "hold" => Some(Self::Hold),
            _ => None,
        }
    }
}

/// IONEX coverage miss detected during slant-delay evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IonexCoverageError {
    /// Query epoch precedes the first map epoch.
    EpochBeforeFirstMap,
    /// Query epoch follows the last map epoch.
    EpochAfterLastMap,
    /// Pierce-point latitude is outside the latitude nodes.
    LatitudeOutOfRange,
    /// Pierce-point longitude is outside the longitude nodes.
    LongitudeOutOfRange,
}

impl core::fmt::Display for IonexCoverageError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let message = match self {
            Self::EpochBeforeFirstMap => "epoch precedes first map",
            Self::EpochAfterLastMap => "epoch follows last map",
            Self::LatitudeOutOfRange => "latitude outside grid",
            Self::LongitudeOutOfRange => "longitude outside grid",
        };
        f.write_str(message)
    }
}

/// Policy applied when an IONEX interpolation weights grid nodes the product
/// gives as non-available.
///
/// A node is weighted when its bilinear weight is nonzero, and a map when its
/// temporal weight is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IonexMissingNodePolicy {
    /// Return [`Error::IonexNodesNotAvailable`], naming the map, the cell and the
    /// missing nodes.
    #[default]
    Strict,
    /// Interpolate from the weighted nodes that hold values, their bilinear
    /// weights renormalized to sum to one, and from the weighted maps that give
    /// a value, their temporal weights renormalized the same way, and mark the
    /// value degraded. With no weighted node holding a value on any weighted map
    /// there is no value, and the evaluation returns
    /// [`Error::IonexNodesNotAvailable`].
    Renormalize,
}

impl IonexMissingNodePolicy {
    /// The label of this choice: `strict` or `renormalize`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Renormalize => "renormalize",
        }
    }

    /// The choice with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "strict" => Some(Self::Strict),
            "renormalize" => Some(Self::Renormalize),
            _ => None,
        }
    }
}

/// The factor an IONEX slant delay maps vertical TEC to the line of sight with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IonexMappingPolicy {
    /// The factor the product's `MAPPING FUNCTION` defines. `COSZ` defines the
    /// single-layer `1/cos(z')` at the shell height. `NONE` says no mapping
    /// function was used, `QFAC` names one the spec gives no formula for, and
    /// another code or no code defines none, so the evaluation returns
    /// [`Error::IonexSlantUnavailable`].
    Declared,
    /// The single-layer `1/cos(z')` at the shell height, whatever the product
    /// declares, with [`IonexSlantDelayStatus::assumed_mapping`] naming what a
    /// product that declares anything but `COSZ` declares. This is the default:
    /// most global products declare `NONE` while their descriptions name the
    /// mapping function their maps were determined with, and a vertical TEC map
    /// is mapped to the line of sight this way whatever determined it.
    #[default]
    SingleLayer,
}

impl IonexMappingPolicy {
    /// The label of this choice: `declared` or `single_layer`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Declared => "declared",
            Self::SingleLayer => "single_layer",
        }
    }

    /// The choice with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "declared" => Some(Self::Declared),
            "single_layer" => Some(Self::SingleLayer),
            _ => None,
        }
    }
}

/// The policies an IONEX slant-delay evaluation applies.
///
/// The default refuses a query the product's grid cannot answer as it stands, a
/// query outside its coverage and one whose interpolation weights a
/// non-available node, and maps vertical TEC to the line of sight with the
/// single-layer `1/cos(z')`, naming what the product declares in
/// [`IonexSlantDelayStatus::assumed_mapping`] where that is not `COSZ`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct IonexSlantPolicy {
    /// Queries outside the product's epochs, latitudes or longitudes.
    pub coverage: IonexCoveragePolicy,
    /// Queries whose interpolation weights nodes the product gives as
    /// non-available.
    pub missing_nodes: IonexMissingNodePolicy,
    /// The factor that maps vertical TEC to the line of sight.
    pub mapping: IonexMappingPolicy,
}

impl IonexSlantPolicy {
    /// This policy with `coverage`.
    #[must_use]
    pub const fn with_coverage(mut self, coverage: IonexCoveragePolicy) -> Self {
        self.coverage = coverage;
        self
    }

    /// This policy with `missing_nodes`.
    #[must_use]
    pub const fn with_missing_nodes(mut self, missing_nodes: IonexMissingNodePolicy) -> Self {
        self.missing_nodes = missing_nodes;
        self
    }

    /// This policy with `mapping`.
    #[must_use]
    pub const fn with_mapping(mut self, mapping: IonexMappingPolicy) -> Self {
        self.mapping = mapping;
        self
    }
}

impl From<IonexCoveragePolicy> for IonexSlantPolicy {
    fn from(coverage: IonexCoveragePolicy) -> Self {
        Self::default().with_coverage(coverage)
    }
}

/// Why an IONEX product gives no slant delay under the requested policy.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum IonexSlantRefusal {
    /// The product's height maps give nodes different single-layer heights, and
    /// the slant delay uses one shell height. The indices name the first node
    /// whose height differs from the first height map's first node.
    VaryingHeights {
        /// Number of the height map, counting from 1 as the file numbers its
        /// maps.
        map_number: usize,
        /// Latitude index of the node.
        lat_index: usize,
        /// Longitude index of the node.
        lon_index: usize,
    },
    /// A height map gives a node's height as non-available, so the single-layer
    /// height there is unknown.
    HeightNotAvailable {
        /// Number of the height map, counting from 1 as the file numbers its
        /// maps.
        map_number: usize,
        /// Latitude index of the node.
        lat_index: usize,
        /// Longitude index of the node.
        lon_index: usize,
    },
    /// Under [`IonexMappingPolicy::Declared`], the product's `MAPPING FUNCTION`
    /// defines no factor the slant delay applies.
    MappingFunction(IonexMappingDeclaration),
}

impl core::fmt::Display for IonexSlantRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::VaryingHeights {
                map_number,
                lat_index,
                lon_index,
            } => write!(
                f,
                "height map {map_number} gives node [{lat_index}][{lon_index}] another \
                 single-layer height than the first node; the slant delay uses one shell height"
            ),
            Self::HeightNotAvailable {
                map_number,
                lat_index,
                lon_index,
            } => write!(
                f,
                "height map {map_number} gives the height of node [{lat_index}][{lon_index}] as \
                 non-available"
            ),
            Self::MappingFunction(IonexMappingDeclaration::Declared(function)) => write!(
                f,
                "MAPPING FUNCTION {} defines no factor the slant delay applies; \
                 IonexMappingPolicy::SingleLayer, the default, applies 1/cos(z')",
                function.code()
            ),
            Self::MappingFunction(IonexMappingDeclaration::Absent) => f.write_str(
                "the product gives no MAPPING FUNCTION; IonexMappingPolicy::SingleLayer, the \
                 default, applies 1/cos(z')",
            ),
        }
    }
}

/// Status of a successful IONEX slant-delay value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IonexSlantDelayStatus {
    /// The coverage miss [`IonexCoveragePolicy::Hold`] held the value through,
    /// if any.
    pub held: Option<IonexCoverageError>,
    /// The non-available nodes [`IonexMissingNodePolicy::Renormalize`]
    /// interpolated around, if any. A value with this set is degraded.
    pub degraded: Option<IonexNodeGap>,
    /// Which mapping function the product declares, where the single-layer
    /// `1/cos(z')` mapped a product that declares anything else. `None` where
    /// the product declares `COSZ`, which is the factor applied, so the value
    /// rests on nothing the product does not state. The code's text, for an
    /// [`IonexAssumedMapping::Other`], is in [`IonexHeader::mapping_function`].
    ///
    /// This is not a coverage or node failure: the value is a nominal one, and
    /// [`Self::is_valid`] stays true with it set.
    pub assumed_mapping: Option<IonexAssumedMapping>,
}

impl IonexSlantDelayStatus {
    /// A value inside the product's coverage, interpolated from nodes that all
    /// hold values, mapped with the factor the product declares.
    pub const VALID: Self = Self {
        held: None,
        degraded: None,
        assumed_mapping: None,
    };

    /// Whether the value was neither held through a coverage miss nor degraded
    /// by a non-available node.
    ///
    /// [`Self::assumed_mapping`] is not part of this: most published products
    /// declare something other than `COSZ`, so a caller asking whether a value
    /// is inside coverage with every node present would read false on nominal
    /// results from the CODE, ESA, JPL and UPC GIMs. A caller that cares which
    /// factor was applied reads that field.
    pub fn is_valid(&self) -> bool {
        self.held.is_none() && self.degraded.is_none()
    }
}

/// IONEX slant-delay value with its coverage status.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IonexSlantDelayEvaluation {
    /// Ionospheric group delay, meters.
    pub delay_m: f64,
    /// Coverage status for `delay_m`.
    pub status: IonexSlantDelayStatus,
}

/// Nodes of one map's interpolation cell that carry weight in a slant-delay
/// query and that the product gives as non-available.
///
/// A node carries weight when its bilinear weight is nonzero, so a query on a
/// node, or on the edge between two nodes, uses only the nodes it lies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IonexMissingNodes {
    /// The map's number, counting from 1 as a file numbers its maps.
    pub map_number: usize,
    /// Index in [`Ionex::lat_nodes_deg`] of the cell's first node row. A cell
    /// index is a position in the node axes, which count from 0, where a map
    /// number counts from 1.
    pub lat_index: usize,
    /// Index in [`Ionex::lon_nodes_deg`] of the cell's first node column.
    pub lon_index: usize,
    /// Index in [`Ionex::lon_nodes_deg`] of the cell's other node column.
    ///
    /// Within the grid this is `lon_index + 1`. On the cell that closes the
    /// circle it is `0`: a longitude axis such as 0 to 355 by 5 covers every
    /// longitude without naming the seam twice, so that cell runs from the last
    /// column to the first, and the grid has no column 72. The latitude axis
    /// does not wrap, so the cell's other node row is always `lat_index + 1`.
    pub lon_index_next: usize,
    /// Which weighted nodes are non-available, in the order
    /// `[lat_index][lon_index]`, `[lat_index][lon_index_next]`,
    /// `[lat_index + 1][lon_index]`, `[lat_index + 1][lon_index_next]`.
    pub missing: [bool; 4],
}

impl core::fmt::Display for IonexMissingNodes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let Self {
            map_number,
            lat_index,
            lon_index,
            lon_index_next,
            missing,
        } = *self;
        // The map counts from 1 as a file numbers its maps; the cell and node
        // indices are positions in the node axes, which count from 0.
        write!(
            f,
            "map {map_number} cell [{lat_index}][{lon_index}] missing"
        )?;
        // The cell's other column wraps to the first on the cell that closes
        // the circle, so it is carried rather than added to.
        let corners = [
            (0, lon_index),
            (0, lon_index_next),
            (1, lon_index),
            (1, lon_index_next),
        ];
        for ((lat_offset, lon), _) in corners
            .into_iter()
            .zip(missing)
            .filter(|(_, is_missing)| *is_missing)
        {
            write!(f, " [{}][{}]", lat_index + lat_offset, lon)?;
        }
        Ok(())
    }
}

/// The non-available nodes a slant-delay query weights, on each weighted map
/// that has any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IonexNodeGap {
    /// On the earlier of the two maps bracketing the query epoch, or the only
    /// map.
    pub earlier: Option<IonexMissingNodes>,
    /// On the later of the two maps bracketing the query epoch.
    pub later: Option<IonexMissingNodes>,
}

impl core::fmt::Display for IonexNodeGap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut separator = "";
        for nodes in [self.earlier, self.later].into_iter().flatten() {
            write!(f, "{separator}{nodes}")?;
            separator = "; ";
        }
        Ok(())
    }
}

pub(crate) use klobuchar::{
    beidou_klobuchar_b1i_m, is_zero_klobuchar, klobuchar_unchecked, GPS_KLOBUCHAR_2004_01_01,
};
#[cfg(all(test, sidereon_repo_tests))]
pub(crate) use klobuchar::{klobuchar_coefficients, klobuchar_l1_components};
pub(crate) use slant::pierce_point;

pub(crate) fn ionex_epoch_from_j2000_seconds(seconds: i64) -> Instant {
    instant_from_j2000_seconds(TimeScale::Utc, seconds)
}

// invariant: split_julian_date_from_j2000_seconds returns a valid normalized split.
#[allow(clippy::expect_used)]
pub(crate) fn instant_from_j2000_seconds(scale: TimeScale, seconds: i64) -> Instant {
    let (jd_whole, fraction) = split_julian_date_from_j2000_seconds(seconds);
    Instant::from_julian_date(
        scale,
        JulianDateSplit::new(jd_whole, fraction).expect("valid split Julian date"),
    )
}

/// Why a map epoch, or a slant-delay query, has no place on the IONEX epoch
/// axis.
///
/// IONEX states every epoch as six whole fields in UT (IONEX 1, Table 1:
/// "Epoch of first TEC map (UT)"), and a map is a function of "universal
/// time"; this crate reads the fields as UTC, as the IGS analysis centres
/// produce them. An epoch in another time scale is carried onto UTC exactly
/// where its offset to UTC is fixed or a whole number of leap seconds, and is
/// refused, by one of these causes, where no exact whole UTC second
/// corresponds to it. No epoch is moved to a neighbouring second. A slant-delay
/// query is carried onto UTC the same way and may fall between seconds, so
/// only the causes that concern the scale, the leap seconds and the range
/// apply to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IonexEpochError {
    /// The epoch names no exact whole second of its own scale: a
    /// fractional-second instant, or a split Julian date whose parts state no
    /// whole second (see [`Ionex::map_epochs_s`]).
    NotWholeSecond {
        /// The epoch's time scale.
        scale: TimeScale,
    },
    /// The epoch is exact, but the UTC instant it names is not a whole
    /// second, as for every whole second of TT, which runs 32.184 s from TAI.
    FractionalUtcSecond {
        /// The epoch's time scale.
        scale: TimeScale,
    },
    /// The scale has no fixed offset to TAI (TCG, TDB, TCB), so no UTC second
    /// corresponds to the epoch exactly.
    NoExactUtcOffset {
        /// The epoch's time scale.
        scale: TimeScale,
    },
    /// The epoch falls inside an inserted UTC leap second. Its UTC label is
    /// `23:59:60`, which an IONEX epoch record does not hold: the reader
    /// refuses a seconds field of 60.
    InsertedLeapSecond {
        /// The epoch's time scale.
        scale: TimeScale,
    },
    /// The epoch is before 1972-01-01 UTC, where TAI - UTC was not a whole
    /// number of seconds.
    BeforeIntegerLeapSeconds {
        /// The epoch's time scale.
        scale: TimeScale,
    },
    /// The UTC second lies outside the `i64` seconds of the epoch axis.
    OutOfRange {
        /// The epoch's time scale.
        scale: TimeScale,
    },
    /// The UTC second is exact, but its civil year does not fit the `I6`
    /// year field of an epoch record. Only the writer refuses this.
    YearOutOfField {
        /// The UTC second, from J2000.
        utc_j2000_s: i64,
    },
}

impl core::fmt::Display for IonexEpochError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotWholeSecond { scale } => write!(
                f,
                "IONEX map epoch in {} is not a whole J2000 second",
                scale.abbrev()
            ),
            Self::FractionalUtcSecond { scale } => write!(
                f,
                "IONEX map epoch in {} is not a whole UTC second",
                scale.abbrev()
            ),
            Self::NoExactUtcOffset { scale } => write!(
                f,
                "IONEX map epoch in {} has no exact offset to UTC",
                scale.abbrev()
            ),
            Self::InsertedLeapSecond { scale } => write!(
                f,
                "IONEX map epoch in {} falls inside an inserted UTC leap second",
                scale.abbrev()
            ),
            Self::BeforeIntegerLeapSeconds { scale } => write!(
                f,
                "IONEX map epoch in {} is before 1972, where TAI - UTC is not whole seconds",
                scale.abbrev()
            ),
            Self::OutOfRange { scale } => write!(
                f,
                "IONEX map epoch in {} is outside the i64 J2000 seconds",
                scale.abbrev()
            ),
            Self::YearOutOfField { utc_j2000_s } => write!(
                f,
                "IONEX epoch {utc_j2000_s} s from J2000 has a civil year that does not fit I6"
            ),
        }
    }
}

impl std::error::Error for IonexEpochError {}

/// The whole UTC J2000 second of a map epoch in any time scale, exactly.
///
/// A UTC epoch is read by [`exact_j2000_second`]. An epoch in another scale is
/// read the same way as a whole second of its own scale, or, held as integer
/// nanoseconds, as its exact count, and carried onto UTC in integer
/// arithmetic: GLONASST is UTC + 3 h; TAI, TT (TAI + 32.184 s), GPST, GST and
/// QZSST (TAI - 19 s) and BDT (TAI - 33 s) reach UTC through the whole-second
/// leap-second count in force at that instant. The UTC reading must then be a
/// whole second. Every refusal names its cause.
pub(crate) fn utc_j2000_second(epoch: Instant) -> core::result::Result<i64, IonexEpochError> {
    let scale = epoch.scale;
    if epoch.leap_second().is_some() {
        return Err(IonexEpochError::InsertedLeapSecond { scale });
    }
    if scale == TimeScale::Utc {
        return exact_j2000_second(epoch).ok_or(IonexEpochError::NotWholeSecond { scale });
    }
    let own_ns = match epoch.repr {
        InstantRepr::Nanos(nanos) => nanos,
        _ => {
            let seconds =
                exact_j2000_second(epoch).ok_or(IonexEpochError::NotWholeSecond { scale })?;
            i128::from(seconds) * NANOS_PER_SECOND_I128
        }
    };
    let utc_ns = utc_nanos(scale, own_ns)?;
    if utc_ns.rem_euclid(NANOS_PER_SECOND_I128) != 0 {
        return Err(IonexEpochError::FractionalUtcSecond { scale });
    }
    i64::try_from(utc_ns.div_euclid(NANOS_PER_SECOND_I128))
        .map_err(|_| IonexEpochError::OutOfRange { scale })
}

/// The UTC label reading, in nanoseconds from J2000, of `own_ns` nanoseconds
/// from J2000 in `scale`, in integer arithmetic.
///
/// GLONASST is UTC + 3 h; TAI, TT (TAI + 32.184 s), GPST, GST and QZSST
/// (TAI - 19 s) and BDT (TAI - 33 s) reach UTC through the whole-second
/// leap-second count in force at that instant. TCG, TDB and TCB have no fixed
/// offset to TAI and are refused, as is an instant inside an inserted leap
/// second or before 1972.
fn utc_nanos(scale: TimeScale, own_ns: i128) -> core::result::Result<i128, IonexEpochError> {
    use crate::astro::time::scales::{tai_nanos_on_utc_axis, TaiOnUtcAxis};
    const GLONASST_MINUS_UTC_NS: i128 = 3 * 3_600 * NANOS_PER_SECOND_I128;
    const TT_MINUS_TAI_NS: i128 = 32_184_000_000;
    const TAI_MINUS_GPST_NS: i128 = 19 * NANOS_PER_SECOND_I128;
    const TAI_MINUS_BDT_NS: i128 = 33 * NANOS_PER_SECOND_I128;

    let out_of_range = IonexEpochError::OutOfRange { scale };
    let tai_ns = match scale {
        TimeScale::Utc => return Ok(own_ns),
        // GLONASST carries UTC's leap seconds 3 h ahead.
        TimeScale::Glonasst => {
            return own_ns
                .checked_sub(GLONASST_MINUS_UTC_NS)
                .ok_or(out_of_range);
        }
        TimeScale::Tai => Some(own_ns),
        TimeScale::Tt => own_ns.checked_sub(TT_MINUS_TAI_NS),
        TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => {
            own_ns.checked_add(TAI_MINUS_GPST_NS)
        }
        TimeScale::Bdt => own_ns.checked_add(TAI_MINUS_BDT_NS),
        TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb => {
            return Err(IonexEpochError::NoExactUtcOffset { scale });
        }
    }
    .ok_or(out_of_range)?;
    match tai_nanos_on_utc_axis(tai_ns) {
        TaiOnUtcAxis::Utc(utc_ns) => Ok(utc_ns),
        TaiOnUtcAxis::InsertedLeapSecond => Err(IonexEpochError::InsertedLeapSecond { scale }),
        TaiOnUtcAxis::BeforeIntegerLeapSeconds => {
            Err(IonexEpochError::BeforeIntegerLeapSeconds { scale })
        }
    }
}

/// A slant-delay query time on the UTC label axis of the map epochs: a whole
/// J2000 second and the fraction of a second past it, in `[0, 1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct UtcQueryTime {
    /// The whole UTC second, from J2000.
    pub(crate) seconds: i64,
    /// The fraction of a second past `seconds`.
    pub(crate) fraction: f64,
}

/// A query instant in any scale with a fixed or leap-second offset to UTC, on
/// the UTC label axis the map epochs share.
///
/// The instant is carried onto UTC in exact arithmetic. An integer-nanosecond
/// instant is exact to the nanosecond, and so is a split Julian date that names
/// a whole second of its scale. Any other split Julian date is carried to its
/// UTC second in exact rational arithmetic before projecting the residual
/// fraction onto binary64 once, preserving the full sub-second precision of the
/// split without collapsing through a single `f64` J2000 second or integer
/// nanoseconds. An instant inside an inserted leap second is refused, since its
/// `23:59:60` label lies on no map's axis; so is an instant before 1972 in a
/// scale other than UTC and GLONASST, and one in TCG, TDB or TCB.
pub(crate) fn utc_query_time(
    epoch: Instant,
) -> core::result::Result<UtcQueryTime, IonexEpochError> {
    use crate::astro::time::scales::{tai_whole_second_on_utc_axis, TaiOnUtcAxis};

    let scale = epoch.scale;
    let out_of_range = IonexEpochError::OutOfRange { scale };
    match epoch.stated() {
        StatedEpoch::LeapSecond(_) => Err(IonexEpochError::InsertedLeapSecond { scale }),
        StatedEpoch::Nanos(nanos) => {
            let utc_ns = utc_nanos(scale, nanos)?;
            let seconds = i64::try_from(utc_ns.div_euclid(NANOS_PER_SECOND_I128))
                .map_err(|_| out_of_range)?;
            let rem_ns = utc_ns.rem_euclid(NANOS_PER_SECOND_I128);
            let fraction = rem_ns as f64 / 1.0e9;
            if fraction >= 1.0 {
                let seconds = seconds.checked_add(1).ok_or(out_of_range)?;
                return Ok(UtcQueryTime {
                    seconds,
                    fraction: 0.0,
                });
            }
            Ok(UtcQueryTime { seconds, fraction })
        }
        StatedEpoch::Split(split) => {
            if let Some(whole_own_s) = exact_j2000_second(epoch) {
                let own_ns = i128::from(whole_own_s) * NANOS_PER_SECOND_I128;
                let utc_ns = utc_nanos(scale, own_ns)?;
                let seconds = i64::try_from(utc_ns.div_euclid(NANOS_PER_SECOND_I128))
                    .map_err(|_| out_of_range)?;
                let rem_ns = utc_ns.rem_euclid(NANOS_PER_SECOND_I128);
                let fraction = rem_ns as f64 / 1.0e9;
                if fraction >= 1.0 {
                    let seconds = seconds.checked_add(1).ok_or(out_of_range)?;
                    return Ok(UtcQueryTime {
                        seconds,
                        fraction: 0.0,
                    });
                }
                return Ok(UtcQueryTime { seconds, fraction });
            }
            if matches!(scale, TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb) {
                return Err(IonexEpochError::NoExactUtcOffset { scale });
            }
            let own_seconds = ExactSeconds::from_f64(split.jd_whole)
                .ok_or(out_of_range)?
                .add(&ExactSeconds::from_f64(split.fraction).ok_or(out_of_range)?)
                .sub(&ExactSeconds::from_integer(J2000_JULIAN_DAY_NUMBER.into()))
                .mul_integer(SECONDS_PER_DAY_I64);
            match scale {
                TimeScale::Utc => {
                    let (seconds, fraction) =
                        whole_and_fraction(&own_seconds).ok_or(out_of_range)?;
                    if fraction >= 1.0 {
                        let seconds = seconds.checked_add(1).ok_or(out_of_range)?;
                        return Ok(UtcQueryTime {
                            seconds,
                            fraction: 0.0,
                        });
                    }
                    Ok(UtcQueryTime { seconds, fraction })
                }
                TimeScale::Glonasst => {
                    let utc_seconds = own_seconds.sub(&ExactSeconds::from_integer(3 * 3_600));
                    let (seconds, fraction) =
                        whole_and_fraction(&utc_seconds).ok_or(out_of_range)?;
                    if fraction >= 1.0 {
                        let seconds = seconds.checked_add(1).ok_or(out_of_range)?;
                        return Ok(UtcQueryTime {
                            seconds,
                            fraction: 0.0,
                        });
                    }
                    Ok(UtcQueryTime { seconds, fraction })
                }
                TimeScale::Tai
                | TimeScale::Tt
                | TimeScale::Gpst
                | TimeScale::Gst
                | TimeScale::Qzsst
                | TimeScale::Bdt => {
                    let tai_seconds = match scale {
                        TimeScale::Tai => own_seconds,
                        TimeScale::Tt => own_seconds.sub(&ExactSeconds::from_decimal(32_184, 3)),
                        TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => {
                            own_seconds.add(&ExactSeconds::from_integer(19))
                        }
                        TimeScale::Bdt => own_seconds.add(&ExactSeconds::from_integer(33)),
                        _ => unreachable!(),
                    };
                    let (tai_whole, fraction) =
                        whole_and_fraction(&tai_seconds).ok_or(out_of_range)?;
                    match tai_whole_second_on_utc_axis(i128::from(tai_whole)) {
                        TaiOnUtcAxis::Utc(utc_s) => {
                            let (utc_s, final_fraction) = if fraction >= 1.0 {
                                (utc_s.checked_add(1).ok_or(out_of_range)?, 0.0)
                            } else {
                                (utc_s, fraction)
                            };
                            let seconds = i64::try_from(utc_s).map_err(|_| out_of_range)?;
                            Ok(UtcQueryTime {
                                seconds,
                                fraction: final_fraction,
                            })
                        }
                        TaiOnUtcAxis::InsertedLeapSecond => {
                            Err(IonexEpochError::InsertedLeapSecond { scale })
                        }
                        TaiOnUtcAxis::BeforeIntegerLeapSeconds => {
                            Err(IonexEpochError::BeforeIntegerLeapSeconds { scale })
                        }
                    }
                }
                TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb => unreachable!(),
            }
        }
    }
}

/// A GPST instant for a receive time given as J2000 seconds: the whole second
/// exactly and the fraction to the nearest nanosecond. `None` for a
/// non-finite time or one outside the `i64` seconds.
pub(crate) fn gpst_query_instant(t_j2000_s: f64) -> Option<Instant> {
    let whole = t_j2000_s.floor();
    if !whole.is_finite() || whole < i64::MIN as f64 || whole >= i64::MAX as f64 {
        return None;
    }
    // `t - floor(t)` is exact for every |t| of one second or more (Sterbenz);
    // the product by 1e9 rounds once.
    let nanos = ((t_j2000_s - whole) * 1.0e9).round() as i128;
    Some(Instant::from_nanos(
        TimeScale::Gpst,
        i128::from(whole as i64) * NANOS_PER_SECOND_I128 + nanos,
    ))
}

/// A map epoch as the UTC instant the product stores.
///
/// A UTC epoch is kept exactly as given, so a product rebuilt from its own
/// samples is equal to it; an epoch in another scale becomes the UTC instant
/// of the same second, in the form the reader builds.
pub(crate) fn utc_map_epoch(epoch: Instant) -> core::result::Result<Instant, IonexEpochError> {
    let seconds = utc_j2000_second(epoch)?;
    Ok(if epoch.scale == TimeScale::Utc {
        epoch
    } else {
        ionex_epoch_from_j2000_seconds(seconds)
    })
}

/// Nanoseconds per second, for the integer-nanosecond instant representation.
const NANOS_PER_SECOND_I128: i128 = 1_000_000_000;

/// `86_400 = 2^7 * 675`. A Julian-date offset in days is a whole number of
/// seconds exactly when it is a whole multiple of `2^-7` days, and the second
/// it names is `675` times that multiple. Scaling by the power of two is an
/// exponent shift, so it is exact for every finite double.
const DAY_SCALE: f64 = 128.0;
const DAY_SCALE_I128: i128 = 128;
const SECONDS_PER_SCALED_DAY: i128 = 675;

/// The J2000 Julian-date origin on the `2^-7`-day scale. JD 2451545.0 is noon
/// of Julian day number [`J2000_JULIAN_DAY_NUMBER`], so the origin is a whole
/// number of days and scales without a remainder.
const J2000_SCALED_DAYS: i128 = J2000_JULIAN_DAY_NUMBER as i128 * DAY_SCALE_I128;

/// `2^47` days, the magnitude bound on a split Julian date's recombined value.
///
/// A recombined value this far from zero is more than `i64::MAX` seconds from
/// the J2000 origin in either direction - `(2^47 - 2_451_546) * 86_400` already
/// exceeds `2^63` - so the bound refuses only epochs the whole-second axis
/// could not hold anyway. Below it, the scaled value stays under `2^54` and
/// every remaining step is exact in `i128`.
const JD_SUM_LIMIT: f64 = 140_737_488_355_328.0;

/// The exact whole J2000 second an IONEX map epoch names, or `None` where the
/// instant names no whole second the epoch axis can hold.
///
/// An IONEX file states every map epoch as six whole civil fields, so the epoch
/// axis is an axis of whole seconds. Every place that reads a second off a
/// stored [`Instant`] - the strictly-increasing check, the whole-day diurnal
/// shift, the [`Ionex::map_epochs_s`] compatibility view, slant map-time
/// evaluation and the writer's epoch record - goes through this one contract,
/// so no two of them can disagree about which second an epoch is, and none of
/// them can silently move an epoch onto a different second. The instant is
/// read as it stands: its scale tag is not consulted and no time system is
/// shifted. Every stored epoch is UTC: sample validation and grouping read a
/// caller's epoch through [`utc_j2000_second`], which carries an epoch in
/// another scale onto UTC exactly and reads a UTC epoch through this
/// function.
///
/// [`InstantRepr::Nanos`] counts nanoseconds from the J2000 origin in the
/// instant's own scale, the convention
/// [`crate::astro::time::civil::julian_date_from_instant`] documents. The count
/// is divided in `i128`, so a count past the 53-bit integers an `f64` holds
/// keeps every second it states. A count that is not a whole number of seconds,
/// or whose seconds fall outside `i64`, is refused rather than rounded or
/// saturated.
///
/// [`InstantRepr::JulianDate`] carries a day boundary and a residual day
/// fraction. Two readings are accepted, in this order.
///
/// 1. *The value the two parts sum to.* Both parts are binary floats, so their
///    exact real sum is a dyadic rational, and `86_400 = 2^7 * 675` makes that
///    sum a whole number of seconds exactly when it is a whole multiple of
///    `2^-7` days. [`two_sum`] recovers the sum and its rounding error exactly,
///    both are scaled by `2^7`, and the reading holds only when both are
///    integral; the second is then `675` times the scaled day count. This is
///    exact real arithmetic, so it does not care which boundary `jd_whole`
///    names: `2_451_545.25` with a zero fraction is J2000 + 21_600 s and is
///    read as that, and a `jd_whole` one bit above `2_451_545.0` with a
///    fraction of exactly the negative of that bit sums to the origin and is
///    read as second 0.
/// 2. *The whole second the two parts encode.* A day fraction is a binary
///    approximation: `11 / 86_400` is not a dyadic rational, so the reader's
///    own J2000 + 11 s epoch has no whole-second value in exact real arithmetic
///    and reading 1 alone would refuse it. Where the boundary alone names a
///    whole second by reading 1, the fraction is therefore also read as an
///    encoding: the candidate residual `(fraction * 86_400).round()` is taken
///    only when `residual as f64 / 86_400.0` - the expression both
///    [`split_julian_date_from_j2000_seconds`] and
///    [`crate::astro::time::split_julian_date`] form - reproduces `fraction`
///    bit for bit.
///
/// The two readings cannot disagree. Reading 2 only adds epochs whose fraction
/// is not exactly `residual / 86_400`, and for those the exact sum is not a
/// whole multiple of `2^-7` days at all, so reading 1 has already declined
/// them; where the fraction is exact - a residual that is a whole multiple of
/// 675 s - both readings give the same second.
///
/// Reading 2 is the one place this conversion is not exact real arithmetic, and
/// the imprecision is bounded rather than hidden. An accepted encoding lies
/// within `86_400 * 2^-53` s of the second it is read as, under a hundredth of
/// a nanosecond, while distinct residuals are `1 / 86_400` apart in day
/// fraction, eleven orders of magnitude wider. No two seconds can therefore
/// share an encoding, and the one `f64` either side of an accepted fraction is
/// refused by both readings. No tolerance is applied anywhere: every acceptance
/// is an equality.
///
/// One case is left out deliberately, and it is a limit rather than a
/// restriction on any epoch that can be shown to name a second. A split whose
/// boundary names no whole second on its own and whose fraction is not exactly
/// a whole number of seconds carries no exact evidence of which second it
/// means: its exact value is not one, and the pair is not a form either encoder
/// produces, so reading it would mean picking a nearby second on no better
/// ground than proximity. Such a split is refused. Every split whose parts do
/// state a second - by their exact sum, or as a boundary that names one plus an
/// encoded residual - is read, whatever boundary it uses.
///
/// Representability here is this converter's, not the file grammar's: a second
/// returned here may still have a civil year no `I6` epoch field can print,
/// which the writer refuses by name when it formats the record.
pub(crate) fn exact_j2000_second(epoch: Instant) -> Option<i64> {
    let seconds = match epoch.stated() {
        StatedEpoch::LeapSecond(_) => return None,
        StatedEpoch::Nanos(nanos) => {
            if nanos.rem_euclid(NANOS_PER_SECOND_I128) != 0 {
                return None;
            }
            nanos.div_euclid(NANOS_PER_SECOND_I128)
        }
        StatedEpoch::Split(split) => split_j2000_second(split.jd_whole, split.fraction)?,
    };
    i64::try_from(seconds).ok()
}

/// The whole J2000 second a split Julian date names, held as `i128` so the one
/// narrowing onto the epoch axis happens in [`exact_j2000_second`] and cannot
/// wrap on the way.
fn split_j2000_second(jd_whole: f64, fraction: f64) -> Option<i128> {
    summed_split_second(jd_whole, fraction).or_else(|| encoded_split_second(jd_whole, fraction))
}

/// Reading 1: the whole second the two parts sum to in exact real arithmetic.
fn summed_split_second(jd_whole: f64, fraction: f64) -> Option<i128> {
    let (sum, residue) = two_sum(jd_whole, fraction);
    // A non-finite part leaves `sum` non-finite, so the finiteness test refuses
    // NaN and both infinities before the magnitude bound is consulted.
    if !sum.is_finite() || sum.abs() >= JD_SUM_LIMIT {
        return None;
    }
    // Exact: multiplying by `2^7` only moves the exponent, and neither product
    // can overflow below the bound above.
    let scaled_sum = sum * DAY_SCALE;
    let scaled_residue = residue * DAY_SCALE;
    // `sum + residue` is the exact real value, and `residue` is the rounding
    // error of `sum`, so `|scaled_residue| <= ulp(scaled_sum) / 2`. A double
    // that is not an integer is a whole multiple of its own ulp and so sits at
    // least one ulp from every integer, which is more than `scaled_residue` can
    // move it; and an integer plus a non-integer is never an integer. The sum
    // of the two is therefore a whole number of scaled days exactly when both
    // are, with no tolerance in the test.
    if scaled_sum.fract() != 0.0 || scaled_residue.fract() != 0.0 {
        return None;
    }
    // Both are integral doubles under `2^54`, so both casts are exact.
    let scaled_days = scaled_sum as i128 + scaled_residue as i128 - J2000_SCALED_DAYS;
    Some(scaled_days * SECONDS_PER_SCALED_DAY)
}

/// Reading 2: the whole second a day boundary that names one itself and an
/// encoded residual day fraction state together.
fn encoded_split_second(jd_whole: f64, fraction: f64) -> Option<i128> {
    let boundary_s = summed_split_second(jd_whole, 0.0)?;
    let residual_s = encoded_second_of_day(fraction)?;
    Some(boundary_s + i128::from(residual_s))
}

/// The integer residual second count a day `fraction` encodes, or `None` where
/// it encodes none.
fn encoded_second_of_day(fraction: f64) -> Option<i64> {
    // `JulianDateSplit` states the residual as within one day either way, which
    // is what `JulianDateSplit::new` and this module's own `validate_instant`
    // both check. Refusing anything else here also keeps the product below
    // `86_400`, so the cast cannot saturate.
    if !fraction.is_finite() || fraction.abs() > 1.0 {
        return None;
    }
    // Only a candidate; re-encoding it decides.
    let seconds = (fraction * SECONDS_PER_DAY).round() as i64;
    (seconds as f64 / SECONDS_PER_DAY == fraction).then_some(seconds)
}

/// The sum of two doubles and the exact rounding error that sum dropped:
/// `sum + residue` is `a + b` with no error at all.
///
/// Knuth's two-sum (TAOCP vol. 2, sec. 4.2.2, theorem B), the same form the
/// compensated summation in [`crate::astro::math`] uses. It is exact for any
/// finite operands whose sum does not overflow, needs no ordering of `a` and
/// `b`, and uses only addition and subtraction, so it holds under the crate's
/// no-FMA numerical contract.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_virtual = sum - a;
    let a_virtual = sum - b_virtual;
    let b_roundoff = b - b_virtual;
    let a_roundoff = a - a_virtual;
    (sum, a_roundoff + b_roundoff)
}

/// Broadcast Klobuchar alpha/beta coefficients.
///
/// `alpha` are the four coefficients of the cosine-amplitude polynomial (in
/// seconds and seconds-per-semicircle powers); `beta` are the four coefficients
/// of the period polynomial (in seconds and seconds-per-semicircle powers).
/// These are the eight values transmitted in the GPS navigation message.
/// A zero coefficient norm selects RTKLIB's 2004-01-01 defaults. This includes
/// eight zeros and any set whose eight squares all underflow to zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlobucharParams {
    /// Cosine-amplitude polynomial coefficients (a0..a3).
    pub alpha: [f64; 4],
    /// Period polynomial coefficients (b0..b3).
    pub beta: [f64; 4],
}

/// Galileo broadcast NeQuick-G ionosphere coefficients (`ai0`, `ai1`, `ai2`).
///
/// Galileo navigation messages broadcast these three coefficients to drive the
/// effective ionisation level used by the Galileo single-frequency ionosphere
/// correction. They are distinct from GPS/BeiDou Klobuchar alpha/beta values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GalileoNequickCoeffs {
    /// Constant effective-ionisation coefficient.
    pub ai0: f64,
    /// Linear MODIP coefficient.
    pub ai1: f64,
    /// Quadratic MODIP coefficient.
    pub ai2: f64,
}

impl GalileoNequickCoeffs {
    /// States that a solve corrects Galileo with the GPS Klobuchar set in place of the
    /// `GAL` coefficients of the navigation product, as RTKLIB `ionocorr` does, for
    /// [`SolveInputs::galileo_nequick`](crate::positioning::SolveInputs::galileo_nequick)
    /// and [`StaticEpoch::galileo_nequick`](crate::static_positioning::StaticEpoch::galileo_nequick).
    ///
    /// It is no set of coefficients (`ai0` is infinite), and the NeQuick-G functions
    /// refuse it.
    pub const USE_GPS_KLOBUCHAR: Self = Self {
        ai0: f64::INFINITY,
        ai1: 0.0,
        ai2: 0.0,
    };
}

/// Native inputs for the Galileo coefficient-driven ionosphere correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GalileoNequickEval {
    /// Receiver geodetic latitude, degrees.
    pub lat_deg: f64,
    /// Receiver geodetic longitude, degrees.
    pub lon_deg: f64,
    /// Satellite elevation, degrees.
    pub el_deg: f64,
    /// Galileo-system second of day.
    pub t_gal_s: f64,
    /// Fractional day of year.
    pub day_of_year: f64,
    /// Carrier frequency on which to report the delay.
    pub frequency_hz: f64,
}

/// Selects which ionospheric model produces the delay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IonoModel {
    /// GPS broadcast Klobuchar model with its eight alpha/beta coefficients.
    Klobuchar(KlobucharParams),
    /// This crate's compact Galileo coefficient-driven correction
    /// ([`galileo_nequick_g_native`]), which has no reference implementation.
    /// The full [`nequick_g_stec_tecu`] model needs the ray to the satellite.
    /// [`nequick_g_delay_m`] converts that slant TEC to group delay in metres.
    GalileoNequickG(GalileoNequickCoeffs),
}

/// Single-frequency ionospheric group delay (code, positive meters).
///
/// Dispatches on `model`. `frequency_hz` is the carrier on which the delay is
/// reported; the model is dispersive, so the delay scales as `1 / f^2`. The
/// returned value is positive meters that increase the pseudorange.
/// For [`IonoModel::Klobuchar`], eight zero coefficients select RTKLIB's
/// built-in 2004-01-01 coefficients.
///
/// The Klobuchar model takes GPS time, the compact Galileo formula the second of
/// day and fractional day of year in Galileo System Time. An instant in another
/// scale is converted: one physical instant has one delay, whatever scale states
/// it.
///
/// ```
/// use sidereon_core::astro::time::{Instant, JulianDateSplit, TimeScale};
/// use sidereon_core::atmosphere::{ionosphere_delay, GalileoNequickCoeffs, IonoModel};
/// use sidereon_core::Wgs84Geodetic;
///
/// let model = IonoModel::GalileoNequickG(GalileoNequickCoeffs {
///     ai0: 90.0, ai1: 0.1, ai2: 0.01,
/// });
/// let receiver = Wgs84Geodetic::new(0.4, 1.0, 0.0).unwrap();
/// let delay = |scale, seconds_from_midnight| {
///     let jd = JulianDateSplit::new(2_458_849.5, seconds_from_midnight / 86_400.0).unwrap();
///     let epoch = Instant::from_julian_date(scale, jd);
///     ionosphere_delay(receiver, 0.7, 0.5, epoch, 1_575_420_000.0, &model).unwrap()
/// };
/// assert_eq!(delay(TimeScale::Utc, -6.0).to_bits(), 0x3ff6_ad97_a624_dc1c);
/// assert_eq!(delay(TimeScale::Gpst, 12.0).to_bits(), 0x3ff6_ad97_a624_dc1c);
/// ```
///
/// A UTC or GLONASST `:60` label takes the time of the same fraction of the second
/// after it.
pub fn ionosphere_delay(
    receiver: Wgs84Geodetic,
    elevation_rad: f64,
    azimuth_rad: f64,
    epoch: Instant,
    frequency_hz: f64,
    model: &IonoModel,
) -> Result<f64> {
    validate_receiver(receiver)?;
    validate::finite(elevation_rad, "elevation_rad").map_err(non_finite)?;
    validate_elevation_rad(elevation_rad, "elevation_rad")?;
    validate::finite(azimuth_rad, "azimuth_rad").map_err(non_finite)?;
    validate_instant(epoch)?;
    validate_frequency(frequency_hz)?;

    match model {
        IonoModel::Klobuchar(params) => klobuchar(
            params,
            receiver,
            elevation_rad,
            azimuth_rad,
            epoch,
            frequency_hz,
        ),
        IonoModel::GalileoNequickG(coeffs) => {
            let epoch = system_time(epoch, TimeScale::Gst)?;
            galileo_nequick_g_native(
                coeffs,
                GalileoNequickEval {
                    lat_deg: receiver.lat_rad * RAD_TO_DEG,
                    lon_deg: receiver.lon_rad * RAD_TO_DEG,
                    el_deg: elevation_rad * RAD_TO_DEG,
                    t_gal_s: second_of_day_from_instant(epoch),
                    day_of_year: fractional_day_of_year_from_instant(epoch),
                    frequency_hz,
                },
            )
        }
    }
}

/// GPS broadcast Klobuchar ionospheric group delay (positive meters).
///
/// Lower-level entry the Klobuchar arm of [`ionosphere_delay`] calls; exposed so
/// the broadcast model can be used directly. The model is RTKLIB `ionmodel`: the
/// receiver geodetic latitude/longitude and the satellite azimuth/elevation are
/// taken in radians, and the time argument is the GPS seconds of week RTKLIB
/// `time2gpst` forms from `epoch` in GPS time, held as whole seconds and a
/// fraction. An epoch in another scale is converted to GPS time first. An epoch
/// too far from J2000 for RTKLIB's whole seconds takes the same remainder of its
/// exact whole seconds since the GPS origin by one week, plus the fraction. The delay
/// is zero for an elevation of zero or a receiver more than 1 km below the
/// ellipsoid, as `ionmodel` gives. The model evaluates the L1 group delay; the
/// result is then scaled to `frequency_hz` by the dispersive `(f_l1 / f)^2` factor.
///
/// A zero coefficient norm, including eight zeros, selects RTKLIB's
/// `ion_default` coefficients for 2004-01-01.
/// The carrier scaling is RTKLIB `rescode`'s `dion*=SQR(FREQL1/freq)`. Below
/// about 1.2e-145 Hz RTKLIB's squared ratio leaves the binary64 range: there a
/// zero delay stays zero, and the scaling of any other delay rounds as
/// RTKLIB's would with an unbounded exponent range. If the L1 delay
/// overflows, the remaining products and division use exact arithmetic. A
/// carrier delay outside the binary64 range is an error.
///
/// Use [`klobuchar_native`] when the angles and GPS second-of-day are already
/// available in degrees and seconds.
///
/// A UTC or GLONASST `:60` label takes the time of the same fraction of the second
/// after it.
pub fn klobuchar(
    params: &KlobucharParams,
    receiver: Wgs84Geodetic,
    elevation_rad: f64,
    azimuth_rad: f64,
    epoch: Instant,
    frequency_hz: f64,
) -> Result<f64> {
    validate_receiver(receiver)?;
    validate::finite(elevation_rad, "elevation_rad").map_err(non_finite)?;
    validate_elevation_rad(elevation_rad, "elevation_rad")?;
    validate::finite(azimuth_rad, "azimuth_rad").map_err(non_finite)?;
    validate_instant(epoch)?;
    validate_klobuchar_params(params)?;
    validate_frequency(frequency_hz)?;
    let gps_time = system_time(epoch, TimeScale::Gpst)?;
    let gps_tow_s = crate::astro::time::gps_time_of_week_of_instant(gps_time)
        .ok_or_else(|| invalid_input("epoch", "not finite"))?;

    let delay_m = klobuchar_unchecked(
        params,
        receiver,
        azimuth_rad,
        elevation_rad,
        gps_tow_s,
        frequency_hz,
    );
    validate::finite(delay_m, "ionosphere_delay_m").map_err(non_finite)?;
    Ok(delay_m)
}

/// GPS broadcast Klobuchar group delay in degree input units (positive meters).
///
/// Latitude/longitude and azimuth/elevation are in **degrees** and `t_gps_s` is
/// the GPS **second-of-day** in `[0, 86400)`. The angles are converted to radians
/// with RTKLIB's `D2R` (`PI / 180`) and the delay is RTKLIB `ionmodel` at a
/// receiver on the ellipsoid, with `t_gps_s` as the seconds of week (the day wrap
/// makes any whole number of days equivalent). The L1 delay is scaled to
/// `frequency_hz` by the dispersive `(f_l1 / f)^2` factor, as in [`klobuchar`].
/// A zero coefficient norm selects the same defaults as [`klobuchar`].
pub fn klobuchar_native(
    params: &KlobucharParams,
    lat_deg: f64,
    lon_deg: f64,
    az_deg: f64,
    el_deg: f64,
    t_gps_s: f64,
    frequency_hz: f64,
) -> Result<f64> {
    validate_klobuchar_params(params)?;
    validate_lat_deg(lat_deg, "lat_deg")?;
    validate_lon_deg(lon_deg, "lon_deg")?;
    validate::finite(az_deg, "az_deg").map_err(non_finite)?;
    validate_el_deg(el_deg, "el_deg")?;
    validate_second_of_day(t_gps_s, "t_gps_s")?;
    validate_frequency(frequency_hz)?;

    let delay_m = klobuchar_unchecked(
        params,
        Wgs84Geodetic {
            lat_rad: lat_deg * DEG_TO_RAD,
            lon_rad: lon_deg * DEG_TO_RAD,
            height_m: 0.0,
        },
        az_deg * DEG_TO_RAD,
        el_deg * DEG_TO_RAD,
        t_gps_s,
        frequency_hz,
    );
    validate::finite(delay_m, "ionosphere_delay_m").map_err(non_finite)?;
    Ok(delay_m)
}

/// Galileo coefficient-driven single-frequency group delay in native units.
///
/// This is this crate's own compact model, with no reference implementation: the
/// Galileo broadcast coefficients form an effective ionisation level at a
/// centred-dipole modified dip latitude, scaled by diurnal, seasonal and
/// equatorial factors and a single-layer mapping, and the slant TEC is mapped to
/// metres with the dispersive `40.3 / f^2` relation. The full ray model is
/// [`nequick_g_stec_tecu`], implemented from the Galileo Open Service
/// ionospheric correction specification (Issue 1.2) with support for
/// descending and two-leg rays. [`nequick_g_delay_m`] converts
/// that ray's slant TEC to metres separately. No single-point solve applies
/// this compact model.
///
/// Latitude/longitude/elevation are in degrees. `t_gal_s` is the Galileo-system
/// second of day, and `day_of_year` is the fractional day of year used for a
/// small seasonal term.
pub fn galileo_nequick_g_native(
    coeffs: &GalileoNequickCoeffs,
    eval: GalileoNequickEval,
) -> Result<f64> {
    validate_galileo_nequick_coeffs(coeffs)?;
    validate_galileo_eval(eval)?;

    let delay_m = galileo_nequick_g_native_unchecked(coeffs, eval);
    validate::finite(delay_m, "ionosphere_delay_m").map_err(non_finite)?;
    Ok(delay_m)
}

pub(crate) fn galileo_nequick_g_native_unchecked(
    coeffs: &GalileoNequickCoeffs,
    eval: GalileoNequickEval,
) -> f64 {
    let GalileoNequickEval {
        lat_deg,
        lon_deg,
        el_deg,
        t_gal_s,
        day_of_year,
        frequency_hz,
    } = eval;
    let mu_deg = galileo_modified_dip_latitude_deg(lat_deg, lon_deg);
    let az = galileo_effective_ionisation_level(coeffs, mu_deg);

    let local_time_h = (t_gal_s / SECONDS_PER_HOUR + lon_deg / 15.0).rem_euclid(24.0);
    let solar = 0.5 + 0.5 * libm::cos((local_time_h - 14.0) * (2.0 * std::f64::consts::PI / 24.0));
    let diurnal = 0.35 + 0.65 * solar.max(0.0);
    let seasonal = 1.0
        + 0.08
            * libm::cos(
                (day_of_year - 172.0) * (2.0 * std::f64::consts::PI / DAYS_PER_JULIAN_YEAR),
            );
    let mu_ratio = mu_deg / 22.0;
    let equatorial = 1.0 + 0.35 * libm::exp(-(mu_ratio * mu_ratio));

    let vertical_tecu = (2.5 + 0.135 * az) * diurnal * seasonal * equatorial;
    let mapping = single_layer_mapping(el_deg);
    let stec_tecu = vertical_tecu.max(0.0) * mapping;
    let delay_per_tecu_m = 40.3e16 / (frequency_hz * frequency_hz);
    stec_tecu * delay_per_tecu_m
}

/// Effective ionisation level `Az` from Galileo broadcast coefficients.
///
/// A zero broadcast set selects the Galileo-recommended default value of 63.7
/// solar-flux units. Nonzero sets are evaluated as `ai0 + ai1*mu + ai2*mu^2`
/// and clipped to the NeQuick-G driver range.
pub fn galileo_effective_ionisation_level(
    coeffs: &GalileoNequickCoeffs,
    modified_dip_latitude_deg: f64,
) -> f64 {
    if coeffs.ai0 == 0.0 && coeffs.ai1 == 0.0 && coeffs.ai2 == 0.0 {
        return 63.7;
    }
    (coeffs.ai0
        + coeffs.ai1 * modified_dip_latitude_deg
        + coeffs.ai2 * modified_dip_latitude_deg * modified_dip_latitude_deg)
        .clamp(0.0, 400.0)
}

fn galileo_modified_dip_latitude_deg(lat_deg: f64, lon_deg: f64) -> f64 {
    let lat = lat_deg * DEG_TO_RAD;
    let lon = lon_deg * DEG_TO_RAD;

    // Centered-dipole approximation used only to drive the broadcast Az
    // polynomial without shipping the full MODIP grid alongside this crate.
    let pole_lat = 80.37 * DEG_TO_RAD;
    let pole_lon = -72.62 * DEG_TO_RAD;
    let dip_lat = libm::asin(
        libm::sin(lat) * libm::sin(pole_lat)
            + libm::cos(lat) * libm::cos(pole_lat) * libm::cos(lon - pole_lon),
    );
    let magnetic_dip = libm::atan(2.0 * libm::tan(dip_lat));
    let denom = libm::cos(lat).max(1.0e-12).sqrt();
    libm::atan(libm::tan(magnetic_dip) / denom) * RAD_TO_DEG
}

fn single_layer_mapping(el_deg: f64) -> f64 {
    let el_rad = el_deg.max(0.1) * DEG_TO_RAD;
    let earth_radius_m = MEAN_EARTH_RADIUS_M;
    let shell_radius_m = earth_radius_m + 450_000.0;
    let arg = earth_radius_m / shell_radius_m * libm::cos(el_rad);
    1.0 / (1.0 - arg * arg).max(1.0e-12).sqrt()
}

/// IONEX vertical-TEC-grid slant ionospheric group delay (positive meters).
///
/// Maps the parsed [`Ionex`] vertical-TEC grid to the line of sight with the
/// arithmetic of RTKLIB demo5 `iontec` with option 0 (earth-fixed, single
/// layer), bit for bit: the single-layer pierce point `ionppp` forms at the
/// product's shell height for a receiver at its height, on the far meridian
/// where the line of sight crosses a pole; `interptec`'s four-term bilinear
/// VTEC on each of the two maps bracketing `epoch`; each map's L1 delay
/// `(40.3e16 / f_L1^2) m VTEC` with the obliquity factor `m = 1/sqrt(1 - s^2)`;
/// a linear-in-time blend of the two delays; and the `(f_L1 / f)^2` scaling
/// with which RTKLIB `rescode` carries the L1 delay to the carrier.
///
/// The shell height `H` is the product's `HGT1`. Where the product has height
/// maps that give every node one and the same height, `H` is `HGT1` plus that
/// height, since IONEX 1 computes a node's height above the base radius as
/// `HGT1` plus the value its height map gives.
///
/// The receiver geodetic latitude, longitude and height come from `receiver`.
/// As in `ionppp`, the receiver lies at radius `Re + h / 1000` kilometers, with
/// `Re` the product's base radius and `h` the height in meters, so
/// `s = (Re + h/1000) / (Re + H) cos(E)` at shell height `H`, and the height
/// moves the pierce point and the obliquity factor. From any receiver at a
/// positive radius below the shell, `s` is below 1 at every elevation and the
/// line of sight crosses the shell: this evaluator gives a delay there at
/// every height, below -1000 m included. A receiver at a radius that is not
/// positive has no local vertical; this evaluator returns
/// [`Error::InvalidInput`] for it. A receiver above the shell, at a
/// radius `Re + h/1000` greater than `Re + H`, has no line of sight that
/// crosses the shell, since the radius along a line of sight at a nonnegative
/// elevation never decreases; this evaluator returns [`Error::InvalidInput`]
/// for it at every elevation. A receiver on the shell has a pierce point at
/// itself. Along the horizontal, where `s` is 1 and RTKLIB's slant factor is
/// infinite, this evaluator returns [`Error::InvalidInput`]. Above the
/// horizontal `s` is `cos(E)`, which rounds to 1 for elevations up to about
/// 1.05e-8 rad; RTKLIB's slant factor is infinite there too, and this evaluator
/// uses the obliquity factor `1/sin(E)` at the receiver, since
/// `1 - s^2 = sin^2(E)`. It carries the blended vertical delay to the carrier
/// before it divides by `sin(E)`, so the delay is refused as not finite only
/// where the delay on that carrier leaves the binary64 range.
///
/// `epoch` is an instant in its own time scale. IONEX map epochs are UT, which
/// the reader takes as UTC, so the query is carried onto UTC exactly before it
/// is compared with them: a GPST query of 2017-01-01 00:00:18 is the map at
/// 00:00:00 UTC. RTKLIB `readionex` reads the map epochs with `epoch2time` and
/// no `utc2gpst`, and `iontec` compares them with a GPST time, so RTKLIB
/// applies each map at the GPST instant that has its UTC label's count, 18 s
/// (in 2017) before the instant the map states. The UT time system is part of
/// the format, so this evaluator departs from RTKLIB here and applies each map
/// at the instant the product states. A query on a whole UTC second lands
/// exactly on the product's own epoch axis, with no float-rounded time entering
/// the temporal bracket; a fraction of a second is carried with it (see
/// [`IonexEpochError`] for the instants refused). `frequency_hz` is the carrier
/// on which the delay is reported. The returned value is positive meters that
/// increase the pseudorange.
///
/// This evaluator also departs from `iontec` where RTKLIB gives no delay or
/// reads the grid otherwise:
///
/// - On the last map's epoch `iontec` looks for a later map and finds none, and
///   a single-map product gives it no interval. This evaluator gives that map's
///   delay, which is RTKLIB `iondelay`'s on it.
/// - `interptec` interpolates a cell only when its four nodes lie on the grid
///   and hold positive values, and otherwise returns the nearest of them that
///   does, or their mean. This evaluator applies its own coverage and
///   missing-node policies there instead: by default it refuses a pierce point
///   outside the product's latitudes and a cell whose interpolation weights a
///   non-available node. It interpolates a zero or negative value the product
///   gives, interpolates along the grid's last latitude row or a grid line
///   whose far node is non-available, and interpolates across the cell that
///   closes a longitude axis such as 0 to 355 by 5, which RTKLIB reads as
///   leaving the grid.
/// - Where the arcsine argument that names the pierce-point longitude rounds
///   past `[-1, 1]`, RTKLIB gives no delay; this evaluator holds it at the
///   bound, or takes the receiver's meridian at a pole.
/// - Below -1000 m `iontec` returns a zero delay and the variance it gives
///   where there is no TEC, a placeholder that keeps a solver iterate near the
///   Earth's centre off the model, before it reads a map. `ionppp` and
///   `iondelay` have no such limit. This evaluator gives the delay `iondelay`
///   forms at the receiver's height on each bracketing map, blended as
///   `iontec` blends.
/// - RTKLIB `readionexb` reads no `HEIGHT MAP`, so RTKLIB maps every product
///   at `HGT1`. Where a product's height maps give every node one nonzero
///   height, this evaluator maps at `HGT1` plus that height, the single-layer
///   height IONEX 1 states. It refuses a product whose height maps give nodes
///   different heights or give one as non-available.
/// - From a receiver above the shell, `ionppp` intersects the shell on the
///   line of sight extended behind the receiver, and wherever `s` is below 1
///   `iontec` returns the delay at that point; this evaluator refuses the
///   receiver.
/// - From a receiver on the shell, above the horizontal where `s` rounds to 1,
///   RTKLIB's slant factor is infinite and so is `iontec`'s delay, or NaN on a
///   map epoch; this evaluator gives the delay at the receiver with the
///   obliquity factor `1/sin(E)`, dividing the vertical delay on the carrier
///   by `sin(E)`.
/// - Below about 1.2e-145 Hz the squared ratio `rescode` carries the L1 delay
///   to the carrier with, `SQR(FREQL1/freq)`, leaves the binary64 range, and
///   RTKLIB's delay is infinite, or NaN for a zero delay. This evaluator keeps
///   a zero delay's sign and scales any other delay as RTKLIB's operations
///   would round it with an unbounded exponent range; a delay outside the
///   binary64 range is an error.
///
/// This default entry uses [`IonexSlantPolicy::default`]: it refuses a query
/// outside the product's coverage, one whose interpolation weights a
/// non-available node, and a product whose height maps do not give every node
/// one height. It maps with the single-layer `1/cos(z')` whatever the product's
/// `MAPPING FUNCTION` declares; [`ionex_slant_delay_with_policy`] reports what a
/// product declaring anything but `COSZ` declares in
/// [`IonexSlantDelayStatus::assumed_mapping`].
///
/// A UTC or GLONASST `:60` label has no place on the count the maps are
/// interpolated on and is refused.
pub fn ionex_slant_delay(
    ionex: &Ionex,
    receiver: Wgs84Geodetic,
    elevation_rad: f64,
    azimuth_rad: f64,
    epoch: Instant,
    frequency_hz: f64,
) -> Result<f64> {
    Ok(ionex_slant_delay_with_policy(
        ionex,
        receiver,
        elevation_rad,
        azimuth_rad,
        epoch,
        frequency_hz,
        IonexSlantPolicy::default(),
    )?
    .delay_m)
}

/// IONEX slant delay with explicit coverage, missing-node and mapping policies.
///
/// A UTC or GLONASST `:60` label has no place on the count the maps are
/// interpolated on and is refused.
pub fn ionex_slant_delay_with_policy(
    ionex: &Ionex,
    receiver: Wgs84Geodetic,
    elevation_rad: f64,
    azimuth_rad: f64,
    epoch: Instant,
    frequency_hz: f64,
    policy: IonexSlantPolicy,
) -> Result<IonexSlantDelayEvaluation> {
    validate_ionex_slant_inputs(receiver, elevation_rad, azimuth_rad, frequency_hz)?;

    let evaluation = ionex_slant_delay_unchecked_with_policy(
        ionex,
        IonexSlantRequest {
            receiver,
            elevation_rad,
            azimuth_rad,
            epoch,
            frequency_hz,
        },
        ionex_vtec_grid_view(ionex),
        &slant_shell_height(ionex, policy.mapping),
        policy,
    )?;
    validate::finite(evaluation.delay_m, "ionosphere_delay_m").map_err(non_finite)?;
    Ok(evaluation)
}

/// IONEX vertical-TEC-grid slant ionospheric group delay (positive meters) at a
/// UTC [`RtklibEpoch`].
///
/// Matches [`ionex_slant_delay`] while accepting whole UTC J2000 seconds and a
/// binary64 second fraction directly (the representation of RTKLIB's
/// `gtime_t`), without projecting onto integer nanoseconds or a day fraction
/// first.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{Instant, RtklibEpoch};
/// use sidereon_core::atmosphere::{
///     ionex_slant_delay_at_rtklib_epoch, Ionex, IonexHeader, IonexMappingFunction, TecGridSamples,
/// };
/// use sidereon_core::constants::{DEG_TO_RAD, F_L1_HZ};
/// use sidereon_core::Wgs84Geodetic;
///
/// let map0 = Instant::from_utc_civil(2020, 6, 25, 0, 0, 0.0).unwrap();
/// let map1 = Instant::from_utc_civil(2020, 6, 25, 2, 0, 0.0).unwrap();
/// let samples = TecGridSamples {
///     map_epochs: vec![map0, map1],
///     lat_nodes_deg: vec![60.0, 40.0],
///     lon_nodes_deg: vec![0.0, 20.0],
///     dlat_deg: -20.0,
///     dlon_deg: 20.0,
///     shell_height_km: 450.0,
///     base_radius_km: 6371.0,
///     exponent: -1,
///     tec_maps: vec![
///         vec![vec![Some(10.0), Some(10.0)], vec![Some(10.0), Some(10.0)]],
///         vec![vec![Some(14.0), Some(14.0)], vec![Some(14.0), Some(14.0)]],
///     ],
///     rms_maps: Vec::new(),
///     height_maps: Vec::new(),
///     header: IonexHeader::new(IonexMappingFunction::CosZ),
/// };
/// let ionex = Ionex::from_samples(samples).unwrap();
/// let receiver = Wgs84Geodetic::new(50.0 * DEG_TO_RAD, 10.0 * DEG_TO_RAD, 0.0).unwrap();
/// let epoch = RtklibEpoch::from_civil(2020, 6, 25, 1, 0, 0.123_456_789_012_345).unwrap();
/// let delay_m = ionex_slant_delay_at_rtklib_epoch(
///     &ionex,
///     receiver,
///     45.0 * DEG_TO_RAD,
///     0.0,
///     epoch,
///     F_L1_HZ,
/// )
/// .unwrap();
/// assert!(delay_m > 0.0);
/// ```
pub fn ionex_slant_delay_at_rtklib_epoch(
    ionex: &Ionex,
    receiver: Wgs84Geodetic,
    elevation_rad: f64,
    azimuth_rad: f64,
    epoch: RtklibEpoch,
    frequency_hz: f64,
) -> Result<f64> {
    Ok(ionex_slant_delay_with_policy_at_rtklib_epoch(
        ionex,
        receiver,
        elevation_rad,
        azimuth_rad,
        epoch,
        frequency_hz,
        IonexSlantPolicy::default(),
    )?
    .delay_m)
}

/// IONEX slant delay at a UTC [`RtklibEpoch`] with explicit coverage,
/// missing-node and mapping policies.
pub fn ionex_slant_delay_with_policy_at_rtklib_epoch(
    ionex: &Ionex,
    receiver: Wgs84Geodetic,
    elevation_rad: f64,
    azimuth_rad: f64,
    epoch: RtklibEpoch,
    frequency_hz: f64,
    policy: IonexSlantPolicy,
) -> Result<IonexSlantDelayEvaluation> {
    validate_ionex_slant_inputs(receiver, elevation_rad, azimuth_rad, frequency_hz)?;
    let query_time = utc_query_time_from_rtklib_epoch(epoch)?;
    let evaluation = ionex_slant_delay_at_utc_query_time(
        ionex,
        receiver,
        elevation_rad,
        azimuth_rad,
        query_time,
        frequency_hz,
        ionex_vtec_grid_view(ionex),
        &slant_shell_height(ionex, policy.mapping),
        policy,
    )?;
    validate::finite(evaluation.delay_m, "ionosphere_delay_m").map_err(non_finite)?;
    Ok(evaluation)
}

fn utc_query_time_from_rtklib_epoch(epoch: RtklibEpoch) -> Result<UtcQueryTime> {
    let (whole, fraction) = epoch.parts();
    validate::finite(fraction, "epoch.fraction").map_err(non_finite)?;
    if !(0.0..=1.0).contains(&fraction) {
        return Err(invalid_input("epoch.fraction", "out of range"));
    }
    if fraction >= 1.0 {
        let seconds =
            whole
                .checked_add(1)
                .ok_or(Error::IonexEpoch(IonexEpochError::OutOfRange {
                    scale: TimeScale::Utc,
                }))?;
        return Ok(UtcQueryTime {
            seconds,
            fraction: 0.0,
        });
    }
    Ok(UtcQueryTime {
        seconds: whole,
        fraction,
    })
}

/// One IONEX slant-delay query for [`ionex_slant_delays`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct IonexSlantRequest {
    /// Receiver geodetic position.
    pub receiver: Wgs84Geodetic,
    /// Satellite elevation above the local horizon, radians.
    pub elevation_rad: f64,
    /// Satellite azimuth, radians.
    pub azimuth_rad: f64,
    /// Query epoch, in any time scale the query can be carried onto UTC from
    /// exactly (see [`ionex_slant_delay`]).
    pub epoch: Instant,
    /// Carrier frequency on which to report the delay, hertz.
    pub frequency_hz: f64,
}

impl IonexSlantRequest {
    /// Build a slant-delay query from its receiver, geometry, epoch, and
    /// carrier-frequency inputs.
    #[must_use]
    pub const fn new(
        receiver: Wgs84Geodetic,
        elevation_rad: f64,
        azimuth_rad: f64,
        epoch: Instant,
        frequency_hz: f64,
    ) -> Self {
        Self {
            receiver,
            elevation_rad,
            azimuth_rad,
            epoch,
            frequency_hz,
        }
    }
}

/// Batch IONEX vertical-TEC-grid slant ionospheric group delays.
///
/// Evaluates `requests` into `out` one-to-one. The output slice must have the
/// same length as the request slice. Each request uses the same validation order
/// and scalar kernel as [`ionex_slant_delay`], while the borrowed grid view is
/// built once for the batch.
///
/// A UTC or GLONASST `:60` label has no place on the count the maps are
/// interpolated on and is refused.
pub fn ionex_slant_delays(
    ionex: &Ionex,
    requests: &[IonexSlantRequest],
    out: &mut [f64],
) -> Result<()> {
    if out.len() != requests.len() {
        return Err(Error::InvalidInput(format!(
            "IONEX slant output length {} does not match request length {}",
            out.len(),
            requests.len()
        )));
    }

    let grid = ionex_vtec_grid_view(ionex);
    let shell_height_km = slant_shell_height(ionex, IonexSlantPolicy::default().mapping);
    for (request, output) in requests.iter().zip(out.iter_mut()) {
        validate_ionex_slant_request(*request)?;

        let evaluation = ionex_slant_delay_unchecked_with_policy(
            ionex,
            *request,
            grid,
            &shell_height_km,
            IonexSlantPolicy::default(),
        )?;
        let delay_m = evaluation.delay_m;
        validate::finite(delay_m, "ionosphere_delay_m").map_err(non_finite)?;
        debug_assert!(delay_m.is_finite());
        *output = delay_m;
    }
    Ok(())
}

/// Evaluate IONEX slant delays as one result per request.
///
/// This keeps batch-level plumbing out of per-element failures: malformed rows
/// and strict coverage misses are returned in their own element, matching the
/// loud batch convention used by terrain lookups.
///
/// A UTC or GLONASST `:60` label has no place on the count the maps are
/// interpolated on and is refused.
pub fn ionex_slant_delay_results(
    ionex: &Ionex,
    requests: &[IonexSlantRequest],
    policy: IonexSlantPolicy,
) -> Vec<Result<IonexSlantDelayEvaluation>> {
    let grid = ionex_vtec_grid_view(ionex);
    let shell_height_km = slant_shell_height(ionex, policy.mapping);
    requests
        .iter()
        .map(|request| {
            validate_ionex_slant_request(*request)?;
            let evaluation = ionex_slant_delay_unchecked_with_policy(
                ionex,
                *request,
                grid,
                &shell_height_km,
                policy,
            )?;
            validate::finite(evaluation.delay_m, "ionosphere_delay_m").map_err(non_finite)?;
            Ok(evaluation)
        })
        .collect()
}

impl Ionex {
    /// Evaluate a batch of IONEX slant ionospheric group delays into `out`.
    ///
    /// This is the method form of [`ionex_slant_delays`]. Parsed products and
    /// products built with [`Ionex::from_samples`] use the same stored grid
    /// fields, so both routes reach the same scalar kernel in input order. Each
    /// output element is bit-identical to the matching [`ionex_slant_delay`]
    /// call.
    ///
    /// A UTC or GLONASST `:60` label has no place on the count the maps are
    /// interpolated on and is refused.
    pub fn slant_delays_batch(
        &self,
        requests: &[IonexSlantRequest],
        out: &mut [f64],
    ) -> Result<()> {
        ionex_slant_delays(self, requests, out)
    }

    /// Evaluate a batch of IONEX slant ionospheric group delays into a new
    /// contiguous vector.
    ///
    /// This convenience method allocates exactly one output vector and delegates
    /// to [`Self::slant_delays_batch`]. Values are bit-identical to the scalar
    /// [`ionex_slant_delay`] sequence for the same requests.
    pub fn slant_delays_batch_vec(&self, requests: &[IonexSlantRequest]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; requests.len()];
        self.slant_delays_batch(requests, &mut out)?;
        Ok(out)
    }

    /// Evaluate IONEX slant ionospheric group delays as one result per request.
    pub fn slant_delays_batch_results(
        &self,
        requests: &[IonexSlantRequest],
        policy: IonexSlantPolicy,
    ) -> Vec<Result<IonexSlantDelayEvaluation>> {
        ionex_slant_delay_results(self, requests, policy)
    }
}

fn ionex_slant_delay_unchecked_with_policy(
    ionex: &Ionex,
    request: IonexSlantRequest,
    grid: slant::VtecGridView<'_>,
    shell: &core::result::Result<SlantShell, IonexSlantRefusal>,
    policy: IonexSlantPolicy,
) -> Result<IonexSlantDelayEvaluation> {
    let query_time = utc_query_time(request.epoch).map_err(Error::IonexEpoch)?;
    ionex_slant_delay_at_utc_query_time(
        ionex,
        request.receiver,
        request.elevation_rad,
        request.azimuth_rad,
        query_time,
        request.frequency_hz,
        grid,
        shell,
        policy,
    )
}

#[allow(clippy::too_many_arguments)]
fn ionex_slant_delay_at_utc_query_time(
    ionex: &Ionex,
    receiver: Wgs84Geodetic,
    elevation_rad: f64,
    azimuth_rad: f64,
    query_time: UtcQueryTime,
    frequency_hz: f64,
    grid: slant::VtecGridView<'_>,
    shell: &core::result::Result<SlantShell, IonexSlantRefusal>,
    policy: IonexSlantPolicy,
) -> Result<IonexSlantDelayEvaluation> {
    let shell = match shell {
        Ok(shell) => shell,
        Err(refusal) => return Err(Error::IonexSlantUnavailable(refusal.clone())),
    };
    let (components, held, degraded) = slant::slant_delay_components_with_policy(
        slant::PierceLineOfSight {
            lat_rad: receiver.lat_rad,
            lon_rad: receiver.lon_rad,
            height_m: receiver.height_m,
            az_rad: azimuth_rad,
            el_rad: elevation_rad,
        },
        frequency_hz,
        ionex.base_radius_km(),
        shell.height_km,
        query_time,
        grid,
        policy,
    )
    .map_err(|miss| match miss {
        slant::SlantMiss::Coverage(error) => Error::IonexOutOfCoverage(error),
        slant::SlantMiss::Nodes(gap) => Error::IonexNodesNotAvailable(Box::new(gap)),
        slant::SlantMiss::NoReceiverRadius => invalid_input(
            "receiver.height_m",
            "puts the receiver at or below the centre of the base sphere",
        ),
        slant::SlantMiss::AboveShell => {
            invalid_input("receiver.height_m", "is above the shell height")
        }
        slant::SlantMiss::NoPiercePoint => invalid_input(
            "receiver.height_m",
            "and elevation_rad give a line of sight that does not cross the shell",
        ),
    })?;
    Ok(IonexSlantDelayEvaluation {
        delay_m: components.delay_m,
        status: IonexSlantDelayStatus {
            held,
            degraded,
            assumed_mapping: shell.assumed_mapping,
        },
    })
}

/// The single layer a slant delay on `ionex` maps vertical TEC on.
#[derive(Clone, Copy)]
struct SlantShell {
    /// Height of the layer above the base radius, kilometers.
    height_km: f64,
    /// Which mapping function the product declares where the single-layer
    /// factor maps a product declaring anything but `COSZ`, as
    /// [`IonexSlantDelayStatus::assumed_mapping`].
    assumed_mapping: Option<IonexAssumedMapping>,
}

/// The shell a slant delay on `ionex` uses under `mapping`, or the reason the
/// product gives none.
fn slant_shell_height(
    ionex: &Ionex,
    mapping: IonexMappingPolicy,
) -> core::result::Result<SlantShell, IonexSlantRefusal> {
    let height_km = ionex.uniform_shell_height_km().clone()?;
    let declared = &ionex.header().mapping_function;
    // `IonexAssumedMapping::of` gives `None` for `COSZ`, the factor applied, so
    // a product declaring it carries nothing in its status either way.
    match (mapping, declared) {
        (_, Some(IonexMappingFunction::CosZ)) => Ok(SlantShell {
            height_km,
            assumed_mapping: None,
        }),
        (IonexMappingPolicy::SingleLayer, declared) => Ok(SlantShell {
            height_km,
            assumed_mapping: IonexAssumedMapping::of(declared),
        }),
        (IonexMappingPolicy::Declared, declared) => Err(IonexSlantRefusal::MappingFunction(
            IonexMappingDeclaration::of(declared),
        )),
    }
}

#[cfg(all(test, sidereon_repo_tests))]
fn uniform_shell_height(ionex: &Ionex) -> core::result::Result<f64, IonexSlantRefusal> {
    ionex.uniform_shell_height_km().clone()
}

fn ionex_vtec_grid_view(ionex: &Ionex) -> slant::VtecGridView<'_> {
    slant::VtecGridView {
        map_epochs_j2000_s: ionex.map_epochs_j2000_s_slice(),
        maps: ionex.tec_maps(),
        lat_arr: ionex.lat_nodes_deg(),
        lon_arr: ionex.lon_nodes_deg(),
        dlat: ionex.dlat_deg(),
        dlon: ionex.dlon_deg(),
    }
}

fn validate_ionex_slant_request(request: IonexSlantRequest) -> Result<()> {
    validate_ionex_slant_inputs(
        request.receiver,
        request.elevation_rad,
        request.azimuth_rad,
        request.frequency_hz,
    )
}

fn validate_ionex_slant_inputs(
    receiver: Wgs84Geodetic,
    elevation_rad: f64,
    azimuth_rad: f64,
    frequency_hz: f64,
) -> Result<()> {
    validate_receiver(receiver)?;
    validate::finite(elevation_rad, "elevation_rad").map_err(non_finite)?;
    validate_elevation_rad(elevation_rad, "elevation_rad")?;
    validate::finite(azimuth_rad, "azimuth_rad").map_err(non_finite)?;
    validate_frequency(frequency_hz)
}

fn validate_klobuchar_params(params: &KlobucharParams) -> Result<()> {
    for (index, &value) in params.alpha.iter().enumerate() {
        validate::finite(value, if index == 0 { "alpha" } else { "alpha[]" })
            .map_err(non_finite)?;
    }
    for (index, &value) in params.beta.iter().enumerate() {
        validate::finite(value, if index == 0 { "beta" } else { "beta[]" }).map_err(non_finite)?;
    }
    Ok(())
}

fn validate_galileo_nequick_coeffs(coeffs: &GalileoNequickCoeffs) -> Result<()> {
    validate::finite(coeffs.ai0, "ai0").map_err(non_finite)?;
    validate::finite(coeffs.ai1, "ai1").map_err(non_finite)?;
    validate::finite(coeffs.ai2, "ai2")
        .map(|_| ())
        .map_err(non_finite)
}

fn validate_galileo_eval(eval: GalileoNequickEval) -> Result<()> {
    validate_lat_deg(eval.lat_deg, "lat_deg")?;
    validate_lon_deg(eval.lon_deg, "lon_deg")?;
    validate_el_deg(eval.el_deg, "el_deg")?;
    validate_second_of_day(eval.t_gal_s, "t_gal_s")?;
    validate::finite(eval.day_of_year, "day_of_year").map_err(non_finite)?;
    if !(1.0..367.0).contains(&eval.day_of_year) {
        return Err(invalid_input("day_of_year", "out of range"));
    }
    validate_frequency(eval.frequency_hz)
}

pub(crate) fn validate_receiver(receiver: Wgs84Geodetic) -> Result<()> {
    validate::finite(receiver.lat_rad, "receiver.lat_rad").map_err(non_finite)?;
    validate::finite(receiver.lon_rad, "receiver.lon_rad").map_err(non_finite)?;
    validate::finite(receiver.height_m, "receiver.height_m").map_err(non_finite)?;
    if !(-core::f64::consts::FRAC_PI_2..=core::f64::consts::FRAC_PI_2).contains(&receiver.lat_rad) {
        return Err(invalid_input("receiver.lat_rad", "out of range"));
    }
    if !(-core::f64::consts::PI..=core::f64::consts::PI).contains(&receiver.lon_rad) {
        return Err(invalid_input("receiver.lon_rad", "out of range"));
    }
    Ok(())
}

fn validate_instant(epoch: Instant) -> Result<()> {
    match civil_clock_instant(epoch).repr {
        InstantRepr::JulianDate(split) => {
            validate::finite(split.jd_whole, "epoch.jd_whole").map_err(non_finite)?;
            validate::finite(split.fraction, "epoch.fraction").map_err(non_finite)?;
            if !(-1.0..=1.0).contains(&split.fraction) {
                return Err(invalid_input("epoch.fraction", "out of range"));
            }
        }
        InstantRepr::Nanos(_) => {}
    }
    Ok(())
}

fn validate_lat_deg(value: f64, field: &'static str) -> Result<()> {
    validate::finite(value, field).map_err(non_finite)?;
    if !(-90.0..=90.0).contains(&value) {
        return Err(invalid_input(field, "out of range"));
    }
    Ok(())
}

fn validate_lon_deg(value: f64, field: &'static str) -> Result<()> {
    validate::finite(value, field).map_err(non_finite)?;
    if !(-180.0..=180.0).contains(&value) {
        return Err(invalid_input(field, "out of range"));
    }
    Ok(())
}

pub(crate) fn validate_elevation_rad(value: f64, field: &'static str) -> Result<()> {
    if !(0.0..=core::f64::consts::FRAC_PI_2).contains(&value) {
        return Err(invalid_input(field, "out of range"));
    }
    Ok(())
}

fn validate_el_deg(value: f64, field: &'static str) -> Result<()> {
    validate::finite(value, field).map_err(non_finite)?;
    if !(0.0..=90.0).contains(&value) {
        return Err(invalid_input(field, "out of range"));
    }
    Ok(())
}

fn validate_second_of_day(value: f64, field: &'static str) -> Result<()> {
    validate::finite(value, field).map_err(non_finite)?;
    if !(0.0..SECONDS_PER_DAY).contains(&value) {
        return Err(invalid_input(field, "out of range"));
    }
    Ok(())
}

pub(crate) fn validate_frequency(frequency_hz: f64) -> Result<()> {
    validate::finite(frequency_hz, "frequency_hz").map_err(non_finite)?;
    if frequency_hz <= 0.0 {
        return Err(invalid_input("frequency_hz", "not positive"));
    }
    Ok(())
}

fn non_finite(error: validate::FieldError) -> Error {
    invalid_input(error.field(), error.reason())
}

fn invalid_input(field: &'static str, reason: &'static str) -> Error {
    Error::InvalidInput(format!("{field} {reason}"))
}

/// `epoch` in `target`, which is GPS time or Galileo System Time. The two and QZSS
/// time have the same labels, so an epoch in one of them is returned as it is.
fn system_time(epoch: Instant, target: TimeScale) -> Result<Instant> {
    use crate::astro::time::scales::{timescale_offset_at_s, tt_minus_coordinate_seconds_at_jd};

    let epoch = civil_clock_instant(epoch);
    let label_jd = julian_date_from_instant(epoch);
    let (scale, coordinate_s, utc_jd) = match epoch.scale {
        TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => return Ok(epoch),
        scale @ (TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb) => (
            TimeScale::Tt,
            tt_minus_coordinate_seconds_at_jd(scale, label_jd),
            label_jd,
        ),
        TimeScale::Glonasst => (TimeScale::Glonasst, 0.0, label_jd - 3.0 / 24.0),
        scale => (scale, 0.0, label_jd),
    };
    let no_time = || invalid_input("epoch", "no time in the scale of the model");
    let offset_s =
        coordinate_s + timescale_offset_at_s(scale, target, utc_jd).map_err(|_| no_time())?;
    match epoch.stated() {
        StatedEpoch::Nanos(nanos) => nanos
            .checked_add((offset_s * 1.0e9).round() as i128)
            .map(|nanos| Instant::from_nanos(target, nanos))
            .ok_or_else(no_time),
        StatedEpoch::Split(split) => {
            // The same whole days and rest for every split of one time.
            let (sum, rest) = two_sum(split.jd_whole, split.fraction);
            let jd_whole = libm::floor(sum);
            let start = JulianDateSplit {
                jd_whole,
                fraction: (sum - jd_whole) + rest,
            };
            Ok(Instant::from_julian_date(
                target,
                advance_split(start, offset_s),
            ))
        }
        StatedEpoch::LeapSecond(_) => Err(invalid_input("epoch", "a leap second")),
    }
}
