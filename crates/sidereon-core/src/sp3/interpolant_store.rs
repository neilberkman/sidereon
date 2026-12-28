//! Memory-mappable precise-ephemeris interpolant store.
//!
//! The store is the offline form of [`PreciseEphemerisInterpolant`]: a fixed
//! header, a sorted satellite index, and one aligned payload per satellite.
//!
//! - **Versions 3 and 6** are written from parsed [`Sp3`] products and
//!   sample-backed interpolants with linear clocks. They store the product epoch
//!   axis, metre-scaled orbit nodes, linear clock records (including
//!   clock-event flags), and record-accuracy variances so that evaluation
//!   reproduces parsed [`Sp3`] bit for bit. Each accuracy code's variance is
//!   the square of the `float` deviation RTKLIB `readsp3b` stores for it, in
//!   metres, and for the clock in seconds times the speed of light; the
//!   ephemeris variance recovers that deviation exactly. UTC and GLO products
//!   use Version 6 for their continuous civil epoch axis and unique scalar
//!   grid labels. Version 5 stores carry the continuous axis. Version 4 stores
//!   use the UTC midnight boundary for both time systems. Version 3 was
//!   introduced in 4.4.0. The 4.3.0 writer emits Version 2.
//!   Version 3 uses time-scale tag 12 for a GPS-labelled SP3 product with
//!   default interpolation. Tag 7 identifies a GPST axis without a label.
//!   Tag 12 stores a count at header byte 56 for an optional table after the
//!   satellite payloads. The 72-byte records hold the satellite, product epoch
//!   index, position, orbit deviations, clock and clock deviation for `readsp3b`
//!   nodes whose ordinary product orbit or clock is absent.
//! - **Version 2** is written from interpolants with cubic clocks.
//!   Payloads carry kilometre position nodes at `f64` seconds, record-accuracy
//!   outcomes, and fitted cubic clock spline coefficients. Orbit interpolation
//!   uses RTKLIB `pephpos` on the positions converted to metres. A complete
//!   default eleven-node stencil spans irregular intervals and allows up to
//!   900 s of extrapolation, including when the default factor of 1.5 is
//!   supplied explicitly. Other factors require a complete stencil from the
//!   selected contiguous run. Opening validates bytes and builds lightweight
//!   indexes. Clock arcs are evaluated from their stored coefficients, except
//!   the arcs whose coefficients a sidereon-core 4.3.0 writer computed
//!   differently from the current spline fit: an arc of three clock nodes, and
//!   an arc of four or more whose last two intervals differ. Opening refits
//!   those from the clock nodes the artifact stores, so an artifact written by
//!   4.3.0 or later gives the same spline clocks as
//!   [`crate::sp3::PreciseEphemerisSamples::from_cubic_clock_samples`] on the same nodes. Nothing is
//!   refit during evaluation.
//! - **Version 7** is Version 2 for a UTC or GLONASST source with a leap second
//!   among its nodes. Its nodes count elapsed seconds from the first one, and
//!   header byte 56 holds GPS - UTC there as a little-endian i64. A Version 1 or
//!   2 store with a leap second among its nodes holds the count of its scale,
//!   one second short after it, and is read on that count.
//! - **Version 1** artifacts remain readable with the same sample-backed
//!   recipe and open-time clock-arc refit as Version 2, and report unknown
//!   record accuracy.
//!
//! All versions record the source's [`Sp3InterpolationOptions`] gap threshold
//! factor at bytes 48..56 as a little-endian f64, with all-zero bytes meaning
//! the default. Version 1 artifacts written before that header field existed
//! contain zeros there and read with the default policy.

use crate::artifact_bytes::{ArtifactBytes, DigestProvenance};
use std::collections::BTreeMap;
use std::fs;
use std::mem;
use std::path::{Path, PathBuf};

use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::{ExactEpoch, ExactEpochQuery, RtklibEpoch};
use crate::constants::{KM_TO_M, US_TO_S};
use crate::frame::ItrfPositionM;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::observables::{
    ObservableEphemerisSource, ObservableState, ObservableStateBatch, ObservablesError,
};
use crate::sp3::interp::{
    interpolate_sample_position, query_minus_node_cmp, sample_state, sample_variance_m2,
    ClockSplineArc, Sp3InterpolationOptions, DEFAULT_GAP_THRESHOLD_FACTOR,
};
use crate::sp3::interpolant::{FittedPreciseSatSeries, InterpolantBacking, ProductInterpolantData};
use crate::sp3::rtklib::{
    civil_grid_epoch, eval_product_orbit_clock, peph_orbit_std_m, product_clock_std_s,
    product_instant_epoch, product_instant_epoch_with_axis, product_variance_m2,
    uses_civil_leap_labels, version_4_civil_epoch, ProductClockRecord, SppProductNode,
    SppProductNodes,
};
use crate::sp3::sample_axis::SampleAxis;
use crate::sp3::{PreciseEphemerisInterpolant, Sp3, Sp3AccuracyValue, Sp3State};
use crate::{validate, Error, Result};

mod epochs;
pub use epochs::{PreciseStoreEpochError, PreciseStoreRecord};

const STORE_MAGIC: &[u8; 8] = b"PEMAP001";
const STORE_VERSION_SAMPLE_AXIS: u16 = 7;
const STORE_VERSION_CIVIL_GRID: u16 = 6;
const STORE_VERSION_CIVIL_AXIS: u16 = 5;
const STORE_VERSION_MIDNIGHT_AXIS: u16 = 4;
const STORE_VERSION_PRODUCT: u16 = 3;
const STORE_VERSION: u16 = 2;
const STORE_VERSION_WITHOUT_ACCURACY: u16 = 1;
// Tag 7 is a GPST axis shared by GPS and IRN. This tag retains the GPS label.
const V3_GPS_PRODUCT_TAG: u8 = 12;
const STORE_ALIGNMENT: usize = 4096;
const STORE_HEADER_LEN: usize = 64;
const SAT_INDEX_RECORD_LEN: usize = 96;
const CLOCK_NODE_RECORD_LEN: usize = 24;
const CLOCK_ARC_RECORD_LEN: usize = 64;
const ACCURACY_VALUE_RECORD_LEN: usize = 16;
const V3_PRODUCT_HEADER_LEN: usize = 32;
const V3_CLOCK_RECORD_LEN: usize = 16;
const V3_SPP_NODE_LEN: usize = 72;

const V3_PRODUCT_EPOCH_COUNT_OFFSET: usize = 0;
const V6_PRODUCT_GRID_COUNT_OFFSET: usize = 4;
const V3_PRODUCT_WHOLE_S_OFFSET_OFFSET: usize = 8;
const V3_PRODUCT_FRAC_S_OFFSET_OFFSET: usize = 16;
const V3_PRODUCT_ACC_S_OFFSET_OFFSET: usize = 24;

const V3_CLOCK_EPOCH_INDEX_OFFSET: usize = 0;
const V3_CLOCK_FLAGS_OFFSET: usize = 4;
const V3_CLOCK_SECONDS_OFFSET: usize = 8;
const V3_CLOCK_FLAG_HAS_CLOCK: u8 = 0x01;
const V3_CLOCK_FLAG_EVENT: u8 = 0x02;

const V3_SAT_ORBIT_COUNT_OFFSET: usize = 4;
const V3_SAT_CLOCK_RECORD_COUNT_OFFSET: usize = 8;
const V3_SAT_ACC_CLOCK_COUNT_OFFSET: usize = 12;
const V3_SAT_ORBIT_IDX_OFFSET_OFFSET: usize = 16;
const V3_SAT_POS_X_OFFSET_OFFSET: usize = 24;
const V3_SAT_POS_Y_OFFSET_OFFSET: usize = 32;
const V3_SAT_POS_Z_OFFSET_OFFSET: usize = 40;
const V3_SAT_CLOCK_RECORD_OFFSET_OFFSET: usize = 48;
const V3_SAT_ACC_CLOCK_NODE_OFFSET_OFFSET: usize = 56;

const HEADER_VERSION_OFFSET: usize = 8;
const HEADER_TIME_SCALE_OFFSET: usize = 10;
const HEADER_SAT_COUNT_OFFSET: usize = 12;
const HEADER_INDEX_OFFSET_OFFSET: usize = 16;
const HEADER_DATA_OFFSET_OFFSET: usize = 24;
const HEADER_TOTAL_LEN_OFFSET: usize = 32;
const HEADER_CHECKSUM_OFFSET: usize = 40;
/// Gap threshold factor as an f64, or all-zero bytes for default.
/// Pre-field V1 artifacts contain zeros here and read with the default policy.
const HEADER_GAP_THRESHOLD_FACTOR_OFFSET: usize = 48;
const HEADER_RESERVED_OFFSET: usize = 56;
const V3_SPP_NODE_COUNT_OFFSET: usize = HEADER_RESERVED_OFFSET;

const SAT_SYSTEM_OFFSET: usize = 0;
const SAT_PRN_OFFSET: usize = 1;
const SAT_POS_COUNT_OFFSET: usize = 4;
const SAT_CLOCK_NODE_COUNT_OFFSET: usize = 8;
const SAT_CLOCK_ARC_COUNT_OFFSET: usize = 12;
const SAT_POS_X_OFFSET_OFFSET: usize = 16;
const SAT_POS_KX_OFFSET_OFFSET: usize = 24;
const SAT_POS_KY_OFFSET_OFFSET: usize = 32;
const SAT_POS_KZ_OFFSET_OFFSET: usize = 40;
const SAT_CLOCK_NODE_OFFSET_OFFSET: usize = 48;
const SAT_CLOCK_ARC_OFFSET_OFFSET: usize = 56;
const SAT_DATA_OFFSET_OFFSET: usize = 64;
const SAT_DATA_LEN_OFFSET: usize = 72;
const SAT_CHECKSUM_OFFSET: usize = 80;

const CLOCK_NODE_X_OFFSET: usize = 0;
const CLOCK_NODE_US_OFFSET: usize = 8;
const CLOCK_NODE_EVENT_OFFSET: usize = 16;

const CLOCK_ARC_NODE_COUNT_OFFSET: usize = 0;
const CLOCK_ARC_COEFF_COUNT_OFFSET: usize = 4;
const CLOCK_ARC_X_OFFSET_OFFSET: usize = 8;
const CLOCK_ARC_C0_OFFSET_OFFSET: usize = 16;
const CLOCK_ARC_C1_OFFSET_OFFSET: usize = 24;
const CLOCK_ARC_C2_OFFSET_OFFSET: usize = 32;
const CLOCK_ARC_C3_OFFSET_OFFSET: usize = 40;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Errors from precise-interpolant store conversion, serialization, and open.
///
/// Opening checks the store's framing first: the magic, the version and the
/// total length the header declares against the bytes present. Only a store
/// whose length is the declared one is checksummed, so a short store is
/// reported as [`Truncated`](Self::Truncated) with both lengths on the
/// verified and the attested path alike, never as a checksum mismatch.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreciseInterpolantStoreError {
    /// File I/O failed.
    Io {
        /// Path being accessed.
        path: PathBuf,
        /// I/O error text.
        message: String,
    },
    /// Store bytes could not be parsed for a reason no other variant names.
    Parse {
        /// Human-readable parse reason.
        reason: String,
    },
    /// The bytes do not begin with the store magic `PEMAP001`.
    BadMagic {
        /// The first eight bytes found.
        found: [u8; 8],
    },
    /// Fewer bytes than the fixed 64-byte header, so no declared length can
    /// be read. Bytes that do not start with the magic are reported as
    /// [`BadMagic`](Self::BadMagic) instead, once eight bytes are present.
    HeaderTruncated {
        /// Bytes present.
        available: u64,
    },
    /// The header declares more bytes than are present: the store was cut
    /// short (or its length field is corrupt).
    Truncated {
        /// Total length the header declares.
        declared: u64,
        /// Bytes present.
        available: u64,
    },
    /// More bytes are present than the header declares.
    TrailingBytes {
        /// Total length the header declares.
        declared: u64,
        /// Bytes present.
        available: u64,
    },
    /// A region the header or an index record places lies, wholly or in
    /// part, past the end of a store whose length is the declared one. The
    /// index is inconsistent with the bytes.
    RangeOutOfBounds {
        /// The region, for example `"satellite index"`, `"satellite data"`,
        /// `"clock node"` or an array such as `"position kx"`.
        region: &'static str,
        /// The satellite whose payload the region belongs to, if any.
        sat: Option<GnssSatelliteId>,
        /// Byte offset the region starts at.
        offset: u64,
        /// Byte length of the region.
        len: u64,
        /// Bytes present.
        available: u64,
    },
    /// The store version is not supported.
    UnsupportedVersion {
        /// Version tag found in the store header.
        version: u16,
    },
    /// The time-scale tag is not supported.
    UnsupportedTimeScale {
        /// Time-scale tag found in the store header.
        tag: u8,
    },
    /// The satellite-system tag is not supported.
    UnsupportedSatelliteSystem {
        /// Satellite-system tag found in an index record.
        tag: u8,
    },
    /// A satellite appears more than once in the index.
    DuplicateSatellite {
        /// Duplicated satellite id.
        sat: GnssSatelliteId,
    },
    /// The file-level checksum did not match the bytes opened.
    Checksum {
        /// Checksum stored in the header.
        expected: u64,
        /// Checksum computed from the byte span.
        found: u64,
    },
    /// A satellite payload checksum did not match its index record.
    SatelliteChecksum {
        /// Satellite whose payload failed verification.
        sat: GnssSatelliteId,
        /// Checksum stored in the satellite index record.
        expected: u64,
        /// Checksum computed from the satellite payload.
        found: u64,
    },
    /// An attested checksum did not match the checksum declared by the header.
    AttestedChecksumMismatch {
        /// Checksum asserted by the caller.
        claimed: u64,
        /// Checksum declared by the store header.
        declared: u64,
    },
}

impl core::fmt::Display for PreciseInterpolantStoreError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "{} failed: {message}", path.display()),
            Self::Parse { reason } => write!(f, "precise interpolant store parse error: {reason}"),
            Self::BadMagic { found } => write!(
                f,
                "precise interpolant store parse error: missing store magic, found {found:02x?}"
            ),
            Self::HeaderTruncated { available } => write!(
                f,
                "precise interpolant store truncated: {available} bytes, shorter than the \
                 {STORE_HEADER_LEN}-byte header"
            ),
            Self::Truncated {
                declared,
                available,
            } => write!(
                f,
                "precise interpolant store truncated: header declares {declared} bytes but \
                 {available} are present"
            ),
            Self::TrailingBytes {
                declared,
                available,
            } => write!(
                f,
                "precise interpolant store has trailing bytes: header declares {declared} bytes \
                 but {available} are present"
            ),
            Self::RangeOutOfBounds {
                region,
                sat,
                offset,
                len,
                available,
            } => {
                write!(f, "precise interpolant store ")?;
                if let Some(sat) = sat {
                    write!(f, "satellite {sat} ")?;
                }
                write!(
                    f,
                    "{region} at byte {offset} with length {len} extends past the {available} \
                     bytes present"
                )
            }
            Self::UnsupportedVersion { version } => {
                write!(
                    f,
                    "precise interpolant store version {version} is not supported"
                )
            }
            Self::UnsupportedTimeScale { tag } => {
                write!(
                    f,
                    "precise interpolant store time-scale tag {tag} is not supported"
                )
            }
            Self::UnsupportedSatelliteSystem { tag } => {
                write!(
                    f,
                    "precise interpolant store satellite-system tag {tag} is not supported"
                )
            }
            Self::DuplicateSatellite { sat } => {
                write!(f, "duplicate precise interpolant satellite {sat}")
            }
            Self::Checksum { expected, found } => write!(
                f,
                "precise interpolant store checksum expected {expected:#x} but found {found:#x}"
            ),
            Self::SatelliteChecksum {
                sat,
                expected,
                found,
            } => write!(
                f,
                "precise interpolant satellite {sat} checksum expected {expected:#x} but found {found:#x}"
            ),
            Self::AttestedChecksumMismatch { claimed, declared } => write!(
                f,
                "attested precise interpolant checksum {claimed:#x} does not match header checksum {declared:#x}"
            ),
        }
    }
}

impl std::error::Error for PreciseInterpolantStoreError {}

#[derive(Debug, Clone)]
enum F64Array<'a> {
    Borrowed(&'a [f64]),
    Offset {
        offset: usize,
        count: usize,
    },
    /// Values the reader computed at open rather than read from the bytes.
    Owned(Vec<f64>),
}

impl F64Array<'_> {
    #[cfg(feature = "mmap")]
    /// Promote an offset-backed array to `'static`.
    ///
    /// `Offset` carries no reference, so the value is independent of the byte
    /// lifetime. `Borrowed` is not promotable and returns `None`. This is what
    /// lets a memory-mapped reader own its bytes without becoming a
    /// self-referential struct or reaching for `unsafe`.
    fn into_static(self) -> Option<F64Array<'static>> {
        match self {
            Self::Borrowed(_) => None,
            Self::Offset { offset, count } => Some(F64Array::Offset { offset, count }),
            Self::Owned(values) => Some(F64Array::Owned(values)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Borrowed(values) => values.len(),
            Self::Offset { count, .. } => *count,
            Self::Owned(values) => values.len(),
        }
    }

    fn get(&self, bytes: &[u8], idx: usize) -> f64 {
        match self {
            Self::Borrowed(values) => values[idx],
            Self::Offset { offset, .. } => mapped_f64(bytes, *offset, idx),
            Self::Owned(values) => values[idx],
        }
    }
}

#[derive(Debug, Clone)]
struct MmapClockArc<'a> {
    x: F64Array<'a>,
    c0: F64Array<'a>,
    c1: F64Array<'a>,
    c2: F64Array<'a>,
    c3: F64Array<'a>,
}

impl MmapClockArc<'_> {
    #[cfg(feature = "mmap")]
    fn into_static(self) -> Option<MmapClockArc<'static>> {
        Some(MmapClockArc {
            x: self.x.into_static()?,
            c0: self.c0.into_static()?,
            c1: self.c1.into_static()?,
            c2: self.c2.into_static()?,
            c3: self.c3.into_static()?,
        })
    }

    fn node_count(&self) -> usize {
        self.x.len()
    }

    fn coeff_count(&self) -> usize {
        self.c0.len()
    }
}

#[derive(Debug, Clone)]
struct MmapSeries<'a> {
    pos_count: usize,
    clock_node_count: usize,
    pos_x: F64Array<'a>,
    pos_kx: F64Array<'a>,
    pos_ky: F64Array<'a>,
    pos_kz: F64Array<'a>,
    position_variance_m2: Vec<[Sp3AccuracyValue; 3]>,
    clock_nodes: Vec<(f64, f64, bool)>,
    clock_variance_m2: Vec<Sp3AccuracyValue>,
    clock_arcs: Vec<MmapClockArc<'a>>,
}

impl MmapSeries<'_> {
    #[cfg(feature = "mmap")]
    fn into_static(self) -> Option<MmapSeries<'static>> {
        Some(MmapSeries {
            pos_count: self.pos_count,
            clock_node_count: self.clock_node_count,
            pos_x: self.pos_x.into_static()?,
            pos_kx: self.pos_kx.into_static()?,
            pos_ky: self.pos_ky.into_static()?,
            pos_kz: self.pos_kz.into_static()?,
            position_variance_m2: self.position_variance_m2,
            clock_nodes: self.clock_nodes,
            clock_variance_m2: self.clock_variance_m2,
            clock_arcs: self
                .clock_arcs
                .into_iter()
                .map(MmapClockArc::into_static)
                .collect::<Option<Vec<_>>>()?,
        })
    }
}

#[derive(Debug, Clone)]
struct MmapProductSat<'a> {
    orbit_epoch_indices: Vec<u32>,
    pos_x_m: F64Array<'a>,
    pos_y_m: F64Array<'a>,
    pos_z_m: F64Array<'a>,
    position_variance_m2: Vec<[Sp3AccuracyValue; 3]>,
    clock_records: Vec<ProductClockRecord>,
    acc_clock_nodes: Vec<(f64, f64, bool)>,
    clock_variance_m2: Vec<Sp3AccuracyValue>,
}

impl MmapProductSat<'_> {
    #[cfg(feature = "mmap")]
    fn into_static(self) -> Option<MmapProductSat<'static>> {
        Some(MmapProductSat {
            orbit_epoch_indices: self.orbit_epoch_indices,
            pos_x_m: self.pos_x_m.into_static()?,
            pos_y_m: self.pos_y_m.into_static()?,
            pos_z_m: self.pos_z_m.into_static()?,
            position_variance_m2: self.position_variance_m2,
            clock_records: self.clock_records,
            acc_clock_nodes: self.acc_clock_nodes,
            clock_variance_m2: self.clock_variance_m2,
        })
    }
}

#[derive(Debug, Clone)]
struct MmapProductData<'a> {
    version: u16,
    epochs: Vec<RtklibEpoch>,
    accuracy_epochs_s: Vec<f64>,
    civil_grid: Vec<(f64, usize)>,
    satellites: BTreeMap<GnssSatelliteId, MmapProductSat<'a>>,
    spp_nodes: SppProductNodes,
}

impl MmapProductData<'_> {
    #[cfg(feature = "mmap")]
    fn into_static(self) -> Option<MmapProductData<'static>> {
        let satellites = self
            .satellites
            .into_iter()
            .map(|(sat, data)| data.into_static().map(|data| (sat, data)))
            .collect::<Option<BTreeMap<_, _>>>()?;
        Some(MmapProductData {
            version: self.version,
            epochs: self.epochs,
            accuracy_epochs_s: self.accuracy_epochs_s,
            civil_grid: self.civil_grid,
            satellites,
            spp_nodes: self.spp_nodes,
        })
    }

    fn eval_orbit_clock(
        &self,
        bytes: &[u8],
        interpolation: Sp3InterpolationOptions,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        step_s: Option<f64>,
    ) -> Result<([f64; 3], Option<f64>)> {
        let sat_data = self.satellites.get(&sat);
        let orbit_count = sat_data.map_or(0, |d| d.orbit_epoch_indices.len());
        let clock_count = sat_data.map_or(0, |d| d.clock_records.len());
        eval_product_orbit_clock(
            self.epochs.len(),
            |i| self.epochs[i],
            interpolation,
            sat,
            epoch,
            step_s,
            orbit_count,
            |i| sat_data.map_or(0, |d| d.orbit_epoch_indices[i] as usize),
            |i| {
                sat_data.map_or([0.0; 3], |d| {
                    [
                        d.pos_x_m.get(bytes, i),
                        d.pos_y_m.get(bytes, i),
                        d.pos_z_m.get(bytes, i),
                    ]
                })
            },
            clock_count,
            |i| {
                sat_data.map_or(
                    ProductClockRecord {
                        epoch_index: 0,
                        clock_s: None,
                        clock_event: false,
                    },
                    |d| d.clock_records[i],
                )
            },
        )
    }

    fn eval_state(
        &self,
        bytes: &[u8],
        interpolation: Sp3InterpolationOptions,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<Sp3State> {
        let ([x, y, z], clock_s) = self.eval_orbit_clock(bytes, interpolation, sat, epoch, None)?;
        let position =
            ItrfPositionM::new(x, y, z).map_err(|error| Error::InvalidInput(error.to_string()))?;
        Ok(Sp3State {
            position,
            clock_s,
            velocity: None,
            clock_rate_s_s: None,
            flags: crate::sp3::Sp3Flags::default(),
        })
    }
}

#[derive(Debug)]
enum MmapBacking<'a> {
    Samples(BTreeMap<GnssSatelliteId, MmapSeries<'a>>),
    Product(MmapProductData<'a>),
}

impl MmapBacking<'_> {
    #[cfg(feature = "mmap")]
    fn into_static(self) -> Option<MmapBacking<'static>> {
        match self {
            Self::Samples(series) => {
                let series = series
                    .into_iter()
                    .map(|(sat, series)| series.into_static().map(|series| (sat, series)))
                    .collect::<Option<BTreeMap<_, _>>>()?;
                Some(MmapBacking::Samples(series))
            }
            Self::Product(product) => Some(MmapBacking::Product(product.into_static()?)),
        }
    }
}

#[derive(Debug)]
struct ParsedStore<'a> {
    time_scale: TimeScale,
    satellites: Vec<GnssSatelliteId>,
    backing: MmapBacking<'a>,
    interpolation: Sp3InterpolationOptions,
    sample_axis: SampleAxis,
}

#[derive(Clone, Copy)]
enum ArrayBacking<'a> {
    Borrowed(&'a [u8]),
    Offset,
}

#[derive(Clone, Copy)]
enum ChecksumValidation {
    Verified,
    Attested(u64),
}

impl ChecksumValidation {
    const fn digest_provenance(self) -> DigestProvenance {
        match self {
            Self::Verified => DigestProvenance::Verified,
            Self::Attested(_) => DigestProvenance::Attested,
        }
    }

    const fn attested_checksum64(self) -> Option<u64> {
        match self {
            Self::Verified => None,
            Self::Attested(checksum64) => Some(checksum64),
        }
    }

    const fn verifies_payloads(self) -> bool {
        matches!(self, Self::Verified)
    }
}

/// Evaluation-only precise-ephemeris interpolant backed by store bytes.
///
/// [`Self::from_path`] reads the artifact and validates its checksum on open.
/// [`Self::from_bytes`] accepts caller-managed bytes, including an mmap slice
/// from an application-owned mapping. Both paths parse only fixed metadata and
/// lightweight indexes: Version 3 and 4 artifacts store parsed-product metre nodes
/// and linear clock records (matching parsed [`Sp3`] bit for bit), while
/// Version 1 and 2 artifacts consume pre-fitted clock spline coefficients as
/// written except on a clock arc of three nodes or an arc of four or more
/// whose last two intervals differ, which are refit from the stored clock
/// nodes at open to match [`crate::sp3::PreciseEphemerisSamples`].
pub struct MmapPreciseEphemerisInterpolant<'a> {
    bytes: ArtifactBytes<'a>,
    time_scale: TimeScale,
    satellites: Vec<GnssSatelliteId>,
    backing: MmapBacking<'a>,
    digest_provenance: DigestProvenance,
    attested_checksum64: Option<u64>,
    interpolation: Sp3InterpolationOptions,
    /// The node axis of [`MmapBacking::Samples`].
    sample_axis: SampleAxis,
}

impl core::fmt::Debug for MmapPreciseEphemerisInterpolant<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MmapPreciseEphemerisInterpolant")
            .field("byte_len", &self.bytes.as_slice().len())
            .field("time_scale", &self.time_scale)
            .field("satellites", &self.satellites)
            .field("digest_provenance", &self.digest_provenance)
            .field("attested_checksum64", &self.attested_checksum64)
            .finish_non_exhaustive()
    }
}

impl MmapPreciseEphemerisInterpolant<'static> {
    /// Parse an owned precise-interpolant store byte vector.
    pub fn from_vec(bytes: Vec<u8>) -> core::result::Result<Self, PreciseInterpolantStoreError> {
        Self::from_backing(
            ArtifactBytes::Owned(bytes),
            ArrayBacking::Offset,
            ChecksumValidation::Verified,
        )
    }

    /// Parse owned precise-interpolant store bytes using a caller-attested
    /// checksum.
    ///
    /// The byte-based counterpart of [`Self::from_path_attested`], with the
    /// same contract, including the O(8) cross-check of the claim against the
    /// header's declared checksum, which fails closed with
    /// [`PreciseInterpolantStoreError::AttestedChecksumMismatch`].
    pub fn from_vec_attested(
        bytes: Vec<u8>,
        claimed_checksum64: u64,
    ) -> core::result::Result<Self, PreciseInterpolantStoreError> {
        Self::from_backing(
            ArtifactBytes::Owned(bytes),
            ArrayBacking::Offset,
            ChecksumValidation::Attested(claimed_checksum64),
        )
    }

    /// Open and parse a precise-interpolant store file.
    ///
    /// With the `mmap` feature the file is memory-mapped read-only and this
    /// reader owns the mapping; without it the file is read into memory. The
    /// entry point is the same either way, so enabling the feature speeds up
    /// every existing caller rather than asking anyone to migrate.
    ///
    /// The mapped parse uses offset-backed arrays rather than borrowed ones, so
    /// the reader owns its bytes without becoming a self-referential struct.
    pub fn from_path(
        path: impl AsRef<Path>,
    ) -> core::result::Result<Self, PreciseInterpolantStoreError> {
        let path = path.as_ref();

        #[cfg(feature = "mmap")]
        {
            let bytes = crate::artifact_bytes::map_file_read_only(path).map_err(|err| {
                PreciseInterpolantStoreError::Io {
                    path: path.to_path_buf(),
                    message: err.to_string(),
                }
            })?;
            Self::from_mapped_backing(bytes, ChecksumValidation::Verified)
        }

        #[cfg(not(feature = "mmap"))]
        {
            let bytes = fs::read(path).map_err(|err| PreciseInterpolantStoreError::Io {
                path: path.to_path_buf(),
                message: err.to_string(),
            })?;
            Self::from_vec(bytes)
        }
    }

    /// Open a precise-interpolant store using a caller-attested checksum.
    ///
    /// This performs the same header, index, dimension, length, and payload
    /// layout validation as [`Self::from_path`] without recomputing file-level
    /// or per-satellite checksums. The claim must match the checksum declared
    /// by the header. A mismatch is an error and never falls back to hashing.
    /// With the `mmap` feature the file is memory-mapped read-only; without it
    /// the file is read into memory.
    pub fn from_path_attested(
        path: impl AsRef<Path>,
        claimed_checksum64: u64,
    ) -> core::result::Result<Self, PreciseInterpolantStoreError> {
        let path = path.as_ref();

        #[cfg(feature = "mmap")]
        {
            let bytes = crate::artifact_bytes::map_file_read_only(path).map_err(|err| {
                PreciseInterpolantStoreError::Io {
                    path: path.to_path_buf(),
                    message: err.to_string(),
                }
            })?;
            Self::from_mapped_backing(bytes, ChecksumValidation::Attested(claimed_checksum64))
        }

        #[cfg(not(feature = "mmap"))]
        {
            let bytes = fs::read(path).map_err(|err| PreciseInterpolantStoreError::Io {
                path: path.to_path_buf(),
                message: err.to_string(),
            })?;
            Self::from_backing(
                ArtifactBytes::Owned(bytes),
                ArrayBacking::Offset,
                ChecksumValidation::Attested(claimed_checksum64),
            )
        }
    }

    #[cfg(feature = "mmap")]
    fn from_mapped_backing(
        bytes: ArtifactBytes<'static>,
        checksum_validation: ChecksumValidation,
    ) -> core::result::Result<Self, PreciseInterpolantStoreError> {
        let parsed = parse_store(bytes.as_slice(), ArrayBacking::Offset, checksum_validation)?;
        // invariant: offset-backed parsing owns its backing bytes, so every
        // parsed payload can be promoted to the store's static lifetime.
        #[allow(clippy::expect_used)]
        let backing = parsed
            .backing
            .into_static()
            .expect("offset-backed parse yields no borrows");
        Ok(Self {
            bytes,
            time_scale: parsed.time_scale,
            satellites: parsed.satellites,
            backing,
            interpolation: parsed.interpolation,
            sample_axis: parsed.sample_axis,
            digest_provenance: checksum_validation.digest_provenance(),
            attested_checksum64: checksum_validation.attested_checksum64(),
        })
    }
}

impl<'a> MmapPreciseEphemerisInterpolant<'a> {
    /// Parse a borrowed precise-interpolant store byte span.
    ///
    /// The reader keeps the byte span in place. F64 payload arrays are borrowed
    /// directly from the span, so callers that pass an mmap-backed slice get a
    /// zero-copy reader.
    pub fn from_bytes(bytes: &'a [u8]) -> core::result::Result<Self, PreciseInterpolantStoreError> {
        Self::from_backing(
            ArtifactBytes::Borrowed(bytes),
            ArrayBacking::Borrowed(bytes),
            ChecksumValidation::Verified,
        )
    }

    fn from_backing(
        bytes: ArtifactBytes<'a>,
        backing: ArrayBacking<'a>,
        checksum_validation: ChecksumValidation,
    ) -> core::result::Result<Self, PreciseInterpolantStoreError> {
        let parsed = parse_store(bytes.as_slice(), backing, checksum_validation)?;
        Ok(Self {
            bytes,
            time_scale: parsed.time_scale,
            satellites: parsed.satellites,
            backing: parsed.backing,
            interpolation: parsed.interpolation,
            sample_axis: parsed.sample_axis,
            digest_provenance: checksum_validation.digest_provenance(),
            attested_checksum64: checksum_validation.attested_checksum64(),
        })
    }

    /// The interpretation policy recorded in the artifact header.
    pub fn interpolation_options(&self) -> Sp3InterpolationOptions {
        self.interpolation
    }

    /// Borrow the artifact bytes backing this reader.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.bytes.as_slice()
    }

    /// Whether this reader is backed by a memory map rather than a copy in
    /// process memory.
    #[must_use]
    pub fn is_memory_mapped(&self) -> bool {
        self.bytes.is_memory_mapped()
    }

    /// Return who computed the checksum carried by this reader.
    #[must_use]
    pub const fn digest_provenance(&self) -> DigestProvenance {
        self.digest_provenance
    }

    /// Return the file-level checksum carried by this reader.
    ///
    /// Verified readers compute the checksum on demand. Attested readers return
    /// the caller's claim without hashing the byte span.
    #[must_use]
    // invariant: Attested readers are constructed only with a claimed checksum.
    #[allow(clippy::expect_used)]
    pub fn checksum64(&self) -> u64 {
        match self.digest_provenance {
            DigestProvenance::Verified => precise_interpolant_store_checksum64(self.bytes.as_ref()),
            DigestProvenance::Attested => self
                .attested_checksum64
                .expect("attested precise interpolant reader carries a checksum"),
        }
    }

    /// Re-verify the file-level and per-satellite payload checksums.
    ///
    /// Successful verification changes the digest provenance to
    /// [`DigestProvenance::Verified`].
    pub fn verify(&mut self) -> core::result::Result<(), PreciseInterpolantStoreError> {
        parse_store(
            self.bytes.as_ref(),
            ArrayBacking::Offset,
            ChecksumValidation::Verified,
        )?;
        self.digest_provenance = DigestProvenance::Verified;
        self.attested_checksum64 = None;
        Ok(())
    }

    /// Return the handle with the state functions extrapolating or not; see
    /// [`Sp3InterpolationOptions::with_extrapolate`]. A store states the gap policy it
    /// was written with and never extrapolation.
    #[must_use]
    pub fn with_extrapolate(mut self, extrapolate: bool) -> Self {
        self.interpolation = self.interpolation.with_extrapolate(extrapolate);
        self
    }

    /// The time scale of the stored epoch axis.
    #[must_use]
    pub const fn time_scale(&self) -> TimeScale {
        self.time_scale
    }

    /// The satellites present in the mapped artifact, in ascending order.
    #[must_use]
    pub fn satellites(&self) -> &[GnssSatelliteId] {
        &self.satellites
    }

    pub(crate) fn supports_spp_rtklib_state(&self) -> bool {
        self.interpolation.has_default_gaps()
            && self.bytes.as_ref()[HEADER_TIME_SCALE_OFFSET] == V3_GPS_PRODUCT_TAG
    }

    pub(crate) fn spp_rtklib_state(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Option<crate::spp::RtklibPreciseState> {
        let MmapBacking::Product(product) = &self.backing else {
            return None;
        };
        if !self.supports_spp_rtklib_state() {
            return None;
        }
        let data = product.satellites.get(&sat);
        let bytes = self.bytes.as_ref();
        super::rtklib::CachedSppSatellite {
            epochs: &product.epochs,
            accuracy_epochs_s: &product.accuracy_epochs_s,
            orbit_indices: data.map_or(&[], |data| data.orbit_epoch_indices.as_slice()),
            clocks: data.map_or(&[], |data| data.clock_records.as_slice()),
            position_variance_m2: data.map_or(&[], |data| data.position_variance_m2.as_slice()),
            clock_variance_m2: data.map_or(&[], |data| data.clock_variance_m2.as_slice()),
            clock_nodes: data.map_or(&[], |data| data.acc_clock_nodes.as_slice()),
            spp_nodes: &product.spp_nodes,
        }
        .state(sat, epoch, |i| {
            data.map_or([0.0; 3], |data| {
                [
                    data.pos_x_m.get(bytes, i),
                    data.pos_y_m.get(bytes, i),
                    data.pos_z_m.get(bytes, i),
                ]
            })
        })
    }

    fn product_query_epoch(&self, epoch: RtklibEpoch) -> Result<RtklibEpoch> {
        Ok(match &self.backing {
            MmapBacking::Product(product) if product.version >= STORE_VERSION_CIVIL_AXIS => {
                return super::rtklib::product_query_epoch(self.time_scale, epoch);
            }
            MmapBacking::Product(product) if product.version == STORE_VERSION_MIDNIGHT_AXIS => {
                version_4_civil_epoch(epoch, false)
            }
            _ if self.time_scale == TimeScale::Utc => epoch.utc_to_gps(),
            _ => epoch,
        })
    }

    fn product_scalar_query_epoch(
        &self,
        product: &MmapProductData<'_>,
        query: f64,
    ) -> Result<RtklibEpoch> {
        validate::finite(query, "query_j2000_s").map_err(map_query_input)?;
        if let Some(epoch) = civil_grid_epoch(&product.civil_grid, &product.epochs, query) {
            return Ok(epoch);
        }
        let epoch = RtklibEpoch::from_binary_seconds(query).ok_or(Error::EpochOutOfRange)?;
        self.product_query_epoch(epoch)
    }

    /// Interpolate the state of `sat` at an arbitrary J2000-second epoch.
    ///
    /// An epoch before the first or after the last position record of `sat` is refused
    /// with [`Error::EpochOutOfRange`] unless
    /// [`Self::with_extrapolate`] states extrapolation.
    pub fn position_at_j2000_seconds(&self, sat: GnssSatelliteId, query: f64) -> Result<Sp3State> {
        let state = self.state_at_j2000_seconds(sat, query)?;
        if !self.interpolation.extrapolate() && self.is_extrapolated_at_j2000_seconds(sat, query) {
            return Err(Error::EpochOutOfRange);
        }
        Ok(state)
    }

    /// Whether `sat` has position records and `query` lies before the first or after the
    /// last of them.
    pub(crate) fn is_extrapolated_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> bool {
        match &self.backing {
            MmapBacking::Product(product) => self
                .product_scalar_query_epoch(product, query)
                .is_ok_and(|epoch| self.is_outside_records(sat, epoch, 0.0)),
            MmapBacking::Samples(_) => {
                RtklibEpoch::from_binary_seconds(self.sample_axis.scalar(query))
                    .is_some_and(|epoch| self.is_outside_records(sat, epoch, 0.0))
            }
        }
    }

    /// `state`, or the refusal of a query outside the records of `sat` where the options
    /// do not state extrapolation.
    fn within_records(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        split_rounding_s: f64,
        state: Sp3State,
    ) -> Result<Sp3State> {
        if !self.interpolation.extrapolate()
            && self.is_outside_records(sat, epoch, split_rounding_s)
        {
            return Err(Error::EpochOutOfRange);
        }
        Ok(state)
    }

    /// Whether `sat` has position records and `epoch`, on the axis of the records, lies
    /// before the first or after the last of them by more than the rounding of the query
    /// ([`super::interp::is_outside_span`]).
    fn is_outside_records(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        split_rounding_s: f64,
    ) -> bool {
        let span = || match &self.backing {
            MmapBacking::Product(product) => {
                let indices = &product.satellites.get(&sat)?.orbit_epoch_indices;
                let node = |index: &u32| product.epochs.get(*index as usize).copied();
                indices
                    .first()
                    .and_then(node)
                    .zip(indices.last().and_then(node))
            }
            MmapBacking::Samples(series) => {
                let series = series.get(&sat)?;
                let node = |index: usize| {
                    RtklibEpoch::from_binary_seconds(series.pos_x.get(self.bytes.as_ref(), index))
                };
                node(0).zip(node(series.pos_count.checked_sub(1)?))
            }
        };
        span().is_some_and(|(first, last)| {
            super::interp::is_outside_span(epoch, first, last, split_rounding_s)
        })
    }

    /// [`Self::position_at_j2000_seconds`], extrapolating outside the records of `sat`
    /// in any case, for the solves.
    pub(crate) fn state_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> Result<Sp3State> {
        let query = validate::finite(query, "query_j2000_s").map_err(map_query_input)?;
        match &self.backing {
            MmapBacking::Product(product) => product.eval_state(
                self.bytes.as_ref(),
                self.interpolation,
                sat,
                self.product_scalar_query_epoch(product, query)?,
            ),
            MmapBacking::Samples(series_map) => {
                let Some(series) = series_map.get(&sat) else {
                    return Err(Error::UnknownSatellite(sat));
                };
                let query = self.sample_axis.scalar(query);
                let epoch =
                    RtklibEpoch::from_binary_seconds(query).ok_or(Error::EpochOutOfRange)?;
                let bytes = self.bytes.as_ref();
                let position =
                    interpolate_mapped_position(sat, bytes, series, epoch, self.interpolation)?;
                sample_state(position, interpolate_mapped_clock(bytes, series, query))
            }
        }
    }

    /// Interpolate `sat` at an exact query in this store's epoch time system.
    ///
    /// An epoch before the first or after the last position record of `sat` is refused
    /// with [`Error::EpochOutOfRange`] unless
    /// [`Self::with_extrapolate`] states extrapolation.
    pub fn position_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<Sp3State> {
        let state = self.state_at_epoch_query(sat, query)?;
        let on_axis = |query: &ExactEpochQuery| {
            RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)
        };
        let epoch = match &self.backing {
            MmapBacking::Product(_) => self.product_query_epoch(on_axis(query)?)?,
            MmapBacking::Samples(_) => on_axis(self.sample_axis.epoch_query(query)?.as_ref())?,
        };
        self.within_records(sat, epoch, 0.0, state)
    }

    /// [`Self::position_at_epoch_query`], extrapolating outside the records of `sat` in
    /// any case, for the solves.
    pub(crate) fn state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<Sp3State> {
        match &self.backing {
            MmapBacking::Product(product) => {
                let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
                product.eval_state(
                    self.bytes.as_ref(),
                    self.interpolation,
                    sat,
                    self.product_query_epoch(epoch)?,
                )
            }
            MmapBacking::Samples(series_map) => {
                let Some(series) = series_map.get(&sat) else {
                    return Err(Error::UnknownSatellite(sat));
                };
                let query = self.sample_axis.epoch_query(query)?;
                let epoch = RtklibEpoch::from_epoch_query(&query).ok_or(Error::EpochOutOfRange)?;
                let bytes = self.bytes.as_ref();
                let position =
                    interpolate_mapped_position(sat, bytes, series, epoch, self.interpolation)?;
                sample_state(
                    position,
                    interpolate_mapped_clock_at_epoch_query(bytes, series, &query),
                )
            }
        }
    }

    pub(crate) fn accuracy_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> f64 {
        self.accuracy_variance(sat, query, None)
    }

    pub(crate) fn accuracy_variance_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> f64 {
        crate::astro::time::ExactEpoch::from_binary_j2000_seconds(query).map_or(0.0, |epoch| {
            self.accuracy_variance(sat, &epoch, Some(query))
        })
    }

    fn accuracy_variance(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
        scalar: Option<f64>,
    ) -> f64 {
        match &self.backing {
            MmapBacking::Product(product) => {
                let Some(sat_data) = product.satellites.get(&sat) else {
                    return 0.0;
                };
                let epoch = match scalar {
                    Some(seconds) => self.product_scalar_query_epoch(product, seconds),
                    None => RtklibEpoch::from_epoch_query(query)
                        .ok_or(Error::EpochOutOfRange)
                        .and_then(|epoch| self.product_query_epoch(epoch)),
                };
                let Ok(epoch) = epoch else {
                    return 0.0;
                };
                product_variance_m2(
                    product.epochs.len(),
                    |slot| product.epochs[slot],
                    self.interpolation,
                    epoch,
                    sat_data.orbit_epoch_indices.len(),
                    |node| sat_data.orbit_epoch_indices[node] as usize,
                    |node| sat_data.position_variance_m2[node].map(peph_orbit_std_m),
                    |slot| {
                        product_clock_std_s(
                            slot,
                            &sat_data.clock_records,
                            &product.accuracy_epochs_s,
                            &sat_data.acc_clock_nodes,
                            &sat_data.clock_variance_m2,
                        )
                    },
                )
            }
            MmapBacking::Samples(series_map) => {
                let Some(series) = series_map.get(&sat) else {
                    return 0.0;
                };
                let Ok(query) = self.sample_axis.epoch_query(query) else {
                    return 0.0;
                };
                let position_nodes: Vec<_> = (0..series.pos_count)
                    .map(|index| series.pos_x.get(self.bytes.as_ref(), index))
                    .collect();
                sample_variance_m2(
                    sat,
                    &position_nodes,
                    |index| mapped_position_m(self.bytes.as_ref(), series, index),
                    &series.position_variance_m2,
                    &series.clock_nodes,
                    &series.clock_variance_m2,
                    &query,
                    self.interpolation,
                )
            }
        }
    }

    /// Position of `sat` 1 ms after `t_j2000_s`, the second position RTKLIB `peph2pos`
    /// interpolates to form the satellite velocity.
    pub(crate) fn position_after_ephpos_step(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<[f64; 3]> {
        match &self.backing {
            MmapBacking::Product(product) => product
                .eval_orbit_clock(
                    self.bytes.as_ref(),
                    self.interpolation,
                    sat,
                    self.product_scalar_query_epoch(product, t_j2000_s)?,
                    Some(crate::rinex_nav::EPHPOS_STEP_S),
                )
                .map(|(position, _)| position),
            MmapBacking::Samples(series_map) => {
                let series = series_map.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                let epoch = RtklibEpoch::from_binary_seconds(self.sample_axis.scalar(t_j2000_s))
                    .and_then(|epoch| epoch.checked_add_seconds(crate::rinex_nav::EPHPOS_STEP_S))
                    .ok_or(Error::EpochOutOfRange)?;
                interpolate_mapped_position(
                    sat,
                    self.bytes.as_ref(),
                    series,
                    epoch,
                    self.interpolation,
                )
            }
        }
    }

    pub(crate) fn position_after_ephpos_step_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<[f64; 3]> {
        match &self.backing {
            MmapBacking::Product(product) => {
                let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
                product
                    .eval_orbit_clock(
                        self.bytes.as_ref(),
                        self.interpolation,
                        sat,
                        self.product_query_epoch(epoch)?,
                        Some(crate::rinex_nav::EPHPOS_STEP_S),
                    )
                    .map(|(position, _)| position)
            }
            MmapBacking::Samples(series_map) => {
                let epoch =
                    RtklibEpoch::from_epoch_query(self.sample_axis.epoch_query(query)?.as_ref())
                        .and_then(|epoch| {
                            epoch.checked_add_seconds(crate::rinex_nav::EPHPOS_STEP_S)
                        })
                        .ok_or(Error::EpochOutOfRange)?;
                let series = series_map.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                interpolate_mapped_position(
                    sat,
                    self.bytes.as_ref(),
                    series,
                    epoch,
                    self.interpolation,
                )
            }
        }
    }

    /// Interpolate the state of `sat` at an arbitrary [`Instant`].
    ///
    /// The query instant must use the same time scale as the source artifact.
    pub fn position(&self, sat: GnssSatelliteId, epoch: Instant) -> Result<Sp3State> {
        if epoch.scale != self.time_scale {
            return Err(Error::InvalidInput(format!(
                "mapped precise-interpolant query time scale {} does not match source time scale {}",
                epoch.scale.abbrev(),
                self.time_scale.abbrev()
            )));
        }
        let split_rounding_s = super::interp::split_rounding_s(&epoch);
        let (query, state) = match &self.backing {
            MmapBacking::Product(product) => {
                let query = if product.version >= STORE_VERSION_CIVIL_AXIS {
                    product_instant_epoch(self.time_scale, epoch)?
                } else if product.version == STORE_VERSION_MIDNIGHT_AXIS {
                    product_instant_epoch_with_axis(TimeScale::Utc, epoch, version_4_civil_epoch)?
                } else if self.time_scale == TimeScale::Utc {
                    product_instant_epoch_with_axis(
                        self.time_scale,
                        epoch,
                        RtklibEpoch::utc_label_to_gps,
                    )?
                } else {
                    product_instant_epoch_with_axis(TimeScale::Gpst, epoch, |query, _| query)?
                };
                let bytes = self.bytes.as_ref();
                (
                    query,
                    product.eval_state(bytes, self.interpolation, sat, query)?,
                )
            }
            MmapBacking::Samples(series_map) => {
                let (epoch, query) = self.sample_axis.instant(epoch)?;
                let series = series_map.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                let bytes = self.bytes.as_ref();
                let position =
                    interpolate_mapped_position(sat, bytes, series, epoch, self.interpolation)?;
                let clock = interpolate_mapped_clock(bytes, series, query);
                (epoch, sample_state(position, clock)?)
            }
        };
        self.within_records(sat, query, split_rounding_s, state)
    }

    /// ECEF states for parallel satellite and epoch arrays.
    pub fn observable_states_at_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epochs_j2000_s: &[f64],
    ) -> core::result::Result<ObservableStateBatch, ObservablesError> {
        crate::observables::observable_states_at_j2000_s(self, satellites, epochs_j2000_s)
    }

    /// ECEF states for many satellites at one shared epoch.
    pub fn observable_states_at_shared_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epoch_j2000_s: f64,
    ) -> ObservableStateBatch {
        crate::observables::observable_states_at_shared_j2000_s(self, satellites, epoch_j2000_s)
    }
}

impl ObservableEphemerisSource for MmapPreciseEphemerisInterpolant<'_> {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(self.time_scale())
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.is_extrapolated_at_j2000_seconds(sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        self.interpolation_options().extrapolate()
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> core::result::Result<ObservableState, ObservablesError> {
        let state = self
            .state_at_j2000_seconds(sat, t_j2000_s)
            .map_err(ObservablesError::Ephemeris)?;
        Ok(ObservableState {
            position_ecef_m: state.position.as_array(),
            clock_s: state.clock_s,
        })
    }

    /// The `peph2pos` relativistic term for the product clock this source returns.
    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::spp::ClockRelativity {
        crate::sp3::peph2pos_clock_relativity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    /// The `peph2pos` satellite velocity: the positions at `t_j2000_s` and 1 ms later,
    /// differenced over 1 ms.
    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<core::result::Result<[f64; 3], ObservablesError>> {
        Some(
            crate::sp3::peph2pos_velocity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
                self.position_after_ephpos_step(sat, t_j2000_s)
            })
            .map_err(ObservablesError::Ephemeris),
        )
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        _selection_j2000_s: f64,
    ) -> core::result::Result<[f64; 3], ObservablesError> {
        crate::sp3::peph2pos_velocity(self.state_at_epoch_query(sat, epoch), || {
            self.position_after_ephpos_step_at_epoch_query(sat, epoch)
        })
        .map_err(ObservablesError::Ephemeris)
        .and_then(crate::observables::validated_velocity)
    }
}

impl PreciseEphemerisInterpolant {
    /// Serialize this fitted interpolant into canonical memory-mappable bytes.
    ///
    /// The output is deterministic for a deterministic source: satellites are
    /// sorted, offsets are fixed by the versioned layout, padding is zero-filled,
    /// and checksums are written after all payload bytes are finalized.
    pub fn to_mmap_store_bytes(
        &self,
    ) -> core::result::Result<Vec<u8>, PreciseInterpolantStoreError> {
        build_store(self)
    }

    /// Serialize this fitted interpolant into a store file.
    pub fn write_mmap_store(
        &self,
        output_path: impl AsRef<Path>,
    ) -> core::result::Result<(), PreciseInterpolantStoreError> {
        let bytes = self.to_mmap_store_bytes()?;
        let output_path = output_path.as_ref();
        fs::write(output_path, &bytes).map_err(|err| PreciseInterpolantStoreError::Io {
            path: output_path.to_path_buf(),
            message: err.to_string(),
        })
    }
}

impl Sp3 {
    /// Build the fitted precise-ephemeris interpolant artifact for this product.
    pub fn precise_interpolant_store_bytes(
        &self,
    ) -> core::result::Result<Vec<u8>, PreciseInterpolantStoreError> {
        PreciseEphemerisInterpolant::from_sp3(self).to_mmap_store_bytes()
    }

    /// Build and write the fitted precise-ephemeris interpolant artifact for
    /// this product.
    pub fn write_precise_interpolant_store(
        &self,
        output_path: impl AsRef<Path>,
    ) -> core::result::Result<(), PreciseInterpolantStoreError> {
        PreciseEphemerisInterpolant::from_sp3(self).write_mmap_store(output_path)
    }
}

/// Return the FNV-1a checksum for precise-interpolant store bytes.
///
/// The header checksum field is treated as zero during calculation. This is the
/// same value stored in the header of canonical artifacts.
#[must_use]
pub fn precise_interpolant_store_checksum64(bytes: &[u8]) -> u64 {
    artifact_checksum64(bytes)
}

fn build_store(
    source: &PreciseEphemerisInterpolant,
) -> core::result::Result<Vec<u8>, PreciseInterpolantStoreError> {
    match source.backing() {
        InterpolantBacking::Samples(nodes) => build_samples_store(source, nodes),
        InterpolantBacking::Product(product) => build_product_store(source, product),
    }
}

// invariant: layouts are derived from the same validated source used to build the store.
#[allow(clippy::expect_used)]
fn build_samples_store(
    source: &PreciseEphemerisInterpolant,
    nodes: &BTreeMap<GnssSatelliteId, FittedPreciseSatSeries>,
) -> core::result::Result<Vec<u8>, PreciseInterpolantStoreError> {
    let sat_count = nodes.len();
    let index_end = STORE_HEADER_LEN
        .checked_add(
            sat_count
                .checked_mul(SAT_INDEX_RECORD_LEN)
                .ok_or_else(|| parse_error("satellite index length overflows usize"))?,
        )
        .ok_or_else(|| parse_error("satellite index end overflows usize"))?;
    let data_offset = align_up(index_end, STORE_ALIGNMENT)?;

    let mut layouts = Vec::with_capacity(sat_count);
    let mut cursor = data_offset;
    for (&sat, fitted) in nodes {
        cursor = align_up(cursor, STORE_ALIGNMENT)?;
        let data_offset = cursor;
        let series = &fitted.series;
        let pos_count = series.x.len();
        let clock_node_count = series.clk.len();
        let clock_arc_count = fitted.clock_arcs.len();
        if series.position_variance_m2.len() != pos_count
            || series.clock_variance_m2.len() != clock_node_count
        {
            return Err(parse_error(format!(
                "satellite {sat} accuracy arrays do not align with their node arrays"
            )));
        }

        let pos_x_offset = cursor;
        cursor = add_len(cursor, pos_count, 8)?;
        let pos_kx_offset = cursor;
        cursor = add_len(cursor, pos_count, 8)?;
        let pos_ky_offset = cursor;
        cursor = add_len(cursor, pos_count, 8)?;
        let pos_kz_offset = cursor;
        cursor = add_len(cursor, pos_count, 8)?;
        let position_accuracy_offset = cursor;
        let position_accuracy_count = pos_count
            .checked_mul(3)
            .ok_or_else(|| parse_error("position accuracy count overflows usize"))?;
        cursor = add_len(cursor, position_accuracy_count, ACCURACY_VALUE_RECORD_LEN)?;
        let clock_accuracy_offset = cursor;
        cursor = add_len(cursor, clock_node_count, ACCURACY_VALUE_RECORD_LEN)?;
        let clock_node_offset = cursor;
        cursor = add_len(cursor, clock_node_count, CLOCK_NODE_RECORD_LEN)?;
        let clock_arc_offset = cursor;
        cursor = add_len(cursor, clock_arc_count, CLOCK_ARC_RECORD_LEN)?;

        let mut arcs = Vec::with_capacity(clock_arc_count);
        for arc in &fitted.clock_arcs {
            let node_count = arc.x.len();
            let coeff_count = arc.c0.len();
            if arc.c1.len() != coeff_count
                || arc.c2.len() != coeff_count
                || arc.c3.len() != coeff_count
                || coeff_count != node_count.saturating_sub(1)
            {
                return Err(parse_error("clock arc coefficient shape is inconsistent"));
            }

            let x_offset = cursor;
            cursor = add_len(cursor, node_count, 8)?;
            let c0_offset = cursor;
            cursor = add_len(cursor, coeff_count, 8)?;
            let c1_offset = cursor;
            cursor = add_len(cursor, coeff_count, 8)?;
            let c2_offset = cursor;
            cursor = add_len(cursor, coeff_count, 8)?;
            let c3_offset = cursor;
            cursor = add_len(cursor, coeff_count, 8)?;
            arcs.push(PendingClockArcLayout {
                node_count,
                coeff_count,
                x_offset,
                c0_offset,
                c1_offset,
                c2_offset,
                c3_offset,
            });
        }

        layouts.push(PendingSatLayout {
            sat,
            data_offset,
            data_len: cursor - data_offset,
            pos_x_offset,
            pos_kx_offset,
            pos_ky_offset,
            pos_kz_offset,
            position_accuracy_offset,
            clock_accuracy_offset,
            clock_node_offset,
            clock_arc_offset,
            arcs,
        });
    }

    let mut out = vec![0u8; cursor];
    out[..STORE_MAGIC.len()].copy_from_slice(STORE_MAGIC);
    let node_ends = nodes
        .values()
        .filter_map(|fitted| Some((*fitted.series.x.first()?, *fitted.series.x.last()?)))
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
    let axis_base = node_ends.and_then(|(first, last)| source.sample_axis.store_base(first, last));
    if let Some(base_s) = axis_base {
        write_u16(&mut out, HEADER_VERSION_OFFSET, STORE_VERSION_SAMPLE_AXIS);
        write_i64(&mut out, HEADER_RESERVED_OFFSET, base_s);
    } else {
        write_u16(&mut out, HEADER_VERSION_OFFSET, STORE_VERSION);
    }
    out[HEADER_TIME_SCALE_OFFSET] = time_scale_tag(source.time_scale());
    write_u32(
        &mut out,
        HEADER_SAT_COUNT_OFFSET,
        u32::try_from(sat_count).map_err(|_| parse_error("satellite count exceeds u32"))?,
    );
    write_u64(
        &mut out,
        HEADER_INDEX_OFFSET_OFFSET,
        STORE_HEADER_LEN as u64,
    );
    write_u64(&mut out, HEADER_DATA_OFFSET_OFFSET, data_offset as u64);
    write_u64(&mut out, HEADER_TOTAL_LEN_OFFSET, cursor as u64);
    let gap_threshold_factor = source.interpolation_options().gap_threshold_factor();
    if gap_threshold_factor != DEFAULT_GAP_THRESHOLD_FACTOR {
        write_f64(
            &mut out,
            HEADER_GAP_THRESHOLD_FACTOR_OFFSET,
            gap_threshold_factor,
        );
    }

    for (idx, layout) in layouts.iter().enumerate() {
        let fitted = nodes
            .get(&layout.sat)
            .expect("layout satellite came from source");
        let series = &fitted.series;
        let record_offset = STORE_HEADER_LEN + idx * SAT_INDEX_RECORD_LEN;
        let record = &mut out[record_offset..record_offset + SAT_INDEX_RECORD_LEN];
        record[SAT_SYSTEM_OFFSET] = layout.sat.system.letter() as u8;
        record[SAT_PRN_OFFSET] = layout.sat.prn;
        write_u32(
            record,
            SAT_POS_COUNT_OFFSET,
            u32::try_from(series.x.len()).map_err(|_| parse_error("position count exceeds u32"))?,
        );
        write_u32(
            record,
            SAT_CLOCK_NODE_COUNT_OFFSET,
            u32::try_from(series.clk.len())
                .map_err(|_| parse_error("clock node count exceeds u32"))?,
        );
        write_u32(
            record,
            SAT_CLOCK_ARC_COUNT_OFFSET,
            u32::try_from(fitted.clock_arcs.len())
                .map_err(|_| parse_error("clock arc count exceeds u32"))?,
        );
        write_u64(record, SAT_POS_X_OFFSET_OFFSET, layout.pos_x_offset as u64);
        write_u64(
            record,
            SAT_POS_KX_OFFSET_OFFSET,
            layout.pos_kx_offset as u64,
        );
        write_u64(
            record,
            SAT_POS_KY_OFFSET_OFFSET,
            layout.pos_ky_offset as u64,
        );
        write_u64(
            record,
            SAT_POS_KZ_OFFSET_OFFSET,
            layout.pos_kz_offset as u64,
        );
        write_u64(
            record,
            SAT_CLOCK_NODE_OFFSET_OFFSET,
            layout.clock_node_offset as u64,
        );
        write_u64(
            record,
            SAT_CLOCK_ARC_OFFSET_OFFSET,
            layout.clock_arc_offset as u64,
        );
        write_u64(record, SAT_DATA_OFFSET_OFFSET, layout.data_offset as u64);
        write_u64(record, SAT_DATA_LEN_OFFSET, layout.data_len as u64);

        write_f64_slice(&mut out, layout.pos_x_offset, &series.x);
        for (axis, offset) in [
            layout.pos_kx_offset,
            layout.pos_ky_offset,
            layout.pos_kz_offset,
        ]
        .into_iter()
        .enumerate()
        {
            for (index, position) in series.positions_m.iter().enumerate() {
                write_f64(&mut out, offset + index * 8, position[axis] / KM_TO_M);
            }
        }
        write_accuracy_values(
            &mut out,
            layout.position_accuracy_offset,
            series.position_variance_m2.iter().flatten().copied(),
        );
        write_accuracy_values(
            &mut out,
            layout.clock_accuracy_offset,
            series.clock_variance_m2.iter().copied(),
        );
        for (node_idx, &(x, clock_us, event)) in series.clk.iter().enumerate() {
            let node_offset = layout.clock_node_offset + node_idx * CLOCK_NODE_RECORD_LEN;
            let node = &mut out[node_offset..node_offset + CLOCK_NODE_RECORD_LEN];
            write_f64(node, CLOCK_NODE_X_OFFSET, x);
            write_f64(node, CLOCK_NODE_US_OFFSET, clock_us);
            node[CLOCK_NODE_EVENT_OFFSET] = u8::from(event);
        }

        for (arc_idx, arc_layout) in layout.arcs.iter().enumerate() {
            let arc = &fitted.clock_arcs[arc_idx];
            let arc_offset = layout.clock_arc_offset + arc_idx * CLOCK_ARC_RECORD_LEN;
            let record = &mut out[arc_offset..arc_offset + CLOCK_ARC_RECORD_LEN];
            write_u32(
                record,
                CLOCK_ARC_NODE_COUNT_OFFSET,
                u32::try_from(arc_layout.node_count)
                    .map_err(|_| parse_error("clock arc node count exceeds u32"))?,
            );
            write_u32(
                record,
                CLOCK_ARC_COEFF_COUNT_OFFSET,
                u32::try_from(arc_layout.coeff_count)
                    .map_err(|_| parse_error("clock arc coefficient count exceeds u32"))?,
            );
            write_u64(
                record,
                CLOCK_ARC_X_OFFSET_OFFSET,
                arc_layout.x_offset as u64,
            );
            write_u64(
                record,
                CLOCK_ARC_C0_OFFSET_OFFSET,
                arc_layout.c0_offset as u64,
            );
            write_u64(
                record,
                CLOCK_ARC_C1_OFFSET_OFFSET,
                arc_layout.c1_offset as u64,
            );
            write_u64(
                record,
                CLOCK_ARC_C2_OFFSET_OFFSET,
                arc_layout.c2_offset as u64,
            );
            write_u64(
                record,
                CLOCK_ARC_C3_OFFSET_OFFSET,
                arc_layout.c3_offset as u64,
            );
            write_f64_slice(&mut out, arc_layout.x_offset, &arc.x);
            write_f64_slice(&mut out, arc_layout.c0_offset, &arc.c0);
            write_f64_slice(&mut out, arc_layout.c1_offset, &arc.c1);
            write_f64_slice(&mut out, arc_layout.c2_offset, &arc.c2);
            write_f64_slice(&mut out, arc_layout.c3_offset, &arc.c3);
        }

        let sat_checksum = fnv1a64(&out[layout.data_offset..layout.data_offset + layout.data_len]);
        let record = &mut out[record_offset..record_offset + SAT_INDEX_RECORD_LEN];
        write_u64(record, SAT_CHECKSUM_OFFSET, sat_checksum);
    }

    let checksum = artifact_checksum64(&out);
    write_u64(&mut out, HEADER_CHECKSUM_OFFSET, checksum);
    Ok(out)
}

#[derive(Debug)]
struct PendingSatLayout {
    sat: GnssSatelliteId,
    data_offset: usize,
    data_len: usize,
    pos_x_offset: usize,
    pos_kx_offset: usize,
    pos_ky_offset: usize,
    pos_kz_offset: usize,
    position_accuracy_offset: usize,
    clock_accuracy_offset: usize,
    clock_node_offset: usize,
    clock_arc_offset: usize,
    arcs: Vec<PendingClockArcLayout>,
}

#[derive(Debug)]
struct PendingClockArcLayout {
    node_count: usize,
    coeff_count: usize,
    x_offset: usize,
    c0_offset: usize,
    c1_offset: usize,
    c2_offset: usize,
    c3_offset: usize,
}

#[derive(Debug)]
struct PendingV3SatLayout {
    sat: GnssSatelliteId,
    data_offset: usize,
    data_len: usize,
    orbit_idx_offset: usize,
    pos_x_offset: usize,
    pos_y_offset: usize,
    pos_z_offset: usize,
    position_accuracy_offset: usize,
    clock_accuracy_offset: usize,
    clock_records_offset: usize,
    acc_clock_nodes_offset: usize,
}

// invariant: layouts are derived from the same validated source used to build the store.
#[allow(clippy::expect_used)]
fn build_product_store(
    source: &PreciseEphemerisInterpolant,
    product: &ProductInterpolantData,
) -> core::result::Result<Vec<u8>, PreciseInterpolantStoreError> {
    if !product.epochs_increasing {
        return Err(parse_error("SP3 epochs must be strictly increasing"));
    }
    let epoch_count = product.epochs.len();
    if product.accuracy_epochs_s.len() != epoch_count {
        return Err(parse_error(
            "product accuracy epoch count does not match product epoch count",
        ));
    }
    let sat_count = product.satellites.len();
    let index_end = STORE_HEADER_LEN
        .checked_add(
            sat_count
                .checked_mul(SAT_INDEX_RECORD_LEN)
                .ok_or_else(|| parse_error("satellite index length overflows usize"))?,
        )
        .ok_or_else(|| parse_error("satellite index end overflows usize"))?;
    let product_header_offset = index_end;
    let whole_s_offset = product_header_offset
        .checked_add(V3_PRODUCT_HEADER_LEN)
        .ok_or_else(|| parse_error("product epoch header end overflows usize"))?;
    let frac_s_offset = add_len(whole_s_offset, epoch_count, 8)?;
    let acc_s_offset = add_len(frac_s_offset, epoch_count, 8)?;
    let grid_offset = add_len(acc_s_offset, epoch_count, 8)?;
    let product_table_end = add_len(grid_offset, product.civil_grid.len(), 16)?;
    let data_offset = align_up(product_table_end, STORE_ALIGNMENT)?;

    let mut layouts = Vec::with_capacity(sat_count);
    let mut cursor = data_offset;
    for (&sat, sat_data) in &product.satellites {
        cursor = align_up(cursor, STORE_ALIGNMENT)?;
        let sat_data_offset = cursor;
        let orbit_count = sat_data.orbit_epoch_indices.len();
        let clock_record_count = sat_data.clock_records.len();
        let acc_clock_count = sat_data.acc_clock_nodes.len();
        if orbit_count == 0
            || sat_data.pos_x_m.len() != orbit_count
            || sat_data.pos_y_m.len() != orbit_count
            || sat_data.pos_z_m.len() != orbit_count
            || sat_data.position_variance_m2.len() != orbit_count
            || sat_data.clock_variance_m2.len() != acc_clock_count
        {
            return Err(parse_error(format!(
                "satellite {sat} product arrays are inconsistent"
            )));
        }

        let orbit_idx_offset = cursor;
        cursor = add_len(cursor, orbit_count, 4)?;
        cursor = align_up(cursor, 8)?;
        let pos_x_offset = cursor;
        cursor = add_len(cursor, orbit_count, 8)?;
        let pos_y_offset = cursor;
        cursor = add_len(cursor, orbit_count, 8)?;
        let pos_z_offset = cursor;
        cursor = add_len(cursor, orbit_count, 8)?;
        let position_accuracy_offset = cursor;
        let position_accuracy_count = orbit_count
            .checked_mul(3)
            .ok_or_else(|| parse_error("position accuracy count overflows usize"))?;
        cursor = add_len(cursor, position_accuracy_count, ACCURACY_VALUE_RECORD_LEN)?;
        let clock_accuracy_offset = cursor;
        cursor = add_len(cursor, acc_clock_count, ACCURACY_VALUE_RECORD_LEN)?;
        let clock_records_offset = cursor;
        cursor = add_len(cursor, clock_record_count, V3_CLOCK_RECORD_LEN)?;
        let acc_clock_nodes_offset = cursor;
        cursor = add_len(cursor, acc_clock_count, CLOCK_NODE_RECORD_LEN)?;

        layouts.push(PendingV3SatLayout {
            sat,
            data_offset: sat_data_offset,
            data_len: cursor - sat_data_offset,
            orbit_idx_offset,
            pos_x_offset,
            pos_y_offset,
            pos_z_offset,
            position_accuracy_offset,
            clock_accuracy_offset,
            clock_records_offset,
            acc_clock_nodes_offset,
        });
    }

    let spp_node_offset = cursor;
    let gps_product = product.gps_label && source.supports_spp_rtklib_state();
    let spp_node_count = if gps_product {
        product.spp_nodes.len()
    } else {
        0
    };
    cursor = add_len(cursor, spp_node_count, V3_SPP_NODE_LEN)?;
    let mut out = vec![0u8; cursor];
    out[..STORE_MAGIC.len()].copy_from_slice(STORE_MAGIC);
    let version = if uses_civil_leap_labels(source.time_scale()) {
        STORE_VERSION_CIVIL_GRID
    } else {
        STORE_VERSION_PRODUCT
    };
    write_u16(&mut out, HEADER_VERSION_OFFSET, version);
    out[HEADER_TIME_SCALE_OFFSET] = if gps_product {
        V3_GPS_PRODUCT_TAG
    } else {
        time_scale_tag(source.time_scale())
    };
    write_u32(
        &mut out,
        HEADER_SAT_COUNT_OFFSET,
        u32::try_from(sat_count).map_err(|_| parse_error("satellite count exceeds u32"))?,
    );
    write_u64(
        &mut out,
        HEADER_INDEX_OFFSET_OFFSET,
        STORE_HEADER_LEN as u64,
    );
    write_u64(&mut out, HEADER_DATA_OFFSET_OFFSET, data_offset as u64);
    write_u64(&mut out, HEADER_TOTAL_LEN_OFFSET, cursor as u64);
    write_u64(&mut out, V3_SPP_NODE_COUNT_OFFSET, spp_node_count as u64);
    let gap_threshold_factor = source.interpolation_options().gap_threshold_factor();
    if gap_threshold_factor != DEFAULT_GAP_THRESHOLD_FACTOR {
        write_f64(
            &mut out,
            HEADER_GAP_THRESHOLD_FACTOR_OFFSET,
            gap_threshold_factor,
        );
    }

    let prod_header =
        &mut out[product_header_offset..product_header_offset + V3_PRODUCT_HEADER_LEN];
    write_u32(
        prod_header,
        V3_PRODUCT_EPOCH_COUNT_OFFSET,
        u32::try_from(epoch_count).map_err(|_| parse_error("epoch count exceeds u32"))?,
    );
    write_u32(
        prod_header,
        V6_PRODUCT_GRID_COUNT_OFFSET,
        u32::try_from(product.civil_grid.len())
            .map_err(|_| parse_error("civil grid count exceeds u32"))?,
    );
    write_u64(
        prod_header,
        V3_PRODUCT_WHOLE_S_OFFSET_OFFSET,
        whole_s_offset as u64,
    );
    write_u64(
        prod_header,
        V3_PRODUCT_FRAC_S_OFFSET_OFFSET,
        frac_s_offset as u64,
    );
    write_u64(
        prod_header,
        V3_PRODUCT_ACC_S_OFFSET_OFFSET,
        acc_s_offset as u64,
    );

    for (idx, epoch) in product.epochs.iter().enumerate() {
        let (whole_s, frac_s) = epoch.parts();
        write_i64(&mut out, whole_s_offset + idx * 8, whole_s);
        write_f64(&mut out, frac_s_offset + idx * 8, frac_s);
    }
    write_f64_slice(&mut out, acc_s_offset, &product.accuracy_epochs_s);
    for (index, &(scalar, slot)) in product.civil_grid.iter().enumerate() {
        let offset = grid_offset + index * 16;
        write_f64(&mut out, offset, scalar);
        write_u64(&mut out, offset + 8, slot as u64);
    }

    for (idx, layout) in layouts.iter().enumerate() {
        let sat_data = product
            .satellites
            .get(&layout.sat)
            .expect("layout satellite came from product");
        let record_offset = STORE_HEADER_LEN + idx * SAT_INDEX_RECORD_LEN;
        let record = &mut out[record_offset..record_offset + SAT_INDEX_RECORD_LEN];
        record[SAT_SYSTEM_OFFSET] = layout.sat.system.letter() as u8;
        record[SAT_PRN_OFFSET] = layout.sat.prn;
        write_u32(
            record,
            V3_SAT_ORBIT_COUNT_OFFSET,
            u32::try_from(sat_data.orbit_epoch_indices.len())
                .map_err(|_| parse_error("orbit count exceeds u32"))?,
        );
        write_u32(
            record,
            V3_SAT_CLOCK_RECORD_COUNT_OFFSET,
            u32::try_from(sat_data.clock_records.len())
                .map_err(|_| parse_error("clock record count exceeds u32"))?,
        );
        write_u32(
            record,
            V3_SAT_ACC_CLOCK_COUNT_OFFSET,
            u32::try_from(sat_data.acc_clock_nodes.len())
                .map_err(|_| parse_error("accuracy clock count exceeds u32"))?,
        );
        write_u64(
            record,
            V3_SAT_ORBIT_IDX_OFFSET_OFFSET,
            layout.orbit_idx_offset as u64,
        );
        write_u64(
            record,
            V3_SAT_POS_X_OFFSET_OFFSET,
            layout.pos_x_offset as u64,
        );
        write_u64(
            record,
            V3_SAT_POS_Y_OFFSET_OFFSET,
            layout.pos_y_offset as u64,
        );
        write_u64(
            record,
            V3_SAT_POS_Z_OFFSET_OFFSET,
            layout.pos_z_offset as u64,
        );
        write_u64(
            record,
            V3_SAT_CLOCK_RECORD_OFFSET_OFFSET,
            layout.clock_records_offset as u64,
        );
        write_u64(
            record,
            V3_SAT_ACC_CLOCK_NODE_OFFSET_OFFSET,
            layout.acc_clock_nodes_offset as u64,
        );
        write_u64(record, SAT_DATA_OFFSET_OFFSET, layout.data_offset as u64);
        write_u64(record, SAT_DATA_LEN_OFFSET, layout.data_len as u64);

        for (i, &epoch_idx) in sat_data.orbit_epoch_indices.iter().enumerate() {
            write_u32(&mut out, layout.orbit_idx_offset + i * 4, epoch_idx);
        }
        write_f64_slice(&mut out, layout.pos_x_offset, &sat_data.pos_x_m);
        write_f64_slice(&mut out, layout.pos_y_offset, &sat_data.pos_y_m);
        write_f64_slice(&mut out, layout.pos_z_offset, &sat_data.pos_z_m);
        write_accuracy_values(
            &mut out,
            layout.position_accuracy_offset,
            sat_data.position_variance_m2.iter().flatten().copied(),
        );
        write_accuracy_values(
            &mut out,
            layout.clock_accuracy_offset,
            sat_data.clock_variance_m2.iter().copied(),
        );
        for (i, clk) in sat_data.clock_records.iter().enumerate() {
            let clk_offset = layout.clock_records_offset + i * V3_CLOCK_RECORD_LEN;
            let slot = &mut out[clk_offset..clk_offset + V3_CLOCK_RECORD_LEN];
            write_u32(slot, V3_CLOCK_EPOCH_INDEX_OFFSET, clk.epoch_index);
            let mut flags = 0u8;
            if clk.clock_s.is_some() {
                flags |= V3_CLOCK_FLAG_HAS_CLOCK;
            }
            if clk.clock_event {
                flags |= V3_CLOCK_FLAG_EVENT;
            }
            slot[V3_CLOCK_FLAGS_OFFSET] = flags;
            write_f64(slot, V3_CLOCK_SECONDS_OFFSET, clk.clock_s.unwrap_or(0.0));
        }
        for (node_idx, &(x, clock_us, event)) in sat_data.acc_clock_nodes.iter().enumerate() {
            let node_offset = layout.acc_clock_nodes_offset + node_idx * CLOCK_NODE_RECORD_LEN;
            let node = &mut out[node_offset..node_offset + CLOCK_NODE_RECORD_LEN];
            write_f64(node, CLOCK_NODE_X_OFFSET, x);
            write_f64(node, CLOCK_NODE_US_OFFSET, clock_us);
            node[CLOCK_NODE_EVENT_OFFSET] = u8::from(event);
        }

        let sat_checksum = fnv1a64(&out[layout.data_offset..layout.data_offset + layout.data_len]);
        let record = &mut out[record_offset..record_offset + SAT_INDEX_RECORD_LEN];
        write_u64(record, SAT_CHECKSUM_OFFSET, sat_checksum);
    }

    if gps_product {
        for (i, (&(sat, epoch), node)) in product.spp_nodes.iter().enumerate() {
            let offset = spp_node_offset + i * V3_SPP_NODE_LEN;
            out[offset] = sat.system.letter() as u8;
            out[offset + 1] = sat.prn;
            write_u32(&mut out, offset + 4, epoch);
            write_f64_slice(&mut out, offset + 8, &node.position_m);
            write_f64_slice(&mut out, offset + 32, &node.orbit_std_m);
            write_f64(&mut out, offset + 56, node.clock_s);
            write_f64(&mut out, offset + 64, node.clock_std_s);
        }
    }
    let checksum = artifact_checksum64(&out);
    write_u64(&mut out, HEADER_CHECKSUM_OFFSET, checksum);
    Ok(out)
}

fn parse_store<'a>(
    bytes: &[u8],
    backing: ArrayBacking<'a>,
    checksum_validation: ChecksumValidation,
) -> core::result::Result<ParsedStore<'a>, PreciseInterpolantStoreError> {
    let available = bytes.len() as u64;
    if let Some(found) = bytes.first_chunk::<8>() {
        if found != STORE_MAGIC {
            return Err(PreciseInterpolantStoreError::BadMagic { found: *found });
        }
    }
    if bytes.len() < STORE_HEADER_LEN {
        return Err(PreciseInterpolantStoreError::HeaderTruncated { available });
    }
    let version = read_u16(bytes, HEADER_VERSION_OFFSET)?;
    if version != STORE_VERSION_SAMPLE_AXIS
        && version != STORE_VERSION_CIVIL_GRID
        && version != STORE_VERSION_CIVIL_AXIS
        && version != STORE_VERSION_MIDNIGHT_AXIS
        && version != STORE_VERSION_PRODUCT
        && version != STORE_VERSION
        && version != STORE_VERSION_WITHOUT_ACCURACY
    {
        return Err(PreciseInterpolantStoreError::UnsupportedVersion { version });
    }
    let has_accuracy = version >= STORE_VERSION;
    // The framing is checked before the checksum: a store cut short fails its
    // checksum too, and would otherwise be reported as corrupt.
    let declared = read_u64(bytes, HEADER_TOTAL_LEN_OFFSET)?;
    if declared > available {
        return Err(PreciseInterpolantStoreError::Truncated {
            declared,
            available,
        });
    }
    if declared < available {
        return Err(PreciseInterpolantStoreError::TrailingBytes {
            declared,
            available,
        });
    }

    let expected_checksum = read_u64(bytes, HEADER_CHECKSUM_OFFSET)?;
    match checksum_validation {
        ChecksumValidation::Verified => {
            let found_checksum = artifact_checksum64(bytes);
            if expected_checksum != found_checksum {
                return Err(PreciseInterpolantStoreError::Checksum {
                    expected: expected_checksum,
                    found: found_checksum,
                });
            }
        }
        ChecksumValidation::Attested(claimed) if claimed != expected_checksum => {
            return Err(PreciseInterpolantStoreError::AttestedChecksumMismatch {
                claimed,
                declared: expected_checksum,
            });
        }
        ChecksumValidation::Attested(_) => {}
    }

    ensure_zero(bytes, 11, 12, "header reserved byte")?;
    let interpolation = read_header_interpolation(bytes)?;
    let tag = bytes[HEADER_TIME_SCALE_OFFSET];
    let gps_product = version == STORE_VERSION_PRODUCT && tag == V3_GPS_PRODUCT_TAG;
    if !gps_product && version != STORE_VERSION_SAMPLE_AXIS {
        ensure_zero(
            bytes,
            HEADER_RESERVED_OFFSET,
            STORE_HEADER_LEN,
            "header reserved bytes",
        )?;
    }
    let time_scale = if gps_product {
        TimeScale::Gpst
    } else {
        time_scale_from_tag(tag)?
    };
    let sat_count = read_u32(bytes, HEADER_SAT_COUNT_OFFSET)? as usize;
    let index_offset = read_usize(bytes, HEADER_INDEX_OFFSET_OFFSET)?;
    let data_offset = read_usize(bytes, HEADER_DATA_OFFSET_OFFSET)?;
    if index_offset != STORE_HEADER_LEN {
        return Err(parse_error(format!(
            "index offset must be {STORE_HEADER_LEN}, got {index_offset}"
        )));
    }

    let index_len = sat_count
        .checked_mul(SAT_INDEX_RECORD_LEN)
        .ok_or_else(|| parse_error("satellite index length overflows usize"))?;
    let index_end = index_offset
        .checked_add(index_len)
        .ok_or_else(|| parse_error("satellite index end overflows usize"))?;
    if index_end > bytes.len() {
        return Err(out_of_bounds(
            "satellite index",
            None,
            index_offset,
            index_len,
            bytes,
        ));
    }

    if version >= STORE_VERSION_PRODUCT && version != STORE_VERSION_SAMPLE_AXIS {
        return parse_product_store(
            bytes,
            backing,
            checksum_validation,
            time_scale,
            interpolation,
            sat_count,
            index_offset,
            index_end,
            data_offset,
            version,
        );
    }

    let expected_data_offset = align_up(index_end, STORE_ALIGNMENT)?;
    if data_offset != expected_data_offset {
        return Err(parse_error(format!(
            "data offset must be {expected_data_offset}, got {data_offset}"
        )));
    }
    ensure_zero(bytes, index_end, data_offset, "index padding")?;

    let mut satellites = Vec::with_capacity(sat_count);
    let mut series = BTreeMap::new();
    let mut previous = None;
    let mut expected_next = data_offset;

    for idx in 0..sat_count {
        let record_offset = index_offset + idx * SAT_INDEX_RECORD_LEN;
        let record = &bytes[record_offset..record_offset + SAT_INDEX_RECORD_LEN];
        let sat = read_satellite(record)?;
        if previous.is_some_and(|prev| sat <= prev) {
            return Err(parse_error(
                "satellite index records are not strictly sorted",
            ));
        }
        previous = Some(sat);

        ensure_zero(record, 2, 4, "satellite index reserved bytes")?;
        ensure_zero(
            record,
            88,
            SAT_INDEX_RECORD_LEN,
            "satellite index reserved bytes",
        )?;

        let pos_count = read_u32(record, SAT_POS_COUNT_OFFSET)? as usize;
        let clock_node_count = read_u32(record, SAT_CLOCK_NODE_COUNT_OFFSET)? as usize;
        let clock_arc_count = read_u32(record, SAT_CLOCK_ARC_COUNT_OFFSET)? as usize;
        if pos_count < 2 {
            return Err(parse_error(format!(
                "satellite {sat} has invalid position node count {pos_count}"
            )));
        }

        let pos_x_offset = read_usize(record, SAT_POS_X_OFFSET_OFFSET)?;
        let pos_kx_offset = read_usize(record, SAT_POS_KX_OFFSET_OFFSET)?;
        let pos_ky_offset = read_usize(record, SAT_POS_KY_OFFSET_OFFSET)?;
        let pos_kz_offset = read_usize(record, SAT_POS_KZ_OFFSET_OFFSET)?;
        let clock_node_offset = read_usize(record, SAT_CLOCK_NODE_OFFSET_OFFSET)?;
        let clock_arc_offset = read_usize(record, SAT_CLOCK_ARC_OFFSET_OFFSET)?;
        let sat_data_offset = read_usize(record, SAT_DATA_OFFSET_OFFSET)?;
        let sat_data_len = read_usize(record, SAT_DATA_LEN_OFFSET)?;
        let expected_sat_data_offset = align_up(expected_next, STORE_ALIGNMENT)?;
        ensure_zero(
            bytes,
            expected_next,
            expected_sat_data_offset,
            "satellite padding",
        )?;
        if sat_data_offset != expected_sat_data_offset {
            return Err(parse_error(format!(
                "satellite {sat} data offset must be {expected_sat_data_offset}, got {sat_data_offset}"
            )));
        }
        let sat_data_end = sat_data_offset
            .checked_add(sat_data_len)
            .ok_or_else(|| parse_error(format!("satellite {sat} data end overflows usize")))?;
        if sat_data_end > bytes.len() {
            return Err(out_of_bounds(
                "satellite data",
                Some(sat),
                sat_data_offset,
                sat_data_len,
                bytes,
            ));
        }

        let sat_checksum = read_u64(record, SAT_CHECKSUM_OFFSET)?;
        if checksum_validation.verifies_payloads() {
            let found_sat_checksum = fnv1a64(&bytes[sat_data_offset..sat_data_end]);
            if sat_checksum != found_sat_checksum {
                return Err(PreciseInterpolantStoreError::SatelliteChecksum {
                    sat,
                    expected: sat_checksum,
                    found: found_sat_checksum,
                });
            }
        }

        let mut cursor = sat_data_offset;
        require_offset(sat, "position x", pos_x_offset, cursor)?;
        let pos_x = parse_f64_array(bytes, pos_x_offset, pos_count, sat, "position x", backing)?;
        validate_strictly_increasing_f64_array(bytes, &pos_x, sat, "position x")?;
        cursor = add_len(cursor, pos_count, 8)?;
        require_offset(sat, "position kx", pos_kx_offset, cursor)?;
        let pos_kx = parse_f64_array(bytes, pos_kx_offset, pos_count, sat, "position kx", backing)?;
        cursor = add_len(cursor, pos_count, 8)?;
        require_offset(sat, "position ky", pos_ky_offset, cursor)?;
        let pos_ky = parse_f64_array(bytes, pos_ky_offset, pos_count, sat, "position ky", backing)?;
        cursor = add_len(cursor, pos_count, 8)?;
        require_offset(sat, "position kz", pos_kz_offset, cursor)?;
        let pos_kz = parse_f64_array(bytes, pos_kz_offset, pos_count, sat, "position kz", backing)?;
        cursor = add_len(cursor, pos_count, 8)?;

        let (position_variance_m2, clock_variance_m2) = if has_accuracy {
            let position_count = pos_count
                .checked_mul(3)
                .ok_or_else(|| parse_error("position accuracy count overflows usize"))?;
            let position_values =
                parse_accuracy_values(bytes, cursor, position_count, sat, "position accuracy")?;
            cursor = add_len(cursor, position_count, ACCURACY_VALUE_RECORD_LEN)?;
            let clock_values =
                parse_accuracy_values(bytes, cursor, clock_node_count, sat, "clock accuracy")?;
            cursor = add_len(cursor, clock_node_count, ACCURACY_VALUE_RECORD_LEN)?;
            let position_variance_m2 = position_values.as_chunks::<3>().0.to_vec();
            (position_variance_m2, clock_values)
        } else {
            (
                vec![[Sp3AccuracyValue::Unknown; 3]; pos_count],
                vec![Sp3AccuracyValue::Unknown; clock_node_count],
            )
        };

        require_offset(sat, "clock nodes", clock_node_offset, cursor)?;
        checked_range(
            bytes,
            clock_node_offset,
            clock_node_count,
            CLOCK_NODE_RECORD_LEN,
            "clock nodes",
            sat,
        )?;
        let mut clock_nodes = Vec::with_capacity(clock_node_count);
        for node_idx in 0..clock_node_count {
            let node_offset = clock_node_offset + node_idx * CLOCK_NODE_RECORD_LEN;
            let node = checked_slice(
                bytes,
                node_offset,
                CLOCK_NODE_RECORD_LEN,
                "clock node",
                Some(sat),
            )?;
            let x = read_f64(node, CLOCK_NODE_X_OFFSET)?;
            let clock_us = read_f64(node, CLOCK_NODE_US_OFFSET)?;
            if !x.is_finite() || !clock_us.is_finite() {
                return Err(parse_error(format!(
                    "satellite {sat} clock node {node_idx} is not finite"
                )));
            }
            let clock_event = match node[CLOCK_NODE_EVENT_OFFSET] {
                0 => false,
                1 => true,
                tag => {
                    return Err(parse_error(format!(
                        "satellite {sat} clock node {node_idx} has invalid event tag {tag}"
                    )));
                }
            };
            clock_nodes.push((x, clock_us, clock_event));
            ensure_zero(
                node,
                CLOCK_NODE_EVENT_OFFSET + 1,
                CLOCK_NODE_RECORD_LEN,
                "clock node reserved bytes",
            )?;
        }
        if clock_nodes.windows(2).any(|nodes| nodes[1].0 <= nodes[0].0) {
            return Err(parse_error(format!(
                "satellite {sat} clock nodes are not strictly increasing"
            )));
        }
        cursor = add_len(cursor, clock_node_count, CLOCK_NODE_RECORD_LEN)?;

        require_offset(sat, "clock arc index", clock_arc_offset, cursor)?;
        checked_range(
            bytes,
            clock_arc_offset,
            clock_arc_count,
            CLOCK_ARC_RECORD_LEN,
            "clock arc index",
            sat,
        )?;
        let clock_arc_index_end = add_len(cursor, clock_arc_count, CLOCK_ARC_RECORD_LEN)?;
        let mut arc_cursor = clock_arc_index_end;
        let mut arcs = Vec::with_capacity(clock_arc_count);
        for arc_idx in 0..clock_arc_count {
            let arc_offset = clock_arc_offset + arc_idx * CLOCK_ARC_RECORD_LEN;
            let arc_record = checked_slice(
                bytes,
                arc_offset,
                CLOCK_ARC_RECORD_LEN,
                "clock arc record",
                Some(sat),
            )?;
            let node_count = read_u32(arc_record, CLOCK_ARC_NODE_COUNT_OFFSET)? as usize;
            let coeff_count = read_u32(arc_record, CLOCK_ARC_COEFF_COUNT_OFFSET)? as usize;
            if node_count == 0 {
                return Err(parse_error(format!(
                    "satellite {sat} clock arc {arc_idx} is empty"
                )));
            }
            if coeff_count != node_count.saturating_sub(1) {
                return Err(parse_error(format!(
                    "satellite {sat} clock arc {arc_idx} coefficient count {coeff_count} does not match node count {node_count}"
                )));
            }
            let x_offset = read_usize(arc_record, CLOCK_ARC_X_OFFSET_OFFSET)?;
            let c0_offset = read_usize(arc_record, CLOCK_ARC_C0_OFFSET_OFFSET)?;
            let c1_offset = read_usize(arc_record, CLOCK_ARC_C1_OFFSET_OFFSET)?;
            let c2_offset = read_usize(arc_record, CLOCK_ARC_C2_OFFSET_OFFSET)?;
            let c3_offset = read_usize(arc_record, CLOCK_ARC_C3_OFFSET_OFFSET)?;
            ensure_zero(
                arc_record,
                CLOCK_ARC_C3_OFFSET_OFFSET + 8,
                CLOCK_ARC_RECORD_LEN,
                "clock arc reserved bytes",
            )?;

            require_offset(sat, "clock arc x", x_offset, arc_cursor)?;
            let x = parse_f64_array(bytes, x_offset, node_count, sat, "clock arc x", backing)?;
            validate_strictly_increasing_f64_array(bytes, &x, sat, "clock arc x")?;
            arc_cursor = add_len(arc_cursor, node_count, 8)?;
            require_offset(sat, "clock arc c0", c0_offset, arc_cursor)?;
            let c0 = parse_f64_array(bytes, c0_offset, coeff_count, sat, "clock arc c0", backing)?;
            arc_cursor = add_len(arc_cursor, coeff_count, 8)?;
            require_offset(sat, "clock arc c1", c1_offset, arc_cursor)?;
            let c1 = parse_f64_array(bytes, c1_offset, coeff_count, sat, "clock arc c1", backing)?;
            arc_cursor = add_len(arc_cursor, coeff_count, 8)?;
            require_offset(sat, "clock arc c2", c2_offset, arc_cursor)?;
            let c2 = parse_f64_array(bytes, c2_offset, coeff_count, sat, "clock arc c2", backing)?;
            arc_cursor = add_len(arc_cursor, coeff_count, 8)?;
            require_offset(sat, "clock arc c3", c3_offset, arc_cursor)?;
            let c3 = parse_f64_array(bytes, c3_offset, coeff_count, sat, "clock arc c3", backing)?;
            arc_cursor = add_len(arc_cursor, coeff_count, 8)?;

            arcs.push(MmapClockArc { x, c0, c1, c2, c3 });
        }
        refit_changed_clock_arcs(bytes, sat, &clock_nodes, &mut arcs)?;

        if sat_data_end != arc_cursor {
            return Err(parse_error(format!(
                "satellite {sat} data length must be {}, got {sat_data_len}",
                arc_cursor - sat_data_offset
            )));
        }

        let inserted = series.insert(
            sat,
            MmapSeries {
                pos_count,
                clock_node_count,
                pos_x,
                pos_kx,
                pos_ky,
                pos_kz,
                position_variance_m2,
                clock_nodes,
                clock_variance_m2,
                clock_arcs: arcs,
            },
        );
        if inserted.is_some() {
            return Err(PreciseInterpolantStoreError::DuplicateSatellite { sat });
        }
        satellites.push(sat);
        expected_next = sat_data_end;
    }

    if expected_next != bytes.len() {
        return Err(parse_error(format!(
            "satellite payloads end at byte {expected_next} but the store has {} bytes",
            bytes.len()
        )));
    }

    let sample_axis = if version == STORE_VERSION_SAMPLE_AXIS {
        if !uses_civil_leap_labels(time_scale) {
            return Err(parse_error(format!(
                "version {version} needs a UTC or GLONASST axis, got {}",
                time_scale.abbrev()
            )));
        }
        let base_s = read_i64(bytes, HEADER_RESERVED_OFFSET)?;
        // GPS - UTC was -9 s in 1972 and moves by a second at most twice a year.
        if !(-9..=1_000).contains(&base_s) {
            return Err(parse_error(format!(
                "GPS - UTC of {base_s} s at the first node is out of range"
            )));
        }
        SampleAxis::with_base(time_scale, base_s)
    } else {
        series
            .values()
            .filter(|series| series.pos_count > 0)
            .map(|series| {
                (
                    series.pos_x.get(bytes, 0),
                    series.pos_x.get(bytes, series.pos_count - 1),
                )
            })
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
            .map_or(SampleAxis::plain(time_scale), |(first, last)| {
                SampleAxis::of_plain_nodes(time_scale, first, last)
            })
    };

    Ok(ParsedStore {
        time_scale,
        satellites,
        backing: MmapBacking::Samples(series),
        interpolation,
        sample_axis,
    })
}

#[allow(clippy::too_many_arguments)]
fn parse_product_store<'a>(
    bytes: &[u8],
    backing: ArrayBacking<'a>,
    checksum_validation: ChecksumValidation,
    time_scale: TimeScale,
    interpolation: Sp3InterpolationOptions,
    sat_count: usize,
    index_offset: usize,
    index_end: usize,
    data_offset: usize,
    version: u16,
) -> core::result::Result<ParsedStore<'a>, PreciseInterpolantStoreError> {
    let prod_header = checked_slice(
        bytes,
        index_end,
        V3_PRODUCT_HEADER_LEN,
        "product epoch header",
        None,
    )?;
    let epoch_count = read_u32(prod_header, V3_PRODUCT_EPOCH_COUNT_OFFSET)? as usize;
    let grid_count = if version == STORE_VERSION_CIVIL_GRID {
        let count = read_u32(prod_header, V6_PRODUCT_GRID_COUNT_OFFSET)? as usize;
        if count > epoch_count {
            return Err(parse_error(
                "civil grid count exceeds the product epoch count",
            ));
        }
        count
    } else {
        ensure_zero(prod_header, 4, 8, "product epoch header reserved bytes")?;
        0
    };
    let whole_s_offset = read_usize(prod_header, V3_PRODUCT_WHOLE_S_OFFSET_OFFSET)?;
    let frac_s_offset = read_usize(prod_header, V3_PRODUCT_FRAC_S_OFFSET_OFFSET)?;
    let acc_s_offset = read_usize(prod_header, V3_PRODUCT_ACC_S_OFFSET_OFFSET)?;

    let expected_whole_s_offset = index_end
        .checked_add(V3_PRODUCT_HEADER_LEN)
        .ok_or_else(|| parse_error("product epoch whole_s offset overflows usize"))?;
    if whole_s_offset != expected_whole_s_offset {
        return Err(parse_error(format!(
            "product epoch whole_s offset must be {expected_whole_s_offset}, got {whole_s_offset}"
        )));
    }
    let expected_frac_s_offset = add_len(whole_s_offset, epoch_count, 8)?;
    if frac_s_offset != expected_frac_s_offset {
        return Err(parse_error(format!(
            "product epoch fraction_s offset must be {expected_frac_s_offset}, got {frac_s_offset}"
        )));
    }
    let expected_acc_s_offset = add_len(frac_s_offset, epoch_count, 8)?;
    if acc_s_offset != expected_acc_s_offset {
        return Err(parse_error(format!(
            "product epoch accuracy_s offset must be {expected_acc_s_offset}, got {acc_s_offset}"
        )));
    }
    let grid_offset = add_len(acc_s_offset, epoch_count, 8)?;
    let product_table_end = add_len(grid_offset, grid_count, 16)?;
    if product_table_end > bytes.len() {
        return Err(out_of_bounds(
            "product epochs",
            None,
            whole_s_offset,
            product_table_end - whole_s_offset,
            bytes,
        ));
    }
    let expected_data_offset = align_up(product_table_end, STORE_ALIGNMENT)?;
    if data_offset != expected_data_offset {
        return Err(parse_error(format!(
            "data offset must be {expected_data_offset}, got {data_offset}"
        )));
    }
    ensure_zero(
        bytes,
        product_table_end,
        data_offset,
        "product table padding",
    )?;

    let mut epochs = Vec::with_capacity(epoch_count);
    let mut accuracy_epochs_s = Vec::with_capacity(epoch_count);
    for i in 0..epoch_count {
        let whole_s = read_i64(bytes, whole_s_offset + i * 8)?;
        let frac_s = read_f64(bytes, frac_s_offset + i * 8)?;
        if !frac_s.is_finite() || !(-1.0..=1.0).contains(&frac_s) {
            return Err(parse_error(format!(
                "product epoch {i} fraction_s {frac_s} is out of [-1, 1]"
            )));
        }
        let acc_s = read_f64(bytes, acc_s_offset + i * 8)?;
        if !acc_s.is_finite() {
            return Err(parse_error(format!(
                "product epoch {i} accuracy_s is not finite"
            )));
        }
        epochs.push(RtklibEpoch::from_raw_parts(whole_s, frac_s));
        accuracy_epochs_s.push(acc_s);
    }
    if epochs
        .windows(2)
        .any(|pair| pair[1].seconds_since(pair[0]) <= 0.0)
    {
        return Err(parse_error("product epochs are not strictly increasing"));
    }
    let mut civil_grid = Vec::with_capacity(grid_count);
    for index in 0..grid_count {
        let offset = grid_offset + index * 16;
        let scalar = read_f64(bytes, offset)?;
        let slot = read_usize(bytes, offset + 8)?;
        if !scalar.is_finite()
            || slot >= epoch_count
            || civil_grid.last().is_some_and(|&(last, _)| scalar <= last)
        {
            return Err(parse_error("invalid civil scalar grid entry"));
        }
        civil_grid.push((scalar, slot));
    }

    let mut satellites = Vec::with_capacity(sat_count);
    let mut sat_map = BTreeMap::new();
    let mut previous = None;
    let mut expected_next = data_offset;

    for idx in 0..sat_count {
        let record_offset = index_offset + idx * SAT_INDEX_RECORD_LEN;
        let record = &bytes[record_offset..record_offset + SAT_INDEX_RECORD_LEN];
        let sat = read_satellite(record)?;
        if previous.is_some_and(|prev| sat <= prev) {
            return Err(parse_error(
                "satellite index records are not strictly sorted",
            ));
        }
        previous = Some(sat);

        ensure_zero(record, 2, 4, "satellite index reserved bytes")?;
        ensure_zero(
            record,
            88,
            SAT_INDEX_RECORD_LEN,
            "satellite index reserved bytes",
        )?;

        let orbit_count = read_u32(record, V3_SAT_ORBIT_COUNT_OFFSET)? as usize;
        let clock_record_count = read_u32(record, V3_SAT_CLOCK_RECORD_COUNT_OFFSET)? as usize;
        let acc_clock_count = read_u32(record, V3_SAT_ACC_CLOCK_COUNT_OFFSET)? as usize;
        if orbit_count == 0 {
            return Err(parse_error(format!(
                "satellite {sat} has empty orbit node list"
            )));
        }

        let orbit_idx_offset = read_usize(record, V3_SAT_ORBIT_IDX_OFFSET_OFFSET)?;
        let pos_x_offset = read_usize(record, V3_SAT_POS_X_OFFSET_OFFSET)?;
        let pos_y_offset = read_usize(record, V3_SAT_POS_Y_OFFSET_OFFSET)?;
        let pos_z_offset = read_usize(record, V3_SAT_POS_Z_OFFSET_OFFSET)?;
        let clock_records_offset = read_usize(record, V3_SAT_CLOCK_RECORD_OFFSET_OFFSET)?;
        let acc_clock_nodes_offset = read_usize(record, V3_SAT_ACC_CLOCK_NODE_OFFSET_OFFSET)?;
        let sat_data_offset = read_usize(record, SAT_DATA_OFFSET_OFFSET)?;
        let sat_data_len = read_usize(record, SAT_DATA_LEN_OFFSET)?;
        let expected_sat_data_offset = align_up(expected_next, STORE_ALIGNMENT)?;
        ensure_zero(
            bytes,
            expected_next,
            expected_sat_data_offset,
            "satellite padding",
        )?;
        if sat_data_offset != expected_sat_data_offset {
            return Err(parse_error(format!(
                "satellite {sat} data offset must be {expected_sat_data_offset}, got {sat_data_offset}"
            )));
        }
        let sat_data_end = sat_data_offset
            .checked_add(sat_data_len)
            .ok_or_else(|| parse_error(format!("satellite {sat} data end overflows usize")))?;
        if sat_data_end > bytes.len() {
            return Err(out_of_bounds(
                "satellite data",
                Some(sat),
                sat_data_offset,
                sat_data_len,
                bytes,
            ));
        }

        let sat_checksum = read_u64(record, SAT_CHECKSUM_OFFSET)?;
        if checksum_validation.verifies_payloads() {
            let found_sat_checksum = fnv1a64(&bytes[sat_data_offset..sat_data_end]);
            if sat_checksum != found_sat_checksum {
                return Err(PreciseInterpolantStoreError::SatelliteChecksum {
                    sat,
                    expected: sat_checksum,
                    found: found_sat_checksum,
                });
            }
        }

        let mut cursor = sat_data_offset;
        require_offset(sat, "orbit epoch indices", orbit_idx_offset, cursor)?;
        checked_range(
            bytes,
            orbit_idx_offset,
            orbit_count,
            4,
            "orbit epoch indices",
            sat,
        )?;
        let mut orbit_epoch_indices = Vec::with_capacity(orbit_count);
        for i in 0..orbit_count {
            let epoch_idx = read_u32(bytes, orbit_idx_offset + i * 4)?;
            if (epoch_idx as usize) >= epoch_count {
                return Err(parse_error(format!(
                    "satellite {sat} orbit epoch index {epoch_idx} exceeds epoch count {epoch_count}"
                )));
            }
            if orbit_epoch_indices
                .last()
                .is_some_and(|&prev| epoch_idx <= prev)
            {
                return Err(parse_error(format!(
                    "satellite {sat} orbit epoch indices are not strictly increasing"
                )));
            }
            orbit_epoch_indices.push(epoch_idx);
        }
        cursor = add_len(cursor, orbit_count, 4)?;
        let aligned_pos_x = align_up(cursor, 8)?;
        ensure_zero(bytes, cursor, aligned_pos_x, "orbit index padding")?;
        cursor = aligned_pos_x;

        require_offset(sat, "position x_m", pos_x_offset, cursor)?;
        let pos_x_m = parse_f64_array(
            bytes,
            pos_x_offset,
            orbit_count,
            sat,
            "position x_m",
            backing,
        )?;
        cursor = add_len(cursor, orbit_count, 8)?;
        require_offset(sat, "position y_m", pos_y_offset, cursor)?;
        let pos_y_m = parse_f64_array(
            bytes,
            pos_y_offset,
            orbit_count,
            sat,
            "position y_m",
            backing,
        )?;
        cursor = add_len(cursor, orbit_count, 8)?;
        require_offset(sat, "position z_m", pos_z_offset, cursor)?;
        let pos_z_m = parse_f64_array(
            bytes,
            pos_z_offset,
            orbit_count,
            sat,
            "position z_m",
            backing,
        )?;
        cursor = add_len(cursor, orbit_count, 8)?;

        let position_accuracy_count = orbit_count
            .checked_mul(3)
            .ok_or_else(|| parse_error("position accuracy count overflows usize"))?;
        let position_values = parse_accuracy_values(
            bytes,
            cursor,
            position_accuracy_count,
            sat,
            "position accuracy",
        )?;
        cursor = add_len(cursor, position_accuracy_count, ACCURACY_VALUE_RECORD_LEN)?;
        let clock_variance_m2 =
            parse_accuracy_values(bytes, cursor, acc_clock_count, sat, "clock accuracy")?;
        cursor = add_len(cursor, acc_clock_count, ACCURACY_VALUE_RECORD_LEN)?;
        let position_variance_m2 = position_values.as_chunks::<3>().0.to_vec();

        require_offset(sat, "clock records", clock_records_offset, cursor)?;
        checked_range(
            bytes,
            clock_records_offset,
            clock_record_count,
            V3_CLOCK_RECORD_LEN,
            "clock records",
            sat,
        )?;
        let mut clock_records = Vec::with_capacity(clock_record_count);
        for i in 0..clock_record_count {
            let rec_offset = clock_records_offset + i * V3_CLOCK_RECORD_LEN;
            let slot = checked_slice(
                bytes,
                rec_offset,
                V3_CLOCK_RECORD_LEN,
                "clock record",
                Some(sat),
            )?;
            let epoch_index = read_u32(slot, V3_CLOCK_EPOCH_INDEX_OFFSET)?;
            if (epoch_index as usize) >= epoch_count {
                return Err(parse_error(format!(
                    "satellite {sat} clock record epoch index {epoch_index} exceeds epoch count {epoch_count}"
                )));
            }
            if clock_records
                .last()
                .is_some_and(|prev: &ProductClockRecord| epoch_index <= prev.epoch_index)
            {
                return Err(parse_error(format!(
                    "satellite {sat} clock records are not strictly increasing"
                )));
            }
            let flags = slot[V3_CLOCK_FLAGS_OFFSET];
            if flags & !(V3_CLOCK_FLAG_HAS_CLOCK | V3_CLOCK_FLAG_EVENT) != 0 {
                return Err(parse_error(format!(
                    "satellite {sat} clock record {i} has invalid flags {flags:#x}"
                )));
            }
            ensure_zero(
                slot,
                V3_CLOCK_FLAGS_OFFSET + 1,
                V3_CLOCK_SECONDS_OFFSET,
                "clock record reserved bytes",
            )?;
            let raw_clock_s = read_f64(slot, V3_CLOCK_SECONDS_OFFSET)?;
            let clock_s = if flags & V3_CLOCK_FLAG_HAS_CLOCK != 0 {
                if !raw_clock_s.is_finite() {
                    return Err(parse_error(format!(
                        "satellite {sat} clock record {i} clock_s is not finite"
                    )));
                }
                Some(raw_clock_s)
            } else {
                if raw_clock_s.to_bits() != 0 {
                    return Err(parse_error(format!(
                        "satellite {sat} clock record {i} has non-zero absent clock payload"
                    )));
                }
                None
            };
            let clock_event = flags & V3_CLOCK_FLAG_EVENT != 0;
            clock_records.push(ProductClockRecord {
                epoch_index,
                clock_s,
                clock_event,
            });
        }
        cursor = add_len(cursor, clock_record_count, V3_CLOCK_RECORD_LEN)?;

        require_offset(sat, "accuracy clock nodes", acc_clock_nodes_offset, cursor)?;
        checked_range(
            bytes,
            acc_clock_nodes_offset,
            acc_clock_count,
            CLOCK_NODE_RECORD_LEN,
            "accuracy clock nodes",
            sat,
        )?;
        let mut acc_clock_nodes = Vec::with_capacity(acc_clock_count);
        for node_idx in 0..acc_clock_count {
            let node_offset = acc_clock_nodes_offset + node_idx * CLOCK_NODE_RECORD_LEN;
            let node = checked_slice(
                bytes,
                node_offset,
                CLOCK_NODE_RECORD_LEN,
                "accuracy clock node",
                Some(sat),
            )?;
            let x = read_f64(node, CLOCK_NODE_X_OFFSET)?;
            let clock_us = read_f64(node, CLOCK_NODE_US_OFFSET)?;
            if !x.is_finite() || !clock_us.is_finite() {
                return Err(parse_error(format!(
                    "satellite {sat} accuracy clock node {node_idx} is not finite"
                )));
            }
            let clock_event = match node[CLOCK_NODE_EVENT_OFFSET] {
                0 => false,
                1 => true,
                tag => {
                    return Err(parse_error(format!(
                        "satellite {sat} accuracy clock node {node_idx} has invalid event tag {tag}"
                    )));
                }
            };
            acc_clock_nodes.push((x, clock_us, clock_event));
            ensure_zero(
                node,
                CLOCK_NODE_EVENT_OFFSET + 1,
                CLOCK_NODE_RECORD_LEN,
                "accuracy clock node reserved bytes",
            )?;
        }
        cursor = add_len(cursor, acc_clock_count, CLOCK_NODE_RECORD_LEN)?;

        if sat_data_end != cursor {
            return Err(parse_error(format!(
                "satellite {sat} data length must be {}, got {sat_data_len}",
                cursor - sat_data_offset
            )));
        }

        let inserted = sat_map.insert(
            sat,
            MmapProductSat {
                orbit_epoch_indices,
                pos_x_m,
                pos_y_m,
                pos_z_m,
                position_variance_m2,
                clock_records,
                acc_clock_nodes,
                clock_variance_m2,
            },
        );
        if inserted.is_some() {
            return Err(PreciseInterpolantStoreError::DuplicateSatellite { sat });
        }
        satellites.push(sat);
        expected_next = sat_data_end;
    }

    let spp_nodes = parse_spp_product_nodes(bytes, expected_next, epoch_count)?;

    Ok(ParsedStore {
        time_scale,
        satellites,
        backing: MmapBacking::Product(MmapProductData {
            version,
            epochs,
            accuracy_epochs_s,
            civil_grid,
            satellites: sat_map,
            spp_nodes,
        }),
        interpolation,
        sample_axis: SampleAxis::plain(time_scale),
    })
}

fn parse_spp_product_nodes(
    bytes: &[u8],
    offset: usize,
    epoch_count: usize,
) -> core::result::Result<SppProductNodes, PreciseInterpolantStoreError> {
    let count = read_usize(bytes, V3_SPP_NODE_COUNT_OFFSET)?;
    if count == 0 && offset != bytes.len() {
        return Err(parse_error(format!(
            "satellite payloads end at byte {offset} but the store has {} bytes",
            bytes.len()
        )));
    }
    let end = add_len(offset, count, V3_SPP_NODE_LEN)?;
    if end != bytes.len() {
        return Err(parse_error(format!(
            "product payloads end at byte {end} but the store has {} bytes",
            bytes.len()
        )));
    }
    let mut nodes = BTreeMap::new();
    for record in bytes[offset..end].as_chunks::<V3_SPP_NODE_LEN>().0 {
        let sat = read_satellite(record)?;
        ensure_zero(record, 2, 4, "precise node reserved bytes")?;
        let epoch = read_u32(record, 4)?;
        let node = SppProductNode {
            position_m: [
                read_f64(record, 8)?,
                read_f64(record, 16)?,
                read_f64(record, 24)?,
            ],
            orbit_std_m: [
                read_f64(record, 32)?,
                read_f64(record, 40)?,
                read_f64(record, 48)?,
            ],
            clock_s: read_f64(record, 56)?,
            clock_std_s: read_f64(record, 64)?,
        };
        let key = (sat, epoch);
        if epoch as usize >= epoch_count
            || nodes.last_key_value().is_some_and(|(&last, _)| key <= last)
            || node.position_m == [0.0; 3]
            || !node
                .position_m
                .iter()
                .all(|coordinate| coordinate.is_finite())
            || !node.clock_s.is_finite()
            || !node
                .orbit_std_m
                .into_iter()
                .chain([node.clock_std_s])
                .all(|std| std >= 0.0)
        {
            return Err(parse_error("invalid precise SP3 node"));
        }
        nodes.insert(key, node);
    }
    Ok(nodes)
}

/// Refit from the artifact's clock nodes each clock arc whose stored
/// coefficients a sidereon-core 4.3.0 writer computed differently from
/// `scipy.interpolate.CubicSpline`: an arc of three nodes, whose parabola
/// system 4.3.0 solved by its own elimination where SciPy calls
/// `scipy.linalg.solve`, and an arc of four or more nodes whose last two
/// intervals differ, where 4.3.0's not-a-knot condition at the last node used
/// the last interval in place of the one before it. Any other arc's system is
/// the same in both versions, so its stored coefficients are the fit and are
/// kept.
///
/// The refit takes the nodes whose times are, bit for bit, the arc's own
/// times, which is how both versions write an arc. An arc whose times are not
/// such a run of clock nodes keeps its stored coefficients. A refit that is not
/// finite is refused, as non-finite stored coefficients are.
fn refit_changed_clock_arcs(
    bytes: &[u8],
    sat: GnssSatelliteId,
    clock_nodes: &[(f64, f64, bool)],
    arcs: &mut [MmapClockArc<'_>],
) -> core::result::Result<(), PreciseInterpolantStoreError> {
    for (arc_idx, arc) in arcs.iter_mut().enumerate() {
        let node_count = arc.node_count();
        let time = |idx| arc.x.get(bytes, idx);
        let fit_changed = match node_count {
            3 => true,
            4.. => {
                time(node_count - 1) - time(node_count - 2)
                    != time(node_count - 2) - time(node_count - 3)
            }
            _ => false,
        };
        if !fit_changed {
            continue;
        }
        let start = clock_nodes.partition_point(|node| node.0 < time(0));
        let Some(nodes) = start
            .checked_add(node_count)
            .and_then(|end| clock_nodes.get(start..end))
        else {
            continue;
        };
        if nodes
            .iter()
            .enumerate()
            .any(|(idx, node)| node.0.to_bits() != time(idx).to_bits())
        {
            continue;
        }
        let refit = ClockSplineArc::from_nodes(nodes);
        let coefficients = [&refit.c0, &refit.c1, &refit.c2, &refit.c3];
        if coefficients
            .iter()
            .any(|values| values.iter().any(|value| !value.is_finite()))
        {
            return Err(parse_error(format!(
                "satellite {sat} clock arc {arc_idx} refit from its clock nodes is not finite"
            )));
        }
        arc.c0 = F64Array::Owned(refit.c0);
        arc.c1 = F64Array::Owned(refit.c1);
        arc.c2 = F64Array::Owned(refit.c2);
        arc.c3 = F64Array::Owned(refit.c3);
    }
    Ok(())
}

fn interpolate_mapped_position(
    sat: GnssSatelliteId,
    bytes: &[u8],
    series: &MmapSeries,
    epoch: RtklibEpoch,
    interpolation: Sp3InterpolationOptions,
) -> Result<[f64; 3]> {
    interpolate_sample_position(
        sat,
        series.pos_count,
        |index| series.pos_x.get(bytes, index),
        |index| mapped_position_m(bytes, series, index),
        epoch,
        interpolation,
    )
}

/// The metre position of a mapped series' `index`-th node.
fn mapped_position_m(bytes: &[u8], series: &MmapSeries, index: usize) -> [f64; 3] {
    [
        series.pos_kx.get(bytes, index),
        series.pos_ky.get(bytes, index),
        series.pos_kz.get(bytes, index),
    ]
    .map(|position_km| position_km * KM_TO_M)
}

fn interpolate_mapped_clock(bytes: &[u8], series: &MmapSeries, query: f64) -> Option<f64> {
    if series.clock_node_count < 2 {
        return None;
    }
    let mut chosen = None;
    for (idx, arc) in series.clock_arcs.iter().enumerate() {
        if mapped_arc_contains_query(bytes, arc, query) {
            chosen = Some(idx);
            break;
        }
    }
    let arc = match chosen {
        Some(idx) => &series.clock_arcs[idx],
        None => nearest_mapped_clock_arc(bytes, &series.clock_arcs, query)?,
    };
    if arc.node_count() < 2 {
        return None;
    }
    Some(evaluate_mapped_ppoly(bytes, arc, query) * US_TO_S)
}

fn interpolate_mapped_clock_at_epoch_query(
    bytes: &[u8],
    series: &MmapSeries,
    query: &ExactEpochQuery,
) -> Option<f64> {
    if series.clock_node_count < 2 {
        return None;
    }
    let mut chosen = None;
    for (arc_index, arc) in series.clock_arcs.iter().enumerate() {
        if mapped_arc_contains_epoch_query(bytes, arc, query)? {
            chosen = Some(arc_index);
            break;
        }
    }
    let arc = match chosen {
        Some(index) => &series.clock_arcs[index],
        None => nearest_mapped_clock_arc_at_epoch_query(bytes, &series.clock_arcs, query)?,
    };
    if arc.node_count() < 2 {
        return None;
    }
    Some(evaluate_mapped_ppoly_at_epoch_query(bytes, arc, query)? * US_TO_S)
}

fn mapped_arc_contains_query(bytes: &[u8], arc: &MmapClockArc, query: f64) -> bool {
    let node_count = arc.node_count();
    if node_count == 0 {
        return false;
    }
    let lo = arc.x.get(bytes, 0);
    let hi = arc.x.get(bytes, node_count - 1);
    query >= lo && query <= hi
}

fn mapped_arc_contains_epoch_query(
    bytes: &[u8],
    arc: &MmapClockArc,
    query: &ExactEpochQuery,
) -> Option<bool> {
    let node_count = arc.node_count();
    if node_count == 0 {
        return Some(false);
    }
    Some(
        query_minus_node_cmp(query, arc.x.get(bytes, 0), 0.0)? != core::cmp::Ordering::Less
            && query_minus_node_cmp(query, arc.x.get(bytes, node_count - 1), 0.0)?
                != core::cmp::Ordering::Greater,
    )
}

fn nearest_mapped_clock_arc<'a, 'b>(
    bytes: &[u8],
    arcs: &'a [MmapClockArc<'b>],
    query: f64,
) -> Option<&'a MmapClockArc<'b>> {
    arcs.iter()
        .filter(|arc| arc.node_count() >= 2)
        .min_by(|arc1, arc2| {
            let d1 = mapped_span_distance(bytes, arc1, query);
            let d2 = mapped_span_distance(bytes, arc2, query);
            d1.partial_cmp(&d2).unwrap_or(core::cmp::Ordering::Equal)
        })
}

fn nearest_mapped_clock_arc_at_epoch_query<'a, 'b>(
    bytes: &[u8],
    arcs: &'a [MmapClockArc<'b>],
    query: &ExactEpochQuery,
) -> Option<&'a MmapClockArc<'b>> {
    let mut chosen: Option<(&MmapClockArc<'b>, ExactEpochQuery)> = None;
    for arc in arcs.iter().filter(|arc| arc.node_count() >= 2) {
        let first = ExactEpoch::from_binary_j2000_seconds(arc.x.get(bytes, 0))?;
        let last = ExactEpoch::from_binary_j2000_seconds(arc.x.get(bytes, arc.node_count() - 1))?;
        let boundary = if query_minus_node_cmp(query, arc.x.get(bytes, 0), 0.0)?
            == core::cmp::Ordering::Less
        {
            first
        } else {
            last
        };
        let replace = chosen.as_ref().is_none_or(|(_, current_boundary)| {
            query.compare_distance_to(&boundary, current_boundary) == core::cmp::Ordering::Less
        });
        if replace {
            chosen = Some((arc, boundary));
        }
    }
    chosen.map(|(arc, _)| arc)
}

fn mapped_span_distance(bytes: &[u8], arc: &MmapClockArc, query: f64) -> f64 {
    let lo = arc.x.get(bytes, 0);
    let hi = arc.x.get(bytes, arc.node_count() - 1);
    if query < lo {
        lo - query
    } else if query > hi {
        query - hi
    } else {
        0.0
    }
}

fn evaluate_mapped_ppoly(bytes: &[u8], arc: &MmapClockArc, query: f64) -> f64 {
    let n = arc.node_count();
    let last = n - 2;
    let interval = if query.is_nan() {
        return f64::NAN;
    } else if query < arc.x.get(bytes, 0) {
        0
    } else if query >= arc.x.get(bytes, n - 1) {
        last
    } else {
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if arc.x.get(bytes, mid) <= query {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };

    debug_assert!(interval < arc.coeff_count());
    let s = query - arc.x.get(bytes, interval);
    let mut res = 0.0;
    let mut z = 1.0;
    res += arc.c3.get(bytes, interval) * z;
    z *= s;
    res += arc.c2.get(bytes, interval) * z;
    z *= s;
    res += arc.c1.get(bytes, interval) * z;
    z *= s;
    res += arc.c0.get(bytes, interval) * z;
    res
}

fn evaluate_mapped_ppoly_at_epoch_query(
    bytes: &[u8],
    arc: &MmapClockArc,
    query: &ExactEpochQuery,
) -> Option<f64> {
    let node_count = arc.node_count();
    let last = node_count - 2;
    let first_order = query_minus_node_cmp(query, arc.x.get(bytes, 0), 0.0)?;
    let end_order = query_minus_node_cmp(query, arc.x.get(bytes, node_count - 1), 0.0)?;
    let interval = if first_order == core::cmp::Ordering::Less {
        0
    } else if end_order != core::cmp::Ordering::Less {
        last
    } else {
        let mut lo = 0usize;
        let mut hi = node_count - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if query_minus_node_cmp(query, arc.x.get(bytes, mid), 0.0)? != core::cmp::Ordering::Less
            {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let node_query = ExactEpoch::from_binary_j2000_seconds(arc.x.get(bytes, interval))?;
    let local_s = query.seconds_since_query(&node_query);
    let mut result = 0.0;
    let mut power = 1.0;
    result += arc.c3.get(bytes, interval) * power;
    power *= local_s;
    result += arc.c2.get(bytes, interval) * power;
    power *= local_s;
    result += arc.c1.get(bytes, interval) * power;
    power *= local_s;
    result += arc.c0.get(bytes, interval) * power;
    Some(result)
}

fn map_query_input(error: validate::FieldError) -> Error {
    Error::InvalidInput(format!("{} {}", error.field(), error.reason()))
}

fn read_satellite(
    record: &[u8],
) -> core::result::Result<GnssSatelliteId, PreciseInterpolantStoreError> {
    let system_tag = record[SAT_SYSTEM_OFFSET];
    let system = GnssSystem::from_letter(char::from(system_tag))
        .ok_or(PreciseInterpolantStoreError::UnsupportedSatelliteSystem { tag: system_tag })?;
    let prn = record[SAT_PRN_OFFSET];
    GnssSatelliteId::new(system, prn).map_err(|err| parse_error(err.to_string()))
}

fn time_scale_tag(scale: TimeScale) -> u8 {
    match scale {
        TimeScale::Utc => 1,
        TimeScale::Tai => 2,
        TimeScale::Tt => 3,
        TimeScale::Tcg => 4,
        TimeScale::Tdb => 5,
        TimeScale::Tcb => 6,
        TimeScale::Gpst => 7,
        TimeScale::Gst => 8,
        TimeScale::Bdt => 9,
        TimeScale::Glonasst => 10,
        TimeScale::Qzsst => 11,
    }
}

fn read_header_interpolation(
    bytes: &[u8],
) -> core::result::Result<Sp3InterpolationOptions, PreciseInterpolantStoreError> {
    let raw = read_array::<8>(bytes, HEADER_GAP_THRESHOLD_FACTOR_OFFSET)?;
    if raw == [0u8; 8] {
        return Ok(Sp3InterpolationOptions::default());
    }
    let factor = f64::from_le_bytes(raw);
    Sp3InterpolationOptions::new(factor).map_err(|_| {
        parse_error(format!(
            "header gap threshold factor {factor} must be finite and greater than 1.0"
        ))
    })
}

fn time_scale_from_tag(tag: u8) -> core::result::Result<TimeScale, PreciseInterpolantStoreError> {
    match tag {
        1 => Ok(TimeScale::Utc),
        2 => Ok(TimeScale::Tai),
        3 => Ok(TimeScale::Tt),
        4 => Ok(TimeScale::Tcg),
        5 => Ok(TimeScale::Tdb),
        6 => Ok(TimeScale::Tcb),
        7 => Ok(TimeScale::Gpst),
        8 => Ok(TimeScale::Gst),
        9 => Ok(TimeScale::Bdt),
        10 => Ok(TimeScale::Glonasst),
        11 => Ok(TimeScale::Qzsst),
        other => Err(PreciseInterpolantStoreError::UnsupportedTimeScale { tag: other }),
    }
}

fn require_offset(
    sat: GnssSatelliteId,
    field: &str,
    got: usize,
    expected: usize,
) -> core::result::Result<(), PreciseInterpolantStoreError> {
    if got == expected {
        Ok(())
    } else {
        Err(parse_error(format!(
            "satellite {sat} {field} offset must be {expected}, got {got}"
        )))
    }
}

fn parse_f64_array<'a>(
    bytes: &[u8],
    offset: usize,
    count: usize,
    sat: GnssSatelliteId,
    field: &'static str,
    backing: ArrayBacking<'a>,
) -> core::result::Result<F64Array<'a>, PreciseInterpolantStoreError> {
    checked_range(bytes, offset, count, 8, field, sat)?;
    let array = match backing {
        ArrayBacking::Borrowed(borrowed_bytes) => {
            F64Array::Borrowed(borrow_f64_slice(borrowed_bytes, offset, count, sat, field)?)
        }
        ArrayBacking::Offset => F64Array::Offset { offset, count },
    };
    for idx in 0..count {
        let value = array.get(bytes, idx);
        if !value.is_finite() {
            return Err(parse_error(format!(
                "satellite {sat} {field} value {idx} is not finite"
            )));
        }
    }
    Ok(array)
}

fn validate_strictly_increasing_f64_array(
    bytes: &[u8],
    values: &F64Array<'_>,
    sat: GnssSatelliteId,
    field: &str,
) -> core::result::Result<(), PreciseInterpolantStoreError> {
    for idx in 0..values.len().saturating_sub(1) {
        if values.get(bytes, idx + 1) <= values.get(bytes, idx) {
            return Err(parse_error(format!(
                "satellite {sat} {field} values are not strictly increasing"
            )));
        }
    }
    Ok(())
}

fn borrow_f64_slice<'a>(
    bytes: &'a [u8],
    offset: usize,
    count: usize,
    sat: GnssSatelliteId,
    field: &'static str,
) -> core::result::Result<&'a [f64], PreciseInterpolantStoreError> {
    let len = count
        .checked_mul(8)
        .ok_or_else(|| parse_error("byte range length overflows usize"))?;
    let end = offset
        .checked_add(len)
        .ok_or_else(|| parse_error("byte range end overflows usize"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| out_of_bounds(field, Some(sat), offset, len, bytes))?;
    if !cfg!(target_endian = "little") {
        return Err(parse_error(
            "zero-copy precise interpolant f64 arrays require a little-endian target",
        ));
    }
    if !(slice.as_ptr() as usize).is_multiple_of(mem::align_of::<f64>()) {
        return Err(parse_error(format!(
            "satellite {sat} {field} bytes are not aligned for zero-copy f64 access"
        )));
    }
    // SAFETY: f64 accepts every bit pattern, the byte range length was checked
    // above, and callers only reach this after the address-alignment check.
    let (prefix, values, suffix) = unsafe { slice.align_to::<f64>() };
    if !prefix.is_empty() || !suffix.is_empty() || values.len() != count {
        return Err(parse_error(format!(
            "satellite {sat} {field} bytes cannot be borrowed as f64 values"
        )));
    }
    Ok(values)
}

fn checked_range(
    bytes: &[u8],
    offset: usize,
    count: usize,
    item_len: usize,
    region: &'static str,
    sat: GnssSatelliteId,
) -> core::result::Result<(), PreciseInterpolantStoreError> {
    let len = count
        .checked_mul(item_len)
        .ok_or_else(|| parse_error("byte range length overflows usize"))?;
    checked_slice(bytes, offset, len, region, Some(sat)).map(|_| ())
}

/// The `len` bytes at `offset`, or the region named as out of bounds.
fn checked_slice<'b>(
    bytes: &'b [u8],
    offset: usize,
    len: usize,
    region: &'static str,
    sat: Option<GnssSatelliteId>,
) -> core::result::Result<&'b [u8], PreciseInterpolantStoreError> {
    offset
        .checked_add(len)
        .and_then(|end| bytes.get(offset..end))
        .ok_or_else(|| out_of_bounds(region, sat, offset, len, bytes))
}

fn out_of_bounds(
    region: &'static str,
    sat: Option<GnssSatelliteId>,
    offset: usize,
    len: usize,
    bytes: &[u8],
) -> PreciseInterpolantStoreError {
    PreciseInterpolantStoreError::RangeOutOfBounds {
        region,
        sat,
        offset: offset as u64,
        len: len as u64,
        available: bytes.len() as u64,
    }
}

fn add_len(
    cursor: usize,
    count: usize,
    item_len: usize,
) -> core::result::Result<usize, PreciseInterpolantStoreError> {
    let len = count
        .checked_mul(item_len)
        .ok_or_else(|| parse_error("byte count overflows usize"))?;
    cursor
        .checked_add(len)
        .ok_or_else(|| parse_error("byte cursor overflows usize"))
}

fn align_up(
    value: usize,
    alignment: usize,
) -> core::result::Result<usize, PreciseInterpolantStoreError> {
    let rem = value % alignment;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - rem)
            .ok_or_else(|| parse_error("aligned offset overflows usize"))
    }
}

fn ensure_zero(
    bytes: &[u8],
    start: usize,
    end: usize,
    context: &'static str,
) -> core::result::Result<(), PreciseInterpolantStoreError> {
    if start > end {
        return Err(parse_error(format!(
            "{context} range ends before it starts"
        )));
    }
    if end > bytes.len() {
        return Err(out_of_bounds(context, None, start, end - start, bytes));
    }
    if bytes[start..end].iter().any(|&byte| byte != 0) {
        return Err(parse_error(format!("{context} must be zero-filled")));
    }
    Ok(())
}

fn parse_error(reason: impl Into<String>) -> PreciseInterpolantStoreError {
    PreciseInterpolantStoreError::Parse {
        reason: reason.into(),
    }
}

fn artifact_checksum64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for (idx, byte) in bytes.iter().enumerate() {
        let value = if (HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 8).contains(&idx) {
            0
        } else {
            *byte
        };
        hash = (hash ^ u64::from(value)).wrapping_mul(FNV_PRIME);
    }
    hash
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(FNV_PRIME)
    })
}

// invariant: callers pass ranges validated by the mapped-store parser.
#[allow(clippy::expect_used)]
fn mapped_f64(bytes: &[u8], offset: usize, idx: usize) -> f64 {
    let start = offset + idx * 8;
    f64::from_le_bytes(
        bytes[start..start + 8]
            .try_into()
            .expect("validated f64 range"),
    )
}

fn read_u16(
    bytes: &[u8],
    offset: usize,
) -> core::result::Result<u16, PreciseInterpolantStoreError> {
    Ok(u16::from_le_bytes(read_array(bytes, offset)?))
}

fn read_u32(
    bytes: &[u8],
    offset: usize,
) -> core::result::Result<u32, PreciseInterpolantStoreError> {
    Ok(u32::from_le_bytes(read_array(bytes, offset)?))
}

/// A `u64` offset or length as a `usize`, refused where this target's
/// address width cannot hold it rather than truncated onto another value.
fn read_usize(
    bytes: &[u8],
    offset: usize,
) -> core::result::Result<usize, PreciseInterpolantStoreError> {
    let value = read_u64(bytes, offset)?;
    usize::try_from(value).map_err(|_| {
        parse_error(format!(
            "offset or length {value} does not fit this target's address width"
        ))
    })
}

fn read_i64(
    bytes: &[u8],
    offset: usize,
) -> core::result::Result<i64, PreciseInterpolantStoreError> {
    Ok(i64::from_le_bytes(read_array(bytes, offset)?))
}

fn read_u64(
    bytes: &[u8],
    offset: usize,
) -> core::result::Result<u64, PreciseInterpolantStoreError> {
    Ok(u64::from_le_bytes(read_array(bytes, offset)?))
}

fn read_f64(
    bytes: &[u8],
    offset: usize,
) -> core::result::Result<f64, PreciseInterpolantStoreError> {
    Ok(f64::from_le_bytes(read_array(bytes, offset)?))
}

fn parse_accuracy_values(
    bytes: &[u8],
    offset: usize,
    count: usize,
    sat: GnssSatelliteId,
    region: &'static str,
) -> core::result::Result<Vec<Sp3AccuracyValue>, PreciseInterpolantStoreError> {
    checked_range(bytes, offset, count, ACCURACY_VALUE_RECORD_LEN, region, sat)?;
    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let record_offset = offset + index * ACCURACY_VALUE_RECORD_LEN;
        let record = checked_slice(
            bytes,
            record_offset,
            ACCURACY_VALUE_RECORD_LEN,
            region,
            Some(sat),
        )?;
        ensure_zero(record, 1, 8, "accuracy reserved bytes")?;
        let raw_value = read_f64(record, 8)?;
        let value = match record[0] {
            0 if raw_value == 0.0 => Sp3AccuracyValue::Unknown,
            1 if raw_value.is_finite() && raw_value >= 0.0 => Sp3AccuracyValue::Known(raw_value),
            2 if raw_value == 0.0 => Sp3AccuracyValue::TooLarge,
            3 if raw_value == 0.0 => Sp3AccuracyValue::InvalidBase,
            4 if raw_value == 0.0 => Sp3AccuracyValue::Overflow,
            tag => {
                return Err(parse_error(format!(
                    "satellite {sat} {region} entry {index} has invalid tag/value {tag}/{raw_value}"
                )));
            }
        };
        values.push(value);
    }
    Ok(values)
}

fn read_array<const N: usize>(
    bytes: &[u8],
    offset: usize,
) -> core::result::Result<[u8; N], PreciseInterpolantStoreError> {
    let end = offset
        .checked_add(N)
        .ok_or_else(|| parse_error("numeric field offset overflows usize"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| parse_error("numeric field extends past record"))?;
    slice
        .try_into()
        .map_err(|_| parse_error("numeric field has wrong length"))
}

fn write_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn write_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_i64(bytes: &mut [u8], offset: usize, value: i64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn write_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn write_f64(bytes: &mut [u8], offset: usize, value: f64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn write_f64_slice(bytes: &mut [u8], offset: usize, values: &[f64]) {
    for (idx, value) in values.iter().enumerate() {
        write_f64(bytes, offset + idx * 8, *value);
    }
}

fn write_accuracy_values(
    bytes: &mut [u8],
    offset: usize,
    values: impl IntoIterator<Item = Sp3AccuracyValue>,
) {
    for (index, value) in values.into_iter().enumerate() {
        let record_offset = offset + index * ACCURACY_VALUE_RECORD_LEN;
        let (tag, value) = match value {
            Sp3AccuracyValue::Unknown => (0, 0.0),
            Sp3AccuracyValue::Known(value) => (1, value),
            Sp3AccuracyValue::TooLarge => (2, 0.0),
            Sp3AccuracyValue::InvalidBase => (3, 0.0),
            Sp3AccuracyValue::Overflow => (4, 0.0),
        };
        bytes[record_offset] = tag;
        write_f64(bytes, record_offset + 8, value);
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod accuracy_store_tests {
    use super::*;
    use crate::astro::time::model::{Instant, InstantRepr, JulianDateSplit, TimeScale};
    use crate::id::GnssSystem;
    use crate::sp3::{
        PreciseEphemerisAccuracySample, PreciseEphemerisSample, PreciseEphemerisSamples,
        Sp3AccuracyValue,
    };

    fn sample_epoch(seconds: f64) -> Instant {
        let julian =
            JulianDateSplit::new(2_451_545.0, seconds / 86_400.0).expect("valid test epoch");
        Instant {
            scale: TimeScale::Gpst,
            repr: InstantRepr::JulianDate(julian),
        }
    }

    fn satellite() -> GnssSatelliteId {
        GnssSatelliteId::new(GnssSystem::Gps, 5).expect("valid satellite")
    }

    fn accurate_source() -> PreciseEphemerisSamples {
        let sat = satellite();
        let samples: Vec<_> = (0..11)
            .map(|index| {
                let offset = f64::from(index);
                PreciseEphemerisSample::new(
                    sat,
                    sample_epoch(900.0 * offset),
                    [
                        20_000_000.0 + offset,
                        14_000_000.0 + offset,
                        21_000_000.0 + offset,
                    ],
                    Some(1.0e-6 * (1.0 + offset)),
                )
            })
            .collect();
        let accuracy: Vec<_> = samples
            .iter()
            .map(|sample| {
                PreciseEphemerisAccuracySample::new(
                    sample.sat,
                    sample.epoch,
                    [
                        Sp3AccuracyValue::Known(4.0),
                        Sp3AccuracyValue::Known(9.0),
                        Sp3AccuracyValue::Known(16.0),
                    ],
                    Sp3AccuracyValue::Known(25.0),
                )
            })
            .collect();
        PreciseEphemerisSamples::from_cubic_clock_samples_with_accuracy(samples, accuracy)
            .expect("aligned samples and accuracies")
    }

    fn accurate_store_bytes() -> Vec<u8> {
        let source = accurate_source();
        PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&source)
            .to_mmap_store_bytes()
            .expect("serialize store")
    }

    fn recompute_store_checksums(bytes: &mut [u8]) {
        let index_offset = read_usize(bytes, HEADER_INDEX_OFFSET_OFFSET).unwrap();
        let sat_count = read_u32(bytes, HEADER_SAT_COUNT_OFFSET).unwrap() as usize;
        for index in 0..sat_count {
            let record_offset = index_offset + index * SAT_INDEX_RECORD_LEN;
            let record = &bytes[record_offset..record_offset + SAT_INDEX_RECORD_LEN];
            let data_offset = read_usize(record, SAT_DATA_OFFSET_OFFSET).unwrap();
            let data_len = read_usize(record, SAT_DATA_LEN_OFFSET).unwrap();
            let checksum = fnv1a64(&bytes[data_offset..data_offset + data_len]);
            write_u64(bytes, record_offset + SAT_CHECKSUM_OFFSET, checksum);
        }
        write_u64(bytes, HEADER_CHECKSUM_OFFSET, 0);
        let checksum = artifact_checksum64(bytes);
        write_u64(bytes, HEADER_CHECKSUM_OFFSET, checksum);
    }

    fn assert_invalid_accuracy_record(
        mut bytes: Vec<u8>,
        record_offset: usize,
        tag: u8,
        value: f64,
        reserved_byte: Option<u8>,
        case_name: &str,
    ) {
        bytes[record_offset] = tag;
        if let Some(value) = reserved_byte {
            bytes[record_offset + 1] = value;
        }
        write_f64(&mut bytes, record_offset + 8, value);
        recompute_store_checksums(&mut bytes);

        match MmapPreciseEphemerisInterpolant::from_vec(bytes) {
            Err(PreciseInterpolantStoreError::Parse { reason }) if reason.contains("accuracy") => {}
            other => panic!("{case_name} should fail accuracy validation, got {other:?}"),
        }
    }

    fn legacy_v1_bytes(mut bytes: Vec<u8>) -> Vec<u8> {
        let record_start = STORE_HEADER_LEN;
        let record = &bytes[record_start..record_start + SAT_INDEX_RECORD_LEN];
        let position_count = read_u32(record, SAT_POS_COUNT_OFFSET).unwrap() as usize;
        let clock_count = read_u32(record, SAT_CLOCK_NODE_COUNT_OFFSET).unwrap() as usize;
        let arc_count = read_u32(record, SAT_CLOCK_ARC_COUNT_OFFSET).unwrap() as usize;
        let position_kz_offset = read_usize(record, SAT_POS_KZ_OFFSET_OFFSET).unwrap();
        let clock_node_offset = read_usize(record, SAT_CLOCK_NODE_OFFSET_OFFSET).unwrap();
        let clock_arc_offset = read_usize(record, SAT_CLOCK_ARC_OFFSET_OFFSET).unwrap();
        let accuracy_offset = position_kz_offset + position_count * 8;
        let removed_len = (position_count * 3 + clock_count) * ACCURACY_VALUE_RECORD_LEN;
        let accuracy_end = accuracy_offset + removed_len;
        let mut legacy = Vec::with_capacity(bytes.len() - removed_len);
        legacy.extend_from_slice(&bytes[..accuracy_offset]);
        legacy.extend_from_slice(&bytes[accuracy_end..]);

        write_u16(
            &mut legacy,
            HEADER_VERSION_OFFSET,
            STORE_VERSION_WITHOUT_ACCURACY,
        );
        let record = &mut legacy[record_start..record_start + SAT_INDEX_RECORD_LEN];
        write_u64(
            record,
            SAT_CLOCK_NODE_OFFSET_OFFSET,
            (clock_node_offset - removed_len) as u64,
        );
        write_u64(
            record,
            SAT_CLOCK_ARC_OFFSET_OFFSET,
            (clock_arc_offset - removed_len) as u64,
        );
        let data_len = read_u64(record, SAT_DATA_LEN_OFFSET).unwrap() as usize;
        write_u64(record, SAT_DATA_LEN_OFFSET, (data_len - removed_len) as u64);
        let shifted_arc_offset = clock_arc_offset - removed_len;
        for arc_index in 0..arc_count {
            let arc_start = shifted_arc_offset + arc_index * CLOCK_ARC_RECORD_LEN;
            let arc = &mut legacy[arc_start..arc_start + CLOCK_ARC_RECORD_LEN];
            for field_offset in [
                CLOCK_ARC_X_OFFSET_OFFSET,
                CLOCK_ARC_C0_OFFSET_OFFSET,
                CLOCK_ARC_C1_OFFSET_OFFSET,
                CLOCK_ARC_C2_OFFSET_OFFSET,
                CLOCK_ARC_C3_OFFSET_OFFSET,
            ] {
                let offset = read_u64(arc, field_offset).unwrap() as usize;
                write_u64(arc, field_offset, (offset - removed_len) as u64);
            }
        }
        let total_len = read_u64(&legacy, HEADER_TOTAL_LEN_OFFSET).unwrap() as usize;
        write_u64(
            &mut legacy,
            HEADER_TOTAL_LEN_OFFSET,
            (total_len - removed_len) as u64,
        );
        let data_offset = read_usize(&legacy, record_start + SAT_DATA_OFFSET_OFFSET).unwrap();
        let legacy_data_len =
            read_u64(&legacy, record_start + SAT_DATA_LEN_OFFSET).unwrap() as usize;
        let sat_checksum = fnv1a64(&legacy[data_offset..data_offset + legacy_data_len]);
        write_u64(
            &mut legacy[record_start..record_start + SAT_INDEX_RECORD_LEN],
            SAT_CHECKSUM_OFFSET,
            sat_checksum,
        );
        write_u64(&mut legacy, HEADER_CHECKSUM_OFFSET, 0);
        let checksum = artifact_checksum64(&legacy);
        write_u64(&mut legacy, HEADER_CHECKSUM_OFFSET, checksum);
        bytes.clear();
        legacy
    }

    fn oracle_number(value: &serde_json::Value) -> f64 {
        let hex = value.as_str().unwrap().trim_start_matches("0x");
        f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
    }

    #[test]
    fn sample_positions_and_legacy_stores_match_direct_rtklib_pephpos() {
        use serde_json::Value;

        let oracle: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/sp3/rtklib_sp3_node_oracle.json"
        ))
        .unwrap();
        let cases = &oracle["direct_sample_positions"];
        assert_eq!(cases["satellite"], "G01");
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let samples: Vec<_> = cases["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let whole = row["epoch_whole_j2000_s"].as_i64().unwrap();
                let epoch = Instant::from_nanos(TimeScale::Gpst, i128::from(whole) * 1_000_000_000);
                let position = [0, 1, 2].map(|axis| oracle_number(&row["position_m_bits"][axis]));
                PreciseEphemerisSample::new(sat, epoch, position, None)
            })
            .collect();
        // The oracle's queries reach 900 s past the nodes.
        let options = Sp3InterpolationOptions::default().with_extrapolate(true);
        let direct = PreciseEphemerisSamples::from_samples(samples.iter().copied())
            .unwrap()
            .with_interpolation_options(options);
        let cached = PreciseEphemerisInterpolant::from_samples(samples.iter().copied())
            .unwrap()
            .with_interpolation_options(options);
        let accuracy = samples.iter().map(|sample| {
            PreciseEphemerisAccuracySample::new(
                sat,
                sample.epoch,
                [Sp3AccuracyValue::Unknown; 3],
                Sp3AccuracyValue::Unknown,
            )
        });
        let cached_with_accuracy = PreciseEphemerisInterpolant::from_samples_with_accuracy(
            samples.iter().copied(),
            accuracy,
        )
        .unwrap()
        .with_interpolation_options(options);
        let cubic =
            PreciseEphemerisSamples::from_cubic_clock_samples(samples.iter().copied()).unwrap();
        let bytes = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic)
            .to_mmap_store_bytes()
            .unwrap();
        let version_two = MmapPreciseEphemerisInterpolant::from_vec(bytes.clone())
            .unwrap()
            .with_extrapolate(true);
        let version_one = MmapPreciseEphemerisInterpolant::from_vec(legacy_v1_bytes(bytes))
            .unwrap()
            .with_extrapolate(true);
        let state_bits = |state: Sp3State| state.position.as_array().map(f64::to_bits);
        let rows = cases["queries"].as_array().unwrap();
        assert_eq!(rows.len(), 15);
        assert!(rows
            .iter()
            .any(|row| row["position_m_bits"] != row["stored_position_m_bits"]));
        for row in rows {
            let whole = row["epoch_whole_j2000_s"].as_i64().unwrap();
            let fraction = oracle_number(&row["epoch_fraction_s_bits"]);
            let query = ExactEpoch::new(whole, 0)
                .unwrap()
                .query()
                .checked_add_binary_seconds(fraction)
                .unwrap();
            let instant = Instant::from_nanos(
                TimeScale::Gpst,
                i128::from(whole) * 1_000_000_000 + (fraction * 1.0e9).round() as i128,
            );
            let scalar = whole as f64 + fraction;
            let states = [
                ("sample Instant", direct.position(sat, instant)),
                ("cached exact", cached.position_at_epoch_query(sat, &query)),
                ("cached Instant", cached.position(sat, instant)),
                (
                    "cached with accuracy",
                    cached_with_accuracy.position_at_epoch_query(sat, &query),
                ),
                ("V1 exact", version_one.position_at_epoch_query(sat, &query)),
                ("V2 exact", version_two.position_at_epoch_query(sat, &query)),
                ("V1 Instant", version_one.position(sat, instant)),
                ("V2 Instant", version_two.position(sat, instant)),
            ];
            let scalar_states = (scalar - whole as f64 == fraction).then(|| {
                [
                    (
                        "sample scalar",
                        direct.position_at_j2000_seconds(sat, scalar),
                    ),
                    (
                        "cached scalar",
                        cached.position_at_j2000_seconds(sat, scalar),
                    ),
                    (
                        "V1 scalar",
                        version_one.position_at_j2000_seconds(sat, scalar),
                    ),
                    (
                        "V2 scalar",
                        version_two.position_at_j2000_seconds(sat, scalar),
                    ),
                ]
            });
            for (source, state) in states
                .into_iter()
                .chain(scalar_states.into_iter().flatten())
            {
                if row["status"] == 0 {
                    assert_eq!(state, Err(Error::EpochOutOfRange), "{source} {row}");
                    continue;
                }
                let field = if source.starts_with('V') {
                    "stored_position_m_bits"
                } else {
                    "position_m_bits"
                };
                let expected = [0, 1, 2].map(|axis| oracle_number(&row[field][axis]).to_bits());
                assert_eq!(state.map(state_bits), Ok(expected), "{source} {row}");
            }
        }
    }

    #[test]
    fn sample_and_legacy_store_variances_match_direct_rtklib_peph2pos() {
        use crate::spp::EphemerisSource;
        use serde_json::Value;

        let oracle: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/sp3/rtklib_sp3_node_oracle.json"
        ))
        .unwrap();
        let cases = &oracle["direct_sample_variances"];
        assert_eq!(cases["satellite"], "G01");
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let optional = |value: &Value| (!value.is_null()).then(|| oracle_number(value));
        let accuracy = |value: &Value| {
            optional(value).map_or(Sp3AccuracyValue::Unknown, Sp3AccuracyValue::Known)
        };
        let store = |interpolant: &PreciseEphemerisInterpolant| {
            MmapPreciseEphemerisInterpolant::from_vec(interpolant.to_mmap_store_bytes().unwrap())
                .unwrap()
        };
        let legacy = |interpolant: &PreciseEphemerisInterpolant| {
            MmapPreciseEphemerisInterpolant::from_vec(legacy_v1_bytes(
                interpolant.to_mmap_store_bytes().unwrap(),
            ))
            .unwrap()
        };
        let series = cases["series"].as_array().unwrap();
        let names: Vec<_> = series
            .iter()
            .map(|case| case["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "clocks",
                "clock_gaps_with_accuracy",
                "clock_gaps",
                "no_clocks",
                "zero_position"
            ]
        );
        for case in series {
            let name = case["name"].as_str().unwrap();
            let nodes = case["nodes"].as_array().unwrap();
            let samples: Vec<_> = nodes
                .iter()
                .map(|row| {
                    let whole = row["epoch_whole_j2000_s"].as_i64().unwrap();
                    let epoch =
                        Instant::from_nanos(TimeScale::Gpst, i128::from(whole) * 1_000_000_000);
                    let position =
                        [0, 1, 2].map(|axis| oracle_number(&row["position_m_bits"][axis]));
                    PreciseEphemerisSample::new(
                        sat,
                        epoch,
                        position,
                        optional(&row["clock_s_bits"]),
                    )
                })
                .collect();
            let sidecars: Vec<_> = nodes
                .iter()
                .zip(&samples)
                .map(|(row, sample)| {
                    PreciseEphemerisAccuracySample::new(
                        sat,
                        sample.epoch,
                        [0, 1, 2].map(|axis| accuracy(&row["position_variance_m2_bits"][axis])),
                        accuracy(&row["clock_variance_m2_bits"]),
                    )
                })
                .collect();
            let with_accuracy = PreciseEphemerisSamples::from_cubic_clock_samples_with_accuracy(
                samples.iter().copied(),
                sidecars.iter().copied(),
            )
            .unwrap();
            let mut handles = vec![(
                "cubic clocks with accuracy".to_string(),
                PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&with_accuracy),
            )];
            let mut stores = Vec::new();
            if case["accuracy"] == false {
                let source =
                    PreciseEphemerisSamples::from_cubic_clock_samples(samples.iter().copied())
                        .unwrap();
                let plain = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&source);
                // A version 1 store has no accuracy records, whatever the
                // interpolant it was written from held.
                let known = PreciseEphemerisSamples::from_cubic_clock_samples_with_accuracy(
                    samples.iter().copied(),
                    samples.iter().map(|sample| {
                        PreciseEphemerisAccuracySample::new(
                            sat,
                            sample.epoch,
                            [Sp3AccuracyValue::Known(4.0); 3],
                            Sp3AccuracyValue::Known(9.0),
                        )
                    }),
                )
                .unwrap();
                stores.push(("V1 from_samples".to_string(), legacy(&plain)));
                stores.push((
                    "V1 with accuracy".to_string(),
                    legacy(&PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&known)),
                ));
                handles.push(("cubic clocks".to_string(), plain));
            }
            stores.extend(
                handles
                    .iter()
                    .map(|(label, handle)| (format!("V2 {label}"), store(handle))),
            );
            if name != "zero_position" {
                let linear = PreciseEphemerisInterpolant::from_samples_with_accuracy(
                    samples.iter().copied(),
                    sidecars.iter().copied(),
                )
                .unwrap();
                stores.push(("V3 linear clocks".to_string(), store(&linear)));
                handles.push(("linear clocks".to_string(), linear));
            }
            // The oracle's queries reach past the nodes.
            for (_, handle) in &mut handles {
                let options = handle.interpolation_options().with_extrapolate(true);
                *handle = handle.clone().with_interpolation_options(options);
            }
            let stores: Vec<_> = stores
                .into_iter()
                .map(|(label, store)| (label, store.with_extrapolate(true)))
                .collect();
            let sources: Vec<(&str, &dyn EphemerisSource)> = handles
                .iter()
                .map(|(label, handle)| (label.as_str(), handle as &dyn EphemerisSource))
                .chain(
                    stores
                        .iter()
                        .map(|(label, store)| (label.as_str(), store as &dyn EphemerisSource)),
                )
                .collect();
            let rows = case["queries"].as_array().unwrap();
            assert_eq!(rows.len(), 35, "{name}");
            for row in rows {
                let whole = row["epoch_whole_j2000_s"].as_i64().unwrap();
                let fraction = oracle_number(&row["epoch_fraction_s_bits"]);
                let query = ExactEpoch::new(whole, 0)
                    .unwrap()
                    .query()
                    .checked_add_binary_seconds(fraction)
                    .unwrap();
                let scalar = whole as f64 + fraction;
                // The variance is defined exactly where a position is served.
                // Versions 1 and 2 store kilometres, so their served positions
                // are pinned by the direct sample position test.
                for (label, handle) in &handles {
                    let position = handle.position_at_epoch_query(sat, &query);
                    if row["pephpos_status"] == 0 {
                        assert!(
                            matches!(
                                position,
                                Err(Error::EpochOutOfRange | Error::UnknownSatellite(_))
                            ),
                            "{label} {name} {row} {position:?}"
                        );
                    } else {
                        let expected = [0, 1, 2]
                            .map(|axis| oracle_number(&row["position_m_bits"][axis]).to_bits());
                        assert_eq!(
                            position.map(|state| state.position.as_array().map(f64::to_bits)),
                            Ok(expected),
                            "{label} {name} {row}"
                        );
                    }
                }
                for (label, store) in &stores {
                    let position = store.position_at_epoch_query(sat, &query);
                    assert_eq!(
                        position.is_ok(),
                        row["pephpos_status"] == 1,
                        "{label} {name} {row} {position:?}"
                    );
                }
                // `vare + varc` where `pephpos` returns a state, which is the
                // `var` `peph2pos` returns wherever it returns one; zero where
                // `pephpos` serves nothing.
                let expected = if row["pephpos_status"] == 0 {
                    assert_eq!(row["peph2pos_status"], 0, "{name} {row}");
                    0.0
                } else {
                    let variance =
                        oracle_number(&row["vare_m2_bits"]) + oracle_number(&row["varc_m2_bits"]);
                    if row["peph2pos_status"] == 1 {
                        assert_eq!(
                            variance.to_bits(),
                            oracle_number(&row["var_m2_bits"]).to_bits(),
                            "{name} {row}"
                        );
                    }
                    variance
                };
                for (label, source) in &sources {
                    assert_eq!(
                        source
                            .ephemeris_variance_at_epoch_query(sat, &query, &query)
                            .to_bits(),
                        expected.to_bits(),
                        "{label} {name} {row}"
                    );
                    if scalar - whole as f64 == fraction {
                        assert_eq!(
                            source.ephemeris_variance_m2(sat, scalar, scalar).to_bits(),
                            expected.to_bits(),
                            "{label} scalar {name} {row}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn version_two_preserves_accuracy_and_version_one_reads_as_unknown() {
        let source = accurate_source();
        let interpolant = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&source);
        let bytes = accurate_store_bytes();
        let current =
            MmapPreciseEphemerisInterpolant::from_vec(bytes.clone()).expect("read v2 store");
        let query = ExactEpoch::from_binary_j2000_seconds(0.0).expect("representable query");
        let selection_epoch = ExactEpoch::from_binary_j2000_seconds(450.0).unwrap();
        let expected = crate::spp::EphemerisSource::ephemeris_variance_at_epoch_query(
            &interpolant,
            satellite(),
            &query,
            &query,
        );
        assert!(expected.is_finite() && expected > 0.0);
        assert_eq!(
            current
                .accuracy_variance_at_epoch_query(satellite(), &query)
                .to_bits(),
            expected.to_bits()
        );
        for selection in [&query, &selection_epoch] {
            for variance in [
                crate::spp::EphemerisSource::ephemeris_variance_at_epoch_query(
                    &interpolant,
                    satellite(),
                    &query,
                    selection,
                ),
                crate::spp::EphemerisSource::ephemeris_variance_at_epoch_query(
                    &current,
                    satellite(),
                    &query,
                    selection,
                ),
            ] {
                assert_eq!(variance.to_bits(), expected.to_bits());
            }
        }

        // Unknown accuracy has zero deviations, and at a node no growth.
        let legacy_bytes = legacy_v1_bytes(bytes);
        let legacy =
            MmapPreciseEphemerisInterpolant::from_vec(legacy_bytes).expect("read legacy v1 store");
        assert_eq!(
            legacy.accuracy_variance_at_epoch_query(satellite(), &query),
            0.0
        );
    }

    #[test]
    fn version_two_rejects_malformed_accuracy_records_after_checksum_validation() {
        let bytes = accurate_store_bytes();
        let index_offset = read_usize(&bytes, HEADER_INDEX_OFFSET_OFFSET).unwrap();
        let record = &bytes[index_offset..index_offset + SAT_INDEX_RECORD_LEN];
        let position_count = read_u32(record, SAT_POS_COUNT_OFFSET).unwrap() as usize;
        let position_kz_offset = read_usize(record, SAT_POS_KZ_OFFSET_OFFSET).unwrap();
        let first_accuracy_record = position_kz_offset + position_count * 8;

        for (case_name, tag, value, reserved_byte) in [
            ("invalid tag", u8::MAX, 0.0, None),
            ("known NaN", 1, f64::NAN, None),
            ("negative known value", 1, -1.0, None),
            ("nonzero reserved byte", 1, 4.0, Some(1)),
            ("unknown value payload", 0, 1.0, None),
            ("too-large value payload", 2, 1.0, None),
        ] {
            assert_invalid_accuracy_record(
                bytes.clone(),
                first_accuracy_record,
                tag,
                value,
                reserved_byte,
                case_name,
            );
        }
    }
}

/// A store carrying the clock coefficients a sidereon-core 4.3.0 writer
/// computed reads SciPy's `CubicSpline` clocks.
///
/// The fixture's `three_node_arc` and `four_node_arc` product cases give the
/// clock series of G01 and G02. Each series is fitted, and the arcs whose fit
/// differs from 4.3.0's (an arc of three nodes, an arc of four or more whose
/// last two intervals differ) are given 4.3.0's coefficients before the store
/// is written, as a 4.3.0 store holds them. Those coefficients are inputs;
/// the expected clocks are SciPy's, from the fixture.
#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod clock_refit_store_tests {
    use super::*;
    use crate::id::GnssSystem;
    use crate::sp3::interp::PreciseSatSeries;
    use crate::sp3::interpolant::FittedPreciseSatSeries;
    use crate::sp3::{PreciseEphemerisSample, PreciseEphemerisSamples};
    use serde_json::Value;

    const SCIPY_CLOCK_SPLINE: &str =
        include_str!("../../tests/fixtures/sp3/scipy_clock_spline_endpoints.json");

    /// Coefficients `c0`, `c1`, `c2` and `c3`, one value per interval as
    /// IEEE-754 bits, that the sidereon-core 4.3.0 store writer computed for
    /// the named case's clock arc: G01 is `three_node_arc`, G02 `four_node_arc`.
    const STORE_430_ARCS: [(&str, usize, [&[u64]; 4]); 3] = [
        (
            "three_node_arc",
            1,
            [
                &[0x0000000000000000, 0x0000000000000000],
                &[0x3d9049ffe9fe26af, 0x3d9049ffe9fe26af],
                &[0x3ef220a70af5f92d, 0x3ef222712c338e39],
                &[0x4061029c38b04ab6, 0x4061031bb4916ca4],
            ],
        ),
        (
            "four_node_arc",
            1,
            [
                &[0x3d7dbc7e13f1ca83, 0x3d7dbc7e13f1ca83, 0xbd8c39fecc15db01],
                &[0xbe3395ed9bab22b4, 0x3d9049ffe9fe2600, 0x3e339e129ba021c0],
                &[0x3ef4ffb60f02bc71, 0x3ef0b2e9aa2d2c97, 0x3ef5034a517de689],
                &[0x4061029c38b04ab6, 0x4061031bb4916ca4, 0x4061039b3d07c84b],
            ],
        ),
        (
            "four_node_arc",
            2,
            [
                &[0x0000000000000000, 0x0000000000000000],
                &[0x3d9049ffe9587654, 0x3d9049ffe9587654],
                &[0x3ef22999b129a2b4, 0x3ef22b63d267258c],
                &[0x405d0a44aa53fc01, 0x405d0b441fea8113],
            ],
        ),
    ];

    fn indices(value: &Value) -> Vec<usize> {
        value
            .as_array()
            .expect("index list")
            .iter()
            .map(|index| index.as_u64().expect("index") as usize)
            .collect()
    }

    fn hex_bits(value: &Value) -> u64 {
        let digits = value
            .as_str()
            .and_then(|text| text.strip_prefix("0x"))
            .expect("hexadecimal bits");
        u64::from_str_radix(digits, 16).expect("bits")
    }

    fn case<'a>(doc: &'a Value, name: &str) -> &'a Value {
        doc["cases"]
            .as_array()
            .expect("product cases")
            .iter()
            .find(|case| case["name"] == name)
            .unwrap_or_else(|| panic!("fixture case {name}"))
    }

    fn satellite(name: &str) -> GnssSatelliteId {
        let prn = match name {
            "three_node_arc" => 1,
            "four_node_arc" => 2,
            other => panic!("no satellite for {other}"),
        };
        GnssSatelliteId::new(GnssSystem::Gps, prn).expect("GPS satellite")
    }

    /// The case's nodes as the SP3 reader gathers them: a position at every
    /// epoch and a clock, in microseconds as printed, at every epoch but the
    /// gaps, flagged at the clock events.
    fn case_series(case: &Value) -> PreciseSatSeries {
        let interval_s = case["interval_s"].as_f64().expect("interval");
        let epochs = case["epochs"].as_u64().expect("epoch count") as usize;
        let gaps = indices(&case["gaps"]);
        let events = indices(&case["events"]);
        let arc_start = indices(&case["arc_epochs"])[0];
        let first_s =
            case["arc_x_j2000_s"][0].as_f64().expect("arc start") - arc_start as f64 * interval_s;
        let clocks = case["clock_us"].as_array().expect("clock values");
        let mut series = PreciseSatSeries::new();
        for epoch in 0..epochs {
            let x = first_s + epoch as f64 * interval_s;
            let angle = epoch as f64 * 0.13;
            series.x.push(x);
            series.positions_m.push([
                26_560_000.0 * libm::cos(angle),
                15_936_000.0 * libm::sin(angle),
                21_248_000.0 * libm::sin(angle),
            ]);
            series
                .position_variance_m2
                .push([Sp3AccuracyValue::Unknown; 3]);
            if !gaps.contains(&epoch) {
                let clock_us: f64 = clocks[epoch]
                    .as_str()
                    .expect("clock text")
                    .parse()
                    .expect("clock value");
                series.clk.push((x, clock_us, events.contains(&epoch)));
                series.clock_variance_m2.push(Sp3AccuracyValue::Unknown);
            }
        }
        series
    }

    /// An interpolant over G01 and G02 whose clock arcs are the current fit,
    /// with 4.3.0's coefficients in place of the changed arcs when `with_430`.
    fn interpolant(doc: &Value, with_430: bool) -> PreciseEphemerisInterpolant {
        let names = ["three_node_arc", "four_node_arc"];
        // Two placeholder samples per satellite fix the time scale and the
        // satellite set; the nodes are replaced below.
        let seed = names.into_iter().flat_map(|name| {
            [0, 900_000_000_000].map(|nanos| {
                let epoch = Instant {
                    scale: TimeScale::Gpst,
                    repr: crate::astro::time::model::InstantRepr::Nanos(nanos),
                };
                PreciseEphemerisSample::new(
                    satellite(name),
                    epoch,
                    [2.0e7, 1.4e7, 2.1e7],
                    Some(0.0),
                )
            })
        });
        let samples =
            PreciseEphemerisSamples::from_cubic_clock_samples(seed).expect("seed samples");
        let mut interpolant = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
        for name in names {
            let mut fitted = FittedPreciseSatSeries::new(case_series(case(doc, name)));
            if with_430 {
                for (case_name, arc_index, coefficients) in STORE_430_ARCS {
                    if case_name != name {
                        continue;
                    }
                    let arc = &mut fitted.clock_arcs[arc_index];
                    let [c0, c1, c2, c3]: [Vec<f64>; 4] =
                        coefficients.map(|bits| bits.iter().copied().map(f64::from_bits).collect());
                    assert_eq!(arc.x.len(), c0.len() + 1, "{name} arc {arc_index}");
                    (arc.c0, arc.c1, arc.c2, arc.c3) = (c0, c1, c2, c3);
                }
            }
            match &mut interpolant.backing {
                InterpolantBacking::Samples(nodes) => {
                    nodes.insert(satellite(name), fitted);
                }
                InterpolantBacking::Product(_) => panic!("expected sample-backed interpolant"),
            }
        }
        interpolant
    }

    fn scipy_queries(doc: &Value, name: &str) -> Vec<(f64, u64)> {
        case(doc, name)["queries"]
            .as_array()
            .expect("queries")
            .iter()
            .map(|query| {
                let t = query["t_j2000_s"].as_f64().expect("query seconds");
                let clock_s = f64::from_bits(hex_bits(&query["clock_us_bits"])) * US_TO_S;
                (t, clock_s.to_bits())
            })
            .collect()
    }

    fn refit_arcs(reader: &MmapPreciseEphemerisInterpolant<'_>) -> Vec<(GnssSatelliteId, usize)> {
        let mut refit = Vec::new();
        let MmapBacking::Samples(series_map) = &reader.backing else {
            panic!("expected sample-backed store");
        };
        for (&sat, series) in series_map {
            for (arc_index, arc) in series.clock_arcs.iter().enumerate() {
                let owned = [&arc.c0, &arc.c1, &arc.c2, &arc.c3]
                    .map(|values| matches!(values, F64Array::Owned(_)));
                assert!(
                    owned.iter().all(|&o| o == owned[0]),
                    "{sat} arc {arc_index}"
                );
                if owned[0] {
                    refit.push((sat, arc_index));
                }
            }
        }
        refit
    }

    #[test]
    fn a_store_with_430_clock_coefficients_reads_scipy_clocks() {
        let doc: Value = serde_json::from_str(SCIPY_CLOCK_SPLINE).expect("fixture");
        let planted = interpolant(&doc, true);
        let current = interpolant(&doc, false)
            .with_interpolation_options(Sp3InterpolationOptions::default().with_extrapolate(true));
        let names = ["three_node_arc", "four_node_arc"];

        // The planted coefficients are 4.3.0's clocks, not SciPy's.
        for name in names {
            let differs = scipy_queries(&doc, name).iter().any(|&(t, expected)| {
                let clock = planted
                    .position_at_j2000_seconds(satellite(name), t)
                    .expect("planted state")
                    .clock_s
                    .expect("planted clock");
                clock.to_bits() != expected
            });
            assert!(differs, "{name}: 4.3.0 coefficients give SciPy's clocks");
        }

        let bytes = planted.to_mmap_store_bytes().expect("write store");
        let path = std::env::temp_dir().join(format!(
            "sidereon-clock-refit-{}-{:?}.spi",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::write(&path, &bytes).expect("write store file");
        let readers = [
            (
                "from_bytes",
                MmapPreciseEphemerisInterpolant::from_bytes(&bytes).expect("borrowed open"),
            ),
            (
                "from_vec",
                MmapPreciseEphemerisInterpolant::from_vec(bytes.clone()).expect("owned open"),
            ),
            (
                "from_vec_attested",
                MmapPreciseEphemerisInterpolant::from_vec_attested(
                    bytes.clone(),
                    precise_interpolant_store_checksum64(&bytes),
                )
                .expect("attested open"),
            ),
            (
                "from_path",
                MmapPreciseEphemerisInterpolant::from_path(&path).expect("path open"),
            ),
        ]
        .map(|(open, reader)| (open, reader.with_extrapolate(true)));
        fs::remove_file(&path).expect("remove store file");

        let g01 = satellite("three_node_arc");
        let g02 = satellite("four_node_arc");
        for (open, reader) in &readers {
            for name in names {
                let sat = satellite(name);
                for (t, expected) in scipy_queries(&doc, name) {
                    let scalar = reader.position_at_j2000_seconds(sat, t).expect("state");
                    assert_eq!(
                        scalar.clock_s.expect("clock").to_bits(),
                        expected,
                        "{open} {name} {t}"
                    );
                    let query = ExactEpoch::from_binary_j2000_seconds(t).expect("exact query");
                    let exact = reader.position_at_epoch_query(sat, &query).expect("state");
                    assert_eq!(
                        exact.clock_s.expect("clock").to_bits(),
                        expected,
                        "{open} {name} {t} exact query"
                    );
                }
                // Every clock, on kept and refit arcs alike, is the current fit's.
                let InterpolantBacking::Samples(current_nodes) = &current.backing else {
                    panic!("expected sample-backed interpolant");
                };
                let nodes = &current_nodes[&sat].series.x;
                for &t in nodes {
                    for offset in [0.0, 300.0] {
                        let mapped = reader
                            .position_at_j2000_seconds(sat, t + offset)
                            .expect("state");
                        let fitted = current
                            .position_at_j2000_seconds(sat, t + offset)
                            .expect("state");
                        assert_eq!(
                            mapped.clock_s.map(f64::to_bits),
                            fitted.clock_s.map(f64::to_bits),
                            "{open} {name} {}",
                            t + offset
                        );
                    }
                }
            }
            // Only the changed arcs are refit; the rest keep their stored
            // coefficients.
            assert_eq!(
                refit_arcs(reader),
                vec![(g01, 1), (g02, 1), (g02, 2)],
                "{open}"
            );
        }
    }
}
