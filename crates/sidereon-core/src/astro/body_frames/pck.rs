//! NAIF binary Planetary Constants Kernel (DAF/PCK) reader.
//!
//! Reads NAIF binary PCK files (`.bpc`, DAF shape `ND = 2, NI = 5`) directly
//! from an in-memory byte slice or file path, supporting all three binary PCK
//! segment types defined in the NAIF SPICE PCK specification:
//!
//! - **Type 2**: Chebyshev polynomials for the three Euler angles (`phi`,
//!   `delta`, `W`) with derivatives obtained analytically via `CHBINT` (used
//!   by `moon_pa_de440_200625.bpc`, `moon_pa_de421_1900-2050.bpc`, and
//!   `earth_latest_high_prec.bpc`).
//! - **Type 3**: SPICE generic segments storing six Chebyshev polynomials for
//!   `RA`, `Dec`, `W` (degrees) and angular velocity components (deg/s),
//!   evaluated via `CHBVAL` and `PCKE03`.
//! - **Type 20**: Chebyshev polynomials for the time derivatives of the three
//!   Euler angles plus midpoint angles, integrated via `CHBIGR` and `PCKE20`.
//!
//! Segment selection across one or multiple kernels follows CSPICE `PCKSFS`
//! precedence (last-loaded kernel first, last segment within a kernel first).
//! Segments whose base frame is any NAIF built-in inertial frame `1..=21`
//! (such as `ECLIPJ2000` = 17 in Earth ITRF93 binary PCKs) are automatically
//! rotated to ICRF/J2000 (or a requested inertial frame) via
//! [`crate::astro::spk::inertial_frame_rotation`].
//!
//! # Example
//!
//! ```
//! use sidereon_core::astro::body_frames::pck::BinaryPck;
//!
//! // Build a minimal one-record Type 2 binary PCK in memory.
//! const RECORD_BYTES: usize = 1024;
//! const DATA_START: usize = 385; // record 4, word 1
//! const RSIZE: usize = 5;        // mid, radius, 1 coeff each for phi, delta, w
//! const DATA_END: usize = DATA_START + RSIZE + 4 - 1;
//!
//! let mut bytes = vec![0u8; 4 * RECORD_BYTES];
//! bytes[0..8].copy_from_slice(b"DAF/PCK ");
//! bytes[8..12].copy_from_slice(&2i32.to_le_bytes());
//! bytes[12..16].copy_from_slice(&5i32.to_le_bytes());
//! bytes[16..76].fill(b' ');
//! bytes[16..24].copy_from_slice(b"DOC PCK ");
//! bytes[76..80].copy_from_slice(&2i32.to_le_bytes());
//! bytes[80..84].copy_from_slice(&2i32.to_le_bytes());
//! bytes[84..88].copy_from_slice(&((DATA_END + 1) as i32).to_le_bytes());
//! bytes[88..96].copy_from_slice(b"LTL-IEEE");
//!
//! // Summary record (record 2) and name record (record 3).
//! let sum = RECORD_BYTES;
//! bytes[sum + 16..sum + 24].copy_from_slice(&1.0f64.to_le_bytes());
//! bytes[sum + 24..sum + 32].copy_from_slice(&0.0f64.to_le_bytes());
//! bytes[sum + 32..sum + 40].copy_from_slice(&100.0f64.to_le_bytes());
//! for (idx, val) in [31008i32, 1, 2, DATA_START as i32, DATA_END as i32]
//!     .into_iter()
//!     .enumerate()
//! {
//!     bytes[sum + 40 + idx * 4..sum + 44 + idx * 4].copy_from_slice(&val.to_le_bytes());
//! }
//! bytes[2 * RECORD_BYTES..2 * RECORD_BYTES + 40].fill(b' ');
//! bytes[2 * RECORD_BYTES..2 * RECORD_BYTES + 9].copy_from_slice(b"DEMO SEG ");
//!
//! // Record: mid=50, radius=50, constant angles phi=0, delta=0, w=0, plus trailer.
//! let words = [50.0, 50.0, 0.0, 0.0, 0.0, 0.0, 100.0, RSIZE as f64, 1.0];
//! for (idx, word) in words.into_iter().enumerate() {
//!     let off = (DATA_START - 1 + idx) * 8;
//!     bytes[off..off + 8].copy_from_slice(&word.to_le_bytes());
//! }
//!
//! let pck = BinaryPck::from_bytes(&bytes)?;
//! let orient = pck.orientation(31008, 301, 50.0)?;
//! assert_eq!(orient.rotation_icrf_to_fixed, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
//! # Ok::<(), sidereon_core::astro::body_frames::pck::PckError>(())
//! ```

extern crate alloc;

use crate::astro::body_frames::spice_math::{
    cspice_halfpi, cspice_rpd, cspice_twopi, d_mod, eul2m, eul2xf, mxm, state_transform_6x6,
    vcross, xf2rav, Mat3, Mat6,
};
use crate::astro::body_frames::{BodyFixedFrame, BodyOrientation};
use crate::astro::constants::time::{J2000_JD, SECONDS_PER_DAY};
use crate::astro::spk::{inertial_frame_rotation, DafByteOrder, DafFileRecord, SpkError};
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

const DAF_RECORD_BYTES: usize = 1024;
const DAF_ID_BYTES: usize = 8;
const DAF_INTERNAL_NAME_BYTES: usize = 60;
const DAF_BINARY_FORMAT_OFFSET: usize = 88;
const DAF_BINARY_FORMAT_BYTES: usize = 8;
const SUMMARY_CONTROL_WORDS: usize = 3;
const PCK_ND: i32 = 2;
const PCK_NI: i32 = 5;
const PCK_TYPE_2: i32 = 2;
const PCK_TYPE_3: i32 = 3;
const PCK_TYPE_20: i32 = 20;
const NAIF_J2000_FRAME_ID: i32 = 1;
const PCK_TYPE_3_MAX_RECORD_WORDS: usize = 130;

/// Descriptor for one binary PCK segment from the DAF summary records.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PckSegmentDescriptor {
    /// Segment name from the paired DAF name record.
    pub name: String,
    /// Coverage start epoch, TDB seconds past J2000.
    pub start_et: f64,
    /// Coverage stop epoch, TDB seconds past J2000.
    pub stop_et: f64,
    /// NAIF binary PCK frame/class identifier (e.g. `31008` for `MOON_PA_DE440`).
    pub frame_id: i32,
    /// NAIF inertial reference-frame identifier relative to which orientation is stored.
    pub base_frame_id: i32,
    /// PCK segment data type (`2`, `3`, or `20`).
    pub data_type: i32,
    /// One-based DAF address of the first segment word.
    pub start_address: i32,
    /// One-based DAF address of the final segment word.
    pub end_address: i32,
}

/// Parsed DAF/PCK directory containing the file record and segment descriptors.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DafPck {
    /// File-level DAF metadata.
    pub file_record: DafFileRecord,
    /// PCK segment descriptors in DAF summary-record order.
    pub segments: Vec<PckSegmentDescriptor>,
}

/// Transformation returned from a binary PCK segment relative to a NAIF
/// inertial base frame (matching CSPICE `PCKMAT` or `SXFORM` from any NAIF
/// built-in inertial frame `1..=21`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PckTransform {
    /// NAIF binary PCK frame/class identifier evaluated.
    pub frame_id: i32,
    /// NAIF inertial base frame in which `rotation` and `rotation_rate` originate.
    pub base_frame_id: i32,
    /// Evaluation epoch, TDB seconds past J2000.
    pub et_tdb_s: f64,
    /// 3x3 rotation matrix from `base_frame_id` into `frame_id`.
    pub rotation: Mat3,
    /// Time derivative `dR/dt` of `rotation` in `s^-1`.
    pub rotation_rate: Mat3,
}

impl PckTransform {
    /// Full 6x6 SPICE-layout state transformation matrix `[[R, 0], [dR/dt, R]]`
    /// mapping states from `base_frame_id` to `frame_id`.
    pub fn state_transform_6x6(&self) -> Mat6 {
        state_transform_6x6(&self.rotation, &self.rotation_rate)
    }

    /// Angular velocity vector (rad/s) of `self.frame_id` relative to
    /// `self.base_frame_id`, expressed in `self.base_frame_id`, matching
    /// CSPICE `XF2RAV`.
    pub fn angular_velocity_base_rad_s(&self) -> [f64; 3] {
        xf2rav(&self.rotation, &self.rotation_rate)
    }
}

/// Error returned while reading or evaluating a binary PCK kernel.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PckError {
    /// Filesystem I/O failure while reading a PCK file.
    Io {
        /// Path passed to [`BinaryPck::load`].
        path: String,
        /// Underlying OS error message.
        message: String,
    },
    /// Input ended before a required DAF field or segment word could be read.
    Truncated {
        /// Field or record being decoded.
        context: &'static str,
        /// Minimum byte count required.
        needed: usize,
        /// Actual byte count available.
        actual: usize,
    },
    /// DAF file identification word was not `DAF/PCK`.
    UnsupportedDafId {
        /// Identification word found in bytes `0..8`.
        id_word: String,
    },
    /// DAF binary format was neither `LTL-IEEE` nor `BIG-IEEE`.
    UnsupportedBinaryFormat {
        /// Binary-format string found in bytes `88..96`.
        binary_format: String,
    },
    /// DAF summary shape was not `ND = 2, NI = 5`.
    UnsupportedSummaryShape {
        /// Declared double-precision component count `ND`.
        nd: i32,
        /// Declared integer component count `NI`.
        ni: i32,
    },
    /// An integer DAF metadata field was outside its valid domain.
    InvalidField {
        /// Field name.
        field: &'static str,
        /// Decoded integer value.
        value: i32,
    },
    /// A floating-point PCK field or query epoch was non-finite or out of range.
    InvalidDoubleField {
        /// Field name.
        field: &'static str,
        /// Decoded floating-point value.
        value: f64,
    },
    /// No segment in the loaded kernel(s) defines the requested PCK `frame_id`.
    UnknownFrame {
        /// Requested NAIF binary PCK frame/class identifier.
        frame_id: i32,
    },
    /// The requested epoch is outside a segment's coverage interval.
    OutOfCoverage {
        /// Requested epoch, TDB seconds past J2000.
        et: f64,
        /// Segment start ET.
        start_et: f64,
        /// Segment stop ET.
        stop_et: f64,
    },
    /// Segments exist for `frame_id`, but none covers `et`.
    CoverageGap {
        /// Requested NAIF binary PCK frame/class identifier.
        frame_id: i32,
        /// Requested epoch, TDB seconds past J2000.
        et: f64,
    },
    /// The selected segment uses an unsupported PCK data type.
    UnsupportedSegmentType {
        /// Segment data type found in the descriptor.
        data_type: i32,
    },
    /// The segment address range, directory, or generic-segment metadata is malformed.
    InvalidSegmentLayout {
        /// Description of the malformed component.
        context: &'static str,
    },
    /// Rotating between the requested inertial frame and the segment's base frame
    /// involved a frame outside NAIF built-in inertial frames `1..=21`.
    NonInertialFrameRotation {
        /// Source frame ID.
        from: i32,
        /// Target frame ID.
        to: i32,
    },
    /// A computed orientation matrix or rate contained a non-finite value.
    NonFinite,
}

impl fmt::Display for PckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PckError::Io { path, message } => {
                write!(f, "failed to read binary PCK kernel {path}: {message}")
            }
            PckError::Truncated {
                context,
                needed,
                actual,
            } => write!(
                f,
                "truncated binary PCK/DAF input while reading {context}: need {needed} bytes, have {actual}"
            ),
            PckError::UnsupportedDafId { id_word } => {
                write!(f, "unsupported DAF identification word {id_word:?}; expected DAF/PCK")
            }
            PckError::UnsupportedBinaryFormat { binary_format } => {
                write!(f, "unsupported DAF binary format {binary_format:?}")
            }
            PckError::UnsupportedSummaryShape { nd, ni } => {
                write!(f, "unsupported PCK summary shape ND={nd}, NI={ni}; expected ND=2, NI=5")
            }
            PckError::InvalidField { field, value } => {
                write!(f, "invalid binary PCK/DAF field {field}: {value}")
            }
            PckError::InvalidDoubleField { field, value } => {
                write!(f, "invalid binary PCK field {field}: {value}")
            }
            PckError::UnknownFrame { frame_id } => {
                write!(f, "unknown binary PCK frame id {frame_id}")
            }
            PckError::OutOfCoverage {
                et,
                start_et,
                stop_et,
            } => write!(
                f,
                "ET {et} is outside binary PCK segment coverage [{start_et}, {stop_et}]"
            ),
            PckError::CoverageGap { frame_id, et } => {
                write!(f, "no binary PCK segment for frame {frame_id} covers ET {et}")
            }
            PckError::UnsupportedSegmentType { data_type } => {
                write!(f, "unsupported binary PCK segment type {data_type}")
            }
            PckError::InvalidSegmentLayout { context } => {
                write!(f, "invalid binary PCK segment layout: {context}")
            }
            PckError::NonInertialFrameRotation { from, to } => write!(
                f,
                "cannot rotate between non-built-in inertial frames {from} and {to}"
            ),
            PckError::NonFinite => write!(f, "non-finite binary PCK evaluation result"),
        }
    }
}

impl std::error::Error for PckError {}

/// In-memory NAIF binary PCK kernel with parsed DAF segment descriptors.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryPck {
    bytes: Vec<u8>,
    directory: DafPck,
}

impl BinaryPck {
    /// Parse an in-memory binary PCK kernel from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PckError> {
        let directory = parse_daf_pck(bytes)?;
        Ok(Self {
            bytes: bytes.to_vec(),
            directory,
        })
    }

    /// Read and parse a binary PCK kernel from a filesystem path.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, PckError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|error| PckError::Io {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
        let directory = parse_daf_pck(&bytes)?;
        Ok(Self { bytes, directory })
    }

    /// Return parsed DAF file-record metadata.
    pub fn file_record(&self) -> &DafFileRecord {
        &self.directory.file_record
    }

    /// Return parsed segment descriptors in DAF summary order.
    pub fn segments(&self) -> &[PckSegmentDescriptor] {
        &self.directory.segments
    }

    /// Evaluate the highest-priority segment covering `et_tdb_s` for `frame_id`
    /// in its native `base_frame_id` (matching CSPICE `PCKMAT`).
    pub fn raw_transform(&self, frame_id: i32, et_tdb_s: f64) -> Result<PckTransform, PckError> {
        evaluate_kernels_raw(core::slice::from_ref(self), frame_id, et_tdb_s)
    }

    /// Evaluate ICRF/J2000 to body-fixed [`BodyOrientation`] for `frame_id`
    /// (associated with `center_body_id`) at `et_tdb_s` (TDB seconds past J2000).
    ///
    /// If the covering segment stores orientation relative to another NAIF
    /// built-in inertial frame (such as `ECLIPJ2000` = 17), it is composed with
    /// `IRFROT(J2000, base_frame_id)` exactly as CSPICE `SXFORM`/`PXFORM` do.
    pub fn orientation(
        &self,
        frame_id: i32,
        center_body_id: i32,
        et_tdb_s: f64,
    ) -> Result<BodyOrientation, PckError> {
        self.orientation_tagged(
            frame_id,
            BodyFixedFrame::PckFrame {
                frame_id,
                body_id: center_body_id,
            },
            et_tdb_s,
        )
    }

    /// Evaluate the rotation and rate from any NAIF built-in inertial frame
    /// `inertial_frame_id` (`1..=21`) to `frame_id` at `et_tdb_s`.
    ///
    /// Returns a [`PckTransform`] carrying `base_frame_id = inertial_frame_id`
    /// so transforms originating in non-ICRF inertial frames (such as
    /// `ECLIPJ2000` = 17) cannot be confused with ICRF/J2000 [`BodyOrientation`]
    /// values. Both `inertial_frame_id` and the segment's native `base_frame_id`
    /// must be NAIF built-in inertial frames `1..=21`.
    pub fn transform_from_inertial_frame(
        &self,
        frame_id: i32,
        inertial_frame_id: i32,
        et_tdb_s: f64,
    ) -> Result<PckTransform, PckError> {
        evaluate_kernels_transform_from_inertial_frame(
            core::slice::from_ref(self),
            frame_id,
            inertial_frame_id,
            et_tdb_s,
        )
    }

    pub(crate) fn orientation_tagged(
        &self,
        frame_id: i32,
        frame: BodyFixedFrame,
        et_tdb_s: f64,
    ) -> Result<BodyOrientation, PckError> {
        evaluate_kernels_orientation(core::slice::from_ref(self), frame_id, frame, et_tdb_s)
    }
}

/// Collection of binary PCK kernels queried with NAIF `PCKSFS` precedence:
/// later-loaded kernels take precedence over earlier ones, and later segments
/// within a kernel take precedence over earlier segments.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BinaryPckKernels {
    kernels: Vec<BinaryPck>,
}

impl BinaryPckKernels {
    /// Create an empty binary PCK kernel pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a parsed kernel with highest precedence.
    pub fn push(&mut self, kernel: BinaryPck) {
        self.kernels.push(kernel);
    }

    /// Parse and append a kernel from bytes with highest precedence.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), PckError> {
        self.kernels.push(BinaryPck::from_bytes(bytes)?);
        Ok(())
    }

    /// Read, parse, and append a kernel file with highest precedence.
    pub fn load(&mut self, path: impl AsRef<std::path::Path>) -> Result<(), PckError> {
        self.kernels.push(BinaryPck::load(path)?);
        Ok(())
    }

    /// Return kernels in load order (lowest precedence first).
    pub fn kernels(&self) -> &[BinaryPck] {
        &self.kernels
    }

    /// Number of loaded kernels.
    pub fn len(&self) -> usize {
        self.kernels.len()
    }

    /// Whether the kernel pool is empty.
    pub fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }

    /// Evaluate the highest-priority segment covering `et_tdb_s` for `frame_id`
    /// in its native `base_frame_id`.
    pub fn raw_transform(&self, frame_id: i32, et_tdb_s: f64) -> Result<PckTransform, PckError> {
        evaluate_kernels_raw(&self.kernels, frame_id, et_tdb_s)
    }

    /// Evaluate ICRF/J2000 to body-fixed [`BodyOrientation`] for `frame_id` at `et_tdb_s`.
    pub fn orientation(
        &self,
        frame_id: i32,
        center_body_id: i32,
        et_tdb_s: f64,
    ) -> Result<BodyOrientation, PckError> {
        self.orientation_tagged(
            frame_id,
            BodyFixedFrame::PckFrame {
                frame_id,
                body_id: center_body_id,
            },
            et_tdb_s,
        )
    }

    /// Evaluate the rotation and rate from any NAIF built-in inertial frame
    /// `inertial_frame_id` (`1..=21`) to `frame_id` at `et_tdb_s`.
    ///
    /// Returns a [`PckTransform`] carrying `base_frame_id = inertial_frame_id`.
    pub fn transform_from_inertial_frame(
        &self,
        frame_id: i32,
        inertial_frame_id: i32,
        et_tdb_s: f64,
    ) -> Result<PckTransform, PckError> {
        evaluate_kernels_transform_from_inertial_frame(
            &self.kernels,
            frame_id,
            inertial_frame_id,
            et_tdb_s,
        )
    }

    pub(crate) fn orientation_tagged(
        &self,
        frame_id: i32,
        frame: BodyFixedFrame,
        et_tdb_s: f64,
    ) -> Result<BodyOrientation, PckError> {
        evaluate_kernels_orientation(&self.kernels, frame_id, frame, et_tdb_s)
    }
}

impl FromIterator<BinaryPck> for BinaryPckKernels {
    fn from_iter<I: IntoIterator<Item = BinaryPck>>(iter: I) -> Self {
        Self {
            kernels: iter.into_iter().collect(),
        }
    }
}

impl From<Vec<BinaryPck>> for BinaryPckKernels {
    fn from(kernels: Vec<BinaryPck>) -> Self {
        Self { kernels }
    }
}

/// Parse the DAF/PCK file record and segment directory from bytes.
pub fn parse_daf_pck(bytes: &[u8]) -> Result<DafPck, PckError> {
    let file_record = parse_file_record(bytes)?;
    if file_record.double_components != PCK_ND || file_record.integer_components != PCK_NI {
        return Err(PckError::UnsupportedSummaryShape {
            nd: file_record.double_components,
            ni: file_record.integer_components,
        });
    }

    // ND + (NI + 1)/2 = 2 + 3 = 5 eight-byte words (40 bytes) per summary and name.
    let summary_words: usize = 5;
    let summary_bytes = summary_words * 8;
    let name_bytes = summary_words * 8;

    let mut segments = Vec::new();
    let mut record = file_record.forward_record;
    validate_summary_record_pointer(record, "FWARD")?;
    let mut visited = Vec::new();
    while record != 0 {
        if visited.contains(&record) {
            return Err(PckError::InvalidField {
                field: "summary record chain",
                value: record,
            });
        }
        visited.push(record);

        let summary_offset = record_offset(record, bytes.len(), "summary record")?;
        let name_record = record.checked_add(1).ok_or(PckError::InvalidField {
            field: "name record",
            value: record,
        })?;
        let name_offset = record_offset(name_record, bytes.len(), "name record")?;

        let next = read_summary_control_i32(
            file_record.byte_order,
            bytes,
            summary_offset,
            0,
            "next summary record",
        )?;
        validate_summary_record_pointer(next, "next summary record")?;
        let count = read_summary_control_i32(
            file_record.byte_order,
            bytes,
            summary_offset,
            2,
            "summary count",
        )?;
        if count < 0 {
            return Err(PckError::InvalidField {
                field: "summary count",
                value: count,
            });
        }
        let count = count as usize;
        let summaries_start = summary_offset + SUMMARY_CONTROL_WORDS * 8;
        let summaries_end = count
            .checked_mul(summary_bytes)
            .and_then(|v| summaries_start.checked_add(v))
            .ok_or(PckError::InvalidSegmentLayout {
                context: "summary record entries overflow",
            })?;
        if summaries_end > summary_offset + DAF_RECORD_BYTES {
            return Err(PckError::Truncated {
                context: "summary record entries",
                needed: summaries_end,
                actual: summary_offset + DAF_RECORD_BYTES,
            });
        }
        let names_end = count
            .checked_mul(name_bytes)
            .and_then(|v| name_offset.checked_add(v))
            .ok_or(PckError::InvalidSegmentLayout {
                context: "name record entries overflow",
            })?;
        if names_end > name_offset + DAF_RECORD_BYTES {
            return Err(PckError::Truncated {
                context: "name record entries",
                needed: names_end,
                actual: name_offset + DAF_RECORD_BYTES,
            });
        }

        for index in 0..count {
            let entry_offset = summaries_start + index * summary_bytes;
            let name_start = name_offset + index * name_bytes;
            let name = trim_ascii(&bytes[name_start..name_start + name_bytes]);

            let start_et = read_f64(
                file_record.byte_order,
                bytes,
                entry_offset,
                "segment start ET",
            )?;
            let stop_et = read_f64(
                file_record.byte_order,
                bytes,
                entry_offset + 8,
                "segment stop ET",
            )?;
            let ints_offset = entry_offset + 16;
            let frame_id = read_i32(
                file_record.byte_order,
                bytes,
                ints_offset,
                "segment frame id",
            )?;
            let base_frame_id = read_i32(
                file_record.byte_order,
                bytes,
                ints_offset + 4,
                "segment base frame id",
            )?;
            let data_type = read_i32(
                file_record.byte_order,
                bytes,
                ints_offset + 8,
                "segment data type",
            )?;
            let start_address = read_i32(
                file_record.byte_order,
                bytes,
                ints_offset + 12,
                "segment start address",
            )?;
            let end_address = read_i32(
                file_record.byte_order,
                bytes,
                ints_offset + 16,
                "segment end address",
            )?;

            segments.push(PckSegmentDescriptor {
                name,
                start_et,
                stop_et,
                frame_id,
                base_frame_id,
                data_type,
                start_address,
                end_address,
            });
        }

        record = next;
    }

    Ok(DafPck {
        file_record,
        segments,
    })
}

fn evaluate_kernels_raw(
    kernels: &[BinaryPck],
    frame_id: i32,
    et_tdb_s: f64,
) -> Result<PckTransform, PckError> {
    if !et_tdb_s.is_finite() {
        return Err(PckError::InvalidDoubleField {
            field: "et_tdb_s",
            value: et_tdb_s,
        });
    }

    let mut frame_seen = false;
    for kernel in kernels.iter().rev() {
        for segment in kernel.directory.segments.iter().rev() {
            if segment.frame_id == frame_id {
                frame_seen = true;
                if et_tdb_s >= segment.start_et && et_tdb_s <= segment.stop_et {
                    let (rotation, rotation_rate) = evaluate_segment(
                        &kernel.bytes,
                        kernel.directory.file_record.byte_order,
                        segment,
                        et_tdb_s,
                    )?;
                    if !matrix_is_finite(&rotation) || !matrix_is_finite(&rotation_rate) {
                        return Err(PckError::NonFinite);
                    }
                    return Ok(PckTransform {
                        frame_id,
                        base_frame_id: segment.base_frame_id,
                        et_tdb_s,
                        rotation,
                        rotation_rate,
                    });
                }
            }
        }
    }

    if frame_seen {
        Err(PckError::CoverageGap {
            frame_id,
            et: et_tdb_s,
        })
    } else {
        Err(PckError::UnknownFrame { frame_id })
    }
}

fn evaluate_kernels_transform_from_inertial_frame(
    kernels: &[BinaryPck],
    frame_id: i32,
    inertial_frame_id: i32,
    et_tdb_s: f64,
) -> Result<PckTransform, PckError> {
    let raw = evaluate_kernels_raw(kernels, frame_id, et_tdb_s)?;
    let req2pc =
        inertial_frame_rotation(inertial_frame_id, raw.base_frame_id).map_err(|err| match err {
            SpkError::NonInertialFrameRotation { from, to } => {
                PckError::NonInertialFrameRotation { from, to }
            }
            _ => PckError::NonInertialFrameRotation {
                from: inertial_frame_id,
                to: raw.base_frame_id,
            },
        })?;
    let (rotation, rotation_rate) = if raw.base_frame_id == inertial_frame_id {
        (raw.rotation, raw.rotation_rate)
    } else {
        (
            mxm(&raw.rotation, &req2pc),
            mxm(&raw.rotation_rate, &req2pc),
        )
    };
    if !matrix_is_finite(&rotation) || !matrix_is_finite(&rotation_rate) {
        return Err(PckError::NonFinite);
    }
    Ok(PckTransform {
        frame_id,
        base_frame_id: inertial_frame_id,
        et_tdb_s,
        rotation,
        rotation_rate,
    })
}

fn evaluate_kernels_orientation(
    kernels: &[BinaryPck],
    frame_id: i32,
    frame: BodyFixedFrame,
    et_tdb_s: f64,
) -> Result<BodyOrientation, PckError> {
    let tf = evaluate_kernels_transform_from_inertial_frame(
        kernels,
        frame_id,
        NAIF_J2000_FRAME_ID,
        et_tdb_s,
    )?;
    Ok(BodyOrientation {
        frame,
        et_tdb_s,
        rotation_icrf_to_fixed: tf.rotation,
        rotation_rate_icrf_to_fixed: tf.rotation_rate,
    })
}

fn evaluate_segment(
    bytes: &[u8],
    byte_order: DafByteOrder,
    segment: &PckSegmentDescriptor,
    et: f64,
) -> Result<(Mat3, Mat3), PckError> {
    match segment.data_type {
        PCK_TYPE_2 => evaluate_type2(bytes, byte_order, segment, et),
        PCK_TYPE_3 => evaluate_type3(bytes, byte_order, segment, et),
        PCK_TYPE_20 => evaluate_type20(bytes, byte_order, segment, et),
        data_type => Err(PckError::UnsupportedSegmentType { data_type }),
    }
}

/// Evaluate PCK Type 2 (Chebyshev Euler angles, `PCKR02`/`PCKE02`/`PCKMAT`).
fn evaluate_type2(
    bytes: &[u8],
    byte_order: DafByteOrder,
    segment: &PckSegmentDescriptor,
    et: f64,
) -> Result<(Mat3, Mat3), PckError> {
    let start = segment_start_address(segment)?;
    let end = segment_end_address(segment)?;
    if end < start + 3 {
        return Err(PckError::InvalidSegmentLayout {
            context: "type-2 segment shorter than 4-word directory",
        });
    }

    let init = read_daf_f64(bytes, byte_order, end - 3, "type-2 INIT")?;
    let intlen = read_daf_f64(bytes, byte_order, end - 2, "type-2 INTLEN")?;
    let rsize = f64_to_usize(
        read_daf_f64(bytes, byte_order, end - 1, "type-2 RSIZE")?,
        "type-2 RSIZE",
    )?;
    let nrec = f64_to_usize(
        read_daf_f64(bytes, byte_order, end, "type-2 NREC")?,
        "type-2 NREC",
    )?;

    if !init.is_finite() {
        return Err(PckError::InvalidDoubleField {
            field: "type-2 INIT",
            value: init,
        });
    }
    if !intlen.is_finite() || intlen <= 0.0 {
        return Err(PckError::InvalidDoubleField {
            field: "type-2 INTLEN",
            value: intlen,
        });
    }
    if nrec == 0 || rsize < 5 || (rsize - 2) % 3 != 0 {
        return Err(PckError::InvalidSegmentLayout {
            context: "invalid type-2 RSIZE or NREC",
        });
    }
    let required = nrec
        .checked_mul(rsize)
        .and_then(|w| w.checked_add(4))
        .ok_or(PckError::InvalidSegmentLayout {
            context: "type-2 word count overflow",
        })?;
    if required > end - start + 1 {
        return Err(PckError::InvalidSegmentLayout {
            context: "type-2 records exceed segment bounds",
        });
    }

    // CSPICE `PCKR02`: RECNO = MIN(INT((ET - INIT) / INTLEN) + 1, NREC)
    let trunc_idx = ((et - init) / intlen).trunc();
    if !trunc_idx.is_finite() || trunc_idx < 0.0 {
        return Err(PckError::OutOfCoverage {
            et,
            start_et: init,
            stop_et: init + intlen * nrec as f64,
        });
    }
    let rec_idx = if trunc_idx >= nrec as f64 {
        nrec - 1
    } else {
        trunc_idx as usize
    };
    let rec_start = rec_idx
        .checked_mul(rsize)
        .and_then(|off| start.checked_add(off))
        .ok_or(PckError::InvalidSegmentLayout {
            context: "type-2 record address overflow",
        })?;

    let mid = read_daf_f64(bytes, byte_order, rec_start, "type-2 MID")?;
    let radius = read_daf_f64(bytes, byte_order, rec_start + 1, "type-2 RADIUS")?;
    if !mid.is_finite() {
        return Err(PckError::InvalidDoubleField {
            field: "type-2 MID",
            value: mid,
        });
    }
    if !radius.is_finite() || radius <= 0.0 {
        return Err(PckError::InvalidDoubleField {
            field: "type-2 RADIUS",
            value: radius,
        });
    }

    let ncof = (rsize - 2) / 3;
    let mut eulang = [0.0; 6];
    for axis in 0..3 {
        let coeff_start = rec_start + 2 + axis * ncof;
        let (val, deriv) = chbint_daf(bytes, byte_order, coeff_start, ncof, mid, radius, et)?;
        eulang[axis] = val;
        eulang[axis + 3] = deriv;
    }

    // CSPICE `PCKE02`: wrap W modulo TWOPI via `d_mod`, then `PCKMAT` -> `EUL2XF`.
    eulang[2] = d_mod(eulang[2], cspice_twopi());
    let estate = [
        eulang[2], eulang[1], eulang[0], eulang[5], eulang[4], eulang[3],
    ];
    Ok(eul2xf(estate, 3, 1, 3))
}

/// Evaluate PCK Type 3 (generic segment Chebyshev Euler angles + angular velocity,
/// `PCKR03`/`PCKE03`/`PCKMAT`).
fn evaluate_type3(
    bytes: &[u8],
    byte_order: DafByteOrder,
    segment: &PckSegmentDescriptor,
    et: f64,
) -> Result<(Mat3, Mat3), PckError> {
    let start = segment_start_address(segment)?;
    let end = segment_end_address(segment)?;
    if et < segment.start_et || et > segment.stop_et {
        return Err(PckError::OutOfCoverage {
            et,
            start_et: segment.start_et,
            stop_et: segment.stop_et,
        });
    }

    let meta = read_generic_segment_meta(bytes, byte_order, start, end, false)?;
    if meta.ncon < 1 {
        return Err(PckError::InvalidSegmentLayout {
            context: "type-3 generic segment missing NCOEFF constant",
        });
    }
    let ncoeff_addr = meta
        .conbas
        .checked_add(1)
        .ok_or(PckError::InvalidSegmentLayout {
            context: "type-3 NCOEFF address overflow",
        })?;
    validate_daf_range(bytes.len(), start, end, ncoeff_addr, 1, "type-3 NCOEFF")?;
    let ncoeff_f = read_daf_f64(bytes, byte_order, ncoeff_addr, "type-3 NCOEFF")?;
    let ncoeff = f64_to_usize(ncoeff_f, "type-3 NCOEFF")?;
    let recsiz = ncoeff.checked_mul(6).and_then(|w| w.checked_add(2)).ok_or(
        PckError::InvalidSegmentLayout {
            context: "type-3 record size overflow",
        },
    )?;
    if ncoeff == 0 || recsiz > PCK_TYPE_3_MAX_RECORD_WORDS {
        return Err(PckError::InvalidSegmentLayout {
            context: "type-3 NCOEFF out of range",
        });
    }

    let indx = sg_find_ref_index(bytes, byte_order, &meta, et)?;
    let packet = sg_fetch_packet(bytes, byte_order, &meta, indx)?;
    if packet.len() < recsiz {
        return Err(PckError::InvalidSegmentLayout {
            context: "type-3 packet shorter than 6*NCOEFF+2",
        });
    }

    let mid = packet[0];
    let radius = packet[1];
    if !mid.is_finite() {
        return Err(PckError::InvalidDoubleField {
            field: "type-3 MID",
            value: mid,
        });
    }
    if !radius.is_finite() || radius <= 0.0 {
        return Err(PckError::InvalidDoubleField {
            field: "type-3 RADIUS",
            value: radius,
        });
    }

    let rpd = cspice_rpd();
    let mut eulang = [0.0; 6];
    for i in 0..6 {
        let off = 2 + i * ncoeff;
        let val = chbval_slice(&packet[off..off + ncoeff], mid, radius, et)?;
        eulang[i] = rpd * val;
    }

    let halfpi = cspice_halfpi();
    eulang[0] += halfpi;
    eulang[1] = halfpi - eulang[1];

    let rot = eul2m(eulang[2], eulang[1], eulang[0], 3, 1, 3);
    let mav = [-eulang[3], -eulang[4], -eulang[5]];
    let mut drdt = [[0.0; 3]; 3];
    for col in 0..3 {
        let c = [rot[0][col], rot[1][col], rot[2][col]];
        let dc = vcross(mav, c);
        drdt[0][col] = dc[0];
        drdt[1][col] = dc[1];
        drdt[2][col] = dc[2];
    }
    Ok((rot, drdt))
}

/// Evaluate PCK Type 20 (Chebyshev Euler-angle derivatives integrated via
/// `CHBIGR`, `PCKR20`/`PCKE20`/`PCKMAT`).
fn evaluate_type20(
    bytes: &[u8],
    byte_order: DafByteOrder,
    segment: &PckSegmentDescriptor,
    et: f64,
) -> Result<(Mat3, Mat3), PckError> {
    let start = segment_start_address(segment)?;
    let end = segment_end_address(segment)?;
    if end < start + 6 {
        return Err(PckError::InvalidSegmentLayout {
            context: "type-20 segment shorter than 7-word directory",
        });
    }

    let dscale = read_daf_f64(bytes, byte_order, end - 6, "type-20 DSCALE")?;
    let tscale = read_daf_f64(bytes, byte_order, end - 5, "type-20 TSCALE")?;
    let initjd = read_daf_f64(bytes, byte_order, end - 4, "type-20 INITJD")?;
    let initfr = read_daf_f64(bytes, byte_order, end - 3, "type-20 INITFR")?;
    let intlen = read_daf_f64(bytes, byte_order, end - 2, "type-20 INTLEN")?;
    let recsiz = f64_to_usize(
        read_daf_f64(bytes, byte_order, end - 1, "type-20 RECSIZ")?,
        "type-20 RECSIZ",
    )?;
    let nrec = f64_to_usize(
        read_daf_f64(bytes, byte_order, end, "type-20 NREC")?,
        "type-20 NREC",
    )?;

    if !dscale.is_finite() || !tscale.is_finite() || tscale == 0.0 {
        return Err(PckError::InvalidDoubleField {
            field: "type-20 DSCALE/TSCALE",
            value: tscale,
        });
    }
    if !initjd.is_finite() || !initfr.is_finite() || !intlen.is_finite() || intlen <= 0.0 {
        return Err(PckError::InvalidDoubleField {
            field: "type-20 INTLEN",
            value: intlen,
        });
    }
    if nrec == 0 || recsiz < 6 || recsiz % 3 != 0 {
        return Err(PckError::InvalidSegmentLayout {
            context: "invalid type-20 RECSIZ or NREC",
        });
    }
    let required = nrec
        .checked_mul(recsiz)
        .and_then(|w| w.checked_add(7))
        .ok_or(PckError::InvalidSegmentLayout {
            context: "type-20 word count overflow",
        })?;
    if required > end - start + 1 {
        return Err(PckError::InvalidSegmentLayout {
            context: "type-20 records exceed segment bounds",
        });
    }

    let nterms = recsiz / 3;
    let ncof = nterms - 1;
    let init = (initjd - J2000_JD + initfr) * SECONDS_PER_DAY;
    let intrvl = intlen * SECONDS_PER_DAY;

    // CSPICE `PCKR20`: RECNO = MAX(1, MIN(INT((ET - INIT) / INTRVL) + 1, NREC))
    let raw_idx = ((et - init) / intrvl).trunc();
    let recno_1based = if raw_idx < 0.0 {
        1usize
    } else if raw_idx + 1.0 >= nrec as f64 {
        nrec
    } else {
        (raw_idx as usize) + 1
    };

    let recbeg = (initjd - J2000_JD + (recno_1based - 1) as f64 * intlen) * SECONDS_PER_DAY;
    let radius = intrvl / 2.0;
    let mid = recbeg + initfr * SECONDS_PER_DAY + radius;
    let rec_start = (recno_1based - 1)
        .checked_mul(recsiz)
        .and_then(|off| start.checked_add(off))
        .ok_or(PckError::InvalidSegmentLayout {
            context: "type-20 record address overflow",
        })?;
    validate_daf_range(bytes.len(), start, end, rec_start, recsiz, "type-20 record")?;

    let mut raw = Vec::with_capacity(recsiz);
    for k in 0..recsiz {
        let v = read_daf_f64(bytes, byte_order, rec_start + k, "type-20 record word")?;
        if !v.is_finite() {
            return Err(PckError::InvalidDoubleField {
                field: "type-20 record word",
                value: v,
            });
        }
        raw.push(v);
    }

    let mut eulang = [0.0; 6];
    let mut scaled_coeffs = Vec::with_capacity(ncof);
    for axis in 0..3 {
        let base = axis * nterms;
        let pos_mid = raw[base + ncof] * dscale;
        scaled_coeffs.clear();
        for k in 0..ncof {
            scaled_coeffs.push(raw[base + k] * (dscale / tscale));
        }
        let (rate, integral) = chbigr(&scaled_coeffs, mid, radius, et)?;
        eulang[axis] = pos_mid + integral;
        eulang[axis + 3] = rate;
    }

    eulang[2] = d_mod(eulang[2], cspice_twopi());
    let estate = [
        eulang[2], eulang[1], eulang[0], eulang[5], eulang[4], eulang[3],
    ];
    Ok(eul2xf(estate, 3, 1, 3))
}

/// SPICELIB `CHBINT` over consecutive DAF words.
fn chbint_daf(
    bytes: &[u8],
    byte_order: DafByteOrder,
    coeff_start: usize,
    ncof: usize,
    mid: f64,
    radius: f64,
    x: f64,
) -> Result<(f64, f64), PckError> {
    let s = (x - mid) / radius;
    let s2 = 2.0 * s;
    let (mut w0, mut w1) = (0.0, 0.0);
    let (mut dw0, mut dw1) = (0.0, 0.0);
    for index in (1..ncof).rev() {
        let next_dw = w0 * 2.0 + dw0 * s2 - dw1;
        dw1 = dw0;
        dw0 = next_dw;
        let c = read_daf_f64(
            bytes,
            byte_order,
            coeff_start + index,
            "Chebyshev coefficient",
        )?;
        if !c.is_finite() {
            return Err(PckError::InvalidDoubleField {
                field: "Chebyshev coefficient",
                value: c,
            });
        }
        let next_w = c + (s2 * w0 - w1);
        w1 = w0;
        w0 = next_w;
    }
    let c0 = read_daf_f64(bytes, byte_order, coeff_start, "Chebyshev coefficient")?;
    if !c0.is_finite() {
        return Err(PckError::InvalidDoubleField {
            field: "Chebyshev coefficient",
            value: c0,
        });
    }
    let value = c0 + (s * w0 - w1);
    let deriv = (w0 + s * dw0 - dw1) / radius;
    Ok((value, deriv))
}

/// SPICELIB `CHBVAL` over a coefficient slice.
fn chbval_slice(cp: &[f64], mid: f64, radius: f64, x: f64) -> Result<f64, PckError> {
    if cp.is_empty() {
        return Err(PckError::InvalidSegmentLayout {
            context: "empty Chebyshev coefficient list",
        });
    }
    let s = (x - mid) / radius;
    let s2 = 2.0 * s;
    let (mut w0, mut w1) = (0.0, 0.0);
    for &c in cp[1..].iter().rev() {
        if !c.is_finite() {
            return Err(PckError::InvalidDoubleField {
                field: "Chebyshev coefficient",
                value: c,
            });
        }
        let next_w = c + (s2 * w0 - w1);
        w1 = w0;
        w0 = next_w;
    }
    if !cp[0].is_finite() {
        return Err(PckError::InvalidDoubleField {
            field: "Chebyshev coefficient",
            value: cp[0],
        });
    }
    Ok(cp[0] + (s * w0 - w1))
}

/// SPICELIB `CHBIGR`: evaluate Chebyshev polynomial `p(x)` and its indefinite
/// integral `I(x)` with `I(mid) = 0`.
fn chbigr(cp: &[f64], mid: f64, radius: f64, x: f64) -> Result<(f64, f64), PckError> {
    if cp.is_empty() {
        return Err(PckError::InvalidSegmentLayout {
            context: "empty Chebyshev derivative coefficient list",
        });
    }
    if radius <= 0.0 || !radius.is_finite() {
        return Err(PckError::InvalidDoubleField {
            field: "CHBIGR radius",
            value: radius,
        });
    }
    let nterms = cp.len();
    let degp = nterms - 1;
    let s = (x - mid) / radius;
    let s2 = s * 2.0;

    let a2 = if nterms >= 3 {
        cp[0] - cp[2] * 0.5
    } else {
        cp[0]
    };
    let adegp1 = if degp >= 2 {
        cp[degp - 1] * 0.5 / degp as f64
    } else {
        0.0
    };
    let adegp2 = if degp >= 1 {
        cp[degp] * 0.5 / (degp + 1) as f64
    } else {
        0.0
    };

    let mut f = [if degp == 0 { a2 } else { adegp2 }, 0.0, 0.0];
    let mut z = [f[0], 0.0, 0.0];
    let mut w = [0.0, 0.0, 0.0];

    let mut i = nterms;
    while i > 1 {
        let ai = if i == 2 {
            a2
        } else if i < nterms {
            (cp[i - 2] - cp[i]) * 0.5 / (i - 1) as f64
        } else {
            adegp1
        };
        f[2] = f[1];
        f[1] = f[0];
        f[0] = ai + (s2 * f[1] - f[2]);

        z[2] = z[1];
        z[1] = z[0];
        z[0] = ai - z[2];

        w[2] = w[1];
        w[1] = w[0];
        w[0] = cp[i - 1] + (s2 * w[1] - w[2]);
        i -= 1;
    }

    let c0 = z[1];
    let itgrlp = radius * (c0 + s * f[0] - f[1]);
    let p = cp[0] + (s * w[0] - w[1]);
    Ok((p, itgrlp))
}

// ---------------------------------------------------------------------------
// SPICE Generic Segment (SG) helpers for PCK Type 3
// ---------------------------------------------------------------------------

struct GenericSegmentMeta {
    seg_start: usize,
    seg_end: usize,
    conbas: usize,
    ncon: usize,
    rdrbas: usize,
    nrdr: usize,
    rdrtyp: usize,
    refbas: usize,
    nref: usize,
    pdrbas: usize,
    npdr: usize,
    pdrtyp: usize,
    pktbas: usize,
    npkt: usize,
    pktsz: usize,
    pktoff: usize,
    metadata_start: usize,
}

/// Read the fixed-length, explicit-reference generic segment used by SPK 14.
pub(crate) fn type14_packet(
    bytes: &[u8],
    order: DafByteOrder,
    start: usize,
    end: usize,
    et: f64,
) -> Result<(usize, Vec<f64>), SpkError> {
    let bad = |context| SpkError::InvalidSegmentLayout { context };
    let meta = read_generic_segment_meta(bytes, order, start, end, true)
        .map_err(|_| bad("type-14 generic segment metadata"))?;
    if meta.ncon != 1 || meta.conbas != start - 1 {
        return Err(bad("type-14 constants"));
    }
    if meta.pdrtyp != 0 || meta.npdr != 0 || meta.pdrbas != start - 1 || meta.pktoff > 1 {
        return Err(bad("type-14 packet directory"));
    }
    if meta.rdrtyp != 3 || meta.npkt == 0 || meta.nref != meta.npkt {
        return Err(bad("type-14 reference directory type and packet count"));
    }
    let value = read_daf_f64(bytes, order, start, "type-14 coefficient count")
        .map_err(|_| bad("type-14 coefficient count"))?;
    let count = f64_to_usize(value, "type-14 coefficient count").map_err(|_| {
        SpkError::InvalidDoubleField {
            field: "type-14 coefficient count",
            value,
        }
    })?;
    if count == 0 || count.checked_mul(6).and_then(|n| n.checked_add(2)) != Some(meta.pktsz) {
        return Err(bad("type-14 coefficient count and packet size"));
    }
    let pkt_end = meta
        .pktsz
        .checked_add(meta.pktoff)
        .and_then(|size| meta.npkt.checked_mul(size))
        .and_then(|words| meta.pktbas.checked_add(words));
    if meta.pktbas != start || pkt_end != Some(meta.refbas) {
        return Err(bad("type-14 packet offsets"));
    }
    if meta.refbas.checked_add(meta.nref) != Some(meta.rdrbas)
        || meta.nrdr != (meta.nref - 1) / 100
        || meta.rdrbas.checked_add(meta.nrdr) != Some(meta.metadata_start - 1)
    {
        return Err(bad("type-14 reference directory offsets"));
    }
    let mut previous = f64::NEG_INFINITY;
    for i in 1..=meta.nref {
        let value = read_daf_f64(bytes, order, meta.refbas + i, "type-14 reference epoch")
            .map_err(|_| bad("type-14 reference epoch"))?;
        if !value.is_finite() || value <= previous {
            return Err(SpkError::InvalidDoubleField {
                field: "type-14 reference epoch",
                value,
            });
        }
        previous = value;
        if i.is_multiple_of(100) && i / 100 <= meta.nrdr {
            let entry = read_daf_f64(
                bytes,
                order,
                meta.rdrbas + i / 100,
                "type-14 reference directory",
            )
            .map_err(|_| bad("type-14 reference directory"))?;
            if entry != value {
                return Err(SpkError::InvalidDoubleField {
                    field: "type-14 reference directory",
                    value: entry,
                });
            }
        }
    }
    let index = sg_find_ref_index(bytes, order, &meta, et)
        .map_err(|_| bad("type-14 reference epoch for ET"))?;
    let packet =
        sg_fetch_packet(bytes, order, &meta, index).map_err(|_| bad("type-14 selected packet"))?;
    Ok((count, packet))
}

fn validate_daf_range(
    bytes_len: usize,
    seg_start: usize,
    seg_end: usize,
    first_addr: usize,
    count: usize,
    context: &'static str,
) -> Result<(), PckError> {
    if count == 0 {
        return Ok(());
    }
    if first_addr < seg_start || first_addr > seg_end {
        return Err(PckError::InvalidSegmentLayout { context });
    }
    let last_addr = first_addr
        .checked_add(count - 1)
        .ok_or(PckError::InvalidSegmentLayout { context })?;
    if last_addr > seg_end {
        return Err(PckError::InvalidSegmentLayout { context });
    }
    let needed = last_addr
        .checked_mul(8)
        .ok_or(PckError::InvalidSegmentLayout { context })?;
    if needed > bytes_len {
        return Err(PckError::Truncated {
            context,
            needed,
            actual: bytes_len,
        });
    }
    Ok(())
}

fn read_generic_segment_meta(
    bytes: &[u8],
    byte_order: DafByteOrder,
    start: usize,
    end: usize,
    exact_integers: bool,
) -> Result<GenericSegmentMeta, PckError> {
    let raw_sz = read_daf_f64(bytes, byte_order, end, "generic segment METASZ")?;
    let metasz_raw = f64_to_usize(
        if exact_integers {
            raw_sz
        } else {
            raw_sz.round()
        },
        "generic segment METASZ",
    )?;
    if metasz_raw < 15 {
        return Err(PckError::InvalidSegmentLayout {
            context: "generic segment has fewer than 15 metadata items",
        });
    }
    let (metasz, ametas) = if metasz_raw == 15 {
        (16usize, 16usize)
    } else if metasz_raw > 17 {
        (17usize, metasz_raw)
    } else {
        (metasz_raw, metasz_raw)
    };
    let end_plus_1 = end.checked_add(1).ok_or(PckError::InvalidSegmentLayout {
        context: "generic segment end address overflow",
    })?;
    let min_end_plus_1 = start
        .checked_add(ametas)
        .ok_or(PckError::InvalidSegmentLayout {
            context: "generic segment metadata size overflow",
        })?;
    if end_plus_1 < min_end_plus_1 {
        return Err(PckError::InvalidSegmentLayout {
            context: "generic segment metadata underflows segment",
        });
    }
    let begmta = end_plus_1 - ametas;
    validate_daf_range(
        bytes.len(),
        start,
        end,
        begmta,
        metasz,
        "generic segment metadata",
    )?;
    let mut meta = [0usize; 17];
    for (idx, slot) in meta.iter_mut().take(metasz).enumerate() {
        let v = read_daf_f64(bytes, byte_order, begmta + idx, "generic segment metadata")?;
        *slot = f64_to_usize(
            if exact_integers { v } else { v.round() },
            "generic segment metadata",
        )?;
    }
    let begm1 = start - 1;
    let add_base = |val: usize| {
        val.checked_add(begm1)
            .ok_or(PckError::InvalidSegmentLayout {
                context: "generic segment base address overflow",
            })
    };
    Ok(GenericSegmentMeta {
        seg_start: start,
        seg_end: end,
        conbas: add_base(meta[0])?,
        ncon: meta[1],
        rdrbas: add_base(meta[2])?,
        nrdr: meta[3],
        rdrtyp: meta[4],
        refbas: add_base(meta[5])?,
        nref: meta[6],
        pdrbas: add_base(meta[7])?,
        npdr: meta[8],
        pdrtyp: meta[9],
        pktbas: add_base(meta[10])?,
        npkt: meta[11],
        pktsz: meta[14],
        // SGMETA clears PKTOFF when the size marker occupies its slot.
        pktoff: if exact_integers && metasz < 17 {
            0
        } else {
            meta[15]
        },
        metadata_start: begmta,
    })
}

/// SPICELIB `LSTLED`: 1-based index of the last element in ascending `arr` <= `x` (0 if none).
fn lstled(x: f64, arr: &[f64]) -> usize {
    let mut count = 0usize;
    for &v in arr {
        if v <= x {
            count += 1;
        } else {
            break;
        }
    }
    count
}

/// SPICELIB `SGFRVI`: find 1-based packet index corresponding to reference value `x`.
fn sg_find_ref_index(
    bytes: &[u8],
    byte_order: DafByteOrder,
    meta: &GenericSegmentMeta,
    x: f64,
) -> Result<usize, PckError> {
    if meta.npkt == 0 {
        return Err(PckError::InvalidSegmentLayout {
            context: "generic segment has zero packets",
        });
    }
    match meta.rdrtyp {
        0 => {
            let ref1 = meta
                .refbas
                .checked_add(1)
                .ok_or(PckError::InvalidSegmentLayout {
                    context: "SG implicit reference address overflow",
                })?;
            validate_daf_range(
                bytes.len(),
                meta.seg_start,
                meta.seg_end,
                ref1,
                2,
                "SG implicit reference",
            )?;
            let r0 = read_daf_f64(bytes, byte_order, ref1, "SG implicit ref0")?;
            let step = read_daf_f64(bytes, byte_order, ref1 + 1, "SG implicit step")?;
            if !r0.is_finite() || !step.is_finite() || step <= 0.0 {
                return Err(PckError::InvalidSegmentLayout {
                    context: "invalid generic segment implicit reference step",
                });
            }
            let endref = r0 + (meta.npkt - 1) as f64 * step;
            if x < r0 {
                Err(PckError::OutOfCoverage {
                    et: x,
                    start_et: r0,
                    stop_et: endref,
                })
            } else if x > endref {
                Ok(meta.npkt)
            } else if meta.npkt > 1 {
                let raw = (((x - r0) / step) + 1.0).trunc();
                if !raw.is_finite() || raw < 1.0 {
                    return Err(PckError::InvalidSegmentLayout {
                        context: "SG implicit reference index overflow",
                    });
                }
                let idx = if raw >= meta.npkt as f64 {
                    meta.npkt
                } else {
                    raw as usize
                };
                Ok(idx)
            } else {
                Ok(1)
            }
        }
        1 => {
            let ref1 = meta
                .refbas
                .checked_add(1)
                .ok_or(PckError::InvalidSegmentLayout {
                    context: "SG implicit reference address overflow",
                })?;
            validate_daf_range(
                bytes.len(),
                meta.seg_start,
                meta.seg_end,
                ref1,
                2,
                "SG implicit reference",
            )?;
            let r0 = read_daf_f64(bytes, byte_order, ref1, "SG implicit ref0")?;
            let step = read_daf_f64(bytes, byte_order, ref1 + 1, "SG implicit step")?;
            if !r0.is_finite() || !step.is_finite() || step <= 0.0 {
                return Err(PckError::InvalidSegmentLayout {
                    context: "invalid generic segment implicit reference step",
                });
            }
            let endref = r0 + (meta.npkt - 1) as f64 * step;
            if x < r0 {
                Ok(1)
            } else if x > endref {
                Ok(meta.npkt)
            } else if meta.npkt > 1 {
                let raw = (((x - r0) / step) + 1.5).trunc();
                if !raw.is_finite() || raw < 1.0 {
                    return Err(PckError::InvalidSegmentLayout {
                        context: "SG implicit reference index overflow",
                    });
                }
                let idx = if raw >= meta.npkt as f64 {
                    meta.npkt
                } else {
                    raw as usize
                };
                Ok(idx.clamp(1, meta.npkt))
            } else {
                Ok(1)
            }
        }
        2..=4 => {
            if meta.nref == 0 {
                return Err(PckError::InvalidSegmentLayout {
                    context: "generic segment has zero references",
                });
            }
            let ref1 = meta
                .refbas
                .checked_add(1)
                .ok_or(PckError::InvalidSegmentLayout {
                    context: "SG reference base address overflow",
                })?;
            validate_daf_range(
                bytes.len(),
                meta.seg_start,
                meta.seg_end,
                ref1,
                meta.nref,
                "SG reference table",
            )?;
            let mut refs = Vec::with_capacity(meta.nref);
            for k in 0..meta.nref {
                refs.push(read_daf_f64(
                    bytes,
                    byte_order,
                    ref1 + k,
                    "SG reference value",
                )?);
            }
            let _ = (meta.rdrbas, meta.nrdr);
            let idx = lstled(x, &refs);
            match meta.rdrtyp {
                2 => {
                    if idx == 0 {
                        Err(PckError::OutOfCoverage {
                            et: x,
                            start_et: refs.first().copied().unwrap_or(0.0),
                            stop_et: refs.last().copied().unwrap_or(0.0),
                        })
                    } else if x > refs[idx - 1] {
                        Ok(idx)
                    } else if idx > 1 {
                        Ok(idx - 1)
                    } else {
                        Err(PckError::OutOfCoverage {
                            et: x,
                            start_et: refs[0],
                            stop_et: refs[refs.len() - 1],
                        })
                    }
                }
                3 => {
                    if idx == 0 {
                        Err(PckError::OutOfCoverage {
                            et: x,
                            start_et: refs.first().copied().unwrap_or(0.0),
                            stop_et: refs.last().copied().unwrap_or(0.0),
                        })
                    } else {
                        Ok(idx)
                    }
                }
                4 => {
                    if idx == 0 {
                        Ok(1)
                    } else if idx >= meta.nref {
                        Ok(meta.nref)
                    } else if refs[idx] - x <= x - refs[idx - 1] {
                        Ok(idx + 1)
                    } else {
                        Ok(idx)
                    }
                }
                _ => unreachable!(),
            }
        }
        _ => Err(PckError::InvalidSegmentLayout {
            context: "unsupported generic segment reference directory type",
        }),
    }
}

/// SPICELIB `SGFPKT` for a single 1-based packet `indx`.
fn sg_fetch_packet(
    bytes: &[u8],
    byte_order: DafByteOrder,
    meta: &GenericSegmentMeta,
    indx: usize,
) -> Result<Vec<f64>, PckError> {
    if indx == 0 || indx > meta.npkt {
        return Err(PckError::InvalidSegmentLayout {
            context: "generic segment packet index out of bounds",
        });
    }
    let (begin, size) = if meta.pdrtyp == 0 {
        if meta.pktoff == 0 {
            let offset =
                (indx - 1)
                    .checked_mul(meta.pktsz)
                    .ok_or(PckError::InvalidSegmentLayout {
                        context: "generic segment packet offset overflow",
                    })?;
            let begin = meta
                .pktbas
                .checked_add(offset)
                .and_then(|v| v.checked_add(1))
                .ok_or(PckError::InvalidSegmentLayout {
                    context: "generic segment packet address overflow",
                })?;
            (begin, meta.pktsz)
        } else {
            let stride =
                meta.pktsz
                    .checked_add(meta.pktoff)
                    .ok_or(PckError::InvalidSegmentLayout {
                        context: "generic segment packet stride overflow",
                    })?;
            let soffst = (indx - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(1))
                .ok_or(PckError::InvalidSegmentLayout {
                    context: "generic segment packet offset overflow",
                })?;
            let begin = meta
                .pktbas
                .checked_add(soffst)
                .and_then(|v| v.checked_add(meta.pktoff))
                .ok_or(PckError::InvalidSegmentLayout {
                    context: "generic segment packet address overflow",
                })?;
            (begin, meta.pktsz)
        }
    } else {
        let pdr1 = meta
            .pdrbas
            .checked_add(indx)
            .ok_or(PckError::InvalidSegmentLayout {
                context: "generic segment PDR address overflow",
            })?;
        validate_daf_range(
            bytes.len(),
            meta.seg_start,
            meta.seg_end,
            pdr1,
            2,
            "SG packet directory",
        )?;
        let b1 = f64_to_usize(
            read_daf_f64(bytes, byte_order, pdr1, "SG PDR begin1")?,
            "SG PDR begin1",
        )?;
        let b2 = f64_to_usize(
            read_daf_f64(bytes, byte_order, pdr1 + 1, "SG PDR begin2")?,
            "SG PDR begin2",
        )?;
        let min_b2 = b1
            .checked_add(meta.pktoff)
            .ok_or(PckError::InvalidSegmentLayout {
                context: "generic segment variable packet offset overflow",
            })?;
        if b2 < min_b2 {
            return Err(PckError::InvalidSegmentLayout {
                context: "generic segment variable packet size underflow",
            });
        }
        let begin = meta
            .pktbas
            .checked_add(b1)
            .ok_or(PckError::InvalidSegmentLayout {
                context: "generic segment variable packet address overflow",
            })?;
        (begin, b2 - min_b2)
    };
    validate_daf_range(
        bytes.len(),
        meta.seg_start,
        meta.seg_end,
        begin,
        size,
        "SG packet",
    )?;
    let mut out = Vec::with_capacity(size);
    for k in 0..size {
        out.push(read_daf_f64(
            bytes,
            byte_order,
            begin + k,
            "SG packet word",
        )?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// DAF binary parsing helpers
// ---------------------------------------------------------------------------

fn parse_file_record(bytes: &[u8]) -> Result<DafFileRecord, PckError> {
    if bytes.len() < DAF_RECORD_BYTES {
        return Err(PckError::Truncated {
            context: "DAF file record",
            needed: DAF_RECORD_BYTES,
            actual: bytes.len(),
        });
    }

    let id_word = trim_ascii(&bytes[0..DAF_ID_BYTES]);
    let file_type = id_word
        .split_once('/')
        .map(|(_, t)| t.trim().to_string())
        .unwrap_or_default();
    if id_word != "DAF/PCK" {
        return Err(PckError::UnsupportedDafId { id_word });
    }

    let binary_format = trim_ascii(
        &bytes[DAF_BINARY_FORMAT_OFFSET..DAF_BINARY_FORMAT_OFFSET + DAF_BINARY_FORMAT_BYTES],
    );
    let byte_order = match binary_format.as_str() {
        "LTL-IEEE" => DafByteOrder::LittleEndian,
        "BIG-IEEE" => DafByteOrder::BigEndian,
        _ => return Err(PckError::UnsupportedBinaryFormat { binary_format }),
    };

    let double_components = read_i32(byte_order, bytes, 8, "ND")?;
    let integer_components = read_i32(byte_order, bytes, 12, "NI")?;
    let internal_name = trim_ascii(&bytes[16..16 + DAF_INTERNAL_NAME_BYTES]);
    let forward_record = read_i32(byte_order, bytes, 76, "FWARD")?;
    let backward_record = read_i32(byte_order, bytes, 80, "BWARD")?;
    let free_address = read_i32(byte_order, bytes, 84, "FREE")?;

    if forward_record < 0 {
        return Err(PckError::InvalidField {
            field: "FWARD",
            value: forward_record,
        });
    }
    if backward_record < 0 {
        return Err(PckError::InvalidField {
            field: "BWARD",
            value: backward_record,
        });
    }

    Ok(DafFileRecord {
        id_word,
        file_type,
        double_components,
        integer_components,
        internal_name,
        forward_record,
        backward_record,
        free_address,
        byte_order,
        binary_format,
    })
}

fn read_i32(
    order: DafByteOrder,
    bytes: &[u8],
    offset: usize,
    field: &'static str,
) -> Result<i32, PckError> {
    let data = bytes.get(offset..offset + 4).ok_or(PckError::Truncated {
        context: field,
        needed: offset + 4,
        actual: bytes.len(),
    })?;
    let mut word = [0u8; 4];
    word.copy_from_slice(data);
    Ok(match order {
        DafByteOrder::LittleEndian => i32::from_le_bytes(word),
        DafByteOrder::BigEndian => i32::from_be_bytes(word),
    })
}

fn read_f64(
    order: DafByteOrder,
    bytes: &[u8],
    offset: usize,
    field: &'static str,
) -> Result<f64, PckError> {
    let data = bytes.get(offset..offset + 8).ok_or(PckError::Truncated {
        context: field,
        needed: offset + 8,
        actual: bytes.len(),
    })?;
    let mut word = [0u8; 8];
    word.copy_from_slice(data);
    Ok(match order {
        DafByteOrder::LittleEndian => f64::from_le_bytes(word),
        DafByteOrder::BigEndian => f64::from_be_bytes(word),
    })
}

fn read_daf_f64(
    bytes: &[u8],
    order: DafByteOrder,
    address: usize,
    field: &'static str,
) -> Result<f64, PckError> {
    if address == 0 {
        return Err(PckError::InvalidSegmentLayout { context: field });
    }
    let offset = (address - 1)
        .checked_mul(8)
        .ok_or(PckError::InvalidSegmentLayout { context: field })?;
    read_f64(order, bytes, offset, field)
}

fn read_summary_control_i32(
    order: DafByteOrder,
    bytes: &[u8],
    summary_offset: usize,
    word_index: usize,
    field: &'static str,
) -> Result<i32, PckError> {
    let value = read_f64(order, bytes, summary_offset + word_index * 8, field)?;
    if !value.is_finite()
        || value.fract() != 0.0
        || value < i32::MIN as f64
        || value > i32::MAX as f64
    {
        return Err(PckError::InvalidDoubleField { field, value });
    }
    Ok(value as i32)
}

fn validate_summary_record_pointer(record: i32, field: &'static str) -> Result<(), PckError> {
    if record < 0 || record == 1 {
        return Err(PckError::InvalidField {
            field,
            value: record,
        });
    }
    Ok(())
}

fn record_offset(record: i32, len: usize, context: &'static str) -> Result<usize, PckError> {
    if record <= 0 {
        return Err(PckError::InvalidField {
            field: context,
            value: record,
        });
    }
    let offset =
        (record as usize - 1)
            .checked_mul(DAF_RECORD_BYTES)
            .ok_or(PckError::InvalidField {
                field: context,
                value: record,
            })?;
    let needed = offset
        .checked_add(DAF_RECORD_BYTES)
        .ok_or(PckError::InvalidField {
            field: context,
            value: record,
        })?;
    if needed > len {
        return Err(PckError::Truncated {
            context,
            needed,
            actual: len,
        });
    }
    Ok(offset)
}

fn segment_start_address(segment: &PckSegmentDescriptor) -> Result<usize, PckError> {
    if segment.start_address <= 0 {
        return Err(PckError::InvalidField {
            field: "segment start address",
            value: segment.start_address,
        });
    }
    Ok(segment.start_address as usize)
}

fn segment_end_address(segment: &PckSegmentDescriptor) -> Result<usize, PckError> {
    let start = segment_start_address(segment)?;
    if segment.end_address <= 0 || (segment.end_address as usize) < start {
        return Err(PckError::InvalidField {
            field: "segment end address",
            value: segment.end_address,
        });
    }
    Ok(segment.end_address as usize)
}

fn f64_to_usize(value: f64, field: &'static str) -> Result<usize, PckError> {
    if !value.is_finite() || value.fract() != 0.0 || value < 0.0 || value > usize::MAX as f64 {
        return Err(PckError::InvalidDoubleField { field, value });
    }
    Ok(value as usize)
}

fn trim_ascii(bytes: &[u8]) -> String {
    let end = bytes
        .iter()
        .rposition(|&b| b != b' ' && b != 0)
        .map(|i| i + 1)
        .unwrap_or(0);
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn matrix_is_finite(m: &Mat3) -> bool {
    m.iter().all(|row| row.iter().all(|v| v.is_finite()))
}
