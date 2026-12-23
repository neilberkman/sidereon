//! IGS satellite metadata SINEX reader with dated satellite identity lookups.
//!
//! The IGS publishes one file, `igs_satellite_metadata.snx`, that names every
//! GNSS satellite by its Space Vehicle Number (SVN) and gives its COSPAR ID,
//! satellite catalog (NORAD) number, block type, PRN assignments over time,
//! orbital plane and slot, GLONASS frequency channel, mass, centre of mass,
//! equipment eccentricities and transmit power. [`SatelliteMetadata::parse`]
//! reads that text; the lookups answer "which satellite was `G04` on this
//! day" and its inverse, and report each change of satellite behind a PRN.
//!
//! # Format and reference
//!
//! The block layouts follow Steigenberger P, Montenbruck O (2024), *IGS
//! Satellite Metadata File Description*, version 1.10,
//! doi:10.57677/metadata-sinex. The line syntax (the `%=SNX` header line,
//! `+`/`-` block titles, `*` comment lines, the `%ENDSNX` footer line) and the
//! meaning of an all-zero epoch follow *SINEX - Solution (Software/technique)
//! INdependent EXchange Format*, version 2.02 (IERS, 2006).
//!
//! None of the reference implementations this crate reproduces reads these
//! blocks: RTKLIB has no reader for them, and the SINEX reader of Orekit
//! 13.1.10 covers the station, solution and bias blocks and
//! `SATELLITE/PHASE_CENTER` only. There is therefore no reference output to
//! compare with, and the reader follows the two documents above.
//!
//! # Epochs
//!
//! SINEX time tags are UTC. A validity interval is half-open: a row holds
//! from its `Valid_From` up to, but not including, its `Valid_To`. An all-zero
//! epoch (`0000:000:00000`) leaves that end of the interval open.
//!
//! # Strictness
//!
//! A file is read whole or not at all. Every row of a block this module models
//! must sit in the columns the format description gives; a row that does not,
//! a block that is not closed, a missing footer, two rows for one satellite
//! that hold at the same time, and two satellites on one PRN at the same time
//! each return a [`SatMetadataError`] naming the line. Blocks this module does
//! not model, `FILE/REFERENCE` and `FILE/COMMENT` among them, are kept line
//! for line in [`SatelliteMetadata::other_blocks`].
//!
//! ```
//! use sidereon_core::sat_metadata::{MetadataEpoch, SatelliteMetadata, Svn};
//! use sidereon_core::{GnssSatelliteId, GnssSystem};
//!
//! let text = "\
//! %=SNX 2.02 DLR 26:345:52596 DLR 78:053:00000 00:000:00000 P 00000 0
//! +SATELLITE/IDENTIFIER
//! *SVN_ COSPAR ID SatCat Block__________ Comment__________________________________
//!  G036 1994-016A  23027 GPS-IIA         Launched 1994-03-10; NAVSTAR 36
//!  G074 2018-109A  43873 GPS-IIIA        Launched 2018-12-23; NAVSTAR 77
//! -SATELLITE/IDENTIFIER
//! +SATELLITE/PRN
//! *SVN_ Valid_From____ Valid_To______ PRN Comment_________________________________
//!  G036 2019:194:00000 2019:282:00000 G04
//!  G074 2019:294:00000 0000:000:00000 G04
//! -SATELLITE/PRN
//! %ENDSNX
//! ";
//! let metadata = SatelliteMetadata::parse(text)?;
//! let g04 = GnssSatelliteId::new(GnssSystem::Gps, 4)?;
//! let svn = metadata
//!     .svn_at(g04, MetadataEpoch::from_calendar(2024, 1, 1, 0)?)
//!     .expect("G04 is assigned");
//! assert_eq!(svn, Svn::new(GnssSystem::Gps, 74)?);
//! assert_eq!(metadata.norad_id(svn), Some(43873));
//! assert_eq!(metadata.block(svn), Some("GPS-IIIA"));
//!
//! let changes = metadata.prn_reassignments(
//!     MetadataEpoch::new(2019, 1, 0)?,
//!     MetadataEpoch::new(2020, 1, 0)?,
//! );
//! assert_eq!(changes.len(), 1);
//! assert_eq!(changes[0].epoch, MetadataEpoch::new(2019, 294, 0)?);
//! assert_eq!(changes[0].from_svn.to_string(), "G036");
//! assert_eq!(changes[0].to_svn.to_string(), "G074");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use core::fmt;
use core::str::FromStr;
use std::collections::{BTreeMap, HashMap};

use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::astro::constants::units::MICROSECONDS_PER_SECOND_I64 as MICROSECONDS_PER_SECOND;
use crate::astro::passes::UtcInstant;
use crate::astro::time::civil::{civil_from_julian_day_number, days_in_month, is_leap_year};
use crate::astro::time::convert::UNIX_EPOCH_JDN;
use crate::astro::time::scales::julian_day_number;
use crate::id::{GnssSatelliteId, GnssSystem};

const SECONDS_PER_DAY: u32 = SECONDS_PER_DAY_I64 as u32;

const BLOCK_IDENTIFIER: &str = "SATELLITE/IDENTIFIER";
const BLOCK_PLANE: &str = "SATELLITE/PLANE";
const BLOCK_PRN: &str = "SATELLITE/PRN";
const BLOCK_FREQUENCY_CHANNEL: &str = "SATELLITE/FREQUENCY_CHANNEL";
const BLOCK_MASS: &str = "SATELLITE/MASS";
const BLOCK_COM: &str = "SATELLITE/COM";
const BLOCK_ECCENTRICITY: &str = "SATELLITE/ECCENTRICITY";
const BLOCK_TX_POWER: &str = "SATELLITE/TX_POWER";

/// Failure to read an IGS satellite metadata file, or to build one of this
/// module's values.
///
/// Line numbers are one-based.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SatMetadataError {
    /// The first line does not begin with `%=SNX`.
    #[error("line 1 is not a SINEX header line")]
    MissingHeader,
    /// A field of the `%=SNX` header line is not in its SINEX 2.02 layout.
    #[error("SINEX header line field {field}: {reason}")]
    InvalidHeader {
        /// The header field.
        field: &'static str,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// A line begins with a character other than the five SINEX defines
    /// (`%`, `*`, `+`, `-` and a blank).
    #[error("line {line} begins with a character SINEX does not define")]
    InvalidLineStart {
        /// The line.
        line: usize,
    },
    /// A `%` line that is neither the header on line 1 nor the `%ENDSNX`
    /// footer.
    #[error("line {line} is a '%' line that is neither the header nor the footer")]
    UnexpectedControlLine {
        /// The line.
        line: usize,
    },
    /// A data line outside every block.
    #[error("line {line} is a data line outside every block")]
    DataOutsideBlock {
        /// The line.
        line: usize,
    },
    /// A `+` or `-` line with no block name after it.
    #[error("line {line} is a block title with no name")]
    MissingBlockName {
        /// The line.
        line: usize,
    },
    /// A block begins before the block open at that line has ended.
    #[error("line {line} begins block {found} inside block {open}")]
    NestedBlock {
        /// The line that begins the inner block.
        line: usize,
        /// The block still open.
        open: String,
        /// The block the line begins.
        found: String,
    },
    /// A `-` line that does not end the block open at that line.
    #[error("line {line} ends block {found}, which is not the open block")]
    UnmatchedBlockEnd {
        /// The line.
        line: usize,
        /// The block name on the line.
        found: String,
        /// The block open at that line, when one is.
        open: Option<String>,
    },
    /// A block is still open at the footer line or at the end of the text.
    #[error("block {block}, begun at line {line}, is not closed")]
    UnterminatedBlock {
        /// The line that begins the block.
        line: usize,
        /// The block name.
        block: String,
    },
    /// A block this module models appears a second time.
    #[error("line {line} begins block {block} a second time")]
    DuplicateBlock {
        /// The line that begins the second block.
        line: usize,
        /// The block name.
        block: &'static str,
    },
    /// The text ends without a `%ENDSNX` footer line.
    #[error("the text has no %ENDSNX footer line")]
    MissingFooter,
    /// A line with content follows the `%ENDSNX` footer line.
    #[error("line {line} follows the %ENDSNX footer line")]
    ContentAfterFooter {
        /// The line.
        line: usize,
    },
    /// A field of a data line is not what the format description defines.
    #[error("line {line}: {block} field {field}: {reason}")]
    InvalidField {
        /// The line.
        line: usize,
        /// The block the line belongs to.
        block: &'static str,
        /// The field, as the format description labels it.
        field: &'static str,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// Two rows of one block give the same satellite a value over the same
    /// time.
    #[error("line {line}: {block} validity overlaps line {other_line} for the same satellite")]
    OverlappingValidity {
        /// The later of the two lines.
        line: usize,
        /// The earlier of the two lines.
        other_line: usize,
        /// The block both lines belong to.
        block: &'static str,
    },
    /// Two satellites hold one PRN over the same time.
    #[error("line {line}: {prn} is also assigned at line {other_line} over the same time")]
    OverlappingPrn {
        /// The later of the two lines.
        line: usize,
        /// The earlier of the two lines.
        other_line: usize,
        /// The PRN both lines assign.
        prn: GnssSatelliteId,
    },
    /// Two `SATELLITE/IDENTIFIER` rows carry the same SVN, COSPAR ID or
    /// satellite catalog number.
    #[error("line {line}: {field} repeats the value at line {other_line}")]
    DuplicateIdentifier {
        /// The later of the two lines.
        line: usize,
        /// The earlier of the two lines.
        other_line: usize,
        /// The repeated field.
        field: &'static str,
    },
    /// An epoch is not a date and time of day.
    #[error("invalid epoch: {reason}")]
    InvalidEpoch {
        /// What is wrong with it.
        reason: &'static str,
    },
    /// An SVN is not a constellation letter of the format description and a
    /// three-digit number.
    #[error("invalid SVN: {reason}")]
    InvalidSvn {
        /// What is wrong with it.
        reason: &'static str,
    },
}

/// A Space Vehicle Number: the constellation and three-digit number that
/// identify one spacecraft for its whole life (`G074`, `R802`).
///
/// The format description defines SVNs for GPS, GLONASS, Galileo, BeiDou,
/// QZSS and NavIC. For GLONASS the IGS number is the Russian spacecraft number
/// plus 100 for newer spacecraft, so that every number is unique.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Svn {
    system: GnssSystem,
    number: u16,
}

impl Svn {
    /// Builds an SVN from a constellation and a number in `0..=999`.
    ///
    /// Returns [`SatMetadataError::InvalidSvn`] for SBAS, for which the format
    /// description defines no SVN, and for a number above 999.
    pub fn new(system: GnssSystem, number: u16) -> Result<Self, SatMetadataError> {
        if system == GnssSystem::Sbas {
            return Err(SatMetadataError::InvalidSvn {
                reason: "the format description defines no SVN for this constellation",
            });
        }
        if number > 999 {
            return Err(SatMetadataError::InvalidSvn {
                reason: "number above 999",
            });
        }
        Ok(Self { system, number })
    }

    /// The constellation.
    #[must_use]
    pub const fn system(self) -> GnssSystem {
        self.system
    }

    /// The number after the constellation letter (`74` for `G074`).
    #[must_use]
    pub const fn number(self) -> u16 {
        self.number
    }
}

impl fmt::Display for Svn {
    /// Renders the four-character form the file uses, such as `G074`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{:03}", self.system.letter(), self.number)
    }
}

impl FromStr for Svn {
    type Err = SatMetadataError;

    /// Parses the four-character form: a constellation letter and three
    /// digits, with nothing before or after.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let bytes = text.as_bytes();
        if bytes.len() != 4 {
            return Err(SatMetadataError::InvalidSvn {
                reason: "not four characters",
            });
        }
        let system =
            GnssSystem::from_letter(char::from(bytes[0])).ok_or(SatMetadataError::InvalidSvn {
                reason: "unknown constellation letter",
            })?;
        let number = digits(&bytes[1..]).ok_or(SatMetadataError::InvalidSvn {
            reason: "number is not three digits",
        })?;
        // Three digits are at most 999.
        Self::new(system, number as u16)
    }
}

/// A UTC date and time of day to the second, as the file states its epochs:
/// year, day of year and second of day (`2019:294:00000`).
///
/// Values order by time. Second 86400 of a day names the midnight that begins
/// the next day and is stored as that midnight, so the two spellings compare
/// equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MetadataEpoch {
    year: u16,
    day_of_year: u16,
    second_of_day: u32,
}

impl MetadataEpoch {
    /// Builds an epoch from a year in `1..=9999`, a one-based day of that
    /// year and a second of day in `0..=86400`.
    ///
    /// Returns [`SatMetadataError::InvalidEpoch`] for a year outside that
    /// range, a day the year does not have, or a second above 86400.
    pub fn new(year: u16, day_of_year: u16, second_of_day: u32) -> Result<Self, SatMetadataError> {
        if !(1..=9999).contains(&year) {
            return Err(SatMetadataError::InvalidEpoch {
                reason: "year outside 1..=9999",
            });
        }
        if !(1..=days_in_year(year)).contains(&day_of_year) {
            return Err(SatMetadataError::InvalidEpoch {
                reason: "day of year outside the year",
            });
        }
        if second_of_day > SECONDS_PER_DAY {
            return Err(SatMetadataError::InvalidEpoch {
                reason: "second of day above 86400",
            });
        }
        if second_of_day == SECONDS_PER_DAY {
            let next_day = year_start_day_number(year) + i64::from(day_of_year);
            return Self::from_day_number(next_day, 0);
        }
        Ok(Self {
            year,
            day_of_year,
            second_of_day,
        })
    }

    /// Builds an epoch from a calendar date and a second of day in
    /// `0..=86400`.
    ///
    /// Returns [`SatMetadataError::InvalidEpoch`] for a date that does not
    /// exist and under the conditions of [`MetadataEpoch::new`].
    pub fn from_calendar(
        year: u16,
        month: u8,
        day: u8,
        second_of_day: u32,
    ) -> Result<Self, SatMetadataError> {
        if !(1..=9999).contains(&year) {
            return Err(SatMetadataError::InvalidEpoch {
                reason: "year outside 1..=9999",
            });
        }
        let month_days = days_in_month(i64::from(year), i64::from(month));
        if !(1..=month_days).contains(&i64::from(day)) {
            return Err(SatMetadataError::InvalidEpoch {
                reason: "no such calendar date",
            });
        }
        let day_number = julian_day_number(i32::from(year), i32::from(month), i32::from(day));
        let day_of_year = day_number - year_start_day_number(year) + 1;
        // A day of a four-digit year is at most 366.
        Self::new(year, day_of_year as u16, second_of_day)
    }

    /// The epoch holding a UTC instant, with the fraction of a second dropped.
    ///
    /// Every bound in the file is a whole second, so an instant lies inside a
    /// validity interval exactly when the epoch this returns does.
    ///
    /// Returns [`SatMetadataError::InvalidEpoch`] for an instant outside the
    /// years `1..=9999`.
    pub fn from_utc_instant(instant: UtcInstant) -> Result<Self, SatMetadataError> {
        let seconds = instant
            .unix_microseconds()
            .div_euclid(MICROSECONDS_PER_SECOND);
        let day_number = seconds.div_euclid(SECONDS_PER_DAY_I64) + UNIX_EPOCH_JDN;
        // The remainder of a division by 86400 is below 86400.
        let second_of_day = seconds.rem_euclid(SECONDS_PER_DAY_I64) as u32;
        Self::from_day_number(day_number, second_of_day)
    }

    /// The UTC instant of this epoch.
    #[must_use]
    pub fn to_utc_instant(self) -> UtcInstant {
        let days = self.day_number() - UNIX_EPOCH_JDN;
        let seconds = days * SECONDS_PER_DAY_I64 + i64::from(self.second_of_day);
        UtcInstant::from_unix_microseconds(seconds * MICROSECONDS_PER_SECOND)
    }

    /// The year.
    #[must_use]
    pub const fn year(self) -> u16 {
        self.year
    }

    /// The one-based day of the year.
    #[must_use]
    pub const fn day_of_year(self) -> u16 {
        self.day_of_year
    }

    /// The second of the day, in `0..=86399`.
    #[must_use]
    pub const fn second_of_day(self) -> u32 {
        self.second_of_day
    }

    /// The calendar date as `(year, month, day)`.
    #[must_use]
    pub fn calendar_date(self) -> (u16, u8, u8) {
        let (_, month, day) = civil_from_julian_day_number(self.day_number());
        // A month is at most 12 and a day at most 31.
        (self.year, month as u8, day as u8)
    }

    fn day_number(self) -> i64 {
        year_start_day_number(self.year) + i64::from(self.day_of_year) - 1
    }

    /// Whole seconds from a fixed origin, for comparing bounds.
    fn seconds(self) -> i64 {
        self.day_number() * SECONDS_PER_DAY_I64 + i64::from(self.second_of_day)
    }

    fn from_day_number(day_number: i64, second_of_day: u32) -> Result<Self, SatMetadataError> {
        let first = year_start_day_number(1);
        let last = year_start_day_number(9999) + i64::from(days_in_year(9999)) - 1;
        if !(first..=last).contains(&day_number) {
            return Err(SatMetadataError::InvalidEpoch {
                reason: "year outside 1..=9999",
            });
        }
        let (year, _, _) = civil_from_julian_day_number(day_number);
        // The day number is inside the years 1..=9999.
        let year = year as u16;
        let day_of_year = day_number - year_start_day_number(year) + 1;
        Ok(Self {
            year,
            // A day of a year is at most 366.
            day_of_year: day_of_year as u16,
            second_of_day,
        })
    }
}

impl fmt::Display for MetadataEpoch {
    /// Renders the file's `YYYY:DDD:SSSSS` form.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04}:{:03}:{:05}",
            self.year, self.day_of_year, self.second_of_day
        )
    }
}

impl FromStr for MetadataEpoch {
    type Err = SatMetadataError;

    /// Parses the file's `YYYY:DDD:SSSSS` form, with nothing before or after.
    ///
    /// The all-zero spelling an open bound uses is not an epoch and is
    /// rejected.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match epoch_field(text.as_bytes(), 4) {
            Ok(Some(epoch)) => Ok(epoch),
            Ok(None) => Err(SatMetadataError::InvalidEpoch {
                reason: "all-zero epoch marks an open bound",
            }),
            Err(reason) => Err(SatMetadataError::InvalidEpoch { reason }),
        }
    }
}

/// The half-open span of time a row holds for: from `start` up to, but not
/// including, `end`.
///
/// A bound of `None` is the all-zero epoch of the file and leaves that side
/// open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Validity {
    start: Option<MetadataEpoch>,
    end: Option<MetadataEpoch>,
}

impl Validity {
    /// The first epoch the row holds for (`Valid_From`); `None` when the row
    /// has no stated beginning.
    #[must_use]
    pub const fn start(self) -> Option<MetadataEpoch> {
        self.start
    }

    /// The first epoch the row no longer holds for (`Valid_To`); `None` when
    /// the row has no stated end.
    #[must_use]
    pub const fn end(self) -> Option<MetadataEpoch> {
        self.end
    }

    /// Whether the row holds at `epoch`.
    #[must_use]
    pub fn contains(self, epoch: MetadataEpoch) -> bool {
        self.start.is_none_or(|start| start <= epoch) && self.end.is_none_or(|end| epoch < end)
    }

    fn start_seconds(self) -> i64 {
        self.start.map_or(i64::MIN, MetadataEpoch::seconds)
    }

    fn end_seconds(self) -> i64 {
        self.end.map_or(i64::MAX, MetadataEpoch::seconds)
    }
}

/// The fields of the `%=SNX` header line this module reads.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SinexHeader {
    /// The SINEX format version as written (`2.02`).
    pub version: String,
    /// The agency that created the file.
    pub file_agency: String,
    /// When the file was created; `None` for an all-zero time.
    pub created: Option<MetadataEpoch>,
    /// The agency that provided the data.
    pub data_agency: String,
    /// The start of the data; `None` for an all-zero time.
    pub data_start: Option<MetadataEpoch>,
    /// The end of the data; `None` for an all-zero time.
    pub data_end: Option<MetadataEpoch>,
    /// The whole header line as written.
    pub line: String,
}

/// One `SATELLITE/IDENTIFIER` row: what identifies a satellite for its whole
/// life.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SatelliteIdentifier {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// The COSPAR ID (`2018-109A`); `None` when the field is filled with `-`.
    pub cospar_id: Option<String>,
    /// The satellite catalog (NORAD) number; `None` when the field is zero,
    /// which is how SINEX writes a missing number.
    pub norad_id: Option<u32>,
    /// The satellite block type (`GPS-IIR-M`, `GLO-K1B`, `GAL-2`); `None` when
    /// the field is filled with `-`.
    pub block: Option<String>,
    /// The comment. In the IGS file it gives the launch date and the name the
    /// satellite has in two-line element sets.
    pub comment: String,
    /// The line the row is on.
    pub line: usize,
}

/// One `SATELLITE/PRN` row: the PRN, or GLONASS slot, a satellite transmits
/// over a span of time.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PrnAssignment {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// When the assignment holds.
    pub validity: Validity,
    /// The RINEX satellite identifier.
    pub prn: GnssSatelliteId,
    /// The comment.
    pub comment: String,
    /// The line the row is on.
    pub line: usize,
}

/// One `SATELLITE/PLANE` row: a satellite's orbital plane and slot over a
/// span of time.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OrbitalSlot {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// When the row holds.
    pub validity: Validity,
    /// The orbital plane: a digit for a regular plane, `X` for an irregular
    /// one, `I` for an inclined geosynchronous orbit and `G` for a
    /// geostationary one.
    pub plane: char,
    /// The slot in the plane, a longitude for `I` and `G` planes, or `REPOS`
    /// while the satellite is being repositioned. Empty when the file gives
    /// none.
    pub slot: String,
    /// The comment.
    pub comment: String,
    /// The line the row is on.
    pub line: usize,
}

/// One `SATELLITE/FREQUENCY_CHANNEL` row: the frequency channel number of a
/// GLONASS satellite's FDMA signals over a span of time.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrequencyChannel {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// When the row holds.
    pub validity: Validity,
    /// The channel number `k`, in `-7..=24`.
    pub channel: i8,
    /// The comment.
    pub comment: String,
    /// The line the row is on.
    pub line: usize,
}

/// One `SATELLITE/MASS` row: a satellite's mass over a span of time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SatelliteMass {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// When the row holds.
    pub validity: Validity,
    /// The mass in kilograms, positive.
    pub mass_kg: f64,
    /// The comment.
    pub comment: String,
    /// The line the row is on.
    pub line: usize,
}

/// One `SATELLITE/COM` row: a satellite's centre of mass in the spacecraft
/// reference frame over a span of time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CenterOfMass {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// When the row holds.
    pub validity: Validity,
    /// The X, Y and Z coordinates in metres.
    pub position_m: [f64; 3],
    /// The comment.
    pub comment: String,
    /// The line the row is on.
    pub line: usize,
}

/// The SINEX technique code of a `SATELLITE/ECCENTRICITY` row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Technique {
    /// `D`: DORIS.
    Doris,
    /// `L`: satellite laser ranging.
    Slr,
    /// `P`: GNSS.
    Gnss,
}

/// One `SATELLITE/ECCENTRICITY` row: where a transmit antenna's reference
/// point or a laser retroreflector array sits in the spacecraft reference
/// frame.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Eccentricity {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// The sensor name. For a GNSS transmit antenna the IGS file gives the
    /// satellite antenna type of the IGS ANTEX file (`BLOCK IIR-M`,
    /// `GLONASS-M`, `GALILEO-2`).
    pub equipment: String,
    /// The technique the sensor serves.
    pub technique: Technique,
    /// The X, Y and Z coordinates in metres.
    pub position_m: [f64; 3],
    /// The comment.
    pub comment: String,
    /// The line the row is on.
    pub line: usize,
}

/// One `SATELLITE/TX_POWER` row: a satellite's total transmit power over a
/// span of time.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TransmitPower {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// When the row holds.
    pub validity: Validity,
    /// The total transmit power in watts.
    pub power_w: u16,
    /// The comment.
    pub comment: String,
    /// The line the row is on.
    pub line: usize,
}

/// A block this module does not model, kept as written.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RawBlock {
    /// The block name: the first word of the title line, without the leading
    /// `+`.
    pub name: String,
    /// The title line as written, with its leading `+` and with anything that
    /// follows the name, such as the `L COVA` of
    /// `+SOLUTION/MATRIX_ESTIMATE L COVA`, without the line terminator.
    pub title: String,
    /// The line of the block's title.
    pub line: usize,
    /// Every line between the title line and the end line, comment lines
    /// included, without line terminators.
    pub lines: Vec<String>,
}

/// A change of the satellite behind a PRN.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PrnReassignment {
    /// The PRN.
    pub prn: GnssSatelliteId,
    /// When `to_svn` began to hold the PRN.
    pub epoch: MetadataEpoch,
    /// The satellite that held the PRN before.
    pub from_svn: Svn,
    /// When `from_svn` stopped holding the PRN. It equals `epoch` for a
    /// change from one second to the next and is earlier when no satellite
    /// held the PRN in between.
    pub from_end: MetadataEpoch,
    /// The satellite that holds the PRN from `epoch`.
    pub to_svn: Svn,
}

/// What the file says of one satellite at one epoch.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SatelliteIdentity {
    /// The Space Vehicle Number.
    pub svn: Svn,
    /// The PRN the satellite holds at the epoch.
    pub prn: Option<GnssSatelliteId>,
    /// The COSPAR ID.
    pub cospar_id: Option<String>,
    /// The satellite catalog (NORAD) number.
    pub norad_id: Option<u32>,
    /// The satellite block type.
    pub block: Option<String>,
    /// The launch date; see [`SatelliteMetadata::launch_date`].
    pub launch_date: Option<MetadataEpoch>,
    /// When the satellite's last PRN assignment ended; see
    /// [`SatelliteMetadata::decommission_epoch`].
    pub decommission_epoch: Option<MetadataEpoch>,
    /// The mass in kilograms at the epoch.
    pub mass_kg: Option<f64>,
    /// The total transmit power in watts at the epoch.
    pub tx_power_w: Option<u16>,
    /// The GLONASS frequency channel number at the epoch.
    pub frequency_channel: Option<i8>,
}

/// A parsed IGS satellite metadata file.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteMetadata {
    header: SinexHeader,
    identifiers: Vec<SatelliteIdentifier>,
    orbital_slots: Vec<OrbitalSlot>,
    prn_assignments: Vec<PrnAssignment>,
    frequency_channels: Vec<FrequencyChannel>,
    masses: Vec<SatelliteMass>,
    centers_of_mass: Vec<CenterOfMass>,
    eccentricities: Vec<Eccentricity>,
    transmit_powers: Vec<TransmitPower>,
    other_blocks: Vec<RawBlock>,
}

impl SatelliteMetadata {
    /// Reads the text of an IGS satellite metadata file.
    ///
    /// Lines may end in LF or CRLF. See the [module documentation](self) for
    /// what is checked; the first departure found returns its
    /// [`SatMetadataError`].
    pub fn parse(text: &str) -> Result<Self, SatMetadataError> {
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(index, line)| (index + 1, line));
        let (_, first) = lines.next().ok_or(SatMetadataError::MissingHeader)?;
        let mut metadata = Self {
            header: parse_header(first)?,
            identifiers: Vec::new(),
            orbital_slots: Vec::new(),
            prn_assignments: Vec::new(),
            frequency_channels: Vec::new(),
            masses: Vec::new(),
            centers_of_mass: Vec::new(),
            eccentricities: Vec::new(),
            transmit_powers: Vec::new(),
            other_blocks: Vec::new(),
        };

        let mut open: Option<OpenBlock> = None;
        let mut seen: Vec<ModelledBlock> = Vec::new();
        let mut footer = false;
        for (line, content) in lines {
            if footer {
                if !content.trim().is_empty() {
                    return Err(SatMetadataError::ContentAfterFooter { line });
                }
                continue;
            }
            match content.as_bytes().first() {
                Some(b'%') => {
                    if content.trim_end_matches(' ') != "%ENDSNX" {
                        return Err(SatMetadataError::UnexpectedControlLine { line });
                    }
                    if let Some(block) = open.take() {
                        return Err(block.unterminated());
                    }
                    footer = true;
                }
                Some(b'+') => {
                    let name = block_name(content, line)?;
                    if let Some(block) = &open {
                        return Err(SatMetadataError::NestedBlock {
                            line,
                            open: block.name().to_string(),
                            found: name.to_string(),
                        });
                    }
                    open = Some(match ModelledBlock::from_name(name) {
                        Some(block) => {
                            if seen.contains(&block) {
                                return Err(SatMetadataError::DuplicateBlock {
                                    line,
                                    block: block.name(),
                                });
                            }
                            seen.push(block);
                            OpenBlock::Modelled { block, line }
                        }
                        None => OpenBlock::Raw(RawBlock {
                            name: name.to_string(),
                            title: content.to_string(),
                            line,
                            lines: Vec::new(),
                        }),
                    });
                }
                Some(b'-') => {
                    let name = block_name(content, line)?;
                    match open.take() {
                        Some(block) if block.name() == name => {
                            if let OpenBlock::Raw(raw) = block {
                                metadata.other_blocks.push(raw);
                            }
                        }
                        other => {
                            return Err(SatMetadataError::UnmatchedBlockEnd {
                                line,
                                found: name.to_string(),
                                open: other.map(|block| block.name().to_string()),
                            });
                        }
                    }
                }
                // A comment line, or a line with nothing on it.
                Some(b'*') | None => {
                    if let Some(OpenBlock::Raw(raw)) = &mut open {
                        raw.lines.push(content.to_string());
                    }
                }
                Some(b' ') => match &mut open {
                    Some(OpenBlock::Raw(raw)) => raw.lines.push(content.to_string()),
                    Some(OpenBlock::Modelled { block, .. }) => {
                        if !content.trim().is_empty() {
                            metadata.read_row(*block, line, content)?;
                        }
                    }
                    None => {
                        if !content.trim().is_empty() {
                            return Err(SatMetadataError::DataOutsideBlock { line });
                        }
                    }
                },
                Some(_) => return Err(SatMetadataError::InvalidLineStart { line }),
            }
        }
        if let Some(block) = open {
            return Err(block.unterminated());
        }
        if !footer {
            return Err(SatMetadataError::MissingFooter);
        }
        metadata.check_consistency()?;
        Ok(metadata)
    }

    fn read_row(
        &mut self,
        block: ModelledBlock,
        line: usize,
        text: &str,
    ) -> Result<(), SatMetadataError> {
        let row = Row::new(block.name(), line, text)?;
        match block {
            ModelledBlock::Identifier => self.identifiers.push(row.identifier()?),
            ModelledBlock::Plane => self.orbital_slots.push(row.orbital_slot()?),
            ModelledBlock::Prn => self.prn_assignments.push(row.prn_assignment()?),
            ModelledBlock::FrequencyChannel => {
                self.frequency_channels.push(row.frequency_channel()?);
            }
            ModelledBlock::Mass => self.masses.push(row.mass()?),
            ModelledBlock::Com => self.centers_of_mass.push(row.center_of_mass()?),
            ModelledBlock::Eccentricity => self.eccentricities.push(row.eccentricity()?),
            ModelledBlock::TxPower => self.transmit_powers.push(row.transmit_power()?),
        }
        Ok(())
    }

    /// Checks what no single row can show: repeated identifiers, and rows
    /// that hold at the same time.
    fn check_consistency(&self) -> Result<(), SatMetadataError> {
        let mut seen_svn: HashMap<Svn, usize> = HashMap::with_capacity(self.identifiers.len());
        let mut seen_cospar: HashMap<&str, usize> = HashMap::with_capacity(self.identifiers.len());
        let mut seen_norad: HashMap<u32, usize> = HashMap::with_capacity(self.identifiers.len());
        for row in &self.identifiers {
            let mut earliest: Option<(usize, &'static str)> = None;
            let mut consider = |other_line: usize, field: &'static str| {
                if earliest.is_none_or(|(best_line, _)| other_line < best_line) {
                    earliest = Some((other_line, field));
                }
            };
            if let Some(&other_line) = seen_svn.get(&row.svn) {
                consider(other_line, "SVN");
            }
            if let Some(cospar_id) = row.cospar_id.as_deref() {
                if let Some(&other_line) = seen_cospar.get(cospar_id) {
                    consider(other_line, "COSPAR ID");
                }
            }
            if let Some(norad_id) = row.norad_id {
                if let Some(&other_line) = seen_norad.get(&norad_id) {
                    consider(other_line, "SatCat");
                }
            }
            if let Some((other_line, field)) = earliest {
                return Err(SatMetadataError::DuplicateIdentifier {
                    line: row.line,
                    other_line,
                    field,
                });
            }
            seen_svn.insert(row.svn, row.line);
            if let Some(cospar_id) = row.cospar_id.as_deref() {
                seen_cospar.insert(cospar_id, row.line);
            }
            if let Some(norad_id) = row.norad_id {
                seen_norad.insert(norad_id, row.line);
            }
        }
        check_overlaps(BLOCK_PLANE, &self.orbital_slots)?;
        check_overlaps(BLOCK_PRN, &self.prn_assignments)?;
        check_overlaps(BLOCK_FREQUENCY_CHANNEL, &self.frequency_channels)?;
        check_overlaps(BLOCK_MASS, &self.masses)?;
        check_overlaps(BLOCK_COM, &self.centers_of_mass)?;
        check_overlaps(BLOCK_TX_POWER, &self.transmit_powers)?;
        let mut by_prn: BTreeMap<GnssSatelliteId, BTreeMap<i64, (i64, usize)>> = BTreeMap::new();
        for row in &self.prn_assignments {
            if let Some(other_line) =
                record_non_overlapping(&mut by_prn, row.prn, row.validity, row.line)
            {
                return Err(SatMetadataError::OverlappingPrn {
                    line: row.line,
                    other_line,
                    prn: row.prn,
                });
            }
        }
        Ok(())
    }

    /// The `%=SNX` header line.
    #[must_use]
    pub fn header(&self) -> &SinexHeader {
        &self.header
    }

    /// The `SATELLITE/IDENTIFIER` rows, in file order.
    #[must_use]
    pub fn identifiers(&self) -> &[SatelliteIdentifier] {
        &self.identifiers
    }

    /// The `SATELLITE/PLANE` rows, in file order.
    #[must_use]
    pub fn orbital_slots(&self) -> &[OrbitalSlot] {
        &self.orbital_slots
    }

    /// The `SATELLITE/PRN` rows, in file order.
    #[must_use]
    pub fn prn_assignments(&self) -> &[PrnAssignment] {
        &self.prn_assignments
    }

    /// The `SATELLITE/FREQUENCY_CHANNEL` rows, in file order.
    #[must_use]
    pub fn frequency_channels(&self) -> &[FrequencyChannel] {
        &self.frequency_channels
    }

    /// The `SATELLITE/MASS` rows, in file order.
    #[must_use]
    pub fn masses(&self) -> &[SatelliteMass] {
        &self.masses
    }

    /// The `SATELLITE/COM` rows, in file order.
    #[must_use]
    pub fn centers_of_mass(&self) -> &[CenterOfMass] {
        &self.centers_of_mass
    }

    /// The `SATELLITE/ECCENTRICITY` rows, in file order.
    #[must_use]
    pub fn eccentricities(&self) -> &[Eccentricity] {
        &self.eccentricities
    }

    /// The `SATELLITE/TX_POWER` rows, in file order.
    #[must_use]
    pub fn transmit_powers(&self) -> &[TransmitPower] {
        &self.transmit_powers
    }

    /// Every block this module does not model, in file order, as written.
    #[must_use]
    pub fn other_blocks(&self) -> &[RawBlock] {
        &self.other_blocks
    }

    /// The `SATELLITE/IDENTIFIER` row of a satellite.
    #[must_use]
    pub fn identifier(&self, svn: Svn) -> Option<&SatelliteIdentifier> {
        self.identifiers.iter().find(|row| row.svn == svn)
    }

    /// A satellite's COSPAR ID.
    #[must_use]
    pub fn cospar_id(&self, svn: Svn) -> Option<&str> {
        self.identifier(svn)?.cospar_id.as_deref()
    }

    /// A satellite's catalog (NORAD) number.
    #[must_use]
    pub fn norad_id(&self, svn: Svn) -> Option<u32> {
        self.identifier(svn)?.norad_id
    }

    /// A satellite's block type (`GPS-IIR-M`, `GLO-K1B`, `GAL-2`).
    #[must_use]
    pub fn block(&self, svn: Svn) -> Option<&str> {
        self.identifier(svn)?.block.as_deref()
    }

    /// The satellite with a catalog (NORAD) number.
    #[must_use]
    pub fn svn_for_norad_id(&self, norad_id: u32) -> Option<Svn> {
        self.identifiers
            .iter()
            .find(|row| row.norad_id == Some(norad_id))
            .map(|row| row.svn)
    }

    /// The satellite with a COSPAR ID.
    #[must_use]
    pub fn svn_for_cospar_id(&self, cospar_id: &str) -> Option<Svn> {
        self.identifiers
            .iter()
            .find(|row| row.cospar_id.as_deref() == Some(cospar_id))
            .map(|row| row.svn)
    }

    /// A satellite's launch date, as the midnight that begins the day.
    ///
    /// The format has no launch field. The IGS file begins each
    /// `SATELLITE/IDENTIFIER` comment with `Launched YYYY-MM-DD`, and this
    /// reads that date. It is `None` for a comment that begins otherwise or
    /// names a date that does not exist.
    #[must_use]
    pub fn launch_date(&self, svn: Svn) -> Option<MetadataEpoch> {
        launch_date(&self.identifier(svn)?.comment)
    }

    /// When a satellite's last PRN assignment ended.
    ///
    /// The format has no decommission field. In SINEX 2.02 a satellite has
    /// one span of time, which ends when it is "decommissioned from active
    /// service". In this format that span is in the `SATELLITE/PRN` block,
    /// where a satellite may have several, and this is the end of the latest
    /// of them. It is `None` for a satellite with no PRN row, and for one
    /// whose latest assignment is still open.
    ///
    /// A later release of the file can show a new assignment after this
    /// epoch: GPS satellites held in reserve have been given PRNs again.
    #[must_use]
    pub fn decommission_epoch(&self, svn: Svn) -> Option<MetadataEpoch> {
        let mut latest: Option<&PrnAssignment> = None;
        for row in self.prn_assignments.iter().filter(|row| row.svn == svn) {
            if latest
                .is_none_or(|kept| kept.validity.start_seconds() < row.validity.start_seconds())
            {
                latest = Some(row);
            }
        }
        latest?.validity.end
    }

    /// The PRN a satellite holds at an epoch.
    #[must_use]
    pub fn prn_at(&self, svn: Svn, epoch: MetadataEpoch) -> Option<GnssSatelliteId> {
        self.prn_assignments
            .iter()
            .find(|row| row.svn == svn && row.validity.contains(epoch))
            .map(|row| row.prn)
    }

    /// The satellite that holds a PRN at an epoch.
    #[must_use]
    pub fn svn_at(&self, prn: GnssSatelliteId, epoch: MetadataEpoch) -> Option<Svn> {
        self.prn_assignments
            .iter()
            .find(|row| row.prn == prn && row.validity.contains(epoch))
            .map(|row| row.svn)
    }

    /// Every assignment of a PRN, earliest first.
    #[must_use]
    pub fn prn_history(&self, prn: GnssSatelliteId) -> Vec<&PrnAssignment> {
        let mut history: Vec<&PrnAssignment> = self
            .prn_assignments
            .iter()
            .filter(|row| row.prn == prn)
            .collect();
        history.sort_by_key(|row| row.validity.start_seconds());
        history
    }

    /// Every change of the satellite behind a PRN whose epoch lies in the
    /// half-open span from `start` up to, but not including, `end`.
    ///
    /// A change is an assignment of a PRN to a satellite other than the one
    /// that held it last, and its epoch is the beginning of that assignment.
    /// The first assignment a PRN ever has is not a change, and neither is a
    /// satellite taking back a PRN no other satellite held in between. The
    /// result is ordered by epoch, then by PRN.
    #[must_use]
    pub fn prn_reassignments(
        &self,
        start: MetadataEpoch,
        end: MetadataEpoch,
    ) -> Vec<PrnReassignment> {
        let mut prns: Vec<GnssSatelliteId> =
            self.prn_assignments.iter().map(|row| row.prn).collect();
        prns.sort_unstable();
        prns.dedup();

        let mut changes = Vec::new();
        for prn in prns {
            let history = self.prn_history(prn);
            for pair in history.windows(2) {
                let (before, after) = (pair[0], pair[1]);
                if before.svn == after.svn {
                    continue;
                }
                let (Some(from_end), Some(epoch)) = (before.validity.end, after.validity.start)
                else {
                    continue;
                };
                if start <= epoch && epoch < end {
                    changes.push(PrnReassignment {
                        prn,
                        epoch,
                        from_svn: before.svn,
                        from_end,
                        to_svn: after.svn,
                    });
                }
            }
        }
        changes.sort_by_key(|change| (change.epoch, change.prn));
        changes
    }

    /// A satellite's orbital plane and slot at an epoch.
    #[must_use]
    pub fn orbital_slot_at(&self, svn: Svn, epoch: MetadataEpoch) -> Option<&OrbitalSlot> {
        self.orbital_slots
            .iter()
            .find(|row| row.svn == svn && row.validity.contains(epoch))
    }

    /// A GLONASS satellite's frequency channel number at an epoch.
    #[must_use]
    pub fn frequency_channel_at(&self, svn: Svn, epoch: MetadataEpoch) -> Option<i8> {
        self.frequency_channels
            .iter()
            .find(|row| row.svn == svn && row.validity.contains(epoch))
            .map(|row| row.channel)
    }

    /// A satellite's mass in kilograms at an epoch.
    #[must_use]
    pub fn mass_kg_at(&self, svn: Svn, epoch: MetadataEpoch) -> Option<f64> {
        self.masses
            .iter()
            .find(|row| row.svn == svn && row.validity.contains(epoch))
            .map(|row| row.mass_kg)
    }

    /// A satellite's centre of mass at an epoch: X, Y and Z in metres in the
    /// spacecraft reference frame.
    #[must_use]
    pub fn center_of_mass_at(&self, svn: Svn, epoch: MetadataEpoch) -> Option<[f64; 3]> {
        self.centers_of_mass
            .iter()
            .find(|row| row.svn == svn && row.validity.contains(epoch))
            .map(|row| row.position_m)
    }

    /// A satellite's total transmit power in watts at an epoch.
    #[must_use]
    pub fn tx_power_w_at(&self, svn: Svn, epoch: MetadataEpoch) -> Option<u16> {
        self.transmit_powers
            .iter()
            .find(|row| row.svn == svn && row.validity.contains(epoch))
            .map(|row| row.power_w)
    }

    /// A satellite's `SATELLITE/ECCENTRICITY` rows, in file order.
    pub fn eccentricities_of(&self, svn: Svn) -> impl Iterator<Item = &Eccentricity> {
        self.eccentricities.iter().filter(move |row| row.svn == svn)
    }

    /// What the file says of a satellite at an epoch.
    ///
    /// Returns `None` for a satellite with neither a `SATELLITE/IDENTIFIER`
    /// row nor a `SATELLITE/PRN` row.
    #[must_use]
    pub fn identity_at(&self, svn: Svn, epoch: MetadataEpoch) -> Option<SatelliteIdentity> {
        let identifier = self.identifier(svn);
        if identifier.is_none() && !self.prn_assignments.iter().any(|row| row.svn == svn) {
            return None;
        }
        Some(SatelliteIdentity {
            svn,
            prn: self.prn_at(svn, epoch),
            cospar_id: identifier.and_then(|row| row.cospar_id.clone()),
            norad_id: identifier.and_then(|row| row.norad_id),
            block: identifier.and_then(|row| row.block.clone()),
            launch_date: identifier.and_then(|row| launch_date(&row.comment)),
            decommission_epoch: self.decommission_epoch(svn),
            mass_kg: self.mass_kg_at(svn, epoch),
            tx_power_w: self.tx_power_w_at(svn, epoch),
            frequency_channel: self.frequency_channel_at(svn, epoch),
        })
    }

    /// What the file says of the satellite that holds a PRN at an epoch.
    #[must_use]
    pub fn identity_for_prn_at(
        &self,
        prn: GnssSatelliteId,
        epoch: MetadataEpoch,
    ) -> Option<SatelliteIdentity> {
        self.identity_at(self.svn_at(prn, epoch)?, epoch)
    }

    /// Every satellite that holds a PRN at an epoch, ordered by PRN.
    #[must_use]
    pub fn satellites_at(&self, epoch: MetadataEpoch) -> Vec<SatelliteIdentity> {
        let mut held: Vec<&PrnAssignment> = self
            .prn_assignments
            .iter()
            .filter(|row| row.validity.contains(epoch))
            .collect();
        held.sort_by_key(|row| row.prn);
        held.into_iter()
            .filter_map(|row| self.identity_at(row.svn, epoch))
            .collect()
    }
}

/// The blocks this module reads into typed rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelledBlock {
    Identifier,
    Plane,
    Prn,
    FrequencyChannel,
    Mass,
    Com,
    Eccentricity,
    TxPower,
}

impl ModelledBlock {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            BLOCK_IDENTIFIER => Self::Identifier,
            BLOCK_PLANE => Self::Plane,
            BLOCK_PRN => Self::Prn,
            BLOCK_FREQUENCY_CHANNEL => Self::FrequencyChannel,
            BLOCK_MASS => Self::Mass,
            BLOCK_COM => Self::Com,
            BLOCK_ECCENTRICITY => Self::Eccentricity,
            BLOCK_TX_POWER => Self::TxPower,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Identifier => BLOCK_IDENTIFIER,
            Self::Plane => BLOCK_PLANE,
            Self::Prn => BLOCK_PRN,
            Self::FrequencyChannel => BLOCK_FREQUENCY_CHANNEL,
            Self::Mass => BLOCK_MASS,
            Self::Com => BLOCK_COM,
            Self::Eccentricity => BLOCK_ECCENTRICITY,
            Self::TxPower => BLOCK_TX_POWER,
        }
    }
}

/// The block a line falls in.
enum OpenBlock {
    Modelled { block: ModelledBlock, line: usize },
    Raw(RawBlock),
}

impl OpenBlock {
    fn name(&self) -> &str {
        match self {
            Self::Modelled { block, .. } => block.name(),
            Self::Raw(raw) => &raw.name,
        }
    }

    fn unterminated(&self) -> SatMetadataError {
        let line = match self {
            Self::Modelled { line, .. } => *line,
            Self::Raw(raw) => raw.line,
        };
        SatMetadataError::UnterminatedBlock {
            line,
            block: self.name().to_string(),
        }
    }
}

/// The name on a `+` or `-` title line: the first word after the marker.
fn block_name(text: &str, line: usize) -> Result<&str, SatMetadataError> {
    text.get(1..)
        .and_then(|rest| rest.split_whitespace().next())
        .ok_or(SatMetadataError::MissingBlockName { line })
}

/// A row with a validity interval, keyed by satellite.
trait Timed {
    fn svn(&self) -> Svn;
    fn validity(&self) -> Validity;
    fn line(&self) -> usize;
}

macro_rules! timed {
    ($($row:ty),+ $(,)?) => {
        $(impl Timed for $row {
            fn svn(&self) -> Svn {
                self.svn
            }
            fn validity(&self) -> Validity {
                self.validity
            }
            fn line(&self) -> usize {
                self.line
            }
        })+
    };
}

timed!(
    OrbitalSlot,
    PrnAssignment,
    FrequencyChannel,
    SatelliteMass,
    CenterOfMass,
    TransmitPower,
);

/// Reports the first row, in file order, that holds at the same time as an
/// earlier row of the same satellite.
fn check_overlaps<T: Timed>(block: &'static str, rows: &[T]) -> Result<(), SatMetadataError> {
    let mut by_svn: BTreeMap<Svn, BTreeMap<i64, (i64, usize)>> = BTreeMap::new();
    for row in rows {
        if let Some(other_line) =
            record_non_overlapping(&mut by_svn, row.svn(), row.validity(), row.line())
        {
            return Err(SatMetadataError::OverlappingValidity {
                line: row.line(),
                other_line,
                block,
            });
        }
    }
    Ok(())
}

/// Inserts a non-empty half-open interval into the disjoint interval set for
/// `key`, or returns the earliest file line among previously inserted intervals
/// that overlap it.
fn record_non_overlapping<K: Ord>(
    by_key: &mut BTreeMap<K, BTreeMap<i64, (i64, usize)>>,
    key: K,
    validity: Validity,
    line: usize,
) -> Option<usize> {
    let start = validity.start_seconds();
    let end = validity.end_seconds();
    let intervals = by_key.entry(key).or_default();
    let mut earliest: Option<usize> = None;
    if let Some((_, &(prev_end, prev_line))) = intervals.range(..start).next_back() {
        if prev_end > start {
            earliest = Some(prev_line);
        }
    }
    for (_, &(_, other_line)) in intervals.range(start..end) {
        earliest = Some(earliest.map_or(other_line, |current| current.min(other_line)));
    }
    if earliest.is_some() {
        return earliest;
    }
    intervals.insert(start, (end, line));
    None
}

/// One data line of a modelled block, read by column.
struct Row<'a> {
    block: &'static str,
    line: usize,
    bytes: &'a [u8],
}

impl<'a> Row<'a> {
    /// Columns are byte offsets, which line up with characters only in ASCII
    /// text, so a line with anything else is not read.
    fn new(block: &'static str, line: usize, text: &'a str) -> Result<Self, SatMetadataError> {
        let row = Self {
            block,
            line,
            bytes: text.as_bytes(),
        };
        if !text.is_ascii() {
            return Err(row.invalid("line", "not ASCII"));
        }
        Ok(row)
    }

    fn invalid(&self, field: &'static str, reason: &'static str) -> SatMetadataError {
        SatMetadataError::InvalidField {
            line: self.line,
            block: self.block,
            field,
            reason,
        }
    }

    /// The columns `start..end`, cut short where the line ends first.
    fn columns(&self, start: usize, end: usize) -> &'a [u8] {
        let end = end.min(self.bytes.len());
        self.bytes.get(start..end).unwrap_or_default()
    }

    /// Checks that a column between two fields is blank.
    fn separator(&self, column: usize, field: &'static str) -> Result<(), SatMetadataError> {
        match self.bytes.get(column) {
            None | Some(b' ') => Ok(()),
            Some(_) => Err(self.invalid(field, "runs into the column that separates fields")),
        }
    }

    /// The text from a column to the end of the line, without the blanks
    /// around it.
    fn comment(&self, start: usize) -> String {
        String::from_utf8_lossy(self.columns(start, usize::MAX))
            .trim()
            .to_string()
    }

    /// The `1X,A4` SVN every row begins with.
    fn svn(&self) -> Result<Svn, SatMetadataError> {
        self.separator(0, "SVN")?;
        let field = self.columns(1, 5);
        let letter = field.first().copied().map(char::from);
        let system = match letter {
            Some('G') => GnssSystem::Gps,
            Some('R') => GnssSystem::Glonass,
            Some('E') => GnssSystem::Galileo,
            Some('C') => GnssSystem::BeiDou,
            Some('J') => GnssSystem::Qzss,
            Some('I') => GnssSystem::Navic,
            _ => return Err(self.invalid("SVN", "constellation letter is not one of GRECJI")),
        };
        let number = field
            .get(1..4)
            .and_then(digits)
            .ok_or_else(|| self.invalid("SVN", "number is not three digits"))?;
        self.separator(5, "SVN")?;
        Ok(Svn {
            system,
            // Three digits are at most 999.
            number: number as u16,
        })
    }

    /// The two `YYYY:DDD:SSSSS` epochs that follow the SVN of a timed row.
    fn validity(&self) -> Result<Validity, SatMetadataError> {
        let start = epoch_field(self.columns(6, 20), 4)
            .map_err(|reason| self.invalid("Valid_From", reason))?;
        self.separator(20, "Valid_From")?;
        let end = epoch_field(self.columns(21, 35), 4)
            .map_err(|reason| self.invalid("Valid_To", reason))?;
        self.separator(35, "Valid_To")?;
        if let (Some(start), Some(end)) = (start, end) {
            if end <= start {
                return Err(self.invalid("Valid_To", "not after Valid_From"));
            }
        }
        Ok(Validity { start, end })
    }

    /// An integer field: digits, with a leading `-` where `signed`, set off
    /// by blanks.
    fn integer(
        &self,
        start: usize,
        end: usize,
        signed: bool,
        field: &'static str,
    ) -> Result<i64, SatMetadataError> {
        let text = trim_blanks(self.columns(start, end));
        let (negative, magnitude) = match text.split_first() {
            Some((b'-', rest)) if signed => (true, rest),
            _ => (false, text),
        };
        let magnitude = digits(magnitude).ok_or_else(|| {
            self.invalid(
                field,
                if text.is_empty() {
                    "blank"
                } else {
                    "not an integer"
                },
            )
        })?;
        let magnitude = i64::from(magnitude);
        Ok(if negative { -magnitude } else { magnitude })
    }

    /// A fixed-point field: digits with a decimal point and an optional
    /// leading `-`, set off by blanks.
    ///
    /// A number written without its decimal point is rejected: a Fortran
    /// `F9.3` read would place the point three digits from the right, and the
    /// text alone does not say which value was meant.
    fn decimal(
        &self,
        start: usize,
        end: usize,
        field: &'static str,
    ) -> Result<f64, SatMetadataError> {
        let text = trim_blanks(self.columns(start, end));
        if text.is_empty() {
            return Err(self.invalid(field, "blank"));
        }
        let magnitude = text.strip_prefix(b"-").unwrap_or(text);
        let points = magnitude.iter().filter(|byte| **byte == b'.').count();
        let digit_count = magnitude
            .iter()
            .filter(|byte| byte.is_ascii_digit())
            .count();
        if points != 1 || digit_count == 0 || digit_count + 1 != magnitude.len() {
            return Err(self.invalid(field, "not a fixed-point number"));
        }
        core::str::from_utf8(text)
            .ok()
            .and_then(|text| text.parse::<f64>().ok())
            .filter(|value| value.is_finite())
            .ok_or_else(|| self.invalid(field, "not a fixed-point number"))
    }

    /// Three `1X,F9.4` coordinates beginning at `start`.
    fn coordinates(&self, start: usize) -> Result<[f64; 3], SatMetadataError> {
        let mut coordinates = [0.0; 3];
        for (index, field) in ["X", "Y", "Z"].into_iter().enumerate() {
            let column = start + 10 * index;
            coordinates[index] = self.decimal(column, column + 9, field)?;
            self.separator(column + 9, field)?;
        }
        Ok(coordinates)
    }

    fn identifier(&self) -> Result<SatelliteIdentifier, SatMetadataError> {
        let svn = self.svn()?;

        let cospar = self.columns(6, 15);
        self.separator(15, "COSPAR ID")?;
        let cospar_id = if is_unset(cospar) {
            None
        } else {
            let well_formed = cospar.len() == 9
                && cospar[..4].iter().all(u8::is_ascii_digit)
                && cospar[4] == b'-'
                && cospar[5..8].iter().all(u8::is_ascii_digit)
                && cospar[8].is_ascii_uppercase();
            if !well_formed {
                return Err(self.invalid("COSPAR ID", "not of the form YYYY-NNNL"));
            }
            Some(String::from_utf8_lossy(cospar).into_owned())
        };

        let norad = self.integer(16, 22, false, "SatCat")?;
        self.separator(22, "SatCat")?;
        // Six digits are below 2^32.
        let norad_id = (norad != 0).then_some(norad as u32);

        let block = trim_blanks(self.columns(23, 38));
        self.separator(38, "Block")?;
        if block.is_empty() {
            return Err(self.invalid("Block", "blank"));
        }
        let block = (!is_unset(block)).then(|| String::from_utf8_lossy(block).into_owned());

        Ok(SatelliteIdentifier {
            svn,
            cospar_id,
            norad_id,
            block,
            comment: self.comment(39),
            line: self.line,
        })
    }

    fn prn_assignment(&self) -> Result<PrnAssignment, SatMetadataError> {
        let svn = self.svn()?;
        let validity = self.validity()?;
        let field = self.columns(36, 39);
        self.separator(39, "PRN")?;
        let number = field
            .get(1..3)
            .and_then(digits)
            .ok_or_else(|| self.invalid("PRN", "not a letter and two digits"))?;
        if field.first().copied().map(char::from) != Some(svn.system.letter()) {
            return Err(self.invalid("PRN", "constellation letter differs from the SVN"));
        }
        // Two digits are at most 99.
        let prn = GnssSatelliteId::new(svn.system, number as u8)
            .map_err(|_| self.invalid("PRN", "number is zero"))?;
        Ok(PrnAssignment {
            svn,
            validity,
            prn,
            comment: self.comment(40),
            line: self.line,
        })
    }

    fn orbital_slot(&self) -> Result<OrbitalSlot, SatMetadataError> {
        let svn = self.svn()?;
        let validity = self.validity()?;
        let plane = match self.columns(36, 37) {
            [plane] if plane.is_ascii_alphanumeric() => char::from(*plane),
            _ => return Err(self.invalid("P", "not a digit or letter")),
        };
        self.separator(37, "P")?;
        let slot = String::from_utf8_lossy(trim_blanks(self.columns(38, 44))).into_owned();
        self.separator(44, "Slot")?;
        Ok(OrbitalSlot {
            svn,
            validity,
            plane,
            slot,
            comment: self.comment(45),
            line: self.line,
        })
    }

    fn frequency_channel(&self) -> Result<FrequencyChannel, SatMetadataError> {
        let svn = self.svn()?;
        let validity = self.validity()?;
        let channel = self.integer(36, 39, true, "chn")?;
        self.separator(39, "chn")?;
        // The format description, section 3.3: channels 0 to 24 at first and
        // -7 to 6 from 2005.
        if !(-7..=24).contains(&channel) {
            return Err(self.invalid("chn", "outside -7..=24"));
        }
        Ok(FrequencyChannel {
            svn,
            validity,
            channel: channel as i8,
            comment: self.comment(40),
            line: self.line,
        })
    }

    fn mass(&self) -> Result<SatelliteMass, SatMetadataError> {
        let svn = self.svn()?;
        let validity = self.validity()?;
        let mass_kg = self.decimal(36, 45, "Mass")?;
        self.separator(45, "Mass")?;
        if mass_kg <= 0.0 {
            return Err(self.invalid("Mass", "not positive"));
        }
        Ok(SatelliteMass {
            svn,
            validity,
            mass_kg,
            comment: self.comment(46),
            line: self.line,
        })
    }

    fn center_of_mass(&self) -> Result<CenterOfMass, SatMetadataError> {
        let svn = self.svn()?;
        let validity = self.validity()?;
        Ok(CenterOfMass {
            svn,
            validity,
            position_m: self.coordinates(36)?,
            comment: self.comment(66),
            line: self.line,
        })
    }

    fn eccentricity(&self) -> Result<Eccentricity, SatMetadataError> {
        let svn = self.svn()?;
        let equipment = trim_blanks(self.columns(6, 26));
        self.separator(26, "Equipment")?;
        if equipment.is_empty() {
            return Err(self.invalid("Equipment", "blank"));
        }
        let technique = match self.columns(27, 28) {
            b"D" => Technique::Doris,
            b"L" => Technique::Slr,
            b"P" => Technique::Gnss,
            _ => return Err(self.invalid("T", "not one of D, L and P")),
        };
        self.separator(28, "T")?;
        Ok(Eccentricity {
            svn,
            equipment: String::from_utf8_lossy(equipment).into_owned(),
            technique,
            position_m: self.coordinates(29)?,
            comment: self.comment(59),
            line: self.line,
        })
    }

    fn transmit_power(&self) -> Result<TransmitPower, SatMetadataError> {
        let svn = self.svn()?;
        let validity = self.validity()?;
        let power = self.integer(36, 40, false, "P[W]")?;
        self.separator(40, "P[W]")?;
        Ok(TransmitPower {
            svn,
            validity,
            // Four digits are below 2^16.
            power_w: power as u16,
            comment: self.comment(41),
            line: self.line,
        })
    }
}

/// Reads the `%=SNX` header line (SINEX 2.02, section 3).
fn parse_header(text: &str) -> Result<SinexHeader, SatMetadataError> {
    if !text.starts_with("%=SNX") {
        return Err(SatMetadataError::MissingHeader);
    }
    let invalid = |field: &'static str, reason: &'static str| SatMetadataError::InvalidHeader {
        field,
        reason,
    };
    if !text.is_ascii() {
        return Err(invalid("line", "not ASCII"));
    }
    let bytes = text.as_bytes();
    let columns = |start: usize, end: usize| {
        let end = end.min(bytes.len());
        bytes.get(start..end).unwrap_or_default()
    };
    let separator = |column: usize, field: &'static str| match bytes.get(column) {
        None | Some(b' ') => Ok(()),
        Some(_) => Err(invalid(field, "runs into the column that separates fields")),
    };
    let word = |start: usize, end: usize, field: &'static str| {
        let word = trim_blanks(columns(start, end));
        if word.is_empty() {
            return Err(invalid(field, "blank"));
        }
        Ok(String::from_utf8_lossy(word).into_owned())
    };
    let time = |start: usize, field: &'static str| {
        epoch_field(columns(start, start + 12), 2).map_err(|reason| invalid(field, reason))
    };

    separator(5, "Document Type")?;
    let version = columns(6, 10);
    let version_ok = matches!(version, [units, b'.', tenths, hundredths]
        if units.is_ascii_digit() && tenths.is_ascii_digit() && hundredths.is_ascii_digit());
    if !version_ok {
        return Err(invalid("Format Version", "not of the form N.NN"));
    }
    separator(10, "Format Version")?;
    let file_agency = word(11, 14, "File Agency Code")?;
    separator(14, "File Agency Code")?;
    let created = time(15, "Creation Time")?;
    separator(27, "Creation Time")?;
    let data_agency = word(28, 31, "Agency Code")?;
    separator(31, "Agency Code")?;
    let data_start = time(32, "Start Time")?;
    separator(44, "Start Time")?;
    let data_end = time(45, "End Time")?;
    separator(57, "End Time")?;

    Ok(SinexHeader {
        version: String::from_utf8_lossy(version).into_owned(),
        file_agency,
        created,
        data_agency,
        data_start,
        data_end,
        line: text.to_string(),
    })
}

/// Reads a `Y..Y:DDD:SSSSS` time tag whose year has `year_digits` digits.
///
/// An all-zero tag is an open bound and reads as `None`. A two-digit year
/// follows SINEX 2.02: 50 and below are in the 2000s, the rest in the 1900s.
fn epoch_field(field: &[u8], year_digits: usize) -> Result<Option<MetadataEpoch>, &'static str> {
    const SHAPE: &str = "not of the form of a SINEX time tag";
    if field.len() != year_digits + 10
        || field[year_digits] != b':'
        || field[year_digits + 4] != b':'
    {
        return Err(SHAPE);
    }
    let year = digits(&field[..year_digits]).ok_or(SHAPE)?;
    let day_of_year = digits(&field[year_digits + 1..year_digits + 4]).ok_or(SHAPE)?;
    let second_of_day = digits(&field[year_digits + 5..]).ok_or(SHAPE)?;
    if year == 0 && day_of_year == 0 && second_of_day == 0 {
        return Ok(None);
    }
    let year = match year_digits {
        2 if year <= 50 => year + 2000,
        2 => year + 1900,
        _ => year,
    };
    // Four digits are below 2^16, and so are three.
    match MetadataEpoch::new(year as u16, day_of_year as u16, second_of_day) {
        Ok(epoch) => Ok(Some(epoch)),
        Err(SatMetadataError::InvalidEpoch { reason }) => Err(reason),
        Err(_) => Err(SHAPE),
    }
}

/// Reads the date of a comment that begins `Launched YYYY-MM-DD`.
fn launch_date(comment: &str) -> Option<MetadataEpoch> {
    let rest = comment.strip_prefix("Launched ")?.as_bytes();
    let date = rest.get(..10)?;
    if date[4] != b'-' || date[7] != b'-' || rest.get(10).is_some_and(u8::is_ascii_digit) {
        return None;
    }
    let year = digits(&date[..4])?;
    let month = digits(&date[5..7])?;
    let day = digits(&date[8..])?;
    // Four digits are below 2^16 and two are below 2^8.
    MetadataEpoch::from_calendar(year as u16, month as u8, day as u8, 0).ok()
}

/// The value of a field of one to nine ASCII digits and nothing else.
fn digits(field: &[u8]) -> Option<u32> {
    if field.is_empty() || field.len() > 9 || !field.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some(
        field
            .iter()
            .fold(0, |value, digit| value * 10 + u32::from(digit - b'0')),
    )
}

/// A field without the blanks before and after it.
fn trim_blanks(field: &[u8]) -> &[u8] {
    let start = field
        .iter()
        .position(|byte| *byte != b' ')
        .unwrap_or(field.len());
    let end = field
        .iter()
        .rposition(|byte| *byte != b' ')
        .map_or(start, |last| last + 1);
    &field[start..end]
}

/// Whether a character field is filled with `-`, which is how SINEX writes a
/// character field with no information.
fn is_unset(field: &[u8]) -> bool {
    let field = trim_blanks(field);
    !field.is_empty() && field.iter().all(|byte| *byte == b'-')
}

fn days_in_year(year: u16) -> u16 {
    if is_leap_year(i64::from(year)) {
        366
    } else {
        365
    }
}

/// Julian day number of January 1 of a year.
fn year_start_day_number(year: u16) -> i64 {
    julian_day_number(i32::from(year), 1, 1)
}
