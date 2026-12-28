//! RINEX and CRINEX parsing.
//!
//! Parsing is separated from ephemeris evaluation: navigation records can be
//! parsed through [`nav`] or loaded into an [`crate::ephemeris::BroadcastEphemeris`],
//! while observation files are parsed through [`observations`].

/// RINEX clock reading, writing, editing and satellite clock-bias interpolation.
pub mod clock {
    pub use crate::rinex_clock::{
        civil_to_clock_instant, civil_to_gps_seconds, ClockEpoch, ClockHeaderField,
        ClockHeaderReading, ClockHeaderRecord, ClockLayout, ClockPoint, ClockRecord,
        ClockRecordReading, ClockRecordType, ClockSurplusValue, ClockTimeSystem,
        ClockTimeSystemStatus, ClockWriteDeparture, ClockWriteLeniency, ClockWritePolicy,
        RinexClock, RinexClockDiagnostic, RinexClockError, RinexClockNotice, RinexClockSkip,
    };
}

/// Hatanaka/CRINEX observation-file decoding and encoding.
pub mod crinex {
    pub use crate::crinex::{
        decode, decode_to, encode_crinex, encode_stream, parse_stream, CrinexVersion, EpochRecord,
        ObsEpoch, ObsStream, SatRecord,
    };
}

/// RINEX navigation-message parsing.
pub mod nav {
    pub use crate::ionex::GalileoNequickCoeffs;
    pub use crate::rinex_nav::{
        cnav_ura_ned_m, cnav_ura_nominal_m, encode_nav, encode_nav_file, parse_glonass,
        parse_glonass_lenient, parse_iono_corrections, parse_leap_seconds, parse_nav,
        parse_nav_file, parse_nav_lenient, parse_sbas, BeidouCnavFields, BeidouSatelliteType,
        BeidouSppSignal, BroadcastGroupDelayTerm, BroadcastGroupDelays, BroadcastRecord,
        BroadcastSelectionPolicy, CnavParameters, CnavSignal, EarthOrientation, GlonassParse,
        GlonassRecord, HeaderIonoRow, IonoCorrections, IonosphereFrame, IonosphereModel,
        KlobucharAlphaBeta, ModernBroadcastRecord, ModernNavMessage, ModernNavParameters,
        NavDiagnostic, NavEntry, NavEntryKind, NavEpoch, NavFile, NavHeader, NavItem, NavMessage,
        NavMessagePreference, NavParse, NavParseError, NavVersion, NavWriteError, NavicL1Fields,
        NavicNequick, NavicNequickRegion, OtherNavBlock, OtherNavBlockKind, SbasRecord,
        SkippedGlonass, SkippedNavBlock, StatedNavFields, SystemTimeOffset, TimeSystemCorrection,
        UndecodedBlock, UndecodedReason,
    };

    /// Parse a RINEX NAV text into an evaluated broadcast ephemeris store.
    pub type BroadcastEphemeris = crate::rinex_nav::BroadcastStore;
}

/// RINEX observation parsing and pseudorange extraction.
pub mod observations {
    pub use crate::rinex_obs::{
        band_frequency_hz, carrier_phase_rows, observation_frequency_hz, observation_values,
        pseudoranges, AntennaInfo, CarrierPhaseRow, CorrectionUnavailable, ObsDowngradeChange,
        ObsEpoch, ObsEpochTime, ObsHeader, ObsHeaderTimeline, ObsLeapSeconds, ObsPhaseShift,
        ObsScaleFactor, ObsValue, ObservationFilter, ObservationKind, ObservationValueRow,
        PgmRunByDate, ReceiverInfo, RinexObs, RinexObsWriteError, SignalPolicy, CYCLE_SLIP_FLAG,
    };

    /// Role-oriented alias for a parsed RINEX observation file.
    pub type ObservationFile = RinexObs;
}

/// RINEX observation/navigation lint and mechanical repair.
pub mod qc {
    #[allow(deprecated)]
    pub use crate::rinex_qc::repair_nav;
    pub use crate::rinex_qc::{
        lint_nav_text, lint_obs, lint_obs_text, repair_nav_text, repair_obs, repair_obs_text,
        repair_obs_to_crinex_string, try_repair_nav, AppliedEdit, Finding, FindingRef,
        HeaderEditError, LintReport, NavRepair, ObsHeaderEdit, ObsRepair, RepairAction,
        RepairOptions, Severity,
    };
}

pub use clock::RinexClock;
pub use crinex::{decode as decode_crinex, decode_to as decode_crinex_to, encode_crinex};
pub use nav::{parse_glonass, parse_iono_corrections, parse_leap_seconds, parse_nav};
pub use observations::{pseudoranges, ObservationFile};
