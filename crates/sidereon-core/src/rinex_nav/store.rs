//! Broadcast-store selection and SPP source adapter.

use crate::astro::constants::time::{SECONDS_PER_DAY, SECONDS_PER_DAY_I64, SECONDS_PER_WEEK_I64};
use crate::astro::time::civil::J2000_NOON_OFFSET_S;
use crate::broadcast::{
    satellite_clock_bias_at_delta_unchecked, satellite_position_ecef_at_tk_unchecked,
    satellite_state, satellite_state_at_deltas_unchecked, satellite_state_cnav,
    satellite_state_cnav_at_deltas, satellite_velocity_cnav_at_tk, time_from_reference_delta_s,
    time_from_reference_s, CnavRates, SatelliteState,
};
use crate::constants::{HALF_WEEK_S, SECONDS_PER_WEEK};
use crate::error::{Error, Result as CoreResult};
use crate::glonass;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::spp::EphemerisSource;
use std::cmp::Ordering;
use std::collections::BTreeSet;

use super::{
    cnav_ura_nominal_m, gps_minus_utc_at_utc_j2000_s, is_beidou_geo, keplerian_max_dtoe_s,
    parse_nav_file, week_tow_native_j2000_s, BeidouSppSignal, BroadcastGroupDelays, BroadcastIssue,
    BroadcastRecord, CnavParameters, GlonassRecord, IonoCorrections, IonosphereFrame,
    NavDiagnostic, NavHeader, NavMessage, NavParseError, SbasRecord, SkippedNavBlock,
    EPHPOS_STEP_S, GLONASS_MAX_AGE_S, J2000_GPS_SECONDS_OF_WEEK, SBAS_MAX_AGE_S,
};
use super::{ephpos_stepped_tk, query_native_time, toe_native_j2000_s};
use crate::astro::time::model::GnssWeekTow;
use crate::astro::time::{ExactEpoch, ExactEpochQuery, RtklibEpoch};
use crate::validate;

/// Which navigation-message generation a store prefers when a satellite has
/// both legacy and modern records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NavMessagePreference {
    /// Prefer legacy records and use CNAV-family records only as fallback.
    #[default]
    PreferLegacy,
    /// Prefer CNAV-family records and use legacy records as fallback.
    PreferModern,
}

/// How [`BroadcastEphemeris`](crate::ephemeris::BroadcastEphemeris) selects a
/// broadcast record when multiple candidates
/// lie within the system's validity limit.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BroadcastSelectionPolicy {
    /// RTKLIB `seleph`, `selgeph` and `selseph` selection: choose the candidate
    /// whose reference epoch (`toe` / `t0`) is nearest in continuous time, then
    /// apply usability exclusion (`satexclude`) to that single winner.
    ///
    /// Known defect: when a newly uploaded healthy ephemeris has a slightly
    /// earlier `toe` than a stale unhealthy record (for example a GPS upload
    /// whose `toe` is 16 s off the hour), nearest-`toe` selects the stale
    /// unhealthy record and drops the satellite. For reproducing RTKLIB output.
    ///
    /// Of two SBAS records equally far from the query, the one sent later is taken.
    /// RTKLIB counts the message frame time from the start of the week in every
    /// version, also in RINEX 2.10, where it counts from the start of the day, and so
    /// does this policy.
    RtklibNearestReference,
    /// Skip unusable records (unhealthy or accuracy above `MAX_VAR_EPH`) before
    /// ranking, and among in-window candidates prefer the latest known
    /// transmission time at or before the query epoch (falling back to nearest
    /// reference epoch when no candidate was transmitted by the query epoch or
    /// transmission times tie or are unknown). The default.
    #[default]
    LatestUsable,
}

/// A queryable set of parsed broadcast records, usable as an SPP
/// [`EphemerisSource`].
///
/// Records are selected by the [`BroadcastSelectionPolicy`]. The candidates are ordered
/// as RTKLIB `uniqnav` orders them - by transmission time, then reference time, in file
/// order among equals - with a record that repeats an earlier one's satellite, reference
/// time and issue (and, for Galileo, the F/NAV clock set) left out. For a query, the
/// candidates are those whose reference time lies within the system's limit in
/// **continuous** time - GPS, QZSS and NavIC 7201 s, Galileo 14400 s, BeiDou 21601 s,
/// GLONASS 1800 s, SBAS 360 s; a Galileo record is not used before its `toe`
/// (RTKLIB's age-of-data rule). The broadcast fit interval is metadata and does not
/// enter the selection. A query outside every limit has no ephemeris, so a stale or
/// wrong-week product cannot silently produce a position.
///
/// By default ([`BroadcastSelectionPolicy::LatestUsable`]) unusable records are left out
/// first, and the usable candidate transmitted last at or before the query is taken. With
/// [`BroadcastSelectionPolicy::RtklibNearestReference`]
/// ([`set_selection_policy`](BroadcastStore::set_selection_policy)) the candidate with the
/// nearest reference time is taken as RTKLIB `seleph`, `selgeph` and `selseph` take it, a
/// tie going to the later one, and the query has no state when that one record is
/// unusable, so a stale unhealthy record can hide a newly uploaded healthy one.
///
/// In a store read by [`from_nav`](BroadcastStore::from_nav), which keeps the records of
/// the single-frequency messages, a record is unusable as RTKLIB `satexclude` decides it:
/// when its health word is not 0 (QZSS with bit 0, the L1C/A LEX flag, masked as
/// `svh &= 0xFE`), when its URA or SISA variance exceeds 300² m²
/// (`MAX_VAR_EPH`; a URA above 192 m, which RTKLIB's URA index maps to 384 m or more,
/// or a SISA of no accurate prediction), when a GLONASS record is unhealthy by
/// [`GlonassRecord::is_healthy`], or when a CNAV record states no URA prediction. An
/// issue-matched lookup (IODE, SSR IOD) applies the health part only, since RTKLIB
/// takes the variance of such a state from the correction.
///
/// A store built by [`new`](BroadcastStore::new) keeps every record. Under the default
/// policy the same unusable records give no state there either; under
/// [`BroadcastSelectionPolicy::RtklibNearestReference`] they do.
///
/// A clone holds its own copy of the records and the settings, so a change to
/// one store does not reach the other.
#[derive(Clone)]
pub struct BroadcastStore {
    records: Vec<BroadcastRecord>,
    modern: Vec<super::ModernBroadcastRecord>,
    /// Indices into `records` in RTKLIB `uniqeph` order, repeats left out.
    selection: Vec<usize>,
    rtklib_selection: Vec<usize>,
    /// Galileo I/NAV and F/NAV records in transmission order.
    rtklib_galileo: Vec<BroadcastRecord>,
    galileo_records: Vec<BroadcastRecord>,
    glonass: Vec<GlonassRecord>,
    glonass_selection: Vec<usize>,
    rtklib_glonass_selection: Vec<usize>,
    sbas: Vec<SbasRecord>,
    sbas_selection: Vec<usize>,
    /// `sbas_selection` with the frame times as RTKLIB takes them, for
    /// [`BroadcastSelectionPolicy::RtklibNearestReference`].
    nearest_sbas_selection: Vec<usize>,
    /// The known frame time of each of `sbas`, seconds since J2000 in GPS time.
    sbas_frame_time_j2000_s: Vec<Option<f64>>,
    rtklib_sbas_selection: Vec<usize>,
    header: Option<NavHeader>,
    iono: IonoCorrections,
    /// The RINEX 4 `> ION` frames in transmission order.
    iono_frames: Vec<IonosphereFrame>,
    /// The sets in effect from the transmission of each of `iono_frames` on, for the
    /// lookup of a solve. The first is that of the header.
    broadcast_ionosphere: Vec<(f64, crate::spp::BroadcastIonosphere)>,
    skipped: Vec<SkippedNavBlock>,
    departures: Vec<NavDiagnostic>,
    message_preference: NavMessagePreference,
    selection_policy: BroadcastSelectionPolicy,
    beidou_spp_signals: (BeidouSppSignal, BeidouSppSignal),
    /// Whether a selected record RTKLIB `satexclude` would exclude yields no state
    /// (set by [`BroadcastStore::from_nav`]).
    exclude_unusable: bool,
}

impl BroadcastStore {
    /// Build a store from already-parsed Keplerian records, without GLONASS or SBAS
    /// records and ionosphere coefficients; use [`from_nav`](Self::from_nav) to capture
    /// those.
    ///
    /// Every record is kept, but the default policy,
    /// [`BroadcastSelectionPolicy::LatestUsable`], gives no state from one that is
    /// unhealthy or whose accuracy is unusable, such as a CNAV record without a URA
    /// prediction (index 15). To use such records, set
    /// [`BroadcastSelectionPolicy::RtklibNearestReference`] with
    /// [`set_selection_policy`](Self::set_selection_policy), or state the health and
    /// accuracy in the record.
    pub fn new(records: Vec<BroadcastRecord>) -> CoreResult<Self> {
        for record in &records {
            validate_manual_record(record)?;
        }
        let selection = keplerian_selection_order(&records);
        let rtklib_selection = rtklib_nav_order(records.iter().map(rtklib_eph_key));
        let galileo_records = galileo_records(records.iter().copied());
        let rtklib_galileo = rtklib_galileo_records(&galileo_records);
        Ok(Self {
            records,
            modern: Vec::new(),
            selection,
            rtklib_selection,
            rtklib_galileo,
            galileo_records,
            glonass: Vec::new(),
            glonass_selection: Vec::new(),
            rtklib_glonass_selection: Vec::new(),
            sbas: Vec::new(),
            sbas_selection: Vec::new(),
            nearest_sbas_selection: Vec::new(),
            sbas_frame_time_j2000_s: Vec::new(),
            rtklib_sbas_selection: Vec::new(),
            header: None,
            iono: IonoCorrections::default(),
            iono_frames: Vec::new(),
            broadcast_ionosphere: Vec::new(),
            skipped: Vec::new(),
            departures: Vec::new(),
            message_preference: NavMessagePreference::default(),
            selection_policy: BroadcastSelectionPolicy::default(),
            beidou_spp_signals: (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
            exclude_unusable: false,
        })
    }

    /// Parse a RINEX 2.xx/3.xx/4.xx navigation file and keep the records of the
    /// messages used for single-frequency positioning: GPS LNAV, GPS/QZSS CNAV-family,
    /// QZSS LNAV, Galileo I/NAV (and a Galileo record whose data sources name no single
    /// message, which RTKLIB's default selection also uses), BeiDou D1/D2, NavIC LNAV,
    /// GLONASS and SBAS. Health does not filter the records on reading: the store keeps
    /// unusable ones and passes over them when it selects, as its
    /// [`BroadcastSelectionPolicy`] states (see [`BroadcastStore`]). The header's broadcast ionosphere coefficients, the RINEX 4
    /// ionosphere frames (see [`iono_corrections_at`](Self::iono_corrections_at)) and
    /// the header are captured.
    ///
    /// Only a header that cannot be read is an error. A block that cannot be read is
    /// left out and reported in [`skipped`](Self::skipped) with its line and reason,
    /// and a departure from the format the reader read through, including a header
    /// record whose values cannot be read, in [`departures`](Self::departures): one
    /// bad record does not cost the file's other records.
    pub fn from_nav(text: &str) -> Result<Self, NavParseError> {
        let file = parse_nav_file(text)?;
        let mut skipped = file.nav_parse().skipped;
        let mut modern = Vec::new();
        for entry in &file.entries {
            match entry.modern_ephemeris() {
                Ok(Some(record)) => modern.push(record),
                Ok(None) => {}
                Err(error) => skipped.push(SkippedNavBlock {
                    line: entry.line,
                    satellite: entry
                        .text
                        .first()
                        .and_then(|marker| marker.split_whitespace().nth(2))
                        .unwrap_or_default()
                        .to_string(),
                    message: error.to_string(),
                }),
            }
        }
        skipped.sort_by_key(|block| block.line);
        let galileo_records = galileo_records(file.keplerian_records());
        let rtklib_galileo = rtklib_galileo_records(&galileo_records);
        let records: Vec<BroadcastRecord> = file
            .keplerian_records()
            .filter(|record| Self::is_default_message(record.message))
            .collect();
        let glonass: Vec<GlonassRecord> = file.glonass_records().collect();
        let sbas: Vec<SbasRecord> = file.sbas_records().collect();
        let mut iono_frames: Vec<IonosphereFrame> = file.ionosphere_frames().cloned().collect();
        super::frames::sort_by_transmission(&mut iono_frames);
        let departures = file.departures();
        let selection = keplerian_selection_order(&records);
        let glonass_selection = glonass_selection_order(&glonass);
        // The records stay as stated; a time of the day is ordered as the instant it names.
        let timed_sbas: Vec<SbasRecord> = sbas
            .iter()
            .map(|record| super::version::with_week_time(*record, file.header.version))
            .collect();
        let sbas_selection = sbas_selection_order(&timed_sbas);
        let sbas_frame_time_j2000_s = timed_sbas.iter().map(known_sbas_frame_time_s).collect();
        let rtklib_selection = rtklib_nav_order(records.iter().map(rtklib_eph_key));
        let rtklib_glonass_selection = rtklib_nav_order(glonass.iter().map(rtklib_geph_key));
        // `decode_seph` of RTKLIB (rinex.c) takes the stated number as a second of the
        // week in every version, and that number decides its order.
        let nearest_sbas_selection = sbas_selection_order(&sbas);
        let rtklib_sbas_selection = rtklib_nav_order(sbas.iter().map(rtklib_seph_key));
        Ok(Self {
            records,
            modern,
            selection,
            rtklib_selection,
            rtklib_galileo,
            galileo_records,
            glonass,
            glonass_selection,
            rtklib_glonass_selection,
            sbas,
            sbas_selection,
            nearest_sbas_selection,
            sbas_frame_time_j2000_s,
            rtklib_sbas_selection,
            broadcast_ionosphere: super::frames::broadcast_ionosphere_sets(
                &file.header.iono,
                &iono_frames,
                file.header.version,
            ),
            iono: file.header.iono,
            header: Some(file.header),
            iono_frames,
            skipped,
            departures,
            message_preference: NavMessagePreference::default(),
            selection_policy: BroadcastSelectionPolicy::default(),
            beidou_spp_signals: (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
            exclude_unusable: true,
        })
    }

    /// Set the legacy-vs-modern selection preference.
    pub fn set_message_preference(&mut self, preference: NavMessagePreference) {
        self.message_preference = preference;
    }

    /// The legacy-vs-modern selection preference.
    pub const fn message_preference(&self) -> NavMessagePreference {
        self.message_preference
    }

    /// Set the record selection policy.
    pub fn set_selection_policy(&mut self, policy: BroadcastSelectionPolicy) {
        self.selection_policy = policy;
    }

    /// The active record selection policy.
    pub const fn selection_policy(&self) -> BroadcastSelectionPolicy {
        self.selection_policy
    }

    /// The header of the file the store was read from; `None` for a store built with
    /// [`new`](Self::new).
    pub fn header(&self) -> Option<&NavHeader> {
        self.header.as_ref()
    }

    /// Blocks of the file that could not be read and are not in the store, each with
    /// its line and reason.
    pub fn skipped(&self) -> &[SkippedNavBlock] {
        &self.skipped
    }

    /// Departures from the format the reader read through, each with its line.
    pub fn departures(&self) -> &[NavDiagnostic] {
        &self.departures
    }

    /// The broadcast ionosphere coefficients with no epoch to select by: the header's
    /// sets (GPS, QZSS, BeiDou, NavIC Klobuchar, Galileo NeQuick-G, BeiDou BDGIM), each
    /// replaced by the RINEX 4 `> ION` frame of its system and model transmitted latest,
    /// as [`super::parse_iono_corrections`] reads them. Empty for a store built with
    /// [`new`](Self::new).
    pub fn iono_corrections(&self) -> IonoCorrections {
        super::frames::ionosphere_in_effect(self.iono, &self.iono_frames, None)
    }

    /// The broadcast ionosphere coefficients in effect at `t_j2000_s` (GPS time): the
    /// header's sets, each replaced by the RINEX 4 `> ION` frame of its system and model
    /// transmitted latest at or before the epoch. A set that neither the header nor a
    /// frame transmitted by the epoch states is `None`. A Klobuchar set of eight zeros
    /// counts as not transmitted.
    pub fn iono_corrections_at(&self, t_j2000_s: f64) -> IonoCorrections {
        super::frames::ionosphere_in_effect(self.iono, &self.iono_frames, Some(t_j2000_s))
    }

    /// The held GLONASS records.
    pub fn glonass_records(&self) -> &[GlonassRecord] {
        &self.glonass
    }

    /// The held SBAS records.
    pub fn sbas_records(&self) -> &[SbasRecord] {
        &self.sbas
    }

    /// The GLONASS FDMA frequency channels carried by the held broadcast
    /// records, keyed by satellite PRN/slot, as the records state them. A
    /// channel outside the `-7..=6` allocation is kept, as the observation
    /// header keeps one, and consumers that resolve a carrier check the
    /// allocation; a stated channel too wide for `i8` names no FDMA channel at
    /// all and is left out of the map rather than wrapped onto another one.
    ///
    /// Lets a consumer source the per-satellite channel numbers - needed to
    /// scale the GLONASS ionospheric delay per carrier - from the broadcast
    /// navigation message when an observation file carries no `GLONASS SLOT /
    /// FRQ #` header records. Each GLONASS satellite broadcasts one channel, so
    /// the map has at most one entry per slot. The result keys/values match the
    /// `glonass_slots` layout of [`crate::rinex_obs::ObsHeader`], so a consumer
    /// can use this map directly where an OBS file would otherwise supply one.
    pub fn glonass_frequency_channels(&self) -> std::collections::BTreeMap<u8, i8> {
        self.glonass
            .iter()
            .filter_map(|r| {
                i8::try_from(r.freq_channel)
                    .ok()
                    .map(|channel| (r.satellite_id.prn, channel))
            })
            .collect()
    }

    /// The messages [`from_nav`](Self::from_nav) keeps.
    fn is_default_message(message: NavMessage) -> bool {
        matches!(
            message,
            NavMessage::GpsLnav
                | NavMessage::GpsCnav
                | NavMessage::GpsCnav2
                | NavMessage::QzssLnav
                | NavMessage::QzssCnav
                | NavMessage::QzssCnav2
                | NavMessage::GalileoInav
                | NavMessage::GalileoUnclassified
                | NavMessage::BeidouD1
                | NavMessage::BeidouD2
                | NavMessage::NavicLnav
        )
    }

    /// The held records.
    pub fn records(&self) -> &[BroadcastRecord] {
        &self.records
    }

    /// The BeiDou CNAV and NavIC L1 records held by this store.
    pub fn modern_records(&self) -> &[super::ModernBroadcastRecord] {
        &self.modern
    }

    /// Add records built in code or read through [`super::NavFile::modern_ephemerides`].
    ///
    /// Validates every record before modifying the store, rejecting mismatched
    /// systems or parameters, non-finite fields, non-positive `sqrt_a`, or
    /// invalid eccentricity and time-of-week values.
    pub fn extend_modern_records(
        &mut self,
        records: impl IntoIterator<Item = super::ModernBroadcastRecord>,
    ) -> CoreResult<()> {
        let validated: Vec<_> = records
            .into_iter()
            .map(|record| {
                record.validate()?;
                Ok(record)
            })
            .collect::<CoreResult<_>>()?;
        self.modern.extend(validated);
        Ok(())
    }

    /// The selected BeiDou CNAV or NavIC L1 ephemeris at a GPST J2000 epoch
    /// for the store's current message preference and first BeiDou SPP signal.
    /// Returns `None` when modern records do not participate or a legacy
    /// ephemeris wins.
    pub fn select_modern_record_at(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&super::ModernBroadcastRecord> {
        let epoch = exact_selection_epoch(t_j2000_s)?;
        match self.select_broadcast_record(
            sat,
            SelectionEpoch::Exact(&epoch),
            BroadcastSelectionRequest::single_frequency(),
        ) {
            Ok(SelectedBroadcast::Modern { record, .. }) => Some(record),
            _ => None,
        }
    }

    /// The usable modern ephemeris of a specific message and issue nearest
    /// to a GPST J2000 epoch, inside that message's validity limit.
    pub fn select_modern_by_issue_at(
        &self,
        sat: GnssSatelliteId,
        message: super::ModernNavMessage,
        issue: u8,
        t_j2000_s: f64,
    ) -> Option<&super::ModernBroadcastRecord> {
        self.select_modern(sat, &exact_selection_epoch(t_j2000_s)?, |record| {
            record.message == message && record.issue() == Some(issue)
        })
    }

    /// Single record selector for `(sat, selection, request)`.
    ///
    /// A modern BeiDou CNAV or NavIC L1 record participates only when
    /// `NavMessagePreference::PreferModern` is honored or the active BeiDou
    /// signal(s) of `request.code` require CNAV. Otherwise legacy selection
    /// runs unchanged.
    pub(crate) fn select_broadcast_record(
        &self,
        sat: GnssSatelliteId,
        selection: SelectionEpoch<'_>,
        request: BroadcastSelectionRequest,
    ) -> Result<SelectedBroadcast<'_>, BroadcastSelectionError> {
        use crate::spp::PseudorangeCode;

        let (first_sig, second_sig) = self.beidou_spp_signals;
        let prefer_modern = request.honor_preference
            && self.message_preference == NavMessagePreference::PreferModern;
        let requested_cnav = sat.system == GnssSystem::BeiDou
            && match request.code {
                PseudorangeCode::SingleFrequency => first_sig.requires_cnav(),
                PseudorangeCode::IonosphereFree => {
                    first_sig.requires_cnav() || second_sig.requires_cnav()
                }
            };
        let modern_participates = request.allow_modern
            && match sat.system {
                GnssSystem::BeiDou => prefer_modern || requested_cnav,
                GnssSystem::Navic => prefer_modern,
                _ => false,
            };

        if modern_participates && !self.modern.is_empty() {
            let exact = selection.exact_query();
            let modern = self
                .select_modern(sat, exact, |record| {
                    self.modern_code_delay_s(record, request.code).is_ok()
                })
                .or_else(|| self.select_modern(sat, exact, |_| true));
            if let Some(record) = modern {
                return Ok(SelectedBroadcast::Modern {
                    record,
                    code: request.code,
                    beidou_signals: self.beidou_spp_signals,
                });
            }
        }

        match sat.system {
            GnssSystem::Glonass => self.select_legacy_glonass(sat, selection, request),
            GnssSystem::Sbas => self.select_legacy_sbas(sat, selection, request),
            _ => self.select_legacy_keplerian(sat, selection, request),
        }
    }

    /// Select one broadcast record and resolve its positioning group delay for
    /// `request.code`, failing with [`BroadcastSelectionError::MissingGroupDelay`]
    /// whenever the selected record cannot supply the requested signal delay.
    pub(crate) fn select_broadcast_for_positioning(
        &self,
        sat: GnssSatelliteId,
        selection: SelectionEpoch<'_>,
        request: BroadcastSelectionRequest,
    ) -> Result<(SelectedBroadcast<'_>, Option<f64>), BroadcastSelectionError> {
        let selected = self.select_broadcast_record(sat, selection, request)?;
        let delay = selected.code_delay_s().map_err(|error| match error {
            Error::MissingBroadcastGroupDelay(msg) => {
                BroadcastSelectionError::MissingGroupDelay(msg)
            }
            other => BroadcastSelectionError::Invalid(other),
        })?;
        Ok((selected, delay))
    }

    /// Whether a query in RTKLIB navigation order takes the latest usable record. The
    /// explicit RTKLIB solve takes the one of RTKLIB `seleph` whatever the policy.
    fn rtklib_order_takes_latest_usable(&self, request: BroadcastSelectionRequest) -> bool {
        request.honor_preference && self.selection_policy == BroadcastSelectionPolicy::LatestUsable
    }

    fn select_legacy_glonass(
        &self,
        sat: GnssSatelliteId,
        selection: SelectionEpoch<'_>,
        request: BroadcastSelectionRequest,
    ) -> Result<SelectedBroadcast<'_>, BroadcastSelectionError> {
        if request.rtklib_order {
            let epoch = selection
                .rtklib_epoch()
                .ok_or(BroadcastSelectionError::NoEphemeris)?;
            let records = || {
                self.rtklib_glonass_selection
                    .iter()
                    .map(|&i| &self.glonass[i])
                    .filter(|rec| rec.satellite_id == sat)
            };
            let rec = if self.rtklib_order_takes_latest_usable(request) {
                let t_gpst_s = epoch.parts().0 as f64 + epoch.parts().1;
                self.select_glonass_latest_usable(sat, t_gpst_s)
                    .ok_or(BroadcastSelectionError::NoEphemeris)?
            } else {
                rtklib_nearest_record(
                    records(),
                    epoch,
                    GLONASS_MAX_AGE_S,
                    false,
                    rtklib_glonass_epoch,
                )
                .ok_or(BroadcastSelectionError::NoEphemeris)?
                .0
            };
            if rec.clk_bias.abs() > 1.0 {
                return Err(BroadcastSelectionError::NoEphemeris);
            }
            let first = records()
                .next()
                .ok_or(BroadcastSelectionError::NoEphemeris)?;
            return Ok(SelectedBroadcast::Glonass {
                record: rec,
                first,
                code: request.code,
            });
        }
        let rec = match selection {
            SelectionEpoch::Scalar(t_j2000_s, _) => {
                self.select_glonass(sat, t_j2000_s).map(|(r, _)| r)
            }
            SelectionEpoch::Exact(exact) | SelectionEpoch::Rtklib(_, exact) => {
                self.select_glonass_at_epoch_query(sat, exact)
            }
        }
        .ok_or(BroadcastSelectionError::NoEphemeris)?;
        Ok(SelectedBroadcast::Glonass {
            record: rec,
            first: rec,
            code: request.code,
        })
    }

    fn select_legacy_sbas(
        &self,
        sat: GnssSatelliteId,
        selection: SelectionEpoch<'_>,
        request: BroadcastSelectionRequest,
    ) -> Result<SelectedBroadcast<'_>, BroadcastSelectionError> {
        if request.rtklib_order {
            let epoch = selection
                .rtklib_epoch()
                .ok_or(BroadcastSelectionError::NoEphemeris)?;
            let record = if self.rtklib_order_takes_latest_usable(request) {
                let t_gpst_s = epoch.parts().0 as f64 + epoch.parts().1;
                self.select_sbas_latest_usable(sat, t_gpst_s)
                    .ok_or(BroadcastSelectionError::NoEphemeris)?
            } else {
                rtklib_nearest_record(
                    self.rtklib_sbas_selection.iter().map(|&i| &self.sbas[i]),
                    epoch,
                    SBAS_MAX_AGE_S,
                    false,
                    |rec| {
                        (rec.satellite_id == sat)
                            .then(|| rtklib_sbas_epoch(rec))
                            .flatten()
                    },
                )
                .ok_or(BroadcastSelectionError::NoEphemeris)?
                .0
            };
            return Ok(SelectedBroadcast::Sbas { record });
        }
        let record = match selection {
            SelectionEpoch::Scalar(t_j2000_s, _) => {
                self.select_sbas(sat, t_j2000_s).map(|(r, _)| r)
            }
            SelectionEpoch::Exact(exact) | SelectionEpoch::Rtklib(_, exact) => {
                self.select_sbas_at_epoch_query(sat, exact)
            }
        }
        .ok_or(BroadcastSelectionError::NoEphemeris)?;
        Ok(SelectedBroadcast::Sbas { record })
    }

    fn select_legacy_keplerian(
        &self,
        sat: GnssSatelliteId,
        selection: SelectionEpoch<'_>,
        request: BroadcastSelectionRequest,
    ) -> Result<SelectedBroadcast<'_>, BroadcastSelectionError> {
        if request.rtklib_order {
            let epoch = selection
                .rtklib_epoch()
                .ok_or(BroadcastSelectionError::NoEphemeris)?;
            let use_policy = request.honor_preference
                && matches!(sat.system, GnssSystem::Gps | GnssSystem::Qzss)
                && self
                    .records
                    .iter()
                    .any(|r| r.satellite_id == sat && r.message.is_cnav_family());
            let (rec, first) = if self.rtklib_order_takes_latest_usable(request) {
                let t_gpst_s = epoch.parts().0 as f64 + epoch.parts().1;
                let t_native_s = if sat.system == GnssSystem::BeiDou {
                    t_gpst_s - crate::constants::GPST_MINUS_BDT_S
                } else {
                    t_gpst_s
                };
                let selected = self
                    .select_latest_usable(sat, t_native_s)
                    .ok_or(BroadcastSelectionError::NoEphemeris)?;
                (selected, selected)
            } else if use_policy {
                // Keep the families distinct even at equal issues and reference
                // epochs. Health is applied only after selection, as in satexclude.
                let records = || {
                    self.selection
                        .iter()
                        .map(|&i| &self.records[i])
                        .filter(|record| record.satellite_id == sat)
                };
                let mut best = None;
                for record in records() {
                    let Some(toe) = rtklib_week_tow_epoch(record.toe) else {
                        continue;
                    };
                    let age = toe.seconds_since(epoch).abs();
                    if age > keplerian_max_dtoe_s(sat.system) {
                        continue;
                    }
                    let rank = (
                        !self.is_preferred_family(record),
                        age,
                        cnav_tie_rank(record.message),
                    );
                    if best.is_none_or(|(key, _)| rank <= key) {
                        best = Some((rank, record));
                    }
                }
                let (_, selected) = best.ok_or(BroadcastSelectionError::NoEphemeris)?;
                let first = records()
                    .find(|record| {
                        record.message.is_cnav_family() == selected.message.is_cnav_family()
                    })
                    .ok_or(BroadcastSelectionError::NoEphemeris)?;
                (selected, first)
            } else {
                let (selected, _) = self
                    .rtklib_select_keplerian(sat, epoch)
                    .ok_or(BroadcastSelectionError::NoEphemeris)?;
                let first = self
                    .rtklib_keplerian_records(sat)
                    .next()
                    .ok_or(BroadcastSelectionError::NoEphemeris)?;
                (selected, first)
            };
            return Ok(SelectedBroadcast::Keplerian {
                record: rec,
                delay_record: first,
                code: request.code,
                beidou_signals: self.beidou_spp_signals,
            });
        }
        let rec = match selection {
            SelectionEpoch::Scalar(t_j2000_s, _) => self.select_record_at(sat, t_j2000_s),
            SelectionEpoch::Exact(exact) | SelectionEpoch::Rtklib(_, exact) => {
                self.select_record_at_epoch_query(sat, exact)
            }
        }
        .ok_or(BroadcastSelectionError::NoEphemeris)?;
        Ok(SelectedBroadcast::Keplerian {
            record: rec,
            delay_record: rec,
            code: request.code,
            beidou_signals: self.beidou_spp_signals,
        })
    }

    fn select_modern(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        matches: impl Fn(&super::ModernBroadcastRecord) -> bool,
    ) -> Option<&super::ModernBroadcastRecord> {
        let mut best: Option<(&super::ModernBroadcastRecord, ExactEpochQuery, Option<f64>)> = None;
        for record in self
            .modern
            .iter()
            .filter(|r| r.satellite_id == sat && matches(r) && r.is_usable())
        {
            let Some(reference) = exact_gpst_week_tow(record.toe) else {
                continue;
            };
            if !record
                .validity_limit_s()
                .and_then(|limit| within_exact_interval(epoch, &reference, limit))
                .unwrap_or(false)
            {
                continue;
            }
            let transmission = record.transmission_time_sow().and_then(|sow| {
                let start = exact_gpst_week_tow(GnssWeekTow {
                    tow_s: 0.0,
                    ..record.toc
                })?;
                let raw = start.checked_add_binary_seconds(sow)?;
                let toc = exact_gpst_week_tow(record.toc)?;
                let shift = adjust_week(0.0, -raw.seconds_since_query(&toc));
                let time = raw.checked_add_binary_seconds(shift)?;
                (epoch.compare_interval_query(&time, 0.0)? != Ordering::Less)
                    .then(|| time.seconds_since_query(epoch))
            });
            if best
                .as_ref()
                .is_none_or(|(_, old_reference, old_transmission)| {
                    let distance = epoch.compare_distance_to(&reference, old_reference);
                    if self.selection_policy == BroadcastSelectionPolicy::LatestUsable {
                        return compare_optional_ttr(*old_transmission, transmission)
                            .then(distance)
                            != Ordering::Greater;
                    }
                    distance != Ordering::Greater
                })
            {
                best = Some((record, reference, transmission));
            }
        }
        best.map(|(record, _, _)| record)
    }

    /// Select the broadcast record used for `sat` at `t_j2000_s`.
    ///
    /// The selection uses the same message preference, native-system time
    /// mapping, and limits as [`EphemerisSource::position_clock_at_j2000_s`].
    /// Non-Keplerian systems return `None`.
    pub fn select_record_at(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&BroadcastRecord> {
        let (t_native_s, _, _) = query_native_time(sat, t_j2000_s)?;
        self.select(sat, t_native_s)
    }

    pub(crate) fn select_record_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&BroadcastRecord> {
        self.select_exact(sat, selection_epoch)
    }

    /// Broadcast group delay, seconds, of the record selected for `sat` at `t_j2000_s`,
    /// the one [`EphemerisSource::position_clock_at_j2000_s`] evaluates, for the
    /// single-frequency user of its message: GPS, QZSS and NavIC LNAV TGD, Galileo I/NAV
    /// BGD E5b/E1, Galileo F/NAV BGD E5a/E1, BeiDou TGD1, CNAV TGD less ISC L1C/A, and
    /// for GLONASS `-ΔτN / (γ - 1)` from the record's L1/L2 group delay difference
    /// ([`GlonassRecord::single_frequency_group_delay_s`]). The clock this store returns
    /// does not include it, as RTKLIB `satposs` returns none; a single-frequency
    /// pseudorange model subtracts it from that clock, as RTKLIB `pntpos` applies it to
    /// the pseudorange. `None` where no record is selected, for a GLONASS record that
    /// states no delay, and for SBAS.
    pub fn single_frequency_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<f64> {
        let epoch = exact_selection_epoch(t_j2000_s)?;
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Scalar(t_j2000_s, &epoch),
                BroadcastSelectionRequest::single_frequency(),
            )
            .ok()?;
        selected.nominal_single_frequency_delay_s().ok().flatten()
    }

    /// Select the BeiDou carriers of SPP and differential code pseudoranges. The first
    /// carrier is used for single-frequency code; both are used for an
    /// already formed ionosphere-free code. The default is B1I/B3I.
    /// For RINEX assembly with a different BeiDou `SignalPolicy`, select
    /// the same carrier here as in that policy.
    /// Both carriers must be distinct.
    pub fn set_beidou_spp_signals(
        &mut self,
        first: BeidouSppSignal,
        second: BeidouSppSignal,
    ) -> CoreResult<()> {
        if first.frequency_hz() == second.frequency_hz() {
            return Err(invalid_input("BeiDou SPP carriers", "equal frequencies"));
        }
        self.beidou_spp_signals = (first, second);
        Ok(())
    }

    /// BeiDou carriers of SPP and differential code pseudoranges, in the order of
    /// [`set_beidou_spp_signals`](Self::set_beidou_spp_signals).
    #[must_use]
    pub const fn beidou_spp_signals(&self) -> (BeidouSppSignal, BeidouSppSignal) {
        self.beidou_spp_signals
    }

    /// Bias-corrected ionosphere-free code from two raw BeiDou pseudoranges
    /// at the reception epoch, using the configured carriers and the first
    /// navigation record's group delays as RTKLIB `prange` does.
    ///
    /// Supply the result with
    /// [`crate::spp::SppPlacementOptions::beidou_if_bias_corrected`] enabled,
    /// and the first raw code for satellite placement. This preserves the
    /// operation order of `prange`, including the subtraction before division.
    /// Returns `None` when the satellite has no selected navigation record or
    /// the combination is undefined.
    pub fn beidou_ionosphere_free_code_at(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        first_m: f64,
        second_m: f64,
    ) -> Option<f64> {
        let (first, second) = self.beidou_spp_signals;
        let query = receive_epoch.into_epoch_query()?;
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Rtklib(receive_epoch, &query),
                BroadcastSelectionRequest::rtklib(
                    crate::spp::PseudorangeCode::IonosphereFree,
                    true,
                ),
            )
            .ok()?;
        match selected {
            SelectedBroadcast::Modern { record, .. } => {
                let first_bias = record.beidou_code_delay_s(first).ok()? * crate::constants::C_M_S;
                let second_bias =
                    record.beidou_code_delay_s(second).ok()? * crate::constants::C_M_S;
                let ratio = first.frequency_hz() / second.frequency_hz();
                let gamma = ratio * ratio;
                let code = ((second_m - gamma * first_m) - (second_bias - gamma * first_bias))
                    / (1.0 - gamma);
                code.is_finite().then_some(code)
            }
            SelectedBroadcast::Keplerian { delay_record, .. }
                if sat.system == GnssSystem::BeiDou
                    && !first.requires_cnav()
                    && !second.requires_cnav() =>
            {
                delay_record
                    .group_delays
                    .beidou_ionosphere_free_code_m(first, second, first_m, second_m)
            }
            _ => None,
        }
    }

    /// Satellite clock offset, seconds, that RTKLIB `satposs` places a pseudorange's
    /// transmission epoch with (`ephclk`): the clock at satellite clock time `t_j2000_s` of
    /// the record selected for `sat` at `selection_j2000_s`, the observation epoch RTKLIB
    /// selects by (`seleph(teph, ...)`, `selgeph`, `selseph`), as `eph2clk` forms it for a
    /// Keplerian record ([`crate::ephemeris::satellite_clock_bias_s`]), `geph2clk` for
    /// GLONASS ([`GlonassRecord::clock_bias_s`]) and `seph2clk` for SBAS, without the
    /// relativistic term or a group delay. `None` where no record is selected.
    pub fn transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<f64> {
        let selection_epoch = exact_selection_epoch(selection_j2000_s)?;
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
                BroadcastSelectionRequest::single_frequency(),
            )
            .ok()?;
        selected
            .transmit_epoch_clock_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
    }

    /// Velocity in metres per second of the record selected for `sat` at `t_j2000_s`.
    /// CNAV uses Orekit's differentiated Earth-fixed position. Other broadcast models
    /// use the difference of the selected record's positions at the exact epoch and
    /// [`EPHPOS_STEP_S`] later, as RTKLIB `ephpos` does.
    pub(crate) fn selected_record_velocity(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        self.selected_record_velocity_at(sat, t_j2000_s, t_j2000_s)
    }

    /// [`Self::selected_record_velocity`] of the record selected at `selection_j2000_s`,
    /// evaluated at `t_j2000_s`, as RTKLIB `satposs` selects it by the observation epoch.
    pub(crate) fn selected_record_velocity_at(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        let epoch = ExactEpoch::from_binary_j2000_seconds(t_j2000_s)?;
        let selection_epoch = exact_selection_epoch(selection_j2000_s)?;
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
                BroadcastSelectionRequest::single_frequency(),
            )
            .ok()?;
        selected.velocity_at_epoch_query(sat, &epoch)
    }

    /// [`Self::selected_record_velocity_at`] at an exact epoch, such as a transmission
    /// epoch RTKLIB holds as a whole second and a binary64 fraction that no single `f64`
    /// of J2000 seconds states.
    pub(crate) fn selected_record_velocity_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        let selection = exact_selection_epoch(selection_j2000_s)?;
        self.record_velocity_for_code_at_query(
            sat,
            None,
            epoch,
            &selection,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    pub(crate) fn selected_record_velocity_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Option<[f64; 3]> {
        let selection = exact_selection_epoch(selection_j2000_s)?;
        self.record_velocity_for_code_at_query(sat, None, epoch, &selection, code)
    }

    pub(crate) fn record_velocity_at_query(
        &self,
        sat: GnssSatelliteId,
        iode: Option<u8>,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
    ) -> Option<[f64; 3]> {
        self.record_velocity_for_code_at_query(
            sat,
            iode,
            epoch,
            selection,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    pub(crate) fn record_velocity_for_code_at_query(
        &self,
        sat: GnssSatelliteId,
        iode: Option<u8>,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> Option<[f64; 3]> {
        if let Some(iode) = iode {
            let rec = self.select_by_iode_at_epoch_query(sat, iode, selection)?;
            return keplerian_record_velocity_at_query(rec, sat, epoch);
        }
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Exact(selection),
                BroadcastSelectionRequest::for_code(code),
            )
            .ok()?;
        selected.velocity_at_epoch_query(sat, epoch)
    }

    /// Velocity of the Keplerian GPS LNAV record with issue byte `iode` valid at
    /// `t_j2000_s`: its positions at `t_j2000_s` and 1 ms later, differenced, as RTKLIB
    /// `ephpos` forms it for an IODE-selected record.
    pub(crate) fn iode_record_velocity(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        self.iode_record_velocity_at(sat, iode, t_j2000_s, t_j2000_s)
    }

    /// [`Self::iode_record_velocity`] of the record selected at `selection_j2000_s`.
    pub(crate) fn iode_record_velocity_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        let rec = self.select_by_iode_at(sat, iode, selection_j2000_s)?;
        keplerian_record_velocity_at_query(
            rec,
            sat,
            &ExactEpoch::from_binary_j2000_seconds(t_j2000_s)?,
        )
    }

    /// Select the record for `sat` with a matching GPS LNAV issue byte at `t`: the first
    /// candidate in selection order within the system's limit, as RTKLIB `seleph` returns
    /// for an IODE.
    pub fn select_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<&BroadcastRecord> {
        let (t_native_s, _, _) = query_native_time(sat, t_j2000_s)?;
        self.first_valid(sat, t_native_s, |r| {
            r.issue_of_data
                == Some(BroadcastIssue {
                    issue: u32::from(iode),
                    message: NavMessage::GpsLnav,
                })
        })
    }

    pub(crate) fn select_by_iode_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&BroadcastRecord> {
        self.first_valid_exact(sat, selection_epoch, |record| {
            record.issue_of_data
                == Some(BroadcastIssue {
                    issue: u32::from(iode),
                    message: NavMessage::GpsLnav,
                })
        })
    }

    /// Evaluate a matching issue-specific broadcast record at `t`.
    pub fn state_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let rec = self.select_by_iode_at(sat, iode, t_j2000_s)?;
        let state = evaluate_record_at_j2000_s(rec, sat, t_j2000_s)?;
        let position = state.orbit.position().ok()?;
        Some((position.as_array(), satposs_clock_s(&state)))
    }

    /// [`Self::state_by_iode_at`] with the single-frequency group delay of the same
    /// record.
    pub(crate) fn state_group_delay_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.state_group_delay_by_iode_selected_at(sat, iode, t_j2000_s, t_j2000_s)
    }

    /// [`Self::state_group_delay_by_iode_at`] at `t_j2000_s` of the record selected at
    /// `selection_j2000_s`, as RTKLIB `satpos_sbas` selects it by the observation epoch.
    pub(crate) fn state_group_delay_by_iode_selected_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        let rec = self.select_by_iode_at(sat, iode, selection_j2000_s)?;
        let state = evaluate_record_at_j2000_s(rec, sat, t_j2000_s)?;
        let position = state.orbit.position().ok()?;
        Some((
            position.as_array(),
            satposs_clock_s(&state),
            Some(rec.broadcast_clock_group_delay_s()),
        ))
    }

    pub(crate) fn state_group_delay_by_iode_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        let rec = self.select_by_iode_at_epoch_query(sat, iode, selection_epoch)?;
        let (_, _, is_geo) = super::query_native_exact_time(sat, epoch.epoch())?;
        let state = evaluate_record_at_epoch_query(rec, epoch, is_geo).ok()?;
        Some((
            state.orbit.position().ok()?.as_array(),
            satposs_clock_s(&state),
            Some(rec.broadcast_clock_group_delay_s()),
        ))
    }

    /// Select the BeiDou record for `sat` of message `nav_message` whose IOD, as IGS SSR
    /// v1.00 (IDF012) defines it for BDS, `mod(toe/720, 240)` with `toe` the BDT seconds of
    /// week, equals `iod`: the first candidate in selection order within the BeiDou
    /// limit. SSR orbit corrections name a BeiDou record by this IOD, not by its AODE.
    pub(crate) fn select_by_beidou_ssr_iod_at(
        &self,
        sat: GnssSatelliteId,
        iod: u32,
        nav_message: NavMessage,
        t_j2000_s: f64,
    ) -> Option<&BroadcastRecord> {
        if sat.system != GnssSystem::BeiDou {
            return None;
        }
        let (t_native_s, _, _) = query_native_time(sat, t_j2000_s)?;
        self.first_valid(sat, t_native_s, |r| {
            r.message == nav_message && beidou_ssr_iod(r) == Some(iod)
        })
    }

    /// The first valid record of `nav_message` for `sat` at `t_j2000_s`, in selection
    /// order, whose issue's `bits` least significant bits equal `low_bits`: how an IGS
    /// SSR Galileo correction names its I/NAV record by the eight low bits of IODnav
    /// (IGS SSR v1.00, IDF012).
    pub(crate) fn select_by_issue_low_bits_at(
        &self,
        sat: GnssSatelliteId,
        low_bits: u32,
        bits: u32,
        nav_message: NavMessage,
        t_j2000_s: f64,
    ) -> Option<&BroadcastRecord> {
        let mask = (1u32 << bits) - 1;
        let (t_native_s, _, _) = query_native_time(sat, t_j2000_s)?;
        self.first_valid(sat, t_native_s, |r| {
            r.message == nav_message
                && r.issue_of_data.is_some_and(|issue| {
                    issue.message == nav_message && issue.issue & mask == low_bits
                })
        })
    }

    pub(crate) fn select_by_issue_low_bits_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        low_bits: u32,
        bits: u32,
        nav_message: NavMessage,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&BroadcastRecord> {
        let mask = 1_u32.checked_shl(bits)?.checked_sub(1)?;
        self.first_valid_exact(sat, selection_epoch, |record| {
            record.message == nav_message
                && record.issue_of_data.is_some_and(|issue| {
                    issue.message == nav_message && issue.issue & mask == low_bits
                })
        })
    }

    pub(crate) fn select_by_issue_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        issue: BroadcastIssue,
        nav_message: NavMessage,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&BroadcastRecord> {
        if issue.message != nav_message {
            return None;
        }
        self.first_valid_exact(sat, selection_epoch, |record| {
            record.message == nav_message && record.issue_of_data == Some(issue)
        })
    }

    pub(crate) fn select_by_beidou_ssr_iod_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iod: u32,
        nav_message: NavMessage,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&BroadcastRecord> {
        if sat.system != GnssSystem::BeiDou {
            return None;
        }
        self.first_valid_exact(sat, selection_epoch, |record| {
            record.message == nav_message && beidou_ssr_iod(record) == Some(iod)
        })
    }

    /// Position, velocity and clock of the GLONASS record for `sat` whose `tb`, the 15-min
    /// index of its reference epoch in UTC + 3 h, equals `iode`, as RTKLIB `satpos_ssr`
    /// forms them for a GLONASS SSR correction: `selgeph` by that issue (RTKLIB `readrnx`
    /// forms a GLONASS record's IODE as `tb`), then `geph2pos` at `t_j2000_s` and 1 ms
    /// later. The clock is `geph2pos`'s, `-TauN + GammaN·tk` with `tk` not iterated, and
    /// carries no relativistic term, which RTKLIB adds none of for GLONASS. The record's
    /// reference epoch lies within [`GLONASS_MAX_AGE_S`] of `selection_j2000_s`, the epoch
    /// `selgeph` selects at (`teph`), and among records of that `tb` the first in selection
    /// order is taken, as `selgeph` returns for an issue.
    pub(crate) fn glonass_ssr_state(
        &self,
        sat: GnssSatelliteId,
        iode: u32,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<([f64; 3], [f64; 3], f64)> {
        let rec = self
            .glonass_selection
            .iter()
            .map(|&index| &self.glonass[index])
            .find(|r| {
                r.satellite_id == sat
                    && glonass_tb(r) == Some(iode)
                    && (selection_j2000_s - r.toe_gpst_j2000_s()).abs() <= GLONASS_MAX_AGE_S
            })?;
        if self.exclude_unusable && !rec.is_healthy() {
            return None;
        }
        let tk = t_j2000_s - rec.toe_gpst_j2000_s();
        let state0 = glonass_state0(rec);
        let start = glonass::propagate(state0, rec.acc_m_s2, tk).ok()?;
        let end = glonass::propagate(state0, rec.acc_m_s2, ephpos_stepped_tk(tk)).ok()?;
        let velocity =
            difference_velocity([start[0], start[1], start[2]], [end[0], end[1], end[2]]);
        let clock = glonass::position_clock_offset_s(rec.clk_bias, rec.gamma_n, tk);
        Some(([start[0], start[1], start[2]], velocity, clock))
    }

    pub(crate) fn glonass_ssr_state_at_query(
        &self,
        sat: GnssSatelliteId,
        iode: u32,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<([f64; 3], [f64; 3], f64)> {
        let rec = self.select_glonass_by_issue_at_epoch_query(sat, iode, selection_epoch)?;
        if self.exclude_unusable && !rec.is_healthy() {
            return None;
        }
        let reference = exact_glonass_gpst_epoch_query(rec)?;
        let tk = epoch.seconds_since_query(&reference);
        let stepped_tk = ephpos_stepped_query(epoch)?.seconds_since_query(&reference);
        let state0 = glonass_state0(rec);
        let start = glonass::propagate(state0, rec.acc_m_s2, tk).ok()?;
        let end = glonass::propagate(state0, rec.acc_m_s2, stepped_tk).ok()?;
        let velocity =
            difference_velocity([start[0], start[1], start[2]], [end[0], end[1], end[2]]);
        let clock = glonass::position_clock_offset_s(rec.clk_bias, rec.gamma_n, tk);
        Some(([start[0], start[1], start[2]], velocity, clock))
    }

    /// Keep only the records matching a predicate (e.g. a custom message/health
    /// policy on a store built with [`new`](BroadcastStore::new)). The predicate also
    /// sees Galileo messages held for RTKLIB placement and group-delay selection.
    ///
    /// The selection policy still applies to the records kept: the default leaves out
    /// unusable ones, also where the predicate accepts them; see
    /// [`new`](BroadcastStore::new).
    pub fn retain(&mut self, mut keep: impl FnMut(&BroadcastRecord) -> bool) {
        let public: Vec<_> = self.records.iter().map(&mut keep).collect();
        let mut public_galileo = self
            .records
            .iter()
            .zip(&public)
            .filter_map(|(record, &keep)| {
                (record.satellite_id.system == GnssSystem::Galileo).then_some(keep)
            });
        let galileo: Vec<_> = self
            .galileo_records
            .iter()
            .map(|record| {
                if self.exclude_unusable && !Self::is_default_message(record.message) {
                    keep(record)
                } else {
                    public_galileo.next().unwrap_or_else(|| keep(record))
                }
            })
            .collect();
        let mut public = public.into_iter();
        let mut galileo = galileo.into_iter();
        self.records.retain(|_| public.next() == Some(true));
        self.galileo_records
            .retain(|_| galileo.next() == Some(true));
        self.rtklib_galileo = rtklib_galileo_records(&self.galileo_records);
        self.selection = keplerian_selection_order(&self.records);
        self.rtklib_selection = rtklib_nav_order(self.records.iter().map(rtklib_eph_key));
    }

    /// The record for `sat` RTKLIB `seleph` selects at `t_native_s`: among the candidates
    /// in selection order within the system's limit (a Galileo record only after its
    /// `toe`), the one whose `toe` is nearest, a tie going to the later candidate. A
    /// candidate of the preferred message family (see [`NavMessagePreference`]) is taken
    /// over one of the other family.
    fn select(&self, sat: GnssSatelliteId, t_native_s: f64) -> Option<&BroadcastRecord> {
        if self.selection_policy == BroadcastSelectionPolicy::LatestUsable {
            return self.select_latest_usable(sat, t_native_s);
        }
        let tmax = keplerian_max_dtoe_s(sat.system);
        let mut preferred: Option<(usize, f64)> = None;
        let mut fallback: Option<(usize, f64)> = None;
        for &index in &self.selection {
            let record = &self.records[index];
            if record.satellite_id != sat {
                continue;
            }
            let Some(t) = distance_within(record, t_native_s, tmax) else {
                continue;
            };
            let slot = if self.is_preferred_family(record) {
                &mut preferred
            } else {
                &mut fallback
            };
            let better = match *slot {
                None => true,
                Some((current, tmin)) => {
                    t < tmin
                        || (t == tmin
                            && cnav_tie_rank(record.message)
                                <= cnav_tie_rank(self.records[current].message))
                }
            };
            if better {
                *slot = Some((index, t));
            }
        }
        let record = &self.records[preferred.or(fallback)?.0];
        (!self.exclude_unusable || !keplerian_excluded(record)).then_some(record)
    }

    fn select_exact(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&BroadcastRecord> {
        if self.selection_policy == BroadcastSelectionPolicy::LatestUsable {
            return self.select_exact_latest_usable(sat, selection_epoch);
        }
        let mut preferred: Option<usize> = None;
        let mut fallback: Option<usize> = None;
        for &record_index in &self.selection {
            let record = &self.records[record_index];
            if record.satellite_id != sat || !record_within_exact_limit(record, selection_epoch) {
                continue;
            }
            let slot = if self.is_preferred_family(record) {
                &mut preferred
            } else {
                &mut fallback
            };
            let better = match *slot {
                None => true,
                Some(current_index) => {
                    let current = &self.records[current_index];
                    let candidate_epoch = exact_record_toe_gpst(record)?;
                    let current_epoch = exact_record_toe_gpst(current)?;
                    match selection_epoch.compare_distance_to(&candidate_epoch, &current_epoch) {
                        Ordering::Less => true,
                        Ordering::Equal => {
                            cnav_tie_rank(record.message) <= cnav_tie_rank(current.message)
                        }
                        Ordering::Greater => false,
                    }
                }
            };
            if better {
                *slot = Some(record_index);
            }
        }
        let record = &self.records[preferred.or(fallback)?];
        (!self.exclude_unusable || !keplerian_excluded(record)).then_some(record)
    }

    /// The first candidate for `sat` in selection order within the system's limit (a
    /// Galileo record only after its `toe`) that `matches`, as RTKLIB `seleph` returns a
    /// record for a given issue.
    fn first_valid(
        &self,
        sat: GnssSatelliteId,
        t_native_s: f64,
        matches: impl Fn(&BroadcastRecord) -> bool,
    ) -> Option<&BroadcastRecord> {
        let tmax = keplerian_max_dtoe_s(sat.system);
        let record = self
            .selection
            .iter()
            .map(|&index| &self.records[index])
            .find(|r| {
                r.satellite_id == sat
                    && matches(r)
                    && distance_within(r, t_native_s, tmax).is_some()
            })?;
        (!self.exclude_unusable || !keplerian_health_excluded(record)).then_some(record)
    }

    fn first_valid_exact(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
        matches: impl Fn(&BroadcastRecord) -> bool,
    ) -> Option<&BroadcastRecord> {
        let record = self
            .selection
            .iter()
            .map(|&record_index| &self.records[record_index])
            .find(|record| {
                record.satellite_id == sat
                    && matches(record)
                    && record_within_exact_limit(record, selection_epoch)
            })?;
        (!self.exclude_unusable || !keplerian_health_excluded(record)).then_some(record)
    }

    fn is_preferred_family(&self, record: &BroadcastRecord) -> bool {
        if !matches!(
            record.satellite_id.system,
            GnssSystem::Gps | GnssSystem::Qzss
        ) {
            return true;
        }
        match self.message_preference {
            NavMessagePreference::PreferLegacy => !record.message.is_cnav_family(),
            NavMessagePreference::PreferModern => record.message.is_cnav_family(),
        }
    }

    /// Select the broadcast record matching a specific issue and message at the query
    /// epoch: the first candidate in selection order within the system's limit, as
    /// RTKLIB `seleph` returns for an issue.
    pub fn select_by_issue_at(
        &self,
        sat: GnssSatelliteId,
        issue: BroadcastIssue,
        nav_message: NavMessage,
        t_j2000_s: f64,
    ) -> Option<&BroadcastRecord> {
        if issue.message != nav_message {
            return None;
        }
        let (t_native_s, _, _) = query_native_time(sat, t_j2000_s)?;
        self.first_valid(sat, t_native_s, |r| {
            r.message == nav_message && r.issue_of_data == Some(issue)
        })
    }

    /// The GLONASS record for `sat` RTKLIB `selgeph` selects at the GPS-time query
    /// `t_j2000_s`: the nearest reference epoch within [`GLONASS_MAX_AGE_S`], a tie going
    /// to the later candidate in selection order, with `tk` = query − the record's
    /// reference epoch in GPS time.
    fn select_glonass(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<(&GlonassRecord, f64)> {
        if !t_j2000_s.is_finite() {
            return None;
        }
        if self.selection_policy == BroadcastSelectionPolicy::LatestUsable {
            let rec = self.select_glonass_latest_usable(sat, t_j2000_s)?;
            return Some((rec, t_j2000_s - rec.toe_gpst_j2000_s()));
        }
        let mut best: Option<(usize, f64)> = None;
        for &index in &self.glonass_selection {
            let record = &self.glonass[index];
            if record.satellite_id != sat {
                continue;
            }
            let t = (record.toe_gpst_j2000_s() - t_j2000_s).abs();
            if !t.is_finite() || t > GLONASS_MAX_AGE_S {
                continue;
            }
            if best.is_none_or(|(_, tmin)| t <= tmin) {
                best = Some((index, t));
            }
        }
        let rec = &self.glonass[best?.0];
        if self.exclude_unusable && !rec.is_healthy() {
            return None;
        }
        Some((rec, t_j2000_s - rec.toe_gpst_j2000_s()))
    }

    fn select_glonass_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&GlonassRecord> {
        if self.selection_policy == BroadcastSelectionPolicy::LatestUsable {
            return self.select_glonass_exact_latest_usable(sat, selection_epoch);
        }
        let mut best: Option<usize> = None;
        for &record_index in &self.glonass_selection {
            let record = &self.glonass[record_index];
            if record.satellite_id != sat
                || !glonass_record_within_exact_limit(record, selection_epoch, GLONASS_MAX_AGE_S)
            {
                continue;
            }
            let better = match best {
                None => true,
                Some(current_index) => {
                    let candidate_epoch = exact_glonass_gpst_epoch_query(record)?;
                    let current_epoch =
                        exact_glonass_gpst_epoch_query(&self.glonass[current_index])?;
                    selection_epoch.compare_distance_to(&candidate_epoch, &current_epoch)
                        != Ordering::Greater
                }
            };
            if better {
                best = Some(record_index);
            }
        }
        let record = &self.glonass[best?];
        if self.exclude_unusable && !record.is_healthy() {
            return None;
        }
        Some(record)
    }

    fn select_glonass_by_issue_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: u32,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&GlonassRecord> {
        self.glonass_selection
            .iter()
            .map(|&record_index| &self.glonass[record_index])
            .find(|record| {
                record.satellite_id == sat
                    && glonass_tb(record) == Some(iode)
                    && glonass_record_within_exact_limit(record, selection_epoch, GLONASS_MAX_AGE_S)
            })
            .filter(|record| !self.exclude_unusable || record.is_healthy())
    }

    /// The SBAS record for `sat` RTKLIB `selseph` selects at the GPS-time query
    /// `t_j2000_s`: the nearest reference epoch within [`SBAS_MAX_AGE_S`], a tie going to
    /// the later candidate in selection order, with `t` = query − `t0`.
    fn select_sbas(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<(&SbasRecord, f64)> {
        if !t_j2000_s.is_finite() {
            return None;
        }
        if self.selection_policy == BroadcastSelectionPolicy::LatestUsable {
            let rec = self.select_sbas_latest_usable(sat, t_j2000_s)?;
            return Some((rec, t_j2000_s - rec.t0_j2000_s()));
        }
        let mut best: Option<(usize, f64)> = None;
        for &index in &self.nearest_sbas_selection {
            let record = &self.sbas[index];
            if record.satellite_id != sat {
                continue;
            }
            let t = (record.t0_j2000_s() - t_j2000_s).abs();
            if !t.is_finite() || t > SBAS_MAX_AGE_S {
                continue;
            }
            if best.is_none_or(|(_, tmin)| t <= tmin) {
                best = Some((index, t));
            }
        }
        let rec = &self.sbas[best?.0];
        if self.exclude_unusable && sbas_excluded(rec) {
            return None;
        }
        Some((rec, t_j2000_s - rec.t0_j2000_s()))
    }

    /// SBAS broadcast state named by an SSR orbit issue, selecting among only the
    /// matching records at the observation epoch and evaluating the selected record at
    /// the transmit epoch. IGS SSR names `IODN`; native RTCM SSR names `t0 mod 8192 s`
    /// in 16-second units. RINEX SBAS navigation records do not carry the native IOD
    /// CRC, so that field is retained in the SSR correction but cannot be cross-checked
    /// against this broadcast source.
    pub(crate) fn sbas_ssr_state(
        &self,
        sat: GnssSatelliteId,
        issue: u32,
        igs_ssr: bool,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<([f64; 3], [f64; 3], f64)> {
        if sat.system != GnssSystem::Sbas
            || !t_j2000_s.is_finite()
            || !selection_j2000_s.is_finite()
        {
            return None;
        }
        let mut best: Option<(usize, f64)> = None;
        for &index in &self.sbas_selection {
            let record = &self.sbas[index];
            if record.satellite_id != sat {
                continue;
            }
            let age = (record.t0_j2000_s() - selection_j2000_s).abs();
            if !age.is_finite()
                || age > SBAS_MAX_AGE_S
                || !sbas_issue_matches(record, issue, igs_ssr)
            {
                continue;
            }
            if best.is_none_or(|(_, best_age)| age <= best_age) {
                best = Some((index, age));
            }
        }
        let record = &self.sbas[best?.0];
        if self.exclude_unusable && sbas_excluded(record) {
            return None;
        }
        let t = t_j2000_s - record.t0_j2000_s();
        let position = record.position_at(t);
        let next_position = record.position_at(ephpos_stepped_tk(t));
        let velocity = [
            (next_position[0] - position[0]) / EPHPOS_STEP_S,
            (next_position[1] - position[1]) / EPHPOS_STEP_S,
            (next_position[2] - position[2]) / EPHPOS_STEP_S,
        ];
        let clock = record.af0_s + record.af1_s_s * t;
        Some((position, velocity, clock))
    }

    pub(crate) fn sbas_ssr_state_at_query(
        &self,
        sat: GnssSatelliteId,
        issue: u32,
        igs_ssr: bool,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<([f64; 3], [f64; 3], f64)> {
        if sat.system != GnssSystem::Sbas {
            return None;
        }
        let mut best: Option<usize> = None;
        for &record_index in &self.sbas_selection {
            let record = &self.sbas[record_index];
            if record.satellite_id != sat
                || !sbas_record_within_exact_limit(record, selection_epoch, SBAS_MAX_AGE_S)
                || !sbas_issue_matches_exact(record, issue, igs_ssr)
            {
                continue;
            }
            let better = match best {
                None => true,
                Some(current_index) => {
                    let candidate_epoch = exact_sbas_epoch_query(record)?;
                    let current_epoch = exact_sbas_epoch_query(&self.sbas[current_index])?;
                    selection_epoch.compare_distance_to(&candidate_epoch, &current_epoch)
                        != Ordering::Greater
                }
            };
            if better {
                best = Some(record_index);
            }
        }
        let record = &self.sbas[best?];
        if self.exclude_unusable && sbas_excluded(record) {
            return None;
        }
        let reference = exact_sbas_epoch_query(record)?;
        let elapsed_s = epoch.seconds_since_query(&reference);
        let stepped_s = ephpos_stepped_query(epoch)?.seconds_since_query(&reference);
        let position = record.position_at(elapsed_s);
        let next_position = record.position_at(stepped_s);
        let velocity = difference_velocity(position, next_position);
        let clock = record.af0_s + record.af1_s_s * elapsed_s;
        Some((position, velocity, clock))
    }

    fn select_sbas_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&SbasRecord> {
        if self.selection_policy == BroadcastSelectionPolicy::LatestUsable {
            return self.select_sbas_exact_latest_usable(sat, selection_epoch);
        }
        let mut best: Option<usize> = None;
        for &record_index in &self.nearest_sbas_selection {
            let record = &self.sbas[record_index];
            if record.satellite_id != sat
                || !sbas_record_within_exact_limit(record, selection_epoch, SBAS_MAX_AGE_S)
            {
                continue;
            }
            let better = match best {
                None => true,
                Some(current_index) => {
                    let candidate_epoch = exact_sbas_epoch_query(record)?;
                    let current_epoch = exact_sbas_epoch_query(&self.sbas[current_index])?;
                    selection_epoch.compare_distance_to(&candidate_epoch, &current_epoch)
                        != Ordering::Greater
                }
            };
            if better {
                best = Some(record_index);
            }
        }
        let record = &self.sbas[best?];
        if self.exclude_unusable && sbas_excluded(record) {
            return None;
        }
        Some(record)
    }
}

fn sbas_issue_matches(record: &SbasRecord, issue: u32, igs_ssr: bool) -> bool {
    if igs_ssr {
        return issue <= u32::from(u8::MAX) && record.iodn == Some(f64::from(issue));
    }
    if issue > 0x1FF {
        return false;
    }
    let t0_sow = (record.t0_j2000_s().rem_euclid(SECONDS_PER_WEEK) + J2000_GPS_SECONDS_OF_WEEK)
        .rem_euclid(SECONDS_PER_WEEK);
    (t0_sow / 16.0).floor() as u32 % 512 == issue
}

fn sbas_issue_matches_exact(record: &SbasRecord, issue: u32, igs_ssr: bool) -> bool {
    if igs_ssr {
        return issue <= u32::from(u8::MAX) && record.iodn == Some(f64::from(issue));
    }
    if issue > 0x1FF {
        return false;
    }
    let Some(epoch) = ExactEpoch::from_civil(
        record.epoch.year,
        i32::from(record.epoch.month),
        i32::from(record.epoch.day),
        i32::from(record.epoch.hour),
        i32::from(record.epoch.minute),
        record.epoch.second,
    ) else {
        return false;
    };
    let before_whole_second = epoch.attoseconds() == 0 && epoch.sub_attosecond().0 < 0;
    let whole_sow = (epoch.whole_seconds().rem_euclid(SECONDS_PER_WEEK_I64)
        - i64::from(before_whole_second)
        + J2000_GPS_SECONDS_OF_WEEK as i64)
        .rem_euclid(SECONDS_PER_WEEK_I64);
    (whole_sow / 16) as u32 % 512 == issue
}

/// RTKLIB `MAX_VAR_EPH`: the largest ephemeris variance `satexclude` accepts, m².
const MAX_VAR_EPH_M2: f64 = 300.0 * 300.0;

/// RTKLIB `rinex.c` `ura_eph`: the URA values (m) of URA indices 0-14.
const URA_EPH_M: [f64; 15] = [
    2.4, 3.4, 4.85, 6.85, 9.65, 13.65, 24.0, 48.0, 96.0, 192.0, 384.0, 768.0, 1536.0, 3072.0,
    6144.0,
];

/// RTKLIB `ephemeris.c` `STD_GAL_NAPA`: the Galileo error (m) for no accurate prediction.
const STD_GAL_NAPA_M: f64 = 500.0;

/// RTKLIB `ephemeris.c` `ERREPH_GLO`: the GLONASS broadcast ephemeris error (m).
const ERREPH_GLO_M: f64 = 5.0;

/// RTKLIB `uraindex`: the first URA index whose value is at least `value`, 15 past the
/// table.
fn ura_index(value: f64) -> usize {
    URA_EPH_M
        .iter()
        .position(|&ura| ura >= value)
        .unwrap_or(URA_EPH_M.len())
}

/// RTKLIB `var_uraeph` for a URA index, m² (6144² past the table).
pub(crate) fn ura_variance_m2(index: usize) -> f64 {
    let ura = URA_EPH_M.get(index).copied().unwrap_or(6144.0);
    ura * ura
}

/// RTKLIB `var_uraeph` of a Galileo SISA (m) through `sisa_index`, m²: a SISA below 0 or
/// above 6 m is no accurate prediction.
fn sisa_variance_m2(value: f64) -> f64 {
    let std = if !(0.0..=6.0).contains(&value) {
        STD_GAL_NAPA_M
    } else {
        let index = if value <= 0.49 {
            (value / 0.01).round()
        } else if value <= 0.98 {
            ((value - 0.5) / 0.02).round() + 50.0
        } else if value <= 1.96 {
            ((value - 1.0) / 0.04).round() + 75.0
        } else {
            ((value - 2.0) / 0.16).round() + 100.0
        };
        if index <= 49.0 {
            index * 0.01
        } else if index <= 74.0 {
            0.5 + (index - 50.0) * 0.02
        } else if index <= 99.0 {
            1.0 + (index - 75.0) * 0.04
        } else if index <= 125.0 {
            2.0 + (index - 100.0) * 0.16
        } else {
            STD_GAL_NAPA_M
        }
    };
    std * std
}

/// RTKLIB `var_uraeph` of a Keplerian record, m²: the Galileo SISA through `sisa_index`,
/// the URA index of the stated accuracy through `uraindex` otherwise. A blank accuracy is
/// read as 0, as RTKLIB `readrnx` reads it.
fn keplerian_variance_m2(record: &BroadcastRecord) -> f64 {
    let accuracy_m = record.sv_accuracy_m.unwrap_or(0.0);
    if record.satellite_id.system == GnssSystem::Galileo {
        sisa_variance_m2(accuracy_m)
    } else {
        ura_variance_m2(ura_index(accuracy_m))
    }
}

/// RTKLIB `var_uraeph(SYS_SBS, sva)` of an SBAS record, m², its URA read through
/// `uraindex`, a blank URA as 0.
fn sbas_variance_m2(record: &SbasRecord) -> f64 {
    ura_variance_m2(ura_index(record.ura_m.unwrap_or(0.0)))
}

/// The health part of RTKLIB `satexclude` for a Keplerian record: the health word, read
/// as RTKLIB's `(int)` reads it, is not 0, with QZSS masked by `0xFE`.
pub(crate) fn keplerian_health_excluded(record: &BroadcastRecord) -> bool {
    let mut svh = record.sv_health as i64;
    if record.satellite_id.system == GnssSystem::Qzss {
        svh &= 0xFE;
    }
    svh != 0
}

/// RTKLIB `satexclude` for a Keplerian record: the health part, then the ephemeris
/// variance against `MAX_VAR_EPH`, from the SISA for Galileo and the URA index
/// otherwise. A CNAV record with no URA prediction is excluded (RTKLIB has no CNAV
/// record); an accuracy the record leaves blank excludes nothing, as RTKLIB reads it as
/// 0.
fn keplerian_excluded(record: &BroadcastRecord) -> bool {
    if keplerian_health_excluded(record) {
        return true;
    }
    if record.message.is_cnav_family()
        && record
            .cnav
            .is_none_or(|cnav| cnav_ura_nominal_m(cnav.ura_ed_index).is_none())
    {
        return true;
    }
    let Some(accuracy_m) = record.sv_accuracy_m else {
        return false;
    };
    let variance = if record.satellite_id.system == GnssSystem::Galileo {
        sisa_variance_m2(accuracy_m)
    } else {
        ura_variance_m2(ura_index(accuracy_m))
    };
    variance > MAX_VAR_EPH_M2
}

/// RTKLIB `satexclude` for an SBAS record: health not 0, or the URA variance above
/// `MAX_VAR_EPH`.
fn sbas_excluded(record: &SbasRecord) -> bool {
    record.health as i64 != 0
        || record
            .ura_m
            .is_some_and(|ura| ura_variance_m2(ura_index(ura)) > MAX_VAR_EPH_M2)
}

/// `|toe - t|` for a candidate within `tmax` of the query, or `None`: RTKLIB `seleph`
/// skips a Galileo record whose `toe` is not before the query (`timediff(toe, time) >=
/// 0`, "AOD<=0") and any record farther than `tmax`.
fn distance_within(record: &BroadcastRecord, t_native_s: f64, tmax: f64) -> Option<f64> {
    let toe = toe_native_j2000_s(record);
    if record.satellite_id.system == GnssSystem::Galileo && toe - t_native_s >= 0.0 {
        return None;
    }
    let t = (toe - t_native_s).abs();
    (t <= tmax).then_some(t)
}

/// Move `t` by a week to lie within half a week of `reference`, as RTKLIB `adjweek` does.
fn adjust_week(t: f64, reference: f64) -> f64 {
    let dt = t - reference;
    if dt < -HALF_WEEK_S {
        t + SECONDS_PER_WEEK
    } else if dt > HALF_WEEK_S {
        t - SECONDS_PER_WEEK
    } else {
        t
    }
}

/// Move `t` by a day to lie within half a day of `reference`, as RTKLIB `adjday` does.
fn adjust_day(t: f64, reference: f64) -> f64 {
    let dt = t - reference;
    if dt < -SECONDS_PER_DAY / 2.0 {
        t + SECONDS_PER_DAY
    } else if dt > SECONDS_PER_DAY / 2.0 {
        t - SECONDS_PER_DAY
    } else {
        t
    }
}

/// Whether a Keplerian record carries the RINEX "not known" transmission-time
/// sentinel (`.9999E+09`).
fn has_unknown_transmission_time(record: &BroadcastRecord) -> bool {
    match record.cnav {
        Some(cnav) => super::is_unknown_transmission_time_s(cnav.transmission_time_sow),
        None => record
            .stated
            .transmission_time_sow
            .is_some_and(super::is_unknown_transmission_time_s),
    }
}

/// A Keplerian record's transmission time as RTKLIB `decode_eph` forms `ttr`: the
/// stated transmission time of message (0 when blank) in the stated week, moved to within
/// half a week of `toc`, in continuous seconds of the record's scale. A RINEX "not known"
/// sentinel (`.9999E+09`) sorts before every known transmission time rather than 31.7
/// years in the future.
fn transmission_key(record: &BroadcastRecord) -> f64 {
    if has_unknown_transmission_time(record) {
        return f64::NEG_INFINITY;
    }
    let toc = week_tow_native_j2000_s(record.toc);
    let sow = record.transmission_time_sow().unwrap_or(0.0);
    let ttr = week_tow_native_j2000_s(GnssWeekTow {
        system: record.toc.system,
        week: record.week,
        tow_s: sow,
    });
    adjust_week(ttr, toc)
}

/// Whether a Galileo record belongs to RTKLIB's F/NAV clock set (`code & (bit 8 | bit
/// 1)`), which `uniqeph` keeps apart from the I/NAV set.
fn galileo_fnav_set(record: &BroadcastRecord) -> bool {
    match record.galileo_data_sources() {
        Some(word) => word & ((1 << 8) | (1 << 1)) != 0,
        None => record.message == NavMessage::GalileoFnav,
    }
}

/// Canonical bit key matching `f64::eq` (`-0.0 == +0.0`, `NaN` equals nothing).
fn float_eq_bits(value: f64) -> Option<u64> {
    if value.is_nan() {
        None
    } else if value == 0.0 {
        Some(0.0_f64.to_bits())
    } else {
        Some(value.to_bits())
    }
}

fn nav_message_rank(message: NavMessage) -> u8 {
    match message {
        NavMessage::GpsLnav => 0,
        NavMessage::GpsCnav => 1,
        NavMessage::GpsCnav2 => 2,
        NavMessage::QzssLnav => 3,
        NavMessage::QzssCnav => 4,
        NavMessage::QzssCnav2 => 5,
        NavMessage::GalileoInav => 6,
        NavMessage::GalileoFnav => 7,
        NavMessage::GalileoUnclassified => 8,
        NavMessage::BeidouD1 => 9,
        NavMessage::BeidouD2 => 10,
        NavMessage::NavicLnav => 11,
    }
}

/// Indices of `records` in RTKLIB `uniqeph` order: sorted by transmission time, then
/// `toe`, then satellite (file order among equals; RTKLIB's `qsort` leaves that order
/// unspecified), with a record that repeats the last kept record's satellite, `toe` and
/// issue (and Galileo clock set and message) left out. Any record carrying the RINEX
/// unknown transmission-time sentinel (`.9999E+09`) is dropped whenever a matching
/// known-transmission record exists anywhere in `records`.
fn keplerian_selection_order(records: &[BroadcastRecord]) -> Vec<usize> {
    let keys: Vec<(f64, f64)> = records
        .iter()
        .map(|r| (transmission_key(r), toe_native_j2000_s(r)))
        .collect();
    let mut order: Vec<usize> = (0..records.len()).collect();
    if keys.iter().any(|&(ttr, _)| ttr == f64::NEG_INFINITY) {
        let dedup_key = |index: usize| {
            let record = &records[index];
            Some((
                record.satellite_id,
                float_eq_bits(keys[index].1)?,
                record.issue_of_data.map(|issue| issue.issue),
                nav_message_rank(record.message),
                record.satellite_id.system == GnssSystem::Galileo && galileo_fnav_set(record),
            ))
        };
        let known: BTreeSet<_> = (0..records.len())
            .filter(|&index| keys[index].0.is_finite())
            .filter_map(dedup_key)
            .collect();
        order.retain(|&index| {
            keys[index].0 != f64::NEG_INFINITY
                || !dedup_key(index).is_some_and(|key| known.contains(&key))
        });
    }
    order.sort_by(|&a, &b| {
        keys[a]
            .0
            .total_cmp(&keys[b].0)
            .then(keys[a].1.total_cmp(&keys[b].1))
            .then(records[a].satellite_id.cmp(&records[b].satellite_id))
            .then(galileo_fnav_set(&records[a]).cmp(&galileo_fnav_set(&records[b])))
    });
    let mut kept: Vec<usize> = Vec::with_capacity(order.len());
    for index in order {
        if let Some(&last) = kept.last() {
            let (a, b) = (&records[last], &records[index]);
            let repeat = a.satellite_id == b.satellite_id
                && keys[last].1 == keys[index].1
                && a.issue_of_data.map(|issue| issue.issue)
                    == b.issue_of_data.map(|issue| issue.issue)
                && a.message == b.message
                && (a.satellite_id.system != GnssSystem::Galileo
                    || galileo_fnav_set(a) == galileo_fnav_set(b));
            if repeat {
                continue;
            }
        }
        kept.push(index);
    }
    kept
}

fn galileo_records(records: impl Iterator<Item = BroadcastRecord>) -> Vec<BroadcastRecord> {
    records
        .filter(|record| record.satellite_id.system == GnssSystem::Galileo)
        .collect()
}

fn rtklib_galileo_records(records: &[BroadcastRecord]) -> Vec<BroadcastRecord> {
    rtklib_nav_order(records.iter().map(rtklib_eph_key))
        .into_iter()
        .map(|index| records[index])
        .collect()
}

/// A GLONASS record's frame time as RTKLIB `decode_geph` forms `tof`: the stated
/// message frame time within its UTC day (0 when blank) on the day of the stated epoch,
/// moved to within half a day of `tb`, in GPS time. A RINEX "not known" sentinel
/// (`.9999E+09`) sorts before every known frame time.
fn glonass_frame_key(record: &GlonassRecord) -> f64 {
    if record
        .message_frame_time_s
        .is_some_and(super::is_unknown_transmission_time_s)
    {
        return f64::NEG_INFINITY;
    }
    let day_start = ((record.epoch_utc_j2000_s + J2000_NOON_OFFSET_S as f64) / SECONDS_PER_DAY)
        .floor()
        * SECONDS_PER_DAY
        - J2000_NOON_OFFSET_S as f64;
    let tod = record.known_message_frame_time_s().unwrap_or(0.0) % SECONDS_PER_DAY;
    let tof = adjust_day(day_start + tod, record.toe_utc_j2000_s);
    tof + gps_minus_utc_at_utc_j2000_s(tof)
}

/// Indices of `records` in RTKLIB `uniqgeph` order: sorted by frame time, then
/// reference epoch, then satellite, with a record that repeats the last kept record's
/// satellite, reference epoch and health left out. Any record carrying the RINEX
/// unknown frame-time sentinel (`.9999E+09`) is dropped whenever a matching
/// known-frame-time record exists anywhere in `records`.
fn glonass_selection_order(records: &[GlonassRecord]) -> Vec<usize> {
    let keys: Vec<(f64, f64)> = records
        .iter()
        .map(|r| (glonass_frame_key(r), r.toe_gpst_j2000_s()))
        .collect();
    let mut order: Vec<usize> = (0..records.len()).collect();
    if keys.iter().any(|&(tof, _)| tof == f64::NEG_INFINITY) {
        let dedup_key = |index: usize| {
            let record = &records[index];
            Some((
                record.satellite_id,
                float_eq_bits(keys[index].1)?,
                float_eq_bits(record.sv_health)?,
                record.health_flags_word(),
            ))
        };
        let known: BTreeSet<_> = (0..records.len())
            .filter(|&index| keys[index].0.is_finite())
            .filter_map(dedup_key)
            .collect();
        order.retain(|&index| {
            keys[index].0 != f64::NEG_INFINITY
                || !dedup_key(index).is_some_and(|key| known.contains(&key))
        });
    }
    order.sort_by(|&a, &b| {
        keys[a]
            .0
            .total_cmp(&keys[b].0)
            .then(keys[a].1.total_cmp(&keys[b].1))
            .then(records[a].satellite_id.cmp(&records[b].satellite_id))
    });
    let mut kept: Vec<usize> = Vec::with_capacity(order.len());
    for index in order {
        if let Some(&last) = kept.last() {
            let (a, b) = (&records[last], &records[index]);
            if a.satellite_id == b.satellite_id
                && keys[last].1 == keys[index].1
                && a.sv_health == b.sv_health
                && a.health_flags_word() == b.health_flags_word()
            {
                continue;
            }
        }
        kept.push(index);
    }
    kept
}

/// An SBAS record's frame time as RTKLIB `decode_seph` forms `tof`: the stated
/// transmission time (0 when blank) in the GPS week of `t0`, moved to within half a week
/// of `t0`. A RINEX "not known" sentinel (`.9999E+09`) sorts before every known frame
/// time.
fn sbas_frame_key(record: &SbasRecord) -> f64 {
    if record
        .message_frame_time_s
        .is_some_and(super::is_unknown_transmission_time_s)
    {
        return f64::NEG_INFINITY;
    }
    let t0 = record.t0_j2000_s();
    let gps_s = t0 + crate::constants::GPS_EPOCH_TO_J2000_S;
    let week_start = (gps_s / SECONDS_PER_WEEK).floor() * SECONDS_PER_WEEK
        - crate::constants::GPS_EPOCH_TO_J2000_S;
    adjust_week(
        week_start + record.known_message_frame_time_s().unwrap_or(0.0),
        t0,
    )
}

/// Indices of `records` in RTKLIB `uniqseph` order: sorted by frame time, then `t0`, then
/// satellite, with a record that repeats the last kept record's satellite and `t0` left
/// out. Any record carrying the RINEX unknown frame-time sentinel (`.9999E+09`) is
/// dropped whenever a matching known-frame-time record exists anywhere in `records`.
fn sbas_selection_order(records: &[SbasRecord]) -> Vec<usize> {
    let keys: Vec<(f64, f64)> = records
        .iter()
        .map(|r| (sbas_frame_key(r), r.t0_j2000_s()))
        .collect();
    let mut order: Vec<usize> = (0..records.len()).collect();
    if keys.iter().any(|&(tof, _)| tof == f64::NEG_INFINITY) {
        let dedup_key =
            |index: usize| Some((records[index].satellite_id, float_eq_bits(keys[index].1)?));
        let known: BTreeSet<_> = (0..records.len())
            .filter(|&index| keys[index].0.is_finite())
            .filter_map(dedup_key)
            .collect();
        order.retain(|&index| {
            keys[index].0 != f64::NEG_INFINITY
                || !dedup_key(index).is_some_and(|key| known.contains(&key))
        });
    }
    order.sort_by(|&a, &b| {
        keys[a]
            .0
            .total_cmp(&keys[b].0)
            .then(keys[a].1.total_cmp(&keys[b].1))
            .then(records[a].satellite_id.cmp(&records[b].satellite_id))
    });
    let mut kept: Vec<usize> = Vec::with_capacity(order.len());
    for index in order {
        if let Some(&last) = kept.last() {
            if records[last].satellite_id == records[index].satellite_id
                && keys[last].1 == keys[index].1
            {
                continue;
            }
        }
        kept.push(index);
    }
    kept
}

fn glonass_state0(rec: &GlonassRecord) -> [f64; 6] {
    [
        rec.pos_m[0],
        rec.pos_m[1],
        rec.pos_m[2],
        rec.vel_m_s[0],
        rec.vel_m_s[1],
        rec.vel_m_s[2],
    ]
}

fn difference_velocity(start: [f64; 3], end: [f64; 3]) -> [f64; 3] {
    [
        (end[0] - start[0]) / EPHPOS_STEP_S,
        (end[1] - start[1]) / EPHPOS_STEP_S,
        (end[2] - start[2]) / EPHPOS_STEP_S,
    ]
}

fn validate_manual_record(record: &BroadcastRecord) -> CoreResult<()> {
    validate::finite(record.toe.tow_s, "record.toe.tow_s").map_err(non_finite)?;
    validate::finite(record.toc.tow_s, "record.toc.tow_s").map_err(non_finite)?;
    validate::finite(record.sv_health, "record.sv_health").map_err(non_finite)?;
    if let Some(accuracy) = record.sv_accuracy_m {
        validate::finite(accuracy, "record.sv_accuracy_m").map_err(non_finite)?;
    }
    if let Some(fit) = record.fit_interval_s {
        validate::finite(fit, "record.fit_interval_s").map_err(non_finite)?;
        if fit <= 0.0 {
            return Err(invalid_input("record.fit_interval_s", "not positive"));
        }
    }
    validate_group_delays(record.group_delays)?;
    validate_cnav_presence(record)?;
    if let Some(cnav) = record.cnav {
        validate_cnav_parameters(cnav)?;
    }

    if let Some(cnav) = record.cnav {
        satellite_state_cnav(
            &record.elements,
            &cnav_rates(cnav),
            &record.clock,
            &record.constants(),
            record.elements.toe_sow,
            record.broadcast_clock_group_delay_s(),
        )
        .map(|_| ())
    } else {
        satellite_state(
            &record.elements,
            &record.clock,
            &record.constants(),
            record.elements.toe_sow,
            record.broadcast_clock_group_delay_s(),
            is_beidou_geo(record.satellite_id),
        )
        .map(|_| ())
    }
}

fn validate_group_delays(delays: BroadcastGroupDelays) -> CoreResult<()> {
    for (field, value) in [
        ("group_delays.gps_tgd_s", delays.gps_tgd_s),
        (
            "group_delays.galileo_bgd_e5a_e1_s",
            delays.galileo_bgd_e5a_e1_s,
        ),
        (
            "group_delays.galileo_bgd_e5b_e1_s",
            delays.galileo_bgd_e5b_e1_s,
        ),
        ("group_delays.beidou_tgd1_s", delays.beidou_tgd1_s),
        ("group_delays.beidou_tgd2_s", delays.beidou_tgd2_s),
        ("group_delays.cnav_isc_l1ca_s", delays.cnav_isc_l1ca_s),
        ("group_delays.cnav_isc_l2c_s", delays.cnav_isc_l2c_s),
        ("group_delays.cnav_isc_l5i5_s", delays.cnav_isc_l5i5_s),
        ("group_delays.cnav_isc_l5q5_s", delays.cnav_isc_l5q5_s),
        ("group_delays.cnav_isc_l1cd_s", delays.cnav_isc_l1cd_s),
        ("group_delays.cnav_isc_l1cp_s", delays.cnav_isc_l1cp_s),
    ] {
        if let Some(value) = value {
            validate::finite(value, field).map_err(non_finite)?;
        }
    }
    Ok(())
}

fn validate_cnav_presence(record: &BroadcastRecord) -> CoreResult<()> {
    if record.message.is_cnav_family() != record.cnav.is_some() {
        return Err(invalid_input(
            "record.cnav",
            "must be present only for CNAV-family messages",
        ));
    }
    Ok(())
}

fn validate_cnav_parameters(params: CnavParameters) -> CoreResult<()> {
    validate::finite(params.adot_m_s, "record.cnav.adot_m_s").map_err(non_finite)?;
    validate::finite(
        params.delta_n0_dot_rad_s2,
        "record.cnav.delta_n0_dot_rad_s2",
    )
    .map_err(non_finite)?;
    validate::finite(params.top.tow_s, "record.cnav.top.tow_s").map_err(non_finite)?;
    validate::finite(
        params.transmission_time_sow,
        "record.cnav.transmission_time_sow",
    )
    .map_err(non_finite)?;
    if !(-16..=15).contains(&params.ura_ed_index) {
        return Err(invalid_input("record.cnav.ura_ed_index", "out of range"));
    }
    if !(-16..=15).contains(&params.ura_ned0_index) {
        return Err(invalid_input("record.cnav.ura_ned0_index", "out of range"));
    }
    if params.ura_ned1_index > 7 {
        return Err(invalid_input("record.cnav.ura_ned1_index", "out of range"));
    }
    if params.ura_ned2_index > 7 {
        return Err(invalid_input("record.cnav.ura_ned2_index", "out of range"));
    }
    Ok(())
}

fn cnav_rates(params: CnavParameters) -> CnavRates {
    CnavRates {
        adot_m_s: params.adot_m_s,
        delta_n0_dot_rad_s2: params.delta_n0_dot_rad_s2,
    }
}

/// The epoch RTKLIB `ephpos` takes a broadcast record's second position at:
/// `timeadd(time, 1E-3)`, which adds [`EPHPOS_STEP_S`] to the fraction of the
/// epoch's `gtime_t`, rounding once, and carries any whole second.
pub(crate) fn ephpos_stepped_query(epoch: &ExactEpochQuery) -> Option<ExactEpochQuery> {
    RtklibEpoch::from_epoch_query(epoch)?
        .checked_add_seconds(EPHPOS_STEP_S)?
        .into_epoch_query()
}

/// Velocity of GLONASS record `rec` at `epoch`: its positions propagated (`geph2pos`) to
/// `epoch` and to [`ephpos_stepped_query`] of it, each measured from the record's
/// reference epoch, differenced over the step, as RTKLIB `ephpos` forms it.
fn glonass_record_velocity_at_query(
    rec: &GlonassRecord,
    epoch: &ExactEpochQuery,
) -> Option<[f64; 3]> {
    let reference = exact_glonass_gpst_epoch_query(rec)?;
    let tk = epoch.seconds_since_query(&reference);
    let stepped_tk = ephpos_stepped_query(epoch)?.seconds_since_query(&reference);
    let state0 = glonass_state0(rec);
    let start = glonass::propagate(state0, rec.acc_m_s2, tk).ok()?;
    let end = glonass::propagate(state0, rec.acc_m_s2, stepped_tk).ok()?;
    Some(difference_velocity(
        [start[0], start[1], start[2]],
        [end[0], end[1], end[2]],
    ))
}

/// Velocity of SBAS record `rec` at `epoch`: its positions (`seph2pos`) at `epoch` and at
/// [`ephpos_stepped_query`] of it, differenced over the step, as RTKLIB `ephpos` forms it.
fn sbas_record_velocity_at_query(rec: &SbasRecord, epoch: &ExactEpochQuery) -> Option<[f64; 3]> {
    let reference = exact_sbas_epoch_query(rec)?;
    let start = rec.position_at(epoch.seconds_since_query(&reference));
    let end = rec.position_at(ephpos_stepped_query(epoch)?.seconds_since_query(&reference));
    Some(difference_velocity(start, end))
}

/// Velocity of a Keplerian record at the exact time from `toe`.
fn keplerian_record_velocity_at_query(
    rec: &BroadcastRecord,
    sat: GnssSatelliteId,
    epoch: &ExactEpochQuery,
) -> Option<[f64; 3]> {
    let (tk, _) = exact_record_deltas(epoch, rec)?;
    let constants = rec.constants();
    if let Some(cnav) = rec.cnav {
        return satellite_velocity_cnav_at_tk(&rec.elements, &cnav_rates(cnav), &constants, tk);
    }
    let (stepped_tk, _) = exact_record_deltas(&ephpos_stepped_query(epoch)?, rec)?;
    let position = |tk_s: f64| -> Option<[f64; 3]> {
        satellite_position_ecef_at_tk_unchecked(&rec.elements, &constants, tk_s, is_beidou_geo(sat))
            .position()
            .ok()
            .map(|position| position.as_array())
    };
    let start = position(tk)?;
    let end = position(stepped_tk)?;
    Some(difference_velocity(start, end))
}

fn finite_position_clock((position, clock): &([f64; 3], f64)) -> bool {
    clock.is_finite() && position.iter().all(|value| value.is_finite())
}

/// `rec` at `t_j2000_s`, GPS-time-aligned seconds since J2000.
fn evaluate_record_at_j2000_s(
    rec: &BroadcastRecord,
    sat: GnssSatelliteId,
    t_j2000_s: f64,
) -> Option<SatelliteState> {
    let (tk, dt, is_geo) = record_deltas_at_j2000_s(rec, sat, t_j2000_s)?;
    evaluate_record_at_deltas(rec, tk, dt, is_geo).ok()
}

/// Times from the reference epochs of the orbit and the clock of `rec`, and whether
/// `sat` takes the BeiDou geostationary branch. Within a week of the record the
/// seconds of week give the times that [`exact_record_deltas`] gives. Farther away
/// they would leave out whole weeks, so the exact epochs are subtracted.
pub(crate) fn record_deltas_at_j2000_s(
    rec: &BroadcastRecord,
    sat: GnssSatelliteId,
    t_j2000_s: f64,
) -> Option<(f64, f64, bool)> {
    let (t_native_s, sow, is_geo) = query_native_time(sat, t_j2000_s)?;
    if (t_native_s - toe_native_j2000_s(rec)).abs() <= SECONDS_PER_WEEK {
        return Some((
            time_from_reference_s(sow, rec.elements.toe_sow),
            time_from_reference_s(sow, rec.clock.toc_sow),
            is_geo,
        ));
    }
    let (tk, dt) = exact_record_deltas(&exact_selection_epoch(t_j2000_s)?, rec)?;
    Some((tk, dt, is_geo))
}

// The store supplies the group delay separately from the satellite clock.
fn evaluate_record_at_deltas(
    rec: &BroadcastRecord,
    tk: f64,
    dt: f64,
    is_geo: bool,
) -> CoreResult<SatelliteState> {
    if let Some(cnav) = rec.cnav {
        satellite_state_cnav_at_deltas(
            &rec.elements,
            &cnav_rates(cnav),
            &rec.clock,
            &rec.constants(),
            tk,
            dt,
            0.0,
        )
    } else {
        Ok(satellite_state_at_deltas_unchecked(
            &rec.elements,
            &rec.clock,
            &rec.constants(),
            tk,
            dt,
            0.0,
            is_geo,
        ))
    }
}

fn exact_week_tow_epoch(time: GnssWeekTow) -> Option<ExactEpoch> {
    let epoch_offset_s = match time.system {
        crate::astro::time::TimeScale::Bdt => crate::constants::BDS_EPOCH_MINUS_GPS_EPOCH_S as i64,
        _ => 0,
    };
    let whole_s = i64::from(time.week) * SECONDS_PER_WEEK as i64 + epoch_offset_s
        - crate::constants::GPS_EPOCH_TO_J2000_S as i64;
    ExactEpoch::from_j2000_seconds(whole_s as f64)?.checked_add_seconds(time.tow_s)
}

/// The record's `toe` on the continuous GPST axis used by `ExactEpochQuery`
/// selection: BeiDou `toe` values are stated in BDT (= GPST - 14 s), so shift
/// them by +14 s onto GPST.
fn exact_record_toe_gpst(record: &BroadcastRecord) -> Option<ExactEpochQuery> {
    exact_gpst_week_tow(record.toe)
}

fn exact_gpst_week_tow(time: GnssWeekTow) -> Option<ExactEpochQuery> {
    let epoch = exact_week_tow_epoch(time)?.query();
    if time.system == crate::astro::time::TimeScale::Bdt {
        epoch.checked_add_binary_seconds(crate::constants::GPST_MINUS_BDT_S)
    } else {
        Some(epoch)
    }
}

fn modern_record_deltas(
    epoch: &ExactEpochQuery,
    record: &super::ModernBroadcastRecord,
) -> Option<(f64, f64)> {
    let toe = exact_gpst_week_tow(record.toe)?;
    let toc = exact_gpst_week_tow(record.toc)?;
    Some((
        epoch.seconds_since_query(&toe),
        epoch.seconds_since_query(&toc),
    ))
}

fn evaluate_modern(
    epoch: &ExactEpochQuery,
    record: &super::ModernBroadcastRecord,
) -> CoreResult<(SatelliteState, [f64; 3])> {
    let (tk, dt) = modern_record_deltas(epoch, record).ok_or(Error::EpochOutOfRange)?;
    record.evaluate(tk, dt)
}

fn modern_transmit_clock_s(
    epoch: &ExactEpochQuery,
    record: &super::ModernBroadcastRecord,
) -> CoreResult<f64> {
    let (_, dt) = modern_record_deltas(epoch, record).ok_or(Error::EpochOutOfRange)?;
    let clock = satellite_clock_bias_at_delta_unchecked(&record.clock, dt);
    validate::finite(clock, "clock.bias_s").map_err(non_finite)?;
    Ok(clock)
}

fn exact_selection_epoch(selection_j2000_s: f64) -> Option<ExactEpochQuery> {
    ExactEpoch::from_binary_j2000_seconds(selection_j2000_s)
}

fn within_exact_interval(
    query: &ExactEpochQuery,
    reference: &ExactEpochQuery,
    limit_s: f64,
) -> Option<bool> {
    let direction = query.compare_interval_query(reference, 0.0)?;
    if direction == Ordering::Less {
        Some(reference.compare_interval_query(query, limit_s)? != Ordering::Greater)
    } else {
        Some(query.compare_interval_query(reference, limit_s)? != Ordering::Greater)
    }
}

fn record_within_exact_limit(record: &BroadcastRecord, selection_epoch: &ExactEpochQuery) -> bool {
    let native_selection_epoch = if record.toe.system == crate::astro::time::TimeScale::Bdt {
        let Some(epoch) = selection_epoch
            .clone()
            .checked_sub_binary_seconds(crate::constants::GPST_MINUS_BDT_S)
        else {
            return false;
        };
        epoch
    } else {
        selection_epoch.clone()
    };
    let Some(reference) = exact_week_tow_epoch(record.toe).map(ExactEpoch::query) else {
        return false;
    };
    if record.satellite_id.system == GnssSystem::Galileo
        && native_selection_epoch
            .compare_interval_query(&reference, 0.0)
            .is_none_or(|direction| direction != Ordering::Greater)
    {
        return false;
    }
    within_exact_interval(
        &native_selection_epoch,
        &reference,
        keplerian_max_dtoe_s(record.satellite_id.system),
    )
    .unwrap_or(false)
}

fn exact_glonass_gpst_epoch_query(record: &GlonassRecord) -> Option<ExactEpochQuery> {
    ExactEpoch::from_binary_j2000_seconds(record.toe_utc_j2000_s)?
        .checked_add_binary_seconds(gps_minus_utc_at_utc_j2000_s(record.toe_utc_j2000_s))
}

fn glonass_record_within_exact_limit(
    record: &GlonassRecord,
    selection_epoch: &ExactEpochQuery,
    limit_s: f64,
) -> bool {
    exact_glonass_gpst_epoch_query(record)
        .and_then(|reference| within_exact_interval(selection_epoch, &reference, limit_s))
        .unwrap_or(false)
}

fn exact_sbas_epoch_query(record: &SbasRecord) -> Option<ExactEpochQuery> {
    ExactEpoch::from_civil(
        record.epoch.year,
        i32::from(record.epoch.month),
        i32::from(record.epoch.day),
        i32::from(record.epoch.hour),
        i32::from(record.epoch.minute),
        record.epoch.second,
    )
    .map(ExactEpoch::query)
}

fn sbas_record_within_exact_limit(
    record: &SbasRecord,
    selection_epoch: &ExactEpochQuery,
    limit_s: f64,
) -> bool {
    exact_sbas_epoch_query(record)
        .and_then(|reference| within_exact_interval(selection_epoch, &reference, limit_s))
        .unwrap_or(false)
}

pub(crate) fn exact_record_deltas(
    epoch: &crate::astro::time::ExactEpochQuery,
    record: &BroadcastRecord,
) -> Option<(f64, f64)> {
    let toe = exact_week_tow_epoch(record.toe)?;
    let toc = exact_week_tow_epoch(record.toc)?;
    let epoch = if record.toe.system == crate::astro::time::TimeScale::Bdt {
        epoch
            .clone()
            .checked_sub_binary_seconds(crate::constants::GPST_MINUS_BDT_S)?
    } else {
        epoch.clone()
    };
    Some((
        time_from_reference_delta_s(epoch.seconds_since(toe)),
        time_from_reference_delta_s(epoch.seconds_since(toc)),
    ))
}

fn evaluate_record_at_epoch_query(
    record: &BroadcastRecord,
    epoch: &crate::astro::time::ExactEpochQuery,
    is_geo: bool,
) -> CoreResult<SatelliteState> {
    let (tk, dt) = exact_record_deltas(epoch, record).ok_or(Error::EpochOutOfRange)?;
    evaluate_record_at_deltas(record, tk, dt, is_geo)
}

/// One Keplerian record evaluated as RTKLIB `ephpos` evaluates the record it selects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct KeplerianRecordState {
    /// ECEF position, meters.
    pub(crate) position_m: [f64; 3],
    /// ECEF velocity, meters per second.
    pub(crate) velocity_m_s: [f64; 3],
    /// Satellite clock with the relativistic term and without a group delay, seconds.
    pub(crate) clock_s: f64,
    /// Satellite clock drift, seconds per second.
    pub(crate) clock_drift_s_s: f64,
}

/// `record` at `t_j2000_s`, GPS-time-aligned seconds since J2000, as RTKLIB `ephpos`
/// forms the state of the record it selects: the position and clock of `eph2pos` at the
/// epoch, and the velocity and clock drift as the differences to `eph2pos`
/// [`EPHPOS_STEP_S`] later over that step. A CNAV-family record takes the velocity of
/// its differentiated Earth-fixed position, as the store returns it. No health, age or
/// accuracy rule is applied: the caller chose the record. `None` for an epoch or a
/// state that is not finite.
pub(crate) fn keplerian_record_state(
    record: &BroadcastRecord,
    t_j2000_s: f64,
) -> Option<KeplerianRecordState> {
    let epoch = exact_selection_epoch(t_j2000_s)?;
    let stepped = ephpos_stepped_query(&epoch)?;
    let is_geo = is_beidou_geo(record.satellite_id);
    let state = evaluate_record_at_epoch_query(record, &epoch, is_geo).ok()?;
    let later = evaluate_record_at_epoch_query(record, &stepped, is_geo).ok()?;
    let position_m = state.orbit.position().ok()?.as_array();
    let velocity_m_s = keplerian_record_velocity_at_query(record, record.satellite_id, &epoch)?;
    let clock_s = satposs_clock_s(&state);
    let clock_drift_s_s = (satposs_clock_s(&later) - clock_s) / EPHPOS_STEP_S;
    let finite = position_m.iter().all(|value| value.is_finite())
        && velocity_m_s.iter().all(|value| value.is_finite())
        && clock_s.is_finite()
        && clock_drift_s_s.is_finite();
    finite.then_some(KeplerianRecordState {
        position_m,
        velocity_m_s,
        clock_s,
        clock_drift_s_s,
    })
}

const fn cnav_tie_rank(message: NavMessage) -> u8 {
    match message {
        NavMessage::GpsCnav2 | NavMessage::QzssCnav2 => 1,
        _ => 0,
    }
}

fn non_finite(error: validate::FieldError) -> Error {
    invalid_input(error.field(), error.reason())
}

fn invalid_input(field: &'static str, reason: &'static str) -> Error {
    Error::InvalidInput(format!("{field} {reason}"))
}

impl core::str::FromStr for BroadcastStore {
    type Err = NavParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_nav(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BroadcastSelectionRequest {
    pub(crate) code: crate::spp::PseudorangeCode,
    pub(crate) honor_preference: bool,
    pub(crate) rtklib_order: bool,
    pub(crate) allow_modern: bool,
}

impl BroadcastSelectionRequest {
    pub(crate) const fn for_code(code: crate::spp::PseudorangeCode) -> Self {
        Self {
            code,
            honor_preference: true,
            rtklib_order: false,
            allow_modern: true,
        }
    }

    pub(crate) const fn single_frequency() -> Self {
        Self::for_code(crate::spp::PseudorangeCode::SingleFrequency)
    }

    pub(crate) const fn legacy_only() -> Self {
        Self {
            code: crate::spp::PseudorangeCode::SingleFrequency,
            honor_preference: false,
            rtklib_order: false,
            allow_modern: false,
        }
    }

    pub(crate) const fn rtklib(code: crate::spp::PseudorangeCode, honor_preference: bool) -> Self {
        Self {
            code,
            honor_preference,
            rtklib_order: true,
            allow_modern: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum BroadcastSelectionError {
    NoEphemeris,
    MissingGroupDelay(String),
    Invalid(Error),
}

impl BroadcastSelectionError {
    fn into_core_result<T>(self) -> CoreResult<Option<T>> {
        match self {
            Self::NoEphemeris => Ok(None),
            Self::MissingGroupDelay(msg) => Err(Error::MissingBroadcastGroupDelay(msg)),
            Self::Invalid(error) => Err(error),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum SelectionEpoch<'a> {
    Exact(&'a ExactEpochQuery),
    Scalar(f64, &'a ExactEpochQuery),
    Rtklib(RtklibEpoch, &'a ExactEpochQuery),
}

impl<'a> SelectionEpoch<'a> {
    const fn exact_query(self) -> &'a ExactEpochQuery {
        match self {
            Self::Exact(q) | Self::Scalar(_, q) | Self::Rtklib(_, q) => q,
        }
    }

    const fn rtklib_epoch(self) -> Option<RtklibEpoch> {
        match self {
            Self::Rtklib(epoch, _) => Some(epoch),
            Self::Exact(_) | Self::Scalar(_, _) => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum SelectedBroadcast<'a> {
    Modern {
        record: &'a super::ModernBroadcastRecord,
        code: crate::spp::PseudorangeCode,
        beidou_signals: (BeidouSppSignal, BeidouSppSignal),
    },
    Keplerian {
        record: &'a BroadcastRecord,
        delay_record: &'a BroadcastRecord,
        code: crate::spp::PseudorangeCode,
        beidou_signals: (BeidouSppSignal, BeidouSppSignal),
    },
    Glonass {
        record: &'a GlonassRecord,
        first: &'a GlonassRecord,
        code: crate::spp::PseudorangeCode,
    },
    Sbas {
        record: &'a SbasRecord,
    },
}

fn beidou_uses_nominal_delay(
    beidou_signals: (BeidouSppSignal, BeidouSppSignal),
    code: crate::spp::PseudorangeCode,
) -> bool {
    use crate::spp::PseudorangeCode;
    let (first, second) = beidou_signals;
    first == BeidouSppSignal::B1i
        && (code == PseudorangeCode::SingleFrequency || second == BeidouSppSignal::B3i)
}

fn modern_record_code_delay_s(
    record: &super::ModernBroadcastRecord,
    beidou_signals: (BeidouSppSignal, BeidouSppSignal),
    code: crate::spp::PseudorangeCode,
) -> CoreResult<Option<f64>> {
    use crate::spp::PseudorangeCode;
    match (record.parameters, code) {
        (super::ModernNavParameters::Beidou(_), PseudorangeCode::SingleFrequency) => {
            record.beidou_code_delay_s(beidou_signals.0).map(Some)
        }
        (super::ModernNavParameters::Beidou(_), PseudorangeCode::IonosphereFree) => {
            let (first, second) = beidou_signals;
            record
                .beidou_ionosphere_free_delay_s(first, second)
                .map(Some)
        }
        (super::ModernNavParameters::Navic(_), PseudorangeCode::SingleFrequency) => {
            record.navic_l5_code_delay_s().map(Some)
        }
        (super::ModernNavParameters::Navic(f), PseudorangeCode::IonosphereFree) => {
            if f.rsf.is_some() {
                Ok(None)
            } else {
                Err(Error::MissingBroadcastGroupDelay(format!(
                    "{} {} lacks a NavIC reference signal flag (RSF)",
                    record.satellite_id,
                    record.message.rinex_token()
                )))
            }
        }
    }
}

fn keplerian_beidou_code_delay_s(
    record: &BroadcastRecord,
    beidou_signals: (BeidouSppSignal, BeidouSppSignal),
    code: crate::spp::PseudorangeCode,
) -> CoreResult<Option<f64>> {
    use crate::spp::PseudorangeCode;
    let (first, second) = beidou_signals;
    let unsupported = match code {
        PseudorangeCode::SingleFrequency => first.requires_cnav(),
        PseudorangeCode::IonosphereFree => first.requires_cnav() || second.requires_cnav(),
    };
    if unsupported {
        return Err(Error::MissingBroadcastGroupDelay(format!(
            "{} D1/D2 lacks a clock correction for {code:?}",
            record.satellite_id
        )));
    }
    if beidou_uses_nominal_delay(beidou_signals, code) {
        return Ok(code.group_delay(
            GnssSystem::BeiDou,
            Some(record.broadcast_clock_group_delay_s()),
        ));
    }
    let delays = record.group_delays;
    let delay = match code {
        PseudorangeCode::SingleFrequency => Some(delays.beidou_code_delay_s(first)),
        PseudorangeCode::IonosphereFree => Some(
            delays
                .beidou_ionosphere_free_delay_m(first, second)
                .map_or_else(
                    || {
                        crate::combinations::ionosphere_free(
                            delays.beidou_code_delay_s(first),
                            delays.beidou_code_delay_s(second),
                            first.frequency_hz(),
                            second.frequency_hz(),
                        )
                        .unwrap_or(f64::INFINITY)
                    },
                    |delay_m| delay_m / crate::constants::C_M_S,
                ),
        ),
    };
    Ok(delay)
}

impl<'a> SelectedBroadcast<'a> {
    /// Resolved positioning group delay in seconds for the selected record's
    /// active code request.
    fn code_delay_s(&self) -> CoreResult<Option<f64>> {
        match *self {
            Self::Modern {
                record,
                code,
                beidou_signals,
            } => modern_record_code_delay_s(record, beidou_signals, code),
            Self::Keplerian {
                delay_record,
                code,
                beidou_signals,
                ..
            } => {
                let system = delay_record.satellite_id.system;
                if system == GnssSystem::BeiDou {
                    keplerian_beidou_code_delay_s(delay_record, beidou_signals, code)
                } else {
                    Ok(
                        code.group_delay(
                            system,
                            Some(delay_record.broadcast_clock_group_delay_s()),
                        ),
                    )
                }
            }
            Self::Glonass { record, code, .. } => {
                Ok(code.group_delay(GnssSystem::Glonass, record.single_frequency_group_delay_s()))
            }
            Self::Sbas { .. } => Ok(None),
        }
    }

    /// Single-frequency nominal group delay returned by the legacy 4.6.0
    /// `try_position_clock_group_delay_*` and `single_frequency_group_delay_s`
    /// interfaces (BeiDou D1/D2 returns TGD1 unless a CNAV signal is requested).
    fn nominal_single_frequency_delay_s(&self) -> CoreResult<Option<f64>> {
        use crate::spp::PseudorangeCode;
        match *self {
            Self::Modern {
                record,
                beidou_signals,
                ..
            } => {
                modern_record_code_delay_s(record, beidou_signals, PseudorangeCode::SingleFrequency)
            }
            Self::Keplerian {
                record,
                beidou_signals,
                ..
            } => {
                if record.satellite_id.system == GnssSystem::BeiDou
                    && beidou_signals.0.requires_cnav()
                {
                    return Err(Error::MissingBroadcastGroupDelay(format!(
                        "{} D1/D2 lacks a clock correction for {:?}",
                        record.satellite_id, beidou_signals.0
                    )));
                }
                Ok(Some(record.broadcast_clock_group_delay_s()))
            }
            Self::Glonass { record, .. } => Ok(record.single_frequency_group_delay_s()),
            Self::Sbas { .. } => Ok(None),
        }
    }

    /// Resolve `code`'s group delay on THIS selected record, honoring a
    /// caller-provided `nominal_delay_s` only when the record uses the nominal
    /// legacy B1I/B3I delay.
    fn delay_for_code_with_nominal(
        &self,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> CoreResult<Option<f64>> {
        match *self {
            Self::Modern {
                record,
                beidou_signals,
                ..
            } => modern_record_code_delay_s(record, beidou_signals, code),
            Self::Keplerian {
                delay_record,
                beidou_signals,
                ..
            } => {
                let system = delay_record.satellite_id.system;
                if system == GnssSystem::BeiDou {
                    if beidou_uses_nominal_delay(beidou_signals, code) {
                        return Ok(code.group_delay(system, nominal_delay_s));
                    }
                    return keplerian_beidou_code_delay_s(delay_record, beidou_signals, code);
                }
                Ok(code.group_delay(system, nominal_delay_s))
            }
            Self::Glonass { .. } => Ok(code.group_delay(GnssSystem::Glonass, nominal_delay_s)),
            Self::Sbas { .. } => Ok(None),
        }
    }

    fn transmit_epoch_clock_at_epoch_query(&self, epoch: &ExactEpochQuery) -> CoreResult<f64> {
        match *self {
            Self::Modern { record, .. } => modern_transmit_clock_s(epoch, record),
            Self::Keplerian { record, .. } => {
                let (_, toc_delta_s) =
                    exact_record_deltas(epoch, record).ok_or(Error::EpochOutOfRange)?;
                Ok(satellite_clock_bias_at_delta_unchecked(
                    &record.clock,
                    toc_delta_s,
                ))
            }
            Self::Glonass { record, .. } => {
                let reference =
                    exact_glonass_gpst_epoch_query(record).ok_or(Error::EpochOutOfRange)?;
                Ok(crate::glonass::clock_offset_s(
                    record.clk_bias,
                    record.gamma_n,
                    epoch.seconds_since_query(&reference),
                ))
            }
            Self::Sbas { record } => {
                let t0 = exact_sbas_epoch_query(record).ok_or(Error::EpochOutOfRange)?;
                let ts = epoch.seconds_since_query(&t0);
                let mut t = ts;
                for _ in 0..2 {
                    t = ts - (record.af0_s + record.af1_s_s * t);
                }
                Ok(record.af0_s + record.af1_s_s * t)
            }
        }
    }

    fn transmit_epoch_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> CoreResult<Option<f64>> {
        match *self {
            Self::Modern { record, .. } => {
                let Some(epoch) = exact_selection_epoch(t_j2000_s) else {
                    return Ok(None);
                };
                modern_transmit_clock_s(&epoch, record).map(Some)
            }
            Self::Keplerian { record, .. } => {
                let Some((_, dt, _)) = record_deltas_at_j2000_s(record, sat, t_j2000_s) else {
                    return Ok(None);
                };
                Ok(Some(satellite_clock_bias_at_delta_unchecked(
                    &record.clock,
                    dt,
                )))
            }
            Self::Glonass { record, .. } => {
                if !t_j2000_s.is_finite() {
                    return Ok(None);
                }
                Ok(Some(record.clock_bias_s(t_j2000_s)))
            }
            Self::Sbas { record } => {
                if !t_j2000_s.is_finite() {
                    return Ok(None);
                }
                let ts = t_j2000_s - record.t0_j2000_s();
                let mut t = ts;
                for _ in 0..2 {
                    t = ts - (record.af0_s + record.af1_s_s * t);
                }
                Ok(Some(record.af0_s + record.af1_s_s * t))
            }
        }
    }

    /// Position and clock at `epoch`, or `None` where they are not finite.
    fn position_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
    ) -> CoreResult<Option<([f64; 3], f64)>> {
        Ok(self
            .evaluate_at_epoch_query(sat, epoch)?
            .filter(finite_position_clock))
    }

    /// Position and clock at `t_j2000_s`, or `None` where they are not finite.
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> CoreResult<Option<([f64; 3], f64)>> {
        Ok(self
            .evaluate_at_j2000_s(sat, t_j2000_s)?
            .filter(finite_position_clock))
    }

    fn evaluate_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
    ) -> CoreResult<Option<([f64; 3], f64)>> {
        match *self {
            Self::Modern { record, .. } => {
                let (state, _) = evaluate_modern(epoch, record)?;
                let Ok(position) = state.orbit.position() else {
                    return Ok(None);
                };
                Ok(Some((position.as_array(), satposs_clock_s(&state))))
            }
            Self::Keplerian { record, .. } => {
                let (_, _, is_geo) = super::query_native_exact_time(sat, epoch.epoch())
                    .ok_or(Error::EpochOutOfRange)?;
                let state = evaluate_record_at_epoch_query(record, epoch, is_geo)?;
                let Ok(position) = state.orbit.position() else {
                    return Ok(None);
                };
                Ok(Some((position.as_array(), satposs_clock_s(&state))))
            }
            Self::Glonass { record, .. } => {
                let toe = exact_glonass_gpst_epoch_query(record).ok_or(Error::EpochOutOfRange)?;
                let tk = epoch.seconds_since_query(&toe);
                let Ok(state) = glonass::propagate(glonass_state0(record), record.acc_m_s2, tk)
                else {
                    return Ok(None);
                };
                Ok(Some((
                    [state[0], state[1], state[2]],
                    glonass::position_clock_offset_s(record.clk_bias, record.gamma_n, tk),
                )))
            }
            Self::Sbas { record } => {
                let t0 = exact_sbas_epoch_query(record).ok_or(Error::EpochOutOfRange)?;
                let tk = epoch.seconds_since_query(&t0);
                Ok(Some((
                    record.position_at(tk),
                    record.af0_s + record.af1_s_s * tk,
                )))
            }
        }
    }

    fn evaluate_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> CoreResult<Option<([f64; 3], f64)>> {
        match *self {
            Self::Modern { record, .. } => {
                let Some(epoch) = exact_selection_epoch(t_j2000_s) else {
                    return Ok(None);
                };
                let (state, _) = evaluate_modern(&epoch, record)?;
                let Ok(position) = state.orbit.position() else {
                    return Ok(None);
                };
                Ok(Some((position.as_array(), satposs_clock_s(&state))))
            }
            Self::Keplerian { record, .. } => {
                let Some(state) = evaluate_record_at_j2000_s(record, sat, t_j2000_s) else {
                    return Ok(None);
                };
                let Ok(position) = state.orbit.position() else {
                    return Ok(None);
                };
                Ok(Some((position.as_array(), satposs_clock_s(&state))))
            }
            Self::Glonass { record, .. } => {
                if !t_j2000_s.is_finite() {
                    return Ok(None);
                }
                let tk = t_j2000_s - record.toe_gpst_j2000_s();
                let Ok(state) = glonass::propagate(glonass_state0(record), record.acc_m_s2, tk)
                else {
                    return Ok(None);
                };
                Ok(Some((
                    [state[0], state[1], state[2]],
                    glonass::position_clock_offset_s(record.clk_bias, record.gamma_n, tk),
                )))
            }
            Self::Sbas { record } => {
                if !t_j2000_s.is_finite() {
                    return Ok(None);
                }
                Ok(Some(record.position_clock_at_j2000_s(t_j2000_s)))
            }
        }
    }

    fn velocity_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
    ) -> Option<[f64; 3]> {
        match *self {
            Self::Modern { record, .. } => evaluate_modern(epoch, record)
                .ok()
                .map(|(_, velocity)| velocity),
            Self::Keplerian { record, .. } => {
                keplerian_record_velocity_at_query(record, sat, epoch)
            }
            Self::Glonass { record, .. } => glonass_record_velocity_at_query(record, epoch),
            Self::Sbas { record } => sbas_record_velocity_at_query(record, epoch),
        }
    }

    fn variance_m2(&self) -> f64 {
        match *self {
            Self::Modern { record, .. } => record.positioning_variance_m2(),
            Self::Keplerian { record, .. } => keplerian_variance_m2(record),
            Self::Glonass { .. } => ERREPH_GLO_M * ERREPH_GLO_M,
            Self::Sbas { record } => sbas_variance_m2(record),
        }
    }

    fn into_spp_navigation(self, sat: GnssSatelliteId) -> CoreResult<Option<SppNavigation<'a>>> {
        use crate::constants::C_M_S;
        use crate::spp::PseudorangeCode;

        match self {
            Self::Modern {
                record,
                code,
                beidou_signals: (first, second),
            } => {
                let active_delay_s = modern_record_code_delay_s(record, (first, second), code)?;
                let (sf_delay_m, if_delay_m, carrier_hz) = if sat.system == GnssSystem::BeiDou {
                    match code {
                        PseudorangeCode::SingleFrequency => {
                            let sf_m = active_delay_s.unwrap_or(0.0) * C_M_S;
                            let if_m = record
                                .beidou_ionosphere_free_delay_s(first, second)
                                .map_or(0.0, |delay| delay * C_M_S);
                            (sf_m, if_m, first.frequency_hz())
                        }
                        PseudorangeCode::IonosphereFree => {
                            let if_m = active_delay_s.unwrap_or(0.0) * C_M_S;
                            let sf_m = record
                                .beidou_code_delay_s(first)
                                .map_or(0.0, |delay| delay * C_M_S);
                            (sf_m, if_m, first.frequency_hz())
                        }
                    }
                } else {
                    let Some(carrier_hz) = crate::frequencies::default_spp_frequency_hz(sat.system)
                    else {
                        return Ok(None);
                    };
                    let sf_m = active_delay_s.unwrap_or(0.0) * C_M_S;
                    (sf_m, 0.0, carrier_hz)
                };
                let (Some(toe), Some(toc)) = (
                    rtklib_week_tow_epoch(record.toe),
                    rtklib_week_tow_epoch(record.toc),
                ) else {
                    return Ok(None);
                };
                Ok(Some(SppNavigation {
                    record: SppNavRecord::Modern(record, toe, toc),
                    code_delay_m: sf_delay_m,
                    carrier_hz,
                    positioning_code_delay_m: sf_delay_m,
                    beidou_if_code_delay_m: if_delay_m,
                }))
            }
            Self::Glonass { record, first, .. } => {
                let Some(toe) = rtklib_glonass_epoch(record) else {
                    return Ok(None);
                };
                let delay = first.l1_l2_group_delay_field_s.unwrap_or(0.0);
                let ratio = 1.602e9 / 1.246e9;
                let code_delay_m = (-delay * C_M_S) / (ratio * ratio - 1.0);
                let carrier_hz = if super::valid_glonass_frequency_channel(first.freq_channel) {
                    crate::frequencies::glonass_g1_frequency_hz(first.freq_channel as i8)
                } else {
                    0.0
                };
                Ok(Some(SppNavigation {
                    record: SppNavRecord::Glonass(record, toe),
                    code_delay_m,
                    carrier_hz,
                    positioning_code_delay_m: first
                        .l1_l2_group_delay_s()
                        .map_or(-0.0, |_| code_delay_m),
                    beidou_if_code_delay_m: 0.0,
                }))
            }
            Self::Sbas { record } => {
                let Some(toe) = rtklib_sbas_epoch(record) else {
                    return Ok(None);
                };
                Ok(Some(SppNavigation {
                    record: SppNavRecord::Sbas(record, toe),
                    code_delay_m: 0.0,
                    carrier_hz: crate::constants::F_L1_HZ,
                    positioning_code_delay_m: 0.0,
                    beidou_if_code_delay_m: 0.0,
                }))
            }
            Self::Keplerian {
                record,
                delay_record: first,
                code,
                beidou_signals: (first_signal, second_signal),
            } => {
                let (Some(toe), Some(toc)) = (
                    rtklib_week_tow_epoch(record.toe),
                    rtklib_week_tow_epoch(record.toc),
                ) else {
                    return Ok(None);
                };
                if sat.system == GnssSystem::BeiDou {
                    let missing_active = match code {
                        PseudorangeCode::SingleFrequency => first_signal.requires_cnav(),
                        PseudorangeCode::IonosphereFree => {
                            first_signal.requires_cnav() || second_signal.requires_cnav()
                        }
                    };
                    if missing_active {
                        return Err(Error::MissingBroadcastGroupDelay(format!(
                            "{sat} D1/D2 lacks a clock correction for {code:?}"
                        )));
                    }
                    let delay_m = if first_signal.requires_cnav() {
                        0.0
                    } else {
                        first.group_delays.beidou_code_delay_m(first_signal)
                    };
                    let if_delay_m =
                        if first_signal.requires_cnav() || second_signal.requires_cnav() {
                            0.0
                        } else {
                            first
                                .group_delays
                                .beidou_ionosphere_free_delay_m(first_signal, second_signal)
                                .unwrap_or(f64::INFINITY)
                        };
                    return Ok(Some(SppNavigation {
                        record: SppNavRecord::Keplerian(record, toe, toc),
                        code_delay_m: delay_m,
                        carrier_hz: first_signal.frequency_hz(),
                        positioning_code_delay_m: delay_m,
                        beidou_if_code_delay_m: if_delay_m,
                    }));
                }
                let is_galileo = sat.system == GnssSystem::Galileo;
                let delay = if is_galileo {
                    first.group_delays.galileo_bgd_e5b_e1_s.unwrap_or(0.0)
                } else {
                    first.broadcast_clock_group_delay_s()
                };
                let Some(frequency) = crate::frequencies::default_spp_frequency_hz(sat.system)
                else {
                    return Ok(None);
                };
                let delay_m = delay * C_M_S;
                let delay_m = if sat.system == GnssSystem::Navic {
                    let ratio = 2.492028e9 / frequency;
                    ratio * ratio * delay_m
                } else {
                    delay_m
                };
                Ok(Some(SppNavigation {
                    record: SppNavRecord::Keplerian(record, toe, toc),
                    code_delay_m: delay_m,
                    carrier_hz: frequency,
                    positioning_code_delay_m: delay_m,
                    beidou_if_code_delay_m: 0.0,
                }))
            }
        }
    }
}

impl BroadcastStore {
    /// Position and code-independent `satposs` clock of the record selected
    /// for `sat` at `selection_j2000_s`, evaluated at `t_j2000_s`.
    fn position_clock_selected(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let selection_epoch = exact_selection_epoch(selection_j2000_s)?;
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
                BroadcastSelectionRequest::single_frequency(),
            )
            .ok()?;
        selected
            .position_clock_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
    }

    /// Position, `satposs` clock and nominal single-frequency group delay of
    /// the record selected for `sat` at `selection_j2000_s`, from one selection.
    fn try_state_with_nominal_group_delay_selected(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> CoreResult<Option<crate::spp::PositionClockGroupDelay>> {
        let Some(selection_epoch) = exact_selection_epoch(selection_j2000_s) else {
            return Ok(None);
        };
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
            BroadcastSelectionRequest::single_frequency(),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let delay = selected.nominal_single_frequency_delay_s()?;
        let Some((position, clock)) = selected.position_clock_at_j2000_s(sat, t_j2000_s)? else {
            return Ok(None);
        };
        Ok(Some((position, clock, delay)))
    }

    pub(crate) fn try_position_clock_code_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> CoreResult<Option<crate::spp::PositionClockGroupDelay>> {
        let Some(selection_epoch) = exact_selection_epoch(selection_j2000_s) else {
            return Ok(None);
        };
        let (selected, delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let Some((position, clock)) = selected.position_clock_at_j2000_s(sat, t_j2000_s)? else {
            return Ok(None);
        };
        Ok(Some((position, clock, delay)))
    }

    pub(crate) fn try_observable_state_with_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> CoreResult<Option<crate::spp::PositionClockGroupDelay>> {
        self.try_position_clock_code_delay_selected_at_j2000_s(
            sat,
            t_j2000_s,
            selection_j2000_s,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    /// Variance (m²) of the satellite position and clock error of the record selected
    /// for `sat` at `selection_j2000_s`, as RTKLIB `eph2pos`, `geph2pos` and `seph2pos`
    /// state it: `var_uraeph` of a Keplerian record's accuracy (the Galileo SISA through
    /// `sisa_index`, the URA index of any other system's stated URA through `uraindex`,
    /// a blank accuracy as 0), `ERREPH_GLO²` (25 m²) for a GLONASS record, and
    /// `var_uraeph` of an SBAS record's URA. `None` where no record is selected.
    pub fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        selection_j2000_s: f64,
    ) -> Option<f64> {
        let selection_epoch = exact_selection_epoch(selection_j2000_s)?;
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
                BroadcastSelectionRequest::single_frequency(),
            )
            .ok()?;
        Some(selected.variance_m2())
    }

    pub(crate) fn beidou_spp_uses_nominal_delay(&self, code: crate::spp::PseudorangeCode) -> bool {
        beidou_uses_nominal_delay(self.beidou_spp_signals, code)
    }

    fn modern_code_delay_s(
        &self,
        record: &super::ModernBroadcastRecord,
        code: crate::spp::PseudorangeCode,
    ) -> CoreResult<Option<f64>> {
        modern_record_code_delay_s(record, self.beidou_spp_signals, code)
    }

    pub(crate) fn try_beidou_spp_record_delay_s(
        &self,
        record: &BroadcastRecord,
        code: crate::spp::PseudorangeCode,
    ) -> CoreResult<Option<f64>> {
        keplerian_beidou_code_delay_s(record, self.beidou_spp_signals, code)
    }

    /// Transmit-epoch clock polynomial of the legacy broadcast record (never a
    /// modern CNAV/L1NV record), used when an SSR orbit/clock correction is
    /// already active on a legacy broadcast ephemeris.
    pub(crate) fn try_legacy_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> CoreResult<Option<crate::astro::time::Validated<f64>>> {
        let Some(selection_epoch) = exact_selection_epoch(selection_j2000_s) else {
            return Ok(None);
        };
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
            BroadcastSelectionRequest::legacy_only(),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        Ok(selected
            .transmit_epoch_clock_at_j2000_s(sat, t_j2000_s)?
            .map(crate::astro::time::Validated::ok))
    }

    /// Transmit-epoch clock polynomial of the legacy broadcast record (never a
    /// modern CNAV/L1NV record), used when an SSR orbit/clock correction is
    /// already active on a legacy broadcast ephemeris.
    pub(crate) fn try_legacy_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> CoreResult<Option<crate::astro::time::Validated<f64>>> {
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::legacy_only(),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let clock = selected.transmit_epoch_clock_at_epoch_query(epoch)?;
        Ok(Some(crate::astro::time::Validated::ok(clock)))
    }
}

impl EphemerisSource for BroadcastStore {
    /// The set [`BroadcastStore::iono_corrections_at`] gives for the epoch.
    fn beidou_klobuchar_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::spp::KlobucharCoeffs> {
        self.broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s)
            .beidou
    }

    /// The sets [`BroadcastStore::iono_corrections_at`] gives for the epoch. A QZSS set
    /// is the latest one transmitted for its area, which the region code of a RINEX 4
    /// frame states; a header row states no area, and its set is not used.
    fn broadcast_ionosphere_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> crate::spp::BroadcastIonosphere {
        let sets = &self.broadcast_ionosphere;
        let in_effect = sets.partition_point(|&(from_s, _)| from_s <= t_gpst_j2000_s);
        sets[..in_effect]
            .last()
            .map(|&(_, set)| set)
            .unwrap_or_default()
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        // Evaluate `code` on the single-frequency record selected by the
        // code-unaware 4.6.0 EphemerisSource methods, so a wrapper inheriting
        // the default code-aware methods can never mix orbit/clock from one
        // record with a group delay from another.
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Exact(selection_epoch),
                BroadcastSelectionRequest::single_frequency(),
            )
            .ok()?;
        selected
            .delay_for_code_with_nominal(code, nominal_delay_s)
            .ok()
            .flatten()
    }

    fn try_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        _state_j2000_s: f64,
        _state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> CoreResult<Option<f64>> {
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(BroadcastSelectionError::NoEphemeris) => {
                if sat.system == GnssSystem::BeiDou && self.beidou_spp_uses_nominal_delay(code) {
                    return Ok(code.group_delay(sat.system, nominal_delay_s));
                }
                return Ok(None);
            }
            Err(error) => return error.into_core_result(),
        };
        selected.delay_for_code_with_nominal(code, nominal_delay_s)
    }

    fn try_transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> CoreResult<Option<crate::astro::time::Validated<f64>>> {
        let (selected, _delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let clock = selected.transmit_epoch_clock_at_epoch_query(epoch)?;
        Ok(Some(crate::astro::time::Validated::ok(clock)))
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> CoreResult<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        let (selected, delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let Some((position, clock)) = selected.position_clock_at_epoch_query(sat, epoch)? else {
            return Ok(None);
        };
        Ok(Some(crate::astro::time::Validated::ok((
            position, clock, delay,
        ))))
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> CoreResult<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        let Some(selection_epoch) = exact_selection_epoch(t_j2000_s) else {
            return Ok(None);
        };
        let (selected, delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Scalar(t_j2000_s, &selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let Some((position, clock)) = selected.position_clock_at_j2000_s(sat, t_j2000_s)? else {
            return Ok(None);
        };
        Ok(Some(crate::astro::time::Validated::ok((
            position, clock, delay,
        ))))
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        _state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> f64 {
        self.select_broadcast_record(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        )
        .map_or(0.0, |selected| selected.variance_m2())
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.beidou_spp_signals.0.frequency_hz()
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(crate::astro::time::TimeScale::Gpst)
    }

    fn supports_rtklib_broadcast_spp(&self) -> bool {
        true
    }

    fn rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Option<crate::spp::RtklibPlacedSatellite> {
        self.try_rtklib_placed_satellite_for_code(
            sat,
            receive_epoch,
            pseudorange_m,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
        .ok()
        .flatten()
    }

    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.try_rtklib_placed_satellite_for_code(
            sat,
            receive_epoch,
            pseudorange_m,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.try_spp_satellite_for_code(sat, receive_epoch, pseudorange_m, true, code)
            .map(|opt| {
                opt.map(|satellite| crate::spp::RtklibPlacedSatellite {
                    position_m: satellite.position,
                    clock_s: satellite.clock.bias_s,
                    used_fallback_clock: satellite.clock.used_fallback,
                    variance_m2: satellite.variance,
                    unhealthy: satellite.unhealthy,
                    code_delay_m: satellite.code_delay_m,
                    beidou_if_code_delay_m: satellite.beidou_if_code_delay_m,
                    carrier_hz: satellite.carrier_hz,
                })
            })
            .map_err(|error| match error {
                Error::MissingBroadcastGroupDelay(_) => crate::spp::SppError::InvalidInput {
                    field: "broadcast group delay for the selected code",
                    kind: crate::spp::SppInputErrorKind::Missing,
                },
                Error::Ut1OutsideCoverage(reason) => {
                    crate::spp::SppError::Ut1OutsideCoverage(reason)
                }
                _ => crate::spp::SppError::InvalidInput {
                    field: "broadcast ephemeris",
                    kind: crate::spp::SppInputErrorKind::OutOfRange,
                },
            })
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.position_clock_selected(sat, t_j2000_s, t_j2000_s)
    }

    /// The broadcast group delay of the record [`Self::position_clock_at_j2000_s`] uses:
    /// GPS, QZSS and NavIC TGD, Galileo BGD E5b/E1 for I/NAV and E5a/E1 for F/NAV, BeiDou
    /// TGD1, TGD less ISC L1C/A for CNAV, and `-ΔτN / (γ - 1)` for a GLONASS record that
    /// states `ΔτN`. `None` for SBAS and a GLONASS record without `ΔτN`.
    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        BroadcastStore::single_frequency_group_delay_s(self, sat, t_j2000_s)
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.try_state_with_nominal_group_delay_selected(sat, t_j2000_s, t_j2000_s)
            .ok()
            .flatten()
    }

    /// The one-evaluation read above, with no state for an invalid CNAV orbit.
    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        Ok(self
            .try_state_with_nominal_group_delay_selected(sat, t_j2000_s, t_j2000_s)?
            .map(crate::astro::time::Validated::ok))
    }

    /// The record selected at `selection_j2000_s`, evaluated at `t_j2000_s`, as RTKLIB
    /// `satposs` selects it by the observation epoch.
    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        Ok(self
            .try_state_with_nominal_group_delay_selected(sat, t_j2000_s, selection_j2000_s)?
            .map(crate::astro::time::Validated::ok))
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        let selection_epoch =
            exact_selection_epoch(selection_j2000_s).ok_or(Error::EpochOutOfRange)?;
        self.try_position_clock_group_delay_selected_at_epoch_query(
            sat,
            &epoch.query(),
            &selection_epoch,
        )
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::single_frequency(),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let delay = selected.nominal_single_frequency_delay_s()?;
        let Some((position, clock)) = selected.position_clock_at_epoch_query(sat, epoch)? else {
            return Ok(None);
        };
        Ok(Some(crate::astro::time::Validated::ok((
            position, clock, delay,
        ))))
    }

    /// [`BroadcastStore::transmit_epoch_clock_s`]: the clock polynomial alone, as RTKLIB
    /// `ephclk` reads it.
    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        let Some(selection_epoch) = exact_selection_epoch(selection_j2000_s) else {
            return Ok(None);
        };
        let (selected, _delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
            BroadcastSelectionRequest::single_frequency(),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        Ok(selected
            .transmit_epoch_clock_at_j2000_s(sat, t_j2000_s)?
            .map(crate::astro::time::Validated::ok))
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        let selection_epoch =
            exact_selection_epoch(selection_j2000_s).ok_or(Error::EpochOutOfRange)?;
        self.try_transmit_epoch_clock_at_epoch_query(sat, &epoch.query(), &selection_epoch)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        self.try_transmit_epoch_clock_for_code_at_epoch_query(
            sat,
            epoch,
            selection_epoch,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    /// [`BroadcastStore::ephemeris_variance_m2`] of the record selected at
    /// `selection_j2000_s`, or `0.0` where no record is selected.
    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        _t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        BroadcastStore::ephemeris_variance_m2(self, sat, selection_j2000_s).unwrap_or(0.0)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        self.ephemeris_variance_for_code_at_epoch_query(
            sat,
            state_epoch,
            selection_epoch,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }
}

/// BeiDou SSR IOD of a record, `mod(toe/720, 240)` with `toe` the BDT seconds of week of
/// the ephemeris reference time (IGS SSR v1.00, IDF012). `None` for a record whose `toe`
/// is not a whole number of seconds within the week.
fn beidou_ssr_iod(record: &BroadcastRecord) -> Option<u32> {
    let toe_s = record.elements.toe_sow;
    if !(0.0..SECONDS_PER_WEEK).contains(&toe_s) || toe_s.fract() != 0.0 {
        return None;
    }
    Some(((toe_s as u32) / 720) % 240)
}

/// GLONASS `tb` of a record as RTKLIB `readrnx` forms its IODE: the index of the 15-min
/// interval of the day, in UTC + 3 h, of the reference epoch,
/// `(int)(fmod(tow + 10800, 86400) / 900 + 0.5)`. The record's reference epoch is UTC
/// seconds since J2000, an epoch at 12:00, so its UTC time of day is that plus 43200 s.
fn glonass_tb(record: &GlonassRecord) -> Option<u32> {
    let toe_s = record.toe_utc_j2000_s;
    if !toe_s.is_finite() {
        return None;
    }
    let tod_s = (toe_s + J2000_NOON_OFFSET_S as f64).rem_euclid(SECONDS_PER_DAY);
    Some(((tod_s + 10_800.0).rem_euclid(SECONDS_PER_DAY) / 900.0 + 0.5) as u32)
}

/// The satellite clock RTKLIB `satposs` returns for a Keplerian broadcast record: the
/// polynomial at `t - toc`, not iterated, and the relativistic term, without the group
/// delay (`eph2pos`: "satellite clock includes relativity correction without code bias
/// (tgd or bgd)"). It is formed as `dt_clock_total_s` forms its first two terms, so
/// subtracting the group delay from it gives `dt_clock_total_s` bit for bit.
fn satposs_clock_s(state: &SatelliteState) -> f64 {
    state.clock.dt_clock_poly_s + state.clock.dt_rel_s
}

pub(crate) struct RtklibSppSatellite {
    pub position: [f64; 3],
    pub clock: RtklibSppClock,
    pub variance: f64,
    pub unhealthy: bool,
    pub code: f64,
    /// The delay the default estimator subtracts from the pseudorange: the one RTKLIB
    /// `prange` subtracts to give `code`, except that a GLONASS `ΔτN` stated as not
    /// known (`.999999999999E+09`) is read as absent, as RTKLIB reads a record without
    /// the field, where `prange` takes the stated number as seconds.
    pub code_delay_m: f64,
    pub beidou_if_code_delay_m: f64,
    pub carrier_hz: f64,
}

pub(crate) struct RtklibSppClock {
    pub bias_s: f64,
    pub used_fallback: bool,
}

impl RtklibSppClock {
    fn new(propagated: f64, broadcast: impl FnOnce() -> f64) -> Self {
        let used_fallback = propagated == 0.0;
        Self {
            bias_s: if used_fallback {
                broadcast()
            } else {
                propagated
            },
            used_fallback,
        }
    }
}

#[derive(Clone, Copy)]
enum SppNavRecord<'a> {
    Glonass(&'a GlonassRecord, RtklibEpoch),
    Sbas(&'a SbasRecord, RtklibEpoch),
    Keplerian(&'a BroadcastRecord, RtklibEpoch, RtklibEpoch),
    Modern(&'a super::ModernBroadcastRecord, RtklibEpoch, RtklibEpoch),
}

impl SppNavRecord<'_> {
    fn clock_bias_s(&self, epoch: Option<RtklibEpoch>) -> f64 {
        let delta = |reference| epoch.map_or(f64::NAN, |time| time.seconds_since(reference));
        match *self {
            Self::Glonass(rec, toe) => {
                glonass::clock_offset_s(rec.clk_bias, rec.gamma_n, delta(toe))
            }
            Self::Sbas(rec, toe) => {
                let bias = |t| rec.af0_s + rec.af1_s_s * t;
                let t = delta(toe);
                bias(t - bias(t - bias(t)))
            }
            Self::Keplerian(rec, _, toc) => {
                satellite_clock_bias_at_delta_unchecked(&rec.clock, delta(toc))
            }
            Self::Modern(rec, _, toc) => {
                satellite_clock_bias_at_delta_unchecked(&rec.clock, delta(toc))
            }
        }
    }
}

struct SppNavigation<'a> {
    record: SppNavRecord<'a>,
    code_delay_m: f64,
    carrier_hz: f64,
    positioning_code_delay_m: f64,
    beidou_if_code_delay_m: f64,
}

pub(crate) struct RtklibPreciseSppClock {
    pub transmit_epoch: RtklibEpoch,
    pub broadcast_bias_s: f64,
    pub code_delay_m: f64,
    pub beidou_if_code_delay_m: f64,
    pub carrier_hz: f64,
}

fn rtklib_week_tow_epoch(t: GnssWeekTow) -> Option<RtklibEpoch> {
    let week_start = week_tow_native_j2000_s(GnssWeekTow { tow_s: 0.0, ..t }) as i64;
    let gpst = if t.system == crate::astro::time::model::TimeScale::Bdt {
        14
    } else {
        0
    };
    RtklibEpoch::new(week_start + gpst, 0.0)?.checked_add_seconds(t.tow_s)
}

fn rtklib_sbas_epoch(record: &SbasRecord) -> Option<RtklibEpoch> {
    let epoch = record.epoch;
    RtklibEpoch::from_valid_civil(
        epoch.year,
        i32::from(epoch.month),
        i32::from(epoch.day),
        i32::from(epoch.hour),
        i32::from(epoch.minute),
        epoch.second,
    )
}

fn rtklib_glonass_epoch(record: &GlonassRecord) -> Option<RtklibEpoch> {
    RtklibEpoch::new(record.toe_gpst_j2000_s() as i64, 0.0)
}

#[derive(Clone, Copy)]
struct RtklibNavKey {
    transmission: i64,
    reference: i64,
    satellite: GnssSatelliteId,
    fnav: bool,
    issue_or_health: i64,
}

/// `uniqnav` compares whole seconds and checks each record against the last
/// retained entry. Selection still uses the full reference epoch.
fn rtklib_nav_order(keys: impl Iterator<Item = Option<RtklibNavKey>>) -> Vec<usize> {
    let mut entries: Vec<_> = keys
        .enumerate()
        .filter_map(|(index, key)| Some((index, key?)))
        .collect();
    if entries.iter().any(|(_, key)| key.transmission == i64::MIN) {
        let known: BTreeSet<_> = entries
            .iter()
            .filter(|(_, key)| key.transmission != i64::MIN)
            .map(|(_, key)| (key.satellite, key.reference, key.issue_or_health, key.fnav))
            .collect();
        entries.retain(|(_, key)| {
            key.transmission != i64::MIN
                || !known.contains(&(key.satellite, key.reference, key.issue_or_health, key.fnav))
        });
    }
    entries.sort_by_key(|(_, key)| {
        let system = match key.satellite.system {
            GnssSystem::Gps => 0,
            GnssSystem::Glonass => 1,
            GnssSystem::Galileo => 2,
            GnssSystem::Qzss => 3,
            GnssSystem::BeiDou => 4,
            GnssSystem::Navic => 5,
            GnssSystem::Sbas => 6,
        };
        (
            key.transmission,
            key.reference,
            system,
            key.satellite.prn,
            key.fnav,
        )
    });
    entries.dedup_by(|(_, later), (_, first)| {
        later.satellite == first.satellite
            && later.reference == first.reference
            && later.issue_or_health == first.issue_or_health
            && later.fnav == first.fnav
    });
    entries.into_iter().map(|(index, _)| index).collect()
}

fn rtklib_eph_key(record: &BroadcastRecord) -> Option<RtklibNavKey> {
    let transmission = if has_unknown_transmission_time(record) {
        i64::MIN
    } else {
        let toc = rtklib_week_tow_epoch(record.toc)?;
        let ttr = rtklib_week_tow_epoch(GnssWeekTow {
            system: record.toc.system,
            week: record.week,
            tow_s: record.transmission_time_sow().unwrap_or(0.0),
        })?;
        let shift = adjust_week(0.0, -ttr.seconds_since(toc));
        ttr.checked_add_seconds(shift)?.parts().0
    };
    Some(RtklibNavKey {
        transmission,
        reference: rtklib_week_tow_epoch(record.toe)?.parts().0,
        satellite: record.satellite_id,
        fnav: galileo_fnav_set(record),
        issue_or_health: record
            .issue_of_data
            .map_or(0, |issue| i64::from(issue.issue)),
    })
}

fn rtklib_glonass_health(record: &GlonassRecord) -> i32 {
    let flags = record
        .health_flags
        .filter(|flags| (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(flags))
        .unwrap_or(0.0) as i32;
    record.sv_health as i32 | (flags << 1)
}

fn rtklib_geph_key(record: &GlonassRecord) -> Option<RtklibNavKey> {
    let transmission = if record
        .message_frame_time_s
        .is_some_and(super::is_unknown_transmission_time_s)
    {
        i64::MIN
    } else {
        let utc = record.epoch_utc_j2000_s.floor() as i64;
        let day = utc - (utc + J2000_NOON_OFFSET_S).rem_euclid(SECONDS_PER_DAY_I64);
        let week = rtklib_gps_week_start(utc);
        let toe = RtklibEpoch::new(record.toe_utc_j2000_s as i64, 0.0)?;
        let tod = record.known_message_frame_time_s().unwrap_or(0.0) % SECONDS_PER_DAY;
        let tof = RtklibEpoch::new(week, 0.0)?.checked_add_seconds(tod + (day - week) as f64)?;
        let shift = adjust_day(0.0, -tof.seconds_since(toe));
        let tof = tof.checked_add_seconds(shift)?.parts().0;
        tof + gps_minus_utc_at_utc_j2000_s(tof as f64) as i64
    };
    Some(RtklibNavKey {
        transmission,
        reference: rtklib_glonass_epoch(record)?.parts().0,
        satellite: record.satellite_id,
        fnav: false,
        issue_or_health: i64::from(rtklib_glonass_health(record)),
    })
}

fn rtklib_seph_key(record: &SbasRecord) -> Option<RtklibNavKey> {
    let t0 = rtklib_sbas_epoch(record)?;
    let reference = t0.parts().0;
    let transmission = if record
        .message_frame_time_s
        .is_some_and(super::is_unknown_transmission_time_s)
    {
        i64::MIN
    } else {
        let week = rtklib_gps_week_start(reference);
        let tof = RtklibEpoch::new(week, 0.0)?
            .checked_add_seconds(record.known_message_frame_time_s().unwrap_or(0.0))?;
        let shift = adjust_week(0.0, -tof.seconds_since(t0));
        tof.checked_add_seconds(shift)?.parts().0
    };
    Some(RtklibNavKey {
        transmission,
        reference,
        satellite: record.satellite_id,
        fnav: false,
        issue_or_health: 0,
    })
}

fn rtklib_gps_week_start(whole_j2000_s: i64) -> i64 {
    let gps_seconds = whole_j2000_s + crate::constants::GPS_EPOCH_TO_J2000_S as i64;
    whole_j2000_s - gps_seconds.rem_euclid(SECONDS_PER_WEEK as i64)
}

/// The selectors measure `timediff(toe, teph)` in this direction and let
/// the later navigation entry win an equal-distance tie.
fn rtklib_nearest_record<'a, T>(
    records: impl Iterator<Item = &'a T>,
    epoch: RtklibEpoch,
    max_age: f64,
    past_only: bool,
    reference_epoch: impl Fn(&T) -> Option<RtklibEpoch>,
) -> Option<(&'a T, RtklibEpoch)> {
    let mut best = None;
    let mut minimum = max_age;
    for record in records {
        let Some(reference) = reference_epoch(record) else {
            continue;
        };
        let delta = reference.seconds_since(epoch);
        if past_only && delta >= 0.0 {
            continue;
        }
        if delta.abs() <= minimum {
            minimum = delta.abs();
            best = Some((record, reference));
        }
    }
    best
}

impl BroadcastStore {
    fn rtklib_keplerian_records(
        &self,
        sat: GnssSatelliteId,
    ) -> impl Iterator<Item = &BroadcastRecord> {
        let (galileo, selection) = if sat.system == GnssSystem::Galileo {
            (self.rtklib_galileo.as_slice(), &[][..])
        } else {
            (&[][..], self.rtklib_selection.as_slice())
        };
        galileo
            .iter()
            .chain(selection.iter().map(|&i| &self.records[i]))
            .filter(move |record| record.satellite_id == sat)
    }

    fn rtklib_select_keplerian(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Option<(&BroadcastRecord, RtklibEpoch)> {
        rtklib_nearest_record(
            self.rtklib_keplerian_records(sat),
            epoch,
            keplerian_max_dtoe_s(sat.system),
            sat.system == GnssSystem::Galileo,
            |record| rtklib_week_tow_epoch(record.toe),
        )
    }

    pub(crate) fn try_rtklib_spp_satellite(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::RtklibEpoch,
        pseudorange: f64,
    ) -> CoreResult<Option<RtklibSppSatellite>> {
        self.try_spp_satellite_for_code(
            sat,
            epoch,
            pseudorange,
            false,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    #[cfg(test)]
    pub(crate) fn rtklib_spp_satellite(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::RtklibEpoch,
        pseudorange: f64,
    ) -> Option<RtklibSppSatellite> {
        self.try_rtklib_spp_satellite(sat, epoch, pseudorange)
            .ok()
            .flatten()
    }

    /// The default solve honors the store's message preference.
    /// The explicit RTKLIB solve uses the full navigation order.
    #[cfg(test)]
    pub(crate) fn spp_satellite(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        pseudorange: f64,
        prefer_family: bool,
    ) -> Option<RtklibSppSatellite> {
        self.try_spp_satellite_for_code(
            sat,
            epoch,
            pseudorange,
            prefer_family,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
        .ok()
        .flatten()
    }

    pub(crate) fn try_spp_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        pseudorange: f64,
        prefer_family: bool,
        code: crate::spp::PseudorangeCode,
    ) -> CoreResult<Option<RtklibSppSatellite>> {
        use crate::constants::C_M_S;

        let Some(query) = epoch.into_epoch_query() else {
            return Ok(None);
        };
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Rtklib(epoch, &query),
            BroadcastSelectionRequest::rtklib(code, prefer_family),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let Some(nav) = selected.into_spp_navigation(sat)? else {
            return Ok(None);
        };
        let clock_epoch = epoch.checked_add_seconds(-pseudorange / C_M_S);
        // A non-finite code enters satposs with a non-finite time fraction.
        // Selection still uses teph and rescode still applies health and variance.
        let transmit_epoch = clock_epoch
            .and_then(|time| time.checked_add_seconds(-nav.record.clock_bias_s(clock_epoch)));
        let delta =
            |reference| transmit_epoch.map_or(f64::NAN, |time| time.seconds_since(reference));
        let (position, clock, variance, unhealthy) = match nav.record {
            SppNavRecord::Glonass(rec, toe) => {
                let tk = delta(toe);
                let initial = glonass_state0(rec);
                // geph2pos takes no RK4 steps when its elapsed time is NaN.
                let [x, y, z, _, _, _] = if tk.is_nan() {
                    initial
                } else {
                    let Ok(state) = glonass::propagate(initial, rec.acc_m_s2, tk) else {
                        return Ok(None);
                    };
                    state
                };
                let svh = rtklib_glonass_health(rec);
                (
                    [x, y, z],
                    rec.clk_bias + rec.gamma_n * tk,
                    ERREPH_GLO_M * ERREPH_GLO_M,
                    svh < 0 || (svh & 9) != 0 || (svh & 6) == 4,
                )
            }
            SppNavRecord::Sbas(rec, toe) => {
                let t = delta(toe);
                (
                    rec.position_at(t),
                    rec.af0_s + rec.af1_s_s * t,
                    sbas_variance_m2(rec),
                    rec.health as i64 != 0,
                )
            }
            SppNavRecord::Keplerian(rec, toe, toc) => {
                let Ok(state) =
                    evaluate_record_at_deltas(rec, delta(toe), delta(toc), is_beidou_geo(sat))
                else {
                    return Ok(None);
                };
                (
                    [state.orbit.x_m, state.orbit.y_m, state.orbit.z_m],
                    state.clock.dt_clock_total_s,
                    keplerian_variance_m2(rec),
                    keplerian_health_excluded(rec)
                        || (rec.message.is_cnav_family()
                            && rec.cnav.is_none_or(|cnav| {
                                cnav_ura_nominal_m(cnav.ura_ed_index).is_none()
                            })),
                )
            }
            SppNavRecord::Modern(rec, toe, toc) => {
                let Ok((state, _)) = rec.evaluate(delta(toe), delta(toc)) else {
                    return Ok(None);
                };
                (
                    [state.orbit.x_m, state.orbit.y_m, state.orbit.z_m],
                    state.clock.dt_clock_total_s,
                    rec.positioning_variance_m2(),
                    false,
                )
            }
        };
        Ok(Some(RtklibSppSatellite {
            position,
            clock: RtklibSppClock::new(clock, || nav.record.clock_bias_s(transmit_epoch)),
            variance,
            unhealthy,
            code: pseudorange - nav.code_delay_m,
            code_delay_m: nav.positioning_code_delay_m,
            beidou_if_code_delay_m: nav.beidou_if_code_delay_m,
            carrier_hz: nav.carrier_hz,
        }))
    }

    /// `satposs` obtains the transmission epoch from `ephclk` even when
    /// `satpos` uses a precise orbit. A missing precise clock uses `ephclk` again.
    #[cfg(test)]
    pub(crate) fn precise_spp_clock(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        pseudorange: f64,
    ) -> Option<RtklibPreciseSppClock> {
        self.try_precise_spp_clock_for_code(
            sat,
            epoch,
            pseudorange,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
        .ok()
        .flatten()
    }

    /// `satposs` obtains the transmission epoch from `ephclk` even when
    /// `satpos` uses a precise orbit. A missing precise clock uses `ephclk` again.
    pub(crate) fn try_precise_spp_clock_for_code(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        pseudorange: f64,
        code: crate::spp::PseudorangeCode,
    ) -> CoreResult<Option<RtklibPreciseSppClock>> {
        let Some(query) = epoch.into_epoch_query() else {
            return Ok(None);
        };
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Rtklib(epoch, &query),
            BroadcastSelectionRequest::rtklib(code, true),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let Some(nav) = selected.into_spp_navigation(sat)? else {
            return Ok(None);
        };
        let Some(time) = epoch.checked_add_seconds(-pseudorange / crate::constants::C_M_S) else {
            return Ok(None);
        };
        let Some(transmit_epoch) = time.checked_add_seconds(-nav.record.clock_bias_s(Some(time)))
        else {
            return Ok(None);
        };
        Ok(Some(RtklibPreciseSppClock {
            transmit_epoch,
            broadcast_bias_s: nav.record.clock_bias_s(Some(transmit_epoch)),
            code_delay_m: nav.positioning_code_delay_m,
            beidou_if_code_delay_m: nav.beidou_if_code_delay_m,
            carrier_hz: nav.carrier_hz,
        }))
    }

    fn select_latest_usable(
        &self,
        sat: GnssSatelliteId,
        t_native_s: f64,
    ) -> Option<&BroadcastRecord> {
        let tmax = keplerian_max_dtoe_s(sat.system);
        let mut preferred: Option<(usize, Option<f64>, f64)> = None;
        let mut fallback: Option<(usize, Option<f64>, f64)> = None;
        for &index in &self.selection {
            let record = &self.records[index];
            if record.satellite_id != sat || keplerian_excluded(record) {
                continue;
            }
            let Some(dist) = distance_within(record, t_native_s, tmax) else {
                continue;
            };
            let ttr = known_transmission_time_s(record);
            let slot = if self.is_preferred_family(record) {
                &mut preferred
            } else {
                &mut fallback
            };
            let better = match *slot {
                None => true,
                Some((current, best_ttr, best_dist)) => {
                    match compare_latest_usable(ttr, dist, best_ttr, best_dist, t_native_s) {
                        Ordering::Greater => true,
                        Ordering::Equal => {
                            cnav_tie_rank(record.message)
                                <= cnav_tie_rank(self.records[current].message)
                        }
                        Ordering::Less => false,
                    }
                }
            };
            if better {
                *slot = Some((index, ttr, dist));
            }
        }
        Some(&self.records[preferred.or(fallback)?.0])
    }

    fn select_exact_latest_usable(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&BroadcastRecord> {
        let native_selection = if sat.system == GnssSystem::BeiDou {
            selection_epoch
                .clone()
                .checked_sub_binary_seconds(crate::constants::GPST_MINUS_BDT_S)?
        } else {
            selection_epoch.clone()
        };
        let t_native_s = native_selection.j2000_seconds();
        let mut preferred: Option<(usize, Option<f64>)> = None;
        let mut fallback: Option<(usize, Option<f64>)> = None;
        for &record_index in &self.selection {
            let record = &self.records[record_index];
            if record.satellite_id != sat
                || keplerian_excluded(record)
                || !record_within_exact_limit(record, selection_epoch)
            {
                continue;
            }
            let ttr = known_transmission_time_s(record);
            let slot = if self.is_preferred_family(record) {
                &mut preferred
            } else {
                &mut fallback
            };
            let better = match *slot {
                None => true,
                Some((current_index, best_ttr)) => {
                    let current = &self.records[current_index];
                    let candidate_epoch = exact_week_tow_epoch(record.toe)?.query();
                    let current_epoch = exact_week_tow_epoch(current.toe)?.query();
                    let dist_cmp =
                        native_selection.compare_distance_to(&candidate_epoch, &current_epoch);
                    match compare_latest_usable_exact(ttr, best_ttr, dist_cmp, t_native_s) {
                        Ordering::Greater => true,
                        Ordering::Equal => {
                            cnav_tie_rank(record.message) <= cnav_tie_rank(current.message)
                        }
                        Ordering::Less => false,
                    }
                }
            };
            if better {
                *slot = Some((record_index, ttr));
            }
        }
        Some(&self.records[preferred.or(fallback)?.0])
    }

    fn select_glonass_latest_usable(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&GlonassRecord> {
        if !t_j2000_s.is_finite() {
            return None;
        }
        let mut best: Option<(usize, Option<f64>, f64)> = None;
        for &index in &self.glonass_selection {
            let record = &self.glonass[index];
            if record.satellite_id != sat || !record.is_healthy() {
                continue;
            }
            let dist = (record.toe_gpst_j2000_s() - t_j2000_s).abs();
            if !dist.is_finite() || dist > GLONASS_MAX_AGE_S {
                continue;
            }
            let ttr = known_glonass_frame_time_s(record);
            if best.is_none_or(|(_, best_ttr, best_dist)| {
                compare_latest_usable(ttr, dist, best_ttr, best_dist, t_j2000_s) != Ordering::Less
            }) {
                best = Some((index, ttr, dist));
            }
        }
        Some(&self.glonass[best?.0])
    }

    fn select_glonass_exact_latest_usable(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&GlonassRecord> {
        let t_gpst_s = selection_epoch.j2000_seconds();
        let mut best: Option<(usize, Option<f64>)> = None;
        for &record_index in &self.glonass_selection {
            let record = &self.glonass[record_index];
            if record.satellite_id != sat
                || !record.is_healthy()
                || !glonass_record_within_exact_limit(record, selection_epoch, GLONASS_MAX_AGE_S)
            {
                continue;
            }
            let ttr = known_glonass_frame_time_s(record);
            let better = match best {
                None => true,
                Some((current_index, best_ttr)) => {
                    let candidate_epoch = exact_glonass_gpst_epoch_query(record)?;
                    let current_epoch =
                        exact_glonass_gpst_epoch_query(&self.glonass[current_index])?;
                    let dist_cmp =
                        selection_epoch.compare_distance_to(&candidate_epoch, &current_epoch);
                    compare_latest_usable_exact(ttr, best_ttr, dist_cmp, t_gpst_s) != Ordering::Less
                }
            };
            if better {
                best = Some((record_index, ttr));
            }
        }
        Some(&self.glonass[best?.0])
    }

    fn select_sbas_latest_usable(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<&SbasRecord> {
        if !t_j2000_s.is_finite() {
            return None;
        }
        let mut best: Option<(usize, Option<f64>, f64)> = None;
        for &index in &self.sbas_selection {
            let record = &self.sbas[index];
            if record.satellite_id != sat || sbas_excluded(record) {
                continue;
            }
            let dist = (record.t0_j2000_s() - t_j2000_s).abs();
            if !dist.is_finite() || dist > SBAS_MAX_AGE_S {
                continue;
            }
            let ttr = self.sbas_frame_time_j2000_s[index];
            if best.is_none_or(|(_, best_ttr, best_dist)| {
                compare_latest_usable(ttr, dist, best_ttr, best_dist, t_j2000_s) != Ordering::Less
            }) {
                best = Some((index, ttr, dist));
            }
        }
        Some(&self.sbas[best?.0])
    }

    fn select_sbas_exact_latest_usable(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
    ) -> Option<&SbasRecord> {
        let t_gpst_s = selection_epoch.j2000_seconds();
        let mut best: Option<(usize, Option<f64>)> = None;
        for &record_index in &self.sbas_selection {
            let record = &self.sbas[record_index];
            if record.satellite_id != sat
                || sbas_excluded(record)
                || !sbas_record_within_exact_limit(record, selection_epoch, SBAS_MAX_AGE_S)
            {
                continue;
            }
            let ttr = self.sbas_frame_time_j2000_s[record_index];
            let better = match best {
                None => true,
                Some((current_index, best_ttr)) => {
                    let candidate_epoch = exact_sbas_epoch_query(record)?;
                    let current_epoch = exact_sbas_epoch_query(&self.sbas[current_index])?;
                    let dist_cmp =
                        selection_epoch.compare_distance_to(&candidate_epoch, &current_epoch);
                    compare_latest_usable_exact(ttr, best_ttr, dist_cmp, t_gpst_s) != Ordering::Less
                }
            };
            if better {
                best = Some((record_index, ttr));
            }
        }
        Some(&self.sbas[best?.0])
    }
}

fn known_transmission_time_s(record: &BroadcastRecord) -> Option<f64> {
    let sow = record.transmission_time_sow()?;
    let toc = week_tow_native_j2000_s(record.toc);
    let ttr = week_tow_native_j2000_s(GnssWeekTow {
        system: record.toc.system,
        week: record.week,
        tow_s: sow,
    });
    let adjusted = adjust_week(ttr, toc);
    adjusted.is_finite().then_some(adjusted)
}

fn known_glonass_frame_time_s(record: &GlonassRecord) -> Option<f64> {
    let raw = record.known_message_frame_time_s()?;
    let day_start = ((record.epoch_utc_j2000_s + J2000_NOON_OFFSET_S as f64) / SECONDS_PER_DAY)
        .floor()
        * SECONDS_PER_DAY
        - J2000_NOON_OFFSET_S as f64;
    let tod = raw % SECONDS_PER_DAY;
    let tof = adjust_day(day_start + tod, record.toe_utc_j2000_s);
    let gpst = tof + gps_minus_utc_at_utc_j2000_s(tof);
    gpst.is_finite().then_some(gpst)
}

fn known_sbas_frame_time_s(record: &SbasRecord) -> Option<f64> {
    let raw = record.known_message_frame_time_s()?;
    let t0 = record.t0_j2000_s();
    let gps_s = t0 + crate::constants::GPS_EPOCH_TO_J2000_S;
    let week_start = (gps_s / SECONDS_PER_WEEK).floor() * SECONDS_PER_WEEK
        - crate::constants::GPS_EPOCH_TO_J2000_S;
    let tof = adjust_week(week_start + raw, t0);
    tof.is_finite().then_some(tof)
}

fn transmitted_by_query(ttr: Option<f64>, t_query: f64) -> bool {
    ttr.is_some_and(|t| t <= t_query)
}

fn compare_optional_ttr(cand_ttr: Option<f64>, best_ttr: Option<f64>) -> Ordering {
    match (cand_ttr, best_ttr) {
        (Some(a), Some(b)) => a.total_cmp(&b),
        (Some(_), None) => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (None, None) => Ordering::Equal,
    }
}

/// Compare candidate `(cand_ttr, cand_dist)` against current best `(best_ttr,
/// best_dist)` under [`BroadcastSelectionPolicy::LatestUsable`]: `Greater` means
/// the candidate is strictly preferred.
fn compare_latest_usable(
    cand_ttr: Option<f64>,
    cand_dist: f64,
    best_ttr: Option<f64>,
    best_dist: f64,
    t_query: f64,
) -> Ordering {
    compare_latest_usable_exact(cand_ttr, best_ttr, cand_dist.total_cmp(&best_dist), t_query)
}

/// Same comparison using a precomputed `dist_cmp = cand_dist.cmp(best_dist)`
/// (`Ordering::Less` means candidate is closer to the query epoch).
fn compare_latest_usable_exact(
    cand_ttr: Option<f64>,
    best_ttr: Option<f64>,
    dist_cmp: Ordering,
    t_query: f64,
) -> Ordering {
    let cand_past = transmitted_by_query(cand_ttr, t_query);
    let best_past = transmitted_by_query(best_ttr, t_query);
    cand_past.cmp(&best_past).then_with(|| {
        if cand_past {
            compare_optional_ttr(cand_ttr, best_ttr).then_with(|| dist_cmp.reverse())
        } else {
            dist_cmp
                .reverse()
                .then_with(|| compare_optional_ttr(cand_ttr, best_ttr))
        }
    })
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod exact_epoch_tests {
    use super::{
        exact_selection_epoch, exact_week_tow_epoch, within_exact_interval, BroadcastStore,
    };
    use crate::astro::time::{ExactEpoch, GnssWeekTow, TimeScale};
    use crate::broadcast::{ClockPolynomial, KeplerianElements};
    use crate::id::{GnssSatelliteId, GnssSystem};
    use crate::rinex_nav::{
        BroadcastGroupDelays, BroadcastIssue, BroadcastRecord, GlonassRecord, NavEpoch, NavMessage,
        SbasRecord, StatedNavFields,
    };

    fn gps_selection_record(toe_sow: f64, issue: u32) -> BroadcastRecord {
        let message = NavMessage::GpsLnav;
        BroadcastRecord {
            satellite_id: GnssSatelliteId::new(GnssSystem::Gps, 30).expect("valid satellite id"),
            message,
            issue_of_data: Some(BroadcastIssue { issue, message }),
            week: 2111,
            toe: GnssWeekTow::new(TimeScale::Gpst, 2111, toe_sow).expect("valid toe"),
            toc: GnssWeekTow::new(TimeScale::Gpst, 2111, toe_sow).expect("valid toc"),
            elements: KeplerianElements {
                sqrt_a: 5153.0,
                e: 0.001,
                m0: 0.0,
                delta_n: 0.0,
                omega0: 0.0,
                i0: 0.9,
                omega: 0.0,
                omega_dot: 0.0,
                idot: 0.0,
                cuc: 0.0,
                cus: 0.0,
                crc: 0.0,
                crs: 0.0,
                cic: 0.0,
                cis: 0.0,
                toe_sow,
            },
            clock: ClockPolynomial {
                af0: 0.0,
                af1: 0.0,
                af2: 0.0,
                toc_sow: toe_sow,
            },
            group_delays: BroadcastGroupDelays::default(),
            cnav: None,
            sv_health: 0.0,
            sv_accuracy_m: Some(2.0),
            fit_interval_s: None,
            stated: StatedNavFields::default(),
        }
    }

    fn glonass_selection_record(toe_utc_j2000_s: f64) -> GlonassRecord {
        GlonassRecord {
            satellite_id: GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("valid satellite id"),
            toe_utc_j2000_s,
            epoch_utc_j2000_s: toe_utc_j2000_s,
            pos_m: [0.0; 3],
            vel_m_s: [0.0; 3],
            acc_m_s2: [0.0; 3],
            clk_bias: 0.0,
            gamma_n: 0.0,
            sv_health: 0.0,
            freq_channel: 0,
            stated_freq_channel: 0,
            message_frame_time_s: None,
            age_days: None,
            status_flags: None,
            l1_l2_group_delay_field_s: None,
            urai: None,
            health_flags: None,
        }
    }

    fn sbas_selection_record() -> SbasRecord {
        SbasRecord {
            satellite_id: GnssSatelliteId::new(GnssSystem::Sbas, 20).expect("valid satellite id"),
            epoch: NavEpoch {
                year: 2000,
                month: 1,
                day: 1,
                hour: 12,
                minute: 0,
                second: 0.0,
            },
            af0_s: 0.0,
            af1_s_s: 0.0,
            message_frame_time_s: None,
            pos_m: [0.0; 3],
            vel_m_s: [0.0; 3],
            acc_m_s2: [0.0; 3],
            health: 0.0,
            ura_m: None,
            iodn: None,
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn rtklib_timeadd_and_selection_boundaries() {
        use super::{rtklib_nearest_record, RtklibEpoch};
        use serde_json::Value;

        let document: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/rtk/rtklib_epoch_selection_bits.json"
        ))
        .unwrap();
        let value = |field: &Value| {
            f64::from_bits(u64::from_str_radix(field.as_str().unwrap(), 16).unwrap())
        };
        let reference = RtklibEpoch::from_civil(2020, 6, 25, 0, 0, 0.0).unwrap();
        let carry = &document["timeadd"];
        let (rtklib_whole, rtklib_fraction) = reference
            .checked_add_seconds(value(&carry["offset_s_bits"]))
            .unwrap()
            .parts();
        assert_eq!(
            rtklib_whole - reference.parts().0,
            carry["whole_s"].as_i64().unwrap()
        );
        assert_eq!(
            rtklib_fraction.to_bits(),
            value(&carry["fraction_s_bits"]).to_bits()
        );

        for case in document["cases"].as_array().unwrap() {
            let offsets: Vec<_> = case["toe_offsets_s"]
                .as_array()
                .unwrap()
                .iter()
                .map(|offset| offset.as_i64().unwrap())
                .collect();
            let (whole, _) = reference.parts();
            let query = RtklibEpoch::new(
                whole + case["query_offset_whole_s"].as_i64().unwrap(),
                value(&case["query_fraction_bits"]),
            )
            .unwrap();
            let system = case["system"].as_str().unwrap();
            let actual = if matches!(system, "G" | "E") {
                let mut records: Vec<_> = offsets
                    .iter()
                    .enumerate()
                    .map(|(i, &offset)| {
                        let mut record = gps_selection_record(345_600.0 + offset as f64, i as u32);
                        if system == "E" {
                            record.satellite_id = "E01".parse().unwrap();
                            record.message = NavMessage::GalileoInav;
                            record.issue_of_data = Some(BroadcastIssue {
                                issue: i as u32,
                                message: record.message,
                            });
                        }
                        record
                    })
                    .collect();
                let satellite = records[0].satellite_id;
                // The fixture gives the candidates in navigation order.
                let mut store = BroadcastStore::new(records.clone()).unwrap();
                if system == "G" {
                    store.rtklib_selection = (0..records.len()).collect();
                } else {
                    store.rtklib_galileo = core::mem::take(&mut records);
                }
                store
                    .rtklib_select_keplerian(satellite, query)
                    .and_then(|(record, _)| record.issue_of_data)
                    .map(|issue| i64::from(issue.issue))
            } else {
                let limit = if system == "R" {
                    super::GLONASS_MAX_AGE_S
                } else {
                    super::SBAS_MAX_AGE_S
                };
                assert_eq!(limit, case["tmax_s"].as_f64().unwrap());
                let records: Vec<_> = offsets.iter().enumerate().collect();
                rtklib_nearest_record(records.iter(), query, limit, false, |(_, offset)| {
                    reference.checked_add_seconds(**offset as f64)
                })
                .map(|((i, _), _)| *i as i64)
            };
            assert_eq!(
                actual.unwrap_or(-1),
                case["selected"].as_i64().unwrap(),
                "{case}"
            );
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn rtklib_uniqeph_keeps_whole_second_keys_and_selects_split_epochs() {
        use super::{rtklib_week_tow_epoch, RtklibEpoch};
        use crate::constants::C_M_S;
        use serde_json::Value;

        let document: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/rtk/rtklib_epoch_selection_bits.json"
        ))
        .unwrap();
        let value = |field: &Value| {
            f64::from_bits(u64::from_str_radix(field.as_str().unwrap(), 16).unwrap())
        };
        let case = &document["fractional_ephemerides"];
        let reference = RtklibEpoch::from_civil(2020, 6, 25, 0, 0, 0.0).unwrap();
        let records: Vec<_> = case["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let mut record = gps_selection_record(
                    value(&row["toe_sow_bits"]),
                    row["iode"].as_u64().unwrap() as u32,
                );
                record.stated.transmission_time_sow = Some(value(&row["ttr_sow_bits"]));
                record.group_delays =
                    BroadcastGroupDelays::gps_lnav_opt(Some(value(&row["tgd_s_bits"])));
                record
            })
            .collect();
        let satellite = records[0].satellite_id;
        let store = BroadcastStore::new(records).unwrap();
        let kept: Vec<_> = store.rtklib_keplerian_records(satellite).collect();
        let kept_toe: Vec<_> = kept
            .iter()
            .map(|record| {
                rtklib_week_tow_epoch(record.toe)
                    .unwrap()
                    .seconds_since(reference)
                    .to_bits()
            })
            .collect();
        let expected: Vec<_> = case["kept_toe_offsets_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|bits| value(bits).to_bits())
            .collect();
        assert_eq!(kept_toe, expected);
        assert_eq!(
            (kept[0].broadcast_clock_group_delay_s() * C_M_S).to_bits(),
            value(&case["first_tgd_m_bits"]).to_bits()
        );
        for row in case["queries"].as_array().unwrap() {
            let epoch = reference
                .checked_add_seconds(value(&row["offset_s_bits"]))
                .unwrap();
            let (_, toe) = store.rtklib_select_keplerian(satellite, epoch).unwrap();
            assert_eq!(
                toe.seconds_since(reference).to_bits(),
                value(&row["selected_toe_offset_bits"]).to_bits(),
                "{row}"
            );
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn rtklib_satposs_recovers_nonzero_broadcast_clock() {
        let document: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/rtk/rtklib_epoch_selection_bits.json"
        ))
        .unwrap();
        let case = &document["nonzero_clock_fallback"];
        let value = |key: &str| {
            f64::from_bits(u64::from_str_radix(case[key].as_str().unwrap(), 16).unwrap())
        };
        let mut record = gps_selection_record(345_600.0, 0);
        record.clock.af0 = value("clock_af0_bits");
        record.elements.e = value("eccentricity_bits");
        record.elements.m0 = value("mean_anomaly_rad_bits");
        let satellite = record.satellite_id;
        let store = BroadcastStore::new(vec![record]).unwrap();
        let epoch =
            super::RtklibEpoch::from_civil(2020, 6, 25, 0, 0, value("receive_offset_s_bits"))
                .unwrap();
        let result = store
            .rtklib_spp_satellite(satellite, epoch, value("pseudorange_m_bits"))
            .unwrap();
        assert!(result.clock.used_fallback);
        assert_eq!(
            result.clock.bias_s.to_bits(),
            value("clock_s_bits").to_bits()
        );
    }

    #[test]
    fn exact_igs_galileo_issue_uses_low_bits_after_but_not_at_toe() {
        let mut record = gps_selection_record(120_000.0, 0x123);
        record.satellite_id = GnssSatelliteId::new(GnssSystem::Galileo, 1).unwrap();
        record.message = NavMessage::GalileoInav;
        record.issue_of_data = Some(BroadcastIssue {
            issue: 0x123,
            message: NavMessage::GalileoInav,
        });
        let satellite = record.satellite_id;
        let toe = exact_week_tow_epoch(record.toe).unwrap().query();
        let after = toe.clone().checked_add_binary_seconds(1.0e-18).unwrap();
        assert_eq!(
            toe.j2000_seconds().to_bits(),
            after.j2000_seconds().to_bits()
        );
        let store = BroadcastStore::new(vec![record]).unwrap();
        assert!(store
            .select_by_issue_low_bits_at_epoch_query(
                satellite,
                0x23,
                8,
                NavMessage::GalileoInav,
                &toe,
            )
            .is_none());
        let selected = store
            .select_by_issue_low_bits_at_epoch_query(
                satellite,
                0x23,
                8,
                NavMessage::GalileoInav,
                &after,
            )
            .unwrap();
        assert_eq!(selected.issue_of_data.unwrap().issue, 0x123);
        assert!(store
            .select_by_issue_low_bits_at_epoch_query(
                satellite,
                0x24,
                8,
                NavMessage::GalileoInav,
                &after,
            )
            .is_none());
    }

    #[test]
    fn exact_sbas_ssr_selection_keeps_age_boundary_and_local_transmit_time() {
        let mut record = sbas_selection_record();
        record.epoch.year = 2020;
        record.pos_m = [1.0, 2.0, 3.0];
        record.vel_m_s = [1_000.0, 0.0, 0.0];
        record.af1_s_s = 1.0e-5;
        record.iodn = Some(7.0);
        let satellite = record.satellite_id;
        let reference = super::exact_sbas_epoch_query(&record).unwrap();
        let transmit = reference
            .clone()
            .checked_add_binary_seconds(20.0e-9)
            .unwrap();
        assert_eq!(
            reference.j2000_seconds().to_bits(),
            transmit.j2000_seconds().to_bits()
        );
        let at_limit = reference.clone().checked_add_binary_seconds(360.0).unwrap();
        let past_limit = at_limit
            .clone()
            .checked_add_binary_seconds(1.0e-18)
            .unwrap();
        assert_eq!(
            at_limit.j2000_seconds().to_bits(),
            past_limit.j2000_seconds().to_bits()
        );
        let native_issue = (0..512)
            .find(|&issue| super::sbas_issue_matches_exact(&record, issue, false))
            .unwrap();
        let mut store = BroadcastStore::new(Vec::new()).unwrap();
        store.sbas = vec![record];
        store.sbas_selection = vec![0];
        store.exclude_unusable = true;
        for (issue, igs_ssr) in [(native_issue, false), (7, true)] {
            let state = store
                .sbas_ssr_state_at_query(satellite, issue, igs_ssr, &transmit, &at_limit)
                .unwrap();
            assert_eq!(state.0, [1.0 + 1_000.0 * 20.0e-9, 2.0, 3.0]);
            assert_eq!(state.2.to_bits(), (1.0e-5_f64 * 20.0e-9).to_bits());
            assert!(store
                .sbas_ssr_state_at_query(satellite, issue, igs_ssr, &transmit, &past_limit)
                .is_none());
        }
        store.sbas[0].health = 1.0;
        assert!(store
            .sbas_ssr_state_at_query(satellite, 7, true, &transmit, &reference)
            .is_none());
    }

    #[test]
    fn exact_native_sbas_issue_does_not_round_across_a_sixteen_second_boundary() {
        let mut record = sbas_selection_record();
        record.epoch.year = 2020;
        record.epoch.second = 16.0 - 1.0e-9;
        let before = (0..512)
            .find(|&issue| super::sbas_issue_matches_exact(&record, issue, false))
            .unwrap();
        let rounded_before = record.t0_j2000_s();
        record.epoch.second = 16.0;
        assert_eq!(rounded_before.to_bits(), record.t0_j2000_s().to_bits());
        assert!(super::sbas_issue_matches_exact(
            &record,
            (before + 1) % 512,
            false
        ));
        assert!(!super::sbas_issue_matches_exact(&record, before, false));
    }

    #[test]
    fn exact_week_tow_difference_keeps_fraction_across_week_boundary() {
        let reference =
            exact_week_tow_epoch(GnssWeekTow::new(TimeScale::Gpst, 2200, 604_799.9).unwrap())
                .unwrap();
        let query =
            exact_week_tow_epoch(GnssWeekTow::new(TimeScale::Gpst, 2201, 0.0).unwrap()).unwrap();
        assert_eq!(query.seconds_since(reference), 0.1);

        let just_before = query.checked_sub_seconds(1.0e-30).unwrap();
        assert_eq!(just_before.seconds_since(query), -1.0e-30);
        assert!(just_before < ExactEpoch::from_j2000_seconds(query.j2000_seconds()).unwrap());
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn estvel_selects_the_position_record_before_a_midpoint() {
        use crate::observables::ObservableEphemerisSource;

        #[derive(serde::Deserialize)]
        struct Fixture {
            gps_week: u32,
            prn: u8,
            toe_sow_bits: [String; 2],
            receive_tow_s: f64,
            transmit_week: u32,
            transmit_whole_tow_s: f64,
            transmit_fraction_bits: String,
            selected_issue: u32,
            velocity_bits: [String; 3],
        }

        // RTKLIB demo5 `seleph` and `ephpos` on the same two records, the same
        // selection epoch and the same transmission epoch.
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../tests/fixtures/rtk/rtklib_ephpos_gps_midpoint_selection.json"
        ))
        .unwrap();
        let bits = |hex: &str| u64::from_str_radix(hex, 16).unwrap();
        let toe = fixture
            .toe_sow_bits
            .each_ref()
            .map(|hex| f64::from_bits(bits(hex)));
        assert_eq!(
            toe.map(f64::to_bits),
            [0.0_f64, 7_200.000_000_04].map(f64::to_bits)
        );
        let early = gps_selection_record(toe[0], 1);
        let late = gps_selection_record(toe[1], 2);
        let sat = early.satellite_id;
        assert_eq!(
            sat,
            GnssSatelliteId::new(GnssSystem::Gps, fixture.prn).unwrap()
        );
        let store = BroadcastStore::new(vec![early, late]).unwrap();
        let week_tow = |week, tow| GnssWeekTow::new(TimeScale::Gpst, week, tow).unwrap();
        let receive = exact_week_tow_epoch(week_tow(fixture.gps_week, fixture.receive_tow_s))
            .unwrap()
            .query();
        let tx = exact_week_tow_epoch(week_tow(
            fixture.transmit_week,
            fixture.transmit_whole_tow_s,
        ))
        .unwrap()
        .query()
        .checked_add_binary_seconds(f64::from_bits(bits(&fixture.transmit_fraction_bits)))
        .unwrap();
        let selected = store.select_record_at_epoch_query(sat, &receive);
        assert_eq!(selected, Some(&early));
        assert_eq!(
            selected.and_then(|record| record.issue_of_data),
            Some(BroadcastIssue {
                issue: fixture.selected_issue,
                message: NavMessage::GpsLnav,
            })
        );
        let actual = store
            .velocity_selected_at_epoch_query(sat, &tx, receive.j2000_seconds())
            .unwrap();
        // RTKLIB demo5 `ephpos` velocity bits from
        // tests/fixtures/rtk/rtklib_ephpos_gps_midpoint_selection.json.
        assert_eq!(
            actual.map(f64::to_bits),
            fixture.velocity_bits.each_ref().map(|hex| bits(hex))
        );
    }

    #[test]
    fn estvel_rejects_nan_glonass_reception() {
        use crate::observables::ObservableEphemerisSource;

        let mut record = glonass_selection_record(0.0);
        record.pos_m = [20_000_000.0, 0.0, 15_000_000.0];
        record.vel_m_s = [0.0, 3_000.0, 0.0];
        let sat = record.satellite_id;
        let tx = super::exact_glonass_gpst_epoch_query(&record).unwrap();
        let mut store = BroadcastStore::new(vec![]).unwrap();
        store.glonass.push(record);
        store.glonass_selection.push(0);
        assert!(store
            .velocity_selected_at_epoch_query(sat, &tx, tx.j2000_seconds())
            .is_ok());
        assert!(store
            .velocity_selected_at_epoch_query(sat, &tx, f64::NAN)
            .is_err());
    }

    #[test]
    fn estvel_rejects_undefined_glonass_velocity() {
        use crate::observables::{
            ObservableEphemerisSource, ObservablesError, ObservablesInputErrorKind,
        };
        use crate::sbas::{sbas_prn_to_sat, SbasCorrectedEphemeris, SbasCorrectionStore};

        // At the reference epoch the position is finite. The inverse
        // fifth power of radius overflows during the next propagation.
        let mut record = glonass_selection_record(0.0);
        record.pos_m = [1e-77; 3];
        record.vel_m_s = [1_991.0, 2_368.0, 623.0];
        let sat = record.satellite_id;
        let tx = super::exact_glonass_gpst_epoch_query(&record).unwrap();
        let mut store = BroadcastStore::new(vec![]).unwrap();
        store.glonass.push(record);
        store.glonass_selection.push(0);
        let corrections = SbasCorrectionStore::new();
        let sbas = SbasCorrectedEphemeris::new(&store, &corrections, sbas_prn_to_sat(120).unwrap());
        let query = |source: &dyn ObservableEphemerisSource| {
            source.velocity_selected_at_epoch_query(sat, &tx, tx.j2000_seconds() + 0.07)
        };
        let invalid = Err(ObservablesError::InvalidInput {
            field: "satellite velocity_m_s",
            kind: ObservablesInputErrorKind::NonFinite,
        });
        assert_eq!([query(&store), query(&sbas)], [invalid.clone(), invalid]);
    }

    #[test]
    fn exact_record_selection_keeps_twenty_nanoseconds_before_midpoint() {
        let early = gps_selection_record(0.0, 1);
        let late = gps_selection_record(7_200.0, 2);
        let sat = early.satellite_id;
        let midpoint = exact_week_tow_epoch(
            GnssWeekTow::new(TimeScale::Gpst, 2111, 3_600.0).expect("valid midpoint"),
        )
        .expect("midpoint epoch");
        let selection_epoch = midpoint
            .query()
            .checked_sub_binary_seconds(20.0e-9)
            .expect("finite offset");
        assert_eq!(
            selection_epoch.j2000_seconds().to_bits(),
            midpoint.j2000_seconds().to_bits()
        );
        let store = BroadcastStore::new(vec![early, late]).expect("valid store");
        let selected_exact = store
            .select_record_at_epoch_query(sat, &selection_epoch)
            .expect("exact selection");
        let selected_rounded = store
            .select_record_at(sat, selection_epoch.j2000_seconds())
            .expect("rounded selection");
        assert_eq!(selected_exact.issue_of_data.expect("issue").issue, 1);
        assert_eq!(selected_rounded.issue_of_data.expect("issue").issue, 2);
        let selected_tie = store
            .select_record_at_epoch_query(sat, &midpoint.query())
            .expect("exact tie selection");
        assert_eq!(selected_tie.issue_of_data.expect("issue").issue, 2);
    }

    #[test]
    fn exact_variance_uses_the_record_selected_before_rounded_midpoint() {
        let mut early = gps_selection_record(0.0, 1);
        early.sv_accuracy_m = Some(2.0);
        let mut late = gps_selection_record(7_200.0, 2);
        late.sv_accuracy_m = Some(20.0);
        let sat = early.satellite_id;
        let early_variance = super::keplerian_variance_m2(&early);
        let late_variance = super::keplerian_variance_m2(&late);
        assert_ne!(early_variance, late_variance);

        let midpoint = exact_week_tow_epoch(
            GnssWeekTow::new(TimeScale::Gpst, 2111, 3_600.0).expect("valid midpoint"),
        )
        .expect("midpoint epoch");
        let selection_epoch = midpoint
            .query()
            .checked_sub_binary_seconds(20.0e-9)
            .expect("finite offset");
        let store = BroadcastStore::new(vec![early, late]).expect("valid store");

        assert_eq!(
            crate::spp::EphemerisSource::ephemeris_variance_at_epoch_query(
                &store,
                sat,
                &selection_epoch,
                &selection_epoch,
            ),
            early_variance
        );
        assert_eq!(
            store.ephemeris_variance_m2(sat, selection_epoch.j2000_seconds()),
            Some(late_variance)
        );
    }

    #[test]
    fn exact_selection_age_limit_distinguishes_one_attosecond() {
        let reference = ExactEpoch::new(1_000_000_000, 0)
            .expect("reference epoch")
            .query();
        let at_limit = ExactEpoch::new(1_000_000_090, 0)
            .expect("limit epoch")
            .query();
        let twenty_nanoseconds_inside = at_limit
            .clone()
            .checked_sub_binary_seconds(20.0e-9)
            .expect("finite offset");
        let one_attosecond_past = ExactEpoch::new(1_000_000_090, 1)
            .expect("one-attosecond-past epoch")
            .query();
        assert_eq!(
            at_limit.j2000_seconds().to_bits(),
            one_attosecond_past.j2000_seconds().to_bits()
        );
        assert_eq!(
            at_limit.j2000_seconds().to_bits(),
            twenty_nanoseconds_inside.j2000_seconds().to_bits()
        );
        assert!(within_exact_interval(&twenty_nanoseconds_inside, &reference, 90.0).unwrap());
        assert!(within_exact_interval(&at_limit, &reference, 90.0).unwrap());
        assert!(!within_exact_interval(&one_attosecond_past, &reference, 90.0).unwrap());
    }

    #[test]
    fn galileo_exact_selection_requires_toe_and_includes_age_limit() {
        let mut record = gps_selection_record(7_200.0, 1);
        record.satellite_id = GnssSatelliteId::new(GnssSystem::Galileo, 1).unwrap();
        record.message = NavMessage::GalileoInav;
        record.toe = GnssWeekTow::new(TimeScale::Gst, 2111, 7_200.0).unwrap();
        record.toc = record.toe;

        let toe = exact_week_tow_epoch(record.toe).unwrap().query();
        let just_before_toe = toe
            .clone()
            .checked_sub_binary_seconds(1.0e-18)
            .expect("finite offset");
        let just_after_toe = toe
            .clone()
            .checked_add_binary_seconds(1.0e-18)
            .expect("finite offset");
        assert!(!super::record_within_exact_limit(&record, &just_before_toe));
        assert!(super::record_within_exact_limit(&record, &just_after_toe));

        let at_age_limit = toe
            .clone()
            .checked_add_binary_seconds(14_400.0)
            .expect("finite offset");
        let past_age_limit = at_age_limit
            .clone()
            .checked_add_binary_seconds(1.0e-18)
            .expect("finite offset");
        assert!(super::record_within_exact_limit(&record, &at_age_limit));
        assert!(!super::record_within_exact_limit(&record, &past_age_limit));
    }

    #[test]
    fn exact_glonass_and_sbas_age_limits_include_boundary_but_not_one_attosecond_past() {
        let glonass = glonass_selection_record(0.0);
        let glonass_reference = super::exact_glonass_gpst_epoch_query(&glonass).unwrap();
        let glonass_limit = glonass_reference
            .clone()
            .checked_add_binary_seconds(1_800.0)
            .unwrap();
        let glonass_inside = ExactEpoch::new(1_812, ExactEpoch::ATTOSECONDS_PER_SECOND - 1)
            .unwrap()
            .query();
        let glonass_past = ExactEpoch::new(1_813, 1).unwrap().query();
        assert!(super::glonass_record_within_exact_limit(
            &glonass,
            &glonass_inside,
            1_800.0
        ));
        assert!(super::glonass_record_within_exact_limit(
            &glonass,
            &glonass_limit,
            1_800.0
        ));
        assert!(!super::glonass_record_within_exact_limit(
            &glonass,
            &glonass_past,
            1_800.0
        ));

        let sbas = sbas_selection_record();
        let sbas_reference = super::exact_sbas_epoch_query(&sbas).unwrap();
        let sbas_limit = sbas_reference
            .clone()
            .checked_add_binary_seconds(360.0)
            .unwrap();
        let sbas_inside = ExactEpoch::new(359, ExactEpoch::ATTOSECONDS_PER_SECOND - 1)
            .unwrap()
            .query();
        let sbas_past = ExactEpoch::new(360, 1).unwrap().query();
        assert!(super::sbas_record_within_exact_limit(
            &sbas,
            &sbas_inside,
            360.0
        ));
        assert!(super::sbas_record_within_exact_limit(
            &sbas,
            &sbas_limit,
            360.0
        ));
        assert!(!super::sbas_record_within_exact_limit(
            &sbas, &sbas_past, 360.0
        ));
    }

    #[test]
    fn exact_issue_selection_preserves_beidou_iod_modulo_and_full_issue() {
        let mut record = gps_selection_record(172_799.0, 0x1_2345);
        record.satellite_id = GnssSatelliteId::new(GnssSystem::BeiDou, 1).unwrap();
        record.message = NavMessage::BeidouD1;
        record.issue_of_data = Some(BroadcastIssue {
            issue: 0x1_2345,
            message: NavMessage::BeidouD1,
        });
        record.toe = GnssWeekTow::new(TimeScale::Bdt, 2111, 172_799.0).unwrap();
        record.toc = record.toe;

        assert_eq!(super::beidou_ssr_iod(&record), Some(239));
        let query = exact_week_tow_epoch(record.toe).unwrap().query();
        let store = BroadcastStore::new(vec![record]).expect("valid store");
        assert!(store
            .select_by_issue_at_epoch_query(
                GnssSatelliteId::new(GnssSystem::BeiDou, 1).unwrap(),
                BroadcastIssue {
                    issue: 0x1_2345,
                    message: NavMessage::BeidouD1,
                },
                NavMessage::BeidouD1,
                &query,
            )
            .is_some());
        assert!(store
            .select_by_issue_at_epoch_query(
                GnssSatelliteId::new(GnssSystem::BeiDou, 1).unwrap(),
                BroadcastIssue {
                    issue: 0x2345,
                    message: NavMessage::BeidouD1,
                },
                NavMessage::BeidouD1,
                &query,
            )
            .is_none());
        assert!(store
            .select_by_beidou_ssr_iod_at_epoch_query(
                GnssSatelliteId::new(GnssSystem::BeiDou, 1).unwrap(),
                239,
                NavMessage::BeidouD1,
                &query,
            )
            .is_some());
        assert!(store
            .select_by_beidou_ssr_iod_at_epoch_query(
                GnssSatelliteId::new(GnssSystem::BeiDou, 1).unwrap(),
                0x1_00ef,
                NavMessage::BeidouD1,
                &query,
            )
            .is_none());
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn beidou_exact_selection_matches_rtklib_across_bdt_offset() {
        use crate::constants::C_M_S;
        use crate::observables::ObservableEphemerisSource;
        use crate::spp::EphemerisSource;

        #[derive(serde::Deserialize)]
        struct Case {
            label: String,
            prn: u8,
            receive_gps_week: u32,
            receive_tow_s: f64,
            receive_offset_s_bits: String,
            selected_issue: u32,
            transmit_clock_bits: String,
            position_bits: [String; 3],
            velocity_bits: [String; 3],
            clock_bits: String,
        }

        #[derive(serde::Deserialize)]
        struct Fixture {
            bdt_week: u32,
            pseudorange_m: f64,
            toe_sow_bdt: [f64; 2],
            cases: Vec<Case>,
        }

        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../tests/fixtures/rtk/rtklib_ephpos_beidou_bdt_midpoint_selection.json"
        ))
        .unwrap();
        let bits = |hex: &str| u64::from_str_radix(hex, 16).unwrap();

        let make_bds = |prn: u8, toe_sow: f64, issue: u32, m0: f64, af0: f64, af1: f64| {
            let message = if prn <= 5 {
                NavMessage::BeidouD2
            } else {
                NavMessage::BeidouD1
            };
            let toe = GnssWeekTow::new(TimeScale::Bdt, fixture.bdt_week, toe_sow).unwrap();
            let mut rec = gps_selection_record(toe_sow, issue);
            rec.satellite_id = GnssSatelliteId::new(GnssSystem::BeiDou, prn).unwrap();
            rec.message = message;
            rec.issue_of_data = Some(BroadcastIssue { issue, message });
            rec.week = fixture.bdt_week;
            rec.toe = toe;
            rec.toc = toe;
            rec.elements.sqrt_a = if prn == 1 { 6493.0 } else { 5282.6 };
            rec.elements.e = 0.002;
            rec.elements.i0 = if prn == 1 { 0.03 } else { 0.96 };
            rec.elements.m0 = m0;
            rec.elements.omega0 = 1.1;
            rec.elements.omega = 0.5;
            rec.clock.af0 = af0;
            rec.clock.af1 = af1;
            rec
        };

        let store = BroadcastStore::new(vec![
            make_bds(11, fixture.toe_sow_bdt[0], 1, 0.25, 1.0e-4, 2.0e-12),
            make_bds(11, fixture.toe_sow_bdt[1], 2, 0.85, -3.0e-4, -1.0e-12),
            make_bds(1, fixture.toe_sow_bdt[0], 1, 0.15, 2.5e-4, 1.5e-12),
            make_bds(1, fixture.toe_sow_bdt[1], 2, 0.55, -1.5e-4, -2.5e-12),
        ])
        .unwrap();

        let rtklib_query = |epoch: super::RtklibEpoch| {
            let (whole, fraction) = epoch.parts();
            ExactEpoch::new(whole, 0)
                .unwrap()
                .query()
                .checked_add_binary_seconds(fraction)
                .unwrap()
        };

        assert_eq!(fixture.cases.len(), 6);
        for case in &fixture.cases {
            let sat = GnssSatelliteId::new(GnssSystem::BeiDou, case.prn).unwrap();
            let offset_s = f64::from_bits(bits(&case.receive_offset_s_bits));
            let base = super::rtklib_week_tow_epoch(
                GnssWeekTow::new(TimeScale::Gpst, case.receive_gps_week, case.receive_tow_s)
                    .unwrap(),
            )
            .unwrap();
            let receive = base.checked_add_seconds(offset_s).unwrap();
            let selection = rtklib_query(receive);

            let selected = store
                .select_record_at_epoch_query(sat, &selection)
                .expect("expected record");
            assert_eq!(
                selected.issue_of_data.unwrap().issue,
                case.selected_issue,
                "{}: wrong record selected",
                case.label
            );

            let clock_epoch = receive
                .checked_add_seconds(-fixture.pseudorange_m / C_M_S)
                .unwrap();
            let transmit_clk = EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
                &store,
                sat,
                &rtklib_query(clock_epoch),
                &selection,
            )
            .unwrap()
            .unwrap()
            .value;
            assert_eq!(
                transmit_clk.to_bits(),
                bits(&case.transmit_clock_bits),
                "{}: transmit clock",
                case.label
            );

            let tx = rtklib_query(clock_epoch.checked_add_seconds(-transmit_clk).unwrap());
            let (position, clock_s, _) =
                EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
                    &store, sat, &tx, &selection,
                )
                .unwrap()
                .unwrap()
                .value;
            let (whole, fraction) = receive.parts();
            let selection_j2000_s = whole as f64 + fraction;
            let velocity = ObservableEphemerisSource::velocity_selected_at_epoch_query(
                &store,
                sat,
                &tx,
                selection_j2000_s,
            )
            .unwrap();
            // For the 20 ns sub-ULP offset, scalar selection_j2000_s collapses to
            // the midpoint; record_velocity_at_query takes the exact selection epoch.
            let velocity = if offset_s != 0.0 {
                store
                    .record_velocity_at_query(sat, None, &tx, &selection)
                    .unwrap()
            } else {
                velocity
            };
            assert_eq!(
                position.map(f64::to_bits),
                case.position_bits.each_ref().map(|hex| bits(hex)),
                "{}: position",
                case.label
            );
            assert_eq!(
                velocity.map(f64::to_bits),
                case.velocity_bits.each_ref().map(|hex| bits(hex)),
                "{}: velocity",
                case.label
            );
            assert_eq!(
                clock_s.to_bits(),
                bits(&case.clock_bits),
                "{}: clock",
                case.label
            );
        }
    }

    #[test]
    fn binary_selection_epoch_keeps_the_input_f64_value() {
        let binary_epoch = 1_000_000_000.1_f64;
        let reference = ExactEpoch::new(1_000_000_000, 0)
            .expect("reference epoch")
            .query();
        let exact_binary = exact_selection_epoch(binary_epoch).expect("finite binary epoch");
        let decimal = ExactEpoch::from_j2000_seconds(binary_epoch)
            .expect("finite decimal epoch")
            .query();
        let binary_delta = exact_binary.seconds_since_query(&reference);
        let decimal_delta = decimal.seconds_since_query(&reference);
        assert_eq!(
            binary_delta.to_bits(),
            (binary_epoch - 1_000_000_000.0).to_bits()
        );
        assert_ne!(binary_delta.to_bits(), decimal_delta.to_bits());
    }

    /// The order of the RTKLIB solve, and that of the default policy.
    #[test]
    fn the_rtklib_order_of_a_2_10_file_takes_the_stated_frame_times() {
        let store = BroadcastStore::from_nav(&super::super::version_tests::geo_file_at_midnight([
            86_300.0, 130.0,
        ]))
        .unwrap();
        assert_eq!(store.rtklib_sbas_selection, [1, 0]);
        assert_eq!(store.nearest_sbas_selection, [1, 0]);
        assert_eq!(store.sbas_selection, [0, 1]);
    }

    #[test]
    fn sbas_non_adjacent_unknown_frame_time_duplicate_is_dropped() {
        let base = SbasRecord {
            satellite_id: GnssSatelliteId::new(GnssSystem::Sbas, 20).unwrap(),
            epoch: NavEpoch {
                year: 2020,
                month: 6,
                day: 25,
                hour: 0,
                minute: 1,
                second: 36.0,
            },
            pos_m: [40_630_930.8, -11_264_806.4, 20_000.0],
            vel_m_s: [1.2, -2.4, 0.1],
            acc_m_s2: [1.0e-4, 0.0, 0.0],
            af0_s: 1.0e-8,
            af1_s_s: 0.0,
            message_frame_time_s: Some(0.9999e9),
            health: 0.0,
            ura_m: Some(4.0),
            iodn: Some(22.0),
        };
        let mut other = base;
        other.satellite_id = GnssSatelliteId::new(GnssSystem::Sbas, 21).unwrap();
        other.message_frame_time_s = Some(345_600.0);
        let mut known = base;
        known.af0_s = 2.0e-8;
        known.message_frame_time_s = Some(345_696.0);

        let records = [base, other, known];
        assert_eq!(super::sbas_selection_order(&records), vec![1, 2]);
        assert_eq!(
            super::rtklib_nav_order(records.iter().map(super::rtklib_seph_key)),
            vec![1, 2]
        );
    }
}
