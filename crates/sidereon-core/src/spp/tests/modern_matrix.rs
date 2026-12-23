use std::collections::BTreeMap;
use std::sync::Arc;

use crate::astro::time::model::GnssWeekTow;
use crate::astro::time::{
    j2000_seconds, ExactEpoch, ExactEpochQuery, RtklibEpoch, TimeScale, Validated,
};
use crate::broadcast::{ClockPolynomial, KeplerianElements};
use crate::constants::{C_M_S, F_L1_HZ, GPST_MINUS_BDT_S, OMEGA_E_DOT_RAD_S};
use crate::dgnss::{
    pseudorange_corrections, solve_position as dgnss_solve_position, CodeObservation, DgnssError,
};
use crate::estimation::recipe::{FrameRecipe, RangeRecipe, SagnacRecipe, StrategyId, Technique};
use crate::estimation::strategies::{
    estimate, EstimateError, EstimateInput, EstimateOptions, EstimateOutput,
};
use crate::fusion::tight::ObservableClockSource;
use crate::has::{
    HasClockBlock, HasClockCorrection, HasClockSystem, HasGnssMask, HasMaskBlock, HasMt1Header,
    HasMt1Message, HasOrbitBlock, HasOrbitCorrection,
};
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
use crate::positioning::{solve_rtklib, RinexSppSource, RtklibSppError, RtklibSppOptions};
use crate::quality::{fde_spp, FdeError, FdeSppError, FdeSppOptions};
use crate::rinex_nav::{
    BeidouCnavFields, BeidouSatelliteType, BeidouSppSignal, BroadcastGroupDelays, BroadcastRecord,
    BroadcastStore, ModernBroadcastRecord, ModernNavMessage, ModernNavParameters, NavEpoch,
    NavMessage, NavMessagePreference, NavicL1Fields, StatedNavFields,
};
use crate::rtcm::{SsrClockRecord, SsrHeader, SsrKind, SsrMessage, SsrOrbitRecord};
use crate::sbas::{
    SbasCorrectedEphemeris, SbasCorrectedEphemerisOwned, SbasCorrectionStore, SbasDoNotUse,
    SbasFastCorrections, SbasMessage, SbasPrnMask, SbasSolveMode, SpareBits,
};
use crate::scenario::{
    DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind, SourceTranscript,
};
use crate::spp::{
    solve, solve_trust_region_with_doppler_velocity, solve_with_doppler_velocity,
    solve_with_placement_pseudoranges, solve_with_policy, solve_with_solver, ClockRelativity,
    Corrections, DopplerObservation, EphemerisSource, Observation, PositionClock,
    PositionClockGroupDelay, PositionOptionalClock, PseudorangeCode, ReceiverSolution,
    RobustConfig, SolveInputs, SolvePolicy, SolvePolicyError, SolverRecipe, SppError,
    SppInputErrorKind, SppModelRecipe, SppPlacementOptions, TransmitStateMemo, Ut1Tracked,
};
use crate::ssr::{
    MissingCorrectionAction, SsrCorrectedEphemeris, SsrCorrectedEphemerisOwned,
    SsrCorrectionSource, SsrCorrectionStore, SsrFallbackPolicy, SsrStateUnavailable,
};
use crate::static_positioning::{
    solve_static, solve_static_without_influence, StaticEpoch, StaticSolution, StaticSolveError,
    StaticSolveOptions,
};

const ALL_BEIDOU_SIGNALS: [BeidouSppSignal; 9] = [
    BeidouSppSignal::B1i,
    BeidouSppSignal::B2i,
    BeidouSppSignal::B3i,
    BeidouSppSignal::B1c,
    BeidouSppSignal::B1cData,
    BeidouSppSignal::B1cPilot,
    BeidouSppSignal::B2aData,
    BeidouSppSignal::B2aPilot,
    BeidouSppSignal::B2bI,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RecordKind {
    D1,
    Cnv1,
    Cnv2,
    Cnv3,
    Lnav,
    L1nv,
    L1nvNoRsf,
    L1nvNoTgd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreKind {
    D1Only,
    D1PlusCnv1,
    D1PlusCnv2,
    D1PlusCnv3,
    Cnv1PlusCnv2,
    Cnv1Only,
    LnavPlusL1nv,
    L1nvOnly,
    L1nvWithoutRsf,
    L1nvWithoutTgd,
}

impl StoreKind {
    const ALL: [Self; 10] = [
        Self::D1Only,
        Self::D1PlusCnv1,
        Self::D1PlusCnv2,
        Self::D1PlusCnv3,
        Self::Cnv1PlusCnv2,
        Self::Cnv1Only,
        Self::LnavPlusL1nv,
        Self::L1nvOnly,
        Self::L1nvWithoutRsf,
        Self::L1nvWithoutTgd,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::D1Only => "D1 only",
            Self::D1PlusCnv1 => "D1 + CNV1",
            Self::D1PlusCnv2 => "D1 + CNV2",
            Self::D1PlusCnv3 => "D1 + CNV3",
            Self::Cnv1PlusCnv2 => "CNV1 + CNV2",
            Self::Cnv1Only => "CNV1 only",
            Self::LnavPlusL1nv => "LNAV + L1NV",
            Self::L1nvOnly => "L1NV only",
            Self::L1nvWithoutRsf => "L1NV without RSF",
            Self::L1nvWithoutTgd => "L1NV without TGD",
        }
    }

    const fn system(self) -> GnssSystem {
        match self {
            Self::D1Only
            | Self::D1PlusCnv1
            | Self::D1PlusCnv2
            | Self::D1PlusCnv3
            | Self::Cnv1PlusCnv2
            | Self::Cnv1Only => GnssSystem::BeiDou,
            Self::LnavPlusL1nv | Self::L1nvOnly | Self::L1nvWithoutRsf | Self::L1nvWithoutTgd => {
                GnssSystem::Navic
            }
        }
    }

    const fn has_modern(self) -> bool {
        !matches!(self, Self::D1Only)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpectedOutcome {
    Record(RecordKind),
    MissingGroupDelay,
    NoEphemeris,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SourceKind {
    Broadcast,
    SsrFallback,
    SbasMixed,
    WrapperDefaults,
}

impl SourceKind {
    const ALL: [Self; 4] = [
        Self::Broadcast,
        Self::SsrFallback,
        Self::SbasMixed,
        Self::WrapperDefaults,
    ];

    const fn code_aware(self) -> bool {
        !matches!(self, Self::WrapperDefaults)
    }

    const fn native_placement(self) -> bool {
        matches!(self, Self::Broadcast)
    }
}

/// Wrapper forwarding only the public 4.6.0 `EphemerisSource` and
/// `ObservableEphemerisSource` methods so it inherits every default code-aware
/// method.
struct WrapperDefaults<'a, S: ?Sized>(&'a S);

impl<S: EphemerisSource + ?Sized> EphemerisSource for WrapperDefaults<'_, S> {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.0.position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<Option<Validated<PositionClock>>> {
        self.0.try_position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        EphemerisSource::single_frequency_group_delay_s(self.0, sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
        code: PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.0
            .beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s)
    }

    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.0.beidou_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        )
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.0.beidou_spp_carrier_hz()
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        EphemerisSource::clock_relativity_s(self.0, sat, t_j2000_s)
    }

    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        self.0
            .clock_relativity_for_state_s(sat, t_j2000_s, position_m)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        self.0
            .clock_relativity_for_state_at_epoch_query(sat, epoch, position_m)
    }

    fn ssr_correction_source(&self) -> Option<&dyn SsrCorrectionSource> {
        self.0.ssr_correction_source()
    }

    fn query_time_scale(&self) -> Option<TimeScale> {
        self.0.query_time_scale()
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<PositionClockGroupDelay> {
        self.0.position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<Option<Validated<PositionClockGroupDelay>>> {
        self.0
            .try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<Validated<PositionClockGroupDelay>>> {
        self.0
            .try_position_clock_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<Validated<PositionClockGroupDelay>>> {
        self.0
            .try_position_clock_group_delay_selected_at_exact_epoch(sat, epoch, selection_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> crate::Result<Option<Validated<PositionClockGroupDelay>>> {
        self.0
            .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)
    }

    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<Validated<PositionOptionalClock>>> {
        self.0
            .try_position_optional_clock_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<Validated<f64>>> {
        self.0
            .try_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<Validated<f64>>> {
        self.0
            .try_transmit_epoch_clock_at_exact_epoch(sat, epoch, selection_j2000_s)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> crate::Result<Option<Validated<f64>>> {
        self.0
            .try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch)
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        EphemerisSource::ephemeris_variance_m2(self.0, sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.0
            .ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch)
    }
}

impl<S: ObservableEphemerisSource + ?Sized> ObservableEphemerisSource for WrapperDefaults<'_, S> {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        self.0.observable_state_at_j2000_s(sat, t_j2000_s)
    }

    fn try_observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Validated<ObservableState>, ObservablesError> {
        self.0.try_observable_state_at_j2000_s(sat, t_j2000_s)
    }

    fn ssr_corrections(&self) -> Option<&dyn SsrCorrectionSource> {
        self.0.ssr_corrections()
    }

    fn clock_includes_relativity(&self) -> bool {
        self.0.clock_includes_relativity()
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        ObservableEphemerisSource::single_frequency_group_delay_s(self.0, sat, t_j2000_s)
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        ObservableEphemerisSource::clock_relativity_s(self.0, sat, t_j2000_s)
    }

    fn observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<(ObservableState, Option<f64>), ObservablesError> {
        self.0
            .observable_state_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn try_observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Validated<(ObservableState, Option<f64>)>, ObservablesError> {
        self.0
            .try_observable_state_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn try_observable_state_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Validated<(ObservableState, Option<f64>)>, ObservablesError> {
        self.0.try_observable_state_group_delay_selected_at_j2000_s(
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn try_observable_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Validated<Option<f64>>, ObservablesError> {
        self.0
            .try_observable_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.0.velocity_at_j2000_s(sat, t_j2000_s)
    }

    fn velocity_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.0
            .velocity_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Result<[f64; 3], ObservablesError> {
        self.0
            .velocity_selected_at_epoch_query(sat, epoch, selection_j2000_s)
    }
}

fn signal_rank(signal: BeidouSppSignal) -> u8 {
    match signal {
        BeidouSppSignal::B1i => 0,
        BeidouSppSignal::B2i => 1,
        BeidouSppSignal::B3i => 2,
        BeidouSppSignal::B1c => 3,
        BeidouSppSignal::B1cData => 4,
        BeidouSppSignal::B1cPilot => 5,
        BeidouSppSignal::B2aData => 6,
        BeidouSppSignal::B2aPilot => 7,
        BeidouSppSignal::B2bI => 8,
    }
}

fn effective_signal_key(
    sys: GnssSystem,
    rec_opt: Option<RecordKind>,
    signals: (BeidouSppSignal, BeidouSppSignal),
    is_if: bool,
) -> Option<(u8, Option<u8>)> {
    if sys != GnssSystem::BeiDou || rec_opt.is_none() {
        return None;
    }
    Some((
        signal_rank(signals.0),
        is_if.then_some(signal_rank(signals.1)),
    ))
}

fn record_supports_signal(record: RecordKind, signal: BeidouSppSignal) -> bool {
    use BeidouSppSignal as S;
    match record {
        RecordKind::D1 => matches!(signal, S::B1i | S::B2i | S::B3i | S::B1c),
        RecordKind::Cnv1 => matches!(signal, S::B3i | S::B1cPilot | S::B1cData | S::B2aPilot),
        RecordKind::Cnv2 => matches!(signal, S::B3i | S::B1cPilot | S::B2aPilot | S::B2aData),
        RecordKind::Cnv3 => matches!(signal, S::B3i | S::B2bI),
        RecordKind::Lnav | RecordKind::L1nv | RecordKind::L1nvNoRsf | RecordKind::L1nvNoTgd => {
            false
        }
    }
}

fn record_supports_code(
    record: RecordKind,
    signals: (BeidouSppSignal, BeidouSppSignal),
    code: PseudorangeCode,
) -> bool {
    match record {
        RecordKind::D1 | RecordKind::Cnv1 | RecordKind::Cnv2 | RecordKind::Cnv3 => match code {
            PseudorangeCode::SingleFrequency => record_supports_signal(record, signals.0),
            PseudorangeCode::IonosphereFree => {
                record_supports_signal(record, signals.0)
                    && record_supports_signal(record, signals.1)
            }
        },
        RecordKind::Lnav | RecordKind::L1nv => true,
        RecordKind::L1nvNoRsf => false,
        RecordKind::L1nvNoTgd => matches!(code, PseudorangeCode::IonosphereFree),
    }
}

fn selected_record_kind(
    store: StoreKind,
    signals: (BeidouSppSignal, BeidouSppSignal),
    code: PseudorangeCode,
    pref: NavMessagePreference,
    honor_pref: bool,
    code_aware: bool,
) -> Option<RecordKind> {
    if !code_aware {
        return selected_record_kind(
            store,
            signals,
            PseudorangeCode::SingleFrequency,
            pref,
            honor_pref,
            true,
        );
    }

    let prefer_modern = honor_pref && pref == NavMessagePreference::PreferModern;
    let requested_cnav = store.system() == GnssSystem::BeiDou
        && match code {
            PseudorangeCode::SingleFrequency => signals.0.requires_cnav(),
            PseudorangeCode::IonosphereFree => {
                signals.0.requires_cnav() || signals.1.requires_cnav()
            }
        };
    let modern_participates = match store.system() {
        GnssSystem::BeiDou => prefer_modern || requested_cnav,
        GnssSystem::Navic => prefer_modern,
        _ => false,
    };

    let modern_candidates: &[RecordKind] = match store {
        StoreKind::D1Only => &[],
        StoreKind::D1PlusCnv1 | StoreKind::Cnv1Only => &[RecordKind::Cnv1],
        StoreKind::D1PlusCnv2 => &[RecordKind::Cnv2],
        StoreKind::D1PlusCnv3 => &[RecordKind::Cnv3],
        StoreKind::Cnv1PlusCnv2 => &[RecordKind::Cnv1, RecordKind::Cnv2],
        StoreKind::LnavPlusL1nv | StoreKind::L1nvOnly => &[RecordKind::L1nv],
        StoreKind::L1nvWithoutRsf => &[RecordKind::L1nvNoRsf],
        StoreKind::L1nvWithoutTgd => &[RecordKind::L1nvNoTgd],
    };
    let legacy_candidate: Option<RecordKind> = match store {
        StoreKind::D1Only
        | StoreKind::D1PlusCnv1
        | StoreKind::D1PlusCnv2
        | StoreKind::D1PlusCnv3 => Some(RecordKind::D1),
        StoreKind::LnavPlusL1nv => Some(RecordKind::Lnav),
        StoreKind::Cnv1PlusCnv2
        | StoreKind::Cnv1Only
        | StoreKind::L1nvOnly
        | StoreKind::L1nvWithoutRsf
        | StoreKind::L1nvWithoutTgd => None,
    };

    if modern_participates && !modern_candidates.is_empty() {
        modern_candidates
            .iter()
            .copied()
            .find(|&r| record_supports_code(r, signals, code))
            .or_else(|| modern_candidates.first().copied())
    } else {
        legacy_candidate
    }
}

fn expected_outcome(
    store: StoreKind,
    signals: (BeidouSppSignal, BeidouSppSignal),
    code: PseudorangeCode,
    pref: NavMessagePreference,
    honor_pref: bool,
    code_aware: bool,
) -> ExpectedOutcome {
    if !code_aware {
        let sf = expected_outcome(
            store,
            signals,
            PseudorangeCode::SingleFrequency,
            pref,
            honor_pref,
            true,
        );
        return match sf {
            ExpectedOutcome::Record(r) => {
                if record_supports_code(r, signals, code) {
                    ExpectedOutcome::Record(r)
                } else {
                    ExpectedOutcome::MissingGroupDelay
                }
            }
            other => other,
        };
    }

    match selected_record_kind(store, signals, code, pref, honor_pref, true) {
        None => ExpectedOutcome::NoEphemeris,
        Some(record) => {
            if record_supports_code(record, signals, code) {
                ExpectedOutcome::Record(record)
            } else {
                ExpectedOutcome::MissingGroupDelay
            }
        }
    }
}

fn kepler(sqrt_a: f64, e: f64, i0: f64, omega0: f64, m0: f64, toe_sow: f64) -> KeplerianElements {
    KeplerianElements {
        sqrt_a,
        e,
        i0,
        omega0,
        omega: 0.0,
        m0,
        delta_n: 0.0,
        idot: 0.0,
        omega_dot: 0.0,
        cuc: 0.0,
        cus: 0.0,
        crc: 0.0,
        crs: 0.0,
        cic: 0.0,
        cis: 0.0,
        toe_sow,
    }
}

struct FixtureData {
    t_rx_j2000_s: f64,
    rx_true: [f64; 3],
    rx_vel_true: [f64; 3],
    rx_drift_true: f64,
    gps_records: Vec<BroadcastRecord>,
    bds_sats: [GnssSatelliteId; 2],
    navic_sats: [GnssSatelliteId; 2],
    d1: [BroadcastRecord; 2],
    cnv1: [ModernBroadcastRecord; 2],
    cnv2: [ModernBroadcastRecord; 2],
    cnv3: [ModernBroadcastRecord; 2],
    lnav: [BroadcastRecord; 2],
    l1nv: [ModernBroadcastRecord; 2],
    l1nv_no_rsf: [ModernBroadcastRecord; 2],
    l1nv_no_tgd: [ModernBroadcastRecord; 2],
}

impl FixtureData {
    fn build() -> Self {
        let t_rx_j2000_s = j2000_seconds(2026, 1, 4, 0, 15, 0.0);
        let gps_week = 2400_u32;
        let bdt_week = 1044_u32;
        let rx_true = [0.0, 6_378_137.0, 0.0];
        let rx_vel_true = [12.5, -8.3, 6.1];
        let rx_drift_true = 1.5e-9;

        let gps_toc = GnssWeekTow::new(TimeScale::Gpst, gps_week, 0.0).unwrap();
        let gps_sqrt_a = 26_560_000.0_f64.sqrt();
        let half_pi = core::f64::consts::FRAC_PI_2;
        let gps_specs = [
            (1_u8, 0.00_f64, 0.55_f64, 1.0e-5_f64, 3.0e-9_f64),
            (2, 0.45, 0.20, -2.0e-5, 4.0e-9),
            (3, -0.45, 0.20, 3.0e-5, -2.0e-9),
            (4, 0.35, -0.45, -1.5e-5, 5.0e-9),
            (5, -0.35, -0.45, 2.5e-5, -3.5e-9),
        ];
        let gps_records: Vec<_> = gps_specs
            .into_iter()
            .map(|(prn, dlon, u, af0, tgd)| BroadcastRecord {
                satellite_id: GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap(),
                message: NavMessage::GpsLnav,
                toc: gps_toc,
                toe: gps_toc,
                week: gps_week,
                elements: kepler(gps_sqrt_a, 0.001, 0.96, half_pi + dlon, u, 0.0),
                clock: ClockPolynomial {
                    af0,
                    af1: 1.0e-12,
                    af2: 0.0,
                    toc_sow: 0.0,
                },
                sv_health: 0.0,
                sv_accuracy_m: Some(2.4),
                fit_interval_s: None,
                group_delays: BroadcastGroupDelays::gps_lnav(tgd),
                issue_of_data: None,
                cnav: None,
                stated: StatedNavFields::default(),
            })
            .collect();

        let bds_sats = [
            GnssSatelliteId::new(GnssSystem::BeiDou, 19).unwrap(),
            GnssSatelliteId::new(GnssSystem::BeiDou, 20).unwrap(),
        ];
        let bds_sqrt_a = BeidouSatelliteType::Meo.reference_axis_m().sqrt();
        let bdt_toc_0 = GnssWeekTow::new(TimeScale::Bdt, bdt_week, 0.0).unwrap();
        let bdt_toc_600 = GnssWeekTow::new(TimeScale::Bdt, bdt_week, 600.0).unwrap();
        let bdt_toc_900 = GnssWeekTow::new(TimeScale::Bdt, bdt_week, 900.0).unwrap();
        let epoch_0 = NavEpoch {
            year: 2026,
            month: 1,
            day: 4,
            hour: 0,
            minute: 0,
            second: 0.0,
        };
        let epoch_600 = NavEpoch {
            minute: 10,
            ..epoch_0
        };
        let epoch_900 = NavEpoch {
            minute: 15,
            ..epoch_0
        };

        let bds_base = [(0.18_f64, 0.30_f64, 1.0_f64), (-0.22, -0.25, -1.0)];

        let d1 = core::array::from_fn(|idx| {
            let (dlon, u, sign) = bds_base[idx];
            BroadcastRecord {
                satellite_id: bds_sats[idx],
                message: NavMessage::BeidouD1,
                toc: bdt_toc_0,
                toe: bdt_toc_0,
                week: bdt_week,
                elements: kepler(bds_sqrt_a, 0.001, 0.96, half_pi + dlon, u, 0.0),
                clock: ClockPolynomial {
                    af0: sign * (1.1e-4 + 0.2e-4 * idx as f64),
                    af1: sign * 1.0e-12,
                    af2: 0.0,
                    toc_sow: 0.0,
                },
                sv_health: 0.0,
                sv_accuracy_m: Some(2.4),
                fit_interval_s: None,
                group_delays: BroadcastGroupDelays::beidou(
                    11.0e-9 + 3.0e-9 * idx as f64,
                    -17.0e-9 - 2.0e-9 * idx as f64,
                ),
                issue_of_data: None,
                cnav: None,
                stated: StatedNavFields::default(),
            }
        });

        let cnv1 = core::array::from_fn(|idx| {
            let (dlon, u, sign) = bds_base[idx];
            let mut fields = BeidouCnavFields::new();
            fields.satellite_type = Some(BeidouSatelliteType::Meo);
            fields.sismai = Some(0);
            fields.integrity = Some(0);
            fields.tgd_b1cp_s = Some(13.0e-9 + 3.0e-9 * idx as f64);
            fields.isc_b1cd_s = Some(-3.0e-9 - 1.0e-9 * idx as f64);
            fields.tgd_b2ap_s = Some(19.0e-9 + 2.0e-9 * idx as f64);
            fields.iode = Some(11 + idx as u8);
            fields.iodc = Some(11 + idx as u16);
            let mut rec = ModernBroadcastRecord::new(
                bds_sats[idx],
                ModernNavMessage::BeidouCnav1,
                epoch_900,
                bdt_toc_900,
                bdt_toc_900,
                kepler(
                    bds_sqrt_a,
                    0.002,
                    0.96,
                    half_pi + dlon + OMEGA_E_DOT_RAD_S * 900.0 + sign * 0.020,
                    u + sign * 0.035,
                    900.0,
                ),
                ClockPolynomial {
                    af0: sign * (2.2e-4 + 0.5e-4 * idx as f64),
                    af1: sign * 2.0e-12,
                    af2: 0.0,
                    toc_sow: 900.0,
                },
                ModernNavParameters::Beidou(fields),
            )
            .unwrap();
            rec.adot_m_s = Some(sign * 1.5e-3);
            rec.delta_n_dot_rad_s2 = Some(sign * 2.0e-14);
            rec.health = Some(0);
            rec
        });

        let cnv2 = core::array::from_fn(|idx| {
            let (dlon, u, sign) = bds_base[idx];
            let mut fields = BeidouCnavFields::new();
            fields.satellite_type = Some(BeidouSatelliteType::Meo);
            fields.sismai = Some(0);
            fields.integrity = Some(0);
            fields.tgd_b1cp_s = Some(23.0e-9 + 3.0e-9 * idx as f64);
            fields.tgd_b2ap_s = Some(29.0e-9 + 4.0e-9 * idx as f64);
            fields.isc_b2ad_s = Some(-5.0e-9 - 2.0e-9 * idx as f64);
            fields.iode = Some(21 + idx as u8);
            fields.iodc = Some(21 + idx as u16);
            let mut rec = ModernBroadcastRecord::new(
                bds_sats[idx],
                ModernNavMessage::BeidouCnav2,
                epoch_0,
                bdt_toc_0,
                bdt_toc_0,
                kepler(
                    bds_sqrt_a,
                    0.003,
                    0.96,
                    half_pi + dlon - sign * 0.015,
                    u + sign * 0.050,
                    0.0,
                ),
                ClockPolynomial {
                    af0: sign * (3.3e-4 + 0.6e-4 * idx as f64),
                    af1: sign * 3.0e-12,
                    af2: 0.0,
                    toc_sow: 0.0,
                },
                ModernNavParameters::Beidou(fields),
            )
            .unwrap();
            rec.adot_m_s = Some(-sign * 2.5e-3);
            rec.delta_n_dot_rad_s2 = Some(-sign * 3.0e-14);
            rec.health = Some(0);
            rec
        });

        let cnv3 = core::array::from_fn(|idx| {
            let (dlon, u, sign) = bds_base[idx];
            let mut fields = BeidouCnavFields::new();
            fields.satellite_type = Some(BeidouSatelliteType::Meo);
            fields.sismai = Some(0);
            fields.integrity = Some(0);
            fields.tgd_b2bi_s = Some(31.0e-9 + 6.0e-9 * idx as f64);
            let mut rec = ModernBroadcastRecord::new(
                bds_sats[idx],
                ModernNavMessage::BeidouCnav3,
                epoch_600,
                bdt_toc_600,
                bdt_toc_600,
                kepler(
                    bds_sqrt_a,
                    0.004,
                    0.96,
                    half_pi + dlon + OMEGA_E_DOT_RAD_S * 600.0 + sign * 0.035,
                    u - sign * 0.040,
                    600.0,
                ),
                ClockPolynomial {
                    af0: sign * (4.4e-4 + 0.7e-4 * idx as f64),
                    af1: sign * 4.0e-12,
                    af2: 0.0,
                    toc_sow: 600.0,
                },
                ModernNavParameters::Beidou(fields),
            )
            .unwrap();
            rec.adot_m_s = Some(sign * 3.5e-3);
            rec.delta_n_dot_rad_s2 = Some(sign * 4.0e-14);
            rec.health = Some(0);
            rec
        });

        let navic_sats = [
            GnssSatelliteId::new(GnssSystem::Navic, 10).unwrap(),
            GnssSatelliteId::new(GnssSystem::Navic, 11).unwrap(),
        ];
        let navic_sqrt_a = 42_164_200.0_f64.sqrt();
        let navic_base = [(0.15_f64, 0.35_f64, 1.0_f64), (-0.20, -0.30, -1.0)];

        let lnav = core::array::from_fn(|idx| {
            let (dlon, u, sign) = navic_base[idx];
            BroadcastRecord {
                satellite_id: navic_sats[idx],
                message: NavMessage::NavicLnav,
                toc: gps_toc,
                toe: gps_toc,
                week: gps_week,
                elements: kepler(navic_sqrt_a, 0.001, 0.50, half_pi + dlon, u, 0.0),
                clock: ClockPolynomial {
                    af0: sign * (1.5e-4 + 0.2e-4 * idx as f64),
                    af1: sign * 1.1e-12,
                    af2: 0.0,
                    toc_sow: 0.0,
                },
                sv_health: 0.0,
                sv_accuracy_m: Some(2.4),
                fit_interval_s: None,
                group_delays: BroadcastGroupDelays::gps_lnav(7.0e-9 + 2.0e-9 * idx as f64),
                issue_of_data: None,
                cnav: None,
                stated: StatedNavFields::default(),
            }
        });

        let build_l1nv = |idx: usize, rsf: Option<u8>, with_tgd: bool, af0_shift: f64| {
            let (dlon, u, sign) = navic_base[idx];
            let mut fields = NavicL1Fields::new();
            fields.iodec = Some(3 + idx as u8);
            fields.urai = Some(if idx == 0 { 3 } else { 5 });
            fields.rsf = rsf;
            if rsf == Some(1) {
                if with_tgd {
                    fields.tgd_s_l5_s = Some(-9.0e-9 - 3.0e-9 * idx as f64);
                }
                fields.isc_l1p_s_s = Some(6.0e-9 + 1.0e-9 * idx as f64);
                fields.isc_l1d_s_s = Some(5.0e-9 + 1.0e-9 * idx as f64);
            }
            let mut rec = ModernBroadcastRecord::new(
                navic_sats[idx],
                ModernNavMessage::NavicL1,
                epoch_0,
                gps_toc,
                gps_toc,
                kepler(
                    navic_sqrt_a,
                    0.002,
                    0.50,
                    half_pi + dlon + sign * 0.015,
                    u + sign * 0.025,
                    0.0,
                ),
                ClockPolynomial {
                    af0: sign * (2.8e-4 + af0_shift + 0.3e-4 * idx as f64),
                    af1: sign * 2.2e-12,
                    af2: 0.0,
                    toc_sow: 0.0,
                },
                ModernNavParameters::Navic(fields),
            )
            .unwrap();
            rec.adot_m_s = Some(sign * 2.0e-3);
            rec.delta_n_dot_rad_s2 = Some(sign * 1.5e-14);
            rec.health = Some(0);
            rec
        };

        let l1nv = core::array::from_fn(|idx| build_l1nv(idx, Some(1), true, 0.0));
        let l1nv_no_rsf = core::array::from_fn(|idx| build_l1nv(idx, None, false, 0.5e-4));
        let l1nv_no_tgd = core::array::from_fn(|idx| build_l1nv(idx, Some(1), false, 1.0e-4));

        Self {
            t_rx_j2000_s,
            rx_true,
            rx_vel_true,
            rx_drift_true,
            gps_records,
            bds_sats,
            navic_sats,
            d1,
            cnv1,
            cnv2,
            cnv3,
            lnav,
            l1nv,
            l1nv_no_rsf,
            l1nv_no_tgd,
        }
    }

    fn build_store(
        &self,
        kind: StoreKind,
        signals: (BeidouSppSignal, BeidouSppSignal),
        pref: NavMessagePreference,
    ) -> BroadcastStore {
        let mut legacy = self.gps_records.clone();
        let mut modern = Vec::new();
        match kind {
            StoreKind::D1Only => legacy.extend_from_slice(&self.d1),
            StoreKind::D1PlusCnv1 => {
                legacy.extend_from_slice(&self.d1);
                modern.extend_from_slice(&self.cnv1);
            }
            StoreKind::D1PlusCnv2 => {
                legacy.extend_from_slice(&self.d1);
                modern.extend_from_slice(&self.cnv2);
            }
            StoreKind::D1PlusCnv3 => {
                legacy.extend_from_slice(&self.d1);
                modern.extend_from_slice(&self.cnv3);
            }
            StoreKind::Cnv1PlusCnv2 => {
                modern.extend_from_slice(&self.cnv1);
                modern.extend_from_slice(&self.cnv2);
            }
            StoreKind::Cnv1Only => {
                modern.extend_from_slice(&self.cnv1);
            }
            StoreKind::LnavPlusL1nv => {
                legacy.extend_from_slice(&self.lnav);
                modern.extend_from_slice(&self.l1nv);
            }
            StoreKind::L1nvOnly => {
                modern.extend_from_slice(&self.l1nv);
            }
            StoreKind::L1nvWithoutRsf => {
                modern.extend_from_slice(&self.l1nv_no_rsf);
            }
            StoreKind::L1nvWithoutTgd => {
                modern.extend_from_slice(&self.l1nv_no_tgd);
            }
        }
        let mut store = BroadcastStore::new(legacy).unwrap();
        if !modern.is_empty() {
            store.extend_modern_records(modern).unwrap();
        }
        store.set_beidou_spp_signals(signals.0, signals.1).unwrap();
        store.set_message_preference(pref);
        store
    }

    fn build_stripped_store(
        &self,
        kind: StoreKind,
        signals: (BeidouSppSignal, BeidouSppSignal),
    ) -> BroadcastStore {
        let mut legacy = self.gps_records.clone();
        match kind {
            StoreKind::D1Only
            | StoreKind::D1PlusCnv1
            | StoreKind::D1PlusCnv2
            | StoreKind::D1PlusCnv3 => legacy.extend_from_slice(&self.d1),
            StoreKind::LnavPlusL1nv => legacy.extend_from_slice(&self.lnav),
            StoreKind::Cnv1PlusCnv2
            | StoreKind::Cnv1Only
            | StoreKind::L1nvOnly
            | StoreKind::L1nvWithoutRsf
            | StoreKind::L1nvWithoutTgd => {}
        }
        let mut store = BroadcastStore::new(legacy).unwrap();
        store.set_beidou_spp_signals(signals.0, signals.1).unwrap();
        store.set_message_preference(NavMessagePreference::PreferLegacy);
        store
    }

    fn build_single_record_store(
        &self,
        record: RecordKind,
        signals: (BeidouSppSignal, BeidouSppSignal),
    ) -> BroadcastStore {
        let mut legacy = self.gps_records.clone();
        let mut modern = Vec::new();
        let pref = match record {
            RecordKind::D1 => {
                legacy.extend_from_slice(&self.d1);
                NavMessagePreference::PreferLegacy
            }
            RecordKind::Cnv1 => {
                modern.extend_from_slice(&self.cnv1);
                NavMessagePreference::PreferModern
            }
            RecordKind::Cnv2 => {
                modern.extend_from_slice(&self.cnv2);
                NavMessagePreference::PreferModern
            }
            RecordKind::Cnv3 => {
                modern.extend_from_slice(&self.cnv3);
                NavMessagePreference::PreferModern
            }
            RecordKind::Lnav => {
                legacy.extend_from_slice(&self.lnav);
                NavMessagePreference::PreferLegacy
            }
            RecordKind::L1nv => {
                modern.extend_from_slice(&self.l1nv);
                NavMessagePreference::PreferModern
            }
            RecordKind::L1nvNoRsf => {
                modern.extend_from_slice(&self.l1nv_no_rsf);
                NavMessagePreference::PreferModern
            }
            RecordKind::L1nvNoTgd => {
                modern.extend_from_slice(&self.l1nv_no_tgd);
                NavMessagePreference::PreferModern
            }
        };
        let mut store = BroadcastStore::new(legacy).unwrap();
        if !modern.is_empty() {
            store.extend_modern_records(modern).unwrap();
        }
        store.set_beidou_spp_signals(signals.0, signals.1).unwrap();
        store.set_message_preference(pref);
        store
    }
}

#[derive(Clone, Debug)]
struct RecordFingerprint {
    tx_clock_s: f64,
    scalar_tx_clock_s: f64,
    position_m: [f64; 3],
    clock_s: f64,
    scalar_position_m: [f64; 3],
    scalar_clock_s: f64,
    variance_m2: f64,
    velocity_m_s: [f64; 3],
    scalar_velocity_m_s: [f64; 3],
    d1_nominal_tgd1_s: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn read_fingerprint(
    store: &BroadcastStore,
    sat: GnssSatelliteId,
    clock_epoch: &ExactEpochQuery,
    state_epoch: &ExactEpochQuery,
    selection_epoch: &ExactEpochQuery,
    t_rx_j2000_s: f64,
    code: PseudorangeCode,
    has_code_delay: bool,
) -> RecordFingerprint {
    let t_state = state_epoch.j2000_seconds();
    let t_clock = clock_epoch.j2000_seconds();
    let (tx_clock_s, scalar_tx_clock_s, position_m, clock_s, scalar_position_m, scalar_clock_s) =
        if has_code_delay {
            let tx_clock_s = store
                .try_transmit_epoch_clock_for_code_at_epoch_query(
                    sat,
                    clock_epoch,
                    selection_epoch,
                    code,
                )
                .unwrap()
                .unwrap()
                .value;
            let scalar_tx_clock_s = if code == PseudorangeCode::SingleFrequency {
                EphemerisSource::try_transmit_epoch_clock_s(store, sat, t_clock, t_rx_j2000_s)
                    .unwrap()
                    .unwrap()
                    .value
            } else {
                tx_clock_s
            };
            let (position_m, clock_s, _) = store
                .try_position_clock_code_delay_selected_at_epoch_query(
                    sat,
                    state_epoch,
                    selection_epoch,
                    code,
                )
                .unwrap()
                .unwrap()
                .value;
            let (scalar_position_m, scalar_clock_s, _) = store
                .try_position_clock_code_delay_at_j2000_s(sat, t_state, code)
                .unwrap()
                .unwrap()
                .value;
            (
                tx_clock_s,
                scalar_tx_clock_s,
                position_m,
                clock_s,
                scalar_position_m,
                scalar_clock_s,
            )
        } else {
            let (scalar_position_m, scalar_clock_s) =
                store.position_clock_at_j2000_s(sat, t_state).unwrap();
            let tx_clock_s = store
                .transmit_epoch_clock_s(sat, t_clock, t_rx_j2000_s)
                .unwrap();
            (
                tx_clock_s,
                tx_clock_s,
                scalar_position_m,
                scalar_clock_s,
                scalar_position_m,
                scalar_clock_s,
            )
        };
    let variance_m2 =
        store.ephemeris_variance_for_code_at_epoch_query(sat, state_epoch, selection_epoch, code);
    let velocity_m_s = store
        .velocity_selected_for_code_at_epoch_query(sat, state_epoch, t_rx_j2000_s, code)
        .unwrap();
    let scalar_velocity_m_s = store
        .velocity_selected_at_j2000_s(sat, t_state, t_rx_j2000_s)
        .unwrap()
        .unwrap();
    let d1_nominal_tgd1_s = if sat.system == GnssSystem::BeiDou && store.modern_records().is_empty()
    {
        BroadcastStore::single_frequency_group_delay_s(store, sat, t_state)
    } else {
        None
    };
    RecordFingerprint {
        tx_clock_s,
        scalar_tx_clock_s,
        position_m,
        clock_s,
        scalar_position_m,
        scalar_clock_s,
        variance_m2,
        velocity_m_s,
        scalar_velocity_m_s,
        d1_nominal_tgd1_s,
    }
}

fn synthesize_observations_and_dopplers<S: EphemerisSource + ObservableEphemerisSource>(
    ref_source: &S,
    fixture: &FixtureData,
    sats: &[GnssSatelliteId],
    code: PseudorangeCode,
) -> (SolveInputs, Vec<DopplerObservation>) {
    let seed_obs: Vec<_> = sats
        .iter()
        .map(|&satellite_id| Observation {
            satellite_id,
            pseudorange_m: if satellite_id.system == GnssSystem::Navic {
                36_000_000.0
            } else {
                22_000_000.0
            },
        })
        .collect();
    let mut inputs = SolveInputs {
        observations: seed_obs,
        t_rx_j2000_s: fixture.t_rx_j2000_s,
        t_rx_second_of_day_s: 900.0,
        day_of_year: 4.0,
        initial_guess: [
            fixture.rx_true[0] + 1.5,
            fixture.rx_true[1] - 1.2,
            fixture.rx_true[2] + 0.9,
            120.0,
        ],
        corrections: Corrections::NONE,
        pseudorange_code: code,
        ..SolveInputs::default()
    };
    let receive = ExactEpoch::from_binary_j2000_seconds(fixture.t_rx_j2000_s).unwrap();
    let present_sats: Vec<_> = sats
        .iter()
        .copied()
        .filter(|&sat| {
            matches!(
                ref_source.try_transmit_epoch_clock_for_code_at_epoch_query(
                    sat, &receive, &receive, code
                ),
                Ok(Some(_))
            )
        })
        .collect();
    let mut synth_inputs = inputs.clone();
    synth_inputs.observations = present_sats
        .iter()
        .map(|&satellite_id| Observation {
            satellite_id,
            pseudorange_m: if satellite_id.system == GnssSystem::Navic {
                36_000_000.0
            } else {
                22_000_000.0
            },
        })
        .collect();
    let consistent = crate::spp::test_support::estpos_consistent_observations_for_test(
        ref_source,
        &synth_inputs,
        fixture.rx_true,
        &|sys| if sys == GnssSystem::Gps { 120.0 } else { 185.0 },
    );
    let consistent_map: BTreeMap<_, _> = consistent
        .iter()
        .map(|o| (o.satellite_id, o.pseudorange_m))
        .collect();
    inputs.observations = sats
        .iter()
        .map(|&satellite_id| Observation {
            satellite_id,
            pseudorange_m: consistent_map.get(&satellite_id).copied().unwrap_or(
                if satellite_id.system == GnssSystem::Navic {
                    36_000_000.0
                } else {
                    22_000_000.0
                },
            ),
        })
        .collect();

    let mut dopplers = Vec::with_capacity(sats.len());
    for obs in &inputs.observations {
        let sat = obs.satellite_id;
        let clock = crate::spp::RtklibPlacementClockEpoch::new(&receive, obs.pseudorange_m / C_M_S)
            .unwrap();
        let Ok(Some(offset)) = ref_source.try_transmit_epoch_clock_for_code_at_epoch_query(
            sat,
            &clock.query,
            &receive,
            code,
        ) else {
            dopplers.push(DopplerObservation {
                satellite_id: sat,
                doppler_hz: 100.0,
                carrier_hz: F_L1_HZ,
                sat_clock_drift_s_s: 0.0,
            });
            continue;
        };
        let transmit = clock.transmit_epoch(offset.value).unwrap();
        let (sat_pos, _, _) = ref_source
            .try_position_clock_code_delay_selected_at_epoch_query(sat, &transmit, &receive, code)
            .unwrap()
            .unwrap()
            .value;
        let sat_vel = ref_source
            .velocity_selected_for_code_at_epoch_query(sat, &transmit, fixture.t_rx_j2000_s, code)
            .unwrap();
        let diff = [
            sat_pos[0] - fixture.rx_true[0],
            sat_pos[1] - fixture.rx_true[1],
            sat_pos[2] - fixture.rx_true[2],
        ];
        let norm = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
        let los = [diff[0] / norm, diff[1] / norm, diff[2] / norm];
        let vrel = [
            sat_vel[0] - fixture.rx_vel_true[0],
            sat_vel[1] - fixture.rx_vel_true[1],
            sat_vel[2] - fixture.rx_vel_true[2],
        ];
        let range_rate = los[0] * vrel[0] + los[1] * vrel[1] + los[2] * vrel[2];
        let sagnac_resdop = (OMEGA_E_DOT_RAD_S / C_M_S)
            * (sat_vel[1] * fixture.rx_true[0] + sat_pos[1] * fixture.rx_vel_true[0]
                - sat_vel[0] * fixture.rx_true[1]
                - sat_pos[0] * fixture.rx_vel_true[1]);
        let predicted_rate = range_rate + sagnac_resdop + C_M_S * fixture.rx_drift_true;
        let carrier_hz = if sat.system == GnssSystem::BeiDou {
            ref_source.beidou_spp_carrier_hz()
        } else {
            F_L1_HZ
        };
        let doppler_hz = -predicted_rate * carrier_hz / C_M_S;
        dopplers.push(DopplerObservation {
            satellite_id: sat,
            doppler_hz,
            carrier_hz,
            sat_clock_drift_s_s: 0.0,
        });
    }
    (inputs, dopplers)
}

#[derive(Clone)]
struct ReferenceSolutions {
    solve: ReceiverSolution,
    placed: ReceiverSolution,
    fixed_iter: ReceiverSolution,
    canonical: ReceiverSolution,
    trf: ReceiverSolution,
    policy: ReceiverSolution,
    doppler_trf_rx: ReceiverSolution,
    doppler_trf_vel: [f64; 3],
    doppler_estpos_rx: ReceiverSolution,
    doppler_estpos_vel: [f64; 3],
    fde: ReceiverSolution,
    dgnss_solve: ReceiverSolution,
    dgnss_prc: Option<BTreeMap<String, f64>>,
    static_multi_epoch: StaticSolution,
    static_weighted: StaticSolution,
}

fn static_epochs_for(
    inputs: &SolveInputs,
) -> ([StaticEpoch; 2], [StaticEpoch; 1], StaticSolveOptions) {
    let epoch = StaticEpoch::from_solve_inputs(inputs.clone());
    let mut weighted = epoch.clone();
    weighted.weights = Some(
        (0..weighted.measurements.len())
            .map(|i| if i % 2 == 0 { 1.0 } else { 2.0 })
            .collect(),
    );
    let opts = StaticSolveOptions::from_solve_inputs(inputs, false);
    ([epoch.clone(), epoch], [weighted], opts)
}

fn run_reference_solvers<S: EphemerisSource + ObservableEphemerisSource>(
    ref_src: &S,
    inputs: &SolveInputs,
    dopplers: &[DopplerObservation],
    rx_true: [f64; 3],
) -> ReferenceSolutions {
    let placement_map: BTreeMap<_, _> = inputs
        .observations
        .iter()
        .map(|o| (o.satellite_id, o.pseudorange_m))
        .collect();
    let dgnss_obs: Vec<_> = inputs
        .observations
        .iter()
        .map(|o| CodeObservation::new(o.satellite_id.to_string(), o.pseudorange_m))
        .collect();
    let fixed_iter_model = SppModelRecipe {
        range: RangeRecipe::SppMeasuredPseudorangeFixedIter,
        sagnac: SagnacRecipe::ClosedFormZRotation,
        frame: FrameRecipe::SppSkyfieldAuThreeIter,
        limited_troposphere_heights: true,
    };
    let mut fde_opts = FdeSppOptions::default();
    fde_opts.fde.raim.p_fa = 1.0e-150;
    let (multi_epochs, weighted_epoch, static_opts) = static_epochs_for(inputs);

    let EstimateOutput::Spp(canonical) = estimate(
        EstimateInput::Spp {
            eph: ref_src,
            inputs,
            with_geodetic: false,
            policy: SolvePolicy::default(),
        },
        EstimateOptions::new(StrategyId::Canonical {
            technique: Technique::Spp,
        }),
    )
    .unwrap() else {
        unreachable!()
    };
    let doppler_trf =
        solve_trust_region_with_doppler_velocity(ref_src, inputs, dopplers, false).unwrap();
    let doppler_estpos = solve_with_doppler_velocity(ref_src, inputs, dopplers, false).unwrap();

    ReferenceSolutions {
        solve: solve(ref_src, inputs, false).unwrap(),
        placed: solve_with_placement_pseudoranges(
            ref_src,
            inputs,
            SppPlacementOptions::new(&placement_map),
            false,
        )
        .unwrap(),
        fixed_iter: crate::spp::test_support::solve_with_model_for_test(
            ref_src,
            inputs,
            false,
            fixed_iter_model,
        )
        .unwrap(),
        canonical: *canonical,
        trf: solve_with_solver(ref_src, inputs, false, SolverRecipe::OwnedDeterministicTrf)
            .unwrap(),
        policy: solve_with_policy(ref_src, inputs, false, SolvePolicy::default()).unwrap(),
        doppler_trf_rx: doppler_trf.receiver,
        doppler_trf_vel: doppler_trf.velocity.unwrap().velocity_m_s,
        doppler_estpos_rx: doppler_estpos.receiver,
        doppler_estpos_vel: doppler_estpos.velocity.unwrap().velocity_m_s,
        fde: fde_spp(ref_src, inputs, false, &fde_opts).unwrap().solution,
        dgnss_solve: dgnss_solve_position(
            ref_src,
            rx_true,
            &dgnss_obs,
            &dgnss_obs,
            inputs.clone(),
            false,
        )
        .unwrap()
        .solution,
        dgnss_prc: (inputs.pseudorange_code == PseudorangeCode::SingleFrequency).then(|| {
            pseudorange_corrections(ref_src, rx_true, &dgnss_obs, inputs.t_rx_j2000_s).unwrap()
        }),
        static_multi_epoch: solve_static_without_influence(ref_src, &multi_epochs, static_opts)
            .unwrap(),
        static_weighted: solve_static_without_influence(ref_src, &weighted_epoch, static_opts)
            .unwrap(),
    }
}

fn assert_static_bits_eq(actual: &StaticSolution, expected: &StaticSolution, label: &str) {
    assert_eq!(actual.used_sats, expected.used_sats, "{label} used_sats");
    assert_eq!(
        actual.position.as_array().map(f64::to_bits),
        expected.position.as_array().map(f64::to_bits),
        "{label} position bits"
    );
    assert_eq!(
        actual
            .per_epoch_clock
            .iter()
            .map(|c| (c.epoch_index, c.system, c.clock_s.to_bits()))
            .collect::<Vec<_>>(),
        expected
            .per_epoch_clock
            .iter()
            .map(|c| (c.epoch_index, c.system, c.clock_s.to_bits()))
            .collect::<Vec<_>>(),
        "{label} per_epoch_clock bits"
    );
}

fn assert_missing_static(result: Result<StaticSolution, StaticSolveError>, label: &str) {
    assert!(
        matches!(
            result,
            Err(StaticSolveError::EpochInput {
                source: SppError::InvalidInput {
                    kind: SppInputErrorKind::Missing,
                    ..
                },
                ..
            })
        ),
        "{label}: expected StaticSolveError::EpochInput(Missing), got {result:?}"
    );
}

fn assert_solution_bits_eq(actual: &ReceiverSolution, expected: &ReceiverSolution, label: &str) {
    assert_eq!(actual.used_sats, expected.used_sats, "{label} used_sats");
    assert_eq!(
        actual.position.as_array().map(f64::to_bits),
        expected.position.as_array().map(f64::to_bits),
        "{label} position bits"
    );
    assert_eq!(
        actual.rx_clock_s.to_bits(),
        expected.rx_clock_s.to_bits(),
        "{label} rx_clock_s bits"
    );
    assert_eq!(
        actual
            .system_clocks_s
            .iter()
            .map(|(s, c)| (*s, c.to_bits()))
            .collect::<Vec<_>>(),
        expected
            .system_clocks_s
            .iter()
            .map(|(s, c)| (*s, c.to_bits()))
            .collect::<Vec<_>>(),
        "{label} system_clocks_s bits"
    );
    assert_eq!(
        actual
            .pseudorange_variances_m2
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected
            .pseudorange_variances_m2
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "{label} pseudorange_variances_m2 bits"
    );
    assert_eq!(
        actual
            .residuals_m
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected
            .residuals_m
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "{label} residuals_m bits"
    );
}

fn assert_missing_spp(result: Result<ReceiverSolution, SppError>, label: &str) {
    assert!(
        matches!(
            result,
            Err(SppError::InvalidInput {
                kind: SppInputErrorKind::Missing,
                ..
            })
        ),
        "{label}: expected Missing group delay, got {result:?}"
    );
}

fn assert_missing_policy(result: Result<ReceiverSolution, SolvePolicyError>, label: &str) {
    assert!(
        matches!(
            result,
            Err(SolvePolicyError::Solve(SppError::InvalidInput {
                kind: SppInputErrorKind::Missing,
                ..
            }))
        ),
        "{label}: expected Missing group delay, got {result:?}"
    );
}

fn assert_missing_estimate(result: Result<EstimateOutput, EstimateError>, label: &str) {
    assert!(
        matches!(
            result,
            Err(EstimateError::Spp(SolvePolicyError::Solve(
                SppError::InvalidInput {
                    kind: SppInputErrorKind::Missing,
                    ..
                }
            )))
        ),
        "{label}: expected Missing group delay, got {result:?}"
    );
}

fn assert_missing_fde<T: core::fmt::Debug>(
    result: Result<T, FdeError<ReceiverSolution, FdeSppError>>,
    label: &str,
) {
    assert!(
        matches!(
            result,
            Err(FdeError::Solve(FdeSppError::Spp(SppError::InvalidInput {
                kind: SppInputErrorKind::Missing,
                ..
            })))
        ),
        "{label}: expected Missing group delay, got {result:?}"
    );
}

fn assert_missing_dgnss<T: core::fmt::Debug>(result: Result<T, DgnssError>, label: &str) {
    assert!(
        matches!(
            result,
            Err(DgnssError::InvalidInput {
                reason: "missing",
                ..
            })
        ),
        "{label}: expected DgnssError::InvalidInput(missing), got {result:?}"
    );
}

struct EphemerisMethodSpec<'a> {
    sat: GnssSatelliteId,
    clock_exact: ExactEpoch,
    clock_epoch: &'a ExactEpochQuery,
    state_exact: ExactEpoch,
    state_epoch: &'a ExactEpochQuery,
    selection_epoch: &'a ExactEpochQuery,
    t_rx_j2000_s: f64,
    code: PseudorangeCode,
    sf_selected_rec: Option<RecordKind>,
    code_selected_rec: Option<RecordKind>,
    sf_outcome: ExpectedOutcome,
    code_outcome: ExpectedOutcome,
    expected_sf_delay_s: Option<f64>,
    expected_code_delay_s: Option<f64>,
    expected_sf_rec_code_delay_s: Option<f64>,
    code_aware: bool,
    is_observable_clock_adapter: bool,
    has_variance: bool,
    fingerprints: &'a BTreeMap<(GnssSatelliteId, RecordKind), RecordFingerprint>,
}

fn expected_nominal_sf_delay(spec: &EphemerisMethodSpec<'_>, rec: RecordKind) -> Option<f64> {
    if spec.is_observable_clock_adapter {
        return spec.expected_sf_delay_s;
    }
    if rec == RecordKind::D1 {
        spec.fingerprints[&(spec.sat, RecordKind::D1)].d1_nominal_tgd1_s
    } else {
        spec.expected_sf_delay_s
    }
}

/// Call every data-returning method of `EphemerisSource` (21 core methods; RTKLIB
/// placement methods are checked separately for sources that support it) and assert
/// single-record consistency or typed missing-group-delay error on every cell.
fn verify_all_ephemeris_methods<S: EphemerisSource + ?Sized>(
    source: &S,
    spec: &EphemerisMethodSpec<'_>,
    label: &str,
) {
    let sat = spec.sat;
    let t_state = spec.state_epoch.j2000_seconds();
    let t_clock = spec.clock_epoch.j2000_seconds();
    let t_rx = spec.t_rx_j2000_s;

    // 1–2: Orbit + clock only (4.6.0 single-frequency selection)
    let pos_clk = source.position_clock_at_j2000_s(sat, t_state);
    let try_pos_clk = source.try_position_clock_at_j2000_s(sat, t_state);
    match spec.sf_selected_rec {
        Some(rec) => {
            let fp = &spec.fingerprints[&(sat, rec)];
            let (p, c) = pos_clk.unwrap_or_else(|| panic!("{label} position_clock_at_j2000_s"));
            assert_eq!(
                p.map(f64::to_bits),
                fp.scalar_position_m.map(f64::to_bits),
                "{label} position_clock pos"
            );
            assert_eq!(
                c.to_bits(),
                fp.scalar_clock_s.to_bits(),
                "{label} position_clock clk"
            );
            let (tp, tc) = try_pos_clk
                .unwrap_or_else(|e| panic!("{label} try_position_clock: {e:?}"))
                .unwrap_or_else(|| panic!("{label} try_position_clock None"))
                .value;
            assert_eq!(
                tp.map(f64::to_bits),
                fp.scalar_position_m.map(f64::to_bits),
                "{label} try_position_clock pos"
            );
            assert_eq!(
                tc.to_bits(),
                fp.scalar_clock_s.to_bits(),
                "{label} try_position_clock clk"
            );
        }
        None => {
            assert_eq!(pos_clk, None, "{label} position_clock_at_j2000_s");
            assert!(
                matches!(try_pos_clk, Ok(None)),
                "{label} try_position_clock_at_j2000_s: got {try_pos_clk:?}"
            );
        }
    }

    // 3: single_frequency_group_delay_s
    let sf_gd = EphemerisSource::single_frequency_group_delay_s(source, sat, t_state);
    match spec.sf_outcome {
        ExpectedOutcome::Record(rec) => {
            let want = if rec == RecordKind::D1 {
                spec.fingerprints[&(sat, RecordKind::D1)].d1_nominal_tgd1_s
            } else {
                spec.expected_sf_delay_s
            };
            assert_eq!(
                sf_gd.map(f64::to_bits),
                want.map(f64::to_bits),
                "{label} single_frequency_group_delay_s"
            );
        }
        ExpectedOutcome::MissingGroupDelay | ExpectedOutcome::NoEphemeris => {
            assert_eq!(sf_gd, None, "{label} single_frequency_group_delay_s");
        }
    }

    // 7–12: 4.6.0 state + nominal SF group delay methods & optional clock
    let pos_clk_gd = source.position_clock_group_delay_at_j2000_s(sat, t_state);
    let try_pos_clk_gd = source.try_position_clock_group_delay_at_j2000_s(sat, t_state);
    let try_pos_clk_gd_sel =
        source.try_position_clock_group_delay_selected_at_j2000_s(sat, t_state, t_rx);
    let try_pos_clk_gd_exact =
        source.try_position_clock_group_delay_selected_at_exact_epoch(sat, spec.state_exact, t_rx);
    let try_pos_clk_gd_query = source.try_position_clock_group_delay_selected_at_epoch_query(
        sat,
        spec.state_epoch,
        spec.selection_epoch,
    );
    let try_pos_opt_clk =
        source.try_position_optional_clock_selected_at_j2000_s(sat, t_state, t_rx);
    // 15–17: 4.6.0 transmit-epoch clock methods (SF selection)
    let try_tx_s = source.try_transmit_epoch_clock_s(sat, t_clock, t_rx);
    let try_tx_exact = source.try_transmit_epoch_clock_at_exact_epoch(sat, spec.clock_exact, t_rx);
    let try_tx_query =
        source.try_transmit_epoch_clock_at_epoch_query(sat, spec.clock_epoch, spec.selection_epoch);

    let nominal_for_delay_calls = match spec.sf_outcome {
        ExpectedOutcome::Record(rec) => {
            let fp = &spec.fingerprints[&(sat, rec)];
            let nom = expected_nominal_sf_delay(spec, rec);
            let (p0, c0, d0) = pos_clk_gd.unwrap_or_else(|| panic!("{label} pos_clk_gd None"));
            assert_eq!(p0.map(f64::to_bits), fp.scalar_position_m.map(f64::to_bits));
            assert_eq!(c0.to_bits(), fp.scalar_clock_s.to_bits());
            assert_eq!(d0.map(f64::to_bits), nom.map(f64::to_bits));

            for (name, res) in [
                ("try_pos_clk_gd", try_pos_clk_gd),
                ("try_pos_clk_gd_sel", try_pos_clk_gd_sel),
            ] {
                let (p, c, d) = res
                    .unwrap_or_else(|e| panic!("{label} {name}: {e:?}"))
                    .unwrap_or_else(|| panic!("{label} {name} None"))
                    .value;
                assert_eq!(
                    p.map(f64::to_bits),
                    fp.scalar_position_m.map(f64::to_bits),
                    "{label} {name} pos"
                );
                assert_eq!(
                    c.to_bits(),
                    fp.scalar_clock_s.to_bits(),
                    "{label} {name} clk"
                );
                assert_eq!(
                    d.map(f64::to_bits),
                    nom.map(f64::to_bits),
                    "{label} {name} delay"
                );
            }
            for (name, res) in [
                ("try_pos_clk_gd_exact", try_pos_clk_gd_exact),
                ("try_pos_clk_gd_query", try_pos_clk_gd_query),
            ] {
                let (p, c, d) = res
                    .unwrap_or_else(|e| panic!("{label} {name}: {e:?}"))
                    .unwrap_or_else(|| panic!("{label} {name} None"))
                    .value;
                let (want_p, want_c) = if spec.is_observable_clock_adapter {
                    (fp.scalar_position_m, fp.scalar_clock_s)
                } else {
                    (fp.position_m, fp.clock_s)
                };
                assert_eq!(
                    p.map(f64::to_bits),
                    want_p.map(f64::to_bits),
                    "{label} {name} pos"
                );
                assert_eq!(c.to_bits(), want_c.to_bits(), "{label} {name} clk");
                assert_eq!(
                    d.map(f64::to_bits),
                    nom.map(f64::to_bits),
                    "{label} {name} delay"
                );
            }
            let (op, oc) = try_pos_opt_clk
                .unwrap_or_else(|e| panic!("{label} try_pos_opt_clk: {e:?}"))
                .unwrap_or_else(|| panic!("{label} try_pos_opt_clk None"))
                .value;
            assert_eq!(
                op.map(f64::to_bits),
                fp.scalar_position_m.map(f64::to_bits),
                "{label} try_pos_opt_clk pos"
            );
            assert_eq!(
                oc.unwrap().to_bits(),
                fp.scalar_clock_s.to_bits(),
                "{label} try_pos_opt_clk clk"
            );

            assert_eq!(
                try_tx_s.unwrap().unwrap().value.to_bits(),
                fp.scalar_tx_clock_s.to_bits(),
                "{label} try_transmit_epoch_clock_s"
            );
            let want_exact_tx = if spec.is_observable_clock_adapter {
                fp.scalar_tx_clock_s
            } else {
                fp.tx_clock_s
            };
            assert_eq!(
                try_tx_exact.unwrap().unwrap().value.to_bits(),
                want_exact_tx.to_bits(),
                "{label} try_transmit_epoch_clock_at_exact_epoch"
            );
            assert_eq!(
                try_tx_query.unwrap().unwrap().value.to_bits(),
                want_exact_tx.to_bits(),
                "{label} try_transmit_epoch_clock_at_epoch_query"
            );
            nom
        }
        ExpectedOutcome::MissingGroupDelay => {
            assert_eq!(pos_clk_gd, None, "{label} pos_clk_gd");
            for (name, res) in [
                ("try_pos_clk_gd", try_pos_clk_gd),
                ("try_pos_clk_gd_sel", try_pos_clk_gd_sel),
                ("try_pos_clk_gd_exact", try_pos_clk_gd_exact),
                ("try_pos_clk_gd_query", try_pos_clk_gd_query),
            ] {
                assert!(
                    matches!(res, Err(crate::Error::MissingBroadcastGroupDelay(_))),
                    "{label} {name}: expected MissingBroadcastGroupDelay, got {res:?}"
                );
            }
            assert!(
                matches!(
                    try_pos_opt_clk,
                    Err(crate::Error::MissingBroadcastGroupDelay(_))
                ),
                "{label} try_pos_opt_clk: got {try_pos_opt_clk:?}"
            );
            for (name, res) in [
                ("try_tx_s", try_tx_s),
                ("try_tx_exact", try_tx_exact),
                ("try_tx_query", try_tx_query),
            ] {
                assert!(
                    matches!(res, Err(crate::Error::MissingBroadcastGroupDelay(_))),
                    "{label} {name}: expected MissingBroadcastGroupDelay, got {res:?}"
                );
            }
            None
        }
        ExpectedOutcome::NoEphemeris => {
            assert_eq!(pos_clk_gd, None, "{label} pos_clk_gd");
            for (name, res) in [
                ("try_pos_clk_gd", try_pos_clk_gd),
                ("try_pos_clk_gd_sel", try_pos_clk_gd_sel),
                ("try_pos_clk_gd_exact", try_pos_clk_gd_exact),
                ("try_pos_clk_gd_query", try_pos_clk_gd_query),
            ] {
                assert!(matches!(res, Ok(None)), "{label} {name}: got {res:?}");
            }
            assert!(
                matches!(try_pos_opt_clk, Ok(None)),
                "{label} try_pos_opt_clk: got {try_pos_opt_clk:?}"
            );
            for (name, res) in [
                ("try_tx_s", try_tx_s),
                ("try_tx_exact", try_tx_exact),
                ("try_tx_query", try_tx_query),
            ] {
                assert!(matches!(res, Ok(None)), "{label} {name}: got {res:?}");
            }
            None
        }
    };

    // 4–5: 4.6.0 BeiDou group-delay methods (evaluate `code` on SF-selected record)
    if sat.system == GnssSystem::BeiDou && !spec.is_observable_clock_adapter {
        let bds_gd = source.beidou_spp_group_delay_s(
            sat,
            spec.selection_epoch,
            spec.code,
            nominal_for_delay_calls,
        );
        let bds_gd_exact = source.beidou_spp_group_delay_for_state_s(
            sat,
            t_state,
            Some(spec.state_epoch),
            spec.selection_epoch,
            spec.code,
            nominal_for_delay_calls,
        );
        let bds_gd_scalar = source.beidou_spp_group_delay_for_state_s(
            sat,
            t_state,
            None,
            spec.selection_epoch,
            spec.code,
            nominal_for_delay_calls,
        );
        let want_sf_rec_code = match spec.sf_outcome {
            ExpectedOutcome::Record(_) => spec.expected_sf_rec_code_delay_s,
            ExpectedOutcome::MissingGroupDelay | ExpectedOutcome::NoEphemeris => None,
        };
        assert_eq!(
            bds_gd.map(f64::to_bits),
            want_sf_rec_code.map(f64::to_bits),
            "{label} beidou_spp_group_delay_s"
        );
        assert_eq!(
            bds_gd_exact.map(f64::to_bits),
            want_sf_rec_code.map(f64::to_bits),
            "{label} beidou_spp_group_delay_for_state_s(Some)"
        );
        assert_eq!(
            bds_gd_scalar.map(f64::to_bits),
            want_sf_rec_code.map(f64::to_bits),
            "{label} beidou_spp_group_delay_for_state_s(None)"
        );
    }

    // 19–20: 4.6.0 variance methods (SF selection)
    let var_m2 = source.ephemeris_variance_m2(sat, t_state, t_rx);
    let var_query =
        source.ephemeris_variance_at_epoch_query(sat, spec.state_epoch, spec.selection_epoch);
    let want_sf_var = if spec.has_variance {
        spec.sf_selected_rec
            .map_or(0.0, |rec| spec.fingerprints[&(sat, rec)].variance_m2)
    } else {
        0.0
    };
    assert_eq!(
        var_m2.to_bits(),
        want_sf_var.to_bits(),
        "{label} ephemeris_variance_m2"
    );
    assert_eq!(
        var_query.to_bits(),
        want_sf_var.to_bits(),
        "{label} ephemeris_variance_at_epoch_query"
    );

    // 6, 13–14, 18, 21: Code-aware methods (use `code` selection)
    if !spec.is_observable_clock_adapter || spec.code == PseudorangeCode::SingleFrequency {
        let tx_code = source.try_transmit_epoch_clock_for_code_at_epoch_query(
            sat,
            spec.clock_epoch,
            spec.selection_epoch,
            spec.code,
        );
        let state_code = source.try_position_clock_code_delay_selected_at_epoch_query(
            sat,
            spec.state_epoch,
            spec.selection_epoch,
            spec.code,
        );
        let scalar_code = source.try_position_clock_code_delay_at_j2000_s(sat, t_state, spec.code);
        let var_code = source.ephemeris_variance_for_code_at_epoch_query(
            sat,
            spec.state_epoch,
            spec.selection_epoch,
            spec.code,
        );
        let want_code_var = if spec.has_variance {
            spec.code_selected_rec
                .map_or(0.0, |rec| spec.fingerprints[&(sat, rec)].variance_m2)
        } else {
            0.0
        };
        assert_eq!(
            var_code.to_bits(),
            want_code_var.to_bits(),
            "{label} ephemeris_variance_for_code_at_epoch_query"
        );

        let nom_for_try_gd = match spec.code_outcome {
            ExpectedOutcome::Record(rec) => expected_nominal_sf_delay(spec, rec),
            ExpectedOutcome::MissingGroupDelay => nominal_for_delay_calls,
            ExpectedOutcome::NoEphemeris => None,
        };
        let try_gd_exact = source.try_spp_group_delay_for_state_s(
            sat,
            t_state,
            Some(spec.state_epoch),
            spec.selection_epoch,
            spec.code,
            nom_for_try_gd,
        );
        let try_gd_scalar = source.try_spp_group_delay_for_state_s(
            sat,
            t_state,
            None,
            spec.selection_epoch,
            spec.code,
            nom_for_try_gd,
        );

        match spec.code_outcome {
            ExpectedOutcome::Record(rec) => {
                let fp = &spec.fingerprints[&(sat, rec)];
                let (want_tx, want_pos, want_clk) = if spec.is_observable_clock_adapter {
                    (
                        fp.scalar_tx_clock_s,
                        fp.scalar_position_m,
                        fp.scalar_clock_s,
                    )
                } else {
                    (fp.tx_clock_s, fp.position_m, fp.clock_s)
                };
                assert_eq!(
                    tx_code.unwrap().unwrap().value.to_bits(),
                    want_tx.to_bits(),
                    "{label} tx_code"
                );
                let (gp, gc, gd) = state_code.unwrap().unwrap().value;
                assert_eq!(
                    gp.map(f64::to_bits),
                    want_pos.map(f64::to_bits),
                    "{label} state_code pos"
                );
                assert_eq!(gc.to_bits(), want_clk.to_bits(), "{label} state_code clk");
                assert_eq!(
                    gd.map(f64::to_bits),
                    spec.expected_code_delay_s.map(f64::to_bits),
                    "{label} state_code delay"
                );
                let (sp, sc, sd) = scalar_code.unwrap().unwrap().value;
                let (want_sp, want_sc) = if spec.code_aware || spec.is_observable_clock_adapter {
                    (fp.scalar_position_m, fp.scalar_clock_s)
                } else {
                    (fp.position_m, fp.clock_s)
                };
                assert_eq!(
                    sp.map(f64::to_bits),
                    want_sp.map(f64::to_bits),
                    "{label} scalar_code pos"
                );
                assert_eq!(sc.to_bits(), want_sc.to_bits(), "{label} scalar_code clk");
                assert_eq!(
                    sd.map(f64::to_bits),
                    spec.expected_code_delay_s.map(f64::to_bits),
                    "{label} scalar_code delay"
                );
                assert_eq!(
                    try_gd_exact.unwrap().map(f64::to_bits),
                    spec.expected_code_delay_s.map(f64::to_bits),
                    "{label} try_spp_group_delay_for_state_s(Some)"
                );
                assert_eq!(
                    try_gd_scalar.unwrap().map(f64::to_bits),
                    spec.expected_code_delay_s.map(f64::to_bits),
                    "{label} try_spp_group_delay_for_state_s(None)"
                );
            }
            ExpectedOutcome::MissingGroupDelay => {
                assert!(
                    matches!(state_code, Err(crate::Error::MissingBroadcastGroupDelay(_))),
                    "{label} state_code: got {state_code:?}"
                );
                assert!(
                    matches!(
                        scalar_code,
                        Err(crate::Error::MissingBroadcastGroupDelay(_))
                    ),
                    "{label} scalar_code: got {scalar_code:?}"
                );
                if spec.code_aware || spec.sf_outcome == ExpectedOutcome::MissingGroupDelay {
                    assert!(
                        matches!(tx_code, Err(crate::Error::MissingBroadcastGroupDelay(_))),
                        "{label} tx_code: got {tx_code:?}"
                    );
                } else if let ExpectedOutcome::Record(sf_rec) = spec.sf_outcome {
                    let sf_fp = &spec.fingerprints[&(sat, sf_rec)];
                    assert_eq!(
                        tx_code.unwrap().unwrap().value.to_bits(),
                        sf_fp.tx_clock_s.to_bits(),
                        "{label} wrapper tx_code uses SF record"
                    );
                }
                if !spec.is_observable_clock_adapter
                    && (spec.code_aware || nominal_for_delay_calls.is_some())
                {
                    assert!(
                        matches!(
                            try_gd_exact,
                            Err(crate::Error::MissingBroadcastGroupDelay(_))
                        ),
                        "{label} try_gd_exact: got {try_gd_exact:?}"
                    );
                    assert!(
                        matches!(
                            try_gd_scalar,
                            Err(crate::Error::MissingBroadcastGroupDelay(_))
                        ),
                        "{label} try_gd_scalar: got {try_gd_scalar:?}"
                    );
                }
            }
            ExpectedOutcome::NoEphemeris => {
                assert!(
                    matches!(tx_code, Ok(None)),
                    "{label} tx_code: got {tx_code:?}"
                );
                assert!(
                    matches!(state_code, Ok(None)),
                    "{label} state_code: got {state_code:?}"
                );
                assert!(
                    matches!(scalar_code, Ok(None)),
                    "{label} scalar_code: got {scalar_code:?}"
                );
                assert!(
                    matches!(try_gd_exact, Ok(None)),
                    "{label} try_gd_exact: got {try_gd_exact:?}"
                );
                assert!(
                    matches!(try_gd_scalar, Ok(None)),
                    "{label} try_gd_scalar: got {try_gd_scalar:?}"
                );
            }
        }
    }
}

/// Call every data-returning method of `ObservableEphemerisSource` (all 13 methods)
/// and assert single-record consistency or typed missing-group-delay error.
fn verify_all_observable_methods<S: ObservableEphemerisSource + ?Sized>(
    source: &S,
    spec: &EphemerisMethodSpec<'_>,
    label: &str,
) {
    let sat = spec.sat;
    let t_state = spec.state_epoch.j2000_seconds();
    let t_clock = spec.clock_epoch.j2000_seconds();
    let t_rx = spec.t_rx_j2000_s;

    // 1–2, 12–13: Orbit + clock (SF selection) + batch methods
    let obs_state = source.observable_state_at_j2000_s(sat, t_state);
    let try_obs_state = source.try_observable_state_at_j2000_s(sat, t_state);
    let batch = source
        .observable_states_at_j2000_s(&[sat], &[t_state])
        .unwrap();
    let shared_batch = source.observable_states_at_shared_j2000_s(&[sat], t_state);
    match spec.sf_selected_rec {
        Some(rec) => {
            let fp = &spec.fingerprints[&(sat, rec)];
            let st = obs_state.unwrap_or_else(|e| panic!("{label} obs_state: {e:?}"));
            assert_eq!(
                st.position_ecef_m.map(f64::to_bits),
                fp.scalar_position_m.map(f64::to_bits),
                "{label} obs_state pos"
            );
            assert_eq!(
                st.clock_s.unwrap().to_bits(),
                fp.scalar_clock_s.to_bits(),
                "{label} obs_state clk"
            );
            let tst = try_obs_state
                .unwrap_or_else(|e| panic!("{label} try_obs_state: {e:?}"))
                .value;
            assert_eq!(
                tst.position_ecef_m.map(f64::to_bits),
                fp.scalar_position_m.map(f64::to_bits),
                "{label} try_obs_state pos"
            );
            assert_eq!(
                tst.clock_s.unwrap().to_bits(),
                fp.scalar_clock_s.to_bits(),
                "{label} try_obs_state clk"
            );
            assert!(batch.element_results[0].is_ok(), "{label} batch ok");
            assert_eq!(
                batch.positions_ecef_m[0].map(f64::to_bits),
                fp.scalar_position_m.map(f64::to_bits),
                "{label} batch pos"
            );
            assert_eq!(
                batch.clocks_s[0].unwrap().to_bits(),
                fp.scalar_clock_s.to_bits(),
                "{label} batch clk"
            );
            assert!(
                shared_batch.element_results[0].is_ok(),
                "{label} shared_batch ok"
            );
            assert_eq!(
                shared_batch.positions_ecef_m[0].map(f64::to_bits),
                fp.scalar_position_m.map(f64::to_bits),
                "{label} shared_batch pos"
            );
            assert_eq!(
                shared_batch.clocks_s[0].unwrap().to_bits(),
                fp.scalar_clock_s.to_bits(),
                "{label} shared_batch clk"
            );
        }
        None => {
            assert!(
                matches!(obs_state, Err(ObservablesError::NoEphemeris)),
                "{label} obs_state: got {obs_state:?}"
            );
            assert!(
                matches!(try_obs_state, Err(ObservablesError::NoEphemeris)),
                "{label} try_obs_state: got {try_obs_state:?}"
            );
            assert!(matches!(
                batch.element_results[0],
                Err(ObservablesError::NoEphemeris)
            ));
            assert!(matches!(
                shared_batch.element_results[0],
                Err(ObservablesError::NoEphemeris)
            ));
        }
    }

    // 3: single_frequency_group_delay_s
    let sf_gd = ObservableEphemerisSource::single_frequency_group_delay_s(source, sat, t_state);
    match spec.sf_outcome {
        ExpectedOutcome::Record(rec) => {
            let want = if rec == RecordKind::D1 {
                spec.fingerprints[&(sat, RecordKind::D1)].d1_nominal_tgd1_s
            } else {
                spec.expected_sf_delay_s
            };
            assert_eq!(
                sf_gd.map(f64::to_bits),
                want.map(f64::to_bits),
                "{label} obs single_frequency_group_delay_s"
            );
        }
        ExpectedOutcome::MissingGroupDelay | ExpectedOutcome::NoEphemeris => {
            assert_eq!(sf_gd, None, "{label} obs single_frequency_group_delay_s");
        }
    }

    // 4–7: State + resolved SF group delay & transmit-epoch clock
    let obs_gd = source.observable_state_group_delay_at_j2000_s(sat, t_state);
    let try_obs_gd = source.try_observable_state_group_delay_at_j2000_s(sat, t_state);
    let try_obs_gd_sel =
        source.try_observable_state_group_delay_selected_at_j2000_s(sat, t_state, t_rx);
    let obs_tx = source.try_observable_transmit_epoch_clock_s(sat, t_clock, t_rx);
    match spec.sf_outcome {
        ExpectedOutcome::Record(rec) => {
            let fp = &spec.fingerprints[&(sat, rec)];
            let (s0, d0) = obs_gd.unwrap_or_else(|e| panic!("{label} obs_gd: {e:?}"));
            assert_eq!(
                s0.position_ecef_m.map(f64::to_bits),
                fp.scalar_position_m.map(f64::to_bits)
            );
            assert_eq!(s0.clock_s.unwrap().to_bits(), fp.scalar_clock_s.to_bits());
            assert_eq!(
                d0.map(f64::to_bits),
                spec.expected_sf_delay_s.map(f64::to_bits)
            );
            for (name, res) in [
                ("try_obs_gd", try_obs_gd),
                ("try_obs_gd_sel", try_obs_gd_sel),
            ] {
                let (s, d) = res
                    .unwrap_or_else(|e| panic!("{label} {name}: {e:?}"))
                    .value;
                assert_eq!(
                    s.position_ecef_m.map(f64::to_bits),
                    fp.scalar_position_m.map(f64::to_bits),
                    "{label} {name} pos"
                );
                assert_eq!(
                    s.clock_s.unwrap().to_bits(),
                    fp.scalar_clock_s.to_bits(),
                    "{label} {name} clk"
                );
                assert_eq!(
                    d.map(f64::to_bits),
                    spec.expected_sf_delay_s.map(f64::to_bits),
                    "{label} {name} delay"
                );
            }
            assert_eq!(
                obs_tx.unwrap().value.unwrap().to_bits(),
                fp.scalar_tx_clock_s.to_bits(),
                "{label} try_observable_transmit_epoch_clock_s"
            );
        }
        ExpectedOutcome::MissingGroupDelay => {
            assert!(
                matches!(
                    obs_gd,
                    Err(ObservablesError::Ephemeris(
                        crate::Error::MissingBroadcastGroupDelay(_)
                    ))
                ),
                "{label} obs_gd: got {obs_gd:?}"
            );
            assert!(
                matches!(
                    try_obs_gd,
                    Err(ObservablesError::Ephemeris(
                        crate::Error::MissingBroadcastGroupDelay(_)
                    ))
                ),
                "{label} try_obs_gd: got {try_obs_gd:?}"
            );
            assert!(
                matches!(
                    try_obs_gd_sel,
                    Err(ObservablesError::Ephemeris(
                        crate::Error::MissingBroadcastGroupDelay(_)
                    ))
                ),
                "{label} try_obs_gd_sel: got {try_obs_gd_sel:?}"
            );
            assert!(
                matches!(
                    obs_tx,
                    Err(ObservablesError::Ephemeris(
                        crate::Error::MissingBroadcastGroupDelay(_)
                    ))
                ),
                "{label} obs_tx: got {obs_tx:?}"
            );
        }
        ExpectedOutcome::NoEphemeris => {
            assert!(matches!(obs_gd, Err(ObservablesError::NoEphemeris)));
            assert!(matches!(try_obs_gd, Err(ObservablesError::NoEphemeris)));
            assert!(matches!(try_obs_gd_sel, Err(ObservablesError::NoEphemeris)));
            assert!(matches!(obs_tx, Err(ObservablesError::NoEphemeris)));
        }
    }

    // 8–11: Velocity methods (SF selection for 4.6.0, `code` selection for code-aware)
    let vel_at = source.velocity_at_j2000_s(sat, t_state);
    let vel_sel = source.velocity_selected_at_j2000_s(sat, t_state, t_rx);
    let vel_query = source.velocity_selected_at_epoch_query(sat, spec.state_epoch, t_rx);
    let vel_code =
        source.velocity_selected_for_code_at_epoch_query(sat, spec.state_epoch, t_rx, spec.code);
    match spec.sf_selected_rec {
        Some(rec) => {
            let fp = &spec.fingerprints[&(sat, rec)];
            assert_eq!(
                vel_at.unwrap().unwrap().map(f64::to_bits),
                fp.scalar_velocity_m_s.map(f64::to_bits),
                "{label} velocity_at_j2000_s"
            );
            assert_eq!(
                vel_sel.unwrap().unwrap().map(f64::to_bits),
                fp.scalar_velocity_m_s.map(f64::to_bits),
                "{label} velocity_selected_at_j2000_s"
            );
            assert_eq!(
                vel_query.unwrap().map(f64::to_bits),
                fp.velocity_m_s.map(f64::to_bits),
                "{label} velocity_selected_at_epoch_query"
            );
        }
        None => {
            assert!(
                vel_at.is_none() || matches!(vel_at, Some(Err(ObservablesError::NoEphemeris))),
                "{label} velocity_at_j2000_s: got {vel_at:?}"
            );
            assert!(
                vel_sel.is_none() || matches!(vel_sel, Some(Err(ObservablesError::NoEphemeris))),
                "{label} velocity_selected_at_j2000_s: got {vel_sel:?}"
            );
            assert!(
                matches!(vel_query, Err(ObservablesError::NoEphemeris)),
                "{label} velocity_selected_at_epoch_query: got {vel_query:?}"
            );
        }
    }
    match spec.code_selected_rec {
        Some(rec) => {
            let fp = &spec.fingerprints[&(sat, rec)];
            assert_eq!(
                vel_code.unwrap().map(f64::to_bits),
                fp.velocity_m_s.map(f64::to_bits),
                "{label} velocity_selected_for_code_at_epoch_query"
            );
        }
        None => {
            assert!(
                matches!(vel_code, Err(ObservablesError::NoEphemeris)),
                "{label} velocity_selected_for_code_at_epoch_query: got {vel_code:?}"
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_declined_ephemeris<S: EphemerisSource + ?Sized>(
    source: &S,
    sat: GnssSatelliteId,
    clock_exact: ExactEpoch,
    clock_epoch: &ExactEpochQuery,
    state_exact: ExactEpoch,
    state_epoch: &ExactEpochQuery,
    selection_epoch: &ExactEpochQuery,
    t_rx_j2000_s: f64,
    code: PseudorangeCode,
    check_beidou_spp_group_delay_s_none: bool,
    label: &str,
) {
    let t_state = state_epoch.j2000_seconds();
    let t_clock = clock_epoch.j2000_seconds();
    assert_eq!(
        source.position_clock_at_j2000_s(sat, t_state),
        None,
        "{label} position_clock"
    );
    assert!(
        matches!(source.try_position_clock_at_j2000_s(sat, t_state), Ok(None)),
        "{label} try_position_clock"
    );
    assert_eq!(
        EphemerisSource::single_frequency_group_delay_s(source, sat, t_state),
        None,
        "{label} sf_gd"
    );
    if check_beidou_spp_group_delay_s_none {
        assert_eq!(
            source.beidou_spp_group_delay_s(sat, selection_epoch, code, Some(1.0e-8)),
            None,
            "{label} beidou_spp_group_delay_s"
        );
    }
    assert_eq!(
        source.beidou_spp_group_delay_for_state_s(
            sat,
            t_state,
            Some(state_epoch),
            selection_epoch,
            code,
            Some(1.0e-8),
        ),
        None,
        "{label} beidou_spp_group_delay_for_state_s(Some)"
    );
    assert_eq!(
        source.beidou_spp_group_delay_for_state_s(
            sat,
            t_state,
            None,
            selection_epoch,
            code,
            Some(1.0e-8),
        ),
        None,
        "{label} beidou_spp_group_delay_for_state_s(None)"
    );
    assert!(
        matches!(
            source.try_spp_group_delay_for_state_s(
                sat,
                t_state,
                Some(state_epoch),
                selection_epoch,
                code,
                None,
            ),
            Ok(None)
        ),
        "{label} try_spp_group_delay_for_state_s(Some)"
    );
    assert!(
        matches!(
            source
                .try_spp_group_delay_for_state_s(sat, t_state, None, selection_epoch, code, None,),
            Ok(None)
        ),
        "{label} try_spp_group_delay_for_state_s(None)"
    );
    assert_eq!(
        source.position_clock_group_delay_at_j2000_s(sat, t_state),
        None,
        "{label} pos_clk_gd"
    );
    assert!(
        matches!(
            source.try_position_clock_group_delay_at_j2000_s(sat, t_state),
            Ok(None)
        ),
        "{label} try_pos_clk_gd"
    );
    assert!(
        matches!(
            source.try_position_clock_group_delay_selected_at_j2000_s(sat, t_state, t_rx_j2000_s),
            Ok(None)
        ),
        "{label} try_pos_clk_gd_sel"
    );
    assert!(
        matches!(
            source.try_position_clock_group_delay_selected_at_exact_epoch(
                sat,
                state_exact,
                t_rx_j2000_s
            ),
            Ok(None)
        ),
        "{label} try_pos_clk_gd_exact"
    );
    assert!(
        matches!(
            source.try_position_clock_group_delay_selected_at_epoch_query(
                sat,
                state_epoch,
                selection_epoch
            ),
            Ok(None)
        ),
        "{label} try_pos_clk_gd_query"
    );
    assert!(
        matches!(
            source.try_position_optional_clock_selected_at_j2000_s(sat, t_state, t_rx_j2000_s),
            Ok(None)
        ),
        "{label} try_pos_opt_clk"
    );
    assert!(
        matches!(
            source.try_position_clock_code_delay_selected_at_epoch_query(
                sat,
                state_epoch,
                selection_epoch,
                code
            ),
            Ok(None)
        ),
        "{label} try_pos_clk_code_delay_query"
    );
    assert!(
        matches!(
            source.try_position_clock_code_delay_at_j2000_s(sat, t_state, code),
            Ok(None)
        ),
        "{label} try_pos_clk_code_delay_scalar"
    );
    assert!(
        matches!(
            source.try_transmit_epoch_clock_s(sat, t_clock, t_rx_j2000_s),
            Ok(None)
        ),
        "{label} try_transmit_epoch_clock_s"
    );
    assert!(
        matches!(
            source.try_transmit_epoch_clock_at_exact_epoch(sat, clock_exact, t_rx_j2000_s),
            Ok(None)
        ),
        "{label} try_transmit_epoch_clock_at_exact_epoch"
    );
    assert!(
        matches!(
            source.try_transmit_epoch_clock_at_epoch_query(sat, clock_epoch, selection_epoch),
            Ok(None)
        ),
        "{label} try_transmit_epoch_clock_at_epoch_query"
    );
    assert!(
        matches!(
            source.try_transmit_epoch_clock_for_code_at_epoch_query(
                sat,
                clock_epoch,
                selection_epoch,
                code
            ),
            Ok(None)
        ),
        "{label} try_transmit_epoch_clock_for_code_at_epoch_query"
    );
    assert_eq!(
        source.ephemeris_variance_m2(sat, t_state, t_rx_j2000_s),
        0.0,
        "{label} variance_m2"
    );
    assert_eq!(
        source.ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch),
        0.0,
        "{label} variance_query"
    );
    assert_eq!(
        source.ephemeris_variance_for_code_at_epoch_query(sat, state_epoch, selection_epoch, code),
        0.0,
        "{label} variance_code"
    );
}

fn verify_declined_observable<S: ObservableEphemerisSource + ?Sized>(
    source: &S,
    sat: GnssSatelliteId,
    clock_epoch: &ExactEpochQuery,
    state_epoch: &ExactEpochQuery,
    t_rx_j2000_s: f64,
    code: PseudorangeCode,
    label: &str,
) {
    let t_state = state_epoch.j2000_seconds();
    let t_clock = clock_epoch.j2000_seconds();
    assert!(
        matches!(
            source.observable_state_at_j2000_s(sat, t_state),
            Err(ObservablesError::NoEphemeris)
        ),
        "{label} observable_state"
    );
    assert!(
        matches!(
            source.try_observable_state_at_j2000_s(sat, t_state),
            Err(ObservablesError::NoEphemeris)
        ),
        "{label} try_observable_state"
    );
    assert_eq!(
        ObservableEphemerisSource::single_frequency_group_delay_s(source, sat, t_state),
        None,
        "{label} obs sf_gd"
    );
    assert!(
        matches!(
            source.observable_state_group_delay_at_j2000_s(sat, t_state),
            Err(ObservablesError::NoEphemeris)
        ),
        "{label} obs_state_gd"
    );
    assert!(
        matches!(
            source.try_observable_state_group_delay_at_j2000_s(sat, t_state),
            Err(ObservablesError::NoEphemeris)
        ),
        "{label} try_obs_state_gd"
    );
    assert!(
        matches!(
            source.try_observable_state_group_delay_selected_at_j2000_s(sat, t_state, t_rx_j2000_s),
            Err(ObservablesError::NoEphemeris)
        ),
        "{label} try_obs_state_gd_sel"
    );
    assert!(
        matches!(
            source.try_observable_transmit_epoch_clock_s(sat, t_clock, t_rx_j2000_s),
            Err(ObservablesError::NoEphemeris)
        ),
        "{label} try_obs_tx_clk"
    );
    assert!(
        matches!(
            source.velocity_at_j2000_s(sat, t_state),
            Some(Err(ObservablesError::NoEphemeris))
        ),
        "{label} velocity_at_j2000_s"
    );
    assert!(
        matches!(
            source.velocity_selected_at_j2000_s(sat, t_state, t_rx_j2000_s),
            Some(Err(ObservablesError::NoEphemeris))
        ),
        "{label} velocity_selected_at_j2000_s"
    );
    assert!(
        matches!(
            source.velocity_selected_at_epoch_query(sat, state_epoch, t_rx_j2000_s),
            Err(ObservablesError::NoEphemeris)
        ),
        "{label} velocity_selected_at_epoch_query"
    );
    assert!(
        matches!(
            source.velocity_selected_for_code_at_epoch_query(sat, state_epoch, t_rx_j2000_s, code),
            Err(ObservablesError::NoEphemeris)
        ),
        "{label} velocity_selected_for_code_at_epoch_query"
    );
    let batch = source
        .observable_states_at_j2000_s(&[sat], &[t_state])
        .unwrap();
    assert!(matches!(
        batch.element_results[0],
        Err(ObservablesError::NoEphemeris)
    ));
    let shared = source.observable_states_at_shared_j2000_s(&[sat], t_state);
    assert!(matches!(
        shared.element_results[0],
        Err(ObservablesError::NoEphemeris)
    ));
}

#[allow(clippy::too_many_arguments)]
fn verify_all_solvers<S: EphemerisSource + ObservableEphemerisSource>(
    source: &S,
    ref_solutions: Option<&ReferenceSolutions>,
    inputs: &SolveInputs,
    dopplers: &[DopplerObservation],
    target_sats: [GnssSatelliteId; 2],
    rx_true: [f64; 3],
    rx_vel_true: [f64; 3],
    expected: ExpectedOutcome,
    label: &str,
) {
    let placement_map: BTreeMap<_, _> = inputs
        .observations
        .iter()
        .map(|o| (o.satellite_id, o.pseudorange_m))
        .collect();
    let dgnss_obs: Vec<_> = inputs
        .observations
        .iter()
        .map(|o| CodeObservation::new(o.satellite_id.to_string(), o.pseudorange_m))
        .collect();
    let fixed_iter_model = SppModelRecipe {
        range: RangeRecipe::SppMeasuredPseudorangeFixedIter,
        sagnac: SagnacRecipe::ClosedFormZRotation,
        frame: FrameRecipe::SppSkyfieldAuThreeIter,
        limited_troposphere_heights: true,
    };
    let mut fde_opts = FdeSppOptions::default();
    fde_opts.fde.raim.p_fa = 1.0e-150;
    let (multi_epochs, weighted_epoch, static_opts) = static_epochs_for(inputs);

    let res_solve = solve(source, inputs, false);
    let res_placed = solve_with_placement_pseudoranges(
        source,
        inputs,
        SppPlacementOptions::new(&placement_map),
        false,
    );
    let res_fixed_iter = crate::spp::test_support::solve_with_model_for_test(
        source,
        inputs,
        false,
        fixed_iter_model,
    );
    let res_canonical = estimate(
        EstimateInput::Spp {
            eph: source,
            inputs,
            with_geodetic: false,
            policy: SolvePolicy::default(),
        },
        EstimateOptions::new(StrategyId::Canonical {
            technique: Technique::Spp,
        }),
    );
    let res_trf = solve_with_solver(source, inputs, false, SolverRecipe::OwnedDeterministicTrf);
    let res_policy = solve_with_policy(source, inputs, false, SolvePolicy::default());
    let res_doppler_trf = solve_trust_region_with_doppler_velocity(source, inputs, dopplers, false);
    let res_doppler_estpos = solve_with_doppler_velocity(source, inputs, dopplers, false);
    let res_fde = fde_spp(source, inputs, false, &fde_opts);
    let res_dgnss_solve = dgnss_solve_position(
        source,
        rx_true,
        &dgnss_obs,
        &dgnss_obs,
        inputs.clone(),
        false,
    );
    let res_dgnss_prc = (inputs.pseudorange_code == PseudorangeCode::SingleFrequency)
        .then(|| pseudorange_corrections(source, rx_true, &dgnss_obs, inputs.t_rx_j2000_s));
    let res_static_multi = solve_static_without_influence(source, &multi_epochs, static_opts);
    let res_static_weighted = solve_static_without_influence(source, &weighted_epoch, static_opts);

    match expected {
        ExpectedOutcome::MissingGroupDelay => {
            assert_missing_spp(res_solve, &format!("{label} solve"));
            assert_missing_spp(res_placed, &format!("{label} placed"));
            assert_missing_spp(res_fixed_iter, &format!("{label} fixed_iter"));
            assert_missing_estimate(res_canonical, &format!("{label} canonical"));
            assert_missing_spp(res_trf, &format!("{label} solve_with_solver"));
            assert_missing_policy(res_policy, &format!("{label} solve_with_policy"));
            assert_missing_spp(
                res_doppler_trf.map(|s| s.receiver),
                &format!("{label} trf_doppler"),
            );
            assert_missing_spp(
                res_doppler_estpos.map(|s| s.receiver),
                &format!("{label} estpos_doppler"),
            );
            assert_missing_fde(res_fde, &format!("{label} fde_spp"));
            assert_missing_dgnss(res_dgnss_solve, &format!("{label} dgnss::solve_position"));
            if let Some(prc) = res_dgnss_prc {
                assert_missing_dgnss(prc, &format!("{label} dgnss::pseudorange_corrections"));
            }
            assert_missing_static(res_static_multi, &format!("{label} static_multi_epoch"));
            assert_missing_static(res_static_weighted, &format!("{label} static_weighted"));
        }
        ExpectedOutcome::Record(_) | ExpectedOutcome::NoEphemeris => {
            let refs = ref_solutions.expect("reference solutions for non-error outcome");
            let sol_solve = res_solve.unwrap_or_else(|e| panic!("{label} solve: {e:?}"));
            let sol_placed = res_placed.unwrap_or_else(|e| panic!("{label} placed: {e:?}"));
            let sol_fixed_iter =
                res_fixed_iter.unwrap_or_else(|e| panic!("{label} fixed_iter: {e:?}"));
            let EstimateOutput::Spp(sol_canonical) =
                res_canonical.unwrap_or_else(|e| panic!("{label} canonical: {e:?}"))
            else {
                panic!("{label} expected Spp output");
            };
            let sol_trf = res_trf.unwrap_or_else(|e| panic!("{label} trf: {e:?}"));
            let sol_policy = res_policy.unwrap_or_else(|e| panic!("{label} policy: {e:?}"));
            let sol_doppler_trf =
                res_doppler_trf.unwrap_or_else(|e| panic!("{label} doppler_trf: {e:?}"));
            let sol_doppler_estpos =
                res_doppler_estpos.unwrap_or_else(|e| panic!("{label} doppler_estpos: {e:?}"));
            let sol_fde = res_fde.unwrap_or_else(|e| panic!("{label} fde: {e:?}"));
            let sol_dgnss = res_dgnss_solve.unwrap_or_else(|e| panic!("{label} dgnss: {e:?}"));
            let sol_static_multi =
                res_static_multi.unwrap_or_else(|e| panic!("{label} static_multi_epoch: {e:?}"));
            let sol_static_weighted =
                res_static_weighted.unwrap_or_else(|e| panic!("{label} static_weighted: {e:?}"));

            assert_solution_bits_eq(&sol_solve, &refs.solve, &format!("{label} solve"));
            assert_solution_bits_eq(&sol_placed, &refs.placed, &format!("{label} placed"));
            assert_solution_bits_eq(
                &sol_fixed_iter,
                &refs.fixed_iter,
                &format!("{label} fixed_iter"),
            );
            assert_solution_bits_eq(
                &sol_canonical,
                &refs.canonical,
                &format!("{label} canonical"),
            );
            assert_solution_bits_eq(&sol_trf, &refs.trf, &format!("{label} trf"));
            assert_solution_bits_eq(&sol_policy, &refs.policy, &format!("{label} policy"));
            assert_solution_bits_eq(
                &sol_doppler_trf.receiver,
                &refs.doppler_trf_rx,
                &format!("{label} doppler_trf receiver"),
            );
            assert_solution_bits_eq(
                &sol_doppler_estpos.receiver,
                &refs.doppler_estpos_rx,
                &format!("{label} doppler_estpos receiver"),
            );
            assert_eq!(
                sol_doppler_trf
                    .velocity
                    .as_ref()
                    .unwrap()
                    .velocity_m_s
                    .map(f64::to_bits),
                refs.doppler_trf_vel.map(f64::to_bits),
                "{label} doppler_trf velocity bits"
            );
            assert_eq!(
                sol_doppler_estpos
                    .velocity
                    .as_ref()
                    .unwrap()
                    .velocity_m_s
                    .map(f64::to_bits),
                refs.doppler_estpos_vel.map(f64::to_bits),
                "{label} doppler_estpos velocity bits"
            );
            assert_solution_bits_eq(&sol_fde.solution, &refs.fde, &format!("{label} fde"));
            assert_solution_bits_eq(
                &sol_dgnss.solution,
                &refs.dgnss_solve,
                &format!("{label} dgnss"),
            );
            assert_static_bits_eq(
                &sol_static_multi,
                &refs.static_multi_epoch,
                &format!("{label} static_multi_epoch"),
            );
            assert_static_bits_eq(
                &sol_static_weighted,
                &refs.static_weighted,
                &format!("{label} static_weighted"),
            );

            if let Some(prc_res) = res_dgnss_prc {
                let prc = prc_res.unwrap_or_else(|e| panic!("{label} prc: {e:?}"));
                let ref_prc = refs.dgnss_prc.as_ref().unwrap();
                assert_eq!(
                    prc.iter()
                        .map(|(k, v)| (k.clone(), v.to_bits()))
                        .collect::<Vec<_>>(),
                    ref_prc
                        .iter()
                        .map(|(k, v)| (k.clone(), v.to_bits()))
                        .collect::<Vec<_>>(),
                    "{label} dgnss prc bits"
                );
            }

            let pos_err = sol_solve
                .position
                .as_array()
                .into_iter()
                .zip(rx_true)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(pos_err < 1.0e-2, "{label}: pos_err = {pos_err} m");
            let vel_err = sol_doppler_trf
                .velocity
                .as_ref()
                .unwrap()
                .velocity_m_s
                .into_iter()
                .zip(rx_vel_true)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(vel_err < 1.0e-2, "{label}: vel_err = {vel_err} m/s");
            for sat in target_sats {
                let expected_used = matches!(expected, ExpectedOutcome::Record(_));
                assert_eq!(
                    sol_solve.used_sats.contains(&sat),
                    expected_used,
                    "{label} target sat {sat} inclusion"
                );
            }
        }
    }
}

#[test]
fn modern_navigation_single_selection_matrix() {
    let fixture = FixtureData::build();
    let t_rx = fixture.t_rx_j2000_s;
    let selection_exact = ExactEpoch::from_j2000_seconds(t_rx).unwrap();
    let selection_epoch = selection_exact.query();
    let clock_exact = ExactEpoch::from_j2000_seconds(t_rx - 0.093_75).unwrap();
    let clock_epoch = clock_exact.query();
    let state_exact = ExactEpoch::from_j2000_seconds(t_rx - 0.062_5).unwrap();
    let state_epoch = state_exact.query();
    let rtklib_epoch = RtklibEpoch::from_binary_seconds(t_rx).unwrap();

    // 1) Confirm all 19 equal-frequency BeiDou pairs are rejected and collect the 62 valid pairs.
    let mut valid_bds_pairs = Vec::new();
    let mut rejected_equal_freq = 0usize;
    let mut probe_store = BroadcastStore::new(Vec::new()).unwrap();
    for first in ALL_BEIDOU_SIGNALS {
        for second in ALL_BEIDOU_SIGNALS {
            if first.frequency_hz() == second.frequency_hz() {
                assert!(probe_store.set_beidou_spp_signals(first, second).is_err());
                rejected_equal_freq += 1;
            } else {
                assert!(probe_store.set_beidou_spp_signals(first, second).is_ok());
                valid_bds_pairs.push((first, second));
            }
        }
    }
    assert_eq!(rejected_equal_freq, 19);
    assert_eq!(valid_bds_pairs.len(), 62);

    // 2) Precompute unique fingerprints for every single record kind & confirm mutual distinctness.
    let mut fingerprints: BTreeMap<(GnssSatelliteId, RecordKind), RecordFingerprint> =
        BTreeMap::new();
    let bds_records = [
        (
            RecordKind::D1,
            (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
            PseudorangeCode::SingleFrequency,
        ),
        (
            RecordKind::Cnv1,
            (BeidouSppSignal::B1cPilot, BeidouSppSignal::B3i),
            PseudorangeCode::SingleFrequency,
        ),
        (
            RecordKind::Cnv2,
            (BeidouSppSignal::B2aData, BeidouSppSignal::B3i),
            PseudorangeCode::SingleFrequency,
        ),
        (
            RecordKind::Cnv3,
            (BeidouSppSignal::B2bI, BeidouSppSignal::B3i),
            PseudorangeCode::SingleFrequency,
        ),
    ];
    for (rec_kind, sigs, code) in bds_records {
        let single = fixture.build_single_record_store(rec_kind, sigs);
        for sat in fixture.bds_sats {
            let fp = read_fingerprint(
                &single,
                sat,
                &clock_epoch,
                &state_epoch,
                &selection_epoch,
                t_rx,
                code,
                true,
            );
            fingerprints.insert((sat, rec_kind), fp);
        }
    }
    let navic_records = [
        (RecordKind::Lnav, PseudorangeCode::SingleFrequency, true),
        (RecordKind::L1nv, PseudorangeCode::SingleFrequency, true),
        (
            RecordKind::L1nvNoRsf,
            PseudorangeCode::SingleFrequency,
            false,
        ),
        (RecordKind::L1nvNoTgd, PseudorangeCode::IonosphereFree, true),
    ];
    for (rec_kind, code, has_code_delay) in navic_records {
        let single = fixture
            .build_single_record_store(rec_kind, (BeidouSppSignal::B1i, BeidouSppSignal::B3i));
        for sat in fixture.navic_sats {
            let fp = read_fingerprint(
                &single,
                sat,
                &clock_epoch,
                &state_epoch,
                &selection_epoch,
                t_rx,
                code,
                has_code_delay,
            );
            fingerprints.insert((sat, rec_kind), fp);
        }
    }
    for sat in fixture.bds_sats {
        let kinds = [
            RecordKind::D1,
            RecordKind::Cnv1,
            RecordKind::Cnv2,
            RecordKind::Cnv3,
        ];
        for i in 0..kinds.len() {
            for j in (i + 1)..kinds.len() {
                let a = &fingerprints[&(sat, kinds[i])];
                let b = &fingerprints[&(sat, kinds[j])];
                let pos_dist = a
                    .position_m
                    .iter()
                    .zip(b.position_m)
                    .map(|(x, y)| (x - y) * (x - y))
                    .sum::<f64>()
                    .sqrt();
                let vel_dist = a
                    .velocity_m_s
                    .iter()
                    .zip(b.velocity_m_s)
                    .map(|(x, y)| (x - y) * (x - y))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    pos_dist > 100_000.0,
                    "{sat} {:?} vs {:?}: {pos_dist} m",
                    kinds[i],
                    kinds[j]
                );
                assert!(
                    vel_dist > 10.0,
                    "{sat} {:?} vs {:?}: {vel_dist} m/s",
                    kinds[i],
                    kinds[j]
                );
                assert!((a.tx_clock_s - b.tx_clock_s).abs() > 5.0e-5);
                assert!((a.clock_s - b.clock_s).abs() > 5.0e-5);
                if kinds[i] == RecordKind::D1 {
                    assert_ne!(a.variance_m2.to_bits(), b.variance_m2.to_bits());
                }
            }
        }
    }
    for sat in fixture.navic_sats {
        let a = &fingerprints[&(sat, RecordKind::Lnav)];
        let b = &fingerprints[&(sat, RecordKind::L1nv)];
        let pos_dist = a
            .position_m
            .iter()
            .zip(b.position_m)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();
        let vel_dist = a
            .velocity_m_s
            .iter()
            .zip(b.velocity_m_s)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();
        assert!(pos_dist > 100_000.0);
        assert!(vel_dist > 10.0);
        assert!((a.tx_clock_s - b.tx_clock_s).abs() > 5.0e-5);
        assert_ne!(a.variance_m2.to_bits(), b.variance_m2.to_bits());
    }

    let empty_ssr = Arc::new(SsrCorrectionStore::new());
    let ssr_fallback_policy = SsrFallbackPolicy {
        on_missing_correction: MissingCorrectionAction::FallBackToBroadcast,
        ..Default::default()
    };
    let empty_sbas = Arc::new(SbasCorrectionStore::new());
    let sbas_geo = GnssSatelliteId {
        system: GnssSystem::Sbas,
        prn: 120,
    };
    let scenario_product = ScenarioExternalProduct {
        kind: ScenarioExternalProductKind::Broadcast,
        product_id: "broadcast".into(),
        content_digest: "broadcast".into(),
    };

    let all_sats_for = |sys: GnssSystem| -> Vec<GnssSatelliteId> {
        let mut sats: Vec<_> = fixture.gps_records.iter().map(|r| r.satellite_id).collect();
        if sys == GnssSystem::BeiDou {
            sats.extend_from_slice(&fixture.bds_sats);
        } else {
            sats.extend_from_slice(&fixture.navic_sats);
        }
        sats
    };

    let default_navic_pair = [(BeidouSppSignal::B1i, BeidouSppSignal::B3i)];

    // Precompute the compact set of distinct single-record delays, synthesized
    // observations, and reference solver solutions across all 10 stores so the
    // parallel per-store matrix verifies every store, every signal pair, both
    // codes, both preferences, every implementing source type, every trait
    // method, and all 13 solvers without repeating identical reference solves.
    type SignalKey = Option<(u8, Option<u8>)>;
    type SignalPair = (BeidouSppSignal, BeidouSppSignal);
    type DelayKey = (GnssSatelliteId, RecordKind, SignalKey, bool);
    type SynthKey = (GnssSystem, Option<RecordKind>, SignalKey, bool, bool);
    type RefSolKey = (SourceKind, GnssSystem, Option<RecordKind>, SignalKey, bool);
    let mut delay_keys: BTreeMap<DelayKey, SignalPair> = BTreeMap::new();
    let mut synth_keys: BTreeMap<SynthKey, SignalPair> = BTreeMap::new();
    let mut ref_sol_keys: BTreeMap<RefSolKey, SignalPair> = BTreeMap::new();

    for store_kind in StoreKind::ALL {
        let sys = store_kind.system();
        let target_sats = if sys == GnssSystem::BeiDou {
            fixture.bds_sats
        } else {
            fixture.navic_sats
        };
        let pairs: &[(BeidouSppSignal, BeidouSppSignal)] = if sys == GnssSystem::BeiDou {
            &valid_bds_pairs
        } else {
            &default_navic_pair
        };
        for &signals in pairs {
            for code in [
                PseudorangeCode::SingleFrequency,
                PseudorangeCode::IonosphereFree,
            ] {
                let is_if = code == PseudorangeCode::IonosphereFree;
                for pref in [
                    NavMessagePreference::PreferLegacy,
                    NavMessagePreference::PreferModern,
                ] {
                    // Also cache SF-selected record's SF delay and `code` delay (when supported).
                    if let ExpectedOutcome::Record(sf_rec) = expected_outcome(
                        store_kind,
                        signals,
                        PseudorangeCode::SingleFrequency,
                        pref,
                        true,
                        true,
                    ) {
                        let sf_sk = effective_signal_key(sys, Some(sf_rec), signals, false);
                        for sat in target_sats {
                            delay_keys
                                .entry((sat, sf_rec, sf_sk, false))
                                .or_insert(signals);
                        }
                        if is_if && record_supports_code(sf_rec, signals, code) {
                            let sf_if_sk = effective_signal_key(sys, Some(sf_rec), signals, true);
                            for sat in target_sats {
                                delay_keys
                                    .entry((sat, sf_rec, sf_if_sk, true))
                                    .or_insert(signals);
                            }
                        }
                    }

                    for source_kind in SourceKind::ALL {
                        let exp = expected_outcome(
                            store_kind,
                            signals,
                            code,
                            pref,
                            true,
                            source_kind.code_aware(),
                        );
                        let rec_opt = match exp {
                            ExpectedOutcome::Record(r) => Some(r),
                            ExpectedOutcome::MissingGroupDelay | ExpectedOutcome::NoEphemeris => {
                                None
                            }
                        };
                        let sk = effective_signal_key(sys, rec_opt, signals, is_if);
                        synth_keys
                            .entry((sys, rec_opt, sk, is_if, source_kind.native_placement()))
                            .or_insert(signals);
                        if let ExpectedOutcome::Record(rec) = exp {
                            for sat in target_sats {
                                delay_keys.entry((sat, rec, sk, is_if)).or_insert(signals);
                            }
                        }
                        if !matches!(exp, ExpectedOutcome::MissingGroupDelay) {
                            ref_sol_keys
                                .entry((source_kind, sys, rec_opt, sk, is_if))
                                .or_insert(signals);
                        }
                    }
                    if !is_if {
                        let exp_rtk =
                            expected_outcome(store_kind, signals, code, pref, false, true);
                        let rtk_rec = match exp_rtk {
                            ExpectedOutcome::Record(r) => Some(r),
                            ExpectedOutcome::MissingGroupDelay | ExpectedOutcome::NoEphemeris => {
                                None
                            }
                        };
                        let sk = effective_signal_key(sys, rtk_rec, signals, false);
                        synth_keys
                            .entry((sys, rtk_rec, sk, false, true))
                            .or_insert(signals);
                    }
                }
            }
        }
    }

    let delay_cache: BTreeMap<DelayKey, Option<f64>> = delay_keys
        .into_iter()
        .map(|((sat, rec, sk, is_if), signals)| {
            let code = if is_if {
                PseudorangeCode::IonosphereFree
            } else {
                PseudorangeCode::SingleFrequency
            };
            let ref_s = fixture.build_single_record_store(rec, signals);
            let delay = ref_s
                .try_position_clock_code_delay_selected_at_epoch_query(
                    sat,
                    &state_epoch,
                    &selection_epoch,
                    code,
                )
                .unwrap()
                .unwrap()
                .value
                .2;
            ((sat, rec, sk, is_if), delay)
        })
        .collect();

    let synth_list: Vec<_> = synth_keys.into_iter().collect();
    let synth_cache: BTreeMap<SynthKey, (SolveInputs, Vec<DopplerObservation>)> =
        std::thread::scope(|scope| {
            let chunks = synth_list.len().div_ceil(6).max(1);
            let handles: Vec<_> = synth_list
                .chunks(chunks)
                .map(|chunk| {
                    scope.spawn(|| {
                        chunk
                            .iter()
                            .map(|&((sys, rec_opt, sk, is_if, native), signals)| {
                                let code = if is_if {
                                    PseudorangeCode::IonosphereFree
                                } else {
                                    PseudorangeCode::SingleFrequency
                                };
                                let sats_all = all_sats_for(sys);
                                let ref_store = match rec_opt {
                                    Some(rec) => fixture.build_single_record_store(rec, signals),
                                    None => {
                                        fixture.build_stripped_store(StoreKind::Cnv1Only, signals)
                                    }
                                };
                                let built = if native {
                                    synthesize_observations_and_dopplers(
                                        &ref_store, &fixture, &sats_all, code,
                                    )
                                } else {
                                    let non_native =
                                        SsrCorrectedEphemeris::new(&ref_store, empty_ssr.as_ref())
                                            .with_fallback(ssr_fallback_policy.clone());
                                    synthesize_observations_and_dopplers(
                                        &non_native,
                                        &fixture,
                                        &sats_all,
                                        code,
                                    )
                                };
                                ((sys, rec_opt, sk, is_if, native), built)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });

    let ref_sol_list: Vec<_> = ref_sol_keys.into_iter().collect();
    let ref_sol_cache: BTreeMap<RefSolKey, ReferenceSolutions> = std::thread::scope(|scope| {
        let chunks = ref_sol_list.len().div_ceil(6).max(1);
        let handles: Vec<_> = ref_sol_list
            .chunks(chunks)
            .map(|chunk| {
                scope.spawn(|| {
                    chunk
                        .iter()
                        .map(|&((source_kind, sys, rec_opt, sk, is_if), signals)| {
                            let (src_inputs, src_dopplers) = &synth_cache
                                [&(sys, rec_opt, sk, is_if, source_kind.native_placement())];
                            let rs = match rec_opt {
                                Some(rec) => fixture.build_single_record_store(rec, signals),
                                None => fixture.build_stripped_store(StoreKind::Cnv1Only, signals),
                            };
                            let sols = match source_kind {
                                SourceKind::Broadcast => run_reference_solvers(
                                    &rs,
                                    src_inputs,
                                    src_dopplers,
                                    fixture.rx_true,
                                ),
                                SourceKind::SsrFallback => {
                                    let rs_ssr =
                                        SsrCorrectedEphemeris::new(&rs, empty_ssr.as_ref())
                                            .with_fallback(ssr_fallback_policy.clone());
                                    run_reference_solvers(
                                        &rs_ssr,
                                        src_inputs,
                                        src_dopplers,
                                        fixture.rx_true,
                                    )
                                }
                                SourceKind::SbasMixed => {
                                    let rs_sbas = SbasCorrectedEphemeris::new(
                                        &rs,
                                        empty_sbas.as_ref(),
                                        sbas_geo,
                                    )
                                    .with_mode(SbasSolveMode::MixedAugmentation);
                                    run_reference_solvers(
                                        &rs_sbas,
                                        src_inputs,
                                        src_dopplers,
                                        fixture.rx_true,
                                    )
                                }
                                SourceKind::WrapperDefaults => {
                                    let rs_w = WrapperDefaults(&rs);
                                    run_reference_solvers(
                                        &rs_w,
                                        src_inputs,
                                        src_dopplers,
                                        fixture.rx_true,
                                    )
                                }
                            };
                            ((source_kind, sys, rec_opt, sk, is_if), sols)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });

    struct StoreStats {
        pairs: usize,
        ok: usize,
        missing: usize,
        no_eph: usize,
        configs: usize,
        ephemeris_method_sweeps: usize,
        observable_method_sweeps: usize,
        solver_invocations: usize,
        default_bit_exact_checks: usize,
    }

    let run_store = |store_kind: StoreKind| -> StoreStats {
        let sys = store_kind.system();
        let target_sats = if sys == GnssSystem::BeiDou {
            fixture.bds_sats
        } else {
            fixture.navic_sats
        };
        let pairs: &[(BeidouSppSignal, BeidouSppSignal)] = if sys == GnssSystem::BeiDou {
            &valid_bds_pairs
        } else {
            &default_navic_pair
        };

        let mut store_ok_count = 0usize;
        let mut store_missing_count = 0usize;
        let mut store_no_eph_count = 0usize;
        let mut configs = 0usize;
        let mut ephemeris_method_sweeps = 0usize;
        let mut observable_method_sweeps = 0usize;
        let mut solver_invocations = 0usize;
        let mut default_bit_exact_checks = 0usize;

        for &signals in pairs {
            for code in [
                PseudorangeCode::SingleFrequency,
                PseudorangeCode::IonosphereFree,
            ] {
                let is_if = code == PseudorangeCode::IonosphereFree;
                for pref in [
                    NavMessagePreference::PreferLegacy,
                    NavMessagePreference::PreferModern,
                ] {
                    configs += 1;
                    let store = Arc::new(fixture.build_store(store_kind, signals, pref));
                    let ssr = SsrCorrectedEphemeris::new(store.as_ref(), empty_ssr.as_ref())
                        .with_fallback(ssr_fallback_policy.clone());
                    let ssr_owned =
                        SsrCorrectedEphemerisOwned::new(store.clone(), empty_ssr.clone())
                            .with_fallback(ssr_fallback_policy.clone());
                    let sbas =
                        SbasCorrectedEphemeris::new(store.as_ref(), empty_sbas.as_ref(), sbas_geo)
                            .with_mode(SbasSolveMode::MixedAugmentation);
                    let sbas_owned = SbasCorrectedEphemerisOwned::new(
                        store.clone(),
                        empty_sbas.clone(),
                        sbas_geo,
                    )
                    .with_mode(SbasSolveMode::MixedAugmentation);
                    let rinex_spp = RinexSppSource::new(store.as_ref());
                    let ut1_tracked = Ut1Tracked::new(store.as_ref());
                    let memo = TransmitStateMemo::new(store.as_ref(), 8);
                    let obs_clk = ObservableClockSource::new(store.as_ref());
                    let declared =
                        DeclaredScenarioSource::new(store.as_ref(), scenario_product.clone());
                    let transcript = SourceTranscript::new(store.as_ref());
                    let wrapper_store = WrapperDefaults(store.as_ref());
                    let wrapper_ssr = WrapperDefaults(&ssr);
                    let wrapper_sbas = WrapperDefaults(&sbas);

                    let sf_selected_rec = selected_record_kind(
                        store_kind,
                        signals,
                        PseudorangeCode::SingleFrequency,
                        pref,
                        true,
                        true,
                    );
                    let code_selected_rec =
                        selected_record_kind(store_kind, signals, code, pref, true, true);
                    let sf_outcome = expected_outcome(
                        store_kind,
                        signals,
                        PseudorangeCode::SingleFrequency,
                        pref,
                        true,
                        true,
                    );
                    let expected_native =
                        expected_outcome(store_kind, signals, code, pref, true, true);
                    let expected_wrapper =
                        expected_outcome(store_kind, signals, code, pref, true, false);
                    match expected_native {
                        ExpectedOutcome::Record(_) => store_ok_count += 1,
                        ExpectedOutcome::MissingGroupDelay => store_missing_count += 1,
                        ExpectedOutcome::NoEphemeris => store_no_eph_count += 1,
                    }

                    // A) Every method of `EphemerisSource` (14 source instances across all 12
                    //    implementing types) and `ObservableEphemerisSource` (11 instances) for
                    //    BOTH target satellites.
                    for sat in target_sats {
                        let expected_sf_delay_s = match sf_outcome {
                            ExpectedOutcome::Record(rec) => {
                                let sk = effective_signal_key(sys, Some(rec), signals, false);
                                delay_cache[&(sat, rec, sk, false)]
                            }
                            _ => None,
                        };
                        let expected_code_delay_s = match expected_native {
                            ExpectedOutcome::Record(rec) => {
                                let sk = effective_signal_key(sys, Some(rec), signals, is_if);
                                delay_cache[&(sat, rec, sk, is_if)]
                            }
                            _ => None,
                        };
                        let expected_sf_rec_code_delay_s = match sf_outcome {
                            ExpectedOutcome::Record(sf_rec) => {
                                if !is_if {
                                    expected_sf_delay_s
                                } else if record_supports_code(sf_rec, signals, code) {
                                    let sk = effective_signal_key(sys, Some(sf_rec), signals, true);
                                    delay_cache[&(sat, sf_rec, sk, true)]
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };

                        let base_label = format!(
                            "{} {:?} {:?} {:?} {sat}",
                            store_kind.name(),
                            signals,
                            code,
                            pref
                        );
                        let code_aware_spec = EphemerisMethodSpec {
                            sat,
                            clock_exact,
                            clock_epoch: &clock_epoch,
                            state_exact,
                            state_epoch: &state_epoch,
                            selection_epoch: &selection_epoch,
                            t_rx_j2000_s: t_rx,
                            code,
                            sf_selected_rec,
                            code_selected_rec,
                            sf_outcome,
                            code_outcome: expected_native,
                            expected_sf_delay_s,
                            expected_code_delay_s,
                            expected_sf_rec_code_delay_s,
                            code_aware: true,
                            is_observable_clock_adapter: false,
                            has_variance: true,
                            fingerprints: &fingerprints,
                        };
                        let wrapper_spec = EphemerisMethodSpec {
                            code_selected_rec: sf_selected_rec,
                            code_outcome: expected_wrapper,
                            expected_code_delay_s: expected_sf_rec_code_delay_s,
                            code_aware: false,
                            ..code_aware_spec
                        };
                        let obs_clk_spec = EphemerisMethodSpec {
                            code_selected_rec: sf_selected_rec,
                            code_outcome: sf_outcome,
                            expected_code_delay_s: expected_sf_delay_s,
                            code_aware: false,
                            is_observable_clock_adapter: true,
                            has_variance: false,
                            ..code_aware_spec
                        };

                        let code_aware_ephemeris: [(&str, &dyn EphemerisSource); 10] = [
                            ("BroadcastStore", store.as_ref()),
                            ("SsrCorrectedEphemeris", &ssr),
                            ("SsrCorrectedEphemerisOwned", &ssr_owned),
                            ("SbasCorrectedEphemeris", &sbas),
                            ("SbasCorrectedEphemerisOwned", &sbas_owned),
                            ("RinexSppSource", &rinex_spp),
                            ("Ut1Tracked", &ut1_tracked),
                            ("TransmitStateMemo", &memo),
                            ("DeclaredScenarioSource", &declared),
                            ("SourceTranscript", &transcript),
                        ];
                        for (name, src) in code_aware_ephemeris {
                            verify_all_ephemeris_methods(
                                src,
                                &code_aware_spec,
                                &format!("{base_label} {name}"),
                            );
                            ephemeris_method_sweeps += 1;
                        }
                        verify_all_ephemeris_methods(
                            &obs_clk,
                            &obs_clk_spec,
                            &format!("{base_label} ObservableClockSource"),
                        );
                        ephemeris_method_sweeps += 1;
                        let wrapper_ephemeris: [(&str, &dyn EphemerisSource); 3] = [
                            ("WrapperDefaults(Broadcast)", &wrapper_store),
                            ("WrapperDefaults(Ssr)", &wrapper_ssr),
                            ("WrapperDefaults(Sbas)", &wrapper_sbas),
                        ];
                        for (name, src) in wrapper_ephemeris {
                            verify_all_ephemeris_methods(
                                src,
                                &wrapper_spec,
                                &format!("{base_label} {name}"),
                            );
                            ephemeris_method_sweeps += 1;
                        }

                        let code_aware_observable: [(&str, &dyn ObservableEphemerisSource); 8] = [
                            ("BroadcastStore", store.as_ref()),
                            ("SsrCorrectedEphemeris", &ssr),
                            ("SsrCorrectedEphemerisOwned", &ssr_owned),
                            ("SbasCorrectedEphemeris", &sbas),
                            ("SbasCorrectedEphemerisOwned", &sbas_owned),
                            ("Ut1Tracked", &ut1_tracked),
                            ("DeclaredScenarioSource", &declared),
                            ("SourceTranscript", &transcript),
                        ];
                        for (name, src) in code_aware_observable {
                            verify_all_observable_methods(
                                src,
                                &code_aware_spec,
                                &format!("{base_label} {name}"),
                            );
                            observable_method_sweeps += 1;
                        }
                        let wrapper_observable: [(&str, &dyn ObservableEphemerisSource); 3] = [
                            ("WrapperDefaults(Broadcast)", &wrapper_store),
                            ("WrapperDefaults(Ssr)", &wrapper_ssr),
                            ("WrapperDefaults(Sbas)", &wrapper_sbas),
                        ];
                        for (name, src) in wrapper_observable {
                            verify_all_observable_methods(
                                src,
                                &wrapper_spec,
                                &format!("{base_label} {name}"),
                            );
                            observable_method_sweeps += 1;
                        }
                    }

                    // Native RTKLIB placement (`rtklib_placed_satellite`,
                    // `try_rtklib_placed_satellite`, `try_rtklib_placed_satellite_for_code`)
                    // across BroadcastStore and all forwarding wrappers.
                    let single_ref_store = match expected_native {
                        ExpectedOutcome::Record(rec) => {
                            Some(fixture.build_single_record_store(rec, signals))
                        }
                        ExpectedOutcome::NoEphemeris => {
                            Some(fixture.build_stripped_store(store_kind, signals))
                        }
                        ExpectedOutcome::MissingGroupDelay => None,
                    };
                    let single_sf_ref_store = match sf_outcome {
                        ExpectedOutcome::Record(rec) => {
                            Some(fixture.build_single_record_store(rec, signals))
                        }
                        ExpectedOutcome::NoEphemeris => {
                            Some(fixture.build_stripped_store(store_kind, signals))
                        }
                        ExpectedOutcome::MissingGroupDelay => None,
                    };
                    let placement_sources: [(&str, &dyn EphemerisSource, bool); 6] = [
                        ("BroadcastStore", store.as_ref(), true),
                        ("Ut1Tracked", &ut1_tracked, true),
                        ("TransmitStateMemo", &memo, true),
                        ("RinexSppSource", &rinex_spp, false),
                        ("DeclaredScenarioSource", &declared, false),
                        ("SourceTranscript", &transcript, false),
                    ];
                    for sat in target_sats {
                        for (src_name, src, supports_broadcast_placed) in placement_sources {
                            if supports_broadcast_placed {
                                let placed_sf_opt =
                                    src.rtklib_placed_satellite(sat, rtklib_epoch, 22_000_000.0);
                                match sf_outcome {
                                    ExpectedOutcome::Record(_) => {
                                        let p = placed_sf_opt.unwrap();
                                        let ref_p = single_sf_ref_store
                                            .as_ref()
                                            .unwrap()
                                            .rtklib_placed_satellite(
                                                sat,
                                                rtklib_epoch,
                                                22_000_000.0,
                                            )
                                            .unwrap();
                                        assert_eq!(
                                            p.position_m.map(f64::to_bits),
                                            ref_p.position_m.map(f64::to_bits),
                                            "{src_name} rtklib_placed_satellite pos"
                                        );
                                        assert_eq!(
                                            p.code_delay_m.to_bits(),
                                            ref_p.code_delay_m.to_bits(),
                                            "{src_name} rtklib_placed_satellite delay"
                                        );
                                    }
                                    ExpectedOutcome::MissingGroupDelay
                                    | ExpectedOutcome::NoEphemeris => {
                                        assert!(
                                            placed_sf_opt.is_none(),
                                            "{src_name} rtklib_placed_satellite"
                                        );
                                    }
                                }
                            }
                            let try_sf =
                                src.try_rtklib_placed_satellite(sat, rtklib_epoch, 22_000_000.0);
                            match sf_outcome {
                                ExpectedOutcome::Record(_) => {
                                    let p = try_sf.unwrap().unwrap();
                                    let ref_p = single_sf_ref_store
                                        .as_ref()
                                        .unwrap()
                                        .try_rtklib_placed_satellite(
                                            sat,
                                            rtklib_epoch,
                                            22_000_000.0,
                                        )
                                        .unwrap()
                                        .unwrap();
                                    assert_eq!(
                                        p.position_m.map(f64::to_bits),
                                        ref_p.position_m.map(f64::to_bits),
                                        "{src_name} try_rtklib_placed_satellite pos"
                                    );
                                    assert_eq!(
                                        p.code_delay_m.to_bits(),
                                        ref_p.code_delay_m.to_bits(),
                                        "{src_name} try_rtklib_placed_satellite delay"
                                    );
                                }
                                ExpectedOutcome::MissingGroupDelay => {
                                    assert!(
                                        matches!(
                                            try_sf,
                                            Err(SppError::InvalidInput {
                                                kind: SppInputErrorKind::Missing,
                                                ..
                                            })
                                        ),
                                        "{src_name} try_rtklib_placed_satellite"
                                    );
                                }
                                ExpectedOutcome::NoEphemeris => {
                                    assert!(
                                        matches!(try_sf, Ok(None)),
                                        "{src_name} try_rtklib_placed_satellite"
                                    );
                                }
                            }

                            let placed = src.try_rtklib_placed_satellite_for_code(
                                sat,
                                rtklib_epoch,
                                22_000_000.0,
                                code,
                            );
                            match expected_native {
                                ExpectedOutcome::Record(_) => {
                                    let p = placed.unwrap().unwrap();
                                    let ref_p = single_ref_store
                                        .as_ref()
                                        .unwrap()
                                        .try_rtklib_placed_satellite_for_code(
                                            sat,
                                            rtklib_epoch,
                                            22_000_000.0,
                                            code,
                                        )
                                        .unwrap()
                                        .unwrap();
                                    assert_eq!(
                                        p.position_m.map(f64::to_bits),
                                        ref_p.position_m.map(f64::to_bits),
                                        "{src_name} placed_for_code pos"
                                    );
                                    assert_eq!(p.clock_s.to_bits(), ref_p.clock_s.to_bits());
                                    assert_eq!(
                                        p.variance_m2.to_bits(),
                                        ref_p.variance_m2.to_bits()
                                    );
                                    assert_eq!(p.unhealthy, ref_p.unhealthy);
                                    match code {
                                        PseudorangeCode::SingleFrequency => assert_eq!(
                                            p.code_delay_m.to_bits(),
                                            ref_p.code_delay_m.to_bits()
                                        ),
                                        PseudorangeCode::IonosphereFree
                                            if sys == GnssSystem::BeiDou =>
                                        {
                                            assert_eq!(
                                                p.beidou_if_code_delay_m.to_bits(),
                                                ref_p.beidou_if_code_delay_m.to_bits()
                                            )
                                        }
                                        PseudorangeCode::IonosphereFree => {}
                                    }
                                }
                                ExpectedOutcome::MissingGroupDelay => {
                                    assert!(
                                        matches!(
                                            placed,
                                            Err(SppError::InvalidInput {
                                                kind: SppInputErrorKind::Missing,
                                                ..
                                            })
                                        ),
                                        "{src_name} placed_for_code missing"
                                    );
                                }
                                ExpectedOutcome::NoEphemeris => {
                                    assert!(
                                        matches!(placed, Ok(None)),
                                        "{src_name} placed_for_code none"
                                    );
                                }
                            }
                        }
                    }

                    let label =
                        format!("{} {:?} {:?} {:?}", store_kind.name(), signals, code, pref);

                    // B) ALL 13 solvers (including multi-epoch and weighted `solve_static` and
                    //    `dgnss::pseudorange_corrections`) across ALL 4 `SourceKind`s for EVERY
                    //    store, signal pair, code, and preference.
                    for source_kind in SourceKind::ALL {
                        let exp = expected_outcome(
                            store_kind,
                            signals,
                            code,
                            pref,
                            true,
                            source_kind.code_aware(),
                        );
                        let rec_opt = match exp {
                            ExpectedOutcome::Record(r) => Some(r),
                            ExpectedOutcome::MissingGroupDelay | ExpectedOutcome::NoEphemeris => {
                                None
                            }
                        };
                        let sk = effective_signal_key(sys, rec_opt, signals, is_if);
                        let (src_inputs, src_dopplers) = &synth_cache
                            [&(sys, rec_opt, sk, is_if, source_kind.native_placement())];
                        let ref_sols = if matches!(exp, ExpectedOutcome::MissingGroupDelay) {
                            None
                        } else {
                            Some(&ref_sol_cache[&(source_kind, sys, rec_opt, sk, is_if)])
                        };

                        let src_label = format!("{label} {source_kind:?}");
                        match source_kind {
                            SourceKind::Broadcast => verify_all_solvers(
                                store.as_ref(),
                                ref_sols,
                                src_inputs,
                                src_dopplers,
                                target_sats,
                                fixture.rx_true,
                                fixture.rx_vel_true,
                                exp,
                                &src_label,
                            ),
                            SourceKind::SsrFallback => verify_all_solvers(
                                &ssr,
                                ref_sols,
                                src_inputs,
                                src_dopplers,
                                target_sats,
                                fixture.rx_true,
                                fixture.rx_vel_true,
                                exp,
                                &src_label,
                            ),
                            SourceKind::SbasMixed => verify_all_solvers(
                                &sbas,
                                ref_sols,
                                src_inputs,
                                src_dopplers,
                                target_sats,
                                fixture.rx_true,
                                fixture.rx_vel_true,
                                exp,
                                &src_label,
                            ),
                            SourceKind::WrapperDefaults => verify_all_solvers(
                                &wrapper_store,
                                ref_sols,
                                src_inputs,
                                src_dopplers,
                                target_sats,
                                fixture.rx_true,
                                fixture.rx_vel_true,
                                exp,
                                &src_label,
                            ),
                        }
                        solver_invocations += if is_if { 12 } else { 13 };
                    }

                    // C) `solve_rtklib` (SingleFrequency only, honor_preference = false).
                    if !is_if {
                        let exp_rtklib =
                            expected_outcome(store_kind, signals, code, pref, false, true);
                        let rtk_rec_opt = match exp_rtklib {
                            ExpectedOutcome::Record(r) => Some(r),
                            ExpectedOutcome::MissingGroupDelay | ExpectedOutcome::NoEphemeris => {
                                None
                            }
                        };
                        let rtk_sk = effective_signal_key(sys, rtk_rec_opt, signals, false);
                        let (rtk_inputs, _) =
                            &synth_cache[&(sys, rtk_rec_opt, rtk_sk, false, true)];
                        let res_rtklib = solve_rtklib(
                            store.as_ref(),
                            rtk_inputs,
                            rtklib_epoch,
                            RtklibSppOptions::default(),
                        );
                        match exp_rtklib {
                            ExpectedOutcome::MissingGroupDelay => {
                                assert_eq!(
                                    res_rtklib.unwrap_err(),
                                    RtklibSppError::MissingGroupDelay,
                                    "{label} solve_rtklib"
                                );
                            }
                            ExpectedOutcome::Record(rec) => {
                                let mut ref_store = fixture.build_single_record_store(rec, signals);
                                ref_store
                                    .set_message_preference(NavMessagePreference::PreferLegacy);
                                let actual = res_rtklib.unwrap();
                                let expected_rtk = solve_rtklib(
                                    &ref_store,
                                    rtk_inputs,
                                    rtklib_epoch,
                                    RtklibSppOptions::default(),
                                )
                                .unwrap();
                                assert_eq!(
                                    actual.position_m.map(f64::to_bits),
                                    expected_rtk.position_m.map(f64::to_bits),
                                    "{label} solve_rtklib pos"
                                );
                                assert_eq!(
                                    actual
                                        .variances_m2
                                        .iter()
                                        .map(|v| v.to_bits())
                                        .collect::<Vec<_>>(),
                                    expected_rtk
                                        .variances_m2
                                        .iter()
                                        .map(|v| v.to_bits())
                                        .collect::<Vec<_>>(),
                                    "{label} solve_rtklib var"
                                );
                                assert_eq!(actual.used_satellites, expected_rtk.used_satellites);
                            }
                            ExpectedOutcome::NoEphemeris => {
                                let stripped = fixture.build_stripped_store(store_kind, signals);
                                let actual = res_rtklib.unwrap();
                                let expected_rtk = solve_rtklib(
                                    &stripped,
                                    rtk_inputs,
                                    rtklib_epoch,
                                    RtklibSppOptions::default(),
                                )
                                .unwrap();
                                assert_eq!(
                                    actual.position_m.map(f64::to_bits),
                                    expected_rtk.position_m.map(f64::to_bits),
                                    "{label} solve_rtklib stripped pos"
                                );
                                assert_eq!(actual.used_satellites, expected_rtk.used_satellites);
                            }
                        }
                        solver_invocations += 1;
                    }

                    // D) Explicit bit-for-bit default-preference comparison of mixed/modern-only
                    //    stores against the exact same store without its modern records across
                    //    `solve`, `solve_with_solver`, and `solve_static` (multi-epoch & weighted).
                    let is_legacy_request = pref == NavMessagePreference::PreferLegacy
                        && (sys == GnssSystem::Navic
                            || match code {
                                PseudorangeCode::SingleFrequency => !signals.0.requires_cnav(),
                                PseudorangeCode::IonosphereFree => {
                                    !signals.0.requires_cnav() && !signals.1.requires_cnav()
                                }
                            });
                    if store_kind.has_modern() && is_legacy_request {
                        let rec_opt = match expected_native {
                            ExpectedOutcome::Record(r) => Some(r),
                            ExpectedOutcome::MissingGroupDelay | ExpectedOutcome::NoEphemeris => {
                                None
                            }
                        };
                        let sk = effective_signal_key(sys, rec_opt, signals, is_if);
                        let (inputs, _) = &synth_cache[&(sys, rec_opt, sk, is_if, true)];
                        let stripped = fixture.build_stripped_store(store_kind, signals);
                        let (multi_epochs, weighted_epoch, static_opts) = static_epochs_for(inputs);
                        assert_solution_bits_eq(
                            &solve(store.as_ref(), inputs, false).unwrap(),
                            &solve(&stripped, inputs, false).unwrap(),
                            &format!("{label} default-vs-stripped solve"),
                        );
                        assert_solution_bits_eq(
                            &solve_with_solver(
                                store.as_ref(),
                                inputs,
                                false,
                                SolverRecipe::OwnedDeterministicTrf,
                            )
                            .unwrap(),
                            &solve_with_solver(
                                &stripped,
                                inputs,
                                false,
                                SolverRecipe::OwnedDeterministicTrf,
                            )
                            .unwrap(),
                            &format!("{label} default-vs-stripped trf"),
                        );
                        assert_static_bits_eq(
                            &solve_static_without_influence(
                                store.as_ref(),
                                &multi_epochs,
                                static_opts,
                            )
                            .unwrap(),
                            &solve_static_without_influence(&stripped, &multi_epochs, static_opts)
                                .unwrap(),
                            &format!("{label} default-vs-stripped static_multi_epoch"),
                        );
                        assert_static_bits_eq(
                            &solve_static_without_influence(
                                store.as_ref(),
                                &weighted_epoch,
                                static_opts,
                            )
                            .unwrap(),
                            &solve_static_without_influence(
                                &stripped,
                                &weighted_epoch,
                                static_opts,
                            )
                            .unwrap(),
                            &format!("{label} default-vs-stripped static_weighted"),
                        );
                        default_bit_exact_checks += 1;
                    }
                }
            }
        }

        StoreStats {
            pairs: pairs.len(),
            ok: store_ok_count,
            missing: store_missing_count,
            no_eph: store_no_eph_count,
            configs,
            ephemeris_method_sweeps,
            observable_method_sweeps,
            solver_invocations,
            default_bit_exact_checks,
        }
    };

    let stats: Vec<StoreStats> = std::thread::scope(|scope| {
        let bds_handles: Vec<_> = StoreKind::ALL[..6]
            .iter()
            .copied()
            .map(|store_kind| scope.spawn(move || run_store(store_kind)))
            .collect();
        let navic_stats: Vec<_> = StoreKind::ALL[6..].iter().copied().map(run_store).collect();
        let mut all: Vec<_> = bds_handles.into_iter().map(|h| h.join().unwrap()).collect();
        all.extend(navic_stats);
        all
    });

    let mut total_configs = 0usize;
    let mut total_ephemeris_sweeps = 0usize;
    let mut total_observable_sweeps = 0usize;
    let mut total_solver_invocations = 0usize;
    let mut total_default_bit_exact_checks = 0usize;
    for s in stats {
        total_configs += s.configs;
        total_ephemeris_sweeps += s.ephemeris_method_sweeps;
        total_observable_sweeps += s.observable_method_sweeps;
        total_solver_invocations += s.solver_invocations;
        total_default_bit_exact_checks += s.default_bit_exact_checks;
        assert_eq!(s.ok + s.missing + s.no_eph, s.pairs * 4);
    }

    assert_eq!(total_configs, 1_504);
    assert_eq!(total_ephemeris_sweeps, 1_504 * 14 * 2);
    assert_eq!(total_observable_sweeps, 1_504 * 11 * 2);
    assert_eq!(total_solver_invocations, 75_952);
    assert_eq!(total_default_bit_exact_checks, 213);
}

fn build_bds_ssr_message(bds_sats: [GnssSatelliteId; 2], bdt_tow: u32, iode: u32) -> SsrMessage {
    SsrMessage {
        message_number: 1260,
        igs_ssr_version: None,
        system: GnssSystem::BeiDou,
        kind: SsrKind::CombinedOrbitClock,
        header: SsrHeader {
            epoch_time_s: bdt_tow,
            update_interval: 0,
            multiple_message: false,
            iod_ssr: 1,
            provider_id: 1,
            solution_id: 1,
            satellite_reference_datum: Some(false),
            dispersive_bias_consistency: None,
            mw_consistency: None,
            satellite_count: 2,
        },
        orbit: bds_sats
            .iter()
            .map(|sat| SsrOrbitRecord {
                satellite_id: sat.prn,
                iode,
                iod_crc: None,
                delta_radial: 1000,
                delta_along: 0,
                delta_cross: 0,
                dot_delta_radial: 0,
                dot_delta_along: 0,
                dot_delta_cross: 0,
            })
            .collect(),
        clock: bds_sats
            .iter()
            .map(|sat| SsrClockRecord {
                satellite_id: sat.prn,
                c0: 500,
                c1: 0,
                c2: 0,
            })
            .collect(),
        code_bias: Vec::new(),
        phase_bias: Vec::new(),
        ura: Vec::new(),
        padding_bits: Vec::new(),
    }
}

#[test]
fn modern_navigation_ssr_sbas_decline_and_wrappers() {
    let fixture = FixtureData::build();
    let t_rx = fixture.t_rx_j2000_s;
    let selection_exact = ExactEpoch::from_j2000_seconds(t_rx).unwrap();
    let selection_epoch = selection_exact.query();
    let clock_exact = ExactEpoch::from_j2000_seconds(t_rx - 0.093_75).unwrap();
    let clock_epoch = clock_exact.query();
    let state_exact = ExactEpoch::from_j2000_seconds(t_rx - 0.062_5).unwrap();
    let state_epoch = state_exact.query();
    let t_clock = clock_epoch.j2000_seconds();
    let t_state = state_epoch.j2000_seconds();

    let ssr_fallback_policy = SsrFallbackPolicy {
        on_missing_correction: MissingCorrectionAction::FallBackToBroadcast,
        ..Default::default()
    };
    let ssr_decline_policy = SsrFallbackPolicy {
        on_missing_correction: MissingCorrectionAction::Decline,
        ..Default::default()
    };
    let sbas_geo = GnssSatelliteId {
        system: GnssSystem::Sbas,
        prn: 120,
    };
    let scenario_product = ScenarioExternalProduct {
        kind: ScenarioExternalProductKind::Broadcast,
        product_id: "broadcast".into(),
        content_digest: "broadcast".into(),
    };
    let mut bds_and_gps_sats: Vec<_> = fixture.gps_records.iter().map(|r| r.satellite_id).collect();
    bds_and_gps_sats.extend_from_slice(&fixture.bds_sats);
    let mut navic_and_gps_sats: Vec<_> =
        fixture.gps_records.iter().map(|r| r.satellite_id).collect();
    navic_and_gps_sats.extend_from_slice(&fixture.navic_sats);

    let iod = (fixture.d1[0].elements.toe_sow as u32 / 720) % 240;
    let bdt_tow = (t_rx - GPST_MINUS_BDT_S + crate::constants::GPS_EPOCH_TO_J2000_S)
        .rem_euclid(crate::constants::SECONDS_PER_WEEK) as u32;
    let recv_week = GnssWeekTow::new(TimeScale::Gpst, 2400, 900.0).unwrap();

    let mut active_ssr_store = SsrCorrectionStore::new();
    active_ssr_store
        .ingest_ssr(
            &build_bds_ssr_message(fixture.bds_sats, bdt_tow, iod),
            recv_week,
        )
        .unwrap();
    let active_ssr_store = Arc::new(active_ssr_store);

    // 1) Active SSR on D1 (D1 + CNV1 store) under both PreferModern and PreferLegacy:
    //    - Valid D1 signals `(B1i, B3i)` & `(B3i, B1i)` MUST match `D1Only + SSR` bit-for-bit
    //      across every method of EphemerisSource & ObservableEphemerisSource (including scalar
    //      & observable transmit-epoch clocks), every wrapper, `dgnss::pseudorange_corrections`,
    //      `spp::solve`, and multi-epoch/weighted `solve_static` — NEVER mixing CNV1's transmit
    //      clock or aborting with Missing on `(B1i, B3i)` under PreferModern.
    //    - Signals D1 lacks (`(B1cData, B3i)` SF and `(B3i, B1cPilot)` IF) MUST return
    //      MissingBroadcastGroupDelay / Missing across every method and solver.
    for pref in [
        NavMessagePreference::PreferLegacy,
        NavMessagePreference::PreferModern,
    ] {
        for signals in [
            (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
            (BeidouSppSignal::B3i, BeidouSppSignal::B1i),
        ] {
            let mixed_store = Arc::new(fixture.build_store(StoreKind::D1PlusCnv1, signals, pref));
            let d1_ref_store = Arc::new(fixture.build_store(
                StoreKind::D1Only,
                signals,
                NavMessagePreference::PreferLegacy,
            ));
            let ssr_mixed =
                SsrCorrectedEphemeris::new(mixed_store.as_ref(), active_ssr_store.as_ref())
                    .with_fallback(ssr_fallback_policy.clone());
            let ssr_mixed_owned =
                SsrCorrectedEphemerisOwned::new(mixed_store.clone(), active_ssr_store.clone())
                    .with_fallback(ssr_fallback_policy.clone());
            let ssr_ref =
                SsrCorrectedEphemeris::new(d1_ref_store.as_ref(), active_ssr_store.as_ref())
                    .with_fallback(ssr_fallback_policy.clone());

            let rinex_w = RinexSppSource::new(&ssr_mixed);
            let ut1_w = Ut1Tracked::new(&ssr_mixed);
            let memo_w = TransmitStateMemo::new(&ssr_mixed, 8);
            let obs_clk_w = ObservableClockSource::new(&ssr_mixed);
            let declared_w = DeclaredScenarioSource::new(&ssr_mixed, scenario_product.clone());
            let transcript_w = SourceTranscript::new(&ssr_mixed);
            let ext_w = WrapperDefaults(&ssr_mixed);
            let ext_owned_w = WrapperDefaults(&ssr_mixed_owned);

            let d1_tx_clk_s = EphemerisSource::try_transmit_epoch_clock_s(
                d1_ref_store.as_ref(),
                fixture.bds_sats[0],
                t_clock,
                t_rx,
            )
            .unwrap()
            .unwrap()
            .value;
            let d1_tx_clk_exact = d1_ref_store
                .try_transmit_epoch_clock_at_epoch_query(
                    fixture.bds_sats[0],
                    &clock_epoch,
                    &selection_epoch,
                )
                .unwrap()
                .unwrap()
                .value;
            let ref_state = ssr_ref
                .try_position_clock_code_delay_selected_at_epoch_query(
                    fixture.bds_sats[0],
                    &state_epoch,
                    &selection_epoch,
                    PseudorangeCode::SingleFrequency,
                )
                .unwrap()
                .unwrap()
                .value;

            let all_ephemeris: [(&str, &dyn EphemerisSource, bool); 10] = [
                ("SsrBorrowed", &ssr_mixed, false),
                ("SsrOwned", &ssr_mixed_owned, false),
                ("RinexSppSource", &rinex_w, false),
                ("Ut1Tracked", &ut1_w, false),
                ("TransmitStateMemo", &memo_w, false),
                ("ObservableClockSource", &obs_clk_w, true),
                ("DeclaredScenarioSource", &declared_w, false),
                ("SourceTranscript", &transcript_w, false),
                ("WrapperDefaults(Borrowed)", &ext_w, false),
                ("WrapperDefaults(Owned)", &ext_owned_w, false),
            ];
            let sat = fixture.bds_sats[0];
            for (name, src, is_obs_clk) in all_ephemeris {
                let lbl = format!("active SSR D1 {pref:?} {signals:?} {name}");
                assert_eq!(
                    src.try_transmit_epoch_clock_s(sat, t_clock, t_rx)
                        .unwrap()
                        .unwrap()
                        .value
                        .to_bits(),
                    d1_tx_clk_s.to_bits(),
                    "{lbl} try_transmit_epoch_clock_s"
                );
                let want_exact_clk = if is_obs_clk {
                    d1_tx_clk_s
                } else {
                    d1_tx_clk_exact
                };
                assert_eq!(
                    src.try_transmit_epoch_clock_at_exact_epoch(sat, clock_exact, t_rx)
                        .unwrap()
                        .unwrap()
                        .value
                        .to_bits(),
                    want_exact_clk.to_bits(),
                    "{lbl} try_transmit_epoch_clock_at_exact_epoch"
                );
                assert_eq!(
                    src.try_transmit_epoch_clock_at_epoch_query(
                        sat,
                        &clock_epoch,
                        &selection_epoch
                    )
                    .unwrap()
                    .unwrap()
                    .value
                    .to_bits(),
                    want_exact_clk.to_bits(),
                    "{lbl} try_transmit_epoch_clock_at_epoch_query"
                );
                assert_eq!(
                    src.try_transmit_epoch_clock_for_code_at_epoch_query(
                        sat,
                        &clock_epoch,
                        &selection_epoch,
                        PseudorangeCode::SingleFrequency,
                    )
                    .unwrap()
                    .unwrap()
                    .value
                    .to_bits(),
                    want_exact_clk.to_bits(),
                    "{lbl} try_transmit_epoch_clock_for_code_at_epoch_query"
                );
                let got_state = src
                    .try_position_clock_code_delay_selected_at_epoch_query(
                        sat,
                        &state_epoch,
                        &selection_epoch,
                        PseudorangeCode::SingleFrequency,
                    )
                    .unwrap()
                    .unwrap()
                    .value;
                assert_eq!(
                    got_state.2.map(f64::to_bits),
                    ref_state.2.map(f64::to_bits),
                    "{lbl} delay"
                );
                if !is_obs_clk {
                    assert_eq!(
                        got_state.0.map(f64::to_bits),
                        ref_state.0.map(f64::to_bits),
                        "{lbl} pos"
                    );
                    assert_eq!(got_state.1.to_bits(), ref_state.1.to_bits(), "{lbl} clk");
                }
            }

            let all_observable: [(&str, &dyn ObservableEphemerisSource); 7] = [
                ("SsrBorrowed", &ssr_mixed),
                ("SsrOwned", &ssr_mixed_owned),
                ("Ut1Tracked", &ut1_w),
                ("DeclaredScenarioSource", &declared_w),
                ("SourceTranscript", &transcript_w),
                ("WrapperDefaults(Borrowed)", &ext_w),
                ("WrapperDefaults(Owned)", &ext_owned_w),
            ];
            for (name, src) in all_observable {
                let lbl = format!("active SSR D1 obs {pref:?} {signals:?} {name}");
                assert_eq!(
                    src.try_observable_transmit_epoch_clock_s(sat, t_clock, t_rx)
                        .unwrap()
                        .value
                        .unwrap()
                        .to_bits(),
                    d1_tx_clk_s.to_bits(),
                    "{lbl} try_observable_transmit_epoch_clock_s"
                );
                let (_, got_d) = src
                    .try_observable_state_group_delay_selected_at_j2000_s(sat, t_state, t_rx)
                    .unwrap()
                    .value;
                assert_eq!(
                    got_d.map(f64::to_bits),
                    ref_state.2.map(f64::to_bits),
                    "{lbl} try_observable_state_group_delay_selected_at_j2000_s"
                );
            }

            let (sf_inputs, sf_dopplers) = synthesize_observations_and_dopplers(
                &ssr_ref,
                &fixture,
                &bds_and_gps_sats,
                PseudorangeCode::SingleFrequency,
            );
            let ref_sols =
                run_reference_solvers(&ssr_ref, &sf_inputs, &sf_dopplers, fixture.rx_true);
            verify_all_solvers(
                &ssr_mixed,
                Some(&ref_sols),
                &sf_inputs,
                &sf_dopplers,
                fixture.bds_sats,
                fixture.rx_true,
                fixture.rx_vel_true,
                ExpectedOutcome::Record(RecordKind::D1),
                &format!("active SSR D1 {pref:?} {signals:?} borrowed"),
            );
            verify_all_solvers(
                &ssr_mixed_owned,
                Some(&ref_sols),
                &sf_inputs,
                &sf_dopplers,
                fixture.bds_sats,
                fixture.rx_true,
                fixture.rx_vel_true,
                ExpectedOutcome::Record(RecordKind::D1),
                &format!("active SSR D1 {pref:?} {signals:?} owned"),
            );
            verify_all_solvers(
                &ext_w,
                Some(&ref_sols),
                &sf_inputs,
                &sf_dopplers,
                fixture.bds_sats,
                fixture.rx_true,
                fixture.rx_vel_true,
                ExpectedOutcome::Record(RecordKind::D1),
                &format!("active SSR D1 {pref:?} {signals:?} wrapper"),
            );
            // Also verify public `solve_static` (with full influence diagnostics)
            // on active SSR D1 in multi-epoch and weighted modes.
            if pref == NavMessagePreference::PreferModern
                && signals == (BeidouSppSignal::B1i, BeidouSppSignal::B3i)
            {
                let (multi_epochs, weighted_epoch, static_opts) = static_epochs_for(&sf_inputs);
                assert_static_bits_eq(
                    &solve_static(&ssr_mixed, &multi_epochs, static_opts).unwrap(),
                    &solve_static(&ssr_ref, &multi_epochs, static_opts).unwrap(),
                    "active SSR D1 public solve_static multi_epoch",
                );
                assert_static_bits_eq(
                    &solve_static(&ssr_mixed, &weighted_epoch, static_opts).unwrap(),
                    &solve_static(&ssr_ref, &weighted_epoch, static_opts).unwrap(),
                    "active SSR D1 public solve_static weighted",
                );
            }
        }

        for (signals, code) in [
            (
                (BeidouSppSignal::B1cData, BeidouSppSignal::B3i),
                PseudorangeCode::SingleFrequency,
            ),
            (
                (BeidouSppSignal::B3i, BeidouSppSignal::B1cPilot),
                PseudorangeCode::IonosphereFree,
            ),
        ] {
            let mixed_store = Arc::new(fixture.build_store(StoreKind::D1PlusCnv1, signals, pref));
            let ssr_mixed =
                SsrCorrectedEphemeris::new(mixed_store.as_ref(), active_ssr_store.as_ref())
                    .with_fallback(ssr_fallback_policy.clone());
            let ssr_mixed_owned =
                SsrCorrectedEphemerisOwned::new(mixed_store.clone(), active_ssr_store.clone())
                    .with_fallback(ssr_fallback_policy.clone());
            let (inputs, dopplers) = synthesize_observations_and_dopplers(
                &fixture.build_single_record_store(RecordKind::Cnv1, signals),
                &fixture,
                &bds_and_gps_sats,
                code,
            );
            verify_all_solvers(
                &ssr_mixed,
                None,
                &inputs,
                &dopplers,
                fixture.bds_sats,
                fixture.rx_true,
                fixture.rx_vel_true,
                ExpectedOutcome::MissingGroupDelay,
                &format!("active SSR D1 missing {pref:?} {signals:?} {code:?} borrowed"),
            );
            verify_all_solvers(
                &ssr_mixed_owned,
                None,
                &inputs,
                &dopplers,
                fixture.bds_sats,
                fixture.rx_true,
                fixture.rx_vel_true,
                ExpectedOutcome::MissingGroupDelay,
                &format!("active SSR D1 missing {pref:?} {signals:?} {code:?} owned"),
            );
        }
    }

    // 2) SSR `MissingCorrectionAction::Decline` across empty, stale/expired, IODE-mismatched,
    //    and Galileo HAS excluded satellites: every method declines cleanly without touching
    //    broadcast delays, and `dgnss::pseudorange_corrections`, `spp::solve`, and `solve_static`
    //    succeed on the remaining satellites (NEVER aborting with Missing).
    let empty_ssr = Arc::new(SsrCorrectionStore::new());
    let mut stale_ssr = SsrCorrectionStore::new();
    let stale_recv = GnssWeekTow::new(TimeScale::Gpst, 2400, 600.0).unwrap();
    stale_ssr
        .ingest_ssr(
            &build_bds_ssr_message(fixture.bds_sats, bdt_tow - 300, iod),
            stale_recv,
        )
        .unwrap();
    assert!(stale_ssr.orbit(fixture.bds_sats[0]).is_some());
    assert!(stale_ssr.clock(fixture.bds_sats[0]).is_some());
    let stale_ssr = Arc::new(stale_ssr);

    let mut bad_iode_ssr = SsrCorrectionStore::new();
    bad_iode_ssr
        .ingest_ssr(
            &build_bds_ssr_message(fixture.bds_sats, bdt_tow, (iod + 7) % 240),
            recv_week,
        )
        .unwrap();
    assert!(bad_iode_ssr.orbit(fixture.bds_sats[0]).is_some());
    assert!(bad_iode_ssr.clock(fixture.bds_sats[0]).is_some());
    let bad_iode_ssr = Arc::new(bad_iode_ssr);

    for (store_kind, signals) in [
        (
            StoreKind::Cnv1Only,
            (BeidouSppSignal::B2bI, BeidouSppSignal::B3i),
        ),
        (
            StoreKind::D1PlusCnv1,
            (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
        ),
    ] {
        let store =
            Arc::new(fixture.build_store(store_kind, signals, NavMessagePreference::PreferModern));
        let (inputs, _) = synthesize_observations_and_dopplers(
            &fixture.build_stripped_store(StoreKind::Cnv1Only, signals),
            &fixture,
            &bds_and_gps_sats,
            PseudorangeCode::SingleFrequency,
        );
        let dgnss_obs: Vec<_> = inputs
            .observations
            .iter()
            .map(|o| CodeObservation::new(o.satellite_id.to_string(), o.pseudorange_m))
            .collect();
        let (multi_epochs, weighted_epoch, static_opts) = static_epochs_for(&inputs);

        for (case_name, ssr_store) in [
            ("empty", &empty_ssr),
            ("stale", &stale_ssr),
            ("iode_mismatch", &bad_iode_ssr),
        ] {
            let ssr_b = SsrCorrectedEphemeris::new(store.as_ref(), ssr_store.as_ref())
                .with_fallback(ssr_decline_policy.clone());
            let ssr_o = SsrCorrectedEphemerisOwned::new(store.clone(), ssr_store.clone())
                .with_fallback(ssr_decline_policy.clone());
            let rinex_w = RinexSppSource::new(&ssr_b);
            let ut1_w = Ut1Tracked::new(&ssr_b);
            let memo_w = TransmitStateMemo::new(&ssr_b, 8);
            let obs_clk_w = ObservableClockSource::new(&ssr_b);
            let declared_w = DeclaredScenarioSource::new(&ssr_b, scenario_product.clone());
            let transcript_w = SourceTranscript::new(&ssr_b);
            let ext_b = WrapperDefaults(&ssr_b);
            let ext_o = WrapperDefaults(&ssr_o);

            let decl_eph: [(&str, &dyn EphemerisSource); 10] = [
                ("SsrBorrowed", &ssr_b),
                ("SsrOwned", &ssr_o),
                ("RinexSppSource", &rinex_w),
                ("Ut1Tracked", &ut1_w),
                ("TransmitStateMemo", &memo_w),
                ("ObservableClockSource", &obs_clk_w),
                ("DeclaredScenarioSource", &declared_w),
                ("SourceTranscript", &transcript_w),
                ("WrapperDefaults(Borrowed)", &ext_b),
                ("WrapperDefaults(Owned)", &ext_o),
            ];
            for sat in fixture.bds_sats {
                for code in [
                    PseudorangeCode::SingleFrequency,
                    PseudorangeCode::IonosphereFree,
                ] {
                    for (name, src) in decl_eph {
                        verify_declined_ephemeris(
                            src,
                            sat,
                            clock_exact,
                            &clock_epoch,
                            state_exact,
                            &state_epoch,
                            &selection_epoch,
                            t_rx,
                            code,
                            false,
                            &format!(
                                "SSR Decline {case_name} {} {name} {code:?}",
                                store_kind.name()
                            ),
                        );
                    }
                    let decl_obs: [(&str, &dyn ObservableEphemerisSource); 7] = [
                        ("SsrBorrowed", &ssr_b),
                        ("SsrOwned", &ssr_o),
                        ("Ut1Tracked", &ut1_w),
                        ("DeclaredScenarioSource", &declared_w),
                        ("SourceTranscript", &transcript_w),
                        ("WrapperDefaults(Borrowed)", &ext_b),
                        ("WrapperDefaults(Owned)", &ext_o),
                    ];
                    for (name, src) in decl_obs {
                        verify_declined_observable(
                            src,
                            sat,
                            &clock_epoch,
                            &state_epoch,
                            t_rx,
                            code,
                            &format!(
                                "SSR Decline obs {case_name} {} {name} {code:?}",
                                store_kind.name()
                            ),
                        );
                    }
                }
            }
            // Under Decline, all BeiDou satellites are declined cleanly; dgnss::pseudorange_corrections
            // must return Ok with empty corrections (not Err(Missing)), and solve / solve_static
            // must NOT abort with Missing.
            let prc_b = pseudorange_corrections(&ssr_b, fixture.rx_true, &dgnss_obs, t_rx).unwrap();
            let prc_o = pseudorange_corrections(&ssr_o, fixture.rx_true, &dgnss_obs, t_rx).unwrap();
            let prc_w = pseudorange_corrections(&ext_b, fixture.rx_true, &dgnss_obs, t_rx).unwrap();
            assert!(prc_b.is_empty());
            assert!(prc_o.is_empty());
            assert!(prc_w.is_empty());
            assert!(!matches!(
                solve(&ssr_b, &inputs, false),
                Err(SppError::InvalidInput {
                    kind: SppInputErrorKind::Missing,
                    ..
                })
            ));
            assert!(!matches!(
                solve_static(&ssr_b, &multi_epochs, static_opts),
                Err(StaticSolveError::EpochInput {
                    source: SppError::InvalidInput {
                        kind: SppInputErrorKind::Missing,
                        ..
                    },
                    ..
                })
            ));
            assert!(!matches!(
                solve_static(&ssr_b, &weighted_epoch, static_opts),
                Err(StaticSolveError::EpochInput {
                    source: SppError::InvalidInput {
                        kind: SppInputErrorKind::Missing,
                        ..
                    },
                    ..
                })
            ));
        }
    }

    // HAS do-not-use exclusion on GPS PRN 1 (even under FallBackToBroadcast & Decline):
    {
        let g01 = fixture.gps_records[0].satellite_id;
        let has_msg = HasMt1Message {
            header: HasMt1Header {
                toh_s: 890,
                mask: true,
                orbit: true,
                clock_full_set: true,
                clock_subset: false,
                code_bias: false,
                phase_bias: false,
                reserved: 0,
                mask_id: 1,
                iod_set_id: 1,
            },
            mask: Some(HasMaskBlock {
                systems: vec![HasGnssMask {
                    system: GnssSystem::Gps,
                    satellites: vec![g01.prn],
                    signals: Vec::new(),
                    cell_mask: None,
                    nav_message: 0,
                }],
                reserved: 0,
            }),
            orbit: Some(HasOrbitBlock {
                validity_interval: 5,
                records: vec![HasOrbitCorrection {
                    sat: g01,
                    nav_message: 0,
                    iode: 1,
                    radial_m: Some(0.1),
                    along_m: Some(0.1),
                    cross_m: Some(0.1),
                }],
            }),
            clock_full_set: Some(HasClockBlock {
                validity_interval: 5,
                systems: vec![HasClockSystem {
                    system: GnssSystem::Gps,
                    multiplier_index: 0,
                }],
                records: vec![HasClockCorrection {
                    sat: g01,
                    nav_message: 0,
                    correction_m: None,
                    do_not_use: true,
                }],
            }),
            clock_subset: None,
            code_bias: None,
            phase_bias: None,
            padding_bits: Vec::new(),
        };
        let mut has_ssr = SsrCorrectionStore::new();
        let gst_recv = GnssWeekTow::new(TimeScale::Gst, 2400, 890.0).unwrap();
        has_ssr.ingest_has_mt1(&has_msg, gst_recv).unwrap();
        let has_ssr = Arc::new(has_ssr);
        let store = Arc::new(fixture.build_store(
            StoreKind::D1PlusCnv1,
            (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
            NavMessagePreference::PreferModern,
        ));
        for (pol_name, pol) in [
            ("Decline", ssr_decline_policy.clone()),
            ("FallBack", ssr_fallback_policy.clone()),
        ] {
            let ssr_b = SsrCorrectedEphemeris::new(store.as_ref(), has_ssr.as_ref())
                .with_fallback(pol.clone());
            assert_eq!(
                ssr_b.applied_orbit_clock_status(g01, t_clock),
                Err(SsrStateUnavailable::ExcludedByHas)
            );
            assert_eq!(
                ssr_b.applied_orbit_clock_status(g01, t_state),
                Err(SsrStateUnavailable::ExcludedByHas)
            );
            assert_eq!(
                ssr_b.applied_orbit_clock_status(g01, t_rx),
                Err(SsrStateUnavailable::ExcludedByHas)
            );
            let ssr_o =
                SsrCorrectedEphemerisOwned::new(store.clone(), has_ssr.clone()).with_fallback(pol);
            verify_declined_ephemeris(
                &ssr_b,
                g01,
                clock_exact,
                &clock_epoch,
                state_exact,
                &state_epoch,
                &selection_epoch,
                t_rx,
                PseudorangeCode::SingleFrequency,
                false,
                &format!("HAS excluded {pol_name} borrowed"),
            );
            verify_declined_observable(
                &ssr_o,
                g01,
                &clock_epoch,
                &state_epoch,
                t_rx,
                PseudorangeCode::SingleFrequency,
                &format!("HAS excluded {pol_name} owned"),
            );
        }
    }

    // 3) SBAS `SbasOnly`, disabled MT0 (`DoNotUse`), and withdrawn satellite (`UDREI = 15`):
    //    every method of EphemerisSource & ObservableEphemerisSource declines cleanly,
    //    and `dgnss::pseudorange_corrections`, `spp::solve`, and `solve_static` NEVER abort
    //    with Missing on unaugmented/disabled/withdrawn satellites.
    let empty_sbas = Arc::new(SbasCorrectionStore::new());
    let mut disabled_sbas = SbasCorrectionStore::new();
    let sbas_epoch_10 = GnssWeekTow::new(TimeScale::Gpst, 2400, 890.0).unwrap();
    let sbas_epoch_20 = GnssWeekTow::new(TimeScale::Gpst, 2400, 880.0).unwrap();
    disabled_sbas
        .ingest(
            &SbasMessage::DoNotUse(SbasDoNotUse {
                preamble: 0x53,
                data: vec![0; 27],
            }),
            sbas_geo,
            sbas_epoch_10,
        )
        .unwrap();
    let disabled_sbas = Arc::new(disabled_sbas);

    let mut withdrawn_sbas = SbasCorrectionStore::new();
    let g01 = fixture.gps_records[0].satellite_id;
    let mut prn_mask = [false; 210];
    prn_mask[(g01.prn - 1) as usize] = true;
    withdrawn_sbas
        .ingest(
            &SbasMessage::PrnMask(SbasPrnMask {
                preamble: 0x53,
                iodp: 1,
                mask: prn_mask,
                reserved: SpareBits::new(),
            }),
            sbas_geo,
            sbas_epoch_20,
        )
        .unwrap();
    let mut udrei = [0u8; 13];
    udrei[0] = 15;
    withdrawn_sbas
        .ingest(
            &SbasMessage::FastCorrections(SbasFastCorrections {
                preamble: 0x53,
                message_type: 2,
                iodf: 1,
                iodp: 1,
                prc: [0; 13],
                udrei,
                reserved: SpareBits::new(),
            }),
            sbas_geo,
            sbas_epoch_10,
        )
        .unwrap();
    let withdrawn_sbas = Arc::new(withdrawn_sbas);

    for (store_kind, signals) in [
        (
            StoreKind::Cnv1Only,
            (BeidouSppSignal::B2bI, BeidouSppSignal::B3i),
        ),
        (
            StoreKind::D1PlusCnv1,
            (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
        ),
    ] {
        let store =
            Arc::new(fixture.build_store(store_kind, signals, NavMessagePreference::PreferModern));
        let (inputs, _) = synthesize_observations_and_dopplers(
            &fixture.build_stripped_store(StoreKind::Cnv1Only, signals),
            &fixture,
            &bds_and_gps_sats,
            PseudorangeCode::SingleFrequency,
        );
        let dgnss_obs: Vec<_> = inputs
            .observations
            .iter()
            .map(|o| CodeObservation::new(o.satellite_id.to_string(), o.pseudorange_m))
            .collect();
        let (multi_epochs, weighted_epoch, static_opts) = static_epochs_for(&inputs);

        for (case_name, sbas_store, mode) in [
            ("SbasOnly", &empty_sbas, SbasSolveMode::SbasOnly),
            (
                "DisabledMt0",
                &disabled_sbas,
                SbasSolveMode::MixedAugmentation,
            ),
        ] {
            let sbas_b = SbasCorrectedEphemeris::new(store.as_ref(), sbas_store.as_ref(), sbas_geo)
                .with_mode(mode);
            let sbas_o =
                SbasCorrectedEphemerisOwned::new(store.clone(), sbas_store.clone(), sbas_geo)
                    .with_mode(mode);
            let rinex_w = RinexSppSource::new(&sbas_b);
            let ut1_w = Ut1Tracked::new(&sbas_b);
            let memo_w = TransmitStateMemo::new(&sbas_b, 8);
            let obs_clk_w = ObservableClockSource::new(&sbas_b);
            let declared_w = DeclaredScenarioSource::new(&sbas_b, scenario_product.clone());
            let transcript_w = SourceTranscript::new(&sbas_b);
            let ext_b = WrapperDefaults(&sbas_b);
            let ext_o = WrapperDefaults(&sbas_o);

            let decl_eph: [(&str, &dyn EphemerisSource); 10] = [
                ("SbasBorrowed", &sbas_b),
                ("SbasOwned", &sbas_o),
                ("RinexSppSource", &rinex_w),
                ("Ut1Tracked", &ut1_w),
                ("TransmitStateMemo", &memo_w),
                ("ObservableClockSource", &obs_clk_w),
                ("DeclaredScenarioSource", &declared_w),
                ("SourceTranscript", &transcript_w),
                ("WrapperDefaults(Borrowed)", &ext_b),
                ("WrapperDefaults(Owned)", &ext_o),
            ];
            for sat in fixture.bds_sats {
                for code in [
                    PseudorangeCode::SingleFrequency,
                    PseudorangeCode::IonosphereFree,
                ] {
                    for (name, src) in decl_eph {
                        verify_declined_ephemeris(
                            src,
                            sat,
                            clock_exact,
                            &clock_epoch,
                            state_exact,
                            &state_epoch,
                            &selection_epoch,
                            t_rx,
                            code,
                            true,
                            &format!("SBAS {case_name} {} {name} {code:?}", store_kind.name()),
                        );
                    }
                    let decl_obs: [(&str, &dyn ObservableEphemerisSource); 7] = [
                        ("SbasBorrowed", &sbas_b),
                        ("SbasOwned", &sbas_o),
                        ("Ut1Tracked", &ut1_w),
                        ("DeclaredScenarioSource", &declared_w),
                        ("SourceTranscript", &transcript_w),
                        ("WrapperDefaults(Borrowed)", &ext_b),
                        ("WrapperDefaults(Owned)", &ext_o),
                    ];
                    for (name, src) in decl_obs {
                        verify_declined_observable(
                            src,
                            sat,
                            &clock_epoch,
                            &state_epoch,
                            t_rx,
                            code,
                            &format!("SBAS obs {case_name} {} {name} {code:?}", store_kind.name()),
                        );
                    }
                }
            }
            let prc_b =
                pseudorange_corrections(&sbas_b, fixture.rx_true, &dgnss_obs, t_rx).unwrap();
            let prc_o =
                pseudorange_corrections(&sbas_o, fixture.rx_true, &dgnss_obs, t_rx).unwrap();
            let prc_w = pseudorange_corrections(&ext_b, fixture.rx_true, &dgnss_obs, t_rx).unwrap();
            assert!(prc_b.is_empty());
            assert!(prc_o.is_empty());
            assert!(prc_w.is_empty());
            assert!(!matches!(
                solve(&sbas_b, &inputs, false),
                Err(SppError::InvalidInput {
                    kind: SppInputErrorKind::Missing,
                    ..
                })
            ));
            assert!(!matches!(
                solve_static(&sbas_b, &multi_epochs, static_opts),
                Err(StaticSolveError::EpochInput {
                    source: SppError::InvalidInput {
                        kind: SppInputErrorKind::Missing,
                        ..
                    },
                    ..
                })
            ));
            assert!(!matches!(
                solve_static(&sbas_b, &weighted_epoch, static_opts),
                Err(StaticSolveError::EpochInput {
                    source: SppError::InvalidInput {
                        kind: SppInputErrorKind::Missing,
                        ..
                    },
                    ..
                })
            ));
        }
    }

    // Withdrawn satellite (UDREI = 15) in MixedAugmentation declines cleanly on every method
    // while keeping non-withdrawn satellites in `dgnss::pseudorange_corrections` and `solve`.
    {
        let store = Arc::new(fixture.build_store(
            StoreKind::D1Only,
            (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
            NavMessagePreference::PreferLegacy,
        ));
        let sbas_b = SbasCorrectedEphemeris::new(store.as_ref(), withdrawn_sbas.as_ref(), sbas_geo)
            .with_mode(SbasSolveMode::MixedAugmentation);
        let sbas_o =
            SbasCorrectedEphemerisOwned::new(store.clone(), withdrawn_sbas.clone(), sbas_geo)
                .with_mode(SbasSolveMode::MixedAugmentation);
        let ext_b = WrapperDefaults(&sbas_b);
        verify_declined_ephemeris(
            &sbas_b,
            g01,
            clock_exact,
            &clock_epoch,
            state_exact,
            &state_epoch,
            &selection_epoch,
            t_rx,
            PseudorangeCode::SingleFrequency,
            true,
            "SBAS withdrawn borrowed",
        );
        verify_declined_observable(
            &sbas_o,
            g01,
            &clock_epoch,
            &state_epoch,
            t_rx,
            PseudorangeCode::SingleFrequency,
            "SBAS withdrawn owned",
        );
        verify_declined_ephemeris(
            &ext_b,
            g01,
            clock_exact,
            &clock_epoch,
            state_exact,
            &state_epoch,
            &selection_epoch,
            t_rx,
            PseudorangeCode::SingleFrequency,
            true,
            "SBAS withdrawn wrapper",
        );
        let (inputs, _) = synthesize_observations_and_dopplers(
            store.as_ref(),
            &fixture,
            &bds_and_gps_sats,
            PseudorangeCode::SingleFrequency,
        );
        let dgnss_obs: Vec<_> = inputs
            .observations
            .iter()
            .map(|o| CodeObservation::new(o.satellite_id.to_string(), o.pseudorange_m))
            .collect();
        let prc = pseudorange_corrections(&sbas_b, fixture.rx_true, &dgnss_obs, t_rx).unwrap();
        assert!(!prc.contains_key(&g01.to_string()));
        assert!(prc.contains_key(&fixture.bds_sats[0].to_string()));
    }

    // 4) External 4.6.0 wrapper around `SsrCorrectedEphemeris` and
    //    `SsrCorrectedEphemerisOwned` in broadcast fallback MUST NOT mix D1 orbit/clock with
    //    CNV1 IF delay or CNV1 orbit/clock with CNV2 IF delay.
    for (store_kind, signals, pref) in [
        (
            StoreKind::D1PlusCnv1,
            (BeidouSppSignal::B3i, BeidouSppSignal::B1cPilot),
            NavMessagePreference::PreferLegacy,
        ),
        (
            StoreKind::Cnv1PlusCnv2,
            (BeidouSppSignal::B1cPilot, BeidouSppSignal::B2aData),
            NavMessagePreference::PreferLegacy,
        ),
        (
            StoreKind::Cnv1PlusCnv2,
            (BeidouSppSignal::B1cPilot, BeidouSppSignal::B2aData),
            NavMessagePreference::PreferModern,
        ),
    ] {
        let store = Arc::new(fixture.build_store(store_kind, signals, pref));
        let ssr_b = SsrCorrectedEphemeris::new(store.as_ref(), empty_ssr.as_ref())
            .with_fallback(ssr_fallback_policy.clone());
        let ssr_o = SsrCorrectedEphemerisOwned::new(store.clone(), empty_ssr.clone())
            .with_fallback(ssr_fallback_policy.clone());
        let wrap_b = WrapperDefaults(&ssr_b);
        let wrap_o = WrapperDefaults(&ssr_o);

        for sat in fixture.bds_sats {
            assert_eq!(
                wrap_b.beidou_spp_group_delay_for_state_s(
                    sat,
                    t_state,
                    Some(&state_epoch),
                    &selection_epoch,
                    PseudorangeCode::IonosphereFree,
                    Some(1.0e-8),
                ),
                None,
                "WrapperDefaults(SsrBorrowed) must not cross-select IF delay"
            );
            assert_eq!(
                wrap_o.beidou_spp_group_delay_for_state_s(
                    sat,
                    t_state,
                    None,
                    &selection_epoch,
                    PseudorangeCode::IonosphereFree,
                    Some(1.0e-8),
                ),
                None,
                "WrapperDefaults(SsrOwned) must not cross-select IF delay"
            );
        }

        let (if_inputs, if_dopplers) = synthesize_observations_and_dopplers(
            &fixture.build_single_record_store(RecordKind::Cnv1, signals),
            &fixture,
            &bds_and_gps_sats,
            PseudorangeCode::IonosphereFree,
        );
        verify_all_solvers(
            &wrap_b,
            None,
            &if_inputs,
            &if_dopplers,
            fixture.bds_sats,
            fixture.rx_true,
            fixture.rx_vel_true,
            ExpectedOutcome::MissingGroupDelay,
            &format!(
                "WrapperDefaults(SsrBorrowed) {} {signals:?} {pref:?}",
                store_kind.name()
            ),
        );
        verify_all_solvers(
            &wrap_o,
            None,
            &if_inputs,
            &if_dopplers,
            fixture.bds_sats,
            fixture.rx_true,
            fixture.rx_vel_true,
            ExpectedOutcome::MissingGroupDelay,
            &format!(
                "WrapperDefaults(SsrOwned) {} {signals:?} {pref:?}",
                store_kind.name()
            ),
        );
    }

    // 5) `solve_static` in multi-epoch, weighted, and robust modes across
    //    BroadcastStore, SSR, SBAS, and WrapperDefaults MUST return EpochInput(Missing)
    //    instead of silently dropping satellites with missing broadcast group delays.
    for (store_kind, signals, code, pref, sats_list) in [
        (
            StoreKind::Cnv1Only,
            (BeidouSppSignal::B2bI, BeidouSppSignal::B3i),
            PseudorangeCode::SingleFrequency,
            NavMessagePreference::PreferModern,
            &bds_and_gps_sats,
        ),
        (
            StoreKind::D1Only,
            (BeidouSppSignal::B1cData, BeidouSppSignal::B3i),
            PseudorangeCode::SingleFrequency,
            NavMessagePreference::PreferLegacy,
            &bds_and_gps_sats,
        ),
        (
            StoreKind::Cnv1Only,
            (BeidouSppSignal::B1cPilot, BeidouSppSignal::B2aData),
            PseudorangeCode::IonosphereFree,
            NavMessagePreference::PreferModern,
            &bds_and_gps_sats,
        ),
        (
            StoreKind::L1nvWithoutRsf,
            (BeidouSppSignal::B1i, BeidouSppSignal::B3i),
            PseudorangeCode::SingleFrequency,
            NavMessagePreference::PreferModern,
            &navic_and_gps_sats,
        ),
    ] {
        let store = Arc::new(fixture.build_store(store_kind, signals, pref));
        let ssr_b = SsrCorrectedEphemeris::new(store.as_ref(), empty_ssr.as_ref())
            .with_fallback(ssr_fallback_policy.clone());
        let ssr_o = SsrCorrectedEphemerisOwned::new(store.clone(), empty_ssr.clone())
            .with_fallback(ssr_fallback_policy.clone());
        let sbas_b = SbasCorrectedEphemeris::new(store.as_ref(), empty_sbas.as_ref(), sbas_geo)
            .with_mode(SbasSolveMode::MixedAugmentation);
        let sbas_o = SbasCorrectedEphemerisOwned::new(store.clone(), empty_sbas.clone(), sbas_geo)
            .with_mode(SbasSolveMode::MixedAugmentation);
        let wrap_store = WrapperDefaults(store.as_ref());

        let (inputs, _) = synthesize_observations_and_dopplers(
            &fixture.build_stripped_store(StoreKind::Cnv1Only, signals),
            &fixture,
            sats_list,
            code,
        );
        let (multi_epochs, weighted_epoch, static_opts) = static_epochs_for(&inputs);
        let mut robust_opts = static_opts;
        robust_opts.robust = Some(RobustConfig::default());

        let sources: [(&str, &dyn EphemerisSource); 6] = [
            ("BroadcastStore", store.as_ref()),
            ("SsrBorrowed", &ssr_b),
            ("SsrOwned", &ssr_o),
            ("SbasBorrowed", &sbas_b),
            ("SbasOwned", &sbas_o),
            ("WrapperDefaults", &wrap_store),
        ];
        for (name, src) in sources {
            let lbl = format!(
                "solve_static {} {signals:?} {code:?} {name}",
                store_kind.name()
            );
            assert_missing_static(
                solve_static(src, &multi_epochs, static_opts),
                &format!("{lbl} multi_epoch"),
            );
            assert_missing_static(
                solve_static(src, &weighted_epoch, static_opts),
                &format!("{lbl} weighted"),
            );
            assert_missing_static(
                solve_static(src, &weighted_epoch[..1], robust_opts),
                &format!("{lbl} robust"),
            );
        }
    }
}
