use crate::astro::de::DeEphemeris;
use crate::astro::error::PropagationError;
use crate::astro::frames::iers2010::date::Offset;
use crate::astro::frames::orientation::{EarthOrientation, EarthOrientationProvider};
use crate::astro::frames::transforms::FrameTransformError;
use crate::astro::propagator::IntegratorKind;
use crate::astro::time::eop::Ut1DepartureRecord;
use crate::astro::time::{DegradeReason, ValidityMode};
use crate::constants::SECONDS_PER_HOUR;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Per-evaluation context shared with force models.
///
/// The default context is intentionally empty. A caller that wants a body-fixed
/// force to use the precise Earth-fixed frame can attach an
/// [`EarthOrientationProvider`].
///
/// A provider built under [`crate::astro::time::ValidityMode::Permissive`]
/// (for example [`crate::astro::frames::TdbEarthOrientationProvider::with_validity`])
/// evaluates epochs outside the UT1 table with the long-term UT1. Every such
/// orientation a force model uses is recorded here:
/// [`PropagationContext::ut1_departure`] returns the first departure recorded
/// through this context or any clone of it, and each propagation also returns
/// its own in [`crate::astro::propagator::PropagationResult::ut1_degraded`].
#[derive(Clone, Default)]
pub struct PropagationContext {
    body_fixed_frame_provider: Option<ForceFrameProvider>,
    de_ephemeris: Option<Arc<DeEphemeris>>,
    cartesian_si: bool,
    orbit_seed_epochs: Option<[(f64, Offset); 2]>,
    orbit_force_epoch: Option<(f64, Offset)>,
    orbit_tt_bounds: Option<[Offset; 2]>,
    outside_orbit_arc: Option<Arc<OutsideOrbitArc>>,
    ut1_departures: Ut1DepartureRecord,
}

impl core::fmt::Debug for PropagationContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PropagationContext")
            .field(
                "body_fixed_frame_provider",
                &self.body_fixed_frame_provider.is_some(),
            )
            .field("de_ephemeris", &self.de_ephemeris.is_some())
            .field("ut1_departure", &self.ut1_departure())
            .finish()
    }
}

impl PropagationContext {
    /// Build an empty propagation context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a body-fixed frame provider.
    pub fn with_body_fixed_frame_provider(
        mut self,
        provider: Arc<dyn EarthOrientationProvider>,
    ) -> Self {
        self.body_fixed_frame_provider = Some(ForceFrameProvider {
            provider,
            epochs: [None; 2],
            arc: None,
        });
        self
    }

    /// Use the DE ephemeris for the Sun and Moon in force evaluations.
    ///
    /// Force evaluations requiring either body fail when the ephemeris does
    /// not cover the requested epoch.
    pub fn with_de_ephemeris(mut self, ephemeris: Arc<DeEphemeris>) -> Self {
        self.de_ephemeris = Some(ephemeris);
        self
    }

    /// Evaluate the Cartesian force kernels in SI units before returning
    /// the acceleration in the units of the force interface.
    #[cfg(all(test, sidereon_repo_tests))]
    pub(crate) fn with_cartesian_si(mut self) -> Self {
        self.cartesian_si = true;
        self
    }

    pub(crate) fn cartesian_si(&self) -> bool {
        self.cartesian_si
    }

    pub(crate) fn without_cartesian_si(&self) -> Self {
        Self {
            cartesian_si: false,
            ..self.clone()
        }
    }

    pub(crate) fn for_orbit_seed(&self, epochs: [(f64, Offset); 2], last: (f64, Offset)) -> Self {
        let mut context = self.for_orbit_arc([epochs[1], last]);
        context.orbit_seed_epochs = Some(epochs);
        context.orbit_tt_bounds = Some([epochs[1].1, epochs[0].1]);
        if let Some(frame) = &mut context.body_fixed_frame_provider {
            frame.epochs = epochs.map(Some);
        }
        context
    }

    pub(crate) fn for_orbit_arc(&self, epochs: [(f64, Offset); 2]) -> Self {
        let mut context = Self {
            orbit_tt_bounds: Some(epochs.map(|(_, tt)| tt)),
            ..self.clone()
        };
        if let Some(frame) = &mut context.body_fixed_frame_provider {
            frame.arc = Some(epochs);
        }
        context
    }

    pub(crate) fn weather_tt(&self, tdb: f64, tt: Option<Offset>) -> Option<Offset> {
        let [first, last] = self.orbit_tt_bounds?;
        let tt = tt
            .or_else(|| self.force_tt(tdb))
            .or_else(|| Offset::from_seconds(crate::astro::time::tt_from_tdb_j2000_seconds(tdb)))?;
        Some(tt.clamp(first, last))
    }

    pub(crate) fn uses_orbit_arc(&self) -> bool {
        self.orbit_tt_bounds.is_some()
    }

    pub(crate) fn orbit_seed_epochs(&self) -> Option<[(f64, Offset); 2]> {
        self.orbit_seed_epochs
    }

    pub(crate) fn force_tt(&self, tdb: f64) -> Option<Offset> {
        self.orbit_force_epoch
            .and_then(|(epoch, tt)| (tdb == epoch).then_some(tt))
            .or_else(|| {
                self.orbit_seed_epochs?
                    .into_iter()
                    .find_map(|(sample_tdb, tt)| (sample_tdb == tdb).then_some(tt))
            })
    }

    pub(crate) fn with_orbit_force_epoch(mut self, tdb: f64, tt: Offset) -> Self {
        if self.uses_orbit_arc() {
            let epoch = Some((tdb, tt));
            self.orbit_force_epoch = epoch;
            if let Some(frame) = &mut self.body_fixed_frame_provider {
                frame.epochs = [epoch, None];
            }
        }
        self
    }

    pub(crate) fn force_orientation(
        &self,
        provider: &dyn EarthOrientationProvider,
        tdb: f64,
        tt: Option<Offset>,
    ) -> Result<EarthOrientation, FrameTransformError> {
        match tt.or_else(|| self.force_tt(tdb)) {
            Some(tt) => provider.orientation_at_tt(tt, tdb),
            None => provider.orientation_at_tdb_seconds(tdb),
        }
    }

    pub(crate) fn for_outside_orbit_arc(&self) -> Self {
        Self {
            outside_orbit_arc: Some(Arc::new(OutsideOrbitArc::default())),
            ..self.with_fresh_departure_record()
        }
    }

    pub(crate) fn check_orbit_arc(&self) -> Result<(), PropagationError> {
        if self.outside_orbit_arc.is_some() {
            return Err(PropagationError::from_frame(
                "orbit force evaluation failed",
                OUTSIDE_ARC,
            ));
        }
        Ok(())
    }

    pub(crate) fn check_orbit_probe(&self) -> Result<(), PropagationError> {
        // Custom models can map a frame refusal to any propagation error.
        // The frame request itself determines whether to retry the probe.
        if self
            .outside_orbit_arc
            .as_ref()
            .is_some_and(|provider| provider.requested.swap(false, Ordering::Relaxed))
        {
            self.check_orbit_arc()?;
        }
        Ok(())
    }

    /// Return the attached DE ephemeris, if present.
    pub fn de_ephemeris(&self) -> Option<&DeEphemeris> {
        self.de_ephemeris.as_deref()
    }

    /// Return the body-fixed frame provider, if one was attached.
    ///
    /// A force model that takes an orientation from it passes the result
    /// through [`PropagationContext::record_orientation`], so a departure from
    /// the UT1 table is reported.
    /// During a normalized QR fit, queries go to the attached provider, whose
    /// own coverage decides each epoch. The exception is a buffered
    /// Dormand–Prince 8(5,3) probe beyond the observed arc: there every query
    /// returns [`FrameTransformError::InvalidInput`], and the fit takes the
    /// probe inside the arc instead. Queries at the force evaluation epoch use
    /// the split TT when it is available.
    pub fn body_fixed_frame_provider(&self) -> Option<&dyn EarthOrientationProvider> {
        let provider = self.body_fixed_frame_provider.as_ref()?;
        match self.outside_orbit_arc.as_deref() {
            Some(guard) => Some(guard),
            None => Some(provider),
        }
    }

    /// Record the UT1 departure an orientation carries, if any, and return it.
    ///
    /// Custom force models that query [`PropagationContext::body_fixed_frame_provider`]
    /// call this on every orientation they use.
    pub fn record_orientation(&self, orientation: EarthOrientation) -> EarthOrientation {
        self.ut1_departures.record(orientation.ut1_degraded());
        orientation
    }

    /// The first UT1 departure recorded through this context or a clone of it,
    /// that is, the first epoch a force model evaluated outside the UT1 table
    /// with an orientation a permissive provider accepted. `None` when every
    /// orientation used came from inside the table.
    pub fn ut1_departure(&self) -> Option<DegradeReason> {
        self.ut1_departures.first()
    }

    /// This context with its own, empty departure record, for one run whose
    /// departure is reported separately; [`PropagationContext::merge_departure`]
    /// passes it back.
    pub(crate) fn with_fresh_departure_record(&self) -> Self {
        Self {
            ut1_departures: Ut1DepartureRecord::default(),
            ..self.clone()
        }
    }

    /// Record a departure found by a run on a fresh-record copy.
    pub(crate) fn merge_departure(&self, departure: Option<DegradeReason>) {
        self.ut1_departures.record(departure);
    }
}

const OUTSIDE_ARC: FrameTransformError = FrameTransformError::InvalidInput {
    field: "epoch",
    reason: "force data are limited to the observed orbit arc",
};

#[derive(Default)]
struct OutsideOrbitArc {
    requested: AtomicBool,
}

impl EarthOrientationProvider for OutsideOrbitArc {
    fn orientation_at_tdb_seconds(&self, _: f64) -> Result<EarthOrientation, FrameTransformError> {
        self.requested.store(true, Ordering::Relaxed);
        Err(OUTSIDE_ARC)
    }
}

#[derive(Clone)]
struct ForceFrameProvider {
    provider: Arc<dyn EarthOrientationProvider>,
    epochs: [Option<(f64, Offset)>; 2],
    arc: Option<[(f64, Offset); 2]>,
}

impl EarthOrientationProvider for ForceFrameProvider {
    fn orientation_at_tdb_seconds(
        &self,
        tdb: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        let tt = self
            .epochs
            .into_iter()
            .flatten()
            .chain(self.arc.into_iter().flatten())
            .find_map(|(epoch, tt)| (tdb == epoch).then_some(tt));
        match tt {
            Some(tt) => self.provider.orientation_at_tt(tt, tdb),
            None => self.provider.orientation_at_tdb_seconds(tdb),
        }
    }

    fn orientation_at_tt(
        &self,
        tt: Offset,
        tdb: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        self.provider.orientation_at_tt(tt, tdb)
    }

    fn ut1_validity(&self) -> ValidityMode {
        self.provider.ut1_validity()
    }
}

/// Integrator selection through [`IntegratorOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IntegrationMethod {
    /// Fixed-step classical Runge–Kutta 4.
    RungeKutta4,
    /// Adaptive Dormand–Prince 5(4).
    DormandPrince54,
    /// Adaptive Dormand–Prince 8(5,3) with automatic initial step selection.
    DormandPrince853,
    /// Resolve the method from the entry point. State and variational
    /// propagation select Dormand–Prince 8(5,3) with
    /// [`IntegratorKind::Dp54`] and RK4 with [`IntegratorKind::Rk4`].
    /// Orbit-parameter fits resolve it as they resolve `None`. Direct calls to
    /// [`RK4`](crate::astro::integrators::RK4) or
    /// [`DP54`](crate::astro::integrators::DP54) use their own method.
    Automatic,
}

/// Options forwarded to the selected [`crate::astro::integrators::Integrator`]
/// by [`crate::astro::propagator::StatePropagator`].
///
/// Each method reads some of the fields:
///
/// | Field | RK4 | DP54 | 8(5,3) |
/// |---|---|---|---|
/// | `abs_tol` | refused | read | read |
/// | `rel_tol` | refused | read | refused |
/// | `min_step`, `max_step` | refused | read | read |
/// | `initial_step` | read | read | refused |
/// | `max_steps`, `dense_output` | read | read | read |
///
/// A refused field may only have its default value. In a call that integrates,
/// another value, which would have no effect, gives
/// [`PropagationError::InvalidInput`] with the name of the field and of the
/// method that runs, after [`IntegrationMethod::Automatic`] and `None` are
/// resolved. A call with nothing to integrate, such as one without epochs or
/// with only the start epoch, can return without this check. The default value counts as not stated, and in the
/// options of a fit also the default of these options. 8(5,3) refuses the fields
/// also for an arc that it restarts on DP54, with the defaults, because values
/// in metres leave the binary64 range.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct IntegratorOptions {
    /// Select the integration method. The default is
    /// [`IntegrationMethod::Automatic`]. With `None`, propagation uses the
    /// integrator passed to the entry point. With `None` or
    /// [`IntegrationMethod::Automatic`], fits use the estimator's default
    /// unless the fit options select RK4. Direct calls to
    /// [`RK4`](crate::astro::integrators::RK4) or
    /// [`DP54`](crate::astro::integrators::DP54) return
    /// [`PropagationError::InvalidInput`] for an explicit method other than
    /// their own or [`IntegrationMethod::Automatic`].
    pub method: Option<IntegrationMethod>,
    /// Additive error scale used by DP54 for the position and velocity error
    /// estimates. Dormand–Prince 8(5,3) treats it as a position tolerance in
    /// kilometres and derives the velocity and relative tolerances from the
    /// initial state. Adaptive validation requires a finite positive value;
    /// RK4 refuses a value other than the default.
    pub abs_tol: f64,
    /// Relative error factor used by DP54 with the larger current/proposed
    /// position and velocity norms. Adaptive validation requires a finite
    /// positive value. RK4 and Dormand–Prince 8(5,3) refuse a value other than
    /// the default: 8(5,3) derives its relative tolerances from `abs_tol` and
    /// the initial radius.
    pub rel_tol: f64,
    /// Minimum step magnitude in seconds for adaptive integration. If a
    /// rejected step requires a smaller magnitude, the integrator returns a
    /// [`PropagationError::NumericalFailure`]. Dormand–Prince 8(5,3) accepts
    /// `0.0` and requires `min_step <= max_step`; DP54 requires a finite
    /// positive value, and RK4 refuses a value other than the default.
    pub min_step: f64,
    /// Maximum step magnitude in seconds for adaptive integration. RK4
    /// refuses a value other than the default.
    pub max_step: f64,
    /// Initial step magnitude in seconds for RK4 and DP54. Both limit it to
    /// the absolute target span and apply the direction toward the target;
    /// DP54 also clamps it to `max_step`. Validation requires a finite positive
    /// value. Dormand–Prince 8(5,3) selects its initial step from the
    /// derivative and tolerance scales, and refuses a value other than the
    /// default.
    pub initial_step: f64,
    /// Maximum number of step outcomes allowed for one propagation. RK4 counts
    /// completed steps, while the adaptive methods count accepted and rejected
    /// steps; each returns [`PropagationError::MaxStepsExceeded`] at the limit.
    pub max_steps: u32,
    /// Whether to retain every completed step in the `points` field of
    /// [`crate::astro::propagator::PropagationResult`].
    /// When enabled, the `propagate_to` methods of
    /// [`crate::astro::propagator::StatePropagator`] return these points and,
    /// by method:
    ///
    /// - [`IntegrationMethod::DormandPrince54`]: a continuous interpolant in
    ///   [`crate::astro::propagator::PropagationResult::dense`];
    /// - [`IntegrationMethod::RungeKutta4`]: `dense: None`, since it has no
    ///   interpolant;
    /// - [`IntegrationMethod::DormandPrince853`]: `dense: None`, since a
    ///   [`crate::astro::propagator::dense_output::DenseOutput`] cannot hold
    ///   its interpolant. `StatePropagator::ephemeris` samples the interpolant,
    ///   with or without this option;
    /// - [`IntegrationMethod::Automatic`]: as `RungeKutta4` with
    ///   [`super::IntegratorKind::Rk4`], as `DormandPrince853` with
    ///   [`super::IntegratorKind::Dp54`];
    /// - no method (`None`): as `RungeKutta4` or `DormandPrince54`, by the
    ///   [`super::IntegratorKind`].
    ///
    /// Final states and ephemeris samples do not depend on this option.
    pub dense_output: bool,
}

impl Default for IntegratorOptions {
    fn default() -> Self {
        Self {
            method: Some(IntegrationMethod::Automatic),
            abs_tol: 1e-9,
            rel_tol: 1e-12,
            min_step: 1e-6,
            max_step: SECONDS_PER_HOUR,
            initial_step: 60.0,
            max_steps: 1_000_000,
            dense_output: false,
        }
    }
}

impl IntegratorOptions {
    /// Default step and error controls with the explicit method that runs
    /// `kind`: [`IntegrationMethod::RungeKutta4`] for [`IntegratorKind::Rk4`]
    /// and [`IntegrationMethod::DormandPrince54`] for [`IntegratorKind::Dp54`].
    ///
    /// Propagation gives the same result as with [`Self::method`] `None` and
    /// `kind` passed to the entry point. [`Self::default`] with
    /// [`IntegratorKind::Dp54`] runs Dormand–Prince 8(5,3) instead. Fits read an
    /// explicit method as an override of the estimator's own integrator, which
    /// `None` and [`IntegrationMethod::Automatic`] keep.
    #[must_use]
    pub fn for_kind(kind: IntegratorKind) -> Self {
        Self::default().with_method(Some(match kind {
            IntegratorKind::Rk4 => IntegrationMethod::RungeKutta4,
            IntegratorKind::Dp54 => IntegrationMethod::DormandPrince54,
        }))
    }

    /// Set [`Self::method`].
    #[must_use]
    pub const fn with_method(mut self, method: Option<IntegrationMethod>) -> Self {
        self.method = method;
        self
    }

    /// Set [`Self::abs_tol`].
    #[must_use]
    pub const fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.abs_tol = abs_tol;
        self
    }

    /// Set [`Self::rel_tol`].
    #[must_use]
    pub const fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = rel_tol;
        self
    }

    /// Set [`Self::min_step`].
    #[must_use]
    pub const fn with_min_step(mut self, min_step: f64) -> Self {
        self.min_step = min_step;
        self
    }

    /// Set [`Self::max_step`].
    #[must_use]
    pub const fn with_max_step(mut self, max_step: f64) -> Self {
        self.max_step = max_step;
        self
    }

    /// Set [`Self::initial_step`].
    #[must_use]
    pub const fn with_initial_step(mut self, initial_step: f64) -> Self {
        self.initial_step = initial_step;
        self
    }

    /// Set [`Self::max_steps`].
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Set [`Self::dense_output`].
    #[must_use]
    pub const fn with_dense_output(mut self, dense_output: bool) -> Self {
        self.dense_output = dense_output;
        self
    }
}

pub(crate) fn validate_integrator_options(
    opts: &IntegratorOptions,
) -> Result<(), PropagationError> {
    validate_step_options(opts)
}

pub(crate) fn validate_adaptive_integrator_options(
    opts: &IntegratorOptions,
) -> Result<(), PropagationError> {
    validate_step_options(opts)?;
    crate::validate::finite_positive(opts.abs_tol, "abs_tol").map_err(map_field_error)?;
    crate::validate::finite_positive(opts.rel_tol, "rel_tol").map_err(map_field_error)?;
    Ok(())
}

pub(crate) fn validate_dp853_options(opts: &IntegratorOptions) -> Result<(), PropagationError> {
    crate::validate::positive_step(opts.initial_step, "initial_step").map_err(map_field_error)?;
    crate::validate::finite_nonneg(opts.min_step, "min_step").map_err(map_field_error)?;
    crate::validate::positive_step(opts.max_step, "max_step").map_err(map_field_error)?;
    if opts.min_step > opts.max_step {
        return Err(PropagationError::InvalidInput(
            "min_step exceeds max_step".into(),
        ));
    }
    crate::validate::finite_positive(opts.abs_tol, "abs_tol").map_err(map_field_error)?;
    crate::validate::finite_positive(opts.rel_tol, "rel_tol").map_err(map_field_error)?;
    Ok(())
}

pub(crate) fn validate_integrator_epoch(
    value: f64,
    field: &'static str,
) -> Result<(), PropagationError> {
    crate::validate::finite(value, field)
        .map(|_| ())
        .map_err(map_field_error)
}

/// A field of [`IntegratorOptions`] that a method does not read.
pub(crate) struct UnreadField {
    pub(crate) name: &'static str,
    /// The method that runs, and what to state instead.
    pub(crate) reason: &'static str,
    value: fn(&mut IntegratorOptions) -> &mut f64,
}

/// The fields of [`IntegratorOptions`] that `method`, a resolved one, does not
/// read. [`IntegratorOptions::dense_output`] is not among them: its
/// documentation says what each method returns.
fn unread_fields(method: IntegrationMethod) -> &'static [UnreadField] {
    match method {
        IntegrationMethod::RungeKutta4 => &[
            UnreadField {
                name: "abs_tol",
                reason: "Runge-Kutta 4 runs and does not read it; initial_step sets its step",
                value: |opts| &mut opts.abs_tol,
            },
            UnreadField {
                name: "rel_tol",
                reason: "Runge-Kutta 4 runs and does not read it; initial_step sets its step",
                value: |opts| &mut opts.rel_tol,
            },
            UnreadField {
                name: "min_step",
                reason: "Runge-Kutta 4 runs and does not read it; initial_step sets its step",
                value: |opts| &mut opts.min_step,
            },
            UnreadField {
                name: "max_step",
                reason: "Runge-Kutta 4 runs and does not read it; initial_step sets its step",
                value: |opts| &mut opts.max_step,
            },
        ],
        IntegrationMethod::DormandPrince853 => &[
            UnreadField {
                name: "rel_tol",
                reason: "Dormand-Prince 8(5,3) runs and does not read it; abs_tol sets its \
                         accuracy, and IntegrationMethod::DormandPrince54 reads rel_tol",
                value: |opts| &mut opts.rel_tol,
            },
            UnreadField {
                name: "initial_step",
                reason: "Dormand-Prince 8(5,3) runs and does not read it; abs_tol sets its \
                         accuracy, and IntegrationMethod::DormandPrince54 reads initial_step",
                value: |opts| &mut opts.initial_step,
            },
        ],
        IntegrationMethod::DormandPrince54 => &[],
        IntegrationMethod::Automatic => unreachable!("the method is resolved"),
    }
}

/// The first field with a value that none of `defaults` has, although `method`,
/// a resolved one, does not read it.
pub(crate) fn stated_unread_field(
    method: IntegrationMethod,
    mut opts: IntegratorOptions,
    defaults: &[IntegratorOptions],
) -> Option<&'static UnreadField> {
    unread_fields(method).iter().find(|field| {
        let value = *(field.value)(&mut opts);
        defaults
            .iter()
            .all(|&(mut defaults)| value != *(field.value)(&mut defaults))
    })
}

/// `opts` with the fields that `method`, a resolved one, does not read at the
/// values of [`IntegratorOptions::default`], which [`check_method_options`]
/// accepts. For callers with defaults of their own.
pub(crate) fn without_unread_fields(
    method: IntegrationMethod,
    mut opts: IntegratorOptions,
) -> IntegratorOptions {
    let mut defaults = IntegratorOptions::default();
    for field in unread_fields(method) {
        *(field.value)(&mut opts) = *(field.value)(&mut defaults);
    }
    opts
}

/// Refuse values outside the domain of `method`, a resolved one, and fields
/// that differ from [`IntegratorOptions::default`] although the method does
/// not read them.
pub(crate) fn check_method_options(
    method: IntegrationMethod,
    opts: &IntegratorOptions,
) -> Result<(), PropagationError> {
    match method {
        IntegrationMethod::RungeKutta4 => validate_integrator_options(opts)?,
        IntegrationMethod::DormandPrince54 => validate_adaptive_integrator_options(opts)?,
        IntegrationMethod::DormandPrince853 => validate_dp853_options(opts)?,
        IntegrationMethod::Automatic => unreachable!("the method is resolved"),
    }
    match stated_unread_field(method, *opts, &[IntegratorOptions::default()]) {
        None => Ok(()),
        Some(field) => Err(PropagationError::InvalidInput(format!(
            "{}: {}",
            field.name, field.reason
        ))),
    }
}

fn validate_step_options(opts: &IntegratorOptions) -> Result<(), PropagationError> {
    crate::validate::positive_step(opts.initial_step, "initial_step").map_err(map_field_error)?;
    crate::validate::positive_step(opts.min_step, "min_step").map_err(map_field_error)?;
    crate::validate::positive_step(opts.max_step, "max_step").map_err(map_field_error)?;
    Ok(())
}

fn map_field_error(error: crate::validate::FieldError) -> PropagationError {
    PropagationError::InvalidInput(format!("{} {}", error.field(), error.reason()))
}
