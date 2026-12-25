# Changelog

All notable changes to `sidereon-core` are documented here.

## [Unreleased]

### Documentation

- The documentation of the SP3 continuity check and of `MergePrecedenceScope::Cell` describes products that alternate between a source with a coarser and one with a finer spacing: which order needs no setting, and which `OrbitResidualTolerance::base_m` serves for the other, with its price.

## [4.9.0] - 2026-12-24

### Changed

- `check_continuity` and every check built on it choose the built-in orbit limits of a Galileo satellite by the orbit its samples show, not by its number alone. If E14 or E18 is a satellite on a nearly circular orbit, it has the limits of the other Galileo satellites and is judged at 900 s as they are. If the samples show one orbit that is none of the published ones, such as the first one of these two satellites before March 2015, no sample passes: a residual that this orbit cannot leave is reported, and the others are counted in `residuals_skipped` with the reason `NoOrbitLimits`. A series that shows no single orbit, because it is corrupted, keeps the limits of its number. The eccentric orbit under another Galileo number has its own limits instead of findings on undisturbed samples. Limits the caller states are used as stated.
- The limits of the eccentric orbits of E14 and E18 go by the date, because their eccentricity grows. It was 0.161 at the end of 2016, passed 0.17 between 5 and 11 December 2026 and reaches 0.2075 in 2034. The largest eccentricity is 0.17 until the end of 2026, as before, 0.176 until the end of November 2027 and 0.21 from then on, until October 2058. The limit of 0.17 still covers the orbits in December 2026, because their axis is above its limit. With 0.176 the default tolerance in the middle of a run at 600 s is 0.99 m instead of 0.84 m. With 0.21 both satellites are still judged at 300 s, and no longer at 600 s, where the interpolation error is too large. `OrbitLimits::built_in`, which has no date, gives 0.21 instead of 0.17.

### Fixed

- The documentation of `acquisition::CommonIssuePlan` and of the issue functions in `data` said that only ultra-rapid centers take part. Every center whose catalog entry lists issues does, the near-real-time center `wum_nrt` with its hourly issues included. Which centers are asked is unchanged. The texts of `DataCatalogError::NoUltraIssue` and `NoAvailableUltraIssue` no longer say "ultra-rapid": "no issue at or before target" and "no available issue at or before target".

## [4.8.0] - 2026-12-24

### Added

- `positioning::solve_with_fallback_with_options` takes `FallbackOptions`: staleness, geodetic output, an optional `SolvePolicy`, and optional inputs for the broadcast solve, for example with the ionosphere coefficients of the navigation product. A precise fix that the policy refuses is `FallbackPolicyError::Precise`, also from a stale product, and broadcast is not tried in its place.
- `positioning::solve_with_doppler_velocity_with_policy` applies a `SolvePolicy` to the position of the Doppler solve. `SolvePolicy::default()` has the limits of the calls without a policy.
- `exact_cache::prune_exact_cache` removes committed entries below `products/v1` of a cache root by age and by total size (`ExactCachePruneOptions`: `max_age`, `max_total_bytes`, `path_grace`, `dry_run`) and reports every selected entry (`ExactCachePruneReport`, `ExactCachePruneItem`, `ExactCachePruneAction`, `ExactCachePruneReason`, `ExactCachePruneUntouched`, `ExactCachePruneError`). An entry is retired first and its files are deleted by the first prune after `path_grace`, one hour by default, so that the path of an earlier hit stays valid for that time. Entries that are locked or being fetched are skipped. The cache root may be a symbolic link; no link below it is followed, also not one that is put there during the prune, and files outside the layout stay and are listed. A prune creates no file to retire or remove an entry, except a missing lock file and the record of an entry whose commit record belongs to another user. On a full disk where even a rename has no room, a `path_grace` of zero still frees space. Without a limit nothing is pruned.
- `ExactProductCache::begin_single_flight` opens the cache with single-flight coordination by polling: `ExactCacheFlight::poll` returns `ExactCacheFlightStep::Hit`, `Owner` or `Wait` and never sleeps. `ExactCacheFlightRequest` lets a caller replace an entry it refused (`replace_entry`) or one that cannot be read (`replace_unreadable`), and a zero `wait_timeout` means one poll.
- `acquisition` (also `sidereon::acquisition`), sans-I/O decisions for product fetches. `product_request_target` and `resolve_product_redirect` check the first address and every redirect, name the credentials a request may carry (`ProductCredentialScope`) and never return an `http` URL. For `DistributionSource::NasaCddis` only `cddis.nasa.gov` and `urs.earthdata.nasa.gov` on port 443 are allowed, and a redirect to `http` on one of these two hosts becomes the same address over `https`. At most `MAX_PRODUCT_REDIRECTS` (8) redirects are followed.
- `acquisition::catalog_source_action` and `acquisition::summarize_catalog_sources` define the fallback over an ordered source list, with `ProductSourceOutcome`, `ProductSourceAction` and `ProductSourceSummary`.
- `acquisition::CenterFailurePolicy` and `acquisition::CenterAbsenceReason` describe centers that contribute nothing to a combined product and separate failures from products that are not there.
- `acquisition::CommonIssuePlan` finds the newest ultra-rapid issue that all, or a stated number of, centers have (`CommonIssueRequirement`, `CommonIssueStep`, `CenterIssueOutcome`, `CommonIssueError`).
- `acquisition::is_retryable_product_status` names the HTTP statuses after which the same address is requested again (408, 429 and 500 to 599), and constants hold the default behaviour of a fetch: `DEFAULT_PRODUCT_REQUEST_ATTEMPTS` (3), `MAX_PRODUCT_REQUEST_ATTEMPTS` (32), `DEFAULT_PRODUCT_RETRY_WAIT` (0.5 s, doubled before each later attempt), `DEFAULT_PRODUCT_STALL_TIMEOUT` (30 s without data) and `DEFAULT_EXACT_CACHE_LOCK_TIMEOUT` (30 minutes, as `ExactCacheSingleFlightOptions::wait_timeout`).
- `data::PRODUCT_CACHE_LAYOUT_ROOT` and `ProductIdentity::cache_product_relpath` give the path of a product entry in the product cache, `products/v1/<source>/<family>/<key>/<official filename>`. `ProductIdentity::cache_relpath` is unchanged; it is a shorter path that the product fetch functions do not use.
- `ProductIdentity::without_format_version`, `is_satisfied_by`, `is_served_by_cached` and `cache_lookup_alternatives` relate requests with and without a format version, so that a product cached under one can serve the other. A stated version is served only by an entry with exactly that resolved version and the same source.
- A `with_*` setter for each optional field of `RelposOptions`, `EmissionMediaBatchOptions`, `ObservableMediaOptions`, `PredictOptions`, `TransmitTimeOptions`, `MediaPredictOptions`, `IntegratorOptions`, `TcaFinderOptions`, `OrbitFitOptions`, `GeoidGridSpec`, `HorizonMaskOptions`, `DtedLookupOptions`, `LambdaSearchOptions`, `FitConfig`, `PassFinderOptions`, `PppCorrectionsOptions`, `CodeBiasOptions`, `precise_positioning::TroposphereOptions`, `StationDisplacementOptions`, `BroadcastFitOptions` (except the message, which `for_message` takes), `MidasOptions`, `TrajectoryFitOptions`, `StepDetectionOptions`, `ObserveOptions`, `LooseCouplingConfig`, `TightCouplingConfig`, `InertialFilterConfig`, `EkfUpdateOptions`, `UkfUpdateOptions` and `UnscentedTransformOptions`, and in `trust-region-least-squares` of `BvlsOptions`, `NnlsOptions` and `QpOptions`. A setter of an `Option` field takes the `Option`.
- `Default` for `rtk_filter::UpdateOpts`, `SearchOpts`, `ResidualValidationOpts` (no validation, no exclusion) and `ValidatedFixedSolveOpts`, `rtk_filter::defaults::HOLD_SIGMA_M`, and `MovingBaselineOpts::new` for a measurement model.
- `IntegratorOptions::for_kind` selects the explicit method of an `IntegratorKind`, and `TcaPcOptions::from_optional_covariances` takes the fallback covariance for a side without one.
- `label` and `from_label` on `OpsMode`, `IonexCoveragePolicy`, `IonexMissingNodePolicy`, `IonexMappingPolicy`, `DtedInterpolation`, `HorizonCoveragePolicy` and `trust_region_least_squares::Loss`. `from_label` accepts exactly the snake_case text that `label` returns.
- `astro::time::convert` (re-exported under `astro::time` and `sidereon::astro::time`) adds one scale-explicit public set of bidirectional time conversions with typed field-level errors (`TimeConversionError` with `field()`, covering `NotFinite`, `OutOfRange`, `InvalidLeapSecond`, `BeforeLeapSecondTable`, `UnsupportedScale`, and `NotWholeUnit`), `CalendarDateTime`, constants (`UNIX_EPOCH_JD`, `UNIX_EPOCH_MJD`, `UNIX_EPOCH_JDN`, `J2000_UNIX_SECONDS`, `BDT_EPOCH_JD`, `BDT_EPOCH_MJD`, `BDT_EPOCH_JDN`), and a module-level input-to-function guide:
  - Same-scale Unix integer timestamps (`instant_from_unix_seconds`, `instant_from_unix_microseconds`, `instant_from_unix_nanoseconds`, `instant_to_unix_seconds`, `instant_to_unix_microseconds`, `instant_to_unix_nanoseconds`, and matching `Instant` methods) and leap-second-aware cross-scale UTC Unix conversions (`utc_unix_seconds_to_instant`, `utc_unix_microseconds_to_instant`, `utc_unix_nanoseconds_to_instant`, `instant_to_utc_unix_seconds`, `instant_to_utc_unix_microseconds`, `instant_to_utc_unix_nanoseconds`, plus `TimeScales::from_utc_unix_seconds`, `from_utc_unix_microseconds`, `from_utc_unix_nanoseconds`, and their `_validated_with_tables` variants), handling post-1972 exact integer steps, 1960–1971 exact rational rubber-second drift, and pre-1960 refusal. `TimeScales::from_utc_unix_*` refuse what `TimeScales::from_utc` refuses: times before 1960 and the labels skipped at the end of 1961-07-31 and 1968-01-31.
  - Unix and J2000 counts of an instant with a finer fraction, in its own scale (`instant_to_rounded_unix_seconds`, `instant_to_rounded_unix_microseconds`, `instant_to_rounded_whole_j2000_seconds`) and in UTC (`instant_to_rounded_utc_unix_seconds`, `instant_to_rounded_utc_unix_microseconds`), with matching `Instant` methods. `TimeRounding` selects the nearest unit, a tie going to the later one, or the last unit at or before the instant; the exact value is rounded once. `LeapSecondHandling` refuses a `:60` label, the default, or counts it as the same fraction of the second after it, as Unix time does.
  - Every function of the module that has the scale reads a `:60` label in both forms the engine stores: that of the calendar and ISO 8601 functions, and that of SP3 and RINEX clock epochs, the boundary after the label with a negative fraction. `instant_to_calendar` returns the label; the other extractors refuse it.
  - Year and one-based fractional day of the year, as in a TLE epoch (`instant_from_day_of_year`, `instant_to_day_of_year`, `Instant::{from_day_of_year, to_day_of_year}`).
  - Scale-tagged Gregorian calendar fields with fractional seconds (`CalendarDateTime`, `instant_from_calendar`, `instant_to_calendar`, `Instant::from_calendar`, `Instant::to_calendar`), validating per-scale minute lengths (`:60` accepted only on UTC and GLONASST positive leap-second boundaries and refused on continuous scales).
  - Normalized two-part Julian Dates and Modified Julian Dates with exact rational whole-day carries keeping `fraction` in `[0.0, 1.0)`; `instant_from_julian_date_split` keeps a pair that stores a UTC or GLONASST `:60` label bit for bit, and MJD has no form for one (`normalize_julian_date_split`, `instant_from_julian_date_split`, `instant_to_julian_date_split`, `normalize_mjd_split`, `instant_from_mjd_split`, `instant_to_mjd_split`, `mjd_split_from_julian_date_split`, `julian_date_split_from_mjd_split`, `JulianDateSplit::normalized`, `ModifiedJulianDateSplit::{normalized, from_julian_date_split, to_julian_date_split}`, `Instant::{from_normalized_julian_date, to_julian_date_split, from_normalized_mjd_split}`, and `TimeScales::{tt, ut1, tdb, tcg, tcb}_julian_date_split` and `{tt, tdb, tcg, tcb}_instant`).
  - GNSS week and seconds of week for GPS, Galileo (continuous RINEX week), BeiDou, and QZSS (`instant_from_gnss_week_tow`, `instant_to_gnss_week_tow`, `instant_from_gps_week_tow`, `instant_to_gps_week_tow`, `instant_from_galileo_week_tow`, `instant_to_galileo_week_tow`, `instant_from_beidou_week_tow`, `instant_to_beidou_week_tow`, `GnssWeekTow::{to_instant, from_instant}`, and `Instant::{from_gnss_week_tow, to_gnss_week_tow}`).
  - Lossless civil-midnight binary64 J2000 second splits and exact whole J2000 second conversions (`split_julian_date_from_binary_j2000_seconds`, `instant_from_j2000_seconds`, `instant_to_j2000_seconds`, `instant_from_whole_j2000_seconds`, `instant_to_whole_j2000_seconds`, `JulianDateSplit::from_binary_j2000_seconds`, and `Instant::{from_j2000_seconds, to_j2000_seconds, from_whole_j2000_seconds, to_whole_j2000_seconds}`).
  - Each conversion forms one exact rational value, takes its nearest `f64` once, and applies its range check to that final value after any whole-day or whole-week carry; `TDB`, `TCG` and `TCB` values keep the bits of the existing `TimeScales` paths. Calendar seconds are read as the ISO 8601 parser reads them, except that a second within about `1e-11` s of the end of a `23:59` UTC or `02:59` GLONASST minute stays in that minute. Fractional seconds of week and J2000 seconds are read as exact binary values and can come back one unit in the last place away. A canonical `*.5` or `*.0` split stands for the 0.1 ns tick it encodes in `instant_to_calendar`, `instant_to_gnss_week_tow`, `instant_to_j2000_seconds`, `instant_to_day_of_year` and the rounded counts.
- `with_*` setters for every field of `SolvePolicy`, `RobustConfig`, `quality::SolutionValidationOptions`, `StaticSolveOptions` and `velocity::VelocitySolveOptions`, and `SppPlacementOptions::with_beidou_if_bias_corrected`.
- `velocity::DopplerEarthRotation::label` and `from_label` (`rtklib_resdop`, `range_derivative`).
- `ephemeris::ContinuityOptions::orbit_residual_tolerance` (`OrbitResidualTolerance`, `OrbitLimits`, `ContinuityOptions::with_orbit_residual_tolerance`) judges each held-out sample of `check_continuity` with `base_m + bound_factor * bound`, where `bound` is the largest error the eleven-node interpolation of a Kepler orbit can have at that sample, from the epochs of the nodes and from the smallest semi-major axis and largest eccentricity of the satellite's orbit. Defaults are 0.2 m, 1, and a largest tolerance of 1 m; a sample that would need more is not judged. The limits are those the caller states per satellite or per system, else `OrbitLimits::built_in`, a table for GPS, GLONASS, Galileo, BeiDou and QZSS with separate entries for Galileo E14 and E18 and for the geostationary BeiDou numbers; `OrbitResidualTolerance::without_built_in_limits` leaves the table out. Nothing is taken from the positions under test. `ContinuityOptionRejection::OutOfRange` refuses an axis of zero, an eccentricity of one or more, and a largest tolerance below `base_m`.
- `ephemeris::assess_continuity` gives the report of `check_continuity` together with every sample it counts in `residuals_skipped`, each as an `UntestedContinuitySample` with an `UntestedSampleReason` (`NoPrediction`, `OutsideNodes`, `ToleranceAboveMaximum`, `NoOrbitLimits`). `ContinuityAssessment::verdict_for_window` refuses the windows a defect or such a sample can influence, and `untested_influencing` names the samples. `untested_continuity_samples` gives the list alone, and `MergeContinuityReport::untested` and `untested_influencing` give it for a merge.
- `sample_with_limit`, `dop_series_with_limit`, `visibility_series_with_limit`, `passes_with_limit`, `compare_window_with_limit`, `compare_window_epochs_with_limit`, `signal::replica_with_limit`, `simulate_scenario_with_media_and_limit`, `simulate_scenario_with_source_media_and_limit` and `scenario_source_transcript_fingerprint_with_limit` take the most entries a request may have. `max_steps` with `with_max_steps` does so on `ReducedOrbitSourceFitOptions`, `ReducedOrbitSourceDriftOptions` and `PiecewiseOrbitSourceFitOptions`. The defaults are public constants, such as `ephemeris::DEFAULT_MAX_SAMPLE_ROWS`.
- `ScenarioEpochRange::try_epochs_j2000_s` returns the epochs of a scenario or an error where there are more than the caller allows or than the memory holds. `epochs_j2000_s` is unchanged and still ends the process on such a count.
- A `with_*` setter for each field of `precise_positioning::FloatSolveOptions` and `PppAutoInitOptions`.
- `label` and `from_label`, as on the enums above, on `Iso8601DateFormat`, `Iso8601Separator`, `Iso8601UtcSuffix`, `CdsDayWidth`, `CdsSubmillisResolution`, `ValidityMode`, `DegradeReason`, `TimeScaleInputErrorKind`, `TimeRounding`, `LeapSecondHandling`, `C04Series`, `LeapSecondFileFormat`, `EopFlag`, `FinalsValueSource`, `CelestialPoleConvention`, `MissingFieldPolicy` and `TimeOffsetErrorCode`.
- `MmapPreciseEphemerisInterpolant::product_epochs` returns the epochs of the SP3 product a store was written from as `Instant`s, `:60` labels included, and `product_records` the positions and clocks it holds for a satellite. A store without a product epoch list, and an epoch that no label is stored as, are a `PreciseStoreEpochError`.
- `astro::constants::time::SECONDS_PER_WEEK_I64`, `astro::time::civil::{MJD_EPOCH_JDN, J2000_MJD, J2000_MIDNIGHT_JD}`, `astro::time::gps_coord::GPS_EPOCH_TO_J2000_WHOLE_S` and `astro::time::convert::J2000_TO_BDT_EPOCH_WHOLE_S`, time constants the crate held in several private copies.
- `positioning::DEFAULT_WITH_GEODETIC` (`true`) is the default for the `with_geodetic` argument of the solves that take one.
- `least_squares::solve_trf_with_subproblem`, a public field `subproblem` with a `with_subproblem` setter on `FitConfig`, `BroadcastFitOptions`, `TrajectoryFitOptions` and `StaticSolveOptions`, and `SourceLocateConfig::subproblem` select the trust-region step. `TrustRegionSubproblem` is re-exported next to them.
- `PcMethod` has a default, `Alfano2005`, which `CatalogScreeningOptions` already had and now takes from there. For probabilities of 1e-7 or more, against integrals of higher accuracy, its largest relative error is 7.1e-4 over 440 chosen disks and 6.2e-3 in 6000 random cases; it is 9.7e-3 and 4.7e-2 for `FosterNumerical`, and `FosterEqualArea` can be wrong by its full value.
- `geoid::coarse_geoid_undulation`, `coarse_geoid_undulations_rad`, `coarse_geoid_undulations_deg`, `coarse_orthometric_height_m` and `coarse_ellipsoidal_height_m` read the built-in 30-degree grid.
- `MissingFieldPolicy::Keep`, `Iers2010EopSample::MISSING`, `Iers2010EopSample::lod` and `Iers2010EopSample::celestial_pole_offsets` keep a blank `LOD`, `dX` or `dY` of an EOP row apart from zero.
- `IgsErpFile::to_iers2010_eop_samples_with_policy` and `to_iers2010_provider_with_policy` take a `MissingFieldPolicy` for days without `dX`/`dY`.
- `EarthShadowModel` has a default, `Wgs84Oblate`, which every type with an Earth figure option uses.
- `astro::bodies::SUN_MOON_SCAN_STEP_SECONDS` (300 s), `ils::DEFAULT_CANDIDATE_LIMIT` (200,000) and `DEFAULT_PARALLEL` (`true`) are the defaults for the scan step of Sun and Moon events, the lattice size of `bounded_ils_search` and the choice between the serial and the parallel form of a batch.
- Every receiver solve takes limits and a coarse search. New are `solve_with_placement_pseudoranges_and_policy`, `solve_with_solver_and_policy` and `dgnss::solve_position_with_policy` with a `SolvePolicy`, `StaticSolveOptions::with_validation` and `with_coarse_search_seeds`, `FdeSppOptions::with_coarse_search_seeds`, and `StaticReferenceStationRinexOptions::with_code_policy`. `solve_broadcast` has no such form, because `solve_with_policy` takes the broadcast store. `solve_rtklib` has none, because it returns what RTKLIB returns. `solve_doppler_velocity` solves no position.
- `ReceiverSolution::extrapolated_sats`, `StaticSolution::extrapolated_sats`, `velocity::VelocitySolution::extrapolated_sats` and `precise_positioning::extrapolated_sats` name the satellites whose state a solve took from outside the records of a precise product. These solves extrapolate up to 900 s, as before. So do the tight fusion, `dgnss::pseudorange_corrections`, the two builders of RTK arcs from RINEX, and `geometry::dop_at_epoch`, `visible`, `passes` and their series, whose results do not name the satellites; their documentation says that they extrapolate.
- `Sp3InterpolationOptions::with_extrapolate`, `PredictOptions::with_extrapolate` and `TransmitTimeOptions::with_extrapolate` state that a state outside the records of a satellite may be extrapolated, as does `MmapPreciseEphemerisInterpolant::with_extrapolate`.
- `OrbitSource::neighbour_position_at_j2000_s` gives the orbit comparisons the position beside an epoch from which they form a velocity, also where it lies just outside the records.
- `SbasCorrectionStore::has_usable_iono_grid` says whether a store holds an ionosphere grid of a GEO that a solve at a given time can use: the GEO is not disabled, the grid is not expired and it has a usable point. `SbasCorrectedEphemeris::apply_ionosphere` puts such a grid into the solve inputs and switches the ionosphere correction on where there is one. A stated `true` or `false` takes effect in either case.
- `rtk::double_differences_with_elevations` chooses the highest satellite of each system as the reference for `ReferenceSelection::Auto`. `double_differences` has no elevations and still takes the first by name.
- `ephemeris::DEFAULT_CLOCK_MIN_COMMON` (5), `rtk_filter::defaults::SAGNAC` (`true`) and `rtk_filter::defaults::APPLY_TROPOSPHERE` (`true`) state the defaults for the least number of common clocks when products are combined, for the Earth-rotation correction of RTK ranges, and for the troposphere correction of wide-lane and ionosphere-free arcs. `rtk_filter::defaults::PARTIAL_MIN_AMBIGUITIES` (4) existed.
- `CycleSlipPolicy` has a `Default`, `SplitArc`, and `RtkDualCycleSlipConfig` and `WideLaneOptions` have one. The latter asks for 10 samples (`rtk_filter::defaults::WIDE_LANE_MIN_EPOCHS`), a tolerance of half a cycle, and leaves shorter fragments out.
- `RtkArcConfig::min_ambiguity_epochs`, by default `rtk_filter::defaults::MIN_AMBIGUITY_EPOCHS` (2), is the least number of epochs of a part that a cycle slip or a gap has cut off from the arc of a satellite. The observations of a shorter part are left out, unless an epoch would keep fewer than four double differences or a constellation would lose the only satellite it has in all its epochs. A satellite that rises, sets or is seen briefly without a slip or a gap stays. `with_min_ambiguity_epochs(1)` keeps every part.
- `SurfaceMet::STANDARD_SEA_LEVEL` and `tropo::Met::STANDARD_SEA_LEVEL`, the standard atmosphere at sea level, and `SurfaceMet::UNSTATED` and `tropo::Met::UNSTATED`, for which a solve takes the standard atmosphere at the receiver height.

### Changed

- `validate_exact_product_set`: an expected identity without a format version now accepts the one available identity that is equal in every other field. Such a set was refused before, for example a catalog request checked against its own resolved identity. A stated version still needs exactly that version, and two available versions for one open entry are still refused. Sets that were accepted stay accepted.
- The default hold-out tolerance of `ContinuityOptions::for_orbit_class` is `OrbitResidualTolerance::default()`, which follows the orbit, instead of a flat 1.0 m: `residual_tolerance_m` is `None` instead of `Some(1.0)`, and `orbit_residual_tolerance` is set. On 160 GNSS products of 1996 to 2026 thinned to 900 s, the flat tolerance flagged 2420 of 5022 GPS series and found about 10 percent of the 1 m steps placed more than ten samples from the ends of a run. The new one flags three GPS series, two at a maneuver and one where the product changes from observed to predicted positions, and finds all of those steps except for E14 and E18, which it does not judge at 900 s. A residual above its tolerance is always a finding; one below a tolerance of more than 1 m is not judged. A flat tolerance stated in `residual_tolerance_m` judges every satellite as stated, also on top of the default options. To switch the residual check off, set both fields to `None`.
- `ContinuityReport::attested` and `MergeContinuityReport::attested` are false when `residuals_skipped` is above zero. They were true for a series without defects of which nothing had been judged. Without defects such a report means that nothing was found and that not everything was verified, as for most GNSS satellites at 1800 s, the first and last samples of a GPS run at 900 s, and SBAS and NavIC satellites under the default tolerance. The window verdicts refuse a window that rests on a sample that was not judged. `ContinuityReport::verdict_for_window` does not know where those samples are and refuses every window when there are any; `ContinuityAssessment::verdict_for_window` does.
- `check_continuity` no longer judges the first or last sample of a run beside a gap when it lies outside the nodes of its prediction, whatever the tolerance; it is counted in `residuals_skipped`. The extrapolation missed undisturbed GPS samples by up to 500 m at 900 s, which was reported as a `HoldOutResidual`.
- `sidereon inspect --window`: the `continuity` line says `not_judged` for a product without defects that was not judged completely, and the `window_continuity` line has `influencing_not_judged`.
- `ExactProductSetError::Mismatch` lists its identities sorted by identity instead of in input order. Its text names a missing entry without a format version by filename as well, and lists the available versions when more than one matches.
- `ExactProductCache::cleanup_abandoned` keeps an entry that a prune retired for the `path_grace` of that prune.
- `ExactProductCache::cleanup_abandoned` deletes nothing if the control directory can be used but not listed (for example mode 0311), because it cannot see which entries a prune retired. 4.7.0 deleted the entries there that are not committed.
- `sidereon-core` depends directly on `libc` on Linux and macOS, which it used through `getrandom` before.
- The anomaly conversions, `propagate_kepler`, and the conversions between states and classical, equinoctial, and modified equinoctial elements take about a quarter to two thirds of the time of 4.7.0 on ordinary orbits, and `ClassicalElements::new` about four fifths. Results are unchanged. `solve_kepler` takes the same time as before, because its iteration count depends on the arithmetic.
- `nequick_g_stec_tecu` and `nequick_g_delay_m`, VMF1 in `tropo_mapping` and `shapiro_wilk` are faster, with unchanged results. A ray of NeQuick-G takes about a fifth of the time of 4.7.0, VMF1 about a third, and Shapiro-Wilk between a half and three quarters for samples of 10 to 100 values. A first step with shorter functions and proven error bounds decides most results. Where it leaves a rounding open, the steps of 4.7.0 follow.
- Functions that form a list from a start, an end and a step, or from a count, refuse a request above a default limit before they take memory for it: `ephemeris::sample`, `dop_series`, `visibility_series`, `passes`, `compare_window`, `compare_window_epochs`, the source-backed reduced-orbit fits and drifts, the scenario simulation and `signal::replica`. On targets with 64-bit addresses such a request needed more than 64 GiB for its lists, or did not end. Each default is the length at which the lists that every entry adds to take 64 GiB, or 1 GiB on targets with 32-bit addresses (`dop_series`: 2^32 and 2^26 samples), and the error is the one the function gives for an invalid step or count. A 32-bit target that had room for more than 1 GiB returned a result for some of the requests that are refused now, such as `ephemeris::sample` with 16,777,217 rows; the forms with a stated limit still give it. The lists of the results of these functions give the same error where the memory has no room for them. All shorter requests return what they returned.
- Four more functions refuse a stated size that no memory holds before they take memory for it, where it ended the process: `Ecom2SolarRadiationPressure::parameter_names` (more than 2^31 names, `PropagationError::InvalidInput`), `bounded_ils_search` (a `radius` with more than 2^33 candidates for the single ambiguities, whatever `candidate_limit` is, `IlsError::InvalidInput`), `SphericalHarmonicGravity::from_normalized_coefficients` (a `max_degree` above 46,339, `PropagationError::InvalidInput`) and `astro::math::linear::normal_equations_weighted` (a matrix above 64 GiB, or a first row of another length, `None`). On targets with 32-bit addresses the limit is the 4 GiB they address: 214,748,364 names, 2^29 candidates, degree 11,583 and a matrix of 4 GiB. A smaller size the memory has no room for gives the same error. `IcgemGravityField::gravity` and `gravity_in_tide_system` give the new `IcgemError::OutOfMemory` there.
- `ExactProductCache::lock` with a timeout beyond the range of the clock, such as `Duration::MAX`, waits for the lock. It returned `LockTimeout` at once.
- `StaticSolveOptions::default` asks for the geodetic coordinates of the position: `with_geodetic` was `false` and is `true`, so `StaticSolution::geodetic` is set. The position and every other field of the solution are the same. `FallbackOptions::default` asks for them too.
- `orbit_determination`: an `OrbitFitEstimator::TrustRegion` fit, also as the fallback of `Auto`, that states no integration method (`None` or `Some(Automatic)`) integrates with Dormand-Prince 8(5,3), like normalized QR and `propagate_states`, instead of with the 4.3.0 choice, Dormand-Prince 5(4) with the 4.3.0 frame, covariance and radial/along/cross arithmetic. On one-day arcs of seven GPS satellites the state moves by at most 0.3 mm and 4.4e-8 m/s, and the residual RMS by at most 0.06 mm. `IntegrationMethod::DormandPrince54` states the old integration method.
- Eckstein-Hechler: `EcksteinHechlerTerms::Published` is the default instead of `Orekit`, in `EcksteinHechlerPropagator::new` and `from_mean_elements`, `eckstein_hechler_mean_elements` and `eckstein_hechler_osculating_elements`. Orekit 13.1.10 has a wrong constant in one first-order term and omits two second-order terms. Over one day of 108 near-circular low orbits the default is 60.0 m RMS from numerical integration of the zonal field, against 70.7 m; Orekit's terms are closer on 64 of them, most by little. Positions move by about 21 m at eccentricity 0.001 and 107 m at 0.005. `EcksteinHechlerTerms::Orekit` with the `_with_terms` forms keeps its bits.
- The nonlinear fits take the trust-region step of MINPACK's `lmpar` (`TrustRegionSubproblem::MinpackLmpar`) instead of SciPy's, which misses the shortest step where the Jacobian lacks rank. The minimum is the same; the path to it, and so the last digits, differ. Measured on real data and test cases: broadcast ephemeris fits keep their bits in all but one case, whose cost moved by 1.2e-6 of its value, single-epoch positions moved by up to 8e-9 m, and with robust weights by up to 0.4 mm for a single epoch and 0.5 mm in a static solve, sources by less than 1e-9 m where the sensors determine them well and by up to 0.07 m where they do not, and reduced orbits by 7 mm. TLE fits of a geostationary orbit move by up to 1 m, reach a cost that is no higher and take 4 evaluations instead of 26 to 35. `TrustRegionSubproblem::SciPy` keeps the old bits, in `positioning::solve_with_solver` as `SolverRecipe::ScipyHostLapackReference`. The reduced-orbit fits have no such option.
- `TrustRegionSolve::OwnedGaussianFirstTie` is the default instead of `NalgebraLu`, and `SolverRecipe::OwnedDeterministicTrf`, which uses it, instead of `NalgebraTrfLegacy`, also in `EstimationRecipe::spp()` and `EstimationRecipe::default()`. The last bits of the old choice depend on the platform; the converged solutions agree to the solver tolerances. This concerns callers that pass these defaults, for example to `positioning::solve_with_solver`. `positioning::solve` and the SPP reference strategy solve as RTKLIB `estpos` does and keep their bits. The old choices stay available by name.
- `DecayConfig::new` propagates with `PropagationForceModel::TwoBodyJ2` instead of `TwoBody`. J2 changes the altitude along the orbit, so the decay time depends on the argument of latitude of the state: for circular orbits of 200 to 350 km with 0.022 m²/kg, over all inclinations and arguments of latitude tried, it changes by -34 % to +63 %. `with_force_model(PropagationForceModel::TwoBody)` keeps the old result.
- `geoid::geoid_undulation`, `geoid_undulations_rad`, `geoid_undulations_deg`, `orthometric_height_m` and `ellipsoidal_height_m` read the embedded EGM96 1-degree grid instead of the 30-degree grid. The two differ by 20.3 m RMS over the Earth and by up to 78.1 m, at 30 S 109 E (-39.9 m against 38.2 m before). The 30-degree grid stays under the `coarse_` names.
- `FinalsConversionOptions` and `C04ConversionOptions` keep a blank `LOD`, `dX` or `dY` as missing (`MissingFieldPolicy::Keep`) instead of reading it as 0. `finals*` files leave `LOD` blank in every predicted row and `dX`/`dY` in the later ones. `UT1 - UTC` and the pole of these rows stay usable in `to_ut1_entries`, `to_polar_motion_provider` and `Iau2006Rotation`. `Iers2010EarthOrientationProvider` takes a missing `LOD` from the slope of `UT1 - TAI`, within 0.04 ms of the published values in the reference rows, where 0 was wrong by up to 1.3 ms (1.1e-12 rad/s of the rotation rate). It gives nothing, `UT1` included, for epochs next to a row without `dX`/`dY`, whose size is up to about 0.45 mas (14 mm on the ground, 60 mm at a GPS orbit) in the reference rows. `MissingFieldPolicy::Zero` keeps the old values.
- `IgsErpFile::to_iers2010_eop_samples` marks days without `dX`/`dY` as missing instead of 0.0, so the provider of `to_iers2010_provider` refuses every epoch of a file without these columns, as most IGS files are. To transform with `dX = dY = 0` as before, state it: `to_iers2010_provider_with_policy(tide_policy, MissingFieldPolicy::Zero)`. This leaves out up to about 0.45 mas (14 mm on the ground, 60 mm at a GPS orbit).
- `SeasonOptions::default()` takes the shadow of the WGS84 ellipsoid (`EarthShadowModel::Wgs84Oblate`) instead of a sphere of the equatorial radius, as `SolarRadiationPressure` and the ECOM models do. Eclipse seasons become shorter and crossings of the shadow briefer. The largest changes found over the year 2025 for a few orbits of each kind: the ends of a season move by 1.0 h for GPS, 0.5 h for GLONASS, 1.9 h for geostationary orbits, 4.7 h at 500 km altitude and 51.6 degrees inclination, and 35 h for a sun-synchronous orbit at 700 km, which loses 40 of 1254 crossings. The time in shadow of one crossing falls by 8 to 11 s on average (40 s for the sun-synchronous orbit); the largest loss found is 119 s for GPS, in a grazing crossing, 137 s for geostationary orbits and 265 s at 700 km. Other orbits can change more. State `with_earth(EarthShadowModel::Spherical)` for the old seasons. `shadow_fraction`, `status` and the other shadow functions without an Earth model still take the sphere.
- `IntegratorOptions`: a field that the running method does not read is refused with `InvalidInput`, which names the field and the method, if its value is not the default. This concerns `rel_tol` and `initial_step` with Dormand-Prince 8(5,3), stated or selected by `Automatic`, and `abs_tol`, `rel_tol`, `min_step` and `max_step` with RK4. They had no effect before, so a call that is not refused keeps its bits. What to do: remove the field; with 8(5,3), set the accuracy with `abs_tol`, or state `IntegrationMethod::DormandPrince54`, which reads all of them. The orbit fits refuse the same fields, the parameter fits with `OrbitFitError::InvalidOption`. A parameter fit with 8(5,3) also refuses an `abs_tol` other than the default next to `NormalizedQrOptions::position_tolerance_m`, which replaces it: state one of the two. The exception to "no effect" is an arc that 8(5,3) restarts on DP54 because values in metres leave the binary64 range: that restart now always has the default `rel_tol` and `initial_step`.
- `wasm32` modules are smaller, with unchanged results. VMF1, Shapiro-Wilk, Lambert, the RTCM SSR ionosphere and the range check of lengths in `astro::iod` are compiled without their step in 256 bits there. The rare arguments of these that a double-double does not decide take about 50 to 130 times as long, up to about 300 times. NeQuick-G keeps the step, which rays of some meters or less need, and has fewer copies of its code. The new first step more than halves the time of NeQuick-G and of the VMF1 formula on `wasm32` too, measured with `opt-level = "s"`. Shapiro-Wilk does without it there: it would save a third to a half of the time for samples of 3 to 15 values, which is below half a microsecond, and a tenth to a third for larger ones. Other targets are as before.
- `astro::iod::gibbs` and `hgibbs` and `astro::relative::cw_stm` and `cw_propagate` are 2 to 3.5 times as fast, and `gauss_angles` takes about a third less time on wide arcs. On short ones, such as 5 minutes on either side in an ordinary orbit, it takes between 7 percent less (aarch64) and 8 percent more (x86-64). They evaluate their formulas first in double-double arithmetic with one proven error bound for the whole formula, and as before where it does not decide the rounding. Results and errors are unchanged.
- `sbas::SbasIonoVarianceModel` defaults to `Do229`, the DO-229D variance of the slant ionospheric delay, where it was `RtklibAgeScaled`. RTKLIB multiplies that variance by `9e-8` times the age of the grid point. For GIVEI 5 at the zenith the variance is 0.2994 m² at any age, where it was 0 m² at age 0 and 1.6e-6 m² after 60 s, so that single-point solutions no longer give SBAS-corrected pseudoranges too much weight. A covering cell without a finite GIVE variance now rejects the satellite with `SbasIonoUncovered`. `SbasIonoGrid::with_variance_model(SbasIonoVarianceModel::RtklibAgeScaled)` gives the former values.
- `velocity::DopplerEarthRotation` defaults to `RangeDerivative`, the time derivative of the Earth-rotation term of the range, where it was `RtklibResdop`, which has the opposite sign. The range rate of a GPS satellite changes by 2 to 12 mm/s, and the velocity of a receiver at about 224 m/s by about 10 mm/s. `DopplerVelocityOptions::with_earth_rotation(DopplerEarthRotation::RtklibResdop)` gives the former values.
- `ephemeris::BroadcastSelectionPolicy` defaults to `LatestUsable`, where it was `RtklibNearestReference`. A store takes the usable record transmitted last at the query epoch in place of the record whose reference epoch is nearest. A satellite is no longer lost behind an unhealthy record with a nearer reference epoch, and no record is used before its transmission while an earlier one is usable. Over 25 June 2020 the RMS difference of the GPS broadcast orbits at one station from the CODE final orbits falls from 1.402 m to 1.382 m. Unusable records also give no state in a store built with `BroadcastEphemeris::new`, for example a fitted CNAV record that states no URA index. `BroadcastEphemeris::set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference)` gives the former selection.
- `TroposphereModel` defaults to `SaastamoinenNiell` in the single-point, static and RINEX solves, where it was `Rtklib`, which maps the zenith delay with one over the sine of the elevation. At sea level and 50 degrees latitude the delay is 24.25 m at 5 degrees (was 27.84 m), 13.28 m at 10 degrees (13.97 m), 4.77 m at 30 degrees (4.85 m) and 2.39 m at the zenith (2.43 m). Single-point fixes move up by 0.2 to 0.5 m. Without stated weather, which is `SurfaceMet::default()`, the solves use the standard atmosphere at the receiver height with a relative humidity of 0.5 instead of sea-level values. Stated weather takes effect as it stands; the former default did not read it. `SurfaceMet::STANDARD_SEA_LEVEL` with `SaastamoinenNiell` gives the delays that this model had without stated weather. `with_troposphere_model(TroposphereModel::Rtklib)` gives the former delays.
- `SurfaceMet::default()` is `SurfaceMet::UNSTATED`, zero in all three fields, where it was 1013.25 hPa, 288.15 K and a relative humidity of 0.5, which are `SurfaceMet::STANDARD_SEA_LEVEL` now. Code that reads weather from the default, or fills single fields from it (`SurfaceMet { pressure_hpa: 990.0, ..SurfaceMet::default() }`), has to name that constant: the solves refuse weather that is zero in one or two fields.
- The precise point positioning solves with `TroposphereOptions::enabled` and no stated weather use the standard atmosphere at the receiver height with a relative humidity of 0.5, where they used the sea-level values at any height. `TroposphereOptions::disabled()`, from which options are built, holds `Met::UNSTATED` instead of 1013.25 hPa, 288.15 K and 0.5. At a station 956 m above the ellipsoid the height error of a static solution falls from -31 mm to -19 mm with an estimated zenith delay, and from -0.96 m to 0.09 m without one. `with_met(Met::STANDARD_SEA_LEVEL)` gives the former result. Code that sets single fields of the weather of these options has to start from that constant.
- Every receiver solve refuses a fix outside `SolutionValidationOptions::default()`: a geocentric radius from 6344752 m to 8378137 m, a residual RMS up to 10 km, and geometry of full rank. Only the solves with a `SolvePolicy` had these limits; `solve`, the exact-epoch, placed, Doppler, trust-region, fallback, DGNSS and static solves returned every fix. A refused fix is `Singular` with the name of the limit. The new `SolutionValidationOptions::none()` switches the limits off. `FallbackOptions` without a policy has the default limits.
- The predictions from a precise product (`observables::predict` and its batches), the `pseudorange_transmit_*` functions, the state batches (`observable_states_at_j2000_s` and its other forms) and the `position_*` functions of the products refuse a time before the first or after the last record of the satellite with `EpochOutOfRange`. They extrapolated up to 900 s without a sign of it, with errors that can reach decimetres. The method `ObservableEphemerisSource::observable_state_at_j2000_s`, from which the solves read, still extrapolates, and `extrapolates_at_j2000_s` tells whether it does. The first and the last record are inside in every form of their epoch, also where a split Julian date or a count of seconds rounds past them. A prediction is refused if both the reception and the transmission time are outside. `with_extrapolate(true)` gives the former states.
- The code solves that start a PPP solve follow the troposphere setting of the PPP solve and take its weather, where `PppAutoInitOptions::spp_troposphere` was off by default. Without the correction the start is several metres too high or low. `with_follow_ppp_troposphere(false)` gives the former start, and `spp_troposphere: true` keeps its own weather. `with_spp_policy` sets the limits and the coarse search of the code solves.
- `RtkArcPreprocessing::default()` splits the ambiguity arcs at cycle slips, where it did not look for slips. An observation with a loss-of-lock flag, or a satellite that returns after a gap, starts a new ambiguity; before, one ambiguity was kept across the slip and the fix absorbed the jump of the phase. `cycle_slip: None` gives the former solve, and data without slips and gaps are unaffected. In 10,800 simulated static arcs of one to three constellations, two thirds of them with slips, the default search gives right integers in 8198 (was 3079), wrong ones in 48 (346) and none in 2554 (7375). In 1238 single-frequency static solves over windows of three recorded baselines, most of them with added slips, it gives right integers in 289 (72), wrong ones in 35 (25, nearly all on the baseline of 20 km) and none in 914 (1141). A static arc with one or two double differences in most epochs can be refused with the split (`float_covariance_m` not positive) where `cycle_slip: None` returned a baseline, one wrong by 9.5 m to 37,000 km in the 26 such arcs of a simulation.
- `CycleSlipPolicy::SplitArc`, also where it was stated, leaves out a part of a single epoch that a slip or a gap has cut off, unless an epoch or a constellation needs it. `RtkArcConfig::with_min_ambiguity_epochs(1)` gives the former solve.

### Fixed

- `ExactProductCache::cleanup_abandoned` deleted files outside the cache if `.sidereon-cache-v3` or its `entries` directory was a symbolic link: every directory in the target of the link except the committed entry. It now removes nothing through a link, also if the link is put there during the cleanup.
- `ExactCacheOwner::publish` keeps the heartbeat running until it holds the publication lock. An owner that waited longer than the liveness timeout for a lock held by another process could be replaced, and its bytes were lost with `SingleFlightOwnershipLost`. The wait for the lock is now at least 5 seconds and ends as soon as ownership is lost.
- A dropped `ExactCacheOwner` waits up to 250 milliseconds for the entry lock to release its marker. If another process held the lock at that instant, the marker stayed and other callers waited for the liveness timeout.
- SP3 epochs with a `:60` label, in UTC and GLONASS products, have a place of their own on the epoch axis, one second after `:59` and one second before `:00`. They had the place of `:59`. `ephemeris::merge` refused a product with both seconds as not strictly increasing, and combined the `:60` epoch of one input with the `:59` epoch of another; `clock_reference_offset` and `align_clock_reference` matched the two; `Sp3::satellite_coverage` listed the `:60` epoch as out of order; `parse_exact_sp3` and `validate_exact_sp3` refused the product with `IrregularEpochGrid`. The exact validation now counts the inserted second in the span, 86,401 epochs for a one-second day. `check_continuity` measured the `:60` epoch at the time of the `:00` after it and now measures elapsed time. A merged product that starts at a `:60` epoch, and a header-only product that states one in line 1, keep the label. The label is also read from an epoch built with the calendar functions of `astro::time`. An explicit merge grid is counted on the labels, so a 30 s target gives `:00` and `:30` on both sides of the leap second, and it holds the `:60` epoch only when the target divides one second. Merges, clock offsets, coverage and validation of products without a `:60` epoch are those of 4.7.0 bit for bit, apart from the products named below.
- `check_continuity`, and `ephemeris::merge` with `verify_continuity`, measure UTC and GLONASS samples on both sides of a leap second in elapsed time also when no sample is at the `:60` epoch. They took the time between the labels, one second short, and reported undisturbed samples beside the leap second as `HoldOutResidual` of up to kilometres.
- `ephemeris::merge` and `align_clock_reference` keep their positions and clocks on the SP3 record columns when the strict writer refuses the product for another reason, such as accuracy codes without a common `%f` base or an aligned clock beyond its column. One such refusal undid the rounding of every record, so `to_sp3_string` returned `RecordValueNotRepresentable` for the last-bit noise of some other record and not the cause. Only products `to_sp3_string` refused in 4.7.0 can differ from it, by up to half a unit of the sixth decimal (0.5 mm, 0.5 ps); any other keeps every value bit for bit, its interpolation nodes included.
- `ephemeris::merge` rounds such a refused product to the record columns when the positions and clocks it is written from, those of the selected systems at the epochs of the output grid, are on the columns in the inputs. Velocities, which it drops, and a structure the writer refuses in an input, such as `V` records under a `P` header, no longer matter; they turned the rounding off, and the result could then not be written. `align_clock_reference` likewise reads only the clocks of its reference.
- A UTC or GLONASST `:60` epoch of an SP3 or RINEX clock product is read as the time it states wherever an `Instant` is taken. Such an epoch is stored on the boundary after the label with a negative fraction, and these functions read it one second early, as `:59`:
  - Look angles (`astro::passes::look_angle_at_instant` and the arc and batch functions), `EarthOrientation::from_instant` and its variants, `BiasSet` queries of UTC products, `gnss_almanac` evaluation and reference epochs, `PreciseEphemerisSamples`, `PreciseEphemerisInterpolant` and their stores, and the orbit fits to SP3 products and to samples take elapsed time: `23:59:59`, `23:59:60` and `00:00:00` are one second apart each. At 2016-12-31 23:59:60 UTC the Terrestrial Time was 2017-01-01 00:01:07.184 and is 00:01:08.184. The observation epoch and arc span in an orbit residual ledger, which count days of 86,400 s, give the label the count of the second after it instead of the one before.
  - `to_iso8601` and its variants and `to_ccsds_cds` give the label, `2016-12-31T23:59:60Z` instead of `2016-12-31T23:59:59Z`.
  - `julian_date_from_instant`, `second_of_day_from_instant`, `ErpValue::mjd_utc`, the day of year and second of day in `tropo_mapping`, `tropo_slant`, `klobuchar` and `ionosphere_delay`, and the decimal year at which `ephemeris::merge` changes a frame (`Sp3FrameReconciliation::epoch_year_span`) give the label the value of the same fraction of the second after it, as they already did for the label of a calendar date. The second of day of `23:59:60.25` was 86399.25 and is 0.25.
  - `ModifiedJulianDateSplit::from_instant`, `GpsCoordSeconds::from_instant`, `GpsCoordDays::from_instant` and the matching `Instant` methods, the IONEX delays and map epochs, and `astro::passes::pass_instant_to_utc_epoch` refuse it, as they refused the label of a calendar date, because their counts have no value for an inserted second.
- `Sp3::epochs_j2000_seconds` gives a `:60` record the count of the same fraction of the second after it, as `Sp3::declared_start_j2000_s` does. It dropped the fraction: `2016-12-31 23:59:60.25` UTC was 536500800 and is 536500800.25. A `00:00:00` record after such a record has a smaller value, so the values of a product with a fractional `:60` record are not ascending.
- `ExactSatellitePass::to_utc_pass` returns `None` for a pass with an event at a `:60` label in either stored form. It gave `23:59:60.25` as `23:59:59.25`.
- `IgsErpFile::evaluate` gives `UT1 - UTC` inside an inserted second with the offset of the day that ends with it, in every time scale: the value steps at `00:00:00`, not at `23:59:60`. With -0.408 s before 2017 and 0.592 s after, `23:59:60.25` UTC given as a calendar date, or the same instant in GPST, gave 0.592 s and gives -0.408 s.
- The offset between UTC and the continuous scales is that of the time's own day up to the end of the day. In the last 20 microseconds before a leap second the day was taken from one Julian date in an `f64`, which rounds onto the midnight: `IgsErpFile::evaluate` and `evaluate_at_utc_mjd` gave `UT1 - UTC` one second too large at `23:59:59.99999` UTC on 2016-12-31 (0.592 s instead of -0.408 s), and the code bias epoch of the PPP corrections, `GlonassRecord::toe_gpst_j2000_s` and the SSR epochs placed against a UTC, GLONASST or GPST receiver time took GPS - UTC as 18 s instead of 17 s. The same holds for the date of an ERP record that close to midnight.
- The SP3 writer accepts a `:60` epoch given in the form of the calendar functions and writes the label. It was refused as an epoch no record states.
- `orbit_scoring::score_orbit` with `TriadVelocity::EarthFixed` against a UTC product takes the reference velocity beside a leap second over elapsed time. Within a half step of it the positions were two seconds apart and divided by one, so the velocity was twice the right one and the orbit regime of a satellite could not be determined.
- `orbit_scoring::OrbitTrajectory` in GLONASST holds a `:60` sample beside the second after it. The two were refused as one instant.
- Orbit scoring against a UTC product evaluates the reference and the source at a `:60` epoch, and `broadcast_comparison::compare` a `:60` split, at the label instead of a second beside it.
- `broadcast_comparison::compare_window` advances the precise queries by elapsed seconds, so that they stay with the broadcast epochs across a leap second of a UTC or GLONASST product. Every query after it was one second late. `compare_window_epochs`, which is given no time scale, still counts days of 86,400 s.
- `PreciseEphemerisSamples::from_cubic_clock_samples` in UTC and GLONASST places its nodes and queries on elapsed time. The interval across a leap second was one second short, which moved every position and clock interpolated from nodes on both sides of it. A stored interpolant of such a source has the new store version 7; every other source keeps its version and bytes, and a version 1 or 2 store with a leap second among its nodes is still read on the count it was written with.
- A clock series built in GLONASST with `RinexClock::from_clock_points` is interpolated on elapsed time. An inserted second between two epochs was not counted.
- `Instant::parse_iso8601` keeps a time less than about 5 ps before a leap second in its minute: `2016-12-31T23:59:59.99999999999999Z` was read as `23:59:60` and is the last `f64` second before it.
- A Julian date in one `f64` about 40 microseconds after the midnight that follows a leap second is read as that time. The pair `(2457754.5000000005, 0.0)` in UTC was read as `23:59:60.00004`.
- `ModifiedJulianDateSplit::to_instant` and `Instant::from_utc_civil` carry a time less than a second before a midnight that is given as a negative fraction or clock field to the day before. After a leap second the result had the stored form of a `:60` label.
- `GeoidGrid::new` refuses dimensions whose product is beyond the largest `usize` with `GeoidError::InvalidDimensions`. In optimized builds the product wrapped, so a grid of 65,536 by 65,536 without samples was accepted on targets with 32-bit addresses, as was 2^32 by 2^32 on 64-bit ones, and a lookup in it panicked. `astro::math::portable::matrix_from_row_slice` panics for such dimensions as it does for every other wrong count, instead of returning a matrix without elements.
- `Ionex::from_node_samples` refuses samples that do not fill their grid before it takes memory for the grid, `gim_date_candidates` no longer reserves memory for the whole `lookback`, and `fit_piecewise` no longer lists the segments after the one it fails on. The errors are the same.
- `Sp3::position` and the other SP3 queries by `Instant` recognize every label inside an inserted leap second (`:60`) that has eight decimals. For 0.51 % of the labels with a fraction the second came out as the number next to the one the decimals name, and the query used the unrounded fraction instead. Of 600 such labels queried at their own record, 573 return another position, by at most 2.2e-8 m, and a clock that differs by at most 1.7e-21 s: at `UTC 2016-12-31 23:59:60.00225206` an x of 26558982.948 m in the file was 26558982.947999988 m and is 26558982.948000006 m. All other labels return what they returned.
- `astro::events::eclipse`: the lighting ratio with the Earth and Moon terms of Orekit is never below 0. Orekit subtracts both shadows, so where they overlap it gives negative ratios, down to -10.05 in the reference cases, and the solar radiation pressure from them pointed towards the Sun. Such a satellite now has the ratio 0, shadow fraction 1 and no radiation pressure.
- The deprecated `coverage::visible_mask` and `access_counts` panic with the message of the checked forms for the input that `try_visible_mask` and `try_access_counts` refuse, instead of returning a count for it.
- `constellation::parse_navcen` counts an active NANU of the type `UNUSUFN` that gives no time, and no longer counts forecast types (`FCST...`) without a time as outages now.
- `StatePropagator::propagate_to` and its variants accept `dense_output` with the explicit `DormandPrince853` and return the accepted steps in `points`, with the bits of `IntegrationMethod::Automatic`. They refused it before. `dense` stays `None` with 8(5,3), whose interpolant a `DenseOutput` cannot hold: state `DormandPrince54` for one, or sample 8(5,3) with `ephemeris`.
- Atmospheric drag has a density where the temperature of NRLMSISE-00 leaves its range. At high latitudes between about 108 and 119 km the inverse temperature spline of the model, also in the NRL Fortran, can give more than the model's exospheric temperature for a daily `Ap` above about 200, and crosses zero above about 260. The drag density fell towards zero there, or a propagation or `estimate_decay` ended with an error. `DragForce` and `SourcedDragForce` now take the exospheric temperature with the pressure of the model where the temperature is above it or not positive; the density has no jump at the edge of this region. At 113 km, 86 degrees north and `Ap` 271 it is 6.9e-9 kg/m³ instead of 6.6e-10. For `Ap` above about 360, near the poles around the solstices, the same temperature also enters the mixing of the gases at all altitudes below 123.4 km. The density of the model is too low there, and the drag density is not: 2.5e-7 instead of 1.8e-7 kg/m³ at 100 km in an example at `Ap` 400, and 1.1 instead of 2e-22 at 2 km. Everywhere else the drag density keeps its bits. Daily `Ap` was 200 or more on 13 days from 1932 to 2026, and at most 280. `gtd7`, `gtd7d` and `nrlmsise00` still equal the Fortran, and their error names the cause.
- A `SurfaceMet` of three zeros, `SurfaceMet::UNSTATED`, means that no weather is stated, and the solves then use the standard atmosphere. It was refused as an invalid pressure. A partly zero record is still refused.
- The static float solves with `FloatSolveConfig::estimate_residual_ionosphere` give one receiver clock. The observations do not separate a common shift of the clocks, the ionosphere states and the ambiguities, and rounding hid this: the solve reported `converged` with a shift that depended on the start, up to 8 km over four starts of one arc, or failed with `SingularGeometry`. The states of the arcs that are connected by common epochs now sum to zero, each arc counted once. The clocks hold the mean of the residual delays of these arcs. The position is the same to 0.1 mm where the arc determines it. In 7 of 1,783 arcs cut from recorded data, all with a formal position error of 300 m or more, it moved further: six by up to 38 mm, and one of two epochs and four satellites, which two positions fit equally well, by 465 m. The condition adds one degree of freedom, which the variance factor and the scaled covariances count. An arc whose satellite motion does not determine the position is refused as `SingularGeometry`; whether it was depended on rounding. The required observations in the errors of the elevation cutoff and the SSR exclusion follow the same count. Solves without the option keep their bits.
- The fixed solves refuse `FixedSolveConfig::estimate_residual_ionosphere`, and a float solution that estimated these states, with `InvalidInput` before they solve. The shift moves the ambiguities, so that they are not integers. They failed with `IlsError` or fixed ambiguities that the start had moved.
- `TroposphereModel::SaastamoinenNiell` corrects receivers from 5000 m below the ellipsoid to 84,852 m above it, with the standard atmosphere where no weather is stated. Below -100 m and above 10,000 m the delay was zero, so that a fix at the Dead Sea (-430 m) was about 7 m off in height without a sign of it. Delays from -100 m to 10,000 m are unchanged. `TroposphereModel::Rtklib` keeps the limits of RTKLIB.
- The precise point positioning solves with `TroposphereOptions::enabled` correct receivers from 5000 m below the ellipsoid to 84,852 m above it, with both mapping functions and for the partial of the estimated zenith delay. Below -100 m and above 10,000 m the delay was zero, 2.5 m too little in the zenith at -430 m. `prepare_ionosphere_free_baseline_epochs` and the ionosphere-free arc solves with `apply_troposphere` correct receivers from 10,000 m to 84,852 m, where a flying rover had no delay (0.6 m in the zenith at 10,000 m) and its base had one. Delays inside the former limits are unchanged.
- `solve_rtk_arc` and the filter updates (`update_epoch`) carry on through an epoch with fewer than three double differences. Such an epoch failed with `UpdateError::SingularGeometry` or not depending on the rounding of its singular values, although the state carried from the epochs before determines the solution; a cycle slip in the arc could turn the one into the other. Its `geometry_quality` is `RankDeficient`, with an infinite GDOP and condition number, and never `Nominal` as the rounding could make it. The solutions of other epochs are the same.
- `PreciseEphemerisSamples::from_cubic_clock_samples` places a whole-second sample within a few hours of noon on 1 January 2000 at its second also where its split Julian date rounds below it. Such a sample was placed one second early.
- `PreciseEphemerisSamples::from_cubic_clock_samples` and `from_cubic_clock_samples_with_accuracy`, and the interpolants and stores made from them, keep a sample at the time it states. They placed the position and the clock of a sample at a fractional second on the whole second before it, up to 1 s early. The satellite was off by its flight in that time: 1.4 to 1.6 km for a GPS satellite sampled at 0.5 s, and up to 3.2 km. Samples that lay in one second failed with `NonMonotonicEpochs`; each of them is kept where they are at least a microsecond apart. Samples at whole seconds keep all bits. A store holds the nodes it was written with, so one written from fractional samples by an earlier version has to be written again.
- A coarse search takes at most `positioning::MAX_COARSE_SEARCH_SEEDS` (10,000) seeds and refuses a larger count with `InvalidInput` for the field `coarse_search_seeds`. It allocated memory by the stated count, which could exhaust the memory.
- `solve_with_policy` with a coarse search that finds no solution reports the limit that refused a fix. If no limit did, and a start reached a fix that is no candidate, for example because it did not converge, the error is `NoCoarseSolution`. In both cases it reported the error of the last start, for example `TooFewSatellites`.
- `solve_wide_lane_fixed_rtk_arc` with `skip_short_fragments` fails with `TooFewWideLaneEpochs`, which states the count and the minimum, for an arc in which every fragment is too short. The error was `NoEpochs`.
- `RtklibRelpos::new` accepts `RelposOptions::default()`, which it always refused. `dynamics` defaults to `false`, where it was `true`, and `glonass_ambiguity_mode` to `Off`, where it was `FixAndHold`, which the filter refuses with GLONASS among the systems. Both are still refused where they are stated.
- `RelposGlonassAmbiguityMode::Off` uses GLONASS observations and leaves their ambiguities float. It resolved them as `On` does, following RTKLIB demo5; `On` still gives those results. The resolution takes the receivers to have no inter-channel biases. On nine pairs of receivers of different makers, up to 69 m apart, with GPS, GLONASS and Galileo on two carriers in kinematic mode, `Off` fixes 8473 of 8640 epochs (was 6225), and GPS with Galileo alone 8427, all of them within 5 cm. On eight pairs of the same maker, up to 22 km apart, it fixes 7037 of 7656 epochs within 5 cm (was 6742) and 307 not at all (672); 312 fixes are farther off (242), all on the pairs of 4.5 and 22 km. On one carrier the figures for these pairs are 7080 and 321 epochs (7100 and 310), with 255 fixes farther off (246).
- `SbasIonoGrid::slant_delay_m`, its variances and the SBAS protection-level error model reduce the longitude of a pierce point in one step where it is two turns or more from zero. 4.7.0 took off one turn at a time and did not return for a receiver longitude such as `1e155` radians, where a turn is below the spacing of the doubles. The delay is now the one at the exact remainder, and longitudes 4.7.0 returned a delay for keep its bits.
- The default pass search (`time_tolerance_seconds` 0 in `astro::passes::find_passes` and `find_exact_passes` with their batch and `_for_satellite` forms, `step_seconds` 0 in `predict_passes`) finds the dips below the mask between two maxima, or a maximum and a window end. It sampled the maxima and the midpoints between them only: where a satellite was above the mask at all of these and below it in between, two passes were given as one, and a pass that ended before a second one still open at the window end was missing. From latitude 0, longitude 0 with a mask of 10 degrees, the six hours from 2026-12-23 00:00 UTC lacked the pass of COSMOS 2476 from 1,936 to 14,312 s and that of COSMOS 2485 from 0 to 11,701 s. It also finds dips and short passes beside a maximum that lies between two of its samples, for satellites whose apogee rate is at most six revolutions per day; it reported two passes as one, or none for the short one, and it gave the window start as culmination of a pass that reached such a maximum soon after it. Both concern medium, geosynchronous and eccentric orbits, whose satellites stay above the mask for a long part of their orbit or move slowly against the turning Earth. All other passes keep their bits. Dips and passes of at most 0.5 s can still be missed, and with a positive tolerance those between two samples of its scan, which a smaller coarse step finds.
- With a positive `time_tolerance_seconds`, `astro::passes::find_passes` and `find_exact_passes` with their batch and `_for_satellite` forms give the crest as culmination where it lies in the first or last sampling step of a pass. They gave the start or end of the pass, or a lower maximum, mostly for a pass open at the window start with its crest soon after. A crest within a second of a window end can still be given about half a second off. All other culminations keep their bits.

## [4.7.0] - 2026-12-22

### Added

- `astro::spk` evaluates state vectors from SPK types 1, 5, 8, 9, 12, 13, 14, 15, 17, 18 and 19 in both DAF byte orders. Type 18 supports ESOC subtypes 0 and 1, and type 19 supports subtypes 0, 1 and 2. Single-kernel and kernel-set queries compose these states in NAIF inertial frames.
- `lsq_linear_bvls` fits a dense linear model with lower, upper, and fixed parameter bounds. Parameters, residuals and cost are those of the exact minimizer for the given `f64` data, each rounded once. Dependent columns give the minimizer of least norm.
- `nnls` fits dense linear models with non-negative coefficients using Lawson–Hanson, with parameters and a residual norm of the same accuracy.
- BVLS and NNLS accept prior parameters or active bounds for repeated linear fits and expose their factorization counts. A start changes the work and not the result, except where an iteration limit or the limit of work ends a solve.
- `solve_dense_qp` minimizes strictly convex dense quadratic objectives with linear constraints and bounds and reports their active constraints and multipliers. Solution, objective and multipliers are those of the exact minimizer for the given `f64` data, each rounded once, and multipliers that are not unique have the least norm. Infeasible, unbounded and nonconvex problems are decided exactly. If the constraints have no common point, often by rounding as with `x = 0.1`, `y = 0.2` and `x + y = 0.3`, all equalities and inequalities are relaxed by `QpOptions::tolerance`, and the result has the status `QpStatus::Relaxed`.
- RINEX 4 BeiDou CNAV-1/2/3 and NavIC L1 ephemerides (`ModernBroadcastRecord`, `ModernBroadcastRecord::new`, `ModernNavMessage`, `ModernNavParameters`, `BeidouCnavFields`, `BeidouCnavFields::new`, `BeidouSatelliteType`, `NavicL1Fields`, `NavicL1Fields::new`), available through `NavFile::modern_ephemerides` and `NavEntry::from_modern_ephemeris`. `BroadcastEphemeris` propagates modern orbit, velocity and clock, honors message preference and issue matching, and applies code-specific BeiDou delays for B1C, B2a and B2b while reporting missing code delays through `Error::MissingBroadcastGroupDelay`, `SppError::InvalidInput` (`Missing`) and `RtklibSppError::MissingGroupDelay`. Legacy records remain the default unless a modern message preference or modern BeiDou code is requested.
- `nmea` adds `GNS` (variable-length constellation mode indicator of any length via `Gns` and `GnsMode`), `HDT` (`Hdt`), `THS` (`Ths`, `ThsMode`), `ROT` (`Rot`), proprietary `$P` passthrough (`ProprietarySentence`, `NmeaChecksumState`), extended message parsing (`NmeaMessage`, `NmeaMessageBody`, `NmeaMessageLog`, `NmeaParseOptions`, `parse_message`, `parse_message_with_options`, `parse_messages`, `parse_messages_str`, `parse_messages_with_options`), and writers `write_gns`, `write_hdt`, `write_ths`, `write_rot`, `write_vtg`, `write_gst`, and `write_proprietary`. Existing `parse_sentence` and `parse_nmea` behavior is unchanged.
- `gnss_almanac` adds sans-I/O SEM (`.al3`) and YUMA (`.alm`) GNSS almanac parsing, writing, and programmatic construction (`GnssAlmanac`, `GnssAlmanac::new`, `AlmanacRecord`, `AlmanacRecord::new`, `AlmanacFormat`, `AlmanacParseOptions`, `AlmanacWriteOptions`, `AlmanacError`) across GPS, QZSS (including combined GPS + QZSS PRN `193..=202` archives), Galileo, BeiDou, and NavIC; explicit caller-supplied 1024-week rollover resolution (`resolve_week_rollover`, never reading the system clock); GPS 8-bit and QZSS 5-bit health decoders (`AlmanacHealth`, `GpsAlmanacHealth`, `QzssAlmanacHealth`); and bit-exact RTKLIB `alm2pos` ECEF position and clock evaluation (`AlmanacRecord::satellite_state_at`, `AlmanacState`). Re-exported as `sidereon::gnss_almanac`.
- `igs_erp` adds sans-I/O IGS ERP version 2 parsing (`IgsErpFile`, `IgsErpHeader`, `IgsErpRecord`, `ErpUt1Convention`, `ErpLodConvention`, `ErpCorrelations`, `ErpNutationOffset`, `ErpError`) across `UT1-UTC`, `UT1-TAI` (including spaced `UT1 -TAI`), `UT1R-UTC`/`LODR`, `UT1S-UTC`/`LODS`, pole coordinates, rates, sigmas, correlations, and celestial pole/nutation offsets; IERS Conventions (2010) Chapter 8 Table 8.1 zonal-tide restoration (`lunisolar_fundamental_arguments`, `zonal_tide_ut1r_correction`, `zonal_tide_ut1s_correction`, `ZonalTideCorrection`, `IgsErpFile::restore_zonal_tides`) matching `RG_ZONT2.F` and `FUNDARG.F` bit for bit; strict default refusal of regularized `UT1R`/`LODR`/`UT1S`/`LODS` series unless restored (`ErpZonalTidePolicy`); RTKLIB `readerp`/`geterp` bit-exact evaluation with leap-second unwrapping (`ErpEvalOptions`, `ErpOutOfRangePolicy`, `ErpValue`); and conversions into `Iers2010EopSample`, `Iers2010EarthOrientationProvider`, and `PolarMotionSample`. The daily export refuses a file whose adjacent records are out of order or more than 37 days apart; the widest spacing of the IERS series EOP C01 is 36.525 days. Re-exported as `sidereon::igs_erp`.
- `terrain_horizon` computes terrain horizon masks from `MmapTerrain` and `DtedTerrain` (`HorizonMask::compute` and `horizon_mask`, re-exported as `sidereon::terrain_horizon`). `HorizonStation` accepts `Itrf`, `Geodetic`, `TerrainSurface` and `TerrainSurfaceDeg` positions; `HorizonMaskOptions` configures `azimuth_step_deg`, `min_range_m`, `max_range_m`, `range_step_m`, `antenna_height_m`, `HorizonEarthModel` (embedded EGM96 1-degree, EGM96 15-arcminute `WW15MGH.DAC` or a caller-supplied `GeoidGrid`), `DtedInterpolation` and `HorizonCoveragePolicy` (`RequireComplete` or `AllowPartial`). Each `HorizonSector` carries either a `HorizonLimitingPoint` (`elevation_rad`, 3D geometric `range_m` and `horizontal_range_m`) or an explicit `UnknownHorizonReason` (`AllSamplesVoid`, `MissingTile` or `GeoidNoData`), so missing tiles, void postings and geoid gaps never read as open sky. `RequireComplete` returns `HorizonMaskError::GeoidNoData` for a sample over a geoid no-data cell, and a station over one returns `HorizonMaskError::StationGeoidNoData` under both policies. `HorizonMask` provides lookup at any finite azimuth (`sector_at_azimuth_rad`, `sector_at_azimuth_deg`) and a three-valued `HorizonVerdict` (`Blocked`, `Clear` or `Unknown`) via `verdict_rad`, `verdict_deg` and `verdict_for_target`, reusing GDAL 3.10.3 DTED interpolation, PROJ 9.3.0 vertical-grid undulation and RTKLIB `ecef2pos`/`xyz2enu`/`pos2ecef`/`satazel` angles across poles, the antimeridian and tile edges, with thread-count-independent parallel execution and column-batched tile reads.
- `geodesic::GeodesicEllipsoid` (`wgs84`, `grs80`, `sphere`, `new`) configures Karney's order-6 geodesic direct, inverse, and polygon-area calculations on any oblate, spherical, or prolate ellipsoid of revolution (`a > 0`, `f < 1`). The order-6 series limits the accuracy away from Earth-like flattening. On an ellipsoid with the equatorial radius of WGS84 the pole-to-equator distance is off by less than `4e-9` m for `f` = 0.05, `9e-7` m for 0.1, `0.4` mm for 0.2, `12` mm for 0.3, `1.9` m for 0.5 and `6.5` km for 0.95, and by `1.5` mm for `f` = -0.3, `3.7` m for -1 and `2.3` km for -4. The area of an octant is exact to rounding up to `f` = 0.5 and a third too small at 0.8.
- `geodesic::GeodesicPolygon` implements incremental geodesic polygon area and open-polyline length (`new`, `wgs84`, `polyline`, `wgs84_polyline`, `add_point`, `add_edge`, `compute`, `compute_with`, `test_point`, `test_point_with`, `test_edge`, `test_edge_with`, `clear`, `count`, `current_point_deg`), matching GeographicLib 2.2's `PolygonArea` (`geod_polygon_*` and `geod_polygonarea`) bit for bit with Shewchuk two-double accumulators and prime-meridian crossing counts. `GeodesicPolygonOptions` selects clockwise/counter-clockwise orientation (`reverse`) and signed `(-A0/2, A0/2]` versus unsigned `[0, A0)` reduction (`signed`) for rings covering more than half the ellipsoid. Self-intersecting rings accumulate signed area algebraically as GeographicLib defines it. Slice entry points `geodesic_polygon_area_perimeter`, `geodesic_polygon_area_perimeter_with`, `geodesic_polyline_length`, `geodesic_polygon_with_holes_area_perimeter`, `geodesic_polygon_with_holes_area_perimeter_with` (and matching methods on `GeodesicEllipsoid`) handle closed rings, open polylines, repeated points, rings containing a pole or crossing the antimeridian, and separate hole rings; all new types and functions are re-exported at the `sidereon_core` and `sidereon` roots.
- `frame_catalog` adds published tectonic plate motion models `PlateMotionModel::Itrf2014Pmm` (Altamimi et al. 2017, Table 1: 11 plates, 297 sites, no origin-rate bias), `PlateMotionModel::Itrf2020Pmm` (Altamimi et al. 2023, Tables 1 and 2: 13 plates, 518 sites, origin-rate bias `[0.37, 0.35, 0.74] ± [0.08, 0.10, 0.09]` mm/yr), and `PlateMotionModel::Itrf2020PmmRotationOnly` (Table 1 rotation poles without origin-rate bias), with `TectonicPlate` (explicit lookup by name or four-letter ITRF code via `from_name` / `FromStr`), `PlateRotationPole`, `OriginRateBias`, `TerrestrialDisplacementM`, `PlateVelocityEnu`, `ITRF2014_PMM_POLES`, `ITRF2020_PMM_POLES`, `ITRF2020_PMM_ORIGIN_RATE_BIAS`, `plate_motion_poles`, `plate_rotation_pole`, `plate_motion_origin_rate_bias`, `plate_velocity`, `plate_velocity_enu`, `plate_displacement`, `propagate_position_on_plate`, and `transform_between_epochs` (composing plate motion with the catalog's 14-parameter Helmert transforms through the model's reference frame). `propagate_position_on_plate` and same-frame `transform_between_epochs` match PROJ's `ITRF2014:<PLATE>`, `ITRF2020:<PLATE>`, and `ITRF2020:<PLATE>_T` Helmert rates bit for bit; all new items are re-exported at the `sidereon_core` and `sidereon` roots.
- `astro::almanac` (re-exported as `sidereon::almanac`) adds split-Julian-date entry points in TT or TDB: `AlmanacTimeScale`, `EclipseEventJd`, `MoonPhaseEventJd`, `SeasonEventJd`, `lunar_solar_eclipses_jd`, `moon_phases_jd`, `moon_phase_deg_jd`, and `seasons_jd`. These accept `JulianDateSplit` bounds within `[-1.0e9, 1.0e9]` days (including BCE and negative Julian dates covered by kernels such as DE441, where integer-day split arithmetic is exact and the `TDB - TT` series is strictly monotonic) and return normalized split Julian dates in the requested scale without passing through civil UTC's `0..=9999` year bounds. With `EphemerisSource::Analytic` they take only dates within two centuries of J2000.0 (TT Julian dates `2378495.0..=2524595.0`), the span the solar series is published for, and refuse others with `AlmanacError::InvalidInput`. The UTC entry points keep their results from 1972 on. For earlier dates, event times, magnitudes and angles can move in the last digits with the `TAI - UTC` change of `TimeScales::from_utc` described under [Changed](#changed).
- Sans-IO byte-slice parsers in `astro::time::eop` (re-exported by the `sidereon` facade as `sidereon::eop`) for current Earth-orientation and leap-second files: `parse_finals2000a` (`finals2000A.all`, `finals2000A.daily`, `finals2000A.data`), `parse_finals_iau1980` (`finals.all`, `finals.daily`, `finals.data`), `parse_eop_20_c04` (IERS EOP 20 C04, 0h and 12h UTC, IAU 2000A and IAU 1980), `parse_eop_14_c04` (IERS EOP 14 C04 and legacy 16-column C04), `parse_leap_seconds_list` (NIST, IETF/IANA, and IERS `leap-seconds.list` with `#h` FIPS 180-4 SHA-1 checksum verification), `parse_iers_leap_second_dat` (IERS Bulletin C `Leap_Second.dat`), and `parse_tai_utc_dat` (USNO `tai-utc.dat`, preserving pre-1972 linear drift and post-1972 integer steps). Every optional field, formal uncertainty (`sigma`), and prediction flag (`EopFlag::Final` / `EopFlag::Predicted`) is decoded in its published units with blank columns represented as `None` (never zero); malformed records return `EopFileError` with the 1-based line number, while trailing blanks, CRLF, and a missing trailing newline are accepted. Expired leap-second files remain usable and expose their validity horizon through `LeapSecondFile::expires_mjd`, `expires_date`, `is_expired_at_mjd`, `is_expired_at_jd`, and `expiration_status_at_mjd`.
- Conversion helpers from `FinalsTable`, `C04Table`, and `LeapSecondFile` directly into the existing time-table and frame-orientation providers (`Ut1Entry`, `LeapSecondEntry`, `LeapSecondTable`, `Iers2010EopSample`, `PolarMotionSample`, `Iers2010EarthOrientationProvider`, and `PolarMotionSeriesEarthOrientationProvider`), with `FinalsConversionOptions`, `C04ConversionOptions`, and `MissingFieldPolicy` controlling Bulletin B preference, inclusion or exclusion of predicted rows, EOP 20 C04 pole-rate forwarding, and handling of blank optional `LOD` or `dX`/`dY` columns.
- `Iers2010EarthOrientationProvider::new_with_leap_seconds`, `PolarMotionSeriesEarthOrientationProvider::with_time_tables`, `TimeScales::from_scale_validated_with_tables`, `Iau2006Rotation::interpolate_eop_utc`, `Iau2006Rotation::interpolate_eop_utc_with_leap_seconds`, and `Iau2006Rotation::from_utc_with_leap_seconds` so caller-loaded EOP and leap-second tables drive both Skyfield-chain and IERS 2010 / IAU 2006 Earth orientation without changing default built-in behavior.
- Sans-IO data catalog entries in `data` for IERS, USNO, and IANA Earth-orientation and leap-second products (`EarthOrientationProduct`, `earth_orientation_filename`, `earth_orientation_archive_url`, `earth_orientation_cache_relpath`).
- The `sidereon` facade re-exports `astro::time::eop` as `sidereon::eop` and re-exports `Iers2010EarthOrientationProvider`, `Iers2010EopSample`, `PolarMotionSample`, and `PolarMotionSeriesEarthOrientationProvider` at the crate root.
- `ephemeris::BroadcastSelectionPolicy` (`RtklibNearestReference` default, `LatestUsable`), also under `rinex::nav`, with `BroadcastEphemeris::selection_policy` and `BroadcastEphemeris::set_selection_policy`. `LatestUsable` skips unusable records (unhealthy or accuracy above `MAX_VAR_EPH`) before ranking and prefers the latest known transmission time at or before the query epoch, avoiding healthy satellites being dropped behind a stale unhealthy record with a slightly nearer `toe` while keeping the default RTKLIB nearest-reference selection bits unchanged.
- `rinex::nav::GlonassRecord::known_message_frame_time_s`, `SbasRecord::known_message_frame_time_s`, `SystemTimeOffset::known_transmission_time_sow` and `EarthOrientation::known_transmission_time_sow`, returning `None` for the RINEX `.9999E+09` unknown transmission-time sentinel while keeping the stated value intact for writing.
- `velocity::DopplerEarthRotation` (`RtklibResdop` default, `RangeDerivative`), `positioning::DopplerVelocityOptions` and `positioning::solve_with_doppler_velocity_with_options`. `RangeDerivative` applies the first-order time derivative of the `geodist` Earth-rotation range correction (`+(ω_e / c) · (v_sx·r_ry + r_sx·v_ry − v_sy·r_rx − r_sy·v_rx)`) with matching unit-covariance feedback, while the default `solve_with_doppler_velocity` keeps RTKLIB `resdop`'s exact bits.
- `sbas::SbasIonoVarianceModel` (`RtklibAgeScaled` default, `Do229`), with `SbasIonoGrid::variance_model`, `set_variance_model`, `with_variance_model`, `slant_variance_do229_m2` and `slant_variance_m2_with_model`. `Do229` evaluates RTCA DO-229D Appendix A §A.4.4.10.2 slant ionospheric variance (`F_pp² · (f_L1 / f)⁴ · Σ W_k σ²_GIVE,k`) directly without RTKLIB `sbsioncorr`'s `9e-8 · |t - t0|` factor and causes SPP to reject satellites whose covering cell lacks a finite non-negative GIVE variance with `RejectionReason::SbasIonoUncovered`, while the default `slant_variance_m2` keeps RTKLIB's exact bits.
- `astro::tca::screen_tca_catalog_serial` and `astro::tca::screen_tca_catalog_parallel` (also re-exported under `sidereon::tca`) screen every unordered pair `(i, j)` (`i < j`) of a catalog of named SGP4 element sets (`TcaCatalogEntry`) over a `TcaWindow` for close approaches at or below a miss-distance threshold, returning a `TcaCatalogScreeningReport` with hits (`TcaCatalogHit`) in fixed `(primary_index, secondary_index, TCA)` order, per-satellite initialization and in-window decay failures (`TcaCatalogSatelliteError`) reported by name without aborting the screen, and per-stage discard counts (`TcaCatalogStageCounts`). Four SGP4-derived lossless prefilter stages (geocentric-distance envelopes with sorted sweep-and-prune, co-precessing mutual-node orbit distance, Hoots mutual-node time windows, and shared-grid position bounds with velocity/chord curvature margins and binary64 bisection) discard only pairs provably unable to reach the threshold while preserving exact bit identity with `find_tca_candidates`, serial/parallel bit identity, and bounded working memory via configurable time tiling (`TcaCatalogScreeningOptions`, `DEFAULT_CATALOG_GRID_MEMORY_BYTES`). Satellites for which no analytical bound holds skip the affected filter stages rather than being dropped.
- `astro::sgp4::Satellite::elements` and `astro::sgp4::Satellite::opsmode` expose the source `ElementSet` and `OpsMode` stored on an initialized `Satellite`.
- `GeoidGrid` sans-IO byte readers for national-agency vertical-datum grids:
  - `GeoidGrid::from_proj_gtx` and `GeoidGrid::from_proj_gtx_with_unit` parse arbitrary global or regional PROJ / NOAA big-endian `.gtx` grids with `-88.8888` (`PROJ_GTX_NODATA`) and `|N| > 1000` m no-data masking.
  - `GeoidGrid::from_ngs_bin` and `GeoidGrid::from_ngs_bin_with_reference` parse NOAA NGS GEOID18 and GEOID12B binary `.bin` grids in both little-endian (`Format_pc`) and big-endian (`Format_unix`) byte orders, detecting byte order exclusively from `ikind == 1` and masking `±999.0` (`NGS_BIN_NODATA` / `NGS_BIN_NODATA_NEG`) no-data nodes.
  - `GeoidGrid::from_isg` parses ISG 2.0 text grids (`.isg`) in both `N-to-S` and `S-to-N` row orders (and `W-to-E` / `E-to-W` column orders), both `dms` and `deg` coordinate units, both `meters` and international `feet` undulation units, header-declared `nodata` masking, and automatic `ref frame` / `height datum` / metadata extraction.
  - `GeoidGrid::from_samples` and `GeoidGrid::new_cell_centered` construct `GeoidGrid` instances with explicit `GeoidGridSpec`, `GridRegistration` (`NodeCentered` and `CellCentered`), `GridRowOrder`, `GeoidLengthUnit`, optional no-data sentinel, and `GeoidReference` metadata.
- Additional interpolation methods and explicit no-data handling on `GeoidGrid`:
  - `GeoidGrid::undulation_biquadratic_deg` and `GeoidGrid::undulation_biquadratic_rad` implement the NOAA Technical Memorandum NOS NGS 84 nine-point (`3x3`) biquadratic fit (`biquad` / `qterp`) in binary64.
  - `GeoidGrid::undulation_ngs_intg_deg` and `GeoidGrid::undulation_ngs_intg_rad` reproduce NOAA NGS `INTG` v3.4 (`6x6` / `4x4` Forsberg natural bicubic splines with bilinear border fallback and `1e-4` deg node snap, with bounds-safe outer-ring fallback).
  - `GeoidGrid::undulation_checked_rad`, `undulation_checked_deg`, `undulation_or_gap_rad`, and `undulation_or_gap_deg` dispatch across `GeoidInterpolation` (`Bilinear`, `BilinearProjFused`, `NgsBiquadratic`, `NgsIntgSpline`) and return either `Err(GeoidLookupError::NoData)` or `Ok(None)` whenever an interpolation stencil touches a no-data node, never synthesizing a height from a sentinel value.
- Datum and reference-frame tracking on `GeoidGrid` (`GeoidReference`, `GeoidReferenceFrame`, `VerticalDatum`, `GeoidGrid::reference`, `with_reference`, `set_reference`, `check_frame_compatibility`) and frame-checked height conversions (`orthometric_height_checked_rad`, `orthometric_height_checked_deg`, `ellipsoidal_height_checked_rad`, `ellipsoidal_height_checked_deg`, and their `_or_gap_` variants), refusing mismatched or unspecified frames (such as applying a `NAD 83(2011)` GEOID18 grid to `WGS 84` or `ITRF2020` coordinates) with `GeoidLookupError::ReferenceFrameMismatch` or `GeoidLookupError::UnspecifiedGridFrame`.
- The `sidereon` facade re-exports all new `geoid` types and constants under `sidereon::geoid`.
- `ephemeris::BeidouSppSignal`, `BroadcastGroupDelays::beidou_code_delay_m`, `beidou_ionosphere_free_delay_m`, `beidou_ionosphere_free_code_m` and `BroadcastEphemeris::set_beidou_spp_signals` select BeiDou B1I, B2I, B3I or B1C with legacy D1/D2 group delays for SPP. `EphemerisSource::beidou_spp_group_delay_s` and `beidou_spp_carrier_hz` read the configured code model from the source.
- `ephemeris::BroadcastEphemeris` implements `Clone`; a clone is independent of the store it came from. `BroadcastEphemeris::beidou_spp_signals` returns the BeiDou signals that `set_beidou_spp_signals` chose.
- `sbas::SbasCorrectionStore` implements `Clone`; a clone is independent of the store it came from.
- `EphemerisSource::beidou_spp_group_delay_for_state_s` lets sources resolve the configured code delay using the transmission and selection epochs of the satellite state.
- `positioning::solve_with_placement_pseudoranges` and `SppPlacementOptions` accept raw placement codes separately from the pseudoranges used for fitting. `BroadcastEphemeris::beidou_ionosphere_free_code_at` combines and corrects both raw BeiDou codes in RTKLIB's operation order; `SppPlacementOptions::beidou_if_bias_corrected` uses the corrected code directly.
- `ils::LambdaSearchOptions`, `MAX_LAMBDA_SEARCH_ITERATIONS` and `lambda_ils_search_with_options` configure a bounded iteration budget for LAMBDA, with `LambdaSearchError::IterationLimitExceeded` reporting the exhausted limit.
- `rtk_filter::RelposOptions::hydrostatic_troposphere` can disable the hydrostatic delay in relative positioning. It defaults to enabled, preserving RTKLIB `zdres` even with `TROPOPT_OFF`.
- `astro::propagator::analytic::EcksteinHechlerTerms` (`Orekit` default, `Published` opt-in), `EcksteinHechlerPropagator::new_with_terms`, `EcksteinHechlerPropagator::from_mean_elements_with_terms`, `EcksteinHechlerPropagator::terms`, `eckstein_hechler_mean_elements_with_terms`, and `eckstein_hechler_osculating_elements_with_terms`. `EcksteinHechlerTerms::Orekit` preserves Orekit 13.1.10's coefficients bit for bit; `EcksteinHechlerTerms::Published` uses the published first-order `ly1 = qq * (55/8 sin^2 i - 6)` coefficient (instead of Orekit's `-7.50`) and includes the second-order `J2^2` apsidal rate in `rdpomp` and the `J2` eccentricity-modulation term in `eps1`.
- `astro::passes::ExactSatellitePass` (`#[non_exhaustive]`) carries satellite pass `aos`, `culmination`, and `los` as full-precision `astro::time::Instant` values (split-JD Terrestrial Time matching Skyfield 1.54's `find_events` `Time` parts for interior events, and exact UTC instants for window-clipped edges), with `ExactSatellitePass::to_utc_pass` for conversion to microsecond `SatellitePass`.
- Full-precision pass search entry points `find_exact_passes`, `find_exact_passes_with_opsmode`, `find_exact_passes_with_validity`, `find_exact_passes_for_satellite`, `find_exact_passes_for_satellite_with_validity`, `find_exact_passes_batch_serial`, `find_exact_passes_batch_serial_with_opsmode`, `find_exact_passes_batch_serial_with_validity`, `find_exact_passes_batch_parallel`, `find_exact_passes_batch_parallel_with_opsmode`, and `find_exact_passes_batch_parallel_with_validity`. Existing `find_passes*` functions return the microsecond form of the same search unchanged.
- Full-precision look-angle entry points accepting `astro::time::Instant`: `look_angle_at_instant`, `look_angle_at_instant_with_validity`, `look_angle_arc_at_instants`, `look_angle_arc_at_instants_with_validity`, `look_angle_batch_at_instants_serial`, `look_angle_batch_at_instants_serial_with_validity`, `look_angle_batch_at_instants_parallel`, and `look_angle_batch_at_instants_parallel_with_validity`.
- `astro::passes::pass_instant_to_utc_epoch` converts an exact pass `Instant` to a UTC `astro::time::RtklibEpoch` (whole J2000 seconds plus binary64 second fraction), matching Skyfield's `t.utc` into RTKLIB `epoch2time` without nanosecond truncation.
- `astro::time::TimeScales::from_tt_split` and `from_tt_split_validated` construct `TimeScales` directly from a split Terrestrial Time Julian date.
- `atmosphere::tropo_mapping_at_rtklib_epoch`, `atmosphere::tropo_slant_at_rtklib_epoch`, `atmosphere::ionex_slant_delay_at_rtklib_epoch`, and `atmosphere::ionex_slant_delay_with_policy_at_rtklib_epoch` (also under `atmosphere::troposphere` and `atmosphere::ionosphere`) accept `astro::time::RtklibEpoch` directly, preserving the binary64 second fraction of RTKLIB's `gtime_t`.
- `astro::frames::transforms::teme_to_gcrs_matrix` returns the 3x3 TEME-to-GCRS rotation matrix for a given `astro::time::TimeScales`.
- `astro::tca::teme_to_gcrs_position_covariance` rotates a 3x3 TEME position covariance matrix (km^2) into GCRS at a `JulianDate`, matching the frame `tca_collision_probability` expects.
- The `sidereon` facade re-exports `ExactSatellitePass`, `pass_instant_to_utc_epoch`, and the `look_angle_*_at_instant*` functions at its root, alongside the new `passes`, `tca`, `astro::frames::transforms`, and `atmosphere` module items.
- `astro::time::iso8601` (re-exported under `astro::time` and `sidereon::astro::time`): `Instant::parse_iso8601`, `Instant::to_iso8601`, `Instant::to_iso8601_full_precision`, `Instant::to_iso8601_with_options`, `Iso8601DateTime`, `Iso8601Options`, `Iso8601FormatOptions`, `Iso8601DateFormat`, `Iso8601Separator`, `Iso8601Precision`, `Iso8601UtcSuffix`, `Iso8601Error`, `ISO8601_GUARANTEED_FRACTIONAL_DIGITS` (11), `ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS` (14), and `ISO8601_MAX_FIXED_FRACTIONAL_DIGITS` (18). Parses complete ISO 8601 and RFC 3339 timestamps with calendar (`YYYY-MM-DD`) and ordinal (`YYYY-DDD`) dates across proleptic Gregorian years `0000..=9999`, `'T'`/`'t'` or space separators, arbitrary-length fractional seconds preserving every digit `JulianDateSplit` can hold and rounding once to nearest (ties to even) beyond that, `24:00:00` end-of-day notation, and `:60` leap seconds (plus pre-1972 UTC day-end boundaries) per the engine's leap-second table. Callers always name the `TimeScale`; UTC offsets (`Z`, `±hh:mm`, `±hhmm`) are accepted only with `TimeScale::Utc`, and partial or malformed inputs return `Iso8601Error` with the zero-based byte position. Formatting carries across `59.999...`, leap seconds, and day/year boundaries, appends `'Z'` only for `TimeScale::Utc`, and emits the shortest bit-exact decimal under `Iso8601Precision::Full`.
- `astro::time::gps_coord` (re-exported under `astro::time` and `sidereon::astro::time`): scale-dependent `GpsCoordSeconds`, `GpsCoordDays`, `ModifiedJulianDateSplit`, `GPS_EPOCH_JD`, `GPS_EPOCH_MJD`, `GPS_EPOCH_JDN`, and `Instant` methods `from_gps_coord_seconds`, `gps_coord_seconds`, `from_gps_coord_seconds_split`, `gps_coord_seconds_split`, `from_gps_coord_days`, `gps_coord_days`, `from_mjd_split`, and `mjd_split`, expressing continuous seconds or days since `1980-01-06T00:00:00` (`JD 2444244.5`, `MJD 44244.0`) and split Modified Julian Dates in each instant's own `TimeScale` at full split precision while refusing non-finite values and stored UTC/GLONASST `:60` leap-second labels.
- `astro::time::ccsds` (re-exported under `astro::time` and `sidereon::astro::time`): CCSDS 301.0-B-4 Day Segmented (`CcsdsCdsTime`, `CcsdsCdsPField`, `CdsEpoch`, `CdsDayWidth`, `CdsSubmillisResolution`, `CdsSubmillis`, `decode_ccsds_cds`, `encode_ccsds_cds`, `Instant::from_ccsds_cds`, `Instant::to_ccsds_cds`) and Unsegmented (`CcsdsCucTime`, `CcsdsCucPField`, `CucEpoch`, `decode_ccsds_cuc`, `encode_ccsds_cuc`, `Instant::from_ccsds_cuc`, `Instant::to_ccsds_cuc`) binary time codecs with `CcsdsTimeError`, `CCSDS_EPOCH_MJD` (`36204`), `CCSDS_EPOCH_JD` (`2436204.5`), and `CCSDS_AGENCY_1950_EPOCH_MJD` (`33282`). Supports 16- and 24-bit CDS days, standard 1958 and agency epochs, millisecond / 16-bit microsecond / 32-bit picosecond sub-fields, explicit or implicit 1-octet CDS and 1- or 2-octet CUC P-fields, `1..=7` coarse and `0..=10` fine CUC octets, Annex A UTC leap-second handling (`86_400_000..=86_400_999` ms on positive leap-second days) for CDS, and continuous non-UTC/non-GLONASST scales for CUC.
- `ObservableEphemerisSource` gains defaulted methods `predict_batch` and `predict_batch_with_media`, allowing precise-ephemeris sources such as `Sp3` to reuse batch cursor and transmit-position state across requests without changing any output bits.
- `terrain_store::MmapTerrain` adds `from_dted_tile_list` and `from_dted_tree`, building canonical store bytes and opening a `DigestProvenance::Verified` reader directly without re-hashing tile payloads.
- `astro::body_frames` (re-exported by `sidereon` as `sidereon::body_frames`) adds frame-tagged body-fixed types (`BodyFixedFrame`, `BodyFixedPositionKm`, `BodyFixedStateKm`, `BodyInertialPositionKm`, `BodyInertialStateKm`, `BodyOrientation`, `BodyFrameError`) distinct from Earth's ITRF/WGS84 types so Earth-fixed and planetary or lunar body-fixed vectors cannot be mixed accidentally.
- `astro::body_frames::iau` adds IAU WGCCRE 2015 rotational models (Archinal et al. 2018 and its 2019 correction, plus the IAU 2009 constants retained in NAIF `pck00011.tpc` for Earth and Moon) covering the Sun, the planets, Pluto, the Moon, and 50 natural satellites (`IauBody`, `IauOrientationAngles`, `iau_orientation`, `iau_orientation_angles`, `iau_orientation_by_naif_id`). Rotation matrices, time derivatives, and angular velocity vectors match CSPICE N0067 `tisbod`, `tipbod`, and `xf2rav` on `pck00011.tpc` bit for bit.
- `astro::body_frames::pck` adds a NAIF binary PCK (`DAF/PCK`, `ND = 2, NI = 5`) reader (`BinaryPck`, `BinaryPckKernels`, `DafPck`, `PckSegmentDescriptor`, `PckTransform`, `PckError`, `parse_daf_pck`) supporting little- and big-endian files, multi-kernel `PCKSFS` segment precedence, NAIF inertial base-frame composition, and segment Types 2, 3, and 20. Evaluations on `moon_pa_de440_200625.bpc`, `earth_latest_high_prec.bpc`, and Type 3/20 segments match CSPICE N0067 `sxform` and `xf2rav` bit for bit.
- `astro::body_frames::moon` adds lunar Principal-Axis (`BodyFixedFrame::MoonPa`) and Mean-Earth/Polar-Axis (`BodyFixedFrame::MoonMe`) frames for JPL DE421 and DE440 (`MoonFrameSeries`, `moon_pa_to_me_matrix`, `moon_me_to_pa_matrix`, `moon_pa_to_me_position`, `moon_me_to_pa_position`, `moon_pa_to_me_state`, `moon_me_to_pa_state`, `moon_pa_to_me_orientation`, `moon_me_to_pa_orientation`, `moon_pa_orientation_from_pck`, `moon_me_orientation_from_pck`, `moon_pa_orientation_from_kernels`, `moon_me_orientation_from_kernels`), matching CSPICE N0067 on `moon_080317.tf` + `moon_pa_de421_1900-2050.bpc` and `moon_de440_250416.tf` + `moon_pa_de440_200625.bpc` bit for bit.
- `astro::body_frames::surface` adds spherical and triaxial ellipsoid geometry (`BodyEllipsoid`), planetocentric (`PlanetocentricPosition`, `planetocentric_to_body_fixed`, `body_fixed_to_planetocentric`, `planetocentric_surface_to_body_fixed`) and planetographic (`PlanetographicPosition`, `PositiveLongitudeSense`, `planetographic_to_body_fixed`, `body_fixed_to_planetographic`) coordinates, sub-observer points (`SubPointMethod`, `SubPointResult`, `sub_observer_point_on_body`), surface illumination angles (`IlluminationAngles`, `surface_illumination_angles`), and frame-tagged surface observers (`BodySurfaceObserver`, `LocalEnuBasis`, `BodySurfaceLookAngle`, `BodyObserveOptions`, `BodyTarget`, `BodySurfaceObservation`, `BodyObserveError`, `observe_from_body_surface`) with light time, solar gravitational deflection, and special-relativistic stellar aberration matching `astro::bodies::observe` (for composed observer speeds below `c / 2`, returning `BodyObserveError::ObserverSpeedExceedsLimit` at and above that limit). Ellipsoid geometry, planetocentric, biaxial planetographic, geometric sub-observer point, illumination angles, and geometric topocentric look angles match CSPICE N0067 (`latrec`, `reclat`, `srfrec`, `pgrrec`, `recpgr`, `nearpt`, `surfnm`, `surfpt`, `edpnt`, `subpnt`, `ilumin`, `azlcpo`) bit for bit.
- `atmosphere::NequickGArithmetic` chooses the arithmetic of NeQuick-G: `Exact`, the default, or `Fast`, which is double arithmetic. `atmosphere::nequick_g_stec_tecu_with_arithmetic` and `atmosphere::nequick_g_delay_m_with_arithmetic` take the choice. `Fast` takes a fifth of the time. Its largest errors found, which are not bounds, are about `2e-12` relative and `3e-11` TECU in a million random rays from the ground to navigation satellites at ordinary activity. Special rays, none of which was among these, have larger ones: `4e-7` relative and `4e-6` TECU with a point just above a row of the MODIP grid (`5e-6` degrees, up to rounding); `1e-7` to `1e-4` relative and up to `5e-5` TECU where the terms of `Az` cancel to nearly 0; `3e-10` relative and `5e-7` TECU where the ray touches a height of 1000 km or 2000 km; and `7e-3` relative and 0.52 TECU next to the acceptance limit of an integration panel, where rounding can choose other panels.
- `positioning::EphemerisSource::nequick_g_arithmetic` states the arithmetic for a solve with a source, exact by default, and `positioning::NequickGArithmeticSource` sets it for any source. It applies to the single-point, batch, Doppler, `fde_spp`, static and RINEX solves. `GalileoIonosphereModel::NequickGFast` makes the choice in the options of the RINEX solves. DGNSS, tightly coupled and loosely coupled fusion do not evaluate NeQuick-G.

### Changed

- Trust-region solves that end because a cost, the gradient, a sum of squared parameters or another number inside a step is beyond the range of `f64` say so in the text of `TrfError`, and `TrfError::out_of_range` names the number. Residuals or parameters above about `1e154` have squares beyond that range, higher powers inside a step can leave it earlier, and such a solve can be refused although its minimum is in range.
- `astro::relative::cw_stm` and `astro::relative::cw_propagate` now return the binary64 values nearest to the exact values of the closed-form solution. They avoid small-angle, near-root, periodic-orbit secular, and large-phase cancellation in the closed-form Hill / Clohessy-Wiltshire equations, as well as pre-division of subnormal velocities by mean motion. Across tested LEO through GEO orbits over one second to one year, `cw_stm` changed by up to 7e-13 relative in matrix norm (up to 5e-8 relative on non-root entries) and `cw_propagate` changed by up to 2e-11 relative in position norm and 4e-12 relative in velocity norm across formation, periodic, and release states, with larger relative changes at sub-second steps, near trigonometric roots, on near-zero components, and at rendezvous arrival. At zero elapsed time, `cw_propagate` now returns the exact input state; at tiny phases, subnormal velocities, and extreme scales, representable small-angle terms no longer cancel to zero and underflowed coefficients no longer drop finite products to zero. Extreme-scale states whose true propagated coordinates overflow binary64 now return `RtnFrameError::InvalidInput` instead of a finite value from premature cancellation.
- TLE assumed-decimal decoding (`astro::tle::parse`, `astro::tle::parse_with_policy`, `astro::tle::encode`, and TLE-bridged `astro::omm::Omm::to_element_set` and `astro::sgp4::Satellite::from_omm`) scales B\* and the second mean-motion derivative by `libm::pow(10.0, f64::from(exp))`, matching Vallado's `twoline2rv` (`pow(10.0, ibexp)` and `pow(10.0, nexp)`) as in `python-sgp4` 2.22, rather than integer `powi(10.0, exp)`. At exponent `-5`, `10^-5` changes by one unit in the last place (`0x3ee4f8b588e368f0` vs `0x3ee4f8b588e368f1`), changing decoded values and dependent SGP4 propagations at that exponent.
- Exact-epoch BeiDou broadcast record selection (`BroadcastEphemeris` exact-epoch `EphemerisSource` and `ObservableEphemerisSource` queries) applies the 14 s GPST/BDT offset when comparing candidate `toe` distances, matching RTKLIB demo5 `seleph` and scalar `BroadcastEphemeris::select_record_at` at half-hour GPST epochs between hourly BDT ephemerides.
- `quality::raim_fde_design` computes its global chi-square threshold with `chi2_isf(p_fa, dof)` instead of `chi2_inv(1.0 - p_fa, dof)`, accepting upper-tail false-alarm probabilities down to the smallest positive `f64` and avoiding `1.0 - p_fa` cancellation (which shifts default thresholds by up to one ULP and previously lost accuracy near `p_fa = 1e-12` or refused `p_fa <= 5e-17`).
- `quality::FdeSppError` admits `SolutionValidationError::DegenerateGeometryGdop` to the leave-one-out exclusion search in `fde_spp`, matching `DegenerateGeometryPdop` and RTKLIB `valsol` / `raim_fde`.
- SGP4 element-set bridges and propagator constructors now refuse non-SGP4 ephemeris types (`ephemeris_type` outside `None`/blank, `0`, or `2`, including `4` for SGP4-XP) with a typed error naming `ephemeris_type` (from TLE via `TleElements::to_element_set`, `Omm::from_tle`, and all single, batch, file, and screening `Satellite` TLE entry points) or `EPHEMERIS_TYPE` (from OMM JSON, XML, KVN, CSV, and CelesTrak GP responses via `Omm::to_element_set` and `Satellite::from_omm`). TLE and OMM parsing and writing continue to accept and preserve any ephemeris type. This is a deliberate difference from `python-sgp4`, which ignores the ephemeris-type field and silently propagates type-4 (SGP4-XP) records with plain SGP4 even though SGP4-XP stores `BTERM`/`AGOM` rather than SGP4 `BSTAR` and yields wrong positions under plain SGP4.
- Gravitational light deflection inside a deflecting body's apparent disk in `astro::bodies::observe` (Sun) and `astro::almanac` apparent-place reductions (Sun, Jupiter, Saturn) now follows ERFA 2.0.1 `eraLdsun`/`eraLd` once `q · (q + e)` drops below the ERFA limiter (`1e-6 / max(1, e²)` for the Sun, `3e-9` for Jupiter, and `3e-10` for Saturn) or inside Skyfield's `0.9224"` zero cutoff, keeping deflection bounded and smoothly tapering to zero at the center instead of diverging up to ~`910"` and jumping discontinuously to zero. Outside each body's apparent limb, and outside the ERFA limiter cone, every bit remains identical to Skyfield 1.54. Self-deflection when observing the deflecting body itself is skipped; terrestrial deflection keeps Skyfield 1.54's `0.8 * limb` nadir guard.
- `data::allowed_hosts()` includes the IERS, USNO, and IANA Earth-orientation and leap-second hosts `datacenter.iers.org`, `hpiers.obspm.fr`, `maia.usno.navy.mil`, and `data.iana.org`.
- `TimeTables` and its `_with_tables` constructors extend UT1 coverage into the 1960–1971 ERFA rubber-second era when paired with a standard post-1972 leap-second table starting at MJD 41317 (`1972-01-01`, `TAI - UTC = 10 s`), allowing EOP 20 C04 and 14 C04 tables to extend UT1 back to 1962 while custom tables starting at other MJDs retain their table start. `from_utc_with_tables` and `from_scale_with_tables` return `OutsideCoverage` with `BeforeCoverage` for dates that the leap seconds now cover and the UT1 table does not, where 4.6.0 returned `InvalidInput` for `leap_seconds`.
- Existing `GeoidGrid` constructors and built-ins (`GeoidGrid::from_egm96_dac`, `GeoidGrid::from_proj_egm96_gtx`, `GeoidGrid::from_egm2008_raster`, `GeoidGrid::from_egm2008_raster_window`, `egm96_grid`, and the built-in coarse grid) now attach their `GeoidReference` metadata (`GeoidReference::egm96()`, `GeoidReference::egm2008()`, or `WGS 84`). Because `GeoidReference` participates in `GeoidGrid`'s `PartialEq` comparison, comparing one of these grids with `==` against a grid built with `GeoidGrid::new` now requires matching metadata (for example via `GeoidGrid::with_reference`).
- BeiDou ionosphere-free broadcast SPP positions, clocks, residuals, covariances and validation statistics, dependent static solutions and PPP initialization, and differential code corrections can change because the combined pseudorange now accounts for the B3I datum of the broadcast clock. The B1I/B3I combination removes the B1I group delay weighted by the ionosphere-free coefficient.
- Differential code corrections from SBAS and SSR sources use the configured BeiDou carrier. For active SSR, BeiDou SPP and differential code corrections use the group delay of the IOD-matched navigation record.
- With broadcast context, BeiDou ionosphere-free SPP using a precise SP3 clock now retains the precise product's clock datum, unless the clock falls back to broadcast. BeiDou source transcripts include the code delay and carrier used by SPP, which can change scenario fingerprints.
- LAMBDA's default search budget increases from 10,000 to 1,000,000 iterations, allowing larger ambiguity sets to return their two certified candidates and ratio. `RtklibRelpos` may fix these ambiguities where RTKLIB demo5 remains float.
- `TimeScales::from_utc` (and `TimeScales::from_scale` and `TimeScales::from_utc_with_tables` for pre-1972 UTC, GLONASST and continuous-scale labels) keeps pre-1972 `TAI - UTC` rubber-second offsets and subseconds separate from the Julian-day second count (whose binary64 spacing is `2^-15 s`) for every pre-1972 date and evaluates pre-1972 `:60` labels at day fraction `1.0`. This matches embedded and caller-supplied tables bit for bit, removes up to `2^-15 s` of TT rounding error relative to ERFA 2.0.1 (`eraDtf2d`/`eraUtctai`/`eraTaitt`), and keeps pre-1972 labels (including `1971-12-31 23:59:60.107757999` before `1972-01-01 00:00:00.0` and `1967-10-13` where the linear offset equals `6.0 s`) strictly ordered; ERFA's seven-decimal rubber-second table, its midnight-step rule, and Skyfield's post-1972 bits are unchanged. With a caller-supplied leap-second table whose offsets are not whole seconds, dates from 1972 on can change by one ULP.
- `quality::fde_spp` places broadcast satellites and selects broadcast records at `SolveInputs::t_rx_j2000_s` rather than shifting placement to `SolveInputs::t_rx_second_of_day_s`, matching `positioning::solve`, so leaving `t_rx_second_of_day_s` at `0.0` only affects atmospheric arguments. Broadcast `solve` and `fde_spp` retain `t_rx_second_of_day_s`'s finer sub-second fraction for placement when the refined epoch rounds back identically to `t_rx_j2000_s`, reproducing RTKLIB demo5 bit for bit on consistent fractional-second GPST epochs and matching each other bit for bit for both consistent and default `t_rx_second_of_day_s`.
- `dgnss::pseudorange_corrections`, `dgnss::pseudorange_corrections_validated`, `dgnss::apply_corrections`, and `dgnss::solve_position` reject duplicate base observations (or correction map entries) whose tokens parse to the same satellite (including distinct spellings such as `"G05"` and `"G5"`) with `DgnssError::InvalidInput` regardless of input order, instead of keeping the last entry.
- Site-wise `MappingModel::Vmf1` (`atmosphere::tropo_mapping` and PPP troposphere paths using `TropoMapping::Vmf1`) returns correctly rounded factors: each is the exact value of the published VMF1 equations (Böhm, Werl, and Schuh 2006; *IERS Conventions (2010)*) for the given doubles and epoch, rounded once. The published constants are read as exact decimals. For `ah` up to `0.0014`, `aw` up to `0.0012`, latitudes from `-90°` to `90°`, elevations from `3°` to `90°` and years `0001` to `9999`, hydrostatic factors change by up to `6e-10` relative (`9e-9` absolute) and wet factors by up to `2e-9` relative (`3e-8` absolute). Coefficients near the end of the binary64 range give the finite value of the continued fraction instead of `0.0`. A call takes about 0.4 microseconds instead of 0.05 on a processor with fused multiply-add, and up to 1.5 times that on others.
- `quality::normality::shapiro_wilk` returns correctly rounded results: `W` and `p_value` are the exact values of the published equations (Shapiro and Wilk 1965 for `n = 3`; Royston 1992 for `n >= 4`) for the given sample, each rounded once. The printed coefficients are read as exact decimals. For ordinary residual samples of size `3` to `6000`, `W` changes by up to `7e-9` relative and `p_value` by up to `3e-6` relative. Scaling a sample with a power of two, reversing it or changing its sign does not change a bit. A sample of three with two equal values gives exactly `W = 0.75` and `p_value = 0.0`. A call takes about 3.3 times as long as before for three to five values, 1.7 times for 100 and 1.1 times from 500 on, and up to 1.5 times that on a processor without fused multiply-add.
- `SsrVtecMessage::evaluate` and `SsrCorrectionStore::evaluate_vtec` return the exact value of the equations of IGS SSR Format Version 1.00, section 4.5.1, for the given doubles, rounded once to the nearest double. This holds for every output: pierce point, sun-fixed longitude, mapping factor, VTEC and STEC of each layer, total STEC, pseudorange delay and phase advance. Whether the satellite is above the horizon and a layer above the receiver is decided on exact values too. The changes grow with the degree of the model and with its coefficients. In 570,000 random cases with receivers on the ground, satellites above 5 degrees of elevation, pierce points up to 85 degrees of latitude and one layer of degree 4 to 16, 99.9 % of the angles change by less than `2e-13` rad. With coefficients other than `C_00` up to 5 TECU, 99.9 % of the changes are below `4e-10` TECU for VTEC, `7e-10` TECU for STEC and `2e-10` m for the delay; with coefficients up to the end of their range, below `1e-8` TECU, `3e-8` TECU and `5e-9` m. Single cases change more: up to `1e-10` rad, `4e-7` TECU and `1e-7` m were seen. Next to the poles, the horizon or a layer, and for extreme inputs, the changes are larger. A sun-fixed longitude just below a full turn is now returned as `TAU` where that is the nearest double. With positive STEC, a frequency whose square overflows while the delay underflows to zero now returns `+0.0` m and a phase advance of `-0.0` m instead of `VtecEvaluationProblem::PhysicalResultOutOfRange`.
- `atmosphere::nequick_g_stec_tecu` and `atmosphere::nequick_g_delay_m` (and callers that opt into `GalileoIonosphereModel::NequickG` or supply `SolveInputs::galileo_nequick`, including `positioning`, `static_positioning`, `fde_spp`, `solve_with_doppler_velocity`, and loosely coupled fusion of those fixes) now follow the European Commission Galileo Open Service NeQuick-G specification (Issue 1.2, September 2016), and each result is the exact value of its equations for the given doubles, rounded once to the nearest double. Printed decimals are exact decimals, the integral is that of the specification's adaptive Gauss–Kronrod rule, and the delay is formed from the unrounded slant TEC. An exact ray takes 5 to 9 times as long as in 4.6.0. On an Apple M4 core that is 0.58 ms instead of 0.09 ms in the median from the ground to a navigation satellite, and 0.13 ms instead of 0.02 ms from a receiver at 400 to 1500 km. The time follows the number of points of the integration rule: 1% of the rays from the ground take more than 1 ms and the longest of 3,000 took 5 ms (4.6.0: 0.7 ms), and rays from 400 to 1500 km that pass the Earth below the receiver take up to 6 ms (4.6.0: 0.9 ms). Rays that need more digits take 10 to 80 times as long again: 11 of 125,000 random results, and delays near or beyond the limits of the doubles. An exact tie can take up to about a second. A solve keeps its delays until it ends and evaluates a ray that it needs again only once, as long as it has at most 114,688 different rays. Above that it keeps at least the 114,688 used last, in two tables of at most 15 MB. `NequickGArithmetic::Fast` keeps the speed. The ray geometry has no singularity at the poles, and longitudes are reduced modulo 360° without loss. Across 12,000 rays from ground receivers to navigation satellites, slant TEC changes by up to `4e-7` TECU, and in 99% of them by less than `7e-12` TECU (`2e-12` m). Across measured slant rays originating at a pole, removing the polar ray-frame singularity shifts slant TEC by up to `500` TECU (up to `80` m on E1). At extreme solar activity near the upper ionisation boundary or near an adaptive quadrature split threshold, slant TEC shifts closer to the published model integral. Rays with very large finite longitudes and unobstructed high-altitude two-leg limb rays, which 4.6.0 refused with `Error::InvalidInput`, are now accepted. Near-surface chords that dip below the reference sphere from an endpoint barely above the surface to an endpoint on the surface now return `Error::InvalidInput` instead of a tiny nonzero value. So does a ray from a receiver at height 0 to a satellite that is below the horizon only by rounding, for example by the last bit of its height, where 4.6.0 returned a slant TEC of 26 to 931 TECU in the cases examined. Colocated rays at `-0.0` m height now return `+0.0` instead of `-0.0`.
- **NRLMSISE-00 equals the NRL Fortran bit for bit.** `astro::atmosphere::gtd7`, `gtd7d`, `nrlmsise00`, and `nrlmsise00_with_lst` give all nine densities and both temperatures of the NRL source (`nrlmsise00_sub.for`, `MSISE-00 01-FEB-02`; Picone, Hedin, Drob, and Aikin, *J. Geophys. Res.*, 2002; Hedin, *J. Geophys. Res.*, 1987), compiled in double precision. The relative changes below are the largest in the cases measured.
  - At exactly `200` km helium now gets its turbopause and chemistry correction, with a daily `Ap` and in 3-hour `Ap`-history mode. Helium changes by up to `2e-2` and total mass density by up to `2e-6`.
  - At other altitudes, with a daily `Ap`, all switches on, and an explicit local solar time, results keep the bits of 4.6.0 wherever 4.6.0 gave a result. In 3-hour `Ap`-history mode densities change by up to `1e-12`.
  - `local_solar_time` reduces UT seconds and longitude before it combines them, so solar times near midnight no longer lose digits or collapse to zero, and very large inputs stay accurate. Through `nrlmsise00_with_lst(..., None)` and drag at epochs without a split TT, densities change by up to `3e-14`, and by up to `1e-7` right at local midnight.
  - `gtd7` and `gtd7d` read `Flags::switches` directly, so changes made to it after construction take effect, and any nonzero `switches[0]` selects metric units. Switch values follow the Fortran's reduction modulo 2: `switches[9] == 2` turns the daily `Ap` main term off instead of doubling it (for `Ap` up to 200 between 80 and 1000 km, total mass density changes by up to `5e2` and temperatures by up to `4`, and the densities of heavy constituents by far more), and `-1` on a switch other than 9, `-2`, and values beyond `2` follow the same reduction. Negative odd `switches[9]` values below `-1` select 3-hour `Ap`-history mode.
  - Four kinds of input that 4.6.0 accepted are now refused: `doy` outside `1..=366`, `g_lat` outside `-90..=90` degrees, and a switch value that is negative or above `2` where the Fortran gives a result that is not finite, all with `AtmosphereError::OutOfDomain`; and a negative odd `switches[9]` below `-1` without an `ap_array`, with `AtmosphereError::MissingApArray`.
  - Every finite result is returned, a negative density included, and only results that are not finite are an error. Below `62.5` km, inputs with an `Ap` above about `590` that 4.6.0 refused now give a result.
- **Protection levels could be too small.** With several constellations, or with very uneven fault probabilities, `araim`, `araim_with_algorithm` and `araim_detailed` (`Conservative` and `MaastAutomatic`) left out fault modes that the algorithm description of the EU-US Working Group C (Version 3.1) keeps. The integrity risk at the returned levels was then larger than the allocation, by up to 3 % in the cases measured, and the vertical level up to 2 m and the horizontal level up to 0.3 m too small. These modes are now kept. In the other cases measured the levels were larger than needed, by up to 0.05 m, and are now tight.
- The effective monitor threshold changes by up to 0.2 m, and `p_unmonitored` counts the modes that the second pass leaves out.
- Results no longer depend on the order of the satellites when fault modes are equally likely. With `AddFirstPass` this changes levels by less than 0.0001 m.
- **ARAIM results are exact for the given doubles and rounded once.** With `Conservative` and `MaastAutomatic`, `vpl_m` is the smallest double at which the integrity equation holds, and `hpl_m` is the exact root of the sum of squares of both horizontal levels, rounded up. The levels of `AddFirstPass` and all other numbers, the priors of `araim::enumerate_fault_modes` included, are rounded to the nearest double. Budgets that the unmonitored probability or the fault priors almost use up keep full accuracy; their levels could be too small. Fault priors may take exactly a target, or leave far less of it than a double can show; a level that exists is found then too. Equal numbers of the geometry are recognized by residues modulo three primes, which agree by chance once in about 2^186. Two different numbers of the geometry are told apart even if they agree to thousands of bits. Two jumps of the risk whose separations and biases both differ, or the risk and its target, count as equal if they agree to 3000 bits. Double-double numbers decide ordinary inputs, and one solution then takes about as long as in 4.6.0: tens of microseconds for ten satellites, a few milliseconds for several hundred fault modes. Constellations with one or two satellites and single satellites with very large sigmas are among them. What the error bounds leave open is evaluated again with 256 to 4096 bits, rarely 16,384, for the fault modes concerned: levels that lie exactly at the jump of a fault mode, jumps that nearly agree, and satellites placed symmetrically. With a few fault modes this takes up to about 50 ms, and up to 0.5 s if line-of-sight components or nominal biases are below 1e-120 but not zero. Long lists take longer than in 4.6.0 where many modes need it: about 75 ms for 4,300 fault modes of a symmetric sky (27 ms in 4.6.0), 130 ms for 4,900 with very uneven sigmas (34 ms), 2 to 10 ms for 200 to 500 with levels at a jump (0.6 to 2.3 ms), and 120 ms for 2,900 with nominal biases of up to 1e30 m, whose thresholds agree to more digits than double-double numbers have (11 ms). Apart from that the time grows with the number of fault modes: 0.5 to 1 s for 65,000 and about 1 s for 150,000, with about 700 bytes of memory for each; lists of millions of fault modes take up to 4 kB for each. A list that no memory can be reserved for returns `AraimError::NumericalFailure`; a system that promises more memory than it has can still end the process.
- ARAIM has one rule for ties in the second pass. Where the level of an axis is the point at which the tail of a fault mode jumps from 1 to 1/2, the mode counts 1/2 there. A mode whose tails add up to exactly 1 is removed.
- `araim`, `araim_with_algorithm` and `araim_detailed` now return `AraimError::InvalidAllocation` when both `phmi_vert` and `phmi_hor` are zero. They now accept a zero `pfa_vert` or `pfa_hor` on an active axis when no fault modes are monitored. `araim::enumerate_fault_modes` now returns `AraimError::InvalidAllocation` when `p_threshold_unmonitored` is negative, at least one, or non-finite. Range sigmas outside `1e-30` to `1e30` m, sigma ratios above `1e15`, nominal biases above `1e30` m, and nonzero probabilities below `1e-100` are refused with `AraimError::InvalidIsm` or `AraimError::InvalidAllocation`.
- Two-body anomaly conversions and Keplerian propagation (`astro::anomaly`: `solve_kepler`, `mean_to_eccentric`, `mean_to_true`, `eccentric_to_mean`, `eccentric_to_true`, `true_to_eccentric`, `true_to_mean`, and `propagate_kepler`) now return the double nearest to the exact result over the whole supported input range. On measured realistic inputs, `solve_kepler` and `mean_to_eccentric` shift by up to `2e-10` rad for ellipses and `2e-7` relative for open conics, the other scalar conversions by up to `3e-14` rad (`6e-15` relative for open-orbit outputs), and `propagate_kepler` by up to `2e-13` rad. Large unnormalized angles, very small elliptic mean anomalies, large parabolic and hyperbolic arguments, and near-asymptote open-orbit angles no longer lose accuracy or stall. `KeplerSolution::iterations` remains the converged 1-based iteration count (zero for parabolic and exact circular orbits), and the count itself can differ because the starting values and steps differ: `solve_kepler(0.0, 1.5)` now takes 1 iteration, where it took 6. An orbit with an eccentricity above zero and up to `1e-10`, which gave 0, now has a count. `true_to_eccentric`, `true_to_mean`, `propagate_kepler`, and `astro::equinoctial::coe2eq` take every open-orbit true anomaly up to the last double short of the asymptote and give the exact value rounded once. 4.6.0 lost digits there (`2e-7` relative in the mean anomaly at `1e-10` rad from the asymptote of `ecc = 1.5`) and refused the last few doubles. At or beyond the asymptote the error stays `AnomalyError::BeyondAsymptote`; the double nearest to `pi` counts as the asymptote of a parabola.
- Classical orbital element conversions (`astro::elements`: `rv2coe`, `coe2rv`, and `ClassicalElements::new`) now return the double nearest to the exact result for every element and every vector component over the whole supported input range, near-circular, near-equatorial, and near-parabolic orbits included. On measured realistic orbits, `rv2coe` shifts by up to `2e-8` rad in angles, `3e-14` relative in `a`, and `2e-15` relative in `p` (while removing large relative drift in near-circular eccentricity), and `coe2rv` shifts by up to `4e-15` relative in position and `6e-16` relative in velocity, with `relative::mean_motion_from_state` shifting in the last bits alongside `rv2coe`'s semi-major axis. Near-parabolic and large-angle inputs no longer lose accuracy. `ClassicalElements::new` now sets `a` to `NaN` when `p` or `ecc` lies outside the supported input range.
- Equinoctial and modified equinoctial conversions (`astro::equinoctial`: `rv2eq`, `eq2rv`, `rv2mee`, `mee2rv`, `coe2eq`, `eq2coe`, `coe2mee`, `mee2coe`, `eq2mee`, and `mee2eq`) now return the double nearest to the exact result for every element and every vector component over the whole supported input range, for both prograde and retrograde factors. On measured realistic orbits, `rv2mee` and `rv2eq` shift by up to `6e-10` rad in longitudes, `3e-14` relative in `a`, `2e-15` relative in `p`, `3e-10` in eccentricity components, and `7e-9` in inclination components, `eq2rv` and `mee2rv` shift by up to `2e-10` relative in position and velocity, and element-to-element conversions shift by up to `2e-10` rad in angles and `7e-15` relative in `p` and `a`. Large unnormalized longitudes, large hyperbolic mean longitudes, and near-circular or near-parabolic inputs no longer saturate or lose accuracy. `eq2coe` now derives circular `arglat` and `truelon` from true longitude rather than mean longitude. Hyperbolic `rv2eq`, `coe2eq`, and `mee2eq` now return `lambda` as `atan2(h, k) + M_h`. 4.6.0 used the angle `argp + raan` (prograde) or `argp - raan` (retrograde), or `lonper` on equatorial orbits, in place of `atan2(h, k)`, so `lambda` changes by whole turns whenever that angle lies outside `(-pi, pi]`: by one or two turns for `raan` and `argp` in `[0, 2*pi)`. All ten conversions now refuse the singular inclination with `EquinoctialError::RetrogradePole` only within `1e-10` rad of it, where 4.6.0 refused it within `1e-8` rad.
- Two-body anomaly, classical-element, and equinoctial conversions (`astro::anomaly`, `astro::elements`, and `astro::equinoctial`) refuse inputs outside these limits with their existing typed errors: `r` and `p` from `1e-9` to `1e15` km, `|a|` from `1e-21` to `1e25` km, `v` from `1e-9` to `1e9` km/s, `mu` from `1e-9` to `1e15` km^3/s^2, eccentricities up to `1e6`, angles up to `1e9` rad, and `dt` of zero or from `1e-9` to `1e15` s in magnitude. For open orbits, mean anomalies and mean longitudes go up to `1e60`, hyperbolic anomalies up to `140`, and parabolic anomalies up to `1e20`. Vector components below `1e-20` of the length of their vector, and eccentricities, inclinations, and angles below `1e-20`, are treated as zero. Position and velocity within `1e-15` rad of one line are refused as rectilinear.
- `rv2coe` returns an infinite `a` only for an orbital energy of exactly zero. 4.6.0 returned it for every energy within `1e-10` km^2/s^2 of zero, so `relative::mean_motion_from_state` now accepts the ellipses among these states. Every other state keeps a finite `a`, nearly rectilinear orbits with an eccentricity next to 1 included.
- Two-body conversions and initial orbits accept some inputs that 4.6.0 refused:
  - `rv2coe`, `rv2eq`, `rv2mee`, and `relative::mean_motion_from_state` accept positions from `1e-9` km, where 4.6.0 returned `ElementsError::ZeroPosition` below `1e-8` km, and every angular momentum of position and velocity more than `1e-15` rad away from one line, where it returned `ElementsError::DegenerateOrbit` below `1e-8` km^2/s.
  - `rv2eq` and `rv2mee` accept states for which 4.6.0 lost `a` or `raan` on the way and returned `ElementsError::NonFinite`. `rv2eq`, `mee2eq`, `coe2eq`, `true_to_eccentric`, `true_to_mean`, and `propagate_kepler` accept open orbits next to the asymptote that it refused with `AnomalyError::BeyondAsymptote`.
  - `coe2mee` no longer reads `a`. `propagate_kepler` accepts circular and equatorial element sets of `OrbitType::EllipticalInclined`, the type `ClassicalElements::new` sets, and circular ones of `OrbitType::EllipticalEquatorial`. 4.6.0 refused an eccentricity below `1e-10` for both types, and an equatorial inclination for `EllipticalInclined`, with `AnomalyError::InconsistentElements`.
  - `gibbs`, `hgibbs`, and `gauss_angles` treat directions as collinear below `1e-15` rad, where 4.6.0 refused a cross product shorter than `1e-10` km^2. `gauss_angles` refuses a line-of-sight determinant below `1e-11` of the largest cross product, where 4.6.0 refused one below `1e-10`. It accepts positions closer than `1e-10` km to the center of the Earth and epochs whose `jd` and `jdf` largely cancel.
- Two-body conversions refuse some inputs that 4.6.0 accepted:
  - `coe2rv`, `coe2eq`, and `coe2mee` refuse a circular orbit type with an eccentricity of `1e-10` or more, `coe2rv` with `ElementsError::DegenerateOrbit` and the others with `AnomalyError::InconsistentElements`.
  - `coe2rv` and `coe2mee` refuse a negative eccentricity, `coe2rv` with `ElementsError::DegenerateOrbit` and `coe2mee` with `AnomalyError::NegativeEccentricity`. `coe2eq` refused it already, and now does for circular orbit types too.
  - `coe2eq` and `coe2mee` refuse an inclination that does not fit the orbit type or lies outside `[0, pi]`, and `propagate_kepler` one that lies `1e-10` rad or more outside `[0, pi]`, with `AnomalyError::InconsistentElements`. `coe2eq` refuses an `a` whose sign does not fit the eccentricity with the same error.
  - `coe2mee` and `mee2coe` refuse open orbits at or beyond the asymptote, where `1 + e cos(nu) <= 0`, `coe2mee` with `AnomalyError::BeyondAsymptote` and `mee2coe` with `ElementsError::DegenerateOrbit`. `coe2rv` and `mee2rv` refuse them with `ElementsError::DegenerateOrbit`, and with them orbits short of it with `1 + e cos(nu)` below `5e-31`, which are parabolas within `1e-15` rad of the asymptote. 4.6.0 returned NaN for these. `mee2eq` refused open orbits at or beyond the asymptote already, except within about `1e-11` rad of it, and now returns `ElementsError::DegenerateOrbit` too.
- `astro::sgp4::fit_tle` now builds its initial osculating equinoctial seed directly from `rv2eq`; last-bit seed shifts can change solver iterates and fitted `TleFit` outputs accordingly.
- `astro::iod::gibbs`, `astro::iod::hgibbs`, and `astro::iod::gauss_angles` evaluate the published Gibbs (1889), Herrick–Gibbs (1971), and Gauss (1809) formulations with the EGM96 Earth gravitational parameter `398600.4415` km^3/s^2. Each output is the binary64 value nearest to the exact value for the given inputs. `gauss_angles` applies `gibbs` to its three positions and switches to `hgibbs` on short arcs, which it tells apart on the exact positions. The 5 degree limit of `gibbs` and `hgibbs` and the limit of the line-of-sight determinant are decided on exact values too, so an input within a few units in the last place of 5 degrees, or within rounding of the determinant limit, can change between accepted and refused. On arcs of 20 seconds to 50 minutes between Earth orbits of 6,600 to 50,000 km, the median velocity shift is `6e-14` relative for `gibbs`, `8e-15` for `hgibbs`, and `3e-11` for `gauss_angles`, and the median position shift of `gauss_angles` is `3e-13`. Short arcs shift more, because the earlier results lost digits there. Orbit fits that start from a Herrick–Gibbs velocity can change in the last bits. `gauss_angles` now accepts orbits beyond geostationary altitude, reversed or permuted observation epochs without negating velocity, sub-kilometer and asymmetric-interval arcs, large-scale multi-root polynomials, and cancelling zenith geometries. `gibbs` now rejects same-ray collinear position pairs and near-straight-line impossible conics with `IodError::OrbitNotPossible`. Lengths from `1e-9` to `1e15` km and time differences from `1e-9` to `1e15` s are accepted, each with a ratio of largest to smallest up to `1e9`, and angles up to `1e9` rad; other inputs, except a site vector of zero in `gauss_angles`, are refused with a typed `IodError`. Vector components below `1e-20` of the length of their vector, and angles below `1e-20` rad, are treated as zero. The limits are compared with lengths rounded once.
- `astro::lambert::battin` now returns the exact solution: every velocity component is the exact value for the given doubles, rounded once to the nearest double. This holds for all revolution counts, both energy branches, both directions and 180-degree transfers, over the whole input range. The gravitational parameter is exactly the decimal `398600.4415` km^3/s^2. The choice of the root, and whether an orbit exists for a revolution count, are decided on exact values too. On random transfers between radii of 6,600 and 45,000 km, velocities change by up to 4 % without revolutions (by `2e-5` relative in the median) and by up to `3e-8` relative with one to five. Fast hyperbolic transfers, which 4.6.0 could get entirely wrong, change by more. Next to the least time for a revolution count, some transfers that were refused are now solved, and some that do not exist are now refused. Components below `1e-20` of the vector length count as zero. Directions count as the same if the sine of the angle between them is below `1e-15`: `LambertError::DegenerateGeometry` for parallel positions, and a 180-degree transfer in the plane of `v1` for opposite ones. Arguments far beyond any orbit are refused with a typed `LambertError`. The limits are compared with lengths rounded once. A finite `v1` is checked only for a 180-degree transfer, the only one that uses it. `LambertError::NonFiniteValue` now also stands for a transfer whose existence 2,304 bits do not decide; no such input is known.
- Orbit fits refuse unusable estimator options with the text `Cartesian batch fit options` in `PropagationError::InvalidInput`, where 4.6.0 had `Cartesian batch fit parameters or measurements`. Unusable parameters and measurements keep the earlier text.
- `BroadcastEphemeris::skipped()` also lists damaged BeiDou CNAV and NavIC L1 frames, which 4.6.0 did not read.
- Broadcast, SBAS and SSR sources measure a transmission time that lies more than a week from the reference epoch of the selected record by the full time difference, with one week crossover, whether it is given in seconds since J2000 or as an exact epoch. 4.6.0 reduced times in seconds to the week, and the SBAS source did so in `dgnss::pseudorange_corrections` too. The clock polynomial is therefore extrapolated over whole weeks, and a satellite whose position or clock is then not finite has no state. Times within a week keep their bits.
- Terrain store builds check all tile headers before they decode postings. Where several tiles of a build are damaged, the error can name another tile than in 4.6.0.

### Fixed

- **ARAIM could use a set of satellites that gives no position.** When the satellites that remain without one fault mode all lie on one cone, for example at one elevation, they do not determine a position. Rounding decided whether `araim`, `araim_with_algorithm` and `araim_detailed` noticed this. With seven satellites, six of them at the same elevation, they returned a horizontal level of 18.4 m and a vertical level of 27.5 m as available, although no level exists. The result is now unavailable with infinite levels. A fault mode is monitorable when the line-of-sight components of the remaining satellites, taken per receiver clock, differ from their mean by more than `2^-46` (root sum of squares) along every direction. The test uses the exact numbers for the given doubles, so rounding, satellite order and weights do not matter. Levels for satellites close to one cone were too small as well.
- `astro::spk::evaluate_type21_state` returns the correctly rounded finite state when binary64 intermediates overflow, while keeping every bit unchanged wherever a finite state was previously returned.
- Pass searches (`astro::passes`: `predict_passes`, `find_passes`, and their variants, the new `find_exact_passes*` functions included) refuse a request of more than `1e8` sampling steps with `PassError::InvalidInput`, reason `too many samples`; the field names the cause, such as `coarse_step_seconds`, `elevation_mask_deg`, `mean_motion_rev_per_day` or `end_time`. For such requests 4.6.0 overflowed, ran for a very long time or ran without end.
- `find_passes` and its variants with a positive `time_tolerance_seconds` no longer refuse some searches of more than a million steps whose step is not a whole number of seconds, such as `0.7` s over 9 days. Rounding put one part of the scan above the limit of a single `EventFinder`.
- `sat_metadata::SatelliteMetadata::parse` rejects trailing non-space text on the `%ENDSNX` footer line instead of accepting any line starting with `%ENDSNX`, and indexes identifier uniqueness and half-open validity intervals in O(N log N) time instead of O(N²) while preserving earliest-line error reporting.
- `broadcast_fit::broadcast_record_fit_accuracy` validates only the sampling options (`fit_interval_s` and `sample_step_s`) instead of rejecting unread solver options (`ftol`, `xtol`, `gtol`, `max_nfev`).
- `broadcast_fit::quantize_broadcast_record` and `fit_broadcast_ephemeris` normalize `-0.0` reference times (`toe`, `toc`, `toe_sow`, `toc_sow`) to `+0.0`, matching `navigation::lnav` decoding.
- `broadcast_fit::broadcast_record_fit_accuracy` keeps radial and transverse user-range-error components finite whenever the 3D position difference norm is finite (including `f64::MAX`), and `fit_broadcast_ephemeris` and `broadcast_record_fit_accuracy` report a non-finite source clock after adding the relativistic term as `BroadcastFitError::InvalidInput` (`source`).
- Multi-satellite orbit determination (`fit_sp3_precise_orbits`, `fit_sp3_ecef_precise_orbits`, `fit_precise_ephemeris_sample_orbits`, `fit_precise_ephemeris_state_sample_orbits`, and their `_with_validity` variants) deduplicates and orders requested satellite IDs before fitting so duplicate entries do not double-count ledger residuals and constellation statistics do not depend on input slice order.
- `quality::raim` and `quality::raim_fde_design` return an error when a normalized residual, state correction, covariance or test statistic of the result is not finite, instead of `Ok` with `inf` or `NaN`. A statistic that overflows during the fault search is a detected fault, so an outlier whose square is above the binary64 range is still excluded, as in 4.6.0. Both recover exact finite weighted sums of squares when intermediate squares overflow or lose precision as subnormals.
- `quality::pseudorange_variance` recovers finite `ElevationCn0` variances when `10^(-cn0/10)` alone underflows or becomes subnormal while `cn0_scale_m2 * 10^(-cn0/10)` remains representable. With `ElevationCn0`, `pseudorange_variance`, `sigmas` and `weight_vector` can change by one ULP for ordinary inputs.
- `quality::chi2_inv_accurate` and `quality::chi2_isf_accurate` use Temme's uniform asymptotic expansion at large degrees of freedom (`dof >= 20_000_000`) instead of truncating the series or continued fraction at 100,000 terms, restoring monotonicity, accuracy, and fast termination up to `usize::MAX`.
- `astro::conjunction::collision_probability` recovers small transverse spreads (both isotropic and rank-one) under an along-velocity covariance when the projected 2D plane covariance fails Orekit's symmetry or positive-eigenvalue checks and lies within numerical noise of the 3D covariance scale, while preserving Orekit 13.1.10 outputs bit for bit on symmetric positive-definite high-aspect covariances.
- `PcMethod::FosterNumerical` uses a normalized polar-grid evaluation when variances or offsets approach `f64::MAX`, avoiding `0.0` or `ConjunctionError::NonFinite` on valid large-scale covariances; `PcMethod::FosterEqualArea` evaluates the separable 1D integrals for deviations at or below the numerical floor and for rank-one plane covariances instead of returning `0.0`.
- `astro::events::season::eclipse_seasons` brackets umbra crossings from the outer penumbra bracket knot when a coarse `time_tolerance_s` lets the penumbra crossing stop inside the umbra, preventing umbra entry or exit from collapsing to the deepest instant.
- `astro::events::season::season_geometry`, `eclipse_seasons` and `gnss_turn_seasons` compute the Keplerian period without overflowing or underflowing `a^3 / gm`, compute osculating orbital rates without overflowing or underflowing `r^2`, and return `SeasonError::DegenerateGeometry` when the osculating period or an orbital rate is not finite and positive.
- `astro::events::season::gnss_turn_limits` and `gnss_turn_seasons` cap the effective beta limit of `GnssAttitudeLaw::CosineTurn` and `Beidou3MeoUnknownManufacturer` at `start_angle_rad` under `CosineTurnStartAngle::Colinearity`.
- `astro::events::season::eclipse_seasons` and `gnss_turn_seasons` check the million-step limit up front for shadow passes and hysteresis scans and return `SeasonError::Finder`, matching their documentation.
- `astro::attitude::gnss::OrekitGnssAttitudeProvider` and `TurnTiming::OrekitSingleEpoch` scale underflowing and overflowing position, Sun and angular-momentum vectors during yaw turns and turn-end searches as orbit-normal and nominal evaluations already do.
- `satellite_events::sp3_orbit_events` and `sp3_clock_events` rank products deterministically by span, header and content when first epochs tie, sort and deduplicate per-product epochs before building flag runs (preventing inverted event bounds and duplicate flag counts on out-of-order SP3 files), and match hold-out epochs to the nearest sample so sub-microsecond spacing does not shift indices.
- `satellite_events::broadcast_events` and `post_event_broadcast_seed` order tied `(transmitted, toe)` records deterministically (including navigation message type and RINEX 4 CNAV parameters) with `O(N log N)` deduplication that preserves distinct CNAV data sets while deduplicating retransmissions, emit a nonzero `EventEvidence::BroadcastHealth` word for negative excluded `sv_health` values, and fall back to the curve-fit start when `transmission_time_sow` cannot be adjusted within half a week of `toc`.
- `satellite_events::sp3_orbit_events` returns the new `SatelliteEventError::GapFitOptions`, which carries an `orbit_determination::OrbitFitOptionsError`, for `GapFitOptions::fit` that no samples can be fitted with, such as space weather without drag or a tide force without a body-fixed frame provider, with or without a gap in the series, and for negative or non-finite fixed space weather when the fit of a gap reads it below 1000 km. A fit that fails on the samples of one gap still lists that gap with `UntestedReason::FitFailed`.
- `satellite_events::SatelliteTimeline::clean_history_after_s` returns `Some(0.0)` when another zero-duration event starts at the queried event's end epoch.
- Results of unoptimized builds for `x86_64-pc-windows-gnu` no longer depend on the C library's `pow`.
- `astro::coverage::max_elevation` returns `+0.0` on every platform where a column holds zeros of both signs.
- Ambiguity search (`ils`) and `rtk_filter` order NaN of either sign after all numbers on every platform. `rtk_filter` refuses phase-center grids with a NaN angle with `ReceiverAntennaError::MissingPcv`, and `ppp_corrections` treats them as missing.
- `solid_earth_tide` and `solid_earth_tide_with_constants` return `TideError::InvalidInput` when a Sun or Moon position close to the geocenter gives a displacement beyond the binary64 range, instead of `Ok` with NaN.
- `tropo_mapping` and `tropo_slant` give the right day of the year for nanosecond epochs up to the limits of `i128`. The calendar arithmetic overflowed there, which was a panic in builds with overflow checks.
- `astro::time::civil::civil_from_julian_day_number` and `civil_from_j2000_seconds` return the proleptic Gregorian date for every `i64`. Dates before March of the year -4900 were wrong, and day numbers near the limits overflowed.
- States from SPK types 2 and 3 whose binary64 intermediates overflow are recovered with integers of bounded length. In 4.6.0 records with many coefficients took seconds.
- `DtedTerrain` returns `Error::TerrainTile` when a tile file or directory cannot be examined, for example without search permission, instead of the sea-level height of a missing tile.
- `GeoidGrid::undulation_rad`, `undulation_deg`, their batch forms and the height conversions, and the module functions that use them, reduce a longitude of `2^55` rad (about `3.6e16`) or more in magnitude, where neighboring binary64 values are more than a turn apart, as the exact value of the number given. 4.6.0 read an unrelated meridian there, and a regional grid gave NaN above about `3e306` rad. Smaller longitudes and `undulation_proj_rad` keep their bits.
- `nmea::NmeaCoordinate::parse`, `data::newest_published_product`, `rinex::crinex::encode_crinex` and `rinex::crinex::encode_stream` no longer panic on text with characters of more than one byte.
- `DtedTerrain` requires the exact lowercase tile and block directory names on case-insensitive file systems too, so lookups give the same result on every file system.
- `sgp4::Satellite::propagate_with_decay_latch` and `propagate_jd_with_decay_latch` now detect from the SGP4 secular semi-major-axis polynomial when `a_m` has already passed through decay (`tempa <= 0` or `a_m < 1` Earth radius) on a fresh `DecayLatch` queried directly far past decay, in either direction of time and on both drag branches (`isimp = 0` and `isimp = 1`), returning `DecayLatchedError::Decayed` instead of a quadratic-rebound position. Plain `Satellite::propagate` and `propagate_jd` keep Vallado's reference bits unchanged. Pass finders, visibility/look-angle helpers, coverage, and close-approach (`tca`) screening now reject the same post-decay rebound states.
- `rtk_filter::rtklib_satellite_number` and `RtklibRelpos` accept BeiDou PRNs 47 through 63 (BDS-SIS-ICD-B1I-3.0 Table 4-1 / BDS-SIS-ICD-B1C-1.0 Table 5-2, including operational GEO satellites C59–C62), expanding `RTKLIB_MAXSAT` from 204 to 221 by appending C47–C63 after satellites 1..=204 so every previously accepted satellite keeps its satellite number, filter state order and output bits. Differs from RTKLIB demo5 (`75a2e562`), which caps BeiDou at PRN 46 (`MAXPRNCMP = 46`).
- `RtklibRelpos` masks caller-supplied `RelposObservation::lli` to the standard RINEX/RTCM loss-of-lock bits (`0x03`, cycle slip and half-cycle ambiguity) so upper bits cannot overwrite stored previous-epoch flags or trigger spurious ambiguity resets. Differs from RTKLIB demo5 (`75a2e562`), whose `detslp_ll` ORs unmasked upper LLI bits into `ssat.slip` bits 7–4 when receiver-specific decoders emit them (RTKLIB's own RINEX and RTCM readers emit only bits 1–0).
- `ephemeris::BroadcastRecord::transmission_time_sow` and `BroadcastEphemeris` treat the RINEX 3/4 "not known" transmission-time sentinel (`.9999E+09`, and likewise on GLONASS and SBAS message frame times) as unknown rather than adding `9.999e8` s (~31.7 years) to the week start, while retaining the stated value for writing. Records carrying `.9999E+09` sort before known-transmission records in both halves of the week and yield to known-transmission copies on equal-`toe` ties and `(satellite, toe, issue)` deduplication even when separated by other records. Differs from RTKLIB demo5 (`75a2e562`), whose `decode_eph`, `decode_geph` and `decode_seph` pass `.9999E+09` verbatim into week/day time conversion.
- `ephemeris::BroadcastEphemeris` GLONASS and SBAS selectors reject non-finite (`NaN` / infinite) query epochs instead of selecting the first in-order record.
- Exact SP3 validation accepts nonnegative decimal seconds with an omitted leading zero, including SP3-a header and epoch fields.
- Apparent-disc penumbra and annular occultation (`astro::events::eclipse`, `SolarRadiationPressure`, `Ecom2SolarRadiationPressure`, and orbit fits through penumbra) now evaluate the two-disc lens area and its forward-mode gradient with a cancellation-free Heron, `atan2`, and `theta - sin(theta)` form instead of Orekit 13.1.10's `maskingRatio` / `maskingRatio_field` formula, and bypass `+ 1 - 1` subtraction in single-occultor Earth-Moon union evaluations. This differs from Orekit 13.1.10 in penumbra and annular eclipses, eliminating lighting and shadow fractions outside `[0, 1]` and derivative errors of order `10^3` near external and internal tangency while keeping Orekit 13.1.10's bits unchanged in full sunlight and full umbra.
- GNSS attitude and eclipse-season beta angles recover the Sun-orbit-normal angle when the compensated orbit normal makes intermediate products overflow. Geometric and Orekit turn timing return the defined Sun elevation, turn selection, and turn yaw even when the squared cross norm or intermediate derivative products overflow or leave the normal range, or when the orbit-normal or Sun norm underflows. Nominal yaw steering also recovers the RTKLIB radial-Sun convention when the axis norms overflow. Satellite angular geometry and almanac eclipse angles and apparent angular radii recover from overflowing relative differences and overflowing or vanishing intermediate norm products. Beta angles of ordinary orbits change in the last bits where a component of position × velocity cancels: the largest error found falls from `8.4e-15` rad to `5.7e-16` rad, and yaw and body axes inside turns move by up to `3e-14`.
- `atmosphere::ionex_slant_delay` and `ionex_slant_delay_with_policy` on fractional-second `InstantRepr::JulianDate` inputs now convert through exact split seconds rather than collapsing through a single binary64 J2000 second.
- SP3 interpolation at a split Julian date with large parts of opposite sign, such as `1e20` and `-1e20`, no longer runs without end.
- `TimeScales::from_scale` accepts valid calendar labels at the start of year `0000` in `TimeScale::Tai`, `TimeScale::Tt` and `TimeScale::Tdb` instead of failing `InvalidCivilDate` when the intermediate UTC label steps onto `-0001-12-31`.
- `TimeScales::from_scale` and `TimeScales::from_scale_with_tables` evaluate pre-1972 rubber-era TAI-to-UTC lookups on split `(jd_whole, day_fraction)` dates instead of a single `f64` Julian date, eliminating the +50 ms and +100 ms TT jumps in the ~20 µs window before the 1961-08-01 and 1968-02-01 negative UTC steps.
- `TimeTables::ut1_coverage` no longer panics when called on a `TimeTables` struct literal with an empty `leap_seconds` slice or out-of-order `ut1_utc` entries.
- `EarthOrientation::from_instant` resolves split Julian dates within half an ULP of `60.0` s before a positive leap second in `TimeScale::Utc` or `TimeScale::Glonasst` to the start of the leap second (`23:59:60.0` UTC) instead of jumping forward by one second to the following midnight.
- `carrier_phase::smooth_code` returns finite smoothed code for a window of `n = 1`, and wherever the change in phase is finite, when a carrier phase in meters overflows binary64. It returns `CarrierPhaseError::InvalidObservation` only when the smoothed code itself overflows.
- `source_localization::closed_form_initial_guess` (and `locate_source` / `locate_source_with`) scales ToA and TDOA residual sums by a power of two whenever `sse / count` is not normal (avoiding norm overflow when RMS is finite and SSE underflow to `0.0` on small nonzero residuals) and computes overflow-safe scaled travel times for opposite-sign extreme sensor coordinates both at and away from the origin. `locate_source` and `locate_source_with` refuse a solution whose cost, optimality, condition number, or GDOP is beyond the range of binary64 with `SourceLocalizationError::InvalidInput`.
- `sidereal::periodicity_strength` and `periodicity_strength_with_sample_interval` take memory only for the phase bins that hold samples. 4.6.0 allocated every bin of a period, so a period of very many sample intervals ended the process. Where a sum, median, spread or residual of samples near the largest binary64 value is beyond the range of binary64, the whole score is computed with 53 bits and an unbounded exponent range; 4.6.0 could return NaN, a wrong score or an error there. All other scores are unchanged.
- `sidereal::sidereal_filter` refuses a period of more than `2^32` sample intervals, and one for whose phase bins the allocator refuses the memory, with `SiderealFilterError::InvalidInput` for `period`, where 4.6.0 ended the process. Where the system grants more memory than it can provide, a long period below that limit can still end the process. The mean of samples whose sum is beyond the range of binary64 is the exact mean rounded once. `SiderealTemplateMethod::RobustMad` rejects outliers, and `SiderealTemplateMethod::Ewma` forms its template, also where a difference of two samples is beyond that range. A series with a filtered sample beyond it is refused. 4.6.0 returned infinite, NaN or, with `RobustMad`, wrong finite values in such cases.
- `estimation::mad_spread` and `astro::math::robust::mad_scale` give the spread of samples of about `1e307` and more also where a sum or a deviation is beyond the range of binary64, and refuse a spread that is itself beyond it with `InvalidInput`. In 4.6.0 `mad_spread` could return infinity in these cases, and `mad_scale` infinity or an error. `estimation::ewma_update` and `ewma_update_power_of_two` give the exact update rounded once where the difference of their arguments is beyond the range, where 4.6.0 returned an infinite or NaN value.
- `sbas::SbasIonoGrid` reduces grid longitudes of many turns in one step. 4.6.0 took off one turn at a time and did not return for a grid point at a longitude such as `1e160` degrees. `slant_delay_m` returns `None` for a delay beyond the range of binary64, where 4.6.0 returned an infinite one. A delay or a variance within that range is returned also where a squared frequency ratio or a sum is beyond it, such as a zero delay at `4e-148` Hz, where 4.6.0 returned a NaN or infinite delay and no variance.
- `positioning::spp_inputs_from_rinex_obs` rolls converted receive-time civil labels whose exact second rounds up to `60.0` onto the start of the next minute instead of rejecting valid epochs near a minute boundary with `RinexSppError::UndefinedReceiveTime`.
- `positioning::spp_inputs_from_rtcm_msm` falls back to the next preferred signal code on a satellite when a higher-priority cell carries an invalid or missing pseudorange, matching RINEX signal selection and RTKLIB `save_msm_obs`.
- `dgnss::solve_position` rejects solutions whose doubled differential covariance or baseline vector overflows `f64`, and computes baseline length via nested `libm::hypot` whenever the squared norm is not normal (overflow, underflow, or subnormal), preventing `Ok` results with infinite covariance/baseline fields or underflowed nonzero baseline lengths.
- `positioning::residual_rms` scales by a power of two whenever `sum_sq / len` is not normal for nonzero finite residuals, returning finite representable RMS values without underflowing subnormal squared sums to `0.0` or losing subnormal precision.

## [4.6.0] - 2026-12-19

### Added

- The `sidereon` facade re-exports `sidereon_core::orbit_determination` as `sidereon::orbit_determination`. Beside the orbit-fit items `sidereon::ephemeris` already carried, it reaches `OrbitFitEstimator`, `OrbitParameterEstimator`, `NormalizedQrOptions`, `FormalOrbitParameterFit`, `FormalOrbitParameterCovariance`, `fit_inertial_orbit_parameters_with_formal_covariance`, `fit_inertial_orbit_parameters_with_formal_covariance_and_validity`, `fit_sp3_ecef_orbit_parameters_with_formal_covariance` and `fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity`.
- The `sidereon` facade re-exports `sidereon_core::has` as `sidereon::has`: `HasMt1Message`, which `ssr::SsrCorrectionStore::ingest_has_mt1` takes, with `HasMt1Header`, `HasMt1Context`, the mask, orbit, clock, code-bias and phase-bias blocks and records, `HasPhaseBiasConversion`, the five `HAS_*_INVALID` sentinels and `HAS_CLOCK_DO_NOT_USE`, `dcm_multiplier`, `has_mt1_reference_j2000_s` and `has_validity_interval_s`.
- The `sidereon` facade re-exports `sidereon_core::frame` as `sidereon::frame`, which adds `geocentric_up`, `geocentric_east` and `geocentric_neu_basis` to the ITRF and WGS84 items at the facade root.
- The `sidereon` facade re-exports `sidereon_core::integrity` as `sidereon::integrity`: `error_ellipse_2x2`, `error_ellipse_2x2_unit`, `metric_sigma`, `metric_cross` and `IntegrityError`, beside `ErrorEllipse2`, `erfc_inv`, `normal_q` and `normal_q_inv`.
- The `sidereon` facade re-exports `sidereon_core::tolerances` as `sidereon::tolerances`: `FREQUENCY_MATCH_EPS_HZ`, `WHOLE_SECOND_EPS_S`, `ECCENTRICITY_ZERO_EPS`, `VECTOR_NORM_ZERO_EPS`, `YAW_SINGULARITY_EPS_RAD`, `GLONASS_TIME_EPS_S`, `DOPPLER_GRID_EDGE_EPS_HZ`, `SBAS_IGP_COORD_EPS_DEG`, `PPP_FREQUENCY_REL_EPS`, `PPP_FREQUENCY_ABS_EPS_HZ`, `LAMBDA_REDUCTION_EPS`, `REDUCED_ORBIT_SOLVER_TOL` and `REDUCED_ORBIT_KEPLER_STEP_EPS_RAD`, beside `FREQUENCY_DENOMINATOR_EPS_HZ` and `PIVOT_EPSILON`.
- `sidereon::CoreError` and `sidereon::CoreResult` name `sidereon_core::Error` and `sidereon_core::Result`, the error type and result alias of the lower-level entry points and of the fallible `EphemerisSource` methods. `sidereon::Error` and `sidereon::Result` are unchanged.
- `SatelliteMetadata::prn_at` and `svn_at` give the PRN of an SVN and the SVN behind a PRN at a UTC epoch, over half-open validity intervals. `cospar_id`, `norad_id`, `block`, `svn_for_norad_id` and `svn_for_cospar_id` give a satellite's identifiers, `launch_date` the date in its identifier comment, and `decommission_epoch` the end of its last PRN assignment. `mass_kg_at`, `tx_power_w_at`, `frequency_channel_at`, `center_of_mass_at`, `orbital_slot_at` and `eccentricities_of` give the dated values, and `identity_at`, `identity_for_prn_at` and `satellites_at` collect them for one satellite or for every satellite holding a PRN.
- `SatelliteMetadata::prn_reassignments` lists each change of the SVN behind a PRN in a time range, with its epoch, both SVNs and the epoch the earlier one stopped; `prn_history` lists every assignment of one PRN in time order.
- `sat_metadata::Svn`, `MetadataEpoch` (year, day of year and second of day, convertible to and from calendar dates and `UtcInstant`) and `Validity`.
- `constellation::from_sat_metadata_at` builds the records of a constellation at an epoch from a satellite metadata file, with SVN and catalog number, and returns them in a `DatedCatalog`. A GLONASS record's `fdma_channel` is the file's frequency channel where that lies in the `-7..=6` FDMA allocation and `None` otherwise, so the field keeps its documented range; the file gives some satellites channel 7 and earlier ones channels up to 24. `constellation::merge_sat_metadata_at` overlays the file on existing records, setting `svn` where the catalog numbers agree and reporting the file's satellite as a conflict where they differ. Both give `DatedRecord`s, which carry the SVN, block type, catalog number, COSPAR ID and the frequency channel as the file states it in `SatMetadataSource`; `dated_records` gives the plain records for `diff`, `validate` and `to_csv`.
- The `sidereon` facade re-exports `sat_metadata`.
- `sat_metadata::SatelliteMetadata::parse` reads the IGS satellite metadata SINEX file (`igs_satellite_metadata.snx`): the `SATELLITE/IDENTIFIER`, `SATELLITE/PRN`, `SATELLITE/PLANE`, `SATELLITE/FREQUENCY_CHANNEL`, `SATELLITE/MASS`, `SATELLITE/COM`, `SATELLITE/ECCENTRICITY` and `SATELLITE/TX_POWER` blocks of the IGS Satellite Metadata File Description 1.10 (doi:10.57677/metadata-sinex) on SINEX 2.02 line syntax. Every other block is kept line for line, with its title line, in `other_blocks`. A row outside its columns, an unclosed block, a missing `%ENDSNX` line, two rows giving one satellite a value over the same time, two satellites on one PRN over the same time, and a repeated SVN, COSPAR ID or catalog number each return a `SatMetadataError` with the line number.
- `broadcast_fit::GPS_CNAV_A_REF_M` and `broadcast_fit::GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S` are the reference values the CNAV `ΔA` and `ΔΩ̇` fields are stated against.
- The `sidereon` facade exposes the module as `sidereon::broadcast_fit`.
- `broadcast_fit::fit_broadcast_ephemeris` fits a GPS LNAV parameter set (IS-GPS-200 Tables 20-I and 20-III: `√A`, `e`, `i0`, `IDOT`, `Ω0`, `Ω̇`, `ω`, `M0`, `Δn`, the six harmonic corrections, and `af0`, `af1`, `af2`) or a CNAV parameter set (Tables 30-I and 30-III, which add `Ȧ` and `Δṅ0`) to the positions and clocks of any `EphemerisSource` over a fit interval centred on the reference time. The sample epochs are GPS time, and a source that states its epochs in another time scale (`EphemerisSource::query_time_scale`: TAI, UTC, GLONASS, Galileo, BeiDou or QZSS time, TT, TCG, TDB or TCB) is queried at the label of each sample epoch in that scale. `BroadcastFitOptions` selects the message, the interval (four hours for LNAV and three for CNAV by default) and the sample spacing (300 s). The result, `BroadcastFit`, holds the set as solved in binary64 and the set with every field at the nearest multiple of its IS-GPS-200 scale factor within its bit width, each as a `BroadcastRecord` the broadcast evaluators and `BroadcastEphemeris` read, with its `BroadcastFitAccuracy`: maximum and RMS 3D position difference, clock difference, and user range error without and with the clock (GPS global-average weights 0.98 and 1/49). The orbit is an unweighted least-squares fit of Earth-fixed positions by the trust-region reflective iteration, started from the osculating elements at the reference time; the clock is the least-squares quadratic through the source clock with its relativistic term, less the relativistic term of the fitted orbit. Orekit 13.1.10 and RTKLIB have no fit of a navigation message to a trajectory, so the formulation, its initial guess and its convergence test are this library's and are stated in the module documentation.
- `broadcast_fit::quantize_broadcast_record` returns a GPS LNAV or CNAV record with its ephemeris and clock fields on the transmitted grid, and refuses a value outside the bit width of its field with `BroadcastQuantizeError`. For LNAV it gives the fields `navigation::lnav::encode`, `decode` and `BroadcastRecord::from_lnav` give, bit for bit: a value within half a scale factor of zero is positive zero from either side, and a negative `√A` or `e` is refused however near zero. CNAV follows the same two rules, and refuses a negative `√A` instead of stating `ΔA` from its square.
- `broadcast_fit::broadcast_record_fit_accuracy` gives the same `BroadcastFitAccuracy` for any GPS LNAV or CNAV record against an `EphemerisSource` over the samples of a fit centred on the record's reference time. A record `satellite_state` or `satellite_state_cnav` refuses (`√A` not positive, `e` outside `[0, 1)`, a reference time outside the week, a field that is not finite) has no accuracy: `BroadcastFitError::RecordState` carries the refusal. Lengths and RMS values are formed with their terms scaled by a power of two, so a position difference whose length is within the binary64 range has a finite maximum and RMS however far the squares reach past it; the result equals the plain sums of squares bit for bit wherever those neither overflow nor underflow. A position difference whose length, or a clock difference whose value in metres, is outside the binary64 range is `BroadcastFitError::DifferenceNotFinite`, and a source state at the geocentre, which gives the user range error no radial direction, is `BroadcastFitError::InvalidInput`.
- `astro::events::season::eclipse_seasons` finds the eclipse seasons of an Earth orbit in a time window: the spans in which the Sun's elevation above the orbit plane, beta, is small enough for the osculating orbit to reach the Earth's penumbra (or its umbra, or a fixed `|beta|`, by `EclipseSeasonLimit`). Each `EclipseSeason` carries its entry and exit instants, beta at both, the least `|beta|` and its instant, and one `ShadowPass` per revolution with the penumbra and umbra entry and exit instants and the time in shadow. Beta is the value of Orekit 13.1.10's `BetaAngleDetector`, and the shadow boundaries are the zeros of its `EclipseDetector` switching functions as `SolarRadiationPressure` configures them. The trajectory is any `astro::attitude::gnss::AttitudeTrajectory`, including `OrbitAttitudeTrajectory` over SP3, broadcast, analytic and dense-output orbits.
- `astro::events::season::gnss_turn_seasons` finds the spans in which a GNSS attitude law leaves nominal yaw steering around orbit noon, around orbit midnight, or over the whole orbit, and `gnss_turn_limits` gives the beta limits of a `GnssAttitudeLaw`: `atan(orbital rate / yaw rate)` for the rate-limited GPS IIA, IIR, IIF and GLONASS-M turns (Kouba 2009), the shadow limit for the GPS IIA, IIF and GLONASS-M shadow crossings, `beta_y` for Galileo IOV and GPS III, the cosine-turn limit for Galileo FOC and BeiDou-3 CAST, the two switch limits for BeiDou-2 IGSO and MEO, and `beta_0` for BeiDou-3 SECM. `yaw_rate_beta_limit_rad` evaluates the rate limit, and returns a typed error for a yaw rate that is not positive and finite or an orbital rate that is negative or not finite.
- `astro::events::season::constellation_seasons_serial` and `constellation_seasons_parallel` find the eclipse seasons and yaw-turn seasons of every satellite of a constellation over a window, building each satellite's trajectory from a closure.
- `astro::events::season::season_geometry` returns, for one state, beta, the penumbra and umbra switching functions at the satellite, the clearance of the osculating orbit from the penumbra and the umbra, and the orbit's eccentricity, period and orbital rates at orbit noon and midnight; the two rates are `None` where the Sun lies along the orbit normal and the orbit has no noon. Beta and the switching functions match Orekit 13.1.10 bit for bit.
- The `sidereon` crate re-exports these as `sidereon::eclipse_season`.
- `EphemerisSource::try_position_optional_clock_selected_at_j2000_s` returns the position of a satellite with its clock where the source has one (`PositionOptionalClock`): the state of `try_position_clock_group_delay_selected_at_j2000_s` by default, and for `Sp3`, `PreciseEphemerisInterpolant` and `MmapPreciseEphemerisInterpolant` the position alone where a record has no clock, which the position-and-clock reads have no state for. `RinexSppSource`, `DeclaredScenarioSource` and `staleness::Sp3Selection` forward it.
- The `sidereon` facade re-exports the module as `sidereon::prediction_quality`.
- `prediction_quality::assess_prediction` assesses a predicted ephemeris against a truth ephemeris, each any `EphemerisSource` (an SP3 product against a broadcast ephemeris, two SP3 products), for a set of satellites over a `PredictionSpan`. Per epoch and over the span it reports the radial, along-track and cross-track position differences on the truth orbit frame and the clock difference; the orbit-only and combined SISRE from `SisreWeights`; and the range and range-rate errors of the receivers of a `ReceiverGrid` that see the satellite at or above an elevation mask, as largest magnitude and RMS in meters and meters per second, as code phase in chips for a chip rate and as Doppler in hertz for a carrier frequency (`LineOfSightErrorStats`; GPS L1 C/A by default). `PredictionQualityOptions` selects the orbit frame, the velocity half step, the SISRE weights, the clock datum, the grid, the mask and the signal. `ReceiverGrid::equal_area` places receivers on the WGS 84 ellipsoid in cells of equal area and `ReceiverGrid::from_ecef_m` takes a caller's positions. Under `TriadVelocity::EarthFixed` the orbit differences and the orbit-only SISRE are those of `broadcast_comparison::compare` and `orbit_scoring::score_orbit` bit for bit; so are the clock differences and the combined SISRE of a broadcast ephemeris against an SP3 product, with the clock datum of `score_orbit` (per constellation, from two satellites) and, where the satellites are of one constellation and two or more of them have a clock difference at the epoch, that of `compare`. For two SP3 products the clock differences carry each product's own relativistic term, which `score_orbit` adds to neither. The range rate is the time derivative of the RTKLIB `geodist` range, not the rate of RTKLIB `resdop`, whose Earth-rotation term has the opposite sign. A satellite a product states a position and no clock for is assessed on its orbit, without clock terms. A difference, rate or statistic no larger than the largest `f64` is returned whatever the size of the products it is formed from.
- `prediction_quality::prediction_continuity` reports the largest position, clock, range and range-rate differences between two predictions over the epochs of a span both have a state for (`PredictionContinuity`).
- `satellite_events` finds satellite maneuvers and clock jumps in a series of products and returns the event-free arcs between them. `sp3_orbit_events` reads SP3 maneuver flags, compares products at shared epochs (10 m bound), checks each position series by hold-out interpolation residual (1 m) and fits one orbit across each data gap (500 m RMS bound); each satellite timeline is bounded by its position records and maneuver-flagged epochs, omitting satellites with neither. An arc-fit event runs from the first fitted sample to the last. A product disagreement is dated from the last observed orbit of the product that predicted through it, or from the first shared epoch when that product holds none. A hold-out event spans two samples on each side of its residuals; the ten intervals at each end of a run, where the hold-out prediction extrapolates, are listed as untested (`UntestedReason::RunEnd`), and an event whose residuals reach them is extended to the end of the run. `sp3_clock_events` reads SP3 clock-event flags, bounds each timeline by its clock records and clock-event-flagged epochs (omitting satellites with neither), and runs `clock_series_jumps` over `ClockSample` values (`ClockSample::new`), a jump test on first differences against five times the series' own robust noise (NIST SP 1065 section 10.11, SciPy `median_abs_deviation(scale='normal')`), using overflow-safe scaling for extreme finite inputs and returning `SatelliteEventError::NumericOverflow` when a reported step or noise exceeds `f64::MAX`. `broadcast_events` reads broadcast health words as RTKLIB `satexclude` does, compares consecutive healthy data sets at one epoch for orbit steps (300 m) and clock steps (1 microsecond), leaves out isolated defective data sets (`UntestedReason::IsolatedDataSet`) even across outages, and marks a GPS or QZSS data set whose `toe` is off the hour as the first of an upload (IS-GPS-200 20.3.4.4, 20.3.4.5). GLONASS and SBAS broadcast records are not examined.
- `SatelliteEventReport` holds one `SatelliteTimeline` per satellite: `SatelliteEvent` values with the epochs that bracket the event, its `SatelliteEventKind` (`Maneuver`, `ClockJump`, `Outage`), its `EventEvidence` and `size()`, and the spans no test could examine (`UntestedInterval`). `SatelliteTimeline::clean_history_after_s` gives the event-free history after an event (zero while an event of another kind is still in progress), `event_free_arcs` the maximal arcs for a `FitTarget`, and `SatelliteEventReport::combine` validates caller-supplied timelines and events (`SatelliteEventError::InvalidTimeline`, `SatelliteEventError::InvalidEvent`) and joins reports in one time scale.
- `post_event_broadcast_seed` validates the event (`SatelliteEventError::InvalidEvent`) and returns the position, velocity, clock and clock drift of a satellite after it from the first clean healthy broadcast data set transmitted after the event and before the next broadcast event (skipping `UntestedReason::IsolatedDataSet` records), as RTKLIB `ephpos` forms them, with the post-event history the broadcast product holds (`PostEventSeed`).

## [4.5.1] - 2026-12-18

### Fixed

- Runtime integer powers, including zonal gravity, evaluate by repeated multiplication on every target; on Windows GNU they called the C library's `pow`, which changed orbit fits with zonal gravity by one or two units in the last place per term.

## [4.5.0] - 2026-12-17

### Added

- `ObservableEphemerisSource::velocity_selected_at_epoch_query` accepts a
  split transmission epoch for the record selected at reception.
- `IssueAwareBroadcast::record_velocity_at_epoch_query` accepts a split
  transmission epoch for the broadcast record selected at reception and,
  when supplied, by GPS IODE.
- `OrbitFitEstimator` and `OrbitFitOptions::estimator` select automatic recovery, normalized QR or trust-region estimation. `OrbitFitOptions::trust_region` selects the damped finite-difference fit and its integration settings.
- `sidereon inspect` prints `sbas_records`, `skipped_records` and `departures` for a RINEX NAV file. MCP `inspect_file` reports for a RINEX NAV file `records`, `glonass_records`, `sbas_records`, `satellite_count`, `systems`, `satellites`, `skipped_records`, `departures` and `coverage`, one entry per record family and time scale with `family`, `scale`, `origin`, `records`, and `first` and `last` as `week` and `tow_s` or as `j2000_s`. For an ANTEX file it reports `skipped_records`.
- `RinexSppAssemblySource::rinex_spp_receive_time_scale` names the time scale of the receive epochs RINEX assembly gives the solve: GPS time for `BroadcastEphemeris`, the product time scale for `Sp3`, and the ephemeris's scale for `RinexSppSource`, whatever its broadcast context. The default, `None`, keeps the observation file's own scale.
- `EphemerisSource::query_time_scale` names the time scale a source is queried in: the product time scale for `Sp3`, `PreciseEphemerisInterpolant` and `MmapPreciseEphemerisInterpolant` (GLONASS time, UTC + 3 h, for an SP3 `GLO` product), and GPS time for `BroadcastEphemeris` and the SSR- and SBAS-corrected sources. `RinexSppSource` returns its ephemeris's scale. `Sp3Selection`, `DeclaredScenarioSource` and `Ut1Tracked` return the scale of the source they hold. The default is `None`.
- `RinexSppError::UndefinedReceiveTime` reports a RINEX receive epoch with no label in GPS time or in the ephemeris time scale, with the epoch index and both scales: a UTC or `GLO` label before 1960 or one UTC skips, a GPS epoch with no UTC label, a label whose date does not exist where the two scales differ, or an epoch too far from J2000 to hold exactly.
- MCP `clean_track` accepts `initial_velocity_variance_m2_s2`, the variance in m²/s² of each component of the zero initial velocity (default 4). `initial_velocity_m2_s` remains an alias for the same variance.
- `astro::attitude::gnss::GnssAttitudeProvider`, `gnss_attitude_batch`, `gnss_attitude_batch_with_turn_timing` and `OrekitGnssAttitudeProvider::attitude_batch` evaluate GNSS attitude across multiple epochs on a trajectory while reusing solved geometric half-orbit boundaries, turn spans and post-zone meetings with bit-identical outputs to `gnss_attitude` and `gnss_attitude_with_turn_timing`.
- `sidereon --version` prints the command-line version and exits with status 0.

### Changed

- The default single-point solve uses RTKLIB demo5 `pntpos` (`75a2e562`) `estpos` iteration for every `EphemerisSource`. Broadcast ephemerides use `satposs` placement. Native RTKLIB placement validates all observations, including duplicates at any index, and considers the first 96 input rows for solving and reporting. Sources without native RTKLIB placement use their own clock and state at transmission. This includes the exact-epoch, policy, RINEX, RTCM and batch solves, broadcast fallback, SPP strategies and dependent Doppler, validation, fusion and PPP initialization results. Each iterate uses `ecef2pos` and `lsq` with the receiver clocks initialized to zero. Media corrections start on the second iterate. A robust solve starts from the `estpos` result and uses trust-region reweighting. GLONASS ionosphere correction uses the observation channels and rejects missing or invalid channels before the first least-squares update. With correction disabled and an unresolved navigation channel, the solve uses the observation channel when available and the uncorrected L1 variance otherwise.
  The default broadcast RINEX solve preserves the civil receive-time fraction for satellite placement.
  Sources without native RTKLIB placement include finite ephemeris variances above 90,000 m² in the observation weights. If an SBAS grid leaves too few rows after a receiver update, these sources can recover through the trust-region solve.
- Default single-point solves with native broadcast or precise placement apply RTKLIB `valsol`'s GDOP check to the last residual iterate, rejecting a single-clock GDOP of zero or above 30. For other sources, callers can set a GDOP ceiling through solution validation.
- Default single-point solutions report DOP using the angles and lines of sight before the final receiver update. Custom GDOP and PDOP limits use this geometry when validating those solutions.
- Without robust reweighting, including a robust budget of one solve, `fde_spp` with `BroadcastEphemeris` directly uses RTKLIB demo5 `estpos` and `raim_fde` for its full solve and leave-one-out search (public source wrappers around `BroadcastEphemeris` use the trust-region estimator). It validates all observations, including duplicates at any index, and considers the first 96 observations in input order for solving and reporting. Only satellites with a finite positive code count toward the six-observation search minimum or can spend the exclusion budget. Protected positions, clocks, residuals, variances, RAIM statistics and exclusions, and downstream results using them, can change. The search can recover when the initial position masks too many satellites or when the full fit loses rows after an update.
  Satellite placement and the Klobuchar model share the same fractional GPS receive epoch.
- For default single-point solutions, `raim_for_solution` under `RaimWeights::Solution` matches the last pre-update residuals by satellite ID, whitens them with the current variances and uses RTKLIB `valsol`'s reverse-order dot product.
- Single-epoch `solve_static` with `BroadcastEphemeris` and without measurement weights or robust reweighting applies the same GDOP check and returns the `estpos` solution and covariance over the position and reported clocks. This also affects static influence diagnostics that solve one such epoch.
- `BroadcastEphemeris::retain` applies the predicate to Galileo records held for broadcast placement and group-delay selection, including F/NAV messages.
- With `RinexSppSource::with_broadcast_context`, the default solve and `fde_spp` use RTKLIB demo5 `pntpos`'s precise placement (`EPHOPT_PREC`) for all eight SP3 time labels with default interpolation. This includes parsed `Sp3` and `Sp3Selection`, and for GPS-labelled products also `PreciseEphemerisInterpolant` and `MmapPreciseEphemerisInterpolant`. Receive time, broadcast time and the interpolation axis are GPST. UTC follows RTKLIB's `utc2gpst`. GAL, QZS and IRN labels are read as GPST as in RTKLIB. BDT, TAI and GLO nodes use their declared offsets to preserve the product's instants, a departure from RTKLIB's GPST reading. Receive conversion retains the input's binary fraction. Placement validates all observations and considers the first 96 input rows for solving and reporting. A missing precise clock uses the broadcast clock at the transmission epoch. Without robust reweighting, `fde_spp` places the epoch once and retains the original states and variances for each exclusion candidate.
  Precise placement uses the parsed product's current epoch axis, including edits that restore strict epoch ordering.
  RINEX observation time labels supply the GPST receive instant for precise placement. Standalone assembly of BDT observations also supplies the GPS second of day through source wrappers. Precise SPP and exclusion candidates use the placement epoch to age SBAS ionosphere grid variances. Robust reweighting keeps the placed precise states, including fallback clocks and their associated variance.
  Precise `fde_spp` without robust reweighting counts standalone zero-code rows toward the six-observation search minimum and includes them as leave-one-out candidates after both a failed full fit and a RAIM-detected fault, so they can be selected for exclusion.
- Newly written version 3 mapped stores for GPS-labelled SP3 with default interpolation use time-scale tag 12 and require a reader newer than 4.4.0. Earlier mapped stores remain readable. Rebuild them from their original GPS-labelled SP3 to enable precise placement, since their GPST tag records only the time scale.
- Geometric GNSS attitude evaluation avoids solving the preceding half orbit once the requested epoch is more than 1800 s past the current half orbit's start, so those GPS epochs now return their defined nominal attitude instead of `TrajectoryUnavailable` when the preceding half orbit is outside trajectory coverage. `GnssAttitudeProvider` and `gnss_attitude_batch` cache solved turn windows across epochs while preserving per-epoch orbit-shape validation (cutting full 24 h 30 s evaluations for GPS IIR, GPS IIF and GLONASS-M by 5x–6x during eclipse season and by more than 75x–100x outside it). Defined yaw angles, body axes, DYB axes, modes and turn starts are unchanged bit for bit, and error behaviour matches the uncached geometric path on trajectories satisfying the documented coverage contract.
- `solve_with_doppler_velocity` uses RTKLIB demo5 `estvel` at the SPP
  receiver position, with single-precision Doppler, a 1 Hz error model
  and the Earth rotation term in each range-rate residual. It uses the
  position fix's satellites and evaluates broadcast position and velocity
  from the same record at the split transmission epoch. Rows with zero
  Doppler, carrier frequency or satellite speed are skipped. Receiver
  velocity, speed, clock drift, unit-variance covariance, residuals and
  used satellites can change. The covariance includes Earth rotation
  feedback through the velocity updates. Loose GNSS/INS filters that use
  these estimates can return different positions, velocities and covariances.
- `solve_with_doppler_velocity` evaluates satellite velocity at the split
  transmission epoch for SP3, SSR and scenario sources. This can change the
  receiver velocity, speed, clock drift, covariance, residuals and used satellites.
- `solve_with_doppler_velocity` evaluates SBAS satellite velocity at the split
  transmission epoch. For GEO navigation it uses RTKLIB `seph2pos` position
  samples in the `ephpos` velocity difference. It uses the wrapped broadcast
  record's velocity when available. For position-only sources it divides by
  the actual sampling interval and uses a backward difference at the end of
  the selected record's coverage. When neither 1 ms difference is available,
  it uses a centered difference if positions are available half a second on
  each side. This can change receiver velocity, speed, clock drift, covariance,
  residuals and used satellites.
- Normalized QR fits use each sample's TDB for frame and force queries at observation epochs and retain split TT in drag partials. Dormand–Prince 8(5,3) can buffer the measurement pass by one second on either side when the force models need no frame or weather data there. A probe requiring those data outside the observed arc is taken inside it. This can change the seed, fitted values, uncertainties, residuals and reported UT1 departures at coverage limits.
- Source-localization seeds solve the timing equations and score roots relative to the exact sensor bounding-box midpoint. Seeds and the fits that start from them can change for layouts centred away from the coordinate origin.
- `source_dop`, `source_crlb`, and the final geometry diagnostics of `locate_source` and `locate_source_with` test rank after scaling each nonzero timing-design column to unit norm. A smallest singular value at or below `max(m, n) * f64::EPSILON * s_max` gives a geometry error, including some coplanar and constant-elevation layouts that previously gave finite bounds. Each sensor's bearing is evaluated independently, which can change finite timing bounds for sensors along the same direction. Fits whose designs pass only after column scaling can now report full-rank geometry and covariance.
- `locate_source` and `locate_source_with` report GDOP and condition number in the original parameter units when column scaling establishes full rank but the unscaled SVD loses precision in the smallest singular value.
- The TDOA rank test for `locate_source` and `locate_source_with` reconciles near-cancelling differences from the reference for exactly equal travel-time derivative components. Geometries whose rank depended on a subtraction residue now return `Geometry(Singular)`.
- Robust TDOA origin time and influence retain weights whose denominators overflow.
- `closed_form_initial_guess` and `chan_ho_initial_guess` retain the quadratic term for large layouts and use relative ToA timestamps where the epoch obscures the baseline. This can change source seeds and fits. `source_dop` and `source_crlb` recover finite bounds after normal matrix overflow. Two-dimensional `dop_from_design_rows` and `geometry_cofactor_from_design_rows` now reject dependent rows even if Cholesky gives positive pivots.
- Source range derivatives distinguish coincident sensors from nonzero ranges lost in a sum of squares. Timing rank uses SciPy's cutoff order. Robust TDOA times retain relative weights if every weight denominator overflows.
- `locate_source` and `locate_source_with` follow SciPy 1.18.0 `least_squares` with Jacobian scaling and netlib with contraction disabled, including the leave-one-out fits. Covariance uses SciPy's SVD product on the final loss-adjusted Jacobian. Position, origin time, residuals, covariance, geometry diagnostics, sensor influence, cost, optimality, evaluation counts and termination can change. TDOA origin times use NumPy's summation order, including the closed-form seed. Huber and soft L1 weights use SciPy's inverse half power in both the TDOA time estimate and the influence records.
- Multi-epoch `solve_static` takes GDOP from the SVD of the unweighted design. Weak but observable directions can now give a finite GDOP when the normal equations lost rank. `rotate_covariance_ecef_to_enu_m2` retries an overflowing rotation with a scaled input and returns an error when the ENU result is out of range.
- The QR norm follows netlib when a column mixes ordinary and very small entries. Stacked settling and QR-based DOP and covariance can change in their low bits.
- `PcMethod::FosterNumerical` integrates the conditional Gaussian when a polar grid cell can span more than one minor-axis deviation, a deviation is at or below the grid's numerical floor, or the grid estimates a probability above one. The conditional calculation takes the relative position in kilometres before converting the rotated miss and radius to metres, preserving tangencies sensitive to unit conversion.
- When `PcMethod::Alfano2005` reaches the dispersion-dependent order cap, it resolves narrow transitions at the disk edge along either principal axis, including when the mean lies on an oblique part of the edge. It preserves the distance to the edge even when the Gaussian varies over less than one ulp of the miss components, and uses its longer integration window to retain representable tail probabilities when the shorter window underflows. The correction can change TCA collision probabilities and which near-tangent pairs meet a catalog screening probability threshold.
- For all three collision probability methods, a combined covariance with no extent in the encounter plane gives two zero deviations. The probability is 1 when the encounter-frame miss distance is at most the hard-body radius and 0 otherwise. When squaring the transverse separation underflows, the solver compares the separation and radius in metres. If the plane projection loses a deviation near zero plane covariance, the solver recovers the transverse spread and principal axes from the input covariances. Scaling the recovered covariance preserves deviations whose variances are too small to represent in square metres.
- With `RinexSppOptions::satellites` set, `spp_inputs_from_rtcm_msm` assembles observations only of the listed satellites and skips epochs left without any. An epoch whose Galileo satellites are all excluded no longer returns `RinexSppError::MissingGalileoNequickCoefficients`. Retained pseudoranges are unchanged, and each epoch keeps its index in stream order.
- `CatalogScreeningOptions::default()` selects `PcMethod::Alfano2005` in place of `PcMethod::FosterEqualArea`, so state-vector catalog screening probabilities follow Orekit 13.1.10's `Alfano2005` on its `ShortTermEncounter2DDefinition`, bit for bit. A probability threshold can therefore change which pairs are retained. Both Foster methods remain available explicitly.
- `encounter_frame` takes its axes, relative state and miss distance from Orekit 13.1.10's `DefaultEncounterLOF` rotation, and `encounter_plane_covariance` projects with Hipparchus 4.0.3's matrix products. Frame eligibility uses the norm of the relative velocity computed directly in km/s, with a minimum of 1e-12 km/s. If converting the input velocities to m/s erases an eligible difference, the frame uses the km/s difference for its direction and computes its norm with overflow protection. Before projection, `collision_probability` compares the diagonal entries and principal minors of the exact covariance sum in km² against the existing tolerances. The projection combines the two covariances in the primary's TNW frame when that frame is defined, rotates them into the encounter frame, and takes the principal deviations and rotated miss from Hipparchus' symmetric eigensolver and Orekit's rotation angle, so the probabilities of all three methods change. Where rounding leaves one diagonal entry of a singular plane covariance below zero, which makes Orekit's angle NaN, the angle takes the sign of the off-diagonal entry. When conversion to metres or rotation would overflow, the relative state is computed at a reduced scale and the reported distances and speed are restored in kilometres and kilometres per second. If the combined covariance overflows in m², both covariances and Orekit's off-diagonal zero threshold are divided by 2^32 before projection and the principal deviations are scaled back by 2^16. In a head-on encounter with a separation of 1e306 km along the relative velocity and a cross-track offset of 0.01 km, the rotation transfers about 3e-16 of the separation into the miss distance, giving zero collision probability for a 20 m radius and unit isotropic covariances in km². `PcMethod::Alfano2005` uses Orekit's radius- and dispersion-dependent Simpson order with Hipparchus' `erf` in place of a fixed 200-interval rule. Where Hipparchus' minor variance is zero, negative or not finite, the minor variance is the smaller diagonal entry of an axis-aligned plane covariance, and otherwise the covariance's determinant divided by its major variance, or zero where that is negative. Where the minor deviation is zero, the result is the disk integral of the line. Where Orekit's Simpson order reaches its cap of 100000 because of the minor deviation (5R/σ ≥ 100000), which leaves its step coarser than a tenth of that deviation, or where its result lies outside [0, 1], the result is the disk integral of the conditional Gaussian. TCA collision probabilities, including those using the default position covariance or propagated covariances, change with them. Reported encounter-plane deviations remain in descending order in kilometres.
- The IONEX slant delay is served on carriers below about 1.2e-145 Hz, where the squared frequency ratio RTKLIB `rescode` carries the L1 delay with, `SQR(FREQL1/freq)`, leaves the binary64 range and RTKLIB's delay is infinite, or NaN for a zero L1 delay. A zero delay keeps its sign. Any other delay takes RTKLIB's three roundings with an unbounded exponent range and is restored to binary64: one TECU at the zenith at 1e-145 Hz gives about 4.03e307 m. A delay outside the binary64 range still returns `Error::InvalidInput`. This changes `ionex_slant_delay`, `ionex_slant_delay_with_policy`, `ionex_slant_delays`, `ionex_slant_delay_results` and `Ionex::slant_delays_batch`, `slant_delays_batch_vec` and `slant_delays_batch_results`, which returned `Error::InvalidInput` (`ionosphere_delay_m not finite`) on those carriers, and their dependents: the IONEX ionosphere term of the observable media corrections (`ObservableIonosphereCorrection::Ionex` and `IonexWithPolicy`) in `observable_media_corrections`, `predict_with_media`, `predict_batch_with_media`, `predict_batch_with_media_parallel`, `predict_ranges_with_media` and the emission-media batches, the scenario ionosphere term and `IonexSelection::slant_delay`. On L1, L2 and L5 the delays are those RTKLIB `rescode` gives each L1 delay, and keep their bits.
- `klobuchar`, `klobuchar_native` and `ionosphere_delay` with `IonoModel::Klobuchar` carry a finite L1 delay to the carrier with the same scaling. Where RTKLIB's ratio and its square are finite and its product rounds past the largest finite binary64 value, RTKLIB's delay is infinite and these now return `Error::InvalidInput` (`ionosphere_delay_m not finite`). They rounded the exact product once instead, which gives finite delays within a few units in the last place of `f64::MAX`: `f64::MAX` m for the L1 delay `0x1.b0135391bd90bp+2` m at 3.053011253560688e-145 Hz. The broadcast Klobuchar term of the observable media corrections (`ObservableIonosphereCorrection::Broadcast(IonoModel::Klobuchar(..))`) changes the same way. The zero delay at the horizon and below the height cutoff stays zero on every carrier.
- Where the satellite-arc selection below now serves a query beside a short run, `Sp3`, `PreciseEphemerisInterpolant` and `MmapPreciseEphemerisInterpolant` return a position and clock where 4.4.0 returned `InsufficientPreciseNodes`, and `EphemerisSource::ephemeris_variance_m2` and `ephemeris_variance_at_epoch_query` return RTKLIB `peph2pos`'s nonzero variance over the eleven selected nodes where they returned zero. The clock still brackets the satellite's own records, clock-only records included, independently of the selected nodes: at the midpoint of a two-spacing gap it holds the later record's clock. `InterpolationNodes::selected_nodes` reports the selected nodes for those queries, so `MergeContinuityReport::verdict_for_window`, `MergeContinuityReport::violations_influencing`, `MergeReport::continuity_verdict_for_window` and the splices they report can count findings on those nodes. `check_continuity` evaluates such hold-out queries where it skipped them, which changes `residuals_checked` and `residuals_skipped` and can add `HoldOutResidual` findings, their node epochs and the `ContinuityReport` verdicts that read them. Observables, single-point, static and DGNSS solutions using these sources can include a satellite at those epochs, weighted by the new variance. Velocity and the relativistic clock term still need the position 1 ms later, which is refused when it falls more than one spacing past the complete run.
- Both `TcaFinderOptions` fields now default to zero, selecting Skyfield 1.54's TEME range minima. This changes candidate times, miss distances and relative states in `find_tca_candidates*`, the encounters and collision probabilities in `find_tca_conjunctions*`, and the hits and collision probabilities in `screen_tca_*`. The Skyfield path excludes one-sided boundary minima and keeps Skyfield minima within the combined TT bounds whose emitted dates are in the caller's closed UTC window, comparing the exact sums of the split UTC dates. On the Skyfield path, `tca_seconds_since_window_start` is the elapsed time between split TT dates and includes any positive UTC leap second crossed. Skyfield compares minima with the window start as one binary64 TT date, so a minimum at the window start can report slightly negative elapsed seconds. A propagation failure at either endpoint or at the first failed grid or refinement sample inside the window returns the propagation error. If the first failed sample lies outside the caller's window, or if both ends of a positive window span give the same binary64 TT date, the affected pair uses the 4.3.0 fixed-step scan at 60 s and 0.001 s within the caller's window. Setting either option to a positive value also selects that scan, with a zero step using 60 s and a zero tolerance using 0.001 s. The fixed-step scan counts one-sided boundary minima, which can change the candidates and screening hits. A default search spanning more than 1,000,000 grid steps, about 8.8 years for an ISS-like pair, returns `TcaError::EventFinder` with `EventFinderError::InvalidInput` for `step_seconds`.
- State-only precise orbit fits default to Orekit 13.1.10's `BatchLSEstimator` arithmetic with six Cartesian drivers, normalized Gauss–Newton QR and Dormand–Prince 8(5,3). Regular position arcs use a nine-point initial velocity estimate when no seed or velocity is supplied. Backward propagation for a Herrick–Gibbs seed uses the same integration method as the normalized QR fit. Successful QR fits can change the state, iteration count, covariance, geometry diagnostics, seed and fit RMS, and residual ledger. Arcs with frame, UT1 or weather coverage limited to the observations can now return the normalized QR result. If QR returns an error, the fit returns the trust-region result, including any error. Trust region uses the 4.3.0 solver with the current force model and defaults to Dormand–Prince 5(4). An explicit integration method uses the current propagation and observation arithmetic. A non-default `linear_solve`, `gtol`, `ftol` or `xtol` selects trust region directly.
- `dgnss::solve_position` places each base code as RTKLIB `satposs` places it, as it already placed the rover's codes: two `timeadd` steps subtract the flight time `P / c` and then the placement clock from the receive epoch's binary64 fraction, each carrying into the whole seconds. It subtracted both exactly and rounded once, so a base placement-clock or state query could differ from RTKLIB's by up to about 2e-16 s, in the last bits of the fraction. Where the source's clock or state differs between those epochs, as broadcast, SBAS, SSR or scalar-epoch states can near a reference epoch, zero crossing or binary64 epoch midpoint, the base corrections change, and with them the DGNSS position, receiver clocks, residuals, covariance, and baseline vector and length. The code mode of `solve_static_reference_station_rinex` with one matched epoch, which `solve_position` solves, changes with it. A base code whose placement leaves signed 64-bit whole seconds, before or after the placement clock, now gets no correction, as the rover's row is rejected there; exact subtraction placed it.
- With two or more matched code epochs, the code mode of `solve_static_reference_station_rinex` forms each epoch's base corrections as `dgnss::solve_position` forms them for one epoch: each base code is placed by RTKLIB `satposs`'s two `timeadd` steps through `EphemerisSource`, and the rover's `pseudorange_code` decides whether the single-frequency group delay is removed. It used `dgnss::pseudorange_corrections`, which subtracts in binary64 seconds and always removes the group delay. Together with the raw-code rover placement below, this changes the code-mode station coordinate, geodetic coordinates, per-epoch clocks, residuals, covariance in ECEF and ENU, baseline vector and length, and the per-epoch residual RMS diagnostics. On a designed two-epoch arc whose base codes carry a 1 µs receiver clock, raw against corrected-code placement alone moves the stacked coordinate by about 1.2 mm in the SciPy fits. The station result falls back to the code solution only when it succeeds, so the selected mode changes only where the code mode now succeeds or fails differently; the repository's arcs select the same mode.
- `TimeScales::from_utc_with_tables`, `TimeScales::from_utc_validated_with_tables` and `TimeScales::from_scale_with_tables` end the 23:59 minute of a UTC day at 60 s plus the caller's table's step in TAI-UTC at the next midnight, and every other minute at 60 s, without applying the embedded table's limits first, admitting inserted UTC seconds and rejecting deleted seconds on the day whose table entry governs them. A label the caller's table does not cover returns `CoverageError::InvalidInput` with field `leap_seconds` and `TimeScaleInputErrorKind::OutOfRange` before its minute is checked, including before tables starting at MJD <= 0 and with `TimeTables::embedded()` for labels UTC skipped in 1961 or 1968 (which returned `InvalidCivilTime`). Converting TAI through a supplied leap table resolves insertions, deletions and the start of UTC coverage at their TAI boundaries, including those on the preceding TAI day, keeps a continuous-scale instant just below the start of a positive step at 23:59:60.0 when rounding reaches the next UTC midnight and the step widens 23:59 past 60 s, and carries an instant just below the end of a positive or negative step onto the following UTC midnight. TT retains fractional offsets in the split date, including at the end of a subsecond insertion. An overflowing leap-table step or non-increasing TT table row returns `CoverageError::InvalidInput` with `TimeScaleInputErrorKind::OutOfRange`.
- `TimeScales::from_scale` and `TimeScales::from_scale_with_tables` carry a GLONASST label's minute and second unchanged to the UTC label three hours earlier, admitting leap labels at 02:59 on the shifted day (up to 61 s after a leap second, up to 60.005 s on 1961-01-01, and up to ERFA 2.0.1 `eraDtf2d`'s minute end on the other pre-1972 days) and rejecting misplaced 23:59 leap labels and skipped seconds (including labels up to about a picosecond after 59.9 s on 1968-02-01, while accepting labels up to about a picosecond before 59.95 s on 1961-08-01). Bias epochs follow the same shifted leap rules. Preserving fractional seconds during the three-hour shift can change TT, UT1 and derived positions: `2026-05-13 03:00:00.02` GLONASST now gives the `tt_fraction` and `tdb_fraction` of `2026-05-13 00:00:00.02` UTC as Skyfield 1.54 gives them (one unit in the last place earlier), and for `2000-01-01 03:00:00.001` GLONASST the TT fraction changes from `0x3fe00615efb4ff69` to `0x3fe00615efb4ff68`. Frame transforms, orbit-determination epochs and reduced-orbit fits and evaluations with GLONASST epochs use the shifted instant and include the insertion in elapsed TT. A GLONASST label on 0000-01-01 before 03:00 names a UTC label on -0001-12-31 (MJD -678942); `TimeScales::from_scale` returned `CoverageError::InvalidInput` with field `civil datetime` and `TimeScaleInputErrorKind::InvalidCivilDate` for it, and now returns field `leap_seconds` with `TimeScaleInputErrorKind::OutOfRange`, as for every other label before 1960-01-01 03:00 GLONASST (with seconds at or past 60 s on the embedded path still returning `InvalidCivilTime`). `TimeScales::from_scale_with_tables` checks that shifted UTC label against the caller's tables, resolving it when they cover MJD -678942 (including any leap step at MJD -678941 and `InvalidCivilTime` for out-of-minute seconds on a covered day) and returning `leap_seconds` `OutOfRange` when they do not.
- UTC bias queries admit fractional leap labels and reject labels inside a deletion. Bias validity and slopes count inserted seconds, including at interval midpoints. ECEF and inertial orbit fits retain inserted seconds in TT and TDB. Precise orbit fitting includes the 1960 TAI−UTC offset for ordinary and inserted labels. ECEF residual ledgers use the civil epoch label, and the ECEF fit distinguishes the last ordinary UTC tick from the following midnight.
- Civil Julian dates, seconds of day, and seasonal corrections project leap labels onto continuous civil days. Bias leap splits preserve residual days, with a one-day residual for 23:59:60 UTC and an anchor immediately after the insertion boundary for fractional UTC and GLONASST leap labels. IONEX UTC map queries return `InsertedLeapSecond` for those labels.
- RINEX clock lookup from a civil label or either of its clock and bias instants uses the same elapsed time through an insertion, including historical fractional insertions. A lookup at the last ordinary UTC tick uses the time before the insertion. Lenient output chooses the nearest microsecond and carries a UTC leap label to midnight when that microsecond reaches the end of a fractional insertion.
- `visible` returns an invalid-input error for a nonfinite reception epoch even when the satellite selection is empty or fully filtered. `tropo_zwd_delay_xyz` returns the slant delay for nonzero finite sightlines whose unscaled range calculation fails.
- Post-fit residual diagnostics return finite representable weighted statistics and an invalid-residual error for an unrepresentable weighted sum. Receiver validation uses recovered RMS and radius values for its plausibility limits. The elevation variance, sigma and weight functions retain representable entries at tiny nonzero elevations. `weight_vector` omits a satellite if the reciprocal of its finite variance overflows. Its sigma remains available.
- Extreme dual-frequency pairs can produce finite ionosphere-free coefficients and noise amplification. Scalar combinations, pseudorange batches, carrier smoothing and Melbourne–Wübbena lane outputs retain representable results when intermediate products overflow or underflow. Cycle combinations report an invalid observation when the requested result exceeds binary64 range. Slip detection can return a finite geometry-free difference even when neither phase fits in metres.
- `phase_meters` can return a finite carrier phase when the wavelength overflows.
- Cycle combinations retain a subnormal phase before amplification. Slip detection uses representable wide-lane differences across metre overflow, and both Hatch smoothers retain finite results when the propagated code exceeds range before weighting. Residual diagnostics and pseudorange variances check the complete sum near the upper limit. The C/N0 term can raise a tiny variance to the first positive subnormal, retaining its sigma.
- Extreme DUT1 and polar-motion samples can produce finite UT1 dates and rotations on covered intervals. Outside a supplied table, strict conversion reports the coverage error and permissive conversion retains representable extrapolations. Extreme polar-motion inputs can change the recovered angles and terrestrial rotation near a zero crossing.
- Matrix-vector products and terrestrial epoch updates return finite results after cancellation. If both the epoch difference and an updated Helmert parameter exceed binary64 range, `HelmertTransform::parameters_at` reports `InvalidInput` for `epoch_delta_years`. TEME/GCRS state transforms retain representable velocities across astronomical-unit conversion overflow. GCRF/ITRF state transforms report final velocity overflow and can recover finite inverse velocities after addition of the transport term.
- `EarthOrientation::from_instant`, `from_instant_with_polar_motion` and `from_instant_with_validity` accept integer-nanosecond instants in their tagged scales. An instant outside the calendar range returns a typed input error even when its scalar seconds reach a midnight boundary. An ordinary UTC split can use a negative residual before a midnight that ends in an insertion. Earth orientation distinguishes the final ordinary tick, the inserted second and the following midnight in UTC and GLONASST.
- Polar-motion series return invalid-input errors for nonfinite sample coordinates or epochs before checking epoch order.
- `TimeScales::from_utc_with_tables`, `from_utc_validated_with_tables` and `from_scale_with_tables` can return finite UT1 dates at and between extreme DUT1 rows. `Iau2006Rotation::from_utc` can return a finite rotation for extreme DUT1 and polar-motion samples on covered intervals. Outside a supplied table, strict conversion returns `CoverageError::OutsideCoverage` before evaluating delta-T, and permissive conversion retains representable extrapolations. If Skyfield's long-term delta-T splice overflows, exact arithmetic evaluates the selected segment. UT1 dates can remain finite when delta-T fits in days but exceeds binary64 in seconds. Extreme polar-motion inputs can change the recovered angles and terrestrial rotation near a zero crossing. In 4.4.0 an overflowing epoch span gave the earlier sample's coordinates, or `InvalidInput` if the offset from its epoch also overflowed.
- `sidereon inspect` on a RINEX NAV file prints `sbas_records`, `skipped_records` and `departures` after `glonass_records` and `satellite_count`, which now count SBAS satellites, and lists SBAS satellites and systems. `records` and `glonass_records` keep their meanings. Its `span` gives one entry per family and time scale in place of `native_week_s` and `glonass_j2000_s`: Keplerian `toe` as `week:tow` per `toe` scale (`GPST toe 2213:295200.000 to 2213:302400.000 week:tow from 1980-01-06`, `BDT toe ... week:tow from 2006-01-01`) with the week moved to within half a week of `toc`, GLONASS `toe` as `GLONASS UTC toe ... j2000_s` and SBAS `t0` as `SBAS GPST t0 ... j2000_s`.
- `sbas_protection_levels` evaluates the weighted least-squares gain, its ENU projection, the projected range covariance and the horizontal major axis as NumPy 2.5.5 and SciPy 1.18.0 do on netlib BLAS and LAPACK 3.12.1: `numpy.linalg.solve` (DGESV) of the weighted normal matrix `(G^T W) G` for `G^T W`, the DGEMM order of `R S[:3]` and `(E diag(sigma^2)) E^T`, and DSYEVD on the horizontal block of that covariance. It no longer shares the Cholesky gain of ARAIM, and the horizontal block takes the projected east and north variances rather than the squares of the reported sigmas. All seven `SbasProtection` fields (`hpl_m`, `vpl_m`, `d_major_m`, `sigma_u_m`, `d_east_m`, `d_north_m` and `d_en_m2`) can change in their low bits, by up to 97 units in the last place in the reference geometries. ARAIM and DOP results are unchanged.
- For two or more epochs, `solve_static` uses SciPy's dense trust-region reflective iteration with netlib built without contraction for the shared position and epoch-local clocks, including Huber reweighting. The selection settles on the weighted lines of sight with SciPy's `lstsq` through 25 parameters and its explicit thin SVD for larger designs. Position, geodetic coordinates, clock biases, residuals, weights, covariance, geometry, influence, iteration counts and convergence can change, including which satellites pass the elevation mask. The code solution and baseline in `solve_static_reference_station_rinex` inherit these changes.
- The default trust-region stage of SPP, including `fde_spp` and single-epoch `solve_static`, follows SciPy 1.18.0 on netlib built with contraction disabled, multiplying and adding separately. The `solve_static` covariance, the multi-epoch GDOP and the multi-epoch selection settle use the same arithmetic. Positions, clock biases, residuals, variances, covariance, GDOP, RAIM statistics and iteration counts can change in their low bits. The reported `worst_sat` can change where weighted residuals nearly tie, and robust solves can take a different number of outer iterations. `solve_with_doppler_velocity` evaluates velocity at the changed position, and loose GNSS/INS filters that use these fixes inherit the changes.
- `sidereon-scoreboard` rejects `--stdout-only` with `--output` or `--history`, and `--publication-status` with any scoring option (`--output`, `--history`, `--date`, `--lookback-days` or `--stdout-only`), including one given its default value. Each such combination returns `ScoreboardError::InvalidArgument` in any argument order, before any fetch or file write. The help lists scoring with report files, scoring to standard output only and publication status as separate forms.
- `sidereon-scoreboard --publication-status` prints the `next_observed` and `next_predicted` coverage as half-open UTC intervals, for example `next_observed: [2026-08-03T06:00:00Z, 2026-08-04T06:00:00Z)`, in place of `FROM through UNTIL`. Its other lines are unchanged.
- `geodetic_from_ecef_proj` returns a longitude of +0.0, as PROJ 9.3.0 does, where it returned -0.0: for ECEF positions with y = -0.0 and x = +0.0 or x > 0. `AraimGeometry::from_receiver_solution` without a solution geodetic, `metrics_from_kinematic_solution` and `FrameRecipe::CanonicalWgs84` take the receiver longitude from it.
- RINEX single-point assembly changes its default receive times where the observation file's time system differs from GPS time or from the product's. `spp_inputs_from_rinex_obs` and the entry points built on it (`solve_spp_from_rinex_obs`, `solve_spp_from_rinex_obs_exact`, `solve_spp_from_rinex_obs_exact_with_policy` and the code solutions of `solve_static_reference_station_rinex`) take `SolveInputs::t_rx_second_of_day_s`, `day_of_year` and the broadcast ionosphere coefficients at the GPS receive epoch for an observation file in UTC, `GLO`, BeiDou time or TAI, or one whose `ObsHeader::time_of_first_obs` a caller sets to TT, TDB, TCG or TCB. The clock and seasonal model arguments retain RTKLIB split-second arithmetic for BeiDou, TAI and TT labels and for UTC and GLONASS labels with nonnegative GPS - UTC offsets. Earlier UTC and GLONASS labels take those arguments from the ERFA-based GPS receive epoch. For example, 1979-01-01 00:00:00 UTC uses 1978-12-31 23:59:59 GPS for both model arguments and broadcast queries. `t_rx_j2000_s` is GPS time for `BroadcastEphemeris`, the SP3 product's own time for `Sp3` and `RinexSppSource`, and the observation's own scale for a source that declares none. A UTC observation at 2017-01-01 00:00:00 now assembles at 00:00:18 GPS time, as does a BeiDou observation at 00:00:04. The `23:59:60` UTC label of 2016-12-31 assembles at 2017-01-01 00:00:17 GPS time, where its second of day and day of year were held at the end of 2016. The `23:59:60.5` UTC label of 1981-06-30, when UTC and GPS time agreed, assembles at 1981-07-01 00:00:00.5 GPS time in the same way. A GPS-time observation solved with a UTC, BeiDou or GLO SP3 product, directly or through `RinexSppSource`, queries the product at the product's label of the instant. So does a GPS-time observation solved with a precise interpolant in TT, TDB, TCG or TCB, where assembly previously used the observation label: TT is GPS time plus 51.184 s, TDB adds `tdb_minus_tt_seconds` at that TT, and TCG and TCB run at the IAU rates from TT and TDB as ERFA `eraTttcg` and `eraTdbtcb` apply them. An observation label in TCG or TCB is carried to TT or TDB by the inverse relations, as ERFA `eraTcgtt` and `eraTcbtdb` apply them, a TDB label to the TT whose TDB it is, and TT to GPS time 51.184 s earlier; the TT label 2020-06-25 00:00:51.184 assembles at 00:00:00 GPS time. A selection from `select_sp3` and a `DeclaredScenarioSource` give the same queries as the product they hold. The Klobuchar and NeQuick-G delays and variances, the Saastamoinen-Niell troposphere delay and its seasonal argument, and satellite states and clocks can change. This can change positions, clocks, residuals, covariances, DOPs and the set of used satellites. `RinexSppEpochInputs::exact_solve_inputs` gives the converted exact label where the conversion moves the label by whole seconds. Where it does not, which is every conversion between TT, TDB, TCG or TCB and another time scale, it returns `None` where 4.4.0 returned the observation label, so a caller that maps `None` to an error now fails such an epoch; `solve_spp_from_rinex_obs_exact` and `solve_spp_from_rinex_obs_exact_with_policy` carry these labels exactly and solve them. `RinexSppEpochInputs::epoch` and `RinexSppEpochSolution::epoch` keep the label as the file states it. The CLI `solve` command, the MCP `solve_rinex` tool and TUI replay change their solutions and replay clock for such files the same way, and report the file's own labels. A header built with GLONASS time uses UTC plus three hours. GPS, Galileo and QZSS labels, including the GPS default when no time system is given, keep their bits with GPS-aligned products.
- `smooth_code` and `smooth_iono_free_code` evaluate each Hatch update as Orekit 13.1.10's `HatchFilter` does, `(P + (n - 1) (S + (L - L_prev))) / n` with one division of the combined numerator. The smoothed code `p_smooth_m` of both can change in its last bits. Under a constant L1 phase, codes of 5, 5 and 2 m now give 4 m at window three where they gave the next binary64 value below it.
- MCP `serve-mcp --profile gnss` no longer lists the `PassPredictionOptions` node in `capability/map`; `--profile astro` lists it. In the `gnss` and `astro` profiles, `capability/describe`, `capability/invoke` and the `graph_entry` of a failed invocation report a tool or graph edge outside the profile as an unknown function path, as `tools/call` and `tools/list` already did.
- The MCP `clean_track` input schema requires at least one point, documents strictly increasing `t_s`, gives the units and defaults of the variance inputs, and excludes supplying both initial velocity variance keys.
- The `sidereon tui` live modes, `--tcp` and `--ntrip`, place each MSM epoch where RTKLIB demo5 `decode_msm_head` places it, with its double arithmetic, from the latest epoch placed of any system. The civil second supplied to the solver is the whole second plus the fraction RTKLIB keeps after its double arithmetic, which lies within 2^-34 s (about 6e-11 s) of the stated milliseconds. The on-screen live timestamp shows three fraction digits. The largest differences arise in a time of week moved forward across the start of a week, in BeiDou epochs in the first 14 s of a GPS week, and in GLONASS epochs. The civil labels and receive times of live epochs change, and so do the broadcast corrections and ionosphere coefficients selected for them. GLONASS C1C observations are now assembled and solved when the navigation file has GLONASS records. The fixes, error bounds, satellite rows and convergence the monitor shows change with them.
- CLI epoch strings print the civil second with two integer digits and at least three fraction digits, adding digits until the text reads back as the parsed second. This covers `solve` epoch and error times in text and JSON, MCP `solve_rinex`, `inspect` observation spans and `tui` replay, in the epoch’s own time scale. A second of 1.0001 s prints as `01.0001`.
- `metrics` labels its H, V and S rows with decimal text that reads back as the requested probability. The default labels are `H(0.95)`, `V(0.95)` and `S(0.95)`.
- The validation scoreboard (`sidereon-scoreboard`) resolves SP3 candidates by product date across archives. Dates run newest first within the lookback window and the GPS week 2238 filename cutoff. On each date it tries the BKG IGS, ESA and GFZ ISDC daily rapid products in that order, then the ultra-rapid issues from the latest issue time to the earliest, with equal issue times in BKG IGS, ESA, GFZ ISDC order, before moving to the previous date. It previously tried every BKG IGS date before any ESA date, and every ESA date before any GFZ ISDC date. The default run can therefore score a newer product from another archive, and `ProductResolution::attempted` and the report's `attempted_candidates` list a different sequence of attempts, with the statuses and errors aligned to it.
- In SP3 products that carry velocities, the validation scoreboard fits each satellite that has no velocity record with the position-sample fitter, as it does for products without velocities. A satellite with a velocity at every position epoch still uses the state-sample fitter, and one with velocities at only some of its position epochs is still skipped as `partial_velocity_samples`. Mixed products therefore gain fit rows for their position-only satellites, which can change the top and bottom rankings and the per-constellation fit count, skip count, median 3D RMS and worst 3D RMS. Such a report also carries the note that position-only rows used the position-sample fitter.
- `solve_static_reference_station_rinex` gives a carrier coordinate the geodetic latitude and longitude in radians that Skyfield 1.54 `wgs84.geographic_position_of` reports, without a conversion through degrees, and rotates the carrier covariance into ENU at that latitude and longitude as RTKLIB demo5 `covenu` does. The `geodetic` and `covariance.position_enu_m2` fields of `StaticReferenceCarrierSolution`, and of the station solution when it reports a carrier baseline, can change in their low bits. Per-epoch code, phase and combined residual RMS in the carrier and multi-epoch code-DGNSS diagnostics follow NumPy's `sqrt(mean(square(r)))`, summing the squares pairwise; an RMS over eight or more residuals can change in its low bits.
- `sidereon tui --ntrip https://host/` connects on port 443 when the URL gives no port, in place of 2101, and over TLS 1.2 or 1.3 in place of plain TCP, on the first connection and on every reconnect. The caster certificate must chain to the Mozilla root set built into the binary and be valid for the URL host. A failed handshake, including an untrusted certificate or a name mismatch, is a connection failure: the NTRIP request is not sent and plain TCP is not tried. An explicit port, 2101 included, is kept, and `http://` URLs and bare hosts stay plain TCP on port 2101 unless a port is given. Before connecting, `--ntrip` refuses other schemes, a missing host, port 0 and a URL with a path, query, fragment or user information, and `--tcp` refuses URLs.
- `sidereon tui --ntrip` and `--tcp` read an IPv6 address only in brackets. 4.4.0 split an unbracketed value such as `2001:db8::5:5000` or `fe80::1%eth0:5000` at its last `:` into address and port; both options now refuse it before connecting, as they refuse a signed port such as `+5000`, which 4.4.0 read as 5000. A bracketed address may carry a zone, by interface index or name, as `[fe80::1%2]:5000` or `[fe80::1%eth0]:5000`. The zone sets the scope of the address for the connection and is left out of the NTRIP `Host` header and the TLS server name.
- In NTRIP mode with `--gga-lat` and `--gga-lon`, `sidereon tui` sends its first GGA sentence when the caster accepts the stream, where 4.4.0 waited for the first solved epoch. Without them the first sentence still follows the first solved epoch. After a reconnect the latest epoch, if it solved, is sent with the current UTC time of day as soon as the caster accepts the new stream, where 4.4.0 sent nothing before an epoch solved on the new connection. Sentences repeat every 10 seconds of monotonic time on a connection, starting again at each reconnect. In 4.4.0 pacing used the connection's age without restarting at a reconnect, and idle reads sent nothing. Each connection now also starts a new NTRIP response parse, and reconnect delays use the monotonic clock. A sentence for `--gga-lat` and `--gga-lon` without a solved epoch, or after an epoch that failed to solve, carries the fixed coordinates with height 0 m, fix quality 1, 10 satellites and HDOP 1.0 as placeholders. With a solved epoch the sentence carries the solve's ellipsoidal height, the number of satellites it used (at most 99) and its horizontal DOP, or HDOP 1.0 when the solve has no DOP, and fix quality 1. Without a fixed position the solved latitude and longitude are converted as `rad * 180 / pi`, which can change the last digit of the minutes. Without a fixed position nothing is sent while the latest epoch has failed to solve.
- `sidereon` command-line usage errors exit with status 2, as the documented exit contract requires, where they exited with status 1: `tui` with both `--ntrip` and `--tcp` or both `--nav` and `--ntrip-nav`, live mode without a navigation file, `--ntrip` without `--mount` or with an empty or malformed one (including a bare `/` or, after a single leading `/`, ASCII control bytes, whitespace, `/` or `?`), active NTRIP credentials whose username contains `:` or whose username or password contains CR or LF, replay without `--obs` or `--nav`, an invalid `--ntrip` or `--tcp` address (including unsupported schemes, URLs with a path, query, fragment or user information, URLs given to `--tcp`, unbracketed IPv6 addresses, invalid zones, and zero, signed or non-numeric ports), a `--speed` that is not finite and positive, an unknown `serve-mcp --profile`, a `metrics --enu-cov` that is not nine comma-separated numbers, a `metrics --probability` that is not at least 0 and less than 1, an `inspect --window` that does not give exactly one FROM THROUGH pair, such as a repeated `--window`, an `inspect --window` whose endpoints are not finite or whose start follows its end, and `--window` on a recognized file that is not SP3. The `tui`, `serve-mcp` and `metrics` errors are reported with a diagnostic naming the offending or missing flag (without repeating user information from a refused `--ntrip` URL or NTRIP credentials), before any file, socket, terminal or stdio service is opened, including under `--paused`, so an invalid `--probability` is reported ahead of a `--json-file` that cannot be read and space-separated hyphenated values (including leading-dot negative floats and signed non-finite literals `-inf` and `-nan`) for `--enu-cov`, `--probability`, `--speed`, `--gga-lat` and `--gga-lon` name the offending flag. A repeated `--window` and invalid `--window` endpoints (including reversed negative, leading-dot and signed non-finite endpoints) are reported before the file is read. An empty or malformed `--mount` is refused only with `--ntrip` and is still ignored in replay and `--tcp` mode. A `metrics` covariance that is not finite or not positive semidefinite still exits with status 1, including space-separated `--enu-cov` values beginning with `-`.
- The `sidereon tui` live monitor solves each reference station's MSM epoch once, when the message with the multiple message bit (DF393) clear completes it, with one solve per system as `spp_inputs_from_rtcm_msm` groups the epoch. It previously solved the MSM messages of each network read as they came, so part of an epoch could be solved alone and the rest later as another epoch. Live solves, their satellites and their order can change.
- The live monitor numbers its epochs 1, 2, 3 across reads and connections and shows no total. It showed each epoch's place within the latest read out of a total of zero, such as `epoch 1/0`. Replay keeps its `1/2` progress. A live epoch shows its reference station where replay shows the raw epoch index.

### Fixed

- Precise single-point positioning of TT-labelled RINEX observations uses the
  fractional TT-to-GPST offset for satellite placement and ionosphere model time.
- The trust-region single-point solver recovers weighted least-squares steps when RTKLIB's unscaled normal equations overflow or underflow.
- `spp_inputs_from_rinex_obs` reads each epoch in the time system that `TIME OF FIRST OBS` declares in the header in effect, or GPS time when it declares none. A RINEX `GLO` label is UTC. The GPS clock and seasonal arguments, broadcast ephemeris and ionosphere selection use GPS time. SP3 queries use the product's declared time system, with or without broadcast context. Precise interpolants in TT, TDB, TCG and TCB are queried at their own labels, observation labels in those scales are carried to GPS time, and `Sp3Selection` and `DeclaredScenarioSource` report the time scale of the product they hold. UTC conversions follow ERFA 2.0.1. GPS and BeiDou time arithmetic follows RTKLIB demo5. A label inside a leap second takes the UTC offset in force before midnight. For example, 2016-12-31 23:59:60.5 UTC is 2017-01-01 00:00:17.5 GPS, which NeQuick-G takes as 2017-01-01 00:00:00.5 UTC, as RTKLIB `gpst2utc` projects it. Both exact entry points keep the converted receive time at full precision. Previously a UTC observation in 2017 queried the broadcast ephemeris 18 s early, and the model arguments were 18 s early, which could select the previous UTC month for NeQuick-G.
- `spp_inputs_from_rtcm_msm` applies the `RinexSppOptions::satellites` allow-list. It assembled every MSM satellite, including excluded ones, so an excluded Galileo satellite could make NeQuick-G assembly without `GAL` coefficients fail. The list is matched against the satellite each MSM number names, with SBAS number `n` as slot `n + 19`. It is applied before an epoch without observations is skipped and before the coefficient check.
- The MCP resource `sidereon://docs/concepts/frames-time-scales` described every time input as UTC. It now describes how `solve_rinex` reads the observation time system and converts it for broadcast and SP3 products.
- `solve_with_doppler_velocity` reports `SingularGeometry` when the original
  RTKLIB unit directions give a rank-deficient design or the exact line-of-sight
  offsets span fewer than three dimensions. The position fix remains available.
- `solve_with_doppler_velocity` reports `SingularGeometry` for rank-deficient
  Doppler designs, `InvalidObservation` for an overflowing Doppler conversion,
  and `out of range` for `velocity solution` if least squares fails or the
  iteration limit is reached. The position remains available with the velocity
  error. Exact broadcast velocity queries reject non-finite reception epochs
  and velocity vectors.
- State-only normalized QR fits recover finite covariance from the physical design on full-rank short arcs with positive redundancy when the normalized normal matrix falls below the covariance threshold.
- State-only normalized QR fits report the first sample's stored TDB epoch, which can be reused as a seed on the same arc.
- Normalized QR orbit-parameter fits accept frame and space-weather data covering just the observed arc, including inertial samples tagged in GPST or TDB. The measurement and residual passes can retry inside that interval. Discarded drag probes during seeding and fitting do not cause UT1 departures. These fits also accept split-Julian SP3 epochs between record ticks.
- Normalized QR fits distinguish UTC and GLO leap-second SP3 records from ordinary split civil tags and preserve split-Julian TDB tags immediately before J2000. Drag uses the day's weather through its last subsecond. Drag partials and custom frame forces can use IERS data starting at the first observation. Custom force models that request the attached frame provider during a buffered probe can retry inside the observed arc.
- Source-localization seeds reject exactly rank-deficient sensor layouts and retain transverse constraints across long baselines. The seed RMS and inferred TDOA emission time use the returned position.
- Robust TDOA origin time retains representable contributions when Arctan weight denominators overflow and the weights underflow before multiplication by the candidate times.
- Timing bounds recover finite variances when the derivatives overflow. A converged timing fit can report covariance and geometry when its Jacobian column norm exceeds binary64 range.
- Large timestamps and radii no longer cause spurious initializer errors, and very small Arctan scales no longer cause an undefined TDOA time for equal candidates.
- Source localization rejects a fitted position coincident with a sensor because the range derivative is undefined. The fit and `source_crlb` recover representable covariance when intermediate squares overflow and return an error if the covariance is out of range. TDOA origin times remain finite when the sum of the candidate times overflows. Influence scores use the supplied positive timing sigma even when it is subnormal. Unrepresentable influence diagnostics return an error.
- `solve_static` rejects an unrepresentable ENU covariance before reporting validated geometry.
- Multi-epoch `solve_static` retries a failed fit with a common power-of-two scale on the square roots of the weights. Large uniform multipliers could overflow the initial cost and cause a singular solve. Reported weights and covariance retain their absolute scale.
- `encounter_frame` and `collision_probability` use power-of-two scaling when metre conversion, rotation or a sum of squares would overflow. In 4.3.0 the limit of about 1.3e154 km applied to the cross-track miss after projection. The relative speed had the same limit in km/s. That version could still accept along-track separations of 1e308 km and isotropic covariances of 1e307 km² per object. If a relative position, velocity, speed or miss distance exceeds its output range, `ConjunctionError::NonFinite` identifies that field.
- The IONEX slant delay no longer refuses a finite delay as not finite on a carrier below about 1.2e-145 Hz, where RTKLIB's squared frequency ratio is infinite: a one-TECU zenith delay of about 4.03e307 m at 1e-145 Hz, or a zero delay, which that scaling made NaN.
- Beside a satellite outage, and under a non-default gap threshold factor, SP3 position selection no longer refuses a query inside a gap that a complete run can serve. The later run takes precedence within one nominal spacing of its first node; where it has fewer than eleven nodes and the earlier run has eleven or more and ends within one nominal spacing of the query, the earlier run's last eleven nodes now serve it, the stencil RTKLIB `pephpos` takes with that run alone in `nav_t.peph`. This applies to parsed `Sp3`, `PreciseEphemerisInterpolant::from_sp3`, stores written by `Sp3::precise_interpolant_store_bytes`, sample-backed series and stores under a non-default factor, `InterpolationNodes` and `check_continuity`. In 4.4.0 a 300 s product missing one record refused the midpoint of that two-spacing gap with `InsufficientPreciseNodes` for the one-node later run, with eleven complete nodes one spacing away. A short preferred run is still refused when the other run is short or out of reach, and a query beyond one nominal spacing of every run is still out of range. A continuity hold-out interpolates over the nodes the selection reports.
- Normalized QR fits preserve the UTC day of observations immediately before a leap second and return a typed error for reversed TDB bounds. Custom force models read the attached frame provider wherever it has data, and only buffered probes retry inside the observed arc.
- The `sidereon tui` live monitor counts MSM time from the GPS epoch, 630 763 200 s before J2000. It added that offset where it should have subtracted it, placing every GPS-time and BeiDou epoch 1 261 526 400 s late. BeiDou time is taken as 14 s behind GPS time.
- The live monitor splits an epoch into its civil label with Euclidean quotient and remainder. An epoch a fraction of a second before a whole second, such as 250 ms before J2000, is labelled 2000-01-01 11:59:59.750, not 11:59:59.250. An epoch RTKLIB holds with a negative fraction, a time of week moved back across the start of a week, is labelled in the second before it.
- The live monitor places GLONASS MSM epochs, which it previously dropped whatever the navigation file held. It reads the day of week and milliseconds of day in Moscow time, UTC + 3 h, and converts them to UTC and then to GPS time with the leap seconds in force at the observation. A GLONASS-only navigation file places them from its GLONASS records. An unknown day of week (7) is placed in the day nearest the latest epoch placed of any system, as RTKLIB places it. At the start of a stream it is placed from a GLONASS record within 1800 s of it, and is reported unplaced when the records allow more than one day, or none.
- The live monitor starts a stream from the middle reference epoch of the navigation records of the first system it can place, using the `toe` week RTKLIB `adjweek` gives rather than the stated week. An epoch of a system the navigation file has no record of, or a field that states no time, is counted beside the connection status with the latest reason. Such epochs were previously dropped without a trace.
- With two or more matched code epochs, the code mode of `solve_static_reference_station_rinex` places each rover satellite from its raw rover code, as `dgnss::solve_position` places one epoch and RTKLIB `rtkpos` calls `satposs` with the rover's own observations. It placed them from the corrected codes, so each placement-clock and state query moved by the base receiver clock: with a 1 µs base clock, every rover satellite was queried about 1 µs late. The corrected codes still form the residuals, and epoch matching, dropped satellites and the halved row weights are unchanged.
- The documentation of the `RtklibRelpos` satellite diagnostics now matches the values it reports, which are unchanged. In the 4.4.0 description of `rtk_filter::RtklibRelpos`, the valid satellites that match RTKLIB after every epoch are the `RtklibRelpos::satellites` count and the `RtklibRelpos::valid_satellite` flags, including after epochs that do not run `relpos`. `RtklibRelpos::satellites` and `RelposRoverFix::satellites` now say that the count is recomputed from the common satellites with a valid first-carrier phase only where `relpos` stores a filter update. Otherwise it is the rover fix's count, including after a failed rover fix, an epoch without base observations, or a `relpos` run that stops earlier. `RtklibRelpos::valid_satellite` now says that its flags come from the last `relpos` run. An update without a solved rover fix or base observations keeps them, while a run that stops before forming double differences clears them. `RtklibRelpos::relative_epochs` counts only `relpos` runs, and `RtklibRelpos::update` lists these exits. After a rover-only epoch that follows a relative update and after base observations beyond the age limit, the return value, status, count and flags match RTKLIB demo5 `75a2e562` exactly, and the states, covariances, positions and ratio match bit for bit.
- The documentation of SPP single-clock DOP now matches the values it reports, which are unchanged. `ReceiverSolution::rtklib_single_clock_dop` no longer claims to equal `ReceiverSolution::dop` for a single-system solve. Their GDOP, PDOP, HDOP, VDOP and TDOP are equal bit for bit, but only `dop` tags its clock with the solve's system in `system_tdops`. `rtklib_single_clock_dop` keeps the empty vector of `dop::dop`, so the two `Dop` values compare unequal. The field also describes its unit-weight ECEF inverse with the position block rotated into ENU, which can differ by rounding from RTKLIB `dops` as `dop_rtklib` forms it in ENU. `Dop`, `Dop::system_tdops`, `ReceiverSolution::dop` and `ReceiverSolution::system_tdops` describe the tag and its effect on `==`.
- `Instant::from_utc_civil` rejects impossible Gregorian dates.
- Normalized QR orbit fits preserve near-midnight UTC and GLONASST Julian-date labels when converting observation epochs for frame queries.
- Time-scale, bias and Earth-orientation conversions check leap labels in the UTC minute that governs them and retain the inserted second when converting a validated leap label. `TimeScales::from_scale` and `TimeScales::from_scale_with_tables` shift a GLONASST label back three hours without subtracting 10800 s from the second, preserving fractional seconds, resolving `2017-01-01 02:59:60.5` GLONASST to the split fields of `2016-12-31 23:59:60.5` UTC, refusing skipped labels such as `1968-02-01 02:59:59.9` GLONASST with `InvalidCivilTime`, and returning `OutOfRange` for `leap_seconds` on `TimeScales::from_scale` for valid civil GLONASST labels on `0000-01-01` before `03:00` (while `TimeScales::from_scale_with_tables` resolves them when the caller's tables cover MJD `-678942` and returns `OutOfRange` for `leap_seconds` otherwise). `TimeScales::from_utc_with_tables`, `TimeScales::from_utc_validated_with_tables` and `TimeScales::from_scale_with_tables` check UTC and shifted labels against the caller's leap-second table alone using floored MJD at UTC midnight, keep continuous-scale instants just below the start of a positive step at `23:59:60.0` when rounding reaches the next midnight and the step widens `23:59` past 60 s, carry endpoints just below the end of a positive or negative step to the following UTC midnight, and reject overflowing leap-table steps and non-increasing TT table rows cleanly; a caller table with a +1 s step at MJD 61041 accepts `2025-12-31 23:59:60.5` UTC, `2026-01-01 02:59:60.5` GLONASST and `2026-01-01 00:00:37.5` TAI and refuses labels without the step, at another minute or at 61 s.
- Reject nonfinite visibility query epochs and preserve line-of-sight direction when the RTKLIB range arithmetic leaves binary64 range.
- Recover representable residual statistics, receiver norms and elevation weights when intermediate squares overflow or underflow.
- Reject nonfinite ionosphere-free coefficients and recover finite frequency and carrier combinations after intermediate overflow or underflow.
- Recover representable matrix products, epoch updates, and state conversions when intermediate arithmetic overflows.
- Check the final GCRF/ITRF velocity after applying the rotating-frame transport term.
- Earth-orientation instant constructors interpret signed nanosecond counts from J2000 noon in the tagged scale. Whole seconds and residual nanoseconds determine the calendar label before conversion, preserving ticks on either side of midnight. The resulting instant follows the requested UT1 validity mode.
- Validate sample epochs and pole coordinates when constructing a polar-motion series, including samples supplied through public fields and coordinates at exact knots.
- Recover representable UT1 and polar-motion interpolations when intermediate slopes or spans overflow. Delta-T values above about 1.8e301 s retain their original bits when the product by 1e7 overflows, since their spacing already exceeds 1e-7 s. Exact arithmetic recovers the right cubic and the adjusted Table S15 segment when constructing or evaluating their coefficients overflows.
- `Iau2006Rotation::from_utc` retains the exact interpolant for overflowing changes in finite DUT1 rows from 1972, including leap-step removal and restoration. Before 1972 the earlier row supplies DUT1 when the change overflows, since the rows differ by a whole number of seconds. Nonfinite DUT1 in a row used for interpolation returns `InvalidInput`.
- The `sidereon` documentation of `parse_antex`, `load_antex`, `parse_rinex_nav` and `load_rinex_nav`, and the CLI README, describe which malformed input is skipped and counted and which fails the parse. `parse_antex` documented any malformed input as an error, although corrupt PCV values, stray lines and unclosed blocks are skipped.
- `sidereon inspect` on a RINEX NAV file reports the blocks the reader skipped and the departures it read through, and counts SBAS records and satellites. It previously reported neither count, left SBAS records and satellites out, and gave no `span` for a file of SBAS records alone. MCP `inspect_file` on a RINEX NAV file returned only the path and type, and on an ANTEX file did not report skipped records.
- `sidereon inspect` no longer orders every Keplerian `toe` on one week count. GPS and BeiDou weeks count from origins 1356 weeks apart and their clocks differ by 14 s, so a file with both gave a `native_week_s` span of about 26 years. Each time scale of `toe` is now reported on its own, with its week origin.
- `sbas_protection_levels` returns `SbasPlError::InsufficientGeometry` when the weighted design rows are rank-deficient in exact arithmetic. Rounding could leave a positive last Cholesky pivot, and the function returned finite protection levels for a geometry with no defined covariance: four single-clock rows at azimuth and elevation 10/20, 130/40, 250/65 and 250/65 degrees gave an HPL of about 11.3 m.
- When column scaling establishes full rank but the unscaled SVD loses precision in the smallest singular value, `locate_source` and `locate_source_with` take the covariance from the exact inverse of `J^T J`, as for GDOP and the condition number. The covariance previously came from the SVD product, which can misstate the variance along the weak direction.
- `sidereon-scoreboard --stdout-only` no longer writes report files when `--output` or `--history` follows it. The later option restored its path, so the run created or overwrote the `--output` file or appended to the `--history` file. `--publication-status` no longer silently ignores the scoring options.
- The publication status no longer prints next-issue coverage as `FROM through UNTIL`, which read as if `UNTIL` were covered. The instant shared by an ultra-rapid issue's two intervals now visibly ends the observed interval, which excludes it, and starts the predicted interval, which includes it.
- `geodetic_from_ecef_proj` kept the -0.0 that `atan2` gives for ECEF positions with y = -0.0 and x = +0.0 or x > 0. PROJ 9.3.0's inverse step adds the prime meridian and central meridian, both 0.0 for `EPSG:4979`, so it returns +0.0 there; the conversion now adds them too.
- `sidereon::solve_spp` documents what each argument controls. `inputs.corrections` selects the ionosphere and troposphere terms, and the elevation mask is the fixed 10 degree `ELEVATION_MASK_RAD`. `SolvePolicy` holds only `validation` and the optional `coarse_search_seeds`; the documentation previously gave it masking and corrections. With `with_geodetic = false`, `geodetic` is `None` and the rest of the solution is unchanged.
- The `sidereon` README no longer says that the SPP, RTK and PPP solvers return a common result with ECEF and geodetic position, residuals and DOP. The README and the solver documentation name each result type and its position field: `ReceiverSolution::position` and `geodetic` for SPP, the rover-minus-base `FloatBaselineSolution::baseline_m` and `ValidatedFixedBaselineSolution::fixed_solution.baseline_m` for RTK, and `FloatSolution::position_m` and `FixedSolution::position_m` for PPP.
- The `sidereon` README quickstart compiles in a downstream crate. `PassFinderOptions` is `#[non_exhaustive]`, so the example starts from `PassFinderOptions::default()` and sets `elevation_mask_deg = 10.0` instead of using struct update syntax. The README's Rust examples are compiled as doctests, and run unless they read the clock. The quickstart searches the 24 hours after the system clock, so it is compiled but not run; its `main` returns errors instead of panicking, and a window past the end of the bundled UT1 table reports `PassError::Ut1OutsideCoverage`. For the 2018 ISS over London, the quickstart's 10 degree pass search gives Skyfield 1.54's AOS, culmination and LOS to the microsecond and its peak elevations bit for bit.
- Both Hatch smoothers evaluate the quotient exactly when its combined numerator or an earlier intermediate overflows. A finite smoothed code is returned when representable. An update beyond binary64 range still returns `CarrierPhaseError::InvalidObservation`.
- MCP profiles apply one visibility rule to tool lists, calls, invocations, descriptions, the capability map, node operations, format search and path search. A restricted profile no longer describes another profile's tools and graph edges, and every edge it shows has both endpoints in the profile. The CLI README names each profile's tools and no longer lists a mask tool, which the server does not provide.
- The MCP `clean_track` schema labels the initial velocity input as a variance in m²/s² rather than `m2_s`. The tool rejects an empty point list, equal or decreasing `t_s`, negative variances and both initial velocity variance keys together with explicit errors.
- CLI epoch strings no longer give distinct sub-millisecond seconds such as 1.0001 s and 1.0002 s the same label, or print 59.9999 s as `:60.000` in an ordinary minute. A UTC leap-second label such as `2016-12-31T23:59:60.1251` keeps its digits.
- `metrics --probability 0.0001` and `0.9999` no longer label their H, V and S rows `0.000` and `1.000`.
- The validation scoreboard no longer scores an older BKG IGS product while a newer ESA or GFZ ISDC product is posted. With yesterday's BKG IGS rapid and today's ESA rapid both available, it scored yesterday's product.
- The scoreboard documents every status and error combination recorded for an attempted candidate in `AttemptedCandidateReport::http_status` and `error` and in `ProductResolution::attempted_http_statuses` and `attempted_errors`. These were documented as absence statuses, but a 5xx response is recorded with its status and an error. A 404 or 410 is recorded without an error, a transport failure as an error without a status, and the resolved product and absence reported without a status with neither. Field names, types and serialization are unchanged.
- With state samples preferred, the validation scoreboard skipped every satellite without velocities as `partial_velocity_samples:0/N` when another satellite in the product carried velocities, although its positions could be fitted. That satellite is now fitted from its positions.
- `sidereon tui --ntrip https://...` stripped the scheme and reached the caster over plain TCP on port 2101, so the documented HTTPS examples sent the NTRIP request and its credentials unencrypted, to the wrong port. HTTPS casters now receive the request only inside a verified TLS session. The documented `--mount /example` form is accepted; the leading `/` was refused when the request was built. Each reconnect reads the caster's new response from a fresh state: unread bytes and chunked-transfer state from the dropped connection no longer carry into it, and GGA pacing restarts with the connection.
- `sidereon tui --gga-lat --gga-lon` sends the fixed position as soon as the NTRIP caster accepts the stream. In 4.4.0 it waited for a solved epoch, so a caster that withholds data until it receives a position never streamed. The documented `--gga-lon -122.0838` spelling now parses. A lone `--gga-lat` or `--gga-lon`, or a value that is not finite or lies outside [-90, 90] or [-180, 180] degrees, is refused before connecting.
- GGA sentences from `sidereon tui` carry the system clock's UTC time of day, where 4.4.0 used the seconds since the connection opened. With a solved epoch they carry its satellite count and horizontal DOP, where 4.4.0 always sent 10 satellites and HDOP 1.0. A sentence `format_gga` refuses, or a failed write to the caster, ends the session with an error; 4.4.0 dropped formatter errors.
- The `sidereon` command line follows its documented exit contract: 0 for success, help and version, 1 for read, parse, connection and solve failures with valid arguments, and 2 for usage errors. `inspect --help` states that `--window` applies only to SP3 files, includes both endpoints and takes product-scale seconds since J2000, counted from the SP3 epoch labels in the product's own time system. `inspect --window` accepts negative and leading-dot J2000 endpoints (such as `-.5`) for pre-J2000 SP3 products and names `--window` when reversed or non-finite endpoints (including `-inf` and `-nan`) are refused. Space-separated hyphenated numeric values for `metrics --enu-cov`, `metrics --probability`, `tui --speed`, `tui --gga-lat` and `tui --gga-lon` parse as flag values, so valid inputs such as `--enu-cov "-0.0,0,0,0,1,0,0,0,1"`, `--probability -.0` and `--gga-lat -.5` succeed like their `=` forms, nine-number `--enu-cov` strings beginning with `-` that are not finite or not positive semidefinite exit 1, and malformed, out-of-domain or signed non-finite (`-inf`, `-nan`) values exit 2 naming the offending flag. Malformed NTRIP `--mount` values and active NTRIP credentials fail as usage errors before any navigation file, connection or terminal is opened. Live `tui` mode names the navigation file it cannot load.
- The `sidereon tui` live monitor assembles each MSM sequence whatever the reads carry: a sequence read in one piece, split between messages, split inside frames or read byte by byte gives the same epochs, satellites and pseudoranges, over TCP and NTRIP. Each placeable epoch field advances its station's clock even when its sequence is later dropped.
- The live monitor keeps MSM sequences and epoch time apart for each reference station (DF003). Interleaved stations no longer mix messages or affect one another's RTKLIB receiver time. The messages of a sequence are joined by their GPS epoch, so a last message of another system can complete it. The messages keep their own system and epoch field. A sequence left open by an epoch change, the end of the stream or a failed connection is dropped and counted below the connection status, as are the bytes of a frame the end of a connection cut off. Each diagnostic has its own row so an unplaced epoch cannot hide either discard count. Each connection's NTRIP response is parsed afresh. Open sequences hold at most 64 messages for each of at most 16 stations.
- The live monitor shows every solved epoch, in order. At startup it showed the first epoch of the first read and dropped the rest.
- With `--paused`, the live monitor shows the first live epoch when it arrives, keeps reading the stream, and shows the next epoch received for each right or down arrow. It previously read nothing while paused, so a paused start never showed an epoch and the arrows did nothing. Resuming shows the epochs received while paused, in order. At most 4096 epochs wait; past that the oldest is dropped and counted.

## [4.4.0] - 2026-12-14

### Added

- MCP `predict_passes` reports the count and line details of rejected TLE records in `skipped` and `rejected`. The `findings` list includes rejected records and checksum warnings.
- `PreciseEphemerisInterpolant::from_sp3_samples` rebuilds the SP3 product's orbit and linear clock interpolant from samples, including distinct UTC and GLO leap labels.
- `PreciseEphemerisSamples::from_cubic_clock_samples` and `from_cubic_clock_samples_with_accuracy` select whole-second orbit nodes and the cubic clock spline model.
- `Sp3::precise_ephemeris_positioning_accuracy_samples` exports sidecars for reproducing parsed-product weights when all contributing records are available. It squares RTKLIB `readsp3b`'s single-precision deviations, with clock deviation converted to metres. Nonpositive exponents or bases yield zero variance. `Sp3::precise_ephemeris_accuracy_samples` retains SP3-format accuracy outcomes, including sentinel and invalid-base values.

- `DenseOutputError::NonFiniteEpoch` identifies non-finite DP54 dense query epochs. `DenseOutputError::NonFiniteState` identifies an invalid Cartesian state at the selected epoch.
- `precise_positioning::try_split_float_cycle_slip_epochs` returns the first carrier-phase detector error when tagging float PPP arcs.
- `precise_positioning::ppp_filter_update` applies the RTKLIB demo5 PPP measurement update to a linearized epoch and returns its float state and full covariance in place.
- `rtk_filter::RtklibRelpos` is the RTKLIB demo5 `75a2e562` relative-positioning filter that `rtkpos` carries for static and kinematic modes: `RtklibRelpos::update` takes a `RelposEpoch`, the rover and base `RelposObservation`s with their `satposs` satellite states and the rover `RelposRoverFix` from `pntpos`, and runs `relpos`'s zero- and double-difference residuals, `udstate` with code, loss-of-lock and geometry-free slip detection, the `filter` update, `manage_amb_LAMBDA` and `resamb_LAMBDA` ambiguity resolution and the `holdamb` fix-and-hold update. `RelposOptions` holds the `prcopt_t` settings it reads and `RelposOptions::default()` gives RTKLIB's `prcopt_default` values. Those include receiver dynamics and GLONASS fix-and-hold with GLONASS among the systems, which `RtklibRelpos::new` refuses (`RelposOptions::dynamics`, `RelposOptions::glonass_ambiguity_mode`, `RelposGlonassAmbiguityMode`), as it refuses non-finite option values. `RtklibRelpos::update` refuses, leaving the filter unchanged, observations and rover fixes with non-finite values and epochs whose arithmetic overflows to a non-finite filter value. `RelposMode`, `RelposAmbiguityMode`, `RelposReceiver`, `RelposStatus`, `RelposError`, `RTKLIB_MAXSAT`, `rtklib_satellite_number` and `rtklib_satellite_system` describe its inputs and outputs. `RelposOptions::solid_earth_tide` applies RTKLIB's `tidedisp` solid Earth tide (its C `dehanttideinel` with `sunmoonpos`), and `antenna_offset_enu_m` and `antenna_delta_enu_m` its `antmodel` receiver offsets. The float and fixed states and covariances, ratio, fix count, status and valid satellites match RTKLIB bit for bit after every epoch of the committed WTZR/WTZZ static, kinematic, SP3 and multi-constellation arcs and the PASA/SCOA L1 and L1/L2 arcs.
- `GlonassEphemeris::to_broadcast_record` converts RTCM 1020 to a `GlonassRecord` with state, clock and group delay in SI units. It places the reference and frame times within half a day of reception, using the signed GPS–UTC offset before the GPS origin. Invalid hours, minutes and quarter-hour counts, or a reference epoch that cannot be stored exactly, return `RtcmConversionError::TimeNotRepresentable`. The raw codec preserves the time fields. Values above 3 in `p1`, `m_p` or `m_m` return `RtcmConversionError::GlonassStatusOutOfRange`. Frequency fields above 31 return `RtcmConversionError::GlonassFrequencyChannelOutOfRange`.
- `geodesic_direct_detailed` and `geodesic_inverse_detailed` return `GeodesicDirectResult` and `GeodesicInverseResult`, including auxiliary arc, reduced length, and forward and reverse geodesic scales.
- `tides::ocean_tide_loading_arg2` evaluates the IERS 11-constituent ARG2 ocean loading model that `tides::ocean_tide_loading` used in 4.3.0.
- `try_dop_rtklib` evaluates the first 204 input azimuth/elevation pairs. An eligible pair has strictly positive elevation and may equal the elevation mask. A NaN mask, a NaN elevation in those first 204 pairs, or a non-finite design row from an eligible pair returns `DopError::InvalidInput`. Fewer than four eligible pairs return `TooFewSatellites`. Coplanar directions and unrepresentable DOPs return `Singular`. Full-rank geometries keep RTKLIB's positive finite variances where available and use the angular design at higher precision otherwise.
- `GalileoIonosphereModel` names the broadcast ionosphere model selected for Galileo pseudoranges during RINEX and RTCM single-point assembly: `GpsKlobuchar`, the default, or `NequickG`, the NeQuick-G group delay from the navigation product's `GAL` coefficients. Sidereon integrates slant TEC and converts it to metres using Galileo equation 202. `RinexSppOptions::galileo_ionosphere` and `RinexSppOptions::with_galileo_ionosphere` select it. A supplied SBAS grid takes precedence during the solve when ionosphere correction is enabled. With `NequickG` and the ionosphere corrected, `spp_inputs_from_rinex_obs`, `spp_inputs_from_rtcm_msm` and the entry points that assemble and solve refuse an epoch with a Galileo pseudorange and no `GAL` coefficients in effect at it with `RinexSppError::MissingGalileoNequickCoefficients`.
- `IntegrationMethod::Automatic` resolves the integration method from the entry point: Dormand–Prince 8(5,3) for state and variational propagation with `IntegratorKind::Dp54`, RK4 with `IntegratorKind::Rk4`, and the estimator's default in orbit-parameter fits, where it acts as `None` does. Direct calls to `RK4` and `DP54` accept it and use their own method.
- `try_find_leap_seconds` returns `find_leap_seconds`'s TAI-UTC, bit for bit, for UTC Julian dates on or after 1960-01-01, and `CoverageError::InvalidInput` with `TimeScaleInputErrorKind::OutOfRange` before 1960, where ERFA `eraDat` defines no UTC and `find_leap_seconds` clamps, or with `NonFinite` for a non-finite date.
- `utc_to_tai_jd` and `tai_to_utc_jd` use the two-part date arithmetic of ERFA 2.0.1 `eraUtctai` and `eraTaiutc` to convert UTC quasi-Julian dates to TAI and back, keeping the order of the parts. Both return `CoverageError::InvalidInput` with `TimeScaleInputErrorKind::NonFinite` for non-finite parts or `OutOfRange` for a resulting UTC before 1960-01-01 or a date outside the inclusive Julian-date interval `[2400000.5, 1e9]`. The forward conversion checks the sum of the two parts in binary64. The inverse applies the same check to every UTC guess, starting with the TAI input and ending with the resulting UTC. This admits `[1e9, 2^-30]`, whose binary64 sum is `1e9`. ERFA 2.0.1 refuses the conversion at `[1e9, 0]`, which Sidereon accepts. The resulting TAI pair exceeds the limit and the inverse refuses it.

### Changed

- MCP `predict_passes` uses the default event search with a zero elevation mask. Rise, culmination and set times and maximum elevations can change. In mixed TLE files it predicts passes for accepted records in file order, including records with checksum warnings and satellites with zero passes.
- MCP `error_metrics` reports ellipse orientation in degrees using the same multiply-then-divide conversion as CLI `metrics`. Some orientations change in their last bits.
- Default precise sample constructors use the shared SP3 epoch axis and RTKLIB linear clocks. Between nodes, a missing clock estimate at either end of the selected interval gives no clock, even with a complete orbit stencil. The former cubic clock model could interpolate across missing estimates and remains available through the cubic clock constructors. Positions, clocks and predicted ranges agree with the parsed product when the samples carry the contributing epochs and records and both sources apply the same interpolation options. Extracted samples omit clock-only records, text position sentinels and epochs without positions, which can change clock intervals, orbit stencils or scalar query resolution. Use the parsed product or its store when those records matter. Stores from default sample constructors use version 3 or, for UTC and GLO, version 6. Cubic clock samples can be written to version 2 stores.
- A scalar SP3 query that uniquely identifies a retained ordinary UTC or GLO epoch uses that epoch for both interpolation and variance. Empty epochs count when deciding whether the scalar is unique. UTC and GLO stores use version 6 to retain the scalar grid mapping. Earlier versions remain readable.

- `spp_inputs_from_rtcm_msm` emits separate rows for reference stations that report the same system and epoch. The row count, indexes and observations can change for interleaved station streams. RINEX and RTCM MSM assembly use the largest binary64 value below 86400 for seconds of day and below the next day for day of year when an ordinary receive time would reach those limits or when UTC extends past them. The original receive label and J2000 receive seconds are retained. `second_of_day` also bounds the final ordinary civil second below 86400.
- Checked RTKLIB DOPs can return `Singular` for geometries whose rounded normal matrix had positive finite variances. Full-rank geometries whose normal matrix previously failed can return finite DOPs. This also affects unit-weight `dop_at_epoch` and `dop_series`.
- ARG2 and HARDISP can return finite displacements for station vectors whose squared radius overflows. Both retain longitude close to the rotation axis, which changes the ECEF orientation of horizontal motion there, including ARG2 stations whose horizontal coordinates vanish when expressed in kilometres. ARG2 can return finite displacements after overflow and cancellation in the constituent sums or rotation.
- ARG2 evaluates all constituent sums exactly for an ECEF component that needs overflow recovery. The recovered displacement can retain a subnormal contribution even when its ordinary local component sum was finite.
- Scalar and batch geoid interpolation and geoid height conversion can return finite values for grids whose weighted sums previously overflowed. The fallback uses the cell's exact bilinear weights.
- Parsed, cached and mapped SP3 interpolate UTC records before 1972 on the continuous axis defined by the historical TAI–UTC rates and steps. Positions and clocks can change between ordinary fractional records as well as near leap boundaries. Modern ordinary UTC queries retain RTKLIB's fractional time arithmetic when it preserves the civil second. SP3 product queries from integer nanoseconds and UTC or GLO Julian-date splits retain the fraction separately from the whole seconds. Positions and clocks can change wherever scalar seconds previously lost that fraction, including within a single civil second.
- SP3 GLO epochs place the leap at 03:00 GLO time. Parsing and serialization accept the valid extent of `02:59:60` and preserve it on inertial scoring paths. A `23:59:60` GLO label is invalid. Positions, clocks and orbit-plus-clock variances can change around civil leap boundaries. For example, at 02:59:59.75 GLO with records at 02:59:59 and 03:00:00 across the 2017 leap, the clock variance term uses the preceding record at a distance of 0.75 s, where it previously used the following record at 0.25 s. This can change precise-ephemeris weights and positioning even with blank accuracy codes. UTC and GLO product stores use version 6 for the civil interpolation axis and scalar grid labels. The reader also supports versions 1 through 5.
- `Sp3::epochs_j2000_seconds` keeps the scalar grid ascending through UTC and GLO leap labels by giving each leap record the scalar timestamp of the following civil boundary. Use the record's `Instant` to distinguish it from the boundary.
- Continuous-time SP3 queries supplied as Julian-date splits retain the subsecond precision of the split in parsed, cached and mapped products. Interpolated positions and clocks can change near closely spaced records or where the former scalar query differed from the split.
- GLO orbit scoring uses the continuous civil interpolation axis for Earth-fixed reference differences and original record labels for prediction lookup in both frames. Across a leap, scored counts, bin assignments, and orbit and clock statistics can change.
- `ppp_filter_update` returns `SingularInnovation` and preserves the prior when an exactly singular innovation covariance produces nonzero binary64 pivots. This includes singular noise when there are no participating states.
- `RtklibRelpos` rejects an initial lock count of `i32::MIN`. A lock count that reaches the signed limit during ambiguity processing stays at the limit.

- `range_rate_and_ratio` and `doppler_shift` follow Skyfield 1.54's `frame_latlon_and_rates` for a WGS84 station. Subtracting the station state in GCRS and applying the frame rate in local coordinates can change the last bits of the range rate, Doppler ratio and carrier shift. Positive range rate still means receding.
- `cw_propagate` evaluates Vallado's `hillsr` (8605af6) directly for the supplied mean motion, replacing the matrix-vector product. `cw_stm` takes each column from the same equations applied to a unit state. Both changes affect low bits and the signs of zeros. Cancellation can also affect small displacements, even at zero elapsed time. Non-finite components use exact coefficients and increasingly precise bounds on the sine and cosine of the exact phase. This covers every component when `n * dt` overflows. The propagated epoch remains the input epoch plus the elapsed time.
- `SsrVtecMessage::evaluate` and `SsrCorrectionStore::evaluate_vtec` use BNC 2.13.7's station conversion, elevation, pierce point, signed solar phase and degree-first Legendre sum for RTCM 1264 and IGS SSR 201. The reported pierce coordinates and sun-fixed longitude, per-layer VTEC, mapping factors and STEC, total STEC, pseudorange delay and phase advance can change in their low bits. The public longitude ranges, per-layer zero floor and IGS SSR v1.00 §4.5.1 reciprocal mapping are unchanged. At an exact pole the station latitude remains defined even though BNC's ellipsoidal conversion fails.
- Both VTEC evaluators use the ECEF radial displacement after Earth rotation to distinguish tangent rays from those below the horizon, including at either pole. The comparison accounts for rounding in the rotation angle and its sine and cosine. This can change whether a query near the horizon or at extreme range returns a correction or `BelowHorizon`. A range whose square overflows or underflows to zero, a range too large for binary64, or a nonzero receiver radius whose square underflows to zero can now yield a correction in place of `InvalidGeometry`. When the squared range overflows, the rotation retains the fractional turn. Subnormal station and ray vectors retain their direction when computing the pierce point and delay.
- Both evaluators compare squared radii exactly near a VTEC shell. A receiver just inside can now get a correction even at grazing incidence. A receiver on or outside the shell gets `ShellNotAboveReceiver` even when its computed radius falls just below the shell.
- At the north pole with a satellite directly overhead and a 14:00 GPS computation epoch, both VTEC longitudes change from π to zero, including when either horizontal station coordinate is negative zero. Harmonics of positive order vanish at the pole, so a model with only those terms can now give zero delay at very low frequencies in place of `PhysicalResultOutOfRange`.
- Both VTEC evaluators apply BNC's metres per TECU to STEC, with an exact ratio when an intermediate overflows. If the finite product underflows to zero for positive STEC, evaluation now returns a +0 m pseudorange delay and a −0 m phase advance in place of `PhysicalResultOutOfRange`.
- The BNC elevation can preserve a small deviation from zenith where the previous elevation was exactly π/2. A harmonic that vanishes at zenith can then give positive STEC and, at very low frequencies, `PhysicalResultOutOfRange` in place of zero delay.
- `SpaceWeatherTable::ap_array_at` and `ap_history_at_with_policy` follow
  Orekit 13.1.10 `CssiSpaceWeatherData` for daily predictions. Each slot at
  or after the observation cutoff uses the daily Ap, including in the two
  eight-slot means. Lags count elapsed seconds. Each bin uses the lag's UTC
  offset from its row's midnight in binary64. Leap seconds, UTC drift and fractions
  close to bin boundaries can change the selected bins and both means.
  The cutoff is 86400 elapsed seconds after the last observed midnight.
  After a shortened observed day, the first prediction's three-hour Ap
  still applies until the cutoff. Reading each mean newest first can change
  which missing or rejected row is reported. A lag that requires daily Ap
  returns `MissingData` if `AP_AVG` is absent, even when its bin is present.
  Blank bins still require a lenient policy.
- After midnight on the last daily prediction, `SpaceWeatherTable::sample_at`,
  `sample_at_with_policy` and `space_weather_at` interpolate the centered
  81-day flux toward the next monthly prediction when available, as Orekit
  13.1.10 does. Both weights use elapsed durations including leap seconds
  and pre-1972 UTC drift. Daily F10.7 still uses the previous civil day.
  If the weighted sum overflows, the lookup recovers the finite flux from
  the difference between the endpoints. This can change table-driven drag.
  Distant monthly endpoints contribute at their full calendar distance,
  yielding finite centered flux when the day number previously wrapped.
  The sample reports `MonthlyPredicted` and a policy excluding that class
  refuses the lookup. The daily row still supplies Ap because the monthly
  row has no daily Ap.
- All `SpaceWeatherTable` flux and Ap lookups return `InvalidEpoch` for
  UTC labels skipped at the end of 1961-07-31 and 1968-01-31, before
  checking table coverage or policy.
- `geodetic_from_ecef_proj` can return longitude, latitude, and height for extreme ECEF positions whose ellipsoid-axis products exceed binary64 range. The height accounts for all three coordinates and the ellipsoid correction, including at the overflow midpoint. An unrepresentable height returns an error.
- Dormand–Prince 8(5,3), Dormand–Prince 5(4), and Runge–Kutta 4 recover finite trajectories when weighted derivatives exceed binary64 range before the state update. The recovery also applies to Dormand–Prince 8(5,3) dense and event states and to variational transition matrices and parameter sensitivities.
- Dormand–Prince 8(5,3) reports an integration failure for non-finite secondary probe derivatives. If the initial probe time, state or derivative overflows beyond the requested interval, it retries at the endpoint first.
- Dormand–Prince 5(4) and Runge–Kutta 4 retry with a smaller step when a trial state exceeds binary64 range. Their accepted and rejected step counts and derivative evaluation counts can change for these trajectories. Dormand–Prince 5(4) also retries when the error ratio exceeds binary64 range, retains position and velocity increments from subnormal weighted derivatives on long steps, and rejects excessive errors whose squares would underflow. Runge–Kutta 4 retains displacements and variational increments on subnormal steps.
- All three integrators recover sensitivities when products in a variational equation overflow before cancellation. Dormand–Prince 8(5,3) advances constant solutions even when their relative error scale underflows and recovers dense samples near the overflow midpoint with enough precision to return a finite component or report an error.
- Dormand–Prince 5(4) reports an integration failure for non-finite derivatives, including the reusable endpoint derivative. Dense queries return errors for non-finite epochs or interpolated states. Short forward and backward segments use the actual fraction of the step and retain displacements even when powers of that fraction underflow.
- Numerical transition-matrix requests validate their inputs even at zero span. Transition matrices and acceleration partials use a radius-relative position stencil when a nominal sample would fall at or near the origin.
- SPK Type 2 position queries evaluate only the requested position. Type 2 and Type 3 state queries and composed kernel states recover finite components when intermediates exceed binary64 range. An overflowing time offset is divided and truncated before conversion to binary64, which can select an earlier record near an interval boundary. Finite folded chains retain the SPKGEO summation order. Recovery can join at an earlier common body if a later leg invalidates the folded result. Invalid coefficients on a contributing leg and unrepresentable requested components produce errors.
- Circular and Keplerian elements can return inertial Cartesian states when an orbital-plane position component exceeds binary64 range but the inertial components fit, including nonzero heights at subnormal inclinations. Near the overflow midpoint the projected coordinates determine whether the conversion succeeds.
- `solid_earth_pole_tide` evaluates RTKLIB demo5 `tide_pole` and `enu2ecef` with the station's geocentric latitude and the IERS 2018 secular pole for the UTC epoch. The last bits of the displacement and its projection in PPP can change when pole tide is enabled. It remains off by default.
- Melbourne–Wübbena meters use RTKLIB's cycle difference multiplied by the speed of light before division by the carrier difference. The wide-lane cycle estimate uses these meters and the signed wavelength. Geometry-free slip measurements apply the speed of light after subtracting the two phase-to-frequency ratios. The configurable Melbourne–Wübbena gate measures the step in cycles even if the meter step overflows. Dual-frequency slip decisions can change at both gates, affecting RTK and PPP arc splits, retained observations and fixed ambiguities, and Hatch smoothing resets. The public detector checks LLI bit 0 on either band. Observation QC retains its separate detector.
- RTK and PPP recover wide-lane means when the running sum overflows and check the integer and gate before converting the recovered mean to binary64. They recover finite narrow-lane offsets when the second wavelength or squared frequencies overflow, or when gamma loses the second frequency's contribution. Fixed PPP preparation reports detector errors. Float PPP tagging preserves the input ambiguity ids of an arc the detector cannot evaluate.
- Ionosphere-free code and meter-valued phase use both squared-frequency coefficients from RTKLIB. Nonzero cycle-valued phases use the conversion order of PPP `corr_meas` in the public combination and dual-frequency PPP preparation, and the coefficient-first order of `zdres_sat` in RTK baseline preparation. A pair containing a zero phase keeps the 4.3.0 wavelength-first conversion. If either order overflows, the combination uses the exact frequency ratio through cancellation. These changes affect IF observables, RTK baselines, PPP positions, ambiguity estimates, residuals and covariances, and ionosphere-free Hatch smoothing.
- Standalone velocity least squares uses the RTKLIB normal matrix solve and returns its full inverse normal matrix in velocity and clock-drift units. Exact elimination recovers full-rank solutions when the scalar solve fails. Recovery from overflowing rates retains the covariance from the geometry's finite scalar inverse. Receiver velocity, speed, drift, residuals and covariance can differ, including in `solve_doppler_velocity` and `solve_with_doppler_velocity`. Loose GNSS/INS fusion using these fixes can change position, velocity and covariance. Doppler conversions, speed, clock drift and residuals can remain finite when intermediate products, clock rates in meters per second or predicted rates exceed binary64 range. Speed can remain nonzero when its squared components underflow to zero.
- Exact-epoch DGNSS base corrections use the same squared-component accumulation as placed pseudorange geometry. Both routes and the placed geometry and satellite state APIs recover finite corrected ranges and lines of sight when the uncorrected distance or a squared component overflows. The recovered range retains the difference when the uncorrected distance and Sagnac correction nearly cancel. Both base routes reject coincident positions. Corrected rover ranges, positions, baselines, covariances and single-epoch station outputs can differ.
- Bilinear DTED heights, the default for `DtedTerrain` and `MmapTerrain` lookups, follow GDAL 3.10.3: the DTED driver's geotransform and its inverse locate the query relative to posting centres, and `GDALRasterInterpolateAtPoint` interpolates along the northern and southern rows and then between them. A position that rounding places past the first or last posting centre takes that edge posting, as GDAL repeats its border postings. This replaces the exact in-tile cell offset, so scalar and batch heights, and the ellipsoidal heights converted from them, can change in their low-order bits. Where the inverse transform is inexact, a query on an interior posting gives its neighbours a small weight: in a tile of 1201 by 1201 postings alternating between 0 m and 8849 m, the 0 m posting at (-0.5°, -0.5°) reads about 1.0e-9 m. Since a lookup that weights a null posting returns `Error::UnknownTerrainElevation`, a bilinear lookup on or next to a posting beside a null can change between a height and that error, in either direction. In a tile of 1201 by 1201 postings, a lookup at (-0.5°, -0.5°) now gives weight to the posting one row south, so a null there makes it return the error where 4.3.0 returned a height. At longitude -1 + 1/1200 in the same tile the column rounds to exactly the second posting from the west, so a null in the third posting no longer makes the lookup return the error. A whole-degree coordinate stays exactly on the tile's edge postings, so a lookup on a shared edge still weights only postings on that edge. GDAL's inverse can leave such a coordinate a few ulps inside the tile, and there the height differs from GDAL's: at latitude 0.0 in a 1201-posting tile GDAL gives the next row a weight of 7.8e-14.
- `Covariance6::propagate_with_stm` forms `Φ (P Φᵀ)` as Orekit 13.1.10's Cartesian `StateCovarianceMatrixProvider` does and no longer averages mirrored entries, which keep their own rounding. This can change the last bits of covariances from `transport_covariance`, `propagate_covariance` and `propagate_state_with_covariance`, including RTN outputs and spans with process noise, and of the covariances and collision probabilities from `tca_collision_probability_with_propagated_covariance`, `find_tca_conjunctions_with_propagated_covariance` and the propagated-covariance catalog screens. `propagate_with_stm` returns a finite product without the symmetry and positive-semidefinite checks it applied in 4.3.0, which could refuse it as `NotPositiveSemidefinite`. An entry that is not finite in binary64 is evaluated with unbounded exponents, so a product that cancels to a finite entry after an overflow is returned where 4.3.0 returned `NonFinite`.
- `sun_moon_eci` matches the analytic series in RTKLIB demo5 `sunpos_eci` and `moonpos_eci` bit for bit at the tested century arguments from 1950 to 2100. The lunar Delaunay arguments retain the sign of the remainder, as in RTKLIB's `ast_args`. At epochs earlier than about seven days before J2000.0, the last bits of the Moon position can change in `sun_moon_eci`, `sun_moon_eci_at`, `sun_moon_gcrs*` and `sun_moon_ecef*`. This also affects analytic lunar observations, illumination, elevation crossings and transits. The Sun uses no Delaunay arguments.
- Dormand–Prince 8(5,3) propagation and normalized-QR orbit-parameter fits now use the same portable `libm` sine and cosine as `sun_moon_eci` for the analytic series. Positions and rates of both bodies can change in their last bits at any epoch on these paths. The TT and TDB conversions still use fdlibm.
- Changes to the analytic positions can affect third-body accelerations and partial derivatives, propagated states, state transition matrices, covariances, fitted parameters and residuals.
- Lunar occultation, combined Earth–Moon eclipse fractions, switching functions and contact times can change, as can cannonball solar radiation pressure and ECOM1/ECOM2 accelerations and partial derivatives. Earth radiation pressure also uses the analytic Moon when lunar occultation is enabled.
- Solid Earth tide displacements from `station_displacement_ecef_m` and its variants, and solid-tide gravity accelerations and partial derivatives, can change when using the analytic Moon. PPP solid Earth tide corrections and the positions and residuals that use those corrections inherit the change.
- RTCM 1019, 1041, 1042, 1044, 1045 and 1046 broadcast records use RTKLIB's semicircle-to-radian factor and binary64 scale constants. Converted orbital elements and clock coefficients, and Galileo group delays, can change in their last bits. Broadcast states and solutions based on these RTCM records can also change.
- `spp_inputs_from_rtcm_msm` forms MSM4–7 pseudoranges by converting the whole-millisecond rough range, its remainder, and the fine pseudorange to metres before adding them in RTKLIB's order. The pseudoranges and single-point solutions fed by those inputs can change in their last bits.
- GPS and QZSS CNAV/CNAV-2 positions from `satellite_position_ecef_cnav` and `satellite_state_cnav` follow Orekit 13.1.10 `GNSSPropagator.propagateInEcef` with Hipparchus 4.0.3 bit for bit. Mean motion uses `√(μ/A0)/A0`. Kepler's equation uses Odell and Gooding's starter and two Halley/Newton iterations (`kepler_iterations = 2`). The true anomaly `E + 2·atan(β·sin E / (1 − β·cos E))` keeps `nu`, `phi` and `u` on the mean anomaly's revolution.
- The CNAV/CNAV-2 clock in `satellite_state_cnav` follows Orekit's `ClockCorrectionsProvider`. The polynomial uses `af0 + dt·(af1 + dt·af2)` and `dt_rel_s` uses `-2·(r·v)/c²` on the propagated Earth-fixed state. Both terms contribute to `dt_clock_total_s`.
- When `BroadcastStore` selects CNAV or CNAV-2, including the default `PreferLegacy` fallback, it uses these positions and clocks and Orekit's differentiated Earth-fixed velocity. This changes observables and positioning that use those records. Other broadcast messages retain RTKLIB's 1 ms velocity difference.
- `geodesic_direct` and `geodesic_inverse` follow GeographicLib 2.2's WGS84 angle reduction and rounding, order-6 series, inverse starting guesses, Newton iteration and bisection fallback. `geodesic_direct` returns GeographicLib's endpoint latitude, longitude, and forward azimuth, and `geodesic_inverse` returns its shortest distance and both forward azimuths. Output longitudes and azimuths preserve the reference's signed zeros and signed 180° endpoints. The new geodesic values also feed `Fence` construction, signed boundary distances, planar fast-path eligibility and distances, containment decisions and probabilities, and crossing events and their reported probabilities.
- `nequick_g_stec_tecu` follows JRC NeQuick-G 0.1 bit for bit on the reference rays JRC integrates over the full path in the correct direction. This includes its longitude reduction, MODIP interpolation, solar-activity polynomial, `max` semantics for signed zeros, Gauss–Kronrod segmentation and tolerances, and portable `libm` elementary functions, including `log`. Vertical rays and rays whose closest point lies within 0.1 km of the Earth's centre integrate one profile at the receiver. Benchmark slant TEC moves by up to 11 ULP, and near-vertical rays can change by several TECU. `nequick_g_delay_m` separately converts `40.3e16 * STEC / f^2` to binary64 once, including at frequencies whose square overflows or underflows binary64. Zero TEC retains its sign, and a small positive delay can underflow to positive zero.
- NeQuick-G slant TEC and group delay cover both legs of a ray that passes its closest point to the Earth between the receiver and the satellite, where JRC's unsigned slant distances drop the first leg. Descending rays, vertical or slant, return the TEC along their path in the receiver-to-satellite direction. JRC integrates a descending ray from the receiver down to the satellite, which gives its result the wrong sign, and treats the whole ray as one segment with a tolerance chosen from the satellite height. When both endpoints lie in the same integration band (up to 1000 km, 1000 to 2000 km, or above 2000 km) and JRC accepts the ray, the result is JRC's integral negated, bit for bit. A descending ray that crosses a band boundary and a clear descending ray whose extension passes below the surface, which JRC rejects, are integrated along their path in segments split at 1000 and 2000 km. Obstructed rays, including a vertical ray to a satellite below the surface, and nonpositive endpoint radii return `Error::InvalidInput`. Slant TEC stays finite when squared slant distances overflow. When terms of the solar-flux polynomial overflow with opposite signs, the polynomial is evaluated exactly before clamping, which keeps finite residuals after cancellation.
- `astro::math::least_squares::solve_trf` uses SciPy's trust-region
  reflective iteration with netlib, including for fewer residuals than
  parameters and for rank-deficient Jacobians. Trials with non-finite
  residuals contract the trust region and are retried. Solution parameters,
  residuals, cost, Jacobian, first-order optimality, iteration count, and
  termination status can change. `solve_trf_with` keeps the
  Levenberg-damped solver. `trust-region-least-squares` is updated to
  0.12.0.
- The direct `trust-region-least-squares` defaults for `solve_model`,
  `solve_data_problem`, and serial and parallel leave-one-out and multistart
  use `NetlibNumerics` in place of `NalgebraThinSvd`. Parameters, costs,
  termination status, evaluation counts, and batch cost deltas can change.
  See the [0.12.0 Changed section](../trust-region-least-squares/CHANGELOG.md#changed).
- `astro::math::least_squares::cost` and `hessian_trace` use netlib dot
  products and NumPy's summation order. `normal_covariance`,
  `covariance_from_jacobian`, and `covariance_from_report` use SciPy's SVD
  covariance arithmetic. This can change reported covariance,
  covariance-derived uncertainties, and geometric dilution in static
  positioning, geodetic time-series fits, and orbit determination.
- `cost` returns a finite half-squared norm when the unscaled dot product
  overflows, including `cost([2^512]) = 2^1023`, and `solve_trf` accepts
  such residuals instead of returning an error. Covariance returns the
  finite inverse when a singular value falls at or below SciPy's rank
  threshold, when dividing a singular vector by its squared singular value
  overflows, and when the reduced chi-square exceeds the binary64 range.
- `NetlibNumerics` thin SVD takes `DGESDD`'s QR or LQ path from
  `int(11 min(m, n) / 6)` rows or columns rather than `int(1.6 min(m, n))`,
  and returns zero singular values from the bidiagonal QR iteration as
  positive zeros. This changes default SPP solutions and reduced-orbit fits
  whose residual count lies in that interval. It also uses `DGESDD`'s
  divide-and-conquer bidiagonal SVD above 25 singular values, and blocked
  reflectors and factorizations for large matrices.
- `fit_tle` with the default `XScale::Jac` sums squared Jacobian columns
  pairwise, as NumPy does for SciPy's column-major two-point Jacobian.
  Fitted elements and residual statistics can change in the last bits.
- Cubic SP3 clocks use the values of `scipy.interpolate.CubicSpline` with contraction disabled in the evaluator and Reference BLAS/LAPACK 3.12.1. This covers explicit cubic clock sample sources, their cached interpolants, and store arcs fitted with this release. Last bits can change when the final two node intervals differ or when the spline solve previously fused a multiply and subtract. A three-node sub-arc solves its parabola system by Cholesky when both spacings are 1 s and by LU otherwise.
- For Version 1 and 2 stores, `MmapPreciseEphemerisInterpolant` considers a clock arc for refitting at open when it has three nodes, or four or more nodes whose last two intervals differ. It refits only when a contiguous run of stored clock nodes matches every arc time bit for bit. A matching run whose refit produces non-finite coefficients makes the store fail to open. Refitted arcs agree with the cubic clock sample source. Other arcs use their stored coefficients, which can preserve different last bits in older stores. Version 2 keeps its 4.3.0 format. A 4.3.0 reader opens a sample-backed Version 2 store written now and reads its coefficients as stored.
- A receiver whose RTKLIB geodetic height is at or below `-RE_WGS84` has no local frame. This includes the geocentre and receivers within about `4.66e-10` m of it. `azimuth_elevation_rtklib` returns two NaNs in place of its former zenith angles. `try_azimuth_elevation_rtklib`, `visible`, `visibility_series`, `passes`, `dop_at_epoch` and `dop_series` return `DopError::InvalidInput`. Observable predictions that use local angles and construction of `EmissionMediaReceiverContext` return `ObservablesError::InvalidInput` for `receiver_ecef_m` with `ObservablesInputErrorKind::OutOfRange`. See [Fixed](#fixed) for the affected predictions and the angle-free paths. `rtk::apply_elevation_mask` now returns `DoubleDifferenceError::InvalidInput` for a nonzero base in this region, such as `(1e-10, 0, 0)` m, where 4.3.0 assigned zenith elevation. The exact geocentre was already rejected in 4.3.0.
- `dop_rtklib` returns zero DOPs for a NaN elevation mask, which previously admitted every pair above the horizon.
- Where the astronomical-unit offset vanishes or overflows, `itrs_to_topocentric` and `itrs_to_topocentric_skyfield` take the displacement from the station's `geodetic_to_itrs` position in kilometres. Results from the astronomical-unit offset keep Skyfield's bits.
- IAU 1982 Greenwich sidereal angles normalize the turns before conversion to radians. This can change pre-J2000 pass elevations, TEME transforms and `greenwich_mean_sidereal_time_radians_from_j2000_seconds`.
- SPK-backed `almanac::seasons`, `almanac::moon_phases`, and `almanac::planetary_events` use Skyfield 1.54's discrete TT search and apparent ecliptic longitude, evaluating the SPK at split TDB dates. Season and phase times, planetary conjunction and opposition times, and planetary event elongations now reflect that search, with the nine terms of each ecliptic rotation entry summed in NumPy's `einsum` order without compensation, with event times kept within the requested window. A light time that has not settled within ten updates returns `AlmanacError::Frame`. The analytic Sun and Moon series remain available.
- SPK-backed lunar eclipses from `almanac::lunar_solar_eclipses` are those of Skyfield 1.54's `eclipselib.lunar_eclipses`, with `step_seconds` and `time_tolerance_seconds` as its search step and tolerance. The search finds the maxima of the angle between the Moon and the aberrated Sun seen from the geocentre, sampling from one step before the window to one step after it and refining each bracket at four points; each maximum is classified against an umbra and penumbra formed from the Earth's parallax enlarged by 1.01, the Sun's parallax and its semidiameter, without the arcsine. Lunar `time_maximum`, `kind`, `magnitude` (umbral for partial and total eclipses, penumbral for penumbral ones), `uncertain`, and `moon_latitude_deg` (Skyfield's apparent ecliptic latitude at the maximum's TT) change, and the search reads the kernel up to one step beyond each end of the window. Where the kernel does not cover the sample one step beyond an end, which Skyfield refuses, that sample is left out, every other sample stays on Skyfield's grid, and a maximum between that end and the second sample in from it is found by golden-section search to the tolerance. Where the last segment the kernel holds for a body pair, which Skyfield reads, is of another type or frame or has an index for the date that jplephem refuses, the state is read from the segment `Spk::spk_state` selects, or composed in J2000 as `Spk::spk_state_in_frame` composes it, so a kernel that splits a body pair across segments, as DE441 does, is read across the split. Solar eclipses, which Skyfield does not search for, and every eclipse from the analytic source are unchanged.
- SPK-backed `almanac::meridian_transits` and `almanac::meridian_transits_with_validity` use Skyfield 1.54's `almanac.meridian_transits` searched with `find_discrete`, with `step_seconds` and `time_tolerance_seconds` as its `step_days` and `epsilon`. A transit is where the station's right ascension of date, less the target's apparent topocentric right ascension, crosses zero (upper) or pi (lower), with IAU 2000B nutation and UT1 from the embedded table's delta T at each TT. Transit times and kinds change, and `altitude_deg` is Skyfield's `altaz()` altitude at the transit's TT with IAU 2000A nutation. Under `ValidityMode::Strict` the window's ends pass the UT1 policy; under `ValidityMode::Permissive` every instant the search reads does. The analytic Sun and Moon search is unchanged.
- With default search controls, `find_passes` and its batch, preinitialized satellite, and validity adapters use Skyfield 1.54's orbital-period sampling and 0.5 s event refinement. `predict_passes` and its adapters use the same horizon search before filtering by peak elevation. Returned rise, set and culmination times and peak elevations can change. The default `PassPredictionOptions::step_seconds` and `PassFinderOptions::time_tolerance_seconds` are now 0, a value 4.3.0 rejected, and zero selects this search. `PassFinderOptions::coarse_step_seconds` defaults to 4320 s and caps its sampling interval. Positive values keep their 4.3.0 meanings: a positive `step_seconds` selects the fixed-step scan, and a positive `time_tolerance_seconds` selects the adaptive crossing scan refined by bisection. An undefined propagation sample interrupts an open pass.
- Default pass searches use exterior samples one sampling step beyond the requested endpoints to bracket maxima near them. Permissive searches use long-term UT1 for exterior samples beyond the table and report the first departure. Strict searches leave out an exterior sample beyond the table, keep every other sample, and find an interior crest beside it by golden-section search between the window end and the second sample in from it. A satellite at the mask at the window start opens a pass only when rising, one that falls to the mask exactly at the window end closes its pass there, and a rise tied with culmination counts as the start of a grazing pass.
- `ils::lambda_ils_search` reports RTKLIB's decorrelated best and runner-up residuals and uses its ordering of tied candidates. The ratio and fix verdict follow those residuals, including in RTK and PPP integer ambiguity resolution. Positive covariance pivots below the bounded solver's threshold can participate in LAMBDA, and the search can recover candidates past RTKLIB's initial distance ceiling. `ils::bounded_ils_search` and `ils::lambda_ils_search` recover finite covariance and inverse covariance entries when summing two entries before averaging would overflow. Their scores and ratio use the recovered entries. From `2^52` cycles, LAMBDA preserves the integer vector the search scored, including odd coordinates such as `4503599627370497` that could change during the back-transform in 4.3.0. Both `bounded_ils_search` and `lambda_ils_search` now report `f64::MAX` when the ratio of a finite runner-up score to a positive best score exceeds the binary64 range. This keeps the passing verdict for every finite threshold. The separate zero-best-score case is unchanged. See the integer-vector and ratio fixes under [Fixed](#fixed).
- `second_of_day_from_instant` reduces split Julian dates to the current day before converting the fraction to seconds. The compact Galileo formula in `ionosphere_delay` with `IonoModel::GalileoNequickG` uses the corrected second of day in the supplied instant’s own time scale, so its delay can change. `klobuchar` and the `IonoModel::Klobuchar` arm use RTKLIB `time2gpst` arithmetic to form seconds of week from the GPS origin in that same scale. Supplying the same physical instant as UTC and GPST can give different delays in either model. `klobuchar_native` still takes a caller-supplied second of day.
- For extreme profiles, the exponential wet delay shared by `zwd_zenith_wet_delay`, `tropo_zwd_delay_xyz` and `tropo_zenith` with `TropoModel::ZwdAltitudeScaled` recovers finite delays when the exponential factor alone overflows or underflows. A zero sea-level delay retains its sign, even when the exponential would overflow.
- `tides::ocean_tide_loading` evaluates RTKLIB's HARDISP model, 342 harmonics with nodal sidebands, in place of ARG2 for every supported year. RTKLIB evaluates HARDISP from 1970 through 2099. Outside those years the default keeps the same arithmetic, with GPS − UTC zero before 1980 and held at the last tabulated leap second after the table ends, so the model does not change at 1970-01-01 or 2100-01-01. Station displacement and PPP ocean loading retain the input civil hour, minute and fractional second through evaluation. Ocean loading vectors and total station displacements reflect the HARDISP harmonics, as do PPP ocean loading corrections and the corrected observation models that consume them.
- `GeoidGrid` values loaded from NGA EGM2008 rasters use PROJ's radian indexing and separate multiply-add interpolation for scalar and batch undulations in degrees and radians. The corresponding orthometric and ellipsoidal height conversions use these undulations. Finite latitudes outside a regional grid still clamp at its edges. The longitude rules below apply after that latitude clamp. Default scalar and batch lookups and floating-point height conversions return NaN for either infinity in latitude or longitude, on EGM2008 and other grids and through both zero-setup lookup families. See [Fixed](#fixed) for the separate checked PROJ and terrain errors.
- Every other geoid grid interpolates as PROJ 9.3.0's vertical-grid shift does, as EGM2008 grids do: the grid extent and reciprocal spacing in radians with PROJ's `DEG_TO_RAD`, cells indexed from the southwest node, and the four corner terms accumulated in southwest, southeast, northwest, northeast order with each multiplication and addition rounded separately. In 4.3.0 these grids interpolated in degrees, longitude first. `GeoidGrid::undulation_rad` equals `GeoidGrid::undulation_proj_rad` with `ProjVgridshiftArithmetic::SeparateMultiplyAdd`, the value PROJ's inverse step subtracts, at every longitude within the grid's columns, at every longitude on a full-world grid whose columns repeat after exactly one turn, and at every longitude PROJ's extent test places in a regional grid. `GeoidGrid::undulation_deg` is `undulation_rad` at both coordinates multiplied by `DEG_TO_RAD`. This changes, by rounding, the zero-setup `egm96_undulation`, `egm96_undulations_rad`, `egm96_undulations_deg`, `geoid_undulation`, `geoid_undulations_rad` and `geoid_undulations_deg`, and `GeoidGrid::undulation_rad`, `undulation_deg`, `undulations_rad` and `undulations_deg` on grids from `GeoidGrid::new`, `from_text`, `from_egm96_dac` and `from_proj_egm96_gtx` and on `egm96_grid`. A lookup at a node can differ from the node's sample by rounding. A full-world grid whose last column repeats its first meridian reduces a longitude outside the grid with PROJ's `adjlon` and adjusts it by a full turn if needed to select the meridian within the grid. The centered coarse 30-degree grid behind `geoid_undulation` keeps the 4.3.0 meridian. On a grid laid out from 0° to 360° with samples `[0, 10, 20, 30, 0]` m every 90°, the default now reads the 270° column for both −90° and +270°. Both inputs previously selected the 360° column through the 450° period, so the undulation moves from 0 to 30 m. For ellipsoidal heights at +270°, PROJ’s raw forward step adds 0 m after reducing to −90°, and Sidereon adds 30 m after mapping back to 270°. PROJ's raw inverse step wraps outside longitudes by the column count and can read another column, including the 360° column for −90° on this grid. On the coarse grid its result differs by 84 m at 30.3 degrees north, 719.3 degrees east. On every regional grid, including EGM2008 windows, a longitude one turn east or west of the grid that PROJ's extent test places in it is evaluated at that longitude as PROJ evaluates it, in place of being normalized in degrees first; for windows within `[-180, 180]` degrees that changes those undulations by rounding. A longitude two or more turns from a regional grid, which PROJ's extent test refuses, is reduced with PROJ's `adjlon`, as PROJ's forward step reduces it, and evaluated there where the extent test then places it in the grid, in place of being normalized in degrees; for windows within `[-180, 180]` degrees that also changes those undulations by rounding. Within the extent a query can move by as much as a column difference: on identical `[0, 10]` m rows spanning 230°–240°, the default at 235° moves from the western sample (0 m) to about 5 m. In a 170°–180° window, −180° can move from the western to the eastern sample. The checked `undulation_proj_rad` in 4.3.0 applied its extent test directly to the supplied radians. Any other longitude outside the extent is normalized in degrees and clamped to the grid's western or eastern edge. If converting a finite radian longitude to degrees overflows during this fallback, the undulation can be NaN. For example, `undulation_rad(0.0, 1e308)` returns NaN on a regional grid spanning 10°–20° east. On a regional grid whose western edge is at or beyond 180 degrees, that clamp now takes the western edge one turn further west, as PROJ reads the header, so a normalized longitude east of the grid's eastern edge clamps to the eastern edge, where 4.3.0 clamped every out-of-grid longitude on such a grid to the western edge. On a 230 to 300 degree east crop these are the normalized longitudes from -60 to 180 degrees. The undulation there changes by the difference between the grid's edge columns: on the 237 to 238 degree EGM2008 window at 37.5 degrees north and 170 degrees east it is -32.256 m where 4.3.0 gave -34.479 m. The orthometric and ellipsoidal heights there change with it. Orthometric heights `H = h − N` subtract the default undulation. Ellipsoidal heights `h = H + N` add the default undulation after PROJ's `adjlon` reduction, including the within-grid meridian adjustment for repeated columns described above. The height conversions change with the undulations: `egm96_orthometric_height_m`, `egm96_ellipsoidal_height_m`, `orthometric_height_m`, `ellipsoidal_height_m`, the `GeoidGrid` orthometric and ellipsoidal height methods, `OrthometricHeightM::to_ellipsoidal_height_deg` and `to_ellipsoidal_height_rad` with either `TerrainGeoidModel`, and `MmapTerrain::ellipsoidal_height_m`, `ellipsoidal_height_m_with_options` and `ellipsoidal_height_m_with_model`.
- Multi-system positioning DOP inverts the weighted normal matrix as NumPy's `linalg.inv` does with Reference LAPACK 3.12.1: `DGESV`, with the recursive `DGETRF2` partially pivoted LU and the `DGETRS` triangular solves. GDOP takes NumPy's pairwise trace. GDOP, PDOP, HDOP, VDOP, reference-clock TDOP, and every per-system TDOP change by rounding. GDOP rounding can change SPP's coarse-candidate tie-break when satellite count and residual RMS are equal.
- Single-clock DOP inverts the weighted normal matrix through the multi-system DOP path with one clock column: the matrix accumulates `w * (h_i * h_j)` satellite by satellite, as NumPy's `a += w * np.outer(h, h)` does, and is inverted as NumPy's `linalg.inv` does with Reference LAPACK 3.12.1 `DGESV`, in place of the 4×4 cofactor expansion. `dop` and single-clock multi-system DOP agree bit for bit. The inverse is formed at unit weight scale, or where that is not finite with weights divided by the power of four `4^k` with the largest weight in `[4^k, 4^(k+1))`, an exact scaling of the normal matrix wherever no product is subnormal, in place of 4.3.0's division by the largest weight for a largest weight outside `[1e-50, 1e50]`. GDOP, PDOP, HDOP, VDOP and TDOP from `dop` and `dop_with_convention` change by rounding, as do the cofactor and position blocks of `geometry_cofactor` and `geometry_cofactor_with_convention`, `position_covariance_from_geometry_m2`, `error_ellipse_from_geometry`, and `dop_from_design_rows` and `geometry_cofactor_from_design_rows` for three position columns, including `source_localization::source_dop` and `source_crlb` for three-dimensional sources. The change reaches weighted and light-time `dop_at_epoch` and `dop_series`, PPP RAIM `protection_levels` and `protection_levels_with_weights`, single-system SPP `ReceiverSolution::dop` and `system_tdops`, `ReceiverSolution::rtklib_single_clock_dop`, the GDOP and PDOP gates of solution validation and `fde_spp` at their thresholds, and SPP's coarse-candidate GDOP tie-break.
- Single-clock DOP and cofactors no longer refuse a full-rank geometry whose normalized normal matrix has an elimination pivot at or below `64 * f64::EPSILON`. `dop`, `dop_with_convention`, `geometry_cofactor`, `geometry_cofactor_with_convention`, `position_covariance_from_geometry_m2`, `error_ellipse_from_geometry`, and `dop_from_design_rows` and `geometry_cofactor_from_design_rows` for three position columns now return `DopError::Singular` only for design rows that are rank-deficient in exact arithmetic, where none of the evaluations below gives finite DOPs, or, for the cofactor helpers, where the cofactor from the evaluation the DOP takes overflows. Inputs that 4.3.0 reported as `Singular` because of that pivot now return NumPy's `DGESV` values. Where that inverse at the caller's weights is finite but has no DOP because its trace, `qE + qN + qU`, `qE + qN`, `qU` or clock variance is negative, the DOP scalars come from the column-scaled QR solve of the weighted design that multi-system DOP uses, with no second inverse at rescaled weights. The QR solve is also taken where the inverse, one of those variances or a DOP scalar is not finite both at unit weight scale and with weights divided by that power of four, or where the rescaled inverse has no DOP, as when the normal matrix loses a design column to underflow or the caller's inverse overflows on a geometry where it has negative variances. The QR solve factors the design with each weight's square root divided by the square root of the same power of four, which is exact, or, where the smallest root would then be subnormal, by a smaller power of two that puts the smallest root in `[2^-969, 2^-968)`, so every positive weight's root is normal. Where the largest magnitudes of the weighted rows span more than 2, the Householder reduction pivots completely, exchanging rows and columns so that each step takes the largest remaining magnitude as its pivot; otherwise it reduces the rows and columns in the caller's order. It forms the inverse of the triangular factor in arithmetic with binary64 rounding and an unbounded exponent, and divides its rows by the column scales and by that power of two before rounding them to binary64, which gives the bits of a binary64 solve against the inverse of that power of two times the identity wherever every intermediate of that solve is zero or normal. DOPs at weights `4^j w` are the DOPs at `w` times `2^-j` bit for bit wherever nothing is subnormal or overflows, on either solve. Where a root is below about `2^-1022` times the largest, the reflector entries that carry its row are subnormal, so those DOPs lose precision as the span grows. The QR solve gives no finite DOPs where a DOP or an entry of the inverse factor passes the binary64 range, or where rounding in the Householder reduction leaves a zero on the diagonal of the triangular factor, as it can for nearly dependent rows. The cofactor helpers take `Q` and the ENU or rotated position block from the same evaluation as `dop` and `dop_from_design_rows`: NumPy's inverse wherever the DOP is NumPy's, with the inverse and its rotated block divided by the power of four where the weights were divided by it, and otherwise `B B^T` for the inverse triangular factor `B` of the QR solve, with the position block `(R B_pos) (R B_pos)^T` formed from the rotated position rows of `B` whose norms give HDOP and VDOP. On the QR solve every variance is a sum of squares, `error_ellipse_from_geometry` returns the ellipse of that block, and `position_enu` equals `rotate_covariance_ecef_to_enu_m2` of `position_ecef` only in exact arithmetic. A cofactor that overflows stays `Singular` even where its DOPs are finite. `dop_from_design_rows` with three position columns forms its scalars as `dop` does, so the rows `[-e_x, -e_y, -e_z, 1]` with an ECEF-to-ENU rotation give `dop`'s values bit for bit. Where its weights are rescaled, it divides them by that power of four and each square root by the root of that power of four, which is exact, in place of dividing the cofactor by the largest weight before taking roots, so its values change by rounding. Where the cofactor overflows but the DOPs are finite, as for weights near `1e-310`, it returns those DOPs in place of `Singular`. Where its rotated position block overflows, it returns the scalars of the later evaluations or `Singular`, in place of `InvalidInput` for `position_rotated`. On valid inputs, `dop` and single-clock multi-system DOP return the same values or both return `Singular`. The change reaches weighted and light-time `dop_at_epoch` and `dop_series`, PPP RAIM `protection_levels` and `protection_levels_with_weights`, single-system SPP `ReceiverSolution::dop`, which is `None` only for a rank-deficient geometry or one without a finite DOP, and `source_localization::source_dop` and `source_crlb` for three-dimensional sources. Constant-elevation and horizon-only geometries whose rounded ECEF lines of sight have rank 4 now return NumPy's finite values in place of `Singular`.
- ARAIM protection levels on an axis whose integrity allocation is zero (`phmi_hor` or `phmi_vert`) are `+Inf`, MAAST's `-norminv(0)`, in place of 0 m, for every `AraimAlgorithm` in `araim`, `araim_with_algorithm` and `araim_detailed`. A zero allocation sets no requirement on its axis, so availability is unchanged: a horizontal-only allocation stays available, with an infinite VPL.
- The confidence ellipses in `dop` and `integrity` (`error_ellipse_2x2`, `error_ellipse_2x2_unit`, `horizontal_error_ellipse`, `error_ellipse_from_geometry`) follow NumPy's `linalg.eigh` through LAPACK `DSYEVD`, including its scaling of matrices whose largest entry lies outside `[2^-485, 2^485]`. The confidence scale is SciPy's two-degree chi-square quantile, Cephes `igami`, through `quality::chi2_inv`. The scale, semi-axes, and orientation change. Equal eigenvalues select axis 1, so a circular block has orientation `pi/2`. Zero confidence gives a zero scale. Where `DSYEVD` scaling takes the smaller variance to zero, the minor axis is zero. The same eigendecomposition changes `error_metrics` horizontal ellipses, `horizontal_radius_at`, CEP, R95, R99, DRMS, 2DRMS, and the SBAS horizontal semi-major axis (`d_major_m`) and protection level (`hpl_m`). Direct 2x2 ellipse calls and `horizontal_error_ellipse` now reject a supplied horizontal block that is not positive semidefinite, including `diag(1, −f64::EPSILON)`, where 4.3.0 could give a zero minor axis. Internally projected or rotated blocks retain their tolerance for small negative eigenvalues. See [Fixed](#fixed) for the public errors.
- `error_metrics` 3x3 symmetric eigensolves use scaled cyclic Jacobi, and full-rank `spherical_radius_at` and `sep_m` integrate in scaled whitened spherical coordinates and evaluate upper-tail probabilities from the complementary survival function, which can shift 3D radii and MRSE (especially in the upper tail near `1.0`).
- `quality::normality` follows NumPy and SciPy 1.18: pairwise summation and SciPy's evaluation order for biased and bias-corrected skewness, Fisher and Pearson kurtosis, and the mean and variance in `moments`. The Jarque–Bera statistic uses SciPy's centered moments. Its p-value is Cephes `chdtrc(2, statistic)` in place of `exp(-statistic/2)`, and is zero for statistics above about 1432.7, where the Cephes density factor falls below `exp(-MAXLOG)`. Shapiro–Wilk uses SciPy's AS R94 `swilk` coefficients, statistic, and tail approximations, including the exact three-sample distribution.
- `observation_qc` and `observation_qc_with_options` form per-satellite and per-system signal-strength means and sample standard deviations with Neumaier-compensated sums. Tied extrema keep the first sample and its sign.
- Parsed SP3 products evaluate positions with RTKLIB's `pephpos` in `Sp3::position`, `Sp3::position_at_j2000_seconds`, `Sp3::position_at_epoch_query` and the `Sp3` ephemeris-source implementations: eleven-epoch Neville interpolation in metres after Earth-rotation correction, offsets formed from separate whole and fractional seconds, `readsp3b`'s epoch filter, and a default product stencil that permits up to 900 s of extrapolation beyond the retained product epochs. With at least eleven retained product epochs, the default checks that limit before consulting the satellite's records. The default stencil spans gaps in the product's epoch axis when all eleven stencil epochs hold the satellite's orbit, including when the default gap threshold factor of 1.5 is supplied explicitly. Beside a satellite outage or with a non-default factor, the fallback selects a contiguous run of the satellite's own records. Outside the satellite's span, a query must lie within one nominal spacing of the nearest endpoint. Within a gap, the query must lie within one nominal spacing of an edge. The nominal spacing is the smallest interval between the satellite's orbit records. The next run takes precedence when it is within that spacing. If the selected run has fewer than eleven nodes, the fallback refuses the query even if the other run could supply a complete stencil. Records with a `±999999.999999` coordinate sentinel (or an all-zero coordinate vector) are treated as having no orbit node on the default path; opt-in `Sp3::position_rtklib` retains RTKLIB's zero substitution for sentinel coordinates.
- Parsed SP3 product clocks are linear between adjacent records and hold the edge record's clock outside them, as in RTKLIB, replacing the per-arc cubic spline. A missing clock, including a signed missing-value sentinel, gives no clock estimate, and so does an interval that ends at a clock event. Beside an orbit outage, the satellite's own records, including clock-only records, bracket the query independently of the orbit nodes.
- `PreciseEphemerisInterpolant::from_sp3` and mapped stores written by `Sp3::precise_interpolant_store_bytes` evaluate with the same default RTKLIB `pephpos` orbit and linear clock recipe as a parsed `Sp3`, matching parsed `Sp3` bit for bit across whole-product gaps, 900 s extrapolation with a complete product stencil, outage fallback, and UTC leap-second labels. Version 1 and 2 mapped stores and explicit cubic clock constructors retain per-arc SciPy cubic clock splines. The sample-orbit entry below describes node selection, gap policies and the conversion of stored kilometre nodes.
- SP3 continuity inspection (`check_continuity`, `StencilExtent::for_sp3`, `InterpolationNodes::for_sp3`, `ContinuityReport::verdict_for_window`, `MergeContinuityReport::violations_influencing`, `MergeContinuityReport::verdict_for_window`, and `MergeReport::continuity_verdict_for_window`) retains fractional-second SP3 record epochs without whole-second truncation and tracks the nodes the default parsed `Sp3` evaluator actually reads, including eleven-node stencils spanning whole-product epoch gaps, up to 900 s extrapolation beyond the retained epochs, and outage fallback to each satellite's own records.
- UTC SP3 products keep a leap-second label distinct from the following midnight in parsed records and `Instant` queries, on a continuous GPS time axis. `Sp3::declared_start_j2000_s` now reads the header line-1 label under the product time system, like the body records. For GPS, `2016-12-31 23:59:60.5` now gives `None`, where 4.3.0 returned `Some(536500800.5)`. The same header label in UTC is valid. See [Fixed](#fixed) for the exact-validation diagnostic.
- SPP, static positioning, scenario generation, and tight GNSS-INS code prediction (`RangeRecipe::RtklibSatpossPseudorange`) place each transmit epoch for every `EphemerisSource` (SP3, cached and mapped SP3, broadcast, SSR, SBAS, and observable sources) with two RTKLIB `timeadd` operations. First they subtract `P / c` from the receive epoch's binary64 fraction and carry into the whole seconds, then they read the placement clock there using the record selected at reception. They subtract that clock from the new fraction with a second carry. The two operations replace exact binary subtraction and can shift broadcast, SBAS, SSR, or scalar-epoch states evaluated near a reference epoch, zero crossing, or binary64 epoch midpoint. Placement requires signed 64-bit whole seconds, a coverage limitation relative to 4.3.0's exact queries. For an exact receive epoch, the conversion starts with its binary64 estimate. A receive epoch at `2^63` s since J2000, or an exact epoch whose estimate reaches it, such as `ExactEpoch::new(i64::MAX, 0)`, rejects the row as `RejectionReason::NoEphemeris` before reading the placement clock. At the lower end, `ExactEpoch::new(i64::MIN, 0)` also rejects a row before the clock read, since the first subtraction for a 20,000 km code needs a carry of −1. The 4.3.0 exact placement could form a clock query for either receive epoch. At large in-range epochs the residual from the estimated whole second can exceed one second. For example, at `2^60 + 63` s it starts at 63 s, which changes the placement-clock query’s fractional bits for a 20,000 km code. An out-of-range second carry rejects the row after the clock read. With too few usable rows the solve returns `SppError::TooFewSatellites`. Standalone `dgnss::pseudorange_corrections` still uses the two scalar binary64 subtractions. `dgnss::solve_position` places base states by exact binary subtraction and rover states by the split `timeadd` recipe using raw rover codes. Corrected rover codes feed the residuals. PPP and RTK continue to form transmit epochs directly in binary64 seconds.
- The changed SP3 states feed observable ranges, Doppler and velocity solves, SPP and static transmit states, DGNSS corrections, attitude sampling, PPP satellite-clock, antenna and phase wind-up corrections, Earth-fixed orbit scoring, broadcast comparisons, and reduced-orbit fits to parsed SP3 records. Inertial orbit scoring takes the reference clock between records from the same linear product clock, and a UTC `PredictedSp3` source without a record at the scored epoch uses the default evaluation.
- `geometry::visible` forms azimuth and elevation with RTKLIB's receiver geodetic frame and line of sight. `visible`, `visibility_series`, default `dop_at_epoch` and default `dop_series` only need satellite positions at reception. In 4.3.0 those paths required velocity or neighboring position samples for `predict`. These paths exclude satellites whose positions lie inside RTKLIB's WGS84 radius, and that DOP uses RTKLIB's ENU normal matrix and scaled-pivot inversion in the supplied satellite order through an iterator without the public `try_dop_rtklib` slice's 204-pair limit. Weighted and light-time DOP still use `predict`. Visible azimuths stay in `[0, 360)`: where RTKLIB's azimuth equals `2 pi`, the azimuth is zero.
- The IAU 2000A nutation angles and complementary equinox terms sum each argument row and coefficient column separately with fused multiply-adds from positive zero, as Skyfield 1.54's NumPy `dot` calls evaluate through Reference BLAS. `skyfield_iau2000a_radians` and `skyfield_equation_of_the_equinoxes_complimentary_terms` can change in the last bit. Greenwich mean sidereal time wraps the Earth rotation arguments before combining them. The default GCRS-to-ITRS matrix and Greenwich apparent sidereal time follow Skyfield 1.54's frame products and angle conversions. This changes the corresponding Earth orientation matrices, position and velocity transforms, mean-of-date-to-ITRS rotation and its analytic Sun and Moon positions, local directions, illumination and event inputs.
- The default TEME/GCRS transforms rotate positions and velocities in astronomical units and days. WGS84 station positions are evaluated in astronomical units before conversion to kilometres. The inverse transform uses the WGS84 radius in metres to form its astronomical-unit scale. Satellite look angles (including arcs, coverage grids and batches), ground tracks and visibility lists use the same per-epoch geometry. Pass searches use the updated elevations, including `90` degrees directly overhead. GCRS states, transported covariances, and propagated collision-probability outputs in TCA and conjunction calculations use the revised frame transforms.
- The typed WGS84-to-ITRF conversion inherits the revised forward transform. Simulated GNSS receiver positions and velocities at geodetic waypoints, their observables, and downstream position, velocity and covariance estimates can change.
- The revised Earth-fixed analytic Sun and Moon positions feed PPP wind-up, satellite antenna phase-centre offsets, and solid Earth tide displacement. PPP corrections and the position and residual estimates that use them can change.
- Full SPK and supplied-state observations use split TDB for Chebyshev interpolation and light time, barycentric addition in astronomical units, solar and terrestrial deflection, aberration on the relative position vector, and Skyfield 1.54's true-of-date rotation. Astrometric, apparent, ecliptic, horizontal and hour-angle outputs reflect that geometry. Full-chain `Observation::hour_angle_deg`, `Observation::hour_angle_hours`, and SPK `TopocentricApparent::hour_angle_deg` follow Skyfield 1.54's wrapping on `[-180, 180]` degrees and `[-12, 12]` hours and can return `-180` degrees (`-12` hours) as well as `+180` degrees (`+12` hours) at lower culmination, while reduced analytic Sun and Moon observations remain on `(-180, 180]` degrees and `(-12, 12]` hours. Optional Bennett refraction iterates on observed elevation. SPK-based almanac coordinates and event inputs use the same apparent-place reduction.
- `inline_mxmxm` uses the ordered binary64 sum of the nine terms in Skyfield's triple matrix product.
- Reduced-orbit ECEF positions and velocities rotate the metre-based state directly. ECEF position, velocity and drift outputs, including piecewise and source-backed evaluations, use the revised frame. Default ECEF-fed fits and their residual statistics use the revised input rotation. `drift`, `drift_with_validity`, `piecewise_drift`, `piecewise_drift_with_validity`, and source-backed drift evaluations sum squared errors pairwise, as NumPy does, for RMS drift.
- `angles::angular_separation`, `angular_separation_coords`, and `position_angle` use ERFA 2.0.1's cross-product, dot-product, and spherical bearing arithmetic, including signed zeros. Vector separation rescales extreme finite directions when the cross-product norm or dot product loses precision, including oblique directions whose cross product underflows to zero. Position angle is zero for coincident directions and reports an error for antipodal directions.
- `iod::gibbs` and `iod::hgibbs` use Netlib dot products for the velocity and angle calculations. Gibbs accepts nonzero `D` and `N` below the former `1e-6` magnitude floor and rejects `D` and `N` whose directions form a right or obtuse angle. `iod::gauss_angles` uses pivoted LU, Netlib matrix products, and Vallado's range reconstruction order. It refines the largest positive real polynomial root and returns an error when the radius is absent or outside the supported range. These changes can move the returned middle position and velocity. Orbit and orbit-parameter fits that use a Herrick–Gibbs seed can also change.
- `lambert::battin` uses Vallado's power, normalization, and continued-fraction arithmetic order, changing the transfer velocities at both endpoints. Negative revolution counts return `LambertError::DegenerateGeometry`. Near-collinear endpoints with a nonzero cross product determine the transfer plane. Below the `1e-10` sine cutoff, and in the recovery solver, `r1 x r2` is computed with fused multiply-add compensated differences of products, so off-axis endpoints within a few ULP of collinear keep their transfer plane, angle, and chord geometry instead of failing with `DegenerateGeometry` or returning a velocity out of the endpoint plane or on an unbound orbit; only exactly collinear endpoints use the 180-degree `v1` plane or are rejected. Cross-product norms for `r1 x r2` and the 180-degree transfer-plane vector `r1 x v1` fall back to `hypot` whenever the squared norm is not normal, recovering finite transfers where squared cross products overflow or underflow. Standard and low-energy solves always run at least one iteration so initial guesses near `x = 10` do not fail with `NonFiniteValue`. When endpoints are near parallel or the reference path hits non-finite intermediates, enters the negative-`b` high-energy branch, collapses `x` to a non-positive root in the high-energy branch, or fails to converge, the solver recovers with the exact universal time-of-flight equation and cancellation-free radial/tangential velocity reconstruction instead of refusing the transfer, shifting the minimum-energy time of flight, or returning an unphysical or parabolic velocity inside `Ok`.
- `atmosphere::gtd7`, `gtd7d`, `nrlmsise00`, and `nrlmsise00_with_lst` report an error if any density or temperature is non-finite. With switch 15 disabled below 72.5 km, `gtd7` and `gtd7d` derive the mixed-nitrogen boundary density from the current inputs and return the resulting lower-atmosphere densities. At the 32.5 km lower-stratosphere boundary, `gtd7`, `gtd7d`, `nrlmsise00`, and `nrlmsise00_with_lst` populate the lower-stratosphere spline nodes from the current inputs and return finite densities and temperatures.
- Delta T within the UT1 table uses Skyfield's slope-first interpolation, which can change a rounded Delta T or UT1 result.
- `evaluate_type21_state` and `Spk::spk_state` report an error for a non-finite Type 21 interpolant.
- Single-point positioning and single-epoch static positioning whiten the settled selection by pseudorange standard deviation and apply RTKLIB's scaled-pivot least-squares step. This can change the reported position, clocks, iteration count, selection, residuals, variances, and geometry diagnostics, including for RINEX and batch solves. Downstream changes can include Doppler velocity estimates, quality validation and `fde_spp` detection and exclusions, and fusion estimates fed by SPP.
- `IntegratorOptions::default().method` is `Some(IntegrationMethod::Automatic)`, so adaptive propagation through `StatePropagator`, `PropagationConfig::new`, `propagate_states`, and `propagate_variational` uses Dormand–Prince 8(5,3) with Orekit 13.1.10's `NumericalPropagator` configuration by default. `abs_tol` is the position tolerance in kilometres, from which the integrator derives Orekit's Cartesian velocity and relative tolerances for the initial orbit. The initial step is selected automatically as in Hipparchus, evaluating its Euler probe at the requested arc end only if an unbounded probe fails (such as outside Earth-orientation or ephemeris coverage). Forces are evaluated in SI at split TT and summed in registration order with the central attraction last, and apparent-disc eclipse boundaries are located during the integration. Dormand–Prince 8(5,3) TDB entry points (`propagate_to`, `ephemeris`, `propagate_covariance`, `propagate_state_with_covariance`, and `state_transition_matrix_to`) form elapsed TT from the sum-to-product difference of the TDB−TT series so millisecond offsets match Orekit, while `VariationalEpoch::from_tdb_seconds`, DP54, and RK4 keep their 4.3.0 conversion. Positions, velocities, accepted step epochs, and step and evaluation counts change; the tested trajectories (including slow-velocity short arcs, millisecond offsets, EGM96 with third bodies and relativity, and empirical acceleration before zonal and third-body forces), accepted step and evaluation counts, and transition matrices match Orekit bit for bit, forward and backward, including dense output and a sample on a step boundary. `ephemeris`, `propagate_states`, and `propagate_variational` sample each run of epochs in one direction from one continuous arc. `PropagationResult::dense` is available only with DP54. Under Dormand–Prince 8(5,3) (including `Automatic`), `min_step = 0.0` is accepted (matching `DormandPrince853::integrate`) and `min_step > max_step` returns `PropagationError::InvalidInput`, whereas 4.3.0 DP54 rejected `min_step = 0.0` and did not check `min_step > max_step`; `abs_tol`, `rel_tol`, `initial_step`, and `max_step` still require finite positive values. `IntegratorOptions::method = None` keeps its 4.3.0 meaning. Set it to `Some(IntegrationMethod::DormandPrince54)` for the 4.3.0 adaptive integrator and kilometre force kernels, or select `IntegratorKind::Rk4` or `Some(IntegrationMethod::RungeKutta4)` for fixed-step RK4.
- An explicit `IntegrationMethod::DormandPrince853` in propagation, and in `OrbitParameterEstimator::ColumnScaled` fits, uses the same SI integration in place of 4.3.0's kilometre force kernels with `abs_tol` and `rel_tol` on every component.
- The default integration also changes state-transition matrices, parameter sensitivities, covariance ephemeris states and covariances, and the reentry times, states, and altitudes returned by the decay estimators. Covariance transport uses transition matrices sampled from the same arc as the node states, so intermediate output nodes leave the terminal covariance without process noise unchanged. Automatic integration in the decay estimators can take steps below `min_step` at the drag cutoff to locate reentry. Encounter covariances and collision probabilities from `TcaPropagatedCovarianceOptions::new` and `TcaPropagatedCovariancePcOptions::new`, state-only precise orbit fits with `OrbitFitOptions::default()` (fitted states, iteration counts, covariance and geometry diagnostics, residuals, and residual ledgers), and UT1 departure records also change.
- Dormand–Prince 8(5,3) can evaluate an individual J2 contribution in kilometre units if its SI gravitational parameter or reference radius overflows. A finite contribution converted back to SI lets the arc continue on Dormand–Prince 8(5,3).
- Dormand–Prince 8(5,3) propagation, by default or selected explicitly, uses DP54 with kilometre force kernels over the same elapsed TT when preflight finds that the scaled initial state, scaled parameter vector, or position tolerance `abs_tol × 1000` is non-finite, or the arc cannot use a split TT origin. An SI arc also restarts on DP54 on a marked SI force or acceleration-sum failure with finite kilometre rates, or when an SI trajectory state becomes non-finite within a step or at a sample. The fallback yields the DP54 states, matrices, step counts and UT1 departures. An SI rate error for which the kilometre rate is also non-finite is returned unchanged. 4.3.0's explicit Dormand–Prince 8(5,3) integrated in kilometres.
- Where the variational equations of a Dormand–Prince 8(5,3) arc fail with `PropagationError::NumericalFailure` and its trajectory does not, such as where the gravity partials leave the binary64 range over an arc short enough for a finite transition matrix, `propagate_covariance` and `propagate_state_with_covariance` take the transition matrices from central differences of twelve trajectories from perturbed initial states over the same epochs; node states remain those of `ephemeris`. The perturbations are those of `state_transition_matrix_to`, except that below 1 km a position perturbation is 1e-6 of the largest position component (at least the smallest positive `f64`) rather than 1e-6 km. At 1e-150 km from Earth's centre, 1e-6 km differences give −3.986e-283 s⁻¹ for the radial velocity-position entry over 1e-306 s, where 2μt/r³ is 7.97e149 s⁻¹. Where a trajectory fails or a difference is not finite, the variational error is returned. 4.3.0's default formed these matrices by central differences of segment-by-segment DP54 trajectories.
- SGP4 propagation returns a finite state or an SGP4 error code at times far enough from epoch that the highest power of the time in the drag terms overflows: `t^4` from about 1.2e77 minutes either way, or `t^2` from about 1.3e154 minutes for an orbit propagated with simplified drag (perigee below 220 km, or deep space). For resonant orbits (`irez != 0`), the existing guard returns `Error::InvalidInput` with `Sgp4InputErrorKind::OutOfRange` for `minutes_since_epoch` when `abs(t) > 2^63` minutes, before drag recovery. Vallado's C++ multiplies each drag coefficient by that infinity and returns code 0 with a NaN state, which 4.3.0 reported as `Error::NonFiniteOutput`. This happens with B* = 0, where every drag coefficient is zero, with a small B*, where the higher coefficients underflow to subnormals or to zero (for the ISS elements `d4` is subnormal at B* = 1e-77 and `t4cof` at 1e-100, and both are zero at 1e-105), and with any other B* for which the mean eccentricity stays in range. Each drag term is now evaluated there from `cc1 * t`, where `cc1` is B* times a constant of the element set, and the coefficient over its power of `cc1`, so no coefficient is lost to underflow. The other operations are the C++'s. With B* = 0 the drag terms are zero. Deep-space secular evolution still changes the mean eccentricity through `dedt × t`. SGP4 can reject the resulting eccentricity with code 1 and applies its `1e-6` floor to accepted small eccentricities. Where the drag terms shrink the mean semi-major axis below one Earth radius the result is SGP4's decay code 6, and where the mean anomaly or mean semi-major axis they give exceeds the binary64 range it remains `Error::NonFiniteOutput`. This applies to `Satellite::propagate`, `propagate_jd`, `propagate_with_step_budget`, `propagate_elements` and the batch functions, in both operation modes. At every time where that power of the time is finite, states and error codes are unchanged. The drag-free ISS states at ±1e100, ±1e300 and ±`f64::MAX` minutes, and 18 rows of the ISS and 28350 element sets with B* from 1e-77 down to 1e-304, are pinned as regression locks.
- The single-point measurement model takes the broadcast Klobuchar delay as RTKLIB `ionmodel` at the receiver's radian geodetic position and look angles in its frame, and at the GPS seconds of week RTKLIB `time2gpst` forms at the GPST receive epoch, where it took degrees and `t_rx_second_of_day_s` alone. The receive epoch (its civil label where the solve has one, otherwise `t_rx_j2000_s`, both in the ephemeris time scale) is carried to the GPS second of day `t_rx_second_of_day_s` on the nearest day. Where that second of day is the receive epoch's own moved by whole seconds, as for a UTC, GLONASS, BeiDou or TAI product, the epoch moves by those seconds and keeps its fraction; otherwise it takes the whole and fractional parts of `t_rx_second_of_day_s`. The delay is evaluated at the same GPS second of day as before, so this changes, in their last bits and in what depends on them, the ionosphere-corrected solutions, residuals, variances, iteration counts and robust outer-solve counts of `spp`, `positioning`, `static_positioning`, the tightly coupled rows of `fusion::tight` and loosely coupled fusion of those fixes, and the observables of the `scenario` simulator with a Klobuchar error budget.
- With ionosphere correction enabled and no SBAS grid, the single-point measurement model defaults to the GPS broadcast Klobuchar delay and its variance for Galileo pseudoranges, as RTKLIB `ionocorr` applies them to every system with `IONOOPT_BRDC`. A solve whose inputs carried Galileo `GAL` coefficients took this crate's compact Galileo model (`galileo_nequick_g_native`) instead, which has no reference implementation, and RINEX and RTCM assembly (`spp_inputs_from_rinex_obs`, `spp_inputs_from_rtcm_msm` and the entry points that assemble and solve) copied the navigation product's `GAL` coefficients into `SolveInputs::galileo_nequick`. Assembly now leaves `galileo_nequick` empty unless `RinexSppOptions::galileo_ionosphere` is `GalileoIonosphereModel::NequickG`. When ionosphere correction is enabled, a supplied `sbas_iono` grid takes precedence in both single-point and static positioning. A Galileo satellite whose ray falls outside grid coverage can be excluded even with usable `GAL` coefficients. With no grid, a `SolveInputs` or `StaticEpoch` that carries `galileo_nequick` gives Galileo satellites the NeQuick-G group delay along the ray from the receiver to the satellite's position at transmission, both geodetic in the solve's frame, at the month and UT hour of the GPS receive epoch carried to UTC as RTKLIB `gpst2utc` carries it. `nequick_g_delay_m` converts slant TEC to metres using Galileo equation 202 and preserves the sign of zero TEC. The solve uses variance `(0.5 delay)²`. A ray NeQuick-G refuses leaves the satellite out as an ephemeris gap. Where these broadcast corrections apply, the change can affect the positions, receiver and inter-system clocks, residuals, variances, DOPs and iteration counts of `spp` and `positioning`, the detections, exclusions and statistics of `fde_spp`, the velocities `solve_with_doppler_velocity` solves at those positions, the `static_positioning` solutions, and loosely coupled fusion of those fixes. `ionosphere_delay` with `IonoModel::GalileoNequickG` keeps the compact model because the variant carries no satellite position for NeQuick-G's ray. Its second-of-day input changes near midnight as described above.
- The single-point measurement model's azimuth and elevation are RTKLIB `satazel` at its Skyfield three-iteration geodetic position, on the unit line of sight RTKLIB `geodist` forms: the receiver-satellite delta divided by its norm summed `z² + y² + x²`, rotated by the `xyz2enu` rows, with the elevation the `asin` of the up component. Azimuth is 0° when `east² + north² < 1e-12` on that unit line of sight, so a near-zenith azimuth can change substantially. The canonical recipe rotates the unnormalized delta and takes elevation from its up component over the rotated vector's length, as the single-point model did in 4.3.0. The geodetic position, which is Skyfield 1.54 `wgs84.geographic_position_of`, is unchanged. Elevations can change in their last bits. Through the elevation mask, the broadcast ionosphere and troposphere delays, the Niell factors and the variances, so do the solutions, residuals, variances, DOPs, iteration counts and robust outer-solve counts of `spp`, `positioning`, `static_positioning`, `dgnss`, `fde_spp`, `spp_robust_fde_driver`, `estimate` with `EstimateInput::Spp` and `solve_with_doppler_velocity`, the tightly coupled rows of `fusion::tight` and loosely coupled fusion of those fixes, and the observables of the `scenario` simulator. PPP auto-initialisation seeds each arc with such a solve, whose weights and elevation mask read the elevation with the ionosphere and troposphere off as well, so the seed positions and clocks of `solve_ppp_auto_init_float`, `solve_ppp_auto_init_fixed`, `solve_ppp_auto_init_float_with_strategy` and `solve_ppp_auto_init_fixed_with_strategy` can change in their last bits, and with them the float and fixed solutions, ambiguities and residuals they solve from that seed. The canonical recipe's look angles are unchanged.
- The broadcast Klobuchar delay of `atmosphere::klobuchar`, `klobuchar_native` and `ionosphere_delay` with `IonoModel::Klobuchar` is RTKLIB `ionmodel` (demo5 `75a2e562`) bit for bit: the radian latitude, longitude and elevation are divided by `PI`, the local time is wrapped into the day with `floor`, the slant factor is `1 + 16 pow(0.53 - E, 3)`, the diurnal term is `1 + x^2 (-0.5 + x^2/24)`, and the delay is `(c F)(...)`. `klobuchar` takes the GPS seconds of week RTKLIB `time2gpst` forms from the epoch held as whole seconds and a fraction, where it took the second of day; an epoch more than about 2.9e11 years from J2000, beyond the whole seconds RTKLIB holds, takes the remainder of its exact whole seconds since the GPS origin by one week, truncated toward zero as `time2gpst` truncates, plus the fraction. `klobuchar_native` converts its degrees with `PI / 180` and uses the second of day as the seconds of week. The delay is zero at an elevation of zero, and from `klobuchar` for a receiver more than 1 km below the ellipsoid, as `ionmodel` gives. Other delays change in their last bits. Through `ionosphere_delay`, the ionosphere term of the `observables` media corrections with `ObservableIonosphereCorrection::Broadcast(IonoModel::Klobuchar(..))` changes the same way, in `observable_media_corrections`, `predict_with_media`, `predict_batch_with_media`, `predict_batch_with_media_parallel`, `predict_ranges_with_media`, `emission_media_batch_at_j2000_s`, `emission_media_batch_at_j2000_s_into` and `emission_media_batch_at_j2000_s_with_receiver_context_into`.
- When all eight Klobuchar coefficients are zero or all eight squares underflow to zero, `klobuchar`, `klobuchar_native` and `ionosphere_delay` use RTKLIB `ionmodel`'s 2004-01-01 coefficients. Daytime delays can now exceed the night-time floor. This changes broadcast media corrections in `observables`, simulated pseudoranges in `scenario` and single-point delays, variances and solutions in `spp`, `positioning`, `static_positioning`, `dgnss` and `fusion`, including solves without navigation coefficients. `solve_rtklib` already used these defaults.
- The single-point measurement model's geometric range and design-matrix line of sight are RTKLIB `geodist`: the norm of the receiver-satellite delta is summed `z² + y² + x²`, as RTKLIB `norm` and `dot` sum it, before the first-order Sagnac term is added, and the line of sight is the delta divided by that norm. Both summed `x² + y² + z²`. Ranges and lines of sight change in their last bits, and with them the positions, receiver and inter-system clocks, residuals, variances, DOPs, iteration counts and robust outer-solve counts of `spp`, `positioning`, `static_positioning` and `dgnss`, the detections, exclusions and statistics of `fde_spp`, `spp_robust_fde_driver` and `estimate` with `EstimateInput::Spp`, the velocities `solve_with_doppler_velocity` solves at those positions, the predicted pseudoranges of the tightly coupled code rows of `fusion::tight` with the Sagnac term on, loosely coupled fusion of those fixes, and the geometric ranges and observables of the `scenario` simulator. The PPP auto-initialisation seed of `solve_ppp_auto_init_float`, `solve_ppp_auto_init_fixed`, `solve_ppp_auto_init_float_with_strategy` and `solve_ppp_auto_init_fixed_with_strategy` can change in its last bits, and with it the float and fixed solutions, ambiguities and residuals solved from that seed. The closed-form and uncorrected range recipes are unchanged.
- The variance of a broadcast Klobuchar delay on a carrier other than L1 (GLONASS G1, BeiDou B1I) is RTKLIB `ionocorr`'s `(0.5 L1 delay)²` times `((f_L1 / f)²)²`, the two steps `rescode` takes, where it was the square of half the delay on the carrier. GLONASS and BeiDou variances change in their last bits, and with them the weights and solutions of single-point solves that use those satellites with the ionosphere corrected.
- `tropo_zenith` with `TropoModel::Saastamoinen` forms the hydrostatic gravity term as RTKLIB `tropmodel` does, `0.00028 * h / 1e3` with a below-ellipsoid height taken as zero, where it used `0.00028 * (h / 1000)` with the signed height. With `Met::standard` at the receiver height, `dry_m + wet_m` is RTKLIB `tropmodel` at an elevation of `pi / 2`. The hydrostatic delay changes for heights from -100 m to 0 m and can change in its last bit elsewhere.
- `tropo_mapping` with `MappingModel::Niell` is RTKLIB `tropmapf` without `IERS_MODEL` (`nmf`): the hydrostatic height correction is `(1 / sin(el) - m) * h / 1e3`, where it was `(...) * (h / 1000)`, and the day of year is RTKLIB `time2doy` on the epoch held as whole seconds and a fraction, where it was the calendar day plus the split Julian date's day fraction. RTKLIB covers 1970 to 2099; in every year the whole seconds reach, about 2.9e11 years either side of J2000 and including years outside `i32`, the day of year is the same count from January 1 of the epoch's proleptic Gregorian year, and an epoch beyond them keeps the 4.3.0 day of year. The crate-internal Niell evaluation also gives zero factors below the horizon and outside `[-1000, 20000]` m, as `tropmapf` does; the checked `tropo_mapping` domain is unchanged. Mapping factors can change in their last bits, and by more far from J2000, where 4.3.0 held the epoch as one `f64` Julian date and, before Julian day number 0, took the calendar date from truncating division.
- Through those zenith terms and mapping factors, `tropo_slant`, the precise-positioning troposphere model and its zenith-delay mapping, the RTK ionosphere-free baseline troposphere, the `observables` media corrections, and `spp` with `TroposphereModel::SaastamoinenNiell` can change in their last bits, and by more far from J2000 as the Niell factors do. With the Niell mapping, the precise-positioning zenith-delay partial is zero for a satellite at or below the horizon or a receiver estimate outside `[-1000, 20000]` m, where it was the Niell wet factor, as RTKLIB takes it from `tropmapf`.
- Broadcast satellite velocities take RTKLIB `ephpos`'s second position at `timeadd(epoch, 1E-3)` on the epoch's whole second and binary64 fraction, and measure each position from the record's reference epoch with one rounding (`timediff`), for GPS, Galileo, QZSS, BeiDou, NavIC, GLONASS and SBAS records. The velocity `BroadcastStore` returns through `ObservableEphemerisSource` keeps its bits for every epoch at least 2^20 s from J2000 and can change within that span. SSR-corrected states evaluated at an exact transmission epoch use this step for the broadcast velocity behind the radial, along-track and cross-track axes and the relativistic clock term, where it was taken from the rounded time from `toe`, or for SBAS records from the exact epoch plus 1 ms. Their positions and clocks, and SPP solutions over an SSR-corrected source, can change in the last bits.
- `RinexClock::clock_s`, `clock_s_at_instant` and `clock_s_at_gps_seconds` interpolate between two samples as RTKLIB `pephclk` does, `(c1·t0 − c0·t1) / (t0 − t1)` with `t0` and `t1` the elapsed seconds from each sample, where 4.3.0 formed `c0 + (c1 − c0)·t0 / s` with `s` the span between the samples. Before a satellite's first sample or after its last, the bias is that sample's, held up to 900 s as `pephclk` holds it, when the sample is at the first or last epoch of a product of two or more epochs; 4.3.0 returned no bias outside a satellite's samples. Where `c1·t0`, `c0·t1` or their difference leaves the binary64 range, for biases near `f64::MAX`, `pephclk`'s result is infinite or NaN; the bias is then the same expression evaluated on the biases and times scaled by powers of two and scaled back, within `5·2^-53·max(|c0|, |c1|)` of the interpolant and inside the biases' range.
- `Antenna::pcv` interpolates a zenith-only PCV row (`NOAZI`, or any lookup on an antenna without azimuth rows) on a `ZEN1 / ZEN2 / DZEN` grid from 0 degrees in steps of 5 or 1 degrees as RTKLIB `interpvar` does (`antmodel` for 5-degree rows, `antmodel_s` for 1-degree rows), `v[i]·(1 − a + i) + v[i+1]·(a − i)` at grid index `a`, up to index 18, the last of the 19 values RTKLIB keeps. Values between grid nodes can change in the last bits. Other grids, zeniths beyond index 18 on a longer row, and azimuth lookups keep 4.3.0's interpolation.
- `rtn_to_eci_rotation` returns the transpose of Orekit 13.1.10's `LOFType.QSW.rotationFromInertial(pv).getMatrix()` bit for bit: Hipparchus 4.0.3's rotation from `(r, r x v)` to `(+X, +Z)`, held as a quaternion and expanded to a matrix. The columns are still the radial, transverse and normal unit vectors, and can change in their last places. `rsw_to_inertial_rotation`, `rtn_to_inertial_rotation`, `ric_to_inertial_rotation` and `lvlh_to_inertial_rotation` return the same matrix. The radial, along-track and cross-track post-fit residuals of the precise-orbit fits (`OrbitRtnResidual` and the `OrbitResidualLedger` statistics), `OrbitFitSolution::fit_rms_3d_m`, and the radial, along-track, cross-track and 3D RMS of `OrbitParameterFit::residual_stats` project onto this frame and can change in their last places.
- `eci_to_rtn_covariance6`, `rtn_to_eci_covariance6` and `rtn_to_eci` are Orekit's `StateCovariance.changeCovarianceFrame` to and from `LOFType.QSW_INERTIAL`, the QSW axes with a zero frame rate, which keeps the kinematic convention they document. Each is `J (C J^T)` with the 6x6 Jacobian of the transform, summed in Hipparchus order. The 6x6 results are no longer symmetrized afterwards, so mirrored entries differ by the rotated asymmetry of the input plus rounding, as Orekit's do. They are checked only for finite entries, not against the symmetry and positivity tolerances relative to their own largest diagonal entry, so `Covariance6::is_symmetric` and `Covariance6::is_positive_semidefinite` can be false for a result whose input is at the edge of those tolerances. `rtn_to_eci` returns the position block of that transform for the covariance padded with zero velocity rows and columns, and its results change in their last places.
- `encounter_plane_covariance` and `collision_probability` accept 3×3 position covariances when mirrored entries differ by at most `1e-9 × max(1, max absolute entry)` and the symmetric part passes the positive-semidefinite check. In 4.3.0 mirrored differences had to be strictly below `1e-12` km². This validation applies to each supplied covariance and, for `collision_probability`, the combined covariance. See the conjunction covariance entry under [Fixed](#fixed).
- `relative_state` and `absolute_from_relative` are Orekit's `LOFType.QSW.transformFromInertial(date, chief)` applied with `Transform.transformPVCoordinates`, and its `Transform.getInverse`, for a chief with zero acceleration. The frame rate is Orekit's `R (r x v) / |r|^2`, the documented `[0, 0, |r x v| / |r|^2]` with rounding-level first two components, and the absolute state is formed through the inverse transform's translation rather than by adding the rotated offset to the chief. Relative and absolute positions and velocities change in their last places.
- Covariance propagation with a `CovarianceFrame::Rtn` initial covariance or output frame, and the `ProcessNoise::RtnAccelerationPsd` process noise rotated into inertial axes, use the same RTN covariance transform, so those propagated covariances can change in their last places.
- `gravity_ecef_mps2` evaluates normal gravity directly on the rotation axis. Both horizontal components are positive zero and the vertical component points inward, so the gravity contribution to ECEF inertial mechanization and simulation changes at axial positions.
- Pre-1972 TAI-UTC is ERFA 2.0.1 `eraDat`'s, from one segment table shared with `Iau2006Rotation::from_utc` and evaluated as `base + (MJD + fd - ref) * rate` with MJD the integer UTC day and `fd` the fraction of it. For 1960 dates, the time-scale conversions use `eraDat`'s 1960 segment, 1.4178180 s + (MJD − 37300) × 0.001296 s. The time-scale conversions in 4.3.0 used a 1.4228180 s clamp for these dates. `Iau2006Rotation::from_utc` already used the 1960 segment in 4.3.0. See [Fixed](#fixed) for its separate split-date correction. `find_leap_seconds` and `tai_utc_offset_s` still clamp dates before 1960 to 1.4228180 s. `gps_utc_offset_s` subtracts 19 s from that value and returns −17.577182 s. TAI-UTC now steps up by 0.005 s at 1961-01-01, so `TimeScales::from_utc`, `TimeScales::from_scale` with a UTC label, and the UTC-labelled epoch readers the `### Fixed` entry on the last minute of a UTC day lists, accept `1960-12-31 23:59:60` up to 60.005 s, which they refused. This reaches `find_leap_seconds`, `tai_utc_offset_s`, `gps_utc_offset_s`, `timescale_offset_at_s`, `TimeScales::from_utc` and `TimeScales::from_scale` and the conversions built on them. A UTC label's offset is taken at the label's day fraction rather than at its rounded Julian date, which can change the last bits of pre-1972 `TimeScales::from_utc` and `TimeScales::from_scale` results.
- `TimeScales::from_utc`, `TimeScales::from_utc_validated`, and `TimeScales::from_scale` with a UTC or GLONASST label, return `CoverageError::InvalidInput` with field `leap_seconds` and `TimeScaleInputErrorKind::OutOfRange` for a UTC label before 1960-01-01, where ERFA `eraDat` defines no UTC; they returned the time scales for a TAI-UTC of 1.4228180 s. A label in TAI, TT, TDB, TCG, TCB or a GNSS system time names an instant at any date and still resolves before 1960. Reduced-orbit fits and evaluations refuse such a UTC epoch as `InvalidInput`, and `station_displacement_ecef_m` with the solid Earth tide returns `TideError` for one. `EarthOrientation::from_utc`, `EarthOrientation::from_utc_with_polar_motion` and `EarthOrientation::from_utc_with_validity` return `FrameTransformError::InvalidInput` for a UTC label before 1960, and `tca_collision_probability`, `tca_collision_probability_with_propagated_covariance`, and the `find_tca_conjunctions*` and `screen_tca_conjunctions*` finders and screeners built on them return `TcaError::InvalidInput` for a TCA time or TLE epoch before 1960. `UtcInstant::try_time_scales`, which 4.3.0 documents as returning `None` only outside years 0 through 9999, still resolves an instant before 1960 with the 1.4228180 s clamp, and so do the pass, look-angle, almanac and body-observation paths built on it.
- `parallactic_angle_deg` evaluates ERFA 2.0.1 `eraHd2pa`'s arithmetic, `atan2(cos φ sin H, sin φ cos δ − cos φ sin δ cos H)`, and returns +0° where both arguments are zero. This can change the result by 180° at the zenith. For latitude −0°, hour angle +0° and declination +0°, 4.3.0 evaluated `atan2(+0, −0)` and gave +180°. The result on the meridian north of the zenith remains ±180° with the sign of the zero hour angle when only the numerator is zero and the denominator is negative.
- `rv2coe` and `coe2rv` follow `rv2coe` and `coe2rv` of Vallado's Python reference code (`valladopy` 8605af6) bit for bit. Magnitudes and dot products are Netlib `DDOT` reductions, as NumPy forms them; an orbit is circular below an eccentricity of `1e-10` and equatorial within `1e-10` rad of zero or pi inclination, where both limits were `1e-8`; the semimajor axis is infinite only for a specific energy within `1e-10` of zero, where the limit was `1e-8`; and `coe2rv` rotates the perifocal state by `-argp`, `-incl` and `-raan` in turn instead of applying the combined rotation matrix. `rv2coe` returns the eccentricity and inclination it computes, where 4.3.0 returned exactly zero eccentricity for a circular orbit and exactly zero or pi inclination for an equatorial one. `ClassicalElements::new` sets an infinite semimajor axis within `1e-10` of unit eccentricity, where the limit was `1e-8`.
- `solve_kepler`, `mean_to_eccentric` and `mean_to_true` follow Vallado's `newtonm`: for elliptic and hyperbolic Newton iteration below `e = 1.6`, the seed is `M − e` for `−π < M < 0` or `M > π`, and `M + e` otherwise. For `1.6 ≤ e < 3.6`, the seed is `M / (e − 1)` when `abs(M) ≤ π` and `M − sign(M)e` when `abs(M) > π`. For `e ≥ 3.6`, it is `M / (e − 1)`. Newton convergence requires a finite iterate and a change of at most `1e-10`. The eccentric or hyperbolic anomaly is the iterate before the last step and the true anomaly is from the last. The other branches use Vallado's trigonometric solution of Barker's equation where 4.3.0 took `D = 2 sinh(asinh(1.5 M) / 3)`, and `E = nu = M` at or below an eccentricity of `1e-10`. Above a parabolic mean anomaly of about `3.87e15`, where `atan(1.5 M)` returns binary64 pi/2 and Vallado's solution divides by zero, `D` is still `2 sinh(asinh(1.5 M) / 3)`, with `asinh(1.5 M)` taken as `ln 3 + ln M` where `1.5 M` overflows. Below about `-3.87e15` Vallado's solution gives `D = -253711.24392970317` for every mean anomaly, and so does `solve_kepler`. 4.3.0 iterated Halley's method from its own seeds to a residual of `1e-12 + 1e-14 |M|`. The current solver uses Halley recovery when Newton exits without converging. Newton can take up to 51 steps, as at `e = 2, M = 100`, or exit earlier when the iterate difference is NaN, as at `e = 2, M = 1000`. `KeplerSolution::iterations` reports Newton's count on Newton convergence, the independent recovery count starting at one for the first residual check on recovery, and zero for the noniterative circular and parabolic branches. The parabolic limit is `1e-10` from unit eccentricity, where it was `1e-8`.
- `eccentric_to_mean` and `eccentric_to_true` follow Vallado's `newtone`, and `true_to_eccentric` and `true_to_mean` follow `newtonnu`: true anomaly from the sine and cosine quotients instead of the half-angle relation, `E - e sin E` of the eccentric anomaly as given before its result is normalized, Barker's `D^3` by `pow`, and the hyperbolic asymptote at `pi - acos(1 / e)`. An open-orbit true anomaly within one turn of `(-pi, pi]` is shifted by `2*pi` exactly. Where `e cosh H` or `sqrt(e^2 - 1) sinh H` overflows, from `|H|` near `710.48 - ln e` or at every `H` above an eccentricity of `1.34e154`, `newtone`'s sine and cosine are signed zeros, infinite or NaN and its true anomaly is pi, pi/2 or NaN; `eccentric_to_true` takes `2 atan(sqrt((e + 1) / (e - 1)) tanh(H / 2))` there, as do `mean_to_true`, hyperbolic `propagate_kepler` and `eq2rv` for the true anomaly they form from `newtonm`'s last iterate. Where `newtonnu`'s hyperbolic quotient `sqrt(e^2 - 1) sin(nu) / (1 + e cos(nu))` or its mean anomaly is infinite or NaN, `true_to_eccentric` and `true_to_mean` take the hyperbolic anomaly listed under Fixed. Where `newtone`'s mean anomaly is infinite, `eccentric_to_mean` returns the finite mean anomaly or the error listed under Fixed.
- `propagate_kepler` advances elliptic and circular elements as Vallado's `pkepler` updates them with zero J2 and mean-motion-rate terms: mean motion `sqrt(mu / a^3)` with the cube by `pow`, the advanced angle reduced as NumPy's `mod(x, 2*pi)`, and the true anomaly from `newtonm`. Hyperbolic elements advance the mean anomaly from `newtonnu` at `sqrt(mu / (-a)^3)` with the cube by `pow`, where 4.3.0 used `powi(3)`, and take the true anomaly from `newtonm`, with Halley recovery when Newton exits without convergence, either at its 51-step limit or earlier on a NaN iterate difference. 4.3.0 took the anomaly from its own Halley solve. Parabolic elements advance at `2 sqrt(mu / p^3)` with the cube by `pow` (the doubled rate is under Fixed) and take the true anomaly from `newtonm`'s trigonometric solution of Barker's equation, where 4.3.0 took `2 sinh(asinh(1.5 M) / 3)` for every mean anomaly. The orbit-type checks use the `1e-10` limits.
- `coe2eq`, `rv2eq`, `coe2mee` and `rv2mee` follow the algebra of Vallado's `rv2eq`: `k` and `h` (`f` and `g`) from the longitude `I raan + argp` as summed, where 4.3.0 wrapped it to `(-pi, pi]`, with true longitude reduced as `mod(x + 2*pi, 2*pi)` in the modified equinoctial set. `coe2eq` and `rv2eq` use that reduction for mean longitude only at `e < 1`. Hyperbolic mean longitude stays unreduced as in 4.3.0, extending Vallado's `rv2eq` where its hyperbolic mean motion is NaN. `eq2rv` and `eq2coe` follow Vallado's `eq2rv`: eccentricity `sqrt(k^2 + h^2)` instead of `hypot`, inclination `pi (1 - I) / 2 + 2 I atan(sqrt(p^2 + q^2))` instead of the arc-cosine form, mean anomaly `lambda - I raan - argp` reduced modulo `2*pi` only for `e < 1` and used as-is for hyperbolic elements, true anomaly from `newtonm`, and `eq2rv`'s state from the unnormalized angles. `eq2coe` and `mee2coe` return the eccentricity, inclination and semi-latus rectum they compute, where 4.3.0 returned zero eccentricity, zero or pi inclination and `p = a` for degenerate orbits. `eq2mee` and `mee2eq` convert through the classical elements. The equinoctial set rejects orbits within `1e-10` of unit eccentricity as parabolic, where the limit was `1e-8`.
- The `fit_tle` seed takes its mean equinoctial chart from Vallado's `rv2eq` algebra: mean motion `sqrt(mu / a^3)` with the cube by `pow` and mean longitude `mod(x + 2*pi, 2*pi)`. With the `rv2coe` and `true_to_mean` changes above, the seed elements change, and through them the solver's iterates and the fitted `TleFit` elements, residuals and statistics. `relative::mean_motion_from_state` takes the `rv2coe` semimajor axis above.
- The azimuth and elevation of those predictions, of `pseudorange_transmit_geometry` and of the emission-media batches are RTKLIB `satazel` of the line of sight at the receiver's `ecef2pos` position, in degrees as radians times `180 / PI`. 4.3.0 rotated the unnormalized receiver-to-satellite difference into the frame of a three-iteration geodetic solve in astronomical units, and multiplied by 180 before dividing by `PI`. The angles can change substantially near the rotation axis. For `x² + y² ≤ 1e-12` m², RTKLIB `ecef2pos` uses longitude 0° and, on a defined local frame, latitude ±90° according to the sign of `z`. This is the receiver position used by `predict` and returned by `EmissionMediaReceiverContext::receiver_geodetic`. At `(0, 1e-7, 6356752)` m with receiver-to-satellite delta `(0, 2e7, 2e7)` m, the longitude moves from 90° to 0° and the azimuth from about 180° to 90°. With the new geodetic position, the troposphere and ionosphere delays of `predict_with_media`, `predict_batch_with_media`, `predict_batch_with_media_parallel`, `predict_ranges_with_media` and the emission-media batches can change. Through the angles and lines of sight, pass sampling and weighted or light-time DOP sampling built on `predict`, PPP elevation weighting, cutoffs and troposphere mapping, PPP phase wind-up and satellite antenna corrections, scenario observables and the GNSS-INS solutions built on them can change.
- `predict` and its batch forms, `predict_with_media`, `predict_transmit_geometry`, `transmit_velocity_m_s`, `transmit_time_satellite_state`, `transmit_epoch_j2000_s`, `predict_ranges` and `predict_ranges_with_media` read every satellite state of the light-time iteration, and the satellite velocity, from the record the source selects at the reception epoch, evaluated at the transmission epoch, as RTKLIB `satposs` selects it (`seleph(teph, ...)`, `teph` the observation epoch). 4.3.0 selected the record at each epoch it evaluated. `transmit_velocity_m_s` takes the reception epoch as its geometry's `transmit_time_j2000_s + signal_flight_time_s`. For a `BroadcastEphemeris` and the SSR- and SBAS-corrected sources, the record changes where the reception and transmission epochs fall on either side of a selection switch. For records taken by the nearest reference time, as `seleph` takes GPS, QZSS and BeiDou records and `selgeph` GLONASS records, a signal received at or after the midpoint between two records' reference times and sent before it now takes the later record, where 4.3.0 took the earlier one: for example G05 received at 11:00:00 GPST on 2020-06-24, midway between its 10:00 and 12:00 records. `seleph` takes a Galileo record only once its `toe` is past, so for Galileo the switch is at each record's `toe`, not at a midpoint: a signal received after a record's `toe` and sent at or before it now takes that record, where 4.3.0 took the record before it. For example, E11 and E24 received at 11:00:00.05 GPST on 2020-06-24, 0.05 s after the `toe` of their 11:00 records, now take those records instead of the 10:50 ones. This window is as long as the signal's flight time and follows every Galileo record, so for a satellite broadcasting records every 10 minutes it recurs every 10 minutes. In these windows the satellite position, clock, velocity, range, range rate, Doppler, angles, flight time and transmission epoch change, and so do light-time DOP sampling, the velocity solutions, the PPP wind-up and satellite antenna corrections and scenario observables built on these predictions. `visible` and default DOP read positions at reception, and `passes` calls `predict` with light time off, using reception for both epochs. Pass results can still change with prediction geometry and velocity availability. On sources with no record to choose, such as SP3 and the precise interpolants, the selection epoch changes no satellite state, but it enters the scenario source fingerprint, which changes as the entry on `scenario_source_transcript_fingerprint` below describes.
- The geometric range of `predict` and its batch forms, `predict_with_media`, `predict_transmit_geometry`, `transmit_time_satellite_state`, `transmit_epoch_j2000_s`, `predict_ranges` and `predict_ranges_with_media` is RTKLIB `norm` (demo5 `75a2e562`), which sums the squared components from the last axis, where 4.3.0 summed them from the first. The line of sight is `geodist`'s unit vector, the receiver-to-satellite difference over that norm. Ranges, lines of sight, flight times and transmission epochs can change in their last bits. `pseudorange_transmit_geometry`, `pseudorange_transmit_satellite_state` and both scalar and exact DGNSS base geometry use the same norm and line of sight for a placed pseudorange, and its range is `geodist`'s, the norm plus `OMGE (x_s y_r - y_s x_r) / CLIGHT`. On every source, broadcast and precise alike, the outputs built on these ranges and lines of sight change in their last bits with them: the static float, fixed and kinematic PPP solutions and the RAIM geometry, which range each row through the placed geometry, the DGNSS base corrections, the range-rate and Doppler velocity solutions, which read `predict`'s line of sight and range rate and the placed satellite state, and the GNSS-INS range-rate rows, and its code rows with light time off.
- `Sp3`, `PreciseEphemerisInterpolant`, `MmapPreciseEphemerisInterpolant` and `PreciseEphemerisSamples` return RTKLIB `peph2pos`'s satellite velocity from `ObservableEphemerisSource::velocity_at_j2000_s`: the positions at the epoch and 1 ms later, differenced over 1 ms. 4.3.0 returned none there, and the predictors differenced the positions 0.5 s either side of the epoch. For these sources the satellite velocity, range rate and Doppler of `predict` and its batch forms, and the velocity of `transmit_time_satellite_state`, `transmit_velocity_m_s`, `pseudorange_transmit_satellite_state` and `pseudorange_transmit_velocity_m_s`, change by about half the satellite's acceleration times 1 ms, a few tenths of a millimetre per second for a GNSS orbit. A velocity is now available at the start of coverage, where 4.3.0 needed 0.5 s of coverage before the epoch, and is unavailable within 1 ms of its end, where 4.3.0 needed 0.5 s after the epoch. The range-rate and Doppler velocity solves, the PPP satellite-clock relativistic term and the GNSS-INS Doppler rows read this velocity and can change.
- An RTCM or IGS SSR high-rate clock correction of an IOD SSR other than the stored clock correction's replaces an earlier high-rate clock of the clock's IOD SSR, as RTKLIB holds one high-rate clock per satellite, so `SsrCorrectedEphemeris` adds no high-rate term until a matching clock or high-rate clock arrives. The earlier one was kept and added while younger than 10 s. SSR-corrected clocks, and the solutions that use them, change at those epochs. SSR-corrected states are RTKLIB `satposs`'s with `EPHOPT_SSRAPC`, bit for bit: GPS, GLONASS and Galileo states from RTCM SSR, SBAS states from IGS SSR (4076), BeiDou states from IGS SSR and from the native RTCM SSR messages (1261) that carry the same corrections, with RTKLIB given the record each correction's IOD names, and the states of Galileo HAS corrections that equal RTCM SSR ones. States from native RTCM SBAS SSR messages (1252..1257) are not compared: RTKLIB demo5 numbers their satellites from PRN 120, where RTCM 10403.3 numbers them from PRN 119.
- `scenario_source_transcript_fingerprint`, and the external-source digest that `simulate_scenario_with_source` and `simulate_scenario_with_source_and_media` compare with `constellation.source.content_digest`, change for every external-products scenario that synthesizes an observation, on every source, SP3 and the precise interpolants included. The digest hashes each ephemeris query the simulation makes, with its tag, epochs and answer, and the simulation calls `predict` for the Doppler of each observation. `predict` now reads each light-time state as a state selected at the reception epoch, which the digest hashes with that epoch and the state's group delay, and the satellite velocity as a velocity selected there, where 4.3.0 read each state and the velocity at its own epoch alone. For SP3 and the precise interpolants it also reads the source's velocity, where 4.3.0 read two more states 0.5 s either side of the transmission epoch, and the answers change as the entries above describe. A scenario that declares a digest computed by 4.3.0 now fails `simulate_scenario_with_source` and `simulate_scenario_with_source_and_media` with `ScenarioError::ExternalSourceMismatch`, and has to be fingerprinted again with `scenario_source_transcript_fingerprint`.
- The IONEX slant delay follows RTKLIB demo5 `iontec` with option 0 (earth-fixed, single layer) bit for bit wherever RTKLIB interpolates the grid, at the receiver's height as the next entry describes: the cell and fractions `interptec` forms from the first node over the signed steps, with the longitude offset reduced by whole turns, and its sum order; an L1 delay per map, `(40.3e16 / f_L1²) m VTEC`, blended linearly in time where 4.3.0 blended the VTEC; and the `(f_L1 / f)²` scaling RTKLIB `rescode` applies where 4.3.0 divided by `f²`. `ionex_slant_delay`, `ionex_slant_delay_with_policy`, `ionex_slant_delays`, `ionex_slant_delay_results` and `Ionex::slant_delays_batch`, `slant_delays_batch_vec` and `slant_delays_batch_results` change in their last bits, and so do their dependents: the IONEX ionosphere term of the observable media corrections (`ObservableIonosphereCorrection::Ionex` and `IonexWithPolicy`), the scenario ionosphere term and `IonexSelection::slant_delay`. Map epochs keep their UT meaning, so RTKLIB is evaluated at the UTC label of the query. `ionex_slant_delay` lists where the evaluator still departs from `iontec`: the last map's epoch and single-map products, where `iontec` gives no delay; cells `interptec` does not interpolate because a node is off the grid, non-available or not positive; pierce-point longitudes RTKLIB cannot form; receivers below -1000 m, where `iontec` returns a zero delay and the evaluator gives the delay RTKLIB `iondelay` forms on the bracketing maps, blended as `iontec` blends; products whose height maps give every node one nonzero height, which RTKLIB, reading no `HEIGHT MAP`, maps at `HGT1` and the evaluator maps at `HGT1` plus that height, the single-layer height IONEX 1 states (unchanged from 4.3.0); receivers above the shell, where `iontec` returns the delay at a pierce point behind the receiver; and receivers on the shell at elevations up to about 1.05e-8 rad, where `iontec`'s slant factor is infinite.
- The IONEX slant delay uses the receiver's height, as RTKLIB `ionppp` does: the receiver lies at radius `Re + h / 1000` km, so the shell-scaled cosine is `(Re + h/1000) / (Re + H) cos(E)`, and the pierce point and the obliquity factor move with the height. 4.3.0 documented the height as unused and placed every receiver on the base sphere. At 100 m and 10° elevation on a 450 km shell the obliquity factor is 2.549290 where 4.3.0 gave 2.549069, 8.7e-5 more, and at 2 km about 1.7e-3 more, before the pierce point's shift is counted. This changes, for every receiver off the base sphere, the same entry points and dependents as the entry above; the scenario ionosphere term takes the receiver's height from its ECEF position. A receiver below -1000 m, where `iontec` returns a zero delay with its no-TEC variance, also gets the delay at its height, as the next entry describes. A receiver at a radius `Re + h/1000` that is zero or negative now returns `Error::InvalidInput` (`receiver.height_m puts the receiver at or below the centre of the base sphere`). A receiver above the shell, at a radius `Re + h/1000` greater than `Re + H`, now returns `Error::InvalidInput` (`receiver.height_m is above the shell height`) at every elevation: no line of sight from it crosses the shell, and RTKLIB's `ionppp` intersects the shell on the line of sight extended behind the receiver, from which `iontec` returns a delay wherever `s` is below 1. A receiver on the shell looking along the horizontal, where `s` is 1 and RTKLIB's slant factor is infinite, returns `Error::InvalidInput` (`receiver.height_m and elevation_rad give a line of sight that does not cross the shell`). 4.3.0 returned a delay for all three from base-sphere geometry. On the shell above the horizontal, `s` is `cos(E)`, which rounds to 1 for elevations up to about 1.05e-8 rad, where RTKLIB's slant factor is infinite and `iontec`'s delay is infinite or NaN; the slant delay there is the delay at the receiver with the obliquity factor `1/sin(E)`, about 1e9 at 1e-9 rad, formed as the entry after next describes. The scenario ionosphere term returns `ScenarioError::Ionosphere` for a receiver above the shell, such as a spaceborne receiver above 450 km under a 450 km shell.
- The IONEX slant delay gives a receiver more than 1000 m below the ellipsoid the delay at its height, where RTKLIB `iontec` returns a zero delay with its no-TEC variance before it reads a map. That zero is a placeholder that keeps a solver iterate near the Earth's centre off the model: `ionppp` and `iondelay` have no height limit, and from any receiver at a positive radius below the shell the line of sight crosses the shell. The delay is the one `iondelay` forms at the receiver's height on each bracketing map, blended as `iontec` blends, and the pierce point and slant factor are `ionppp`'s. The pierce point and slant factor of the 98 RTKLIB cases at -1000.5 m and -1500 m are pinned to those bits, and so are the delays of the 88 of them whose pierce points lie inside the product's latitudes. A receiver on the mean-Earth sphere, at ECEF radius 6371 km on the equator, has a WGS84 height of about -7137 m, and the scenario ionosphere term gives it a term. A receiver at a radius `Re + h/1000` that is zero or negative has no local vertical and returns `Error::InvalidInput` (`receiver.height_m puts the receiver at or below the centre of the base sphere`). 4.3.0 gave every such receiver a delay from base-sphere geometry. This reaches every entry point and dependent the first IONEX entry above names.
- On the shell above the horizontal, where the IONEX slant delay maps with `1/sin(E)`, the blended vertical delay is carried to the carrier before it is divided by `sin(E)`, so the delay leaves the binary64 range only where the delay on its carrier does: at 1e-308 rad on a carrier ten times L1's the delay is about 2.2e306 m, although the L1 delay there, about 2.2e308 m, is past the range. At the smallest subnormal elevation the L1 delay itself leaves the range, and every IONEX slant entry point returns `Error::InvalidInput` (`ionosphere_delay_m not finite`). 4.3.0 put every receiver, one on the shell included, on the base sphere and gave it a delay from base-sphere geometry at these elevations, as the entry two above says.
- Within `1e-12` rad of a pole, an IONEX pierce point whose longitude RTKLIB `ionppp` can form takes that longitude, where 4.3.0 took the receiver's meridian.
- `SbasIonoGrid::slant_delay_m` and `slant_variance_m2` are RTKLIB `sbsioncorr`. The pierce point is RTKLIB `ionppp` on a 350 km shell over a sphere of 6378.1363 km raised by the receiver height, with its across-the-pole longitude, where it was a 6371 km sphere without the receiver height. The covering points are the cell RTKLIB `searchigp` selects: 5 degrees between 55 S and 55 N, 10 degrees beyond, the 85-degree rows at 90-degree spacing above 75 degrees, and no delay above 85 degrees, where the grid was bracketed by whatever latitudes and longitudes its points held. Three points take `sbsioncorr`'s weights and give no delay outside their triangle, where the plane through them was extrapolated. Delays and variances are summed in RTKLIB's order. Delays change by more than rounding, and a grid whose points are not on RTKLIB's cells gives no delay where it gave one. On a grid built by ingestion the corners are found as `searchigp` finds them, over each band's latest usable entries in band and mask order, where they were taken from one entry per point, the last one received. A point that bands 0 to 8 and band 9 or 10 both carry (the 65 and 75 degree rows and four 85-degree points per hemisphere) is so read from the lower band whenever that band holds all four corners, even where the higher band sent it later; `SbasIonoGrid::igps` and `unavailable_igps` still list each point once, with its latest entry. A receiver at or above the 350 km shell gets no delay, where it got one; RTKLIB `ionppp` places the pierce point behind such a receiver. Four inputs depart from RTKLIB. A pierce point west of 180 W, and an 85 S cell corner within 50 degrees of the antimeridian, are read at the longitude wrapped into [-180, 180), where RTKLIB looks up longitudes no grid point has. An entry with the "do not use" delay 511 is skipped as RTKLIB skips one with GIVEI 15; RTKLIB reads it as 0 m. Where rounding carries the sine of the pierce point's latitude or longitude offset past 1, as it can 90 degrees of longitude from a receiver within about 18 degrees of a pole, the sine is held at 1 where RTKLIB takes a NaN arcsine.
- `SbasCorrectionStore::ingest` keeps each IGP band's ionospheric delays under that band's IODI, as RTKLIB `decode_sbstype18` and `decode_sbstype26` keep one IODI per band. A delay message whose IODI differs from the grid's no longer discards the entries of every band: it changes only its own band's entries, so `SbasIonoGrid::slant_delay_m` gives a delay from another band's entries where it gave none. A delay message is taken only under the IODI of its band's latest mask, where it was taken under any mask of its IODI that band had received. Each band keeps its entries by their index among the masked points, as RTKLIB keeps its table, each with the point the band's mask placed at that index when its delay message arrived, and an entry is read while the band's latest mask places that point at its index, whatever masks came between, as RTKLIB reads it, where a mask changed no entry. An entry whose index the latest mask gives to another point, or that lies past the mask's points, is set aside until a later mask places its point at its index again or a delay message replaces it, and while it is set aside a point listed with it in `SbasIonoGrid::igps` or `unavailable_igps` is listed with the latest entry another band has for it, if any. RTKLIB reads an entry whose index a mask gives to another point at that point, with the delay, GIVE and epoch sent for the point the entry was written for. `SbasIonoGrid::variance_at_ipp`, and `SbasErrorModel::from_store` through it, read the points so listed. `SbasIonoGrid::iodi` is the IODI of the latest delay message, as before; when bands carry different IODIs it is not every band's.
- An SBAS-corrected satellite clock is RTKLIB `sbssatcorr`'s `dts + (dclk + prc / c)`, the long-term clock delta and the fast range correction added as one term, where the two were added in turn. The fast correction's range-rate term is no longer applied: demo5 builds RTKLIB without `RRCENA`. `SbasFastCorrection::rrc_m_s` is still derived.
- By default fast and long-term SBAS corrections expire as RTKLIB `sbsfastcorr` and `sbslongcorr` expire them: a fast correction more than 30 s from its message, counted with the message type 7 system latency added, and a long-term correction more than 1800 s from its reference epoch. Both expired 360 s from their message. `SbasCorrectionStore::with_policy` puts every correction back under the policy it is given. `SbasErrorModel::from_store` follows DO-229 rather than RTKLIB and still takes fast corrections under the store's policy.
- A fast correction broadcast with UDREI 14 ("not monitored") or 15 ("do not use") is stored with its range correction, epoch and IODF, as RTKLIB `decode_sbstype2` stores it, where the satellite's earlier correction was kept. The satellite stays withdrawn until a message type 6 index of the same IODF below 14 restores it, as RTKLIB `decode_sbstype6` does; it was restored only by a new fast correction. A type 6 index can so restore a satellite that a type 6 index withdrew. `SbasCorrectionStore::fast` returns the stored correction, the next correction's `rrc_m_s` is derived from it, and `SbasErrorModel::from_store` refuses a geometry with such a satellite, as it refused one a type 6 index had withdrawn.
- Once a PRN mask is ingested, a satellite the active mask does not list has no fast or long-term correction, as RTKLIB `sbsfastcorr` and `sbslongcorr` look for a satellite only among the slots of the latest mask. After a mask under a new IODP left a satellite out, `SbasCorrectedEphemeris` still corrected it with the corrections an earlier mask carried for it, until they expired: 30 s after its fast correction by default, and up to 1800 s on the long-term-only path with `SbasCorrectionStore::allow_partial`. Such a satellite now has no state under `SbasSolveMode::SbasOnly` and its broadcast state under `SbasSolveMode::MixedAugmentation`, as any satellite without a correction, and its ephemeris variance follows; a withdrawal by its last fast correction no longer applies to it, where it had no state in either mode. `SbasErrorModel::from_store` refuses a geometry with such a satellite. `SbasCorrectionStore::fast` and `long_term` still return the stored corrections, and a satellite a later mask lists again is corrected with them while they are fresh. A satellite a new mask moves to another slot keeps its own fast correction, type 6 index, type 7 degradation indicator and long-term correction until messages under the new IODP replace them, as before. This departs from RTKLIB, which is defective there: it keeps corrections by slot, and until such messages arrive it corrects the moved satellite with the fast correction, degradation indicator and long-term correction, with its IODE, that the slot held for another satellite.
- The long-term clock-drift delta is scaled by RTKLIB `P2_39` and the GEO navigation clock drift by `P2_39 / 2`. `P2_39` is the binary64 nearest RTKLIB's decimal literal, two units in the last place below 2^-39, so both change in their last bits.
- Through these, single-point solutions and static solutions with an SBAS ionospheric grid (`SolveInputs::sbas_iono`, `StaticEpoch::sbas_iono`) or an SBAS-corrected ephemeris source change: satellites whose fast correction is older than 30 s or whose long-term correction is older than 1800 s are no longer corrected, nor is a satellite the active PRN mask does not list, a satellite a type 6 index restored is corrected again, with an SBAS grid a receiver at or above 350 km has no satellite model, as it has no grid delay, with an ingested grid whose bands carry different IODIs a satellite whose pierce point lies in the cells of a band other than the latest delay message's keeps its grid delay, and a satellite whose cell has a corner whose entry a band's latest mask sets aside takes its grid delay from that cell's other corners, or another band's entry for the corner, or has none.
- `Sp3`, `PreciseEphemerisInterpolant` and `MmapPreciseEphemerisInterpolant` use RTKLIB demo5 `75a2e562`’s `pephpos` orbit and clock variances in `EphemerisSource::ephemeris_variance_m2` and `ephemeris_variance_at_epoch_query`. `readsp3b` treats 99 and 999 as exponents and supplies zero deviations for blank or nonpositive exponents and nonpositive bases. The orbit uses `norm(s,3)` at the previous epoch and adds `5e-7 t² / 2` beyond either end of the stencil before squaring. The clock uses the nearer node, chooses the later node at a tie, and adds `1e-3 |t|` before squaring. As in RTKLIB, the clock deviation is in seconds between nodes and is converted to metres at nodes and beyond the series ends. A missing or zero clock uses the orbit deviation. A product without accuracy codes can now have nonzero variance, including 0.2025 m² at the midpoint of a 15-minute interval with both clocks present. Satellite-arc fallback and non-default gap policies evaluate the variance over the selected orbit stencil.
- Interpolants with cubic clocks and version 1 and 2 stores return RTKLIB `peph2pos`’s `var` with the satellite’s own sample nodes in `nav_t.peph`, in `EphemerisSource::ephemeris_variance_m2` and `ephemeris_variance_at_epoch_query`. A known position variance `v` enters as the `float` deviation `sqrt(v)` metres on its axis, a known clock variance as `sqrt(v) / c` seconds, and unknown accuracy as zero. A sample without a clock, or with a zero clock, has no clock, and where `pephpos` reads such a clock the clock term repeats the orbit deviation. 4.3.0 summed the three axis variances, added the clock variance in metres with `1e-3 m/s` growth from the nearer clock node, and returned zero where the accuracy was unknown. A series with clocks and unknown accuracy, as `from_cubic_clock_samples` builds and as every Version 1 store of one holds, now returns `(1e-3 |t|)²` between nodes, with `t` the offset from the nearer node: 0.0225 m² at the midpoint of a 300 s interval. Between nodes a known clock variance contributes its deviation in seconds, as `pephpos` adds it, so a 1 m clock deviation adds about 3.3e-9 there; at a node and beyond the ends it contributes in metres. The orbit deviation is `norm(s,3)` of the node `pephpos`’s search selects, the earlier node or, at a node, the previous one, and grows by `5e-7 t² / 2` beyond the eleven-node stencil whether or not the accuracy is known. The variance is zero wherever the position is refused: outside the node selection, and where one of the eleven nodes the position reads has a zero position, at which `pephpos` returns before it forms `vare` and `varc`.
- Version 3 stores, introduced in 4.4.0 for parsed products, encode the square of each RTKLIB `float` deviation, with the clock deviation converted to metres before encoding. Version 2 stores written by 4.3.0 recover deviations from the variances they recorded. Those values can differ for zero and negative exponents, values near a `float` conversion boundary, and legacy too-large, invalid-base and overflow outcomes, which decode as infinite deviations.
- SPP and static solves using SP3 or a precise interpolant use the new satellite variances for measurement weights. This can change the position, receiver clock, residuals, solution statistics, protection levels and fault detection. The scenario source digest hashes each variance answer, so `scenario_source_transcript_fingerprint` and the digest `simulate_scenario_with_source` and `simulate_scenario_with_source_and_media` compare with `constellation.source.content_digest` change for every external-products scenario on these sources that synthesizes an observation. A digest computed before this change fails with `ScenarioError::ExternalSourceMismatch` and has to be computed again.
- `PreciseEphemerisSamples`, sample-built `PreciseEphemerisInterpolant` handles and version 1 and 2 stores use RTKLIB `pephpos`’s eleven-node metre Neville orbit interpolation. Orbit sample nodes in cubic clock sources and in Version 1 and 2 stores are whole seconds. Queries retain separate whole and fractional seconds. A complete default stencil spans irregular sampling intervals and permits extrapolation up to 900 s at either end. The default product stencil uses the shared epoch axis across all satellites. If that stencil lacks any of a satellite's orbit nodes, the fallback uses the same contiguous-run rule as parsed products. A non-default gap threshold factor requires eleven nodes from the selected contiguous run. A factor of 1.5 uses the default stencil even when supplied explicitly. Zero-norm positions are treated as missing. Version 1 and 2 stores evaluate cubic clocks and convert stored kilometre positions to metres before orbit interpolation. The 4.3.0 writer emits Version 2. The kilometre encoding can alter the last bits of a sample coordinate. The position changes also affect derived velocities, relativistic clock corrections, DGNSS pseudorange corrections and solutions based on those states.
- `integrity::normal_q` is SciPy 1.18's `norm.sf`, Cephes `ndtr(-x)` built with contraction off and portable `libm`, bit for bit. Like Cephes it returns zero from `x` of about 37.68, where 4.3.0 returned the subnormal tail up to about 38.5, and other values can differ from 4.3.0's `0.5 * erfc(x / sqrt(2))` in the last bits.
- `integrity::normal_q_inv` is SciPy 1.18's `norm.isf`, `-ndtri(p) * scale + loc` with Cephes `ndtri`, unit scale and zero location, bit for bit. Values can differ from 4.3.0 in the last bits: `normal_q_inv(0.01)` is one unit in the last place higher and `normal_q_inv(5e-8)` one lower. `normal_q_inv(0.5)` stays `+0.0`.
- `integrity::erfc_inv` is SciPy 1.18's `erfcinv`, Cephes `-ndtri(0.5 * y) * M_SQRT1_2`, bit for bit, and can differ from 4.3.0 in the last bits. `erfc_inv(1.0)` is `-0.0` as in SciPy, where 4.3.0 returned `+0.0`. At the least subnormal `y`, where `0.5 * y` rounds to zero and SciPy returns infinity, `erfc_inv` keeps 4.3.0's finite log-domain solve.
- `error_metrics::vertical_radius_at`, and the one-dimensional radii `horizontal_radius_at` and `spherical_radius_at` take for a degenerate horizontal or rank-one covariance, including the CEP, R95, R99 and SEP of the `metrics_from_*` functions there, are `sigma * sqrt(2) * erfc_inv(1 - p)` with the new `erfc_inv`, and can differ from 4.3.0 in the last bits. A zero probability still gives a radius of `+0.0`.
- `estimation::mad_spread` follows SciPy 1.18's `median_abs_deviation(values, scale='normal')` bit for bit. It divides the median absolute deviation by `0.6744897501960817`, where 4.3.0 multiplied it by `MAD_GAUSSIAN_CONSISTENCY`, `1.482602218505602`. The estimate is returned when it equals the floor, so a zero estimate with a `-0.0` floor is `+0.0` where 4.3.0 returned `-0.0`. This can change `fit_power_law_noise` octave scatter, dominance, regions and coefficients, and the retained pairs, slope scatter, rate, uncertainty and covariance from `velocity_midas`. Those changes also affect `network_field` station velocities and uncertainties, and `detect_steps` scores and candidate selection. The scores from `periodicity_strength` and `periodicity_strength_with_sample_interval` and the correction from `sidereal_filter` with `SiderealTemplateMethod::RobustMad` can also change.

### Fixed

- MCP `predict_passes` rejects durations that collapse to zero microseconds, durations or endpoints outside the signed 64-bit range, and TLE files with no accepted records. For representable windows, it reports rejected UTC calendar instants and UT1 coverage failures separately.
- MCP `error_metrics` applies the CLI's direct ENU covariance validation and ellipse calculation to supplied matrices.
- An explicit Dormand–Prince 8(5,3) request for a `PropagationResult` dense interpolant returns `PropagationError::InvalidInput` instead of succeeding without an interpolant. The dense option has no effect on the DP853 state-transition matrix. Use `StatePropagator::ephemeris` to sample the continuous DP853 trajectory, or select DP54 for a reusable dense interpolant.
- `ppp_filter_update` returns `NegativePosteriorVariance` and preserves the prior buffers when a participating state's posterior variance is negative. This departs from RTKLIB `filter`, which commits the invalid variance.
- RTCM 1020 broadcast conversion rejects orbit and clock values outside their signed field widths and age or accuracy values outside their unsigned field widths.
- RTCM MSM assembly rejects skipped UTC labels with a typed input error and accepts valid positive leap-second labels.
- SP3 linear clock interpolation keeps finite results when the weighted numerator overflows.
- Precise sample constructors accept finite nonzero SI positions outside the SP3 text coordinate range. Text sentinels are filtered when extracting parsed SP3 samples.
- Default precise sample constructors retain single-record satellites alongside longer series, so sparse satellites do not prevent interpolation for satellites with complete orbit data.
- SP3 orbit interpolation recovers finite positions when the metre-valued Neville recurrence overflows, including at exact sample nodes.

- Checked RTKLIB DOP tests the rank of the angular geometry before interpreting the computed variances. Repeated bearings one turn apart, opposing bearings on one meridian, and coplanar rays give `Singular`. Distinct elevations can yield a solution even when their binary64 sines coincide.
- Station validation for ocean loading no longer requires a squared norm. HARDISP and ARG2 obtain the meridian from the horizontal coordinates near the rotation axis. ARG2 also preserves representable constituent sums after intermediate overflow, including subnormal motion.
- A geoid cell with four samples equal to `f64::MAX` now interpolates to `f64::MAX` if PROJ's finite arithmetic overflows.
- RTCM MSM assembly keeps observations from different reference stations apart and rejects invalid callback dates and leap labels, including labels past the fractional end of a historical UTC minute. RTCM MSM and RINEX keep both solver clock fields in range for receives at the end of a civil day or during a leap second.
- RTCM MSM assembly rejects non-finite J2000 receive seconds before selecting epoch corrections or returning solver inputs.
- PPP rejects singular innovation covariance using the participating state block and measurement noise, including when the noise is the entire covariance.
- The relative-positioning filter handles extreme signed ambiguity lock counts without integer overflow.
- UTC SP3 interpolation keeps records across 1972-01-01 in chronological order and can evaluate an omitted historical leap record between its neighbours. GLO SP3 interpolation uses the leap boundary three hours after UTC midnight. Civil split and nanosecond queries can distinguish adjacent SP3 nodes even when their scalar seconds coincide. Civil queries that name nonexistent labels in historical UTC or GLO return `InvalidInput`.
- Scalar and exact SP3 queries into a skipped historical UTC or GLO second return `InvalidInput` for parsed and cached products and for mapped products on the civil interpolation axis.
- Earth-fixed orbit scoring accepts chronological GLO products containing a leap record. Prediction lookup uses the leap record's position and clock at its original label.

- `range_rate_and_ratio` and `doppler_shift` return a frame error for a target coincident with the station. When the squared distance vanishes or overflows, or the velocity conversion overflows, the radial projection retains the station contribution and resolves finite rates up to the binary64 limit. `doppler_shift` rejects non-finite carrier frequencies and shifts.
- `cw_stm` and `cw_propagate` recover finite components when intermediate products or quotients overflow, including the phase `n * dt`. A matrix or propagated state outside the finite range now returns `RtnFrameError::InvalidInput` where 4.3.0 could return infinities or NaNs in `Ok`.
- CNAV and CNAV-2 orbit evaluation rejects a nonpositive propagated semi-major axis. The checked broadcast evaluators return `Error::InvalidInput` for that orbit.
- `BroadcastStore` now checks CNAV and CNAV-2 elements from RINEX before evaluating position, velocity or a positioning state. For eccentricity outside `[0, 1)`, nonpositive `sqrt_a` or a nonpositive propagated semi-major axis, exact-epoch state queries return `Error::InvalidInput` and optional lookups yield no state.
- CNAV mean motion uses `√μ/√A0/A0` when `μ/A0` overflows. For `μ = f64::MAX` and `√A0 = 0.5`, this gives `8·√μ` where 4.3.0 returned `Error::InvalidInput`.
- CNAV clocks accumulate an overflowing clock polynomial or sum of clock terms exactly before conversion to binary64. This preserves residuals after cancellation, including at `±f64::MAX`. If a velocity intermediate overflows, the evaluator can recover the velocity and clock by scaling the time derivatives. The position–velocity dot product can use an extended exponent to recover a finite clock correction even when a velocity component is outside the binary64 range.
- CNAV orbital harmonics use double-angle identities when a finite argument of latitude is too large to double in binary64, preserving the position for such angles.
- `SpaceWeatherTable` accounts for leap seconds and UTC drift when
  selecting the three-hour Ap history and interpolating the centered
  81-day flux. It rejects skipped UTC labels and keeps the interpolation
  finite for extreme finite fluxes and distant monthly predictions.
  Monthly coverage can end beyond the largest CSV year.
- Prevent premature overflow of the Bowring arguments and loss of transverse contributions to extreme heights in the PROJ conversion from ECEF to geodetic coordinates.
- Keep weighted Runge–Kutta stages and Dormand–Prince 8(5,3) dense weights in range through the state update. Preserve cancellation in stage sums and variational products. Check dense samples and event states before use.
- Prevent underflow of Runge–Kutta 4 step fractions, Dormand–Prince 5(4) weighted rates and squared defects, and Dormand–Prince 8(5,3) relative tolerance scales. Retry unrepresentable trial states in Runge–Kutta 4 and Dormand–Prince 5(4) and recover from oversized Dormand–Prince error ratios and initial probes.
- Check DP54 derivatives before reusing or storing them. Reject non-finite dense query epochs and remove the zero-fraction shortcut for short nonzero segments.
- Validate numerical transition-matrix inputs before returning zero-span identity. Keep finite-difference stencils clear of a central force singularity.
- Prevent successful SPK queries with invalid polynomial values, derivatives, or composed states. Retain cancellation in overflowing recurrences and chain sums. Skip invalid unused target legs during recovery and avoid false coverage errors and off-by-one record selections when the record offset overflows.
- Avoid premature overflow of orbital-plane position coordinates and underflow of their projections when converting elements to an inertial Cartesian state.
- `solid_earth_pole_tide` preserves the direction of finite stations off the polar axis even when squaring their coordinates underflows or overflows. It returns a finite displacement when extreme polar motion overflows a wobble projection in arcseconds but the displacement fits in metres.
- With ionosphere correction enabled, `solve_rtklib` returns `RtklibSppError::InvalidInput` for non-finite Klobuchar coefficients. A NaN period coefficient could silently select the night-time delay during daylight.
- `klobuchar_native`, `klobuchar` and `ionosphere_delay` retain the zero delay at the horizon or below the receiver height cutoff even when the squared frequency ratio overflows. They recover finite carrier delays when the L1 amplitude, the L1 delay in metres or the frequency scaling overflows.
- The Klobuchar amplitude and period polynomials recover from intermediate overflow before applying their lower bounds. This preserves the night-time branch when the period falls below 72,000 s and keeps positive daytime amplitudes after cancellation.
- Dual-frequency slip detection uses the RTKLIB geometry-free and Melbourne–Wübbena measurements. Geometry-free and Melbourne–Wübbena differences near the binary64 limit can survive an overflowing product, and a Melbourne–Wübbena step at the cycle gate stays within the strict gate even if the meter step overflows. An unrepresentable measurement no longer panics PPP preparation.
- RTK and PPP preparation use their respective RTKLIB ionosphere-free measurement order. Finite code and phase combinations survive overflow of a wavelength, phase conversion or weighted term, including zero cycles. Narrow-lane fixing recovers offsets lost to gamma cancellation or overflowing frequency arithmetic. Wide-lane fixing retains cancelling samples across a sum overflow and distinguishes the signed 64-bit endpoints from adjacent out-of-range integers.
- Doppler conversions recover finite range rates and frequency shifts when the intermediate product overflows, including at a carrier of 299792458 Hz with a magnitude of 2¹⁰⁰⁰.
- Velocity least squares distinguishes a dependent design with a spurious nonzero pivot from a full-rank design with a lost pivot. It recovers finite speeds, clock drifts and residuals through overflowing squares, clock conversion and prediction, and preserves finite observation rates when the satellite clock term overflows before cancellation. It keeps covariance independent of the rates and recovers nonzero speeds when a squared norm underflows to zero.
- Exact DGNSS base geometry no longer loses both small squared components when each is half the spacing at the dominant square. Scalar and exact base corrections share the range and direction checks. The scaled range calculation preserves cancellation within the Sagnac term and between that term and the uncorrected distance. It rejects a corrected range outside binary64.
- Pseudorange-placed geometry and satellite state return a typed input error when subtracting the transmit epoch from the reception epoch would yield an infinite flight time.
- The IONEX slant delay read the grid on the receiver's side of a pole when the line of sight crossed it. From 85° N looking due north at 5° elevation the pierce point lies at about 78.5° N on the far meridian, and 4.3.0 read the grid 180° of longitude away from it. A receiver poleward of 70° whose pierce point has crossed the pole now takes RTKLIB `ionppp`'s far-side longitude, `λ + π − asin(q)`.
- `SbasIonoGrid::slant_variance_m2` returns `None` for an epoch that is not finite, and where a grid point's epoch or GIVE variance makes the variance non-finite, where it returned `Some(NaN)` or `Some(inf)`.
- `RinexClock::clock_s`, `clock_s_at_instant` and `clock_s_at_gps_seconds` return a finite bias between two finite biases whose difference leaves the binary64 range, such as `-1e308` and `1e308`, where 4.3.0 returned `inf` from `c1 − c0`.
- `nequick_g_stec_tecu` returns `Error::InvalidInput` as soon as the electron density along the ray is not finite. The integrator previously kept splitting such panels down to its 50-level limit, about 2^50 evaluations. A near-vertical ray from a receiver at a pole to a satellite overhead at another longitude reached that path through its undefined perigee and now returns the vertical TEC.
- The SP3 clock spline's not-a-knot condition at the last node used the last interval where SciPy uses the one before it. Clocks on a sub-arc whose last two intervals differ, such as one with a missing record or bad-clock value before its last node, were wrong between nodes, most near the end of the sub-arc: by 51.7 µs on a linear clock in the regression case. On open, a Version 1 or 2 store written by 4.3.0 refits arcs of three nodes or arcs of four or more nodes with unequal final intervals only if a contiguous run of clock nodes matches every arc time bit for bit. It keeps the stored coefficients if that run is absent or any time differs, and rejects a matching run whose refit produces non-finite coefficients.
- `try_azimuth_elevation_rtklib` returns `DopError::InvalidInput` at the geocentre and at nearby receivers whose RTKLIB geodetic height is at or below `-RE_WGS84`. `rtk::apply_elevation_mask` now rejects nonzero bases without a local frame as `DoubleDifferenceError::InvalidInput`. 4.3.0 already rejected the exact geocentre.
- `visible`, `visibility_series`, `passes`, `dop_at_epoch` and `dop_series` return `DopError::InvalidInput` for a receiver without a local frame, whose RTKLIB geodetic height is at or below `-RE_WGS84`: the geocentre and the receivers within half a unit in the last place of `RE_WGS84` (about 4.7e-10 m) of it. `visible`, `visibility_series` and `passes` also return it for a non-finite receiver, where they reported no visible satellites.
- Observable predictions that report or use topocentric angles return `ObservablesError::InvalidInput` with `ObservablesInputErrorKind::OutOfRange` for a receiver without a local frame, whose RTKLIB geodetic height is at or below `-RE_WGS84`: the geocentre and the receivers within half a unit in the last place of `RE_WGS84` of it, where they returned finite angles. This covers `predict` and its batch forms, `predict_with_media`, `predict_transmit_geometry`, `pseudorange_transmit_geometry`, `predict_ranges_with_media` with media corrections, the emission-media batches and `EmissionMediaReceiverContext::new`, and the scenario paths built on them. Velocity solutions, DGNSS base corrections and PPP solves read no local angle there unless an option does, and still succeed for such a receiver: the default `solve_kinematic_ppp`, whose filter starts at the geocentre, still solves every epoch. A PPP solve whose elevation weighting, troposphere model, elevation cutoff or receiver antenna correction reads the angles returns `FloatSolveError::InvalidInput` or `KinematicSolveError::InvalidInput` naming that option, where it used finite angles there.
- `itrs_to_topocentric` and `itrs_to_topocentric_skyfield` decide coincidence from the station's `geodetic_to_itrs` position in kilometres, so a target at that position returns `FrameTransformError::InvalidInput`, including at one step above `-6378.137` km altitude on the equator.
- Orbit fits with a JPL DE ephemeris end their one-second integration buffers at the contiguous data records around the observations. A file without its final record no longer refuses observations that end at the last record present.
- `second_of_day_from_instant` keeps a split Julian date just before midnight on its own day. Such dates had taken second zero. The compact `IonoModel::GalileoNequickG` arm now evaluates them at the end of the day in the supplied instant’s time scale. The `IonoModel::Klobuchar` arm takes seconds of week from the GPS origin in the supplied scale.
- `tropo_zwd_delay_xyz` rejects an all-zero satellite position, which RTKLIB treats as missing. `zwd_zenith_wet_delay` and `tropo_zwd_delay_xyz` report a delay that overflows as an input error instead of returning a non-finite value.
- Station displacement and PPP corrections accept the last representable second before midnight, which rounded to hour 24 and was rejected. The solid Earth and pole tides evaluate it at the largest fractional hour below 24.
- `tides::ocean_tide_loading` and `tides::ocean_tide_loading_arg2` return `TideError::InvalidInput` when the displacement is not representable. In 4.3.0 `ocean_tide_loading` evaluated ARG2 and returned the non-finite displacement inside `Ok`.
- `GeoidGrid` values loaded from NGA EGM2008 rasters return NaN from the undulation and height methods for an infinite latitude. They had clamped it to the grid's north or south edge and returned that edge's finite undulation. `GeoidGrid::undulation_proj_rad` still returns `ProjVgridshiftError::NonFiniteCoordinate` for it.
- Every other geoid grid, and the zero-setup `egm96_undulation` and `geoid_undulation` lookups and their batch forms and `f64` height conversions, return NaN for an infinite latitude. They had clamped it to the grid's north or south edge and returned that edge's finite undulation.
- `OrthometricHeightM::to_ellipsoidal_height_deg` and `to_ellipsoidal_height_rad` return `TerrainDatumError::Terrain(Error::InvalidInput(..))` for a non-finite latitude or longitude, a latitude more than `1e-12` radians beyond a pole, which PROJ 9.3.0's forward step refuses, or a NaN orthometric height. In degrees the pole test applies to the latitude multiplied by PROJ's `DEG_TO_RAD`, so `-90` and `90` degrees are accepted. They had returned the NaN, edge-value or pole-value height inside `Ok`.
- A regional `GeoidGrid` whose western edge is at or beyond 180 degrees, such as a 230 to 300 degree east crop of an NGA raster, or whose extent crosses 180 degrees, evaluates every longitude PROJ 9.3.0's extent test places in it, in either longitude convention, and every longitude PROJ's forward step places in it after reducing it with `adjlon`, however many turns from the grid. Orthometric height subtracts the default undulation and ellipsoidal height adds the undulation after PROJ's forward longitude reduction. In 4.3.0 the default undulation and height methods normalized longitude to `[-180, 180)` before clamping to the grid's original bounds. `GeoidGrid::undulation_proj_rad` and the default lookups read a western edge at or beyond 180 degrees one turn further west, as PROJ reads such a GTX header, so an in-grid query can change by as much as a column difference. For rows `[0, 10]` m spanning 230°–240°, 235° now gives about 5 m where the default gave 0 m. In a 170°–180° window, −180° now selects the east edge where the default selected the west edge. The 4.3.0 checked lookup used its own extent test. Outside the extent, the clamp described under [Changed](#changed) can also move an outlying longitude from the western to the eastern edge.
- A full-world `GeoidGrid` laid out from 0 to 360 degrees with its last column repeating the 0 degree meridian reads the meridian of a longitude west of 0 degrees or east of 360 degrees: the longitude is reduced with PROJ's `adjlon` and, where that is still west of 0 degrees, one turn is added. In 4.3.0 the lookup wrapped such a grid over its column count, more than a turn, and read another meridian. In a 90°-spaced grid with samples `[0, 10, 20, 30, 0]` m, both −90° and +270° now read 30 m at 270° where 4.3.0 read 0 m at 360°. The raw inverse lookup retains column-count wrapping for −90°. For ellipsoidal heights at +270°, PROJ’s raw forward step adds 0 m at the reduced longitude −90°, and Sidereon adds 30 m after mapping back to 270°.
- `GeoidGrid::undulation_proj_rad` evaluates every coordinate within the grid's extent, as PROJ 9.3.0 does, including where rounding puts the cell index a little past the last row or, on a regional grid, the last column. It had returned `ProjVgridshiftError::CoordinateOutsideGrid` there, as at the north pole of the coarse 30-degree grid. A regional grid's longitude extent is tested as PROJ tests it, after adding one turn to a longitude west of the grid or taking one from a longitude east of it.
- `ils::lambda_ils_search` returns the integer vector its search scored for ambiguities from 2^52 cycles, where rounding the back-transformed candidate could return a neighboring integer. From 2^53 cycles, where a unit step can repeat a candidate, or when integer decorrelation leaves the exact binary64 range, the search keeps the forward and inverse unimodular transforms exact in 128-bit integer arithmetic, compares candidate distances exactly across all pivot scales, and reports an input error when decorrelation overflows that range.
- Multi-system positioning DOP returns finite values for full-rank geometry whose weighted normal matrix loses range when formed or inverted, such as a design column that underflows when squared, by a column-scaled QR solve of the weighted design. The same QR solve gives the DOP where the inverse at the caller's weights is finite but has a negative trace, `qE + qN + qU`, `qE + qN`, `qU` or clock variance, so NumPy has no DOP. Weights are divided by the power of four `4^k` with the largest weight in `[4^k, 4^(k+1))`, in place of the largest weight, and the inverse formed again only where the inverse, a variance or a DOP scalar is not finite at the caller's weights. That rescaling is exact wherever no product is subnormal, so a rescaled inverse with a negative variance also goes to the QR solve, which factors the design with each weight's square root divided by the square root of the power of four, or by a smaller power of two where the smallest root would then be subnormal, pivots completely where the weighted rows' largest magnitudes span more than 2, and forms the inverse factor with an unbounded exponent before rounding it to binary64. DOPs from the rescaled inverse, and from the QR solve where the largest weight is outside `[1, 4)`, can change by rounding. Rank-deficient geometry returns `DopError::Singular` even when rounding leaves nonzero pivots.
- The column-scaled QR solve behind single-clock and multi-system DOP, the single-clock cofactor helpers, and `dop_from_design_rows` and `geometry_cofactor_from_design_rows` with three position columns pivots completely where the largest magnitudes of the weighted rows span more than 2: each Householder step exchanges rows and columns to take the largest remaining magnitude as its pivot. In the caller's order, a row much heavier than the rows it reduced, with a small or zero entry in the pivot column, mixed into them with coefficients near 1, and they lost their precision: with lines of sight `(1, 0, 0)`, `(0, 1, 0)`, `(0, 0, 1)` and a `(0.6, 0.8, 0)` row of weight `2^-k` beside unit weights, a light row anywhere but last gave a GDOP off by up to 3.7e-4 relative at `k = 80` and 72% at `k = 105`, and `DopError::Singular` from `k = 105`. Every order of those rows now gives the exact GDOP rounded to binary64 at `k` = 60, 80, 100, 106 and 1074. With the `(1, 0, 0)` and `(0.6, 0.8, 0)` rows both at weight `2^-k`, where some orders returned `DopError::Singular` from `k = 106`, every order now gives the same GDOP, three binary64 steps below the exact value, at `k` = 56, 80, 104, 200 and 1074.
- With three position columns, `dop_from_design_rows`, and `geometry_cofactor_from_design_rows` where the cofactor is finite, no longer return `DopError::Singular` where the QR solve is taken and the inverse factor and every DOP are finite but the binary64 triangular solve passed the binary64 range: `R^-1` itself, or the solve against `2^-r` times the identity where the largest weight is below 1, so that `2^-r` is above 1. The inverse of the triangular factor is formed in arithmetic with binary64 rounding and an unbounded exponent, and its rows are divided by the column scales and by `2^r` before they are rounded. Only rows with a design column whose largest magnitude is above 1 reach this, such as `2^100 · [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 2^-1030]]` at unit weights, or the same rows with `2^-1000` in place of `2^-1030` at weights `2^-60`, both with a GDOP of about `2^931`.
- Confidence ellipses return finite semi-axes when an eigenvalue or a squared axis exceeds the binary64 range, taking the square roots separately. Where rounding makes an eigenvalue of a positive semidefinite block negative, the minor axis comes from the exact determinant. The two direct integrity ellipse calls reject a supplied block with a negative diagonal or negative determinant as `IntegrityError::NotPositiveSemidefinite`, including blocks that previously gave a zero minor axis. The two DOP wrappers return `DopError::InvalidInput` for `covariance`, and `horizontal_error_ellipse` returns it for `covariance_enu_m2`. Internal projection and rotation callers (`sbas_protection_levels`, `metrics_from_ecef_covariance_m2`, `metrics_from_position_covariance`, `error_ellipse_from_geometry`, and ECEF or `PositionCovariance` geofence uncertainty) clamp negative eigenvalues within `1e-12` relative to the covariance scale.
- `error_metrics` 3x3 eigensolves, DRMS, 2DRMS, MRSE, horizontal percentile radii, and full-rank and rank-two spherical radii return finite, accurate values when variances, variance sums, or quadrature intermediates overflow or underflow and for upper-tail probabilities up to `1.0 - f64::EPSILON / 2.0`, and reject non-finite or extreme-scale indefinite covariances.
- `quality::normality` evaluates nonconstant samples whose moments underflow or overflow at a usable scale. These returned `ZeroVariance`, or NaN inside `Ok`. Shapiro–Wilk evaluates samples whose range overflows.
- `Sp3::position_rtklib` and `Sp3::transmit_state_rtklib` sum the eccentricity dot product of the relativistic clock term in axis order, as `dot3` in RTKLIB's `peph2pos` does. 4.3.0 summed it from the last axis, which changes the last bits of the clock offset for some states.
- Supplied-state observations recover a unique retarded position analytically when the constant-velocity light-time iteration fails to converge. Full-chain observations recover finite solar and terrestrial deflection, Earth-limb nadir checks, and high-altitude station positions when intermediate norms or metre conversions overflow. SPK observations validate Chebyshev record midpoints and radii. From the end of the last record they evaluate that record as jplephem does, and other descriptor-covered epochs extrapolate the first or last record under CSPICE's indexing rules.
- `itrs_to_geodetic_compute` retains longitude from its kilometre input when both horizontal coordinates underflow to zero in astronomical units and the direction is still present in kilometres. If either astronomical-unit component remains nonzero, longitude comes from those converted coordinates. In `frame::itrf_to_geodetic`, the direction must survive the initial conversion from metres to kilometres. For example, `(0, 2^-1074, 6356752)` m returns longitude 0 rad because its positive y component underflows to zero in kilometres. Ground tracks derive longitude from the rotated astronomical-unit coordinates, where the horizontal direction must still be present. The geodetic reduction also recovers finite coordinates when its squared norms overflow. `gcrs_to_topocentric_compute` rejects coincident targets with `FrameTransformError::InvalidInput` and recovers finite topocentric coordinates across overflow, underflow, and high-altitude station domains in both compatibility modes. `itrs_to_topocentric` preserves zero azimuth within `AZIMUTH_ZENITH_EPS` when the squared radius underflows.
- Reduced-orbit `drift`, `drift_with_validity`, `piecewise_drift`, `piecewise_drift_with_validity`, and source-backed drift evaluations recover finite per-epoch errors and RMS drift when squared errors overflow and return a typed error when a per-epoch norm is unrepresentable.
- ECEF normal gravity evaluates the polar axis directly and points along that axis. `ocean_tide_loading`, `ocean_tide_loading_arg2` and `ocean_tide_loading_rtklib` return a typed error on the rotation axis, where BLQ west and south directions are undefined.
- GNSS velocity solves use the transmit states and line-of-sight range rates directly, including for receiver positions on the rotation axis.
- Single-epoch `static_positioning::solve_static` scales extreme-magnitude Jacobians and weights by exact powers of two so trust-region and Huber robust solves and geometry diagnostics are recovered without intermediate overflow or premature gradient exits, and `StaticResidual::robust_weight_ratio` stays finite when a subnormal weight multiplier underflows `base_weight` to zero.
- When standard deviations or residuals overflow or underflow RTKLIB's unscaled normal equations, the settled single-point and single-epoch static step is the weighted least-squares step instead of a singular-design error. Uniform power-of-two scaling is used where it loses no residual to underflow; otherwise each receiver clock is eliminated through its weighted mean and the position is solved by row- and column-pivoted Householder QR with every weight, residual and reflection carried at its own binary exponent. A light satellite's pull through a large residual, small residuals beside a weak outlier in the same clock, and a second constellation beside a much larger clock residual are kept, within a row-wise condition bound of the exact solution (`tests/fixtures/spp_whitened_step_wls.json`).
- SI force sums follow perturbation registration order with the central attraction last, as Orekit does. 4.3.0 added relativity, then empirical accelerations and forces evaluated through their kilometre kernels, such as drag, after all other perturbations. Normalized-QR fits that combine these forces with others change accordingly.
- SI relativity validates its inputs as the kilometre evaluation does: it rejects a zero, negative, NaN or negative infinite light speed with `InvalidInput` and returns zero acceleration and partials for the disabled limit `c_km_s = +inf`. 4.3.0 normalized-QR fits accepted a negative light speed and failed at `+inf`.
- `Iers2010EarthOrientationProvider::orientation_at_tt` accepts a split TT within the rounding of a binary64 TDB epoch at the first or last EOP epoch, so arcs can end at either boundary of strict coverage.
- Dormand–Prince 8(5,3) in normalized-QR fits and propagation accepts the infinite velocity tolerance that Orekit's Cartesian tolerances give a zero velocity with finite positive radius squared and gravitational parameter, leaving velocity out of step control as Hipparchus does; propagation bounds velocity by the position tolerance when radius squared is zero or overflows, when `mu` is non-positive or non-finite, or when a nonzero velocity's tolerance is non-finite or underflows to zero. 4.3.0 returned `InvalidInput` for it. `DormandPrince853::integrate` still requires finite tolerances.
- `DormandPrince853::integrate` and Dormand–Prince 8(5,3) propagation with `min_step = 0.0` take the smallest positive step first where the first guess of the initial step is below the binary64 range at time zero. 4.3.0 returned `PropagationError::NumericalFailure` ("step does not advance time"); a positive `min_step` still bounds that step.
- `ils::bounded_ils_search` and `ils::lambda_ils_search` report a ratio of `f64::MAX` where the runner-up score divided by a positive best score exceeds the binary64 range, such as a best score near `1e-310` against a runner-up of one. They returned an infinite ratio inside `Ok`. The ratio test passes there for every finite threshold, as it did.
- `rtn_to_eci_rotation`, the RTN covariance transforms, `relative_state`, `absolute_from_relative` and covariance propagation in `CovarianceFrame::Rtn` return the frame of any finite state with a nonzero `r x v`. They return `RtnFrameError::ZeroPosition` only where every component of `r` is zero and `RtnFrameError::ParallelPositionVelocity` only where `r x v` is the zero vector. 4.3.0 also rejected positions and orbit normals shorter than `1e-30`, returned zero or NaN axes inside `Ok` where `|r|` or `|r x v|` overflowed, and used a zero frame rate where `|r|^2` overflowed. Where Orekit's binary64 construction of the frame meets a zero or non-finite axis, and where its relative-state transforms carry a non-finite intermediate, Orekit's operations are repeated with an unbounded exponent range, with binary64's 53-bit rounding at each operation and one final rounding to binary64. The frame is then Orekit's for the same directions at any scale where its intermediates are normal, including for `r` and `v` within about `2^-511` rad of parallel, and a relative or absolute state is refused as non-finite only where it lies outside the binary64 range. The chief `r = (2^-600, 0, 0)` km, `v = (1, 1.3 * 2^-530, 0)` km/s has the identity frame. For the chief `r = (2^-600, 0, 0)` km, `v = (0, 2^-100, 0)` km/s, the deputy `((2^-600, 0, 2^500), (0, 2^-100, 2^-100))` has the relative velocity `(0, 0, 2^-100)`, and the relative state `((0, 0, 2^500), 0)` has the absolute state `((2^-600, 0, 2^500), (0, 2^-100, 0))`.
- `eci_to_rtn_covariance6`, `rtn_to_eci_covariance6` and covariance propagation with a `CovarianceFrame::Rtn` initial covariance, output frame or `ProcessNoise::RtnAccelerationPsd` return the rotation of any accepted covariance whose entries stay finite. 4.3.0 validated the rotated matrix again against its own largest diagonal entry, which the rotation can shrink, and returned `InvalidInput` ("not positive") for an accepted covariance with a negative eigenvalue below `-1e-10` times the rotated largest diagonal entry, such as position block `diag(1, 0, -0.9e-10)` at `r = (4000, 4000, 4000)` km, `v = (5, -5, 0)` km/s.
- `encounter_plane_covariance` and `collision_probability` accept 3x3 covariances whose mirrored entries differ by up to `1e-9` times the largest absolute entry (at least `1e-9`), the tolerance of the covariance input to `rtn_to_eci`, and check positivity on the symmetric part. 4.3.0 rejected mirrored entries differing by `1e-12` km² or more, which one rounding exceeds for entries of 8192 km² and above, so it refused position covariances rotated from RTN by `rtn_to_eci` or `rtn_to_eci_covariance6` with large along-track variances. A covariance that fails the symmetry or positivity check returns `ConjunctionError::NotPositive` for `covariance_km2` in `encounter_plane_covariance`, or for `object1.covariance_km2`, `object2.covariance_km2` or `combined_covariance_km2` in `collision_probability`.
- The last minute of a UTC day now ends where ERFA 2.0.1 `eraDtf2d` ends it, at `60 + (dat24 - (2 * dat12 - dat0))` s with the day's drift removed. 4.3.0 accepted a `23:59:60` label on every rubber-second day before 1972, since TAI-UTC at the next midnight exceeds TAI-UTC at this one by the day's drift, and `TimeScales::from_utc` returned the next day's instant for it (1965-05-05 23:59:60.5 resolved to 1965-05-06 00:00:00.5). It accepted `:60` up to 61 s on the days from 1963 to 1971 that end with a step up, and it accepted the labels UTC skipped where TAI-UTC stepped down at 1961-08-01 (by 0.05 s) and 1968-02-01 (by 0.1 s), resolving 1961-07-31 23:59:59.97 to an instant after 1961-08-01 00:00:00. The 23:59 minute now ends at 60.005 s on 1960-12-31; at 60.1 s on 1963-10-31, 1964-03-31, 1964-08-31, 1964-12-31, 1965-02-28, 1965-06-30 and 1965-08-31; at 60.107758 s on 1971-12-31; at 59.95 s on 1961-07-31 and 59.9 s on 1968-01-31; at 61 s on the leap-second days; and at 60 s on every other day. For a label known to be UTC, `TimeScales::from_utc`, and `TimeScales::from_scale` with a UTC label or with a GLONASST label whose UTC label three hours earlier falls there, return `CoverageError::InvalidInput` with `TimeScaleInputErrorKind::InvalidCivilTime` for a label at or past that second. So do, with their own invalid-time errors: `omm::parse_epoch`, an OMM `EPOCH` with `TIME_SYSTEM` `UTC` or none, and an OMM `CREATION_DATE`; `bias::civil_datetime_instant` with `TimeScale::Utc`; SP3 epoch records and the header line-1 start in a file whose `%c` time system is `UTC`; RINEX observation epochs and header times, and RINEX clock epochs, in a file whose time system is `UTC` or `GLO`, which those readers take as UTC, with `RinexClock::insert_record`, `RinexClock::set_time_system`, `RinexClock::clock_s` and the nearest-microsecond writer in such a clock product; GLONASS records in RINEX navigation files, whose epochs are UTC; and the paths built on `TimeScales::from_utc`: reduced-orbit fits and evaluations (`InvalidInput`), `EarthOrientation::from_utc` (`FrameTransformError::InvalidInput`), and the TCA probability, finder and screener paths (`TcaError::InvalidInput`). A decimal second that reaches 60 s or 61 s only through rounding on its 16th fractional digit still carries to the next minute. Reduced-orbit source sampling skips a grid step on such a label, as it skips an epoch the source cannot evaluate, and still counts it in `requested_samples`. `UtcInstant::try_time_scales`, which 4.3.0 documents as returning `None` only outside years 0 through 9999, reads an instant in the skipped 0.05 s or 0.1 s on its day's TAI-UTC, as 4.3.0 did. `TimeScales::from_scale` with a TAI, TT or GNSS label still resolves every instant across those steps.
- `Sp3::parse` reads the start epoch on header line 1 under the time system the `%c` line names, as it reads the epoch records. In a file in GPS, Galileo, BeiDou, QZSS, IRNSS or TAI time, a `23:59:60` start names no instant, and `Sp3::declared_start_j2000_s` is `None` for it, as for a start it cannot read; 4.3.0 returned the start of the next day plus the fraction, 536500800.5 s for `2016-12-31 23:59:60.5`. Exact SP3 validation reports such a start as missing.
- `Iau2006Rotation::from_utc` rounded a part of a two-part UTC date whose magnitude is just below one half, such as 0.49999999999999994, to a whole day, where ERFA `eraJd2cal` takes `ERFA_DNINT` of it as 0; the day fraction then lost its last bit and the TAI date could miss ERFA's by one unit in the last place. It now separates the parts as `eraJd2cal` does, and so do `utc_to_tai_jd` and `tai_to_utc_jd`.
- `propagate_kepler` advanced a parabolic orbit's Barker mean anomaly `D + D^3/3` at `sqrt(mu / p^3)`, half its rate `2 sqrt(mu / p^3)`, so parabolic elements moved at half speed.
- `solve_kepler`, `mean_to_eccentric` and `mean_to_true` returned an infinite Barker anomaly and a true anomaly of exactly pi inside `Ok` for a parabolic mean anomaly above `f64::MAX / 1.5`, where `1.5 M` overflowed. `asinh(1.5 M)` is taken as `ln 3 + ln M` there, and `D` stays finite up to `f64::MAX`.
- `coe2eq`, `coe2mee`, `eq2coe` and `mee2coe` reflected the longitude of perigee of an elliptical equatorial orbit, and the true longitude of a circular equatorial one, at an inclination above 90 degrees. For a retrograde equatorial orbit that reversed the signs of `h` (`g`) and of the longitudes from those of an inclined orbit with the same perigee, and the equinoctial sets now take the angles as `rv2coe` returns them.
- `rv2coe` returned a right ascension of the ascending node for an equatorial orbit whose node vector exceeded `1e-8`. The node of an equatorial orbit is NaN, as documented.
- `eccentric_to_true` returned pi/2 or 3pi/4 (3pi/2 or 5pi/4 for a negative anomaly) inside `Ok` for a hyperbolic anomaly where `sqrt((e - 1)(e + 1)) sinh H` or `cosh H` overflowed, above `|H|` of about 709.93 at `e = 2`; the true anomaly there is the asymptote `acos(-1 / e)` to binary64 precision. Above an eccentricity of `1.34e154`, where `(e - 1)(e + 1)` overflowed, it returned pi/2 or 3pi/2 for every nonzero `H` and NaN for `H = 0`, and `mean_to_true` took its true anomaly from it. The true anomaly is `2 atan(sqrt((e + 1) / (e - 1)) tanh(H / 2))` there.
- `true_to_eccentric` returned an infinite or NaN hyperbolic anomaly inside `Ok`, and `true_to_mean` returned `NonFinite { field: "ecc_anom" }`, for a true anomaly a few ulps inside the asymptote, where `1 + e cos(nu)` evaluated to zero, and for every true anomaly above an eccentricity of `1.34e154`, where `(e - 1)(e + 1)` overflowed. `newtonnu`'s quotient and mean anomaly are infinite or NaN there too. Above `1.34e154` both functions take `H = asinh(sqrt(1 - 1/e^2) sin(nu) / (1/e + cos(nu)))`, `newtonnu`'s quotient with `e` divided out, within `2e-14` of `H` up to Vallado's limit there of binary64 pi/2; at `e = 1e200` and the largest accepted true anomaly, `1.5707963267948963`, `H` is 36.493. Where `1 + e cos(nu)` evaluates to zero they take `newtonnu`'s quotient with that denominator evaluated in double-word arithmetic as `e (1 - cos z) - (e - 1)`, `z = pi - |nu|`, within `3e-7` of `H` and within `2e-14` up to `|H|` of 36; at `e = 1.0001` and `nu = 3.1274511071837074`, 2.4e-15 rad inside the asymptote, `H` is 30.092, and at `e = 1.0080550677037448` and `nu = 3.0150907430987166` it is 40.079. Where that double-word denominator is not above `2^-80 e (1 - cos z)`, from `|H|` near 56, it is bounded in fixed-point interval arithmetic at doubling precision until its sign is resolved and its bounds are within `2^-106` of it, and `H` is within `1.7e-14 + 3.1e-16 |H|`; at `e = 1.0073580380258875` and `nu = 3.0206529807079336`, where `1 + e cos(nu)` is `8.4e-29`, `H` is 61.114. `true_to_mean` takes `e sinh(H) - H` of either, so `coe2eq`, `rv2eq` and hyperbolic `propagate_kepler` accept those orbits. Both return `NonFinite { field: "ecc_anom" }` only where that denominator is negative: the true anomaly is then beyond the asymptote `acos(-1 / e)`, though below Vallado's binary64 limit `pi - acos(1 / e)`, and `H` is undefined. Where the binary64 `e sinh(H)` of that `H` overflows, `true_to_mean` returns `e sinh(H) - H` rounded to nearest, as `eccentric_to_mean` does, and `NonFinite { field: "mean_anom" }` only where it is at or above the binary64 overflow threshold `2^1024 - 2^970`; at `e = 5.698429823870102e293` and `nu = 1.5707963267948934` it is `f64::MAX`.
- `eccentric_to_mean` returned an infinite mean anomaly inside `Ok` from a hyperbolic anomaly near `710.48 - ln e`, where `e sinh(H)` overflows, and from a Barker anomaly near `5.6438e102`, where `D^3` overflows. Vallado's `newtone` returns infinity there too. Where `D^3` overflows, `D + D^3/3` stays below `f64::MAX` up to `|D|` near `8.1398e102`, `cbrt(3 f64::MAX)`, and `eccentric_to_mean` returns that mean anomaly `M`, with `D^3 / 3` formed in double-word arithmetic from `|D| 2^-64` and scaled back, within `(u + 6u^2) |M|` of it with `u = 2^-53`; at `D = 7e102` it is `1.1433e308`. From `|D|` of `8.139772587397599e102`, the first binary64 above `cbrt(3 f64::MAX)`, where `M` passes the binary64 overflow threshold `2^1024 - 2^970`, it returns `NonFinite { field: "mean_anom" }`. Where the binary64 `e sinh(H)` overflows, `M = e sinh(H) - H` can still lie below that threshold, since the rounding of `sinh(H)` can carry the product past it; `eccentric_to_mean` then bounds `M` in fixed-point interval arithmetic at doubling precision and returns it rounded to nearest, `f64::MAX` at `H = 709.901` and `e = 1.776881877445065`, and `NonFinite { field: "mean_anom" }` only where `M` is at or above the threshold, as `true_to_mean` does for the same mean anomaly. Where the binary64 product is finite it keeps `newtone`'s bits, which can be `f64::MAX` where `M` is just above the threshold.

## [4.3.0] - 2026-12-03

### Added

- Brouwer-Lyddane offers Orekit's periodic terms through `BrouwerLyddanePropagator::new_with_orekit_terms`, `BrouwerLyddanePropagator::from_mean_elements_with_orekit_terms`, `brouwer_lyddane_mean_elements_with_orekit_terms`, and `brouwer_lyddane_osculating_elements_with_orekit_terms`. The opt-in uses SI arithmetic, preserves supplied mean inclination, and permits mean semi-major axes below the reference radius. Failed fixed-point conversion, including for osculating inclinations within `1e-10` rad of `i = pi`, reports `MeanElementsNotConverged` with the configured limit. It divides SI results by 1000 when returning semi-major axes, positions, and velocities in kilometre units. Finite fixture outputs match Orekit bit for bit. The default uses Brouwer's published expressions and is regular at both equatorial inclinations when propagating from mean elements.
- `dop_rtklib` and `azimuth_elevation_rtklib` expose RTKLIB's single-clock ENU geometry. DOP uses scaled-pivot LU with the azimuth/elevation design in observation order, and the angles use the RTKLIB ECEF-to-ENU matrix product. `try_azimuth_elevation_rtklib` reports undefined angles as errors.
- `Sp3::position_rtklib` and `Sp3::transmit_state_rtklib` evaluate GPS-time SP3 products with RTKLIB's 11-point Neville interpolant in metres, linear clock interpolation, and 1 ms velocity difference. `RtklibEpoch` retains the whole and fractional seconds through time arithmetic and accepts civil time through `from_civil`.
- `ocean_tide_loading_rtklib` evaluates RTKLIB's HARDISP translation from the 11 BLQ coefficients, including complex admittance interpolation across 342 tidal constituents and the corresponding nodal sidebands. The ECEF displacement uses RTKLIB's geodetic ENU rotation.
- `positioning::solve_rtklib` offers RTKLIB's single-frequency broadcast SPP estimator with `RtklibSppOptions`, `RtklibFaultExclusion`, `RtklibSppSolution`, and `RtklibSppError`. It uses fixed GPS-clock and inter-system bias columns, the normal matrix of the whitened pseudorange design, and a full-state step threshold of `1e-4` m. The result includes the iteration count, pre-update chi-square and variances, and any selected exclusion.
- `gcrs_to_mean_of_date_vector` and `mean_of_date_to_gcrs_vector` rotate vectors between GCRS and the mean equator and equinox of date at TT.
- `orekit_earth_lighting_ratio_m`, `orekit_moon_lighting_ratio_m`, `orekit_earth_moon_lighting_ratio_m`, `orekit_earth_moon_shadow_fraction_m` and `SolarRadiationPressure::acceleration_with_orekit_eclipse_m` evaluate apparent-disc eclipse and cannonball solar radiation pressure in SI units with Orekit's single-body masking and mutual-eclipse subtraction.
- `SolarRadiationPressure::with_pressure_and_spacecraft` accepts reflectivity, cross-section in m², mass in kg, pressure in N/m², and reference distance in metres. Cannonball acceleration and its position and reflectivity partials use the supplied cross-section, mass, and reference distance in the extended-exponent evaluation.
- `SphericalHarmonicGravity::body_fixed_perturbation_at_si` evaluates the degree 2 and higher potential and acceleration from a body-fixed position in meters.
- `orbit_scoring::tnw_components` resolves position differences with Orekit's `LOFType.TNW` quaternion rotation.
- `orbit_scoring::score_orbit_with_hermite_reference` uses the derivative of an SP3 Hermite interpolant through up to 11 available records and accepts Earth orientation for scoring in GCRF.
- `OrbitSource::state_at_record_j2000_s` prefers the product record at its epoch when available.
- `OrbitSource::state_at_record_instant` also receives the original time label so UTC sources can distinguish a leap second from the following midnight.
- `OrbitSource::prediction_origin_instant` lets a UTC source supply its original prediction origin for continuous horizon calculation.
- `OrbitScoreError::EarthOrientation` reports failures in Earth orientation or in transforming the reference state.
- `quality::chi2_inv_accurate` and `quality::chi2_isf_accurate` expose the compensated extreme-tail chi-square inverse calculations.
- `quality::chi2_inv_cephes` and `quality::chi2_isf_cephes` expose the unguarded Cephes incomplete-gamma inverses, including unrefined seed-only exits when the Cephes density factor underflows.
- `araim::araim_with_algorithm`, `araim::AraimAlgorithm` (`Conservative`, `MaastAutomatic`, `AddFirstPass`), `araim::araim_detailed`, `araim::AraimDetailedResult`, and `araim::FaultModeStatus` (`Monitored`, `Unmonitorable`, `RemovedInAllocation`) select the ARAIM solver variant and report per-mode disposition aligned with `AraimResult::fault_modes`.
- `TurnTiming` (`Geometric` default, `OrekitSingleEpoch`), `gnss_attitude_with_turn_timing`, `GnssAttitudeEvaluation`, and `OrekitGnssAttitudeProvider` for GNSS attitude evaluation with explicit turn timing or Orekit 13.1.10's turn-span cache. `TurnTiming::OrekitSingleEpoch` evaluates each epoch with a fresh Orekit 13.1.10 provider, with a possible yaw step at trigger-zone exit and without post-shadow recovery or completion of a noon turn beyond the zone. `OrekitGnssAttitudeProvider` retains Orekit 13.1.10's turn spans across calls, including through non-finite attitudes, so its output depends on call history and a cached GPS turn can continue after trigger-zone exit within the 1800 s end margin. Both return `GnssAttitudeEvaluation`, whose `nominal_yaw_rad` and `orbit_angle_rad` are `Option<f64>` (`None` where undefined while the law still supplies a finite orientation, such as a radial Sun under Orekit timing or a Sun along the orbit normal), and return `GnssAttitudeError::DegenerateGeometry` when the selected Orekit attitude is non-finite. Tested yaw and body axes match Orekit bit for bit with the fixture states, laws, call sequences, and `AttitudeTrajectory::derivatives`.
- `GnssAttitudeLaw::GalileoIovYawRate` selects Orekit 13.1.10's orbital-rate-dependent Galileo IOV law explicitly while `GnssAttitudeLaw::for_block` keeps the published laws.
- `AttitudeTrajectory::derivatives` (implemented by `OrbitAttitudeTrajectory::derivatives` for SP3, broadcast, analytic propagation and dense-output trajectories, using a supplied JPL DE ephemeris directly for Sun velocity) supplies satellite acceleration and Sun velocity for Orekit turn-side selection.
- `astro::math::least_squares::NetlibNumerics` supplies portable Reference BLAS/LAPACK 3.12.1 routines and NumPy binary64 arithmetic for SciPy's unbounded trust-region reflective formulation. Bit comparisons cover pinned fixtures.
- `Iau2006Rotation` evaluates the separate celestial and terrestrial intermediate rotations from split TT and UT1 dates or UTC with bracketing IERS records. `Iau2006Rotation::from_utc` accepts exact midnight at the upper EOP row (`mjd == end`, `utc_fraction == 0.0`, weight 1) and UTC dates from 1960-01-01 through 1971-12-31 using ERFA 2.0.1's pre-1972 drift and leap-step UTC-to-TAI scaling with Astropy's IERS linear interpolation.
- `fit_gcrs_trust_region` fits secular elements to inertial positions with caller-supplied parameter scales. `position_velocity_gcrs_at_offset` evaluates the fitted orbit directly in meters and meters per second.
- `itrs_to_topocentric_skyfield` evaluates geometrical azimuth, elevation and range with astronomical-unit station coordinates.
- `DormandPrince853` (`DormandPrince853::new`, `DormandPrince853::integrate`), `IntegrationMethod`, and `IntegratorOptions::method` select Dormand–Prince 8(5,3) with automatic step selection, dense interpolation, Hipparchus's endpoint test for a final step within one ULP of the requested time, and optional accepted step endpoints in state propagation. Direct RK4 and DP54 propagation returns `PropagationError::InvalidInput` when given a different explicit `IntegrationMethod`.
- `OrbitParameterEstimator`, `NormalizedQrOptions` (including `position_tolerance_m` for direct SI position tolerances), and `OrbitParameterFitOptions::estimator` select normalized-driver Gauss–Newton with QR for GCRF position and SP3 fits. The estimator uses SI Cartesian dynamics, split TT epochs, analytic Sun/Moon ephemerides with full-range binary64 trigonometric argument reduction and field-arithmetic time derivatives, eclipse boundary detection with field Keplerian shift and field DE ephemeris evaluation under Dormand–Prince 8(5,3), and reports the a-posteriori variance-factor-scaled covariance `s0^2 (H^T W H)^-1` on `OrbitParameterFit::covariance` (formed element by element as `variance_factor * c_ij` from Orekit's physical covariance `c_ij`, keeping Orekit's scale-free correlations). Converged fits with no residual degrees of freedom, or whose formal or scaled covariance is singular or non-finite, return `OrbitParameterCovariance::Unbounded` instead of aborting.
- `FormalOrbitParameterCovariance`, `FormalOrbitParameterFit` (`sigma`, `correlation`, `evaluations`), and `fit_{sp3_ecef,inertial}_orbit_parameters_with_formal_covariance{,_and_validity}` expose the unscaled physical formal covariance `(H^T W H)^-1`, its correlations, optional a-posteriori variance factor (`None` when degrees of freedom are zero), and degrees of freedom alongside the `OrbitParameterFit` (whose `covariance` reports the a-posteriori scaled covariance `s0^2 (H^T W H)^-1`).
- `TerrestrialTimeOffset` (`from_parts`, `whole_seconds`, `subsecond_attoseconds`, `as_seconds`), `EarthOrientation::itrf_to_gcrf_position_m`, and `EarthOrientationProvider::orientation_at_tt` rotate terrestrial positions in metres and evaluate Earth orientation at a split TT epoch.
- `orbit_scoring::score_orbit_with_earth_orientation` scores an orbit source against a reference SP3 product with a supplied `Iers2010EarthOrientationProvider` on the inertial GCRF Hermite path (and leaves `TriadVelocity::EarthFixed` unchanged from `score_orbit`).

### Changed

- `astro::propagator::analytic`: Eckstein-Hechler uses Orekit 13.1.10's fixed-point conversion, secular and periodic terms, and Cartesian evaluation with Hipparchus 4.0.3 arithmetic. Its mean-element getter returns the supplied inclination as given, including negative values, and osculating elements report Orekit's computed inclination, which can also be negative or lie outside `[0, pi]`. The theory accepts mean semi-major axes below the reference radius. Mean conversion reports non-finite evaluations as `MeanElementsNotConverged` with the configured iteration limit. Tested mean and osculating elements, positions, and velocities match the finite Orekit fixture values bit for bit, including large angles. The latitude solver returns its final iterate at the iteration limit.
- Eckstein-Hechler divides SI results by 1000 when returning semi-major axes, positions, and velocities in kilometre units, matching Orekit's unit conversion. The conversion can change a returned value by one ULP.
- `astro::propagator::analytic`: Default Eckstein-Hechler mean and osculating elements, Cartesian positions and velocities remain available when the corresponding SI intermediates exceed the binary64 range. The Brouwer-Lyddane Orekit terms also recover these results, including near the retrograde pole when the longitude correction is finite. Default Brouwer-Lyddane axes, eccentricities, positions and velocities retain the drag coefficient through the secular product when the coefficient alone exceeds the binary64 range.
- The GCRS and mean-of-date transforms use the EME2000 frame bias and IAU 2006 precession at split TT, following Orekit 13.1.10's IERS 2010 MOD rotation. The GCRS-to-true-of-date transform composes that rotation with IAU 2000A nutation at the same TT epoch. GCRS-to-ITRS follows Skyfield's celestial factors, which can differ from the true-of-date rotation, including at J2000. Mean-of-date time validation moves from `jd_tdb` to `jd_whole` and `tt_fraction`.
- The analytic Sun and Moon in GCRS use the same quaternion rotation. The series already used TT, and its rotation now uses TT in place of TDB. `sun_moon_gcrs_at` evaluates both the series and the rotation from `jd_whole` and `tt_fraction`. It no longer reads `jd_tdb` or the rounded `jd_tt`, and reports non-finite split TT fields as `FrameTransformError::InvalidInput` within `SunMoonError::FrameTransform`. The updated vectors change third-body gravity, solar radiation pressure, Earth radiation pressure (albedo), propagation, orbit fits, variational partials and the reduced Sun and Moon values in `Observation::astrometric` and `Observation::apparent_icrs`. The albedo force also uses the updated true-of-date celestial pole when no orientation provider supplies the pole.
- Spherical-harmonic gravity follows Orekit 13.1.10's Holmes–Featherstone recursion, spherical gradient and Cartesian Jacobian in SI units, including the summation orders for potential and acceleration. The Cartesian limit remains available on the polar axis. ICGEM uses the file's SI gravity constants and Orekit's normalization and periodic coefficient arithmetic.
- `orbit_scoring::rtn_components` follows Orekit's `LOFType.QSW` quaternion rotation. `score_orbit` with the default `TriadVelocity::Inertial` evaluates the reference SP3 state with positions-only Hermite interpolation through up to 11 available records per satellite. It takes the position and clock directly at record epochs and interpolates the optional clock independently between records. It transforms the reference state and position difference to GCRF via the IERS 2010 transformation with zero daily EOP corrections (zero dUT1, polar motion, LOD and celestial pole offsets, with direct subdaily tidal corrections, computed once per epoch), and projects onto Orekit's `LOFType.QSW` frame. Default R, T, N, 3D, SISRE and clock outputs change accordingly. `score_orbit` with `TriadVelocity::EarthFixed` and `broadcast_comparison` keep finite-difference velocities (`velocity_half_step_s`) and `project_rac`.
- UTC orbit scoring measures prediction horizons in elapsed SI seconds when the source supplies the original UTC origin. SP3 prediction flags and cutoffs preserve that origin, and inertial scoring preserves civil epoch labels for Earth orientation and uses a continuous axis for interpolation. `PredictedSp3` prefers exact UTC satellite records and interpolates when a record is absent. A clock bin with only negative-zero differences reports a positive-zero mean.
- QSW and TNW projections retain finite subnormal axis norms in the quaternion rotation, changing the returned components for these states to the Hipparchus values.
- Mean-of-date vector rotations, Sun and Moon positions, spherical-harmonic gravity, solid Earth tide coefficients, SI Earth-only apparent-disc lighting, and cannonball radiation pressure recover representable results when intermediate values overflow.
- Solid Earth tide coefficients and acceleration follow Orekit 13.1.10's IERS 2010 Greenwich angle, Delaunay polynomials, and compensated constituent sums. The body-induced Step 1 terms form `ae/r` and `GM/mu` in SI units with Orekit's fully normalized Legendre recursion and Love-number accumulation order. Solid Earth pole-tide acceleration also uses the revised harmonic gradient and extended-exponent evaluation.
- `quality::chi2_inv` and `quality::chi2_isf` use the Cephes incomplete-gamma inverses with separate product and sum roundings and portable `libm` elementary functions. A finite density cutoff retains the Cephes seed. Non-finite arithmetic falls back to `chi2_inv_accurate` or `chi2_isf_accurate`. The compensated one-degree inverse applies the scale factor before rounding a subnormal quantile. All variants return zero at `chi2_inv(0, k)` or `chi2_isf(1, k)` for positive degrees of freedom. Rounding differences affect chi-square thresholds for RAIM/FDE and PPP RAIM, EKF, UKF, loose GNSS-INS fusion, and `estimation::nis_gate_threshold`.
- `araim` uses the MAAST 0.4 baseline MHSS subset selection (up to the caller's `max_fault_order`), gain calculation, monitor thresholds, and two-pass integrity allocation with upper-endpoint protection levels, while preserving all enumerated modes in enumeration order and the `p0` fault-free prior in `AraimResult::fault_modes`. `AraimAlgorithm::AddFirstPass` uses the ADD v3.0 equations, as in the 4.2.0 solver, with Cephes monitor thresholds and a Brent search (absolute tolerance 5e-15 m, relative tolerance four times binary64 epsilon). `AraimAlgorithm::MaastAutomatic` derives the maximum fault order from the event probabilities and unmonitored-risk threshold. Subset stopping and the protection-level budget follow MAAST binary64 arithmetic. `AraimResult::p_unmonitored` reports unenumerated and geometrically unmonitorable probability mass. ADD monitor thresholds and Baarda w-test noncentrality (`araim::wtest_noncentrality`, `araim::wtest_noncentrality_components`) use the Cephes normal quantile, which moves reliability MDBs, bias-to-noise ratios, and external effects in `araim::reliability_design` and `araim::reliability_araim`.
- GNSS nominal yaw and nominal-mode body axes in `nominal_yaw` and `gnss_attitude` come from Orekit 13.1.10's vector-pair rotation. Nominal yaw lies in `[-pi, pi]` and can return `-pi` when the rotation yields `atan2(-0, -1)`. `nominal_yaw` keeps RTKLIB's `beta_rad` and radial-Sun yaw convention. `gnss_attitude` keeps geometric turn timing, its original `beta_rad`, and RTKLIB's radial-Sun nominal-yaw convention. PPP wind-up keeps RTKLIB's arithmetic and operation order.
- `GPS_IIF_DEFAULT_YAW_RATE_RAD_S`, `GPS_SHADOW_LIMIT_RAD`, `GALILEO_IOV_BETA_X_RAD`, `GPS_III_BETA_X_RAD` and `gps_iia_default_yaw_rate_rad_s` for PRNs 2, 5, 18, 19 and 26 move by one ULP to Hipparchus `FastMath.toRadians` values. To use the old constants, supply explicit law parameters computed with `degrees * PI / 180.0`, or `degrees.to_radians()` for the PRN rates.
- `itrs_to_topocentric` uses Skyfield's station coordinates and angle formulas for Earth-fixed targets, with zero azimuth at the zenith and nadir. This also changes the outputs of downstream callers `sun_az_el`, `sun_az_el_with_validity`, `moon_az_el`, `moon_az_el_with_validity`, `observe`, `observe_with_validity`, `observe_spk_body`, `observe_spk_body_with_validity`, `observe_with_time_scales`, `moon_elevation_deg`, `moon_elevation_deg_with_validity`, `find_moon_elevation_crossings`, `find_moon_elevation_crossings_with_validity`, `find_moon_transits`, and `find_moon_transits_with_validity`.
- Default SPP uses SciPy's unbounded trust-region reflective formulation with Reference BLAS/LAPACK. This changes fitted positions, receiver clocks, solver and robust iteration counts, and loose GNSS-INS fusion outputs that use SPP fixes. The change covers single-epoch and batch SPP, including broadcast and exact-epoch solves, `positioning::solve_spp_from_rinex_obs`, single-epoch `static_positioning::solve_static`, and SPP-backed FDE. SciPy bit comparisons cover frozen residual replays. An explicit `SolverRecipe::NalgebraTrfLegacy` in `solve_with_solver` selects the 4.2.0 nalgebra LU factorization.
- Default reduced-orbit fits, including piecewise and orbit-source fits, use SciPy's unbounded trust-region reflective formulation with Reference BLAS/LAPACK. Fitted elements and residual statistics (`rms_m`, `max_m`) change. Bit comparisons cover pinned fixtures.
- Reduced-orbit evaluation in `Frame::Gcrs` computes position directly in metres and velocity directly in metres per second.
- Default force-parameter orbit fits use normalized-driver Gauss–Newton with QR and Dormand–Prince 8(5,3). The default force model is `ForceModelKind::earth_phase_a(None)`. The default position tolerance is `1e-6` m, the step bounds are `1e-3` to `300` s, the iteration limit is `40`, the convergence threshold is `1e-3`, and the observation sigma is `1` m. For both estimators, an explicit `integrator_options.method` takes precedence, followed by `IntegratorKind::Rk4`, then the estimator's default (DP853 for `NormalizedQr`, DP54 for `ColumnScaled`). `NormalizedQr` uses SI dynamics and variational equations even with DP54 or RK4, which use force-level shadow handling. With DP853, the tested estimates, formal covariance, correlations, variance factor, post-fit RTN residuals, and evaluation counts match Orekit fixture outputs bit for bit. `OrbitParameterFit::iterations` counts Gauss–Newton steps. `FormalOrbitParameterFit::evaluations` includes the seed evaluation for normalized QR and is `None` for column-scaled fits. G03 scaled sigmas differ from 4.2.0 by less than `1e-6` relative with either the analytic ephemeris or DE440. To restore the 4.2.0 estimator and integrator settings, use `OrbitParameterEstimator::ColumnScaled`, `IntegratorKind::Dp54`, `IntegratorOptions::default()`, and `max_iterations = 25`.

- Netlib thin SVD accepts wide and empty matrices and preserves signed-zero diagonals. Dot products recover finite cancellation after overflow. The Netlib backend rejects non-finite operands before evaluation.
- IAU 2006 polar motion interpolates extreme finite endpoints and pre-1972 UT1 interpolation rounds half-second changes to even. Earth-fixed topocentric transforms reject coincident targets and recover finite ranges when the squared norm overflows or vanishes.
- Reduced-orbit fits recover finite RMS and maximum residuals after squared residuals overflow. Normalized-QR fits preserve finite steps and formal covariance across exponent limits and validate the position tolerance only for Dormand–Prince 8(5,3).
- Dormand–Prince 8(5,3) scales extreme initial-step norms, respects DE ephemeris coverage during orbit fitting, and carries unresolved eclipse signs across zero-valued steps.

- RTKLIB SPP uses the numeric GLONASS group delay in RINEX 3.05 for pseudorange correction. Split RTKLIB epochs apply whole-second carries before checking the destination range.
- RTKLIB azimuth, elevation and DOP recover finite values when range or covariance squares overflow. Coincident positions yield undefined angles.
- RTKLIB SP3 satellite clock offsets use the reverse-order eccentricity dot product. Clock rates are available when both clock samples are present.
- RTKLIB ocean loading returns finite ECEF displacements when large admittances are within range after scaling and accumulation.
- ARAIM returns finite protection levels when uniform large sigmas make the binary64 weights underflow or when subnormal integrity allocations require logarithmic Gaussian tails.
- The EKF reports finite normalized innovation squared (NIS) when the forward-whitened residual has a finite squared norm and back substitution would overflow. The joint gate uses that NIS for its accept or coast decision.

- Existing `SolarRadiationPressure::new` and `SolarRadiationPressure::with_pressure` calls use the revised extended-exponent cannonball evaluation for acceleration and position and reflectivity partials. Extended exponents recover finite outputs when intermediate distances or factors exceed the binary64 range, and are used throughout conical shadow outside full sunlight. The default apparent-disc path uses the physical disc union. The explicit Orekit APIs select mutual-eclipse subtraction.
- `J2Gravity` and the J2 term of `TwoBodyJ2` follow Orekit's operation order and use extended-exponent recovery when needed. Acceleration and position partials match the 16 Orekit GCRF fixture cases bit for bit, including signed zeros. Solid Earth tide coefficients retain the rounded subnormal radius power in the degree-3 calculation.
- Site-wise `MappingModel::Vmf1` follows TU Wien's zenith-distance complement, seasonal phase constant, and binary32 mapping coefficients promoted to binary64. The ZIM2 hydrostatic and wet mapping factors match TU Wien at 0 ULP.
- Solid Earth station-tide displacements follow DEHANTTIDEINEL's order for powers and correction sums. The IERS routine constant set gives bit-for-bit displacement matches on the 109 fixture cases.
- `tropo_zwd_delay_xyz` follows RTKLIB's line-of-sight norm and geodetic elevation arithmetic.

### Fixed

- The Brouwer-Lyddane Orekit terms use the retrograde longitude limit when the odd zonals vanish.
- GNSS attitude detects an undefined orbit angle for a Sun exactly along the orbit normal, returning `GnssAttitudeError::DegenerateGeometry` in geometric timing. It recovers the geometric orbit-normal basis after cross-product cancellation, and evaluates the axes and orbital rate when squared norms underflow. DYB is undefined for an exactly radial Sun. Orekit turn timing reads the requested trajectory state and derivatives at the supplied epoch and rounds turn offsets to attoseconds. Turn searches retain sign changes even when the product of their residuals underflows, accept endpoint roots, and reject non-finite residuals.

- Coincident satellite and Sun positions report an eclipse error. SI Earth-only apparent-disc lighting also rejects an observer inside the Earth when the Sun-centred shortcut applies.

## [4.2.0] - 2026-11-26

### Added

- `DenseOutput::coverage_tdb_seconds` returns the chronological bounds of dense propagation output in TDB seconds past J2000, or `None` when there are no segments.
- `ForceModelKind::build` returns the configured force model, and `StatePropagator::force_model_with_drag` includes its fixed or sourced atmospheric drag when enabled.
- `StatePropagator::propagate_to_with_additional_forces` and `StatePropagator::ephemeris_with_additional_forces` add caller-supplied force models after the configured force model and drag, in the same order as an orbit parameter fit. Single-epoch DP54 propagation supports dense output.

- `astro::attitude::gnss::OrbitAttitudeTrajectory` computes GCRF attitude samples from SP3, broadcast and other Earth-fixed orbit sources, the Eckstein-Hechler and Brouwer-Lyddane propagators, and continuous DP5(4) output. All sources are queried in TDB seconds past J2000. The Sun comes from the analytic ephemeris by default or a supplied JPL DE ephemeris.
- `astro::de::DeEphemeris` reads JPL DE binaries and exposes the header constants and geocentric GCRF Sun and Moon states. Attaching it to `PropagationContext` supplies the body positions for third-body gravity, radiation pressure, eclipses and solid Earth tides. The reader reports uncovered TDB epochs through `DeError::OutsideCoverage`. Interior granule starts use the new granule, as in Orekit 13.1.10 with a cold cache. At each body's final granule start, the reader uses the preceding endpoint if it is contiguous. After a gap, the new granule applies at its start, where Orekit can extrapolate or fail. Overflow recovery evaluates the geocentric component exactly and rounds once, with `DeError::NonFiniteState` for undefined or overflowing results.
- `Iers2010EarthOrientationProvider` evaluates GCRF–ITRF orientation from daily `Iers2010EopSample` values, including celestial pole corrections, direct subdaily EOP corrections, the TIO locator and the LOD-dependent rotation rate. It follows Orekit 13.1.10's raw CIRF, TIRF and ITRF providers with Hipparchus 4.0.3 arithmetic. Positive pre-1972 UTC steps use elapsed TAI seconds for leap labels. The CIRF rotation uses the continuous limit at the celestial pole formula's removable singularities. Epochs outside the signed-second date range return a typed error. The provider can be supplied to `PropagationContext` and the SP3 ECEF orbit fits. Albedo uses the supplied orientation's terrestrial pole. The GPS G03 SP3 arc agrees with Orekit's factory frame within 12 µm per position and 30 µm over the arc.
- `astro::propagator::{estimate_decay_with_context, estimate_decay_with_source_and_context}`, `StatePropagator::propagate_covariance_with_context`, and `StatePropagator::propagate_state_with_covariance_with_context`: context-bearing entry points matching the existing `_with_context` propagation APIs so callers can pass an explicit `PropagationContext` (for example with a strict or polar-motion `EarthOrientationProvider`) and observe recorded UT1 departures.
- `IcgemGravityField` reads ICGEM gravity field files (`.gfc`, ICGEM-format 2023, versions `icgem1.0` and `icgem2.0`) and builds a `SphericalHarmonicGravity` at any degree and order up to the file's maximum, such as EIGEN-6S4 or EGM2008 through degree 2190. It reads the header, static `gfc` records and the time-variable `gfct`, `trnd`, `dot`, `acos` and `asin` records with their sigmas, converts unnormalized coefficients to fully normalized, records the tide system (`gravity_in_tide_system` converts `C20` between tide-free, zero-tide and mean-tide with the IERS 2010 permanent tide), and returns `IcgemError` naming the line and field for malformed input, missing or repeated coefficients, overlapping or uncovered time-variable records, epochs outside a coefficient's `gfct` intervals and time-variable coefficients with no finite value at the epoch. The gravitational constant is read from `earth_gravity_constant`, or from `gravity_constant` as ICGEM's fields of the Moon and other bodies write it. `parse_truncated` keeps only the coefficients a caller needs. A time-variable model evaluates its coefficients at each state's epoch (TT).
- Against Orekit 13.1.10's `HolmesFeatherstoneAttractionModel` on the same files, models read from ICGEM files agree within 1.0e-15 of the acceleration's magnitude through degree 36 and 8.6e-15 at degree 2190; potentials within 1.4e-15; time-variable coefficients to the bit.
- A data-section line whose keyword the ICGEM format does not define but which holds an integer degree, an integer order and at least two numbers, a probable misspelt `gfc`, `gfct`, `trnd`, `acos`, `asin` or `dot`, is `IcgemError::UnknownRecordKeyword` naming the line and keyword, instead of a comment that would lose its coefficient or term.
- A data-section line with no keyword that begins with an integer degree, an integer order and at least two numbers, a record whose keyword is missing, is `IcgemError::MissingRecordKeyword` naming the line, instead of a comment that would lose its coefficient or term. Other undefined lines, including keyword-less lines without that shape, remain comments, as the specification says.
- `SphericalHarmonicGravity::body_fixed_potential_km2_s2`, `body_fixed_acceleration_at_km_s2`, `body_fixed_potential_at_km2_s2`, `coefficient_at` and `is_time_variable`.
- The reader follows the ICGEM specification where Orekit 13.1 departs from it: a bare `yyyymmdd` epoch is 00:00 (Orekit: 12:00), `mean_tide` is accepted, time-variable records may precede their `gfct` record, an `icgem2.0` trend runs from its own `t0`, and an epoch where a time-variable coefficient has no `gfct` record is an error rather than a zero coefficient. Tests check these formulas directly against the specification.
- Fuzz target `icgem_parse`.
- `astro::propagator::analytic`: closed-form zonal propagators with mean/osculating element conversions. `EcksteinHechlerPropagator` implements the Eckstein-Hechler theory (ESRO SR-13, 1970), J2 through J6, for near-circular orbits in the circular parameters (`CircularElements`). It returns typed errors for mean eccentricity above 0.1, `sin^2 i < 1e-10` and `|sin^2 i - 4/5| < 1e-3`. `BrouwerLyddanePropagator` implements Brouwer (AJ 64, 1959) with Lyddane's modification (AJ 68, 1963), J2 through J5, Phipps' critical-inclination factor and optional `M2` secular along-track term, in Keplerian elements (`KeplerianElements`). `eckstein_hechler_mean_elements` and `brouwer_lyddane_mean_elements` convert osculating states to mean elements by fixed-point iteration, with the tolerance and iteration limit given in `MeanConversionOptions`; `eckstein_hechler_osculating_elements` and `brouwer_lyddane_osculating_elements` convert the other way. Gravity is passed explicitly as `ZonalHarmonics` (mu, reference radius, unnormalized C20 through C60). Invalid, open-orbit, out-of-domain and non-converging inputs return `AnalyticPropagationError`. Eckstein-Hechler agrees with Orekit 13.1.10 to 2.3 micrometres in position over seven days for LEO, MEO, GNSS, IGSO and GEO-like orbits, with the same mean elements and iteration counts.
- The Brouwer-Lyddane terms follow Brouwer's paper in three places where Orekit 13.1.10's `BrouwerLyddanePropagator` departs from it: the short-period eccentricity term (Orekit evaluates `w20 + e cos(2g + 2f)` for `(w20 + e) cos(2g + 2f)` and has an extra factor `e` on `3 cos(2g + f) + cos(2g + 3f)`), the `sin f` part of the short-period `e dl` term (Orekit has `2 sin^2 i` for `2 (3 cos^2 i - 1)`), and the long-period inclination (`-e q1 / sin i` for `-e^2 cos i q1 / sin i`, and the sign of the `sin 3g` term). Against numerical integration of the same zonal field, Orekit's terms are 2 to 22 km off radially within a day; Brouwer's stay within 60 m radially, and the osculating-to-mean conversion converges in 4 to 7 iterations for near-circular LEO orbits Orekit cannot convert. The tests replay Orekit's arrangement of these terms and agree with Orekit to 76 micrometres over seven days, including GTO and Molniya-like orbits.
- Brouwer-Lyddane accepts any elliptic mean orbit with a semi-major axis above the reference radius, including equatorial ones on either side: Lyddane's variables are regular at `i = 0` only, so retrograde mean orbits are evaluated as their time-reversed prograde image (`i -> pi - i`, `w -> pi - w`, `raan -> raan + pi`, `M -> -M`, `t -> -t`, `M2 -> -M2`), which stays regular through `i = pi`. Phipps' critical-inclination factor is evaluated in the closed form its series sums to, so the long-period inclination term vanishes exactly at `i = 0` and `pi`.
- Both propagators, their constructors and both mean-to-osculating conversions accept element sets with any finite inclination and treat one outside `[0, pi]` as the orbit `to_cartesian` gives for it: the inclination is reduced modulo `2 pi` into `[-pi, pi)`, and a negative one `i` is replaced by `-i` with `w -> w + pi` and `raan -> raan + pi` (in circular parameters `(ex, ey) -> (-ex, -ey)` and `alpha -> alpha + pi`), which leaves the Cartesian state unchanged to rounding. Elements already in `[0, pi]` are used as given. Every element set returned, including `mean_elements()` and Eckstein-Hechler osculating elements of near-equatorial orbits whose periodic inclination terms exceed the mean inclination, has its inclination in `[0, pi]`.
- `orbit_scoring::score_orbit`: score an orbit source against a later precise SP3 product as a function of prediction horizon. Each source-minus-reference position difference is resolved on the radial, transverse and normal frame of the reference orbit. Per satellite and per constellation, in caller-chosen horizon bins, the report gives the RMS, mean and largest magnitude of R, T, N, the 3D difference and the orbit-only SISRE, and, where both products have clocks, of the clock difference and the SISRE with clock (Montenbruck, Steigenberger and Hauschild 2015, 2018). The clock difference has the per-constellation, per-epoch median removed by default.
- Orbit sources implement `OrbitSource`. Three are provided: `PredictedSp3`, an SP3 product whose prediction starts at the last fitted record before its orbit-prediction flags or at a caller cut-off; `BroadcastOrbit`, a broadcast ephemeris; and `OrbitTrajectory`, a caller's propagated states.
- Every satellite and epoch asked for is either scored or counted in `ScoreCoverage` under its reason. A satellite one of the products has no records of is counted as missing from that product at every epoch, before its prediction origin or horizons are considered. Under `GapPolicy::Refuse` the first gap is returned instead as `OrbitScoreError::MissingSatellite`, `MissingEpoch` or `NoPredictionOrigin`. A source in another time system is refused, including an SP3 product in IRNSS time scored against one in GPS time (`TimeSystemLabelMismatch`), as the SP3 merge refuses it. A source in another coordinate frame is refused unless the SP3 frame reconciliation options assert the labels equivalent or apply the catalog Helmert transformation; an asserted label set has to name two distinct labels, none blank, and a blank frame label matches nothing.
- Non-finite inputs are refused with typed errors. A finite result is never refused: frames, lengths, SISRE and statistics are computed on values scaled by powers of two, which leaves every rounding of a navigation-sized value unchanged and keeps a value whose squares would overflow or underflow. Only a result beyond the largest `f64` is refused. The orbit normal is formed from the cross product of the position and velocity as given, so a velocity a hair from the position, or a vector whose components span more than the exponent range, keeps its frame. A velocity half step below `MIN_VELOCITY_HALF_STEP_S` (1e-8 s, the resolution of SP3 epochs) is refused, as is one that rounds away at an evaluation epoch; one that rounds to another step is divided by the step it rounds to.
- An instant that an SP3 epoch record states, such as a reference record epoch an `OrbitTrajectory` is sampled at, is placed exactly where the SP3 reader places that record, including on 2000-01-01, where split Julian dates reduce a unit in the last place off the whole second, and at a UTC `23:59:60` leap second.
- `rtn_components` resolves a difference on that frame, which is Orekit's `LOFType.QSW`; Orekit's `TNW` is the same frame turned by the flight-path angle. On identical states the components agree with Orekit 13.1.10 to 6e-16 of the difference. On IGS ultra-rapid predictions against IGS final orbits (2026-05-13), Orekit takes the states to GCRF with the full IERS 2010 transformation. There R agrees to 1.3e-8 m and T and N to 5.2e-8 m; the larger T and N difference is the polar motion the crate's `omega x r` inertial velocity leaves out.
- `TriadVelocity::EarthFixed` builds the frame from the Earth-fixed velocity instead, as `broadcast_comparison` does. A broadcast source scored on it reproduces every statistic of `broadcast_comparison::compare` bit for bit.
- `SisreWeights::montenbruck_2018` holds the published weights. They follow from the orbit radius alone: the mean `cos^2` and `sin^2 / 2` of the nadir angle over users spread uniformly by area across the cap that sees the satellite above 0 degrees elevation reproduce every row to the precision it is published to, which a test checks. Geosynchronous NavIC and SBAS satellites therefore take the BeiDou and QZSS IGSO/GEO row. Also added: `SisreWeights::new` for caller weights, `OrbitRegime::from_inertial_state` (no regime for a state with no angular momentum or whose orbit meets the Earth; any finite state that is an orbit has one), and `inertial_velocity_from_earth_fixed`.
- `broadcast_comparison` now shares its difference kernel with `orbit_scoring`; its results are unchanged bit for bit, pinned by a full-report fixture.
- Add lunar occultation and combined Earth-Moon eclipse geometry in `astro::events::eclipse`: `moon_shadow_fraction`, `shadow_fraction_with_moon`, `shadow_fraction_with_model_and_moon`, `status_with_moon`, and `status_with_model_and_moon`, plus the IAU 2015 Resolution B3 nominal solar radius `astro::constants::astro::IAU_2015_SOLAR_RADIUS_KM` (`695_700.0` km). These functions port Orekit 13.1.10's `OccultationEngine` (`angles`, `Ellipsoid.pointOnLimb`, `Vector3D.angle`), `SolarRadiationPressure` (`maskingRatio` with `ANGULAR_MARGIN = 1e-10`, `Precision.SAFE_MIN` / `FastMath.nextDown(1.0)` clamps, inside-Sun dummy angles `(PI, 0, 0)`, and `getLightingRatio` operation order), and Hipparchus 4.0.3 `FastMath` / `MathArrays.linearCombination` operation for operation, matching Orekit 13.1.10 at 0 ULP on single-body Earth (spherical and WGS84), single-body Moon, and every non-mutual two-body case (including single-clear-body, total, disjoint-partial, and grazing overshoot disjoint cases). Documented departures from Orekit 13.1.10: (1) simultaneous Earth-Moon overlap replaces only Orekit's defective mutual-overlap subtraction (`-|E ∩ M| / |S|`, which ignores whether Earth occults the Sun and goes down to `-10.0527` on 53 of 207 oracle cases and drops an `earth_clear+moon_partial` DE440 case from `0.874` to `0.483`) by adding the exact three-disc intersection area `triple_area / (pi * alpha_sun^2)` in Orekit's mutual slot; (2) an occulting body at distance `d_body >= d_sun` from the satellite casts no shadow where Orekit computes real angles (satellites inside the Sun go through Orekit's `(PI, 0, 0)` dummy angles and `maskingRatio`); (3) Orekit's `|r_sun| < 2 * R_sun` Sun-centred frame guard is omitted because positions are Earth-centred (or arbitrary inertial origin for `moon_shadow_fraction`) and the geometry is evaluated instead; (4) when `cross(psat, pted)` has zero norm (exact collinearity or underflow to `0.0`), `pointOnLimb` falls back to `psat.orthogonal()` instead of throwing `ZERO_NORM` and double-precision annular `maskingRatio` evaluates `1 - (ro / rs)^2` instead of dividing by `0.0`; (5) where a finite vector's squared norm or cross/dot product overflows to `+Inf` (where Hipparchus 4.0.3's `normalize`, `orthogonal`, and `angle` return zero or `NaN`), components are prescaled by an exact power of two before evaluating while every input whose unscaled norm/product value is finite and nonzero returns Hipparchus's exact result (including non-finite gradient entries), `getPlaneSection` falls back to `tan(theta) = 0` (with zero gradient in the field path, Orekit's own `|gamma| < SAFE_MIN` branch) when Orekit's `tan(theta)` value or any derivative entry is non-finite (where `|beta - alpha|` and `|gamma|` are below about `2^-512`, making the section circular far below binary64 resolution), and when translating into a distant Moon's frame cancels `(sat - moon) - (sun - moon)` to zero while `sat != sun`, `sat - sun` is used. Because Orekit's `maskingRatio` has no outer `[0, 1]` clamp, both single-body and two-body apparent-disc shadow fractions can overshoot `[0.0, 1.0]` just outside `ANGULAR_MARGIN` (up to `1.435e-6` measured across the oracle fixtures and property sweeps, `1.423e-6` on the 144-case Orekit oracle): on these grazing cases `alpha2 / alphaCentral` is near `±1` (not clamped), so rounding in `alpha2 / alphaCentral` is amplified by `acos` near `±1` and does not cancel against `sqrt(aE2 - alpha2^2)`, which has lost most of its digits to cancellation. The `±nextDown(1.0)` clamp acts on annular and small-disc cases (such as the `8.408e-10` annular Moon difference against the exact 40-digit Montenbruck & Gill §3.4.2 reference and piecewise Gauss-Legendre quadrature over the 207-case fixture; the largest Earth and combined-union difference is `1.163e-9`). Earth-only linear conical `shadow_fraction`, `shadow_fraction_with_model`, `status`, and `status_with_model` have no Orekit counterpart and now share the single exponent-separated conical geometry evaluation (see `### Changed`).
- Add lunar eclipse and Earth-figure options to `SolarRadiationPressure` (`with_moon_eclipse`, `moon_eclipse_enabled`, `with_earth_shadow_model`, `earth_shadow_model`, `acceleration_with_sun_moon`) and opt-in lunar eclipse support to `EarthRadiationPressure` (`with_moon_eclipse`, `moon_eclipse_enabled`, `acceleration_with_sun_moon`), using the crate's GCRS Sun/Moon ephemeris (`sun_moon_gcrs_at_tdb_seconds`). Only `EarthRadiationPressure`'s lunar eclipse option is off by default; `SolarRadiationPressure` defaults to `ShadowFunction::ApparentDisc`, `EarthShadowModel::Wgs84Oblate`, and lunar occultation enabled (see `### Changed`). Every `SolarRadiationPressure` evaluation uses the selected shadow function: the acceleration, the acceleration at an estimated C_R, the C_R partial and the position partials. On Earth-albedo force models, lunar occultation attenuates reflected shortwave flux per sunlit surface element while leaving thermal infrared emission unchanged.
- `astro::attitude::gnss`: GNSS satellite attitude for force modeling. `gnss_attitude` returns, for an instant, the yaw angle, the body axes and the Sun-fixed DYB axes in the caller's inertial frame, the Sun elevation and orbit angle, and the `AttitudeMode` that produced it (`Nominal`, `NoonTurn`, `MidnightTurn`, `Shadow`, `OrbitNormal`, `ModifiedYawSteering`). It reads the satellite state and Sun position from a caller-supplied `AttitudeTrajectory` (any `Fn(f64) -> Option<AttitudeSample>`) wherever a law depends on when a turn started; nothing is cached between calls.
- `GnssAttitudeLaw::{GpsIIA, GpsIIR, GpsIIF, GlonassM, GalileoIov, CosineTurn, BeidouOrbitNormalSwitch, FixedBetaYawSteering, Beidou3MeoUnknownManufacturer, OrbitNormal}` with explicit parameters, `GnssAttitudeLaw::for_block` for the published law and parameters of each block, `CosineTurnParameters` with `CosineTurnStartAngle`, and the published defaults as constants (`GPS_IIR_DEFAULT_YAW_RATE_RAD_S`, `GPS_IIF_DEFAULT_YAW_RATE_RAD_S`, `GPS_IIF_DEFAULT_YAW_BIAS_RAD`, `GPS_IIA_DEFAULT_YAW_BIAS_RAD`, `GPS_SHADOW_LIMIT_RAD`, `GLONASS_M_DEFAULT_YAW_RATE_RAD_S`, `GLONASS_M_SHADOW_LIMIT_RAD`, `GALILEO_IOV_BETA_X_RAD`, `GALILEO_IOV_BETA_Y_RAD`, `GPS_III_BETA_X_RAD`, `GPS_III_BETA_Y_RAD`, `GALILEO_FOC_TURN`, `BEIDOU3_CAST_MEO_TURN`, `BEIDOU3_CAST_IGSO_TURN`, `BEIDOU3_SECM_BETA0_RAD`, `BEIDOU2_YS_TO_ON_BETA_RAD`, `BEIDOU2_ON_TO_YS_BETA_RAD`) and `gps_iia_default_yaw_rate_rad_s` for the per-PRN GPS IIA yaw rates. GPS IIA, IIR and IIF follow Kouba (2009) and Kouba's `eclips.f` (December 2017), with Dilssner (2010) for the IIF shadow crossing: the yaw bias turns a noon turn the other way for beta of its sign with `|beta| <= |b|` and at beta = 0 (the limit of both sides), the IIA shadow crossing runs at `sign(b) R`, and after the shadow the IIA yaw turns toward the nominal yaw the shorter way (Bar-Sever 1996), where Orekit 13.1.10's `GPSBlockIIA` keeps turning at `+R` and ignores the bias's sign. GLONASS-M follows Dilssner et al. (2011), with the noon turn at the positive root of its end-yaw equation (Orekit stops at the trivial root 0 for `|beta|` just below the noon-turn limit) and the shadow crossing holding its end yaw also at beta = 0 (a custom GLONASS-M maximum yaw rate below the orbital rate whose noon turn reaches the quadrature is `InvalidParameter` at every instant within that turn, on either side of the quadrature, and nowhere else). Galileo IOV follows the European GNSS Service Centre auxiliary-Sun-vector law in its own region, `|S_x| < sin(beta_x)` and `|S_y| < sin(beta_y)`, the same around noon and midnight, with the sign taken at the region's beginning (Orekit's `Galileo` bounds it by the in-plane angle, `beta_x` at noon and less at midnight). GPS III, whose manufacturer has published no attitude law, follows Montenbruck, Duan, Steigenberger and Hugentobler (2026), "Improved attitude modeling for GPS III satellites in the eclipse season", Advances in Space Research 77(4):4901-4908: the same law with the collinearity region `|S_x| < sin(15 deg)` and `|S_y| < sin(5.8 deg)` (`GPS_III_BETA_X_RAD`, `GPS_III_BETA_Y_RAD`), which they fit to the JPL GPS III attitude quaternions and recommend as the transitional standard for orbit determination and PPP; the model has no yaw bias, the turn direction being the sign of `S_y` where the region begins. Orekit 13.1.10 assigns its GPS IIF provider to `BLOCK IIIA`. Galileo FOC follows the European GNSS Service Centre cosine turn from the first instant the colinearity angle is below 10 deg, also where it dips below only briefly before noon or midnight; BeiDou-3 CAST the Wang et al. (2018) cosine turn; a cosine turn, once started with beta within its limit, lasts half its period whatever the geometry does. BeiDou-2 IGSO and MEO steer yaw with orbit-normal mode below 4.1 deg, switched at the orbit quadrature, whose instant is solved on the trajectory, as is the instant one orbit back (a full turn of orbit angle) from which the last orbit's change of beta is taken (where `|beta|` lies between 3.9 and 4.1 deg within that change, the quadrature decides; Orekit's `BeidouMeo` short-cuts that band, takes the orbit as `2 pi / mu_rate` at the requested instant and extrapolates to the quadrature at that orbital rate). BeiDou-3 SECM steers yaw with beta held at 3 deg (CSNO 2019); BeiDou GEO is orbit normal. Every finite positive maximum yaw rate is accepted (the validated domain below bounds the GPS IIA rate, and the GPS rates in a half orbit where beta changes sign or is zero to rounding): a turn's yaw is reduced modulo 2 pi exactly up to a few roundings, and a rate times turn time that overflows is `NonFinite`.
- GPS (IIA, IIR, IIF) and GLONASS-M noon, midnight and shadow turns start at the geometric crossing the papers define, solved on the caller's trajectory to the last bit of the time argument: where the nominal yaw rate first exceeds the maximum yaw rate (GPS noon turns and the IIR midnight turn, Kouba 2009), where the in-plane angle to noon comes within the Dilssner et al. (2011) half span (GLONASS-M noon turn), and where the Sun-satellite angle exceeds the shadow limit (GPS IIA, IIF and GLONASS-M shadow crossings). Every instant of a turn uses the same start, start yaw (the nominal yaw at the zone's edge, also where the zone is narrower than the resolution of the time argument) and beta, so the yaw is a function of the turn, not of the requested instant, and no result depends on earlier calls; the same holds for the starts of the cosine turns and of the Galileo IOV region. A zone is looked for over its whole half orbit (quadrature to quadrature), each condition with the instant's own orbital rate and beta, by a search in time that works the same wherever t = 0 lies, so a turn whose zone lies off its noon or midnight on an eccentric orbit is found; this holds wherever the condition's margin peaks once per half orbit, which a scan of eccentricity, argument of perigee, beta and beta's rate shows on every orbit of eccentricity up to 0.3 for GPS and, for the GLONASS-M noon turn, up to 0.25 with `|beta|` below 30 deg, 0.2 below 60 deg and 0.1 above, with beta moving by up to 0.05 rad per orbit (the GLONASS-M margin has two maxima from `|beta|` of 34.9 deg at eccentricity 0.3 with beta fixed, and from 2.5 deg there with beta moving by 0.1 rad per orbit). Where beta passes through zero inside a GPS zone (once a year per orbit plane, in the eclipse season), Kouba's nominal yaw rate, which holds beta constant, falls to zero at that instant: by rule (the papers do not say how a zone continues through beta's change of sign) a zone found on both sides of the change is one turn, from its first instant to its last, which the laws apply only where the maximum yaw rate is at least the orbital rate at the change (both sides then hold a zone only where beta changes sign within 0.002 rad of orbit angle of the centre, and the two zones lie within 0.0097 rad of it and less than 0.0024 rad apart on a circular orbit; the published rates are 9.7 to 24 times a GPS orbit's mean motion), and after the zone the gap to the nominal yaw is followed across beta's change of sign. The quadratures, centres and start windows are found by stepping along the trajectory by at most `pi / 8` of orbit angle, deciding which side of an angle an instant lies on in exact arithmetic, and every change is bisected in a bracket whose ends are checked to differ, so a search can return an error but not an instant outside its bracket. Each law is checked over its validated domain by a sweep against an independent evaluation from the closed form of Keplerian orbits whose beta changes at a constant rate (eccentricity, argument of perigee, beta of either sign and exactly 0, beta's rate, and the maximum yaw rate and other parameters over their ranges), reaching every limit the laws check (eccentricities to 3e-4 past each bound, the GLONASS-M noon tiers to 1e-9 rad below their limits of `|beta|` with the argument of perigee every 8 deg, and the GPS IIA rate past its bound), and where a turn could reach the requested instant and the input lies outside that domain the laws return `GnssAttitudeError::OutsideValidatedDomain` naming the limit instead of an attitude: beta or the orbit normal turning by more than 0.05 rad over the orbit (the full turn of orbit angle) before the instant (the Sun moves beta by at most about 0.02 rad over a geostationary orbit); an orbit eccentricity (that of the conic through three of the trajectory's positions, so for any gravitational parameter and scale, with an allowance of 2e-4 for the bias a turning plane gives that fit) above 0.9 for the laws that search the trajectory, above 0.3 for GPS, and in a GLONASS-M noon half orbit above 0.25 with `|beta|` below 30 deg, 0.2 below 60 deg and 0.1 above (`|beta|` the largest of 18 samples over the half orbit: its start, centre, end and the instants dividing it into 16 equal intervals); beta's sign changing more than once over those samples; a Galileo IOV or GPS III region condition that leaves the region again on 32 samples between a quadrature or centre and the peak of `|S_x|`; a GPS IIA maximum yaw rate above 1e5 times the orbital rate (its shadow crossing turns at that rate for its whole length, so its yaw is set only to the rate times the uncertainty of the shadow entry instant); a GPS maximum yaw rate below the orbital rate where beta changes sign within a half orbit; a GPS maximum yaw rate below 1.8e-3 times the orbital rate in a half orbit whose beta is zero to rounding (Kouba's zone there would depend on beta below its resolution); a search that runs out of steps; and a Galileo FOC start window narrower than the time resolution at the instant. Where no turn can reach the instant the attitude is nominal yaw steering without those checks, so whatever the orbit's eccentricity and plane motion, and without the read over the full orbit before the instant that those checks need: for GPS and GLONASS-M where `|beta|` over each half orbit a turn could come from (from its quadratures and centre) is at least `atan(mu_max / R)` for the nominal-rate and GLONASS-M noon zones (`mu_max` twice the largest orbital rate of the conic through those positions) or 180 deg less the shadow limit, on a conic of eccentricity at most 0.9; for the cosine turns where `|beta|` fails the beta condition over the whole last half period (read no further back); for BeiDou-2 where `|beta|` is above both switch limits by more than its change over the last orbit. The trajectory contract assumes that beta changes monotonically within each half orbit, as a satellite orbit's beta does away from its yearly extremes; the laws detect a trajectory that breaks this only where it shows at the instants they sample. The 1800 s after a GPS turn's zone are taken exactly, also where representable instants are coarser than seconds. A GPS turn runs at its rate through its whole zone, including GPS IIA shadows longer than one full yaw turn (PRNs at up to 0.2 deg/s at low beta), and then until the yaw first meets the nominal yaw, at most 1800 s after the zone, also past the orbit quadrature into the next half orbit of its kind and through later noon or midnight zones where the nominal yaw outruns the turn (the turn ends at the first meeting, also one just before such a zone or just before a noon or midnight where beta is zero, whose flip of the nominal yaw by pi is taken the way the turn goes); just inside the noon-turn limit `atan(mu_rate / R)` the turn ends with its zone, the nominal yaw being there at or ahead of the linear yaw. The IIF shadow crossing ends at the shadow exit. Orekit instead estimates the start at each requested instant from that instant's beta, in-plane angle and orbital rate, with Kouba's small-angle half span for the GPS noon turns: on circular GPS and GLONASS orbits with the Sun at its mean rate its start drifts up to 3.9 s from the geometric start within a turn (the small-angle half span alone starts up to 0.85 s later), its start yaw, formed with the requested instant's beta, together with its GPS IIF shadow rate drift moves the yaw by up to 6.7e-3 rad, and its in-turn yaw differs by up to 9.0e-3 rad (GPS IIA; IIF 6.7e-3, IIR 6.2e-3, GLONASS-M 4.3e-3 rad). Outside turns the two agree to 1e-13 rad.
- `GnssBlock` with `from_igs_name` (also `FromStr`), `from_constellation_block_type`, `system`, `igs_name` and `Display`, plus `BeidouManufacturer` and `BeidouOrbitClass`. IGS names include `BLOCK IIR`, `BLOCK IIIA` (GPS III, also the constellation block types `III` and `IIIA`), `BEIDOU-2G-CAST` and `BEIDOU-3I-CAST`. Unknown names are `GnssBlockError::Unknown`, IGS blocks with no law here `GnssBlockError::Unsupported`, and BeiDou block types without an orbit class `GnssBlockError::BeidouOrbitClassRequired`.
- `nominal_yaw` and `dyb_axes` for a single state, and `NominalYaw`, `DybAxes`, `GnssAttitude` and `AttitudeSample`. Invalid input is a typed `GnssAttitudeError` (`NonFinite`, also for finite inputs whose norms or products overflow, `ZeroLength`, `TrajectoryUnavailable`, `InvalidParameter`, `NoDefaultYawRate`, `DegenerateGeometry`, `BeidouManufacturerRequired`, `TurnEndNotFound`, `OutsideValidatedDomain`).
- `astro::frames::transforms::gcrs_to_mean_of_date_matrix` and `mean_of_date_to_gcrs_matrix`: the rotation between GCRS and the mean equator and equinox of date, `P * B` (the IAU 2006 precession of Capitaine et al. 2003 and Wallace & Capitaine 2006, and the IAU 2006 frame bias, the factors `gcrs_to_true_of_date_matrix` applies before nutation) and its transpose, at `ts.jd_tdb`. They read only `jd_tdb`, so time scales outside the UT1 table are accepted. Against Orekit 13.1.10's `FramesFactory.getMOD(IERSConventions.IERS_2010)` to GCRF from 1990 to 2050 they agree to 5.9e-15 with the precession at Orekit's TT and to 1.44e-14 at the crate's TDB, once a frame-bias convention is accounted for: Orekit forms `xi_0 = d_psi_B sin(eps_0) = -16.61714 mas`, where the crate uses the rounded `-16.6170 mas`, a constant 6.82e-13 rad rotation about the GCRS y axis.
- `astro::bodies::sun_moon::sun_moon_gcrs`, `sun_moon_gcrs_at` and `sun_moon_gcrs_at_tdb_seconds`, also re-exported from `astro::bodies`: the analytic Sun and Moon in GCRS, the vectors to use with GCRF states, from Julian centuries of TT, from `TimeScales`, and from TDB seconds since J2000.0 as propagation states carry the epoch. The series is evaluated at TT and the precession at TDB, each derived from the time given. Against the JPL DE440 Sun and Moon in GCRF (Orekit 13.1.10) from 1990 to 2050 they stay within the published accuracy of the low-precision series (Astronomical Almanac): the Sun within 0.0102 deg (bound 0.0157 deg, 0.01 deg plus the 20.5 arcsec aberration a geometric position leaves out), the Moon within 0.346 deg (bound 0.3606 deg, from 0.3 deg in longitude and 0.2 deg in latitude) and 1087 km (bound 0.2 Earth radii).
- `orbit_determination::{fit_sp3_ecef_orbit_parameters, fit_inertial_orbit_parameters}` and their `_with_validity` forms: batch least-squares fit of a satellite's initial state together with selected force-model parameters, from the positions of an ECEF SP3 product (rotated to GCRF by an `EarthOrientationProvider`) or from GCRF positions (`InertialPositionSample`). `OrbitParameterFitOptions` names the estimated parameters (`estimated_parameters`), adds force models after the built-in ones (`additional_forces`), and sets the a-priori observation sigma, iteration limit, convergence threshold and largest accepted condition number. The fit iterates Gauss-Newton with the partials from the variational equations, solves the column-scaled design by singular value decomposition, and converges when a whole step is shorter than the threshold in formal standard deviations (`sqrt(dx^T N dx)`); steps whose predicted decrease the residuals can resolve and which raise them are halved. It integrates with TT as the time argument and hands the force models TDB, each converted from the samples' own time scale. `OrbitParameterFit` reports the initial state (epoch TDB), the `EstimatedForceParameter`s, the parameter order (`STATE_PARAMETER_NAMES` then the force parameters), `OrbitParameterCovariance::Estimated` (the formal covariance scaled by the a-posteriori variance factor `s0^2 = sum((o - c)^2 / sigma^2) / (m - n)`, its correlations, the factor and the degrees of freedom) or `Unbounded`, the post-fit residuals per epoch in RTN (`OrbitRtnResidual`, with the elapsed TT and `variational_epoch` that reproduce the fitted trajectory through `propagate_variational`) with their RMS, the iterations and the condition number. The covariance is formed from the unweighted residuals and the column-scaled cofactor, with the column norms kept as a fraction and a power of two, so it and the correlations are finite whenever they are representable: for zero residuals, for any a-priori sigma, and for a sensitivity column of finite entries whose norm exceeds the binary64 range; a value below the smallest subnormal, the variance factor included, is reported as zero. Refusals are `OrbitParameterFitError::{Fit, InvalidParameter, UnobservableParameter, SingularNormalEquations, IllConditionedNormalEquations, NumericalFailure, DidNotConverge}`; the conditioning errors carry the condition number and the parameters of the weakest combination, and a force parameter named like an initial-state parameter is `InvalidParameter`. Checked against Orekit 13.1.10's `BatchLSEstimator` with `ParameterDriver`s selected on the same force models, fitting GPS G03 of the CODE MGEX final orbit of 2020-06-25 for the state with C_R, with C_R and constant RTN accelerations, and with the nine RTN terms: the estimates agree within 7e-6 formal standard deviations, the post-fit residuals within 4 um and the variance factors within 1e-8. Orekit's `HarmonicAccelerationModel` is a harmonic of elapsed time with a phase parameter, so the once-per-revolution terms are compared through an argument-of-latitude acceleration model written in the generator.
- `astro::propagator::{propagate_variational, VariationalEpoch, VariationalEquations, VariationalState}`: the state transition and parameter sensitivity matrices integrated with the trajectory by the variational equations (Montenbruck & Gill, section 7.2), with RK4 or with Dormand-Prince 5(4) under the trajectory's own step control. The time argument is TT (IERS Conventions 2010, chapter 10): each `VariationalEpoch` gives the TDB of the returned state and the TT elapsed since the initial epoch, and the force models receive TDB, never outside the span of the requested epochs. Non-finite parameter values, epochs whose TDB and elapsed TT name different instants, and a state that overflows within a step are typed errors. Checked against central differences of propagated trajectories.
- `astro::time::{tdb_minus_tt_seconds, tdb_from_tt_j2000_seconds, tt_from_tdb_j2000_seconds}`: TDB - TT by the series `TimeScales` applies, and the conversions between TT and TDB seconds past J2000; a TT value carried to TDB and back is returned unchanged within a binade.
- An estimable-parameter interface on `ForceModel`: `parameters`, `parameter_count`, `acceleration_with_parameters`, `acceleration_partials` and `parameter_partials`, with `ForceParameter` and `AccelerationPartials`. A model without parameters needs none of them; the default state partials are central difference quotients (`difference_quotient_partials`). Two-body, J2, zonal J2-J6, Sun and Moon gravity, the Schwarzschild term, cannonball solar radiation pressure (evaluated with forward-mode automatic differentiation in Hipparchus 4.0.3 `Gradient` arithmetic following Orekit 13.1.10 under each Earth figure, with or without the Moon) and the empirical accelerations provide analytic/AD partials; `CompositeForceModel` concatenates its components' parameters, and `Arc<T>` forwards every method. `SolarRadiationPressure::CR_PARAMETER` (`"srp.cr"`) names its coefficient; an estimated C_R may take any finite value.
- `astro::forces::{EmpiricalRtnAcceleration, EmpiricalHarmonic, RtnAxis}`: empirical accelerations in the radial, along-track and cross-track frame, per axis a constant and a cosine and a sine of the argument of latitude, each term selectable, named `"empirical.<radial|along|cross>.<constant|cos|sin>"` in km/s^2.
- `astro::events::eclipse::{shadow_fraction_with_gradient, shadow_fraction_with_model_and_gradient, shadow_fraction_with_model_moon_and_gradient}` and `ShadowGradientError`: forward-mode automatic differentiation of each shadow fraction with respect to the satellite position (per km). `shadow_fraction_with_gradient` and `shadow_fraction_with_model_and_gradient` share a single exponent-separated conical geometry evaluation with `shadow_fraction` and `shadow_fraction_with_model` (forming `c = sun x sat` with the compensated scaled cross product and factoring `1 / (1 - WGS84_FLATTENING)` out of the exact products under `EarthShadowModel::Wgs84Oblate`, taking `rho = |c| / |sun|`, `u_perp = normalize(c x sun)`, and `proj = (sat . sun) / |sun|` in the scaled frame, evaluating both `shadow` and `nu = 1 - shadow` directly from `rho`, and computing `d(shadow) = -d(nu)` via the quotient rule of whichever of `shadow` or `nu` is at most `1/2`), returning values bit-identical (0 ULP) to `shadow_fraction` and `shadow_fraction_with_model` across penumbra and antumbra, zero gradient in the umbra interior, and `ShadowGradientError::NumericalFailure` on the exact antumbra axis (`rho = 0`, `r_umbra <= 0`). `shadow_fraction_with_model_moon_and_gradient` reproduces Orekit 13.1.10's `FieldSpacecraftState<Gradient>` occultation, `maskingRatio`, and `getLightingRatio` operation order in Hipparchus 4.0.3 `Gradient` arithmetic (with the same documented departures and unclamped overshoot up to `1.435e-6` as `shadow_fraction_with_model_and_moon`), matching Orekit 13.1.10 at 0 ULP on every single-body and non-mutual two-body value and gradient. Where apparent-disc field evaluation produces `NaN` or an infinity (for example on the exact shadow axis in an annular eclipse, when a near-axis cross-product norm underflows to zero, or when intermediates overflow), `shadow_fraction_with_model_moon_and_gradient` returns `ShadowGradientError::NumericalFailure`.
- The position partials and `C_R` parameter partial of `SolarRadiationPressure` evaluate Orekit 13.1.10's `FieldSpacecraftState<Gradient>` `acceleration` and `IsotropicRadiationSingleCoefficient` order in the same forward-mode `Gradient` arithmetic under `ShadowFunction::ApparentDisc` (with the `C_R` partial falling back to the double lighting ratio on exact-axis annular eclipses where field lighting fails), matching Orekit 13.1.10 bit for bit (0 ULP) on every lighting ratio, acceleration component, position partial, and `C_R` partial across spherical and WGS84 Earth, Moon, and combined Earth-Moon oracle cases (144 cases covering LEO, GNSS, GEO, distant, sunlit, penumbra, umbra, annular, near-boundary inside and outside `ANGULAR_MARGIN`, grazing overshoots, near-axis, and inside-Sun). On the Orekit-order path (`ShadowFunction::ApparentDisc` everywhere and `ShadowFunction::Conical` in full sunlight), wherever Orekit's evaluation is finite (including subnormal intermediates and underflow to zero), Orekit's exact bits are kept; where any intermediate or output (`d_ref`, `k_ref`, `factor`, `r2`, `raw_p`, `flux`, m/s^2 acceleration, km/s^2 conversion, or any field gradient entry) is non-finite on finite inputs or `r2 == 0` on distinct positions, evaluation falls back to exponent-separated arithmetic directly from the km inputs (using the ported apparent-disc lighting ratio value and `1/m` gradient scaled to `1/km` in `ScaledF64`, with umbra returning exact zero, and the same fallback applying to the `C_R` partial's field evaluation and exact-axis annular double-ratio path). Under `ShadowFunction::Conical` outside full sunlight (which has no Orekit counterpart), acceleration, position partials, and `C_R` parameter partials are evaluated in exponent-separated arithmetic throughout and rounded once at the output (with double acceleration bit-identical to the field value part, umbra returning exact zero, and the exact antumbra axis returning zero acceleration and `C_R` partial and `PropagationError::NumericalFailure` from `acceleration_partials`). Under both shadow functions, `acceleration` returns `PropagationError::NumericalFailure` when its own km/s^2 output overflows (or on zero satellite-Sun or Sun distance), while `acceleration_partials` and `parameter_partials` return `Ok` whenever every requested partial entry is finite and defined even if the acceleration value itself overflows binary64, returning `PropagationError::NumericalFailure` only when a requested partial overflows or is undefined (such as position partials on an exact/near-axis annular eclipse or exact conical antumbra axis). `PropagationError` is unchanged.

- `astro::forces::ecom`: empirical CODE orbit model solar radiation pressure for GNSS satellites (`Ecom2SolarRadiationPressure`, `Ecom1SolarRadiationPressure`, `Ecom2D2b1Coefficients`, `Ecom2D4b1Coefficients`, `Ecom1Coefficients`, `EcomGeometry`, `ecom_geometry`, `ecom_geometry_with_shadow`, `ECOM2_D2B1_COEFFICIENT_COUNT`, `ECOM2_D4B1_COEFFICIENT_COUNT`, `ECOM1_COEFFICIENT_COUNT`), together with `astro::events::eclipse::ShadowFunction` (re-exported from `astro::forces`; `#[non_exhaustive]` variants `ApparentDisc` and `Conical`) and `with_shadow_function` / `shadow_function` on `SolarRadiationPressure`, `Ecom2SolarRadiationPressure`, and `Ecom1SolarRadiationPressure`. `Ecom2SolarRadiationPressure` ports Orekit 13.1.10's `org.orekit.forces.radiation.ECOM2` (`double` and `FieldSpacecraftState<Gradient>`) operation for operation in Hipparchus 4.0.3 `FastMath`, `Vector3D`, `FieldVector3D`, `MathArrays.linearCombination` and `Gradient` arithmetic: general Fourier truncation `(n_d, n_b)` in Orekit's coefficient order (`B0`, `Bcos`, `Bsin`, `D0`, `Dcos`, `Dsin`, `Y0`) with named constructors `d2b1` (`n_d = 1, n_b = 1`) and `d4b1` (`n_d = 2, n_b = 1`), SI acceleration coefficients in m/s^2 with no Sun-distance scaling (following Arnold et al. 2015, Sect. 4.2 eq. 5, and Orekit), km/s^2 return values, GCRS Sun and Moon positions through `ForceModel`, and full `ForceModel` parameter-estimation support (`parameters` named `ecom2.b0`, `ecom2.b1c`, ..., `ecom2.d0`, `ecom2.d2c`, ..., `ecom2.y0`, forward-mode `Gradient` `acceleration_partials` with position and velocity blocks, and `parameter_partials`). `Ecom1SolarRadiationPressure` implements the nine-parameter ECOM1 model (Beutler et al. 1994; Springer, Beutler and Rothacher 1999; Arnold et al. 2015 eq. 3; no Orekit counterpart), sharing the shadow lighting ratio (taking conical lighting ratios and `1/km` gradients directly from the shared exponent-separated conical geometry) and evaluating the DYB frame axes (forming `e_Y = normalize(sunPos x satPos)` via the compensated scaled cross product, returning `PropagationError::NumericalFailure` on exact collinearity whenever a nonzero `Y`/`B` term or parameter partial needs `e_Y`), the argument-of-latitude harmonics `(sin u, cos u) = (y / hypot(x, y), x / hypot(x, y))` directly from `y = pos . ahead` and `x = pos . node` without binary64 `u`/`sin`/`cos` intermediates (evaluated only when a once-per-revolution coefficient is nonzero or when computing parameter partials; `ecom_geometry*` reports `u` from `libm::atan2` on the rescaled pair), the Fourier sums, the three-term compensated linear combination, the lighting scaling, and the unit conversion in exponent-separated arithmetic throughout in both double and forward-mode field paths, rounding to binary64 once at the output (so the double acceleration matches the field value bit for bit), with `ForceModel` parameters `ecom1.d0`..`ecom1.bs`. Both ECOM models default to `ShadowFunction::ApparentDisc`, `EarthShadowModel::Wgs84Oblate`, and lunar occultation enabled (`moon_eclipse_enabled() == true`), configurable across all six combinations via `with_shadow_function`, `with_earth_shadow_model`, and `with_moon_eclipse`. Documented departures from Orekit 13.1.10: (1) Orekit's `ECOM2.acceleration` applies no lighting factor despite its documentation; here both models multiply the acceleration by the selected lighting ratio (`Vector3D(ratio, v)` / `FieldVector3D.scalarMultiply` for ECOM2 and exponent-separated scaling for ECOM1, defaulting to the ported `SolarRadiationPressure.getLightingRatio` with WGS84 Earth and the Moon), carrying through Orekit's grazing `[0, 1]` overshoot near `ANGULAR_MARGIN = 1e-10` under `ShadowFunction::ApparentDisc` and returning exact zero in umbra (`ratio == 0`) without forming the frame (and under `ShadowFunction::Conical`, which has no Orekit counterpart, keeping the Orekit path in full sunlight and evaluating acceleration, state partials, and parameter partials outside full sunlight in exponent-separated arithmetic throughout directly from the km inputs and the shared conical geometry—with double acceleration bit-identical to the field value part and the exact antumbra axis returning zero acceleration/parameter partials and `PropagationError::NumericalFailure` from `acceleration_partials`); (2) where Orekit throws `ZERO_NORM` for an undefined frame (`Z = 0`, `Y = Z x sunPos = 0` or `e_Y = e_D x satPos = 0`, such as beta = 0 noon or Sun along the orbit normal), or returns a finite frame from rounding noise in `e_D x satPos` or `Z x sunPos` on non-axis-aligned exact noon or exact Sun-along-normal inputs (detected on both double and field fast paths via exact exponent-separated collinearity and orthogonality predicates `sun x sat == 0` and, with `r x v != 0`, `r . sun == 0 && v . sun == 0`), terms whose coefficients are all zero are skipped and the remaining terms are returned (bit-identical to Orekit's three-term linear combination for ECOM2), while a nonzero coefficient or requested parameter partial requiring an undefined vector returns `PropagationError::NumericalFailure`; (3) where a finite vector's squared norm overflows to `+Inf` (where Hipparchus 4.0.3's `Vector3D.normalize` / `FieldVector3D.normalize` return a zero vector via `1 / +Inf`), components are prescaled by an exact power of two before normalizing while keeping every finite nonzero unscaled norm bit-identical to Hipparchus (and where unscaled intermediate ECOM2 frame cross products, normalizations, `atan2` derivatives, Fourier sums, linear combinations, lighting scaling, or unit conversions produce a non-finite value/derivative or zero norm/denominator on finite inputs while the result is finite and defined, ECOM2 falls back to exponent-separated arithmetic evaluated directly from the km inputs without km-to-m input rounding—forming `e_Y = normalize(sunPos x satPos)` via the compensated scaled cross product, recomputing flushed frame vectors from the unflushed scaled inputs, taking conical lighting gradients directly in `1/km`, scaling apparent-disc `1/m` gradients by `1000` in `ScaledF64`, and converting only the outputs—while keeping every input whose unscaled Orekit evaluation is finite and nonzero and not caught by the exact collinearity/orthogonality predicates bit-identical to Orekit; ECOM1 is evaluated in exponent-separated arithmetic throughout and rounded once at the output); (4) where field lighting evaluation fails on an exact-axis annular eclipse while the double lighting ratio is defined, parameter partials use the double lighting ratio value; (5) non-finite `Gradient` evaluations return `PropagationError::NumericalFailure` (where the acceleration value itself overflows binary64 while the partials remain finite, `acceleration` returns `PropagationError::NumericalFailure` while `parameter_partials` and `acceleration_partials` return `Ok`). Checked against Orekit 13.1.10 and Hipparchus 4.0.3 across 12 orbit/shadow cases and 109 samples (D0B0, D2B1, D4B1, D6B3; spherical and WGS84 Earth with and without the Moon; beta from 0.02 deg to +/-89.5 deg; noon, midnight, sunlit, penumbra, grazing overshoot, Earth umbra, and Moon partial/annular/total eclipses; GPS, GLONASS, Galileo, BeiDou MEO/IGSO/GEO): every acceleration component (327 checks) and every position, velocity and coefficient partial (4,809 checks) matches at 0 ULP. Checked against Orekit's `BatchLSEstimator` on the sunlit 2020-06-25 GPS G03 SP3 arc (Orekit's `ECOM2` unchanged) for D0/Y0/B0, D2B1 and D4B1: estimates agree within 1.2e-6 formal standard deviations, post-fit residuals within 2.7 um and variance factors within 1.1e-8 relative. Fuzz target `ecom_srp`.

### Changed

- `J2Gravity` and the J2 term in `TwoBodyJ2` now follow Orekit 13.1.10's full `J2OnlyPerturbation.acceleration` operation order for acceleration and position partials, including the static transforms with GCRF as both the J2 and propagation frames. Across ten GCRF oracle cases, acceleration components move by up to 4 ULP (1 ULP in each component of the pinned LEO sample) and position partials by up to 36 ULP. All 30 acceleration components and 90 position partials match the Orekit oracle at 0 ULP, including signed zeros.

- `StatePropagator` (`propagate_to*`, `ephemeris*`, the STM methods, `propagate_covariance*`, `propagate_state_with_covariance*`, `PropagationConfig` / `propagate_states*`, and `estimate_decay*`) now integrates with elapsed Terrestrial Time (TT) as the independent variable, sharing the TT/TDB epoch mapping and RK4/DP54 step equations with `propagate_variational` (matching it bit for bit on the same TT grid, forces, and integrator settings). Public signatures and epoch conventions are unchanged (absolute TDB seconds past J2000). Elapsed TT is formed as `(target - initial_tdb) - (tdb_minus_tt(tt_target) - tdb_minus_tt(tt_initial))` (shared with `VariationalEpoch::from_tdb_seconds` and multi-segment `propagate_covariance*`, which anchors one mapping at the initial epoch so node states match `ephemeris*` bit for bit), avoiding absolute-TT rounding cancellation; every force evaluation receives the absolute TDB epoch rebuilt from elapsed TT. DP54 dense output folds accepted steps shorter than half a TDB ULP into the surrounding segment so no zero-length TDB segment is emitted, and `DenseSegment::eval` / `DenseOutput::eval` return the post-step state at every endpoint. Because `|d(TDB - TT)/dt| <= 3.4e-10`, propagated positions move by at most `3.4e-10` of the elapsed time times orbital speed (measured: `1.08e-5 km` / `10.8 mm` over 5400 s on the reference two-body + J2 LEO arc, `2.92e-7 km` / `0.292 mm` over 120 s on the RK4 two-body and J2 regression cases, and `4.32e-9` relative on the TCA propagated-covariance collision probability).
- `DragForce` and `SourcedDragForce` now obtain Earth orientation on UT1 from the `EarthOrientationProvider` attached to `PropagationContext`. When the context supplies no provider, drag uses `TdbEarthOrientationProvider::new().with_validity(ValidityMode::Permissive)`, taking the full IAU 2006/2000A precession-nutation, UT1 apparent sidereal rotation, and polar-motion chain inside the embedded UT1 table (`1973-01-02` through `2027-07-03`) and the Skyfield-matched long-term `Delta T` curve outside it while recording any UT1 departure in `PropagationContext` and `PropagationResult::ut1_degraded`; a caller-supplied provider keeps its own `ValidityMode`, so strict stays strict. Drag forms the GCRF atmosphere-relative velocity as `v - omega x r` from that provider's Earth rotation vector rotated into GCRF, and builds NRLMSISE-00 calendar inputs (year, day of year, seconds of day, with checked integer conversions) and space-weather lookups on UTC from the orientation's `TimeScales`. On the 2020-06-25 00:00:00.25 TDB LEO golden case (`400 km`, `51.6 deg` inclination), UTC moves to `2020-06-24 23:58:51.066 UTC` (DOY 176 instead of 177), geodetic coordinates move by `+0.1129 deg` latitude, `+0.5525 deg` longitude, and `+0.0823 m` altitude, `v_rel` moves by `3.08e-6 km/s`, and the drag acceleration moves by `+6.56e-3` relative (`6.98e-12 km/s^2`); the 360 km King-Hele decay-rate slope moves by `-3.50e-4` relative, and the 125 km reentry altitude at the refined crossing moves by `-92.5 m` (same bisected decay time within the 2 s crossing tolerance).
- Earth-only linear conical shadow functions (`shadow_fraction`, `shadow_fraction_with_model`, `status`, and `status_with_model`) now share a single exponent-separated conical geometry evaluation with `shadow_fraction_with_gradient`, `shadow_fraction_with_model_and_gradient`, and `ShadowFunction::Conical`, forming `c = sun x sat` via the compensated scaled cross product (factoring `1 / (1 - WGS84_FLATTENING)` out of the exact products under `EarthShadowModel::Wgs84Oblate`), computing `rho = |c| / |sun|` and `proj = (sat . sun) / |sun|` in the scaled frame, and evaluating `shadow` directly from `rho`. Axis-aligned reference values are unchanged (0 ULP on the pinned reference fixtures); non-axis-aligned values change at the rounding level away from the shadow axis and eliminate the `O(|sat| * eps)` rounding bias near and on non-axis-aligned axes (for example, returning `1.0` on an exact non-axis-aligned antumbra axis where subtracting `proj * sun_u` previously left a spurious `rho ~ 1e-10` km offset).

- `SolarRadiationPressure` now defaults to Orekit 13.1.10's apparent-disc lighting ratio (`ShadowFunction::ApparentDisc`) with the WGS84 oblate Earth (`EarthShadowModel::Wgs84Oblate`) and the Moon as a second occulting body (`moon_eclipse_enabled() == true`), matching Orekit's `SolarRadiationPressure` with a WGS84 `OneAxisEllipsoid` and `addOccultingBody(moon, MOON_RADIUS)` apart from the crate's documented departures. Previously `SolarRadiationPressure` defaulted to the Earth-only linear conical shadow of `shadow_fraction` (`ShadowFunction::Conical`, `EarthShadowModel::Spherical`, lunar occultation disabled). To select the previous default shadow, call `.with_shadow_function(ShadowFunction::Conical).with_earth_shadow_model(EarthShadowModel::Spherical)` (calling `.with_moon_eclipse(false)` on the new default selects Earth-only apparent-disc occultation). Measured against the previous default over an Earth penumbra sweep (clear Moon, relative to the sunlit acceleration): the largest change in acceleration is `0.841` at LEO (`r = 7,000 km`, polar pass; `0.0587` equatorial), `0.148` at GNSS (`r = 26,560 km`, polar pass; `0.0589` equatorial), and `0.115` at GEO (`r = 42,164 km`, polar pass; `0.0595` equatorial), where the equatorial figure isolates apparent-disc vs linear penumbra and the polar figure adds Earth's 21.4 km WGS84 polar flattening; during a lunar eclipse, lunar occultation attenuates the acceleration by up to `1.0` (100% of the sunlit acceleration).
- PPP phase wind-up forms the satellite axes with the nominal yaw of `astro::attitude::gnss`, which keeps RTKLIB's arithmetic and operation order. Wind-up, satellite PCO and PCV tables are unchanged bit for bit.
- Cannonball solar radiation pressure scales the flux by the inverse square of the satellite-Sun distance, as Montenbruck & Gill's model and Orekit do, instead of the geocentric Sun distance, under every shadow option, and follows Orekit 13.1.10's `SolarRadiationPressure.acceleration` and `IsotropicRadiationSingleCoefficient` evaluation order (`kRef = pRef * dRef^2`, `rawP = ratio * kRef / r2`, `flux = (rawP / sqrt(r2)) * sunSat`, `a_m = (1 * A/m * C_R / 1) * flux`, converted from m/s^2 to km/s^2). The acceleration changes by up to `2 |r| / AU`, 3.5e-4 of itself at GNSS altitude.
- Solar radiation pressure (its acceleration, acceleration at an estimated `C_R`, `C_R` partial and position partials), Sun and Moon gravity (its acceleration and position partials) and Earth radiation pressure share the GCRS Sun and Moon positions from `sun_moon_gcrs_at_tdb_seconds`, which evaluates the analytic series at the TT of the state's TDB epoch and rotates from mean of date to GCRS at TDB. The Moon positions of the lunar occultation options come from the same GCRS evaluation.
- The state-only orbit fits (`fit_sp3_precise_orbit*`, `fit_sp3_ecef_precise_orbit*`, `fit_precise_ephemeris_sample_orbit*`, `fit_precise_ephemeris_state_sample_orbit*`) convert each sample's epoch from its own time scale to TT and TDB and propagate as the force-parameter fit does: TT as the time argument, TDB to the force models. They used to hand the sample's own seconds to the propagator as TDB, so a GPS-time arc was propagated with force-model epochs 51.184 s early and a UTC arc 69.184 s early in 2020, and a UTC arc across a leap second integrated one second too many or too few. The fitted `OrbitFitSolution::initial_state` now carries the TDB epoch of the first sample, and so must the seed passed to the `_with_initial_state` fits: a seed labelled with the sample's own seconds is now `OrbitFitError::InvalidEpoch`. The residual ledger keeps the samples' own time scale and seconds.
- `sp3_ecef_state_to_eci` labels the converted state with the TDB of the orientation's time scales instead of the sample's own seconds (GPS time for most SP3 products).
- The geopotential now uses the Holmes and Featherstone (2002) recursion for all spherical-harmonic models: the embedded EGM96 models, models from `SphericalHarmonicGravity::from_normalized_coefficients` and `from_normalized_ascii_table`, models read from ICGEM files, and the coefficient corrections of `SolidEarthTideGravity` and `SolidEarthPoleTideGravity`. The separate forward column recursion in spherical coordinates is removed, so one implementation evaluates every model. The recursion uses `2^-930` sectoral scaling and a Cartesian gradient that holds on the polar axis; Holmes and Featherstone show it stable through degree 2700, and it is tested here at 2190. EGM96 results change in the last bits: the pinned EGM96 accelerations move by at most 1.3e-15 of their magnitude (8 units in the last place). A LEO state propagated for one day through EGM96 at degree and order 36 moves by 3.1e-9 km (4.6e-13 of its radius), about six times what a one-unit change in its initial position does. The embedded EGM96 model agrees with Orekit 13.1.10's `HolmesFeatherstoneAttractionModel` within 8.8e-16 of the acceleration's magnitude and 5.1e-16 of the potential at degree and order 36 and below, the same bits as EGM96 read from an ICGEM file.

### Fixed

- Solar radiation pressure, Earth radiation pressure, third-body gravity, ECOM and Earth tides report NaN epochs as `InvalidInput` where they previously returned `ForceModelFailure`. Solar radiation pressure and Earth tides also report NaN positions as `InvalidInput` where they previously returned `ForceModelFailure`. ECOM and Earth radiation pressure already reported NaN positions as `InvalidInput`. Third-body acceleration now reports NaN positions as `InvalidInput` in place of a non-finite `Ok` result. Spherical-harmonic gravity also reports `InvalidInput` for NaN states that previously failed during body-fixed frame evaluation. A non-finite input used by a force, including state components and model constants, returns `InvalidInput` where it could previously yield a non-finite `Ok` result. This includes central, J2 and zonal gravity, third-body gravity and Schwarzschild relativity. At positive infinite light speed, Schwarzschild relativity returns zero acceleration and state partials for finite `mu_km3_s2`, nonzero finite position and finite velocity. It returns `NumericalFailure` at the origin and `InvalidInput` if any of those inputs is non-finite. A non-finite force result from finite inputs returns `NumericalFailure` when the output is unrepresentable. Unavailable Sun, Moon or celestial-pole data at a finite epoch returns `ForceModelFailure` (formerly `NumericalFailure` for non-finite celestial-pole data).
- Force evaluations and their partials accept unused velocity, including in position-only forces, empirical RTN with only a radial constant, drag above its density cutoff and ECOM terms that do not use an orbit angle. Disabled lunar occultation ignores the supplied Moon position. Earth radiation pressure refuses a Moon at the origin only when lunar occultation uses it. Inactive zonal and third-body gravity return zero without using the state. Drag outside its density range skips the space-weather lookup. `SourcedDragForce` returns `InvalidInput` in place of `NumericalFailure` for non-finite space weather from its source. Drag evaluates epochs beyond ±1000 Julian years from J2000 when the frame and atmosphere data are available, replacing the previous `InvalidInput` cutoff.
- Central, J2, zonal, spherical-harmonic and third-body gravity, relativity, Earth tides, Earth radiation pressure, drag, empirical RTN accelerations and composite forces recover finite accelerations and partials when intermediate arithmetic exceeds the binary64 exponent range. These cases could return non-finite values or `NumericalFailure` for overflowing geopotential radii and sums, empirical RTN norms and derivatives, drag relative speeds and accelerations, Earth-radiation Sun and Moon norms and accelerations, and composite sums. They also recover from `ForceModelFailure` in overflowing geopotential and tide rotations or Earth-radiation lunar eclipse geometry and from `InvalidInput` for overflowing pole-tide coefficients.
- `difference_quotient_partials` evaluates states whose norm overflows, which previously returned a “state too large” error. If `x ± h` overflows, it now returns `NumericalFailure` in place of the force model's error.

- SSR civil-date conversion (`civil_fields_from_j2000_gpst`) now delegates to `civil_fields_from_j2000_seconds` followed by checked `u8::try_from` conversions for month, day, hour, and minute, removing the `whole > i64::MAX as f64` guard that let `2^63` pass through to a saturating `as i64` cast.
- `SolarRadiationPressure`, `EarthRadiationPressure` and `ThirdBodyGravity` took the Sun and Moon from `sun_moon_eci`, which is referred to the mean equator and equinox of date, and used them with GCRF states, so every numerical propagation with solar radiation pressure, Earth radiation pressure or third-body gravity had the Sun and Moon turned by the precession accumulated since J2000.0 plus the frame bias: 0.37 deg at 2026, growing by about 0.014 deg per year (0.14 deg at 1990, 0.70 deg at 2050). Their `acceleration` now takes the GCRS vectors of `sun_moon_gcrs_at_tdb_seconds`, with the series evaluated at the TT of the state's epoch instead of its TDB read as TT (under 1.7 ms). Propagations and orbit fits that include these force models change accordingly. For `ThirdBodyGravity`, `acceleration_with_sun_moon`, which takes the caller's vectors, is unchanged; for `SolarRadiationPressure`, `acceleration_with_sun_moon` reflects the satellite-Sun flux and Orekit operation-order changes listed under `Changed`; for all three models, given the `sun_moon_gcrs_at_tdb_seconds` vectors it reproduces `acceleration` bit for bit.
- `EarthRadiationPressure` measured each surface element's latitude for the Knocke albedo and emissivity model from the fixed GCRS z axis (`asin(normal.z)`) rather than Earth's pole, leaving latitudes off by accumulated precession and nutation (about 0.15 deg at 2026). Both `acceleration` and `acceleration_with_sun_moon` now measure element latitudes from Earth's celestial intermediate pole expressed in GCRS (the third row of the GCRS-to-true-of-date rotation `N * P * B` at the state epoch's TT and TDB; polar motion is outside the model's inputs, below about 1e-5 rad of latitude). `EarthRadiationPressure::albedo_emissivity`, which takes latitude directly, is unchanged bit for bit.
- The reduced Sun and Moon observations of `observe` and its variants (`Target::Sun`, `Target::Moon`) put the mean-of-date series in `Observation::astrometric` and `apparent_icrs`; both now hold the series rotated to GCRS, on ICRS axes as for every other target (a 0.37 deg change at 2026). `apparent`, `horizontal`, the hour angle and `ecliptic` are unchanged.
- `sun_moon_eci` and `sun_moon_eci_at` are unchanged in value; their documentation now states that they are referred to the mean equator and equinox of date, not GCRS, and points to the GCRS functions.
- The SP3 orbit fits accept sample epochs held as integer nanoseconds instead of refusing them as `InvalidEpoch`.
- `civil_from_j2000_seconds` accepts every `i64` instead of overflowing within 12 hours of `i64::MAX`. The orbit fits and the `EarthOrientationProvider`s refuse an epoch more than about 12 700 years from J2000 as `OrbitFitError::InvalidEpoch` or `FrameTransformError::InvalidInput`, where they panicked near `i64::MAX` seconds or wrapped the year into 0-9999 and fitted an unrelated date.
- `CompositeForceModel`, `SolarRadiationPressure` and `EmpiricalRtnAcceleration` return `PropagationError::NumericalFailure` for an acceleration or partial that overflows from finite inputs, the shadow gradient in the solar radiation pressure position partials included, instead of returning infinities or NaN; for a finite position whose distance from the Sun overflows (previously `InvalidInput`), `SolarRadiationPressure` returns `Ok` within the eclipse input domain (when the requested output is finite and defined) and the shadow function's input error (`PropagationError::ForceModelFailure`) outside that domain, while returning `PropagationError::NumericalFailure` for a satellite at the Sun's position. A composite component returning the wrong number of parameter partials is reported with both counts in the right order.
- `SphericalHarmonicGravity::from_normalized_coefficients` on 32-bit targets: degrees above 65,534 no longer overflow the coefficient count (a panic in debug builds, a 32,768-entry table in release builds), and a degree whose tables exceed the address space returns `PropagationError::InvalidInput`.

## [4.1.0] - 2026-11-19

### Added

- `ground_track_batch_serial`, `ground_track_batch_parallel` and their `_with_validity` forms: ground tracks for many satellites over a shared epoch grid. Each element equals `ground_track` for that satellite, including errors.
- `UtcInstant::try_time_scales`: the instant's UT1, TT and TDB time scales, or `None` outside UTC years 0 through 9999.

### Changed

- The look-angle batch, ground-track batch, visibility and coverage-grid paths build each epoch's frame matrices once and apply them to every satellite, instead of rebuilding them per satellite. Results are unchanged bit for bit. 143 satellites over 51 epochs take about 5 ms instead of 250 ms; extra memory is bounded by a fixed 256-epoch chunk. Pass search still evaluates each satellite on its own grid.

### Deprecated

- Deprecate `UtcInstant::time_scales`, which panics outside UTC years 0 through 9999. Use `UtcInstant::try_time_scales`.

### Fixed

- Coverage grids return a typed invalid-datetime error in each valid station's cell for UTC instants outside years 0 through 9999, with no UT1 degradation reported.
- Almanac, transit, body-observation and rise/set functions return a typed invalid-datetime error for UTC instants outside years 0 through 9999 instead of panicking.
- Pass prediction and pass search return a typed invalid-datetime error for window endpoints outside years 0 through 9999 instead of an empty result, a time-window error or an unbounded scan.
- Pass searches keep samples and event times within the requested window, including when floating-point offsets round past an endpoint.
- Pass searches apply the same UT1 validity policy to empty and reversed windows for single satellites and batches.

## [4.0.0] - 2026-11-16

### Added

- **Breaking.** `FloatSolution` and `FixedSolution` gain `posterior_variance_factor_estimated`; an exactly determined solve reports `false`, keeps the a-priori unit covariance scale, and no longer presents that unit scale as a residual variance estimate.
- Add weighted Brown snapshot-RAIM protection levels, an explicitly named fault-free accuracy bound, an untested PPP FDE terminal status, and opt-in joint chi-square NIS gates for EKF and UKF updates; per-row screening remains the default.
- Add `chi2_isf` so RAIM and residual diagnostics accept a false-alarm tail probability directly without forming `1 - p_fa`.
- Add checked `try_visible_mask` and `try_access_counts` coverage helpers. The deprecated vector-returning helpers preserve their earlier all-false and ragged-grid truncation behavior without panicking.
- Add `SatelliteIsmModel::add_v3_0` for the ADD v3.0 Eq. (3) and Appendix A dual-frequency local-error model, including Galileo Table A-1 interpolation and a typed error for constellations Appendix A does not cover; the existing default sigma model is unchanged.
- Add the opt-in `SolutionValidationOptions::max_gdop` ceiling. It is off by default; `Some(30.0)` reproduces RTKLIB's GDOP rejection.
- Add `ReceiverSolution::rtklib_single_clock_dop`, retaining RTKLIB `dops`' shared-clock value alongside the existing multi-clock DOP.
- Add sans-I/O CelesTrak GP and NAVCEN constellation source metadata, validated URL builders, and `parse_celestrak_gp_response`. `CelestrakGpSourceEntry::{protocol,host,root_url}` and `NavcenSourceEntry::{protocol,host,root_url}` describe the sources. `CelestrakGpQuery::{Group,CatalogNumber,InternationalDesignator,Name,Special}`, `CelestrakGpSpecial::{Gpz,GpzPlus,Decaying}`, and `CelestrakGpFormat::{Tle,ThreeLine,TwoLine,Xml,Kvn,Json,JsonPretty,Csv}` describe every documented request. `CelestrakGpResponse::{records,rejected}` holds accepted and rejected source positions. `CelestrakGpRecord::{record_index,line_number,raw,object_name,payload}` and `CelestrakGpPayload::{Tle,Omm}` preserve each native record; `CelestrakTleRecord::{elements,line1,line2,checksum_warnings}` preserves parsed fields, source lines, and checksum findings. `CelestrakGpRejectedRecord::{record_index,line_number,reason,raw}`, `CelestrakGpRejectionReason::{Tle,Omm,Structural}`, and `CelestrakGpStructuralError::{UnexpectedContent,IncompleteRecord,InvalidTleStructure,InvalidElementSet}` retain every rejection. `CelestrakGpRecord::{to_element_set,to_omm}` performs explicit conversion, with failures represented by `CelestrakGpRecordError::{Tle,Omm}`.
- Add `celestrak_gp_source_entry`, `celestrak_gp_url`, `celestrak_constellation_url`, `navcen_source_entry`, and `navcen_constellation_url`; add the exact wire-value helpers `CelestrakGpSpecial::as_str` and `CelestrakGpFormat::as_str`.
- Add `Omm::from_tle`, deriving exact 10^-8-day epochs, the fixed launch-year pivot, and only the fields a TLE states; add the public `celestrak_group` constellation-to-source mapping.
- Add `OmmRecordSpan::{index,byte_start,byte_end,line}` and parser-owned source spans for multi-record OMM input.
- Add explicit `encode_kvn_lenient` and `encode_xml_lenient` OMM writers and `Omm::with_ccsds_header` for records sourced from TLE or GP table formats.
- Add `FitOmmHeader::{creation_date,originator}` and `FitConfig::omm_header` so callers producing a fitted OMM can supply its actual CCSDS creation date and originator.

### Changed

- **Breaking.** `RtkArcEpochSolution` gains `released_holds`, with new `ReleasedRtkHold` and `RtkHoldReleaseReason` types. Incompatible carrier wavelengths release the constellation's holds visibly instead of silently shifting integers; that constellation remains float-only while its reference differs from the original arc reference. A new unheld reference is reported separately. Missing gauge columns now return `UpdateError::MissingAmbiguityColumn` instead of silently swapping references without transporting information.
- **Breaking validation change.** Non-default UKF options on an EKF filter, and non-default loose/tight EKF options on a UKF filter, now return `FusionError::InvalidInput` instead of being silently ignored. Configure the selected filter's options only.
- **Breaking.** `RejectionReason` gains `NonFinitePseudorange` and `NonPositivePseudorange`; `SolutionValidationError` gains `DegenerateGeometryGdop`; `AraimError` gains `UnsupportedConstellation`; and `RtkArcEpochSolution` gains `elevation_masked_satellite_ids` and `reference_satellite_ids`.
- **Breaking.** `RtkStaticArcSolution` gains `elevation_mask_converged`; a capped static rover-mask iteration returns the last internally consistent completed solve and reports `false` instead of leaving non-convergence implicit.
- **Breaking.** `RtkArcEpochSolution` gains `elevation_mask_converged`; sequential screening also reports a capped iteration with the last completed solve and its own rejection records.
- **Breaking.** `RaimError` gains `UnsupportedNoncentrality`; protection-level calculations report the noncentrality limit of 1e12 distinctly from numerical failure. Noncentral log-CDFs now handle every positive binary64 x, including subnormals, within their documented domain.
- **Breaking.** `RaimError` gains `UnsupportedDof` and `NumericalProtectionLevel`; protection-level noncentral-CDF calculations support at most 100,000 residual degrees of freedom, and a probability or bias-bracket failure is distinct from singular geometry.
- **Breaking:** `RaimFdeStatus` gains `Untested`, and successful zero-redundancy solves now return it instead of `CannotExclude`; exhaustive matches must handle the new variant.
- **Breaking:** `protection_levels` and `protection_levels_with_weights` now return Brown snapshot-RAIM fault protection levels and require positive redundancy. The former `K * sigma * DOP` quantity remains available as `fault_free_accuracy_bounds`.
- **Breaking:** `EkfCorrectionReport` gains `joint_innovation_gate`; joint-gate statistic, degrees of freedom, threshold, probability, and verdict move from overloaded per-row fields into `JointInnovationGateReport`.
- **Breaking.** Default OMM KVN and XML writers require the CCSDS 502.0-B-3 mandatory header (`CCSDS_OMM_VERS`, `CREATION_DATE`, `ORIGINATOR`), metadata (`OBJECT_NAME`, `OBJECT_ID`, `CENTER_NAME`, `REF_FRAME`, `TIME_SYSTEM`, `MEAN_ELEMENT_THEORY`), and mean-element fields (`EPOCH`, one of `SEMI_MAJOR_AXIS`/`MEAN_MOTION`, `ECCENTRICITY`, `INCLINATION`, `RA_OF_ASC_NODE`, `ARG_OF_PERICENTER`, `MEAN_ANOMALY`). They additionally require `MEAN_MOTION` for SGP/SGP4 records (including `SGP/SGP4` and `SDP4`), `BSTAR` for SGP4/SDP4, `MEAN_MOTION_DOT` and `MEAN_MOTION_DDOT` for SGP/PPT3, and `BTERM` and `AGOM` for SGP4-XP. Explicit lenient writers preserve the former partial-message behavior; GP JSON writing remains header-optional.
- **Breaking.** `OmmArray` includes the public `spans` field. `OmmError` adds `MalformedDocument { format, message, byte_offset }` and `MissingOneOf`.
- **Breaking.** OMM readers return `MissingOneOf` instead of `MissingField("SEMI_MAJOR_AXIS or MEAN_MOTION")` when neither orbital-size keyword is present.
- **Breaking.** `TleFitError` adds `OmmHeader`. `DataCatalogError` adds `InvalidCelestrakGpSelector { selector, value }`, `EmptyCelestrakGpResponse`, `CelestrakGpDataNotFound`, `CelestrakGpNotModified { query, last_successful_download }`, `CelestrakGpHtmlResponse`, and `InvalidCelestrakGpResponse { reason, line, column }`.
- **Breaking.** Malformed whole XML, JSON, and CSV documents now return `OmmError::MalformedDocument` with the parser's byte position instead of flattening the failure into `OmmError::Field`.
- **Breaking.** `TleElements::to_element_set` and `Satellite::from_tle` refuse negative, non-finite, and `>= 1000` epoch days; finite days in `[0, 1000)` still roll across year boundaries, including day 0. This narrows the former permissive epoch-day domain.
- RTK sequential reference changes now retain exact held integers and re-express search offsets relative to the current reference. Previously, original-reference offsets could shift a transported integer during rounding or cause a missing-wavelength error for the old reference. Caller-supplied scale maps remain arc-reference-relative and are not modified; the original reference can appear in per-epoch `fixed_ids` and final-state hold maps after transport.
- Newly fixed RTK constraints now enter the carried information before a reference change releases them. Previously, a change to an unheld reference immediately after fixing could discard those constraints before any float update incorporated them. Retained holds still enter the ordinary next update once.
- Ionosphere-free preparation now includes each reference carrier's narrow-lane wavelength and zero offset in its returned scale maps; previously those entries were omitted. Static target-only search diagnostics and all original scale entries retain their existing values.
- The combined wide-lane/ionosphere-free RTK arc driver now supports multiple constellations through per-system references; previously it returned `UnsupportedMultiGnss`. Existing single-system defaults are unchanged.
- PPP RAIM CDF-domain failures now retain their invalid-threshold or invalid-degree-of-freedom classification instead of being reported as `NumericalProtectionLevel`; protection-level numerical failures remain distinct from unsupported noncentrality.
- SPP Doppler placement, used-satellite geometry evaluation, and stacked static positioning now ignore invalid pseudorange rows consistently with position selection, including when a valid observation of the same satellite is present. Previously, the order of a valid/invalid pair could discard a velocity row or fail static positioning; invalid rows remain reported with their typed rejection reasons.
- Chi-square quantiles now retain subnormal input probabilities through exponent-separated lower-tail series and logarithmic tail inversion. Previously, forming a subnormal gamma product or rounding a survival probability before inversion could substantially bias the returned quantile.
- Chi-square lower-tail series now iterate to a rounded fixed point rather than stopping after four iterations, removing the discontinuity near the series boundary. Inverse complementary-error evaluation near one uses an exact complementary target and direct error-function residual rather than subtracting normal-tail probabilities.
- Gamma normalization now combines exponent limbs before an underflowing exponential, avoiding NaN from multiplying an underflowed leading factor by an overflowing correction at very large finite arguments.
- Noncentral chi-square log-CDF lower-tail quadrature now scales its radial range to the conditional radius. Previously, very large noncentrality could concentrate probability between the fixed nodes and bias a finite log-CDF; the scaled range resolves that mass without changing the supported domain or node count.
- Noncentral chi-square quadrature above 16,384 perpendicular degrees of freedom now uses 128 rather than 64 panels, resolving the narrow angular endpoint density within the documented discretization bound. The maximum per-CDF cost is 2,048 nodes and the maximum protection-level cost is 249,856 nodes; lower degrees of freedom retain 1,024 nodes per CDF.
- Noncentral chi-square upper-tail Poisson mixtures now accumulate log probabilities and bound the omitted Poisson mass relative to the returned tail. Previously, individually underflowed weighted terms could erase a representable subnormal log-CDF; the logarithmic sum preserves it, while a Chernoff bound certifies tails that round to zero.
- Tight EKF updates now honor the joint innovation gate using the same raw-covariance statistic, chi-square threshold and report as plain EKF updates; previously the option was silently ignored. Tight UKF and loose updates retain the shared UKF/EKF gate implementations. Joint probabilities are validated in every configuration and must be finite and strictly between zero and one; per-row and joint gates are mutually exclusive.
- Rejected loose updates now preserve carried tight covariance cross-terms as well as the navigation state and covariance; previously the cross-terms were cleared even when the update coasted.
- Loose EKF and UKF updates now coast rather than return `FusionError::InvalidInput` when IGG III removes every row with an innovation gate enabled. State and both covariances remain unchanged, all input rows are reported as rejected, and per-row gate diagnostics count upstream removals. Joint diagnostics are absent because no nonempty block was tested; no threshold is invented.
- Chi-square inverse tails now retain the low limb of the large-shape gamma normalization constant and compensated rational Stirling corrections. Previously, its rounded scale could make the upper fraction and complemented lower series choose different adjacent endpoints at the probability boundary, violating monotonicity; both now retain the same upper-endpoint definition.
- Chi-square quantile searches now converge in ordinary arithmetic before compensated residual corrections and the adjacent-endpoint decision. Cached half-integer normalizations and two-limb tail recurrences retain the same root definition and accuracy while reducing per-epoch integrity cost; previously extended arithmetic ran throughout bracketing and convergence.
- Noncentral upper-tail quadrature now refines only nodes that can affect the normal positive sum, bounding omitted mass by epsilon/16. The logarithmic pass still retains underflowing tails; previously every representable node used both evaluation forms. Poisson mixtures reuse each central-tail evaluation.
- Chi-square inversion now uses one compensated gamma-tail equation across probability regimes, including degrees of freedom 31–63 and subnormal probabilities. Previously, rounded gamma normalization and differing series paths could exceed eight ulps or decrease across adjacent input probabilities.
- SPP rejection records now use satellite, rejection-reason rank, and pseudorange bits as their canonical order in both direct and FDE solves. Previously, repeated invalid observations of one satellite retained input order.
- Noncentral chi-square normal upper tails now use compensated positive sums and radial gamma normalization; logarithmic accumulation remains available for underflowing terms. Previously, logarithm/exponential round trips and radial-density cancellation lost relative accuracy in very small upper tails.
- A carried `FilterState` with a `fixed_m` entry but no matching `fixed_cycles` entry is now refused with `UpdateError::InvalidInput { field: "state.fixed_cycles", kind: Missing }`; previously, a held integer could be inferred by rounding its metre value.
- SPP reports non-finite and non-positive pseudoranges as typed rejections; `fde_spp` removes them before fault exclusion, so they do not consume its exclusion budget, and sorts the returned solution's `rejected_sats`. RTKLIB skips exactly zero in `rescode` but lets NaN, infinity, and negative values enter the residual; the library deliberately applies the stricter pre-rejection to all four classes. Duplicate validation now counts only valid observations in every SPP entry point.
- Clarify that RTKLIB demo5 computes but does not enforce the `valsol` chi-square rejection used by `raim_fde_design`.
- ARAIM fault hypotheses now always use the exact ADD v3.0 Eq. (2) probability partition, apply section 4.6 stopping at every fault order, apply Eq. (16) consolidation to the sum of same-constellation satellite-fault modes, and retain unit probability only for the nominal all-in-view PL term. Unobservable selected modes are charged once under Eq. (18), rather than also remaining in the Eq. (15) residual mass.
- Explicit-satellite DOP applies the horizon and configured elevation masks before weighting, matching RTKLIB `dops`.
- PPP elevation cutoffs now use the RTKLIB `ecef2pos`/`satazel` frame and the same direct radian comparison as RTK masking, without an absolute epsilon envelope.
- RTK arc elevation masking keeps the fixed-base screen in preprocessing, screens at the filter's predicted rover state, and screens again at the updated state until both satellite and reference sets stabilize or the iteration bound is reached. Static batches iterate their solved rover estimate with a finite iteration bound. A surviving configured or carried reference is retained; when it is unavailable, reselection follows RTKLIB `ddres`: the first valid satellite is eligible even when slipped, later slipped candidates are skipped, and exact equal elevations select the last candidate in ascending satellite order, without a tolerance band. Per-epoch solutions report the rover-masked satellite identifiers. RTKLIB's kinematic-without-dynamics mode instead evaluates the mask after a full single-point reseed; an RTK arc epoch does not carry the corrections needed to reproduce that reseed.
- RTK reference changes transport the carried ambiguity gauge instead of accumulating independent pins on both references. Physical double differences retain their information and covariance. Held integers are re-expressed by exact integer differences when the new reference is already held; otherwise the constellation's holds are released. This applies to masked and ordinary reference changes.
- `visible_at_elevation_mask` converts both degree arguments to radians before its inclusive comparison. Values that collapse to the same binary64 radian, such as `14.999999999999998` and `15.0`, are now treated as equal and visible.
- Antimeridian DOP coverage is checked against RTKLIB `dops` output rather than against this library's DOP implementation.
- Single-clock DOP rejects normalized elimination pivots at or below `64 * f64::EPSILON`, so algebraically rank-deficient geometry reports `Singular` while well-conditioned result bits remain unchanged.
- `visible_mask` and `access_counts` are deprecated in favor of their checked `try_` forms. The deprecated functions no longer panic and preserve their legacy non-finite-threshold and ragged-grid return values.
- Strict OMM writers accept the historical parsed `CCSDS_OMM_VERS = 1.0` as well as 2.0 and 3.0; an empty mandatory text keyword is `MissingField`, while surrounding whitespace or unwritable text is rejected as unwritable.
- Fitted OMMs retain the previous default `CCSDS_OMM_VERS = 2.0`; serializable fitted records take caller-supplied creation date and originator through `FitConfig::omm_header`.
- SBAS constellation records now use CelesTrak's dedicated `sbas` group instead of the combined `gnss` group.
- `allowed_hosts()` includes NAVCEN's `www.navcen.uscg.gov` host.

### Fixed

- Compute PPP protection levels from per-satellite fault slopes and the noncentral chi-square detectable bias, reject zero-redundancy levels, apply residual-test inverse-sigma weights, and use the reference's one-sided missed-detection convention instead of reporting the former two-sided `K * sigma * DOP` accuracy quantity as a fault-mode level.
- Derive PPP RAIM protection levels and detection statistics from one complete float-solver design, including every clock, atmospheric, ionosphere and ambiguity state, so they use the same weights, threshold and degrees of freedom.
- Evaluate noncentral chi-square tails with a folded normal for one degree of freedom, a direct-tail Poisson mixture through noncentrality 100, and radial-conditioning quadrature above 100. Each branch evaluates the smaller tail before taking a logarithm or `log1p`, avoiding Bessel overflow, Poisson underflow and `1 - p` cancellation across the supported thresholds and missed-detection probabilities.
- Apply the published Yang-Song-Xu IGG III taper monotonically and remove zero-weight measurement rows at and above `k1`, instead of retaining them with a fixed `1e4` variance multiplier.
- Evaluate Yang prediction adaptation separately for the position and velocity observation groups and apply the largest group factor, avoiding a mixed-unit trace statistic.
- Report a successful but untestable PPP solve as `Untested` rather than `CannotExclude`, which is reserved for a detected fault.
- Evaluate chi-square tails with complementary incomplete-gamma functions, an unconstrained convergent series or continued fraction, and floating-point bisection termination; extreme tails and million-degree central quantiles now retain their representable precision.
- Evaluate inverse-normal tails through the supplied complementary-error-function tail without forming `1 - p`; the correctly rounded `p = 0.01` frozen value is retained and one-degree chi-square survival quantiles keep a few-unit-in-the-last-place bound in integrity tails. `erfc_inv` now accepts every representable input in `(0, 2)` rather than losing inputs below one ulp at unity.
- Refuse overflowing RAIM clock-state counts and compute residual-diagnostic redundancy with saturating checked conversions.
- Reject non-finite receiver positions and configured PDOP values, while classifying overflow from finite residual squares as non-convergence.
- Require positive post-exclusion redundancy for the actual receiver state dimension in multi-clock FDE, and report no worst satellite when all weighted residuals are zero.
- Enumerate monitored ARAIM combinations involving constellation faults and include their remaining probability in the stopping test.
- Reduce ARAIM integrity budgets for unmonitored mass instead of returning infinite protection levels solely because that mass exceeds `P_THRES`.
- Count only observable ARAIM hypotheses in false-alert threshold allocation.
- Accept horizontal-only RNP allocations with zero vertical PHMI and PFA, and require `P_THRES < PHMI`.
- Form the exact ADD Eq. (2) probability partition for every ISM, rather than switching models only when marginal priors sum above one.
- Reject negative Baarda w-test noncentrality and nonpositive elevations on the default ARAIM sigma path.
- PPP RAIM derives snapshot state counts and atmospheric design columns from every state estimated by the float solver, including both horizontal troposphere gradients, runs the global test when one degree of freedom remains, and refuses only the subsequent FDE exclusion instead of attempting an underdetermined reduced solve.
- PPP RAIM validates residual/geometry correspondence before its redundancy return, uses checked integer conversion for reported redundancy, and reports no most-likely satellite when every standardized statistic is zero.
- EKF and UKF innovation gates coast when every measurement row is rejected even when `min_rows` is zero, instead of constructing an invalid empty correction or panicking in the UKF covariance path.
- Loose-coupled robust updates gate against the raw innovation covariance before IGG III measurement-noise inflation, instead of allowing the inflation to make a raw outlier pass the configured sigma gate.
- Yang prediction adaptation uses the raw innovation covariance for both its outlier guard and trace statistic, so enabling IGG III measurement reweighting no longer changes the adaptation verdict.
- Single-clock DOP normalizes finite weights before forming and inverting the normal matrix, then restores their common scale in the cofactor, so a uniform weight scale produces the exact inverse-square-root DOP scaling without determinant underflow or overflow.
- Refuse repeated satellite tokens in residual RAIM input instead of counting duplicate observations as independent rows.
- Report and skip non-finite and non-positive SPP pseudoranges while solving the remaining epoch. This matches RTKLIB for exactly zero and is deliberately stricter for NaN, infinity, and negative values, which RTKLIB passes into the residual.
- Static positioning now reports invalid pseudoranges as typed per-observation rejections and continues when enough observations remain, instead of returning the whole-epoch `EpochInput` error.
- Compare RTK elevation masks directly in radians using the RTKLIB `ecef2pos`/`satazel` frame, without an empirical equality envelope; exact-boundary results can differ by the last bit across platform libm implementations.
- Retain both normal tails when evaluating noncentral chi-square log-CDFs near one, so the CDF remains monotone in the noncentrality instead of losing a tail when `Phi` rounds to one.
- Evaluate the one-degree-of-freedom chi-square lower-tail inverse directly from its inverse-erf series, avoiding cancellation from forming `1 - p` for probabilities down to the binary64 range.
- Restrict the small-quantile power series by its argument and remainder; larger degrees of freedom use gamma-tail inversion without overflowing gamma factors. Inverse survival probabilities above one half use the complementary lower tail, and the smallest positive probability is accepted for one degree of freedom. Gamma scaling uses compensated logarithms to preserve high-degree quantile accuracy.
- Evaluate `erfc_inv` near one with the inverse-erf series in the exactly formed argument `1-y`, preserving relative accuracy instead of cancelling the central normal tail.

## [3.0.6] - 2026-10-30

### Added

- Add `Sp3::to_sp3_string_with_accuracy_rounding(Conservative)` for callers who explicitly accept conservative rounding of retained accuracy standard deviations. The detailed report returns maximum absolute changes in SI units for the three position axes, three velocity axes, clock, and clock rate. The existing strict writer and record-only rounding API keep their previous behavior. The facade re-exports the policy, report, and writer through `sidereon::ephemeris`.
- Merge products now select a shared `%f` accuracy base only when every retained code can be restated exactly under it. When no common basis preserves all codes, the selected output base remains and the strict writer reports the unrepresentable code; the explicit conservative writer can convert finite known deviations and reports the change.
- Align the distributed CLI and MCP server version with the 3.0.6 core and facade release.

## [3.0.5] - 2026-10-30

### Added

- Opt-in `Sp3::to_sp3_string_with_rounding()` rounds a copy of record values to SP3 column precision and reports the largest absolute change in each of eight SI fields. The existing writer remains strict; neither writer rounds headers or epochs or accepts missing-value sentinel collisions.

### Fixed

- Merging or clock-aligning products whose input records are on the SP3 column grid returns record values on that grid, including arithmetic residuals and finer averages. Interpolation caches use the same canonical values, so subsequent writing and parsing preserve the derived product. Inputs with finer record precision retain that precision. Unrepresentable derived values, such as overflow, remain explicit writer errors.
- Normalize quaternions with large finite components without overflowing their norm.
- Enforce the documented open `(0, 1)` probability domain for estimation NIS confidence and CA-CFAR false-alarm inputs, including rejection of positive and negative zero.

## [3.0.4] - 2026-10-18

### Fixed

- Reject RINEX 2 observation and cycle-slip epochs before an observation-type declaration takes effect, including empty epochs written with version 3 record layout.

## [3.0.3] - 2026-10-12

### Fixed

- Restore complemented LNAV hand-over data before extracting time of week and subframe ID from a full subframe; standalone 30-bit hand-over words retain their existing contract.
- Use caller-supplied surface meteorology in the optional PPP auto-init SPP troposphere correction, including validation when that correction is enabled.
- Emit one terminal sourcetable event when an NTRIP response ends with an unterminated `ENDSOURCETABLE` line, and keep repeated finish calls empty.

## [3.0.2] - 2026-10-05

### Fixed

- Portable scalar ULP comparisons reject NaN operands, including identical or
  adjacent NaN payloads. Finite-value comparisons and numerical algorithms are
  unchanged.

### Changed

- Align the core and facade versions with the 3.0.2 companion package fixes
  while preserving existing public APIs.

## [3.0.1] - 2026-10-04

### Changed

- Align the engine and facade versions with the 3.0.1 companion package
  fixes, consumer migration documentation and additional public API
  regression coverage. The engine's numerical algorithms are unchanged.

## [3.0.0] - 2026-10-04

### Added

- `astro::time::ExactEpochQuery` retains an exact epoch and computed binary-second offsets without rounding an absolute query to `f64`. `ExactEpoch::query` starts from a decimal epoch label; `ExactEpoch::from_binary_j2000_seconds` starts from the exact binary value supplied by the caller. Binary-offset arithmetic remains distinct from the shortest-decimal semantics of `ExactEpoch::checked_add_seconds` and `checked_sub_seconds`.
- `ExactSolveInputs`, `solve_with_exact_epoch` and `solve_with_exact_epoch_and_policy` accept an exact receive epoch. `solve_spp_from_rinex_obs_exact` and `solve_spp_from_rinex_obs_exact_with_policy` preserve parsed observation labels through receive-time and transmit-time queries; existing scalar entry points remain available.
- `Sp3::record_accuracy_codes` preserves signed P/V accuracy exponents, blanks, zero and too-large sentinels together with their source bases. `Sp3::record_accuracy` exposes typed SI standard deviations and variances. Merges retain component-specific source accuracy; writers re-encode differing bases only when the original uncertainty is exactly representable.
- `PreciseEphemerisAccuracySample`, `Sp3::precise_ephemeris_accuracy_samples` and the sample/interpolant `from_samples_with_accuracy` constructors carry explicit accuracy without changing existing sample constructors. Mapped precise artifacts retain this metadata in version 2; version 1 remains readable with accuracy unknown.
- Parsed, cached and mapped precise sources expose `position_at_epoch_query`, retaining exact query ordering and local offsets at coverage boundaries, interpolation nodes and clock arcs.

- `astro::time::ExactEpoch` (also exported from `sidereon`): an epoch held as whole seconds since J2000 plus whole attoseconds, the role RTKLIB's `gtime_t` plays, so the interval between two labels is exact before it is rounded. `ExactEpoch::new(seconds, attoseconds)` builds one on the attosecond grid, `ExactEpoch::J2000` is 2000-01-01 12:00:00, `ATTOSECONDS_PER_SECOND` is 10^18, and `whole_seconds`, `attoseconds` and `sub_attosecond` return its parts. `ExactEpoch::from_civil` reads the second as the shortest decimal that reads back to the given `f64` and keeps every digit: a second stated to at most eighteen fractional digits is on the attosecond grid, and the digits below it, which only a second below 0.1 written with more digits carries, are held exactly as the remainder `sub_attosecond` returns. It refuses only a date that does not exist (a month outside 1 through 12 or a day outside the month), a non-finite second and an epoch whose whole seconds do not fit an `i64`; every year is proleptic Gregorian. `seconds_since`, `j2000_seconds` and `split_julian_date` each round once, to the nearest `f64`.
- `Antex::diagnostics` returns every record the ANTEX reader skipped as a typed `Skip`, with its one-based line and `SkipReason`, in file order. The reader built these and kept only their count, so a caller could learn that a record was skipped but not which one or why. `Antex::skipped_records` is now the length of that list. `sidereon_core::antex` re-exports `Diagnostics`, `Skip`, `SkipReason`, `RecordRef` and `FieldError`. Two `Antex` values compare equal only when their skips are equal too; they compared the count before.

- `ClockRecord::second_text` returns a RINEX clock record's seconds field exactly as the source states it, trimmed, with every digit the `f64` second of `civil_epoch` cannot hold. A record read from text keeps it, including after its values are edited or it is inserted into a product read from text; a record built with `ClockRecord::new` or held in a product built from typed instants has none.
- `ExactEpoch::from_j2000_seconds`, `checked_add_seconds` and `checked_sub_seconds` convert finite second offsets as shortest decimals and retain the attosecond and sub-attosecond parts. The SPP source trait adds `try_position_clock_group_delay_selected_at_exact_epoch`; its default adapts existing sources through J2000 `f64` seconds, while the broadcast source evaluates GPS, Galileo, QZSS, BeiDou and NavIC records from the exact epoch's whole seconds and fractional second, and uses exact elapsed seconds for GLONASS and SBAS. Sources that retain the default method still query their existing J2000 `f64` interface. This avoids rounding the absolute transmission epoch to the J2000 `f64` grid before forming broadcast state offsets.

### Changed

- **Breaking.** Exact SP3 validation compares the requested start with the line-1 civil start on the 10 ns epoch grid, and checks the line-2 GPS seconds-of-week and MJD fraction at their wire precision. It no longer compares starts after collapsing them to J2000 `f64` seconds, which could hide a one-tick mismatch. `ExactSp3ValidationError::DeclaredStartMismatch` now carries the requested tick and the declared tick when parseable. Merge tolerance refusals use `Error::Sp3MergeTolerance(MergeToleranceError)`, preserving the tolerance field and supplied value. Merge target intervals and computed default output intervals must be positive 10 ns ticks strictly below 100000 s; an invalid explicit interval reports `target_epoch_interval_s`, while an unwritable computed interval reports the computed epoch interval field. Merges preserve the inputs' cadence and refuse an oversized grid instead of densifying it.
- **Breaking.** `quality::fde` and `fde_spp` choose each exclusion by RTKLIB demo5 `raim_fde`'s leave-one-out rule (`pntpos.c`) instead of removing `raim`'s `worst_sat`, the satellite with the largest weighted residual. Each satellite of the flagged solution is left out in turn, in RTKLIB's satellite-number order, and the rest re-solved; a re-solve that fails or uses fewer than five satellites (`FDE_MIN_CANDIDATE_SATELLITES`) is skipped, and the one whose unweighted post-fit residual RMS is smallest is excluded, provided it does not exceed 100 m (`FdeOptions::max_exclusion_rms_m`, default `DEFAULT_FDE_MAX_EXCLUSION_RMS_M`); equal RMS values go to the later satellite. A fault on a satellite the geometry leans on spreads onto the other residuals: with +5000 m on a satellite whose redundancy number is 0.17, the largest residual was on a healthy satellite, and the former rule with a budget of three removed three healthy satellites and ended `FaultUnresolved` with the fault still in (statistic 34083); the new rule removes the faulted satellite and recovers the fault-free position. The RMS sums the squares in RTKLIB's satellite-number order, as `raim_fde` does. When the full-set solve itself fails the way demo5's `estpos` does (a solve that does not settle or hits singular geometry, or a solution refused as rank deficient, over the PDOP ceiling, implausibly placed or with an implausible residual RMS) and at least six observations were supplied (`FDE_MIN_OBSERVATIONS`), which is when demo5 `pntpos` calls `raim_fde`, the same search runs over every observed satellite; `fde` requires the solve error to implement the new `FdeSolveFailure` trait, which `FdeSppError` does, and returns `FdeError::Solve` for input errors or when no candidate cures the failure. `FdeOptions::max_iterations` is replaced by `max_exclusions`, default 1, RTKLIB's single exclusion; a larger budget repeats detection and the leave-one-out search on the remaining set. `FdeOptions` and `FdeSppOptions` implement `Default`. `FdeResult` gains `raim`, the accepted solution's detection test. `FdeError` takes the solution type, `FdeError<S, E>`, and `FaultUnresolved` carries a boxed `FdeUnresolved` with the last solution, the exclusions made, its detection test and an `FdeUnresolvedReason` (`ExclusionBudgetExhausted` or `NoAdmissibleExclusion`), both `#[non_exhaustive]`, where it carried only the statistic. `raim_fde_design` applies the same rule through the same code: its selection statistic is the unweighted post-fit RMS rather than the reduced weighted RMS, ties go to the later row, `RangeFdeOptions` gains `max_exclusion_rms_m`, and its default `max_exclusions` is 1 rather than unbounded. demo5 has `valsol`'s chi-square rejection commented out, so its `pntpos` reaches `raim_fde` only when `estpos` fails; `fde` is an explicit fault-detection API and also runs the chi-square test, with the exact `1 - p_fa` quantile (demo5's `chisqr` table rounds it, repeats values past 60 degrees of freedom and ends at 100). In the regenerated pinned-reference oracle run, all 609 cases passed: 5,712 leave-one-out candidate admissibility/RMS comparisons and 607 exclusion comparisons (87 with no exclusion); two cases were detection-silent. All endpoint certificates passed.
- **Breaking.** RAIM tests residuals against the variances the solve weighted them by. `ReceiverSolution` gains `pseudorange_variances_m2`, the RTKLIB `rescode` variance of each used satellite, and `weights`, the weight each carried in the reported solve (the inverse variance, times the final Huber factor on the robust path). `RaimWeights` gains `Solution`, the new default of `RaimOptions`: the statistic is `sum (r / sigma)^2`, as `valsol` forms it, where the default was unit weights (sigma = 1 m). `RaimInput` gains `variances_m2`; `RaimSolution` gains the required `raim_variances_m2` and the provided `raim_clock_count`, and `raim_for_solution` takes the solution's clock count for the degrees of freedom, so QZSS or SBAS ranges on the GPS clock no longer count as clock parameters. `QualityError` gains `MissingVariances` and `InvalidVariance`; variances are validated only under `RaimWeights::Solution`, the mode that reads them. The `normalized_residuals` and `worst_sat` documentation no longer calls them standardized: they are weighted residuals, not divided by each residual's redundancy.
- **Breaking.** The robust (Huber) reweighting default outer-solve cap increases from 5 to 100 (`DEFAULT_ROBUST_MAX_OUTER`). The cap remains a safeguard; settling requires a combined position-and-clock parameter step below `outer_tol_m` with the same satellite selection. Reweighting now detects a repeated state only when the selection, MAD scale and effective weights repeat and position plus receiver clocks return within tolerance with non-shrinking parameter motion. It reports `Status::OuterOscillation` in that case; the result remains unconverged. The static solver applies the same cycle check. The reference-host full-state settling run completed all 120 ESBC and 120 WTZR epochs, with no unsettled result (maximum 14 solves per epoch); the solve-count histograms are ESBC `{2:17, 3:84, 7:2, 9:3, 10:14}` and WTZR `{2:20, 3:82, 9:2, 10:7, 11:1, 12:2, 13:5, 14:1}`. The static ESBC check settled 30 epochs in six solves. These pins record the measured full-state implementation; no per-epoch cause is inferred from the aggregate histograms.
- `dgnss::solve_position` places base-station satellite states with the same exact transmit-time queries as the rover solve, retaining source selection, placement clocks, group delays and state-aware relativity. Base corrections no longer round the absolute transmit epoch to binary64 before querying an exact-capable source. Both sides omit the single-frequency group delay for ionosphere-free code. The standalone scalar pseudorange-correction entry points remain available with their existing source interface.

- **Breaking.** A day fraction built from civil fields is the `f64` nearest to the exact value the fields state, rounded once, with the second read as the shortest decimal that reads back to it. `split_julian_date`, `Instant::from_utc_civil`, the SP3 reader's epochs, the RINEX clock reader's epochs and `civil_to_clock_instant`, the RTK RINEX arc epochs (`jd_whole`, `jd_fraction`) and the reduced-orbit calendar epochs summed `hour * 3600 + minute * 60 + second` in `f64` and divided by 86400, rounding twice, so an epoch with a fractional second could land one unit in the last place of the fraction (up to about 1e-11 s) from its label; it is now within half a unit (under 5e-12 s). An epoch with a whole second is unchanged there, since the sum was exact. `day_of_year` and the calendar Julian date the TCG, TDB and TCB calendar conversions to UTC start from added the rounded day fraction to the day number, rounding again; they now round the whole value once, which also moves some whole-second epochs. Against the exact-rational reference `tests/fixtures/time/day_fraction_exact.json` (Python `Fraction`, generated by `fixtures-generators/generate_day_fraction_exact.py`), 1858 of its 4500 labels move by one unit in the last place, every one with a fractional second. A UTC `23:59:60.x` SP3 label is now held as the RINEX clock reader holds one, on the next day's boundary with the negative fraction `(x - 1) / 86400` rounded once; carried past the boundary on its own day's grid it could round onto the next day's `00:00:00.x` (23:59:60.67959836 did), and the writer restates it as the label. The RINEX clock writer still restates an instant the 2.x reader built and a product rebuilt from the GPS seconds `series_rows` exported before 3.0.0, by rebuilding the 2.x split. Paths that reproduce a reference reader bit for bit keep that reference's arithmetic: `j2000_seconds` and `second_of_day` add the fractional second to the whole clock seconds in one `f64` addition, as RTKLIB `epoch2time` and `time2gpst` hold an epoch; the pass and SGP4 epoch split follows Skyfield 1.54 `Timescale._utc`; OMM epoch days follow python-sgp4 2.22; `TimeScales::from_utc` follows Skyfield; the SP3 interpolation node axis and node offsets follow gnssanalysis and RTKLIB `pephpos`/`timediff`.
- **Breaking.** RINEX clock interpolation (`clock_s`, `clock_s_at_gps_seconds`, `clock_s_at_instant`) orders and measures each interval exactly and rounds it once. It took the difference of two rounded split Julian dates, so two records 30 s apart were not exactly 30 s apart. Each sample is now taken at the civil tag or GPS seconds it was built from, and a query at its civil tag, its GPS seconds or, for an instant, the tag with at most ten fractional second digits whose reading it is, or else the GPS seconds whose GPST instant it is; any other split is taken at the exact time its two parts hold. Samples and queries are ordered by those same exact times, so a sample held off the midnight boundary, such as `(2461306.0, 0.25)`, sorts by its time, and a query between a sample's rounded split and its tag is bracketed by the samples around the tag. Interpolated biases between whole-second records can move in the last place.
- **Breaking.** RTK arc epochs carry an exact epoch for the intervals between them. `RtkArcEpoch` and `RtkDualFrequencyArcEpoch` gain `prediction_epoch: Option<ExactEpoch>`, and `RtkDualFrequencyArcEpoch`, `rtk::DualCycleSlipEpoch` and `carrier_phase::ArcEpoch` gain `gap_epoch: Option<ExactEpoch>`. When both epochs of a prediction delta carry one, the delta is their exact difference rounded once; when both epochs of a data-gap test carry one, the test compares their exact difference with the threshold, read as the shortest decimal that reads back to it (a 0.3 s threshold is three tenths, so a 0.3 s gap does not exceed it). `None` keeps the seconds coordinate as before; struct literals must name the new fields. The RINEX RTK arc builders fill them, and their `gap_time_s` and `prediction_time_s` are now the time RTKLIB `epoch2time` holds for the epoch as one J2000 double (the whole clock seconds plus the fractional second in one addition) rather than a sum of the two rounded parts of the split, which missed the label by one unit in the last place for 8,395 whole-second epochs on 1999-12-31 and 2000-01-01, where the J2000 seconds are small, and for many epochs with a fractional second. Those J2000 seconds are also the receive time at which the builders evaluate the ephemeris and place each satellite at its transmit time, so those positions move for such epochs. Labels a tenth of a second apart are now 0.1 s apart; their J2000 doubles near 8e8 s differ by a multiple of 2^-23 s.
- **Breaking.** PPP, observation-QC, bias and reduced-orbit intervals are exact. `precise_positioning::DualFrequencyEpoch`, `FloatCycleSlipEpoch` and `CycleSlipFlagEpoch` gain `gap_epoch: Option<ExactEpoch>`, `SatelliteCycleSlipState` gains `previous_epoch`, and `update_geometry_free` takes the epoch's `Option<ExactEpoch>` after its seconds; ordering and data-gap tests between two epochs that both carry one compare their exact difference with the threshold read as the decimal it states, and the observation QC fills them from each epoch's label. The observation-QC and RINEX QC intervals (span, data gaps, epoch order, clock-jump rates, the dominant interval) are the exact difference of the two labels rounded once, not the difference of their J2000 doubles. Bias validity windows and slope intervals compare the query exactly with each record's epoch: a split Julian date query stands for the label it is the reading of (at most ten fractional second digits), otherwise for the exact time its parts hold, and a nanosecond query for its count. The reduced-orbit fit and evaluation take each interval as the exact TT difference of the two labels (the label difference for TAI, TT, GPST, Galileo, BeiDou and QZSS labels; plus the change in TAI - UTC for UTC and GLONASST labels; the change in the label's offset to TT, formed in seconds, for TCG, TDB and TCB labels), rounded once, and order samples by it exactly; the difference of two rounded TT splits made whole-second samples miss whole seconds by up to about 1e-11 s. Fitted and evaluated reduced orbits can move in the last places.
- An SP3 epoch that a 2.x reader built from an epoch line with a fractional second, one unit in the last place of the fraction from the split the reader builds now, is written as that line instead of being refused: the writer recognizes the 2.x reading, as the clock writer recognizes 2.x GPS-seconds exports. Reading the line back gives the correctly rounded split.
- **Breaking.** Every RTCM encoder refusal is `Error::RtcmEncode(Box<RtcmEncodeError>)`, where it was `Error::InvalidInput` text. `RtcmEncodeError` (`#[non_exhaustive]`) names the cause and carries the message number, the field and the value: `FieldOutOfRange` (with the width and the `RtcmFieldEncoding`), `NegativeZeroWithValue`, `NegativeZeroMask`, `MessageNumber` and `FieldPresence` (with the `RtcmRecordKind` held), `NonLatin1Character`, `SatelliteIdOutOfRange`, the SSR list refusals (`SsrSatelliteIdOutOfRange`, `SsrRecordsNotCarried`, `SsrCombinedRecordCounts`, `SsrCombinedSatelliteMismatch`, `SsrHighRateClockTerms`, `SsrSatelliteCount`), `MsmMask` (an `MsmMaskProblem`), `MsmOptional` (an `MsmOptionalField` and `MsmOptionalProblem`), `TrailingZeroBits`, `StrictDeparture` (the `RtcmDeparture` refused under the strict policy), the three unsupported-body refusals, `FrameBodyTooLong` and `FrameReservedOutOfRange`. The text of each refusal is unchanged, and the `Error` text keeps its `invalid input:` prefix.
- **Breaking.** The RTCM ephemeris `satellite` accessors and `to_broadcast_record` conversions refuse with `Error::RtcmConversion(Box<RtcmConversionError>)` (`#[non_exhaustive]`), where they returned `Error::Parse` or `Error::InvalidInput` text: `SatelliteIdOutOfRange` and `InvalidSatellite` (with the message number, the field and the value), `SbasPrnOutsideWindow`, `NoLnavRecord` (a 1019 DF009 value naming an SBAS satellite), `WeekMismatch`, `TimeNotRepresentable`, `GalileoWeekOverflow`, `SisaSpare`, `SisaNoPrediction` (NAPA), `UraOutOfRange`, `UraNoPrediction` and `FitInterval` (the `LnavRecordError`). The text of each refusal is unchanged apart from the `invalid input:` prefix the `Error` text now carries for the satellite refusals, which were `parse error:`.
- **Breaking.** A DTED tile that `DtedTerrain` cannot read, or a lookup in one that fails other than on a null posting, is `Error::TerrainTile { lat_index, lon_index, error }` with the `DtedTileError`, and a tile whose stated origin differs from the cell its file name gives is `Error::TerrainTileOrigin` with both; each was `Error::Parse` text. A lookup in a memory-mapped terrain store tile that falls outside the tile or past its postings is the same `Error::TerrainTile` with `DtedTileError::Outside`, `NegativePostingIndex` or `PostingIndexOutOfBounds`, where it was `Error::Parse` text. The terrain store builders report a DTED input they cannot read as `TerrainStoreError::Tile { path, error }` instead of `Parse` text, and `TerrainStoreError` is `#[non_exhaustive]`. `DtedTileError` is `Eq`: its `Outside` coordinates compare bit for bit.

- **Breaking.** `PreciseInterpolantStoreError` is `#[non_exhaustive]` and names the framing and bounds failures of a precise-interpolant store by cause: `BadMagic { found }`, `HeaderTruncated { available }` (fewer than the 64 header bytes), `Truncated { declared, available }`, `TrailingBytes { declared, available }` and `RangeOutOfBounds { region, sat, offset, len, available }` (an index or payload region past the end of a store of the declared length). Each was `Parse { reason }` text, which callers could tell apart only by matching substrings. Opening now checks the magic, the version and the declared total length before the checksum, so a short store is `Truncated` with both lengths on the verified path too, where it was reported as a `Checksum` mismatch. A clock node or clock arc record the index places past the end of the store is refused as `RangeOutOfBounds` on the attested path, which does not hash the payloads; an arc record there was sliced unchecked and could panic. An offset or length that does not fit the target's address width is refused rather than truncated onto a smaller value on 32-bit targets.

- **Breaking.** The IONEX slant-delay query carries its time scale: `ionex_slant_delay`, `ionex_slant_delay_with_policy` and `IonexSelection::slant_delay` take an `epoch: Instant` where they took `epoch_j2000_s: i64`, `select_ionex` and `select_ionex_over_range` take `Instant`s where they took J2000 seconds and choose the product by the request's exact UTC instant (a GPST request of 00:00:10 is 23:59:52 UTC on the day before, in 2017 to 2026), refusing one with no UTC reading as the new `SelectionError::IonexEpoch`, and `IonexSlantRequest` has an `epoch: Instant` field (and `IonexSlantRequest::new` parameter) in place of `epoch_j2000_s`. The query is carried onto UTC exactly, as the map epochs are, before it meets them, and a fraction of a second is kept: a query on a whole UTC second evaluates bit for bit as before, and one between seconds blends the maps at its own instant. RTKLIB `readionex` reads the UT map epochs with `epoch2time` and no `utc2gpst` and `iontec` compares them with a GPST time, so RTKLIB applies each map 18 s (in 2017) before the instant it states; this evaluator applies it at that instant, and a GPST query now differs from RTKLIB's value by the TEC change over those seconds. A query inside an inserted leap second, before 1972 in a GNSS scale, or in TCG, TDB or TCB is refused as `Error::IonexEpoch` with its cause. The observable media corrections and the scenario ionosphere term query at the GPST receive time to the nanosecond; they rounded it to a whole second before.
- **Breaking.** `TecSamplesError::EpochNotRepresentable` carries an `IonexEpochError` (new, `#[non_exhaustive]`) naming why a map epoch has no exact whole UTC second: `NotWholeSecond`, `FractionalUtcSecond`, `NoExactUtcOffset`, `InsertedLeapSecond`, `BeforeIntegerLeapSeconds` or `OutOfRange`, each with the epoch's scale. The IONEX writer's epoch refusals are the new `Error::IonexEpoch(IonexEpochError)` instead of `Error::InvalidInput` text; a whole second whose civil year does not fit the `I6` field is `IonexEpochError::YearOutOfField`.
- RTCM SSR SBAS messages 1252..1257 (orbit, clock, code bias, combined orbit and clock, URA, high-rate clock) and the GLONASS and SBAS phase-bias messages 1266 and 1269 decode and encode byte for byte, where they were kept undecoded. An SBAS orbit record holds the 9-bit t0 modulo (DF468) in `iode` and the 24-bit IOD CRC (DF469) in the new `SsrOrbitRecord::iod_crc`. Every RTCM SSR message 1057..1270 and every IGS SSR subtype is checked against BNC 2.13.7's SSR decoder bit for bit, on frames BNC's encoder wrote over every field's range, on the RTKLIB-encoded 4076 frames and on a real IGS RTCM SSR stream (`tests/rtcm_ssr_bnc_oracle.rs`, generator `fixtures-generators/bnc_ssr_oracle`), and the GPS, GLONASS, Galileo and SBAS messages against RTKLIB `decode_ssr1`..`decode_ssr6`. RTKLIB demo5 reads the native QZSS satellite count as 4 bits and a 24-bit BeiDou IOD CRC; the header carries the 6-bit DF387 count and the record the 8-bit BeiDou IOD, as BNC reads them.
- RTCM 1013 (system parameters, `SystemParameters` with `MessageAnnouncement`s) and 1029 (Unicode text, `TextMessage`) decode and encode byte for byte, where they were kept undecoded. The 1029 text is the DF139 count of UTF-8 code units, kept as bytes (`text()` reads them as UTF-8), with the DF138 character count kept apart; RTKLIB `decode_type1029` reads the character count as a byte count and cuts a multi-byte text short. Checked against pyrtcm's layouts, real 1013 frames, and RTKLIB's 1029 text for ASCII and multi-byte strings.
- The RTCM network RTK and coordinate transformation messages decode and encode byte for byte, where they were kept undecoded: 1014 (`NetworkAuxiliaryStation`), 1015-1017 and 1037-1039 (`NetworkCorrectionDifferences`), 1021/1022 (`HelmertTransformation`, `RotationPoint`), 1023/1024 (`ResidualGrid`, `GridResidual`), 1025-1027 (`Projection`, `ProjectionParameters`), 1030/1031 (`NetworkResiduals`), 1032 (`PhysicalReferenceStation`) and 1034/1035 (`FkpGradients`). Header record counts are kept as transmitted, with the strict and lenient reading of a short body that the legacy observations have (`RtcmDeparture::RecordsShort`). RTKLIB decodes none of these; they are checked field for field against frames laid out by pyrtcm 1.2.0's message definitions over every field's whole range (`tests/rtcm_network_pyrtcm.rs`, generator `fixtures-generators/pyrtcm_layouts`).
- IGS SSR (RTCM 4076, IGS SSR v1.00) decodes and encodes byte for byte: the satellite messages of every system (subtypes 21..27 GPS, 41..47 GLONASS, 61..67 Galileo, 81..87 QZSS, 101..107 BeiDou, 121..127 SBAS) into `SsrMessage`, with its IGS SSR version in the new `igs_ssr_version` field and `igs_ssr_subtype()`, and the VTEC message (subtype 201) into the new `SsrVtecMessage` (`SsrVtecLayer`), which also decodes RTCM 1264. A 4076 subtype outside these is kept as `Message::Unsupported`. The IGS layout is read as the format states it: a 20-bit GPS time of week, a six-bit satellite ID and an eight-bit GNSS IOD for every system, the CRS indicator after the solution ID. For Galileo the IOD is the eight least significant bits of IODnav; `SsrOrbitRecord::iode` holds exactly those eight transmitted bits. Checked against RTKLIB `decode_ssr1`..`decode_ssr7` bit for bit on 4076 frames of all 42 satellite subtypes that RTKLIB's encoder wrote from a real IGS RTCM SSR stream (3,176 values); RTKLIB reads no SBAS phase bias (126) and no VTEC.
- `SsrCorrectionStore` ingests IGS SSR corrections under the new `SsrSource::IgsSsr` (with `SsrSource::is_rtcm`, true for RTCM SSR and IGS SSR, which share the RTCM SSR update, age and discontinuity rules) and `SsrNavigationMessage::IgsSsr`. An IGS SSR Galileo correction names the I/NAV record whose IODnav has the eight low bits it carries, an IODnav of 256 or more included; RTKLIB `satpos_ssr` compares the eight bits with the whole IODnav and matches no such record. IGS SSR satellite IDs follow the IDF011 table (0 is satellite 64 for GPS, GLONASS and BeiDou; SBAS `n` is PRN `119 + n`), and code and phase biases map their signal identifiers by the IGS SSR table (`igs_ssr_signal`), in which GPS 9 and Galileo 11 and 12, which RTKLIB's RTCM tables assign, are reserved.

- RTCM 1041 (NavIC ephemeris) decodes into `NavicEphemeris` and encodes back byte for byte, with `satellite()`, `health()` (the L5 flag in bit 1, the S flag in bit 0, as RTKLIB stores it) and `to_broadcast_record(full_week)`, which builds the GPST NavIC LNAV record a RINEX NavIC record reads as. RTCM 1230 (GLONASS code-phase biases) decodes into `GlonassCodePhaseBiases` (`signal_mask()`, `biases_m()`, `GLONASS_CODE_PHASE_BIAS_INVALID`), one optional bias per FDMA signal in mask order. A 1230 whose mask has no bit set is read as a complete message with no bias; RTKLIB `decode_type1230` refuses it as short. Checked against RTKLIB bit for bit: every ephemeris value `decode_type1041` stores from 1041 frames RTKLIB's encoder wrote from real NavIC records of DLR's combined broadcast file, and the alignment flag and biases `decode_type1230` stores from real 1230 frames of seven rtk2go receivers.
- RTCM legacy RTK observation messages 1001..1004 (GPS) and 1009..1012 (GLONASS) decode into `LegacyObservations` (`LegacySatellite`, `LegacyL1`, `LegacyL2`, with `LEGACY_PHASE_RANGE_INVALID` and `LEGACY_PSEUDORANGE_DIFFERENCE_INVALID`) and encode back byte for byte, where they were kept undecoded. The header's satellite count is kept as transmitted; a body that ends before the records it counts is refused under `RtcmPolicy::Strict` and read up to its last complete record under `RtcmPolicy::Lenient`, as RTKLIB reads it, reported as the new `RtcmDeparture::RecordsShort`. Checked against RTKLIB `decode_rtcm3` bit for bit (pseudoranges, phases with RTKLIB's rollover, CNR, LLI) on real 1004 and 1012 from three rtk2go receivers and RTKLIB's `testglo.rtcm3`, and on RTKLIB-encoded 1001..1004 and 1009..1012; RTKLIB reads only the header of 1001, 1003, 1009 and 1011, whose fields are checked against the 1004 or 1012 of the same epoch (real 1001, 1003 and 1009 included).
- RTCM MSM1, MSM2, MSM3, MSM5 and MSM6 of every constellation (1071..1137, last digit 1..7) decode into `MsmMessage` and encode back byte for byte, where they were kept undecoded as `Message::Unsupported`. `MsmKind` names all seven types, with `number`, `from_number` and the field predicates (`carries_rough_range_ms`, `carries_phase_range_rate`, `carries_pseudorange`, `carries_phase_range`, `carries_cnr`, `is_extended_resolution`). Checked against RTKLIB `decode_rtcm3` bit for bit on real rtk2go streams (MSM3, MSM4, MSM5 and MSM6 of GPS, GLONASS, Galileo, SBAS, QZSS, BeiDou and NavIC) and on RTKLIB-encoded MSM1..MSM4; RTKLIB reads only the header of MSM1, MSM2 and MSM3, whose fields are checked against the MSM4 of the same epoch (`tests/rtcm_family_rtklib_oracle.rs`, generator `fixtures-generators/rtklib_rtcm_oracle`).
- **Breaking.** `SsrOrbitRecord` gains `iod_crc`, the DF469 IOD CRC of an RTCM SSR SBAS orbit record and `None` for every other record; the encoder refuses one held for a message that does not carry it, or missing for one that does.
- **Breaking.** `SsrMessage` gains `igs_ssr_version`, `None` for an RTCM SSR message. `SsrKind::Vtec`, which no message held, is removed; VTEC messages are `Message::SsrVtec`. `Message` has a variant for each newly decoded family (`SystemParameters`, `Text`, `LegacyObservations`, `NavicEphemeris`, `GlonassCodePhaseBiases`, `SsrVtec`, `NetworkAuxiliaryStation`, `NetworkCorrectionDifferences`, `HelmertTransformation`, `ResidualGrid`, `Projection`, `NetworkResiduals`, `PhysicalReferenceStation`, `FkpGradients`), which a match over it without a wildcard arm names. `SsrSource` gains `IgsSsr` and `SsrNavigationMessage` gains `IgsSsr`.
- **Breaking.** `MsmSatellite::rough_range_ms` and `MsmSignal::fine_pseudorange`, `fine_phase_range`, `lock_time_indicator`, `half_cycle_ambiguity` and `cnr` are `Option`s, `None` exactly where the message's MSM type does not carry the field (MSM1..MSM3 carry no whole-millisecond rough range, MSM2 no pseudorange, MSM1 no phase, lock time or half-cycle indicator, MSM1..MSM3 no CNR). The encoder refuses by name a carried field held as `None` and a field the type does not carry held as `Some`. `minimum_lock_time_ms` reads DF402 for MSM2..MSM5 and DF407 for MSM6 and MSM7 and gives `None` for MSM1; `LockTimeTracker::observe` gives no cell for an MSM1 message. `spp_inputs_from_rtcm_msm` reads MSM5 pseudoranges at the DF400 scale and MSM6 ones at the DF405 scale, and takes none from MSM1, MSM2 or MSM3, whose ranges are known only modulo one millisecond, as RTKLIB `decode_msm0` stores none; an MSM3 cell no longer stands in for the MSM4 cell of the same signal.
- **Breaking.** SPP, the static solve, DGNSS and every solve seeded from SPP weight each pseudorange by the inverse of the variance RTKLIB `rescode` forms with the `prcopt_default` options, in place of `sin^2(el) / sigma0^2`: the ephemeris variance of the satellite's state, the code bias variance `0.3^2` m² of a single-frequency code (none for the ionosphere-free code), the ionosphere variance, the troposphere variance and the `varerr` code error `EFACT^2 * 300^2 * (0.003^2 + 0.003^2 / sin(el))` with `el` no lower than 5 degrees (`EFACT` 1.5 for GLONASS and NavIC, 3 for SBAS, 1 otherwise; nine times that for the ionosphere-free code). The ionosphere variance is `(0.5 * delay)^2` for a broadcast model, RTKLIB `sbsioncorr`'s variance for an augmentation grid, `5^2 * (f_L1 / f)^4` m² with the ionosphere uncorrected on a single-frequency code and none on the ionosphere-free code; the troposphere variance is `(0.3 / (sin(el) + 0.1))^2` with the troposphere corrected and `3^2` m² without. `SIGMA0_M` is removed; the new constants `CODE_PHASE_ERROR_RATIO`, `PHASE_ERROR_BASE_M`, `PHASE_ERROR_ELEVATION_M`, `ERROR_MODEL_MIN_ELEVATION_RAD`, `CODE_BIAS_ERROR_M`, `UNCORRECTED_IONOSPHERE_ERROR_M`, `BROADCAST_IONOSPHERE_ERROR_FACTOR`, `UNCORRECTED_TROPOSPHERE_ERROR_M` and `TROPOSPHERE_MODEL_ERROR_M` state the model. The independent RTKLIB `pntpos` fixture covers 2,400 solves from four initial positions across five ESBC/WTZR correction configurations and records satellite states, model rows, final least-squares inputs, receiver solutions and covariance.
- **Breaking.** `EphemerisSource` gains `ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s)`, the satellite position and clock variance RTKLIB `satposs` returns, `0.0` by default. A `BroadcastEphemeris` returns `var_uraeph` of the selected record's accuracy (the Galileo SISA through `sisa_index`, any other system's URA through `uraindex`, a blank accuracy read as 0), 25 m² for GLONASS and the URA variance of an SBAS record, and `BroadcastStore::ephemeris_variance_m2` gives it directly. An SSR-corrected source returns `var_urassr` of the satellite's SSR URA (`0.15^2` m² without one) and the broadcast variance for a broadcast fallback state. An SBAS-corrected source returns the variance of the fast correction it applies as `sbsfastcorr` states it, the UDRE variance plus `degfcorr(ai) t^2 / 2` with the message type 7 degradation indicator, which the correction store now keeps, the broadcast variance where it applies no fast correction, and for the GEO without a fast correction, whose message type 9 state it reads as a broadcast state, `var_uraeph` of that message's URA index, as RTKLIB `seph2pos` states it. SP3 and precise-interpolant sources use retained record accuracy at the satellite-state epoch, with orbit and clock extrapolation growth. Missing accuracy keeps the existing zero-variance default; too-large or unrepresentable accuracy does not silently become zero.
- `SbasIonoGrid::slant_variance_m2(receiver, elevation, azimuth, frequency, t)` gives the variance of `slant_delay_m` as RTKLIB `sbsioncorr` states it: each covering grid point's GIVE variance times `9e-8 |t - t0|`, its age in seconds, interpolated with the delay's weights and mapped by the square of the obliquity factor, scaled to the carrier.
- **Breaking.** `SbasIgp` gains `t0_j2000_s`, the epoch of the message that gave the point its delay, as RTKLIB `decode_sbstype26` keeps it; the store fills it at ingestion. `SbasGeoState` gains `ura_index`, the message type 9 URA index, which RTKLIB keeps as the GEO ephemeris `sva`.
- **Breaking.** The SPP DOP (`ReceiverSolution::dop`, `system_tdops`) is the geometry's alone, every line of sight at unit weight, as RTKLIB `dops` forms it; it was weighted by `sin^2(el)`. The static solve's `GeometryQuality::gdop` is likewise the unit-weight GDOP of its stacked design; it was the square root of the covariance trace. `ReceiverSolution::position_covariance` and the static covariance are `(H^T W H)^-1` with the variance weights, in square metres, as RTKLIB `estpos` forms `Q`.
- **Breaking.** The SPP, static and DGNSS troposphere is RTKLIB `tropmodel` by default, as `pntpos` applies it with `TROPOPT_SAAS`: the Saastamoinen hydrostatic and wet zenith delays from the standard atmosphere at the receiver height (clamped to be non-negative) with 70 per cent relative humidity (`RTKLIB_TROPOSPHERE_RELATIVE_HUMIDITY`), each mapped by `1 / cos(z)`, zero outside `[-100, 1e4]` m of height or at or below the horizon, with the `(0.3 / (sin(el) + 0.1))^2` m² variance `tropcorr` states. No specification prescribes an SPP troposphere model, so the reference implementation's is the default. `SolveInputs`, `StaticSolveOptions` and `RinexSppOptions` gain `troposphere_model`, a new `TroposphereModel`: `Rtklib` (the default) or `SaastamoinenNiell`, the Saastamoinen zenith delays of the solve's `SurfaceMet` mapped by the Niell functions, which was the only model before. `RinexSppOptions::with_troposphere_model` sets it. The surface meteorology is read, and validated, only by `SaastamoinenNiell`. Every troposphere-corrected SPP, static and DGNSS position moves (0.37 m on the ESBC first epoch).
- **Breaking.** QZSS pseudoranges take the GPS receiver clock by default. IS-QZSS-PNT defines QZSS system time as aligned with GPS time, so a GPS and QZSS solve estimates one clock where it estimated a GPS clock and a QZSS clock. `SolveInputs`, `StaticSolveOptions` and `RinexSppOptions` gain `qzss_clock`, a new `QzssClock`: `Gps` (the default) or `Separate`, which solves QZSS on a clock of its own as RTKLIB demo5 `pntpos` does when built with `QZSDT`. `RinexSppOptions::with_qzss_clock` sets it, and `StaticSolveOptions::from_solve_inputs` copies it. ARAIM puts a QZSS row on the GPS clock when the solution carries no QZSS clock.
- **Breaking.** SPP and the static solve select, mask and weight the satellites at the current iterate, as RTKLIB `estpos` re-runs `rescode` at every iteration, instead of once at the initial guess for the whole solve. Each pass selects at the current iterate. A pass whose selection is new runs the trust-region solve over it; that pass cannot end the solve. A pass whose selection is the one the last pass used takes the step RTKLIB takes, `(H^T W H)^-1 H^T W v` over the design `[-e, 1]` with that iterate's own weights and residuals; the solve ends with the first such step whose norm, over the position, the GPS clock and the inter-system biases as `estpos` measures it, is below 1e-4 m (`SELECTION_STEP_TOL_M`), and keeps the step, so the position is a fixed point of the RTKLIB iteration. Each trust-region solve and each step counts as one pass; a solve that has not ended after 10 passes (`MAX_SELECTION_PASSES`, RTKLIB's `MAXITR`) fails with the new `SppError::SelectionUnsettled` or `StaticSolveError::SelectionUnsettled`, as when a satellite moves back across the mask with each solve. `estpos` counts its iterations the same way but can end on any iteration; a pass here that changed the selection cannot. A singular step fails with `Singular`, and `TooFewSatellites` is returned when the selection at any iterate keeps fewer satellites than parameters, as `estpos` stops there. A satellite whose line of sight leaves the augmentation ionosphere grid at a state a trust-region solve evaluates, a finite-difference probe included, ends that pass at the last iterate the solve accepted; the next pass selects there and, when the selection is the same, takes RTKLIB's step, which evaluates no probe, so the satellite is rejected with `SbasIonoUncovered` only where an iterate leaves the grid, as `rescode` rejects it, where the solve failed with `EphemerisLost` before. A receiver at the geocentre sees every satellite at the zenith, as RTKLIB `satazel` places it where the `ecef2pos` height is at or below `-RE_WGS84`, which it is only at the geocentre itself, so a cold start from an all-zero initial guess keeps every satellite with an ephemeris on its first pass and applies the mask from the next. Before, the mask and weights of the geocentre, evaluated in a frame with no meaning there, held for the whole solve, so a cold solve kept satellites below the mask at its solution, and the coarse search, which prefers the candidate with the most satellites, picked that solve: on the ESBC first epoch it landed 0.88 m from the warm-start solution. The cold solve and the coarse search now land on the warm-start solution, with its 9 satellites, within 5e-9 m; the first pass from zero keeps all 12 with an ephemeris. On the ESBC and WTZR 120-epoch fixtures from the geocentre, the header position and 800 km east and west of it, the used satellites equal RTKLIB `pntpos`'s in all 1440 cases, the selection made at RTKLIB's own position and clock equals RTKLIB's in all of them, and the positions lie within 1.39 m of RTKLIB's (the elevation-weight and troposphere models differ) and within 2e-8 m of one another. The SPP measurement model (`sat_model`) takes no broadcast ionosphere delay for a receiver more than 1 km below the ellipsoid or a satellite at or below its horizon (RTKLIB `ionmodel`; the Galileo NeQuick-G delay takes the same cut-off, which demo5 has no counterpart for) and no augmentation-grid delay more than 100 m below it or at or below the horizon (RTKLIB `sbsioncorr`). The same model feeds the tightly coupled rows (`fusion::tight`) and the scenario simulator (`scenario`), which change with it at such states. The reported `used_sats`, `rejected_sats` and weights are those of the last selection, taken at the reported position when the selection there is the same; the residuals, DOP, covariance and geometry diagnostics (rank, singular values, condition number) are evaluated for them at the reported position, the diagnostics from the weighted design `sqrt(W) [-e, 1]` RTKLIB steps with, where they were taken from the finite-difference Jacobian of the last solve; the static solve takes its diagnostics the same way and keeps its covariance from the finite-difference design of its model. The robust reweighting starts from the settled solve and re-selects at each iterate. `Status` gains `SelectionSettled`, the status of a solve that ended with a step below the tolerance (or a robust solve whose position and selection settled), and `OuterBudgetExhausted`, a robust solve whose budget ran out first; `metadata.status` and `metadata.converged` describe how the whole solve ended, not its last trust-region solve. The coarse search takes a seed whose solve converged or whose robust reweighting spent its budget (the reweighting starts only from a converged settled solve, and every seed shares the robust configuration). `validate_receiver_solution` checks the residual RMS of every solution, where it checked only converged ones. `SolutionMetadata::iterations` and `StaticSolutionMetadata::iterations` count the trust-region iterations of every solve plus one per least-squares step. Every solve whose initial guess was not already its solution moves: the SPP goldens by 1e-5 m (weights at the solution, not the initial guess), the ESBC coarse-search golden by 0.88 m, and the geocentre-started Go-fixture static golden by 1.6 mm, with its covariance and base weights at the solution.
- The PPP auto-init SPP seed (`precise_positioning::auto_init`) passes each GLONASS observation's FDMA channel from the float epoch to the solve, where it passed none.
- **Breaking.** `tle::encode` spells B\* and the second mean-motion derivative as python-sgp4's `export_tle` does whenever that spelling holds the value: the five significant digits of `value * 10`, correctly rounded with ties to even. The digits were rounded twice, through `|value| / 10^e`, which differed on values near a tie: 3.21675e-9 is now `" 32168-8"`, where it was `" 32167-8"`. A zero B\* is written `" 00000+0"` and a negative-zero B\* `"-00000+0"`, where both were `-0` exponents, and a second derivative at exponent zero takes `-0`, where it took `+0`, as `export_tle` writes them. Below 1e-10, where `export_tle` needs a two-digit exponent, the digits at exponent -9 are rounded correctly from the exact value: 2.5e-14 is now `" 00003-9"`, where it was `" 00002-9"`. A negative value whose digits there round to zero is written as negative zero, and a negative-zero first derivative as `-.00000000`; both were written as positive zero. `Omm::to_element_set` and `Satellite::from_omm` quantize with the same digits, and keep negative zero in B\* and the second derivative, which became positive zero.
- **Breaking.** The positioning models place each pseudorange's transmission epoch as RTKLIB `satposs` places it, `t_tx = (t_rx - P / c) - dts`, with `dts` the satellite clock read at `t_rx - P / c`, and range the state there as RTKLIB `geodist` does: the satellite position in the transmission-epoch frame, not rotated, the Euclidean range plus the first-order Sagnac term `ω (x_s y_r - y_s x_r) / c`, and the line of sight, elevation and azimuth of the unrotated vector. SPP, the static solve, the DGNSS base corrections and rover solve (`dgnss::solve_position` places each rover satellite from the rover's raw pseudorange, as RTKLIB `rtkpos` calls `satposs` with the rover's own observations, and forms the residual from the corrected one, whose base receiver clock would otherwise move every rover satellite by that clock's worth of its motion), the tightly coupled code, carrier-phase and range-rate rows, the PPP float, fixed and kinematic rows, and the RTK arc builders (`build_rinex_rtk_arc`, `build_dual_frequency_rinex_rtk_arc`, each receiver from its own pseudoranges, as RTKLIB `rtkpos` calls `satposs` per receiver) all do, and the SSR bias checks at the transmission time use that epoch. The RTK arc builders previously took `t_rx` less the pseudorange over `c` rounded to whole microseconds, with no satellite clock; they now skip a satellite for an epoch where the source has no clock for it or the pseudorange is not a positive distance, as RTKLIB places none there. New API: `EphemerisSource::try_transmit_epoch_clock_s` and `ObservableEphemerisSource::try_observable_transmit_epoch_clock_s`, the clock that places the epoch, read at one epoch from the record selected at another, which default to the source's clock and which `BroadcastEphemeris` answers with its clock polynomial alone (RTKLIB `eph2clk`, `geph2clk`; also `BroadcastEphemeris::transmit_epoch_clock_s`) and the SSR- and SBAS-corrected sources with that of the broadcast store they correct, as `satposs` reads `ephclk` whatever the ephemeris option; the SPP-assembly, UT1-tracking, scenario and fusion wrappers forward it (the transcript under its own tag). `observables` gains `pseudorange_clock_epoch_j2000_s`, `pseudorange_transmit_epoch_from_clock_j2000_s`, `pseudorange_transmit_epoch_j2000_s`, `pseudorange_transmit_geometry` and `pseudorange_transmit_satellite_state`. `RangeRecipe` gains `RtklibSatpossPseudorange`, now its default and the range stage of `EstimationRecipe::spp`, `ppp` and `canonical_ppp`, whose Sagnac stage and the `SagnacRecipe` default become `RtklibFirstOrderScalar`; the canonical SPP recipe iterates its geometric light time from the reception epoch less the state's receiver clock. A PPP observation whose code is zero or negative is left out before the solve and listed in the new `unplaced_observations` of `FloatSolution`, `FixedSolution`, `KinematicUpdateSummary` and `KinematicEpochSolution` as an `UnplacedObservation` with the reason `UnplacedObservationReason::CodeNotPositive`: RTKLIB reads a zero pseudorange as none and places no satellite for it, and a negative code places the satellite at no meaningful epoch. The PPP rows place from the observation's code, the ionosphere-free combination where they solve one, where RTKLIB places from the first frequency's raw code; the two epochs differ by the combination's ionosphere term over c, about 1e-7 s, which moves the range by at most about 0.1 mm. The tightly coupled range-rate rows add the rate of the first-order Sagnac term the code rows' ranges carry, from the placed satellite position and velocity and the receiver position and velocity. `spp::solve_with_doppler_velocity` reads each Doppler satellite at the transmission epoch of its pseudorange, the state the position solve used, with the same Sagnac rate term, whose receiver-velocity part enters the design row, as RTKLIB `estvel` forms its rows from the `satposs` states; a Doppler satellite without a pseudorange has no row. `spp::solve_doppler_velocity` and `velocity::solve`, which have no pseudoranges, keep the geometric light-time prediction at the reception epoch. The Sagnac rate term follows `geodist`: RTKLIB `resdop` adds the same magnitude with the opposite sign, which is not the rate of the range its code rows use. The RTK arc preprocessing masks by the elevation at the base of each satellite placed from the base's own pseudorange, as RTKLIB `selsat` masks by the base elevation, where it had used the shared reception-epoch positions. Solutions move by the receiver clock times each satellite's range rate: nothing measurable on a steered receiver (ZIM2, about 10 ns), and decimetres of range on the ESBC epoch, whose receiver clock is 0.48 ms.
- The placement reads the satellite clock and state from the broadcast record selected at the reception epoch and evaluates it at the transmission epoch, as RTKLIB `satposs` selects by the observation time (`seleph(teph, ...)`). Across the midpoint between two records' reference times, a signal received after the midpoint and sent before it previously took the earlier record; it now takes the record of the reception epoch. The selection epoch is an explicit argument: `EphemerisSource::try_position_clock_group_delay_selected_at_j2000_s`, `ObservableEphemerisSource::try_observable_state_group_delay_selected_at_j2000_s` and `ObservableEphemerisSource::velocity_selected_at_j2000_s` read the record selected at a second epoch, and default to the one-epoch reads for a source with no record choice (SP3, fixed states). `BroadcastEphemeris::transmit_epoch_clock_s` takes the selection epoch. `BroadcastEphemeris`, the SSR- and SBAS-corrected sources (with `SsrCorrectedEphemeris::corrected_state_with_group_delay_checked_selected`), and the SPP-assembly, UT1-tracking, scenario and fusion wrappers answer them, the scenario transcript under its own tags. `IssueAwareBroadcast` gains `state_group_delay_by_iode_selected_at`, `velocity_by_iode_selected_at` and `broadcast_velocity_selected_at`, defaulting to the unselected reads. `observables::pseudorange_transmit_velocity_m_s` gives the velocity of the record selected at the reception epoch at the transmission epoch, which the PPP rows use.
- **Breaking.** `SatelliteTestStatistic` gains `code_testable` and `phase_testable`, `false` for a row with no redundancy to test; its `code` or `phase` is then `0.0`, and `statistic` is the larger of the testable components.
- **Breaking.** Forward prediction (`predict`, `predict_with_media`, `predict_batch*`, `predict_ranges*`, `transmit_time_satellite_state`, `predict_transmit_geometry`, `transmit_epoch_j2000_s`) keeps the geometric light-time solution, for which no pseudorange exists, and no longer rounds the transmission epoch to whole microseconds: it is `t_rx - tau`, every bit of the flight time kept. The rounding moved the satellite by up to 0.5 µs of its motion, 2 mm, and the range by up to 0.4 mm. `transmit_offset_us` stays as the flight time rounded to whole microseconds, for display.

- **Breaking.** `RinexClock` keeps the text it reads as its authority: every header line with its exact label and payload, and every body line in order, including blank lines, `AR`, `AS`, `CR`, `DR` and `MS` records, continuation lines, and in a lossy read the lines that do not read as a record. `to_rinex_string` restates an unedited product byte for byte, line terminators included, where it previously wrote a three-line header, dropped every other header record and every non-`AS` record, and wrote a `GLO` time system as `UTC`. The public fields become read-only views derived from those lines: `series()`, `skipped_records()`, `diagnostics()` and `time_scale()`, which returns `Option<TimeScale>`. `version()`, `layout()`, `satellite_system()`, `time_system()`, `time_system_status()`, `header_records()`, `records()`, `record_count()`, `source_line()` and `notices()` expose the typed header fields, every data record with how it was read, and non-fatal findings. Product equality compares the retained text and records, so a product rebuilt from series rows no longer equals the parsed product it came from; compare `series()` for that.
- **Breaking.** `ClockPoint` retains all declared clock values, including uncertainty, rate and acceleration fields, and no longer implements `Copy`. Records are read at the columns of the file's declared version (the 80-column layout before 3.04, the 85-column layout from 3.04), then at the other version's columns, then as whitespace-separated values; header records likewise, with every Table A15 record typed, including `SOLN STA NAME / NUM` coordinates and `SYS / # / OBS TYPES` descriptors at each version's columns. A 3.04 bias sigma is read after one blank (columns 66-84, where the IGS combination example puts it and RTKLIB reads it) or two (Table A16). `AR`, `CR`, `DR` and `MS` records are read into typed values, so the strict parser now refuses one with an unreadable epoch, bias or sigma, or a blank name, which it previously skipped without reading; the lossy parser keeps such lines with a diagnostic. A value present beyond a record's declared count, such as the bias sigma every `AS` record of EMR0OPSRAP carries while declaring one value, is kept as a surplus value instead of refusing the record; a parent line with more than two values or a continuation line with more than four is still refused. Record epochs keep every digit the seconds field states instead of rounding to the microsecond, so a seven-digit second is no longer carried into the next minute and records less than a microsecond apart stay distinct. Records repeated for one name and epoch, including the two `AR` records RINEX clock section 4 uses for a discontinuity, all remain; the satellite series keeps the last in file order. `BadField` messages no longer name the `AS` record type, since they now report fields of every record type.
- **Breaking.** `TIME SYSTEM ID` reads `GPS`, `GLO`, `GAL`, `QZS`, `BDS` (and `BDT`), `IRN`, `UTC` and `TAI`. `GLO` is UTC in every version, as RINEX clock 3.00, RINEX 3.05 section 4.1.2 and RTKLIB read it, so a `23:59:60` label on a leap-second day is an epoch; a product built in GLONASS system time is refused as `UnsupportedTimeScale`. A file without the record takes the 3.00 default (`GLO` for a pure GLONASS file, `GAL` for a pure Galileo file, otherwise `GPS`), with a notice, and a 3.04 file, which requires the record, is also reported. An `IRN` file and a lossy read of an unrecognised label keep civil epochs without an instant instead of assuming GPS time. `set_time_system`, `set_record_values`, `insert_record` and `remove_record` edit a product after validating the whole change: an edit the writer would refuse, including one that would drop a record's surplus values, changes nothing. Edits update the derived views record by record, so appending records one at a time takes linear time; `retain_records` and `edit_records` apply many removals or value edits with one rebuild, and a refused edit in a batch changes nothing. `ClockRecord::new` and `RinexClock::from_clock_points` build records and products with every declared value.
- RINEX clock writing preserves every numeric value with exact readback in 19-column fields, including signed zero and supported wider-exponent spellings, and refuses by name a value it cannot emit without loss. An epoch is written only as a seconds field that states it exactly: an edited record restates its source seconds text, and an instant is written as its microsecond text only when it is, bit for bit, the split the reader, the GPS-seconds constructor (from the correctly rounded double of the GPS seconds the text states, which `series_rows` exports for a record read from that text and which GPS seconds written as decimal text read to, so products built from either are written) or the whole-J2000-second constructor builds from that text. Any other instant, such as one 0.1 microsecond off the grid or an epoch stepped by adding day fractions, is refused rather than rounded; `to_rinex_string_with_policy` with a `ClockWritePolicy` allowing `nearest_microsecond_epochs` writes it at the nearest microsecond and reports each as a `ClockWriteDeparture` with the record, name, epoch and text written. An instant on a noon day boundary is written on its civil day rather than half a day off, and a UTC instant just before midnight is written as `23:59:60` only on a day that ends with a leap second. A 3.04 record written by this crate places the bias sigma after one blank unless the product's own lines use two. A product built from rows is written with a header stating its version, satellite system, `TIME SYSTEM ID` at the `3X,A3` columns and data types; QZSS and BeiDou time scales are written as 3.04. GPS seconds outside the civil years 1 through 9999 are refused as `InvalidInput` instead of panicking, QZSST samples project to GPS seconds as the GPS-seconds query already answered them, and interpolation across a UTC leap second uses elapsed time, so a `23:59:60` epoch is answered.
- **Breaking.** `civil_to_clock_instant`, `civil_to_gps_seconds` and `RinexClock::clock_s` read the query second as the shortest decimal of the `f64` given, with every digit kept, instead of rounding it to the microsecond: a second with seven or more fractional digits now names that epoch, so `59.9999996` no longer rounds into the next minute and a query at a record's stated epoch lands on that record.
- **Breaking.** `ClockPoint` is `#[non_exhaustive]` and is built with `ClockPoint::new(epoch, bias_s, additional_values)`: a sample read from a record or built from GPS seconds also keeps the tag or GPS seconds its epoch was built from, which fixes `ClockPoint::gps_seconds` exactly. Samples still compare equal by epoch, bias and additional values.
- **Breaking.** `ElementSet` gains `omm_epoch_days`, the day count since 1949-12-31 an OMM's epoch states. `Omm::to_element_set` fills it for an epoch of whole microseconds (routed by value, as above), and the SGP4 initialiser then initialises the element set as python-sgp4 2.22's `sgp4.omm.initialize` does, which Skyfield's `EarthSatellite.from_omm` uses: `sgp4init` receives that day count rather than `(jd + fraction) - 2433281.5`, the mean motion is converted as `n / 720 * pi`, and B* and the second mean-motion derivative are taken as stated rather than quantized onto the TLE grid, since python-sgp4's OMM reader reads them with `float()`. An OMM with an epoch finer than a microsecond, or given an `exact_sgp4_epoch` (a fitted OMM, or one given its catalog TLE's epoch), is bridged as a TLE, with the quantization `quantize_tle_derived_fields` selects. `sgp4init` then receives exactly the inputs python-sgp4 2.22 gives it, checked field by field for 203 OMMs; the propagated states agree as far as the transcendental functions do, since this crate's kernel evaluates them with a portable libm. The bridge previously matched the matching TLE instead, which python-sgp4 does not (for GALAXY 15 and NAVSTAR 43 the TLE's eight-decimal epoch is not the OMM's). A literal `ElementSet` needs `omm_epoch_days: None`, which initialises it as a TLE as before. `ElementSet` equality compares `omm_epoch_days` too, so an OMM-bridged and a TLE-bridged set with identical elements and epoch compare unequal.
- Pass prediction and look angles propagate SGP4 at the split Julian date Skyfield 1.54 uses for the same UTC instant, bit for bit: `t.whole` on a noon boundary and `t.tai_fraction - leap / 86400`, with TAI - UTC at the UTC midnight (10 s before 1972-07-01, as Skyfield's built-in table clamps it). They split at civil midnight and summed the clock fields as day fractions, up to 2.4e-11 s from Skyfield's instant and never the same split. `JulianDate::from_unix_microseconds` returns the same Skyfield split, whose fraction is negative for the TAI - UTC seconds before each UTC noon. The pinned first-pass maximum elevation of the pass-finder arc and every state of the ISS topocentric arc move with it.
- **Breaking.** `Satellite::propagate_jd` and `propagate_jd_with_decay_latch` accept any finite split Julian date, as python-sgp4's `Satrec.sgp4(jd, fr)` does, forming minutes since epoch from its two parts. They refused a fraction outside `[0, 1)` with `InvalidInput` for `julian_date.fraction`, which, with the Skyfield split above, would have refused every instant in the seconds before UTC noon; a non-finite part is still refused.

- `GnssSatelliteId` takes the shared SP3-d satellite-token range, a system letter plus `01`..`99`, for every constellation, and rejects `0` and `100` upward. The per-constellation caps it used before (GPS 32, GLONASS 27, Galileo 36, BeiDou 63, QZSS 9, NavIC 14, SBAS 20..58) were rosters, not token syntax. Extended slots and satellite numbers real products carry - GLONASS `R28`/`R29` in IGS/BKG observation and navigation files, `G34` and `R28` in the CODE P1-C1 DCB table, `R28  7` in `GLONASS SLOT / FRQ #` - are retained with their own values, channels and observation counts instead of being skipped, and Galileo HAS masks naming GPS PRN 33..40 or Galileo SVID 37..40 (HAS SIS ICD Table 19) decode instead of failing. NMEA satellite numbers the NMEA table already defined now resolve: GLONASS 92..99 (`R28`..`R35`), BeiDou 64 (`C64`), QZSS 10 and 202 (`J10`), NavIC 15 (`I15`). `spp_inputs_from_rtcm_msm` admits the MSM satellites the old caps dropped: `G33`..`G64`, `R28`..`R64`, `E37`..`E64`, `C64`, `J10`..`J64` and `I15`..`I64`. Skip counts and diagnostics now report only tokens that name no constellation, such as an SP3-d `Lnn` Low-Earth Orbiter, or a designator numbered `00`. `SatelliteIdError::InvalidInput` states the new range in its reason.
- The identifier range is file-token syntax, not a constellation roster and not a wire-field width. Narrower domains are enforced where they are defined: SBAS broadcast PRN `120`..`158` against stored slot `20`..`58`, the DO-229 PRN mask layout, the HAS `1`..`40` satellite range, and the RTCM raw satellite fields and MSM masks. `system` and `prn` stay public and `Deserialize` still writes them directly, so an identifier can hold a value the constructor would reject; conversions to bounded wire fields re-check rather than assume.
- **Breaking.** A record whose satellite token was previously skipped as out of range is now read like any other record, so it is held to the same rules and a malformed one fails by name instead of disappearing: an SP3 `P` record for such a satellite that the `+` header does not declare, or an SP3 `P` or `V` record for one with a malformed value; a RINEX observation record for one with a malformed number; a `GLONASS SLOT / FRQ #` header block giving such a slot two channels; and a `parse_glonass` record for one with a malformed numeric field.
- A GLONASS frequency channel outside the `-7..=6` FDMA allocation is kept as the file states it, in the observation `GLONASS SLOT / FRQ #` table and in navigation records, instead of refusing the whole file; real IGS headers give `R28` channel 7. A channel must still be an integer. `rinex_qc` reports such a channel, no carrier is resolved for it, and `BroadcastStore::glonass_frequency_channels` leaves out one too wide for `i8` instead of wrapping it.
- **Breaking.** `rinex_band_frequency_hz`, `rinex_band_frequency_hz_classified`, `rinex_observation_frequency_hz` and the wavelength helpers resolve a GLONASS G1 or G2 carrier only for a channel in `-7..=6`, as RTKLIB `code2freq_GLO` does, and return `None` (`Ok(None)` from the classified lookup, which still reports a missing channel as `MissingGlonassChannel`) for any other channel instead of extending the FDMA formula to it.
- Observation QC leaves out only the code whose carrier has no frequency, instead of dropping the whole satellite-epoch as soon as one held code or phase has none. GLONASS satellite-epochs that carry G3 values (R09 and R12 in the ESBC fixture, 136 of its 920 dual-frequency GLONASS records) now enter the dual-frequency cycle-slip and multipath statistics, and so do satellite-epochs with a code on a band this crate resolves no carrier for, or a GLONASS FDMA code on a channel outside the allocation (`R28` on channel 7 with G3).
- The RINEX frequency lookups resolve the GLONASS CDMA carriers G3 (band `3`, 1202.025 MHz), G1a (band `4`, 1600.995 MHz) and G2a (band `6`, 1248.06 MHz), SBAS L1 and L5, and NavIC L5, S (band `9`, 2492.028 MHz) and L1, as RTKLIB `code2freq_GLO`, `code2freq_SBS` and `code2freq_IRN` do; they previously resolved no carrier for those. QZSS band `6` resolves to L6 (1278.75 MHz), as RTKLIB `code2freq_QZS` gives it. Observation QC now forms NavIC dual-frequency observations, so their multipath and cycle-slip statistics are reported; SBAS forms none, because an SBAS GEO's L1 and L5 phases are steered by separate uplink loops and their geometry-free combination is several times noisier than a medium-orbit satellite's (5 cm to 1 m per 30 s step on the ESBC fixture), which the slip and multipath statistics would report as slips and multipath; the text and HTML reports print `-` for the slip count of a system that formed no dual-frequency observation instead of `0`; their carrier-phase rows carry a frequency, wavelength and metres; RTK RINEX arcs can form SBAS and NavIC measurements; and version 2 downgrade, bias reference-frequency and PPP code-bias frequency checks cover them. `frequency_hz` and `fixed_carrier_frequencies` add NavIC L5, and `fixed_carrier_frequencies` now returns 18 entries. `default_spp_carrier` gives QZSS L1 and NavIC L5, as RTKLIB `sat2freq` does for their single-frequency codes.
- BeiDou PRN 1..5 and 59..63 are geostationary, as the BDS ICD assigns them and RTKLIB `eph2pos` tests them; `is_beidou_geo` previously stopped at 61, so `C62` and `C63` records took the D1 tag and the MEO orbit branch. PRN 64 and above stay non-GEO.
- **Breaking.** An ionosphere-corrected SPP or static solve no longer fails a whole epoch because one satellite has no resolvable carrier. GPS, QZSS, SBAS, Galileo, BeiDou and NavIC have fixed carriers; a GLONASS satellite has none when it has no channel or a channel outside `-7..=6`, such as `R28` on channel 7. That satellite is excluded and reported in `rejected_sats` with the new `RejectionReason::IonosphereCarrierUnresolved`, and the rest of the epoch is solved, as RTKLIB `rescode` skips a satellite whose `sat2freq` is zero. Selection tests the reasons in RTKLIB's order - ephemeris, elevation mask, augmentation-grid coverage, then carrier - so a satellite both low and without a carrier is reported as `LowElevation`, and one with no ephemeris under an augmentation grid is now reported as `NoEphemeris` rather than `SbasIonoUncovered`; an epoch left with too few satellites still fails with `TooFewSatellites`, and a static solve with `TooFewMeasurements`. `SppError::IonosphereUnsupported` and `StaticSolveError::IonosphereUnsupported` are removed.
- **Breaking.** `build_rinex_rtk_arc` and `build_dual_frequency_rinex_rtk_arc` no longer fail the whole arc when one satellite's phase observable has no carrier frequency. A satellite's measurement is formed from the first configured pair whose values are present and whose carriers resolve, so R28 on channel 7 falls back from `L1C` to a configured `L3Q`; only a satellite no configured pair resolves for is left out of that epoch and reported in the new `unresolved_carriers` field of `RtkRinexArc` and `RtkRinexDualFrequencyArc`, as an `RtkRinexUnresolvedCarrier` naming the receiver (the new `RtkRinexReceiver` enum, `Base` or `Rover`), epoch, satellite and observable. A stretch of epochs with no carrier frequency starts a new ambiguity arc, so a carrier that returns to its earlier channel after one does not continue the old ambiguity. `RtkRinexArcError::MissingFrequency` is removed.
- **Breaking.** `StaticReferenceModeReport` gains `unresolved_carriers`: the carrier-phase measurements the carrier mode's RINEX arc left out of an epoch because their phase observable has no carrier frequency, as `build_rinex_rtk_arc` reports them. `solve_static_reference_station_rinex` dropped them, so a satellite left out that way disappeared from the station solve without a trace. A carrier mode whose arc was built now reports these and its `skipped_epochs` even when the carrier solve then fails, where a failed mode reported `skipped_epochs` as 0. The code-DGNSS mode reports none: its solve applies no carrier-dependent correction.
- **Breaking.** `apply_elevation_mask`, and with it `RtkArcPreprocessing::elevation_mask_deg`, measures each satellite's elevation above the geodetic (ellipsoid-normal) horizon of the base, as RTKLIB `selsat` masks by `satazel`'s elevation. It measured it from the geocentric vertical, which at mid latitudes leans up to 0.19 degrees towards the equator, so a satellite rising or setting in the north crossed the mask later or earlier than RTKLIB has it cross, and one in the south the other way. On the Wettzell arc at 10 degrees, G18 now enters at the epoch RTKLIB admits it, three epochs earlier, and G08 two epochs earlier.
- **Breaking.** Every receiver model now measures elevation, azimuth and the receiver's local frame from the geodetic (ellipsoid-normal) vertical, as RTKLIB takes them from `satazel` and `xyz2enu`; the six below took them from the geocentric vertical, which leans up to 0.19 degrees towards the equator. The RTK automatic reference satellite (`baseline_reference_satellites` with `BaselineReferenceSelection::Auto`, and every arc driver) is the one with the highest mean `satazel` elevation angle at the base, where it was the highest mean sine of the geocentric elevation. The RTK single-difference variances (`StochasticModel::Simple` with elevation weighting, `StochasticModel::Rtklib`) take `sin` of the `satazel` elevation, as RTKLIB `varerr` does. The RTK receiver-antenna correction projects the PCO on the geodetic north/east/up basis and reads the PCV at zenith `90 - el` and the `satazel` azimuth, as RTKLIB `antmodel` does; the PPP receiver-antenna correction does the same at the geodetic azimuth and elevation its cutoff, weights and troposphere mapping already used. The PPP phase wind-up takes the receiver dipole from the geodetic north and west, as RTKLIB `windupcorr` does. `tropo_zwd_delay_xyz` maps at the elevation above the geodetic horizon of the latitude and longitude its `ecef_to_lla` callback returns. RTK baselines, fix epochs and ratios, PPP solutions with a receiver antenna or wind-up, and ZWD slant delays move; the RTK real-arc pins, the rtk_filter variance references and the ZWD fixture delays are regenerated. `FrameRecipe::GeocentricUpRtkReference` and `FrameRecipe::GeodeticNeuCrossProduct` are removed; `EstimationRecipe::rtk`, `canonical_rtk`, `ppp` and `canonical_ppp` carry `FrameRecipe::SppSkyfieldAuThreeIter`, the geodetic frame they use. The regular TEC grid's thin-shell mapping (`regular_tec_xyz`, `regular_tec_grid_delay_xyz`) keeps the geocentric elevation: its shell is a sphere about the geocentre, and the obliquity `R cos(el) / (R + H)` is the law of sines in that sphere's plane, which holds for the angle to the geocentric radial. `EnuConvention::GeocentricRadial` stays the geocentric DOP convention a caller selects.
- **Breaking.** `sat_to_sbas_prn` returns `None` for an SBAS slot outside `20`..`58` and for a `prn` that bypassed the constructor, using checked arithmetic, instead of adding 100 to whatever it was given. `sbas_prn_to_sat` is unchanged.
- The SBAS PRN mask follows the RTCA DO-229 layout: mask numbers 1..37 are GPS, 38..61 GLONASS slots 1..24, 120..158 SBAS. RTKLIB `decode_sbstype1` agrees only for 1..61 and 120..138; it reads 139..182 as reserved and 183..202 as QZSS. Mask numbers 62..64 were read as `R25`..`R27` and 33..37 as nothing. Every active bit now keeps its place among the active bits, so an unassigned bit no longer moves the corrections after it onto the next satellite; corrections addressed to one are counted by `SbasCorrectionStore::unassigned_mask_corrections`. A long-term correction record with mask index 0, the fill of an unused record slot, is no longer applied to the first monitored satellite.
- RTCM ephemeris `satellite()` and `to_broadcast_record` check the message's raw satellite field instead of a constellation roster: six bits for 1019, 1020, 1042, 1045 and 1046, four bits for QZSS 1044, with a typed error naming the width. GPS 1019 values 40..63 name SBAS satellites, broadcast PRN value + 80, as RTKLIB `decode_type1019` reads them, so `satellite()` returns `S20`..`S43` and `to_broadcast_record` refuses them by name, since no GPS LNAV record exists for an SBAS satellite. The raw structs keep whatever they hold, so decoded bodies still round-trip byte for byte.
- **Breaking.** `MsmMessage::encode`, the six RTCM ephemeris `encode` methods, `SsrMessage::encode`, `Message::encode` and `HasMt1Message::encode` return `Result<Vec<u8>>`. The SSR encoder refuses a satellite field wider than the message's: five bits for GLONASS, four for the QZSS satellite ID (DF430) of 1246..1251 and 1268, six for GPS, Galileo and BeiDou; it writes only the RTCM SSR numbers this codec decodes, and refuses 4076, whose IGS SSR layout differs. The MSM encoder refuses a satellite id outside `1..=64`, a signal id outside `1..=32`, a satellite or cell listed twice and a signal whose satellite is not listed; the ephemeris encoders refuse a satellite id wider than the message's field; the HAS encoder refuses a system with no HAS GNSS ID, a satellite outside `1..=40`, a signal outside `0..=15`, a satellite or signal list that is not strictly ascending, a cell mask of the wrong length, and a mask with no systems. Each of those was previously written as a different mask or satellite, or underflowed.
- **Breaking.** RTCM SSR ingestion enforces the raw satellite-field width before forming an identifier: five bits for the GLONASS families, six for GPS, Galileo and BeiDou, and for QZSS four bits in the native messages 1246..1251 and the 1268 phase bias and six otherwise, read as the `Jnn` slot the field states, as RTKLIB reads both. The native BeiDou field is the PRN itself, the layout real IGS 1261 frames have and rtklib-ex reads. The native QZSS SSR messages 1246..1251 and 1268 are now decoded rather than kept as `Unsupported`, with their four-bit satellite field. A hand-built `SsrMessage` naming SBAS or NavIC is refused: RTKLIB adds 120 or 119 to the SBAS field depending on the layout, and the previous reading of the field as the `Snn` slot itself matched neither. A refused message no longer leaves the records before the refused one in the store.
- **Breaking.** `spp_inputs_from_rtcm_msm` reads an SBAS MSM satellite number `n` as broadcast PRN `119 + n`, slot `S20`..`S58` for `n` 1..39, as RTKLIB does. It previously used `n` as the slot, so SBAS observations were attributed to the wrong satellite, and numbers past 39 now name no satellite.

- **Breaking.** `HasMaskBlock` gains `reserved`, the six reserved bits that close the Galileo HAS MT1 mask block (HAS SIS ICD Table 15), so they survive a decode/encode round trip. A mask built by hand sets it.
- **Breaking.** HAS corrections transmitted as unavailable are kept in the decoded blocks instead of being dropped: `HasOrbitCorrection::{radial_m, along_m, cross_m}`, `HasClockCorrection::correction_m`, `HasCodeBias::bias_m` and `HasPhaseBias::bias_cycles` become `Option<f64>`, so an unavailable correction is distinct from a genuine zero. Orbit, clock full-set, code-bias and phase-bias blocks hold one record per mask satellite or cell and a clock subset block one per satellite it selects; an orbit record with one unavailable component keeps the other two, where the whole record was dropped before. `HasClockCorrection::do_not_use` separates "satellite shall not be used" (+4095) from "data unavailable" (-4096). The raw sentinels are public as `HAS_ORBIT_RADIAL_INVALID`, `HAS_ORBIT_ALONG_CROSS_INVALID`, `HAS_CLOCK_INVALID`, `HAS_CLOCK_DO_NOT_USE`, `HAS_CODE_BIAS_INVALID` and `HAS_PHASE_BIAS_INVALID`.
- **Breaking.** `HasClockBlock` gains `systems`, one `HasClockSystem` per GNSS holding the delta clock multiplier index its full-set or subset block transmits (Table 29), and `dcm_multiplier` is public. The encoder writes each system's index and scales its corrections by it; it previously wrote index 0 for every system, so the transmitted index was lost and a correction beyond the index-0 range was written into a 13-bit field too narrow for it. A clock subset block with no systems decodes and re-encodes, where the reader refused it.
- **Breaking.** `HasPhaseBias` no longer stores a `bias_m` field. Cycles are the only stored value: `HasPhaseBias::bias_m()` derives metres as `cycles * (c / f)`, and `HasPhaseBias::conversion()` returns a `HasPhaseBiasConversion` stating whether the bias is available (with its metres and carrier frequency), transmitted as unavailable, on a signal with no assigned carrier, or not finite. A caller that edits `bias_cycles` can no longer leave stale metres behind. Metres can differ in the last bit from the value previously stored, which was formed as `cycles * c / f`. A phase bias on a HAS signal with no assigned carrier no longer fails the whole decode: its record keeps its cycles and reports `UnknownSignal`, and no carrier is assumed for it.
- **Breaking.** Besides the mask lists it already checks, `HasMt1Message::encode` refuses by name a message it cannot write as the payload it describes: a header flag that disagrees with the presence of its block, correction blocks without an inline mask, a header or mask field wider than its wire field (TOH above 3599 s, header reserved above 15, mask ID or IOD set ID above 31, more than 15 systems, navigation message index above 7, mask reserved above 63), a mask naming one GNSS twice, a correction block with no record for a mask satellite or cell, two records for one, or a record the mask does not declare (a clock subset block holds records only for the satellites it selects), a reserved validity interval index, a correction that is not finite or does not fit its field beside the sentinels, an IODE or discontinuity indicator wider than its field, clock multiplier metadata that is missing for a mask system, names one system twice, names a system the mask does not declare or uses a reserved index, and a clock record that carries a correction while marked do-not-use. The orbit writer previously wrote records in the order the block held them, without consulting the mask, so a missing, extra or reordered orbit record shifted every following correction onto another satellite. The clock and bias writers looked up each mask entry, so they wrote an omitted record as unavailable, kept the first of two records for one entry and dropped a record the mask does not declare. Every writer wrote a non-finite or out-of-range value, and an IODE wider than its field, as the low bits of its cast. Records held in another order than the mask are written at their mask positions, since each names its satellite and signal, and full-set clock metadata held in another order is written in mask system order, since each entry names its system.
- `HasMt1Context` holds a validated mask with its mask ID and IOD set ID, and is produced only by a successful decode of a message with an inline mask. `HasMt1Message::decode_with_context` and `encode_with_context` read and write correction messages that omit the mask against a caller-supplied context whose IDs must match the header. The codec keeps no stream cache and applies no timing rules; the caller chooses the prior mask. `decode` and `encode` still refuse correction blocks without an inline mask.
- HAS decoding refuses a header TOH above 3599 s (ICD Table 13), a mask naming one GNSS twice, and a clock subset block naming one GNSS twice. `has_mt1_reference_j2000_s` refuses a non-finite reception TOW, one outside `[0, 604800)`, and a TOH above 3599 s.
- SSR ingestion of HAS messages no longer leaves an earlier correction in place when a later message withdraws it, and never stores zero in place of a correction transmitted as unavailable. An orbit record with any component transmitted as unavailable removes the satellite's stored HAS orbit correction, which may belong to another IOD; a clock record transmitted as unavailable removes its stored HAS clock correction; and a code or phase bias transmitted as unavailable removes that signal's stored HAS bias. Each accepted HAS record, usable or not, advances a per-satellite (orbit, clock) or per-signal (biases) watermark that persists whatever source holds the correction now, so a delayed older HAS record is refused even after an RTCM SSR correction replaced the HAS one, and cannot bring a withdrawn correction back. A do-not-use record older than an accepted usable clock is refused; one older only than an unavailable clock still applies for its own validity interval. An unavailable record at the same reference epoch as a stored usable one keeps the usable one; of two usable records at one reference epoch the later arrival wins, as RTKLIB overwrites a correction with each message. Because of the watermarks a store refuses earlier data replayed after later data; replay into a new store. A current RTCM SSR correction for the same satellite or signal is kept, and other satellites and signals keep theirs. A clock marked do-not-use removes the stored HAS clock and excludes the satellite from its reference epoch for its validity interval: every query refuses the satellite, broadcast fallback included, while retained RTCM SSR corrections are kept and apply again once the exclusion ends or a newer HAS correction clears it. A clock record that carries a correction while marked do-not-use, which the encoder also refuses, is refused by name. A phase bias on a signal with no assigned carrier, which previously failed the whole decode, is retained with its cycles and no metres, and no wavelength is assumed for it.
- `SsrCorrectionStore::ingest_has_mt1_with_report` returns a `HasIngestionReport` with one `HasCodeBiasIngestionRecord` or `HasPhaseBiasIngestionRecord` per ingested bias record, each carrying an `IngestionActionReason` and an `ActiveProvenanceStatus`. `ingest_has_mt1` keeps its signature and delegates to it, discarding the report.
- `SsrLifetime` separates a Galileo HAS validity interval, an explicit wire validity duration that runs forward only from the reference epoch, from an RTCM SSR update interval, a transmission cadence that bounds no correction.
- `SsrCorrectionStore::{query_code_bias, query_phase_bias}` return `SsrCodeBiasQueryResult` and `SsrPhaseBiasQueryResult` with an `SsrBiasStatus`, `SsrBiasResolutionDetails` and, for phase, `SsrDiscontinuityDetails`. `code_bias` and `phase_bias` are documented as untimed latest-value inspectors that ignore lifetime, staleness, do-not-use exclusion and phase continuity; positioning callers use the time-aware queries.
- `PhaseDiscontinuityIndicator` keeps the native HAS 2-bit phase discontinuity indicator distinct from the RTCM counter. `PhaseContinuityToken` is an opaque acknowledgement token compared by satellite, signal, source, reference epoch of the continuity arc, indicator and generation, and for RTCM SSR also by provider and solution. A source switch or an indicator change starts a new arc, and for RTCM SSR so does a provider or solution change, so a token taken on the old arc no longer matches. A Galileo HAS arc does not follow the mask ID or IOD set ID (HAS SIS ICD 5.2.6.1, 7.4); they are kept in the record and token but not compared. `query_phase_bias` with no acknowledgement token starts an arc: it never returns `PhaseDiscontinuityNeedsReset`, and reports a break recorded since the previous arc in `discontinuity_details`.
- HAS and RTCM SSR ingestion apply a message to a staged copy of the store, which replaces the store only when every record has been applied. A refused message, including one refused at phase-continuity generation overflow, leaves no partial state. HAS messages are checked before staging for reserved validity intervals, duplicate records, non-finite values, a phase discontinuity indicator above 3, and a clock record that carries a correction while marked do-not-use.
- **Breaking.** RTCM SSR orbit and clock corrections are gated by age from their transmitted epoch, as RTKLIB `satpos_ssr` gates them: an orbit or clock correction applies while `|t - t0|` is at most the smaller of the store staleness cap and 90 s (`MAXAGESSR`), and a high-rate clock while it is under 10 s (`MAXAGESSR_HRCLK`) and within the cap. The update interval previously bounded them, from half an interval after the transmitted epoch; it now only moves the reference time of the rate terms, by half the interval, except that index 0 uses the transmitted epoch itself, as IGS SSR v1.00 defines; RTKLIB shifts index 0 by 0.5 s. RTCM SSR code and phase biases are referenced to the transmitted epoch and bounded only by the store cap, as RTKLIB bounds them by none. `SsrOrbitCorrection`, `SsrClockCorrection` and `SsrHighRateClock` gain `transmitted_epoch_j2000_s`; for Galileo HAS it equals the TOH epoch.
- An RTCM SSR time of week is placed in the week nearest the receiver time passed to `ingest` or `ingest_ssr`, as RTKLIB `adjweek` places it, and that receiver time is read in its own time scale. The week number was taken as given in the message's scale and the receiver time of week ignored, so a message stamped on one side of a week boundary and received on the other was placed a week off, and a BeiDou message received against a GPS week was placed 1356 weeks off. Native BeiDou SSR epochs (1258..1263, 1270) are read as GPS time, as RTKLIB `decode_ssr_epoch` reads them; they were read as BDT, 14 s later. In real IGS `SSRA03IGS0` streams each BeiDou 1261 frame read this way sits 4 s before the epoch of the batch it is sent in, which the batch's GPS frames state and its GLONASS time of day confirms; read as BDT it would sit 10 s after it. A hand-built IGS SSR message (4076) is read in GPS time for every GNSS, as IGS SSR v1.00 IDF003 defines it.
- RTCM SSR GLONASS messages (1063..1068) read the epoch as the 17-bit GLONASS time of day it is, UTC(SU) + 3 h, placed on the GLONASS day nearest the receiver time and converted to GPS time with the leap seconds in force, as RTKLIB `adjday_glot` does. It was added to the start of the GPS week as a time of week, which placed every GLONASS SSR correction on the first day of that week, 3 h less the leap seconds later than its time of day on that day.
- `SsrCorrectionStore::ingest_ssr` refuses by name an update interval header index above 15, which no 4-bit field holds; it previously indexed past the 16-entry interval table and panicked. It refuses a combined orbit/clock message whose orbit and clock lists differ in length, or whose clock record names a different satellite from the orbit record it is paired with; it previously paired records by position, dropped the unpaired ones and applied a clock to whichever satellite the orbit record named. `SsrMessage::encode` refuses the same two combined orbit/clock mismatches. A signal listed twice for one satellite in an RTCM code or phase bias message keeps its last value, as RTKLIB does. A pending high-rate clock attaches to a combined orbit/clock correction only when its solution and IOD SSR match, as it already did for a clock message.
- **Breaking.** `PppCorrectionLookup::with_ssr_biases` takes the `SsrCorrectedEphemeris` the solve uses instead of an `SsrCorrectionStore`: `with_ssr_biases(&ephemeris, &epochs, &options)`, returning `(Self, SsrPppBiasApplicationReport)`. It places each observation's transmission time from its code as RTKLIB `satposs` places it, as the solve does, where the source places the satellite, and resolves biases there with `query_code_bias` and `query_phase_bias` instead of the untimed `code_bias` and `phase_bias`, so validity, staleness, HAS do-not-use exclusion and phase continuity reach the PPP rows. HAS validity runs forward from the reference epoch (HAS SIS ICD 5.2.2.1, 7.7), so a signal that left before a TOH does not use that TOH's corrections even when it arrives after it. The report holds an `SsrPppAggregateStatus`, applied and failed counts for code and phase, the number of phase observations to reset, and one `SsrObsApplicationReport` per requested observation, applied or not, with its transmission time, the orbit and clock solution the source applies there, each signal's query result in an `SsrObsSignalReport`, and an `SsrIfCombinationStatus` for code and for phase; `PppCorrectionLookup` gains `ssr_bias_report`, a copy of it. A bias is applied only when the source applies SSR orbit and clock corrections to the satellite at the transmission time and both signals' biases come from the same source, provider and solution as those corrections. A bias from another solution is reported as `OrbitClockSolutionMismatch`; where the source declines the satellite or falls back to the broadcast state it is reported as `OrbitClockSolutionUnavailable`; a satellite a HAS do-not-use indication excludes is reported as `SatelliteExcluded`, with the indication in each signal's query details; one the source cannot place for another reason as `TransmitTimeUnavailable`. None of these is applied. Biases were previously applied with no check against the orbit and clock, so one SSR solution's biases could be combined with another solution's clocks or with broadcast clocks.
- **Breaking.** The static float, fixed and kinematic solves leave out, before they solve, every observation whose required SSR/HAS bias is absent or whose recorded biases do not hold at its transmission time, each as an `SsrBiasExclusion` with its typed reason. The transmission time is placed from the observation's pseudorange, as RTKLIB `satposs` places it, so no estimated state changes the decision and the rows find the same records holding at every iteration; the rows still refuse, as a missing correction, an observation whose recorded biases do not hold, so a caller that skips the exclusion fails closed. The fixed solve starts from the float solution's exclusions and leaves out the observations its residual screen removed; `FloatSolution` gains `residual_screen`, `solve_options` and `residual_screen_removals` to carry them. The fixed solve refuses a float solution whose `solve_options` the float solve would refuse, or whose `residual_screen_removals` name an input epoch past the arc or an ambiguity that epoch does not observe. When the float solution left observations out, including residual screen removals, the integer search orders the ambiguities the fixed arc still observes. When the fixed arc observes an ambiguity the float solution did not solve, such as a satellite the float solve's elevation cutoff removed and a lower fixed cutoff, or none, keeps, the fixed solve solves the float arc again over the fixed arc, once for each such ambiguity, and fixes again; `FixedSolution::float_solution` is then that re-solved float. That re-solve uses the fixed configuration's weights, troposphere, corrections, residual ionosphere setting and elevation cutoff, with the caller's float solve options and residual screen setting, and the residual screen runs again over the whole arc and replaces the caller's removals. A satellite within numerical noise of the cutoff can come back unsolved after the re-solve, and the fixed solve then fails with `MissingAmbiguity`. The fixed solve previously failed with `MissingAmbiguity` in this case, or panicked for a float solution holding the ambiguity's value without listing it in `used_sats`. In that re-solve an ambiguity the float solution carries no value for starts from phase minus code of its first observation. SSR exclusion runs before the elevation cutoff, so a satellite the source cannot place is left out instead of failing the cutoff's geometry, and each step checks the observations left for the solve and names itself when they do not suffice. The sufficiency check requires four distinct satellites, where it counted ambiguity arcs.
- **Breaking.** `PppCorrectionLookup` gains `ssr_code_bias_records` and `phase_bias_records`, the two `SsrBiasRecord`s (signal, solution, IOD SSR, reference epoch) each applied bias was formed from. At every observation's transmission time in every iteration, the float, fixed and kinematic row model requires the solve's source to apply orbit and clock corrections of the records' solution and each record still to be the one available there; otherwise the bias is missing and the row is refused as `MissingCorrection::SsrCodeBias` or `MissingCorrection::PhaseBias`. A source that applies no SSR corrections, such as SP3 and clock products, therefore cannot use them. Entries without records, as in a lookup filled directly, are applied as given.
- **Breaking.** The static float, fixed and kinematic PPP rows, the elevation cutoff and the RAIM geometry take the transmit-time geometry from `observables::pseudorange_transmit_geometry` at the epoch each observation's code places (see the placement entry above) instead of `predict`. It returns a `TransmitGeometry` (flight time, transmit offset and epoch, satellite clock, satellite position, range, line of sight, elevation, azimuth) without evaluating the satellite velocity. The rows form the satellite velocity, with `observables::pseudorange_transmit_velocity_m_s` from the record selected at the reception epoch, only for the satellite clock relativity term when that is enabled. `predict` formed the velocity by differencing the source half a second either side of the transmission epoch, so a solve failed for any observation transmitted within half a second after an SSR correction's reference epoch on a source that declines the satellite before it, and blended a broadcast and an SSR position on one that falls back. For prediction, where no pseudorange exists, `observables::predict_transmit_geometry` and `transmit_velocity_m_s` form the same geometry from the geometric light time, whose iteration starts from `observables::flight_time_seed_s` (the pseudorange over c, or `NOMINAL_SIGNAL_FLIGHT_TIME_S`, 0.075 s); `observables::transmit_epoch_j2000_s` returns the transmission epoch from that iteration alone.
- **Breaking.** `ObservableEphemerisSource` gains `velocity_at_j2000_s`, `None` by default, which `predict` uses in place of the half-second position difference when a source defines it. A `BroadcastEphemeris` returns the velocity RTKLIB `ephpos` forms for the one record it selects at the epoch: the difference of that record's positions at the epoch and 1 ms later over 1 ms, with the step added to the record's reduced time (`tk` for a Keplerian record, time from the reference epoch for GLONASS, propagated with `geph2pos`'s steps), as RTKLIB adds it to its exact `gtime_t`. It used to difference the source's positions half a second either side, which spanned two records across a record change; the GPS, Galileo, BeiDou, QZSS and GLONASS range rates and Doppler predictions change by the difference between the two differences. A 1 ms step added to an absolute J2000 epoch near 8.4e8 s would round at 1.2e-7 s. The GLONASS propagator allows a sixteenth RK4 step, so a velocity at the 900 s age limit can take the 1 ms step past it. `SsrCorrectedEphemeris` and `SsrCorrectedEphemerisOwned` return, for an SSR-corrected state, the velocity RTKLIB `satpos_ssr` uses: that of the broadcast record selected by the orbit correction's IODE, as `ephpos` forms it from the record's positions at the epoch and 1 ms later, with no orbit-correction rate added, since `satpos_ssr` adds none; for a broadcast fallback state, that of the record the fallback uses. `corrected_velocity` on both returns it. The radial, along-track and cross-track basis of the SSR orbit correction is built from that same velocity, the step added to the record's reduced time, as `satpos_ssr` builds it from `rs+3`; it was built from a half-second central difference. `SbasCorrectedEphemeris` and `SbasCorrectedEphemerisOwned` return the velocity RTKLIB `satpos_sbas` uses: the broadcast velocity of the record their state starts from, with no long-term velocity correction added, and for the GEO the 1 ms difference of its navigation state; `IssueAwareBroadcast` gains `velocity_by_iode_at` and `broadcast_velocity_at`, `None` by default.
- `ObservableEphemerisSource` gains `ssr_corrections`, returning the `SsrCorrectionSource` a source applies, `None` by default. `SsrCorrectedEphemeris` and `SsrCorrectedEphemerisOwned` implement `SsrCorrectionSource` and return themselves. `SsrCorrectedEphemeris::applied_orbit_clock_solution` and `SsrCorrectedEphemerisOwned::applied_orbit_clock_solution` return the solution of the SSR orbit and clock corrections `corrected_state` applies to a satellite at an epoch, or `None` when it declines the satellite or returns the broadcast state; both are evaluated by one function. `SsrCorrectedEphemeris::store` returns the source's store and `SsrCorrectedEphemerisOwned::as_borrowed` a borrowed source with the same settings.
- **Breaking.** SSR biases are identified by physical signal. `ssr::GnssSignal` is a system plus a `ssr::SignalCode`, the RINEX 3 band and tracking attribute (`1C`, `2W`, `5Q`), and `ssr::SsrRawSignal` is a signal index as its source transmitted it: Galileo HAS or RTCM SSR, the GNSS and the raw index. `ssr::has_signal` maps every Galileo HAS signal index to its signal as HAS SIS ICD Issue 1.0 Table 20 assigns it, and `ssr::rtcm_ssr_signal` every RTCM SSR signal and tracking mode identifier as RTKLIB's `ssr_sig_*` tables assign it. `SsrCorrectionStore` keys code and phase biases by `ssr::SsrSignalKey`: the physical signal where the source's table assigns one, the raw source-qualified index otherwise. The store keyed them by the raw index alone, so a HAS and an RTCM SSR record of different signals at the same index shared one entry and replaced each other: GPS index 9 is L2 P in HAS and L2C(M+L) in RTCM SSR, and Galileo index 0 is E1-B in HAS and E1-A in RTCM SSR. Records of one physical signal from both sources, such as HAS GPS index 9 and RTCM SSR GPS index 10, share an entry and keep the arrival arbitration, watermarks and phase continuity of a shared entry.
- **Breaking.** `SsrCorrectionStore::{query_code_bias, query_phase_bias, code_bias, phase_bias}` take `impl Into<SsrSignalKey>` (a `GnssSignal`, an `SsrRawSignal` or a key) in place of a `u8`; a raw signal whose table assigns it a physical signal is looked up as that signal. The query results' `signal` is the `SsrSignalKey` queried, and their new `source_signal` is the raw index of the record found. `PhaseContinuityToken::signal` returns the key. `HasCodeBiasIngestionRecord` and `HasPhaseBiasIngestionRecord` carry the transmitted `SsrRawSignal` as `signal` and the `key` the record is stored under. A record on an index its table reserves or leaves unassigned is kept, the untimed inspectors return its value, and the typed queries report it within its lifetime as `SsrBiasStatus::UnknownSignal` with `SsrBiasResolutionDetails::UnknownSignal` and its transmitted `bias_m` (and, for a HAS phase bias, `bias_cycles`), never as available. A HAS phase bias on a reserved index was reported `Unavailable` with `ConversionUnavailable`, and a HAS code bias on one was reported available. The HAS phase-bias carrier (`HasPhaseBias::conversion`) is the band frequency of the Table 20 signal, the same values as before.
- **Breaking.** PPP applies an SSR/HAS bias only to an observation formed from the bias's exact signal. `FloatObservation` gains `signals: Option<FloatObservationSignals>`, the tracking codes of its two pseudoranges and two carrier phases. The library does not fill them: a caller building observations from RINEX sets them with `SignalCode::from_rinex`, which reads a RINEX 3.02 BeiDou band `1` as band `2` as RTKLIB `decode_obsh` does, and one building them from RTCM MSM with `SignalCode::from_msm_signal`. `with_ssr_biases` queries each observation's code biases for exactly its two pseudorange signals and its phase biases for exactly its two carrier-phase signals, in its own order. 2.1.1's `SsrPppBiasSignalPair`, `SsrPppBiasOptions::per_satellite`, `SsrPppBiasOptions::per_system` and `SsrPppBiasOptions::signal_pair` are removed, with `SsrIfCombinationStatus::NoSignalPairConfigured`. An observation without codes is reported `SsrIfCombinationStatus::ObservationSignalsUnknown`, and a signal without a bias is unavailable; no bias of another signal on the same carrier is substituted, so HAS GPS L2 P does not apply to `C2W`/`L2W` observations, nor `C1C` to `C1W`. The ionosphere-free combination takes its carriers from the signals' bands, a GLONASS FDMA band's at the observation's `glonass_channel` or else at the channel each G1 or G2 signal's own stated frequency names, all of which have to agree (`ObservationFrequencyMismatch` otherwise), and reports `CarrierUnresolved` where a band's carrier cannot be resolved. A non-zero `freq1_hz` or `freq2_hz` has to be its band's carrier within the PPP frequency tolerance, or the bias is reported `ObservationFrequencyMismatch`. It previously used frequencies configured per signal pair, or the observation's, whatever signals the biases named. `SsrObsSignalReport::signal` names the `GnssSignal` queried, `SsrObsApplicationReport` gains `observation_signals`, `SsrBiasRecord::signal` and the `signal` of `SsrTransmitTimeFailure::BiasRecord` are `SsrSignalKey`s, and `SsrPppBiasOptions::phase_continuity_tokens` and `with_phase_continuity_token` take the ambiguity id with a `SignalCode`.
- RINEX observation frequencies read every BeiDou band-1 code of a RINEX 3.02 file as B1I, as RTKLIB `decode_obsh` reads it (`|version - 3.02| < 1e-3`). Only the `I`, `Q` and `X` codes were, within a 3.015 to 3.025 window.
- **Breaking.** `SsrPppBiasOptions` gains `apply_code_biases` and `apply_phase_biases`, both true by default, and `phase_continuity_tokens`, with `new`, `with_apply_code_biases`, `with_apply_phase_biases` and `with_phase_continuity_token`. `with_ssr_biases` sets the lookup's requirement flags from the options before it examines any observation, and the float and fixed solves leave out every observation whose required SSR code or phase bias was not resolved, listing each in the new `ssr_bias_exclusions` field of `FloatSolution` and `FixedSolution` as an `SsrBiasExclusion` that carries the observation's report row. The retained observations are solved as if the excluded ones had not been supplied, and the solve fails only when they cannot support it. Previously the flags were set only once some bias was found, so a lookup in which no observation had one ran without biases, and an observation missing a bias when others had one failed the whole solve. `SsrPppBiasOptions::default()` now requests biases for every observation, where 2.1.1's call was a no-op: each observation's biases are those of its own signals, and an observation without signals is reported `ObservationSignalsUnknown` and excluded. Opt out with `with_apply_code_biases(false)` and `with_apply_phase_biases(false)`. An `SsrBiasExclusion` also carries an `SsrTransmitTimeFailure` when the lookup holds the biases but they do not hold at the transmission time predicted from the solve's source and starting position. When exclusion leaves a static solve with too few observations, it fails with the new `FloatSolveError::InsufficientObservationsAfterSsrBiasExclusion`. `correct_kinematic_state` and `solve_kinematic_ppp` leave such an observation out of that epoch's update the same way and list it in the new `ssr_bias_exclusions` field of `KinematicUpdateSummary` and `KinematicEpochSolution`; its ambiguity is carried without a measurement. An epoch that loses every observation this way is carried through on the prediction alone with the new status `KinematicEpochStatus::PredictedOnly`, and the arc continues. A static float or fixed solve leaves out every epoch without observations, whether the caller supplied it empty or the elevation cutoff or this exclusion emptied it, and solves the remaining epochs; its receiver clock had no rows, so such an arc used to fail as singular. RAIM fault exclusion counts only the observations the solve keeps when it checks the redundancy left after excluding a satellite. A phase bias is queried with the token held for the observation's ambiguity id and signal: a token that does not continue the current arc reports `PhaseDiscontinuityNeedsReset` for that ambiguity only, and with no token the bias applies and a break since the previous arc is reported in the query result's `discontinuity_details`. A Galileo HAS IOD set change with an unchanged PDI keeps the arc, so the ambiguity is not reset.
- **Breaking.** `PppCorrectionLookup::ssr_code_bias_m` and `PppCorrectionLookup::phase_bias_m` are keyed by `(GnssSatelliteId, usize, String)`, adding the ambiguity id, so two observations of one satellite in one epoch on different ambiguities no longer share one bias, the last written.
- **Breaking.** `SsrCorrectedEphemeris::corrected_state` and `SsrCorrectedEphemerisOwned::corrected_state` build the SSR-corrected satellite clock as RTKLIB `satpos_ssr` builds it, for RTCM SSR and Galileo HAS alike: the polynomial `af0 + af1·tk + af2·tk²` of the broadcast record the orbit correction's IODE selects, with `tk` the time from its `toc` and not iterated, less `2 r·v / c / c` for that record's position and 1 ms forward-difference velocity, plus the clock correction over c. For HAS this is HAS SIS ICD 7.3, Eq. 23 and 24. The clock previously started from the full broadcast clock, which subtracts the GPS TGD, Galileo BGD or BeiDou TGD and carries the `F·e·√A·sin E` relativistic term with an iterated `tk`; the group delay is now left out (HAS SIS ICD 7.4 replaces it with the HAS code biases, and RTKLIB's SSR clock does not include it). For the fixture's G30 at 2026-07-01 23:49:30 GPST the clock moves from 2.8008223e-04 s to 2.8008655e-04 s, 2.85e-15 s from RTKLIB's statements replayed in double precision.
- **Breaking.** The RTCM SSR clock correction adds to the satellite clock, as RTCM SSR, IGS SSR and RTKLIB `satpos_ssr` (`dts += dclk / CLIGHT`) define it. It was subtracted, so every RTCM SSR-corrected clock was off by twice its correction. A high-rate clock correction adds with it.
- **Breaking.** `HasOrbitCorrection` and `HasClockCorrection` gain `nav_message`, the navigation-message index NM the mask states for the record's GNSS, as transmitted (HAS SIS ICD 5.2.1.6, Table 21). The decoder fills it from the inline mask or the prior context's mask. `HasMt1Message::encode` refuses a record whose index is not its mask's, which would be written as a frame that decodes with the mask's index. HAS ingestion refuses a record whose index is wider than the 3-bit field, or, in a message carrying its mask, not that mask's index.
- **Breaking.** `SsrOrbitCorrection` and `SsrClockCorrection` gain `nav_message`, a new `SsrNavigationMessage`: `Rtcm`, or `Has(index)` with the HAS index as transmitted. HAS indices 1..=7 are reserved, and a correction for one was applied as if it were index 0 (GPS LNAV, Galileo I/NAV). It is now stored with its index and not applied: the corrected source declines the satellite, or returns the broadcast state where the fallback policy allows, as for a missing correction.
- `SsrCorrectedEphemeris::applied_orbit_clock_status` and `SsrCorrectedEphemerisOwned::applied_orbit_clock_status` return the solution of the orbit and clock corrections the source applies, or a new `SsrStateUnavailable` naming why it applies none: HAS exclusion, a missing orbit or clock correction, orbit and clock from different solutions or IOD SSR, a reserved HAS navigation message, a correction not fresh at the epoch, a regional provider not allowed, a correction larger than RTKLIB applies (`CorrectionExceedsLimit`), a system with no broadcast model, no broadcast record with the correction's IODE, an invalid broadcast state, a degenerate orbit frame, or a centre-of-mass orbit that cannot be moved to the antenna phase centre. `applied_orbit_clock_solution` is its `ok()`.
- SSR orbit and clock corrections apply to QZSS satellites, against the QZSS LNAV record the IODE selects, and to BeiDou geostationary satellites, against their D2 record, as RTKLIB `satpos_ssr` applies them. Both were declined: QZSS had no broadcast model in the corrected source, and BeiDou was matched against D1 records only, which geostationary satellites do not broadcast.
- **Breaking.** The satellite clock a `BroadcastEphemeris` returns, from `position_clock_at_j2000_s`, `observable_state_at_j2000_s`, `state_by_iode_at` and so to `predict`, the PPP rows and the SBAS- and SSR-corrected sources' broadcast states, is the one RTKLIB `satposs` returns: the polynomial and the relativistic term, without the broadcast group delay (GPS and QZSS TGD, Galileo BGD, BeiDou TGD1, CNAV TGD less ISC). It subtracted that delay, which is a single-frequency L1/E1/B1 term, so an ionosphere-free PPP solve on broadcast orbits and clocks carried it in every satellite clock. `EphemerisSource` and `ObservableEphemerisSource` gain `single_frequency_group_delay_s`, `None` by default; `BroadcastEphemeris::single_frequency_group_delay_s` returns the delay of the record the clock came from, and the SBAS-corrected, SSR-corrected, scenario and SPP-assembly sources forward or form it (an SSR-corrected state, RTCM SSR or Galileo HAS, returns the delay of the record the orbit correction names, as RTKLIB `pntpos` applies the TGD whatever the ephemeris; HAS SIS ICD 7.4 has the HAS code biases replace it, which the SPP, DGNSS and tightly coupled code models do not apply). The SPP model, the DGNSS base-station correction model and the tightly coupled single-frequency code model subtract it from the clock, as RTKLIB `pntpos` subtracts it from a single-frequency pseudorange (`prange`: `P1 - TGD`), so this change leaves a single-frequency broadcast SPP solution as it was: the clock less the delay is the previous clock bit for bit. SPP on ionosphere-free code applies no delay, as `prange` applies none under `IFLC`. The GLONASS single-frequency term RTKLIB applies from `dtaun` is not applied, as before; the store keeps no `dtaun`. `broadcast_comparison`'s raw clock statistics move by `c·TGD` per satellite, the precise clock carrying none, and `ephemeris::sample` clocks of a broadcast source change the same way. `EphemerisSource::position_clock_group_delay_at_j2000_s`, `ObservableEphemerisSource::observable_state_group_delay_at_j2000_s`, `IssueAwareBroadcast::state_group_delay_by_iode_at`, and `SsrCorrectedEphemeris::corrected_state_with_group_delay` (and the owned form) return the state and its group delay from one evaluation, so the SPP transmit-time iteration evaluates an SSR- or SBAS-corrected state once per step; an SBAS-corrected state's delay is that of the record its clock came from, by the long-term correction's IODE where one applies. The scenario transcript folds each group-delay query into the digest under its own tag, so the digest of a run on a broadcast source changes, its hashed clock no longer carrying the TGD.
- **Breaking.** The SPP, DGNSS and tightly coupled code models apply the relativistic clock term RTKLIB `peph2pos` applies to a precise product's clock for positioning, `-2 r·v / c / c`, with `v` the difference of the interpolated positions at the epoch and 1 ms later over 1 ms, the step added to the fraction of a second as RTKLIB `timeadd` adds it. SP3 and RINEX CLK clocks leave that periodic term to the user, and these models applied none. `EphemerisSource` and `ObservableEphemerisSource` gain `clock_relativity_s`, returning a new `ClockRelativity`: `NotApplicable` (the default, for a clock that needs no term), `Term(seconds)`, or `Unavailable` when the term cannot be formed, as within 1 ms of the end of the product's coverage, where the 1 ms step leaves it. `Sp3`, `PreciseEphemerisInterpolant`, `MmapPreciseEphemerisInterpolant` and `PreciseEphemerisSamples` return the term, and the SPP-assembly, staleness, scenario and fusion wrappers forward it (the transcript under its own tag). `EphemerisSource` also gains `clock_relativity_for_state_s`, the same term for a state the source has just returned, which a precise source forms from that state's position and the position 1 ms later, interpolating once where `clock_relativity_s` interpolates twice; it defaults to `clock_relativity_s`. An SPP solve asks its source once for each satellite's state and term at each transmit epoch and reuses the answers across selection, the trust-region probes and the final geometry, where it asked again at every probe, so its results are unchanged. SPP and DGNSS decline a satellite whose term is `Unavailable`, and the tightly coupled code model returns `NoEphemeris` for it, as RTKLIB `peph2pos` fails there. The sources' states keep the product clock as written, so sampling, record and batch access are unchanged, and the PPP rows keep adding their own term under `sat_clock_relativity`. SPP, DGNSS and tightly coupled solutions on precise sources move by metres to tens of metres (ZIM2: 18.9 m to 1.3 m RMS from the ITRF2020 truth). `broadcast_comparison` adds the term to the precise clock it compares a broadcast clock with, so its clock statistics move by it; the reference day's raw GPS clock RMS is 0.69 m, 0.64 m with the clock datum removed.
- **Breaking.** `SolveInputs` and `StaticEpoch` gain `pseudorange_code`, a new `PseudorangeCode`: `SingleFrequency` (the default) or `IonosphereFree`. The broadcast group delay applies to single-frequency code only, as RTKLIB `prange` applies the TGD to `P1` and none under `IFLC`. The PPP auto-initialisation code seed passes `IonosphereFree`, its float epochs carrying ionosphere-free code; on a broadcast source it applied the delay to that code.
- RTCM SSR corrections apply to GLONASS satellites as RTKLIB `satpos_ssr` applies them: to the broadcast record whose `tb` (the 15-min index of its reference epoch in UTC + 3 h, as RTKLIB `readrnx` forms a GLONASS IODE) the correction's IODE names, with that record's `geph2pos` position, its 1 ms forward-difference velocity for the correction axes, and its clock `-TauN + GammaN·tk` with no relativistic term, plus the clock correction over c. The record's reference epoch lies within 1800 s of the epoch, RTKLIB `selgeph`'s `MAXDTOE_GLO`. They were declined.
- BeiDou SSR orbit corrections name their record by the IOD IGS SSR v1.00 defines for BDS (IDF012), `mod(toe/720, 240)` of the BDT `toe`, read from the low eight bits of the transmitted issue, not by the record's AODE, which matched no real stream: real SSRA03IGS0 1261 frames carry 70 in those bits for every satellite at BDT `toe` 223200 s. RTKLIB compares the stream's value with the AODE and so matches none either.
- **Breaking.** `ObservableEphemerisSource` gains `clock_includes_relativity`, `false` by default, stating that the source's satellite clock already carries the relativistic clock term. `BroadcastEphemeris`, `SsrCorrectedEphemeris`, `SsrCorrectedEphemerisOwned`, `SbasCorrectedEphemeris` and `SbasCorrectedEphemerisOwned` return `true`; `DeclaredScenarioSource` and the scenario transcript return the wrapped source's answer. With `RangeCorrections::sat_clock_relativity` set, the PPP rows add `2 r·v / c` only where the clock in use lacks the term: a source returning `false`, or any source when a `satellite_clock` CLK series replaces its clock. They added it for every source, so a broadcast, SBAS or SSR-corrected clock took the term twice, where RTKLIB `satposs` returns one clock with the term in it and `ppp.c` adds none.

- `TecGrid` exposes immutable epoch, latitude, longitude and optional-value slices for direct access to validated grid contents.
- `TecGridXyzConversion` and `TecGridDelayXyzConversion` evaluate the regular-grid XYZ TEC and group-delay paths in steps for a caller that cannot pass the ECEF-to-geodetic conversion as a Rust closure. Preparation validates the inputs in the synchronous order and owns them without holding a grid; each step names the exact ECEF position to convert, pierce point first and receiver only after a NaN answer, and consumes the conversion with its answer and a grid reference. `regular_tec_xyz`, `regular_tec_grid_delay_xyz` and their policy variants run on the same steps, with unchanged signatures, results, error order and callback count.
- IONEX retains a declared RMS map stack whose nodes are all missing through parsing, whole-grid sample construction and serialization, keeping it distinct from a product that declares no RMS maps.
- **Breaking.** IONEX map epochs convert through one exact whole-second contract shared by sample construction and grouping, epoch validation, the diurnal day shift, the J2000-second view, slant map-time evaluation and writing. Integer-nanosecond epochs divide in `i128`, and a split Julian date is read as the whole second its two parts sum to in exact arithmetic, or as the whole second an encoded residual day fraction names on a boundary that names one itself, so a split is taken for the epoch its parts state whichever boundary they use, epochs past the 53-bit `f64` integers and at the `i64` bounds keep every second, and nothing is rounded or saturated. An epoch that names no whole second, including a fractional one previously accepted as its rounded neighbour, is refused as `EpochNotRepresentable`, the writer refuses it rather than emitting an epoch the product does not hold, and a map epoch whose civil year no `I6` epoch field can hold is refused by name before the civil decomposition rather than overflowing it.

- Slant map-time bracketing and blending take whole-second differences instead of projecting each map time through `f64` first, so a product whose map times are past the 53-bit integers interpolates across them instead of collapsing adjacent maps onto one time or leaving the weight undefined, and a bracket spanning the whole epoch axis cannot overflow. Delays on ordinary products are unchanged bit for bit.

- `TdmMetadata` gains strict and policy-aware construction and atomic replacement from ordered raw fields and positioned comments, returning every typed departure. Writer validation derives time system and range units from those fields rather than stale convenience properties.
- **Breaking.** TDM writing refuses header, metadata and data comment positions or ordering that cannot be emitted unchanged instead of moving or omitting those comments silently.

- **Breaking.** `ObsLeapSeconds` retains its optional raw time-system identifier and no longer implements `Copy`. Readers and writers preserve blank versus explicit GPS and validate BDS/BDT against the RINEX version. Downgrades that cannot state that time system fail by name; intermediate blank numeric fields keep their fixed positions.

- **Breaking.** RINEX observation downgrade refuses a conversion that changes a modeled physical carrier frequency with `ObservableNotRepresentable`. Modern BeiDou B1C cannot be relabeled as B1I in version 2; RINEX 3.02 B1I I/Q/X observations retain their carrier when renamed, including event-declared lists and cycle slips.

- SP3 readers use the defined epoch columns while retaining compact epoch compatibility. Valid clocks with missing orbit coordinates survive reading, writing, datum alignment and merging without creating orbit interpolation samples. `Sp3ClockRecord` and clock-record accessors expose the retained clock, flags and associated velocity/rate fields.
- **Breaking.** `Sp3::to_sp3_string` returns `Result<String, Sp3WriteError>`. Every numeric field is checked by reading the column back the way the parser reads it and requiring the stored value bit for bit, and a value the columns cannot state, a value that would read back as one of the format's absence sentinels, or text that would not survive the reader's trim is refused by name instead of rounded, shifted or dropped. `Sp3Header` retains the data-used and file-type descriptors and the `%f` bases it read, and the writer states them back rather than writing constants of its own. The first `%f` line's two base fields are now read rather than counted, so a value present there that is not a finite number is a parse error that fails the file instead of an ignored descriptor line.
- **Breaking.** An SP3 epoch record is written only when it restates the instant the product holds. The emitted calendar fields are read back through the same civil conversion the parser applies and compared for exact value, with no numerical or physical tolerance; an epoch that no record states is `Sp3WriteError::EpochNotRestatable`, naming the epoch and how far the record would move it. Epochs read from a file, including a UTC-like `23:59:60` leap-second label, are written back unchanged. An epoch held as integer nanoseconds (`InstantRepr::Nanos`) is read as nanoseconds from the J2000 origin in its own scale, the convention `julian_date_from_instant` documents and the IONEX and RINEX clock writers read, and is written as the calendar record that count names, decomposed in integer arithmetic; it was written as 2000-01-01 00:00:00 whatever its count. A count that is not a whole number of the 10-nanosecond ticks the seconds field states is `EpochNotRestatable`, never rounded. SP3 interpolation and sample sources read such an epoch on the same axis as a parsed one, one node-axis rule serving both representations near a whole second; interpolation refused it as out of range.
- **Breaking.** The SP3 writer refuses a header satellite with no `01`..`99` token that reads back as itself, as `Sp3WriteError::SatelliteNotRepresentable`, rather than writing `G00` for a `prn` of 0 that bypassed the constructor, which would come back skipped. A `prn` of 100 or more, previously `TextTooWide`, is reported the same way.
- An SP3 `V` record carrying a velocity or clock rate with no `P` record for its satellite at that epoch is counted in `skipped_records` instead of being dropped silently. A `V` record holding only the missing-velocity and bad-clock-rate sentinels, the line the writer emits for a satellite absent at that epoch, is not a skip.
- **Breaking.** SP3 merge position agreement metrics and `CellProvenance.position` are optional when no orbit exists. Contributor coverage counts sources providing either position or clock, without counting the same source twice. Output products continue to omit velocities and clock rates.

- Bias-SINEX reports corrupted optional sigma, slope and slope-uncertainty fields and unknown bias modes through typed diagnostics. Blank optional fields remain absent.
- CODE DCB retains the complete receiver station text and constellation while normalized lookup keys continue to resolve it. Missing RMS stays absent, independently of measured zero or signed values.
- **Breaking.** CODE DCB writing refuses nonfinite values, field overflow, precision loss and station text that cannot survive fixed-column readback.
- **Breaking.** A Bias-SINEX product keeps every line it reads as its authority: the 74-column header line, the `%=ENDBIA` footer, comments, `FILE/COMMENT`, `INPUT/ACKNOWLEDGMENTS`, `BIAS/RECEIVER_INFORMATION` and unknown blocks with their bodies, and solution rows it could not read, each with its line ending and, for a line that is not valid UTF-8, its exact bytes. `write_bias_sinex` restates an unedited product byte for byte, and refuses with `BiasError::InvalidUtf8Line` a product holding a line a `String` cannot carry; `write_bias_sinex_bytes` restates it. The writer used to emit a short `%=BIA 1.00` header, no footer, a count after `+BIAS/SOLUTION`, every clock reference twice, sorted description rows and a generated `DESCRIPTION GENERATED` reference row, and to drop comments and optional blocks. `source_lines()`, `skipped_lines()`, `line_counts()` and `notices()` expose the lines, their roles, a count of every physical line and the non-fatal findings (`BiasNotice`).
- **Breaking.** `BiasSet::parse_bias_sinex` is strict: it refuses with `BiasError::Departure` a file that departs from something Bias-SINEX 1.00 states explicitly (`BiasDeparture`): a header line that is not the section 4.1 layout, a header mode that differs from `BIAS_MODE` or a number of estimates that differs from the solution rows (section 4.1), a missing footer or any line after it, a blank one included, an unclosed, unopened, mismatched or nested block, a missing mandatory block, a block section 2.1 does not allow, text after a block name such as the `+BIAS/SOLUTION` count earlier versions of this library wrote, a missing `BIAS_MODE` or `TIME_SYSTEM`, a `BIAS_MODE` other than `ABSOLUTE` or `RELATIVE`, and a `TIME_SYSTEM` label other than a RINEX system flag, `UTC` or `TAI` (section 4.6). A version other than `1.00` returns `UnsupportedVersion`, where every token starting with `1` was accepted before. `parse_bias_sinex_with_policy` with `BiasReadPolicy::Lenient` reads such a file, any version included, and reports each departure as `BiasNotice::Departure`.
- **Breaking.** `BiasSetHeader` holds `sinex` (the header line fields: version, creating agency, creation time, data agency, solution start and end, mode and estimate count), `file_reference` and `description` as ordered `BiasInfoRow`s that keep repeats and internal spacing, and `dcb_meta`. `agency`, the `description` map with its generated `_G`/`_E` clock-reference keys and `DCB_PAIR`, and `declared_bias_count` are removed; `description_value`, `description_values` and `file_reference_values` read the rows. A header count that differs from the solution rows and a header mode that differs from `BIAS_MODE` are reported.
- **Breaking.** `BiasSet` fields become read-only accessors: `mode()`, `time_scale()`, which returns `Option<TimeScale>`, `time_system_label()`, `clock_reference()` and `header()`. A lenient read of a product without `TIME_SYSTEM` leaves it without a time scale, where GPS time was assumed; a label naming no scale and a repeat with another meaning also leave it without one and are reported, where the previous declaration was kept or the last one won. `S` reads as GPS time, as RINEX tags SBAS data, and `I` reads as GPS time, as RTKLIB and the SP3 reader treat IRNSS system time. A lenient read maps the non-standard labels `GPS`, `GPST`, `GLO`, `GAL`, `GST`, `BDT`, `QZS`, `QZSST`, `TT`, `TDB`, `TCG` and `TCB` to the scales they name. A `BIAS_MODE` or clock-reference declaration repeated with another meaning is left undetermined and reported. Labels are kept as written, so `R` and `UTC`, both read as UTC, are restated as written. `set_sinex_header` gives a set not read from Bias-SINEX a header line, and `set_dcb_meta` gives a set DCB metadata after checking every record against it.
- **Breaking.** `BiasRecord` replaces `is_phase` with `family` (`BiasObservableFamily`, from the observable code as section 4.8 states) and `unit` (`BiasUnit`, as the row states it), and gains `line`. A phase bias stated in nanoseconds, as the 376 `L` rows of the CODE daily product are, was read as a code bias; it is now a phase bias in nanoseconds. A code bias stated in cycles is skipped with a typed reason. A DSB or ISB pairing a code with a phase observable is kept with the family `Mixed`, which code and phase lookups do not use.
- **Breaking.** Bias lookups (`code_osb_seconds`, `phase_osb_cycles`, `code_dsb_seconds`, the receiver and satellite-receiver variants, and `code_bias_model_m`) return `BiasLookup`: `Available`, which carries the value, the records it comes from and the covering records a later start overrides, `Absent`, `UnsupportedScale`, `Ambiguous` with the conflicting records, `CarrierFrequencyRequired`, `InvalidCarrierFrequency`, `CarrierFrequencyUnknown`, `UndefinedSlopeReference` or `InvalidEpoch`, where `None` stood for all of these. `phase_osb_cycles` takes the carrier frequency, which converts a phase bias stated in nanoseconds; without it that lookup returns `CarrierFrequencyRequired`, since a GLONASS FDMA carrier depends on the satellite's channel. Records tied on the latest covering start that differ in value, stations a queried identifier corresponds to with different values, and parallel DSB records that differ in value are ambiguous, where the last row in file order or `None` was returned. Two records, or two stations' answers, differ in value when their stated values and slopes differ as exact decimals, or, where the text is not kept, as for a set built in code, when their values at the query differ under `==`. Validity epochs are ordered as instants, so `D:86400` and `(D+1):00000` start at the same time. Records are indexed by bias kind as well as observables, so an ISB and a DSB on the same pair, as in example A.5.2 of Bias-SINEX 1.00, no longer overlap. Parallel DSB records between the same observables that differ in value are ambiguous; routes through different observables are compared exactly as functions of time, their stated slopes and their stated `value - slope * t_ref` each closing as exact decimals, or, for a set built in code, within the rounding bound of their sums; and the route first in observable order gives the value. The shortest routes are resolved as a graph over observables built from the hop counts to both ends, with parallel records grouped per hop, so the work grows with the size of that graph and not with the number of routes; a conflict names every record on the graph.
- **Breaking.** Bias-SINEX station text is kept as written, nine characters and case included, and `BiasTargetKey` receiver stations are trimmed and uppercased without being cut to four characters. A station query matches the named station exactly. Only when the product names no such station do other identifiers answer: a bare legacy four-character code and the nine-character identifiers or code-plus-DOMES names carrying it, in either direction, and the spellings of one code and DOMES number with and without a blank. A nine-character identifier never answers for another one, nor for a code-plus-DOMES name, so a CODE DCB receiver named `ALGO 40104M002` no longer answers a query for `ALGO00CAN`. Two nine-character stations with the same first four characters, such as `ABMF00GLP` and `ABMF00FRA`, were one key, and the CODE DCB product's `NIST` and `NIST 49507M002` were combined the same way.
- **Breaking.** `write_code_dcb` refuses, with `BiasError::DcbRecordMismatch`, a record the DCB metadata does not describe: observables other than the ones the metadata pair maps to, validity other than the metadata month, an SVN, a slope or a slope uncertainty. It also refuses a set on another time scale than the metadata's with `BiasError::UnsupportedTimeSystem`, and GLONASS time the same way, since version 2.1.1 wrote it as `R`, which reads as UTC. TT and TDB titles, which 2.1.1 wrote but read back as GPS time, now read as TT and TDB. A set read from CODE DCB is written back as its source lines, byte for byte through the new `write_code_dcb_bytes`; the writer used to regenerate the title and headings and add a system column to system-less receiver rows. A generated title states UTC as `UTC`, where it wrote `R`. A title in the generated shape `# DCB <pair> <YYYY-M[M]> <label>` states its time system in the label: `G`, `E`, `C`, `J`, `UTC`, `TAI`, `TT`, `TDB`, `TCG`, `TCB`, and `R` as UTC, as version 2.1.1 wrote it; the writer states `TT` and `TDB`. The constellation names `GPS`, `GPST`, `GLO`, `GAL`, `GST`, `BDT`, `QZS` and `QZSST` are read as the scales the lenient Bias-SINEX reader maps them to, each with a `DcbTimeSystemAlias` notice. No word of a prose title such as CODE's is read as a time system, where constellation names such as `GPS` were. A generated title with an unknown label and no options is now refused by `parse_code_dcb`, where the label was ignored and GPS time assumed; the new `parse_code_dcb_with_policy` with `BiasReadPolicy::Lenient` reads the rows, leaves the product without a time scale or DCB metadata, and reports `BiasDeparture::UnknownDcbTimeSystem`. With options, the options decide the scale under either policy, and an unknown label or a constellation name that disagrees with them is reported; only a label the writer states that contradicts the options is refused. `set_dcb_meta` on a set read from CODE DCB accepts only its current metadata, since the set restates its own title. A set read from CODE DCB is restated as its source lines whatever its metadata. DCB metadata with a year outside 0..=9999 is now refused, where December of the largest year overflowed.
- **Breaking.** PPP code-bias corrections read the receiver epoch, which is on the SP3 product's time scale, on the bias product's time scale through the crate's time-scale offsets. The epoch was taken as already on the product's scale, so for an SP3 product on GPS time every validity boundary of a UTC product was off by GPS−UTC (18 s since 2017), or 19 s for TAI. A product without a usable time scale, or one with no modelled offset to the SP3 scale, gives that observation a warning instead of failing the build; the matched clock datum is exactly zero before any time scale is needed; conflicting bias records give a `Mismatch` warning instead of `MissingMetadata`. `BiasError::UnknownTimeSystem` is removed.

- ANTEX reads and writes the fixed numeric columns from version 1.4, retaining blank PCV cells at their declared zenith positions and extending rows through the declared grid endpoint.
- **Breaking.** `Antex::encode` returns `Result<String, AntexError>` and refuses field overflow, precision loss, unreconstructable sample coordinates, and disagreement between public antenna fields and retained validity intervals. Representable signed zero is preserved.
- **Breaking.** ANTEX retains every record the format defines and keeps absent records absent. `Antex::header` holds `ANTEX VERSION / SYST`, the `PCV TYPE / REFANT` calibration type and reference antenna, so relative values can be told apart from absolute ones, the header comments and whether `END OF HEADER` is present. Each `Antenna` keeps its `METH / BY / # / DATE` records, its comments, including those before `TYPE / SERIAL NO`, and whether it carries `# OF FREQUENCIES`; `dazi_deg` is an `Option` and the `ZEN1 / ZEN2 / DZEN` values are an `Option<ZenithGrid>`. `Frequency::rms` holds a `START OF FREQ RMS` section. `Antex::outer_comments` holds comments between and after the blocks. `Antenna::frequencies` is a `Vec` in file order: a repeated frequency label keeps every section, and `Antenna::frequency`, `pco` and `pcv` refuse a label whose sections differ with `AmbiguousFrequency`. `Antex::antenna_blocks` returns the antenna blocks in file order.
- **Breaking.** `AntexDateTime` is a GPS-time instant whose fraction of a second is an exact `SecondFraction`. `VALID FROM` and `VALID UNTIL` are read by their `5I6,F13.7` columns. The seconds field accepts an `E` or `D` exponent, and every decimal it states is kept, so `59.9999999` no longer becomes `59` and `.123456789012` or `1.2345678E-9` are kept exactly. Fortran `F13.7` input and RTKLIB's `sscanf` disagree in two cases, and the reader takes a side in each: a `D` exponent is read as Fortran reads it, where `sscanf` stops at the `D`, and a mantissa without a decimal point is read as RTKLIB reads it, so `59` is 59 s where Fortran would apply the implied seven decimals. The writer states the seconds only in forms with a decimal point, which both read alike, and refuses by name a value no such form fits in 13 columns. A blank, short or malformed field, or a second of 60, which GPS time does not have, fails with `InvalidField` naming the record and field; previously a short line left the block unbounded on that side and a UTC leap-second label was accepted.
- **Breaking.** `Antex::encode` writes every record from a retained value and writes no record the source did not carry, apart from the start and end records of blocks and sections: version and system, PCV type and reference antenna, header comments, `END OF HEADER`, comments between blocks in their places, comments before `TYPE / SERIAL NO` in theirs, method records, `DAZI`, `ZEN1 / ZEN2 / DZEN`, `# OF FREQUENCIES` stating the number of frequency sections, validity bounds with their exact seconds, `SINEX CODE` after them in the format's order, antenna comments, and RMS sections. Antenna blocks and frequency sections are written in file order. A frequency label is written as `3X,A1,I2`, and one that is not a system flag and a two-column number is refused rather than run into the blank columns.
- **Breaking.** ANTEX millimetre fields convert to meters as `mm * 1e-3`, the arithmetic of RTKLIB `readantex`, so stored PCO and PCV values match that reader bit for bit. About one value in seven moves by one unit in the last place from the previous `mm / 1000`; every two-decimal millimetre value still writes back exactly.
- **Breaking.** ANTEX refuses a PCV row that would put two values on one zenith with `DegenerateGrid`: a value past the first of its row when `DZEN` is not positive, a grid position filled twice in one section, or a row read before `ZEN1 / ZEN2 / DZEN`. A `DAZI` or `ZEN1 / ZEN2 / DZEN` value that is blank or not a number fails with `InvalidField` instead of leaving `0.0`, and a once-per-block record repeated with different content fails with `RepeatedRecord`. A line outside any record, a `# OF FREQUENCIES` count that disagrees with the sections read, a frequency end record naming another frequency, a header record after `END OF HEADER`, and a block or section that its own end record does not close are counted in `skipped_records`; the block or section is kept.

- **Breaking.** RINEX navigation readers reject unknown systems, unknown version 4 ephemeris messages and malformed frame markers with named errors; lenient parsing records each refusal. Supported non-padded satellite identifiers and recognized non-ephemeris frames remain readable.
- RINEX navigation retains absent group delays separately from measured zero, including QZSS LNAV TGD. Writers emit fixed-width blanks for absent delays and unmodeled fields.
- GPS navigation fit intervals retain unknown values as `None`. RINEX 3.00–3.02 flags mean four or six hours; later positive values mean hours, while blank and zero mean unknown. Orbit selection uses a documented fallback window when the record provides no interval.

- RTCM MSM5/MSM7 readers and writers retain unavailable rough and fine phase-range rates as `None`, using the DF399 and DF404 wire sentinels. A measured zero remains `Some(0)`.
- **Breaking.** RTCM ephemeris conversion to `BroadcastRecord` rejects absent GPS, BeiDou and QZSS URA predictions and Galileo spare or NAPA SISA values instead of inventing an accuracy in metres. Raw RTCM messages retain those indices for lossless encoding.

- **Breaking.** `seconds_of_week_from_calendar` returns `Option<f64>` and rejects invalid month, day, hour, minute and second fields. Weekday calculation uses the Gregorian 400-year cycle to handle negative years and the full `i64` year range without overflow.
- **Breaking.** `week_from_calendar` returns `None` for invalid calendar dates.
- **Breaking.** SBAS EMS and RTKLIB log readers reject candidate records with malformed fields, invalid dates, unsupported PRNs or non-hexadecimal payloads. Odd-length hexadecimal payloads are rejected instead of inventing the final four bits. Non-record header lines remain readable.
- **Breaking.** SBAS EMS reading follows the blank-separated record layout specified by the EGNOS Message Server User Interface Document (E-RD-SYS-E31-011-ESA Issue 2 Revision 0, section 3), including the message-type field and runs of spaces or tabs. Standard records are no longer skipped as unrecognized lines, and a truncated or otherwise malformed one fails by name rather than disappearing. A line without a comma is recognized as a record on either of two independent signs, a leading decimal PRN field or six decimal calendar fields, so a record with a malformed PRN and a record with a malformed or truncated calendar both report the offending field instead of passing for a header line. Textual column headers, `#` comments, prose and blank lines are still ignored: a line without a comma whose first non-blank character is `#` is recognized as a comment before any record classification, so it stays ignored however numeric its remaining fields look, while a line beginning with a bare decimal number is reserved for data records and read as one. Only a leading `#` marks a comment, so a `#` written after the fields of a data record is not stripped as a trailing comment. Comma-separated compatibility lines, two-digit and four-digit years, and the 29-byte body and 32-byte framed forms are unchanged. The message type is required to be an integer but is still not retained, and the UTC time stamps of pre-Issue 2 EMS files are not recognized.

- **Breaking.** `Tdm` and `TdmMetadata` hold `comments: Vec<TdmComment>` rather
  than `Vec<String>`, preserving the position of header and metadata comments
  among fields. Comments are written back in their original position rather than
  gathered to the top of their block. A header or metadata comment positioned
  away from the start of its block (CCSDS 503.0-B-2 4.5.2 a), 4.5.2 b)) is
  refused under strict policy with `TdmError::KeywordOutOfOrder` and emitted as
  `TdmDeparture::KeywordOutOfOrder` when `keyword_order` is forgiven.
- A comment's text retains leading whitespace (indentation) following the
  required single space after `COMMENT` (CCSDS 503.0-B-2 4.5.3). Trailing
  whitespace at the end of a comment line remains insignificant (4.2.9). A bare
  `COMMENT` line represents an empty comment and encodes as a bare `COMMENT`
  line.
- **Breaking.** A timetag carrying the `Z` time code terminator alongside a
  `TIME_SYSTEM` other than `UTC` is refused under every policy with
  `TdmError::MalformedEpoch`. CCSDS 503.0-B-2 4.3.9 permits `Z` only for UTC;
  declaring another time system while suffixing with Zulu specifies an instant
  it is not. None of the 53 files in the test corpus carry `Z` alongside a
  non-UTC time system.
- Timetag comparison and uniqueness keys for tracking data records (CCSDS
  503.0-B-2 3.4.10, 3.4.11) are keyed on discrete calendar day and clock
  components (`day`, `hour`, `minute`, `second`, and fractional digits as an
  aligned 128-bit integer) rather than a collapsed second count of the day.
  This avoids key collisions across leap seconds: under `GLONASS`, records at
  `02:59:60` and `03:00:00` on the same day order chronologically and remain
  distinct rather than collapsing into a duplicate record. Under `UTC`,
  `23:59:60` and the following day's `00:00:00` likewise order without aliasing.
- **Breaking.** A timetag carrying a second of `60` is refused under every
  policy with `TdmError::MalformedEpoch` unless it is placed at `23:59` under
  `UTC` or `02:59` under `GLONASS`. CCSDS 503.0-B-2 4.3.9 and CCSDS 301.0-B-4
  ASCII Time Code A and B permit a second of 60 only for a leap second;
  GLONASS time tracks UTC(SU) + 3 hours, placing the leap second at 02:59:60,
  while continuous scales (such as `GPS`, `GST`, and `TAI`) have no leap
  seconds. The check deliberately verifies only the scale's clock reading
  rather than validating against a historical IERS leap-second table that
  would age. Previously, a second of 60 was accepted at any minute and under
  any time system.
- **Breaking.** A timetag whose fractional seconds field exceeds thirty-eight
  decimal digits is refused under every policy with `TdmError::MalformedEpoch`.
  Thirty-eight digits is the widest fractional part the 128-bit epoch key can
  represent without loss (10^38 - 1 < 2^128); timetags beyond that length are
  refused because the key cannot distinguish a longer fraction, not because
  the CCSDS standard forbids it.
- **Breaking.** `tdm::encode_kvn` and `tdm::encode_kvn_with_policy` enforce the
  reader's rules over what they are about to write, refusing a value by name
  under `TdmWritePolicy::strict()` and reporting a named departure under a
  policy that forgives that axis. The writer previously checked only line caps
  and character sets, so a caller-built message carrying structural errors,
  records out of chronological order (3.4.10), duplicate records (3.4.11),
  keywords out of table order (3.2.3 and 3.3.1.8), missing mandatory keywords
  (3.1.3, 3.3.1.7, Table 3-2, Table 3-3), a `PATH` naming an undefined
  participant (3.3.1.9), indexed keywords outside Table 3-3 range, an empty
  mandatory value (4.3.1), or a malformed timetag (4.3.9) was written out into
  a non-conforming file. A data-section comment after the first record
  (4.5.2 c)) is now refused under strict policy with
  `TdmError::KeywordOutOfOrder` and emitted as `TdmDeparture::KeywordOutOfOrder`
  when `keyword_order` is forgiven. `TdmWritePolicy::as_read` translates the
  write policy to the reader's vocabulary for mirrored validation.
- `tdm::encode_kvn` serializes data section comments in an in-step linear walk
  `O(records + comments)` rather than scanning every comment for each record.
- Display formatting for `TdmError::KeywordOutOfOrder`,
  `TdmWarning::KeywordOutOfOrder`, and `TdmDeparture::KeywordOutOfOrder`
  distinguishes data section comments from header and metadata keywords, citing
  placement at the beginning of the section per CCSDS 503.0-B-2 4.5.2 rather
  than table order.
- **Breaking.** `tdm::encode_kvn` and `tdm::parse_kvn` refuse a keyword repeated
  in one header or metadata block with different values using the new
  `TdmError::ConflictingKeyword`. CCSDS 503.0-B-2 4.2.5 a) gives each keyword "a
  single value assignment", and 3.2.3 and 3.3.1.8 give it one place in its
  table's order; choosing between two values that disagree would be inventing
  data, which no policy forgives.
- `TdmWritePolicy` gained `repeated_keywords: TdmLeniency`. A keyword written
  twice in one block with the same value violates CCSDS 503.0-B-2 4.2.5 a); the
  writer refuses it under `TdmWritePolicy::strict()` with the new
  `TdmError::RepeatedKeyword` and emits `TdmDeparture::RepeatedKeyword` when
  forgiven. The reader has no policy axis for repeated keywords because no file
  in the 53-file corpus repeats one; it takes identical repeats unconditionally
  and reports `TdmWarning::RepeatedKeyword`.
- **Breaking.** `TdmError::MalformedEpoch`, `TdmError::KeywordOutOfOrder`, and
  `TdmError::EmptyValue` carry `line: Option<usize>` in place of `line: usize`.
  The writer raises each with no input line to point at when validating
  caller-built messages. A read fills `line` with `Some` and the input line number.
- `tdm::encode_kvn_with_policy` writes a TDM under a `TdmWritePolicy`,
  returning the text together with the departures from CCSDS 503.0-B-2 it
  emitted as `TdmDeparture` values. The default emits none, so `tdm::encode_kvn`
  is unchanged and refuses a value it cannot write conformingly. A field set to
  `TdmLeniency::Forgive` lets the writer emit one departure and names it, so a
  caller asking for a non-conforming file is told exactly what makes it one. The
  set mirrors what `TdmPolicy` forgives on the way in, in the same vocabulary,
  so a message read leniently can be written back by asking for the same
  departures. Nothing outside that mirror is emittable under any policy: a field
  keyed `COMMENT`, a key holding an equals sign or whitespace, a comment
  carrying a newline, a value that does not parse as its keyword's type. Those
  produce a file that reads back as something other than what was written, which
  no policy can make correct.
- **Breaking.** `tdm::encode_kvn` refuses a line it would write that departs
  from CCSDS 503.0-B-2 4.2.1: one holding a character outside printable ASCII,
  or one over 254 characters. Both reach the writer from a message read under a
  lenient `non_printable` or `long_lines`, since a character inside a comment or
  a free-text value is part of the value and a long value keeps its length, and
  neither can be shortened or dropped without losing what the value says. Under
  a matching `TdmWritePolicy` the writer emits the line and names it as
  `TdmDeparture::NonPrintableCharacter` or `TdmDeparture::LineTooLong`. Both
  departures existed and neither was ever produced, so a message carrying either
  was written non-conforming and unreported.
- **Breaking.** `TdmError::NonPrintableCharacter` and `TdmError::LineTooLong`
  carry `line: Option<usize>` in place of `line: usize`, and each gained
  `keyword: String`. The writer raises both with no input line to point at, and
  the keyword is the locator it does have: the first token of the line it built.
  A read fills `line` with `Some` and the keyword with the offending line's
  first token.
- **Breaking.** A TDM whose last line carries no terminator is refused with the
  new `TdmError::UnterminatedFinalLine`, and forgiven under a lenient
  `final_terminator`. CCSDS 503.0-B-2 4.2.11 terminates every line, the last one
  included; 13 of the 53 public files gathered for this audit end without one,
  10 of those indent with tabs as well, and seven read once both are forgiven.
  None of the 53 turns on the terminator alone, since the other six are refused
  for what they say rather than for how they end, so the axis earns its place as
  the second permission those seven need and on the class generally.
  `tdm::encode_kvn` terminates its last line, which it did not: every message
  the writer produced ended unterminated, so sidereon
  emitted the departure it now names. The missing terminator is reported behind
  every failure about what the message says: an unclosed block, an absent
  `CCSDS_TDM_VERS`, `CREATION_DATE` or `ORIGINATOR`, a version outside the `x.y`
  form, and a message with no segment. A character outside printable ASCII and a
  line over 254 characters stay ahead of those, since each names a position in
  one line and explains how the rest of that line reads.
- **Breaking.** `tdm::encode_kvn` refuses a field or comment the KVN form
  cannot carry, with the new `TdmError::Unwritable` naming the keyword and the
  reason. `TdmField` and the comment vectors are public, so a caller can hold a
  key that is empty, holds an equals sign, or is padded with whitespace, a value
  padded the same way, or either carrying a line terminator; each was written
  out and read back as a different value, which is the defect this work exists
  to close. The writer also checks keyword membership per section as the reader
  does: the mandatory-keyword check looked for a `PARTICIPANT_` prefix, so a
  caller-built `PARTICIPANT_9` satisfied it and was written out.
- **Breaking.** A TDM data-section comment keeps its place. `TdmDataSection`
  holds `Vec<TdmComment>` rather than `Vec<String>`, each carrying the index of
  the record it precedes, and the writer puts each one back where it was read.
  Comments were gathered to the top of the block on write, so a caller who read
  a file, changed one record and wrote it back got a rearranged file; nothing
  reported the move. CCSDS 503.0-B-2 4.5.2 c) puts a data-section comment
  between `DATA_START` and the first record, so one after a record is refused
  with `TdmError::KeywordOutOfOrder` naming the line, and forgiven under a
  lenient `keyword_order` with the same warning. Keeping the position is what
  makes the forgiven message write back to the bytes it came from.
- **Breaking.** TDM keywords out of the order tables 3-2 and 3-3 fix are
  refused with the new `TdmError::KeywordOutOfOrder`. 3.2.3 and 3.3.1.8 make
  that order binding and nothing checked it, so a header comment written after
  `ORIGINATOR`, where 4.5.2 a) puts it before `CREATION_DATE`, read as if it
  were in place. Order changes no value, so it is forgivable: a lenient read
  takes the message and reports each keyword out of place by line. An indexed
  keyword ranks where its base does, so `PARTICIPANT_2` beside `PARTICIPANT_1`
  is in order whichever comes first. Seven of the 32 producer files among the 53
  gathered for this audit deviate, three in the header and six in metadata; none
  of the 21 annex examples does, so this is a place the standard and practice
  have parted company rather than one where the standard contradicts itself.
- **Breaking.** A TDM `PATH` naming a participant index its segment does not
  define is refused with the new `TdmError::UndefinedParticipant`. A path entry
  is a participant number, and one that resolves to nothing left the
  measurements it describes belonging to no participant, with the reader
  carrying the path on regardless. It is refused under every policy, lenient
  included, since choosing which participant was meant would be inventing one.
  A gap in the indices is untouched: CCSDS 503.0-B-2 3.3.1.9 requires them to
  differ, not to run consecutively, so `PARTICIPANT_1` beside `PARTICIPANT_3`
  with nothing pointing into the gap stays legal. No public file on hand carries
  a dangling reference.
- **Breaking.** `TdmError` and `TdmWarning` carry one payload convention. A
  keyword is `keyword: String` in every variant, whether this crate named it or
  read it from the message; it was `key`, `field` or `keyword` by turns, and
  `&'static str` in the variants this crate named and `String` in the ones it
  read, so a caller rendering an error had to know which. A label this crate
  classifies with rather than reads, `section` and `detail`, stays
  `&'static str`. Each variant names where the problem is with the most specific
  locator meaningful in both directions: `line` where only the reader can raise
  it, `line: Option<usize>` where the writer raises the same failure with no
  input line, and `segment` where the problem belongs to a segment. The
  `#[non_exhaustive]` annotation makes a later variant additive but does not
  make changing an existing payload free, which is why this lands with the rest
  of the breaking work rather than after it.
- **Breaking.** An absent `CCSDS_TDM_VERS` reports `TdmError::MissingKeyword`
  like every other mandatory keyword, and `TdmError::MissingVersion` is gone. It
  is one of the keywords table 3-2 marks mandatory, and a caller asking which
  mandatory keyword a message lacks should not need a second match arm for the
  one that happens to come first. `TdmError::InvalidVersion` carries the line it
  was read from, as every other parse error does, or `None` for a value a caller
  built that no input produced. The version was also filtered for emptiness
  before being reported absent, which became unreachable once an empty value was
  refused at the line that gives it.
- **Breaking.** TDM tracking data records are read by the timetags CCSDS
  503.0-B-2 4.3.9 defines, and ordered and deduplicated by them. The epoch was
  kept as a raw string and never checked, so any text passed and no record could
  be placed in time. Both forms, `YYYY-MM-DDThh:mm:ss[.d->d][Z]` and
  `YYYY-DDDThh:mm:ss[.d->d][Z]`, are read and compare against each other, so a
  message may write either; a timetag outside them is the new
  `TdmError::MalformedEpoch`. 3.4.10 requires each keyword's records to be in
  chronological order and 3.4.11 requires each keyword and timetag pair to be
  unique; neither was checked, and a repeat passed through with both values kept
  and nothing saying so. They are now `TdmError::RecordsOutOfOrder` and
  `TdmError::DuplicateRecord`, both forgivable: a data section is a sequence
  rather than a set of keyed slots, so a lenient read keeps both records in file
  order and warns, inventing nothing. Figure E-17 needs exactly that, giving
  `RCS` twice at `2011-05-11T10:26:33.7008` with different values. The writer
  refuses a repeat whatever the reader forgave, so a forgiven message is never
  written back in a form the standard forbids. `TdmPolicy::strict` is a constant
  form of the default, for callers building a policy in a `const`.
- **Breaking.** A TDM keyword outside the table for its section is refused.
  3.2.3 says "Only those keywords shown in table 3-2 shall be used in a TDM
  Header" and 3.3.1.7 says the same of table 3-3 and a metadata section; both
  catch-alls accepted anything and wrote it back, so a misspelled keyword
  travelled through the reader carrying data whose meaning nothing defines. It
  is now the new `TdmError::UndefinedKeyword`, naming the line, the keyword and
  the section. This is refused under every policy, lenient included, since
  reading it would mean inventing what it means. `EPHEMERIS_NAME` is taken
  unindexed as well as indexed: table 3-3 lists only `EPHEMERIS_NAME_n`, but
  figure E-17 writes the bare keyword and the annex I summary sheet lists it
  bare five times. The four section markers join `COMMENT` as keywords 4.2.5 c)
  excepts from the KVN syntax, so `META_START = 1` and its three companions are
  refused as malformed lines on read and as `TdmError::KeywordNotAssignable` on
  write, where only `COMMENT` was caught before.
- **Breaking.** TDM indexed keywords are bounded by the ranges their tables
  give. Table 3-3 indexes `PARTICIPANT_n` with n = {1,2,3,4,5} and 3.3.1.11 caps
  a segment at five participants, and the table defines `PATH`, `PATH_1` and
  `PATH_2` and no other index; any suffix that fit a `u8` was accepted, so
  `PARTICIPANT_0`, `PARTICIPANT_99` and `PATH_03` all parsed and wrote back out.
  A suffix outside the range is refused with `TdmInputErrorKind::InvalidIndex`,
  as the data keywords already were. A padded suffix such as `PARTICIPANT_01` is
  refused on the same footing: the table writes the indexer as a single digit,
  and reading `01` as 1 gave one index two spellings that the writer then
  emitted unchanged. 3.3.1.9 says "The indexer shall not be the same for any two
  participants in a given Metadata Section"; both were kept and the second
  silently shadowed the first wherever an index is resolved. Two participants
  sharing an indexer is the same keyword written twice, so it is refused as
  `TdmError::ConflictingKeyword`, naming the line and both values; an identical
  repeat reports `TdmWarning::RepeatedKeyword` and yields one participant.
- `tdm::parse_kvn_with_policy` reads a TDM under a `TdmPolicy`, returning the
  message together with the departures from CCSDS 503.0-B-2 it forgave as
  `TdmWarning` values. The default policy forgives nothing, so `tdm::parse_kvn`
  is unchanged and returns no warnings. A field set to `TdmLeniency::Forgive`
  forgives a departure that does not change what a value means: a character
  outside printable ASCII, a keyword tables 3-2 and 3-3 mark mandatory that the
  message omits, a line over the 254 characters 4.2.1 allows, and a data section
  holding none of the records 3.1.3 requires. Nothing that
  changes what the message means is forgivable under any policy, including a
  value that does not parse, a unit contradicting table 3-5, an undefined
  keyword carrying data, a structural error, and a `COMMENT` used as an
  assignment key. The writer stays strict whatever the reader forgave: a
  leniently read message either writes back unchanged or is refused naming what
  the standard forbids, never quietly repaired. This follows the shape the IONEX
  reader uses for its own policies and warnings.
- **Breaking.** A TDM carries the records and keywords CCSDS 503.0-B-2 makes
  mandatory, or it is refused by name. Table 3-2 marks `CREATION_DATE` and
  `ORIGINATOR` mandatory, table 3-3 marks `TIME_SYSTEM` mandatory and
  `PARTICIPANT_n` mandatory with "at least one", and 3.1.3 gives each segment a
  data section of "a minimum of one Tracking Data Record"; none was required, so
  a message missing any of them parsed and wrote back out still missing it. The
  absent keyword is now `TdmError::MissingKeyword`, naming the keyword and the
  segment that wanted it, and an empty data block is
  `TdmError::EmptyDataSection`. 4.3.1 requires "A non-empty value field must be
  specified for each keyword provided"; `KEY =` was read as an empty value,
  which the modeled header fields then dropped on write so the message lost a
  keyword it had declared, and is now `TdmError::EmptyValue`. 3.2.5 gives the
  version "the form of x.y"; any text passed, and a value outside that form is
  now `TdmError::InvalidVersion`. `tdm::encode_kvn` applies the same rules to a
  value built by a caller, looking for the mandatory metadata keywords in the
  fields it writes rather than in the parsed properties beside them, so an
  encoding that would omit one is refused instead of produced.
- **Breaking.** A TDM is read in the lines and characters CCSDS 503.0-B-2
  defines. 4.2.11 terminates a line with "a single Carriage Return or a single
  Line Feed or a Carriage Return/Line Feed pair or a Line Feed/Carriage Return
  pair"; the reader split on line feeds alone, so a file written with carriage
  returns read as one long line and was refused for having no
  `CCSDS_TDM_VERS`. Each pair now ends one line rather than leaving an empty
  line behind it. 4.2.1 allows "only printable ASCII characters and blanks",
  says "ASCII control characters (such as TAB, etc.) must not be used", and caps
  a line at 254 characters excluding its terminator; none of that was checked,
  so a tab, a NUL or a typographic quotation mark travelled through the reader
  into a parsed value and back out of the writer. A line holding one is refused
  with the new `TdmError::NonPrintableCharacter`, naming the line, the column
  and the character, and an over-long line with the new `TdmError::LineTooLong`.
  Two public TDM corpora carry a right double quotation mark in a clock-offset
  comment, and those files are now refused by name rather than read.
- **Breaking.** `TdmError` and `TdmInputErrorKind` are `#[non_exhaustive]`, so a
  caller matching on either needs a wildcard arm. The CCSDS 503.0-B-2 audit adds
  failure modes as it covers more of the standard, and the annotation is what
  makes those later additions additive rather than a compatibility event each
  time. The refusal of a field whose key cannot carry a value is now its own
  variant, `TdmError::KeywordNotAssignable`, naming the key as the field holds
  it. It was reported as `TdmError::MalformedLine` carrying a line number
  counted from an encoding that is never produced, which said a line was
  malformed in a stream the caller could not look at; the distinction a caller
  needs is between a line that is not a KVN assignment and a key that the
  standard does not let carry a value at all. `tdm::encode_kvn` raises it from
  `validate_tdm`, with the whole value checked before any line is built.
- An IONEX value scales as the reference readers scale it, `field * 10^EXPONENT`,
  with the factor built from an exact power of ten rather than taken from a
  `pow` implementation, so a node does not depend on a library's rounding: `10^n`
  is exact in a double up to `n` of 22, and `1.0` over an exact power is
  correctly rounded. Every TEC, RMS and height node of the fifteen public GIMs
  for 2024 day 001 is the node RTKLIB's `readtec` holds. The writer states a
  value with a field the reader takes back as that value, so a product read from
  a file writes and reads back exactly. A value no such field reaches is stated
  as the field whose decimal is the value, and reads back one unit in the last
  place away: a product built from samples holding `0.7` was refused, since
  every field that fits `I5` gives `0x1.6666666666667p-1` where `0.7` is
  `0x1.6666666666666p-1`, and it is written and read back as that product.
- **Breaking.** An IONEX axis is read in the direction its step gives. IONEX 1
  gives an axis as "'LAT1' to 'LAT2' with increment 'DLAT'", which says nothing
  about the direction, so a file may run its latitudes south to north or its
  longitudes east to west; only a step whose sign contradicts its bounds is
  refused. `Ionex::lat_nodes_deg`, `Ionex::lon_nodes_deg` and the matching
  `TecGridSamples` fields hold the nodes in that order, the bracketing and
  clamping follow it, and the writer writes the axis records back as they were
  read. A file with an ascending latitude axis was refused for nodes "not
  strictly descending".
- An IONEX slant delay interpolates across the longitude seam of a grid that
  closes the circle. IONEX 1's example 1 runs its longitudes 0 to 355 by 5,
  covering every longitude without naming the seam twice; a query at 357.5 was
  refused as outside the coverage under the strict policy, and held at 355 under
  the hold policy, rather than interpolating between the node at 355 and the
  node at 0.
- An IONEX slant delay along a line of sight through a pole gives a value. The
  quotient that names the pierce-point longitude divides by the cosine of its
  latitude, which is zero at a pole, and the spherical-trig quotients can round
  past 1, where `asin` gives NaN; each is held inside its domain now.
- An IONEX `EXPONENT` an earlier map set stays in effect for the maps after it,
  and the map that inherits one reads at it and is reported as the new
  `IonexWarning::ExponentCarriedIntoMap`, naming the map, the exponent and the
  line that set it. IONEX 1 says of the header records that "Each value remains
  valid until changed by an additional header record", which carries an exponent
  across a map boundary; its 3-D example restates one at the start of a map
  rather than relying on the carry, so it neither needs nor contradicts the
  rule. Such a map was refused, which compounded: one map changing the exponent
  refused every later map that did not restate it. The writer still restates an
  exponent at a map start, as that example does and as RTKLIB, which reads only
  the header `EXPONENT`, needs.
- A data record inside an IONEX map holding a character outside ASCII is refused
  where it is read, naming the map, the band and the line. Such a record was
  split on whitespace instead, which can place its values at the wrong nodes
  where a field is also blank. Header text is unchanged, so the UTF-8
  `DESCRIPTION` records of `uhrg0010.24i` still read.
- IONEX reader messages count maps from 1, as a file numbers its own maps in its
  `START OF ... MAP` records, and the `INTERVAL` finding names the later map of
  the first pair spaced otherwise. A message named the first map "map 0".
- **Breaking.** `IonexHeader::maps_in_file` keeps the `# OF MAPS IN FILE` record
  a file carried, and the writer writes that value back. IONEX 1 counts every
  TEC, RMS and height map there, while CODE, IGS and UPC write the number of TEC
  maps: 25 with 25 RMS maps, 97 with 97. A product read from a file writes the
  count it came with; one built from samples writes the TEC map count, which is
  what those producers write.
- **Breaking.** `Ionex::to_ionex_string` returns `Result<String>` and refuses,
  naming it, a value, axis or header field that its IONEX field cannot hold
  exactly, and `scenario::ionex_content_fingerprint` returns
  `Result<String, ScenarioError>` because it hashes that text. The writer
  rounded every value to the header exponent without checking that it read back
  as the value held, wrote an axis step such as 0.25 degrees as 0.2, and wrote a
  field wider than its columns out of them. It now writes every value exactly.
  When one exponent does, the file has that one: the product's `EXPONENT` where
  it writes each TEC, RMS and height value as a whole number within `I5` other
  than the non-available marker `9999`, otherwise the nearest exponent that
  does, the finer of two equally near, which the product read back then has.
  Such a file has no `EXPONENT` record inside a map, so RTKLIB, which reads only
  the header `EXPONENT`, reads it too. RTKLIB places every node of a file that
  does carry those records at the right latitude and longitude, band splits
  included, but scales each value by the header exponent, so it reads the values
  of such a file as other numbers. Otherwise the header keeps the product's
  `EXPONENT`, an `EXPONENT` record before a band record gives each data block an
  exponent that writes it exactly, a latitude whose values no one exponent
  writes is split into band records over runs of its longitudes, and a map
  restates the exponent where the map before it left another in effect. Only a
  value that no exponent writes exactly is refused. A text field is written when
  it reads back as itself: within its columns, counted in bytes as the reader
  takes them, without control characters or the blanks the reader trims, so the
  UTF-8 `Hernández` in a `DESCRIPTION` of `uhrg0010.24i` is written back.
- **Breaking.** An IONEX slant delay maps vertical TEC to the line of sight with
  the single-layer `1/cos(z')` at the shell height whatever the product's
  `MAPPING FUNCTION` declares, and the new
  `IonexSlantDelayStatus::assumed_mapping` names the case a product declaring
  anything but `COSZ` falls in, as the new `IonexAssumedMapping`, while
  `IonexSlantRefusal::MappingFunction` carries the declaration itself, as the
  new `IonexMappingDeclaration`: `Declared(function)` for the record the product
  carries, `Absent` for a product with no record. IONEX 1 gives `COSZ` as
  `1/cos(z)`, `NONE` as "no MF used (e.g. altimetry)" and `QFAC` as "Q-factor"
  with no formula, and says others might be introduced. The CODE, ESA, JPL and
  UPC final GIMs for 2024 day 001 declare `NONE` and
  `EMR0OPSFIN_20240010000_01D_01H_GIM.INX` declares `MOD`, while their
  descriptions name the mapping function their maps were determined with, so a
  delay on them is computed and flagged rather than refused; it was computed
  with `1/cos(z')` before and carried no flag. The new
  `IonexMappingPolicy::Declared` maps only with the factor the product declares
  and refuses one whose code defines none, with the new
  `Error::IonexSlantUnavailable` carrying `IonexSlantRefusal::MappingFunction`.
  A product whose height maps give every node one and the same height uses the
  shell height `HGT1` plus that height, as IONEX 1 defines a node's height. One
  whose height maps give nodes different heights, or give a height as
  non-available, is refused with `IonexSlantRefusal::VaryingHeights` or
  `IonexSlantRefusal::HeightNotAvailable` under either mapping policy, since the
  delay uses one shell height.
- **Breaking.** `ionex_slant_delay_with_policy`, `ionex_slant_delay_results`,
  `Ionex::slant_delays_batch_results` and
  `ObservableIonosphereCorrection::IonexWithPolicy` take the new
  `IonexSlantPolicy`, which holds an `IonexCoveragePolicy`, the new
  `IonexMissingNodePolicy` and the new `IonexMappingPolicy`; an
  `IonexCoveragePolicy` converts into it. `IonexSlantDelayStatus` is a struct:
  `held` holds the coverage miss a hold policy held the value through,
  `degraded` the non-available nodes a renormalizing policy interpolated around,
  and `assumed_mapping` which case a product falls in where the single-layer
  factor mapped it and it declares anything but `COSZ`, as the new
  `IonexAssumedMapping`: `NoMapping`, `QFactor`, `Other` or `Absent`. That names
  the case without the code's text, so the status stays `Copy` and a batch
  allocates nothing per ray; the text of an `Other` code is in
  `IonexHeader::mapping_function`, as `IonexMappingFunction::code`.
  `IonexSlantDelayStatus::VALID` replaces `IonexSlantDelayStatus::Valid` with
  its three fields `None`, and a status with `held: Some(error)` replaces
  `IonexSlantDelayStatus::Held(error)`. `is_valid` is true when `held` and
  `degraded` are both `None`, which is to say the value is the one the grid
  gives at the request. It does not read `assumed_mapping`, which the CODE, ESA,
  JPL, UPC and EMR final GIMs all carry: the factor applied is the single-layer
  one either way, and a caller that will not take it on such a product reads
  that field or uses `IonexMappingPolicy::Declared`.
- IONEX slant-delay refusals count maps from 1 too: `IonexMissingNodes` carries
  `map_number` in place of `map_index`, and so do
  `IonexSlantRefusal::VaryingHeights` and
  `IonexSlantRefusal::HeightNotAvailable`. A message named the first height map
  "height map 0". The cell indices such a message gives stay 0-based, since a
  map's nodes are an array a file does not number. `IonexMissingNodes` carries
  the cell's other column as `lon_index_next`, which is `0` on the cell that
  closes the circle rather than `lon_index + 1`: a grid running 0 to 355 by 5
  has no column 72, and a message named a missing node there `[lat][72]`, which
  a caller indexing the longitude axis with it could not read.
- `Error::IonexNodesNotAvailable` carries its `IonexNodeGap` in a `Box`. The gap
  names two cells of four nodes each and is 80 bytes, which sat inline in the
  crate's `Error`, and so in every `Result` the library returns: `Error` is 32
  bytes with it boxed where it was 80 without. `sidereon-scoreboard`'s error
  wraps `Error` and had reached the 128 bytes at which `clippy::result_large_err`
  fires; it is 120 again. The allocation falls only where a query weights a
  non-available node, and `IonexSlantDelayStatus` holds the gap directly rather
  than through `Error`, so it stays `Copy`.
- `IonexMissingNodePolicy::Renormalize` gives an IONEX slant delay whose
  interpolation weights non-available nodes a value from the weighted nodes that
  hold values, their bilinear weights renormalized to sum to one, and from the
  weighted maps that give a value, their temporal weights renormalized the same
  way, and marks the value degraded. With no weighted node holding a value there
  is still no value.
  `IonexMissingNodePolicy::Strict`, the default, refuses.
- **Breaking.** `TecGrid::new` takes `Option<f64>` values, `None` marking a node
  without a value. A grid could not hold such a node, so a caller building one
  from IONEX maps with non-available nodes had to put a number there. A query
  that weights such a node returns the new `TecGridError::NodesNotAvailable`, and
  the new `TecGrid::vtec_at_pierce_point_with_policy`,
  `regular_tec_xyz_with_policy` and `regular_tec_grid_delay_xyz_with_policy` take
  an `IonexMissingNodePolicy` and return a `TecGridEvaluation` whose `degraded`
  field marks a renormalized value, renormalized within each bracketing epoch and
  then in time, as for IONEX products.
- **Breaking.** An IONEX value a file gives as `9999` is `None`. IONEX 1 says
  "Non-available TEC values are written as '9999'", and that RMS and height
  values are "formatted exactly in the same way". `Ionex::tec_maps`,
  `Ionex::rms_maps`, `TecGridSamples::tec_maps`, `TecGridSamples::rms_maps`,
  `TecSample::vtec_tecu` and `TecSample::rms_tecu` hold `Option<f64>`. A `9999`
  field was read as 999.9 TECU at the default exponent, and the slant delay
  interpolated it; `EMR0OPSFIN_20240010000_01D_01H_GIM.INX` gives TEC map 21 at
  latitude 10.0, longitude 145.0 as `9999`. A slant delay whose interpolation
  weights such a node is refused with the new `Error::IonexNodesNotAvailable`,
  whose `IonexNodeGap` names the map, the cell and the missing nodes as
  `IonexMissingNodes`. A node or map whose interpolation weight is zero is not
  used, so a query on an available node, or at a map's epoch, still has a value.
  A TEC map the file gives no RMS map for has an RMS map of `None`, and RMS maps
  without a value at any node are dropped.
- **Breaking.** IONEX `START OF HEIGHT MAP` blocks are read into the new
  `Ionex::height_maps`, `TecGridSamples::height_maps` and
  `TecSample::height_offset_km`, in kilometers. The value a height map holds at a
  node is added to `HGT1` to give the single-layer height there, rather than
  being a shell height of its own: IONEX 1's example 1 gives every height as `0`
  with `HGT1` at 400 km. A height map without a value at any node is kept, since
  it says the heights are unknown. A height map's bands used to be added to
  whichever grid was open, and its `END OF HEIGHT MAP` record then failed to
  read as a value.
- **Breaking.** An IONEX product keeps its descriptive header records in the new
  `IonexHeader`, from `Ionex::header` and in `TecGridSamples::header`: the version
  and satellite system, `PGM / RUN BY / DATE`, the `DESCRIPTION` and `COMMENT`
  records, `INTERVAL`, `MAPPING FUNCTION` as the new `IonexMappingFunction`,
  `ELEVATION CUTOFF`, `OBSERVABLES USED`, `# OF STATIONS` and `# OF SATELLITES`.
  A file without one of them reads as the value `IonexHeader::new` gives it.
  `Ionex::from_node_samples` takes the header as its last argument. The writer
  writes these records back, and writes `EPOCH OF FIRST MAP`,
  `EPOCH OF LAST MAP`, `# OF MAPS IN FILE`, `MAP DIMENSION` and `END OF FILE`
  from the maps; it wrote none of them. `ELEVATION CUTOFF` describes the data the
  maps were determined from and does not limit the elevations a slant delay is
  evaluated at.
- `Ionex::parse_with_warnings` and `Ionex::parse_str_with_warnings` return the
  product with `IonexWarning`s for header records that summarize the maps and
  disagree with them or are absent: an `EPOCH OF FIRST MAP` or
  `EPOCH OF LAST MAP` naming another epoch than the maps carry, a
  `# OF MAPS IN FILE` counting neither the TEC maps nor every map, a nonzero
  `INTERVAL` that is not the spacing of the maps, an `IONEX VERSION / TYPE` that
  is not the first record, and a missing record IONEX 1 marks mandatory,
  `END OF FILE` included. These are reported rather than refused because every
  map carries its own epoch and bands, so the values read do not depend on them.
  `UPC0OPSFIN_20240010000_01D_02H_GIM.INX` gives an `EPOCH OF LAST MAP` of
  2024-01-01 23:59:24 for a last map at 2024-01-02 00:00:00, and
  `IGS0OPSRAP_20240010000_01D_02H_GIM.INX` has no `END OF FILE`. A summary
  record that cannot be read is skipped and counted in `skipped_records`, and a
  whole-valued decimal reads as its whole number, as in the `0.00` seconds and
  `1800.0` interval of `CAS0OPSFIN_20240010000_01D_30M_GIM.INX`.
- **Breaking.** `SYS / PHASE SHIFT` records are read in their columns,
  `A1,1X,A3,1X,F8.5,2X,I2.2,10(1X,A3)`, or by their fields where a record is not
  laid out in them, and written in those columns at every version. Satellite
  lists continue past ten satellites on `18X,10(1X,A3)` records, in the file
  header and after an event, and the writer writes them ten to a record. A list
  of more than ten was refused as a count mismatch, and a list read on one
  record was refused as too wide to write. A record not in its columns is read
  by the reading its fields agree with: after the code, a number is a
  correction followed by a satellite count, or a count after a blank
  correction, and the reading whose count agrees with the satellites after it
  is taken; a lone whole number, which reads both ways, is refused as
  ambiguous. A satellite a list names by a well-formed designator that
  `GnssSatelliteId` does not hold, such as `R28`, is kept as written in the new
  `ObsPhaseShift::unrepresentable_satellites`, written back in its list,
  counted in `skipped_records` and given no correction; a record naming only
  such satellites is not one for every satellite, as the new
  `ObsPhaseShift::covers_every_satellite` says, and contradictions and later
  blocks key it by its designator. A token naming no satellite is still
  refused. A record naming only its constellation, which RINEX 3.05 section
  5.2.12 gives where "the applied phase corrections or the phase alignment is
  unknown" ("the observation code field and the rest of the SYS / PHASE SHIFT
  header record field of the respective satellite system(s) are left blank"),
  is read, kept and written back, `ObsPhaseShift::code` being
  `Option<String>`; the IGS headers of JOZ200POL, NKAY00LAO, POLV00UKR,
  POVE00BRA, SCTB00ATA and TOAY00LAO for 2026 day 001 carry such records and
  were refused. The IGS headers of BADG00RUS and ARHT00ATA for 2026 day 001, each
  naming R28 in four lists, were refused, for a list longer than ten.
  `ObsPhaseShift::correction_cycles` is
  `Option<f64>`, `None` where the correction is blank, which RINEX 4.02 gives as
  "Correction applied (cycles) or blank if none"; a record with a blank
  correction before its satellite count was refused, its first satellite read
  as the count. A correction its `F8.5` field cannot hold is refused where it is
  read, and the writer refuses a product holding one; the writer used to write
  such a correction in exponent form.
- **Breaking.** The header records in one block, the file header or one event's
  records, apply whatever their order. RINEX "allows the free ordering of the
  header records" (3.05 section 5.2.1) and does not say how overlapping records
  in one block combine; the rules here are this reader's policy, chosen to be
  consistent with that free ordering, not rules RINEX states. A
  `SYS / PHASE SHIFT` record naming a satellite applies to it over the record
  for every satellite of its code, as it did, and a `SYS / SCALE FACTOR` record
  naming a code applies over the record for every code of its constellation,
  where the last covering record applied. A block giving a key that changes how
  observations are read two values is refused as contradictory, values
  compared as numbers so `-0.0` and `0.0` are one value: two factors for one
  code or for every code of a constellation, or two channels for a GLONASS
  slot. Phase shifts and GLONASS biases change nothing an observation reads
  as, so a block giving a satellite's code two corrections, or a GLONASS code
  two biases, is read: the records are kept and written back, each
  contradiction is counted in `skipped_records`, and that signal reads as the
  new `CorrectionUnavailable::Ambiguous`. The IGS header of MET300FIN for 2026
  day 001, which gives C02 and C05 L2I and L6I corrections of both 0 and 0.5,
  was refused. A blank `GLONASS COD/PHS/BIS` record beside biases in one block
  is still refused, as the header holds no blank record beside biases. Two records of a label holding one value that read as
  different values are refused the same way, naming the label: `INTERVAL`,
  `MARKER NAME`, `MARKER NUMBER`, `MARKER TYPE`, `APPROX POSITION XYZ`,
  `ANTENNA: DELTA H/E/N`, `ANT # / TYPE`, `REC # / TYPE / VERS`,
  `OBSERVER / AGENCY` and `SIGNAL STRENGTH UNIT` in any block, and
  `RINEX VERSION / TYPE`, `TIME OF FIRST OBS`, `TIME OF LAST OBS`,
  `LEAP SECONDS` and `# OF SATELLITES` in the file header. Identical duplicates,
  and records whose text differs but which read as one value, are read; the
  later of two records used to apply. `PGM / RUN BY / DATE`, `COMMENT` and
  `PRN / # OF OBS` are read as they were. From RINEX 4.00, which says of `SYS / PHASE SHIFT` and
  `GLONASS COD/PHS/BIS` that "the lines should be ignored by RINEX decoders and
  encoders", `CarrierPhaseRow::phase_shift_cycles` is 0 whatever those records
  say, and they are not refused as contradictory; they are kept and written
  back.
- **Breaking.** `CarrierPhaseRow::phase_shift_cycles` is
  `Result<f64, CorrectionUnavailable>`: `Ambiguous` where one header block gives
  the satellite's code different corrections, and `Unknown` where the only
  record covering it names just its constellation. `GLONASS COD/PHS/BIS`
  records are read in their columns, `4(1X,A3,1X,F8.3)`, or by their fields
  where a record is not laid out in them, and written in those columns;
  `ObsHeader::glonass_cod_phs_bis` holds `Option<f64>` biases, a blank bias
  kept and written back blank. The IGS header of NICO00CYP for 2026 day 001,
  whose C1P bias is blank, was refused, the code after it read as the bias.
  The new `ObsHeader::glonass_code_phase_bias` gives a GLONASS signal's bias:
  `Unknown` for a blank record or bias, and `Ambiguous` where a block gives the
  code two.
- **Breaking.** The header records an event epoch carries take effect for the
  epochs after it. RINEX has allowed header records after every event flag
  since 2.10, and flag 4 says "header information follows"; they were kept as
  text and never applied, so a flag 4 epoch declaring a longer, reordered or
  shorter type list left the epochs after it read by the old list, with values
  unread, under the wrong codes, or blanks read as missing values, and a scale
  factor, phase shift, GLONASS channel, interval, marker, position or antenna an
  event declared was never in effect. Every such record after flags 2 to 5 is
  now read as the file header reads it, and refused as the file header refuses
  it: `SYS / # / OBS TYPES` at version 3 and `# / TYPES OF OBSERV` at version 2,
  with continuations, `SYS / SCALE FACTOR`, `SYS / PHASE SHIFT`,
  `GLONASS SLOT / FRQ #`, `GLONASS COD/PHS/BIS`, `INTERVAL`,
  `MARKER NAME/NUMBER/TYPE`, `APPROX POSITION XYZ`, `ANTENNA: DELTA H/E/N`,
  `ANT # / TYPE`, `REC # / TYPE / VERS`, `OBSERVER / AGENCY` and
  `SIGNAL STRENGTH UNIT`. The records stay verbatim in `special_records`; any
  other record takes no effect.
- **Breaking.** `ObsHeader::obs_codes` is the union of every list the file
  declares for each constellation, the file header's codes first, then codes
  declared later in the order first declared, and every epoch's observations
  and cycle slips are index-aligned to it, blank under a code the list in effect
  at the epoch does not declare. The new `ObsHeader::declared_obs_codes` holds
  the lists the header itself declares. Scale factors apply to the values read
  after them, and values stay physical.
- `RinexObs::header_at` returns the header in effect at an epoch: the file
  header with every event at or before it laid over it, `obs_codes` the union
  and `declared_obs_codes` the lists in effect. `RinexObs::header_timeline`
  builds every header once, as an `ObsHeaderTimeline` a loop over the epochs
  looks each up in. An event's records are one header block laid over the header
  in effect, by this reader's policy, chosen to be consistent with "Each value
  remains valid until changed by an additional header record" (section 6.5): a
  value replaces the one in effect, a type list replaces its constellation's
  list, and a block's complete declarations for one constellation add to one
  another as the file header's do. RINEX gives each constellation one
  declaration, so adding a repeated one is this reader's policy too. A phase
  shift or scale factor for every
  satellite or code replaces the earlier records for its code or constellation,
  and one naming satellites or codes replaces those only; a GLONASS slot or bias
  replaces that slot's or code's, and a blank `GLONASS COD/PHS/BIS` record
  replaces every bias. One event's records give the header the same records give
  split across consecutive events wherever no two of them give one key a value,
  and `obs_codes` holds every code a declaration names however the declarations
  are grouped. Both refuse a product whose event record does not read.
- **Breaking.** `RinexObs::to_rinex_string` writes a product whose events
  declare header records back whole: the file header's own lists from
  `declared_obs_codes`, each event's records verbatim, and each epoch by the
  code lists or version 2 names and the scale factors in effect at it, its
  values placed by code from the union. The strict read-back compares
  `declared_obs_codes` too. It refuses, with new variants of
  `RinexObsWriteError`, a product whose `obs_codes` is not the union of the
  lists its header and events declare (`CodeListsNotUnion`), a value or cycle
  slip under a code the list in effect at its epoch does not declare
  (`ValueOutsideDeclaredList`), and an event record that does not read
  (`EventRecordsUnreadable`), and a version 2 product holding a declared list its type names do not state (`DeclaredListNotStated`), which the comparison used to rebuild on both sides; a version 3 `PRN / # OF OBS` count past the codes
  the file header declares, and a value past its constellation's union, are
  refused by name with `CountsWithoutCodes` and `ValuesWithoutCodes`. At version
  2, `ScaleFactorsInVersionTwo` counts the scale factors events declare, and a
  product whose events declare type names is written with header names reading
  as its declared lists.
- **Breaking.** `RinexObs::downgrade_to_rinex2` downgrades a product whose
  events declare code lists or type names. Each stretch of epochs sharing the
  lists in effect is laid out for version 2 as the file header's lists are, and
  its per-list changes are reported inside the new
  `ObsDowngradeChange::InEventLists`, naming the event's epoch. Each event's
  type records become the version 2 `# / TYPES OF OBSERV` records its stretch
  lays out as; the file header takes the names its own lists lay out as, also where an event before the first epoch declares others, and the values
  are held under the union of what every stretch's names read as. An event's
  `SYS / SCALE FACTOR` records are removed as the file header's are, and a
  version 2 type record a version 3 event carried without effect is removed,
  since a version 2 reader applies it. Each event whose records change is
  reported as the new `ObsDowngradeChange::EventRecordsRewritten`, with its
  records before and after. A value the list in effect at its epoch does not
  declare is refused with `RinexObsWriteError::ValueOutsideDeclaredList`, as the
  writer refuses it. A product read from RINEX 4.00 or later loses its
  `SYS / PHASE SHIFT` and `GLONASS COD/PHS/BIS` records, from the file header
  and from its events, each removal reported as the new
  `ObsDowngradeChange::DeprecatedRecordsRemoved` naming the label and where the
  records were: version 4 declares them to be ignored, and a version 2 file
  would apply them. Records contradicting each other, which version 4 does not
  refuse, no longer make the downgrade fail.
- **Breaking.** `carrier_phase_rows` takes the header in effect at the epoch
  rather than the product, since a phase shift or GLONASS channel an event
  declares applies to the epochs after it.
- Positioning seeds each epoch from the `APPROX POSITION XYZ` and GLONASS
  channels in effect at it, and the RTK arc builders read carrier frequencies by
  each side's GLONASS channels in effect. A satellite whose carrier changes, as a
  GLONASS slot re-declared on another channel changes it, starts a new ambiguity
  id, `<satellite>~freq<n>`, with its own wavelength, where one wavelength used to
  scale every epoch, also where the change falls in an epoch left out of the
  arc. At each epoch a satellite's measurement is formed from the first
  configured pair whose code and carrier phase are both present, and its
  ambiguity is named by the carriers that measurement is on: a measurement on
  another carrier phase observable or frequency, including a return to an
  earlier one, starts a new ambiguity, and a fallback to another code on the
  same carrier keeps it. Each receiver's carriers are followed over every epoch
  wherever their phase is recorded, whether or not a code was, so a frequency
  change at an epoch left out still starts a new ambiguity, and a loss of lock
  at an epoch left out is set on the carrier's next measurement. Splitting arcs at cycle slips splits them at a carrier change too, and a
  split id, `<id>@<receiver>#<segment>`, is built from the carrier's ambiguity
  id and keeps its wavelength, where it was built from the satellite id, ran
  across the change and took the satellite's first wavelength. Fixing and
  holding look a derived id's wavelength and offset up by its own entry, its
  reference-qualified entry `<id>|ref=<reference>` as the ionosphere-free
  preparation keys them, then its carrier arc's, before the satellite's; the
  dual-frequency pipeline refused a split arc with a missing wavelength and
  scaled a later carrier arc by the first. Where the reference satellite's
  single-difference ambiguity is not its first arc, the dual-frequency pipeline
  names each other satellite's ionosphere-free ambiguity by the reference arc
  too, `<id>|ref=<reference>`, since its offset holds the double-difference
  wide-lane integer; a change of the reference's ambiguity made the pipeline
  refuse the arc for want of an offset. `solve_rtk_arc` refers the filter to
  the reference ambiguity each epoch carries: where the reference satellite's
  ambiguity arc changes, at a slip or a carrier change, the integers held
  against the old one are released and fixed again against the new one, where
  the arc was refused with `UpdateError::ReferenceChanged`. `update_epoch`
  still refuses a state carried across such a change. A code a list declares twice is read
  by its first copy, blank or not, in the RTK builders and in observation QC,
  where RTK read the last and QC the first holding a value; a satellite the two sides track on different carriers is
  left out of that epoch, as no integer single difference exists for it. Observation QC expects only the codes
  in effect at each epoch, picks each band's code by the order of the list in
  effect there rather than the union's, reads GLONASS channels in effect, and judges a gap by
  the `INTERVAL` in effect at the later epoch; multipath arcs do the same. Lint
  compares each `INTERVAL` with the spacing of the epochs it is in effect for,
  judges gaps within that spacing, and takes a GLONASS slot an event declares.
  Repair sets `INTERVAL` from the epochs before an event declaring another,
  counts `PRN / # OF OBS` only for codes the file header declares, and keeps the
  header records an event carries when dropping unsupported records. An event
  record that does not read is the new lint finding
  `Finding::ObsEventHeaderUnreadable` and the new QC note
  `ObservationQcNote::EventHeaderRecordsUnread`.
- **Breaking.** `ObsEpoch::epoch` is `Option<ObsEpochTime>`, `None` for an
  event whose epoch fields are blank. RINEX 2.11 and 3.05 let an event without
  a significant epoch leave them blank, and both specifications' example files
  do; the reader refused every such record, so it could not read those files.
  A version 3 record is read in its columns or loosely, as `>`, the flag, the
  count and an optional clock offset, and a version 2 record as the flag and
  count after 28 blank columns, read from their columns so a count of 100 to
  999, which abuts the flag, is read too. Blank epoch fields on an observation or cycle
  slip record, or with picoseconds, are refused. The writer writes a blank
  event's epoch fields blank, and refuses an observation or cycle slip epoch
  with no time with the new `RinexObsWriteError::EpochTimeMissing`. Positioning,
  observation QC and repair skip an observation epoch with no time, as they
  have no time to place it at.
- The RINEX RTK arc builders index rover epochs by time over observation
  epochs only. Every rover epoch was indexed, so an event or cycle slip epoch
  sharing an observation epoch's time replaced that epoch in the index, and
  the base epoch it matched was skipped for want of rover observations.
- **Breaking.** `ObsEpoch` gains `cycle_slips`, the cycle slips a flag 6 epoch
  reports, per satellite and index-aligned to `ObsHeader::obs_codes` as `sats`
  is. RINEX writes them in the observation record layout, with the slip in
  place of the observation, and counts satellites on the epoch line, listing
  them there at version 2. Every flag above 1 was read as an event whose count
  was a number of verbatim records, so a version 3 file's slips were kept as
  text no consumer read, and a version 2 slip epoch whose records ran past one
  line, or whose satellite list continued, left lines behind to be read as
  epochs. Flag 6 records are now read exactly as observation records are, in
  both layouts, and written back from `cycle_slips`; the strict read-back
  compares them. `sats` and `special_records` stay empty for a slip epoch, so
  positioning, observation QC and repair, which skip epochs flagged above 1,
  never take a slip for a measurement: `TIME OF LAST OBS` and
  `PRN / # OF OBS` count observation records only. Lint no longer reports a
  slip epoch as an event (OBS-B07), and compares its declared count with the
  satellites whose slips it holds. `CYCLE_SLIP_FLAG` names the flag.
- **Breaking.** `RinexObs::downgrade_to_rinex2` moves cycle slips with their
  codes as it moves observations, refuses slips past their constellation's
  codes with `RinexObsWriteError::ValuesWithoutCodes`, and reports a slip
  rounded to three decimals as the new `ObsDowngradeChange::CycleSlipRounded`.
  A constellation named only by slips has its list stated in a version 2 file,
  as a reader builds one for it.
- **Breaking.** `RinexObs::to_rinex_string` returns
  `Result<String, RinexObsWriteError>`, as `RinexClock::to_rinex_string` already
  did, and returns text only when reading it back gives the product: every
  header record, code, value, indicator and event record, compared field by
  field. It used to drop, round, wrap or truncate whatever a file could not
  carry and return the text anyway, so a caller could not tell a faithful file
  from one that said something else. The error names the first field that would
  change and its value before and after. Diagnostics about the text a product
  was parsed from - unretained header labels, skipped records, the count an
  epoch line declared - are not part of what is written and are not compared.
  `Scenario::to_rinex_string` returns the same `Result`.
- **Breaking.** A version 2 product is written only when each constellation's
  code list is exactly what one list of version 2 names reads as, which is true
  of every file read at version 2. Any other product is refused with
  `RinexObsWriteError::CodeListsNotVersionTwo`, naming the constellation and
  position no name fits. The list is found a position at a time, and because
  what a constellation reads at a position depends only on the codes it holds
  before it, that search finds a list whenever one exists. A version 2 product
  carrying `SYS / SCALE FACTOR` records is refused with
  `RinexObsWriteError::ScaleFactorsInVersionTwo`: this reader applies them, but
  version 2 readers that do not know the record, RTKLIB among them, read the
  scaled numbers as physical ones. A version 2 product holding a code list for
  a constellation that no observation or `PRN / # OF OBS` count names, and that
  the version record of a file with no observations does not name, is refused
  with `RinexObsWriteError::CodeListNotStated` unless the type names read as
  it: a reader builds no list for it, so the file would lose it. The names are
  chosen to read as the largest set of such lists they can, so GPS `C2W` and
  GLONASS `C2P` with no observations are written at 2.12 as `P2`, which reads
  as both, rather than `C2`, which reads as only the GPS one.
- `RinexObs::downgrade_to_rinex2` turns any product into one a version 2 file
  can state exactly, and returns every change it made as an
  `ObsDowngradeChange`: a code renamed to what its column reads as, a code moved
  to another position in its list, a blank code added so every constellation's
  list matches, a code list the version 2 file does not state removed (a
  version 3 product with no observations is named for a constellation whose
  list no count keeps, GPS first, so the file keeps every list it can),
  `SYS / SCALE FACTOR` records
  removed from values that are already physical, a receiver clock offset
  rounded to the nine decimals a version 2 epoch record holds, a value rounded to the three
  decimals a field holds once no factor scales it, and epoch picoseconds
  version 2 has no field for. Values and `PRN / # OF OBS` counts move with their
  codes. The result is returned only once it writes and reads back exactly, and
  what version 2 still cannot state - more than 999 observation types
  (`RinexObsWriteError::TooManyObservationTypes`), a year outside the two-digit
  window - is refused. It renames only codes no
  version 2 layout can keep: a code no version 2 name spells, or a second copy
  of a code its constellation already holds. Whether a canonical code is kept
  does not depend on column order, since the reader gives it at the first column
  whose name reads as it, so naming a column for every code any name reads as
  keeps all the rest. A second copy of a held code gets a column named with its
  own spelling rather than one that reads as a different tracking attribute,
  shared with another constellation's second copy under the same name wherever
  it reads the same there, and a code no name spells shares a column already
  reading as its spelling's code. A name kept as written adds a column only when
  no column already reads as it. Columns are ordered to move the fewest codes
  any order of them can: keeping the most codes in place is an assignment of
  columns to positions, and the reading rule's ordering - a group of names read
  as one code gives it to its first column - is met by branch and bound over
  those assignments. Every assignment solved is also repaired into an order
  keeping the rule, and the best order seen is kept however the search ends.
  The search is limited to 100 million steps counted inside the assignment
  method; when that does not prove an order best, the best distinct orders it
  saw, and columns sorted by the earliest position they keep a code at, are
  improved with the remaining steps by moving one column, swapping two, or
  moving three around a cycle, while that, or its repair, keeps the rule and
  more codes in place. Every step of the search and of improvement is counted,
  so the total work is bounded, and a search that finishes never drops a valid
  assignment for want of work to check it, so what it proves best is. The
  layout's columns are built from indexes of which column first reads as each
  code, rather than by reading the names again for every question, and match
  the previous construction column for column. A layout wider than the 999 types a header
  declares is refused before any of it. The result still reads back exactly
  with every move reported. Values or counts past their constellation's
  codes are refused (`ValuesWithoutCodes`, `CountsWithoutCodes`) rather than
  dropped. A product version 2 already states comes back unchanged.
- **Breaking.** `ObsEpoch` carries `special_records`, the records an event epoch
  was followed by, in place of `special_record_count`. An event epoch is
  followed by header or comment records - a flag 3 epoch by the marker, antenna
  and position of a new site occupation - and those were counted and thrown
  away. The epoch was then written back declaring zero, so a file that changed
  site lost what it changed to, and nothing said so. They are kept as they were
  written, and written back under their own count.
- **Breaking.** The `OBS-B11` quality-control finding is gone. It reported that
  an event epoch's records were not retained, which is no longer true of any
  file. Repairing a file that has them no longer fails: it used to refuse rather
  than drop them, and now it carries them. `drop_unsupported` still drops them
  and still reports having done so.

- **Breaking.** A DTED posting holding the null value (all bits set,
  MIL-PRF-89020B 3.11.3.1) is an unknown elevation. `DtedTile::get_elevation`
  returns `DtedTileError::NullPosting`, and `DtedTerrain` and `MmapTerrain`
  lookups that give a null posting nonzero weight return the new
  `Error::UnknownTerrainElevation`, naming the tile and posting. A bilinear
  query exactly on a known posting next to a null still returns that posting.
  When the posting a nearest lookup selects is a null on the tile edge, a
  neighbouring tile's posting at exactly the same coordinates answers, and a
  bilinear query exactly on a shared edge is answered by the neighbouring tile;
  a neighbour that is absent, unreadable or on another datum leaves the unknown
  elevation standing. The terrain-store converter stores a null as
  `TERRAIN_STORE_NULL_POSTING` (-32767, the value the specification names for
  it). Null postings in stores written before this release, which lookups
  formerly returned as a -32767 m height, now read as unknown elevations.
- **Breaking.** `hgt_to_dted` writes SRTM void samples (-32768) as the DTED
  null, as MIL-PRF-89020B 3.10.9.1 requires of voids in SRTM DTED, instead of as
  sea level. Lookups at a void now return `Error::UnknownTerrainElevation`
  instead of 0 m. Tiles converted by earlier releases still hold 0 at their
  voids; reconvert cached SRTM-derived DTED tiles, and terrain stores built from
  them, from the source HGT files to recover the voids.
- **Breaking.** DTED tiles are checked against the metadata the reader places
  postings by. UHL origins must be whole degrees inside their axis with the
  axis's hemisphere letters and minutes and seconds below 60; a stated UHL data
  interval must span one degree over the posting count (blank intervals are read
  as before); each data record must declare the longitude count of its position
  and latitude count zero. Inconsistent metadata and the partial profiles of
  magnetic-tape cells are refused with named `DtedTileError` variants.
  `DtedTerrain` refuses a tile whose origin disagrees with the tile its file
  name names, which previously read as sea level.
- **Breaking.** `DtedTile` keeps the DSI horizontal datum as the new
  `DtedHorizontalDatum` (`Wgs84`, `Wgs72`, `Unstated` or `Other`), read by
  `DtedTile::horizontal_datum`. Tiles on any datum read as tiles. `DtedTerrain`
  refuses to answer a WGS84 query from a tile whose datum is `Wgs72` or `Other`,
  with the new `Error::NonWgs84TerrainTile`, and the terrain-store converter
  refuses such a tile with the new `TerrainStoreError::NonWgs84Tile`, since the
  store records no datum. A blank datum field is read as WGS84, as before. No
  datum transformation is performed.
- **Breaking.** Negative DTED postings written in two's complement are read as
  GDAL's DTED driver reads them: a signed-magnitude value below -16000 m other
  than the null is reinterpreted as two's complement. Such a posting formerly
  read as a height below -16000 m, under the -12,000 m floor of MIL-PRF-89020B
  3.11.2. Terrain stores decode postings once, at conversion, so a store built
  from such a tile before this release keeps the old value (for example -32763 m
  where the reader now gives -5 m); rebuild stores built from such tiles.
- **Breaking.** Terrain-store index records must name a tile id inside the
  coordinate domain and bounds equal to that one-degree cell's edges. Other
  values, which the payload checksum does not cover and which could reach the
  lookup arithmetic and panic, are refused at parse with the new
  `TerrainStoreError::TileIdOutOfRange` and
  `TerrainStoreError::TileBoundsMismatch`.
- **Breaking.** `OceanLoadingBlqBlock::to_blq_block` returns
  `Result<String, TideError>` and refuses, with the new `TideError::BlqWrite`
  and `BlqWriteErrorKind`, a block the parser would not read back unchanged: an
  empty station, one with a line break, surrounding whitespace, a comment
  marker, or text that reads as a header or coefficient row; NaN or infinite
  coefficients; and retained comments that would not read back as the same
  comments in the same places. The station line is written from the third
  column, where the provider's files put it and RTKLIB `readblq` reads it; the
  parser reads it in either column. The writer no longer adds a column-order
  line of its own.
- **Breaking.** `OceanLoadingBlqBlock` gains `comments`, the block's comment and
  header lines in input order with their placement, and the writer restates
  them. `write_ocean_loading_blq_blocks` writes several blocks as one file,
  carrying a column-order header across blocks as the parser does.
- **Breaking.** BLQ column-order headers follow a stated grammar: a
  `COLUMN ORDER` declaration, a line of constituent labels only, or a comment in
  which a word `ORDER` is followed to the end of the line by constituent labels,
  such as `$$ Constituent order: S2 M2 ...`. Other comments are prose, including
  ones that list constituents without declaring an order. A header of any of
  these forms with a label that is not one of the eleven supported constituents,
  such as `SA` for `Ssa`, a repeated label or a count other than eleven is
  refused instead of being filtered or ignored. A header between coefficient
  rows of a block sets the order of the rows after it and is retained at that
  position.
- **Breaking.** `Omm::to_element_set` and `Satellite::from_omm` refuse an OMM
  whose stated `CENTER_NAME`, `REF_FRAME`, `TIME_SYSTEM` or
  `MEAN_ELEMENT_THEORY` is not `EARTH`, `TEME`, `UTC`, or one of `SGP4`,
  `SGP/SGP4` and `SDP4` in either letter case (CCSDS 502.0-B-3 4.2.4.6, table
  4-2), with `OmmError::IncompatibleMetadata` naming the keyword and value;
  `Satellite::from_omm` reports it as `Sgp4Error::InvalidInput` for that
  keyword with `OutOfRange`. `SGP`, `SGP4-XP`, `PPT3`, `DSST` and `USM` name
  other theories. The theory is checked first, then the center, frame and time
  system, so an element set of another theory is refused naming the theory
  whatever its frame. An absent or blank value, as CelesTrak GP JSON and CSV omit
  these fields, does not block propagation, and parsing an OMM with any other
  center, frame, time system or theory is unchanged. The bridge also validates
  the epoch calendar, so a mutated `OmmEpoch` that names no civil instant is
  refused as `InvalidField` for `epoch`.
- **Breaking.** `Omm` retains the CCSDS 502.0-B-3 table 4-1 to 4-3 items it
  previously dropped: `classification`, `message_id`, `ref_frame_epoch`,
  `gm_km3_s2`, `spacecraft` (`OmmSpacecraft`), `covariance` (`OmmCovariance`,
  the 21 lower-triangle values as read), `user_defined` (`OmmUserDefined`,
  verbatim text in source order) and `comments` (`OmmComments`; spacecraft and
  covariance comments live in their blocks). The KVN, XML and JSON readers fill
  them and the writers write them back. A KVN comment belongs to the block of
  the keyword after it (7.8.8). GP JSON and CSV carry no comments.
  `omm::encode_csv` writes the compact GP column set followed by a column for
  every other keyword a record holds, including each `USER_DEFINED_*`
  parameter, so those items also survive a CSV round trip. The new fields
  serialize only when present.
- **Breaking.** An OMM of any mean-element theory of 502.0-B-3 table 4-2 reads
  and writes back in KVN, XML, JSON and CSV. `Omm::mean_motion` is an
  `Option<f64>`, and the new `semi_major_axis_km` holds `SEMI_MAJOR_AXIS` (km),
  its table 4-3 alternative, which DSST and the other non-SGP theories use. A
  message must give at least one of the two
  (`OmmError::MissingField("SEMI_MAJOR_AXIS or MEAN_MOTION")`), and one that
  gives both keeps both. The new `bterm_m2_kg` and `agom_m2_kg` hold the SGP4-XP
  `BTERM` and `AGOM` (`m**2/kg`), which table 4-3 pairs with `BSTAR` and
  `MEAN_MOTION_DDOT`. The TLE related parameters `ephemeris_type`,
  `classification_type`, `norad_cat_id`, `element_set_no`, `rev_at_epoch`,
  `bstar`, `mean_motion_dot` and `mean_motion_ddot` are options, since table
  4-3 requires them only for SGP/SGP4. The readers previously refused a message
  without `MEAN_MOTION`, `NORAD_CAT_ID`, `BSTAR` or a mean-motion derivative,
  and filled an absent `EPHEMERIS_TYPE`, `CLASSIFICATION_TYPE`,
  `ELEMENT_SET_NO` or `REV_AT_EPOCH` with 0, `U`, 999 or 0, which the writers
  then wrote as if the message had stated it. The new keywords' units are
  checked against table 4-3 like every other numeric keyword. Only
  `Omm::to_element_set` and `Satellite::from_omm` refuse such a message: a
  stated theory other than `SGP4`, `SGP/SGP4` or `SDP4` with
  `IncompatibleMetadata` naming it, and a message stating one of those theories,
  or none, without `MEAN_MOTION` or `BSTAR`, which SGP4 propagates with, with
  `MissingField` naming it, which `Satellite::from_omm` reports as
  `Sgp4Error::InvalidInput` with `Missing`. Table 4-3 requires the TLE related
  parameters of an SGP/SGP4 element set; the readers keep such a message as it
  states itself rather than refuse content they can hold exactly.
- **Breaking.** `ElementSet::catalog_number` is an `Option<u32>`, and
  `ElementSet::mean_motion_dot` and `mean_motion_double_dot` are `Option<f64>`,
  each `None` when the source does not state it; serialized element sets
  without them read as `None`. SGP4 stores them with the element set but
  propagates with none of them, so an absent value propagates as a stated
  zero does, bit for bit. `Omm::to_element_set` no longer refuses an OMM
  without `NORAD_CAT_ID`, `MEAN_MOTION_DOT` or `MEAN_MOTION_DDOT`, and
  `Satellite::from_elements` takes a catalog number of up to nine digits, as
  502.0-B-3 table 4-3 allows `NORAD_CAT_ID`, where it refused one above 99999.
  A TLE carries five characters: `fit_tle` checks its catalog number against
  the five-digit and Alpha-5 forms (at most 339999) the TLE writer states,
  where it refused any above 99999, and writes an Alpha-5 number in Alpha-5.
- **Breaking.** The OMM KVN and XML readers refuse a keyword or element that
  tables 4-1 to 4-3 do not define at its position (`OmmError::UnknownField`,
  4.2.2.2, 4.2.3.2, 4.2.4.2), and a KVN line that is not blank, a comment or an
  assignment (`MalformedLine`, 7.3.1), instead of ignoring them. GP JSON and
  CSV members that are not OMM keywords are still not read.
- **Breaking.** A keyword repeated with a different value is refused by name
  with `DuplicateField`: in an OMM in every encoding, including a repeated JSON
  member name that the JSON reader now sees instead of keeping the last; in an
  OPM block; in the OEM header, a metadata block or a covariance matrix; and in
  a CDM across the header and relative metadata or within an object block. An
  exact repeat carries nothing new and is read once. The OMM, OPM and OEM
  readers previously kept the first occurrence, even a blank one, and the CDM
  reader the last.
- **Breaking.** `omm::parse_xml` reads each value from the element that owns
  it (the header, the segment metadata, or its data block, 502.0-B-3 table
  8-5), refuses a document without an `omm` element, and refuses one holding
  more than one OMM with `OmmError::MultipleMessages`. The new
  `omm::parse_xml_all` reads every OMM of a single message or of an NDM
  combined instantiation (505.0-B-3 4.11) into an `OmmArray`, skipping a
  message it cannot read and reporting it in `OmmArray::skipped` with its
  position and reason, as `parse_json_array` and `parse_csv_array` report a
  bad record. A multi-OMM document previously yielded the first message with
  fields filled in from later ones. The OPM, OEM and CDM XML readers also
  refuse more than one message of their type; the OPM reader refuses a
  repeated segment or block, and the CDM readers refuse more than two objects
  with `CdmError::UnexpectedObjectCount` instead of reading a third block into
  the second object.
- **Breaking.** `omm::parse_json` and `omm::parse_csv` read one record and
  refuse a document holding several with `OmmError::MultipleMessages`, as
  `omm::parse_xml` does, instead of returning the first record, or the first
  valid CSV row, and dropping the rest; `omm::parse` inherits this for GP JSON
  and CSV. A JSON array holding one object is still read, and a lone CSV
  record that `parse_csv_array` would skip is refused with its reason.
  `OmmError::InRecord` now names only a record `encode_json_array` or
  `encode_csv` refuses.
- **Breaking.** `Omm::ccsds_omm_vers` is an `Option<String>`: the version the
  message states, or `None`, as CelesTrak GP JSON and CSV state none. The
  readers filled an absent version with `2.0`, which every writer then stated
  as if the message had; each writer now states it only when present, an
  empty one being refused as before.
- **Breaking.** `omm::encode_kvn` returns `Result<String, OmmError>` and refuses
  text that would not read back unchanged with `OmmError::UnwritableText` and a
  `TextIssue` (re-exported as `omm::TextIssue` and shared with the OPM, OEM and
  CDM writers): a line break, whitespace the reader trims, an XML-illegal
  character, an empty `CCSDS_OMM_VERS`, a user-defined parameter name
  containing `=` or given more than once, or user-defined comments with no
  parameter to precede. A non-finite number, and an `OmmEpoch` that names no
  instant the reader accepts under the message's `TIME_SYSTEM` (a month 13, or
  a `60` second that is not a UTC leap second), are refused with
  `InvalidField`. A blank or absent optional text value is still written blank
  and reads back absent.
- **Breaking.** `omm::encode_xml` returns `Result<String, OmmError>` and refuses
  what the XML reader would not return unchanged, where it previously wrote it:
  a value or `CCSDS_OMM_VERS` with surrounding whitespace, which the reader
  trims; an empty `CCSDS_OMM_VERS`, which reads back as `2.0`; a comment with
  trailing whitespace; a user-defined parameter given more than once; and a
  character XML 1.0 cannot carry, each with `UnwritableText`; and a non-finite
  number or an epoch the reader would refuse, with `InvalidField`. A line break
  inside a value or comment reads back unchanged from XML and is still written,
  a carriage return as a character reference.
- **Breaking.** `omm::encode_json` and `omm::encode_json_array` return
  `Result<String, OmmError>`. A non-finite number, which JSON cannot hold, was
  written as `null` and read back as absent or failed as missing; it is now
  refused with `InvalidField`, as is an epoch the reader would refuse. A
  character XML 1.0 cannot carry, which every OMM reader refuses, an empty
  `CCSDS_OMM_VERS`, which reads back as `2.0`, and a user-defined parameter
  given more than once are refused with `UnwritableText`. `encode_json_array`
  names the refused record with `OmmError::InRecord`. The JSON reader keeps a
  string verbatim, so line breaks and surrounding whitespace are written.
- GP JSON numbers are read as the double nearest the decimal the member
  states. The JSON parser rounded by a fast approximation that could land one
  unit in the last place away, so a covariance value of figure G-10 written in
  its shortest round-tripping form read back as a different number;
  `serde_json` is now built with `float_roundtrip`, which also rounds exactly
  for the crate's other JSON readers. It is also built with `preserve_order`,
  which only the tests enabled before: a shipped build wrote GP JSON members,
  `USER_DEFINED_*` parameters included, sorted by name, so a record read
  back with its parameters reordered; it now writes them in the order it
  inserts them, which the tests pinned.
- **Breaking.** GP JSON and GP CSV carry one comment, the `COMMENT` member or
  column Space-Track writes (`GENERATED VIA SPACE-TRACK.ORG API`, the text its
  KVN gives as a header comment). The JSON and CSV readers read it as the
  header comment, where they ignored it, and refuse a repeat that differs with
  `DuplicateField`; the writers write a single header comment back there.
  `omm::encode_json` and `omm::encode_json_array` refuse a record holding any
  other comment, which they dropped, with `UnwritableText` and the new
  `TextIssue::CommentNotCarried`. The new
  `omm::encode_json_discarding_comments` and
  `omm::encode_json_array_discarding_comments` write the records without the
  comments GP JSON cannot carry for a caller that accepts that loss; a
  spacecraft-parameters block that held only comments is still written, as
  `"MASS": null`.
- **Breaking.** `omm::encode_csv` returns `Result<String, OmmError>` and refuses
  a record `omm::parse_csv_array` would not return unchanged, naming its
  position with `OmmError::InRecord`. GP CSV has a column for a single header
  comment and none for any other comment, which the writer dropped; such a
  comment is now refused with `UnwritableText` and the new
  `TextIssue::CommentNotCarried`, and the new
  `omm::encode_csv_discarding_comments` writes the records without those
  comments, and without a spacecraft-parameters block that held nothing else,
  for a caller that accepts that loss. The `USER_DEFINED_*` columns follow an
  order that keeps every record's own parameter order, which the reader
  restores; they followed first appearance across the records, so a later
  record could read back reordered. A record ordering two parameters opposite
  to an earlier record is refused with the new `OmmError::CsvColumnOrder`. A
  spacecraft-parameters block holding no value, which an empty cell cannot
  state and which read back absent, is refused with the new
  `OmmError::CsvEmptyBlock`. Text with surrounding whitespace, which the reader
  trims from every cell and header name, a character XML 1.0 cannot carry, an
  empty `CCSDS_OMM_VERS` or header comment, which reads back as absent, an
  empty `USER_DEFINED_*` value, which reads back as no parameter,
  and a `USER_DEFINED_*` parameter given more than once, of which the writer
  kept the first, are refused with `UnwritableText`. A non-finite number, which
  was written as `NaN` or `inf` and read back as a skipped record, and an epoch
  the reader would refuse are refused with `InvalidField`.
- **Breaking.** `Opm` retains the CCSDS 502.0-B-3 table 3-1 to 3-3 items it
  previously dropped: `classification`, `message_id`, `metadata.ref_frame_epoch`,
  the `USER_DEFINED_*` parameters (`user_defined`, `OpmUserDefined`, verbatim
  text in source order) with their comments (`user_defined_comments`), the
  header `comments`, and the `comments` of `OpmMetadata`, `OpmState`,
  `OpmKeplerian`, `OpmSpacecraft`, `OpmCovariance` and each `OpmManeuver`. The
  KVN and XML readers fill them and the writers write them back. A KVN comment
  belongs to the block of the keyword after it and is written at the start of
  that block (7.8.7); comments after the last keyword belong to its block.
- **Breaking.** `Oem` retains `classification`, `message_id`,
  `metadata.ref_frame_epoch`, the header `comments`, the `comments` of each
  `OemMetadata`, and each segment's ephemeris and covariance comments at their
  positions among the state lines and covariance matrices
  (`OemSegment::data_comments` and `covariance_comments`, `OemComment`), which
  the readers previously dropped. The writers write them back where they were.
- **Breaking.** `OpmCovariance` and `OemCovariance` hold the 21 lower-triangle
  values exactly as read (`lower_triangle`, as `OmmCovariance` does) in place
  of a validated `Covariance6` (`matrix`), and the writers write them back.
  Reading built a `Covariance6`, which refuses a matrix that is not positive
  semidefinite within its tolerance, so a matrix that falls short only through
  the digits it is printed to, as a matrix of the standard's own example can,
  was refused. `to_covariance6` validates the matrix for a consumer that needs
  a covariance.
- **Breaking.** A CDM object's RTN covariance is held and written as stated:
  the readers and writers refused a position covariance that is not positive
  semidefinite within the covariance tolerance, although producers print its
  values to about four significant digits, as the standard's own example does,
  so a nearly singular in-track covariance can fall short only through that
  rounding while every value reads correctly. The values must still be finite.
  The new `CdmObject::to_covariance_rtn` returns the symmetric matrix of the
  rows the object holds, 3x3 to 9x9, validated positive semidefinite, for a
  consumer that needs a covariance, refusing it with `InvalidField` for
  `covariance_rtn` with `NotPositive`, and refusing a row given while an
  earlier row is absent with `Missing`, since its values have no place in the
  matrix (508.0-B-1 5.2.8).
- **Breaking.** The OPM, OEM and CDM errors gain the variants this work refuses
  with: `OpmError` and `OemError` `DuplicateField`, `UnitMismatch`,
  `MultipleMessages`, `UnknownField`, `MalformedLine` and `UnwritableText`; and
  `CdmError` `UnknownField`, `MalformedLine`, `UnknownObject`,
  `RepeatedObject`, `UnwritableText` and `HardBodyRadiusComment`. A match on
  any of these enums needs the new arms.
- **Breaking.** The OPM and OEM KVN and XML readers refuse a keyword or element
  that CCSDS 502.0-B-3 tables 3-1 to 3-3 or 5-2 to 5-4 do not define at its
  position when it carries a value (`OpmError::UnknownField`,
  `OemError::UnknownField`; 3.2.2.2, 3.2.3.1, 3.2.4.2, 5.2.2.2, 5.2.3.2), and a
  KVN line of the OPM, or of an OEM header or metadata block, that is not
  blank, a comment or an assignment (`MalformedLine`, 7.3.1), instead of
  ignoring them. A malformed OEM ephemeris data line is still skipped and
  reported in `Oem::skipped_states`; a `keyword = value` line among the
  ephemeris lines, which was skipped as one, is refused by name, since a data
  line holds no `=` (5.2.4.1). An element inside a `COMMENT` or
  `USER_DEFINED` element is refused by name, as the OMM and CDM readers refuse
  it, where the OPM and OEM readers kept only the text around it.
- **Breaking.** `opm::encode_kvn`, `opm::encode_xml`, `oem::encode_kvn` and
  `oem::encode_xml` return `Result<String, _>` and refuse what their reader
  would not return unchanged with `UnwritableText` and a `TextIssue`: a line
  break in KVN, whitespace the reader trims, an empty required value, a
  character XML 1.0 cannot carry in XML, a comment with trailing whitespace,
  comments with no keyword of their block to precede, an OPM `USER_DEFINED_*`
  name containing `=` or given more than once, an OEM ephemeris epoch holding
  whitespace, and an OEM comment positioned past the end of its list or out of
  order. A non-finite number is refused with `InvalidField`.
- **Breaking.** `CdmKvn` and `CdmObject` retain every item of CCSDS 508.0-B-1
  tables 3-1 to 3-4 and every comment, which the readers previously dropped:
  `ccsds_cdm_vers`, `message_for`, the header `comments` and
  `relative_comments`, the relative state vector (`relative_position_rtn_m`,
  `relative_velocity_rtn_m_s`), the screening period, volume frame, shape and
  size (`screen_volume_m`) and entry and exit times, and for each object its
  `metadata_comments`, OD parameters (`od_parameters`, `CdmOdParameters`) and
  additional parameters (`additional_parameters`, `CdmAdditionalParameters`)
  with their comments, `state_comments`, `covariance_comments`, and rows 7 to 9
  of the 9x9 covariance (`drag_covariance_rtn`, `srp_covariance_rtn`,
  `thrust_covariance_rtn`). The KVN and XML readers fill them and the writers
  write them back. A KVN comment belongs to the block of the keyword after it
  (6.2.5.2), and an XML comment directly in `<data>` to the logical block after
  it, so the standard's KVN and XML examples read to the same comments. A row
  of the 9x9 covariance with some but not all of its terms is refused naming
  the first missing term (5.2.8). The OD observation and track counts are read
  as non-negative integers (table 3-4). A blank numeric or count value in KVN
  reads as absent, as the ODM readers take it, where it refused the message;
  a blank text value still reads as empty text. An element inside a `COMMENT`
  is refused by name. The writers wrote
  `CCSDS_CDM_VERS = 1.0` whatever the message stated, and now write the stated
  version or none.
- **Breaking.** The CDM KVN reader refuses a line that is not blank, a comment
  or an assignment with the new `CdmError::MalformedLine` (6.3.1.1), and a
  keyword tables 3-1 to 3-4 do not define that carries a value, or an object
  keyword before the first `OBJECT` line, with the new `CdmError::UnknownField`;
  it previously skipped both. A line starting with `COMMENT` but not followed
  by a blank, such as `COMMENTS = x`, was dropped as a comment and is now read
  as a keyword, and a lowercase `comment` line, which 6.3.1.5 does not make a
  comment, is refused by name; one following the `HBR =` convention previously
  supplied the hard-body radius.
  The optional-keyword example of 508.0-B-1 3.6.3 prints `TRACKS USED` for
  `TRACKS_USED`, and that line is refused by name. The XML reader reads each
  value from the element that owns it (4.3, tables 4-1 and 4-2) and refuses an
  element the tables do not define at its position when it holds a value. An
  object block is assigned by its `OBJECT` value, so blocks given as
  `OBJECT2` then `OBJECT1` are read as they state rather than swapped, and a
  value other than `OBJECT1` or `OBJECT2`, or two blocks for one object, is
  refused with the new `CdmError::UnknownObject` or `CdmError::RepeatedObject`.
- **Breaking.** `cdm::encode_kvn` and `cdm::encode_xml` refuse what their
  reader would not return unchanged with the new `CdmError::UnwritableText` and
  a `TextIssue` (re-exported as `cdm::TextIssue`): a line break in KVN,
  whitespace the reader trims, an empty XML value or version, which reads back
  absent, a character XML 1.0 cannot carry in XML, a comment with trailing
  whitespace, and header comments with no header keyword to precede. Comments
  of the relative metadata/data, OD parameters or additional parameters with
  no value of their block after them are written in KVN before a blank
  `MISS_DISTANCE`, `RECOMMENDED_OD_SPAN` or `AREA_PC`, which reads back as
  absent, so they read back in their block. Text was previously written
  unchecked. The XML writer states the version only
  in the `version` attribute (4.3.3.9) rather than also as a header element
  that 4.3.4.3 does not list, which the reader still accepts, and writes no
  element for an absent value.
- **Breaking.** A CDM comment follows the `HBR = <value>` convention only when
  its text after `=` is empty or one finite number alone or followed by `m` or
  `[m]`. Any other text, such as `HBR = 0.02 km`, which was read as 0.02 m, or
  `HBR = TBD`, which refused the message, is an ordinary comment, neither read
  as a radius nor refused. A convention comment stays among the comments where
  it was, unless it reads exactly as the writers state a radius (`HBR = ` and
  the shortest round-tripping decimal), which the readers take as the radius
  alone. The radius is read from the first such
  comment in writing order in both encodings, where the XML reader looked only
  outside the segments, and from an `HBR` keyword, which the KVN reader
  ignored, or element of the relative metadata/data; an `HBR` keyword or
  element and the first convention comment that disagree are refused with
  `DuplicateField`. The writers state a radius the retained comments do not by
  adding the comment before the relative metadata/data comments, or before the
  header comments when one of them follows the convention, and refuse a
  retained comment that would read back as a radius when the message holds none
  with the new `CdmError::HardBodyRadiusComment`.
- **Breaking.** The constellation catalog builders read the `Option`
  `Omm::norad_cat_id`: `SkippedOmm::norad_id` is an `Option<u32>`, and a
  record without `NORAD_CAT_ID` is refused with the new
  `ConstellationError::MissingNoradId`, naming its object, where a catalog
  number was always present.
- **Breaking.** `OmmArray::skipped` is a `Vec<OmmSkippedRecord>` giving each
  skipped GP JSON array element or GP CSV data record's zero-based `index` and
  the `OmmError` `reason` it was not read, instead of a count; `skipped.len()`
  is the former count. A CSV row whose field count differs from the header's is
  reported with `OmmError::CsvColumnCount`.
- **Breaking.** The OMM, OPM and CDM KVN readers read a numeric keyword's unit
  in brackets and the XML readers a `units` attribute, including the two
  `BSTAR` spellings `1/[Earth radii]` and `1/ER` of 502.0-B-3 tables 4-3 and
  8-4. A unit that contradicts the table, and any unit on a dimensionless or
  text keyword such as `[n/a]` (502.0-B-3 7.7.1.3, 508.0-B-1 6.2.4.2), is
  refused with `UnitMismatch` instead of being stripped or ignored. CDM XML
  units are those of the KVN tables (508.0-B-1 4.3.10), so a `MISS_DISTANCE`
  tagged `km` is refused rather than read as metres and rewritten with `m`.
  Text values keep trailing bracketed text: the OPM, OEM and CDM readers
  previously stripped it from every value, so an object name ending in
  brackets lost that text.
- **Breaking.** `Oem::skipped_states` is a `Vec<OemSkippedState>` giving each
  skipped KVN ephemeris line's number, segment, text and `OemStateLineError`
  reason, instead of a count. The OEM KVN header is read only from the lines
  before the first `META_START`, so a header keyword inside a metadata block no
  longer fills the header.
- **Breaking.** OEM KVN covariance sections are read in the form of 502.0-B-3
  5.2.5 and 7.4.1.3: one or more matrices, each an `EPOCH`, an optional
  `COV_REF_FRAME`, and six rows of one to six lower-triangle values. The
  standard's own covariance example previously failed to parse. The keyword form
  (`CX_X = ...`) that earlier versions wrote is still read. The writer emits the
  row form, with all of a segment's matrices in one section (5.2.5.1).
- **Breaking.** A CDM velocity covariance block that gives some but not all of
  its 15 terms is refused naming the first missing term, since 508.0-B-1 table
  3-4 makes every term of the 6x6 position/velocity submatrix obligatory; it was
  previously dropped. A block with none of the terms still reads as a
  position-only covariance.
- CDM KVN writing omits an absent header or relative-metadata value instead of
  writing a blank line that read back as empty text, or failed as a missing
  number. CDM XML writing states the hard-body radius as an `HBR = <value>`
  relative-metadata comment, which the XML reader recovers as it does an `HBR`
  element, so the radius survives an XML round trip.
- CCSDS NDM epochs accept the day-of-year form `YYYY-DDDThh:mm:ss` of
  502.0-B-3 7.5.10, which the standard's OMM examples use, and the CCSDS KVN
  readers end lines at CR, LF, CR LF and LF CR (7.3.7). A carriage return
  inside an OMM KVN value now ends the line.
- The `sidereon` facade's `Error` names the failed solve for static PPP errors, `PPP float solve failed: …` and `PPP fixed solve failed: …`, where it printed the core error alone.
- **Breaking.** `SbasBlock::encode` returns `Result<Vec<u8>>` and refuses, with the new `Error::SbasEncode(Box<SbasEncodeError>)` naming the message type and field, every value it used to truncate, fill or drop: a field value wider than its field, which was masked to the field width; a long-term half with other than one record under the velocity code or two without it, where a missing record was written as a zero record and extra records were dropped; a rate, clock-drift or time-of-day value in a record of a half without the velocity code, which was dropped; a velocity-code record without a time of day, which was written as 0; reserved segments whose widths differ from the message layout, where a missing segment was written as zeros, segments past the 212 data bits were cut, and those given to message types 1 through 6 were ignored; a raw payload other than 27 bytes with its last four bits zero, where short input was zero-padded and long input cut; a fast-correction type outside 2 through 5, or an unsupported-message type the decoder reads as a typed message or wider than six bits, which was written as whatever its low six bits named; and a preamble other than `0x53`, `0x9A` and `0xC6`.
- **Breaking.** `SbasBlock` gains `pad_bits`, the six bits that complete the last byte of either wire form, read as written and written back, so an unedited decoded block encodes to the bytes it was read from. They were dropped on reading and written as zero. A 29-byte body cut from a framed block carries the first six CRC bits there, which RTKLIB `readmsgs` masks off.
- `SbasBlock::decode_with_policy` and `SbasBlock::encode_with_policy` take the new `SbasPolicy`. `Strict`, the policy of `decode` and `encode`, refuses a preamble other than the three SBAS values; `Lenient` reads and writes it as held and reports an `SbasDeparture::UnrecognizedPreamble`. A framed block whose CRC does not match is refused under both.
- **Breaking.** `SbasLogBlock` gains `declared_message_type`, the message-type field of an EMS record or the fourth header field of an RTKLIB record, which the readers read and discarded, and `message_type()`, the type the bytes carry. The new `parse_ems_log` and `parse_rtklib_log` take `SbasLogOptions` and return an `SbasLog` holding the blocks, every line read as no record with its line number and kind (blank, comment or other), every record line left unread with its `SbasLineRefusal`, and the departures read under `SbasPolicy::Lenient`; `parse_ems_lines` and `parse_rtklib_lines` read with default options, under `Strict`, return the blocks, and return an error for a line the log readers would leave unread. A declared message type that differs from the type the message carries is refused under `Strict` and reported as `SbasDeparture::DeclaredMessageType` under `Lenient`. The EMS User Interface Document derives that field from message bits 9 to 14.
- **Breaking.** The SBAS log readers refuse records whose field positions are unknown, which they used to read with fields dropped or skip: an EMS comma line with a numeric PRN or calendar and other than eight or nine fields, where fewer were skipped and fields between the seventh and the last were ignored; one with an empty field before its last non-empty field, where empty fields were removed and the fields after them shifted; an EMS message-type field that is not an integer from 0 through 63; an RTKLIB record with other than four header fields, where extra fields were ignored, or whose fourth field is not a message type; an RTKLIB line whose first field is a decimal number but that has no `:`, which was skipped. A line starting with `#` is a comment in both layouts of the EMS reader and in the RTKLIB reader, and a line starting with `%` in the RTKLIB reader, where a commented comma or RTKLIB record was refused as malformed. Empty fields after an EMS comma record's message are accepted.
- EMS two-digit years 70 through 99 read as 1970 through 1999, as RTKLIB `readmsgs` reads them, where they read as 2070 through 2099.
- **Breaking.** `SbasCorrectionStore::ingest` applies the new `SbasMessage::validate`, the validation `SbasBlock::encode` applies, and refuses with `Error::SbasEncode` a message the wire form cannot carry as held, changing nothing: among others, reserved segments that do not match the message layout and field values wider than their wire field, which it stored as held. It applied fast corrections whose message type is outside 2 through 5 to the first mask block, clamped a type 24 block ID above 3 to 3, applied a rate, clock drift or time of day held by a record of a half without the velocity code, took the message epoch as the reference time of a velocity-code record without a time of day, and applied any number of records in a half. The decoder produces only messages that pass.
- The SBAS log readers read NovAtel OEM4 `#RAWWAASFRAMEA` and OEM3 `$FRMA` lines as RTKLIB `readmsgs` reads them, in both `parse_ems_log` and `parse_rtklib_log`: GPS week and seconds, PRN, and for OEM4 the message ID, kept as the declared message type, and the frame. Both readers skipped these lines. An OEM4 line's NovAtel CRC-32 and an OEM3 line's XOR checksum are checked when written; a line whose checksum differs, or is not written as one, is listed in `SbasLog::refused_lines` as `SbasLineRefusal::ChecksumMismatch` and the rest of the log is read. An OEM3 week below 1024 is a 10-bit week, resolved to the full week closest to `SbasLogOptions::reference_week`; RTKLIB adds 1024, which names the right week only from 1999 to 2019. Without a reference week the line is listed in `SbasLog::refused_lines` as `SbasLineRefusal::AmbiguousWeek` and the rest of the log is read.
- A GEO without a fresh fast correction follows `SbasSolveMode` in `SbasCorrectedEphemeris` and `SbasCorrectedEphemerisOwned`: under `SbasOnly` it has no state and no velocity, where its navigation state was returned with a zero fast correction added. Under `MixedAugmentation` the uncorrected navigation state is returned, as before.
- **Breaking.** `parse_tle_file` keeps every element set that reads and reports
  every other non-blank line: `TleFile::skipped` becomes the `rejected` list of
  `RejectedTleRecord`s, each with its one-based line number, its name line, and
  a `TleRecordIssue` (`Invalid` with the parse or SGP4 error, `MissingLine2`,
  `OrphanLine2`, `OrphanName`); `skipped()` counts them. A stray line 1 or line
  2 and a name line with no element set after it were dropped without a report.
  `NamedSatellite` gains `line_number` and `checksum_warnings`.
- **Breaking.** TLE reading follows a `TlePolicy`, `Strict` by default in
  `tle::parse`, `Satellite::from_tle` and `parse_tle_file`: a column-69 digit
  that disagrees with the checksum (`TleError::ChecksumMismatch`) or a column 69
  that is not a digit (`TleError::ChecksumNotDigit`) is refused. These were
  accepted before. `TlePolicy::Lenient`, through `tle::parse_with_policy`,
  `Satellite::from_tle_with_policy` and `parse_tle_file_with_policy`, reads them
  and reports each one, as Vallado's `twoline2rv` reads; its verification set
  carries element sets 33333, 33334 and 33335 with mismatched checksums. A line
  that ends before column 69 is read and reported under both policies.
  `ChecksumWarning` replaces `expected` with `kind` (`Mismatch`, `NotDigit`,
  `Missing`). `tle::line_checksum` computes the checksum. A `Satellite` restored
  from its serialized lines is read leniently, so every satellite the crate
  serializes reads back.
- **Breaking.** `tle::encode` restates what `tle::parse` read. `TleElements`
  keeps each assumed-decimal field's source text in `bstar_text` and
  `mean_motion_double_dot_text` and writes it back while it decodes to exactly
  the stored value, so `" 00000+0"` no longer becomes `" 00000-0"` and
  `" 01234-4"` no longer becomes `" 12340-5"`, which could decode one unit in
  the last place away. Without the text the
  writer takes the first spelling that decodes to the same bits, from the
  normalized exponent up four places, and rounds only a value with no exact
  spelling. `elset_number`, `rev_number` and `ephemeris_type` are `Option<i32>`:
  a blank field reads as `None` and is written blank, where it read as 0 and was
  written as 0. `to_element_set` treats a blank ephemeris type as 0, as
  `twoline2rv` does.
- **Breaking.** `tle::encode` refuses by name, with `TleError::InvalidField`,
  every value its field cannot hold: an epoch year outside 1957-2056 (it was
  written modulo 100 and read back a century away), a classification that is not
  one printable character, an international designator over eight characters, an
  epoch day, first derivative, angle, eccentricity, mean motion, ephemeris type,
  element set number or revolution number wider than its column, a B\* or second
  derivative of magnitude 1e9 or more, and any non-finite value. Such values
  were written wider than their field, which shifted the later columns, and the
  line was then cut at column 68, which dropped the end of the revolution or
  element set number. A B\* or second derivative below 1e-10 is spelled from
  exponent `-9` upward, where it previously took a two-digit exponent. `fit_tle`
  reports these through `TleFitError::TleEncode`.
- The TLE reader refuses an epoch year that is not digits (`-1` read as 1999)
  and an assumed-decimal sign column holding anything but blank, `+` or `-` (a
  digit there was dropped). It reads blank digits of the second-derivative field
  as `0`, as `twoline2rv` does, where it refused them. The documentation of
  `TleElements` and `ElementSet` states that the first- and second-derivative
  fields hold the TLE values ṅ/2 and n̈/6 as written.
- **Breaking.** SPK queries follow CSPICE `SPKSFS` and `SPKGEO` statement for
  statement. For each body the one segment used is the highest-priority segment
  whose target is that body and whose coverage includes the epoch: the
  last-loaded kernel first, and within a kernel the last segment first. The
  target and observer chains are joined at their first common body. The previous
  search walked segments in either direction, so a later segment naming the body
  as its center could win over the body's own segment, and it fell back to
  lower-priority segments on an unsupported type, a frame mismatch or a
  position-only leg. An unsupported type is now an error, and a query whose
  target equals its center returns the zero state, as `SPKGEO` does.
- **Breaking.** Legs in different NAIF inertial frames (1-21) are rotated with
  the constant `CHGIRF` rotations, built as SPICELIB's `IRFROT` builds them,
  where they were refused. `SpkError::FrameMismatch` is replaced by
  `SpkError::NonInertialFrameRotation`, returned only for a rotation involving
  another frame. `spk_state_in_frame` names the output frame; `spk_state`
  returns the frame of the first segment evaluated, which `SpkState::frame`
  states. `inertial_frame_rotation`, `inertial_frame_name` and
  `NAIF_INERTIAL_FRAMES` expose the table. `SpkKernels` holds several kernels in
  load order, a later-loaded kernel taking precedence.
- **Breaking.** `SpkState::velocity_km_s` is `[f64; 3]`. Type 2 segments return
  velocity, the derivative of the Chebyshev expansion divided by the record
  radius, as CSPICE `SPKE02` does through `CHBINT`; the velocity was `None`, and
  `observe` replaced it with a one-second finite difference, which is removed
  with `ObserveError::UnsupportedSpkFrame`. `evaluate_type2_state` returns
  position and velocity. Type 2 and 3 values are evaluated with the `CHBINT` and
  `CHBVAL` recurrences read straight from the kernel bytes, so they can change
  in the last bits. An epoch inside a segment's coverage but past `INIT + N *
  INTLEN` is evaluated with the last record, as `SPKR02` and `SPKR03` do, where
  it was refused.
- **Breaking.** `ValidityMode::default()` is `Strict`, so `from_utc_validated`
  refuses an instant outside UT1 coverage unless the caller asks for
  `Permissive`. `TimeScales` gains `ut1_degraded`, set by every constructor.
  Outside the UT1 table delta-T follows the curve Skyfield 1.54 `build_delta_t`
  splices around its table: Table S15 (2020) of Morrison, Stephenson, Hohenkerk
  and Zawilski before the table, a cubic from the table's last value and
  last-year slope to the Stephenson, Morrison and Hohenkerk (2016) parabola
  after it, and that parabola beyond. It previously held TT-UT1 at the table
  edge. `from_utc` and `from_scale` still return such a value, because TT and
  TDB do not depend on UT1, and mark it. A caller UT1 table is spliced relative
  to its own ends. The embedded table documentation gives its actual end, MJD
  61589, and notes that its last rows are IERS predictions.
- **Breaking.** The frame transforms that read UT1 (the sidereal times,
  GCRS/ITRS in either direction, mean-of-date to ITRS, GCRS topocentric) refuse
  a UT1 outside the table with `FrameTransformError::Ut1OutsideCoverage`, and so
  do the pass search, orientation providers and everything built on them;
  `with_ut1_validity` with `ValidityMode::Permissive` accepts it and reports the
  departure. The pass search scored a failed look angle as -90 degrees and
  returned no passes, and the reduced-orbit fit panicked; both return the typed
  error.
- **Breaking.** Every entry point that reads UT1 refuses an instant outside the
  UT1 table by default and has a permissive route that returns the result with
  the departure in a `Validated`: a `_with_validity(.., ValidityMode)` variant
  where the entry point builds its own time scales (passes, look angles, ground
  track, visibility, observe, Sun/Moon az/el and illumination, rise/set and
  meridian transits, coverage grids, `EarthOrientation`, station displacement,
  reduced orbits, precise-orbit fits, PPP corrections), `with_ut1_validity`
  where it takes caller time scales, and `with_validity` on the
  Earth-orientation providers. A search checks every instant it evaluates, so
  under `Strict` a window reaching past the table is refused rather than cut
  short. `sun_elevation_deg` and `moon_elevation_deg` return a `Result` instead
  of panicking, and `piecewise_drift` skips only an out-of-range epoch, where it
  dropped every failing epoch.
- **Breaking.** SSR-corrected ephemerides take a UT1 `ValidityMode`
  (`with_validity`, default `Strict`). A centre-of-mass orbit's antenna-offset
  conversion outside the UT1 table returns `Error::Ut1OutsideCoverage` (through
  `corrected_state_checked` and `ObservablesError::Ephemeris`) instead of making
  the satellite unavailable without a reason; under `Permissive` it uses the
  long-term UT1 and reports the departure (`corrected_state_checked`,
  `ut1_departure`). The `Option`-returning SSR and SPP entry points still return
  `None` for a refusal. Propagation reports a departure accepted by a permissive
  body-fixed frame provider in the new `PropagationResult::ut1_degraded` field
  and in `PropagationContext::ut1_departure`, and precise-orbit fits pass it
  through their UT1 policy: refused by default, reported in
  `Validated::degraded` under `Permissive`.
- **Breaking.** A UT1 refusal is a typed `Ut1OutsideCoverage(DegradeReason)`
  variant in `PassError`, `EventFinderError`, `AlmanacError`,
  `ReducedOrbitError`, `OrbitFitError` and `PropagationError`, where it was
  `InvalidInput` with the field `ut1`, `InvalidOption` or `ForceModelFailure`;
  `DegradeReason` implements `Display`. The built-in RK4 and DP54 integrators
  record the UT1 departure a permissive body-fixed frame provider accepted in
  `PropagationResult::ut1_degraded` and pass it back to the `PropagationContext`
  even when the run fails. An `EarthOrientation` accepted outside the UT1 table
  keeps the flag on its `time_scales()`.
  `EarthOrientationProvider::ut1_validity` reports a provider's policy, and a
  precise-orbit fit refuses up front, with `OrbitFitError::Ut1ValidityMismatch`,
  an orientation or propagation provider whose `ValidityMode` differs from its
  own. Pass searches never probe outside their window when refining a
  culmination, so a window ending exactly at the last covered UT1 instant is
  accepted under `Strict`.
- **Breaking.** `EphemerisSource` gains `try_position_clock_at_j2000_s`, which
  the SSR-corrected sources override, and every solve that reads a source
  through it returns a UT1 refusal as a typed `Ut1OutsideCoverage` error instead
  of dropping the satellite: SPP (`SppError`, also through DGNSS, PPP auto-init
  and FDE), the static solve (`StaticSolveError`), scenario synthesis
  (`ScenarioError`), ARAIM geometry (`AraimError`, and `SbasPlError` from it),
  the float and kinematic PPP solves (`FloatSolveError`, `KinematicSolveError`,
  and `FixedSolveError::Float`), and the RTK RINEX arc (`RtkRinexArcError`). The
  PPP solves fail with the typed error when a refusal meets the SSR/HAS bias
  lookup or the bias exclusion pass, where it became a missing bias or an
  unavailable transmission time; the lookup report marks such an observation
  `SsrIfCombinationStatus::Ut1OutsideCoverage`. A departure accepted under a
  permissive UT1 policy is reported in `SolutionMetadata::ut1_degraded`,
  `StaticSolutionMetadata::ut1_degraded` or `AraimGeometry::ut1_degraded`.
  `SppError`, `StaticSolveError`, `ScenarioError`, `FloatSolveError`,
  `KinematicSolveError` and `RtkRinexArcError` are not `non_exhaustive`, so a
  match on them outside the crate needs the new variant. The `Option`-returning
  `position_clock_at_j2000_s`, `corrected_state` and
  `applied_orbit_clock_solution` still return `None` for a refusal.
- New public type aliases: `ephemeris::PositionClock` (`([f64; 3], f64)`),
  `ephemeris::PositionClockGroupDelay` (`([f64; 3], f64, Option<f64>)`) and
  `orbit::PositionVelocity` (`([f64; 3], [f64; 3])`).
- `SsrCorrectionSource` gains `try_applied_orbit_clock_solution`, with a default
  that wraps `applied_orbit_clock_solution` and never refuses; the SSR-corrected
  sources override it to return a UT1 refusal as `Error::Ut1OutsideCoverage`.
  `DegradeReason` derives `Hash`. `spp::PositionClock` and
  `spp::PositionClockGroupDelay` are also re-exported as
  `ephemeris::PositionClock` and `ephemeris::PositionClockGroupDelay`.
- The fallible reads cover the single-frequency group-delay reads the SPP, DGNSS
  and tight GNSS/INS models use:
  `EphemerisSource::try_position_clock_group_delay_at_j2000_s` and
  `ObservableEphemerisSource::try_observable_state_group_delay_at_j2000_s` keep
  a UT1 refusal typed and carry a departure. Their defaults read through
  `try_position_clock_at_j2000_s` and `try_observable_state_at_j2000_s`, so a
  source that states its refusals there keeps them here; the SSR-corrected
  sources and every forwarding source override them, the broadcast store and the
  SBAS-corrected sources keep their one-evaluation reads, and the per-solve
  transmit-state memo remembers a state or its absence but never a refusal.
  `SsrCorrectedEphemeris::corrected_state_with_group_delay_checked` and its
  owned counterpart are new, `applied_orbit_clock_status` reports a refused
  centre-of-mass state as the new `SsrStateUnavailable::Ut1OutsideCoverage`
  (never falling back to the broadcast state), and `Validated::transpose` turns
  a `Validated<Option<T>>` into an `Option<Validated<T>>`.
- **Breaking.** The static reference-station solve, DGNSS and the tight GNSS/INS
  update return a UT1 refusal from the ephemeris source as a typed
  `Ut1OutsideCoverage` error (`StaticReferenceModeError`, `DgnssError`,
  `FusionError`) instead of a string reason, a skipped base satellite or a
  generic ephemeris error, and a tight update refused this way leaves the filter
  unchanged. A departure accepted under a permissive UT1 policy is reported in
  `ut1_degraded` on `StaticReferenceStationSolution` and its per-mode solutions
  and on `FusionUpdate`, and in the DGNSS solution's metadata.
  `ObservableEphemerisSource` gains `try_observable_state_at_j2000_s`, and
  `dgnss::pseudorange_corrections_validated` is new.
- `DeclaredScenarioSource` forwards every method the source it wraps may
  override: its SSR corrections, which SSR bias application reads, its own
  satellite velocity, and its batch state evaluation, as well as the fallible
  reads. A scenario built on an SSR-corrected source reported no SSR
  corrections, so a PPP solve through it refused its SSR biases, and its
  velocity was differenced from positions half a second either side, across any
  correction boundary.
- **Breaking.** The PPP SSR bias check reports an ephemeris-source error it has
  no specific case for as `SsrTransmitTimeFailure::Source`, carrying the error,
  where it read the error as "no orbit and clock solution applied".
  `SsrTransmitTimeFailure` is no longer `Copy`.
- **Breaking.** `SpaceWeatherPolicy::default()` refuses Ap values the file does
  not state: the quiet Ap of 4 in the monthly-predicted region, and a blank
  three-hour Ap bin filled from the daily average. `space_weather_at`,
  `ap_array_at` and `SpaceWeatherSource::Table` used to insert those values
  without a report. `SpaceWeatherPolicy::lenient()` allows both and reports each
  substitution; `ap_history_at_with_policy` returns an `ApHistorySample` with
  the least-trusted row class read, `ap_defaulted`, and the count of filled
  bins; `SpaceWeatherSource::TableWithPolicy` carries a policy into drag.
- **Breaking.** A CelesTrak fixed-width space-weather row takes its class from
  the F10.7 flux qualifier: `Q` 2 (interpolated or extrapolated) and `Q` 4 (CSSI
  interpolation) read as `Interpolated`, and `Q` 3 (no observation) reads as the
  new `ObservationClass::NotObserved`, which `SpaceWeatherPolicy::default()`
  refuses unless `allow_not_observed` is set; `Q` 2 and 3 read as `Observed`
  before. The CSV encoding writes `INT` only for the CSSI interpolation and
  `OBS` for every other observed day, as CelesTrak does, and the text encoding
  states a CSV `INT` row as `Q` 4, so it reads back as `Interpolated`.
- Space weather readers keep an out-of-order row, sort it into place, and report
  it as a warning, where they dropped it. Every row dated before the latest date
  already read in its class list is reported, not only one earlier than the row
  before it, and daily- and monthly-predicted rows are ordered separately, so a
  monthly row dated before the last daily row is kept. A duplicate date keeps
  the first row in file order and reports the rest. Cp must be exact tenths
  within 0-25.5, where other values were rounded or saturated. A text-format
  line outside any section and an unreadable `NUM_*_POINTS` count are reported.
- The `sidereon` command line `inspect` and the MCP `inspect_file` tool
  recognize a format from its own identifying text (the RINEX, CRINEX or ANTEX
  header label, the SP3 version line, a TLE line pair) and read the file with
  that format's parser. A malformed NAV, SP3, OBS or ANTEX file now fails with
  that parser's error, where every parser was tried in turn and the file was
  reported as an unrecognized type or, in the MCP tool, as whatever parser
  happened to accept it. CRINEX files are decoded and read. A TLE file keeps its
  readable element sets and lists each rejected record and checksum finding with
  its line number, where one bad record made the whole file unrecognized.
  `--window` names the detected format when the file is not SP3.
- **Breaking.** `BroadcastRecord::issue_of_data` is `Option<BroadcastIssue>` and `BroadcastRecord::sv_accuracy_m` is `Option<f64>`. A RINEX 4 CNAV or CNAV-2 record has no issue of data, no accuracy where URA_ED is the no-prediction index, and no fit interval, since the record states none of them; the reader filled in `round(toe / 300)`, 8192 m and 3 hours. A blank or unreadable accuracy, and a GPS fit field that is negative or does not read, are not known: the record keeps its orbit and clock with the field `None` and the departure reported, where the record was lost. `BroadcastRecord` gains `stated: StatedNavFields`, the fields the models do not use as the record states them: GPS and QZSS IODC, codes on L2 and L2 P data flag, the Galileo data-source word, the BeiDou AODC, the transmission time and the spare fields. `iodc()`, `l2_codes()`, `l2p_data_flag()`, `galileo_data_sources()`, `beidou_aodc()` and `transmission_time_sow()` read them. The writer restates each one where it wrote `0.0`, `1.0`/`2.0` or a blank field.
- **Breaking.** `NavMessage` gains `NavicLnav` and `GalileoUnclassified`. The Galileo message is read from the data-source word by RINEX 3.05 Table A8: the source bits where they name one message, else the clock bits (bit 9 for E5b,E1 is I/NAV, bit 8 for E5a,E1 is F/NAV), else no message, `GalileoUnclassified`, which is used with the BGD E5b/E1 as RTKLIB's default Galileo selection uses such a record and is kept by `BroadcastStore::from_nav`. A word with no source bit read as I/NAV and one with I/NAV and F/NAV bits as F/NAV, whatever the clock bits. Only the patterns the table forbids, bits 0-2 all set or bits 8 and 9 both set, are departures, which the strict reader refuses. The word is converted to the nearest integer, as RINEX 3.05 section 6.9 reads a bitwise field, where a value that is not a whole number was refused. A record that states no word is written with its message's source bits and the clock bit they imply, 517 for I/NAV and 258 for F/NAV, as RTKLIB's RTCM decoder states them, where it was written `1.0` or `2.0`; Galileo records built from RTCM 1045 and 1046 state those words.
- **Breaking.** `encode_nav` returns `Result<String, NavWriteError>` and writes `PGM / RUN BY / DATE`, which RINEX 3 and 4 require. It refuses a record set holding both a CNAV-family record, which only RINEX 4 holds, and an unclassified Galileo record, which only RINEX 3 holds, and a CNAV-family record without CNAV parameters, which panicked. `parse_nav_file` reads a whole file into a `NavFile` that keeps every header record and every block, decoded or not, with its text and line number, and `encode_nav_file` writes it back: a file read and written unchanged comes back byte for byte. A header or entry is restated from its text only when that text reads, in the file's version, as the value held, and an entry only when it reads with no departure it did not already have; otherwise it is formatted from its fields in the file's version, RINEX 2, 3 or 4, including GLONASS, SBAS, NavIC, system time offset, Earth orientation and ionosphere records. `NavHeader` holds the version, file type, program, comments, ionosphere rows, `TIME SYSTEM CORR` and `DELTA-UTC` rows, `LEAP SECONDS` and every other header record. `rinex::nav` adds `parse_nav_file`, `encode_nav_file`, `parse_sbas`, `NavFile`, `NavHeader`, `NavEntry`, `NavEntryKind`, `NavItem`, `UndecodedBlock`, `UndecodedReason`, `NavVersion`, `NavEpoch`, `NavWriteError`, `NavDiagnostic`, `OtherNavBlock`, `OtherNavBlockKind`, `HeaderIonoRow`, `TimeSystemCorrection`, `SystemTimeOffset`, `EarthOrientation`, `IonosphereFrame`, `IonosphereModel`, `SbasRecord` and `StatedNavFields`; `ephemeris` adds `satellite_clock_bias_s`, `SbasRecord` and `StatedNavFields`.
- **Breaking.** `NavParseError` gains `UnexpectedLine`, a non-blank body line that belongs to no record, and `ExtraRecordLines`, non-blank lines after a record beyond its layout. The strict readers refuse both, where the lines were ignored or appended to the record before them. `SkippedNavBlock` and `SkippedGlonass` gain the block's 1-based `line`. `NavParse` gains `departures`, departures from the format read through with their line, and `other`, the blocks of kinds `parse_nav` does not return (GLONASS, SBAS, system time offset, Earth orientation, ionosphere, and the BeiDou CNAV-1/2/3 and NavIC L1 frames, which are recognized and not decoded); the lenient reader dropped these without a count. `GlonassParse` gains `invalid` and `departures`, and `parse_glonass_lenient` keeps every readable record where it stopped at the first malformed one. `parse_sbas` reads SBAS records.
- **Breaking.** Header records are recognized by their label in columns 61-80 exactly, as RTKLIB `readrnxh` reads them. A label anywhere else in the line, such as `LEAP SECONDS` or `END OF HEADER` inside a `COMMENT`, was taken as that record: a comment containing `END OF HEADER` ended the header, and one starting `LEAP SECONDS` failed the leap-second read. A label that starts after column 61 is not one, and text past column 80 is not part of it.
- **Breaking.** `GlonassRecord` gains `epoch_utc_j2000_s` (the epoch as stated), `stated_freq_channel`, `message_frame_time_s`, `age_days`, and the RINEX 3.05 and 4 fourth orbit line: `status_flags`, `l1_l2_group_delay_field_s`, `urai` and `health_flags`, with `l1_l2_group_delay_s()`, `status_flags_word()` and `health_flags_word()` reading the not-known values `.999999999999E+09` and `999999999999` as `None` and the flag words as the nearest integer. `is_healthy()` applies RINEX 3.05 Table A10 (4.01 Table A15): the `Bn` health bit is 0; where the health flags state `AC` (bit 1), the almanac health `C` (bit 0) is 1, `C` being ignored when `AC` is 0; and the string-3 health bit `l(3)` (bit 2) is 0 unless the status flags state a GLONASS type other than GLONASS-M/K, for which the tables do not define it. RTKLIB demo5 applies the same bits with `svh = Bn | flags << 1`, excluding `(svh & 9) != 0 || (svh & 6) == 4`, without the type condition. `single_frequency_group_delay_s()` is RTKLIB `prange`'s G1 term `-ΔτN / (γ - 1)`, and `BroadcastStore::single_frequency_group_delay_s` returns it for GLONASS. `clock_bias_s()` is RTKLIB `geph2clk` at a satellite clock time, the GLONASS counterpart of `satellite_clock_bias_s`. `toe_utc_j2000_s` is the epoch rounded to the 15-minute grid, as RTKLIB rounds `tb`, and `toe_gpst_j2000_s()` converts it with the crate's leap-second table at that instant, as RTKLIB `utc2gpst` does, where the header `LEAP SECONDS` count was used and a file without one served no GLONASS state. A channel above 128 reads as that value less 256, as RTKLIB reads it, and the stated value is kept and written back. The strict reader refuses a RINEX 3.05 or later record without its fourth orbit line, which the lenient reader keeps with a departure.
- **Breaking.** `IonoCorrections` gains `qzss`, `navic`, `galileo_disturbance_flags` and `beidou_bdgim`. RINEX 4 ionosphere frames are read by system and message: GPS and QZSS `LNAV`/`CNVX`, BeiDou `D1D2` and NavIC `LNAV` as Klobuchar, Galileo `IFNV` as NeQuick G, BeiDou `CNVX` as BDGIM; a BeiDou frame was read as Klobuchar whatever its message. One rule selects the frames: each header set is replaced by the frame of its system and model transmitted latest, at or before the epoch for `BroadcastStore::iono_corrections_at(t)` and over the whole file for `BroadcastStore::iono_corrections()` and `parse_iono_corrections`. `parse_iono_corrections` took the last frame in file order, and every epoch used the last frame of the file. A set that neither the header nor a frame transmitted by the epoch states is `None`. RINEX SPP assembly takes the sets in effect at each epoch through the new `RinexSppAssemblySource::rinex_spp_ionosphere_at`, whose default leaves the whole-file set, and builds the GLONASS channel map once per run.
- **Breaking.** `BroadcastStore::from_nav` keeps every record it can read and reports the rest, where one malformed record, GLONASS record, or optional header row failed the whole file. `skipped()` lists the blocks it could not read and `departures()` the departures it read through, each with its line, and `header()` returns the file's header. A malformed optional header row (ionosphere, time system correction, leap seconds) leaves that value absent and is reported. SBAS records are read and evaluated as RTKLIB `seph2pos` evaluates them, within 360 s of `t0`, through `sbas_records()` and the store's state queries; NavIC LNAV records are read and evaluated with the GPS constants.
- **Breaking.** `BroadcastStore::from_nav` no longer drops unhealthy records. It keeps every record of the single-frequency messages, selects among a satellite's records as RTKLIB `seleph`, `selgeph` and `selseph` do, and applies RTKLIB `satexclude` to the selected record: a query has no state when that record's health word is not 0 (for QZSS with bit 0 masked, `svh & 0xFE`), when its ephemeris variance exceeds `MAX_VAR_EPH` = 300² m² (a URA above 192 m, which RTKLIB's URA index maps to 384 m or more, and a Galileo SISA of no accurate prediction), when a GLONASS record is not `is_healthy()`, or when a CNAV record states no URA prediction. Where an unhealthy record is the nearest, an older healthy record is no longer used in its place, as RTKLIB does not use one. A lookup by IODE, issue or SSR IOD applies the health part, since RTKLIB takes the variance of such a state from the correction. `BroadcastStore::new` excludes nothing.
- **Breaking.** `BroadcastStore` selects records as RTKLIB `seleph` and `selgeph` do. A Keplerian record serves queries within 7201 s of `toe` for GPS, QZSS and NavIC, 14400 s for Galileo, and 21601 s for BeiDou, whatever its fit interval; a Galileo record serves only queries after its `toe`; between two records equally far from the query the later one in RTKLIB's order (transmission time, `toe`, satellite, with repeated data sets removed) is taken. Queries between 7201 s and the fit-derived limit (up to 14400 s for a GPS record without a fit interval, 46800 s for a 26-hour fit) and QZSS queries past 7201 s are refused, as RTKLIB refuses them; the records stay in `records()`. BeiDou queries between 14400 s and 21601 s are served. A GLONASS record serves queries within 1800 s of `tb` (RTKLIB `MAXDTOE_GLO`), where the limit was 900 s. Selection by IODE, issue or SSR IOD takes the first matching record in that order.
- **Breaking.** `satellite_clock_offset_s` evaluates the clock polynomial at `t - toc` without refinement and forms the relativistic term as `-2·√(μA)·e·sin E / c²`, as RTKLIB `eph2pos` does; it refined `t - toc` twice, treating system time as satellite clock time. The new `satellite_clock_bias_s` is RTKLIB `eph2clk`, which refines a satellite-clock time into the bias. `eccentric_anomaly` is RTKLIB's Newton iteration to 1e-13, where it was a fixed-point iteration to 1e-12. The orbit adds the inclination terms as `(i0 + idot·tk) + δi` and rotates a BeiDou GEO with RTKLIB's `SIN_5`/`COS_5` constants and association. The G30 clock of the SSR oracle epoch moves by 2.8e-15 s and broadcast positions move in their last bits; the committed broadcast goldens are regenerated from the same recipe (`fixtures-generators/broadcast_goldens_rust_libm.py`, with the Rust `libm` port in `rust_libm_port.py`). The GLONASS clock refinement is RTKLIB `geph2clk`; it subtracted the clock from the running value on its second step. The store's GLONASS clock is the unrefined `-τN + γN·tk` that RTKLIB `geph2pos` pairs with the position, where the store used the refined clock.
- **Breaking.** The NavIC LNAV single-frequency group delay is the L5 user's `(f_S / f_L5)²·TGD`, which the IRNSS SPS ICD 1.1 section 6.2.1.5 states and RTKLIB `prange` applies as `SQR(FREQs/FREQL5)·TGD`; it was the TGD itself.

- **Breaking.** `rtcm::decode_messages` returns `Result<Vec<Message>>` and reads a byte stream in full or refuses it by name: a byte outside a CRC-valid frame (a stray byte, a CRC-24Q failure or a trailing partial frame) or a skipped frame is an error. It returned the frames it decoded and dropped every skipped frame and resynchronized byte without a trace. `decode_stream` reads a noisy stream frame by frame and reports each skip.
- **Breaking.** `StreamDiagnostics` gains `crc_failures`, the preambles whose declared frame lay in the buffer but failed its CRC-24Q, and `departures`. `FrameScanner` counts `resync_bytes()` and `crc_failures()`. `SsrStreamAssembler` accumulates resynchronized bytes, CRC-24Q failures and departures in `diagnostics()`, with offsets counted from the first byte pushed, and gains `with_policy`; it counted none of them before.
- **Breaking.** `RtcmPolicy` (`Strict`, the default, and `Lenient`) and `RtcmDeparture` cover input whose every field reads but which departs from RTCM 3: frame reserved bits that are not zero, bits after a message's last field other than the fewer than eight zero bits that align the body, and an MSM cell mask over the 64 bits RTCM 10403 allows, which RTKLIB `decode_msm_head` refuses. `Strict` refuses each by name: `decode_stream` skips the frame with `FrameSkipReason::Departure`, and `Message::decode` and the per-type `decode` methods return an error. `Message::decode_with_policy`, `decode_stream_with_policy`, `Message::encode_with_policy` and the per-type `encode_with_policy` methods read or write them under `Lenient` and report each. Each was read and dropped before, so a decode followed by an encode changed the bytes.
- **Breaking.** `StationCoordinates`, `AntennaDescriptor`, `MsmMessage` and the six ephemeris structs gain `trailing_bits`: every body bit after the last field, the zeros that align the body to a byte included, kept whenever those bits are anything other than fewer than eight zeros, read under `Lenient` and written back after the last field, so such a body re-encodes byte for byte. A tail set by hand is zero-padded to the byte when written and reads back with that padding; SSR keeps them in `padding_bits` and is held to the same rule. `encode` refuses a nonempty value by name. `StationCoordinates` and the ephemeris structs no longer implement `Copy`.
- **Breaking.** `RtcmDeparture::SsrRecordsShort` names an SSR body that ends before the records its header's satellite count states. `Strict` refuses it as truncated, as before. `Lenient` reads every complete record, as RTKLIB `decode_ssr1`..`decode_ssr7` do, keeps the header count as transmitted and the bits of the cut record in `padding_bits`, and reports both counts; `SsrMessage::decode_with_policy` and `SsrMessage::encode_with_policy` read and write such a message. RTKLIB also keeps a bias record cut inside its signal list; here that record is incomplete and is not read.
- **Breaking.** `sidereon::ssr_store_from_rtcm` reads every readable frame under `RtcmPolicy::Lenient` and returns `SsrRtcmIngest`: the store, the `StreamDiagnostics` (resynchronized bytes, CRC-24Q failures, skipped frames with their reasons, departures), the length of an unfinished frame at the end, and each message the store refused. It stopped at the first frame that failed to decode or ingest and passed over the bytes outside frames without a trace. `sidereon::ssr_store_from_rtcm_strict` refuses anything it cannot read and apply in full.
- `SsrStreamAssembler` records each frame it refuses in `diagnostics().skipped_frames` as well as returning its error, and `SsrStreamAssembler::finish` reads the retained bytes as the end of the stream, reading past a byte that only looks like a preamble to the frames behind it.
- **Breaking.** `DecodedFrame` gains `reserved`, the six header bits between the preamble and the length, and `encode_frame_with_reserved` writes a frame with them.
- **Breaking.** `MsmMessage` gains `signal_mask`, the DF395 signal mask as transmitted. The encoder rebuilt the mask from the signals that had cells, so a listed signal without a cell was dropped from the mask and the cell mask narrowed. `msm_signal_mask` builds a mask from a signal list. The MSM invalid values are exported by name: `MSM_ROUGH_RANGE_INVALID`, `MSM4_FINE_PSEUDORANGE_INVALID`, `MSM4_FINE_PHASE_RANGE_INVALID`, `MSM7_FINE_PSEUDORANGE_INVALID`, `MSM7_FINE_PHASE_RANGE_INVALID`, `MSM_ROUGH_PHASE_RANGE_RATE_INVALID` and `MSM_FINE_PHASE_RANGE_RATE_INVALID`.
- **Breaking.** `GlonassEphemeris` gains `negative_zero` and the `NEGATIVE_ZERO_*` constants. A 1020 sign-magnitude field transmitted as negative zero reads as `0`, as RTKLIB `getbitg` reads it, and keeps its sign bit so the body re-encodes as transmitted; it was written back as positive zero.
- **Breaking.** `StationCoordinates::encode` and `AntennaDescriptor::encode` return `Result<Vec<u8>>`. Every RTCM encoder (station, antenna, MSM, the six ephemerides, SSR) writes each field in its own width and refuses by name a value it would otherwise truncate, fill or drop: a value wider than its field, whose low bits were written; a message number that names another layout (an MSM number of another type or constellation, an SSR number of another group, or 4076, whose IGS SSR layout differs from the RTCM one written); a 1005 with an antenna height or a 1006 without; a descriptor string the message does not carry, which was dropped, or one it carries and lacks, which was written empty; an MSM7 satellite without extended info, written as 0; MSM4 extended info or phase-range rates, which MSM4 does not carry and which were dropped; `Some` of an MSM invalid phase-range rate, which reads back as `None`; an SSR header flag a message group does not carry, which was dropped, or lacks, which was written as false; SSR records in a list the group does not write, a high-rate clock `c1` or `c2`, which were dropped; and an SSR satellite count that differs from the number of records written. `UnsupportedMessage::encode` refuses a body whose first 12 bits differ from its `message_number` or whose number the codec decodes into a typed variant.
- **Breaking.** The SSR-corrected sources (`SsrCorrectedEphemeris`, `SsrCorrectedEphemerisOwned`) refuse a satellite at an epoch where its orbit correction is larger than 10 m or its clock correction larger than `1e-6 · c` (299.792458 m), as RTKLIB `satpos_ssr` refuses them (`MAXECORSSR`, `MAXCCORSSR`; new constants `ssr::SSR_MAX_ORBIT_CORRECTION_M` and `ssr::SSR_MAX_CLOCK_CORRECTION_M`). The orbit correction is measured as `satpos_ssr` measures it, the norm of the radial, along-track and cross-track correction with its rate terms at the epoch, and the clock correction with its rate terms and any high-rate clock term; exactly the limit is applied, as RTKLIB compares with `>`. RTCM SSR and Galileo HAS corrections are held to the same limits: HAS along-track and cross-track corrections reach 16.376 m on the wire. A refused satellite has no state and no broadcast fallback state, whatever `SsrFallbackPolicy` says, as `satpos_ssr` marks it unhealthy: the correction states that the broadcast orbit or clock is off by more than the limit. `applied_orbit_clock_status` names the refusal as the new `SsrStateUnavailable::CorrectionExceedsLimit`, carrying the new `SsrCorrectionSize` (orbit and clock correction, metres, with `orbit_exceeds_limit`, `clock_exceeds_limit` and `exceeds_limit`). The refusal holds on every route through the source: the `corrected_state` methods, `corrected_velocity`, `EphemerisSource` and `ObservableEphemerisSource` (SPP, the static solve, DGNSS, PPP float, fixed and kinematic, and the tightly coupled solves), and `SsrCorrectionSource`, so a PPP bias check at the transmission time sees no applied solution for the satellite. SPP and the static solve reject the satellite with the new `RejectionReason::SsrCorrectionExceedsLimit`, carrying the sizes at the transmission epoch, where they would have reported `NoEphemeris`, and solve the epoch from the other satellites, as RTKLIB `rescode` leaves out a satellite `satpos_ssr` marks unhealthy. The PPP float, fixed and kinematic solves leave the observation out before they solve and list it in `unplaced_observations` with the new `UnplacedObservationReason::SsrCorrectionExceedsLimit`, where the solve failed with `NoEphemeris`, as RTKLIB `pppos` leaves the satellite out (`satexclude`). A solve learns the reason through the new `EphemerisSource::ssr_correction_source` (default `None`; the SSR-corrected sources return themselves and the crate's wrapping sources forward it) and the new `SsrCorrectionSource::correction_size_refusal` (default `None`; also inherent on both SSR-corrected sources), asked at the epoch and record selection the state was read at. Before, a correction of any size was applied. The new `SsrCorrectionSizePolicy::Lenient`, set with `with_correction_size_policy` on either source, applies the correction whatever its size and reports it in `oversized_corrections()`, one `SsrOversizedCorrection` (satellite, solution, orbit and clock reference epochs, first epoch applied, size) per correction, shared by the source's clones; `SsrCorrectionSizePolicy::Strict` is the default. `SsrStateUnavailable`, `RejectionReason`, `RejectedSat`, `UnplacedObservationReason` and `UnplacedObservation` implement `PartialEq` but no longer `Eq` (nor `Hash`, for `SsrStateUnavailable`), since the new variants carry metres.
- `AnalysisCenter::Cod` derives CODE's final products before GPS week 2238 under AIUB's short names, where it returned `UnsupportedProductEra`: the MGEX final orbit `COM<week><day>.EPH` and clock `COM<week><day>.CLK` under `CODE_MGEX/CODE/<year>` from 2014-01-01, and the final IONEX `CODG<day-of-year>0.<yy>I` under `CODE/<year>` from 1995-01-01, each through 2022-11-26 and archived with `.Z` (`ArchiveCompression::UnixCompress`), as AIUB_AFTP.TXT documents these conventions; the retained boundary extract samples edges and transitions but does not establish daily continuity or prove absence outside the cataloged windows. The identity keeps the short name as its official filename, with the long-name line's publisher, solution and campaign, span `01D` and issue `0000`, and the sampling observed in representative product headers at each transition: SP3 `15M` through 2017-08-05 and `05M` after, clocks `05M` through 2017-08-12 and `30S` after, IONEX `01D`, `02H`, `01D`, `02H` and, from 2014-10-19, `01H` (`default_sample_for_date` and `supported_samples` report it; other samples are refused). A caller-built identity with a long name, another campaign, issue or span on a short-name date is refused (`InconsistentProductIdentity` naming `official_filename` or `legacy_code_final`). A short-name SP3 starts at 00:00 of its filename day, and exact SP3 validation requires that start. Direct AIUB URLs are derived; no CDDIS mapping is cataloged for the short names. Dates before 2014-01-01 (orbits, clocks) and 1995-01-01 (IONEX) still return `UnsupportedProductEra`. `resolve_first_published` counts a short-name product in a whole-tree listing only at its own path, since AIUB's Bernese-format clock files under `CODE_MGEX/BSWUSER52/<year>` carry the clock product's name. Real products at the SP3 and clock cadence boundaries and all five IONEX interval eras (1995, both 1997 transitions, 1998 and 2014) are read through the crate's readers and, for the orbits, exact validation against its catalog identity. The RINEX clock reader reads a data record that follows a layout's columns up to its last one and carries text after it that no field holds, where the line reads no other way, and reports it with the new `ClockRecordReading::ColumnsTrailingText` and `RinexClockNotice::TrailingTextRecords`; the text stays in the source and is written back. It refused such a record: AIUB's CODE MGEX clock files flag some satellite records with a letter in column 83, past the 80 columns of a version 2.00 record, which RTKLIB `readrnxclk`, reading fixed columns, ignores.
- **Breaking.** `SolidEarthTideGravity` applies Step 2 of IERS Conventions (2010) Section 6.2.1, the frequency-dependent corrections to `C20`, `C21`/`S21` and `C22`/`S22` of Equations (6.8a) and (6.8b), summed over the 21, 48 and 2 constituents of Tables 6.5b, 6.5a and 6.5c, with each argument formed from the Greenwich mean sidereal time and the Delaunay arguments. It gains the field `frequency_dependent`, `true` by default and from `new`; `false` gives the Step 1 corrections alone, which were all the force applied before. The K1 term alone is 4.7e-10 in `C21`/`S21`. `coefficient_corrections_at_epoch` and the force include Step 2; `coefficient_corrections_for_body_fixed_bodies`, which has no epoch, stays Step 1. The corrections are checked against Orekit 13.1.8 at 64 epochs from 1975 to 2050, with bounds derived from floating-point operation counts, constituent amplitudes and argument magnitudes, both for the same fundamental arguments and for this crate's own arguments (`fixtures-generators/orekit_solid_tide_oracle`), and the K1 term against the worked example of Section 6.2.1.
- **Breaking.** Gravity fields carry a tide system, `TideSystem` (`TideFree`, `ZeroTide`, `MeanTide`), and `SolidEarthTideGravity` applies Step 3 of IERS Conventions (2010) Section 6.2.2 by it: it subtracts from its `C20` correction the permanent tide the field already holds. That is nothing for a tide-free field; the permanent deformation `A0 H0 k20` = -4.2007e-9 of Equation (6.14) for a zero-tide field; and for a mean-tide field that plus the permanent tide-generating potential `A0 H0` = -1.3914e-8 (Section 1.1). That part is an external potential, growing as `r^2` about the geocentre, where a `C20` term falls as `r^-3`; held in `C20` it is right only at the reference radius, so it comes out whether or not a third-body force is present. `SphericalHarmonicGravity::from_normalized_coefficients` and `from_normalized_ascii_table` take the coefficients' tide system, and `tide_system()` returns it; `SphericalHarmonicGravityConfig::tide_system()` is `TideFree`, the embedded EGM96 table being tide-free (its ICGEM distribution states `tide_system tide_free`); `ZonalCoefficients` gains `tide_system`, `TideFree` by default for its EGM96 values. `SolidEarthTideGravity` gains `tide_system`, `TideFree` by default and from `new`, and `for_geopotential` builds one with a field's constants and tide system; `coefficient_corrections_for_body_fixed_bodies` now applies Step 3 too. A composite force refuses a solid Earth tide whose tide system differs from that of its zonal or spherical-harmonic field, since the corrections would then count the permanent tide twice or leave it out. `SOLID_EARTH_TIDE_A0_PER_M` and `PERMANENT_TIDE_H0_M` are exported. The defaults are tide-free throughout, so default configurations give the corrections they gave. The degree 2 to 4 corrections, Steps 1 to 3 for a tide-free and a zero-tide field, are checked against Orekit 13.1.8's `SolidTidesField` given the same Sun and Moon positions, constants and fundamental arguments at 48 epochs from 1980 to 2045 (`fixtures-generators/orekit_solid_tide_oracle`); the largest difference over every coefficient of both fields is 4.963e-24, a few units in the last place of degree-2 corrections near 1e-8, and the test bounds it at 2e-23.
- **Breaking.** SP3 position interpolation selects its nodes as RTKLIB `preceph.c` pephpos does and refuses where pephpos refuses. The pivot is the last node strictly before the query, so a query on a node takes the node before it as pivot and the eleven nodes from six before to four after, where it took its own node and five either side; between nodes nothing changes, and at a node only the rounding moves (the interpolating polynomial passes through the node), which changes the pinned DOP first-sample bits and one azimuth and two elevations of the application golden (each by at most a few hundred units in the last place). Downstream states and DOP are checked against pinned RTKLIB outputs with operation-derived bounds; RTK retains independent accuracy and repeated-run determinism checks. A query whose contiguous run holds fewer than eleven nodes is refused with the new `Error::InsufficientPreciseNodes { sat, nodes, required }`, as pephpos refuses fewer than `NMAX + 1` epochs, where a shorter run gave a lower-degree fit and a one-node run returned that node's position for any query up to a spacing away; `is_observable_state_gap` counts it as a data gap. One rule serves the in-memory interpolator, the mapped interpolant store, the continuity hold-out check and window node queries, and `StencilExtent::for_sp3` counts no reach from a shorter run. Three committed SP3 fixtures were shorter than eleven epochs and now hold the source product's records around them: `degenerate_coincident_5sat.sp3` eleven epochs, `trimmed_go_static.sp3` thirteen (10:30 through 13:30, which moves the Go-fixture static-solve bits), and the SSR truth trim of `IGS0OPSULT_20261870600_02D_15M_ORB.SP3` thirteen (12:30 through 15:30).
- **Breaking.** SP3 epochs labelled `GLO` are tagged `TimeScale::Glonasst`, GLONASS system time (UTC(SU) plus three hours), where they were tagged `TimeScale::Utc`, three hours from the instant their records state. Queries of a GLO product take GLONASST instants.
- **Breaking.** An SP3 product with no epoch records is written: SP3 sets no minimum epoch count and RTKLIB `readsp3` reads a file that carries only a header. Line 1 states the product's own declared start (`Sp3::declared_start_j2000_s`), or the start its line-2 MJD and fraction name when it declares none; 2.1.1 wrote 2000-01-01 00:00:00.
- **Breaking.** A merge continuity violation is attributed to every record it rests on, not only to its bracketing pair. `ContinuityDefect::HoldOutResidual` gains `node_epochs_j2000_s`, the retained nodes the prediction used, selected by the position interpolator's own rule. `MergeContinuityViolation` gains `cells`, one `MergeContinuityCell` per record the finding rests on, with its epoch, its `MergeContinuityCellRole` (`HeldOut`, `InterpolationNode`, `PairEnd`, `RepeatedEpoch`) and the `CellSelection` the merge recorded, so a cell's selected source stays distinct from the rest of its agreement cluster; and `sources`, every source whose value was written to one of those cells. `crosses_contributors` compares the sources written to all of those cells - the selected source of a precedence or single-source cell, the member set of a combined one - where it compared the member sets of the bracketing pair, and `from_sources` and `to_sources` name the sources written to the bracketing records in the same meaning, where they named the agreement members. Near a run end the hold-out window slides inward, so a violation bracketed by two records of one source can be predicted from another's: with source B displaced 0.8 m and taking over from source A twelve epochs before B's run ends, the residuals at B's last epochs named B on both sides and were not splices; they now name both sources and are. Merge window verdicts read the nodes each window's interpolations actually select: `MergeContinuityReport` gains `nodes`, the output product's `InterpolationNodes`, whose `selected_nodes` answers exactly with the interpolator's rule, and a violation influences a window when those nodes include its held-out, repeated or pair-end record or straddle a handover between its records. `MergeContinuityReport::verdict_for_window` and `splices_influencing`, and `MergeReport::continuity_verdict_for_window` and `splices_influencing`, take the window alone; `MergeContinuityReport::violations_influencing` is new. In that merge every single-epoch window through epoch 67 is accepted, where the stencil-extent bound refused them from epoch 51. `ContinuityReport` verdicts keep the stencil-extent bound and place a hold-out residual on its offending pair.
- **Breaking.** `merge` places every epoch on the exact 10-nanosecond tick axis an SP3 epoch record states and writes no epoch at which it accepted no cell. Epochs were keyed by their J2000 second floored, so inputs less than a second apart fused into one epoch; they are now separate epochs. The default output grid is the greatest common divisor of every input's grid step and every input epoch's offset from the earliest, so it holds every input epoch: two 600 s inputs offset by 300 s merge on a 300 s grid, where the second input's epochs were dropped without a record, and 900 s and 400 s inputs merge on a 100 s grid, where they were refused. An explicit `target_epoch_interval_s` must be a whole number of ticks and is no longer refused for being incommensurate with an input; every input epoch off its grid, and every input epoch no record states exactly, is listed in the new `MergeReport::dropped_input_epochs` (`DroppedInputEpoch`, `DroppedEpochReason`). An input must lie on a grid: equal steps, or steps that are all whole multiples of its declared interval, so an input that skips epochs of its grid merges and one with a step shorter than its declared interval is refused. Under `MergePrecedenceScope::SatelliteArc`, epochs outside every arc owner's coverage were written as blocks of missing-orbit records, which stretched the product's apparent coverage past its data: two sources covering epochs 0-71 and 60-83 produced 84 epochs of which 12 held nothing. The product now ends where the data ends. `MergeReport` gains `omitted_epochs`, the union-grid epochs not written; `arc_withheld`, each cell whose position precedence did not write because the preferred source carried none there, which was dropped without a record; and `clock_omissions`, one `ClockOmission` per source clock the merge did not write, with its `ClockOmissionReason` (`DatumNotObservable`, `PreferredSourceWithoutClock`, `NoConsensus`) and whether the cell got its clock from other sources - a clock off the reference datum, left out of a mean or median, is reported even where the cell has a clock. A merge that accepts no cell at any epoch returns a product with no epochs, whose header and `declared_start_j2000_s` state the first union-grid epoch, together with its report; it returned one empty epoch block per union epoch. The output header's first-epoch fields are the values their fields state, taken from the exact tick: the MJD fraction is rounded once to its thirteen decimals, where the raw day fraction made the writer refuse a merge starting at 05:00, and the seconds of week are exact. `clock_reference_offset` and `align_clock_reference` match epochs exactly on the tick axis, and `MergeReport::per_epoch_agreement` groups by the exact epoch.
- **Breaking.** `merge` and `Sp3MergeInputIdentity` apply one rule to `MergeOptions::target_epoch_interval_s`: a positive whole number of the 10-nanosecond ticks an SP3 epoch states, given as the `f64` its eight-decimal text reads back as. The identity took any value within a microsecond of a whole second that rounded to at least one second, so it refused a 450.5 s target that `merge` runs and accepted a 600.0000000001 s target that `merge` refuses. Both now accept 450.5 s and tick multiples below a second down to 1e-8 s, and both refuse 600.0000000001 s. `merge` refuses a target with `Error::Sp3EpochInterval` before it reads the inputs, where it returned `Error::InvalidInput` text after them; the identity refuses it with the new `Sp3MergeInputIdentityError::TargetEpochInterval`, where it returned `InvalidPolicy("target epoch interval")`. Both carry the same `Sp3EpochIntervalError`, which names the field, the value and the `Sp3EpochIntervalRejection` (`NotFinite`, `NotPositive`, `NotWholeTicks`, `BeyondTickResolution`); both types are exported from `ephemeris`. A value that more than one tick count reads back as, which first happens at 2^26 s, and a value near or past 2^53 ticks are refused by both; the identity accepted whole seconds of any size. The identity encodes an accepted target as before, so identifiers for targets both rules accept, every whole-second target below 2^53 ticks (about 90,071,992 s) among them, are unchanged; `verify` and `verify_against` on a persisted identity whose target is now refused return `Err(TargetEpochInterval)` rather than `Ok(false)`. The public vectors in `golden/sp3-merge-input-v1.json` replace the `fractional_target_epoch_interval_s` mutation (1.5 s, now accepted) with `accepted_fractional_target_epoch_interval_s` (450.5 s) and `refused_off_tick_target_epoch_interval_s` (600.0000000001 s).
- **Breaking.** `validate_exact_sp3` and `parse_exact_sp3` compare the header interval and every epoch step with the requested cadence, and the first epoch record with the requested start, exactly, in 10-nanosecond ticks, by the rule `merge` applies. They accepted each within a microsecond, so a header stating 300.00000001 s, an epoch half a microsecond late, or a whole grid half a microsecond late passed as the requested five-minute product; these are now `CadenceMismatch`, `IrregularEpochGrid` and `FirstEpochMismatch`. The first epoch and the steps are taken on the epochs' exact tick axis, and `IrregularEpochGrid::actual_s` is the exact step rounded once to seconds.
- **Breaking.** Continuity bounds are validated. No sample exceeds a NaN or infinite `SpeedBound::ExplicitMaxSpeed` or `residual_tolerance_m`, so `check_continuity` found nothing and reported the series attested without testing it, and a merge with such `verify_continuity` options reported the output product attested; a negative bound flagged every sample. `ContinuityOptions::new` returns `Result<ContinuityOptions, ContinuityOptionsError>`, where it was an infallible `const fn`; the new `ContinuityOptions::validate` checks options whose public fields were set after construction; and `check_continuity` returns `Result<ContinuityReport, ContinuityOptionsError>`. `merge` refuses such `verify_continuity` options before it reads the inputs, with the new `Error::ContinuityOptions`, and `Sp3MergeInputIdentity` refuses the same policy with the new `Sp3MergeInputIdentityError::ContinuityOptions`. `ContinuityOptionsError` names the field (`speed_bound` or `residual_tolerance_m`), the value and the `ContinuityOptionRejection` (`NotFinite`, `Negative`); both types are exported from `ephemeris` and from `sidereon`. Zero remains a valid bound, and `None` still disables a check. A sample whose epoch names no finite J2000 second, or whose position is not finite, was dropped without a record, so a satellite whose samples were all unusable was attested with nothing checked; it is now the new `ContinuityDefect::UnusableSample`, with the sample's index in the input, its epoch when it has one, and an `UnusableSampleReason` (`EpochNotPlaced`, `NonFinitePosition`), and `ContinuityCheck::Input` covers it. `UnusableSampleReason` is exported from `ephemeris` and from `sidereon`.

### Added

- `Sp3::satellite_coverage` returns an `Sp3Coverage`: the product's `Sp3EpochGrid` and, for every satellite the header declares or a record names, an `Sp3SatelliteCoverage` saying whether the header declares it and, for positions and for clocks (a position record's clock or a clock-only record), an `Sp3ChannelCoverage`: the number of epochs carrying the channel, its `Sp3CoverageSpan`s (runs of consecutive product epochs that carry it, by index into `Sp3::epochs` and by epoch) and its `Sp3CoverageGap`s before, between and after them, each with the number of product epochs it holds. The grid is found on the exact 10-nanosecond tick axis an SP3 epoch record states, by the rule `merge` applies to its inputs: a uniform product's own step whatever its header says, the header interval when the product skips epochs of it, and none when neither holds or epochs are out of order; `agrees_with_header`, `out_of_order` and `unplaced` say how the epochs relate to the header and to each other. A step longer than one grid step, an epoch out of order and an epoch no record states exactly end a span. The header satellite list and the epoch list say nothing per satellite: an output product whose union grid runs 84 epochs can hold 84 positions and 72 clocks for each satellite, and this states that.

### Fixed

- `julian_day_number` divided with truncation toward zero, which put years before -4716, where the shifted year goes negative, a day or more off the proleptic Gregorian count; it now divides toward negative infinity and agrees with an independent civil-day count for every year from -100000 to 100000. Years from -4715 on are unchanged.
- TCG, TDB and TCB calendar labels are converted to UTC (`TimeScales::from_scale`, its `with_tables` form, and every path that builds time scales from such a label) with the offset to TT formed in seconds: `-L_G * (JD_TCG - T0) * 86400` for TCG, `-L_B * (JD_TCB - T0) * 86400 + TDB0` plus the TDB term for TCB, and the TDB - TT series for TDB, each good to under a picosecond. The offset was the difference of two full Julian dates, whose last place is 40 microseconds near a modern date, so the resulting time scales were good only to about 40 microseconds.
- A UTC label in the last 20 microseconds or so of a day that ends with a leap second took the next day's TAI - UTC in `TimeScales::from_utc` (and the `from_scale` and `with_tables` forms), in RINEX clock intervals and ordering, and in the reduced-orbit intervals, because the leap-second table was read at one `f64` Julian date of the label, which rounds onto the next midnight there. The table is now read at the label's civil day, as Skyfield 1.54 `Timescale._utc` reads it: 2016-12-31 23:59:59.99999 is 1.0000100000073786 s before 2017-01-01 00:00:00, as Skyfield gives, not 0.00001 s. Before 1972 the rubber-second segment is the day's and its drift is taken at the label.
- An IONEX map epoch built in a time scale other than UTC was written, and evaluated, as the UTC epoch with the same J2000 second count: a GPST epoch of 2017-01-01 00:00:18 became the map at 00:00:18 UT instead of 00:00:00, 18 s late; a TT epoch was 69.184 s late. IONEX epochs are UT (IONEX 1, Table 1, "Epoch of first TEC map (UT)"), which the reader takes as UTC. `Ionex::from_samples` and `Ionex::from_node_samples` now carry every map epoch onto UTC exactly, in integer nanoseconds: GLONASST is UTC + 3 h, and TAI, TT, GPST, GST, QZSST and BDT reach UTC through their fixed offsets to TAI and the whole-second leap-second count. A UTC epoch is stored as given, so `from_samples(ionex.tec_grid_samples())` still rebuilds an equal product; any other epoch is stored as the UTC instant of the same second, and node samples in two scales that name one UTC second are one map. An epoch with no exact whole UTC second is refused with its cause: a whole TT second (TT - UTC is never whole), an epoch inside an inserted leap second (its label `23:59:60` is a seconds field of 60, which the reader refuses), an epoch before 1972, and TCG, TDB and TCB epochs. The writer reads each epoch through the same conversion.

- `second_of_day_from_instant` counts an integer-nanosecond instant from the J2000 noon origin, as `InstantRepr::Nanos` is defined and every other reader of it counts; it counted from midnight, twelve hours off. The `InstantRepr::Nanos` documentation names that origin.
- The embedded leap-second table dated the 1997 and 1999 leap seconds to 1997-01-01 and 1998-01-01. TAI - UTC became 31 s on 1997-07-01 and 32 s on 1999-01-01 (IERS Bulletin C; the embedded UT1 - UTC series steps by one second between those days), so every UTC conversion from 1997-01-01 to 1997-06-30 and from 1998-01-01 to 1998-12-31 was one second off: UTC to TAI, TT and TDB (`TimeScales::from_utc` and the passes, frames and ephemeris paths built on it), GPST - UTC, and the leap-second labels, where `23:59:60` was accepted on 1996-12-31 and 1997-12-31 and refused on 1997-06-30 and 1998-12-31.
- `civil_to_gps_seconds` returns the `f64` nearest to the GPS second count a civil tag states, formed in whole femtoseconds and rounded once. It added the whole seconds, the microseconds and the sub-microsecond digits as doubles, rounding at each step, so 2026-05-13 00:00:59.9999996 came out one unit in the last place above the double nearest `1462665659.9999996`. `ClockPoint::gps_seconds` and `RinexClock::series_rows` give that same value for a sample read from a record with that tag or built from it with `ClockRecord::new`, and give the GPS seconds a sample was built from with `from_series_rows` unchanged: each sample keeps the tag or GPS seconds its epoch was built from. The export summed the split Julian date's two parts in `f64` and missed the correctly rounded value for about one microsecond epoch in seven from 2014 to 2048 and one in four from 1980 to 2014. A sample built from an instant alone (`ClockPoint::new`, `from_instant_series_rows`) gives the GPS seconds of the tag with at most ten fractional second digits whose reading is that instant, when there is one, and otherwise the double nearest to the exact time the instant holds; for a tag with more than ten digits that can be one unit in the last place from the tag's own value. `RinexClock::clock_s_at_gps_seconds` answers a query at a sample's exported GPS seconds with that sample's bias, when no other sample shares them; the query's instant can fall just before the sample, where the query was answered by interpolation or not at all. `ClockRecord::civil_epoch` gives the double nearest to the stated second (`30.0003571` was `30.000357100000002`), and a writer allowed to round a sub-microsecond second rounds its digits to the nearest microsecond, so `30.1234565` is written `30.123457` rather than `30.123456`. A product rebuilt from GPS seconds that 2.x exported is still written strict as the microsecond tags they came from; reading that text back gives the correctly rounded GPS seconds.
- An OMM epoch that is a whole number of microseconds, with a second below 60 and a year from 1 through 9999, takes the SGP4 split Julian date python-sgp4 2.22 gives the same instant, bit for bit, whatever its spelling (no fraction, a trailing `Z`, the day-of-year form and fractional digits past the sixth that are zeros included, which python-sgp4 itself refuses as written), in `Omm::to_element_set` and the `Satellite` built from an OMM: CPython's `timedelta.total_seconds` day count from 1949-12-31, split by the compiled `Satrec.sgp4init` with its fraction rounded to eight decimals when the day count has at most eight. It went through Vallado `jday` with the second summed as doubles, which put NAVSTAR 43 and GALAXY 15 0.36 microseconds after and 0.23 microseconds before python-sgp4 (on the TLE's rounded epoch, which python-sgp4 does not use for an OMM). Any other epoch, which no spelling python-sgp4 reads can state, takes `jday` of the `f64` nearest to the stated second. `EpochSnapshot::instant_utc` builds its instant from the `f64` nearest to the NMEA whole seconds plus nanoseconds; they were scaled by the inexact constant `1.0e-9` before being added, so `07.56` became `7.5600000000000005`.
- The `sidereon` terminal monitor reads its live stream under `RtcmPolicy::Lenient` and shows, beside the connection status, the RTCM frames it refused, the CRC-24Q failures it met and the departures it read, with the latest refusal. Refused frames were discarded without a trace.
- RTCM 1007, 1008 and 1033 strings read each byte as the character with that code point and write each character back as one byte. The encoder wrote UTF-8, so a byte above 0x7F came back as two bytes under a larger count. A character above U+00FF, or a string of more than 255 characters, is refused by name.
- `spp_inputs_from_rtcm_msm` reads an MSM7 fine pseudorange of `-2^19` (DF405) as the invalid value RTKLIB `decode_msm7` tests for, gives no pseudorange for a rough range of 0 whole milliseconds, as RTKLIB `save_msm_obs` stores none, and scales each signal by the MSM type of the message that carries it. The MSM7 invalid value was used as a range about 293 km short of the rough range, and an epoch holding both MSM4 and MSM7 messages read every signal at the scale of its first message's type.
- PPP RAIM reports a residual row with no redundancy as untestable instead of testing it. A row that is the only observer of some state, as a single-epoch snapshot phase row is of its ambiguity, has a leverage of exactly 1, read from the design's structure: the state absorbs any error in the row, and its residual is rounding noise of the fit. RAIM had computed `1 - h Q h` for it, whose rounding error falls on either side of zero, and then refused the geometry as singular wherever that residual exceeded 1e-8 m, which a converged solve reaches with a few ulps of a 2e7 m range; just above zero it divided the residual by the square root of the rounding error. A row whose computed leverage is 1 is untestable too, and the 1e-8 m rule is gone. A phase outlier on such a row is unobservable and raises no statistic, rather than failing the RAIM.
- The positioning models solved each satellite's transmission epoch as the geometric light time from the receiver's time tag, `t_tx = t_rx - |r_s(t_tx) - r_r| / c`, which leaves out the receiver clock offset `dtr`: the tag reads `dtr` ahead of the true reception time, so each satellite sat `v · dtr` along its track from where the signal left it, and each range was off by `rdot · dtr`. An unsteered receiver with `dtr` of 0.5 ms places each satellite about 2 m along its track, a range error of up to 0.4 m per satellite. RTKLIB `satposs` places the epoch from the pseudorange, which carries `dtr`, and the models now do (see Changed). The SPP trace fixtures and the Go static fixture were computed with the geometric light time, and the DGNSS and formula oracles with it and the epoch rounded to whole microseconds; the repository's tests replay them through those models and check that the RTKLIB placement differs from them by the transmission epoch alone. The SPP transmission epoch equals the `satposs` arithmetic bit for bit on the ESBC pseudoranges, and RTKLIB's own whole-second-and-fraction epoch within two steps of a double near 6.5e8 s (2^-23 s).
- SPP on an SP3 or precise-interpolant source omitted the relativistic satellite clock term. SP3 and RINEX CLK clocks leave the periodic term `-2 r·v / c²` to the user, and RTKLIB `peph2pos` applies it whenever a precise clock feeds positioning; the SPP model used the clock as written, on the mistaken premise that SP3 clocks include it. On the ZIM2 arc (120 epochs of ionosphere-free code SPP on the IGS final SP3) the solution was 18.9014 m RMS from the ITRF2020 truth without the term and is 1.3145 m RMS with it (0.89 to 2.72 m per epoch). The DGNSS base model and the tightly coupled code model had the same omission. The SPP trace fixtures, the independent-solve and DOP agreements and the Go static fixture come from references without the term; they are kept and replayed through the no-term path (the SP3 clock as written), and each family checks that the model with the term differs from it by the term alone. The static solve on an SP3 source also equals, bit for bit, the solve on a source whose clock carries the term folded in.
- **Breaking.** `FloatSolution` and `FixedSolution` gain `solved_epoch_indices`, the input epoch index of each solved epoch, and `epoch_clocks_m` holds one clock per solved epoch in that order rather than one per input epoch. The fixed solve takes the float solution's clocks through its `solved_epoch_indices`, so it accepts a float solution that left epochs out; it refuses one whose clocks and solved epochs differ in number or whose solved epochs are not ascending input epochs. `FloatResidual::epoch_index` is the input epoch index, as documented; after the residual screen dropped an epoch it was the position among the remaining epochs. `FloatResidual` gains `ambiguity_id`. The residual screen removes the one observation with the worst residual by its ambiguity id, temporal-correlation arcs are grouped by ambiguity id and break at an input epoch left out, and RAIM finds a residual's observation by ambiguity id, so two observations of one satellite in one epoch are no longer combined or removed together. The temporal-correlation cadence is taken per input epoch, so an epoch left out no longer drops `decorrelation_time_s`. The elevation cutoff's observation sufficiency check counts only epochs that keep observations.
- **Breaking.** Kinematic PPP looked up every per-epoch correction of every epoch under index 0: solid-earth and pole tides, ocean loading, satellite antenna offsets and variations, clock-datum code biases, phase wind-up and SSR biases, so from the second epoch on each update used the first epoch's corrections. `correct_kinematic_state` takes the epoch's index in the arc the corrections were computed for, and `solve_kinematic_ppp` passes each epoch's own index.
- When the static float residual screen removed the last observation of an epoch, it dropped the epoch and every later epoch moved one position down against the per-epoch correction lookups, so each was solved with the corrections of the epoch before it. The screen now keeps each remaining epoch on the corrections of its own input epoch.
- `BroadcastEphemeris` evaluates and selects a Keplerian record at seconds of week and times from `toe` that keep every bit of the query epoch, as RTKLIB's `gtime_t` keeps its instant. It added `GPS_EPOCH_TO_J2000_S` to the J2000 seconds first, rounding the sum to the 2.4e-7 s spacing of doubles near 1.3e9 s, which dropped the last bit of a fractional epoch such as a transmission time, about 0.5 mm of orbit. Broadcast SPP solutions at such epochs move by up to 2.6e-5 m. The RINEX CLK series of a PPP solve is interpolated the same way, in J2000 seconds with each node moved exactly, where the query was rounded onto the 1.4e9 s grid. The GLONASS time from the reference epoch was already exact; the 1 ms step of every broadcast velocity, Keplerian and GLONASS, is now added to the fraction of a second and the whole second carried, as RTKLIB `timeadd` adds it.
- The SSR-corrected source evaluates the broadcast record at seconds of week that keep every bit of the query epoch, as RTKLIB's `gtime_t` keeps its instant. It added `GPS_EPOCH_TO_J2000_S` to the J2000 seconds first, rounding the sum to the 2.4e-7 s spacing of doubles near 1.4e9 s, which could drop the last bit of a fractional epoch before `tk` was formed. The 1 ms step of the SSR velocity is added to the fraction of a second and the whole second carried, as RTKLIB `timeadd` adds it.
- The Galileo HAS MT1 mask reader reads the six reserved bits that close the mask block (HAS SIS ICD Table 15). It stopped before them, so every orbit, clock and bias block after an inline mask was read six bits early, which misread every real frame carrying a mask with corrections. The encoder left out the same six bits, so the crate's own encode/decode round trips agreed and hid the defect; it now writes them.
- Bias-SINEX slopes are evaluated from the reference epoch of section 5.1: the middle of a closed validity interval, the start when the end is undefined, and the end when the start is undefined. The value was always taken at the start, so a closed interval was off by half its length times the slope, and a record with an undefined start and a slope had no value.
- Bias-SINEX overlap diagnostics cover every overlapping pair of records for one target and observable, not only neighbours in start order, and name both records in `BiasNotice::Overlap`.
- Bias-SINEX `FILE/REFERENCE` and `BIAS/DESCRIPTION` values keep their internal spacing, where runs of blanks were collapsed.
- A Bias-SINEX product not read from Bias-SINEX, such as a CODE DCB set given a header line, is written with the section 4.1 header and footer and without requiring a satellite clock reference, which section 4.6 requires only for products consistent with the ionosphere-free combination. Each numeric field is written in the shortest spelling within its section 4.8 width that has a decimal point and reads back to the stored value, the leading-dot form of a Fortran E edit shown in the section 4.7 and 5.2 examples (`.398201E-01`), such as `.5` and `-.5E-9`, included, or refused by name; values were written with twelve or five fractional digits, which changed them, and could overflow their columns. A decimal point is always written because a Fortran `E` edit read, as the Bernese reader of CODE products uses, scales digits written without one. A slope uncertainty is written when no slope is given, where it was dropped. `TT`, `TDB`, `TCG`, `TCB` and GLONASS time are refused, since section 4.6 gives them no label.
- The Bias-SINEX header line and Bias-SINEX and CODE DCB data rows are read at their byte columns from the exact line bytes, so a byte that is not UTF-8 affects only its own field; the columns after it were shifted by the replacement character.
- CODE DCB reading keeps every line with its role, so title, heading and prose lines are counted rather than ignored, and a DCB title that states no time system is reported when GPS time is assumed for it. Options on UTC or another scale are accepted for such a title, where the assumed GPS time was compared against them and the options refused.

- Terrain-store header and index integers are converted to `usize` with a
  checked conversion before validation, so a value above a 32-bit target's
  address width is refused rather than truncated to one that passes.
- Terrain-store bilinear lookup locates the cell with the same exact in-tile
  offset as raw DTED lookup, so the two agree bit for bit in the tiles west of
  the prime meridian and south of the equator.
- A TDM line whose keyword is `COMMENT` is a comment or nothing. CCSDS
  503.0-B-2 4.2.5 c) excepts `COMMENT` from the KVN syntax, and 4.5.3 requires
  at least one space after the keyword, so `COMMENT=value` is neither a comment
  nor an assignment; `tdm::parse_kvn` read it as a field keyed `COMMENT` and now
  refuses it with `TdmError::MalformedLine`. `tdm::encode_kvn` wrote such a field
  as `COMMENT = value`, which reads back as a comment whose text is
  `= value`, so a message carrying one parsed, encoded and reparsed to a
  different value, one comment longer and one field shorter. The writer refuses
  such a field with `TdmError::KeywordNotAssignable`, which `validate_tdm` raises
  for a value a caller built, since the reader no longer produces one. The
  scheduled fuzz run on the `tdm_round_trip` target found the parse-side defect
  on a 1071-byte input whose line 112 is `COMMENT=`; that input is kept as a
  regression fixture, and now meets the character-set rule at line 2 before it
  reaches line 112, so it pins that refusal and that line 112 still holds the
  construct. The minimal messages in `a_comment_keyed_assignment_is_refused_in_both_sections`
  pin the `COMMENT` assignment itself.
- The IONEX writer lays records out as IONEX 1 defines them: axes in
  `2X,3F6.1`, band records in `2X,5F6.1`, values in `16I5`, and `EXPONENT` only
  where it is not `-1`. Axis and band records were written in `8.1` fields, which
  a reader that takes those records by column, as RTKLIB does, reads as other
  numbers, and values were written as a blank and four columns, so a five-digit
  value broke the columns.
- IONEX values are read in their `16I5` columns, so two adjacent five-digit
  values read as two values, not one. A data record not laid out in those
  columns is read by its whitespace-separated fields. One laid out in them with
  an empty field is refused, since no reading of it can tell which value is
  absent, and a data record outside a band is refused rather than passed over.
- Each IONEX `LAT/LON1/LON2/DLON/H` record places its values by its own
  latitude, its longitudes `LON1 + DLON * m` and its height, read in its
  `2X,5F6.1` columns, or by its fields where it is not laid out in them. The
  record was not read and bands were placed in the order they came, so a band out
  of latitude order, or with another longitude range, was misplaced. A band whose
  latitude, longitude or height is not a node of the header grid is refused
  naming the coordinate, as is a map that gives a node twice or leaves one
  without a value. Bands may come in any order, and one latitude may span several
  bands.
- An IONEX `EXPONENT` record inside a map sets the unit of the data blocks after
  it, where the spec's 3-D example places it; the header `EXPONENT`, or `-1`
  without one, applies before it. Values are stored in TECU. Such a record before
  a map's first band was ignored, scaling the map by the wrong power of ten, and
  one between bands failed to read as a value. A map that gives no `EXPONENT`
  after an earlier map left another in effect is refused, because the spec does
  not say whether an exponent set in one map carries into the next.
- An IONEX `MAP DIMENSION 3` product, or one whose `HGT1 / HGT2 / DHGT` gives
  more than one height, is refused naming the record. Its TEC values are layer
  contributions, electron density times `DHGT`, which no single-layer map, sample
  set or slant delay here holds or uses. Such a file failed as a latitude band
  count mismatch.
- IONEX `START OF TEC MAP` records must number the maps 1, 2, 3 in order, and
  each `END OF ... MAP` record must give the number of the map it closes. An RMS
  or height map must give the number of a TEC map, once, and an
  `EPOCH OF CURRENT MAP` it gives must be that TEC map's epoch. None of this was
  checked, and RMS maps were paired with TEC maps by position.
- An IONEX epoch at hour 24 with a zero minute and second reads as 00:00 of
  the next day, in `EPOCH OF CURRENT MAP`, `EPOCH OF FIRST MAP` and
  `EPOCH OF LAST MAP`. `uqrg0010.24i` gives its 97th map, at `INTERVAL 900`, as
  `2024 1 1 24 0 0`, and the whole file was refused. Hour 24 with a nonzero
  minute or second is still refused.
- An IONEX value field reading `nan`, which IONEX 1 does not define, reads as
  non-available and is reported as `IonexWarning::NotANumberValue`, naming the
  map, the line and the node. `uqrg0010.24i` gives RMS map 55 at latitude 40.0,
  longitude -125.0 as `nan`, and the whole file was refused.
- An IONEX `AUX DATA` block in the header, where IONEX 1 defines it and real
  products carry their code biases, counts in `skipped_records` as one after the
  header did; it was passed over uncounted, as were unrecognized header records,
  which count too. An `AUX DATA` block that is not closed is refused, as are a
  file type other than `I` in `IONEX VERSION / TYPE` and two records of one
  header label that read as different values.
- CRINEX compression refuses a RINEX 2 cycle slip epoch that CRINEX 1 cannot
  carry. CRINEX 1 copies exactly as many lines after an epoch flagged above 1
  as its count, as RNX2CRX and CRX2RNX do, but a flag 6 epoch's count is
  satellites: a list continued past twelve of them, or records continued past
  five observation types, by the count in effect after any event that declared
  one, occupy more lines. Those lines were copied short, and the rest read as
  epochs, so the stream could not be read back. Such an epoch is refused with
  the lines it occupies; one within the limit is carried as before, and a
  RINEX 3 slip epoch, one record line per satellite, is unaffected. Expansion
  wrote every event's epoch line only to its count field, which dropped a slip
  epoch's satellite list and a timed event's clock offset and RINEX 4.02
  picoseconds. Every event's epoch line is now compressed and expanded whole,
  trimmed on the right, as RNX2CRX and CRX2RNX 4.2.0 copy it; an event's
  picoseconds take no part in the clock line's picosecond carry, as in CRX2RNX.
- A `LEAP SECONDS` record with a blank field before a written one keeps each
  field in its own six columns. The blank field was left out, so a record with
  no future count but a week and day was written with the week where the future
  count goes and the day where the week goes.
- GPS `C2` is the L2C pseudorange below version 2.12 and the L2P(Y) pseudorange
  from 2.12, which gave L2C its own names. Version 2 section 10.1.1 added it as
  "Observation code for L2C pseudorange (C2)", and RINEX 3 spells L2C `C2S`,
  `C2L` or `C2X` by channel. It was read as `C2C`, which is L2 C/A, at every
  version, so a file's L2 measurement came back named as a signal it was not.
- A tracking attribute is only claimed where version 2 names one. Galileo has a
  channel on every band and version 2 names none of them, and the same is true
  of QZSS L2C, so those read as the combined channel rather than asserting a
  single one the file never stated.
- The version 2 observation code table holds what RINEX 2.11 defines and
  nothing else. It used to carry the legacy differential-code-bias labels for
  Galileo and BeiDou, where `P1` and `P2` mean the first and second frequency
  whatever the constellation. Those belong to bias files, and the bias reader
  keeps them; version 2 says "P: Pseudorange GPS and Glonass: P code", and gives
  Galileo `C1`, `C5`, `C6`, `C7` and `C8`, whose digits already are the bands E1,
  E5a, E6, E5b and E5a+b. So a Galileo `C2` was read as E5a data, and a
  conforming `C5` and an invented `C2` both claimed that band. A Galileo `C5Q` is
  now written `C5`, losing the tracking attribute version 2 cannot carry, rather
  than a `C2` no reader defines.
- A BeiDou version 2 observation code names the band its digit does, whatever
  its kind. RINEX 2.11 has no BeiDou at all, so a BeiDou code there is an
  extension, and version 2 numbers its digits by frequency slot across every
  constellation rather than by a per-constellation count: B1I is slot 2, which
  RINEX 3 numbers band 2, while B2I and B3I are slots 7 and 6, which RINEX 3
  numbers the same. `C2` was read as B2I, which is a different signal, and the
  digit was remapped only for `C`, so a file's `C1` read as B1I while its `L1`
  read as B1C: one measurement pair read as two signals, with the phase on a
  band its own pseudorange did not use. Writing a code back reverses the
  numbering, so dropping a tracking attribute version 2 cannot carry no longer
  also moves the band.
- No constellation but GPS and GLONASS is given a `P` observation code. Version
  2 says "P: Pseudorange GPS and Glonass: P code". A mixed product could put a
  Galileo `P1` in a header, which no reader defines. A shared column is held to
  the same rule for every constellation in it, not only the one whose codes the
  name came from: a Galileo `C1X` reads `P1` back correctly, and that is not
  enough to put it under one.
- A version 2 `# / TYPES OF OBSERV` code wider than the two characters its field
  holds is rejected. The record is `9(4X,A2)`, so a longer token means the line
  is not in that layout. Such a code was kept whole, written back into a
  two-character field, and read again as a different code. This is stricter than
  readers that take the two columns and ignore what sits beside them, which read
  `C1CX` as `C1` and lose the rest without saying so.
- Version 2.12's lettered names are read as the signals they name. It gave the
  L1 and L2 civil signals their own letters and left the digits to the P code,
  so at 2.12 a GPS `LA` is the C/A phase and `L1` the P(Y) one. Every letter was
  read as though it were a band, producing codes like `CAX` that name no signal.
- A version 2 name is only a constellation's where it names a band that
  constellation measures. Version 2 shares one digit space across all of them,
  and the writer would offer GPS a `P5` and Galileo a `C2`, neither of which
  exists.

- `PRN / # OF OBS` is read from the columns the format writes it in. The record
  is `3X,A1,I2,9I6`, so the satellite sits at columns 4 to 6 and the counts
  follow from column 7. Reading the satellite from the first three columns found
  them blank on every conforming file, so the record was dropped and every count
  with it, and the writer put the satellite where the reader had looked for it.
  Files this crate wrote round-tripped; nobody else's did. Reading them now
  fires the `PRN / # OF OBS` quality-control lint on trimmed files, whose
  headers keep counts for a whole day of observations their body no longer has.
  A version 2 file's counts are read too. Version 2 names its observation codes
  once for the whole file and the per-constellation lists are not built until
  the body is read, so taking the count from those lists found none while the
  header was still being read, and every count went. A version 2 record may also
  leave the constellation letter blank, meaning the one the header names, which
  the version 3 satellite reader rejected. Counts are read once the header
  ends, against the observation types it ends with: RINEX 3.05 fixes no order
  between the records, counts declared before their types used to be read
  against no types and lost, and counts read between two declarations for one
  constellation came out shorter or longer than its list. A malformed count is
  still reported where it stands.
- A version 2 observation value is refused when its field cannot write it back:
  wider than `F14.3`, or carrying more than three decimals. Version 3 values
  were already held to this; a version 2 `0.0001` was read and then written
  back as `0.000`.
- A RINEX 2 observation product is written as a RINEX 2 file. It used to be
  re-emitted through the version 3 record writer, so its own output declared
  version 2 in the header while carrying version 3 `>` epoch records: a file
  valid as neither version, which no other reader would take. The writer now
  emits the records the product's version names: the version record naming its
  constellation, `# / TYPES OF OBSERV` continued past nine codes, epoch lines
  carrying their satellite list twelve to a line with the receiver clock offset
  in columns 69 to 80 whatever the satellite count, and observation records five
  values to a line running to the declared count for every satellite. The
  committed 2.11 fixture writes its observation types back byte-identical.
  Records version 3 introduced - `MARKER TYPE`, `SIGNAL STRENGTH UNIT`,
  `SYS / PHASE SHIFT`, `GLONASS COD/PHS/BIS` - and the
  leap-second future count, week and day are written as extension records, the
  way `GLONASS SLOT / FRQ #` already was, because this reader keeps them at
  version 2 and a reader that does not know one skips it. Values are written
  as stored; scale factors are refused, as above.
- **Breaking.** `ObsHeader` carries `rinex2_types`, the version 2
  `# / TYPES OF OBSERV` names as read, empty at version 3. A version 2 file lists
  one set of names for every constellation, and a `PRN / # OF OBS` count for a
  constellation no observation names reads by those names, not by any list in
  `obs_codes`. The writer used to choose names from the lists alone, so a GPS
  count beside a BeiDou observation could be written under a name that reads as
  the same BeiDou code and a different GPS one, and a downgrade to 2.12 could
  write a GLONASS count under a name that no longer counted its code, with no
  change reported. The writer now writes the names a product was read with when
  they still read as every list, and otherwise holds its choice to the lists
  those counts imply; the downgrade lays those implied lists out and reports
  their changes like any other. Observations in version 3 layout in a version 2
  file with no `# / TYPES OF OBSERV` are refused, as observations in version 2
  layout already were.
- Epoch picoseconds are written where RINEX 4.02 puts them, five digits
  (`1X,I5.5`) after the receiver clock offset, whose columns are left blank when
  there is no offset, and read from there. They were written between the
  seconds and the flag, which pushed the flag and satellite count out of their
  columns for every other reader while this one read the line back unchanged,
  and a 4.02 line carrying them where the format does was read with them
  dropped. The long-standing reading of the old placement is kept. Picoseconds
  in a product below 4.02, which introduced them, are refused with
  `RinexObsWriteError::EpochPicosecondsNotInVersion`; a downgrade to version 2
  removes them.
- Picoseconds after the clock offset are read however the epoch line is
  spaced. A tab after them took a correctly laid-out line out of its columns,
  and the whitespace reading then dropped five digits after a clock offset;
  trailing whitespace is now ignored, and in a loosely spaced line five digits
  after a clock offset written with a decimal point or exponent are read as
  picoseconds. A lone five-digit token after the count keeps its reading as a
  clock offset, and a flag and count run together keep theirs. Repair keeps epochs
  at the same second whose picoseconds differ, which it combined as duplicates,
  dropping the second measurement.
- **Breaking.** `ObsHeader` carries `rinex2_system`, the constellation a
  version 2 file's version record names (`None` for a mixed file and at version
  3). With no observations, a version 2 file states that constellation's list,
  so it is part of what the file says: an unused list used to change a
  header-only GLONASS file into a GPS one when written, and a downgrade decided
  the constellation again after adding lists of its own, leaving the GLONASS
  list out of its layout and refusing the conversion. A downgrade now keeps the
  source's constellation and states its list, cleared or not, so a header-only
  GPS C2X list is kept or its change reported when converting to 2.12. The
  version record names the held constellation while every observation is from
  it, and `M (MIXED)` otherwise, so a mixed header stays mixed; a conversion from
  version 3 names the one constellation all observations are from.
- A `GLONASS COD/PHS/BIS` code longer than its three-character field is refused
  when read; it was cut when written and read back as another code.
- A version 2 file is written, and a product downgraded, with names chosen only
  for the lists the file states: one for each constellation an observation or
  count names, and with no observations, the list its version record names. A
  list nothing names no longer makes the writer refuse, nor takes columns, moves
  codes, adds changes or exceeds the type count in a downgrade, and is kept as
  it was; the version record's list of a file with no observations is kept or
  its rename reported even when counts name only another constellation.
- Repair drops empty satellite records before recomputing the observation
  count headers. It counted first, so a file whose satellites held no values
  came out declaring them in `# OF SATELLITES` and `PRN / # OF OBS` with no
  satellite left in its body, and repairing that output changed it again.
- A written version 2 file is compared with its product by what a reader builds
  from it: for each constellation an observation is from, the list its type
  names read as, and with no observations, the list for the constellation its
  version record names. That record names the one observed constellation,
  `M (MIXED)` for several, and with none the product's one list's constellation
  or GPS, so rewriting a file whose observations were all removed no longer
  flips it from `M (MIXED)` to `G`. A product whose lists a caller cleared writes
  its retained type names, header-only included; it was refused though its file
  states everything it holds.
- The writer refuses an epoch flag of 10 or more with
  `RinexObsWriteError::EpochFlagTooWide`, at either version. The reader keeps
  its long-standing reading of such a line, and both versions write the flag in
  one digit, so it used to be written across the satellite count and, at
  version 3, read back as if nothing were wrong.
- A version 2 file's observation records are read by its own
  `# / TYPES OF OBSERV` list. A version 3 `SYS / # / OBS TYPES` record in a
  version 2 header used to replace that list for its constellation, so a file
  whose two records disagreed read its observations into the wrong fields; the
  version 3 record is now reported as not retained, wherever it sits in the
  header. Epoch records in version 3 layout in a version 2 file, which earlier
  releases of this writer produced, are read by the file's own list as well.
- A version 2 name a constellation has no observable under stays as the file
  wrote it, rather than being read as a signal the constellation does have, and
  so does a one-character name in the two-character type field.
  Version 2 names its codes once for every constellation at once, and Galileo
  has no `P1`, BeiDou no `P2`. Reading Galileo's `P1` as its `C1X` put one code
  at two positions, and a writer then had to choose which held the measurement.
  Choosing by name made a valid mixed file grow a column on every rewrite;
  choosing the first position kept a blank and dropped the measurement beside
  it, which on a real mixed file written twice as version 2 lost thousands.
  With the name kept as written each measurement has one position, the header
  keeps its width, and nothing is dropped. The same holds for a second name of
  a code the constellation already has - BeiDou's `C1` and `C2` are both B1I -
  which otherwise grew the header on every rewrite beside a constellation with
  no version 2 names at all. The quality-control lint treats such a name as the
  file's own rather than as a malformed code, so a valid mixed file no longer
  draws an `OBS-H05` finding for every constellation that lacks one of its
  names.
- Version 2.12's lettered names are written as well as read. A 2.12 product
  holding the L1 C/A phase was written under `L1`, which at 2.12 names the P(Y)
  phase, and read back as a different signal. The digits a letter replaced are
  no longer names at 2.12, so a `CA` is written `CA` rather than the `C1` that
  2.12 refuses. GLONASS is given a `P` code on G1 and G2 only, which is where it
  has one. A `PRN / # OF OBS` count
  moves to the column its measurement went to, rather than staying at the
  position it held in its own constellation's list. Two columns naming the same
  code are folded into one wherever no constellation needs both, so two lists
  holding the same signals in a different order no longer double the header.
- CRINEX compresses and expands a RINEX 2 observation file with more than nine
  observation types. Version 2 continues its `# / TYPES OF OBSERV` list on
  records whose count field is blank, and every record was read for a count, so
  the blank one was refused and the whole file with it. A record with a blank
  count now adds its codes and no count; a count that is present and malformed
  is still refused. A continuation record that continues no declared list, one
  naming more codes than its list has left, and a list whose records end short
  of its count are refused, in either version. A later declaration replaces
  the list, as `crx2rnx` applies it.
- CRINEX keeps loss-of-lock and signal-strength flags where `crx2rnx` and
  `rnx2crx` keep them. Expansion carried every satellite's flags from epoch to
  epoch whatever happened in between, so a CRINEX 1 observation flagged, then
  missing, then back unflagged came back with the old flags, and a satellite
  missing from an epoch came back with the flags it had before. Only a
  satellite the previous epoch carried keeps its flags and arcs; a reset or an
  event epoch starts every satellite anew; a blank CRINEX 1 observation's flags
  are blank; a blank field ends its arc; and a blank CRINEX 3 field is written
  with its flags. Compression wrote each satellite's flags as a difference from
  the previous epoch although every epoch it writes is a reset, after which
  `crx2rnx` reads each satellite as new and dropped a repeated flag; it now
  writes them whole. A RINEX 2 blank field carrying flags, which CRINEX 1 cannot
  hold and `rnx2crx` refuses, is refused.
- CRINEX applies the observation type records an event epoch carries. A flag 4
  epoch can declare a new type list, which sets how many fields the epochs after
  it hold; the declaration was copied through and the old widths kept.
- **Breaking.** CRINEX compresses and expands RINEX 4 observation files, and
  carries RINEX 4.02 epoch picoseconds as CRINEX 3.1 does, after the clock
  offset on the clock line. A RINEX 4 file was refused by compression, and a
  CRINEX 3.1 clock line carrying picoseconds by expansion. `ObsEpoch` gains
  `picoseconds`. Compression writes CRINEX 3.1 for RINEX 4.02 and later, as
  `rnx2crx` does. An epoch line with text past its clock offset that is not
  picoseconds its version holds is refused rather than dropped. `rnx2crx`
  leaves an epoch's picoseconds unwritten when they repeat the previous
  epoch's, and writes an epoch with none after one with them the same way, so
  expansion carries an unwritten value forward, as `crx2rnx` does. Compression
  blanks the picoseconds of an epoch with none after one with them, which both
  expansions read as none.
- CRINEX expansion writes a receiver clock offset as `crx2rnx` does, with no
  zero before the decimal point (`.000123000`), where it wrote `0.000123000`.
  `crx2rnx` 4.2.0 misprints a negative offset whose last eight digits are zeros,
  writing `-1.5` as `-1.4`; expansion writes the value. An epoch with no clock
  offset ends the clock's difference arc.
- **Breaking.** A RINEX 2 satellite token with a blank constellation letter
  stays blank through CRINEX, as `rnx2crx` and `crx2rnx` keep it, in
  `SatRecord::sv` too. The header's letter was written in, so a mono-system file
  came back with tokens it did not have.
- The RINEX observation reader refuses a `# / TYPES OF OBSERV` or
  `SYS / # / OBS TYPES` continuation record that continues no declared list. A
  version 2 record with a blank count and codes, before any count or after a
  complete list, and a version 3 record with a blank system field before any
  system, were skipped with their codes.
- The RINEX observation reader takes the records the format lays out in fixed
  columns from those columns, rather than by splitting the line on whitespace.
  Whitespace cannot read a record whose field fills its width, because it then
  touches the field beside it: an epoch of 100 or more satellites writes its
  `I1` flag and `I3` count as `0100`, and a receiver position with a
  -10,000,000 m component writes as `0.0000-10000000.0000`. Both are ordinary
  conforming data and neither parsed. The columns are read only when the line is
  laid out in them, which is decided by whether any content strays into the gaps
  the format reserves; every looser reading still applies beneath that, in turn,
  so a line that is not in the layout keeps the reading it has always had.
  A line that *is* in the layout is now read as the layout describes it, which
  is the intended change and can disagree with what splitting on whitespace made
  of it. `0100` in an epoch's flag and count columns followed by a clock offset
  read as an out-of-range flag of 100 with no satellites, and is now the hundred
  satellites the columns describe; a minute and seconds field run together read
  as one number and are now the two the columns separate. Such a line was
  already being read as something its own layout contradicts. This covers both
  epoch readers, the `APPROX POSITION XYZ` and `ANTENNA: DELTA H/E/N`
  components, and the `TIME OF FIRST OBS` / `TIME OF LAST OBS` fields.
- The reader follows the records a file carries rather than the version its
  header declares. A file declaring version 2 while carrying `>` epoch records
  was rejected, and such files exist: this crate's own writer made them until
  the fix above, and other tools make them too. The distinction is unambiguous,
  since a version 2 epoch line begins with its two-digit year, never with `>`.
- A `GLONASS COD/PHS/BIS` record carrying more entries than one line holds is
  continued on another line instead of being cut off at the sixtieth column, and
  the reader adds each line's entries to the record. A fifth entry was silently
  lost. RINEX gives this record four biases and no continuation, so carrying
  more is an extension of this crate's own; a blank record still means the
  biases are unknown and clears what came before it.

- An epoch of 100 or more satellites now parses. The epoch flag is an `I1`
  field and the satellite count an `I3` field in the next columns, so a
  conforming line reads `0100` with no separator between them, and splitting
  the line on whitespace saw a single token and reported too few fields.
  Multi-constellation files reach that satellite count routinely, so this
  affected ordinary data rather than only generated input. The flag and count
  are separated again, including on the lines whose picosecond or clock-offset
  fields shift the flag away from its usual column.
- The same fixed-column rule now covers the rest of the RINEX observation
  format: the version (`F20.2`), a `GLONASS COD/PHS/BIS` bias (`F8.3`), and an
  epoch record's seconds (`F11.7`), receiver clock offset (`F15.12`) and
  observation values (`F14.3`). Each accepted values the writer could not
  reproduce: a version of `3.999` came back as `4.00`, an epoch second of
  `59.99999999` was written as `60.0000000` and then failed to reparse as a
  civil time at all, a clock offset of `-123.456789012345` overran its columns
  and combined with the satellite count, and an observation value below the
  field's resolution came back as zero. The observation value is now checked for
  precision as well as width, comparing after the scale factor is divided back
  out, because that is the value the next read recovers.
- The six columns RINEX reserves between an epoch's satellite count and its
  receiver clock offset are written again. Without them a full-width negative
  offset abutted the count, and the epoch line no longer read back.
- `APPROX POSITION XYZ` and `ANTENNA: DELTA H/E/N` are read from the columns the
  writer uses, falling back to whitespace for loosely formatted files. The three
  `F14.4` components leave no separator when one fills its field, so a receiver
  position with a -10,000,000 m component was written as
  `0.0000-10000000.0000` and read back as a single token, failing to parse. This
  affected conforming files, not just generated ones.
- RINEX observation header numbers that a fixed-column field cannot re-emit are
  now rejected at parse instead of being written back as a different number.
  `INTERVAL` is an `F10.3` field, the `APPROX POSITION XYZ` and
  `ANTENNA: DELTA H/E/N` components are `F14.4`, and the `TIME OF FIRST OBS` /
  `TIME OF LAST OBS` seconds are `F13.7`, but the parser accepted any finite
  float in those columns. A value below the field's resolution was written as
  zero, which RINEX reads back as the "unknown" zero rather than the original
  value; a value too wide for its columns overran them, so the position and
  antenna-delta lines re-encoded into text that no longer parsed at all, and an
  `INTERVAL` of `1e300` came back as `1000000000`. Scheduled fuzzing found the
  first case through repair idempotence: a header declaring `INTERVAL` at
  `1e-300` on a product with no epochs was kept by the first repair (a positive
  interval is usable), written as `0.000`, and then deleted by the second
  repair because zero is not a usable cadence, so repairing twice did not match
  repairing once. This is the rule the SP3 record fields already applied; it now
  covers the observation header, and both parsers share it.
- Observation repair no longer adopts a cadence the `INTERVAL` header cannot
  record. The inferred cadence is the dominant epoch spacing, so a file whose
  epochs sit a year apart inferred 31,536,000 seconds, which overruns the
  field's ten columns; the repaired file was written with a malformed header
  line. Repair now leaves the header without an interval in that case, and the
  writer omits an interval it cannot express rather than emitting a line that
  reads back as a different number. Repair also replaces a declared interval the
  header cannot record even when it agrees with the inferred cadence to within
  the comparison tolerance, so the repaired product and the repaired text no
  longer disagree about what the file says.
- SBAS message type 7 reads its fifty-one degradation indicators from message bit 22, after the two reserved bits at bit 20, as RTKLIB `decode_sbstype7` reads them. They were read from bit 20, two bits early, with the reserved bits taken from the end of the message, so every indicator held the wrong bits. `SbasFastDegradation::reserved` now holds the bits at 20.
- SBAS long-term velocity deltas, carried by types 24 and 25 with the velocity code set, are scaled by 2^-11 m/s, RTKLIB `decode_longcorr1`'s `P2_11`. They were scaled by 0.000625 m/s, 1.28 times too large, so the velocity term of every such correction was 28 percent too large.
- An SBAS ionospheric delay entry with vertical delay 511, which DO-229 defines as "do not use", or with GIVEI 15 (not monitored) removes the stored delay for its grid point. A delay of 511 was stored as a usable 63.875 m delay (RTKLIB `decode_sbstype26` reads it as 0 m, which is also not the standard's meaning), and after a GIVEI 15 entry the earlier delay was kept and restamped with the new message's time. `SbasIonoGrid::unavailable_igps` lists such points with the raw delay and GIVEI and an `SbasIgpUnavailableReason` of `DoNotUse` or `NotMonitored`; a later usable entry restores the point.
- An SBAS GEO navigation or long-term time of day is placed in the day RTKLIB `decode_sbstype9` and `decode_longcorr1` choose: the decision is made on the time of week rounded to a whole second, as RTKLIB rounds it, and a time of day exactly half a day away falls half a day after, where it fell half a day before. The reference time is the start of the chosen day plus the time of day, exactly.
- A RINEX 3 record whose satellite is written with a space, such as `G 1`, starts a record, as RTKLIB reads it. It was appended to the record before it and lost, with no error and no diagnostic.
- A Keplerian record's `toe` is placed within half a week of `toc`, as RTKLIB `adjweek` places it, and the stated week is kept in `week` and written back. A record written with the transmission week placed `toe` a week away and was never selected.
- The QZSS fit-interval flag is read (0 is two hours, anything else four, as RTKLIB `decode_eph` reads it) and written back, where it was dropped and written blank. A QZSS record built from RTCM 1044 reads the flag the same way, as RTKLIB `decode_type1044` does, where a set flag read as six hours, so the record written to RINEX reads back with the same fit interval.
- The `TIME SYSTEM CORR`, RINEX 2 `DELTA-UTC`, QZSS (`QZSA`/`QZSB`) and NavIC (`IRNA`/`IRNB`) header rows, the Galileo disturbance flags, and RINEX 4 `> STO` and `> EOP` frames are read and kept, where they were dropped.
- RINEX 2 navigation files are read: GPS (`N`), GLONASS (`G`) and SBAS (`H`), with the two-digit year pivot and the QZSS PRN extension RTKLIB `readrnxnavb` applies. They were refused as unsupported.
- The GLONASS orbit derivative returns zero at the origin, as RTKLIB `deq` does, and forms the J2 term in RTKLIB's order.
- The module documentation said QZSS LNAV and RINEX 4 GLONASS frames were skipped; both are read.
- `Omm::to_element_set` and `Satellite::from_omm` quantize B\* and the second mean-motion derivative with the TLE writer's rounding, so the values they give are ones a TLE carries. Below 1e-10 the value was rounded at its normalized exponent, which needs two exponent digits: B\* = -2.3456789e-12 reached SGP4 as -2.3457e-12, while the TLE for it holds `-00235-9`, -2.35e-12. It is now rounded at exponent -9, as the writer rounds it, and a magnitude up to about 5e-15 becomes zero of its sign. A value no TLE field holds (a magnitude that rounds to 1e9 or more) has no TLE value to match and passes through unquantized, since SGP4 propagates it correctly; only `tle::encode` refuses it. Writing the quantized values as a TLE and reading them back gives the same values, and an OMM bridged as a TLE (see `ElementSet::omm_epoch_days` for the OMMs bridged as python-sgp4 bridges them) gives the values of its catalog TLE, as before.
- **Breaking.** The pass and look-angle APIs that initialise SGP4 from an element set (`look_angle`, `visible_from_constellation`, `predict_passes`, `find_passes`, `find_passes_batch_serial` and `find_passes_batch_parallel`, and their `_with_validity` forms) use `OpsMode::Improved`, as Skyfield's `EarthSatellite` does (python-sgp4's `twoline2rv`, opsmode 'i') and as the rest of the crate does. They used `OpsMode::Afspc`. The two modes differ only in the deep-space lunar-solar periodics, for an orbit whose perturbed inclination is below 0.2 rad and whose node turns negative; for 23599 of Vallado's verification set the satellite moves by up to 1.03 km within a day of epoch, and its passes and look angles with it. Near-Earth element sets, the ISS among them, are unchanged. The `_with_opsmode` forms take either mode. Every pass and look-angle API is now checked against Skyfield 1.54 (`tests/fixtures/skyfield_passes/`, from `gen_skyfield_passes.py`): TEME states within the libm bound below, the frame rotations entry by entry within 2^-44, look angles, ground tracks and visibility lists within that carried through the geometry, and pass times and peak elevations within bounds derived from each search's method, for the ISS, a Molniya and 23599 from London and Kampala, and each event within half a second (its search epsilon) plus that bound of the time Skyfield's own `find_events` reports. Two ISS windows cut mid-pass check a pass already up at the window start (AOS or rise at the start, the culmination at the start when the elevation only falls) and a pass still up at the window end (listed by neither). Three tests that held pass and look-angle outputs to this crate's own earlier results are replaced: the ISS London topocentric arc (its frozen fixture is removed), the pass-finder arc's first pass, and the single London look angle.
- **Breaking.** SGP4 propagates any finite time from epoch, as python-sgp4 does, and far from epoch returns SGP4's own error code where python-sgp4 returns one. It refused a time more than 1e7 minutes (19 years) from epoch with `InvalidInput` for `minutes_since_epoch`, and `fit_tle` refused samples that far from the fit epoch with `InvalidInput` for `arc_span`; Vallado's SGP4 has no such limit. One time is still refused, with `InvalidInput` for `minutes_since_epoch`: more than 2^63 minutes from epoch for a deep-space resonant orbit. Its integrator steps 720 minutes at a time, and from 2^63 minutes on a step rounds back to where it started, so Vallado's C++ and python-sgp4 never return there. A resonant orbit (12-hour or 24-hour period) is integrated from epoch on every call, so a call `t` minutes from epoch takes about `|t| / 720` steps, as in the C++ and python-sgp4: some 1.4 million at 1e9 minutes and years of computing near 2^63. The new `Satellite::propagate_with_step_budget` bounds that work: it refuses, with the new `Error::ResonanceStepBudget`, a call that would take more steps than the caller allows, after at most that many, and otherwise returns exactly what `propagate` returns. Where python-sgp4 returns code 0 with a NaN state, as it does for the ISS element set with B* = 0 from 1e100 minutes, this crate returns `Error::NonFiniteOutput` instead of the NaN state. The verification set is checked against python-sgp4 2.22 at 417 far times, from 1e7 minutes to the largest finite double either way (for a resonant orbit to 1e8 minutes), and the drag-free ISS at 18: python-sgp4 returns 335 error codes, 94 finite states and 6 NaN states, and this crate the same codes, every state bit for bit as the Rust-libm model below computes it, and the NaN states as `NonFiniteOutput`; 39 of the finite states carry a libm bound and lie within it. The fuzz target keeps unbudgeted SGP4 calls within 1e7 minutes of epoch and sends the full fuzzed time through `propagate_with_step_budget`.
- The SGP4 verification test checks the kernel against python-sgp4 again. Since 1.3.2, 70 of the 183 error-free states in `tests/sgp4_verification.json` were this crate's own portable-libm output, which the test then required at 0 ULP, so those states checked the kernel against itself. Every state is now python-sgp4 2.22's (its compiled extension, Vallado's C++ of 2020-07-13, on arm64 macOS; the wheel and the extension's SHA-256 are recorded in the file), written by `fixtures-generators/generate_sgp4_verification.py` over the 33 element sets of `SGP4-VER.TLE` at every time Vallado's verification driver prints and at 0 to 1440 minutes: 721 states, 21 of them python-sgp4 error codes. A propagation error on either side was skipped before; the test now requires python-sgp4's error code where it gives one, and a state where it gives one. This crate evaluates `sin`, `cos`, `atan2` and `pow` with the portable `libm` crate and python-sgp4 with the platform's, each within 1 ulp of the true value, so each state carries a per-component bound on how far that alone can move it, derived by `fixtures-generators/sgp4_libm_bound.py` from SGP4's first-order sensitivity to every such call and to every rounding downstream of one; every component must lie within it. Each state also carries what python-sgp4's model computes in the C++'s operation order (`fixtures-generators/sgp4_vallado_order.py`) with a statement-for-statement port of the `libm` crate's functions (`fixtures-generators/rust_libm_port.py`, now with the large-argument reduction and `pow`), and this crate must reproduce it to the bit, error codes included. Of the 700 finite states, 379 are bit-identical to python-sgp4; the largest difference is 7.7% of its bound and 24806 units in the last place of a component near zero. The debug-oracle tests that rewrote the file from the Vallado C++ oracle and guessed its build are removed.
- `sgp4init` forms `coef` as `qzms24 * pow(tsi, 4.0)`, as Vallado's C++ (`SGP4.cpp`) and python-sgp4 do. It multiplied `tsi` four times, which rounds differently: of the verification states, 16925 at 1440 minutes moved by up to 3 units in the last place.
- `solid_earth_tide` forms TT for its frequency-dependent (Step 2) terms with the TAI - UTC that the SOFA `DAT` routine distributed with the IERS routine `DEHANTTIDEINEL` returns: 0 s before 1960, and from 1960 to 1971 the offsets of that era with their drift terms. It used 10 s for every date before 1972, which put the Step 2 phase of those dates up to 10 s of time off, a displacement change of about 0.01 mm at most. The phase angles are reduced with `DMOD`'s sign, as the routine reduces them, where they were taken into [0, 360); this changes results only in the last bits. The displacement is now checked against `DEHANTTIDEINEL` compiled from the IERS source (`fixtures-generators/dehanttideinel_oracle`) for the four test cases of its header and 104 grid cases, eight stations on thirteen dates from 1958 to 2040. The header prints the third case's output again under the fourth case; the fourth case is checked against the routine's own output for its inputs. The documentation said the displacement kept the permanent tide under a "conform-to-mean-tide" convention; applying the displacement with its permanent part gives conventional tide free coordinates, the system of the ITRF (Section 7.1.1.2), and the documentation now says so. The default `StationTideConstants::Conventions` uses K1 -0.78 mm from Table 7.3a, P1 +0.07 mm from Equation (7.12c), and tide 166,564 for row 25. `StationTideConstants::IersRoutine` retains the distributed routine's constants for comparisons; `solid_earth_tide_with_constants` and `StationDisplacementOptions::solid_earth_tide_constants` select the variant.
- The `greenwich_mean_sidereal_time_radians` documentation called it the IAU-1982 GMST. It is the IAU 2006 GMST of IERS Conventions (2010) Equation (5.32), the Earth rotation angle plus a polynomial in time, which the GCRS/ITRS transforms use; `greenwich_mean_sidereal_time_radians_from_j2000_seconds` and the TEME rotation are the ones that use the IAU 1982 GMST, and their documentation now says which is which.

## [2.1.1] - 2026-09-22

### Fixed

- CODE predicted ionosphere maps resolve to the archive AIUB now serves them
  from. `cod_prd1` is `CODE/IONO/PRD/COD0OPSP0D_<date>0000_01D_01H_GIM.INX.gz`
  and `cod_prd2` is `CODE/IONO/PRD/COD0OPSP1D_<date>0000_01D_01H_GIM.INX.gz`;
  the `CODE/IONO/P1/<year>` and `CODE/IONO/P2/<year>` `COD0OPSPRD` trees they
  were read from stopped receiving issues after 2026-09-21 and are now empty,
  so every predicted-IONEX request returned not-published. For the dates both
  layouts carried the objects decompress to the same bytes. The two lines now
  carry distinct official filenames, so their identities and cache paths
  differ by name as well as by prediction horizon. Publication status counts
  only objects under `CODE/IONO/PRD/`, not the rolling copies CODE keeps at
  the tree root.

## [2.1.0] - 2026-09-05

### Added

- `Sp3InterpolationOptions`, the policy an SP3 product's node series are read
  with. Its one setting, the gap threshold factor, is the multiple of a
  satellite's nominal spacing above which a consecutive node gap is a coverage
  gap; it was a fixed 1.5 and that remains the default
  (`DEFAULT_GAP_THRESHOLD_FACTOR`, `Sp3InterpolationOptions::DEFAULT`), so
  nothing moves for existing callers. The value is private and set only through
  `new`, which requires finite and greater than 1.0. A factor large enough to
  admit nodes so far from the query that they are no longer distinct at its
  precision makes interpolation return `Error::InvalidInput` instead of a
  position; previously unreachable, since 1.5 never admitted such nodes. `Sp3::with_interpolation_options` sets it
  on a product; `PreciseEphemerisInterpolant::from_sp3`, `StencilExtent::for_sp3`
  and a store written from the product carry it, `PreciseEphemerisSamples` and
  `PreciseEphemerisInterpolant` take it directly, and
  `ContinuityOptions::with_interpolation_options` applies it to the hold-out
  replay. The policy is not SP3 text: it does not survive `to_sp3_string`, it is
  excluded from product equality, and `merge` output carries the default. The
  precise-interpolant store records a non-default factor in previously reserved
  header bytes 48..56; a default-policy artifact is byte-identical to one
  written before, an artifact written before reads back as the default, and a
  factor that is not finite and greater than 1.0 is rejected at open.

### Fixed

- `StencilExtent::for_sp3` reported the SP3 interpolator's reach as five
  product intervals on each side, the centered interior stencil. The
  interpolator selects up to 11 nodes from each satellite's own node series,
  slides that window inward at run edges, serves a query up to one nominal
  spacing outside a run or across a coverage gap, and tolerates gaps up to 1.5
  times the nominal spacing inside a run, so eleven nodes at 0, 600, 1500, ...,
  8700 s span 8,700 s although their nominal spacing is 600 s. The reach is now
  the widest selectable window span over the product's satellites plus one
  nominal spacing, computed with the interpolator's own run and window rules,
  and the influence bounds are measured from the window bounds instead of a
  header-grid snap that could move the upper bound earlier than a selected
  node. The old value erred in the unsafe direction: a window-scoped verdict
  could report Accept for a defect on a node the interpolation used. A wider
  reach means more Refuse decisions near recorded defects; `StencilExtent`
  compares equal for products with equal reach.
- `GnssWeekTow::normalized` could return a time of week outside `[0, 604800)`.
  A TOW a fraction of a nanosecond before the week start borrows a week, and
  the borrow subtraction `tow - (-1 * 604800)` rounds back up to exactly
  604800, because binary64 spacing there is about 1.16e-10; the rounded result
  now carries into the following week. A negative subnormal TOW never borrowed
  at all, because dividing it by the week length underflows to -0.0; it now
  lands on the week start. RINEX 4 CNAV records reached the first case through
  the `top` field: the pair serialized as week `w` with TOW 604800, which
  reparsed as week `w + 1` with TOW 0, so a second encode differed from the
  first. Found by the `rinex_nav_round_trip` fuzz target; the reproducer is in
  the committed corpus. Correcting the pair also corrects the CNAV `dt_op`
  term that subtracts weeks and TOW separately, which for the affected records
  shifts the URA by a few ulp.
- The RINEX navigation writer now normalizes the `top` pair as it will be
  written rather than as stored, and repeats that on the normalized value,
  because normalizing `(9, -1e-8)` yields `(8, 604799.99999999)`, which the
  `D19.12` column writes as a full week again. `GnssWeekTow` has public fields
  that a caller can set outside the normalized range, so the writer cannot rely
  on its input being normalized.

## [2.0.0] - 2026-09-03

### Changed

- **Breaking:** Public input structs are now `#[non_exhaustive]`; external
  construction goes through `Default`/`new` plus field assignment, so adding
  an option to these structs is no longer a breaking change.
- Portable dynamic matrix and matrix-vector products are pinned to nalgebra's
  fixed-order scalar path by a randomized bit-identity test (normal-equation
  orders through 500 and a 2000x200 Jacobian). CI benchmarks every
  application hotpath and portable linear-algebra case against the same-job
  merge base and fails on a regression above 25 percent.
- `nalgebra` 0.33.3 and `simba` 0.9.1 are now exact dependency pins. The
  decomposition algorithms and scalar-dispatch companion participate in the
  crate's bit-exact identity claim, so a semver-compatible update could change
  operation order, convergence thresholds, or covariance bits; any upgrade is
  now a deliberate re-pinning release rather than a side effect of `cargo
  update`.
- Native exact-cache locking now uses the stable standard-library file-locking
  API, removing the unmaintained fs2 dependency while preserving bounded,
  non-blocking retry behavior and error handling.
- **Breaking:** `terrain`, `ionex::tec_grid`, and
  `astro::propagator::dense_output` now return typed error enums from their
  public parsing, interpolation, and dense-output evaluation APIs; the error
  messages remain unchanged.
- `libm` is pinned to exactly 0.2.16. The crate's cross-platform bit-exactness
  is a property of that implementation's rounding, so a semver-compatible
  update of it could change results without any change here. The pin makes
  such a move a deliberate edit with a re-pinning pass, not a side effect of
  `cargo update`.
- OMM parsing and SP3 merging are organized into documented private stages;
  frozen serializer outputs, diagnostics, and numerical results are unchanged.

### Added

- `#![warn(missing_docs)]` is enabled and clean: every public item in the crate
  carries reference documentation stating units, frames, the function that
  produces the value, and the condition under which each error variant is
  returned.
- Reference documentation for every public item in the crate, written from the
  code that produces and consumes each one: units, frames, bit widths and scale
  factors for raw protocol fields, the header record or function each value
  comes from, when an `Option` is `None`, and the condition under which each
  error variant is returned.
- A supply-chain gate (`cargo deny`: advisories, licenses, bans, sources)
  runs in CI, together with an MSRV check at Rust 1.89. One advisory is an
  explicit, documented exception: RUSTSEC-2024-0436 (`paste`, an unmaintained
  compile-time proc-macro reached only through the exact `simba` pin); it is
  revisited when `nalgebra`/`simba` are upgraded.
- Batch APIs now use an optional default-on `parallel` feature. Disabling it
  removes rayon and compiles the same order-preserving batch entry points with
  plain iterators, keeping results bit-identical and retaining the public
  serial variants.
- `JulianDate::new`, `whole`, `fraction`, and `from_unix_microseconds`: named
  construction and accessors for the split Julian date, and a Unix-microsecond
  conversion that shares its floor-and-remainder arithmetic with pass
  prediction (bit-identical, proven by a test over negative and day-boundary
  inputs). The tuple representation is unchanged.

### Fixed

- Bilinear DTED height lookups lost the query coordinate's low bits in the two
  one-degree bands whose tile origin index is -1: the band south of the equator
  and the band west of the prime meridian. The cell offset was formed by
  subtracting the tile origin, which for those tiles is `coordinate + 1`, and
  adding 1 discards everything below one ulp of 1. The interpolation weights
  were then slightly wrong, and a query near a cell boundary could land in the
  neighboring cell. The offset is now measured from whichever tile edge is
  nearer, so the subtraction is exact, and the complement is taken on the exact
  integer ratio. Measured on a synthetic tile at 3600 postings per degree with
  8849 m between adjacent postings, 1,368 of 3,500 probes moved, by up to
  1.1e-9 m; on real SRTM1 tiles the differences are a few times 1e-12 m. Tiles
  with any other origin are bit-identical, and `NEAREST_POSTING` is unchanged
  everywhere.
- Documentation now states the actual single-crate layout: the GNSS layer is
  always present alongside propagation, and the units policy permits bare
  solver-space positions while keeping frame and datum names on georeferenced
  quantities.

## [1.4.1] - 2026-08-31

Supersedes 1.4.0. Solutions are unchanged; a diagnostic is restored.

### Fixed

- A RINEX NAV record probe sliced a line at a fixed byte offset and panicked
  when the header bytes were not a UTF-8 character boundary (found by fuzzing);
  it now inspects bytes and never panics on malformed input.
- A DTED coordinate field ending in a multi-byte character was sliced at an
  invalid boundary and panicked (found by fuzzing); it now returns a typed
  error.
- The core trust-region backend no longer overrides the solver's dot-product
  and matrix-vector reductions. Those fallbacks were already portable
  fixed-order arithmetic; overriding them in 1.4.0 summed the terminal
  gradient in a different order, which left every converged solution
  bit-identical but moved the reported first-order optimality (a
  cancellation-dominated number) by an order of magnitude on some fits, and
  could change the evaluation counts of a fit. 1.4.1 reports the same
  optimality and counts as 1.3.3 for fits whose path is otherwise unchanged.

## [1.4.0] - 2026-08-31

Results are bit-identical across x86_64 and arm64 targets. Relative to 1.3.3
the frozen outputs of iterative fits move in their last bits, and SVD-derived
covariance and geometry diagnostics now agree with the values 1.3.3 produced
on x86_64/glibc; position and clock results of the bundled static and SPP
fixtures are unchanged.

### Changed

- All core transcendental evaluation now delegates to the portable `libm`
  kernels, including the trust-region solve paths and numerical weighting,
  so solved results do not depend on the platform C math library.
- Core nalgebra decompositions and dynamic matrix products now run through a
  transparent portable binary64 scalar. This bypasses architecture-selected
  SIMD matrix-product kernels while retaining binary64 arithmetic and making
  SVD-derived covariance and geometry diagnostics bit-identical across targets.
- Core trust-region solves now inject their own portable numerical backend for
  SVD, powers, dot products, and matrix-vector products; the general-purpose
  trust-region crate's default backend and published numerical guarantees are
  unchanged.
- Robust-loss evaluation in core-driven trust-region solves (Cauchy, Arctan)
  uses portable `log1p` and `atan` through the new defaulted hooks in
  `trust-region-least-squares` 0.11.0.
- Fused multiply-add in the SP3 interpolant, geoid, frame, and vector helpers
  goes through `libm::fma` instead of the platform C library's `fma`; no
  result changed on any tested platform, the dependency did.
- A workspace lint (`clippy.toml` `disallowed-methods`) rejects any new
  platform-libm transcendental or `mul_add` call, and a guard test keeps
  production decompositions on the portable scalar.

## [1.3.3] - 2026-08-30

### Fixed

- The Moon's geocentric distance in the analytic Sun/Moon series lost its
  parallax sine in 1.3.2 (`a / parallax` instead of `a / sin(parallax)`),
  moving the Moon by about 17 km. The solid-earth tide it feeds was off by
  roughly 140 mm. 1.3.2 is superseded; every downstream interface skips it.
  A bit-pinned Moon regression now guards the series, since the DE440 golden
  tolerates the model's own ~1% and cannot see a slip of this size.

## [1.3.2] - 2026-08-30

### Fixed

- `parse_archive_listing` deduplicated by scanning every object parsed so far
  for each incoming row, which is quadratic. On AIUB's whole-tree CSV
  (~426k rows) the parse took 154 s; it now indexes each path's position and
  takes 0.23 s. Listing order and the `observed_at` backfill are unchanged.

### Changed

- Transcendental math (sin, cos, tan, atan2, asin, acos, exp, log, pow) now
  goes through portable Rust kernels rather than the platform C math library,
  so results are bit-identical across x86_64 and arm64. The full test suite
  now runs on both architectures in CI and passes bit-for-bit on each. The
  owned trust-region solver's complete subproblem assembly, not only its
  factorization, uses fixed-order scalar arithmetic.

## [1.3.1] - 2026-08-29

### Changed

- Coordination release keeping the shared release number across the language
  interfaces. Ships the Go interface relicense from Apache-2.0 to MIT
  (matching the engine and every other language interface). No numerical,
  algorithmic, or API changes in the engine.

## [1.3.0] - 2026-08-29

### Changed

- Coordination release keeping the shared release number across the language
  interfaces, which now include a Go interface. No numerical, algorithmic, or
  API changes in the engine.

## [1.2.0] - 2026-08-28

### Added

- `rinex_band_frequency_hz_classified` reports
  `Error::MissingGlonassChannel` when GLONASS G1/G2 needs an FDMA channel,
  while existing lookup behavior and frequency values remain unchanged.

### Fixed

- Lenient RINEX 4 NAV parsing now decodes GPS/QZSS CNAV-family EPH frames
  instead of skipping them.
- RTKLIB SBAS parsing now preserves the `Framed250` wire form for valid
  32-byte blocks without changing the parsed bytes.

## [1.1.1] - 2026-08-26

### Changed

- Align the engine version with the 1.1.1 companion package patch release.

## [1.1.0] - 2026-08-24

### Added

- `locate_source_with` and `SourceLocateConfig`, a `#[non_exhaustive]`
  configuration wrapping `SourceLocateOptions`, whose `include_influence`
  can skip the one-full-re-solve-per-sensor leave-one-out diagnostics and
  return an empty influence vector. `locate_source` is unchanged and
  equivalent to `include_influence = true`.
- `closed_form_initial_guess` names the source-localization seed for its actual
  Schau-Robinson spherical-intersection method. `chan_ho_initial_guess` remains
  as a deprecated compatibility wrapper.

### Changed

- `SourceLocateOptions` keeps its 1.0 shape; settings added from here on live
  on `SourceLocateConfig` so they stay additive.
- Source-solution rank, condition number, covariance, and GDOP now come from one
  thin SVD of the final Jacobian. The covariance is assembled as
  `V * diag(1 / sigma_i^2) * V^T` over retained singular values instead of a
  separate Cholesky inverse of the normal matrix.
- Sensor influence `score` is exactly the larger absolute full/leave-one-out
  ToA residual divided by `timing_sigma_s`. Robust downweighting remains
  available separately in `loss_weight`.
- TDOA origin time uses one robust-loss reweighting refinement after the
  position solve when a non-linear loss is selected. Linear loss retains the
  original arithmetic-mean path exactly.
- Source-localization documentation now specifies the ToA/TDOA models, state,
  sensor minima, seed method, covariance/CRLB interpretation, influence cost,
  solver termination codes, and fallible API errors.

### Fixed

- Closed-form quadratic degeneracy and discriminant checks are relative to the
  coefficient magnitudes. The ToA seed no longer rejects an otherwise finite
  candidate with an arbitrary absolute-distance cutoff.
- Empty source-localization sensor input now reports `InvalidInput` for
  `sensors` instead of a dimension-assuming `TooFewSensors { needed: 3 }`.

## [1.0.1] - 2026-08-22

### Changed

- `trust-region-least-squares` updated to 0.10.0: the injected backend contract
  is now the `HostNumerics` seam (SVD, BLAS reductions, and NumPy power
  dispatch in one fail-closed contract), and the host backend reproduces
  NumPy's stride-0 scalar-exponent power fast paths bit-for-bit. sidereon-core
  drives the solver through its data/model entry points and is unaffected at
  its own API surface.

## [1.0.0] - 2026-08-21

Sidereon 1.0.0. The public API carries a stability commitment from here:
additions arrive without breaking existing callers (MergeOptions and its
non-exhaustive construction pattern are the template), and anything that
must break waits for 2.0.0.

### Added

- Window-scoped continuity verdicts: `EpochWindow`, `StencilExtent`
  (derived from the interpolator's sliding-window order and the product's
  epoch interval, never caller-supplied), `defects_influencing` on
  `ContinuityReport` and `MergeReport`, and accept/refuse verdict helpers
  that name the influencing defects either way. A consumer evaluating a
  bounded span no longer refuses a product for a seam its stencil cannot
  reach, and cannot silently accept one whose stencil reaches it. The
  `inspect` CLI gains `--window FROM THROUGH`.
- `next_issue_due`: a network-free answer, over the same catalog the
  publication-status query uses, for when the next issue of a cataloged
  product line is nominally due, naming the ultra lines' observed and
  predicted halves. Schedules cited to the published IGS product
  descriptions in committed provenance; boundary behavior pinned across
  UTC midnight and a GPS week rollover. The scoreboard prints the next
  due issue beside the current lag.
- Oracle version pinning documented in `docs/oracle-version-pinning.md`
  with measured (not transcribed) cross-version deltas for the SciPy and
  NumPy reference stack, and a one-command reproduction from pinned
  environments.

(0.40.0's exact-cache single-flight coalescing and non-exhaustive
`MergeOptions` ship to every interface with this release.)

## [0.40.0] - 2026-08-21

### Added

- `ExactProductCache::open_single_flight`: concurrent requesters for one
  product identity coalesce onto a single download. A waiter observes the
  owner's in-flight marker and blocks, bounded, on the committed entry
  instead of re-downloading - the answer to the alias-prone ultra-target
  pairs that previously had to stay serial. Ownership is a random
  128-bit token (PID and wall clocks are diagnostic only, so containers
  sharing a cache directory cannot be confused); liveness is append-only
  heartbeat growth judged on each waiter's own monotonic clock; takeover
  re-verifies the marker snapshot under the existing transition lock and
  claims by exclusive creation; a slow live owner yields a bounded
  `SingleFlightTimeout`, never a second download. The sidecar is
  schema-v3-compatible - commit encoding and `current.json` are
  byte-unchanged - and the mixed-version matrix is documented in
  `docs/exact-cache-single-flight.md`. Nine new failpoint boundaries
  carry process-kill tests; real-process integration tests cover
  waiter-observes-commit-without-downloading, SIGKILLed-owner takeover
  with exactly one commit, and live-owner timeout.

### Changed

- **Breaking**: `MergeOptions` is `#[non_exhaustive]`. It gains a field
  whenever the merge learns a new policy - 0.37.0 alone added two - and
  each addition was source-breaking for every downstream exhaustive
  literal. Construct by mutating `MergeOptions::default()`; future
  options then arrive without breakage.

## [0.39.1] - 2026-08-11

### Fixed

- DTED terrain lookups now compute the grid cell and intra-cell fraction
  in exact integer arithmetic. The 1-arc-second scaling is a roughly
  65-bit product, so the binary64 multiply rounded away the low fraction
  bits - up to 4096 ULP at representative CONUS coordinates - and, at a
  posting boundary, could round a coordinate strictly below a posting
  onto the exact integer, flipping the lookup into the next cell's
  stencil with fraction 0.0. The offset's integer significand is now
  multiplied by postings-per-degree before the power-of-two division,
  with Euclidean flooring for negative offsets and correctly rounded
  dyadic-to-binary64 conversion. All three lookup paths (bilinear DTED,
  bilinear mmap store, nearest-posting) share the one helper; the
  nearest-posting ties-to-even policy is unchanged, now computed on the
  exact remainder. Dyadic-exact coordinates are byte-identical before
  and after.

## [0.39.0] - 2026-08-10

### Added

- Attested opens for both mapped artifact readers:
  `MmapTerrain::from_path_attested` / `from_vec_attested` and
  `MmapPreciseEphemerisInterpolant::from_path_attested` /
  `from_vec_attested`, taking a caller-attested content checksum in place
  of the O(payload) hash pass the verified constructors perform. 0.38
  mapped the file but still hashed every payload byte at open (~90 s cold
  / ~47 s warm on a ~34 GB store, measured downstream); a caller who
  already holds a trustworthy measurement - fs-verity, a signed manifest,
  a content-addressed store - can now hand it over instead.

  The handle carries its digest provenance (`DigestProvenance::Verified`
  vs `Attested`) everywhere the digest appears, so an attested handle can
  never masquerade as a verified one. `checksum64()` on an attested
  handle returns the claim without hashing. `verify()` escalates to the
  full hash pass on demand and flips provenance on success. Everything
  O(header) and O(index) stays unconditional; the interpolant's attested
  open cross-checks the claim against the header's declared checksum in
  O(8) and fails closed with `AttestedChecksumMismatch` - a wrong digest
  for the file is caught without hashing a byte. The terrain header
  carries no file-level checksum, so its claim is recorded as-is and
  checked only by `verify()`.

## [0.38.0] - 2026-08-09

### Added

- `mmap` feature (off by default). With it enabled, `MmapTerrain::from_path`
  and `MmapPreciseEphemerisInterpolant::from_path` memory-map the file
  read-only and the reader owns the mapping, instead of reading the whole
  artifact into process memory. The entry point is unchanged, so every
  existing caller benefits without migrating to a new constructor.

  The copy avoided is the smaller half. A mapping is demand-paged, so a
  reader that queries a geographically local region faults in the pages
  covering those tiles and never touches the rest; construction parses only
  the header, datum tag, and index. That is the difference between opening a
  30+ GB terrain store and being unable to start. Measured on the committed
  fixture: a mapped open allocates ~1 KB regardless of artifact size, where
  the copying open allocates the artifact.

  Neither reader becomes self-referential and no `unsafe` appears at any
  interface boundary. Bytes live in a new `ArtifactBytes` enum
  (`Borrowed` / `Owned` / `Mapped`) and every lookup derives its span on
  demand. The interpolant's mapped parse uses offset-backed arrays rather
  than the borrowed `&[f64]` arrays its borrowed path uses, so the promotion
  to an owning reader is expressible in safe code.

- `MmapTerrain::is_memory_mapped` and
  `MmapPreciseEphemerisInterpolant::is_memory_mapped`, so a caller or a test
  can assert that a path open actually mapped rather than read. A change that
  quietly relocated the copy would otherwise be indistinguishable from a fix.

## [0.37.0] - 2026-08-09

### Added

- `check_continuity` attests that a precise-ephemeris sample series is
  physically continuous, or reports each violation with the epochs, the
  interval, and the magnitude that exceeded its bound. Two checks with
  different jobs: a speed gate whose bound is a true physical upper bound
  for the orbit class (`sqrt(mu/a_min) + omega_e*r_max`), so it cannot
  false-positive and catches gross corruption; and a hold-out
  interpolation residual evaluated through the product's own Lagrange
  substrate, which supplies the sensitivity. On a real GFZ ultra product
  earth-fixed chord speeds run 2757-3187 m/s against a ~6 km/s class
  bound, leaving hundreds of kilometres of displacement undetectable per
  epoch pair, so a speed gate alone cannot see a metre-scale splice; the
  residual check resolves a 5 m splice against a 1 m tolerance. Ordering
  is the library's responsibility - input is sorted internally, so a
  shuffled sequence and a sorted one produce identical reports - and
  after duplicate epochs are split out as their own defect class, a zero
  or negative interval is unrepresentable in the comparison path.
- `MergeOptions::provenance` records per-epoch merge provenance as the
  merge decides: which contributor supplied each accepted cell, where
  selection changed and why, and what each contributor covered.
  `Summary` mode is bounded by the number of selection changes; `Full`
  adds one entry per accepted cell. `MergeReport::provenance` is an
  `Option` so "not requested" stays distinguishable from "one
  contributor". `CellSelection` records a combined value as combined
  rather than nominating a supplier: under `Mean` or `Median` the written
  value is a combination of the members, so no single contributor
  supplied it.
- `MergeOptions::verify_continuity` runs the continuity check over the
  output product as a post-condition and attributes each violation to the
  contributors on both sides, distinguishing a splice across a
  contributor change from a discontinuity inside one contributor's arc.
  It reports without refusing: the merge still returns the product.

### Changed

- `MergeOptions` gains the `provenance` and `verify_continuity` fields.
  This is source-breaking for exhaustive struct literals; construction
  sites using `..MergeOptions::default()` are unaffected. Neither option
  changes the output product - the SP3 output is byte-identical whether
  or not they are enabled, pinned by test.

## [0.36.3] - 2026-08-04

### Fixed

- `parse_archive_listing` no longer rejects an AIUB whole-tree CSV listing
  over a path containing spaces. `;` is the field delimiter, so a space is
  legal path content, and the live 426k-row listing carries unrelated
  objects (conference PDFs, tarballs) with spaces in their names; one such
  row rejected the entire listing, so `publication_status` for every CODE
  line followed the redirect and then died at the parser. The four-field
  structure remains the malformed-row signal; closed dialect detection is
  unchanged. Found by downstream 0.36.1 verification; the recorded fixture
  now ends with the verbatim offending row, and the full live listing
  (425,132 objects) is the reproduction.

## [0.36.2] - 2026-08-04

### Changed

- Align the engine version with the 0.36.2 companion package update for
  anonymous FTP transport of the `wum_nrt` line.

## [0.36.1] - 2026-08-04

### Changed

- Align the engine version with the 0.36.1 companion package update that
  accepts the `WUM` publisher and `near_real_time` solution-class tokens in
  caller-built identities.

## [0.36.0] - 2026-08-04

### Added

- Added an opt-in cross-line candidate walk for CODE's predicted ionosphere:
  `predicted_ionex_line_candidates` enumerates the `P1` and `P2` artifacts for
  one map date (both lines publish the same official filename for a map date,
  but the two-day line is produced a day earlier, so `P2` is routinely
  published while `P1` is still absent when CODE runs behind). Candidates
  never substitute a neighboring date's map, each keeps its own exact
  identity and cache path, and `resolve_first_published` preserves the line
  actually served in provenance. Single-line requests keep their fail-closed
  behavior.
- Added a publication-status API: `parse_archive_listing` (Apache and XHTML
  autoindexes, AIUB's whole-tree CSV, FTP `LIST` output - each verified live
  on 2026-08-04 and recorded as fixtures), `newest_published_product`,
  `published_issue_age_minutes`, and the bounded `publication_listing_urls`
  (current week directory plus previous, or one whole-tree listing). The
  scoreboard's one-call `publication_status` query reports the newest
  published issue and its lag behind nominal without fetching product bytes,
  and reports a transport failure as `Unreachable` rather than answering
  from an older directory - "nothing published" and "archive did not answer"
  are distinct outcomes.
- Added Wuhan University's hourly MGEX near-real-time orbit line
  (`wum_nrt`, `WUM0MGXNRT`, 02D span at 05M over anonymous FTP), verified
  against the live archive: the series begins 2024-07-03 (GPS week 2321) and
  the previously published `WUM0MGXULA` hourly line ended around GPS week
  2230 with a publication gap between; pre-NRT dates are refused. The line
  is not projected onto CDDIS (no exact mapping is cataloged). `ArchiveProtocol`
  gains `Ftp`, `SolutionClass` gains `NearRealTime`, and `ProductPublisher`
  gains `Whu`.
- The IGS combined ultra (`IGS0OPSULT`) and the Wuhan NRT line participate
  in the multi-center SP3 merge-consensus path behind their catalog entries,
  with exact-validation agency pins (`IGS`, `WHU`) and a four-center
  merge-input identity test alongside ESA/GFZ.
- Documented the case for broadcast ephemerides as the acquisition
  resilience floor (`docs/broadcast-ephemeris-resilience-floor.md`), as a
  design issue without implementation.

## [0.35.1] - 2026-08-01

### Fixed

- The RTK double-difference row builder now rejects a rover position that
  overflows to infinity instead of panicking. The rover is formed as
  `base + baseline_m`, and the boundary check validated each operand
  separately, so two individually finite inputs near `f64::MAX` summed to an
  infinite position and tripped a debug assertion inside the internal `add3`
  primitive. The sum is now built with the checked helper and surfaces as a
  typed `InvalidInput { field: "rtk.rover_pos", kind: NonFinite }` through all
  three RTK paths. Physically realizable baselines are unaffected. Added the
  scheduled-fuzz crash artifact (run 30695232523) as a committed corpus seed.
- SP3 now rejects an epoch-record (`*`) seconds value its own field cannot
  re-emit. The writer renders the epoch instant through an `F11.8` field, so
  seconds carrying more precision silently shifted the epoch on re-encode
  (`0.0000009999` came back as `0.00000100`, moving the instant by ~0.1 ns).
  This completes the fixed-column re-emission rule already applied to record
  values and the header line-2 fields. Conforming products are unaffected:
  their epoch seconds already round-trip through the field exactly.
- The RTK row builder now validates a supplied receiver-antenna calibration.
  A non-finite `pco_neu_m` reached the PCO/NEU projection and tripped a debug
  assertion inside the vector primitives; it is now rejected by field as
  `InvalidInput { field: "rtk.receiver_antenna.{base,rover}.pco_neu_m" }`. An
  offset that is finite but large enough to overflow when its three basis
  components are summed is reported as `ReceiverAntenna(InvalidGeometry)` by
  the projection itself. Published antenna calibrations are unaffected: real
  PCOs are centimetre-scale.

### Testing

- `sp3_round_trip` now compares the product's public content - header, epoch
  instants, comments, and every epoch's satellite states - instead of asserting
  whole-struct equality against the pre-normalization product. `to_sp3_string`
  is a normalizing writer, and `Sp3` retains raw acquisition-validation
  provenance describing the *input* text, so `parse(write(x)) == x` was false by
  construction for malformed or sparse inputs and reported those as crashes.
  The content comparison still catches a writer that drops or mangles data.
- `fuzz_rtk` now exercises the receiver-antenna path. It previously passed
  `None` for the corrections at all three RTK entry points, so PCO/PCV
  projection was never fuzzed; the harness now supplies arbitrary base/rover
  calibrations on roughly half of inputs and keeps the `None` path covered.
- RINEX observation headers now reject a code list the fixed-column format
  cannot carry, instead of parsing into a product that cannot be serialized.
  Observation descriptors are `A3` fields in `SYS / # / OBS TYPES`,
  `# / TYPES OF OBSERV`, `SYS / SCALE FACTOR`, and `SYS / PHASE SHIFT`
  (RINEX 2.11 section 5.1, RINEX 3.05/4.02 section 5.1), and the
  `SYS / # / OBS TYPES` count is an `I3` field. A wider descriptor or count is
  now a typed `Error::Parse` at the record that carries it. Previously such a
  header re-emitted a record that overran its 60-column content area, was
  truncated, and re-parsed with fewer codes than its own count declared, so
  `repair -> to_rinex_string -> parse` failed on input the parser had accepted.
- Added the exact 632-byte scheduled-fuzz crash artifact (run 30197879510) as a
  core regression and a committed fuzz-corpus seed.
- A `SYS / PHASE SHIFT` correction far from unity is now written in exponent
  form. Rust's `Display` never switches to an exponent, so a value such as
  `1e-300` rendered as 302 columns of plain decimal: the record was truncated
  into the content area, the correction collapsed to zero, and the satellite
  list disappeared. Corrections that fit the record's `F8.5` field keep their
  existing plain-decimal spelling byte for byte.
- A `SYS / PHASE SHIFT` satellite list that cannot be re-emitted inside the
  60-column content area is now a typed `Error::Parse`. Single-digit PRNs are
  read from two-column tokens (`G1`) but written into `1X,A3` fields, so a
  readable record was not always a writable one.

- SP3 now rejects a value its own fixed-column field cannot re-emit unchanged.
  Record positions, velocities, clocks, and clock rates are `F14.6` fields, and
  the header line-2 (`##`) seconds-of-week, epoch interval, and MJD fraction are
  `F15.8`, `F14.8`, and 13-decimal fields (SP3-c section 3, SP3-d Hilla 2016).
  A value carrying more precision than its field expresses, or one too wide for
  its columns, is now a typed `Error::Parse`. Previously such a value fit the
  columns but not the format, so `parse -> to_sp3_string -> parse` silently
  changed it (`36.019431257` km came back as `36.019431`). Conforming files are
  unaffected: their values already round-trip through their own fields exactly.

### Documentation

- Pinned the SP3 serialization contract for unrepresentable satellites:
  `Sp3::skipped_records` counts entries the input text carried but the product
  cannot represent (an extended GLONASS slot such as `R28` beyond the engine's
  PRN cap). They are deliberately dropped rather than aborting the parse, so
  nothing of them reaches the writer and a re-encoded product always re-parses
  with no skips. The `sp3_round_trip` fuzz target asserted that the two counts
  matched, which no correct implementation can satisfy for such a file; it now
  asserts the re-encode reports zero skips - stricter, since the writer must
  never emit a record the parser cannot represent - while still comparing every
  other field. Added a core regression and two committed fuzz-corpus seeds from
  scheduled run 30262991024. No parser, writer, or numerical behavior changed.

### Compatibility

- Parser compatibility patch. Conforming RINEX 2/3/4 observation files are
  unaffected: their descriptors already fit the `A3` code fields and their
  per-system counts the `I3` field. No public API, numerical kernel, or output
  formatting changed.

## [0.35.0] - 2026-07-24

### Fixed

- Observation QC no longer panics when a successfully parsed RINEX OBS product
  carries `INTERVAL = 0`. RINEX 2.11 section 5.3 and RINEX 3.05/4.02 section
  6.5 permit zero, a blank field, or an omitted optional record when metadata is
  unknown. Blank `INTERVAL` fields are now parsed as absent; zero is retained
  as unavailable metadata and reported as informational `OBS-H19`.
- An unavailable source interval is never used as cadence. QC instead labels a
  cadence inferred from the actual epoch grid as `Inferred`, or reports
  `Unresolved` and skips interval-dependent gap calculations. Negative or
  caller-constructed non-finite source intervals produce error `OBS-H20`.
  Explicit zero, negative, or non-finite caller overrides continue to return
  `InvalidInterval`, and interval repair remains opt-in.
- Gap accounting now saturates instead of overflowing for an extremely small
  positive caller interval, ignores non-finite public-structure epoch deltas,
  and never rounds a sub-millisecond inferred interval down to zero.
- Added the exact 583-byte scheduled-fuzz crash artifact, its human-readable
  reduction, core and CLI regressions, and a committed fuzz-corpus seed. The
  scheduled workflow timeout is now 90 minutes: its 31 two-minute target
  budgets alone require 62 minutes before runner setup and compilation.

### Compatibility

- Parser and QC compatibility patch. `Finding` gains the additive,
  non-exhaustive `ObsIntervalUnavailable` and `ObsInvalidInterval` variants.
  Existing positive source intervals and explicit positive overrides behave as
  before. Solver, orbit, propagation, positioning, frame, timing, and other
  numerical kernels are unchanged.

## [0.34.0] - 2026-07-21

### Added

- Added `supported_samples`, a date- and issue-aware catalog query for the
  officially evidenced cadences of one product. The same gate now rejects a
  syntactically plausible but unpublished cadence before filename, URL,
  identity, or cache-key derivation.
- Added the product- and issue-aware `sp3_content_start_convention` catalog
  query and `Sp3ContentStartConvention`. The result states whether an exact
  SP3 product starts at its filename epoch or one day earlier and exposes the
  corresponding whole-second offset. Invalid issues and issues on product
  lines that do not publish them are rejected.

### Fixed

- Exact SP3 validation now recognizes the terminal record as a complete logical
  record: `EOF` in columns 1-3 followed only by ASCII-space padding, bounded by
  Sidereon's 80-column interoperability policy. This accepts both bare records
  and the padded records published by the audited ESA and GFZ product lines,
  with LF, CRLF, or no final line separator. The previous whole-line equality
  check falsely reported `MissingEof` for those valid public products.
- Malformed EOF-like records now report `MalformedEofRecord` rather than being
  misdiagnosed as absent. Missing markers, `EOFX`, tab padding, padding beyond
  the policy width, leading whitespace, lone-CR framing, premature markers, and
  nonblank data after a valid marker still fail closed. Empty and ASCII-space-
  only records after the marker remain an explicitly documented Sidereon
  tolerance.
- Exact requests derived from historical GFZ ultra-rapid identities now
  distinguish the epoch encoded by the official filename from the product's
  first content epoch. Products through 2022-09-06 require the archive-observed
  one-day offset; the non-monotonic 2022-09-07/08 transition is cataloged per
  issue, and products from 2022-09-09 remain aligned. Declared-start, line-2,
  first-epoch, cadence, grid, and span checks remain strict, and callers cannot
  override the cataloged offset.
- Ultra-rapid location candidates now contain only dated span/cadence variants
  evidenced for the exact center, date, and issue. This removes speculative
  cross-cadence and alternate-span URLs; the documented GFZ `0000` overlap on
  2021-05-15 remains. CODE's moving latest-product snapshot is excluded because
  it is not the dated one-day exact product. All caller-built product
  identities now require the cataloged span, not merely a
  syntactically valid span embedded in a matching filename.
- Hardened auxiliary gzip ingestion for the Rust Bias-SINEX/CODE DCB path
  loaders and the validation scoreboard. They now decode every RFC 1952 member,
  accept optional header fields up to the archive limit, validate FHCRC plus
  every member CRC32/ISIZE and trailer, and reject truncation or trailing data.
  Local loaders enforce explicit 64 MiB archive and 500 MiB product limits.
  Scoreboard downloads use one authoritative bounded GET: final 404/410 remains
  ordinary publication absence, while transport and 5xx retries start with a
  fresh process and buffer so partial attempts cannot contaminate a success.
  Its curl status is carried in a dedicated terminal frame, and publication
  absence is authorized only by curl's HTTP-failure exit plus 404/410; a
  truncated transfer whose partial body ends in those digits remains a
  transport failure.

### Compatibility

- Parser, catalog, and transport compatibility only. No orbit, propagation,
  merge, positioning, solver, frame, timing, or other numerical calculation
  changed.
  All language interfaces inherit the same core behavior; each interface
  carries its own exact-parser regression, and the acquisition-owning
  interfaces also test the complete acquisition path. The GFZ correction
  changes only which cataloged start instant exact validation requires.
- This is a minor release because the new catalog query and enum are public and
  because exact validation now applies newly cataloged historical GFZ
  semantics. `ultra_sp3_locations` can return fewer candidates because
  unsupported alternate spans/cadences and CODE's non-exact moving snapshot
  are no longer represented as dated products. Caller-built identities with a
  noncatalog span now fail validation. Existing SP3 parsing and all numerical
  APIs remain compatible.
- Gzip changes affect transport integrity and resource limits only; no product
  parser, orbit, positioning, merge, or other numerical calculation changed.

## [0.33.1] - 2026-07-20

### Fixed

- Included the repository MIT license, the intact IERS Conventions derived-work
  notice, and the applicable ERFA and RTKLIB notices in the crates.io source
  package. The tide source now points directly to the packaged IERS terms.
- Renamed the private Rust translations of the IERS/SOFA companion routines and
  added the license-required statement that the derived work is not distributed
  or endorsed by the IERS Conventions Center.

### Compatibility

- Packaging, licensing documentation, and private source identifiers only;
  public APIs and numerical behavior are unchanged from 0.33.0.

## [0.33.0] - 2026-07-20

### Added

- Added IGS combined final-SP3 catalog support with date-aware official names:
  legacy `igs<week><day>.sp3` identities from GPS week 0730 through 2237 and
  `IGS0OPSFIN_<epoch>_01D_15M_ORB.SP3` identities from week 2238 onward.
  Historical CDDIS locations use `.Z`; current CDDIS and direct-BKG locations
  use `.gz`.
- Added `product_solution_class` so callers can distinguish IGS final SP3 from
  IGS broadcast navigation without changing the legacy center-only query.
- Added `default_sample_for_date` for product lines whose published sampling
  interval changed over time. GFZ rapid SP3 resolves to `15M` through 2021 day
  137 and `05M` from day 138.
- Added verified series floors for ESA final SP3/clock, GFZ rapid SP3/clock,
  and IGS, CODE, ESA, and GFZ ultra-rapid SP3 products. Ultra issue lookback
  stops at the applicable floor instead of emitting a previous-day identity.
- Made omitted ultra-rapid SP3 cadence issue-aware. ESA uses `15M` through the
  2025-02-02 0600 issue and `05M` from 1200; GFZ uses `15M` through 2021-05-15
  and `05M` from 2021-05-16. Candidate order follows the issue-era default.
- Added `ExactSp3Request`, `parse_exact_sp3`, and `validate_exact_sp3`. Exact
  validation binds the line-1 start/count, line-2 GPS-week/seconds-of-week/MJD
  start metadata, mandatory header/EOF records, producing agency, complete
  per-epoch satellite record sequences, finite positive cadence, parsed regular
  epoch grid, requested cadence, requested span, and optional format revision.
  It accepts both the half-open and inclusive regular-grid representations of
  an exact span.

### Fixed

- RINEX observation repair now canonicalizes malformed non-ASCII and control
  characters before fixed-column header parsing while preserving byte offsets,
  so repaired output remains printable, parseable, and byte-idempotent.
- CODE rapid and final catalog entries now use AIUB's current HTTPS download
  service with product-specific routes for MGEX final SP3/clock, operational
  final IONEX, and rapid IONEX; the already-correct ultra-rapid SP3 route is
  preserved. Historical `cod` requests are rejected until their distinct
  short-name identities are modeled instead of being assigned current long
  filenames.
- Caller-built identities for unsupported center/product combinations now fail
  before URL derivation or acquisition.
- IGS combined final-SP3 requests now reject dates before the official start at
  GPS week 0730 (1994-01-02), and legacy CDDIS product paths zero-pad the GPS
  week directory to four digits.
- CDDIS location derivation rejects pre-week-2238 long-name SP3 and IONEX
  identities while retaining the verified IGS final short-name `.Z` series.
  It also refuses to substitute a different CDDIS product for ESA's exact
  `ESA0MGNFIN` final-SP3 identity.
- Corrected the current GFZ rapid-SP3 catalog default to `05M`. Date-derived
  requests preserve the historical `15M` default through 2021 day 137 and use
  the published `05M` convention from day 138, including current products.
- Exact-SP3 candidate selection now advances only after ordinary publication
  absence. Parse, digest, identity, cadence, grid, and span failures remain
  terminal and preserve the first integrity error rather than accepting a
  later candidate. Candidate product codes and SP3 producing-agency fields are
  bound to the selected public product family.
- SP3 serialization now pads the mandatory header comment section to four
  records without adding semantic comments. Exact validation also enforces the
  line-3 satellite count, per-epoch record order, and P/V pairing required for
  velocity products.

### Compatibility

- Existing IGS broadcast-navigation derivation and
  `AnalysisCenter::solution_class()` are unchanged. The product-aware query and
  exact-SP3 validator and date-aware default-sample query are additive;
  `ArchiveCompression::UnixCompress` adds a public enum variant, and the
  catalog and scoreboard errors add typed public variants. The legacy
  date-free `default_sample` now reports GFZ's current `05M` rapid-SP3 cadence;
  dated default derivation remains `15M` for historical products through 2021
  day 137. For issue-based products, the date-only default represents the 0000
  issue while product construction uses the actual issue. Invalid identities,
  pre-series dates, unsupported combinations, unmodeled historical CODE
  products, and integrity-invalid exact SP3 content now fail earlier.
  Serialized SP3 text with fewer than four semantic comments gains blank
  mandatory comment records; blank structural padding is no longer surfaced as
  semantic text in `Sp3::comments`.
  These public additions and stricter semantics require a minor `0.33.0`
  release rather than a patch.

## [0.32.0] - 2026-07-18

### Added

- Added deterministic `parse_navcen_at` and `merge_navcen_at` APIs for
  evaluating NAVCEN operational usability at an explicit UTC instant. Returned
  assessments preserve NANU type, subject, raw Outage Start text, the evaluation
  instant, and parsed/unparseable/not-applicable timing provenance.

### Fixed

- Active bounded forecast NANUs now affect the time-aware path only during
  their validated half-open UTC interval. Future forecasts no longer disable a
  satellite early, completed temporary outages no longer remain active, and an
  incomplete interval remains usable with explicit ambiguity provenance.

### Compatibility

- Existing `parse_navcen` and `merge_navcen` signatures and clock-free behavior
  are unchanged. Callers making operational decisions should migrate to the
  explicit-time APIs; see `NAVCEN_TIME_SEMANTICS.md`. The time-aware path also
  recognizes active `UNUSUFN` notices as immediately unusable; the legacy path's
  pre-existing omission of that code is intentionally preserved.

## [0.31.2] - 2026-07-16

### Fixed

- Included the public SP3 merge v1 golden fixture inside the published
  `sidereon-core` crate so its integration tests compile from an isolated
  crates.io source archive.

## [0.31.1] - 2026-07-16

### Fixed

- Canonical SP3 merge identities now normalize accepted negative-zero
  tolerances to positive zero, matching merge execution semantics.
- Merge execution and provenance identity validation now reject the same empty
  system filters and incomplete asserted frame-label sets.
- Added literal cross-interface v1 golden vectors covering the complete merge
  policy, canonical contributor ordering, precedence ordering, and malformed
  inputs.

## [0.31.0] - 2026-07-16

### Added

- Added `Sp3ArtifactIdentity` and `Sp3MergeInputIdentity`, a versioned,
  order-independent stable identity for the complete set of exact SP3
  artifacts and merge controls. The canonical identity binds requested and
  resolved product identities, distributor, product and archive digests and
  lengths, compression, and every merge option while excluding acquisition
  observations, URLs, credentials, and local paths. Mean/median contributor
  enumeration is canonicalized; precedence contributor order is bound as an
  effective policy control.
- Added exact-identity distribution-location derivation so alternate cataloged
  SP3 duration and sampling candidates retain their declared identity instead
  of being reconstructed as the catalog default.

### Compatibility

- This release is additive. Existing SP3 merge and product-location APIs retain
  their prior signatures; exact provenance identity construction is opt-in.

## [0.30.0] - 2026-07-16

### Added

- Added the schema-v3 exact-product cache protocol. Commit records bind the
  complete product identity, explicit distribution source, and SHA-256 digest
  and length of validated product, distributor archive, and provenance bytes.
- Added native Linux/macOS `ExactProductCache` transactions with bounded
  cross-process locking, cryptorandom immutable entries, synchronized files and
  directories, one atomic commit marker, unlocked-reader refresh retry, and
  lock-scoped abandoned-entry cleanup. The ergonomic `sidereon` crate re-exports
  the same API.
- Added `analysis_center` and `format_version` to `ProductIdentity`. Canonical
  identity bytes and portable keys now include every exact identity field.

### Compatibility

- This is a source-breaking identity-model correction: Rust struct literals
  must provide the two new fields. The minor version advances because
  `ProductIdentity` is externally constructible; `cargo-semver-checks` confirms
  a patch release would be incorrect.

### Fixed

- Prevented finite even-count robust-median inputs near `f64` limits from
  overflowing their central-pair addition to infinity.

## [0.29.2] - 2026-07-16

### Added

- Added `validate_exact_product_set`, a sans-IO completion gate for workflows
  that require several exact products. It rejects empty declarations,
  duplicate expected or available identities, missing identities, and
  undeclared identities before dependent processing begins.
- Exact-set comparison uses the complete distributor-independent identity, so
  same-filename products with different prediction tiers remain distinct.
  SP3 observed/predicted timing remains authoritative only through
  `Sp3::prediction_summary()` and its record-level flags.

## [0.29.1] - 2026-07-15

### Fixed

- CODE predicted IONEX direct locations now use AIUB's supported HTTPS
  download endpoint and the exact `CODE/IONO/P1/<year>` or
  `CODE/IONO/P2/<year>` directory selected by the requested prediction tier.
- The directory year is derived from the resolved product identity, including
  a P2 request whose one-day offset crosses into a new year. Exact filenames,
  prediction horizons, and distributor-independent cache identities are
  unchanged; no older date, alternate tier, or provider is substituted.

## [0.29.0] - 2026-07-15

### Added

- Added an exact public GNSS product identity model that keeps product family,
  publisher, solution class, campaign, issue, cadence, coverage date, official
  filename version, format, and prediction horizon separate from distribution.
- Added explicit direct-archive, NASA CDDIS/Earthdata, local-file, and in-memory
  distribution sources, including exact CDDIS SP3 and IONEX locations and
  deterministic source-specific cache paths.
- Added validated product requests and distribution locations so selecting a
  distributor cannot silently change the requested center, tier, issue,
  cadence, date, family, or official filename.

### Compatibility

- This release is additive. Existing product selection, URL generation, and
  cache behavior remain unchanged; the new exact-identity and distribution
  APIs are opt-in.

## [0.28.1] - 2026-07-15

### Fixed

- CODE ultra-rapid SP3 candidates now use AIUB's official HTTPS download
  endpoint while retaining the daily `0000` issue and the dated, alternate,
  and latest-alias filenames. The remaining AIUB-backed catalog entries were
  audited separately and remain unchanged because current and historical trees
  use mixed naming and availability conventions.
- The SP3 validation harness no longer treats access denial or transport
  failure as product absence. Candidate-URL 404/410 statuses are retained in
  reports, while transport failures preserve source, filename, URL, and the
  available HTTP status or network diagnostic.
- Sequential RTK solves with baseline process noise now enforce the exact
  symmetry of the information-form time update. The rank-3 correction is
  symmetric mathematically, but independently evaluated matrix triangles could
  accumulate phase-precision roundoff and destabilize long held-ambiguity arcs.

### Evaluation-bit stability

- Process-noise-enabled sequential RTK updates can move in their last bits when
  the two information-matrix triangles are averaged. The zero-process-noise
  path and public interfaces are unchanged.

## [0.28.0] - 2026-07-13

### Added

- Added deterministic contested-cell outlier rejection, per-cell precedence,
  mixed-cadence SP3 coverage merging, clock-outlier provenance, and an opt-in
  whole-satellite precedence mode.
- Added SP3 per-epoch observed/predicted metadata and the contiguous
  observed-through boundary derived from record flags.
- Added current and alternate ultra-rapid SP3 catalog locations for IGS, CODE,
  ESA, and GFZ.

## [0.27.1] - 2026-07-13

### Fixed

- `lambda_ils_search` now rejects ambiguity values outside the `i64` lattice
  domain before reduction and checks back-transformed candidates before integer
  conversion. Previously, an extreme finite input could saturate to
  `i64::MAX`, overflow canonical rescoring, and return `Ok` with non-finite
  scores and ratio.

### Evaluation-bit stability

- Calls whose ambiguity inputs and back-transformed candidates remain within
  the `i64` lattice domain retain the same LAMBDA arithmetic, candidate
  ordering, scores, and fix decisions. Inputs or internally produced candidates
  outside that domain now return the existing typed `InvalidInput` error.

## [0.27.0] - 2026-07-12

### Added

- `GeoidGrid::from_proj_egm96_gtx` loads the public PROJ EGM96 15-arcminute
  GTX grid. `GeoidGrid::undulation_proj_rad` reproduces PROJ 9.3.0's radian
  indexing and interpolation order with an explicit
  `ProjVgridshiftArithmetic` selection for contracted or separately rounded
  multiply-add evaluation. The new path is pinned against 13,051 public-grid
  reference points; invalid coordinates return typed errors.

### Evaluation-bit stability

- Existing geoid loaders and `GeoidGrid::undulation_rad` retain their previous
  evaluation bits. The new PROJ path has no implicit platform-dependent
  default: callers select fused or separately rounded arithmetic explicitly.

## [0.26.1]

### Security and availability

- RINEX observation parsing now rejects epoch record counts that exceed the
  format's three-character `I3` maximum of 999 before reserving record storage.
  A malformed RINEX 2 epoch could previously pass an effectively unbounded
  count to `Vec::with_capacity`, allowing memory exhaustion or a process abort
  instead of a parse error. `sidereon-core` releases 0.11.1 through 0.26.0,
  inclusive, are affected.

### Evaluation-bit stability

- Valid RINEX inputs retain identical parsed values and evaluation bits. Only
  malformed epochs with an over-width record count change behavior: they now
  return a deterministic parse error before allocation.

## [0.26.0]

### Breaking

- Removed the generic sequential-RTK innovation-screen API and its result
  fields: `InnovationScreenOpts`, `InnovationScreen`,
  `UpdateOpts::innovation_screen`, `EpochUpdate::innovation_screen`,
  `RtkArcEpochSolution::innovation_screen`,
  `ScreenKind::RtkSequentialInnovation`, and
  `ResidualNormRecipe::RtkInverseVarianceInnovation`. The removed mechanism
  divided residuals by measurement variance, omitted predicted-state
  covariance and shared-reference correlation during classification, and
  treated carrier-phase events as ordinary row outliers. Sequential RTK now
  consistently assimilates the complete correlated double-difference block;
  carrier anomalies remain handled by the causal slip/arc lifecycle.
- Removing those variants also compacts the enums' compiler-assigned numeric
  discriminants. Code that casts them to integers will observe
  `ResidualNormRecipe::RtkInverseSigmaResidual` changing from 1 to 0,
  `ResidualNormRecipe::PppInverseSigmaMagnitude` from 2 to 1, and
  `ScreenKind::PppFloatLeaveOneOut` from 3 to 2. These enums do not promise a
  stable numeric representation; 0.26.0 does not preserve unused discriminant
  holes.

### Fixed

- Ionospheric pierce-point evaluation now remains finite when floating-point
  rounding puts a valid near-polar latitude sine just outside `[-1, 1]`.
- The locked dependency graph now uses `crossbeam-epoch` 0.9.20, which fixes
  RUSTSEC-2026-0204.

### Evaluation-bit stability

- The near-polar TEC correction intentionally changes affected pierce-point
  results from non-finite latitude/longitude values to finite values. Existing
  in-range TEC evaluations require no golden re-pin, and the ordinary
  sequential-RTK path remains bit-identical to its former no-screen execution.

## [0.25.0]

### Added

- The `sidereon` facade root now exposes the CRINEX encoder convenience
  `encode_crinex`, matching the existing lower core module.
- The `sidereon` facade root now re-exports existing Sun/Moon azimuth/elevation
  helpers, geodetic/topocentric transform helpers, TLE look-angle and
  ground-track helpers, and Doppler shift helpers that were already available
  through lower core modules.

## [0.24.0]

### Changed

- ARAIM now returns an unavailable `AraimResult` with `available: false` when
  geometry cannot support the integrity budget, instead of returning
  `UnmonitorableFaultMass`.

## [0.23.0]

### Added

- RTCM 3 broadcast ephemeris decode/encode and solver conversion for Galileo
  1045/1046, BeiDou 1042, and QZSS 1044. Galileo 1046 is covered by a real HAS
  IDD capture propagated against a CNES/CLS ultra-rapid SP3 trim; BeiDou 1042,
  QZSS 1044, and Galileo F/NAV 1045 are covered by a real BKG BCEP capture
  propagated against matching CNES/CLS and QZSS ultra-rapid SP3 trims.
- Static PPP float and fixed solve configs now accept an optional
  `elevation_cutoff_deg`; when set, observations below the seed-position
  elevation cutoff are removed before ambiguity ids, residual rows, normal rows,
  and fixed ambiguity search are assembled. `None` preserves the existing
  observation set.
- optional tropospheric horizontal gradient estimation for static PPP (off by
  default).
- static multi-epoch positioning (`solve_static`) is now public, with
  covariance, leave-one-out redundancy diagnostics, and robust weighting.

- Static PPP float and fixed solutions add temporal-correlation covariance
  reporting: `temporal_position_covariance`,
  `temporal_position_covariance_scale_factor`, and `temporal_correlation`.

## [0.22.0]

### Added

- Static PPP float and fixed solutions expose posterior receiver-position
  covariance in ECEF and ENU coordinates through `PositionCovariance`, plus the
  raw posterior unit-variance factor and the applied covariance scale factor
  (which equals that factor). Every solver in the library now reports position
  covariance.
  The estimator pools lag-1 post-fit residual autocorrelation by satellite arc
  and observable, reports AR(1) effective sample count and decorrelation time,
  and keeps the existing posterior-scaled covariance fields unchanged.
- SP3 multi-center merge coordinate-label reconciliation: caller-asserted label
  equivalence and catalog Helmert reconciliation between known ITRF/IGS
  realizations, with merge-report audit fields for the selected method, affected
  records, published parameters, rates, provenance, and catalog direction.
  Strict label matching remains the default; unresolvable mismatches still fail.
- RTCM MSM stream-to-SPP conversion for live workflows: `RtcmSppEpochInputs` and
  `spp_inputs_from_rtcm_msm` assemble RTCM MSM observations into the same
  per-epoch solve input shape used by RINEX replay.
- Allocation-free warm hot path for high-rate serving:
  `emission_media_batch_at_j2000_s_into` writes the correction bundle into
  caller buffers, and `EmissionMediaReceiverContext` plus
  `emission_media_batch_at_j2000_s_with_receiver_context_into` cache the
  per-receiver setup so a staged, repeated single-call path allocates nothing.
  Results are bit-identical to the allocating form (gated across the fixture
  sweep). Staged precise-ephemeris interpolants gain `EphemerisSource` impls,
  with a bit-identity gate pinning the staged-interpolant SPP solve to the raw
  SP3 solve.

### Changed

- Static PPP eliminates per-epoch receiver clocks from the normal equations and
  back-substitutes them after solving the reduced static system, making
  day-length arcs tractable without changing the public clock output.
- Static PPP result covariance is multiplied by the posterior residual variance
  factor, with the unscaled formal covariance retained for callers.
- PPP GF/MW cycle-slip splitting confirms GF/MW-only events before creating new
  ambiguity states, while LLI and data-gap splits remain immediate.

### Breaking

- `FloatSolution` and `FixedSolution` in precise positioning gained required
  `position_covariance`, formal covariance, and posterior variance scale
  fields. Callers constructing these structs directly must populate them;
  callers only reading results are unaffected.

## [0.21.0]

### Added

- Loose GNSS/INS field-mode options: stationary ZUPT/ZARU pseudo-updates with
  a configurable accel and gyro magnitude window, wheeled-vehicle
  non-holonomic lateral and vertical velocity constraints, and
  per-fix-status GNSS covariance weighting for single, float, and fixed
  updates. The inertial filter config also accepts a fixed IMU-to-body
  direction-cosine matrix for callers that do not pre-rotate IMU samples.
- Standalone first-fix velocity matching helpers for GNSS outage spans,
  including `velocity_match_outage_to_state` for blending an outage segment to
  a caller-supplied post-update endpoint instead of only to the raw GNSS fix.
- RINEX-to-SPP assembly helpers that convert parsed observation epochs plus a
  broadcast or precise ephemeris context into per-epoch `SolveInputs`, with a
  serial batch solve convenience that preserves per-epoch solve errors.
- Static reference-station RINEX solve that composes code-DGNSS and carrier RTK
  modes, returning one station coordinate with covariance, fix status, and
  per-epoch diagnostics.

### Changed

- Fusion state checkpoints use codec version 4 and still read earlier v1-v3
  streams. Checkpoints now preserve the stationary-detector window plus the
  last stationary and non-holonomic pseudo-update epochs, so restored filters
  keep detector state and duplicate-update guards.
- `GnssFixMeasurement` now carries public `fix_status`; JSON
  `SerializableLooseMeasurement` defaults the field for older payloads.
- RTK `FloatBaselineSolution` and `FixedBaselineSolution` now expose
  `baseline_covariance_m2`; computing that covariance can surface
  `SingularGeometry` on degenerate final normal equations.
- Fusion RTS histories accept same-epoch predicted/updated checkpoints for
  measurement-only updates, synthesize an identity transition for those
  updates, and permit zero-duration smoothing transitions.
- Static reference-station selection now prefers fixed carrier RTK, then code
  DGNSS, then float carrier fallback; reports keep the fixed-solution
  measurement count, label fixed-mode failures correctly, carry typed
  per-mode errors, and format all-mode failures by mode instead of dumping
  debug structs.
- Code-DGNSS covariance now accounts for both rover and reference code noise,
  including the multi-epoch static reference-station path.
- Stationary ZUPT/ZARU and non-holonomic pseudo-updates no longer inherit GNSS
  IGG-III measurement reweighting or Yang prediction-adaptation settings.
- Tight-coupling range-rate gyro-bias rows now honor `imu_to_body_dcm` for
  non-identity IMU mounting.
- Real BKG/IGS-IP SSRA03IGS0 SSR integration fixture covering GPS, GLONASS,
  Galileo, and BeiDou RTCM SSR orbit, clock, and code-bias decode. The test
  validates IODE-matched GPS SSR-corrected broadcast satellite positions
  against the IGS ultra-rapid SP3 with a non-vacuous broadcast-only error
  margin.

## [0.20.0]

### Added

- RINEX RTK arc builders as library API: rover and base observations plus
  ephemeris and base coordinates in, double-differenced carrier-phase arcs
  built by the library, static float and wide-lane fixed baselines out with
  fix status. On the real WTZR/WTZZ station pair the fixed
  baseline lands within 2.8 mm of the published ITRF antenna-reference-point
  baseline (float: 8.3 mm).

- SSR and Galileo HAS corrections now drive the PPP solve: an SSR-corrected
  ephemeris provider applies orbit and clock corrections over broadcast
  ephemeris with strict IODE matching, update-interval staleness handling, and
  explicit antenna-phase-center versus center-of-mass reference handling; RTCM
  SSR code and phase biases for GPS and Galileo decode into the correction
  store and apply in the PPP measurement model. On the end-to-end fixture the
  SSR-corrected solve closes an 11.6 m broadcast-only error to below 0.1 mm
  against the SP3-backed reference.

## [0.19.0]

### Changed

- The fusion smoother's transition-combination step uses a specialized square
  matrix product, making fixed-interval smoothing tractable over histories
  recorded at inertial sample rates (found during the deep-urban field
  rematch).
- Correction to an earlier draft of this entry: a one-ULP evaluation shift on
  Earth-orientation-chain paths appeared mid-cycle from the tide-force wiring
  and was reversed by the station-displacement refactor before release. Net
  evaluation bits for these surfaces are UNCHANGED relative to 0.18.0.

### Added

- Station displacement corrections now have a public `tides` entry that accepts
  ITRF/ECEF or WGS84 geodetic station positions, UTC epochs, per-epoch IERS
  polar motion, and optional caller-supplied BLQ ocean-loading coefficients.
  The scalar and batch APIs return component-resolved ITRF/ECEF displacements
  for solid Earth tide, pole tide, and ocean tidal loading. BLQ parsing supports
  standard Bos-Scherneck/HARDISP six-row station blocks and reports typed errors
  for unsupported constituents.
- Solid Earth tide and solid Earth pole tide propagation forces. The solid
  Earth tide force ships the IERS 2010 Chapter 6 Step 1 frequency-independent
  anelastic Love-number `Cnm`/`Snm` corrections from Sun and Moon positions,
  including degree 3 terms and degree 4 `k+` terms from degree-2 tides. Step 2
  frequency-dependent constituent corrections are documented as a follow-up.
  The pole tide force uses polar-motion samples from a series-backed
  body-fixed provider and the IERS 2010 mean pole model, and both forces are
  opt-in builder components.

## [0.18.0]

### Added

- Loose GNSS updates can opt into IGG-III measurement variance inflation and a
  Yang two-segment prediction adaptive factor. The prediction factor is gated
  by a Jiang-Zhang Mahalanobis measurement-outlier check so measurement faults
  use measurement reweighting rather than innovation-driven covariance scaling.
- Fusion RTS fixed-interval smoothing over recorded error-state histories,
  with recorded forward-pass transitions, predicted and updated checkpoints,
  smoothed covariances, and loose/tight measurement-agnostic entry points.
- Simulator-backed field-behavior pins for loose fusion smoothing, outage
  coast, and low-satellite tight consistency.

## [0.17.0]

### Fixed

- Tight GNSS C1C and carrier-phase code-row prediction now uses the same
  measured-pseudorange transmit-time model as SPP, removing centimetre-level
  frozen-state residual differences from the prior observable transmit-time
  approximation.
- Sample-backed SP3 interpolation now reconstructs the whole-second node axis
  from the split epoch before reducing it to continuous J2000 seconds, with
  only an epoch-ULP bound for accepting whole-second candidates. An earlier
  attempt used an absolute snap that did not fire for real converted epochs,
  which land one `f64` ULP below affected record seconds; the record-epoch
  oracle now runs a conversion-path fixture on both construction paths.

### Changed

- IONEX slant-delay evaluation now reports out-of-coverage epochs and
  pierce-point latitude or longitude as typed errors by default instead of a
  silent hold. Callers can opt into the legacy hold behavior with
  `IonexCoveragePolicy::Hold`, which returns an explicit status marker, and the
  new batch result helper reports coverage per element.

## [0.16.1]

### Fixed

- SP3 interpolation on the parsed-product path now uses an exact parsed
  J2000-second epoch axis for record nodes, preventing one-second node bucketing
  errors at affected 45-minute cadence boundaries. Record-epoch positions and
  clocks are gated directly against public SP3 text records, including the
  cached batch path. (A clock quantization initially reported alongside this
  was traced to the reporting consumer's own time conversion, not to this
  library; the record-epoch clock oracle it prompted remains, at 5e-13 s
  against the file text.)

## [0.11.1]

### Added

- GNSS observation QC now computes teqc-style multipath (MP1/MP2 RMS) per
  satellite and per constellation with per-arc moving-average bias removal,
  matching teqc `+qc` to sub-micrometer on a real captured stream; a
  receiver clock-jump detector; and an aggregate per-constellation cycle-slip
  tally over the existing dual-frequency slip detector.
- QC report renderers: a fixed-width teqc-style text summary, an HTML summary,
  and JSON serialization of the full `ObservationQcReport`.
- RINEX 2.x observation-file ingest into the shared canonical observation IR,
  so RINEX 2 and CRINEX 1.0 archives parse and flow through QC and lint
  unchanged.
- Fuzz targets for the space-weather CSV/txt parser, the RINEX QC repair
  round-trip, and the EGM96 DTED grid parser.

### Changed

- The QC interfaces consistently expose multipath, clock jumps, cycle-slip
  tallies and report renderers.

## [0.11.0]

### Added

- Core 6x6 orbit covariance transport with frame-labeled nodes,
  RTN acceleration process noise, caller-supplied transport segments,
  PSD-safe Log-Cholesky interpolation, covariance unit conversion helpers, and
  TCA Pc integration for propagated covariances.
- Space-weather ingestion: CSSI space-weather CSV and txt parsing with a
  time-indexed table, NRLMSISE-00 selection conventions (previous-day F10.7,
  81-day centered average, daily and 3-hourly Ap), format-faithful
  serializers, a CelesTrak data-catalog entry, and a `SpaceWeatherSource`
  hook feeding atmospheric drag and orbital-decay estimation.
- GNSS observation quality control: per-satellite and per-signal completeness,
  gap, and signal-strength summaries over RINEX observation data, plus a RINEX
  lint and repair pass with typed finding codes, cross-checked against an
  independent extraction oracle on real IGS stations. (Multipath, cycle-slip,
  and clock-jump metrics land in 0.11.1.)
- RTCM MSM carrier-phase lock-time indicator to RINEX loss-of-lock indicator
  derivation: DF402 and DF407 lock-time bucket tables, conservative
  decrease detection with same-bucket ambiguity handling, half-cycle ambiguity
  mapping, and a per-signal lock-time tracker, cross-checked against an
  independent RTKLIB convbin decode of a real MSM stream. Adds RTCM stream
  decode diagnostics and typed truncation classification.
- NTRIP sans-IO protocol: a caster handshake and streaming state machine
  (request builder, response classification, chunked and sourcetable decoding,
  GGA position feed policy) with no transport in the core.
- NMEA 0183 support: a forgiving sentence parser, an epoch accumulator, and a
  GGA writer over a format-agnostic representation.
- CNAV and RINEX-4 broadcast evaluation: CNAV and CNAV2 clock and orbit
  parameters, user range accuracy and inter-signal correction accessors,
  mixed broadcast-store selection, and a lenient navigation parse that reports
  skipped blocks.
- TLE mean-element fitting: fit SGP4 elements to a span of states on the
  shared trust-region least-squares engine, with observability diagnostics,
  epoch selection, and observation weighting. NDM epochs gain femtosecond
  precision through a single shared parser.
- Geoid undulation evaluation matching PROJ on the EGM96 15-arcminute grid:
  node-registered bilinear interpolation with antimeridian and pole handling,
  batch lookup, and orthometric to ellipsoidal height conversion, pinned to
  PROJ-computed reference values.

### Changed

- `Covariance6Error` now includes interpolation-specific
  `NotFactorizable` and `InvalidInterpolationParameter` variants, and
  propagated-covariance TCA option structs now carry `process_noise`.
  Exhaustive matches and struct literals may need source updates.
- The interfaces expose the same 0.11.0 capabilities.

## [0.10.1]

### Fixed

- DTED ten-degree block directories now follow the layout production stores
  use: the hemisphere letter comes from the tile index and the magnitude is the
  truncated absolute value, so `n36_w107` buckets under `n30_w100/`,
  `n32_w118` under `n30_w110/`, and `s01_w001` under `s00_w000/` (with `n00`
  and `s00` kept distinct). The previous flooring convention mis-bucketed
  every western and southern index that was not an exact multiple of ten,
  making caches invisible to existing tile stores. Tile naming itself is
  unchanged. A cache directory populated by 0.10.0 can be migrated by moving
  the affected tiles into the corrected block directories, or simply
  regenerated. The derivation is validated against an observed 888-tile
  listing captured from a production-style store.
- `PreciseEphemerisSamples::from_samples` now rejects a sample epoch whose
  derived J2000 seconds is not finite and a finite clock offset that overflows
  to a non-finite value in native microseconds, instead of poisoning the
  interpolation node axis or emitting non-finite clock values downstream.

## [0.10.0]

### Added

- Astrodynamics coverage for anomaly conversions, analytic Kepler propagation,
  equinoctial and modified-equinoctial elements, solar beta angle,
  RIC/RTN/LVLH relative frames, Clohessy-Wiltshire motion, angular separation,
  position angle, general body observation, almanac events, atmospheric drag
  force, orbital decay, source-agnostic ephemeris grid sampling, and
  terrain/DTED lookup.
- GNSS DCB/OSB bias ingestion, SBAS augmentation with decode and corrected SPP,
  SSR/HAS real-time corrections, and robust SPP with a fault
  detection/exclusion driver.
- Cache-first data acquisition support for SP3, IONEX, CLK, NAV, and SRTM
  terrain to DTED products, using a single sans-IO core catalog and bit-exact
  hgt to DTED conversion.

### Changed

- The interfaces expose the same 0.10.0 capabilities.
- GNSS constellation labels now use conventional styling: GPS, GLONASS, Galileo,
  BeiDou, QZSS, NavIC, and SBAS.

## [0.1.0]

Initial release.

- SGP4/SDP4 propagation (Vallado port), TLE and OMM (KVN/XML/JSON) parsing.
- Coordinate and time transforms (TEME/GCRS/ITRS/geodetic/topocentric, leap
  seconds, UT1), Sun/Moon ephemeris, solid-earth tides.
- RINEX navigation/observation/clock and CRINEX parsing, SP3 load and merge,
  ANTEX antenna corrections, broadcast and precise ephemeris evaluation.
- GNSS positioning: SPP (with robust estimation), RTK (LAMBDA ambiguity
  resolution, dual-frequency, multi-GNSS), and static PPP.
- Carrier-phase combinations and cycle-slip detection, DOP, visibility and
  pass prediction, velocity/Doppler, and observation quality weighting.
- Conjunction assessment and collision probability.
