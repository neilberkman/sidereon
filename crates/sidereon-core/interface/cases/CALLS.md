# The calls of the shared cases

Every case in this folder names one of the calls below. A package has one adapter for each call, written with its public
interface only. The adapter reads `input` and `options`, makes the call and returns the results under the names given here.

## Reading a case

- **Numbers** are JSON decimals. A string `"f64:<16 hex digits>"` is a 64-bit float given by its bits (most significant digit
  first); inputs may use it for NaN, infinities, negative zero and neighboring values. Every expected 64-bit float has this form and is
  compared bit for bit. A list of numbers is an array of them, a matrix an array of rows.
- **Times** are `{"scale": "GPST", "civil": [year, month, day, hour, minute], "second": s}` or `{"scale": "UTC", "unix_us": n}`, whole
  microseconds since 1970-01-01. The scales are `UTC`, `TAI`, `TT`, `TCG`, `TDB`, `TCB`, `GPST`, `GST`, `BDT`, `GLONASST` and `QZSST`.
- **Files** are `{"file": "files/<name>"}`, relative to the folder that holds `cases` and `files`, or `{"text": "<content>"}`.
- **Satellites** are written as in RINEX: `G05`, `E11`, `C06`, `R01`. Systems are their letters: `G`, `R`, `E`, `C`, `J`, `I`, `S`.
- An option that a case does not state is not stated in the call of the package either: the default of the package has to be that of the
  engine. Where a default is given below, it describes what the engine does.
- An input is required unless it is marked "optional". A case that leaves out a required input expects `invalid_input` with the name of the
  input as `field`. A package whose compiler requires the argument, or whose C structure always has the member, refuses it in the
  adapter before the call; a package that could be called without it makes the call without it.
- A result is `null` when there is none.
- A case may expect only some of the results of its call.

## Kinds of refusal

| Kind | Meaning |
|---|---|
| `invalid_input` | An argument or option is missing, out of range, not finite or contradicts another one |
| `unsupported` | The input is valid, but outside what the function covers, for example a time outside the Earth rotation table |
| `parse` | A text or file does not follow its format |
| `no_solution` | The estimate does not exist: too few or badly placed satellites, no convergence, a limit is exceeded |
| `not_found` | The product holds no value for the satellite, epoch or observable |
| `propagation` | An orbit model fails: decay, elements outside the range of the model, too many steps |

`field` is compared when a case states it. It has the name used below.

## Positioning

The solves return the same **solution results**:

| Result | Unit | |
|---|---|---|
| `position_m` | m | Earth-fixed x, y, z |
| `clock_s` | s | receiver clock offset |
| `latitude_longitude_rad` | rad | geodetic latitude and longitude on WGS84 |
| `height_m` | m | ellipsoidal height |
| `used_satellites`, `rejected_satellites` | | in the order of the solution |
| `residuals_m` | m | in the order of `used_satellites` |
| `residual_rms_m` | m | |
| `gdop`, `pdop` | | |
| `converged`, `ionosphere_applied`, `troposphere_applied` | | booleans |
| `redundancy` | | integer |

and take these **solution options**:

| Option | |
|---|---|
| `ionosphere`, `troposphere` | corrections; for the calls that read RINEX observations each is on unless stated otherwise, and stating one leaves the other at its default; for `spp.solve_rows` and `fde.solve_rows` every case states both |
| `weather` | object with `pressure_hpa`, `temperature_k`, `relative_humidity` (0 to 1), all three required; standard atmosphere when absent |
| `troposphere_model` | `saastamoinen_niell` (default) or `rtklib` |
| `robust` | object with any of `huber_k`, `scale_floor_m`, `max_outer`, `outer_tol_m`; switches robust weighting on, off when absent |
| `initial_position_m` | start of the solve, with a clock offset of zero |
| `max_pdop`, `max_gdop` | limits the solution has to keep |

### spp.solve_rinex
Position at one epoch of a RINEX observation file over broadcast ephemerides.
Input: `observations` (file), `navigation` (file), `epoch_index` (from 0). Without `initial_position_m` the solve starts at the
APPROX POSITION XYZ of the file. Options: the solution options, `satellites` (list, only these are used) and `galileo_ionosphere`
(`gps_klobuchar`, the default, or `nequick_g`). Results: the solution results. `not_found`: the file has no such epoch.

### spp.solve_assembled
The same in two steps: assemble the inputs of the epoch from the files, then solve these inputs as the package returns them.
Input, options and results as for `spp.solve_rinex`; the results have the same bits.

### spp.solve_rows
Position from pseudoranges over broadcast ephemerides.
Input: `navigation` (file), `time` (receive time, GPST), `observations`: list of `{"satellite", "pseudorange_m"}`.
Options: the solution options; `klobuchar` and `beidou_klobuchar`, objects with `alpha` and `beta` of four numbers each;
`galileo_nequick`, the three coefficients; `glonass_channels`, list of `{"slot", "channel"}`. Without `initial_position_m` the solve starts
at the center of the Earth. The second of the day and the fractional day of the year follow from `time`. Results: the solution results.

### fde.solve_rows
`spp.solve_rows` with fault detection and exclusion. Further options: `p_fa`, `max_exclusions` (default 1), `max_exclusion_rms_m`.
Further results: `excluded_satellites`, `fault_detected` (test of the accepted solution).

### velocity.solve_doppler
Receiver velocity from the Doppler shifts of one epoch over broadcast ephemerides.
Input: `navigation` (file), `time` (GPST), `receiver_position_m`, `observations`: list of `{"satellite", "doppler_hz", "carrier_hz"}` and
optional `satellite_clock_drift_s_s` (default 0). The carrier is required for every row. Options: `light_time`, `sagnac` (both on).
Results: `velocity_m_s` (Earth-fixed), `speed_m_s`, `clock_drift_s_s`, `used_satellites`, `residuals_m_s` in the same order.

### velocity.doppler_to_range_rate
Input: `doppler_hz`, `carrier_hz`. Result: `range_rate_m_s`, positive when the range grows.

### raim.check
Chi-square test of the residuals of a solution.
Input: `satellites`, `residuals_m`, optional `variances_m2`. Options: `p_fa` (default 0.001), `weights` (`solution`, the default, which
requires the variances, or `unit`), `system_count` (number of receiver clocks; default: from the satellites).
Results: `fault_detected`, `test_statistic`, `threshold`, `degrees_of_freedom`, `testable`, `worst_satellite`.

### raim.chi2_inv
Input: `probability`, `degrees_of_freedom`. Result: `quantile` of the chi-square distribution.

## Precise orbits

### sp3.read
Input: `product` (file). Results: `epoch_count`, `satellites` (with a position at any epoch, sorted), `time_scale`, `coordinate_system`,
`agency`, `epoch_interval_s` (header), `skipped_records`.

### sp3.position
Interpolated state. Input: `product` (file), `satellite`, `time`. Results: `position_m`, `clock_s`.

### sp3.merge
Input: `products` (list of files, in order of precedence), optional `sample` with `satellite` and `epoch_index`.
Options: `position_tolerance_m`, `clock_tolerance_s`, `min_agree`, `clock_min_common`, `combine` (`mean`, the default, `median` or
`precedence`), `precedence_scope` (`cell` or `satellite_arc`), `outlier_reject` (object with `position_tolerance_m` and `clock_tolerance_s`,
both required), `target_epoch_interval_s`, `systems` (list of letters; absent: every system; an empty list is refused).
Results: `epoch_count`, `satellites`, the number of report entries `single_source_count`, `quarantined_count`, `position_outlier_count`
and `clock_outlier_count`, and, with a sample, `position_m` and `clock_s` of that record of the resulting product.

## Broadcast ephemerides

### broadcast.read
Input: `navigation` (file). Results: `record_count` (records with Kepler elements), `glonass_record_count`, `leap_seconds`,
`gps_klobuchar` and `beidou_klobuchar` (objects with `alpha` and `beta`), `galileo_nequick` (three coefficients), `glonass_channels` (list of
`{"slot", "channel"}`, by slot).

### broadcast.position
Input: `navigation` (file), `satellite`, `time` (GPST). Results: `position_m` (Earth-fixed at that time), `clock_s` (with the relativistic
term, without group delay).

## Biases

The lookups take `time` as an object with `civil` and `second` but **without a scale**. The option `time_scale` states the scale; without it
the time is on the scale of the product. A stated scale other than that of the product is refused.

### bias.code_osb
Observable-specific code bias from a Bias-SINEX file. Input: `product` (file), `satellite`, `observable` (`C1C`), `time`.
Option: `time_scale`. Result: `bias_s`.

### bias.code_dcb
Differential code bias from a monthly CODE file. Input: `product` (file); `pair` (the two names the file is read as,
for example `P1` and `C1`), `year` and `month`, all three required and passed to the reader, which reads the file in GPS time; `satellite`,
`observables` (the two RINEX codes asked for) and `time`. Option: `time_scale`. Results: `bias_s` (first minus second of `observables`),
`record_count`.

## Ionosphere

Input of both calls: `latitude_deg`, `longitude_deg` of the receiver, `azimuth_deg`, `elevation_deg` of the satellite, `frequency_hz`. Result:
`delay_m`. A package whose function takes radians multiplies the degrees by the 64-bit value of pi / 180.

### ionosphere.klobuchar_delay
Further input: `alpha`, `beta` (four numbers each), `gps_seconds` (GPS time in seconds, of the day or of the week).

### ionosphere.galileo_nequick_delay
The compact Galileo model for a receiver at height 0. Further input: `coefficients` (the three of the navigation message) and `time`. The scale
of `time` is required. The model takes the second of the day and the day of the year in that scale, without a conversion, so 09:00 gives the
same delay in `GST` and in `UTC`, although these are two instants 18 s apart.

## SGP4 and passes

`tle` is a list of the two lines. Option `mode` of the calls with a TLE: `improved` (default) or `afspc`. A `station` is an object with
`latitude_deg`, `longitude_deg` and `altitude_m`, all required.

### sgp4.propagate
Input: `tle`, `time` (UTC). Results: `position_km`, `velocity_km_s` in TEME.

### sgp4.propagate_minutes
Input: `tle`, `minutes_since_epoch`. Results as before.

### passes.look_angle
Input: `tle`, `station`, `time` (UTC). Results: `azimuth_deg`, `elevation_deg`, `range_km`.

### passes.find
Input: `tle`, `station`, `start`, `end` (UTC). Options: `elevation_mask_deg` (default 0), `step_s`, `time_tolerance_s`.
Results: `count` and the lists `rise_unix_us`, `culmination_unix_us`, `set_unix_us`, `max_elevation_deg`. Times are rounded to whole
microseconds from the exact passes.

### passes.find_elements
The same for an element set without a TLE. Input: `elements`, an object with `epoch` (UTC), `bstar`, `eccentricity`, `inclination_deg`,
`right_ascension_deg`, `argument_of_perigee_deg`, `mean_anomaly_deg`, `mean_motion_rev_per_day`, all required, and `station`, `start`, `end`.

## Numerical propagation

Times are seconds since J2000 (2000-01-01 12:00) in TDB. The frame is inertial. Input of both calls: `epoch_tdb_j2000_s` (required, it has
no default), `position_km`, `velocity_km_s`, `times_tdb_j2000_s` (list). Options: `force_model` (`two_body`, the default, or `two_body_j2`) and
`mu_km3_s2`. The integrator and its tolerances are the defaults.

### propagation.state
Results: `positions_km`, `velocities_km_s`, one row for each time.

### propagation.covariance
Further input: `covariance` (6 by 6, km and km/s), `covariance_frame` (`inertial` or `rtn`). Options: `process_noise_km2_s3`, an object with
`radial`, `transverse` and `normal`, all three required; `output_frame` (default `inertial`). Results: `last_covariance`, `last_position_km`.
