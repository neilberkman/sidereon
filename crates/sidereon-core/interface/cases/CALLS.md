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
| `ionosphere_models` | | object: for the letter of each used system the model that corrected it: `gps_klobuchar`, `beidou_klobuchar`, `nequick_g`, `qzss_wide_area_klobuchar`, `qzss_japan_area_klobuchar`, `navic_klobuchar`, `sbas_grid`; empty without the ionosphere |

and take these **solution options**:

| Option | |
|---|---|
| `ionosphere`, `troposphere` | corrections; each is on unless stated otherwise, for files and for rows, and stating one leaves the other at its default |
| `weather` | object with `pressure_hpa`, `temperature_k`, `relative_humidity` (0 to 1), all three required; standard atmosphere when absent |
| `troposphere_model` | `saastamoinen_niell` (default) or `rtklib` |
| `robust` | object with any of `huber_k`, `scale_floor_m`, `max_outer`, `outer_tol_m`; switches robust weighting on, off when absent |
| `initial_position_m` | start of the solve, with a clock offset of zero |
| `max_pdop`, `max_gdop` | limits the solution has to keep |

### spp.solve_rinex
Position at one epoch of a RINEX observation file over broadcast ephemerides.
Input: `observations` (file), `navigation` (file), `epoch_index` (from 0). Without `initial_position_m` the solve starts at the
APPROX POSITION XYZ of the file. Options: the solution options, `satellites` (list, only these are used) and `galileo_ionosphere`
(`gps_klobuchar` or `nequick_g`; without it Galileo takes NeQuick-G where the navigation file has coefficients, and otherwise the GPS
set). Results: the solution results. `not_found`: the file has no such epoch.

### spp.solve_assembled
The same in two steps: assemble the inputs of the epoch from the files, then solve these inputs as the package returns them.
Input, options and results as for `spp.solve_rinex`; the results have the same bits.

### spp.solve_rows
Position from pseudoranges over broadcast ephemerides.
Input: `navigation` (file), `time` (receive time, GPST), `observations`: list of `{"satellite", "pseudorange_m"}`.
Options: the solution options; `klobuchar` and `beidou_klobuchar`, objects with `alpha` and `beta` of four numbers each;
without `klobuchar` the solve takes the GPS set of the navigation file, and is refused (field `klobuchar`) when it needs one and the file
has none; without `beidou_klobuchar` the BeiDou satellites take the set of the navigation file, and that of GPS when the file has none;
`galileo_nequick`, the three coefficients, by default those of the navigation file, and `galileo_ionosphere` (`gps_klobuchar`: the GPS set for
Galileo); `glonass_channels`, list of `{"slot", "channel"}`. Without `initial_position_m` the solve starts
at the center of the Earth. The second of the day and the fractional day of the year follow from `time`. Results: the solution results.

### static.solve
One position from several epochs of a receiver at rest, with a clock for each epoch.
Input: `navigation` (file), `epochs`: list of `{"time", "observations"}` as for `spp.solve_rows`. Options: as for `spp.solve_rows`, without the
limits. Results: `position_m`, `clocks_s` (one for each epoch), `used_satellites` (one list for each epoch).

### dop.from_line_of_sight
Input: `lines_of_sight` (list of Earth-fixed unit vectors from the receiver to the satellites), `weights` (one for each), `latitude_deg` and
`longitude_deg` of the receiver, whose height is 0. All satellites share one clock. Results: `gdop`, `pdop`, `hdop`, `vdop`, `tdop`.

### rinex_obs.pseudoranges
Pseudoranges of one epoch with the default signal of each system. Input: `observations` (file), `epoch_index` (from 0).
Option: `signals`, an object with a list of codes in order of preference for the letter of a system; the other systems keep their default.
A list without a code, a code twice and what is no pseudorange code of the system are refused (field `signals`).
Results: `satellites`, `pseudoranges_m` in the same order. `not_found`: the file has no such epoch.

### combinations.ionosphere_free
Input: `observation_1_m`, `observation_2_m`, `frequency_1_hz`, `frequency_2_hz`. Result: `combined_m`.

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
requires the variances, or `unit`), `satellite_weights` (object with a weight for each satellite; one that lacks a used satellite is refused,
field `weights`), `system_count` (number of receiver clocks; default: from the satellites).
Results: `fault_detected`, `test_statistic`, `threshold`, `degrees_of_freedom`, `testable`, `worst_satellite`.

### raim.chi2_inv
Input: `probability`, `degrees_of_freedom`. Result: `quantile` of the chi-square distribution.

### quality.check_solution
The limits of a finished solution, from its values.
Input: `position_m`, `residuals_m`, optional `pdop` and `gdop` (that of a single clock). Without `pdop` the solution has no dilution of precision.
Options: `max_pdop`, `max_gdop`. Result: `accepted`, always `true`; a solution outside the limits is `no_solution`.

## Precise orbits

### sp3.read
Input: `product` (file). Results: `epoch_count`, `satellites` (with a position at any epoch, sorted), `time_scale`, `coordinate_system`,
`agency`, `epoch_interval_s` (header), `skipped_records`.

### sp3.position
Interpolated state. Input: `product` (file), `satellite`, `time`. Results: `position_m`, `clock_s`.

### sp3.merge
Input: `products` (list of files, in order of precedence), optional `sample` with `satellite` and `epoch_index`.
Options: `position_tolerance_m`, `clock_tolerance_s`, `min_agree`, `clock_min_common`, `combine` (`mean`, the default, `median` or
`precedence`), `precedence_scope` (`cell`, or `satellite_arc` only with `precedence`), `outlier_reject` (object with `position_tolerance_m` and `clock_tolerance_s`,
both required, only with `precedence`), `target_epoch_interval_s`, `systems` (list of letters; absent: every system; an empty list is refused).
Results: `epoch_count`, `satellites`, the number of report entries `single_source_count`, `quarantined_count`, `position_outlier_count`
and `clock_outlier_count`, and, with a sample, `position_m` and `clock_s` of that record of the resulting product. `not_found`:
the resulting product has no such record.

### rinex_clock.value
Clock offset from a RINEX clock file. Input: `product` (file), `satellite`, `time`. Result: `clock_s`. `not_found`: no value at this time.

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

### bias.phase_osb
Observable-specific phase bias from a Bias-SINEX file. Input: `product` (file), `satellite`, `observable` (`L1C`), `time`, optional
`carrier_hz`, with which a bias in nanoseconds becomes cycles. Option: `time_scale`. Result: `bias_cycles`.

## Ionosphere and troposphere

Input of the calls for the ionosphere: `latitude_deg`, `longitude_deg` of the receiver, `azimuth_deg`, `elevation_deg` of the satellite,
`frequency_hz`. Result: `delay_m`. A package whose function takes radians multiplies the degrees by the 64-bit value of pi / 180.

### ionosphere.klobuchar_delay
Further input: `alpha`, `beta` (four numbers each), `gps_seconds` (GPS time in seconds, of the day or of the week).

### ionosphere.galileo_nequick_delay
The compact Galileo model for a receiver at height 0. Further input: `coefficients` (the three of the navigation message) and `time`. The scale
of `time` is required. The model takes the second of the day and the day of the year in `GST`, to which a time in another scale is converted, so
one instant has one delay.

### ionex.slant_delay
Delay from the maps of an IONEX file, for a receiver at height 0. Further input: `product` (file), `time`. Option: `coverage` (`strict`, the
default, or `hold`, with which the nearest map serves outside the times of the file). `not_found`: outside the maps.

### troposphere.zenith_delay
Input: `latitude_deg`, `longitude_deg`, `height_m`, `pressure_hpa`, `temperature_k`, `relative_humidity` (0 to 1).
Results: `dry_m`, `wet_m` of the Saastamoinen model.

### troposphere.slant_delay
Further input: `elevation_deg` (degrees times the 64-bit value of pi / 180) and `time`. Result: `delay_m`, with the Niell mapping.

## Time

### time.scale_offset
What has to be added to a reading of the scale `from` to get that of `to`. Input: `from`, `to`, optional `utc_julian_date`, required when one of
them is `UTC` or `GLONASST`. Result: `offset_s`.

### time.scales
Input: `time` (UTC calendar time). Results: `jd_whole` and the fractions `ut1_fraction`, `tt_fraction`, `tdb_fraction` of the Julian dates;
`ut1_in_table`, whether the table of UT1 covers the time.

### time.j2000_seconds
Input: `time`. Result: `j2000_s`, seconds since 2000-01-01 12:00 on the scale of `time`, without a conversion.

### time.to_gnss_week
Input: `time` (`GPST`, `GST`, `BDT` or `QZSST`). Results: `week`, `time_of_week_s`. Weeks are counted from 1980-01-06, also for Galileo as in RINEX,
and from 2006-01-01 for BeiDou, without a rollover.

### time.from_gnss_week
Input: `scale`, `week`, `time_of_week_s`. Results: `civil` (year, month, day, hour, minute) and `second` on that scale.

### time.parse_iso8601
Input: `text`, `scale`. Option: `require_utc_designator` (default false). Results: `civil`, `second`. A designator (`Z` or an offset) is allowed
in `UTC` only.

### time.format_iso8601
Input: `time`, `fractional_digits`. Result: `text`.

## Frames and geodesy

`time` of these calls is a UTC calendar time.

### frames.teme_to_gcrs
Input: `position_km`, `velocity_km_s`, `time`, `skyfield_arithmetic` (whether the steps are those of Skyfield, which goes through astronomical
units; the defaults of the packages are not compared, so every case states it). Results: `position_km`, `velocity_km_s`.

### frames.gcrs_to_itrs
Input: `position_km`, `time`, `skyfield_arithmetic`. Result: `position_km`. Without polar motion.

### frames.itrs_to_gcrs
Input: `position_km`, `time`. Result: `position_km`. Without polar motion.

### frames.sidereal_time
Input: `time`. Results: `mean_rad`, `apparent_rad` at Greenwich.

### geodetic.to_itrf
Input: `latitude_rad`, `longitude_rad`, `height_m` on WGS84. Result: `position_m`.

### geodetic.from_itrf
Input: `position_m`. Results: `latitude_rad`, `longitude_rad`, `height_m`.

### geodesic.inverse
Input: `latitude_1_deg`, `longitude_1_deg`, `latitude_2_deg`, `longitude_2_deg` on WGS84. Results: `distance_m`, `azimuth_1_deg`,
`azimuth_2_deg` (both in the direction from the first to the second point).

### geodesic.direct
Input: `latitude_1_deg`, `longitude_1_deg`, `azimuth_1_deg`, `distance_m`. Results: `latitude_2_deg`, `longitude_2_deg`, `azimuth_2_deg`.

### geoid.undulation
Height of the EGM96 geoid above the ellipsoid from the built-in grid. Input: `latitude_rad`, `longitude_rad`. Result: `undulation_m`.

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
microseconds from the exact passes. An `end` before `start` is refused; equal ends hold no pass. Elements that SGP4 refuses are `invalid_input`
with the refused element as `field`, or `elements` when no single one is at fault, as for a satellite that decays before the window.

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

## Orbits

### elements.from_state
Input: `position_km`, `velocity_km_s`. Option: `mu_km3_s2` (default: that of the Earth). Results: `semi_latus_rectum_km`, `semi_major_axis_km`,
`eccentricity`, `inclination_rad`, `right_ascension_rad`, `argument_of_perigee_rad`, `true_anomaly_rad`.

### elements.to_state
Input: the elements above without `semi_major_axis_km`, for an inclined elliptical orbit. Option: `mu_km3_s2`. Results: `position_km`,
`velocity_km_s`.

### relative.state
State of a deputy along the turning radial, transverse and normal axes of a chief. Input: `chief` and `deputy`, objects with `position_km` and
`velocity_km_s`. Results: `position_km`, `velocity_km_s`.

### conjunction.collision_probability
Input: `object_1` and `object_2`, objects with `position_km`, `velocity_km_s` and `covariance_km2` (3 by 3) in one inertial frame, and
`hard_body_radius_km`. Option: `method` (`alfano_2005`, the default, `foster_numerical` or `foster_equal_area`). Results: `probability`,
`miss_distance_km`, `relative_speed_km_s`.

### almanac.seasons
Equinoxes and solstices of the analytic series. Input: `start`, `end` (UTC). Options: `step_s` (default 86400), `time_tolerance_s` (default 1).
Results: `kinds` (`march_equinox`, `june_solstice`, `september_equinox`, `december_solstice`), `times_unix_us`, in order of time.

### events.eclipse_status
Shadow of a spherical Earth. Input: `satellite_position_km`, `sun_position_km` from the center of the Earth. Results: `status` (`sunlit`,
`penumbra` or `umbra`), `shadow_fraction` (hidden part of the disk of the Sun, 0 to 1).

### doppler.range_rate
Input: `position_km` and `velocity_km_s` in the GCRS, `station` as above, `time` (UTC calendar time), `frequency_hz`. Results: `range_rate_km_s`,
positive when the range grows, and `doppler_hz`. The height of the station in kilometres is `altitude_m / 1000`.

## Messages and files

### nmea.read
Input: `log` (file). Results: `sentence_count`, `skipped_count` and, for each GGA sentence, `gga_latitude_deg`, `gga_longitude_deg`,
`gga_altitude_m` (above mean sea level), `gga_quality`, `gga_satellites_used`; an empty field is `null`.

### nmea.write_gga
Input: `talker`, `second_of_day` (UTC), `latitude_deg`, `longitude_deg`, `satellites_used`, `hdop`, `altitude_m`, `geoid_separation_m`.
The quality is 1, the minutes of the coordinates have four digits and there is no differential station. Result: `sentence`, without the line end.

### rtcm.decode_station
Input: `frame_hex`, the bytes of one RTCM 3 frame with message 1005 or 1006. Results: `message_number`, `station_id`, `position_m`,
`antenna_height_m` (`null` in message 1005).

### oem.read
Input: `message` (file, keyword form). Results: `segment_count` and, of the first segment, `object_id`, `ref_frame`, `time_system`, `epochs`
(texts), `positions_km`, `velocities_km_s`, `covariance_count`.

### opm.read
Input: `message` (file, keyword form). Results: `object_id`, `ref_frame`, `time_system`, `epoch` (text), `position_km`, `velocity_km_s`, `mass_kg`,
`maneuver_count`.

### cdm.read
Input: `message` (file, keyword form). Results: `message_id`, `tca` (text), `miss_distance_m`, `relative_speed_m_s`, `collision_probability`,
`object_1_name`, `object_2_name`, and of the first object `object_1_position_km`, `object_1_velocity_km_s` and `object_1_covariance_rtn_m2` (the six
position terms RR, TR, TT, NR, NT, NN).

### omm.read
Input: `message` (file, keyword form or JSON; the reader finds out which). Results: `object_name`, `object_id`, `norad_cat_id`, `epoch` (year,
month, day, hour, minute, second, microsecond), `mean_motion_rev_per_day`, `eccentricity`, `inclination_deg`, `right_ascension_deg`,
`argument_of_perigee_deg`, `mean_anomaly_deg`, `bstar`.

### tle.read
Input: `line_1`, `line_2`. Results: `catalog_number` (text), `epoch_year`, `epoch_day_of_year`, `mean_motion_rev_per_day`, `eccentricity`,
`inclination_deg`, `right_ascension_deg`, `argument_of_perigee_deg`, `mean_anomaly_deg`, `bstar`, `checksum_warning_count`.
