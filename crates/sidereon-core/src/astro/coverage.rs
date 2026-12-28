//! One-epoch satellite/station coverage grid.
//!
//! The public helpers here build row-major `[satellite][station]` products by
//! applying one epoch's frame matrices to each satellite. Every cell equals the corresponding
//! per-pair [`crate::astro::passes::look_angle_arc`] result.

use crate::astro::frames::transforms::Ut1Gate;
use crate::astro::passes::{
    look_at_epoch, look_epoch, GroundStation, LookAngle, LookAngleError, UtcInstant,
};
use crate::astro::sgp4::Satellite;
use crate::astro::time::{Validated, ValidityMode};

/// Row-major look-angle grid indexed as `[satellite][station]`.
pub type LookAngleGrid = Vec<Vec<Result<LookAngle, LookAngleError>>>;

/// Compute topocentric look angles for all satellite/station pairs at one epoch.
///
/// Each cell equals [`crate::astro::passes::look_angle_arc`] for its
/// satellite and station with a one-element epoch slice.
///
/// An epoch outside the UT1 table puts the refusal in every cell; see
/// [`look_angles_batch_with_validity`].
pub fn look_angles_batch(
    satellites: &[Satellite],
    stations: &[GroundStation],
    datetime: UtcInstant,
) -> LookAngleGrid {
    look_angles_batch_with_validity(satellites, stations, datetime, ValidityMode::Strict).value
}

/// [`look_angles_batch`] under an explicit UT1 [`ValidityMode`].
///
/// Under [`ValidityMode::Strict`] an epoch outside the UT1 table puts the
/// refusal in every cell and `degraded` is `None`. Under
/// [`ValidityMode::Permissive`] the cells are evaluated with the long-term UT1
/// and `degraded` reports the epoch's departure for the whole grid.
pub fn look_angles_batch_with_validity(
    satellites: &[Satellite],
    stations: &[GroundStation],
    datetime: UtcInstant,
    mode: ValidityMode,
) -> Validated<LookAngleGrid> {
    let gate = Ut1Gate::new(mode);
    let frames = look_epoch(datetime, &gate);
    let grid = satellites
        .iter()
        .map(|satellite| {
            stations
                .iter()
                .map(|&station| look_at_epoch(satellite, station, datetime, &frames))
                .collect()
        })
        .collect();
    let degraded = gate.finish(()).ok().and_then(|result| result.degraded);
    Validated {
        value: grid,
        degraded,
    }
}

/// Return true for every successful look angle at or above `min_elevation_deg`.
///
/// A cell with an error counts as not visible. [`try_visible_mask`] returns the
/// error instead, and [`visible_outcomes`] keeps it in its cell.
///
/// # Panics
///
/// If the threshold is not finite.
#[deprecated(since = "3.0.7", note = "use try_visible_mask for checked input")]
pub fn visible_mask(
    grid: &[Vec<Result<LookAngle, LookAngleError>>],
    min_elevation_deg: f64,
) -> Vec<Vec<bool>> {
    match visible_outcomes(grid, min_elevation_deg) {
        Ok(rows) => rows
            .into_iter()
            .map(|row| row.into_iter().map(|cell| cell.unwrap_or(false)).collect())
            .collect(),
        Err(error) => panic!("visible_mask: {error}"),
    }
}

/// Checked form of [`visible_mask`].
///
/// A cell with an error is an error, the first one in row order.
/// [`visible_outcomes`] keeps the errors in their cells.
pub fn try_visible_mask(
    grid: &[Vec<Result<LookAngle, LookAngleError>>],
    min_elevation_deg: f64,
) -> Result<Vec<Vec<bool>>, LookAngleError> {
    visible_outcomes(grid, min_elevation_deg)?
        .into_iter()
        .map(|row| row.into_iter().collect())
        .collect()
}

/// Whether each look angle is at or above `min_elevation_deg`, with the error of
/// the cells that have one, indexed like the grid.
///
/// Fails only for a threshold that is not finite.
pub fn visible_outcomes(
    grid: &[Vec<Result<LookAngle, LookAngleError>>],
    min_elevation_deg: f64,
) -> Result<Vec<Vec<Result<bool, LookAngleError>>>, LookAngleError> {
    validate_threshold(min_elevation_deg)?;
    Ok(grid
        .iter()
        .map(|row| {
            row.iter()
                .map(|cell| match cell {
                    Ok(look) => Ok(look.elevation_deg >= min_elevation_deg),
                    Err(error) => Err(error.clone()),
                })
                .collect()
        })
        .collect())
}

/// Count visible satellites per station for a look-angle grid.
///
/// A cell with an error is not counted. [`try_access_counts`] returns the error
/// instead, and [`station_coverage`] lists the satellites that failed.
///
/// # Panics
///
/// If the threshold is not finite or the grid rows differ in length.
#[deprecated(since = "3.0.7", note = "use try_access_counts for checked input")]
pub fn access_counts(
    grid: &[Vec<Result<LookAngle, LookAngleError>>],
    min_elevation_deg: f64,
) -> Vec<usize> {
    match station_coverage(grid, min_elevation_deg) {
        Ok(stations) => stations.iter().map(|station| station.visible).collect(),
        Err(error) => panic!("access_counts: {error}"),
    }
}

/// Checked form of [`access_counts`].
///
/// A cell with an error is an error, the first one in row order, because its
/// satellite cannot be counted. [`station_coverage`] counts the others and lists
/// the satellites that failed.
pub fn try_access_counts(
    grid: &[Vec<Result<LookAngle, LookAngleError>>],
    min_elevation_deg: f64,
) -> Result<Vec<usize>, LookAngleError> {
    validate_threshold(min_elevation_deg)?;
    let stations = station_coverage(grid, min_elevation_deg)?;
    first_error(grid)?;
    Ok(stations.iter().map(|station| station.visible).collect())
}

/// What one station sees of the satellites of a grid.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StationCoverage {
    /// Number of satellites at or above the elevation.
    pub visible: usize,
    /// Highest elevation of the satellites with a look angle, degrees. `None` if
    /// there is none.
    pub max_elevation_deg: Option<f64>,
    /// The satellites without a look angle, by their row in the grid, with the
    /// error of each. They are not in the other fields.
    pub failed: Vec<(usize, LookAngleError)>,
}

/// The count of visible satellites and the highest elevation of each station,
/// with the satellites that have no look angle there.
///
/// Fails for a threshold that is not finite and for grid rows of different
/// length. An empty grid has no stations.
pub fn station_coverage(
    grid: &[Vec<Result<LookAngle, LookAngleError>>],
    min_elevation_deg: f64,
) -> Result<Vec<StationCoverage>, LookAngleError> {
    validate_threshold(min_elevation_deg)?;
    let station_count = grid.first().map_or(0, Vec::len);
    if grid.iter().any(|row| row.len() != station_count) {
        return Err(LookAngleError::InvalidInput {
            field: "grid",
            reason: "rows must have equal length",
        });
    }
    let mut stations = vec![
        StationCoverage {
            visible: 0,
            max_elevation_deg: None,
            failed: Vec::new(),
        };
        station_count
    ];
    for (satellite, row) in grid.iter().enumerate() {
        for (station, cell) in stations.iter_mut().zip(row) {
            match cell {
                Ok(look) => {
                    station.visible += usize::from(look.elevation_deg >= min_elevation_deg);
                    station.max_elevation_deg = Some(match station.max_elevation_deg {
                        Some(current) => crate::astro::math::f64_max(current, look.elevation_deg),
                        None => look.elevation_deg,
                    });
                }
                Err(error) => station.failed.push((satellite, error.clone())),
            }
        }
    }
    Ok(stations)
}

fn first_error(grid: &[Vec<Result<LookAngle, LookAngleError>>]) -> Result<(), LookAngleError> {
    match grid.iter().flatten().find_map(|cell| cell.as_ref().err()) {
        Some(error) => Err(error.clone()),
        None => Ok(()),
    }
}

fn validate_threshold(min_elevation_deg: f64) -> Result<(), LookAngleError> {
    if min_elevation_deg.is_finite() {
        Ok(())
    } else {
        Err(LookAngleError::InvalidInput {
            field: "min_elevation_deg",
            reason: "must be finite",
        })
    }
}

/// Return the maximum successful elevation per station.
///
/// Cells with an error are left out, and a station without a look angle is
/// `None`, so the result does not tell a satellite that failed from one that is
/// lower. [`try_max_elevation`] returns the error instead, and
/// [`station_coverage`] lists the satellites that failed.
///
/// The first row gives the number of stations: cells of a longer row are left
/// out, and a shorter row has none for the last stations.
#[deprecated(
    since = "4.16.0",
    note = "use try_max_elevation or station_coverage, which report the satellites that failed"
)]
pub fn max_elevation(grid: &[Vec<Result<LookAngle, LookAngleError>>]) -> Vec<Option<f64>> {
    let Some(first_row) = grid.first() else {
        return Vec::new();
    };
    let mut elevations: Vec<Option<f64>> = vec![None; first_row.len()];
    for row in grid {
        for (elevation, cell) in elevations.iter_mut().zip(row) {
            if let Ok(look) = cell {
                *elevation = Some(match *elevation {
                    Some(current) => crate::astro::math::f64_max(current, look.elevation_deg),
                    None => look.elevation_deg,
                });
            }
        }
    }
    elevations
}

/// Checked form of [`max_elevation`].
///
/// A cell with an error is an error, the first one in row order.
/// [`station_coverage`] gives the highest elevation of the others and lists the
/// satellites that failed.
pub fn try_max_elevation(
    grid: &[Vec<Result<LookAngle, LookAngleError>>],
) -> Result<Vec<Option<f64>>, LookAngleError> {
    let stations = station_coverage(grid, 0.0)?;
    first_error(grid)?;
    Ok(stations
        .iter()
        .map(|station| station.max_elevation_deg)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::passes::look_angle_arc;

    const ISS_L1: &str = "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9009";
    const ISS_L2: &str = "2 25544  51.6400 208.8657 0002644 250.3037 109.7782 15.49560812999990";

    #[test]
    fn look_angles_batch_equals_scalar_per_pair() {
        let sats = satellites();
        let stations = stations();
        let datetime = datetime();

        let grid = look_angles_batch(&sats, &stations, datetime);

        assert_eq!(grid.len(), sats.len());
        for (sat_idx, row) in grid.iter().enumerate() {
            assert_eq!(row.len(), stations.len());
            for (station_idx, cell) in row.iter().enumerate() {
                let expected = look_angle_arc(&sats[sat_idx], stations[station_idx], &[datetime])
                    .map(|arc| arc[0]);
                assert_look_angle_result_bits_eq(cell, &expected);
            }
        }
    }

    #[test]
    fn visible_mask_matches_threshold() {
        let grid = sample_grid();
        for min_elevation_deg in [0.0, 80.0] {
            let mask = try_visible_mask(&grid, min_elevation_deg).unwrap();

            assert_eq!(mask.len(), grid.len());
            for (mask_row, grid_row) in mask.iter().zip(&grid) {
                assert_eq!(mask_row.len(), grid_row.len());
                for (visible, cell) in mask_row.iter().zip(grid_row) {
                    let look = cell.as_ref().unwrap();
                    assert_eq!(*visible, look.elevation_deg >= min_elevation_deg);
                }
            }
        }
    }

    #[test]
    fn access_counts_sums_mask() {
        let grid = sample_grid();
        for min_elevation_deg in [-90.0, 0.0] {
            let mask = try_visible_mask(&grid, min_elevation_deg).unwrap();
            let counts = try_access_counts(&grid, min_elevation_deg).unwrap();

            assert_eq!(counts.len(), grid[0].len());
            for station_idx in 0..counts.len() {
                let expected = mask.iter().filter(|row| row[station_idx]).count();
                assert_eq!(counts[station_idx], expected);
            }
        }
    }

    #[test]
    fn max_elevation_reduces_columns() {
        let grid = sample_grid();
        let reduced = try_max_elevation(&grid).unwrap();

        assert_eq!(reduced.len(), grid[0].len());
        for station_idx in 0..reduced.len() {
            let expected = grid
                .iter()
                .map(|row| row[station_idx].as_ref().unwrap().elevation_deg)
                .reduce(crate::astro::math::f64_max);
            assert_optional_f64_bits_eq(reduced[station_idx], expected);
        }
    }

    #[test]
    fn a_failed_satellite_is_an_error_or_listed() {
        let forced = LookAngleError::InvalidInput {
            field: "test",
            reason: "forced error",
        };
        let mut grid = sample_grid();
        let good = grid.clone();
        grid[0][0] = Err(forced.clone());

        assert_eq!(try_visible_mask(&grid, -90.0), Err(forced.clone()));
        assert_eq!(try_access_counts(&grid, -90.0), Err(forced.clone()));
        assert_eq!(try_max_elevation(&grid), Err(forced.clone()));

        let outcomes = visible_outcomes(&grid, -90.0).unwrap();
        assert_eq!(outcomes[0], [Err(forced.clone()), Ok(true)]);
        assert_eq!(outcomes[1], [Ok(true), Ok(true)]);

        let stations = station_coverage(&grid, -90.0).unwrap();
        assert_eq!(stations[0].visible, 1);
        assert_eq!(stations[0].failed, [(0, forced.clone())]);
        assert_optional_f64_bits_eq(
            stations[0].max_elevation_deg,
            Some(good[1][0].as_ref().unwrap().elevation_deg),
        );
        assert_eq!(stations[1].visible, 2);
        assert!(stations[1].failed.is_empty());

        // No satellite left at the station.
        let stations = station_coverage(&[vec![Err(forced.clone())]], 0.0).unwrap();
        assert_eq!(stations[0].visible, 0);
        assert_eq!(stations[0].max_elevation_deg, None);
        assert_eq!(stations[0].failed, [(0, forced)]);

        assert_eq!(station_coverage(&[], 0.0), Ok(Vec::new()));
        let ragged = [good[0].clone(), good[1][..1].to_vec()];
        assert!(station_coverage(&ragged, 0.0).is_err());
        assert!(try_max_elevation(&ragged).is_err());
        assert!(station_coverage(&good, f64::NAN).is_err());
        assert!(visible_outcomes(&good, f64::NAN).is_err());
    }

    #[test]
    #[allow(deprecated)]
    fn the_deprecated_forms_leave_a_failed_satellite_out() {
        let good = sample_grid();
        let mut grid = good.clone();
        grid[0][0] = Err(LookAngleError::InvalidInput {
            field: "test",
            reason: "forced error",
        });

        assert_eq!(visible_mask(&grid, -90.0), [[false, true], [true, true]]);
        assert_eq!(access_counts(&grid, -90.0), [1, 2]);
        let elevation =
            |row: usize, station: usize| good[row][station].as_ref().unwrap().elevation_deg;
        let highest = max_elevation(&grid);
        assert_optional_f64_bits_eq(highest[0], Some(elevation(1, 0)));

        grid[1][0] = grid[0][0].clone();
        assert_eq!(max_elevation(&grid)[0], None);

        let short = [good[0].clone(), good[1][..1].to_vec()];
        assert_eq!(max_elevation(&short).len(), 2);
        let long = [good[0][..1].to_vec(), good[1].clone()];
        assert_eq!(max_elevation(&long).len(), 1);
        assert_eq!(max_elevation(&[]), []);
    }

    #[test]
    fn max_elevation_orders_signed_zero_deterministically() {
        let make = |elevation_deg: f64| {
            Ok(LookAngle {
                azimuth_deg: 0.0,
                elevation_deg,
                range_km: 1_000.0,
            })
        };
        let pos_then_neg = vec![vec![make(0.0)], vec![make(-0.0)]];
        let neg_then_pos = vec![vec![make(-0.0)], vec![make(0.0)]];

        assert_optional_f64_bits_eq(try_max_elevation(&pos_then_neg).unwrap()[0], Some(0.0));
        assert_optional_f64_bits_eq(try_max_elevation(&neg_then_pos).unwrap()[0], Some(0.0));
    }

    fn sample_grid() -> LookAngleGrid {
        let sats = satellites();
        let stations = stations();
        look_angles_batch(&sats, &stations, datetime())
    }

    fn satellites() -> Vec<Satellite> {
        vec![
            Satellite::from_tle(ISS_L1, ISS_L2).expect("ISS TLE parses"),
            Satellite::from_tle(ISS_L1, ISS_L2).expect("ISS TLE parses"),
        ]
    }

    fn stations() -> Vec<GroundStation> {
        vec![
            GroundStation {
                latitude_deg: 51.5,
                longitude_deg: -0.1,
                altitude_m: 11.0,
            },
            GroundStation {
                latitude_deg: 40.7,
                longitude_deg: -74.0,
                altitude_m: 10.0,
            },
        ]
    }

    fn datetime() -> UtcInstant {
        UtcInstant::from_utc(2024, 1, 1, 12, 0, 0, 0).unwrap()
    }

    fn assert_look_angle_result_bits_eq(
        actual: &Result<LookAngle, LookAngleError>,
        expected: &Result<LookAngle, LookAngleError>,
    ) {
        match (actual, expected) {
            (Ok(actual), Ok(expected)) => {
                assert_eq!(actual.azimuth_deg.to_bits(), expected.azimuth_deg.to_bits());
                assert_eq!(
                    actual.elevation_deg.to_bits(),
                    expected.elevation_deg.to_bits()
                );
                assert_eq!(actual.range_km.to_bits(), expected.range_km.to_bits());
            }
            (Err(actual), Err(expected)) => assert_eq!(actual, expected),
            _ => panic!("actual {actual:?} did not match expected {expected:?}"),
        }
    }

    fn assert_optional_f64_bits_eq(actual: Option<f64>, expected: Option<f64>) {
        match (actual, expected) {
            (Some(actual), Some(expected)) => assert_eq!(actual.to_bits(), expected.to_bits()),
            (None, None) => {}
            _ => panic!("actual {actual:?} did not match expected {expected:?}"),
        }
    }
}
