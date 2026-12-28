//! Lists and matrices without entries at the public functions whose computation
//! ends in a matrix decomposition: each refuses them, none panics.

use std::fmt::Debug;

use nalgebra::{DMatrix, DVector};
use sidereon_core::astro::math::{least_squares as ls, linear, portable};
use sidereon_core::dop::{self, EnuConvention};
use sidereon_core::estimation::track::{TrackCoordinateFrame, TrackFilter, TrackState};
use sidereon_core::fusion::{
    covariance_is_positive_semidefinite, error_state_transition_matrix, joseph_covariance_update,
    predict_error_state_covariance, reproject_covariance_psd, validate_covariance_matrix,
    EkfCorrection, FusionRtsHistory,
};
use sidereon_core::geodetic_time_series as series;
use sidereon_core::ils;
use sidereon_core::quality::{raim_fde_design, RangeFdeOptions};
use sidereon_core::source_localization as source;
use sidereon_core::Wgs84Geodetic;

#[derive(Default)]
struct Cases(Vec<String>);

impl Cases {
    fn error<T: Debug, E: Debug>(&mut self, name: &str, call: impl FnOnce() -> Result<T, E>) {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call));
        if !matches!(outcome, Ok(Err(_))) {
            self.0.push(format!("{name}: {outcome:?}"));
        }
    }

    fn none<T: Debug>(&mut self, name: &str, call: impl FnOnce() -> Option<T>) {
        self.error(name, || call().ok_or("none"));
    }

    #[track_caller]
    fn finish(self) {
        assert!(self.0.is_empty(), "{:#?}", self.0);
    }
}

fn empty() -> Vec<Vec<f64>> {
    Vec::new()
}

#[test]
fn fusion_functions_refuse_a_matrix_without_rows() {
    let mut cases = Cases::default();
    cases.error("reproject", || reproject_covariance_psd(&mut [], "p"));
    cases.error("validate", || validate_covariance_matrix(&[], 0, "p"));
    cases.error("psd", || covariance_is_positive_semidefinite(&[]));
    cases.error("joseph", || joseph_covariance_update(&[], &[], &[], &[]));
    cases.error("joseph design", || {
        joseph_covariance_update(&[vec![1.0]], &[], &[vec![]], &[])
    });
    cases.error("transition", || error_state_transition_matrix(&[], 1.0));
    cases.error("predict", || {
        predict_error_state_covariance(&mut empty(), &[], &[])
    });
    cases.error("correction", || {
        EkfCorrection::new(Vec::new(), empty(), empty())
    });
    cases.error("history", || FusionRtsHistory::new(Vec::new()));
    cases.finish();
}

#[test]
fn geometry_functions_refuse_a_design_without_rows() {
    let receiver = Wgs84Geodetic::new(0.5, 0.5, 0.0).expect("receiver");
    let rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut cases = Cases::default();
    cases.error("dop", || dop::dop(&[], &[], receiver));
    cases.error("dop_with_convention", || {
        dop::dop_with_convention(&[], &[], receiver, EnuConvention::GeodeticNormal)
    });
    cases.error("try_dop_rtklib", || dop::try_dop_rtklib(&[], 0.0));
    cases.error("cofactor", || dop::geometry_cofactor(&[], &[], receiver));
    cases.error("position covariance", || {
        dop::position_covariance_from_geometry_m2(&[], &[], receiver, 1.0)
    });
    cases.error("ellipse", || {
        dop::error_ellipse_from_geometry(&[], &[], receiver, 1.0, 0.95)
    });
    for dimension in [0, 2, 3] {
        for rows in [empty(), vec![Vec::new(); 4]] {
            let weights = vec![1.0; rows.len()];
            cases.error("dop rows", || {
                dop::dop_from_design_rows(&rows, &weights, dimension, rotation)
            });
            cases.error("cofactor rows", || {
                dop::geometry_cofactor_from_design_rows(&rows, &weights, dimension, rotation)
            });
        }
    }
    cases.error("range fde", || {
        raim_fde_design(&[], &RangeFdeOptions::default())
    });
    let options = source::SourceLocateOptions::default();
    cases.error("locate", || {
        source::locate_source(&[], &[], 340.0, &options)
    });
    cases.error("initial guess", || {
        source::closed_form_initial_guess(&[], &[], 340.0, options.mode)
    });
    for position in [&[][..], &[0.0, 0.0, 0.0]] {
        cases.error("source dop", || source::source_dop(&[], position, 340.0));
        cases.error("source crlb", || {
            source::source_crlb(&[], position, 340.0, 1.0e-3)
        });
        cases.error("source dop of sensors without coordinates", || {
            source::source_dop(&vec![source::Sensor::new(Vec::new()); 5], position, 340.0)
        });
    }
    cases.finish();
}

#[test]
fn estimators_refuse_a_list_without_entries() {
    let mut cases = Cases::default();
    let no_entries = || DVector::<f64>::zeros(0);
    let one = || DVector::from_element(1, 1.0);
    let options = ls::SolveOptions::default();
    for (name, start) in [("no parameters", no_entries()), ("no residuals", one())] {
        let problem = ls::LeastSquaresProblem::new(|_: &DVector<f64>| no_entries(), start);
        cases.error(name, || ls::solve_trf(&problem, &options));
        for solve in [
            ls::TrustRegionSolve::NalgebraLu,
            ls::TrustRegionSolve::OwnedGaussianFirstTie,
        ] {
            cases.error(name, || ls::solve_trf_with(&problem, &options, solve));
        }
    }
    cases.error("fd steps", || ls::fd_steps(&no_entries(), 1.0e-8));
    cases.error("jacobian parameters", || {
        ls::jacobian_2point(|_| one(), &no_entries(), &one())
    });
    cases.error("jacobian residuals", || {
        ls::jacobian_2point(|_| no_entries(), &one(), &no_entries())
    });
    cases.error("cost", || ls::cost(&no_entries()));
    for (rows, cols) in [(0, 0), (0, 2), (2, 0)] {
        let jacobian = DMatrix::<f64>::zeros(rows, cols);
        cases.error("normal covariance", || {
            ls::normal_covariance(&jacobian, 1.0)
        });
        cases.error("covariance", || {
            ls::covariance_from_jacobian(&jacobian, 1.0)
        });
        cases.error("thin svd", || portable::thin_svd(&[], rows, cols));
    }

    cases.error("bounded search", || {
        ils::bounded_ils_search(&[], &[], 1, 10, 3.0)
    });
    cases.error("lambda", || ils::lambda_ils_search(&[], &[], 3.0));

    let frame = TrackCoordinateFrame::Enu;
    cases.error("track state", || {
        TrackState::new(frame, 0.0, Vec::new(), Vec::new(), empty())
    });
    cases.error("track filter", || {
        TrackFilter::from_position(frame, 0.0, Vec::new(), empty(), 1.0, 1.0)
    });

    let no_samples = series::PositionSeries {
        frame: series::PositionFrame::Enu,
        samples: &[],
    };
    cases.error("midas", || {
        series::velocity_midas(&no_samples, series::MidasOptions::default())
    });
    cases.error("trajectory", || {
        series::fit_trajectory(
            &no_samples,
            &series::TrajectoryModel::default(),
            series::TrajectoryFitOptions::default(),
        )
    });
    cases.error("steps", || {
        series::detect_steps(&no_samples, series::StepDetectionOptions::default())
    });
    cases.finish();
}

#[test]
fn linear_solvers_refuse_a_system_without_rows() {
    let mut cases = Cases::default();
    cases.none("first tie", || linear::solve_linear_first_tie(&[], &[]));
    cases.none("last tie", || {
        linear::solve_linear_last_tie(empty(), Vec::new())
    });
    cases.none("invert first", || linear::invert_matrix_first_tie(&[]));
    cases.none("invert last", || linear::invert_matrix_last_tie(&[]));
    cases.none("solve matrix", || linear::solve_matrix_last_tie(&[], &[]));
    cases.none("matmul", || linear::matmul(&[], &[]));
    cases.none("sub", || linear::matrix_sub(&[], &[]));
    cases.none("transpose", || linear::transpose(&[]));
    cases.none("transpose empty rows", || {
        linear::transpose(&[vec![], vec![]])
    });
    cases.none("flat normal", || {
        linear::solve_flat_normal_first_tie(&[], &[])
    });
    cases.none("invert pd", || linear::invert_symmetric_pd(&[]));
    cases.none("normal", || {
        linear::normal_equations_weighted(std::iter::empty::<(&[f64], f64, f64)>(), 0)
    });
    // No rows, not square, and a right-hand side of another length.
    for (rows, cols, length) in [(0, 0, 0), (0, 2, 0), (3, 2, 3), (2, 3, 2), (2, 2, 3)] {
        let matrix = DMatrix::<f64>::identity(rows, cols);
        let rhs = DVector::<f64>::zeros(length);
        cases.none("lu", || portable::solve_lu(&matrix, &rhs));
        cases.none("cholesky", || portable::solve_cholesky(&matrix, &rhs));
        if rows != cols || rows == 0 {
            cases.none("cholesky lower", || {
                portable::cholesky_lower_dynamic(&matrix)
            });
        }
    }
    cases.finish();
}
