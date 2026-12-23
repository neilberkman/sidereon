//! Every option field has a setter that changes this field alone, and every
//! loss is read back from its label. The options are taken apart without `..`
//! and the loss is matched without `_`, so a new field or variant does not
//! compile until it is listed here.

use crate::loss::Loss;
use crate::lsq_linear::{BvlsOptions, LeastSquaresStart};
use crate::nnls::NnlsOptions;
use crate::qp::QpOptions;

#[test]
fn linear_solver_setters() {
    let start = || Some(LeastSquaresStart::Parameters(vec![1.5]));

    let BvlsOptions {
        tol,
        max_iter,
        start: none,
    } = BvlsOptions::default();
    let base = BvlsOptions::new(tol, max_iter);
    assert_eq!(none, None);
    let mut expected = base.clone();
    expected.tol = 1.5;
    assert_eq!(base.clone().with_tol(1.5), expected);
    let mut expected = base.clone();
    expected.start = start();
    assert_eq!(base.clone().with_start(start()), expected);
    assert_eq!(base.with_max_iter(Some(7)), BvlsOptions::new(tol, Some(7)));

    let NnlsOptions {
        max_iter,
        start: none,
    } = NnlsOptions::default();
    assert_eq!((max_iter, none), (None, None));
    let base = NnlsOptions::default();
    assert_eq!(
        base.clone().with_max_iter(Some(7)),
        NnlsOptions::new(Some(7), None)
    );
    assert_eq!(base.with_start(start()), NnlsOptions::new(None, start()));

    let base = QpOptions::default();
    let QpOptions {
        tolerance,
        max_steps,
    } = base;
    assert_eq!(base.with_tolerance(0.5), QpOptions::new(0.5, max_steps));
    assert_eq!(base.with_max_steps(7), QpOptions::new(tolerance, 7));
}

#[test]
fn loss_labels_round_trip() {
    for loss in [
        Loss::Linear,
        Loss::SoftL1,
        Loss::Huber,
        Loss::Cauchy,
        Loss::Arctan,
    ] {
        // SciPy's `loss` names.
        let label = match loss {
            Loss::Linear => "linear",
            Loss::SoftL1 => "soft_l1",
            Loss::Huber => "huber",
            Loss::Cauchy => "cauchy",
            Loss::Arctan => "arctan",
        };
        assert_eq!(loss.label(), label);
        assert_eq!(Loss::from_label(label), Some(loss));
        assert_eq!(Loss::from_label(&label.to_uppercase()), None);
        assert_eq!(Loss::from_label(&format!("{label} ")), None);
    }
    for other in ["", "softL1"] {
        assert_eq!(Loss::from_label(other), None);
    }
}
