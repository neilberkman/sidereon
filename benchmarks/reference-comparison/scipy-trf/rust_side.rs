//! Rust sides of the scipy-trf row.
//!
//! usage: scipy-trf <side> <action> <workdir> [case]
//!
//! Sides:
//! * `rust`: the crate with SciPy's trust-region step, which reproduces SciPy on
//!   netlib BLAS/LAPACK bit for bit: `solve_model_with_options` (default
//!   `NetlibNumerics`) for the bench and SPP residuals and, with
//!   `DataProblem::options`, for the built-in linear model. The bench residual takes its sine from the portable libm, as the
//!   fixture tests do.
//! * `rust-nalgebra`: the configuration `benches/solve.rs` times, `trf_no_bounds_with_options`
//!   with the pure-Rust `NalgebraThinSvd` and the platform `sin`. It is not a
//!   bit-exact path; it covers the bench and SPP residuals.
//!
//! Inputs are `<workdir>/inputs/cases.json`, written by `problems.py`.

use std::hint::black_box;

use reference_comparison::{hex_f64, hex_vec, measure, print_timing, read_json, write_json, Args};
use serde_json::{json, Map, Value};
use trust_region_least_squares::data::{BuiltinResidual, DataProblem};
use trust_region_least_squares::loss::Loss;
use trust_region_least_squares::model::{solve_model_with_options, ResidualModel};
use trust_region_least_squares::trf::{
    jacobian_2point, trf_no_bounds_with_options, JacobianFn, JacobianLayout, NalgebraThinSvd,
    ResidualFn, TrfOptions, TrfResult, TrfSolveOptions, TrustRegionSubproblem,
};

#[derive(Clone, Copy, PartialEq)]
enum Model {
    Sine,
    Linear,
    Range,
}

struct Case {
    name: String,
    model: Model,
    m: usize,
    n: usize,
    matrix: Vec<f64>,
    target: Vec<f64>,
    sat: Vec<f64>,
    pc: Vec<f64>,
    sqrt_w: Vec<f64>,
    x0: Vec<f64>,
    options: TrfOptions,
    batch: usize,
}

fn loss(name: &str) -> Loss {
    match name {
        "linear" => Loss::Linear,
        "soft_l1" => Loss::SoftL1,
        "huber" => Loss::Huber,
        "cauchy" => Loss::Cauchy,
        "arctan" => Loss::Arctan,
        other => panic!("unknown loss {other}"),
    }
}

fn optional_vec(case: &Value, key: &str) -> Vec<f64> {
    case.get(key).map(hex_vec).unwrap_or_default()
}

fn load(workdir: &std::path::Path) -> Vec<Case> {
    let doc = read_json(&workdir.join("inputs/cases.json"));
    doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|case| Case {
            name: case["name"].as_str().unwrap().to_string(),
            model: match case["model"].as_str().unwrap() {
                "sine" => Model::Sine,
                "linear" => Model::Linear,
                "range" => Model::Range,
                other => panic!("unknown model {other}"),
            },
            m: case["m"].as_u64().unwrap() as usize,
            n: case["n"].as_u64().unwrap() as usize,
            matrix: optional_vec(case, "matrix"),
            target: optional_vec(case, "target"),
            sat: optional_vec(case, "sat"),
            pc: optional_vec(case, "pc"),
            sqrt_w: optional_vec(case, "sqrt_w"),
            x0: hex_vec(&case["x0"]),
            options: TrfOptions {
                ftol: hex_f64(&case["ftol"]),
                xtol: hex_f64(&case["xtol"]),
                gtol: hex_f64(&case["gtol"]),
                max_nfev: case["max_nfev"].as_u64().map(|v| v as usize),
                loss: loss(case["loss"].as_str().unwrap()),
                f_scale: hex_f64(&case["f_scale"]),
                ..TrfOptions::default()
            },
            batch: case["batch"].as_u64().unwrap() as usize,
        })
        .collect()
}

/// `A x - b + sin(0.25 x[i mod n])`, accumulated from zero as the fixture
/// generators and `benches/solve.rs` do; `sin` is the portable libm or the platform's.
fn sine_residual(case: &Case, x: &[f64], portable: bool, out: &mut Vec<f64>) {
    out.clear();
    let n = case.n;
    for i in 0..case.m {
        let mut acc = 0.0f64;
        for j in 0..n {
            acc += case.matrix[i * n + j] * x[j];
        }
        let angle = 0.25 * x[i % n];
        // `benches/solve.rs` evaluates the platform `sin`; the default path uses
        // the portable one, as the fixtures do.
        #[allow(clippy::disallowed_methods)]
        let sine = if portable {
            libm::sin(angle)
        } else {
            angle.sin()
        };
        out.push((acc - case.target[i]) + sine);
    }
}

/// `sqrt(w) * ((P + c dt_sat) - (|s - x| + b))`.
fn range_residual(case: &Case, x: &[f64], out: &mut Vec<f64>) {
    out.clear();
    for k in 0..case.m {
        let dx = case.sat[3 * k] - x[0];
        let dy = case.sat[3 * k + 1] - x[1];
        let dz = case.sat[3 * k + 2] - x[2];
        let rho = (dx * dx + dy * dy + dz * dz).sqrt();
        out.push(case.sqrt_w[k] * (case.pc[k] - (rho + x[3])));
    }
}

struct CaseModel<'a>(&'a Case);

impl ResidualModel for CaseModel<'_> {
    fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
        match self.0.model {
            Model::Sine => sine_residual(self.0, x, true, out),
            Model::Range => range_residual(self.0, x, out),
            Model::Linear => unreachable!("the linear model is a DataProblem"),
        }
    }
}

fn data_problem(case: &Case) -> DataProblem {
    let mut problem = DataProblem::new(
        BuiltinResidual::Linear {
            a: case.matrix.clone(),
            b: case.target.clone(),
            m: case.m,
            n: case.n,
        },
        case.x0.clone(),
    );
    problem.loss = case.options.loss;
    problem.f_scale = case.options.f_scale;
    problem.ftol = case.options.ftol;
    problem.xtol = case.options.xtol;
    problem.gtol = case.options.gtol;
    problem.max_nfev = case.options.max_nfev;
    problem
}

/// `options` with the trust-region step of SciPy.
fn scipy_step(options: TrfOptions) -> TrfSolveOptions {
    options.with_subproblem(TrustRegionSubproblem::SciPy)
}

fn solve_default(case: &Case, problem: Option<&DataProblem>) -> TrfResult {
    match problem {
        Some(problem) => {
            solve_model_with_options(&problem.kind, &problem.x0, &scipy_step(problem.options()))
                .expect("data solve")
        }
        None => solve_model_with_options(
            &CaseModel(case),
            &case.x0,
            &scipy_step(case.options.clone()),
        )
        .expect("model solve"),
    }
}

fn solve_nalgebra(case: &Case) -> TrfResult {
    let residual = |x: &[f64], out: &mut Vec<f64>| match case.model {
        Model::Sine => sine_residual(case, x, false, out),
        Model::Range => range_residual(case, x, out),
        Model::Linear => unreachable!("rust-nalgebra has no linear cases"),
    };
    let mut fun = residual;
    let mut jac = |x: &[f64], f0: &[f64], out: &mut Vec<f64>| {
        let mut scratch = Vec::new();
        let mut inner = residual;
        jacobian_2point(&mut inner as &mut ResidualFn<'_>, x, f0, out, &mut scratch)
            .expect("jacobian");
    };
    trf_no_bounds_with_options(
        &mut fun as &mut ResidualFn<'_>,
        &mut jac as &mut JacobianFn<'_>,
        &case.x0,
        &NalgebraThinSvd,
        &scipy_step(case.options.clone()),
        JacobianLayout::RowMajor,
    )
    .expect("nalgebra solve")
}

fn covers(side: &str, case: &Case) -> bool {
    match side {
        "rust" => true,
        "rust-nalgebra" => case.model != Model::Linear,
        other => panic!("unknown side {other}"),
    }
}

/// A closure making `batch` solves of the case.
fn call<'a>(side: &str, case: &'a Case, batch: usize) -> Box<dyn FnMut() -> TrfResult + 'a> {
    let problem = (case.model == Model::Linear).then(|| data_problem(case));
    if side == "rust" {
        Box::new(move || {
            let mut last = solve_default(case, problem.as_ref());
            for _ in 1..batch {
                last = black_box(solve_default(case, problem.as_ref()));
            }
            last
        })
    } else {
        Box::new(move || {
            let mut last = solve_nalgebra(case);
            for _ in 1..batch {
                last = black_box(solve_nalgebra(case));
            }
            last
        })
    }
}

fn bits(value: f64) -> Value {
    Value::String(format!("0x{:016x}", value.to_bits()))
}

fn record(result: &TrfResult) -> Value {
    json!({
        "x": result.x.iter().copied().map(bits).collect::<Vec<_>>(),
        "fun": result.fun.iter().copied().map(bits).collect::<Vec<_>>(),
        "grad": result.grad.iter().copied().map(bits).collect::<Vec<_>>(),
        "cost": bits(result.cost),
        "optimality": bits(result.optimality),
        "nfev": result.nfev,
        "njev": result.njev,
        "status": result.status,
    })
}

fn main() {
    let args = Args::parse();
    let cases = load(&args.workdir);
    match args.action.as_str() {
        "outputs" => {
            let mut records = Map::new();
            for case in cases.iter().filter(|c| covers(&args.side, c)) {
                records.insert(case.name.clone(), record(&call(&args.side, case, 1)()));
            }
            let out = args.workdir.join("outputs").join(&args.side);
            std::fs::create_dir_all(&out).expect("create outputs");
            write_json(&out.join("results.json"), &json!({ "cases": records }));
        }
        action @ ("warm" | "cold") => {
            let name = args.case();
            let case = cases
                .iter()
                .find(|c| c.name == name)
                .unwrap_or_else(|| panic!("unknown case {name}"));
            assert!(
                covers(&args.side, case),
                "{} does not run {name}",
                args.side
            );
            let mut f = call(&args.side, case, case.batch);
            if action == "warm" {
                print_timing(name, &measure(&mut f));
            } else {
                black_box(f());
            }
        }
        other => panic!("unknown action {other}"),
    }
}
