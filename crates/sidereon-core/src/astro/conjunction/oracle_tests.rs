use super::*;
use crate::astro::tca::{screen_state_vector_catalog, CatalogScreeningOptions, CatalogStateVector};

const CASES: &str = include_str!("../../../tests/fixtures/orekit_conjunction.hex");

struct Case {
    name: &'static str,
    objects: [ConjunctionState; 2],
    radius: f64,
    axes: [[f64; 3]; 3],
    position: [f64; 3],
    velocity: [f64; 3],
    miss_speed: [f64; 2],
    supplied_cov: [f64; 4],
    orbital_cov: [f64; 4],
    miss: [f64; 2],
    sigmas: [f64; 2],
    alfano: f64,
}

fn cases() -> impl Iterator<Item = Case> {
    CASES
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.split_whitespace();
            let name = fields.next().unwrap();
            let mut next =
                || f64::from_bits(u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
            let mut vector = || std::array::from_fn(|_| next());
            let objects = std::array::from_fn(|_| ConjunctionState {
                position_km: vector(),
                velocity_km_s: vector(),
                covariance_km2: std::array::from_fn(|_| vector()),
            });
            let case = Case {
                name,
                objects,
                radius: next(),
                axes: std::array::from_fn(|_| std::array::from_fn(|_| next())),
                position: std::array::from_fn(|_| next()),
                velocity: std::array::from_fn(|_| next()),
                miss_speed: std::array::from_fn(|_| next()),
                supplied_cov: std::array::from_fn(|_| next()),
                orbital_cov: std::array::from_fn(|_| next()),
                miss: std::array::from_fn(|_| next()),
                sigmas: std::array::from_fn(|_| next()),
                alfano: next(),
            };
            // The three remaining columns are Chan, Laas and Patera, including reference exceptions.
            assert_eq!(fields.count(), 3, "{name}");
            case
        })
}

fn bits(name: &str, field: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{name} {field}[{i}] {a:e} vs {b:e}"
        );
    }
}

#[test]
fn orekit_alfano_disk() {
    assert!(cases().any(|c| c.name == "omitron-0.02"));
    assert_eq!(cases().filter(|c| c.name.starts_with("grid-")).count(), 30);
    // On the most eccentric ellipse Chan's series overflows t and multiplies
    // it by exp(-v/2) = 0. Patera exhausts its angular integration evaluations
    // at zero miss and returns an out-of-range integral just outside the disk.
    // The Alfano column retains its finite zeros and its subnormal tail.
    //
    //
    // In grid-22 and grid-24 (minor deviation 1e-4 m, radius 80 m) Orekit
    // caps the Simpson order at 100000, so its step of 4e-4 m spans four minor
    // deviations. That truncation puts its probabilities, 0.06792 and
    // 0.13571, 6.5% and 113% above the disk integral of 0.063763. The default
    // takes the conditional integral there, which
    // `capped_alfano_order_takes_the_conditional_integral` checks against
    // mpmath. Grid-26, grid-28 and grid-30 are capped too; both give zero.
    for c in cases() {
        let pc = alfano::alfano_2005(c.miss, c.sigmas, c.radius * 1000.0);
        if CAPPED_DEFECTS.contains(&c.name) {
            assert_ne!(pc.to_bits(), c.alfano.to_bits(), "{}", c.name);
            continue;
        }
        bits(c.name, "Alfano", &[pc], &[c.alfano]);
    }
}

const CAPPED_DEFECTS: [&str; 2] = ["grid-22", "grid-24"];
const DISKS: &str = include_str!("../../../tests/fixtures/conjunction_disk_mpmath.hex");
const U: f64 = f64::EPSILON / 2.0;

fn mpmath_rows(kind: &'static str) -> impl Iterator<Item = (&'static str, Vec<f64>)> {
    DISKS
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(move |line| {
            let mut fields = line.split_whitespace();
            (fields.next() == Some(kind)).then(|| {
                let name = fields.next().unwrap();
                let values = fields
                    .map(|h| f64::from_bits(u64::from_str_radix(h, 16).unwrap()))
                    .collect();
                (name, values)
            })
        })
}

fn within(name: &str, actual: f64, expected: f64, bound: f64) {
    let error = (actual - expected).abs();
    assert!(
        error <= bound,
        "{name}: {actual:e} vs {expected:e}, error {error:e} > {bound:e}"
    );
}

/// Rounding of the conditional integral in the capped rows of
/// `conjunction_disk_mpmath.hex`, which have R >= 20000 sx, ym = 0 and
/// sy >= 12 R. To first order the relative error of a sum of positive terms
/// is the term-weighted mean of the terms' relative errors, and compensated
/// summation adds 2u (u = 2^-53). Below, u also names the node in
/// deviations, and an offset is a node's distance from its nearer end.
///
/// - The node's angle beta = PI k / 1024, s = sin(beta / 2) and the offset
///   2 span s^2 carry 1.35u, u and 2u, so the node lies at an angle within
///   3.9u beta of the rule's, and its weight sin(beta) is within 3.6u of the
///   weight at that angle. With G the integrand in beta and C the chord
///   probability, the angle shift moves each term by 3.9u |beta G'/G|, and
///   |beta G'/G| <= 1 + beta span sin(beta) (|u| + |C'/C|). With ym = 0,
///   |C'/C| is at most one over the node's distance to the edge, which is at
///   least the offset, 2 span beta^2 / pi^2 or more, or at least span on the
///   far half, so that share is at most pi^2 / 2. The Gaussian share is at
///   most (pi / 2) span |u|, weighted mean 49 in a window of +-39 deviations
///   (E|u| = 0.8), and at most (pi^2 / 2) offset |u|, weighted mean below 25,
///   in the rows within 5 deviations of an edge. So the shift is below
///   3.9u (1 + 4.9 + 49) = 215u.
/// - Within 39 deviations of an edge |xm| > R / 2, so R - |xm| and the end's
///   division remainder are exact, and the gap R - |x|, their sum with the
///   offset in one fused operation, carries 3u elsewhere as well. The
///   chord's half-length carries 8u, and erf of its quotient by sqrt(2) sy
///   12.5u.
/// - The Gaussian factor at the rounded node, within u |u|, with a rounded
///   square and exp within 1 ulp, carries (2 + 1.5 u^2)u, weighted mean
///   below 22u (E[u^2] < 13).
/// - The rounded half-length of the window moves the halves' common node by
///   at most 2u span, 31u of the integral. The final scaling adds 5u.
///
/// That is below 300u = 3.4e-14. The generator checks that the same rule at
/// 40 digits is within 1e-30 of each capped row's integral.
const CONDITIONAL_BOUND: f64 = 1e-13;

#[test]
fn capped_alfano_order_takes_the_conditional_integral() {
    // Rows: grid-22 and grid-24; the grid-22 geometry with minor deviations
    // on both sides of the cap at 5 R / sx = 100000 (sx = 4e-3 m); miss
    // distances along a 1e-4 m minor axis; and the mean on, 5 deviations
    // inside and 3 outside the edge at x = R, 5 inside at x = -R, and 100 and
    // 1000 inside at x = R. Where the order is capped, the conditional
    // integral's chord probabilities at 39 deviations differ in every row, so
    // its sine-substituted quadrature runs.
    //
    // Where it is not capped, Orekit's Simpson sums hold at most 100000
    // positive terms, at most 1e5 u = 1.1e-11 relative. Its abscissae are
    // rounded on the scale of the radius, by at most 2uR = 4e4 u deviations
    // near the cap. That moves each Gaussian factor by the abscissa's
    // distance in deviations times 4e4 u, 3.6e-12 in the Gaussian mean.
    // Per-term rounding adds 30u. The trapezoid sums behind Simpson's rule
    // sample the Gaussian at a fifth of a deviation or finer, so their
    // aliasing error is below exp(-50 pi^2) relative, and the folded
    // integrand's odd derivatives vanish at the fold. That bounds the error
    // by 1.5e-11.
    let mut capped = 0;
    for (name, row) in mpmath_rows("disk") {
        let [xm, ym, sx, sy, radius, expected] = row[..] else {
            panic!("{name}")
        };
        let pc = alfano::alfano_2005([xm, ym], [sx, sy], radius);
        let bound = if 5.0 * radius / sx.min(sy) >= 100000.0 {
            capped += 1;
            CONDITIONAL_BOUND
        } else {
            2e-11
        };
        within(name, pc, expected, bound * expected);
    }
    assert_eq!(capped, 22);
}

// Label the selected chord direction x. With v in transverse deviations,
// write the integrand
// as f(v) = phi(v) Phi(g - s(v)), where g = (R - |xm|) / sx and
// s(v) = (R - sqrt(R^2 - (ym + sy v)^2)) / sx. The opposite chord end
// contributes less than Phi(-39) because |xm| >= 39 sx. The y tails outside
// |v| <= 12 carry less than 4e-33.
//
// For complex z within distance 2 of [-12, 12], the switch bounds
// |w| <= reach (w = (ym + sy z) / R). It limits reach to 7/8 and
// reach (sy/sx) / sqrt(1 - reach²) to 1.25. Allowing for binary64
// evaluation, |s'(z)| < 1.26 and |Im s(z)| < 2.52.
// Integrating the normal density vertically gives
// |Phi(g - s(z))| <= 1 + 2.52 exp(2.52^2 / 2) / sqrt(2 pi) < 26.
// Thus |f(z)| < 80, or 80 exp(-50) in the disks at the window ends.
// Cauchy's estimate bounds |f^(k)| by k! times these bounds divided by 2^k.
// With h = 1/4, the midpoint Euler–Maclaurin remainder at degree 32 is
// at most 24 * 2 zeta(32) * 80 * 32! * (h / (4 pi))^32 < 4e-16.
// The odd derivative terms at the ends together contribute less than 2e-21.
//
// Rationalizing gives A = g - s = (D - v B) / H, where
// D = (R² - xm² - ym²) / (R sx), B = (sy/sx)(ym/R + w), and
// H = sqrt(1 - w²) + |xm|/R. The switch ensures |B| < 2.52 and
// 0.98 < H <= 2.5, so |D| <= 2.5|A| + 31. The squared norm difference
// is exact before conversion to binary64. Including the divisor sx,
// D carries at most 5U relative on these inputs, and |delta B| <= 14U
// from the divisions, fused node, sum and product. The error in w² is
// at most 5U w² in the worst case |w| = 7/8, giving at most 12U relative
// in H. The fused numerator and final divisions then give
// |delta A| <= U(400 + 32|A|). Since phi(A) <= 0.399 and
// |A| phi(A) <= 0.242, this adds less than 169U in probability. The erfc
// and density evaluations, the 96-term sum and final scaling add less than
// 120U. Rows beyond 39 deviations give 0 or 1 to within the omitted tails.
// The absolute error is below 1e-13 in every row.
const TANGENT_BOUND: f64 = 1e-13;

#[test]
fn narrow_disk_tangencies_match_the_reference() {
    let mut count = 0;
    for (name, row) in mpmath_rows("tangent") {
        let [xm, radius, variance, expected] = row[..] else {
            panic!("{name}")
        };
        let sigma = (variance * 1e6).sqrt();
        let pc = alfano::alfano_2005([xm, 0.0], [sigma; 2], radius);
        within(name, pc, expected, TANGENT_BOUND);
        count += 1;
    }
    assert_eq!(count, 15);
}

fn check_offset_tangent(name: &str) {
    let (_, row) = mpmath_rows("offset").find(|(key, _)| *key == name).unwrap();
    let [xm, ym, sx, sy, radius, expected] = row[..] else {
        panic!("{name}")
    };
    let pc = alfano::alfano_2005([xm, ym], [sx, sy], radius);
    within(name, pc, expected, TANGENT_BOUND);
}

#[test]
fn off_axis_disk_tangencies_match_the_reference() {
    check_offset_tangent("off-axis");
    check_offset_tangent("oblique-edge");
}

#[test]
fn steep_oblique_disk_tangency_matches_the_reference() {
    // 52.5² + 44² = 68.5² exactly. At the mean, the fallback chord is one
    // ulp short of 44 m, while each x displacement is below one ulp of 52.5 m.
    check_offset_tangent("steep-oblique-edge");
}

#[test]
fn oblique_disk_tangency_with_major_axis_spread_matches_the_reference() {
    check_offset_tangent("oblique-major-spread");
}

#[test]
fn oblique_disk_tangency_with_narrow_minor_axis_matches_the_reference() {
    // The squared mean equals the squared radius. The half-plane estimate
    // has zero cutoff and the curvature contributes less than 4e-17 to Pc.
    check_offset_tangent("oblique-narrow-minor");
}

#[test]
fn disk_tangency_preserves_a_subnormal_tail() {
    let (_, row) = mpmath_rows("offset")
        .find(|(name, _)| *name == "subnormal-tail")
        .unwrap();
    let [xm, ym, sx, sy, radius, expected] = row[..] else {
        panic!("subnormal-tail")
    };
    let pc = alfano::alfano_2005([xm, ym], [sx, sy], radius);
    assert!(expected.is_subnormal());
    assert!(pc.is_subnormal(), "{pc:e} vs {expected:e}");
    // The 60-digit rule differs from the reference by at most 1e-12
    // relative. The fused gap and chord half-length carry less than 50U
    // relative error here, giving an error below 1e-12 in the argument
    // of the normal CDF. That tail is at most 100 deviations out, so
    // its relative change is below 1.01e-10. Even eight least positive
    // binary64 values of underflow error per term, scaled by 0.008
    // after summation, contribute less than 2e-9 relative.
    within("subnormal-tail", pc, expected, 1e-8 * expected);
}

#[test]
fn major_axis_disk_tangency_matches_the_reference() {
    check_offset_tangent("major-edge");
}

fn aligned_tangent_pair(x: f64, cxx: f64, cxy: f64, cyy: f64) -> [ConjunctionState; 2] {
    [
        ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 0.0],
            covariance_km2: [[cxx, cxy, 0.0], [cxy, cyy, 0.0], [0.0; 3]],
        },
        ConjunctionState {
            position_km: [x, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 1.0],
            covariance_km2: [[0.0; 3]; 3],
        },
    ]
}

#[test]
fn foster_numerical_resolves_narrow_disks() {
    // The conditional rule differs from the 60-digit disk integral by less
    // than 1e-15 on these rows. The miss conversions can move the mean by
    // 3U R (U = 2^-53), changing the probability by at most
    // 0.4 * 3U R / sx < 3e-12, and the deviation conversions add less than 1e-14.
    // The two window bounds and the sine-substituted node give gap error at
    // most 16U R, including the fused remainders. At interior nodes the gap
    // exceeds 1e-9 km, so the chord half-length is at least sqrt(R * 1e-9),
    // and its derivative in the gap is at most R / sqrt(R * 1e-9). The two
    // Gaussian CDFs have slopes at most 0.4 / sy each (sy >= 0.004 km).
    // This gives less than 3.2e-11 in chord probability. The normalized node
    // error is below 16U * 39, and the normal density has slope below 0.25.
    // Over a window at most 78 wide, node and density errors add less than
    // 2e-12 in probability. Weight, CDF evaluation, and compensated summation
    // add less than 1e-12.
    const CONDITIONAL_ABSOLUTE: f64 = 5e-11;

    // On the retained polar rows let t = r/R, a = R/sx < 6.1, and
    // g = exp(-|q|²/2), where q is the offset in deviations. For fixed
    // angle, the first derivative of t g differs at the ends by at most
    // 1 + a/sqrt(e). The fourth derivative is bounded by 3a^4 + 6.4a^3,
    // using the third absolute and fourth moments of the standard normal
    // in the Fourier representation of g. Taylor expansion about each
    // midpoint gives a leading endpoint derivative difference divided by
    // 24 * 20² after summing the cells. The fourth derivative contributes
    // at most (1/1920 + 1/576)(3a^4 + 6.4a^3)/20^4 from integrating the
    // cell and approximating the difference of its endpoint derivatives.
    // For the periodic angular sum, at Im(theta) = ±0.65 the modulus of g
    // is at most M = exp((a sinh(0.65))²/2). The aliased Fourier coefficients
    // contribute at most 2M/(exp(40 * 0.65) - 1). With R²/(sx sy) <= 1.22,
    // the total bound is below 8e-4 including binary64 arithmetic.
    const POLAR_ABSOLUTE: f64 = 8e-4;

    let mut count = 0;
    for (name, row) in mpmath_rows("foster") {
        let [x, cxx, cyy, radius, expected] = row[..] else {
            panic!("{name}");
        };
        let [a, b] = aligned_tangent_pair(x, cxx, 0.0, cyy);
        let pc = collision_probability(&a, &b, radius, PcMethod::FosterNumerical).unwrap();
        assert!((0.0..=1.0).contains(&pc.pc), "{name}: {}", pc.pc);
        let bound = match name {
            "above-limit" | "wide" => POLAR_ABSOLUTE,
            _ => CONDITIONAL_ABSOLUTE,
        };
        within(name, pc.pc, expected, bound);
        count += 1;
    }
    assert_eq!(count, 9);
}

#[test]
fn foster_numerical_preserves_a_tangent_mean() {
    let mut count = 0;
    for (name, row) in mpmath_rows("foster-tangent") {
        let [ax, bx, radius, variance, expected] = row[..] else {
            panic!("{name}");
        };
        let [mut a, mut b] = aligned_tangent_pair(bx, variance, 0.0, variance);
        a.position_km[0] = ax;
        a.velocity_km_s = [0.0; 3];
        b.velocity_km_s = [0.0, 0.0, 1.0];
        let pc = collision_probability(&a, &b, radius, PcMethod::FosterNumerical).unwrap();
        assert!((0.0..=1.0).contains(&pc.pc), "{name}: {}", pc.pc);
        // The axis-aligned miss equals the radius before unit conversion.
        // Within 12 deviations on each axis the disk curvature moves the
        // half-plane cutoff by at most 144 sigma/R. With density below 0.4,
        // 116 sigma/R bounds the sum of the two curvature effects and
        // omitted tails. Allow TANGENT_BOUND for integration.
        let bound = TANGENT_BOUND + 116.0 * variance.sqrt() / radius;
        within(name, pc.pc, expected, bound);
        count += 1;
    }
    assert_eq!(count, 3);
}

#[test]
fn foster_numerical_integrates_a_small_centred_disk() {
    let (name, row) = mpmath_rows("foster-centred").next().unwrap();
    let [radius, variance, expected] = row[..] else {
        panic!("{name}");
    };
    let [mut a, mut b] = aligned_tangent_pair(0.0, variance, 0.0, variance);
    a.velocity_km_s = [0.0; 3];
    b.velocity_km_s = [0.0, 0.0, 1.0];
    let pc = collision_probability(&a, &b, radius, PcMethod::FosterNumerical).unwrap();
    assert!((0.0..=1.0).contains(&pc.pc), "{name}: {}", pc.pc);
    // In units of R the deviations are 0.5 and the nearest Simpson node is
    // more than 4.7e-6 from the edge. The half-chord is at least 0.003, so
    // its gap derivative is below 334. With U = 2^-53, the gap error of
    // 16U moves either CDF by at most 334 * 16U * 0.8. The 60-digit rule
    // differs from the isotropic closed form by less than 1e-15.
    within(name, pc.pc, expected, 3e-12);
}

fn check_tangent_screening(
    name: &str,
    pair: [ConjunctionState; 2],
    radius: f64,
    pc: f64,
    keep: bool,
) {
    let objects = pair.map(|state| CatalogStateVector {
        id: None,
        position_km: state.position_km,
        velocity_km_s: state.velocity_km_s,
        covariance_km2: state.covariance_km2,
        hard_body_radius_km: radius / 2.0,
    });
    let options = CatalogScreeningOptions {
        pc_threshold: 0.1,
        ..CatalogScreeningOptions::default()
    };
    let rows = screen_state_vector_catalog(&objects, options);
    assert_eq!(rows.len(), usize::from(keep), "{name}");
    if let Some(row) = rows.first() {
        let collision = row.collision.unwrap();
        assert_eq!(collision.method, PcMethod::Alfano2005);
        bits(name, "screening Pc", &[collision.probability.pc], &[pc]);
    }
}

#[test]
fn screening_keeps_narrow_disk_tangencies() {
    for name in ["on-1e-38", "on-1e-14"] {
        let (_, row) = mpmath_rows("tangent")
            .find(|(key, _)| *key == name)
            .unwrap();
        let [xm, radius, variance, expected] = row[..] else {
            panic!("{name}")
        };
        let radius = radius / 1000.0;
        let [a, b] = aligned_tangent_pair(xm / 1000.0, variance, 0.0, variance);
        let pc = collision_probability(&a, &b, radius, PcMethod::Alfano2005).unwrap();
        within(name, pc.pc, expected, TANGENT_BOUND);
        check_tangent_screening(name, [a, b], radius, pc.pc, true);
    }
}

#[test]
fn screening_resolves_offset_disk_tangencies() {
    let mut count = 0;
    for (name, row) in mpmath_rows("encounter") {
        let [x, cxx, cxy, cyy, radius, expected] = row[..] else {
            panic!("{name}")
        };
        let [a, b] = aligned_tangent_pair(x, cxx, cxy, cyy);
        let pc = collision_probability(&a, &b, radius, PcMethod::Alfano2005).unwrap();
        let keep = name == "major-edge";
        assert_eq!(expected >= 0.1, keep, "{name}");
        check_tangent_screening(name, [a, b], radius, pc.pc, keep);
        // The aligned frame leaves the covariance entries and the single
        // miss component unchanged apart from the unit conversion. For the
        // off-axis row, (d - a) / (2b) is about 31 and its subtraction from
        // sqrt(1 + t^2) costs up to 256U radians in the rotation. With
        // |ym| / R < 0.016, the normal shift plus the chord's response to
        // the transverse shift is below 12U R, including the metre conversion
        // and sine and cosine. With sx = 1e-4 m and density below 0.4, that
        // contributes less than 5e-10 to Pc. The eigensolve and square roots
        // contribute less than 1e-13 for these well-separated variances.
        // At the major-axis edge x and R have identical metre conversions,
        // and cos(pi/2) leaves a transverse mean below 5e-15 m, whose squared
        // contribution to the normalized chord gap is below 2e-23.
        let bound = if keep { TANGENT_BOUND } else { 1e-9 };
        within(name, pc.pc, expected, bound);
        count += 1;
    }
    assert_eq!(count, 2);
}

#[test]
fn rank_one_covariance_keeps_its_determinant_variance() {
    // The primary's position covariance is u u^T km^2 with
    // u = (0.6 cos t, 0.6 sin t, 0.8), the secondary's is zero, the miss is
    // zero and the relative velocity is along +Z. The encounter-plane
    // covariance is rank one in exact arithmetic; its stored entries leave a
    // minor eigenvalue of order 1e-12 m^2 of either sign. Hipparchus sets the
    // minor variance to zero in every row.
    //
    // The variance is then the determinant over the major variance. The
    // split products give the determinant within u|det| + 4u^2(ad + b^2),
    // and the major variance is within 4u, so the variance is within 8u
    // relative plus 4u^2(ad + b^2)/high. The square root and the square in
    // the check add 3u. A negative determinant is a zero dispersion.
    //
    // The probability for R = 20 m comes from the conditional integral, or
    // from the line integral at zero dispersion, within CONDITIONAL_BOUND.
    // The major deviation is within 3u and moves the probability by no more.
    let mut determinant_cases = 0;
    for (name, row) in mpmath_rows("rank") {
        let [u0, u1, minor, expected] = row[..] else {
            panic!("{name}")
        };
        let u = [u0, u1, 0.8];
        let a = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 0.0],
            covariance_km2: std::array::from_fn(|i| std::array::from_fn(|j| u[i] * u[j])),
        };
        let b = ConjunctionState {
            position_km: a.position_km,
            velocity_km_s: [7.5, 0.0, 1.0],
            covariance_km2: [[0.0; 3]; 3],
        };
        let geometry = Geometry::new(
            a.position_km,
            a.velocity_km_s,
            b.position_km,
            b.velocity_km_s,
        )
        .unwrap();
        let (cov, miss, _) = geometry.orbital_plane(&a, &b);
        let [x, y, z] = [u0 * u0 * 1e6, u0 * u1 * 1e6, u1 * u1 * 1e6];
        bits(name, "plane covariance", cov.as_flattened(), &[x, y, y, z]);
        assert_eq!(plane::variances(x, y, z)[0].to_bits(), 0, "{name}");
        let (sigmas, _) = plane::principal_components(cov, miss, 1e-15);
        if minor > 0.0 {
            determinant_cases += 1;
            #[allow(clippy::disallowed_methods)] // literal exponent
            let bound = 11.0 * U * minor + 4.0 * U * U * (x * z + y * y) / sigmas[1].powi(2);
            within(name, sigmas[0] * sigmas[0], minor, bound);
        } else {
            assert_eq!(sigmas[0].to_bits(), 0, "{name}");
        }
        let pc = collision_probability(&a, &b, 0.02, PcMethod::Alfano2005)
            .unwrap()
            .pc;
        within(name, pc, expected, (CONDITIONAL_BOUND + 3.0 * U) * expected);
    }
    assert_eq!(determinant_cases, 5);
}

/// The line rows' primary covariance is w w^T km^2, exactly rank one, with
/// variance sigma^2 = 562500 m^2 along w. Each plane rotation forms its
/// three-term products of a rank-one matrix within 6u sigma^2 per entry
/// and carries the earlier error, of Frobenius norm at most 18u sigma^2,
/// unchanged; a linear map keeps a rank-one matrix rank one. So every plane
/// entry is within 30u sigma^2 = 1.9e-9 m^2 of a rank-one matrix, and the
/// minor variance M, from Hipparchus or the determinant, is below 2e-9 m^2.
///
/// M moves the chord probability C at minor offset x by M |C''(x)| / 2 to
/// first order. With R = 20 m against sigma = 750 m, C is proportional to
/// the half-length h = sqrt(R^2 - x^2) within h^2 / sigma^2, so |C''/C| is
/// at most 1.01 R^2 / h^4: 2.5e-3 m^-2 on the x rows (x = 0) and 5.8e-3 m^-2
/// on the z rows (x = 11.72 m, h = 16.2 m). That is 5.8e-12 relative. The
/// major deviation is within 20u, and the probability moves by no more; the
/// rotated miss within 4u moves it by 2u; the rounding of the integral is
/// within CONDITIONAL_BOUND.
const LINE_BOUND: f64 = 6e-12;

#[test]
fn singular_plane_covariances_take_the_line_or_point_integral() {
    // The covariance lies along the encounter frame's x axis, its z axis or
    // the relative velocity, for four primary states. Rounding leaves the
    // plane covariance's vanishing entries of order 1e-11 m^2 with either
    // sign, and Orekit's rotation angle is NaN wherever the product of the
    // diagonal entries is negative. In the point rows the major deviation is
    // below 1e-4 m and the miss is more than 3 m from the edge, so the
    // probability is exactly 1 or 0.
    let mut rows = 0;
    let mut negative = 0;
    for (name, row) in mpmath_rows("line") {
        let vector = |i: usize| -> [f64; 3] { std::array::from_fn(|j| row[3 * i + j]) };
        let [r1, v1, r2, v2, w] = [0, 1, 2, 3, 4].map(vector);
        let [radius, expected] = [row[15], row[16]];
        let a = ConjunctionState {
            position_km: r1,
            velocity_km_s: v1,
            covariance_km2: std::array::from_fn(|i| std::array::from_fn(|j| w[i] * w[j])),
        };
        let b = ConjunctionState {
            position_km: r2,
            velocity_km_s: v2,
            covariance_km2: [[0.0; 3]; 3],
        };
        let geometry = Geometry::new(r1, v1, r2, v2).unwrap();
        let ([[x, y], [_, z]], _, _) = geometry.orbital_plane(&a, &b);
        if y.abs() > 1e-15 && x * z < 0.0 {
            negative += 1;
        }
        for method in [PcMethod::FosterEqualArea, PcMethod::FosterNumerical] {
            let pc = collision_probability(&a, &b, radius, method).unwrap().pc;
            assert!((0.0..=1.0).contains(&pc), "{name} {method:?} {pc:e}");
        }
        let pc = collision_probability(&a, &b, radius, PcMethod::Alfano2005)
            .unwrap()
            .pc;
        let bound = if expected == 0.0 || expected == 1.0 {
            0.0
        } else {
            (LINE_BOUND + CONDITIONAL_BOUND) * expected
        };
        within(name, pc, expected, bound);
        rows += 1;
    }
    assert_eq!((rows, negative), (16, 10));
}

#[test]
fn overflowing_metre_norms_keep_the_unscaled_quotients() {
    // Scaling both positions, or both velocities, by 2^k scales every metre
    // component by 2^k without rounding. The axes are normalized and keep
    // Orekit's bits; its relative state, miss distance and speed scale by
    // 2^k. From about 1.3e151 km or km/s the sums of squared metre components
    // overflow, and the scaled quotients remain. At 2^1005 the positions'
    // metre components overflow as well, while their differences do not.
    // The relative position is then carried divided by 2^16 and scaled back,
    // and the primary's TNW axes come from its position scaled by 2^-1017,
    // which keeps those bits. The orbital covariance, and so the principal
    // deviations, keep Orekit's bits in every row.
    let c = cases().find(|case| case.name == "omitron-0.02").unwrap();
    let [k505, k650, k1005] = [505, 650, 1005].map(|k| crate::astro::math::powi(2.0, k));
    for (far, fast) in [
        (k505, 1.0),
        (1.0, k505),
        (k650, 1.0),
        (1.0, k650),
        (k1005, 1.0),
    ] {
        let k = fast_math::get_exponent(far * fast);
        let [a, b] = c.objects.map(|state| ConjunctionState {
            position_km: state.position_km.map(|x| x * far),
            velocity_km_s: state.velocity_km_s.map(|v| v * fast),
            ..state
        });
        let frame = encounter_frame(
            a.position_km,
            a.velocity_km_s,
            b.position_km,
            b.velocity_km_s,
        )
        .unwrap();
        let name = format!("2^{k} x {far:e}, v {fast:e}");
        bits(&name, "x", &frame.x_hat, &c.axes[0]);
        bits(&name, "y", &frame.y_hat, &c.axes[1]);
        bits(&name, "z", &frame.z_hat, &c.axes[2]);
        bits(
            &name,
            "dr",
            &frame.relative_position_km,
            &c.position.map(|x| x * far),
        );
        bits(
            &name,
            "dv",
            &frame.relative_velocity_km_s,
            &c.velocity.map(|v| v * fast),
        );
        bits(
            &name,
            "geometry",
            &[frame.miss_km, frame.relative_speed_km_s],
            &[c.miss_speed[0] * far, c.miss_speed[1] * fast],
        );
        for method in [
            PcMethod::FosterEqualArea,
            PcMethod::FosterNumerical,
            PcMethod::Alfano2005,
        ] {
            let pc = collision_probability(&a, &b, c.radius, method).unwrap();
            bits(
                &name,
                "reported geometry",
                &[pc.miss_km, pc.relative_speed_km_s],
                &[frame.miss_km, frame.relative_speed_km_s],
            );
            bits(
                &name,
                "reported sigmas",
                &[pc.sigma_x_km, pc.sigma_z_km],
                &[c.sigmas[1] / 1000.0, c.sigmas[0] / 1000.0],
            );
            if far > 1.0 {
                assert_eq!(pc.pc.to_bits(), 0, "{name}");
            }
        }
    }
}

#[test]
fn overflowing_absolute_states_keep_their_relative_state() {
    // Positions, or velocities, of 1e306 km or km/s have metre components
    // above the binary64 range, while their differences of 0.01 km or
    // 7.5 km/s do not. Orekit cannot represent them. The differences are
    // taken with both components divided by 2^16 and scaled back, and the
    // primary's TNW axes from its position and velocity scaled into
    // [1, 2) km or km/s, which
    // leaves the bits of the relative state and of those axes as they are
    // for the same states with the large component scaled by 2^-1004 or
    // 2^-1014. Every output therefore equals the output there, where the
    // reference arithmetic stays in range.
    let state = |position_km, velocity_km_s| ConjunctionState {
        position_km,
        velocity_km_s,
        covariance_km2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    let pairs = |x: f64, v: f64| {
        [
            [
                state([x, 0.0, 0.0], [0.0, 0.0, 7.5]),
                state([x, 0.01, 0.0], [0.0, 0.0, -7.5]),
            ],
            [
                state([0.0, 7000.0, 0.0], [v, 0.0, 0.0]),
                state([0.0, 7000.0, 0.01], [v, 7.5, 0.0]),
            ],
        ]
    };
    let far = 1e306;
    let reduced = pairs(fast_math::scalb(far, -1004), fast_math::scalb(far, -1014));
    for ([a, b], [c, d]) in pairs(far, far).into_iter().zip(reduced) {
        let frame = |s: &ConjunctionState, t: &ConjunctionState| {
            encounter_frame(
                s.position_km,
                s.velocity_km_s,
                t.position_km,
                t.velocity_km_s,
            )
            .unwrap()
        };
        let [f, g] = [frame(&a, &b), frame(&c, &d)];
        let outputs = |f: EncounterFrame| {
            [
                f.x_hat,
                f.y_hat,
                f.z_hat,
                f.relative_position_km,
                f.relative_velocity_km_s,
                [f.miss_km, f.relative_speed_km_s, 0.0],
            ]
        };
        bits(
            "1e306",
            "frame",
            outputs(f).as_flattened(),
            outputs(g).as_flattened(),
        );
        for method in [
            PcMethod::FosterEqualArea,
            PcMethod::FosterNumerical,
            PcMethod::Alfano2005,
        ] {
            let [p, q] = [(&a, &b), (&c, &d)].map(|(s, t)| {
                let pc = collision_probability(s, t, 0.02, method).unwrap();
                [
                    pc.pc,
                    pc.miss_km,
                    pc.relative_speed_km_s,
                    pc.sigma_x_km,
                    pc.sigma_z_km,
                ]
            });
            bits("1e306", "collision probability", &p, &q);
        }
    }
}

const METHODS: [PcMethod; 3] = [
    PcMethod::FosterEqualArea,
    PcMethod::FosterNumerical,
    PcMethod::Alfano2005,
];

fn isotropic(position_km: [f64; 3], velocity_km_s: [f64; 3], variance: f64) -> ConjunctionState {
    ConjunctionState {
        position_km,
        velocity_km_s,
        covariance_km2: [
            [variance, 0.0, 0.0],
            [0.0, variance, 0.0],
            [0.0, 0.0, variance],
        ],
    }
}

/// The relative position's and the plane covariance's power-of-two shifts.
fn shifts([a, b]: [ConjunctionState; 2]) -> [i32; 2] {
    let geometry = Geometry::new(
        a.position_km,
        a.velocity_km_s,
        b.position_km,
        b.velocity_km_s,
    )
    .unwrap();
    [geometry.position_shift, geometry.orbital_plane(&a, &b).2]
}

/// The frame and every method's result, with lengths, speeds and deviations
/// multiplied by 2^length, 2^speed and 2^sigma.
fn scaled_outputs(
    [a, b]: [ConjunctionState; 2],
    radius: f64,
    [length, speed, sigma]: [i32; 3],
) -> Vec<f64> {
    let frame = encounter_frame(
        a.position_km,
        a.velocity_km_s,
        b.position_km,
        b.velocity_km_s,
    )
    .unwrap();
    let up = fast_math::scalb;
    let mut outputs = [frame.x_hat, frame.y_hat, frame.z_hat].concat();
    outputs.extend(frame.relative_position_km.map(|x| up(x, length)));
    outputs.extend(frame.relative_velocity_km_s.map(|v| up(v, speed)));
    outputs.extend([
        up(frame.miss_km, length),
        up(frame.relative_speed_km_s, speed),
    ]);
    for method in METHODS {
        let pc = collision_probability(&a, &b, radius, method).unwrap();
        outputs.extend([
            pc.pc,
            up(pc.miss_km, length),
            up(pc.relative_speed_km_s, speed),
            up(pc.sigma_x_km, sigma),
            up(pc.sigma_z_km, sigma),
        ]);
    }
    outputs
}

#[test]
fn rank_two_covariance_sum_preserves_the_plane_distribution() {
    // a a^T + b b^T is exactly representable and has determinant zero.
    // The two vectors have independent XY projections, so both plane
    // deviations and the probability at this finite offset are positive.
    let [a, b] = [[301.0, 603.0, 303.0], [605.0, 301.0, 906.0]].map(|v| {
        let w = v.map(|x| x / 64.0);
        std::array::from_fn(|i| std::array::from_fn(|j| w[i] * w[j]))
    });
    let a = ConjunctionState {
        covariance_km2: a,
        ..isotropic([0.0, -7000.0, 0.0], [7.5, 0.0, 0.0], 1.0)
    };
    let b = ConjunctionState {
        covariance_km2: b,
        ..isotropic([0.01, -7000.0, 0.0], [7.5, 0.0, 1.0], 1.0)
    };
    for method in METHODS {
        let result = collision_probability(&a, &b, 0.02, method).unwrap();
        assert!(result.sigma_x_km >= result.sigma_z_km && result.sigma_z_km > 0.0);
        assert!(result.pc > 0.0 && result.pc <= 1.0, "{method:?}");
    }
}

#[test]
fn combined_covariance_rejects_a_determinant_below_tolerance() {
    // At yy = 16.5625 the determinant is zero. Decreasing yy by 2^-48
    // changes it by -91.44140625 * 2^-48 km^6. Each input is within the
    // -1e-12 km^6 allowance. The sum has eight times that determinant.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let covariance_km2 = [
        [13.8125, 0.0625, -6.375],
        [0.0625, 16.5625 - 2.0_f64.powi(-48), -10.5],
        [-6.375, -10.5, 9.5625],
    ];
    let a = ConjunctionState {
        covariance_km2,
        ..isotropic([0.0, -7000.0, 0.0], [7.5, 0.0, 0.0], 1.0)
    };
    let b = ConjunctionState {
        covariance_km2,
        ..isotropic([0.01, -7000.0, 0.0], [7.5, 0.0, 1.0], 1.0)
    };
    for method in METHODS {
        assert_eq!(
            collision_probability(&a, &b, 0.02, method),
            Err(ConjunctionError::NotPositive {
                field: "combined_covariance_km2",
            }),
            "{method:?}"
        );
    }
}

#[test]
fn overflowing_covariance_sum_along_the_normal_keeps_the_finite_projection() {
    // The aligned plane discards the Z variance exactly. Every output must
    // agree with the same encounter with ordinary variance along Z.
    let encounter = |z| {
        [[0.0, 0.0], [0.01, 1.0]].map(|[x, vz]| ConjunctionState {
            covariance_km2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, z]],
            ..isotropic([x, -7000.0, 0.0], [7.5, 0.0, vz], 1.0)
        })
    };
    bits(
        "large normal variance",
        "outputs",
        &scaled_outputs(encounter(1e308), 0.02, [0, 0, 0]),
        &scaled_outputs(encounter(1.0), 0.02, [0, 0, 0]),
    );
}

#[test]
fn overflowing_kilometre_norm_after_metre_conversion_erases_the_difference() {
    // Scaling both velocities by 2^600 still produces equal metre products.
    // The kilometre difference is exactly 2^561 km/s, so its square overflows.
    let encounter = |k| {
        [(7000.0, 10000.000000000038), (7000.01, 10000.00000000004)]
            .map(|(x, vy)| isotropic([x, 0.0, 0.0], [0.0, vy * k, 0.0], 1.0))
    };
    #[allow(clippy::disallowed_methods)] // literal exponent
    let subject = encounter(2.0_f64.powi(600));
    assert_eq!(
        difference_m(subject[0].velocity_km_s, subject[1].velocity_km_s).0,
        [0.0; 3]
    );
    let outputs = scaled_outputs(subject, 0.02, [0, 0, 0]);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let expected_561 = 2.0_f64.powi(561);
    assert_eq!(outputs[16].to_bits(), expected_561.to_bits());
    bits(
        "large kilometre difference",
        "outputs",
        &outputs,
        &scaled_outputs(encounter(1.0), 0.02, [0, 600, 0]),
    );
}

#[test]
fn overflowing_relative_states_keep_their_frame() {
    // Regression lock for states outside Orekit's metre range. Along-track
    // separations of 1e306 to 1e308 km, and relative speeds of
    // 2e306 and 1e308 km/s, have metre components above the binary64 range.
    // The relative position or velocity is then carried divided by 2^16 and
    // its lengths are scaled back. That leaves every rounding as it is for
    // the same encounter with all positions and the radius divided by 2^20
    // and the covariances by 2^40, or with all velocities divided by 2^1000,
    // where the reference arithmetic stays in range. The axes and
    // probabilities keep its bits, and the lengths, deviations and speeds
    // are its values times those powers of two.
    //
    // The encounter rotation's rounding leaks about 3e-16 of the along-track
    // separation into the miss, as Orekit's formula does wherever the cross
    // product is nonzero, so the probabilities at those separations are 0.
    // At 1e305 km across the track, the metre component is finite but
    // doubling it in the quaternion rotation overflows before subtraction.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let k = 2.0_f64.powi(-20);
    for (along, cross) in [
        (0.0, 1e305),
        (1e306, 0.0),
        (1e306, 0.01),
        (1e307, 0.0),
        (1e307, 0.01),
        (1e308, 0.0),
        (1e308, 0.01),
    ] {
        let name = format!("separation {along:e} km, cross-track {cross} km");
        let encounter = |k: f64| {
            [
                isotropic([7000.0 * k, 0.0, 0.0], [0.0, 7.5, 0.0], k * k),
                isotropic(
                    [(7000.0 + cross) * k, along * k, 0.0],
                    [0.0, -7.5, 0.0],
                    k * k,
                ),
            ]
        };
        let [subject, twin] = [encounter(1.0), encounter(k)];
        assert_eq!(shifts(subject), [16, 0], "{name}");
        assert_eq!(shifts(twin), [0, 0], "{name}");
        let outputs = scaled_outputs(subject, 0.02, [0, 0, 0]);
        let expected = scaled_outputs(twin, 0.02 * k, [20, 0, 20]);
        bits(&name, "outputs", &outputs, &expected);
        for (i, method) in METHODS.iter().enumerate() {
            assert_eq!(outputs[17 + 5 * i].to_bits(), 0, "{name} {method:?}");
        }
    }
    #[allow(clippy::disallowed_methods)] // literal exponent
    let k = 2.0_f64.powi(-1000);
    for speed in [1e306, 5e307] {
        let name = format!("relative speed {:e} km/s", 2.0 * speed);
        let encounter = |k: f64| {
            [
                isotropic([7000.0, 0.0, 0.0], [0.0, -speed * k, 0.0], 1.0),
                isotropic([7000.01, 0.0, 0.0], [0.0, speed * k, 0.0], 1.0),
            ]
        };
        let outputs = scaled_outputs(encounter(1.0), 0.02, [0, 0, 0]);
        let expected = scaled_outputs(encounter(k), 0.02, [0, 1000, 0]);
        bits(&name, "outputs", &outputs, &expected);
        assert!(outputs[17] > 0.0, "{name}");
    }
    // Where r2 - r1, v2 - v1, the speed or the miss distance is not finite in
    // kilometres, the refusal names that output.
    let head_on = [[0.0, 7.5, 0.0], [0.0, -7.5, 0.0]];
    for (r, v, field) in [
        (
            [[7000.0, -1e308, 0.0], [7000.0, 1e308, 0.0]],
            head_on,
            "frame.relative_position_km",
        ),
        (
            [[7000.0, 0.0, 0.0], [7000.01, 0.0, 0.0]],
            [[0.0, -1e308, 0.0], [0.0, 1e308, 0.0]],
            "frame.relative_velocity_km_s",
        ),
        (
            [[7000.0, 0.0, 0.0], [7000.01, 0.0, 0.0]],
            [[0.0; 3], [0.0, 1.5e308, 1.5e308]],
            "frame.relative_speed_km_s",
        ),
        (
            [[-7.5e307, 0.0, -7.5e307], [7.5e307, 0.0, 7.5e307]],
            head_on,
            "frame.miss_km",
        ),
    ] {
        let refusal = ConjunctionError::NonFinite { field };
        assert_eq!(encounter_frame(r[0], v[0], r[1], v[1]), Err(refusal));
        let [a, b] = [0, 1].map(|i| isotropic(r[i], v[i], 1.0));
        for method in METHODS {
            assert_eq!(
                collision_probability(&a, &b, 0.02, method),
                Err(refusal),
                "{field} {method:?}"
            );
        }
    }
}

#[test]
fn overflowing_covariances_keep_their_deviations() {
    // Regression lock for covariances outside Orekit's square-metre range.
    // Isotropic covariances of 1e302 km^2, whose sum overflows in m^2, and of
    // 1e303 km^2, whose metre values overflow, are divided by 2^32 before the
    // conversion, and the principal deviations are multiplied by 2^16 at the
    // end. That leaves every rounding as it is for the same encounter with
    // all positions and the radius divided by 2^8 and the covariances by
    // 2^16, where the reference arithmetic stays in range. The axes and
    // probabilities keep its bits, and the miss and deviations are its
    // values times 2^8.
    //
    // In the last row the axes are exact, and the plane covariance has equal
    // diagonal entries and an off-diagonal entry of 1e-9 m^2, above Orekit's
    // zero threshold of 1e-15 m^2, so the miss is rotated by -pi/4. Divided
    // by 2^32 that entry is below 1e-15, so the threshold is divided with it.
    // The miss and radius are comparable to the deviations, so the rotation
    // changes the probabilities.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let k = 2.0_f64.powi(-8);
    let along = [[0.0, 7.5, 0.0], [0.0, -7.5, 0.0]];
    for (name, r, v, c, e, radius) in [
        (
            "1e302",
            [[7000.0, 0.0, 0.0], [7000.01, 0.0, 0.0]],
            along,
            1e302,
            0.0,
            0.02,
        ),
        (
            "1e303",
            [[7000.0, 0.0, 0.0], [7000.01, 0.0, 0.0]],
            along,
            1e303,
            0.0,
            0.02,
        ),
        (
            "threshold",
            [[0.0, -7000.0, 0.0], [3e151, -7000.0, 0.0]],
            [[7.5, 0.0, 0.0], [7.5, 0.0, 15.0]],
            1e303,
            1e-15,
            1e151,
        ),
    ] {
        let encounter = |k: f64| {
            let cov = |e: f64| {
                [[c, e, 0.0], [e, c, 0.0], [0.0, 0.0, c]].map(|row| row.map(|x| x * k * k))
            };
            [(0, e), (1, 0.0)].map(|(i, e)| ConjunctionState {
                position_km: r[i].map(|x| x * k),
                velocity_km_s: v[i],
                covariance_km2: cov(e),
            })
        };
        let [subject, twin] = [encounter(1.0), encounter(k)];
        assert_eq!(shifts(subject), [0, 32], "{name}");
        assert_eq!(shifts(twin), [0, 0], "{name}");
        if e > 0.0 {
            let [a, b] = subject;
            let geometry = Geometry::new(
                a.position_km,
                a.velocity_km_s,
                b.position_km,
                b.velocity_km_s,
            )
            .unwrap();
            let ([[x, y], [_, z]], _, _) = geometry.orbital_plane(&a, &b);
            assert_eq!(x.to_bits(), z.to_bits(), "{name}");
            assert!(y < plane::ZERO_THRESHOLD_M2, "{name}");
            assert!(fast_math::scalb(y, 32) > plane::ZERO_THRESHOLD_M2, "{name}");
        }
        bits(
            name,
            "outputs",
            &scaled_outputs(subject, radius, [0, 0, 0]),
            &scaled_outputs(twin, radius * k, [8, 0, 8]),
        );
    }
}

#[test]
fn relative_velocity_covariance_gives_a_point_in_the_encounter_plane() {
    // Orekit divides by zero dispersion for a point. Since v2 - v1 = 10w,
    // w w^T projects to zero. The transverse separation is [4, 2, -4]/512
    // km, with norm 6/512 km inside the 0.02 km disk at every translation.
    let w = [0.25, 0.5, 0.5];
    for y in 0..1000 {
        let a = ConjunctionState {
            covariance_km2: w.map(|wi| w.map(|wj| wi * wj)),
            ..isotropic([7000.0, f64::from(y), 301.0], [1.25, 7.5, -0.5], 0.0)
        };
        let b = isotropic(
            [
                7000.0 + 5.0 / 512.0,
                f64::from(y) + 4.0 / 512.0,
                301.0 - 2.0 / 512.0,
            ],
            [3.75, 12.5, 4.5],
            0.0,
        );
        for method in METHODS {
            let name = format!("Y translation {y} km, {method:?}");
            let pc = collision_probability(&a, &b, 0.02, method)
                .unwrap_or_else(|error| panic!("{name}: {error:?}"));
            bits(
                &name,
                "point",
                &[pc.pc, pc.sigma_x_km, pc.sigma_z_km],
                &[1.0, 0.0, 0.0],
            );
        }
    }
}

#[test]
fn transverse_variance_survives_an_along_velocity_covariance() {
    let w = [0.25, 0.5, 0.5];
    #[allow(clippy::disallowed_methods)] // literal exponent
    let unit = 2.0_f64.powi(-33);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let sigma = 2.0_f64.powi(-30);
    for y in [0.0, 204.0] {
        let a = ConjunctionState {
            covariance_km2: w.map(|wi| w.map(|wj| wi * wj)),
            ..isotropic([7000.0, y, 301.0], [1.25, 7.5, -0.5], 0.0)
        };
        let b = isotropic(
            [7000.0 + 5.0 * unit, y + 4.0 * unit, 301.0 - 2.0 * unit],
            [3.75, 12.5, 4.5],
            sigma * sigma,
        );
        for method in METHODS {
            let pc = collision_probability(&a, &b, 2.0 * sigma, method).unwrap();
            let name = format!("Y translation {y} km, {method:?}");
            // The primary projects to zero, leaving only the isotropic variance.
            bits(
                &name,
                "deviations",
                &[pc.sigma_x_km, pc.sigma_z_km],
                &[sigma; 2],
            );
            if method == PcMethod::Alfano2005 {
                // At a miss of 0.75 deviations, the disk contains a disk of
                // radius 1.25 centred on the mean and fits in the half-plane
                // 1.25 deviations from the mean. The bounds are
                // 1 - exp(-1.25²/2) > 0.54 and Φ(1.25) < 0.895 (mpmath).
                assert!((0.54..0.895).contains(&pc.pc), "{name}: {}", pc.pc);
            }
        }
    }
}

#[test]
fn projected_variances_below_binary64_keep_their_deviations() {
    let c = f64::from_bits(1);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let t = 2.0_f64.powi(-22);
    let w = [1.0 / t, 1.0, 0.0];
    let a = ConjunctionState {
        covariance_km2: w.map(|wi| w.map(|wj| c * wi * wj)),
        ..isotropic([7000.0, 0.0, 0.0], [0.0; 3], 0.0)
    };
    let b = ConjunctionState {
        covariance_km2: [[c, 0.0, 0.0], [0.0; 3], [0.0; 3]],
        ..isotropic(a.position_km, [1.0, t, t * t], 0.0)
    };
    // Removing multiples of [1,t,t²] gives the equivalent vectors
    // [0,0,-t] and [0,-t,-t²]. In units of t² c their projected Gram
    // matrix has diagonal entries within 2t² of 1 and coupling below 2t.
    // Thus both deviations lie within 2^-20 of t sqrt(c), relatively.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let sigma = 2.0_f64.powi(-559);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let error = 2.0_f64.powi(-20);
    for method in METHODS {
        let pc = collision_probability(&a, &b, sigma / 2.0, method).unwrap();
        for deviation in [pc.sigma_x_km, pc.sigma_z_km] {
            assert!(
                (deviation / sigma - 1.0).abs() < error,
                "{method:?}: {pc:?}"
            );
        }
        if method == PcMethod::Alfano2005 {
            // An inscribed square and a containing strip bound the disk
            // mass by erf(0.25/(1+error))² > 0.07 and
            // erf(0.5/(sqrt(2)*(1-error))) < 0.4 (mpmath).
            assert!((0.07..0.4).contains(&pc.pc), "{pc:?}");
        }
    }
}

#[test]
fn recovered_transverse_covariance_rotates_the_miss() {
    #[allow(clippy::disallowed_methods)] // literal exponent
    let k = 2.0_f64.powi(-7);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let unit = 2.0_f64.powi(-33);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let sigma = 2.0_f64.powi(-37);
    let w = [0.25, 0.5, 0.5];
    let a = ConjunctionState {
        covariance_km2: w.map(|wi| w.map(|wj| wi * wj)),
        ..isotropic([7000.0 * k, 0.0, 301.0 * k], [1.25, 7.5, -0.5], 0.0)
    };
    let mut b = isotropic(
        [
            (7000.0 + 5.0 * unit) * k,
            4.0 * unit * k,
            (301.0 - 2.0 * unit) * k,
        ],
        [3.75, 12.5, 4.5],
        sigma * sigma,
    );
    b.covariance_km2[0][0] *= 10.0;
    let pc = collision_probability(&a, &b, 2.0 * sigma, PcMethod::Alfano2005).unwrap();
    // Regression lock for Alfano's probability with the recovered axes.
    // In units of sigma the deviations are 1 and 3. The major axis is the
    // projection of the ECI X axis, giving a miss of 3 sqrt(2)/8 along
    // each principal axis and a disk of radius 2.
    assert_eq!(pc.pc.to_bits(), 0x3fd9_4b1f_5731_fa95);
    bits(
        "recovered axes",
        "deviations",
        &[pc.sigma_x_km, pc.sigma_z_km],
        &[3.0 * sigma, sigma],
    );
}

#[test]
fn point_collision_includes_the_hard_body_boundary() {
    // Orekit divides by zero dispersion. The relative velocity is along Z
    // and the separation is along X, so the miss is the X separation. The
    // closed disk contains the point at the radius in both orientations.
    let radius = 0.015625;
    for (name, a, b, expected) in [
        (
            "boundary",
            isotropic([7000.0, 0.0, 301.0], [1.0, 7.5, 0.0], 0.0),
            isotropic([7000.015625, 0.0, 301.0], [1.0, 7.5, 1.0], 0.0),
            1.0,
        ),
        (
            "outside",
            isotropic([7000.0, 0.0, 301.0], [1.0, 7.5, 0.0], 0.0),
            isotropic(
                [7000.015625_f64.next_up(), 0.0, 301.0],
                [1.0, 7.5, 1.0],
                0.0,
            ),
            0.0,
        ),
        (
            "aligned boundary",
            isotropic([0.0, -7000.0, 0.0], [7.5, 0.0, 0.0], 0.0),
            isotropic([radius, -7000.0, 0.0], [7.5, 0.0, 1.0], 0.0),
            1.0,
        ),
    ] {
        for method in METHODS {
            let pc = collision_probability(&a, &b, radius, method).unwrap();
            let name = format!("{name}, {method:?}");
            if expected == 1.0 {
                bits(&name, "miss", &[pc.miss_km], &[radius]);
            } else {
                assert!(pc.miss_km > radius, "{name}");
            }
            bits(
                &name,
                "point",
                &[pc.pc, pc.sigma_x_km, pc.sigma_z_km],
                &[expected, 0.0, 0.0],
            );
        }
    }
}

#[test]
fn point_containment_survives_miss_norm_underflow() {
    // Orekit divides by zero dispersion. The miss is the X separation
    // because the relative velocity is along Z. Its square in metres
    // underflows, but the disk contains the point only at the larger radius.
    let a = isotropic([0.0, -7000.0, 0.0], [7.5, 0.0, 0.0], 0.0);
    let b = isotropic([1e-180, -7000.0, 0.0], [7.5, 0.0, 1.0], 0.0);
    for (radius, expected) in [(5e-181, 0.0), (2e-180, 1.0)] {
        for method in METHODS {
            let pc = collision_probability(&a, &b, radius, method).unwrap();
            let name = format!("{radius:e} km, {method:?}");
            bits(
                &name,
                "point",
                &[pc.pc, pc.sigma_x_km, pc.sigma_z_km],
                &[expected, 0.0, 0.0],
            );
        }
    }
}

#[test]
fn point_containment_preserves_the_metre_boundary_after_underflow() {
    let radius = f64::from_bits(0x1cf0_0000_0000_000b);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let offset = 2.0_f64.powi(-603) / 1000.0;
    let b = isotropic([radius, -7000.0, 0.0], [7.5, 0.0, 1.0], 0.0);
    // Orekit divides by zero dispersion. The X separation in metres is
    // the miss. Adding the offset increases it by one binary64 step,
    // although converting back to kilometres erases the difference.
    for (x, expected) in [(0.0, 1.0), (-offset, 0.0)] {
        let a = isotropic([x, -7000.0, 0.0], [7.5, 0.0, 0.0], 0.0);
        for method in METHODS {
            let pc = collision_probability(&a, &b, radius, method).unwrap();
            bits(
                &format!("{x:e} km, {method:?}"),
                "point",
                &[pc.pc, pc.sigma_x_km, pc.sigma_z_km],
                &[expected, 0.0, 0.0],
            );
        }
    }
}

#[test]
fn singular_disk_and_unresolved_alfano_mesh() {
    // Orekit divides by a zero dispersion for a point or line. At sx=1e-12
    // its maximum mesh order misses the narrow Gaussian and gives Pc > 1.
    // Within 39 sx the chord half-length differs from 1 by less than 8e-22.
    // The omitted normal mass is below 1e-330. Both line and thin disk thus
    // have the same binary64 value as erf(1/sqrt(2)) at 100 decimal digits.
    for minor in [0.0, 1e-12] {
        assert_eq!(
            alfano::alfano_2005([0.0, 0.0], [minor, 1.0], 1.0).to_bits(),
            0x3fe5_d897_a241_a6fa
        );
    }
    for (miss, expected) in [(0.0, 1.0_f64), (1.0, 1.0), (1.1, 0.0)] {
        assert_eq!(
            alfano::alfano_2005([miss, 0.0], [0.0, 0.0], 1.0).to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn orekit_encounter_and_screening() {
    // In suppressed-minor, Hipparchus sets a positive diagonal variance to
    // zero and orbital Alfano returns NaN. Scalar Alfano with the supplied
    // diagonal variance defines the reference probability there.
    for c in cases() {
        let [a, b] = c.objects;
        // At coincident positions DefaultEncounterLOF normalizes a zero cross product.
        // The grid's +X limiting axis gives the identity rotation. The scalar
        // methods accept a zero miss with the same projected covariance.
        let frame = encounter_frame(
            a.position_km,
            a.velocity_km_s,
            b.position_km,
            b.velocity_km_s,
        )
        .unwrap();
        bits(c.name, "x", &frame.x_hat, &c.axes[0]);
        bits(c.name, "y", &frame.y_hat, &c.axes[1]);
        bits(c.name, "z", &frame.z_hat, &c.axes[2]);
        bits(c.name, "dr", &frame.relative_position_km, &c.position);
        bits(c.name, "dv", &frame.relative_velocity_km_s, &c.velocity);
        bits(
            c.name,
            "geometry",
            &[frame.miss_km, frame.relative_speed_km_s],
            &c.miss_speed,
        );
        let cov =
            encounter_plane_covariance(&frame, &add_cov(&a.covariance_km2, &b.covariance_km2))
                .unwrap();
        bits(c.name, "projection", cov.as_flattened(), &c.supplied_cov);
        let geometry = Geometry::new(
            a.position_km,
            a.velocity_km_s,
            b.position_km,
            b.velocity_km_s,
        )
        .unwrap();
        let (cov, miss, shift) = geometry.orbital_plane(&a, &b);
        assert_eq!((shift, geometry.position_shift), (0, 0), "{}", c.name);
        bits(
            c.name,
            "orbital covariance",
            cov.as_flattened(),
            &c.orbital_cov,
        );
        let (sigmas, miss) = plane::principal_components(cov, miss, 1e-15);
        bits(c.name, "rotated miss", &miss, &c.miss);
        bits(c.name, "sigmas", &sigmas, &c.sigmas);
        let objects = c.objects.map(|state| CatalogStateVector {
            id: None,
            position_km: state.position_km,
            velocity_km_s: state.velocity_km_s,
            covariance_km2: state.covariance_km2,
            hard_body_radius_km: c.radius / 2.0,
        });
        let rows = screen_state_vector_catalog(&objects, CatalogScreeningOptions::default());
        let collision = rows[0].collision.unwrap();
        assert_eq!(collision.method, PcMethod::Alfano2005);
        let expected = if CAPPED_DEFECTS.contains(&c.name) {
            alfano::alfano_2005(c.miss, c.sigmas, c.radius * 1000.0)
        } else {
            c.alfano
        };
        bits(
            c.name,
            "screening Pc",
            &[collision.probability.pc],
            &[expected],
        );
        bits(
            c.name,
            "reported sigmas",
            &[
                collision.probability.sigma_x_km,
                collision.probability.sigma_z_km,
            ],
            &[c.sigmas[1] / 1000.0, c.sigmas[0] / 1000.0],
        );
    }
}

#[test]
fn orekit_tca_with_default_covariance() {
    use crate::astro::sgp4::JulianDate;
    use crate::astro::tca::{tca_collision_probability, TcaCandidate, TcaPcOptions};

    // In this isotropic case the two orbital rotations leave unequal, tiny
    // cross terms. Hipparchus rejects them in its relative symmetry test.
    // Its eigensolver on the mirrored upper triangle and scalar Alfano give
    // the fixture for the transformed GCRS relative state.
    let c = cases().find(|case| case.name == "tca").unwrap();
    let relative_position_km = [0.012, -0.017, 0.006];
    let candidate = TcaCandidate {
        tca_time: JulianDate(2_458_303.0, 0.0),
        tca_seconds_since_window_start: 0.0,
        miss_distance_km: crate::astro::math::vec3::norm3(relative_position_km),
        relative_position_km,
        relative_velocity_km_s: [0.09, 7.4, -1.2],
    };
    let options = TcaPcOptions::with_default_covariance(c.radius, PcMethod::Alfano2005);
    let result = tca_collision_probability(candidate, options).unwrap();
    bits("tca", "Pc", &[result.collision_probability.pc], &[c.alfano]);
}

/// Probabilities of a disk centred on the miss vector under a diagonal
/// Gaussian, as `[miss x, miss z, sigma x, sigma z, radius]` in kilometres.
/// The expected values are the integral over the disk in 30-digit arithmetic
/// (adaptive quadrature across the disk, error functions along it).
#[test]
fn default_method_is_closest_to_the_integral_over_the_disk() {
    let rows: [([f64; 5], f64); 15] = [
        (
            [
                -0.5232883968394777,
                0.06540668738696968,
                0.4410354359965502,
                0.024869920106897647,
                0.016204276005313198,
            ],
            0.000246442337369267,
        ),
        (
            [
                0.10587012313953847,
                4.33034896553147,
                0.03785777116758705,
                1.9317682399420415,
                0.0019124523823795818,
            ],
            4.070171644470516e-08,
        ),
        (
            [
                0.0014627933165704797,
                1.864461766978285,
                0.021016417616189935,
                0.8870525777070812,
                0.0023479232023220775,
            ],
            1.6172881101511e-05,
        ),
        (
            [
                -0.04482038852930985,
                -0.1092309150753055,
                0.015154547737398457,
                0.04506076302178734,
                0.023127114226336877,
            ],
            0.001131828954364448,
        ),
        (
            [
                0.03054914540561115,
                -0.039199985514701774,
                0.012760984253446355,
                0.014299737752137125,
                0.01622673543121306,
            ],
            0.00366527181750243,
        ),
        (
            [
                -0.01925956967115486,
                0.003980074938264057,
                0.011407405652149715,
                0.0019546660371355194,
                0.036269809097971374,
            ],
            0.928803638992362,
        ),
        (
            [
                -0.002625402406574293,
                0.040309091290245236,
                0.0011090371237625766,
                0.047059869046327564,
                0.184310514760211,
            ],
            0.9988905337371916,
        ),
        (
            [
                0.021903360427471406,
                0.004878784266252239,
                0.00751233091373003,
                0.017757521200758717,
                0.010258617034086606,
            ],
            0.01638382577358652,
        ),
        (
            [
                0.0013863812096520808,
                -0.01385271499490831,
                0.001580966259977139,
                0.005022329623175346,
                0.010168174550187975,
            ],
            0.2186061770082626,
        ),
        (
            [
                0.004826381572226713,
                1.0671430590391924,
                5.5325414655688213e-05,
                0.4186734631754571,
                0.006879140232630038,
            ],
            0.000362813383441597,
        ),
        (
            [
                -0.0004442419451581144,
                0.07824362188567449,
                1.7502527563642656e-05,
                0.17950035202517073,
                0.003569383313406806,
            ],
            0.014314972429702996,
        ),
        (
            [
                -0.004597803178386825,
                0.35630062943972796,
                0.0006617763697240659,
                0.22495372792177418,
                0.0038823446559204835,
            ],
            0.000200762395821846,
        ),
        (
            [
                0.0177057171024782,
                0.009860476187198458,
                3.273745559711058e-05,
                0.3961182564052877,
                0.01787707035064693,
            ],
            0.004948371233738969,
        ),
        (
            [
                1.5064021612003706,
                3.6536161752544114,
                0.2319594238726293,
                0.7406460509750322,
                0.005876767816672165,
            ],
            3.6416791634149237e-19,
        ),
        (
            [
                3.2031578170220016,
                5.419910977606577,
                0.5098406210825672,
                0.8547266843056865,
                0.004969198891827024,
            ],
            1.4123340462470316e-22,
        ),
    ];
    let methods = [
        PcMethod::default(),
        PcMethod::FosterNumerical,
        PcMethod::FosterEqualArea,
    ];
    let mut largest = [0.0_f64; 3];
    for ([x, z, sigma_x, sigma_z, radius], expected) in rows {
        let object = |position_km, speed, covariance_km2| ConjunctionState {
            position_km,
            velocity_km_s: [0.0, speed, 0.0],
            covariance_km2,
        };
        let one = object(
            [0.0; 3],
            7.0,
            [
                [sigma_x * sigma_x, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, sigma_z * sigma_z],
            ],
        );
        let two = object([x, 0.0, z], -7.0, [[0.0; 3]; 3]);
        for (method, largest) in methods.into_iter().zip(&mut largest) {
            let pc = collision_probability(&one, &two, radius, method)
                .unwrap()
                .pc;
            *largest = largest.max((pc / expected - 1.0).abs());
        }
    }
    // Simpson's rule with the step counts of the method leaves 1.1e-4 here.
    assert_eq!(PcMethod::default(), PcMethod::Alfano2005);
    assert!(largest[0] < 1.2e-4, "{largest:?}");
    assert!(largest[1] > 9e-3 && largest[2] > 0.9, "{largest:?}");
}
