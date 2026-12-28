//! The slant TEC and the group delay of NeQuick-G as the exact value of the
//! published equations for the given doubles, rounded once to nearest.
//!
//! # What is exact
//!
//! - Decimals printed in the specification, its tables included, are exact
//!   decimals, and pi is pi. The inputs are the doubles they are.
//! - The integral is that of Annex F.2.6.1: the K15 sum over each accepted
//!   panel. Whether a panel is accepted or split, and every other branch of the
//!   model, is decided on exact values.
//! - The delay is formed from the slant TEC before that is rounded.
//!
//! # Units
//!
//! Lengths along the ray are metres, in which the inputs are given, heights in
//! the profile are kilometres and densities `10^11 m^-3`. An integral in these
//! units is `10^5` times the slant TEC in TECU.
//!
//! # Forms
//!
//! Some equations are evaluated in another form with the same exact value:
//!
//! - Positions are vectors in a frame whose zero meridian is that of the
//!   receiver, so a ray that stays on this meridian has an exact zero there.
//! - `cos^n(phi) cos(n lambda)` and `cos^n(phi) sin(n lambda)` are the parts of
//!   the n-th power of the complex number `x + i y` of the unit vector
//!   (Eqs. 58 to 60).
//! - The cosine of the solar zenith angle is a scalar product, because the hour
//!   angle is `15 UT + lambda - 180` degrees (Eqs. 4, 26).
//! - `(120 - hmF1) / B1bot` is -2, and `(hmF1 - 120) / BEtop` is 2 unless
//!   `BEtop` is 7 (Eqs. 79, 87, 88).
//! - `B2bot` is one exponential (Eqs. 77, 85).
//!
//! In a double-double evaluation a join whose exponent is clipped is the larger
//! of its terms, with what the other one adds as a remainder.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::rc::Rc;

use super::series::{harmonics, InLanes, OneByOne, Point, Ray};
use super::{normalize_lon_deg, NequickGRayEval};
use crate::astro::math::exact::{
    nearest, quickly, BoundedLanes, Dd, Decimal, Formula, Real, Undecided,
};
use crate::ionex::nequick_g_data::{CCIR_F2, CCIR_FM3, MODIP_GRID};
use crate::ionex::GalileoNequickCoeffs;

/// `RE` in metres (Section 2.5.2, Table 2).
const RADIUS_M: f64 = 6_371_200.0;

/// The heights where the integration is split, in metres (Eqs. 188, 189).
const BREAKPOINTS_M: [f64; 2] = [1.0e6, 2.0e6];

/// Splits of a panel after which it is accepted as it is (Annex F.2.6.1).
const MAX_LEVEL: i32 = super::MAX_INTEGRATION_DEPTH as i32;

/// Up to this many bits a clipped exponential changes a result by less than its
/// bound, and the shorter forms are used.
const SHORT_BITS: i32 = 110;

/// From this precision on, two values are equal if their difference is certainly
/// below `2^-EQUAL_BITS` of the larger one, or of 1.
const LAST_BITS: i32 = 2_000;
const EQUAL_BITS: i32 = 1_000;

/// The number `$text` in decimal digits.
macro_rules! decimal {
    ($number:ty, $text:literal) => {{
        const VALUE: Decimal = Decimal::new($text);
        <$number>::from(VALUE)
    }};
}

/// Positive K15 abscissae, outermost first, and the center (Annex F.2.6.1).
const NODES: [Decimal; 7] = [
    Decimal::new("0.991455371120812639206854697526329"),
    Decimal::new("0.949107912342758524526189684047851"),
    Decimal::new("0.864864423359769072789712788640926"),
    Decimal::new("0.741531185599394439863864773280788"),
    Decimal::new("0.586087235467691130294144838258730"),
    Decimal::new("0.405845151377397166906606412076961"),
    Decimal::new("0.207784955007898467600689403773245"),
];

/// K15 weights of [`NODES`] and of the center.
const WEIGHTS: [Decimal; 8] = [
    Decimal::new("0.022935322010529224963732008058970"),
    Decimal::new("0.063092092629978553290700663189204"),
    Decimal::new("0.104790010322250183839876322541518"),
    Decimal::new("0.140653259715525918745189590510238"),
    Decimal::new("0.169004726639267902826583426598550"),
    Decimal::new("0.190350578064785409913256402421014"),
    Decimal::new("0.204432940075298892414161999234649"),
    Decimal::new("0.209482141084727828012999174891714"),
];

/// G7 weights of every second node, the center included.
const GAUSS_WEIGHTS: [Decimal; 4] = [
    Decimal::new("0.129484966168869693270611432679082"),
    Decimal::new("0.279705391489276667901467771423780"),
    Decimal::new("0.381830050505118944950369775488975"),
    Decimal::new("0.417959183673469387755102040816327"),
];

/// Terms in `sin MODIP` for each order in longitude (Eqs. 63 and 71).
pub(super) const F2_TERMS: [usize; 9] = [12, 12, 9, 5, 2, 1, 1, 1, 1];
pub(super) const M3000_TERMS: [usize; 7] = [7, 8, 6, 3, 2, 1, 1];

/// The quantity a call asks for.
#[derive(Clone, Copy, Debug)]
pub(super) enum Quantity {
    /// The slant TEC in TECU.
    SlantTec,
    /// The group delay in metres on a carrier in hertz (Section 1.2, Eq. 1).
    Delay { frequency_hz: f64 },
}

/// Why there is no value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// The ray meets the reference sphere between its ends.
    Obstructed,
    /// The ray starts below the reference sphere and goes down.
    Descending,
    /// The profile equations have no real solution at a point of the ray.
    Profile,
    /// No precision gives a value; see [`evaluate`].
    Undecided,
}

/// Why an evaluation stops.
#[derive(Debug)]
pub(super) enum Stop {
    /// The precision does not decide a branch.
    Undecided,
    /// The profile equations have no real solution.
    Profile,
}

pub(super) type Step<T> = Result<T, Stop>;

/// The order of two exact values.
pub(super) fn order<T: Real>(a: T, b: T) -> Step<Ordering> {
    if let Some(ordering) = a.compare(b) {
        return Ok(ordering);
    }
    if T::BITS < LAST_BITS {
        return Err(Stop::Undecided);
    }
    let difference = (a - b).abs().scale(EQUAL_BITS);
    let is_below = |size: T| difference.compare(size.abs()) == Some(Ordering::Less);
    if is_below(T::from(1.0)) || is_below(a) || is_below(b) {
        Ok(Ordering::Equal)
    } else {
        Err(Stop::Undecided)
    }
}

type SkyInLanes = (
    Sky<BoundedLanes>,
    <InLanes as Point<BoundedLanes>>::Expansions,
);

/// The coefficients, the month, the UT and the receiver's latitude and longitude,
/// by their bits: everything [`Sky::new`] reads.
type SkyArguments = (u8, [u64; 6]);

thread_local! {
    static LAST_SKY: RefCell<Option<(SkyArguments, Rc<SkyInLanes>)>> = const { RefCell::new(None) };
}

/// [`Sky::new`] in the first arithmetic. The last one is kept, so the rays from one
/// receiver to several satellites at one time share it.
fn sky_in_lanes(coeffs: &GalileoNequickCoeffs, ends: &Ends<'_>) -> Step<Rc<SkyInLanes>> {
    let ray = ends.ray;
    let arguments = (
        ray.month,
        [
            coeffs.ai0,
            coeffs.ai1,
            coeffs.ai2,
            ray.utc_hours,
            ray.station_lat_deg,
            ends.lon_deg[0],
        ]
        .map(f64::to_bits),
    );
    LAST_SKY.with_borrow_mut(|last| {
        if let Some((held, sky)) = last {
            if *held == arguments {
                return Ok(Rc::clone(sky));
            }
        }
        let sky = Rc::new(Sky::new::<InLanes>(coeffs, ends)?);
        *last = Some((arguments, Rc::clone(&sky)));
        Ok(sky)
    })
}

/// The value for `ray`, rounded once, or the reason why there is none.
///
/// A result that some 2,200 bits do not tell from the midpoint of two doubles is
/// taken for the midpoint and rounded to the even one ([`Undecided::assume`]), and
/// two sides of a branch that agree in 1,000 bits are taken for equal ([`order`]).
///
/// [`Refusal::Undecided`] is left for an intermediate value without a bound at every
/// precision, and no accepted input leads to one:
///
/// - The inputs enter as terms and factors with exponents of doubles, far inside the
///   range of the wide numbers.
/// - The longitude of a point of the ray is open only at a pole ([`is_pole`]).
/// - Arguments of logarithms and roots are positive, or the result is
///   [`Refusal::Profile`]; the divisors of the profile are not zero; and exponentials
///   are clipped or have bounded exponents.
pub(super) fn evaluate(
    coeffs: &GalileoNequickCoeffs,
    ray: &NequickGRayEval,
    quantity: Quantity,
) -> Result<f64, Refusal> {
    let ends = Ends {
        ray,
        lon_deg: [
            normalize_lon_deg(ray.station_lon_deg),
            normalize_lon_deg(ray.satellite_lon_deg),
        ],
    };
    let path = ends.path()?;
    if let Path::Empty = path {
        return Ok(0.0);
    }
    let model = Model {
        coeffs,
        ends,
        path,
        quantity,
    };
    let results = Model::or_status(
        sky_in_lanes(coeffs, &model.ends).and_then(|sky| model.value_under::<_, InLanes>(&sky)),
    );
    let [value, status] = BoundedLanes::round_all(results)
        .map_or_else(|| nearest(&model), Ok)
        .or_else(Undecided::assume)
        .map_err(|_| Refusal::Undecided)?;
    if status == 0.0 {
        Ok(value)
    } else {
        Err(Refusal::Profile)
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// The ends of a ray, with longitudes from -180 to 180 degrees. That reduction
/// is exact in doubles.
#[derive(Clone, Copy)]
struct Ends<'a> {
    ray: &'a NequickGRayEval,
    lon_deg: [f64; 2],
}

/// The part of a ray that is integrated.
#[derive(Clone, Copy, Debug)]
enum Path {
    /// None: the ends coincide above the reference sphere.
    Empty,
    /// The vertical through the receiver between two heights.
    Vertical { low_m: f64, high_m: f64 },
    /// The ray itself, between `knots[..count]`.
    Slant { knots: [Knot; 7], count: usize },
}

/// A point where a panel of the slant integration begins or ends.
#[derive(Clone, Copy, Debug)]
enum Knot {
    /// The receiver.
    Start,
    /// The reference sphere, for a receiver below it.
    Surface,
    /// The height in metres, before the point closest to the center.
    Inward(f64),
    /// The point closest to the center.
    Perigee,
    /// The height in metres, after the point closest to the center.
    Outward(f64),
    /// The satellite.
    End,
}

/// The line through both ends: the point `foot` closest to the center, the unit
/// vector `along` it, and the distances of the ends from `foot`.
pub(super) struct Line<T> {
    foot: [T; 3],
    foot_squared: T,
    along: [T; 3],
    start: T,
    end: T,
}

/// Sine and cosine of `angle` degrees. A double-double is used as the exact sum
/// of two doubles. The nearest multiple of 90 is taken off exactly, so that the
/// sine or cosine of such a multiple is an exact zero.
fn sin_cos_degrees<T: Real, S: Ray<T>>(angle: Dd) -> (T, T) {
    let quarters = libm::round(angle.hi / 90.0);
    let rest = (T::from(angle.hi - 90.0 * quarters) + angle.lo) * (T::pi() / 180.0);
    let (sine, cosine) = S::sin_cos(rest);
    match (quarters as i64).rem_euclid(4) {
        0 => (sine, cosine),
        1 => (cosine, -sine),
        2 => (-sine, -cosine),
        _ => (-cosine, sine),
    }
}

/// Dot product in the arithmetic of `T`; `vec3` has only the binary64 forms.
fn dot<T: Real>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product in the arithmetic of `T`; `vec3` has only the binary64 forms.
fn cross<T: Real>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl<T: Real> Line<T> {
    pub(super) fn height_m(&self, distance: f64) -> f64 {
        (distance * distance + self.foot_squared.to_f64()).sqrt() - RADIUS_M
    }

    /// The same with other numbers.
    pub(super) fn map<U>(&self, f: impl Fn(T) -> U) -> Line<U> {
        Line {
            foot: self.foot.map(&f),
            foot_squared: f(self.foot_squared),
            along: self.along.map(&f),
            start: f(self.start),
            end: f(self.end),
        }
    }

    /// The density at a distance from the foot.
    pub(super) fn density<S: Point<T>>(
        &self,
        sky: &Sky<T>,
        expansions: &S::Expansions,
        distance: T,
    ) -> Step<T> {
        let radius = (distance * distance + self.foot_squared).sqrt();
        let h = (radius - RADIUS_M) / 1000.0;
        let up: [T; 3] =
            std::array::from_fn(|i| (self.along[i] * distance + self.foot[i]) / radius);
        let level_squared = up[0] * up[0] + up[1] * up[1];
        let site = if is_pole(level_squared) {
            let is_south = order(up[2], T::from(0.0))? == Ordering::Less;
            Site::pole(is_south, sky.lon_deg)
        } else {
            Site {
                up,
                lat_deg: up[2].atan2(level_squared.sqrt()) * sky.per_degree,
                lon_deg: up[1].atan2(up[0]) * sky.per_degree + sky.lon_deg,
            }
        };
        let peaks = sky.peaks::<S>(expansions, &site)?;
        match order(h, peaks.hm_f2)? {
            Ordering::Greater => top_density(h, &peaks, sky.top(&peaks)?),
            _ => sky.bottom(&peaks)?.density(h, &peaks),
        }
    }
}

impl Ends<'_> {
    /// The line through the ends, in the frame with the receiver at longitude
    /// zero. With `d` from the first end `p` to the second one `q`, the foot is
    /// `d x (p x q) / d^2`, without the cancellation of `p - (p.d) d / d^2`.
    fn line<T: Real, S: Ray<T>>(&self) -> Line<T> {
        let ray = self.ray;
        let (sin_1, cos_1) = sin_cos_degrees::<T, S>(Dd::from(ray.station_lat_deg));
        let (sin_2, cos_2) = sin_cos_degrees::<T, S>(Dd::from(ray.satellite_lat_deg));
        let turn = Dd::sum(self.lon_deg[1], -self.lon_deg[0]);
        let (sin_turn, cos_turn) = sin_cos_degrees::<T, S>(turn);
        let r1 = T::from(RADIUS_M) + ray.station_height_m;
        let r2 = T::from(RADIUS_M) + ray.satellite_height_m;
        let p = [r1 * cos_1, T::from(0.0), r1 * sin_1];
        let q = [r2 * (cos_2 * cos_turn), r2 * (cos_2 * sin_turn), r2 * sin_2];
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let squared = dot(d, d);
        let length = squared.sqrt();
        let foot = cross(d, cross(p, q)).map(|x| x / squared);
        Line {
            foot,
            foot_squared: dot(foot, foot),
            along: d.map(|x| x / length),
            start: dot(p, d) / length,
            end: dot(q, d) / length,
        }
    }

    /// The path of the integration (Section 2.5.8 and Annexes F.2.3.1, F.2.5.1).
    fn path(&self) -> Result<Path, Refusal> {
        let ray = self.ray;
        let (h1, h2) = (ray.station_height_m, ray.satellite_height_m);
        let above = if h1 > 0.0 { h1 } else { 0.0 };
        let vertical = if above == h2 {
            Path::Empty
        } else {
            Path::Vertical {
                low_m: above.min(h2),
                high_m: above.max(h2),
            }
        };
        let one_direction = ray.station_lat_deg == ray.satellite_lat_deg
            && (self.lon_deg[0] == self.lon_deg[1] || ray.station_lat_deg.abs() == 90.0);
        if one_direction {
            return Ok(vertical);
        }

        // Signs: of the distances of the ends from the foot, and of the distance
        // of the foot from the center less four radii.
        let [start, end, sphere, axis, low, high] = quickly(&Shape(*self))
            .or_else(Undecided::assume)
            .map_err(|_| Refusal::Undecided)?;
        let two_legs = start < 0.0 && end > 0.0;
        if two_legs && sphere < 0.0 {
            return Err(Refusal::Obstructed);
        }
        if h1 < 0.0 && start < 0.0 {
            return Err(Refusal::Descending);
        }
        if axis < 0.0 {
            return Ok(vertical);
        }
        if h1 < 0.0 && h2 == 0.0 {
            return Ok(Path::Empty);
        }

        let mut knots = [Knot::End; 7];
        let mut count = 0;
        let mut push = |knot| {
            knots[count] = knot;
            count += 1;
        };
        push(if h1 < 0.0 { Knot::Surface } else { Knot::Start });
        // A height is crossed on the way in if the ray starts above it and
        // either ends below it or has a second leg that starts below it.
        for (height, foot) in [(BREAKPOINTS_M[1], high), (BREAKPOINTS_M[0], low)] {
            let reached = if end > 0.0 { foot < 0.0 } else { h2 < height };
            if start < 0.0 && above > height && reached {
                push(Knot::Inward(height));
            }
        }
        if two_legs {
            push(Knot::Perigee);
        }
        for (height, foot) in [(BREAKPOINTS_M[0], low), (BREAKPOINTS_M[1], high)] {
            let left = if start < 0.0 {
                foot < 0.0
            } else {
                above < height
            };
            if end > 0.0 && h2 > height && left {
                push(Knot::Outward(height));
            }
        }
        push(Knot::End);
        Ok(Path::Slant { knots, count })
    }
}

/// Signs that decide the kind of a path; see [`Ends::path`].
struct Shape<'a>(Ends<'a>);

impl Formula<6> for Shape<'_> {
    const KEEPS_256_BITS: bool = true;

    fn evaluate<T: Real>(&self) -> [T; 6] {
        let line = self.0.line::<T, OneByOne>();
        let sign = |a: T, b: T| match order(a, b) {
            Ok(Ordering::Less) => T::from(-1.0),
            Ok(Ordering::Equal) => T::from(0.0),
            Ok(Ordering::Greater) => T::from(1.0),
            Err(_) => T::undecided(),
        };
        let foot = |radius_m: f64| sign(line.foot_squared, T::product(radius_m, radius_m));
        [
            sign(line.start, T::from(0.0)),
            sign(line.end, T::from(0.0)),
            foot(RADIUS_M),
            // The ray is vertical if the foot is within 0.1 km of the center
            // (Section 2.5.8).
            foot(100.0),
            foot(RADIUS_M + BREAKPOINTS_M[0]),
            foot(RADIUS_M + BREAKPOINTS_M[1]),
        ]
    }
}

impl Knot {
    /// The height that decides the tolerance of the neighboring panel, which
    /// lies on one side of 1000 km and is monotonic in height: that of its
    /// higher end.
    fn height_m(self, ray: &NequickGRayEval) -> f64 {
        match self {
            Self::Start => ray.station_height_m,
            Self::Surface | Self::Perigee => 0.0,
            Self::Inward(height) | Self::Outward(height) => height,
            Self::End => ray.satellite_height_m,
        }
    }

    /// The distance from the foot of the line.
    fn distance<T: Real>(self, line: &Line<T>) -> T {
        let crossing = |radius_m: f64| (-line.foot_squared + T::product(radius_m, radius_m)).sqrt();
        match self {
            Self::Start => line.start,
            Self::Surface => crossing(RADIUS_M),
            Self::Inward(height) => -crossing(RADIUS_M + height),
            Self::Perigee => T::from(0.0),
            Self::Outward(height) => crossing(RADIUS_M + height),
            Self::End => line.end,
        }
    }
}

// ---------------------------------------------------------------------------
// Functions of the specification
// ---------------------------------------------------------------------------

/// `NeqClipExp` (Annex F.2.12.2).
fn clip_exp<T: Real>(x: T) -> Step<T> {
    Ok(match order(x.abs(), T::from(80.0))? {
        Ordering::Greater => match order(x, T::from(0.0))? {
            Ordering::Less => decimal!(T, "1.8049e-35"),
            _ => decimal!(T, "5.5406e34"),
        },
        _ => x.exp(),
    })
}

/// `NeqJoin` with the product `alpha x` (Annex F.2.12.1), `(f1 e + f2) / (e + 1)`
/// with `e` the clipped exponential.
///
/// It is `f1 + (f2 - f1) / (e + 1)` and `f2 + (f1 - f2) e / (e + 1)`. Taken from the
/// nearer of the two, the weight of the other is at most 1/2, and an error of `x`
/// counts by the slope of the weight only. Clipped, the second term is below
/// `1.81e-35 |f1 - f2|`.
fn join<T: Real>(f1: T, f2: T, x: T) -> Step<T> {
    let is_below = x.compare(T::from(0.0)) == Some(Ordering::Less);
    let (main, other) = if is_below { (f2, f1) } else { (f1, f2) };
    if T::BITS <= SHORT_BITS && order(x.abs(), T::from(80.0))? == Ordering::Greater {
        // The order of `x` and zero is certain then, or the lanes differ in it.
        return match x.compare(T::from(0.0)) {
            Some(_) => Ok(main.with_remainder((f1 - f2) * 1.81e-35)),
            None => Err(Stop::Undecided),
        };
    }
    let e = clip_exp(x)?;
    let share = if is_below { e } else { T::from(1.0) };
    Ok(main + (other - main) * (share / (e + 1.0)))
}

/// `e / (1 + e)^2`, the shape of an Epstein layer (Eq. 3).
fn epstein<T: Real>(e: T) -> T {
    let sum = e + 1.0;
    e / (sum * sum)
}

/// 48 times the coefficients of the interpolating cubic in `2 x - 1`
/// (Eqs. 129 to 138), exact for integers.
fn cubic(z: [f64; 4]) -> [f64; 4] {
    let (g1, g2) = (z[2] + z[1], z[2] - z[1]);
    let (g3, g4) = (z[3] + z[0], z[3] - z[0]);
    [
        3.0 * (9.0 * g1 - g3),
        27.0 * g2 - g4,
        3.0 * (g3 - g1),
        g4 - 3.0 * g2,
    ]
}

/// What [`Point::modip`] returns for one degree: the grid is printed in hundredths of a
/// degree, and each interpolation has the denominator 48.
const MODIP_UNITS: f64 = 100.0 * 48.0 * 48.0;

/// The modified dip latitude in units of `1 / MODIP_UNITS` degrees
/// (Eqs. 5 to 16, Annex F.2.4.1): a cell of the grid, whose
/// [`coefficients`](ModipCell::coefficients) are those of a polynomial, and its
/// arguments `x` and `y`, which are between -1 and 1 up to `1e-5`.
///
/// # Grid lines in longitude
///
/// A ray along a meridian of the grid has every point on the line between two
/// cells, and then no precision decides the cell. It does not have to. Let `t`
/// be the exact offset from the line in units of a cell and `C` the cubic of the
/// lower cell, whose value at 1 is that of the line. For `t < 0` the result is
/// `C(1 + t)`. For `0 <= t < 5e-11` the specification returns the value of the
/// line, `C(1)`. The bound of the computed offset covers both `t` and 0, since
/// their order is open, and the bound of a formula holds for every argument that
/// the bound of its argument covers. So the cubic of the lower cell, evaluated
/// at the computed offset, has a bound that covers the result in either case.
///
/// The cells in latitude meet `1e-6` of a cell above a grid line, where the two
/// cubics differ, so that order is decided. At the poles the lines of the grid
/// are constant, and the cubics give -90 and 90 degrees there.
#[inline(always)]
pub(super) fn modip_cell<T: Real>(lat_deg: T, lon_deg: T) -> Step<(ModipCell, T, T)> {
    // The offset from the western line, in degrees.
    let offset = |cell: f64| lon_deg + (180.0 - 10.0 * cell);
    let on_line =
        |across: T| -> Step<bool> { Ok(order(across, decimal!(T, "5e-10"))? == Ordering::Less) };
    let reaches = |across: T, limit: f64| {
        matches!(
            across.compare(T::from(limit)),
            Some(Ordering::Greater | Ordering::Equal)
        )
    };
    let place = [lat_deg.to_f64(), lon_deg.to_f64()];
    if place.iter().any(|angle| angle.is_nan()) {
        return Err(Stop::Undecided);
    }
    // These may be off by one next to a line.
    let mut cell = integer((place[1] + 180.0) / 10.0 - 0.5);
    let mut across = offset(cell);
    let mut line = false;
    if on_line(across)? {
        if reaches(across, 0.0) {
            line = true;
        } else {
            cell -= 1.0;
            across = offset(cell);
        }
    } else if reaches(across, 10.0) {
        cell += 1.0;
        across = offset(cell);
        line = on_line(across)?;
    }
    let column = (cell as i64).rem_euclid(36) as usize;

    // The offset from the southern line, in degrees, from 5e-6 to 5 + 5e-6
    // except in the first and last cell.
    let offset = |cell: f64| lat_deg + (95.0 - 5.0 * cell);
    let start = decimal!(T, "5e-6");
    let mut cell = integer((place[0] + 90.0) / 5.0 + 0.5 - 1.0e-6).clamp(1.0, 36.0);
    let mut up = offset(cell);
    if cell > 1.0 && order(up, start)? == Ordering::Less {
        cell -= 1.0;
        up = offset(cell);
    } else if cell < 36.0 && order(up, start + 5.0)? != Ordering::Less {
        cell += 1.0;
        up = offset(cell);
    }
    let pole = cell == 1.0 && order(up, decimal!(T, "2.5e-10"))? == Ordering::Less;
    let cell = ModipCell {
        row: cell as usize,
        column,
        pole,
        line,
    };
    let y = up / 2.5 - 1.0;
    let x = across / 5.0 - 1.0;
    Ok((cell, x, y))
}

/// A cell of the MODIP grid.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct ModipCell {
    row: usize,
    column: usize,
    /// At the south pole the result is the value of the first line.
    pole: bool,
    /// On the western line the result is that of the line.
    line: bool,
}

impl ModipCell {
    /// The integers `c` of `sum_pq c[p][q] y^p x^q`.
    #[inline(always)]
    pub(super) fn coefficients(self) -> [[f64; 4]; 4] {
        let Self {
            row,
            column,
            pole,
            line,
        } = self;
        let grid = |row: usize, k: usize| integer(100.0 * MODIP_GRID[row][column + k]);
        let columns: [[f64; 4]; 4] = std::array::from_fn(|k| {
            if pole {
                [48.0 * grid(row, k), 0.0, 0.0, 0.0]
            } else {
                cubic([
                    grid(row - 1, k),
                    grid(row, k),
                    grid(row + 1, k),
                    grid(row + 2, k),
                ])
            }
        });
        std::array::from_fn(|power| {
            let along = columns.map(|c| c[power]);
            if line {
                [48.0 * along[1], 0.0, 0.0, 0.0]
            } else {
                cubic(along)
            }
        })
    }
}

/// The integer nearest to `x`, for magnitudes below `2^51`.
#[inline(always)]
fn integer(x: f64) -> f64 {
    // 3 * 2^51: the sum has no bits below 1.
    const ROUNDER: f64 = 6_755_399_441_055_744.0;
    (x + ROUNDER) - ROUNDER
}

/// `10^13 v` for a number `v` of the CCIR tables. Printed with at most eight
/// digits, thirteen of them after the point, it is an integer below `2^53`.
///
/// `v` is the double nearest to the printed number. Below 1 the product is off
/// by less than 0.01, and from 1 on `10^7 v` is an integer too.
#[inline(always)]
pub(super) fn table_units(v: f64) -> f64 {
    // Without a branch, for several at a time.
    let (small, large) = (integer(v * 1.0e13), integer(v * 1.0e7) * 1.0e6);
    if v.abs() < 1.0 {
        small
    } else {
        large
    }
}

/// Coefficients in longitude, for longitudes counted from another meridian.
/// `turns` holds cosine and sine of the multiples of that meridian's longitude.
fn rotate<T: Real>(coefficients: &mut [T], terms: &[usize], turns: &[[T; 2]]) {
    let (pairs, _) = coefficients[terms[0]..].as_chunks_mut::<2>();
    let orders = terms[1..]
        .iter()
        .zip(turns)
        .flat_map(|(&count, turn)| std::iter::repeat_n(turn, count));
    for (pair, &[cosine, sine]) in pairs.iter_mut().zip(orders) {
        let [a, b] = *pair;
        *pair = [a * cosine + b * sine, b * cosine - a * sine];
    }
}

// ---------------------------------------------------------------------------
// Profile
// ---------------------------------------------------------------------------

/// What is the same at every point of a ray.
pub(super) struct Sky<T> {
    month: u8,
    lon_deg: f64,
    /// `pi / 180` and its inverse.
    degree: T,
    per_degree: T,
    /// The unit of [`Point::modip`] in radians.
    modip_unit: T,
    /// `sqrt(Az)` and `AzR`.
    root_az: T,
    azr: T,
    /// The direction of the sun, longitudes counted from the receiver.
    sun: [T; 3],
    /// [`epstein`] of `exp(2)`, which is that of `exp(-2)`.
    epstein_2: T,
}

/// A place: its unit vector, longitudes counted from the receiver, and its
/// latitude and longitude in degrees.
struct Site<T> {
    up: [T; 3],
    lat_deg: T,
    lon_deg: T,
}

impl<T: Real> Site<T> {
    /// A pole. The longitude has no effect there: MODIP is -90 or 90 degrees, and
    /// the harmonics of the longitude are zero.
    fn pole(is_south: bool, lon_deg: f64) -> Self {
        let side = if is_south { -1.0 } else { 1.0 };
        Self {
            up: [T::from(0.0), T::from(0.0), T::from(side)],
            lat_deg: T::from(90.0 * side),
            lon_deg: T::from(lon_deg),
        }
    }
}

/// Whether a point of a ray is a pole, for the square of the distance of its unit
/// vector from the axis. A ray over a pole can have a node of the integration there,
/// and no precision gives that node a longitude. As in [`order`], less than
/// `2^-EQUAL_BITS` at the last precision is zero.
fn is_pole<T: Real>(level_squared: T) -> bool {
    T::BITS >= LAST_BITS
        && level_squared.scale(2 * EQUAL_BITS).compare(T::from(1.0)) == Some(Ordering::Less)
}

/// Parameters of the profile that every height needs.
struct Peaks<T> {
    fo_f2: T,
    fo_e: T,
    nm_e: T,
    nm_f2: T,
    hm_f2: T,
    b2_bot: T,
}

/// Parameters of the profile below the F2 peak.
struct Bottom<T> {
    /// The amplitudes; the second one is absent without an F1 layer.
    a1: T,
    a2: Option<T>,
    a3: T,
    hm_f1: T,
    b1_top: T,
    b1_bot: T,
    be_top: T,
}

impl<T: Real> Sky<T> {
    /// With `CF2` and `Cm3`, longitudes counted from the receiver as well.
    fn new<S: Ray<T>>(
        coeffs: &GalileoNequickCoeffs,
        ends: &Ends<'_>,
    ) -> Step<(Self, S::Expansions)> {
        let ray = ends.ray;
        let lon_deg = ends.lon_deg[0];
        let degree = T::pi() / 180.0;

        // Az and AzR at the receiver (Eqs. 17 to 19, Sections 3.1 and 3.3).
        let dip = S::modip(T::from(ray.station_lat_deg), T::from(lon_deg))? / MODIP_UNITS;
        let az = if coeffs.ai0 == 0.0 && coeffs.ai1 == 0.0 && coeffs.ai2 == 0.0 {
            decimal!(T, "63.7")
        } else {
            ((dip * T::from(coeffs.ai2) + coeffs.ai1) * dip + coeffs.ai0)
                .max(T::from(0.0))
                .min(T::from(400.0))
        };
        let azr = ((az - decimal!(T, "63.7")) * decimal!(T, "1123.6") + 167_273.0).sqrt()
            - decimal!(T, "408.99");

        // The declination of the sun (Eqs. 20 to 25).
        let ut = ray.utc_hours;
        let day = (T::from(18.0) - ut) / 24.0 + (30.5 * f64::from(ray.month) - 15.0);
        let anomaly = (day * decimal!(T, "0.9856") - decimal!(T, "3.289")) * degree;
        let (sine, cosine) = S::sin_cos(anomaly);
        let center = sine * decimal!(T, "1.916")
            + (sine * cosine).scale(1) * decimal!(T, "0.020")
            + decimal!(T, "282.634");
        let sin_delta = S::sin_cos(anomaly + center * degree).0 * decimal!(T, "0.39782");
        let cos_delta = ((-sin_delta + 1.0) * (sin_delta + 1.0)).sqrt();
        // The hour angle at the receiver is 180 degrees less than this.
        let (sine, cosine) = S::sin_cos((T::product(15.0, ut) + lon_deg) * degree);
        let sun = [-(cos_delta * cosine), cos_delta * sine, sin_delta];

        // The series in time (Eqs. 43 to 51).
        let hour_angle = (T::product(15.0, ut) - 180.0) * degree;
        let mut in_time = [T::from(1.0); 13];
        let (sine, cosine) = S::sin_cos(hour_angle);
        let (pairs, _) = in_time[1..].as_chunks_mut::<2>();
        for (pair, [cosine, sine]) in pairs.iter_mut().zip(harmonics(cosine, sine)) {
            *pair = [sine, cosine];
        }
        let share = azr / 100.0;
        let month = usize::from(ray.month - 1);
        let mut f2 = S::fourier(&CCIR_F2[month], &in_time, share);
        let mut m3000 = S::fourier(&CCIR_FM3[month], &in_time, share);
        let (sine, cosine) = S::sin_cos(T::from(lon_deg) * degree);
        let turns = harmonics(cosine, sine);
        rotate(&mut f2, &F2_TERMS, &turns);
        rotate(&mut m3000, &M3000_TERMS, &turns);

        let sky = Self {
            month: ray.month,
            lon_deg,
            degree,
            per_degree: T::from(180.0) / T::pi(),
            modip_unit: degree / MODIP_UNITS,
            root_az: az.sqrt(),
            azr,
            sun,
            epstein_2: epstein(T::from(2.0).exp()),
        };
        Ok((sky, S::expansions(&f2, &m3000)))
    }

    /// The same with other numbers.
    pub(super) fn map<U>(&self, f: impl Fn(T) -> U) -> Sky<U> {
        Sky {
            month: self.month,
            lon_deg: self.lon_deg,
            degree: f(self.degree),
            per_degree: f(self.per_degree),
            modip_unit: f(self.modip_unit),
            root_az: f(self.root_az),
            azr: f(self.azr),
            sun: self.sun.map(&f),
            epstein_2: f(self.epstein_2),
        }
    }

    /// The cosine of the effective solar zenith angle (Eqs. 26 to 29), for the
    /// cosine `c` of the zenith angle.
    ///
    /// With the elevation `el = 90 - chi`, `90 - chi_eff` is
    /// `(s e + el) / (e + 1)` for `s = 0.24 exp(2 + el/5)` and `e` the clipped
    /// exponential of `12 (90 - chi0 - el)`; `2 + el/5` is between -16 and 20.
    ///
    /// The short forms: for `c > 0.2`, `el > 11.5`, so `e` is the lower limit and
    /// `90 - chi_eff` differs from `el` by less than
    /// `|s - el| 1.8049e-35 < 2.2e-27` degrees, `3.7e-29` radians. For
    /// `c < -0.1`, `el < -5.7`, so `e` is the upper limit and the difference
    /// from `s` is less than `91 / 5.5e34` degrees, `3e-35` radians.
    fn effective_cosine(&self, c: T) -> Step<T> {
        let set = |elevation: T| (elevation / 5.0 + 2.0).exp() * decimal!(T, "0.24");
        if T::BITS <= SHORT_BITS {
            if c.compare(T::from(0.2)) == Some(Ordering::Greater) {
                return Ok(c.with_remainder(T::from(3.7e-29)));
            }
            if c.compare(T::from(-0.1)) == Some(Ordering::Less) {
                let elevation = c.asin() * self.per_degree;
                let angle = set(elevation) * self.degree;
                return Ok(angle.sin().with_remainder(T::from(3.0e-35)));
            }
        }
        let elevation = c.asin() * self.per_degree;
        let e = clip_exp((-elevation + decimal!(T, "3.76707203788385")) * 12.0)?;
        Ok(((set(elevation) * e + elevation) / (e + 1.0) * self.degree).sin())
    }

    /// The critical frequencies and the F2 peak at a site.
    fn peaks<S: Point<T>>(&self, expansions: &S::Expansions, site: &Site<T>) -> Step<Peaks<T>> {
        // foF2 and M(3000)F2 (Eqs. 52 to 76).
        let sine = (S::modip(site.lat_deg, site.lon_deg)? * self.modip_unit).sin();
        let [fo_f2, m] = S::expand(expansions, sine, site.up[0], site.up[1])?;

        // foE (Eqs. 30 to 36). The exponent 0.3 ln cos(chi_eff) stays above -7,
        // because 90 - chi_eff is at least 0.24 exp(-16) degrees, and 0.3 phi
        // is at most 27: neither exponential is clipped.
        let cosine = self.effective_cosine(dot(site.up, self.sun))?;
        let season = match self.month {
            1 | 2 | 11 | 12 => Some(decimal!(T, "0.019")),
            3 | 4 | 9 | 10 => None,
            _ => Some(decimal!(T, "-0.019")),
        };
        let mut factor = decimal!(T, "1.112");
        if let Some(season) = season {
            let e = (site.lat_deg * decimal!(T, "0.3")).exp();
            factor = factor + season * ((e - 1.0) / (e + 1.0));
        }
        let fo_e_squared =
            factor * factor * self.root_az * (cosine.ln() * decimal!(T, "0.6")).exp()
                + decimal!(T, "0.49");
        let fo_e = fo_e_squared.sqrt();

        // hmF2 (Eqs. 80 to 84). foE is at least 0.7.
        let m_squared = m * m;
        let below = m_squared * decimal!(T, "1.2967") - 1.0;
        if order(m, T::from(0.0))? != Ordering::Greater
            || order(below, T::from(0.0))? != Ordering::Greater
            || order(fo_f2, T::from(0.0))? == Ordering::Equal
        {
            return Err(Stop::Profile);
        }
        let ratio = fo_f2 / fo_e;
        let rho = join(ratio, T::from(1.75), (ratio - 1.75) * 20.0)?;
        let dm = decimal!(T, "0.253") / (rho - decimal!(T, "1.215")) - decimal!(T, "0.012");
        let mf = m * ((m_squared * decimal!(T, "0.0196") + 1.0) / below).sqrt();
        let hm_f2 = mf * 1490.0 / (m + dm) - 176.0;

        // B2bot = 0.385 NmF2 / NDHmx with NmF2 = 0.124 foF2^2 and
        // NDHmx = 0.01 exp(-3.467 + 0.857 ln foF2^2 + 2.02 ln M) (Eq. 85).
        let exponent = fo_f2.abs().ln() * decimal!(T, "0.286") - m.ln() * decimal!(T, "2.02")
            + decimal!(T, "3.467");
        Ok(Peaks {
            fo_f2,
            fo_e,
            nm_e: fo_e_squared * decimal!(T, "0.124"),
            nm_f2: fo_f2 * fo_f2 * decimal!(T, "0.124"),
            hm_f2,
            b2_bot: exponent.exp() * decimal!(T, "4.774"),
        })
    }

    /// The thickness `H0` above the peak (Eqs. 99 to 106).
    fn top(&self, p: &Peaks<T>) -> Step<T> {
        let ka = if (4..=9).contains(&self.month) {
            -(self.azr * decimal!(T, "0.014")) - p.hm_f2 * decimal!(T, "0.008")
                + decimal!(T, "6.705")
        } else {
            let ratio = p.hm_f2 / p.b2_bot;
            ratio * ratio * decimal!(T, "0.097") + p.nm_f2 * decimal!(T, "0.153")
                - decimal!(T, "7.77")
        };
        let kb = join(ka, T::from(2.0), ka - 2.0)?;
        let k = join(T::from(8.0), kb, kb - 8.0)?;
        let ha = k * p.b2_bot;
        let x = (ha - 150.0) / 100.0;
        let v =
            (x * decimal!(T, "0.041163") - decimal!(T, "0.183981")) * x + decimal!(T, "1.424472");
        Ok(ha / v)
    }

    /// The layers below the peak (Eqs. 37 to 39, 79 and 86 to 98).
    fn bottom(&self, p: &Peaks<T>) -> Step<Bottom<T>> {
        let zero = T::from(0.0);
        let depth = p.hm_f2 - 120.0;
        let b1_bot = depth.scale(-2);
        let be_top = b1_bot.max(T::from(7.0));

        let f = join(p.fo_e * decimal!(T, "1.4"), zero, (p.fo_e - 2.0) * 1000.0)?;
        let f = join(zero, f, (p.fo_e - f) * 1000.0)?;
        let share = decimal!(T, "0.85");
        let f = join(f, f * share, (p.fo_f2 * share - f) * 60.0)?;
        // Below 1e-6 it is zero, and below 0.5 there is no F1 layer.
        let has_f1 = order(f, T::from(0.5))? != Ordering::Less;

        // The F2 layer at hmF1 and at 120 km, twice as far below the peak.
        let a1 = p.nm_f2.scale(2);
        let near = -depth / p.b2_bot.scale(1);
        let near_exp = clip_exp(near)?;
        let far_exp = if near.abs().compare(T::from(39.0)) == Some(Ordering::Less) {
            near_exp * near_exp
        } else {
            clip_exp(near.scale(1))?
        };
        let e_rest = p.nm_e - a1 * epstein(far_exp);

        let (a2, a3) = if has_f1 {
            let nm_f1 = f * f * decimal!(T, "0.124");
            let f1_rest = nm_f1 - a1 * epstein(near_exp);
            let least = nm_f1 * decimal!(T, "0.8");
            // The E layer at hmF1. The exponent is above -22.
            let e_shape = if b1_bot.compare(T::from(7.0)) == Some(Ordering::Greater) {
                self.epstein_2
            } else {
                epstein((b1_bot.scale(1) / be_top).exp())
            };
            let mut a2 = zero;
            let mut a3 = p.nm_e.scale(2);
            for _ in 0..5 {
                let a = (f1_rest - a3 * e_shape).scale(2);
                a2 = join(a, least, a - least)?;
                a3 = (e_rest - a2 * self.epstein_2).scale(2);
            }
            (Some(a2), a3)
        } else {
            (None, e_rest.scale(2))
        };
        let a3 = join(a3, decimal!(T, "0.05"), (a3 - decimal!(T, "0.005")) * 60.0)?;
        Ok(Bottom {
            a1,
            a2,
            a3,
            hm_f1: depth.scale(-1) + 120.0,
            b1_top: depth * decimal!(T, "0.15"),
            b1_bot,
            be_top,
        })
    }
}

/// The profile above one place.
pub(super) struct Column<T> {
    peaks: Peaks<T>,
    bottom: Bottom<T>,
    /// The thickness above the peak.
    top: T,
}

impl<T: Real> Column<T> {
    /// The same with other numbers.
    pub(super) fn map<U>(&self, f: impl Fn(T) -> U) -> Column<U> {
        let Self { peaks, bottom, top } = self;
        Column {
            peaks: Peaks {
                fo_f2: f(peaks.fo_f2),
                fo_e: f(peaks.fo_e),
                nm_e: f(peaks.nm_e),
                nm_f2: f(peaks.nm_f2),
                hm_f2: f(peaks.hm_f2),
                b2_bot: f(peaks.b2_bot),
            },
            bottom: Bottom {
                a1: f(bottom.a1),
                a2: bottom.a2.map(&f),
                a3: f(bottom.a3),
                hm_f1: f(bottom.hm_f1),
                b1_top: f(bottom.b1_top),
                b1_bot: f(bottom.b1_bot),
                be_top: f(bottom.be_top),
            },
            top: f(*top),
        }
    }

    pub(super) fn density(&self, height_m: T) -> Step<T> {
        let h = height_m / 1000.0;
        match order(h, self.peaks.hm_f2)? {
            Ordering::Greater => top_density(h, &self.peaks, self.top),
            _ => self.bottom.density(h, &self.peaks),
        }
    }
}

/// `d / upper` for a distance `d = h - peak > 0`, and `d / lower` otherwise.
///
/// Both are zero at the peak, so where the order is open the sum of the two
/// parts, of which one is zero, has a bound that covers either case.
fn over_thickness<T: Real>(h: T, peak: T, distance: T, upper: T, lower: T) -> T {
    match h.compare(peak) {
        Some(Ordering::Greater) => distance / upper,
        Some(_) => distance / lower,
        None => {
            let zero = T::from(0.0);
            distance.max(zero) / upper + distance.min(zero) / lower
        }
    }
}

impl<T: Real> Bottom<T> {
    /// The density at `h` kilometres, up to the F2 peak (Eqs. 109 to 121).
    fn density(&self, h: T, p: &Peaks<T>) -> Step<T> {
        let zero = T::from(0.0);
        let floor = T::from(100.0);
        // At 100 km the factor of Eqs. 116 to 121 is 1, so it does no harm to
        // apply it where the order is open.
        let above = matches!(h.compare(floor), Some(Ordering::Greater | Ordering::Equal));
        let hh = if above { h } else { h.max(floor) };

        let from_peak = hh - p.hm_f2;
        // Between 0 and 10.
        let mut spread = None;
        let mut spread_exp =
            || *spread.get_or_insert_with(|| (T::from(10.0) / (from_peak.abs() + 1.0)).exp());

        // The terms, and below 100 km their logarithmic derivatives.
        let mut sum = zero;
        let mut slope = zero;
        let mut add = |amplitude: T, alpha: T, thickness: T| -> Step<()> {
            if order(alpha.abs(), T::from(25.0))? != Ordering::Greater {
                let e = alpha.exp();
                let term = amplitude * epstein(e);
                sum = sum + term;
                if !above {
                    slope = slope + term * ((-e + 1.0) / (thickness * (e + 1.0)));
                }
            }
            Ok(())
        };
        add(self.a1, from_peak / p.b2_bot, p.b2_bot)?;
        if let Some(a2) = self.a2 {
            let scaled = over_thickness(h, self.hm_f1, hh - self.hm_f1, self.b1_top, self.b1_bot);
            // Below 100 km the point is below hmF1.
            add(a2, scaled * spread_exp(), self.b1_bot)?;
        }
        let e_peak = T::from(120.0);
        let scaled = over_thickness(h, e_peak, hh - e_peak, self.be_top, T::from(5.0));
        add(self.a3, scaled * spread_exp(), T::from(5.0))?;

        if above {
            return Ok(sum);
        }
        if order(sum, zero)? == Ordering::Equal {
            return Ok(zero);
        }
        let bc = -(slope * 10.0 / sum) + 1.0;
        let z = (h - 100.0).min(zero) / 10.0;
        // -z is between 0 and 10.
        Ok(sum * clip_exp(-(bc * z) - (-z).exp() + 1.0)?)
    }
}

/// The density at `h` kilometres above the F2 peak (Eqs. 122 to 128). With
/// `g = 1/8` and `r = 100`, the exponent `dh / (H0 (1 + r g dh / (r H0 + g dh)))`
/// is `dh (r H0 + g dh) / (H0 (r H0 + (1 + r) g dh))`.
fn top_density<T: Real>(h: T, p: &Peaks<T>, h0: T) -> Step<T> {
    let dh = h - p.hm_f2;
    let wide = h0 * 100.0;
    let z = dh * (wide + dh.scale(-3)) / (h0 * (wide + dh * 12.625));
    let e = clip_exp(z)?;
    let shape = if order(e, T::from(1.0e11))? == Ordering::Greater {
        T::from(4.0) / e
    } else {
        epstein(e).scale(2)
    };
    Ok(p.nm_f2 * shape)
}

// ---------------------------------------------------------------------------
// Integration
// ---------------------------------------------------------------------------

/// The K15 sum over the panel around `middle`, and its distance from the G7 sum.
/// `f` takes the nodes in ascending order.
pub(super) fn panel<T: Real>(
    f: &impl Fn(&[T; 15]) -> Step<[T; 15]>,
    middle: T,
    half: T,
) -> Step<(T, T)> {
    let mut places = [middle; 15];
    for (i, &node) in NODES.iter().enumerate() {
        let step = half * T::from(node);
        places[i] = middle - step;
        places[14 - i] = middle + step;
    }
    let values = f(&places)?;
    let mut sum = T::from(0.0);
    let mut gap = T::from(0.0);
    for (i, &weight) in WEIGHTS.iter().enumerate() {
        let y = if i < NODES.len() {
            values[i] + values[14 - i]
        } else {
            values[i]
        };
        let part = y * T::from(weight);
        sum = sum + part;
        gap = gap + part;
        if i % 2 == 1 {
            gap = gap - y * T::from(GAUSS_WEIGHTS[i / 2]);
        }
    }
    Ok((sum * half, gap * half))
}

/// Whether a panel is split: its two sums differ by more than the tolerance,
/// relative to the K15 sum or absolute in `km m^-3`, which is `10^-8` in the units
/// here.
pub(super) fn is_split<T: Real>((sum, gap): (T, T), tolerance: T) -> Step<bool> {
    let limit = tolerance * sum.abs().max(decimal!(T, "1e-8"));
    Ok(order(gap.abs(), limit)? == Ordering::Greater)
}

/// What is integrated along a part of a ray.
pub(super) trait Density<T: Real> {
    /// The densities at the nodes of a panel, in ascending order.
    fn at(&self, places: &[T; 15]) -> Step<[T; 15]>;

    /// Whether less accurate numbers tell that a panel is split. The sums of such a
    /// panel are not used.
    fn is_surely_split(&self, middle: T, half: T, tolerance: T) -> bool;
}

/// The integral of `f` from `a` to `b` by the rule of Annex F.2.6.1.
///
/// The panel number `index` of `2^level` equal ones starts at
/// `a + index (b - a) / 2^level`. After an accepted panel the next one is its
/// right neighbor, taken as large as it was split off.
fn integrate<T: Real>(f: &impl Density<T>, a: T, b: T, tolerance: T) -> Step<T> {
    let width = b - a;
    let mut total = T::from(0.0);
    let (mut level, mut index) = (0, 0u64);
    loop {
        let half = width.scale(-level - 1);
        let middle = a + half * (2 * index + 1) as f64;
        let may_split = level < MAX_LEVEL;
        let mut split = may_split && f.is_surely_split(middle, half, tolerance);
        if !split {
            let sums = panel(&|places| f.at(places), middle, half)?;
            split = may_split && is_split(sums, tolerance)?;
            if !split {
                total = total + sums.0;
            }
        }
        if split {
            level += 1;
            index *= 2;
            continue;
        }
        index += 1;
        while level > 0 && index % 2 == 0 {
            index /= 2;
            level -= 1;
        }
        if level == 0 {
            return Ok(total);
        }
    }
}

/// The equations for one ray.
struct Model<'a> {
    coeffs: &'a GalileoNequickCoeffs,
    ends: Ends<'a>,
    path: Path,
    quantity: Quantity,
}

impl Model<'_> {
    /// The tolerance of a panel whose higher end is at `height_m`
    /// (Section 2.5.8.2.7).
    fn tolerance<T: Real>(height_m: f64) -> T {
        if height_m <= BREAKPOINTS_M[0] {
            decimal!(T, "0.001")
        } else {
            decimal!(T, "0.01")
        }
    }

    fn vertical<T: Real, S: Ray<T>>(
        &self,
        sky: &Sky<T>,
        expansions: &S::Expansions,
        low_m: f64,
        high_m: f64,
    ) -> Step<T> {
        let lat_deg = self.ends.ray.station_lat_deg;
        let (sine, cosine) = sin_cos_degrees::<T, S>(Dd::from(lat_deg));
        let site = Site {
            up: [cosine, T::from(0.0), sine],
            lat_deg: T::from(lat_deg),
            lon_deg: T::from(sky.lon_deg),
        };
        let peaks = sky.peaks::<S>(expansions, &site)?;
        let column = Column {
            bottom: sky.bottom(&peaks)?,
            top: sky.top(&peaks)?,
            peaks,
        };
        let densities = S::in_column(&column);
        let mut total = T::from(0.0);
        let mut a = low_m;
        for b in BREAKPOINTS_M
            .into_iter()
            .filter(|&b| low_m < b && b < high_m)
            .chain([high_m])
        {
            total = total + integrate(&densities, T::from(a), T::from(b), Self::tolerance(b))?;
            a = b;
        }
        Ok(total)
    }

    fn slant<T: Real, S: Ray<T>>(
        &self,
        sky: &Sky<T>,
        expansions: &S::Expansions,
        knots: &[Knot],
    ) -> Step<T> {
        let line = self.ends.line::<T, S>();
        let densities = S::on_line(sky, expansions, &line);
        let ray = self.ends.ray;
        let mut total = T::from(0.0);
        for pair in knots.windows(2) {
            let highest = pair[0].height_m(ray).max(pair[1].height_m(ray));
            total = total
                + integrate(
                    &densities,
                    pair[0].distance(&line),
                    pair[1].distance(&line),
                    Self::tolerance(highest),
                )?;
        }
        Ok(total)
    }

    fn value<T: Real, S: Ray<T>>(&self) -> Step<T> {
        self.value_under::<T, S>(&Sky::new::<S>(self.coeffs, &self.ends)?)
    }

    /// The value under what [`Sky::new`] gives for the receiver of the ray.
    fn value_under<T: Real, S: Ray<T>>(
        &self,
        (sky, expansions): &(Sky<T>, S::Expansions),
    ) -> Step<T> {
        let integral = match &self.path {
            Path::Empty => T::from(0.0),
            &Path::Vertical { low_m, high_m } => {
                self.vertical::<T, S>(sky, expansions, low_m, high_m)?
            }
            Path::Slant { knots, count } => {
                self.slant::<T, S>(sky, expansions, &knots[..*count])?
            }
        };
        Ok(match self.quantity {
            Quantity::SlantTec => integral / 1.0e5,
            // 40.3e16 / 1e5.
            Quantity::Delay { frequency_hz } => {
                integral * 4.03e12 / T::product(frequency_hz, frequency_hz)
            }
        })
    }
}

impl Model<'_> {
    /// The value, and 1 instead of 0 where the profile equations have no solution.
    fn results<T: Real, S: Ray<T>>(&self) -> [T; 2] {
        Self::or_status(self.value::<T, S>())
    }

    fn or_status<T: Real>(value: Step<T>) -> [T; 2] {
        match value {
            Ok(value) => [value, T::from(0.0)],
            Err(Stop::Undecided) => [T::undecided(), T::from(0.0)],
            Err(Stop::Profile) => [T::from(0.0), T::from(1.0)],
        }
    }
}

impl Formula<2> for Model<'_> {
    /// The ends of a ray of some meters or less cancel to so few digits that a
    /// double-double does not decide the value.
    const KEEPS_256_BITS: bool = true;

    fn evaluate<T: Real>(&self) -> [T; 2] {
        self.results::<T, OneByOne>()
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    /// Every table entry times its unit is the integer that its decimal digits
    /// give.
    #[test]
    fn table_units_are_the_printed_decimals() {
        let printed = |v: f64, places: usize| -> i64 {
            let text = format!("{v}");
            let (negative, text) = match text.strip_prefix('-') {
                Some(rest) => (true, rest.to_owned()),
                None => (false, text),
            };
            let (whole, fraction) = text.split_once('.').unwrap_or((&text, ""));
            assert!(fraction.len() <= places, "{v}");
            let digits = format!("{whole}{fraction:0<places$}");
            let value: i64 = digits.parse().expect("digits");
            if negative {
                -value
            } else {
                value
            }
        };
        let f2 = CCIR_F2.iter().flatten().flatten().flatten();
        let fm3 = CCIR_FM3.iter().flatten().flatten().flatten();
        for &v in f2.chain(fm3) {
            assert_eq!(table_units(v), printed(v, 13) as f64, "{v}");
        }
        for &v in MODIP_GRID.iter().flatten() {
            assert_eq!(integer(100.0 * v), printed(v, 2) as f64, "{v}");
        }
        for column in 0..39 {
            assert_eq!(MODIP_GRID[1][column], -90.0);
            assert_eq!(MODIP_GRID[37][column], 90.0);
        }
    }

    /// From the ground, from an orbit, and straight up.
    fn rays() -> impl Iterator<Item = NequickGRayEval> {
        let end = |index: usize, k: usize| {
            let turn = (index * 7 + k * 3) as f64;
            [libm::sin(turn * 13.7) * 80.0, (turn * 11.3) % 360.0 - 180.0]
        };
        (0..12).map(move |index| {
            let [lat, lon] = end(index, 0);
            let from_orbit = index % 3 == 1;
            let [across, along] = if index % 3 == 2 {
                [0.0, 0.0]
            } else {
                end(index, 1).map(|x| 0.25 * x)
            };
            NequickGRayEval {
                month: (index + 1) as u8,
                utc_hours: 1.9 * index as f64,
                station_lon_deg: lon,
                station_lat_deg: lat,
                station_height_m: if from_orbit { 7.0e5 } else { 120.0 },
                satellite_lon_deg: lon + along,
                satellite_lat_deg: (lat + across).clamp(-90.0, 90.0),
                satellite_height_m: 2.02e7,
            }
        })
    }

    const COEFFICIENTS: GalileoNequickCoeffs = GalileoNequickCoeffs {
        ai0: 120.5,
        ai1: 0.35,
        ai2: 0.0025,
    };

    fn ends(ray: &NequickGRayEval) -> Ends<'_> {
        Ends {
            ray,
            lon_deg: [ray.station_lon_deg, ray.satellite_lon_deg].map(normalize_lon_deg),
        }
    }

    /// Rays of several receivers in turn give the bits that each gives alone.
    #[test]
    fn rays_of_one_receiver_share_its_sky() {
        let quantity = Quantity::Delay {
            frequency_hz: 1.57542e9,
        };
        let other = GalileoNequickCoeffs {
            ai0: 121.0,
            ..COEFFICIENTS
        };
        let mut calls = Vec::new();
        for ray in rays().take(4) {
            let mut lower = ray;
            lower.satellite_lat_deg = (0.9 * ray.satellite_lat_deg).clamp(-90.0, 90.0);
            let mut later = ray;
            later.utc_hours = ray.utc_hours + 0.5;
            let mut moved = ray;
            moved.station_height_m += 10.0;
            calls.extend([
                (COEFFICIENTS, ray),
                (COEFFICIENTS, lower),
                (COEFFICIENTS, moved),
                (other, ray),
                (COEFFICIENTS, later),
                (COEFFICIENTS, ray),
            ]);
        }
        let alone: Vec<_> = calls
            .iter()
            .map(|(coeffs, ray)| {
                LAST_SKY.with_borrow_mut(|last| *last = None);
                evaluate(coeffs, ray, quantity).map(f64::to_bits)
            })
            .collect();
        assert!(alone.iter().all(Result::is_ok));
        let in_turn: Vec<_> = calls
            .iter()
            .map(|(coeffs, ray)| evaluate(coeffs, ray, quantity).map(f64::to_bits))
            .collect();
        assert_eq!(in_turn, alone);
    }

    /// The first step decides these rays, with the results of the others.
    #[test]
    fn sums_in_lanes_give_the_same_results() {
        for ray in rays() {
            for quantity in [
                Quantity::SlantTec,
                Quantity::Delay {
                    frequency_hz: 1.0e9,
                },
            ] {
                let ends = ends(&ray);
                let path = ends.path().expect("a path");
                let model = Model {
                    coeffs: &COEFFICIENTS,
                    ends,
                    path,
                    quantity,
                };
                let results = BoundedLanes::round_all(model.results::<BoundedLanes, InLanes>());
                let expected = nearest(&model).ok();
                assert!(results.is_some(), "{ray:?}");
                assert_eq!(results, expected, "{ray:?}");
            }
        }
    }

    /// A panel is taken for split in advance only if it is, also where its sums differ
    /// by hardly less or more than the tolerance.
    #[test]
    fn panels_are_split_in_advance_only_if_they_are_split() {
        type Exact = crate::astro::math::exact::Bounded<Dd>;
        let mut split = 0;
        for ray in rays() {
            let ends = ends(&ray);
            let (sky, expansions) =
                Sky::<BoundedLanes>::new::<InLanes>(&COEFFICIENTS, &ends).expect("a sky");
            let (exact_sky, exact_expansions) =
                Sky::<Exact>::new::<OneByOne>(&COEFFICIENTS, &ends).expect("a sky");
            let line = ends.line::<BoundedLanes, InLanes>();
            let exact_line = ends.line::<Exact, OneByOne>();
            let density = InLanes::on_line(&sky, &expansions, &line);
            let exact_density = OneByOne::on_line(&exact_sky, &exact_expansions, &exact_line);
            let start = line.start.to_f64();
            for (middle, half) in [(6.0e5, 6.0e5), (3.0e5, 3.0e5), (2.5e5, 1.2e5)] {
                let middle = start.abs() + middle;
                let panel_sums = panel(
                    &|places| exact_density.at(places),
                    Exact::from(middle),
                    Exact::from(half),
                );
                let Ok((sum, gap)) = panel_sums else {
                    continue;
                };
                let ratio = gap.abs().to_f64() / sum.abs().to_f64().max(1.0e-8);
                for factor in [0.0, 0.5, 1.0 - 1.0e-5, 1.0 - 1.0e-12, 1.0 + 1.0e-12, 1.5] {
                    let tolerance = ratio * factor;
                    let expected = is_split((sum, gap), Exact::from(tolerance)).ok();
                    let surely = density.is_surely_split(
                        BoundedLanes::from(middle),
                        BoundedLanes::from(half),
                        BoundedLanes::from(tolerance),
                    );
                    if surely {
                        assert_eq!(expected, Some(true), "{ray:?} {middle} {factor}");
                        split += 1;
                    }
                }
            }
        }
        println!("{split} split in advance");
        assert!(split > 20);
    }
}
