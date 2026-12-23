//! How the exact NeQuick-G evaluation goes about its long sums and the points of
//! a ray.
//!
//! [`OneByOne`] works for every number type and takes one operation after the
//! other. [`InLanes`] is for [`BoundedLanes`] numbers. It forms the sums several at a time
//! and with one bound for a whole sum instead of one for each operation, and it
//! evaluates neighboring points of a ray together, except on `wasm32` ([`POINTS`]).
//!
//! # Sums in lanes
//!
//! [`Lanes`] adds products `a b` of numbers that are held in two doubles. It keeps
//! a double `high`, which starts from an anchor `A`, a power of two of at least
//! twice the sum `S` of the magnitudes of all terms, and the sum `low` of
//! everything else. With `u = 2^-53`:
//!
//! - `high` stays between `A/2` and `3A/2`. So it is never below a term, and its
//!   sum with the high part of a product is exact in two doubles after three
//!   operations. The second double is at most `u A`.
//! - The products with a low part, and what they add up to, round by at most
//!   `17u^2 |a b|`, as in [`BoundedLanes`], if the low parts are at most `2u` of the high ones.
//! - After `n` terms `low` is below `n u A + 6u S`, or `(n + 3) u A`, and the `2n`
//!   additions to it round by at most `u` of that each.
//!
//! In all that is below `(2n^2 + 6n + 9) u^2 A`, for up to 28 terms below
//! `1800u^2 A`. [`LANE_ERROR`] is `4096u^2`.

use super::exact::{
    is_split, modip_cell, order, panel, table_units, Column, Density, Line, ModipCell, Sky, Step,
    F2_TERMS, M3000_TERMS,
};
use crate::astro::math::exact::{BoundedLanes, Dd, Decimal, Lane, Real, Rough};
use std::cmp::Ordering;

/// `2^-94 = 4096u^2`: the error of a sum in lanes per unit of its anchor.
const LANE_ERROR: f64 = f64::from_bits(0x3a10_0000_0000_0000);
/// `2^-93 = 8192u^2`: the same for [`Expansion::sum`].
const EXPANSION_ERROR: f64 = f64::from_bits(0x3a20_0000_0000_0000);

/// `64u`: the error of [`Expansion::rough_sum`] per unit of the anchor.
const ROUGH_EXPANSION_ERROR: f64 = 32.0 * f64::EPSILON;
/// `16u`: the error of the modified dip latitude in doubles per unit of the sum of the
/// magnitudes of its coefficients.
const ROUGH_MODIP_ERROR: f64 = 8.0 * f64::EPSILON;

/// What a point of a ray takes, with the numbers `T`.
pub(super) trait Point<T: Real> {
    /// The coefficients of the expansions of foF2 and M(3000)F2.
    type Expansions;

    /// The modified dip latitude; see [`modip_cell`].
    fn modip(lat_deg: T, lon_deg: T) -> Step<T>;

    /// foF2 and M(3000)F2 (Eqs. 52 to 76) for `sin MODIP` and the coordinates `x` and
    /// `y` of the unit vector.
    ///
    /// `cos^n(phi)` times cosine and sine of `n lambda` are the parts of
    /// `(x + i y)^n`. The powers of `sin MODIP` are zero from the first one on that is
    /// at most `1e-30` (Annex F.2.9.3, Note 1).
    fn expand(expansions: &Self::Expansions, sine: T, x: T, y: T) -> Step<[T; 2]>;
}

/// What is the same at every point of a ray, and all points of a panel.
pub(super) trait Ray<T: Real>: Point<T> {
    /// Sine and cosine. An error there counts by the size of the coefficients.
    fn sin_cos(angle: T) -> (T, T);

    /// The Fourier series in time, interpolated in the sunspot number (Eqs. 43 to
    /// 51). `harmonics` holds 1 and the sines and cosines of the hour angle and its
    /// multiples in the order of the columns.
    fn fourier<const ROWS: usize, const COLUMNS: usize>(
        tables: &[[[f64; COLUMNS]; ROWS]; 2],
        harmonics: &[T],
        share: T,
    ) -> [T; ROWS];

    fn expansions(f2: &[T; 76], m3000: &[T; 49]) -> Self::Expansions;

    /// [`Line::density`] by the distance from the foot.
    fn on_line<'a>(
        sky: &'a Sky<T>,
        expansions: &'a Self::Expansions,
        line: &'a Line<T>,
    ) -> impl Density<T> + 'a;

    /// [`Column::density`] by the height in meters.
    fn in_column<'a>(column: &'a Column<T>) -> impl Density<T> + 'a;
}

/// `sine^k` for `k` from 0 to 11.
#[inline(always)]
fn sine_powers<T: Real>(sine: T) -> [T; 12] {
    let mut powers = [T::from(1.0); 12];
    powers[1] = sine;
    for k in 2..12 {
        powers[k] = powers[k / 2] * powers[k - k / 2];
    }
    powers
}

/// The parts of `(x + i y)^n` for `n` from 1 to 8.
#[inline(always)]
pub(super) fn harmonics<T: Real>(x: T, y: T) -> [[T; 2]; 8] {
    let mut harmonics = [[x, y]; 8];
    for n in 2..=8 {
        let ([a, b], [c, d]) = (harmonics[n / 2 - 1], harmonics[n - n / 2 - 1]);
        harmonics[n - 1] = [a * c - b * d, a * d + b * c];
    }
    harmonics
}

// ---------------------------------------------------------------------------
// One operation after the other
// ---------------------------------------------------------------------------

/// The sums for every number type.
pub(super) struct OneByOne;

impl<T: Real> Point<T> for OneByOne {
    type Expansions = ([T; 76], [T; 49]);

    fn modip(lat_deg: T, lon_deg: T) -> Step<T> {
        let (cell, x, y) = modip_cell(lat_deg, lon_deg)?;
        let c = cell.coefficients();
        let in_y: [T; 4] =
            std::array::from_fn(|q| ((y * c[3][q] + c[2][q]) * y + c[1][q]) * y + c[0][q]);
        Ok((in_y[3] * x + in_y[2]) * (x * x) + (in_y[1] * x + in_y[0]))
    }

    fn expand((f2, m3000): &Self::Expansions, sine: T, x: T, y: T) -> Step<[T; 2]> {
        let mut powers = sine_powers(sine);
        // 0.002^11 > 2e-30.
        if sine.abs().compare(T::from(0.002)) != Some(Ordering::Greater) {
            const LEAST: Decimal = Decimal::new("1e-30");
            let mut zero = false;
            for power in &mut powers[1..] {
                zero = zero || order(power.abs(), T::from(LEAST))? != Ordering::Greater;
                if zero {
                    *power = T::from(0.0);
                }
            }
        }
        let harmonics = harmonics(x, y);
        Ok([
            expand_one(f2, &F2_TERMS, &powers, &harmonics),
            expand_one(m3000, &M3000_TERMS, &powers, &harmonics),
        ])
    }
}

impl<T: Real> Ray<T> for OneByOne {
    fn sin_cos(angle: T) -> (T, T) {
        angle.sin_cos()
    }

    fn fourier<const ROWS: usize, const COLUMNS: usize>(
        tables: &[[[f64; COLUMNS]; ROWS]; 2],
        harmonics: &[T],
        share: T,
    ) -> [T; ROWS] {
        let complement = -share + 1.0;
        let scaled: [[T; 2]; COLUMNS] =
            std::array::from_fn(|k| [harmonics[k] * complement, harmonics[k] * share]);
        std::array::from_fn(|row| {
            let mut sum = T::from(0.0);
            for (k, [low, high]) in scaled.iter().enumerate() {
                sum = sum + *low * table_units(tables[0][row][k]);
                sum = sum + *high * table_units(tables[1][row][k]);
            }
            sum / 1.0e13
        })
    }

    fn expansions(f2: &[T; 76], m3000: &[T; 49]) -> Self::Expansions {
        (*f2, *m3000)
    }

    fn on_line<'a>(
        sky: &'a Sky<T>,
        expansions: &'a Self::Expansions,
        line: &'a Line<T>,
    ) -> impl Density<T> + 'a {
        Each(|distance| line.density::<Self>(sky, expansions, distance))
    }

    fn in_column<'a>(column: &'a Column<T>) -> impl Density<T> + 'a {
        Each(|height_m| column.density(height_m))
    }
}

/// The values of a function, one after the other.
struct Each<F>(F);

impl<T: Real, F: Fn(T) -> Step<T>> Density<T> for Each<F> {
    fn at(&self, places: &[T; 15]) -> Step<[T; 15]> {
        let mut values = *places;
        for value in &mut values {
            *value = self.0(*value)?;
        }
        Ok(values)
    }

    fn is_surely_split(&self, _middle: T, _half: T, _tolerance: T) -> bool {
        false
    }
}

/// The sum of the first `count` terms. Added in pairs, most of the sums do not
/// depend on each other, which a processor uses.
fn total<T: Real, const N: usize>(mut terms: [T; N], mut count: usize) -> T {
    while count > 1 {
        let half = count / 2;
        for i in 0..half {
            terms[i] = terms[2 * i] + terms[2 * i + 1];
        }
        if count % 2 == 1 {
            terms[half] = terms[count - 1];
        }
        count -= half;
    }
    terms[0]
}

/// The expansion of Eqs. 61 to 68 or 69 to 76.
fn expand_one<T: Real>(
    coefficients: &[T],
    terms: &[usize],
    powers: &[T; 12],
    harmonics: &[[T; 2]],
) -> T {
    // The polynomial in `sin MODIP` with every `stride`-th coefficient.
    let polynomial = |coefficients: &[T], count: usize, stride: usize| {
        let mut products = [coefficients[0]; 12];
        for k in 1..count {
            products[k] = coefficients[stride * k] * powers[k];
        }
        total(products, count)
    };
    let mut orders = [polynomial(coefficients, terms[0], 1); 17];
    let mut first = terms[0];
    for (n, (&count, harmonic)) in terms[1..].iter().zip(harmonics).enumerate() {
        orders[2 * n + 1] = polynomial(&coefficients[first..], count, 2) * harmonic[0];
        orders[2 * n + 2] = polynomial(&coefficients[first + 1..], count, 2) * harmonic[1];
        first += 2 * count;
    }
    total(orders, 2 * terms.len() - 1)
}

// ---------------------------------------------------------------------------
// In lanes
// ---------------------------------------------------------------------------

/// The terms that are added at a time.
const LANES: usize = 4;

/// The points that are evaluated at a time. The number has no effect on the result. It
/// can have one on the work: a point outside of the range of the shorter functions of
/// [`Rough`] takes the others of its group with it, so a panel may be evaluated that is
/// known to be split otherwise.
///
/// `wasm32` modules are built without vector instructions as a rule, so more than one
/// brings no speed there, only copies of the code. In a module that is optimized for
/// size (`opt-level = "s"`), a slant ray took about seven times as long with four points
/// as with one. With `opt-level = 3` both took about the same time.
const POINTS: usize = if cfg!(target_arch = "wasm32") { 1 } else { 4 };

/// The ways of [`BoundedLanes`] numbers.
pub(super) struct InLanes;

/// The values of a function at [`POINTS`] neighbors at a time.
struct Together<Height, One, Many, RoughOne, RoughMany> {
    /// The height of a place in meters, about.
    height_m: Height,
    one: One,
    many: Many,
    rough_one: RoughOne,
    rough_many: RoughMany,
}

impl<Height, One, Many, RoughOne, RoughMany> Density<BoundedLanes>
    for Together<Height, One, Many, RoughOne, RoughMany>
where
    Height: Fn(f64) -> f64,
    One: Fn(BoundedLanes) -> Step<BoundedLanes>,
    Many: Fn(BoundedLanes<POINTS>) -> Step<BoundedLanes<POINTS>>,
    RoughOne: Fn(Rough) -> Step<Rough>,
    RoughMany: Fn(Rough<POINTS>) -> Step<Rough<POINTS>>,
{
    /// Where neighbors do not take the same branches, that leaves an order open, and
    /// they are evaluated one after the other.
    fn at(&self, places: &[BoundedLanes; 15]) -> Step<[BoundedLanes; 15]> {
        let mut values = *places;
        for group in values.chunks_mut(POINTS) {
            if let Ok(all) = (self.many)(BoundedLanes::from_lanes(filled(group))) {
                group.copy_from_slice(&all.lanes()[..group.len()]);
                continue;
            }
            for value in group {
                *value = (self.one)(*value)?;
            }
        }
        Ok(values)
    }

    /// That is worth its time where it is likely: for panels through the layers up to
    /// the F2 peak that are not thin against them. Which ones are tried has no effect
    /// on the result.
    fn is_surely_split(
        &self,
        middle: BoundedLanes,
        half: BoundedLanes,
        tolerance: BoundedLanes,
    ) -> bool {
        let (place, reach) = (middle.to_f64(), half.to_f64());
        let ends = [place - reach, place + reach].map(&self.height_m);
        let low = ends[0].min(ends[1]);
        if low > 350.0e3 || (ends[0] - ends[1]).abs() < 90.0e3 {
            return false;
        }
        let values = |places: &[Rough; 15]| {
            let mut values = *places;
            for group in values.chunks_mut(POINTS) {
                if let Ok(all) = (self.rough_many)(Rough::from_lanes(filled(group))) {
                    group.copy_from_slice(&all.lanes()[..group.len()]);
                    continue;
                }
                for value in group {
                    *value = (self.rough_one)(*value)?;
                }
            }
            Ok(values)
        };
        panel(&values, middle.into(), half.into())
            .and_then(|sums| is_split(sums, tolerance.into()))
            .unwrap_or(false)
    }
}

/// The numbers of a group, and in its place the first one for each that it lacks.
#[inline(always)]
fn filled<T: Copy, const N: usize>(group: &[T]) -> [T; N] {
    let mut all = [group[0]; N];
    all[..group.len()].copy_from_slice(group);
    all
}

/// Sums of products, one in each lane; see the module text.
struct Lanes<const L: usize> {
    anchor: f64,
    high: [f64; L],
    low: [f64; L],
}

impl<const L: usize> Lanes<L> {
    #[inline(always)]
    fn new(anchor: f64) -> Self {
        Self {
            anchor,
            high: [anchor; L],
            low: [0.0; L],
        }
    }

    /// Adds `(a + a_low) b`.
    #[inline(always)]
    fn add_multiple(&mut self, [a, a_low]: &[[f64; L]; 2], b: &[f64; L]) {
        for i in 0..L {
            let product = Dd::product(a[i], b[i]);
            let sum = Dd::fast_sum(self.high[i], product.hi);
            self.high[i] = sum.hi;
            self.low[i] += sum.lo + (product.lo + a_low[i] * b[i]);
        }
    }

    /// Adds `(a + a_low) (b + b_low)`.
    #[inline(always)]
    fn add(&mut self, [a, a_low]: &[[f64; L]; 2], [b, b_low]: &[[f64; L]; 2]) {
        for i in 0..L {
            let product = Dd::product(a[i], b[i]);
            let sum = Dd::fast_sum(self.high[i], product.hi);
            self.high[i] = sum.hi;
            self.low[i] += sum.lo + (product.lo + (a[i] * b_low[i] + a_low[i] * b[i]));
        }
    }

    /// The high parts without the anchor, which is exact, and the low parts.
    #[inline(always)]
    fn parts(&self) -> [[f64; L]; 2] {
        [self.high.map(|high| high - self.anchor), self.low]
    }
}

/// A power of two from `2 size` to `4 size`, for a normal number `size`.
#[inline(always)]
fn anchor(size: f64) -> f64 {
    f64::from_bits(((size.to_bits() >> 52) + 2) << 52)
}

/// The coefficients of one expansion for [`Lanes`], with bounds.
struct Expansion<const STEPS: usize> {
    /// For each order `n` in longitude and each power of `sin MODIP` the
    /// coefficients of `cos(n lambda)` and `sin(n lambda)`, in two parts.
    steps: [[[f64; 2]; 2]; STEPS],
    /// The anchor of the sums.
    anchor: f64,
    /// The error of the result for exact arguments, per error of `sin MODIP` and per
    /// error of `x` or `y`.
    errors: [f64; 3],
}

/// The expansions of foF2 and M(3000)F2.
pub(super) struct LaneExpansions {
    f2: Expansion<44>,
    m3000: Expansion<28>,
}

impl InLanes {
    /// The harmonics times the shares are below a number `m` in magnitude and have
    /// errors below `e`. With `S` the sum of the magnitudes of a row of both tables,
    /// the sum of the magnitudes of the terms is below `m S`, and the error of the sum
    /// is that of the lanes and `e S`.
    #[inline(always)]
    fn fourier<const ROWS: usize, const COLUMNS: usize>(
        tables: &[[[f64; COLUMNS]; ROWS]; 2],
        harmonics: &[BoundedLanes],
        share: BoundedLanes,
    ) -> [BoundedLanes; ROWS] {
        // Two rows of up to 13 columns.
        const PARTS: usize = 7;
        let used = (2 * COLUMNS).div_ceil(LANES);
        assert!(used <= PARTS && harmonics.len() >= COLUMNS);
        let complement = -share + 1.0;
        let mut scaled = [[[0.0; LANES]; 2]; PARTS];
        // `doubt` is zero, or NaN with an error that is not finite: `max` drops a NaN.
        let (mut most, mut error, mut doubt) = (0.0_f64, 0.0, 0.0);
        for k in 0..COLUMNS {
            for (i, part) in [(k, complement), (COLUMNS + k, share)] {
                let factor = (harmonics[k] * part).settled();
                scaled[i / LANES][0][i % LANES] = factor.hi.0[0];
                scaled[i / LANES][1][i % LANES] = factor.lo.0[0];
                most = most.max(factor.hi.0[0].abs());
                error = factor.error.0[0].max(error);
                doubt += factor.error.0[0] * 0.0;
            }
        }
        const UNIT: Decimal = Decimal::new("1e-13");
        let unit = BoundedLanes::from(UNIT);
        std::array::from_fn(|row| {
            let mut entries = [[0.0; LANES]; PARTS];
            let flat = entries.as_flattened_mut();
            flat[..COLUMNS].copy_from_slice(&tables[0][row]);
            flat[COLUMNS..2 * COLUMNS].copy_from_slice(&tables[1][row]);
            let units = entries.map(|part| part.map(table_units));
            let units = &units[..used];
            let mut size = [0.0; LANES];
            for part in units {
                for i in 0..LANES {
                    size[i] += part[i].abs();
                }
            }
            let size = 1.0 + size.iter().sum::<f64>();
            let anchor = anchor(1.01 * most * size);
            let mut sums = Lanes::new(anchor);
            for (factor, part) in scaled.iter().zip(units) {
                sums.add_multiple(factor, part);
            }
            let [high, low] = sums.parts();
            joined(high, low, LANE_ERROR * anchor + error * size + doubt) * unit
        })
    }

    /// The polynomial of a [`ModipCell`].
    ///
    /// Horner's scheme, first in `y` for each power of `x`, then in `x`. With `s + r` the
    /// polynomial so far, `s y + c` for the high part of `y` is exact in three
    /// doubles, and what is not in the first one goes to `r`.
    ///
    /// With `G` the sum of the magnitudes of the coefficients, `s` is below `G` and `r`,
    /// which grows by at most `5u G` in a step, below `30u G`. A step rounds at most four
    /// times and leaves out the product of `r` with a low part: `200u^2 G`, in six
    /// steps `1200u^2 G`. The derivatives are at most `3G`.
    #[inline(always)]
    fn surface<const N: usize>(
        cells: [ModipCell; N],
        x: BoundedLanes<N>,
        y: BoundedLanes<N>,
    ) -> BoundedLanes<N> {
        let (x, y) = (x.settled(), y.settled());
        // Neighbors are often in one cell.
        let first = cells[0].coefficients();
        let mut c = first.map(|row| row.map(|c| [c; N]));
        let mut sizes = [first.iter().flatten().fold(0.0, |sum, c| sum + c.abs()); N];
        for i in 1..N {
            if cells[i] != cells[0] {
                let other = cells[i].coefficients();
                sizes[i] = other.iter().flatten().fold(0.0, |sum, c| sum + c.abs());
                for (c, other) in c.iter_mut().flatten().zip(other.iter().flatten()) {
                    c[i] = *other;
                }
            }
        }
        let step = |[s, r]: [[f64; N]; 2], at: BoundedLanes<N>, [c, c_low]: [[f64; N]; 2]| {
            let mut next = [[0.0; N]; 2];
            for i in 0..N {
                let (at, at_low) = (at.hi.0[i], at.lo.0[i]);
                let product = Dd::product(s[i], at);
                let sum = Dd::sum(product.hi, c[i]);
                let low = (r[i] * at + s[i] * at_low) + (product.lo + c_low[i]);
                next[0][i] = sum.hi;
                next[1][i] = low + sum.lo;
            }
            next
        };
        let in_y: [[[f64; N]; 2]; 4] = std::array::from_fn(|q| {
            (0..3).rev().fold([c[3][q], [0.0; N]], |sum, p| {
                step(sum, y, [c[p][q], [0.0; N]])
            })
        });
        let [hi, lo] = (0..3).rev().fold(in_y[3], |sum, q| step(sum, x, in_y[q]));
        BoundedLanes {
            hi: Lane(hi),
            lo: Lane(lo),
            error: Lane(std::array::from_fn(|i| {
                sizes[i] * (LANE_ERROR + 3.1 * (x.error.0[i] + y.error.0[i]))
            })),
        }
    }
}

impl<const STEPS: usize> Expansion<STEPS> {
    fn new(coefficients: &[BoundedLanes], terms: &[usize]) -> Self {
        let mut steps = [[[0.0; 2]; 2]; STEPS];
        let mut coefficients = coefficients.iter();
        let mut sizes = [0.0; 3];
        let (mut start, mut error) = (0, 0.0);
        for (n, &count) in terms.iter().enumerate() {
            for (k, step) in steps[start..start + count].iter_mut().enumerate() {
                for (side, c) in coefficients.by_ref().take(2.min(n + 1)).enumerate() {
                    let c = c.settled();
                    step[0][side] = c.hi.0[0];
                    step[1][side] = c.lo.0[0];
                    error += c.error.0[0];
                    for (size, factor) in sizes.iter_mut().zip([1, k, 3 * n]) {
                        *size += 1.01 * factor as f64 * c.hi.0[0].abs();
                    }
                }
            }
            start += count;
        }
        let anchor = anchor(sizes[0]);
        Self {
            steps,
            anchor,
            errors: [EXPANSION_ERROR * anchor + error, sizes[1], sizes[2]],
        }
    }

    /// In units of `u^2 A` for errors and of `u A` for low parts, with `S <= A/2` for the
    /// sum of the magnitudes of all coefficients, for the 44 steps of foF2. The others
    /// give less. `sine`, `x`, `y` and the coefficients have low parts below `u` of the
    /// high ones.
    ///
    /// A step adds a product `(a + a') (b + b')` to `high + low`, where the dashes are
    /// for low parts. The product `a' b'` is left out. The sum of the high parts leaves
    /// 1 to the low one. The products `a b'` and `a' b`, their sum and the ones with the
    /// two exact rests round by their size, and `low` by its new size.
    ///
    /// - A power `k` of the sine then has a low part below `(2k - 1) u`, which is
    ///   `l_k = 1 + l_i + l_j` for the product of two powers, and an error `e_k` below
    ///   `e_i + e_j + 4 l_k`: at most 21 and 272.
    /// - The parts of `(x + i y)^n = (x + i y)^i (x + i y)^j` have low parts below
    ///   `L_n = 2 + sqrt(2) (L_i + L_j)`, since `|a| + |b| <= sqrt(2)`, and errors below
    ///   `sqrt(2) (E_i + E_j) + 5 L_n`: at most 47 and 650. Both errors together count
    ///   for `(272 + 650)/2 = 461`.
    /// - A sum over `m` powers with coefficients of the sum `s` has a low part below
    ///   `m + 23 s`: 1 for each addition, and for each term the rounding of the product
    ///   and the low parts of the coefficient and of the power, `1 + 1 + 21`. In a step
    ///   with the coefficient `c`, the part left out and the forming of the term have
    ///   `(5 * 21 + 6) c + 1`, and `low` has up to `m + 23 s`. In all that is
    ///   `111 s + m + m (m + 1)/2 + 23 m s`. There is one sum for the order 0 and two for
    ///   each other, and the `s` add up to 1/2: 640.
    /// - The product of the low part of such a sum with the one of its harmonic,
    ///   `L_n (m + 23 s)`, is left out: 1,100.
    /// - The two sums over the orders have low parts that grow by `1 + 48 s + (m + 23 s)`
    ///   in a step. Forming the term rounds by `190 s + 4 (m + 23 s) + 1`: 470 for all, and
    ///   the low parts add up to 930.
    /// - The two sums at the end round by the low parts of both, below 130 each: 260.
    /// - What is taken for zero below `1e-30` is less than `86u^2` per term: 43.
    ///
    /// The sum is below 4,000, and [`EXPANSION_ERROR`] is 8,192. An error `e` of the sine
    /// changes its power `k` by `k e`, and one of `x` and `y` the parts of
    /// `(x + i y)^n` by less than `3n e`: with `sqrt(2) (E_i + E_j)`, 22.7 for `n = 8`.
    #[inline(always)]
    fn sum<const N: usize>(
        &self,
        terms: &[usize],
        powers: &[BoundedLanes<N>; 12],
        harmonics: &[[BoundedLanes<N>; 2]; 8],
    ) -> BoundedLanes<N> {
        let mut orders = [(); N].map(|()| Lanes::new(self.anchor));
        let mut steps = self.steps.iter();
        for (n, &count) in terms.iter().enumerate() {
            let mut sums = [(); N].map(|()| Lanes::new(self.anchor));
            for (power, step) in powers.iter().zip(steps.by_ref().take(count)) {
                for (i, sums) in sums.iter_mut().enumerate() {
                    sums.add(step, &[[power.hi.0[i]; 2], [power.lo.0[i]; 2]]);
                }
            }
            for (i, (orders, sums)) in orders.iter_mut().zip(&sums).enumerate() {
                let factor = match n {
                    0 => [[1.0, 0.0], [0.0; 2]],
                    _ => {
                        let [c, s] = &harmonics[n - 1];
                        [[c.hi.0[i], s.hi.0[i]], [c.lo.0[i], s.lo.0[i]]]
                    }
                };
                orders.add(&sums.parts(), &factor);
            }
        }
        let [own, by_sine, by_place] = self.errors;
        let (sine, [x, y]) = (powers[1], harmonics[0]);
        BoundedLanes::from_lanes(std::array::from_fn(|i| {
            let [high, low] = orders[i].parts();
            let sum = Dd::sum(high[0], high[1]);
            let (by, moved) = (sine.error.0[i], x.error.0[i] + y.error.0[i]);
            // Where the errors are not small, their products count as well.
            let error = if by + moved < 1.0e-9 {
                own + by_sine * by + by_place * moved
            } else {
                f64::INFINITY
            };
            one_lane(sum.hi, sum.lo + (low[0] + low[1]), error)
        }))
    }

    /// The sum in doubles. In units of `u S`: a term has 1 for the coefficient, 11 for
    /// the power, 2 for the products, 36 for the harmonic, which has `3 + sqrt(2) (e_i + e_j)`
    /// after each product, and 22 for the sums. That is less than `64u A`.
    #[inline(always)]
    fn rough_sum<const N: usize>(
        &self,
        terms: &[usize],
        powers: &[Rough<N>; 12],
        harmonics: &[[Rough<N>; 2]; 8],
    ) -> Rough<N> {
        let mut result = [0.0; N];
        let mut steps = self.steps.iter();
        for (n, &count) in terms.iter().enumerate() {
            let mut sums = [[0.0; N]; 2];
            for (power, [step, _]) in powers.iter().zip(steps.by_ref().take(count)) {
                for (sum, c) in sums.iter_mut().zip(step) {
                    for i in 0..N {
                        sum[i] += c * power.value.0[i];
                    }
                }
            }
            for i in 0..N {
                result[i] += match n {
                    0 => sums[0][i],
                    _ => {
                        let [c, s] = &harmonics[n - 1];
                        sums[0][i] * c.value.0[i] + sums[1][i] * s.value.0[i]
                    }
                };
            }
        }
        let [_, by_sine, by_place] = self.errors;
        let (sine, [x, y]) = (powers[1], harmonics[0]);
        Rough {
            value: Lane(result),
            error: Lane(std::array::from_fn(|i| {
                let (by, moved) = (sine.error.0[i], x.error.0[i] + y.error.0[i]);
                if by + moved < 1.0e-9 {
                    ROUGH_EXPANSION_ERROR * self.anchor + by_sine * by + by_place * moved
                } else {
                    f64::INFINITY
                }
            })),
        }
    }
}

impl<const N: usize> Point<BoundedLanes<N>> for InLanes {
    type Expansions = LaneExpansions;

    #[inline(always)]
    fn modip(lat_deg: BoundedLanes<N>, lon_deg: BoundedLanes<N>) -> Step<BoundedLanes<N>> {
        let (lat_deg, lon_deg) = (lat_deg.lanes(), lon_deg.lanes());
        let (cell, x, y) = modip_cell(lat_deg[0], lon_deg[0])?;
        let (mut cells, mut xs, mut ys) = ([cell; N], [x; N], [y; N]);
        for i in 1..N {
            (cells[i], xs[i], ys[i]) = modip_cell(lat_deg[i], lon_deg[i])?;
        }
        let (x, y) = (BoundedLanes::from_lanes(xs), BoundedLanes::from_lanes(ys));
        Ok(Self::surface(cells, x, y))
    }

    #[inline(always)]
    fn expand(
        expansions: &LaneExpansions,
        sine: BoundedLanes<N>,
        x: BoundedLanes<N>,
        y: BoundedLanes<N>,
    ) -> Step<[BoundedLanes<N>; 2]> {
        let powers = sine_powers(sine.settled());
        let harmonics = harmonics(x.settled(), y.settled());
        Ok([
            expansions.f2.sum(&F2_TERMS, &powers, &harmonics),
            expansions.m3000.sum(&M3000_TERMS, &powers, &harmonics),
        ])
    }
}

impl Ray<BoundedLanes> for InLanes {
    fn sin_cos(angle: BoundedLanes) -> (BoundedLanes, BoundedLanes) {
        angle.slow_sin_cos()
    }

    fn fourier<const ROWS: usize, const COLUMNS: usize>(
        tables: &[[[f64; COLUMNS]; ROWS]; 2],
        harmonics: &[BoundedLanes],
        share: BoundedLanes,
    ) -> [BoundedLanes; ROWS] {
        Self::fourier(tables, harmonics, share)
    }

    fn expansions(f2: &[BoundedLanes; 76], m3000: &[BoundedLanes; 49]) -> LaneExpansions {
        LaneExpansions {
            f2: Expansion::new(f2, &F2_TERMS),
            m3000: Expansion::new(m3000, &M3000_TERMS),
        }
    }

    fn on_line<'a>(
        sky: &'a Sky<BoundedLanes>,
        expansions: &'a LaneExpansions,
        line: &'a Line<BoundedLanes>,
    ) -> impl Density<BoundedLanes> + 'a {
        let (skies, lines) = (
            sky.map(BoundedLanes::spread),
            line.map(BoundedLanes::spread),
        );
        let (rough_sky, rough_line) = (sky.map(Rough::from), line.map(Rough::from));
        let rough_skies = rough_sky.map(Rough::spread);
        let rough_lines = rough_line.map(Rough::spread);
        Together {
            height_m: |distance| line.height_m(distance),
            one: move |x| line.density::<Self>(sky, expansions, x),
            many: move |x| lines.density::<Self>(&skies, expansions, x),
            rough_one: move |x| rough_line.density::<Self>(&rough_sky, expansions, x),
            rough_many: move |x| rough_lines.density::<Self>(&rough_skies, expansions, x),
        }
    }

    fn in_column<'a>(column: &'a Column<BoundedLanes>) -> impl Density<BoundedLanes> + 'a {
        let columns = column.map(BoundedLanes::spread);
        let rough_column = column.map(Rough::from);
        let rough_columns = rough_column.map(Rough::spread);
        Together {
            height_m: |height_m| height_m,
            one: move |x| column.density(x),
            many: move |x| columns.density(x),
            rough_one: move |x| rough_column.density(x),
            rough_many: move |x| rough_columns.density(x),
        }
    }
}

impl<const N: usize> Point<Rough<N>> for InLanes {
    type Expansions = LaneExpansions;

    /// Horner's scheme rounds twice in a step, so its six steps have less than `16u` of
    /// the sum of the magnitudes of the coefficients.
    #[inline(always)]
    fn modip(lat_deg: Rough<N>, lon_deg: Rough<N>) -> Step<Rough<N>> {
        let (lat_deg, lon_deg) = (lat_deg.lanes(), lon_deg.lanes());
        let mut result = lat_deg;
        let mut last = None;
        for i in 0..N {
            let (cell, x, y) = modip_cell(lat_deg[i], lon_deg[i])?;
            let (_, c) = *last
                .filter(|(other, _)| *other == cell)
                .get_or_insert_with(|| (cell, cell.coefficients()));
            last = Some((cell, c));
            let (at, up) = (x.value.0[0], y.value.0[0]);
            let in_y: [f64; 4] =
                std::array::from_fn(|q| ((c[3][q] * up + c[2][q]) * up + c[1][q]) * up + c[0][q]);
            let size = c.iter().flatten().fold(0.0, |sum, c| sum + c.abs());
            result[i] = Rough {
                value: Lane([((in_y[3] * at + in_y[2]) * at + in_y[1]) * at + in_y[0]]),
                error: Lane([size * (ROUGH_MODIP_ERROR + 3.1 * (x.error.0[0] + y.error.0[0]))]),
            };
        }
        Ok(Rough::from_lanes(result))
    }

    #[inline(always)]
    fn expand(
        expansions: &LaneExpansions,
        sine: Rough<N>,
        x: Rough<N>,
        y: Rough<N>,
    ) -> Step<[Rough<N>; 2]> {
        let (powers, harmonics) = (sine_powers(sine), harmonics(x, y));
        Ok([
            expansions.f2.rough_sum(&F2_TERMS, &powers, &harmonics),
            expansions
                .m3000
                .rough_sum(&M3000_TERMS, &powers, &harmonics),
        ])
    }
}

/// The sum of all lanes. The low parts round by a few units of their size.
#[inline(always)]
fn joined(high: [f64; LANES], low: [f64; LANES], error: f64) -> BoundedLanes {
    let (a, b) = (Dd::sum(high[0], high[1]), Dd::sum(high[2], high[3]));
    let sum = Dd::sum(a.hi, b.hi);
    let low = (low[0] + low[1]) + (low[2] + low[3]);
    one_lane(sum.hi, sum.lo + ((a.lo + b.lo) + low), error)
}

#[inline(always)]
fn one_lane(hi: f64, lo: f64, error: f64) -> BoundedLanes {
    BoundedLanes {
        hi: Lane([hi]),
        lo: Lane([lo]),
        error: Lane([error]),
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::astro::math::exact::Wide;
    use crate::ionex::nequick_g_data::{CCIR_F2, CCIR_FM3};

    type Exact = Wide<4>;

    /// SplitMix64.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform from `-size` to `size`.
        fn within(&mut self, size: f64) -> f64 {
            size * (libm::scalbn((self.next() >> 11) as f64, -52) - 1.0)
        }

        /// A number at `x` with a low part that is not normalized, and the exact one:
        /// it is as far from the value as the error allows. Some low parts are nearly as
        /// large as the high one.
        fn number(&mut self, x: f64, error: f64) -> (BoundedLanes, Exact) {
            let size = if self.next().is_multiple_of(4) {
                -2
            } else {
                -46
            };
            let lo = self.within(libm::scalbn(1.0, size)) * x;
            let hi = x - lo;
            let side = if self.next() & 1 == 0 { 2.0 } else { -2.0 };
            let exact = Exact::from(hi) + lo + Exact::from(error) * side;
            (one_lane(hi, lo, error), exact)
        }
    }

    /// The distance from the exact number in units of the largest one that the
    /// bound allows, which is half as much for exact arguments.
    fn part(hi: f64, lo: f64, error: f64, exact: Exact, is_exact: bool) -> f64 {
        let distance = Real::to_f64(Real::abs(exact - hi - lo));
        let part = distance / if is_exact { error } else { 2.0 * error };
        assert!(part <= 1.0, "{part} of {error:e} for {hi}");
        part
    }

    fn check_bounded<const N: usize>(
        result: BoundedLanes<N>,
        exact: [Exact; N],
        is_exact: bool,
    ) -> f64 {
        (0..N).fold(0.0, |largest, i| {
            let [hi, lo, error] = [result.hi, result.lo, result.error].map(|lane| lane[i]);
            largest.max(part(hi, lo, error, exact[i], is_exact))
        })
    }

    fn check_rough<const N: usize>(result: Rough<N>, exact: [Exact; N], is_exact: bool) -> f64 {
        (0..N).fold(0.0, |largest, i| {
            largest.max(part(
                result.value[i],
                0.0,
                result.error[i],
                exact[i],
                is_exact,
            ))
        })
    }

    fn pairs<const N: usize>(numbers: [(BoundedLanes, Exact); N]) -> (BoundedLanes<N>, [Exact; N]) {
        (
            BoundedLanes::from_lanes(numbers.map(|x| x.0)),
            numbers.map(|x| x.1),
        )
    }

    fn in_time<const ROWS: usize, const COLUMNS: usize>(
        tables: &[[[f64; COLUMNS]; ROWS]; 2],
        stream: &mut Stream,
        error: f64,
    ) -> f64 {
        let mut numbers = [(BoundedLanes::from(1.0), Exact::from(1.0)); 13];
        for number in &mut numbers[1..] {
            let x = stream.within(1.0);
            *number = stream.number(x, error);
        }
        let share = 1.0 + stream.within(1.0);
        let (share, exact_share) = stream.number(share, error);
        let results = InLanes::fourier(tables, &numbers.map(|x| x.0), share);
        let exact = <OneByOne as Ray<Exact>>::fourier(tables, &numbers.map(|x| x.1), exact_share);
        results
            .into_iter()
            .zip(exact)
            .fold(0.0, |largest: f64, (result, exact)| {
                largest.max(check_bounded(result, [exact], error == 0.0))
            })
    }

    /// The parts of the error of [`Expansion::sum`] for foF2, counted as in its text.
    fn expansion_parts() -> [f64; 6] {
        let root = std::f64::consts::SQRT_2;
        // Low parts and errors of the powers and of the harmonics, from the first on.
        let (mut powers_low, mut powers_error) = (vec![0.0, 1.0], vec![0.0, 0.0]);
        let (mut l, mut e) = (vec![0.0, 1.0], vec![0.0, 0.0]);
        for k in 2..12 {
            let (i, j) = (k / 2, k - k / 2);
            powers_low.push(1.0 + powers_low[i] + powers_low[j]);
            powers_error.push(powers_error[i] + powers_error[j] + 4.0 * powers_low[k]);
        }
        for n in 2..9 {
            let (i, j) = (n / 2, n - n / 2);
            l.push(2.0 + root * (l[i] + l[j]));
            e.push(root * (e[i] + e[j]) + 5.0 * l[n]);
        }
        let inherited = 0.5 * (powers_error[11] + e[8]);
        // The terms with the sum `S` count for the order that has the most of them.
        let largest = |f: &dyn Fn(usize) -> f64| (0..9).map(f).fold(0.0, f64::max) * 0.5;
        let lanes = |n: usize| if n == 0 { 1.0 } else { 2.0 };
        let m = |n: usize| F2_TERMS[n] as f64;
        let total = |f: &dyn Fn(usize) -> f64| (0..9).map(f).sum::<f64>();
        let own_low = 2.0 + powers_low[11];
        let powers = total(&|n| lanes(n) * (m(n) + 0.5 * m(n) * (m(n) + 1.0)))
            + largest(&|n| 5.0 * powers_low[11] + 6.0 + own_low * m(n));
        let left_out =
            total(&|n| if n == 0 { 0.0 } else { 2.0 * l[n] * m(n) }) + largest(&|n| l[n] * own_low);
        let forming = total(&|n| lanes(n) * (4.0 * m(n) + 1.0)) + 0.5 * (190.0 + 4.0 * own_low);
        // What an order adds to the low part stays there for the later ones.
        let growth = |n: usize| 1.0 + m(n);
        let later = |n: usize| (9 - n) as f64;
        let lows =
            total(&|n| lanes(n) * growth(n) * later(n)) + largest(&|n| (48.0 + own_low) * later(n));
        let at_the_end = 2.0 * (total(&|n| lanes(n) * growth(n)) + 0.5 * (48.0 + own_low));
        [inherited, powers, left_out, forming, lows, at_the_end]
    }

    /// The errors of ordinary sums stay far below the bounds of the derivations, so
    /// comparisons do not show a constant that is too small for them.
    #[test]
    fn constants_are_those_of_the_derivations() {
        let unit = libm::scalbn(1.0, -106);
        // Two products for each column of the time series, and the last sums.
        let terms = (2 * CCIR_F2[0][0][0].len() + 2) as f64;
        assert_eq!(terms, 28.0);
        assert!((2.0 * terms * terms + 6.0 * terms + 9.0) * unit <= LANE_ERROR);
        let parts = expansion_parts();
        // Those in the text of `Expansion::sum`.
        for (part, most) in parts
            .into_iter()
            .zip([461.0, 640.0, 1_100.0, 470.0, 930.0, 260.0])
        {
            assert!((0.95 * most..=most).contains(&part), "{part}, not {most}");
        }
        assert!((parts.iter().sum::<f64>() + 43.0) * unit <= EXPANSION_ERROR);
        let unit = libm::scalbn(1.0, -53);
        // The parts in the text of `Expansion::rough_sum`, for an anchor of twice the sum.
        let parts = [1.0, 11.0, 2.0, 36.0, 22.0];
        assert!(parts.iter().sum::<f64>() * unit <= 2.0 * ROUGH_EXPANSION_ERROR);
        // Two roundings in each of the six steps.
        assert!(2.0 * 6.0 * unit <= ROUGH_MODIP_ERROR);
    }

    #[test]
    fn sums_in_time_keep_their_bound() {
        let mut stream = Stream(1);
        let mut largest = [0.0_f64; 2];
        for (month, (f2, m3000)) in CCIR_F2.iter().zip(&CCIR_FM3).enumerate() {
            for (kind, error) in [0.0, 1.0e-13].into_iter().enumerate() {
                let parts = [
                    in_time(f2, &mut stream, error),
                    in_time(m3000, &mut stream, error),
                ];
                assert!(parts.iter().all(|&part| part > 0.0), "{month}");
                largest[kind] = largest[kind].max(parts[0]).max(parts[1]);
            }
        }
        println!("{largest:?}");
        assert!(largest[1] > 0.1);
        // The bound of a lane counts on normalized factors. Those that are not have a
        // large bound themselves, which hides it, but leave their sum in the low part.
        let harmonics = [one_lane(libm::scalbn(1.0, -60), 0.5, 0.0); 13];
        for result in InLanes::fourier(&CCIR_F2[0], &harmonics, BoundedLanes::from(0.5)) {
            assert!(result.lo[0].abs() <= 1.0e-12 * result.hi[0].abs());
        }
        // An error that is not finite is not lost.
        let mut harmonics = [BoundedLanes::from(0.5); 13];
        harmonics[3].error = Lane([f64::NAN]);
        let results = InLanes::fourier(&CCIR_F2[0], &harmonics, BoundedLanes::from(0.5));
        assert!(results.iter().all(|x| !x.error[0].is_finite()));
    }

    /// Random coefficients, often with a few large ones only, or `aligned`: all
    /// positive and above the exact ones.
    fn coefficients<const N: usize>(
        stream: &mut Stream,
        error: f64,
        aligned: bool,
    ) -> [(BoundedLanes, Exact); N] {
        let spread = 1 + stream.next() % 30;
        std::array::from_fn(|_| {
            let size = libm::scalbn(10.0, -((stream.next() % spread) as i32));
            let x = stream.within(size);
            if aligned {
                let x = x.abs();
                return (one_lane(x, 0.0, error), Exact::from(x) - error * 2.0);
            }
            stream.number(x, error * size)
        })
    }

    #[test]
    fn expansions_keep_their_bounds() {
        let mut stream = Stream(2);
        let mut largest = [[0.0_f64; 2]; 2];
        for index in 0..600 {
            let error = if index % 2 == 0 { 0.0 } else { 1.0e-20 };
            // All terms and all changes of them have one sign.
            let aligned = index % 8 > 5;
            let f2: [_; 76] = coefficients(&mut stream, error, aligned);
            let m3000: [_; 49] = coefficients(&mut stream, error, aligned);
            let lanes =
                <InLanes as Ray<BoundedLanes>>::expansions(&f2.map(|c| c.0), &m3000.map(|c| c.0));
            let exact = (f2.map(|c| c.1), m3000.map(|c| c.1));

            // Sines down to the size where powers are taken for zero.
            let small = libm::scalbn(1.0, -((stream.next() % 24) as i32) * (index % 3));
            let sine = std::array::from_fn(|_| {
                let x = stream.within(small);
                stream.number(x, error)
            });
            let places: [[f64; 2]; 4] = std::array::from_fn(|_| {
                let angle = stream.within(std::f64::consts::PI);
                let radius = if index % 5 == 0 {
                    1.0
                } else {
                    stream.within(1.0)
                };
                [radius * libm::cos(angle), radius * libm::sin(angle)]
            });
            let x = places.map(|place| stream.number(place[0], error));
            let y = places.map(|place| stream.number(place[1], error));
            let near_one = [(); 4].map(|()| {
                let x = 0.999 - stream.within(0.001).abs();
                (one_lane(x, 0.0, error), Exact::from(x) - error * 2.0)
            });
            let zero = [(BoundedLanes::from(0.0), Exact::ZERO); 4];
            let (sine, x, y) = match (aligned, index % 16 > 7) {
                (false, _) => (sine, x, y),
                (true, true) => (
                    near_one,
                    [(BoundedLanes::from(1.0), Exact::from(1.0)); 4],
                    zero,
                ),
                (true, false) => (
                    [(BoundedLanes::from(1.0), Exact::from(1.0)); 4],
                    near_one,
                    zero,
                ),
            };
            let ((sine, exact_sine), (x, exact_x), (y, exact_y)) =
                (pairs(sine), pairs(x), pairs(y));

            let exact: [[Exact; 2]; 4] = std::array::from_fn(|i| {
                <OneByOne as Point<Exact>>::expand(&exact, exact_sine[i], exact_x[i], exact_y[i])
                    .expect("one value")
            });
            let results = <InLanes as Point<BoundedLanes<4>>>::expand(&lanes, sine, x, y);
            let rough =
                <InLanes as Point<Rough<4>>>::expand(&lanes, sine.into(), x.into(), y.into());
            let (results, rough) = (results.expect("sums"), rough.expect("sums"));
            for k in 0..2 {
                let exact = exact.map(|both| both[k]);
                let kind = usize::from(error != 0.0);
                let parts = [
                    check_bounded(results[k], exact, error == 0.0),
                    check_rough(rough[k], exact, false),
                ];
                for (largest, part) in largest[kind].iter_mut().zip(parts) {
                    *largest = largest.max(part);
                }
            }
        }
        println!("{largest:?}");
        // For exact arguments, and mostly inherited.
        assert!(largest[0][0] > 0.001 && largest[1][0] > 0.5);
    }

    #[test]
    fn modip_in_lanes_keeps_its_bounds() {
        let mut stream = Stream(3);
        let mut largest = [[0.0_f64; 2]; 2];
        let mut count = 0;
        for index in 0..4_000 {
            let error = if index % 2 == 0 { 0.0 } else { 1.0e-13 };
            // Neighbors, often in one cell.
            let (lat, lon) = (stream.within(89.9), stream.within(180.0));
            let near = if index % 3 == 0 { 10.0 } else { 0.1 };
            let lats = std::array::from_fn(|_| {
                let x = (lat + stream.within(near)).clamp(-90.0, 90.0);
                stream.number(x, error)
            });
            let lons = std::array::from_fn(|_| {
                let x = lon + stream.within(near);
                stream.number(x, error)
            });
            let ((lat, exact_lat), (lon, exact_lon)) = (pairs(lats), pairs(lons));
            let result = <InLanes as Point<BoundedLanes<4>>>::modip(lat, lon);
            let rough = <InLanes as Point<Rough<4>>>::modip(lat.into(), lon.into());
            let (Ok(result), Ok(rough)) = (result, rough) else {
                continue;
            };
            count += 1;
            let exact = std::array::from_fn(|i| {
                <OneByOne as Point<Exact>>::modip(exact_lat[i], exact_lon[i]).expect("one value")
            });
            let kind = usize::from(error != 0.0);
            let parts = [
                check_bounded(result, exact, error == 0.0),
                check_rough(rough, exact, false),
            ];
            for (largest, part) in largest[kind].iter_mut().zip(parts) {
                *largest = largest.max(part);
            }
        }
        println!("{count} {largest:?}");
        assert!(count > 3_500);
    }

    /// The bounds contain the error of the sums themselves, also where those of the
    /// arguments are large against what occurs.
    #[test]
    fn bounds_contain_the_errors_of_the_sums() {
        let unit = libm::scalbn(1.0, -53);
        // The time series, for harmonics and a share that are doubles.
        let harmonics = [BoundedLanes::from(1.0); 13];
        let results = InLanes::fourier(&CCIR_F2[0], &harmonics, BoundedLanes::from(0.25));
        for (row, result) in results.into_iter().enumerate() {
            let entries = CCIR_F2[0].iter().flat_map(|table| &table[row]);
            // The largest factor is 3/4.
            let size = entries.map(|c| 0.75 * c.abs()).sum::<f64>();
            assert!(result.error[0] >= 1_800.0 * unit * unit * 2.0 * size);
        }

        // Points that are doubles: Horner's scheme in doubles has six steps.
        for (lat, lon) in [(47.3, 8.6), (-71.9, -170.2), (2.5, 91.0)] {
            let [lat, lon] = [lat, lon].map(Rough::<1>::from);
            let (cell, x, y) = modip_cell(lat, lon).expect("a cell");
            let size = cell
                .coefficients()
                .iter()
                .flatten()
                .map(|c| c.abs())
                .sum::<f64>();
            let slope = 3.1 * (x.error[0] + y.error[0]);
            let result = <InLanes as Point<Rough<1>>>::modip(lat, lon).expect("one value");
            assert!(result.error[0] >= size * (12.0 * unit + slope) * (1.0 - 4.0 * unit));
        }

        // The expansions in doubles, for a sine and a place without errors.
        let mut stream = Stream(4);
        for _ in 0..200 {
            let f2: [BoundedLanes; 76] = std::array::from_fn(|_| stream.within(1.0).into());
            let m3000: [BoundedLanes; 49] = std::array::from_fn(|_| stream.within(1.0).into());
            let [sine, x, y] = [0.0; 3].map(|_| stream.within(0.7));
            let lanes = <InLanes as Ray<BoundedLanes>>::expansions(&f2, &m3000);
            let exact = (f2, m3000);
            let results =
                <InLanes as Point<Rough<1>>>::expand(&lanes, sine.into(), x.into(), y.into())
                    .expect("sums");
            let exact = (
                exact.0.map(|c| Exact::from(c.hi[0])),
                exact.1.map(|c| Exact::from(c.hi[0])),
            );
            let exact = <OneByOne as Point<Exact>>::expand(&exact, sine.into(), x.into(), y.into())
                .expect("one value");
            for (result, exact) in results.into_iter().zip(exact) {
                check_rough(result, [exact], true);
            }
        }
    }

    /// The bounds of the expansions are linear in the errors of the sine and of the
    /// place, which holds for small ones only.
    #[test]
    fn expansions_refuse_large_errors() {
        let ones = ([BoundedLanes::from(1.0); 76], [BoundedLanes::from(1.0); 49]);
        let lanes = <InLanes as Ray<BoundedLanes>>::expansions(&ones.0, &ones.1);
        let at = |x: f64, error: f64| one_lane(x, 0.0, error);
        for (errors, is_small) in [
            ([0.99e-9, 0.0, 0.0], true),
            ([0.0, 0.99e-9, 0.0], true),
            ([0.33e-9, 0.33e-9, 0.33e-9], true),
            ([1.01e-9, 0.0, 0.0], false),
            ([0.0, 1.01e-9, 0.0], false),
            ([0.0, 0.0, 1.01e-9], false),
            ([0.34e-9, 0.34e-9, 0.34e-9], false),
        ] {
            let [sine, x, y] = [at(0.5, errors[0]), at(0.6, errors[1]), at(0.7, errors[2])];
            let exact = <InLanes as Point<BoundedLanes>>::expand(&lanes, sine, x, y);
            let rough = <InLanes as Point<Rough>>::expand(&lanes, sine.into(), x.into(), y.into());
            for result in exact.expect("sums") {
                assert_eq!(result.error[0].is_finite(), is_small, "{errors:?}");
            }
            for result in rough.expect("sums") {
                assert_eq!(result.error[0].is_finite(), is_small, "{errors:?}");
            }
        }
    }
}
