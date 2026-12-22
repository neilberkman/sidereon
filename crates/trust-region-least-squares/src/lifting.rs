//! Linear systems with the exact solution for the given binary64 numbers.
//!
//! The matrix and the right-hand side become integers by powers of two, so that
//! each residual is exact. Corrections from an approximate inverse in binary64
//! then add about 50 bits each, and the residual together with a bound of the
//! inverse encloses the solution ([`View`]). A decision that the enclosure
//! leaves open, such as a tie between two binary64 numbers or an exact zero, is
//! made with the solution as a fraction, found by lifting modulo a prime.

use std::cmp::Ordering;

use num_bigint::{BigInt, BigUint, Sign};

use crate::modular::{Field, Primes};

/// Limit for the limb products of one solve in fractions, and for one pass of a
/// bounded linear fit with exact decisions at one precision. A pass at the limit
/// takes about half a minute.
pub(crate) const WORK: f64 = 2e10;

/// `value = m 2^e` with an odd `m`, or zeros.
pub(crate) fn decompose(value: f64) -> (i64, i64) {
    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let significand = (bits & ((1 << 52) - 1)) | (u64::from(biased != 0) << 52);
    if significand == 0 {
        return (0, 0);
    }
    let zeros = significand.trailing_zeros();
    let m = (significand >> zeros) as i64;
    let e = biased.max(1) - 1075 + i64::from(zeros);
    (if value < 0.0 { -m } else { m }, e)
}

/// `value * 2^exponent` with one rounding, for any exponent.
pub(crate) fn scale(value: f64, exponent: i64) -> f64 {
    libm::scalbn(value, exponent.clamp(-5000, 5000) as i32)
}

/// Vectors of integers in two's complement with a fixed number of limbs.
#[derive(Clone)]
pub(crate) struct Limbs {
    width: usize,
    data: Vec<u64>,
}

impl Limbs {
    /// Zeros with room for `bits` bits and a sign.
    fn new(len: usize, bits: i64) -> Self {
        let width = (bits.max(0) as usize + 2).div_ceil(64);
        Self {
            width,
            data: vec![0; len * width],
        }
    }

    fn len(&self) -> usize {
        self.data.len() / self.width
    }

    fn row(&self, i: usize) -> &[u64] {
        &self.data[i * self.width..(i + 1) * self.width]
    }

    fn row_mut(&mut self, i: usize) -> &mut [u64] {
        &mut self.data[i * self.width..(i + 1) * self.width]
    }

    fn is_zero(&self) -> bool {
        self.data.iter().all(|&x| x == 0)
    }

    fn get(&self, i: usize) -> BigInt {
        let bytes: Vec<u8> = self.row(i).iter().flat_map(|x| x.to_le_bytes()).collect();
        BigInt::from_signed_bytes_le(&bytes)
    }

    fn set(&mut self, i: usize, value: &BigInt) {
        let fill = if value.sign() == Sign::Minus { 0xff } else { 0 };
        let mut bytes = value.to_signed_bytes_le();
        debug_assert!(bytes.len() <= 8 * self.width);
        bytes.resize(8 * self.width, fill);
        for (out, x) in self.row_mut(i).iter_mut().zip(bytes.as_chunks::<8>().0) {
            *out = u64::from_le_bytes(*x);
        }
    }

    /// `x` and `e` with `x 2^e` near the value, by a relative `2^-50`.
    fn leading(&self, i: usize) -> (f64, i64) {
        let row = self.row(i);
        let negative = row[self.width - 1] >> 63 == 1;
        let flip = if negative { u64::MAX } else { 0 };
        let Some(top) = row.iter().rposition(|&x| x != flip) else {
            return (if negative { -1.0 } else { 0.0 }, 0);
        };
        let low = if top > 0 { row[top - 1] ^ flip } else { 0 };
        let mut size = (row[top] ^ flip) as f64 * 18446744073709551616.0 + low as f64;
        if top == 0 && negative {
            size = ((row[0] ^ flip) as f64 + 1.0) * 18446744073709551616.0;
        }
        (if negative { -size } else { size }, 64 * (top as i64 - 1))
    }

    /// Two parts of 53 bits, in units of `2^e`, of the value of an entry.
    fn leading_pair(&self, i: usize) -> (Pair, i64) {
        let row = self.row(i);
        let negative = row[self.width - 1] >> 63 == 1;
        let flip = if negative { u64::MAX } else { 0 };
        let Some(top) = row.iter().rposition(|&x| x != flip) else {
            return ((if negative { -1.0 } else { 0.0 }, 0.0), 0);
        };
        let limb = |k: usize| top.checked_sub(k).map_or(0, |k| u128::from(row[k] ^ flip));
        let zeros = (limb(0) as u64).leading_zeros();
        let size = (limb(0) << 64 | limb(1)) << zeros | (limb(2) << zeros >> 64);
        let part = |shift: u32| ((size >> shift) as u64 & ((1 << 53) - 1)) as f64;
        let sign = if negative { -1.0 } else { 1.0 };
        let unit = 64 * (top as i64 - 1) - i64::from(zeros) + 75;
        ((sign * part(75), sign * scale(part(22), -53)), unit)
    }

    /// An upper bound of the bits of each entry, without the sign.
    fn bits(&self) -> i64 {
        (0..self.len())
            .map(|i| {
                let (x, e) = self.leading(i);
                if x == 0.0 {
                    0
                } else {
                    libm::frexp(x).1 as i64 + e + 1
                }
            })
            .max()
            .unwrap_or(0)
    }

    /// Extend each entry so that it has room for `bits` bits and a sign.
    fn widen(&mut self, bits: i64) {
        let width = (bits.max(0) as usize + 2).div_ceil(64);
        if width <= self.width {
            return;
        }
        let mut data = Vec::with_capacity(self.len() * width);
        for row in self.data.chunks_exact(self.width) {
            let negative = row[self.width - 1] >> 63 == 1;
            data.extend_from_slice(row);
            data.resize(
                data.len() + width - self.width,
                if negative { u64::MAX } else { 0 },
            );
        }
        (self.width, self.data) = (width, data);
    }

    fn shift(&mut self, bits: i64) {
        let (words, bits) = ((bits / 64) as usize, (bits % 64) as u32);
        for row in self.data.chunks_exact_mut(self.width) {
            for k in (0..row.len()).rev() {
                let limb = |k: Option<usize>| k.map_or(0, |k| row[k]);
                let high = limb(k.checked_sub(words));
                let low = limb(k.checked_sub(words + 1));
                row[k] = if bits == 0 {
                    high
                } else {
                    (high << bits) | (low >> (64 - bits))
                };
            }
        }
    }

    /// The entries modulo the prime.
    fn residues(&self, field: &Field) -> Vec<u64> {
        let top = (0..self.width).fold(field.one(), |p, _| field.mul(p, field.square()));
        // `top` is 2^(64 width) in Montgomery form, and 1 takes it out of it.
        let top = field.mul(top, 1);
        self.data
            .chunks_exact(self.width)
            .map(|row| {
                let value = row.iter().rev().fold(0, |value, &x| {
                    field.add(field.mul(value, field.square()), field.reduce(x))
                });
                if row[self.width - 1] >> 63 == 1 {
                    field.add(value, field.neg(top))
                } else {
                    value
                }
            })
            .collect()
    }

    /// Divide multiples of the prime by it.
    fn divide(&mut self, field: &Field) {
        let (prime, inverse) = (u128::from(field.prime()), field.inverse_of_prime());
        for row in self.data.chunks_exact_mut(self.width) {
            let mut borrow = 0;
            for x in row {
                let (difference, under) = x.overflowing_sub(borrow);
                let quotient = difference.wrapping_mul(inverse);
                let product = u128::from(quotient) * prime;
                borrow = (product >> 64) as u64 + u64::from(under);
                *x = quotient;
            }
        }
    }
}

/// `out += x m 2^shift` for integers in two's complement, with `x` extended to
/// the width of `out`.
#[inline]
fn add_scaled(out: &mut [u64], x: &[u64], m: i64, shift: u32) {
    let (words, bits) = ((shift / 64) as usize, shift % 64);
    let extension = if x[x.len() - 1] >> 63 == 1 {
        u64::MAX
    } else {
        0
    };
    let size = u128::from(m.unsigned_abs());
    let negative = m < 0;
    // Subtraction adds the complement and one.
    let flip = if negative { u64::MAX } else { 0 };
    let (mut high, mut previous, mut carry) = (0u128, 0u64, u128::from(negative));
    for (k, out) in out.iter_mut().skip(words).enumerate() {
        let limb = if k < x.len() { x[k] } else { extension };
        let product = u128::from(limb) * size + high;
        let low = product as u64;
        high = product >> 64;
        let shifted = if bits == 0 {
            low
        } else {
            (low << bits) | (previous >> (64 - bits))
        };
        previous = low;
        let sum = u128::from(*out) + u128::from(shifted ^ flip) + carry;
        *out = sum as u64;
        carry = sum >> 64;
    }
}

struct Entry {
    column: u32,
    shift: u32,
    m: i64,
}

/// A matrix `V` with `V[i][j] 2^power[i] = m 2^shift`.
struct Integers {
    columns: usize,
    start: Vec<usize>,
    entries: Vec<Entry>,
    power: Vec<i64>,
    /// Bits of the largest entry.
    bits: i64,
}

impl Integers {
    /// The entries `a(i, j) 2^(rows[i] + columns[j])`, with one power for all
    /// rows if `common`.
    fn new(a: impl Fn(usize, usize) -> f64, rows: &[i64], columns: &[i64], common: bool) -> Self {
        // The nonzero numbers of a row as `m 2^e` with their columns, made twice
        // to keep no list of them.
        let numbers = |i: usize| {
            let (a, row) = (&a, rows[i]);
            (columns.iter().enumerate()).filter_map(move |(j, column)| {
                let (m, e) = decompose(a(i, j));
                (m != 0).then_some((j as u32, m, e + row + column))
            })
        };
        let mut start = vec![0];
        let mut power = Vec::with_capacity(rows.len());
        for i in 0..rows.len() {
            let (count, lowest) = numbers(i).fold((0, i64::MAX), |(count, lowest), (_, _, e)| {
                (count + 1, lowest.min(e))
            });
            start.push(start[i] + count);
            power.push(if count == 0 { 0 } else { -lowest });
        }
        if common {
            let most = power.iter().copied().max().unwrap_or(0);
            power.fill(most);
        }
        let mut bits = 0;
        let mut entries = Vec::with_capacity(start[rows.len()]);
        for (i, &power) in power.iter().enumerate() {
            for (column, m, e) in numbers(i) {
                let shift = e + power;
                bits = bits.max(shift + 64 - i64::from(m.unsigned_abs().leading_zeros()));
                entries.push(Entry {
                    column,
                    shift: shift as u32,
                    m,
                });
            }
        }
        Self {
            columns: columns.len(),
            start,
            entries,
            power,
            bits,
        }
    }

    fn rows(&self) -> usize {
        self.power.len()
    }

    /// Bits of a product with a vector beyond those of the vector.
    fn growth(&self) -> i64 {
        self.bits + i64::from((self.columns + 1).ilog2()) + 1
    }

    fn row(&self, i: usize) -> &[Entry] {
        &self.entries[self.start[i]..self.start[i + 1]]
    }

    /// Row `i` times a vector.
    fn product(&self, i: usize, x: &[BigInt]) -> BigInt {
        let mut sum = BigInt::ZERO;
        for entry in self.row(i) {
            sum += (&x[entry.column as usize] * entry.m) << entry.shift;
        }
        sum
    }

    /// The entries `V[i][j]` in binary64, unless one is far out of range.
    fn floats(&self) -> Option<Vec<f64>> {
        let mut v = vec![0.0; self.rows() * self.columns];
        for i in 0..self.rows() {
            for x in self.row(i) {
                let e = i64::from(x.shift) - self.power[i];
                if e.abs() > 800 {
                    return None;
                }
                v[i * self.columns + x.column as usize] = scale(x.m as f64, e);
            }
        }
        Some(v)
    }

    /// The integers modulo the prime, in Montgomery form.
    fn residues(&self, field: &Field) -> Vec<u64> {
        let mut v = vec![0; self.rows() * self.columns];
        for i in 0..self.rows() {
            for x in self.row(i) {
                v[i * self.columns + x.column as usize] = field.signed(x.m, i64::from(x.shift));
            }
        }
        v
    }

    fn primes(&self) -> Primes {
        Primes::of(
            (self.entries.iter())
                .flat_map(|x| [x.m as u64, u64::from(x.column) << 32 | u64::from(x.shift)]),
        )
    }

    /// Binary logarithm of the norm of each row of the integers with an
    /// additional entry `x 2^e`.
    fn row_norm(&self, i: usize, (x, e): (f64, i64)) -> f64 {
        let terms = self.row(i).iter().map(|x| (x.m as f64, i64::from(x.shift)));
        log_norm(terms.chain([(x, e)]))
    }
}

/// Binary logarithm of the norm of the numbers `x 2^e`, or zero if it is
/// below one.
fn log_norm(terms: impl Iterator<Item = (f64, i64)> + Clone) -> f64 {
    let top = (terms.clone())
        .filter(|(x, _)| *x != 0.0)
        .map(|(x, e)| i64::from(libm::frexp(x).1) + e)
        .max()
        .unwrap_or(0);
    let square: f64 = terms.map(|(x, e)| scale(x, e - top)).map(|x| x * x).sum();
    (0.5 * libm::log2(square + f64::MIN_POSITIVE) + top as f64 + 1e-9).max(0.0)
}

/// The inverse of a matrix modulo the prime, both in Montgomery form.
fn inverse_residues(field: &Field, mut a: Vec<u64>, n: usize) -> Option<Vec<u64>> {
    let mut order: Vec<_> = (0..n).collect();
    for k in 0..n {
        let pivot = (k..n).find(|&i| a[i * n + k] != 0)?;
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }
            order.swap(k, pivot);
        }
        let inverse = field.invert(a[k * n + k]);
        a[k * n + k] = field.one();
        for x in &mut a[k * n..(k + 1) * n] {
            *x = field.mul(*x, inverse);
        }
        let row = a[k * n..(k + 1) * n].to_vec();
        for i in (0..n).filter(|&i| i != k) {
            let factor = field.neg(a[i * n + k]);
            if factor == 0 {
                continue;
            }
            a[i * n + k] = 0;
            for (x, &y) in a[i * n..(i + 1) * n].iter_mut().zip(&row) {
                *x = field.add(*x, field.mul(factor, y));
            }
        }
    }
    let mut out = vec![0; n * n];
    for i in 0..n {
        for (k, &j) in order.iter().enumerate() {
            out[i * n + j] = a[i * n + k];
        }
    }
    Some(out)
}

/// Columns with the same rows, reduced modulo a prime so that each has a pivot
/// row in which the later ones are zero.
struct Echelon {
    field: Field,
    /// The pivot rows and the columns, with a one in the pivot row.
    columns: Vec<(usize, Vec<u64>)>,
}

impl Echelon {
    /// What the columns leave of another one, which is zero for a combination of
    /// them.
    fn rest(&self, column: impl Iterator<Item = f64>) -> Vec<u64> {
        let field = &self.field;
        let column: Vec<_> = column.map(decompose).collect();
        let lowest = (column.iter().filter(|(m, _)| *m != 0))
            .map(|(_, e)| *e)
            .min()
            .unwrap_or(0);
        let mut column: Vec<_> = (column.iter())
            .map(|&(m, e)| {
                if m == 0 {
                    0
                } else {
                    field.signed(m, e - lowest)
                }
            })
            .collect();
        for (pivot, reduced) in &self.columns {
            let factor = field.neg(column[*pivot]);
            if factor != 0 {
                for (x, &y) in column.iter_mut().zip(reduced) {
                    *x = field.add(*x, field.mul(factor, y));
                }
            }
        }
        column
    }

    /// Append a column, unless it is a combination of the others.
    fn push(&mut self, column: impl Iterator<Item = f64>) -> bool {
        let mut column = self.rest(column);
        let Some(pivot) = column.iter().position(|&x| x != 0) else {
            return false;
        };
        let inverse = self.field.invert(column[pivot]);
        for x in &mut column {
            *x = self.field.mul(*x, inverse);
        }
        self.columns.push((pivot, column));
        true
    }
}

/// Indices of columns that are independent, the first ones in the order of
/// `candidates`. Columns that are independent modulo a prime are independent.
/// [`complete`] proves that they are a basis of all columns.
pub(crate) fn independent(
    a: impl Fn(usize, usize) -> f64,
    rows: usize,
    candidates: &[usize],
) -> Vec<usize> {
    let entries = (candidates.iter()).flat_map(|&j| (0..rows).map(move |i| (i, j)));
    let mut echelon = Echelon {
        field: Primes::of(entries.map(|(i, j)| a(i, j).to_bits())).field(),
        columns: Vec::new(),
    };
    let mut chosen = Vec::new();
    for &j in candidates {
        if chosen.len() == rows {
            break;
        }
        if echelon.push((0..rows).map(|i| a(i, j))) {
            chosen.push(j);
        }
    }
    chosen
}

/// Whether `rank`, the number of some independent columns, is the rank of a
/// matrix.
pub(crate) fn complete(
    a: impl Fn(usize, usize) -> f64,
    rows: usize,
    columns: usize,
    rank: usize,
) -> bool {
    if rank == rows.min(columns) {
        return true;
    }
    let spans = |a: &dyn Fn(usize, usize) -> f64, rows: usize, columns: usize| {
        let basis = independent(a, rows, &(0..columns).collect::<Vec<_>>());
        let others: Vec<_> = (0..columns).filter(|j| !basis.contains(j)).collect();
        let rows: Vec<_> = (0..rows).collect();
        basis.len() == rank
            && (dependent(a, &rows, &basis, &others).into_iter()).all(|proven| proven)
    };
    if columns <= rows {
        spans(&a, rows, columns)
    } else {
        spans(&|i, j| a(j, i), columns, rows)
    }
}

/// Decide a question about the coefficients that give the column `target` as a
/// combination of independent `columns` in the given rows. There is no answer
/// if it is no combination.
pub(crate) fn combine<T>(
    a: impl Fn(usize, usize) -> f64,
    rows: &[usize],
    columns: &[usize],
    target: usize,
    mut question: impl FnMut(&View) -> Option<T>,
) -> Option<T> {
    let mut answer = None;
    combinations(&a, rows, columns, &[target], &mut |view| {
        answer = view.and_then(&mut question);
    });
    answer
}

/// Whether each of the columns `targets` is proven to be a combination of
/// independent `columns`.
pub(crate) fn dependent(
    a: impl Fn(usize, usize) -> f64,
    rows: &[usize],
    columns: &[usize],
    targets: &[usize],
) -> Vec<bool> {
    if columns.len() == rows.len() {
        return vec![true; targets.len()];
    }
    let mut out = Vec::with_capacity(targets.len());
    combinations(&a, rows, columns, targets, &mut |view| {
        out.push(view.is_some());
    });
    out.resize(targets.len(), false);
    out
}

/// Pass the coefficients of each target to `each`, or nothing for a target that
/// is no combination of the columns. `each` is not called if the columns depend
/// on each other modulo the prime.
fn combinations(
    a: &impl Fn(usize, usize) -> f64,
    rows: &[usize],
    columns: &[usize],
    targets: &[usize],
    each: &mut impl FnMut(Option<&View>),
) {
    let entries = (columns.iter().chain(targets)).flat_map(|&j| rows.iter().map(move |&i| (i, j)));
    let field = Primes::of(entries.map(|(i, j)| a(i, j).to_bits())).field();
    let mut echelon = Echelon {
        field,
        columns: Vec::with_capacity(columns.len()),
    };
    for &j in columns {
        if !echelon.push(rows.iter().map(|&i| a(i, j))) {
            return;
        }
    }
    // The rows of the pivots have a nonsingular minor, which gives the
    // coefficients.
    let mut minor: Vec<_> = echelon.columns.iter().map(|(pivot, _)| *pivot).collect();
    minor.sort_unstable();
    let others: Vec<_> = (0..rows.len())
        .filter(|k| minor.binary_search(k).is_err())
        .map(|k| rows[k])
        .collect();
    let minor: Vec<_> = minor.iter().map(|&k| rows[k]).collect();
    let units: Vec<_> = (columns.iter())
        .map(|&j| {
            let most = (minor.iter()).fold(0.0, |max: f64, &i| max.max(a(i, j).abs()));
            -i64::from(libm::frexp(most).1)
        })
        .collect();
    let mut inverse = None;
    for &target in targets {
        // A target that is no combination modulo the prime is none.
        let rest = echelon.rest(rows.iter().map(|&i| a(i, target)));
        if rest.iter().any(|&x| x != 0) {
            each(None);
            continue;
        }
        let rhs: Vec<_> = minor.iter().map(|&i| a(i, target)).collect();
        let rhs = Exact::residual(|_, _| 0.0, &rhs, &[]);
        let entry = |i: usize, k: usize| a(minor[i], columns[k]);
        let system = Square::new(entry, &rhs, &vec![0; minor.len()], &units);
        if inverse.is_none() {
            inverse = system.inverse(&field);
        }
        let Some(inverse) = &inverse else {
            return;
        };
        let work = WORK / targets.len() as f64;
        let view = lift(&field, &system, inverse, work).filter(|view| {
            let holds = |&i: &usize| {
                let terms = columns.iter().enumerate();
                let sum = view.form(terms.map(|(k, &j)| (k, a(i, j))), a(i, target));
                sum.sign() == Some(Ordering::Equal)
            };
            others.iter().all(holds)
        });
        each(view.as_ref());
    }
}

/// An approximate inverse in binary64 with a proven bound of its defect.
enum Approximate {
    /// `R` near `V^-1`, and the bound of the row sums of `|V^-1|`. `R` is the
    /// second matrix times the first one, if there is a second one.
    Dense {
        inverse: Vec<f64>,
        second: Option<Vec<f64>>,
        sums: Vec<f64>,
    },
    /// `R` with `(V R)ᵀ V R` near the identity, the norms of its rows, and the
    /// bound of the norm of the inverse of that product. `R` is the product of
    /// the two matrices, if there is a second one.
    Factor {
        inverse: Vec<f64>,
        second: Option<Vec<f64>>,
        norms: Vec<f64>,
        bound: f64,
    },
}

/// The sum of a number and a much smaller one.
type Pair = (f64, f64);

/// The rounded sum and its error.
#[inline]
fn two_sum(a: f64, b: f64) -> Pair {
    let sum = a + b;
    let shift = sum - a;
    (sum, (a - (sum - shift)) + (b - shift))
}

/// Halves of at most 26 bits, whose products are exact.
#[inline]
fn halves(x: f64) -> Pair {
    let wide = 134_217_729.0 * x;
    let high = wide - (wide - x);
    (high, x - high)
}

/// `sum + x y` with twice the bits of binary64.
#[inline]
fn add_product(sum: Pair, x: f64, y: f64) -> Pair {
    let ((a, b), (c, d)) = (halves(x), halves(y));
    let product = x * y;
    let lost = (((a * c - product) + a * d) + b * c) + b * d;
    let (total, error) = two_sum(sum.0, product);
    (total, sum.1 + (error + lost))
}

/// Covers the rounding of short sums of bounds.
const OUTWARD: f64 = 1.0 + 1e-9;

impl Approximate {
    /// The solution near `V^-1 r`, or `(VᵀV)^-1 r`, as sums of two numbers. A
    /// second factor needs both parts of the residual, and of the solution if the
    /// first one comes last, as the products with the first one cancel most of the
    /// leading bits.
    fn correct(&self, residual: &[Pair]) -> Vec<Pair> {
        let n = residual.len();
        let plain = |a: &[f64], x: &[f64]| -> Vec<f64> {
            (a.chunks_exact(n))
                .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let transposed = |a: &[f64], x: &[f64]| {
            let mut out = vec![0.0; n];
            for (row, x) in a.chunks_exact(n).zip(x) {
                for (out, a) in out.iter_mut().zip(row) {
                    *out += a * x;
                }
            }
            out
        };
        let leading: Vec<_> = residual.iter().map(|r| r.0).collect();
        let short = match self {
            Self::Dense {
                inverse,
                second: None,
                ..
            } => plain(inverse, &leading),
            Self::Dense {
                inverse,
                second: Some(second),
                ..
            } => {
                let half: Vec<_> = (inverse.chunks_exact(n))
                    .map(|row| {
                        let (sum, rest) =
                            (row.iter().zip(residual)).fold((0.0, 0.0), |sum, (&a, &(x, rest))| {
                                let sum = add_product(sum, a, x);
                                (sum.0, sum.1 + a * rest)
                            });
                        sum + rest
                    })
                    .collect();
                plain(second, &half)
            }
            Self::Factor {
                inverse,
                second: None,
                ..
            } => plain(inverse, &transposed(inverse, &leading)),
            Self::Factor {
                inverse,
                second: Some(second),
                ..
            } => {
                let mut half = vec![(0.0, 0.0); n];
                for (row, &(x, rest)) in inverse.chunks_exact(n).zip(residual) {
                    for (half, &a) in half.iter_mut().zip(row) {
                        *half = add_product(*half, a, x);
                        half.1 += a * rest;
                    }
                }
                let half: Vec<_> = half.iter().map(|(x, rest)| x + rest).collect();
                let half = plain(second, &transposed(second, &half));
                return (inverse.chunks_exact(n))
                    .map(|row| {
                        let (sum, rest) = (row.iter().zip(&half))
                            .fold((0.0, 0.0), |sum, (&a, &x)| add_product(sum, a, x));
                        two_sum(sum, rest)
                    })
                    .collect();
            }
        };
        short.into_iter().map(|x| (x, 0.0)).collect()
    }

    /// Bounds of the components of `V^-1 r`, or of `(VᵀV)^-1 r`.
    fn errors(&self, residual: &[f64]) -> Vec<f64> {
        match self {
            Self::Dense { sums, .. } => {
                let most = residual.iter().fold(0.0, |max, r| r.abs().max(max));
                sums.iter().map(|sum| sum * most * OUTWARD).collect()
            }
            Self::Factor {
                inverse,
                second,
                norms,
                bound,
            } => {
                let n = residual.len();
                let transposed = |a: &[f64], x: &[f64]| {
                    let mut out = vec![0.0; n];
                    for (row, x) in a.chunks_exact(n).zip(x) {
                        for (out, a) in out.iter_mut().zip(row) {
                            *out += (a * x).abs();
                        }
                    }
                    out
                };
                let mut half = transposed(inverse, residual);
                if let Some(second) = second {
                    half = transposed(second, &half);
                }
                let norm = half.iter().map(|x| x * x).sum::<f64>().sqrt() * bound * OUTWARD;
                norms.iter().map(|row| row * norm * OUTWARD).collect()
            }
        }
    }
}

pub(crate) trait Operator {
    fn residual(&self) -> &Limbs;
    /// Bounds of the errors of the right-hand side, `x 2^e` in its units, or
    /// nothing for an exact one.
    fn errors(&self) -> &[(f64, i64)] {
        &[]
    }
    /// The unit of the residual is `2^-power(i)` in units of the solution.
    fn power(&self, i: usize) -> i64;
    /// `residual -= operator * (q 2^shift)`.
    fn subtract(&self, residual: &mut Limbs, q: &[i64], shift: u32);
    fn approximate(&self) -> Option<Approx>;
    /// The inverse modulo the prime, and primes for the operator.
    fn inverse(&self, field: &Field) -> Option<Vec<u64>>;
    fn primes(&self) -> Primes;
    /// Whether `num / den` is the solution.
    fn holds(&self, num: &[BigInt], den: &BigInt) -> bool;
    /// Bits of `operator * q` beyond those of `q`.
    fn growth(&self) -> i64;
    /// Bits of a common denominator and of the numerators over it.
    fn bounds(&self) -> (f64, f64);
    fn cost(&self) -> f64;
    /// The solution in units of `2^unit(j)`.
    fn unit(&self, j: usize) -> i64;
}

pub(crate) struct Approx(Approximate);

/// A square system.
pub(crate) struct Square {
    matrix: Integers,
    rhs: Limbs,
    units: Vec<i64>,
    unit: i64,
    growth: i64,
}

impl Square {
    /// `Σ a(i, j) x[j] = b[i]`, where the entries `a(i, j) 2^(rows[i] +
    /// columns[j])` are near one in size.
    pub(crate) fn new(
        a: impl Fn(usize, usize) -> f64,
        b: &Exact,
        rows: &[i64],
        columns: &[i64],
    ) -> Self {
        let matrix = Integers::new(a, rows, columns, false);
        let place = |i: usize| b.exponent + rows[i] + matrix.power[i];
        let unit = (0..rows.len()).map(|i| -place(i)).max().unwrap_or(0);
        let shift = (0..rows.len()).map(|i| place(i) + unit).max().unwrap_or(0);
        let growth = matrix.growth();
        let room = (growth + 64).max(b.limbs.bits() + shift);
        let mut rhs = Limbs::new(rows.len(), room);
        for i in 0..rows.len() {
            add_scaled(rhs.row_mut(i), b.limbs.row(i), 1, (place(i) + unit) as u32);
        }
        Self {
            matrix,
            rhs,
            units: columns.to_vec(),
            unit,
            growth,
        }
    }
}

impl Operator for Square {
    fn residual(&self) -> &Limbs {
        &self.rhs
    }

    fn power(&self, i: usize) -> i64 {
        self.matrix.power[i]
    }

    fn subtract(&self, residual: &mut Limbs, q: &[i64], shift: u32) {
        for i in 0..self.matrix.rows() {
            let out = residual.row_mut(i);
            for x in self.matrix.row(i) {
                let q = q[x.column as usize];
                if q != 0 {
                    add_scaled(out, &[q as u64], -x.m, x.shift + shift);
                }
            }
        }
    }

    fn approximate(&self) -> Option<Approx> {
        let n = self.matrix.rows();
        let v = self.matrix.floats()?;
        let first = inverse(v.clone(), n)?;
        if let Some(defect) = inverse_defect(&first, &v, n, 0.0) {
            let sums = inverse_sums(&row_sums(&first, n), defect)?;
            return Some(Approx(Approximate::Dense {
                inverse: first,
                second: None,
                sums,
            }));
        }
        // The product of this matrix with a nearly singular one is far from the
        // identity, but its condition number is small enough for another
        // inverse. The product must have less cancellation than in binary64.
        let (product, error) = accurate_product(&first, &v, n);
        let second = inverse(product.clone(), n)?;
        let error = error * (n as f64).sqrt() * OUTWARD;
        let defect = inverse_defect(&second, &product, n, error)?;
        let mut whole = row_sums(&plain_product(&second, &first, n), n);
        let first_sums = row_sums(&first, n);
        let unit = f64::EPSILON * (n + 2) as f64;
        for (sum, row) in whole.iter_mut().zip(second.chunks_exact(n)) {
            let size: f64 = row
                .iter()
                .zip(&first_sums)
                .map(|(x, sum)| x.abs() * sum)
                .sum();
            *sum += unit * size;
        }
        Some(Approx(Approximate::Dense {
            inverse: first,
            second: Some(second),
            sums: inverse_sums(&whole, defect)?,
        }))
    }

    fn primes(&self) -> Primes {
        self.matrix.primes()
    }

    fn holds(&self, num: &[BigInt], den: &BigInt) -> bool {
        (0..self.matrix.rows()).all(|i| self.matrix.product(i, num) == self.rhs.get(i) * den)
    }

    fn inverse(&self, field: &Field) -> Option<Vec<u64>> {
        inverse_residues(field, self.matrix.residues(field), self.matrix.rows())
    }

    fn bounds(&self) -> (f64, f64) {
        (0..self.matrix.rows()).fold((1.0, 1.0), |(den, num), i| {
            (
                den + self.matrix.row_norm(i, (0.0, 0)),
                num + self.matrix.row_norm(i, self.rhs.leading(i)),
            )
        })
    }

    fn cost(&self) -> f64 {
        let n = self.matrix.rows();
        (self.matrix.entries.len() * self.rhs.width + n * n) as f64
    }

    fn unit(&self, j: usize) -> i64 {
        self.units[j] - self.unit
    }

    fn growth(&self) -> i64 {
        self.growth
    }
}

/// Integers in units of `2^exponent`.
pub(crate) struct Exact {
    pub(crate) limbs: Limbs,
    pub(crate) exponent: i64,
}

impl Exact {
    /// `b - Σ a(·, j) xⱼ` over pairs of a column and a value.
    pub(crate) fn residual(
        a: impl Fn(usize, usize) -> f64,
        b: &[f64],
        fixed: &[(usize, f64)],
    ) -> Self {
        // The nonzero terms `m x 2^e` of a row, made twice to keep no list.
        let terms = |i: usize| {
            let (m, e) = decompose(b[i]);
            let a = &a;
            let others = fixed.iter().map(move |&(j, x)| {
                let ((m, e), (x, f)) = (decompose(a(i, j)), decompose(x));
                (m, -x, e + f)
            });
            ([(m, 1, e)].into_iter().chain(others)).filter(|&(m, x, _)| m != 0 && x != 0)
        };
        let exponents = (0..b.len()).flat_map(terms).map(|(_, _, e)| e);
        let (low, high) = exponents.fold((i64::MAX, i64::MIN), |(low, high), e| {
            (low.min(e), high.max(e))
        });
        let (exponent, top) = if low > high { (0, 0) } else { (low, high) };
        let room = 108 + i64::from((fixed.len() + 1).ilog2());
        let mut limbs = Limbs::new(b.len(), top - exponent + room);
        for i in 0..b.len() {
            for (m, x, e) in terms(i) {
                add_scaled(limbs.row_mut(i), &[x as u64], m, (e - exponent) as u32);
            }
        }
        Self { limbs, exponent }
    }

    pub(crate) fn from_integers(values: &[BigInt], exponent: i64) -> Self {
        let bits = values.iter().map(|x| x.bits() as i64).max().unwrap_or(0);
        let mut limbs = Limbs::new(values.len(), bits + 1);
        for (i, value) in values.iter().enumerate() {
            limbs.set(i, value);
        }
        Self { limbs, exponent }
    }

    pub(crate) fn get(&self, i: usize) -> BigInt {
        self.limbs.get(i)
    }
}

/// `Σ a(i, j) dᵢ` for each of the columns, and its unit.
pub(crate) fn moments(
    a: impl Fn(usize, usize) -> f64,
    rows: usize,
    columns: &[usize],
    d: &Exact,
) -> (Limbs, i64) {
    let count = columns.len();
    let exponents = (0..rows)
        .flat_map(|i| columns.iter().map(move |&j| (i, j)))
        .map(|(i, j)| decompose(a(i, j)))
        .filter(|(m, _)| *m != 0)
        .map(|(_, e)| e);
    let (low, high) = exponents.fold((i64::MAX, i64::MIN), |(low, high), e| {
        (low.min(e), high.max(e))
    });
    let (low, high) = if low > high { (0, 0) } else { (low, high) };
    let room = d.limbs.bits() + 55 + i64::from((rows + 1).ilog2());
    let mut out = Limbs::new(count, high - low + room);
    for i in 0..rows {
        for (k, &j) in columns.iter().enumerate() {
            let (m, e) = decompose(a(i, j));
            if m != 0 {
                add_scaled(out.row_mut(k), d.limbs.row(i), m, (e - low) as u32);
            }
        }
    }
    (out, low + d.exponent)
}

/// The normal equations `AᵀA x = s`.
pub(crate) struct Gram {
    matrix: Integers,
    rhs: Limbs,
    errors: Vec<(f64, i64)>,
    units: Vec<i64>,
    unit: i64,
    growth: i64,
}

impl Gram {
    /// The columns `a(·, j) 2^columns[j]` are near one in size, and `s` holds
    /// integers in units of `2^exponent`.
    pub(crate) fn new(
        a: impl Fn(usize, usize) -> f64,
        rows: usize,
        columns: &[i64],
        s: &Limbs,
        exponent: i64,
    ) -> Self {
        let matrix = Integers::new(a, &vec![0; rows], columns, true);
        let square = 2 * matrix.power.first().copied().unwrap_or(0);
        let place = |j: usize| exponent + columns[j] + square;
        let unit = (0..columns.len()).map(|j| -place(j)).max().unwrap_or(0);
        let shift = (0..columns.len()).map(|j| place(j) + unit).max();
        let growth = matrix.growth() + matrix.bits + i64::from((rows + 1).ilog2()) + 1;
        let room = (growth + 64).max(s.bits() + shift.unwrap_or(0));
        let mut rhs = Limbs::new(columns.len(), room);
        for j in 0..columns.len() {
            add_scaled(rhs.row_mut(j), s.row(j), 1, (place(j) + unit) as u32);
        }
        Self {
            matrix,
            rhs,
            errors: Vec::new(),
            units: columns.to_vec(),
            unit,
            growth,
        }
    }
}

impl Gram {
    /// The same system for a right-hand side with errors up to `errors`, in the
    /// units of `s`.
    pub(crate) fn with_errors(mut self, errors: &[BigInt], exponent: i64) -> Self {
        if errors.iter().any(|x| x.sign() != Sign::NoSign) {
            let square = self.power(0);
            self.errors = (errors.iter().zip(&self.units))
                .map(|(x, unit)| {
                    let (x, e) = magnitude(x);
                    (x, e + exponent + unit + square + self.unit)
                })
                .collect();
        }
        self
    }
}

/// `x` and `e` with `x 2^e` at least the size of the integer.
fn magnitude(value: &BigInt) -> (f64, i64) {
    let shift = (value.bits() as i64 - 53).max(0);
    let digits = (value.magnitude() >> shift as u64).iter_u64_digits().next();
    (digits.unwrap_or(0) as f64 + 1.0, shift)
}

impl Operator for Gram {
    fn residual(&self) -> &Limbs {
        &self.rhs
    }

    fn errors(&self) -> &[(f64, i64)] {
        &self.errors
    }

    fn power(&self, _: usize) -> i64 {
        2 * self.matrix.power.first().copied().unwrap_or(0)
    }

    fn subtract(&self, residual: &mut Limbs, q: &[i64], shift: u32) {
        let mut product = Limbs::new(1, self.matrix.growth() + 64);
        for i in 0..self.matrix.rows() {
            let row = self.matrix.row(i);
            product.data.fill(0);
            for x in row {
                let q = q[x.column as usize];
                if q != 0 {
                    add_scaled(&mut product.data, &[q as u64], x.m, x.shift);
                }
            }
            if product.is_zero() {
                continue;
            }
            for x in row {
                let out = residual.row_mut(x.column as usize);
                add_scaled(out, &product.data, -x.m, x.shift + shift);
            }
        }
    }

    fn approximate(&self) -> Option<Approx> {
        let (m, n) = (self.matrix.rows(), self.matrix.columns);
        let v = self.matrix.floats()?;
        let inverse = inverse_factor(v.clone(), m, n)?;
        let mut norms: Vec<_> = inverse.chunks_exact(n).map(norm).collect();
        if let Some(bound) = factor_bound(&v, &inverse, n, 0.0) {
            return Some(Approx(Approximate::Factor {
                inverse,
                second: None,
                norms,
                bound,
            }));
        }
        // The product of nearly dependent columns and this factor is far from
        // orthogonal, but its condition number is small enough for another
        // factor. The product must have less cancellation than in binary64.
        let (product, error) = accurate_product(&v, &inverse, n);
        let second = inverse_factor(product.clone(), m, n)?;
        let bound = factor_bound(&product, &second, n, error)?;
        let whole = plain_product(&inverse, &second, n);
        let unit = f64::EPSILON * (n + 2) as f64 * norm(&second);
        for (norms, row) in norms.iter_mut().zip(whole.chunks_exact(n)) {
            *norms = norm(row) + unit * *norms;
        }
        Some(Approx(Approximate::Factor {
            inverse,
            second: Some(second),
            norms,
            bound,
        }))
    }

    fn primes(&self) -> Primes {
        self.matrix.primes()
    }

    fn holds(&self, num: &[BigInt], den: &BigInt) -> bool {
        let mut sums = vec![BigInt::ZERO; num.len()];
        for i in 0..self.matrix.rows() {
            let product = self.matrix.product(i, num);
            if product.sign() != Sign::NoSign {
                for x in self.matrix.row(i) {
                    sums[x.column as usize] += (&product * x.m) << x.shift;
                }
            }
        }
        (sums.iter().enumerate()).all(|(j, sum)| *sum == self.rhs.get(j) * den)
    }

    fn inverse(&self, field: &Field) -> Option<Vec<u64>> {
        let n = self.matrix.columns;
        let a = self.matrix.residues(field);
        let mut gram = vec![0; n * n];
        for row in a.chunks_exact(n) {
            for (i, &x) in row.iter().enumerate().filter(|(_, &x)| x != 0) {
                for (out, &y) in gram[i * n..=i * n + i].iter_mut().zip(row) {
                    *out = field.add(*out, field.mul(x, y));
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                gram[j * n + i] = gram[i * n + j];
            }
        }
        inverse_residues(field, gram, n)
    }

    /// The entries `N[j][k]` of the adjugate of a positive definite matrix are
    /// at most `det / √(Mⱼⱼ Mₖₖ)` with the product of the diagonal for `det`.
    fn bounds(&self) -> (f64, f64) {
        let n = self.matrix.columns;
        let mut columns = vec![Vec::new(); n];
        for x in &self.matrix.entries {
            columns[x.column as usize].push((x.m as f64, i64::from(x.shift)));
        }
        let norms: Vec<_> = columns
            .iter()
            .map(|x| log_norm(x.iter().copied()))
            .collect();
        let den = 1.0 + 2.0 * norms.iter().sum::<f64>();
        let most = (0..n)
            .map(|j| log_norm([self.rhs.leading(j)].into_iter()) - norms[j])
            .fold(0.0, f64::max);
        (den, den + most + libm::log2(n as f64 + 1.0) + 1.0)
    }

    fn cost(&self) -> f64 {
        let n = self.matrix.columns;
        (2 * self.matrix.entries.len() * self.rhs.width + n * n) as f64
    }

    fn unit(&self, j: usize) -> i64 {
        self.units[j] - self.unit
    }

    fn growth(&self) -> i64 {
        self.growth
    }
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The sums of the sizes in each row of `n` numbers.
fn row_sums(a: &[f64], n: usize) -> Vec<f64> {
    a.chunks_exact(n)
        .map(|row| row.iter().map(|x| x.abs()).sum())
        .collect()
}

/// The bound of the row sums of `|R U - I|`, if it is small, for a matrix `U`
/// whose row sums differ by up to `error` from those of `V`.
fn inverse_defect(r: &[f64], v: &[f64], n: usize, error: f64) -> Option<f64> {
    let v_sums = row_sums(v, n);
    let unit = f64::EPSILON * (n + 4) as f64;
    let mut defect = 0.0f64;
    let mut product = vec![0.0; n];
    for (i, row) in r.chunks_exact(n).enumerate() {
        product.fill(0.0);
        product[i] = -1.0;
        let (mut size, mut row_sum) = (1.0, 0.0);
        for ((&r, v), sum) in row.iter().zip(v.chunks_exact(n)).zip(&v_sums) {
            if r != 0.0 {
                size += r.abs() * sum;
                row_sum += r.abs();
                for (out, v) in product.iter_mut().zip(v) {
                    *out += r * v;
                }
            }
        }
        let sum: f64 = product.iter().map(|x| x.abs()).sum();
        // The greater of two numbers forgets a NaN.
        let row_defect = sum + unit * size + error * row_sum * OUTWARD;
        if row_defect.is_nan() {
            return None;
        }
        defect = defect.max(row_defect);
    }
    (defect <= 0.25).then_some(defect)
}

/// The bounds of the row sums of `|V^-1|`, for those of `|R|` and the bound of
/// `|R V - I|`. Sums that overflow give none.
fn inverse_sums(sums: &[f64], defect: f64) -> Option<Vec<f64>> {
    if sums.iter().any(|sum| !sum.is_finite()) {
        return None;
    }
    let most = sums.iter().copied().fold(0.0, f64::max);
    let bound = |sum| (sum + 1.5 * defect * most) * OUTWARD;
    Some(sums.iter().map(bound).collect())
}

/// `A R` for matrices of `n` columns.
fn plain_product(a: &[f64], r: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; a.len()];
    for (out, a) in out.chunks_exact_mut(n).zip(a.chunks_exact(n)) {
        for (&a, r) in a.iter().zip(r.chunks_exact(n)) {
            if a != 0.0 {
                for (out, r) in out.iter_mut().zip(r) {
                    *out += a * r;
                }
            }
        }
    }
    out
}

/// `V R` for matrices of `n` columns, summed with twice the bits of binary64
/// and rounded, and a bound of the norm of its error.
fn accurate_product(v: &[f64], r: &[f64], n: usize) -> (Vec<f64>, f64) {
    let mut out = Vec::with_capacity(v.len());
    let mut sums = vec![(0.0, 0.0); n];
    for v in v.chunks_exact(n) {
        sums.fill((0.0, 0.0));
        for (&x, r) in v.iter().zip(r.chunks_exact(n)).filter(|(x, _)| **x != 0.0) {
            for (sum, &y) in sums.iter_mut().zip(r) {
                *sum = add_product(*sum, x, y);
            }
        }
        out.extend(sums.iter().map(|(sum, rest)| sum + rest));
    }
    let unit = f64::EPSILON * (n + 2) as f64;
    let error = f64::EPSILON * norm(&out) + unit * unit * norm(v) * norm(r);
    (out, error)
}

/// The bound of the norm of the inverse of `(U R)ᵀ U R`, if that is near the
/// identity, for a matrix `U` within `error` of `V`.
fn factor_bound(v: &[f64], r: &[f64], n: usize, error: f64) -> Option<f64> {
    let q = plain_product(v, r, n);
    let mut gram = vec![0.0; n * n];
    for q in q.chunks_exact(n) {
        for (&x, gram) in q.iter().zip(gram.chunks_exact_mut(n)) {
            for (gram, y) in gram.iter_mut().zip(q) {
                *gram += x * y;
            }
        }
    }
    for i in 0..n {
        gram[i * n + i] -= 1.0;
    }
    // Errors of the two products.
    let size = norm(&q);
    let unit = f64::EPSILON;
    let error = ((n + 2) as f64 * unit * norm(v) + error) * norm(r);
    let rows = v.len() / n;
    let defect = norm(&gram)
        + (rows + 4) as f64 * unit * (size * size + n as f64)
        + error * (2.0 * size + error);
    (defect <= 0.25).then(|| OUTWARD / (1.0 - defect))
}

/// The inverse by Gauss–Jordan steps with row exchanges.
fn inverse(mut a: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    let mut order: Vec<_> = (0..n).collect();
    for k in 0..n {
        let pivot = (k..n).max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))?;
        if a[pivot * n + k] == 0.0 {
            return None;
        }
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }
            order.swap(k, pivot);
        }
        let reciprocal = 1.0 / a[k * n + k];
        a[k * n + k] = 1.0;
        for x in &mut a[k * n..(k + 1) * n] {
            *x *= reciprocal;
        }
        let row = a[k * n..(k + 1) * n].to_vec();
        for i in (0..n).filter(|&i| i != k) {
            let factor = a[i * n + k];
            if factor == 0.0 {
                continue;
            }
            a[i * n + k] = 0.0;
            for (x, y) in a[i * n..(i + 1) * n].iter_mut().zip(&row) {
                *x -= factor * y;
            }
        }
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for (k, &j) in order.iter().enumerate() {
            out[i * n + j] = a[i * n + k];
        }
    }
    Some(out)
}

/// The inverse of the triangular factor of `V` by Gram–Schmidt steps, row-major
/// with zeros below the diagonal.
fn inverse_factor(mut v: Vec<f64>, m: usize, n: usize) -> Option<Vec<f64>> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    let mut row = vec![0.0; n];
    for k in 0..n {
        let square: f64 = v.chunks_exact(n).map(|v| v[k] * v[k]).sum();
        let reciprocal = 1.0 / square.sqrt();
        if !reciprocal.is_finite() {
            return None;
        }
        for v in v.chunks_exact_mut(n) {
            v[k] *= reciprocal;
        }
        for i in 0..=k {
            out[i * n + k] *= reciprocal;
        }
        row.fill(0.0);
        for v in v.chunks_exact(n).take(m) {
            let x = v[k];
            for (row, v) in row[k + 1..].iter_mut().zip(&v[k + 1..]) {
                *row += x * v;
            }
        }
        for v in v.chunks_exact_mut(n) {
            let x = v[k];
            for (v, row) in v[k + 1..].iter_mut().zip(&row[k + 1..]) {
                *v -= x * row;
            }
        }
        for i in 0..=k {
            let x = out[i * n + k];
            for (out, row) in out[i * n + k + 1..(i + 1) * n]
                .iter_mut()
                .zip(&row[k + 1..])
            {
                *out -= x * row;
            }
        }
    }
    Some(out)
}

/// The numbers `(mid ± rad) / den * 2^exponent`, one for each unknown.
#[derive(Clone)]
pub(crate) struct View {
    pub(crate) mid: Vec<BigInt>,
    pub(crate) rad: Vec<BigInt>,
    pub(crate) den: BigUint,
    pub(crate) exponent: Vec<i64>,
}

/// The number `(mid ± rad) / den * 2^exponent` with the denominator of a view.
#[derive(Clone)]
pub(crate) struct Ball {
    pub(crate) mid: BigInt,
    pub(crate) rad: BigInt,
    pub(crate) exponent: i64,
}

impl Ball {
    pub(crate) const ZERO: Self = Self {
        mid: BigInt::ZERO,
        rad: BigInt::ZERO,
        exponent: 0,
    };

    /// Add `m 2^e` times another number.
    pub(crate) fn add(&mut self, other: &Self, m: i64, e: i64) {
        self.add_parts(&other.mid, &other.rad, m, e + other.exponent);
    }

    fn add_parts(&mut self, mid: &BigInt, rad: &BigInt, m: i64, exponent: i64) {
        if m == 0 || (mid.sign() == Sign::NoSign && rad.sign() == Sign::NoSign) {
            return;
        }
        if self.mid.sign() == Sign::NoSign && self.rad.sign() == Sign::NoSign {
            self.exponent = exponent;
        } else if self.exponent > exponent {
            self.mid <<= self.exponent - exponent;
            self.rad <<= self.exponent - exponent;
            self.exponent = exponent;
        }
        let shift = exponent - self.exponent;
        self.mid += (mid * m) << shift;
        if rad.sign() != Sign::NoSign {
            self.rad += (rad * m.unsigned_abs()) << shift;
        }
    }

    pub(crate) fn sign(&self) -> Option<Ordering> {
        if self.rad.sign() == Sign::NoSign {
            return Some(self.mid.cmp(&BigInt::ZERO));
        }
        if self.mid > self.rad {
            Some(Ordering::Greater)
        } else if -&self.mid > self.rad {
            Some(Ordering::Less)
        } else {
            None
        }
    }

    /// The nearest binary64 number, ties to even, infinite out of range.
    pub(crate) fn nearest(&self, den: &BigUint) -> Option<f64> {
        if self.rad.sign() == Sign::NoSign {
            return Some(round_ratio(&self.mid, den, self.exponent));
        }
        let low = round_ratio(&(&self.mid - &self.rad), den, self.exponent);
        let high = round_ratio(&(&self.mid + &self.rad), den, self.exponent);
        (low == high && low != 0.0).then_some(low)
    }

    /// A binary64 number near the enclosure, without a bound of its error.
    pub(crate) fn near(&self, den: &BigUint) -> f64 {
        round_ratio(&self.mid, den, self.exponent)
    }

    /// The square, over the squared denominator.
    pub(crate) fn square(&self) -> Self {
        let twice: BigInt = &self.mid * &self.rad * 2;
        Self {
            mid: &self.mid * &self.mid,
            rad: BigInt::from(twice.magnitude().clone()) + &self.rad * &self.rad,
            exponent: 2 * self.exponent,
        }
    }

    /// The square root of the nearest number over `den`, rounded once.
    pub(crate) fn round_root(&self, den: &BigUint) -> Option<f64> {
        if self.rad.sign() == Sign::NoSign {
            return Some(round_root(self.mid.magnitude(), den, self.exponent));
        }
        let low = &self.mid - &self.rad;
        if low.sign() != Sign::Plus {
            return None;
        }
        let low = round_root(low.magnitude(), den, self.exponent);
        let high = round_root((&self.mid + &self.rad).magnitude(), den, self.exponent);
        (low == high).then_some(low)
    }
}

impl View {
    /// Whether the numbers have no error.
    pub(crate) fn is_exact(&self) -> bool {
        self.rad.iter().all(|x| x.sign() == Sign::NoSign)
    }

    pub(crate) fn get(&self, j: usize) -> Ball {
        Ball {
            mid: self.mid[j].clone(),
            rad: self.rad[j].clone(),
            exponent: self.exponent[j],
        }
    }

    /// `Σ aⱼ xⱼ - b` over pairs of an unknown and a coefficient.
    pub(crate) fn form(&self, terms: impl Iterator<Item = (usize, f64)>, b: f64) -> Ball {
        let mut out = Ball::ZERO;
        for (j, a) in terms {
            let (m, e) = decompose(a);
            out.add_parts(&self.mid[j], &self.rad[j], m, e + self.exponent[j]);
        }
        out.add(&self.constant(-b), 1, 0);
        out
    }

    pub(crate) fn constant(&self, value: f64) -> Ball {
        let (m, e) = decompose(value);
        Ball {
            mid: BigInt::from(self.den.clone()) * m,
            rad: BigInt::ZERO,
            exponent: e,
        }
    }
}

/// Round `± (q + s) 2^e` with `s` in `(0, 1)` if `sticky` and zero if not.
fn round_bits(negative: bool, q: u128, sticky: bool, e: i64) -> f64 {
    let bits = 128 - i64::from(q.leading_zeros());
    let grid = (e + bits - 53).max(-1074);
    let drop = grid - e;
    let mut units = if drop <= 0 {
        // Callers keep more bits than binary64 holds, or an exact number.
        q << -drop
    } else if drop >= 128 {
        0
    } else {
        q >> drop
    };
    if drop > 0 && drop <= 128 {
        let half = 1u128 << (drop - 1);
        let rest = if drop == 128 {
            q
        } else {
            q & ((1u128 << drop) - 1)
        };
        if rest > half || (rest == half && (sticky || units & 1 == 1)) {
            units += 1;
        }
    }
    let value = scale(units as f64, grid);
    if negative && value != 0.0 {
        -value
    } else {
        value
    }
}

fn round_ratio(num: &BigInt, den: &BigUint, exponent: i64) -> f64 {
    if num.sign() == Sign::NoSign {
        return 0.0;
    }
    let (q, sticky, e) = quotient(num.magnitude(), den, 66);
    round_bits(num.sign() == Sign::Minus, q, sticky, e + exponent)
}

/// `q`, `sticky` and `e` with `num / den = (q + s) 2^e`, where `q` has at least
/// `bits` bits.
fn quotient(num: &BigUint, den: &BigUint, bits: i64) -> (u128, bool, i64) {
    let e = num.bits() as i64 - den.bits() as i64 - bits;
    let (q, exact) = if den.bits() == 1 {
        if e <= 0 {
            (num << -e, true)
        } else {
            (
                num >> e,
                num.trailing_zeros().is_some_and(|z| z as i64 >= e),
            )
        }
    } else {
        let (num, den) = if e <= 0 {
            (num << -e, den.clone())
        } else {
            (num.clone(), den << e)
        };
        let q = &num / &den;
        let exact = &q * &den == num;
        (q, exact)
    };
    (narrow(&q), !exact, e)
}

fn narrow(q: &BigUint) -> u128 {
    q.iter_u64_digits()
        .rev()
        .fold(0, |value, x| (value << 64) | u128::from(x))
}

fn round_root(num: &BigUint, den: &BigUint, exponent: i64) -> f64 {
    if num.bits() == 0 {
        return 0.0;
    }
    // `(q + s) 2^e` with an even exponent, whose root has about 60 bits.
    let odd = (num.bits() as i64 - den.bits() as i64 - 120 + exponent).rem_euclid(2);
    let (q, sticky, e) = quotient(num, den, 120 + odd);
    let guess = (q as f64).sqrt() as u128;
    let mut root = (guess + q / guess) / 2;
    while root * root > q {
        root -= 1;
    }
    while (root + 1) * (root + 1) <= q {
        root += 1;
    }
    round_bits(false, root, sticky || root * root != q, (e + exponent) / 2)
}

/// Decide a question about the solution of a system. The question returns
/// nothing where an enclosure is too wide, and never does so for a fraction.
/// Evaluates to nothing for a singular matrix and beyond the limit of work.
pub(crate) fn decide<T>(
    system: &impl Operator,
    mut question: impl FnMut(&View) -> Option<T>,
) -> Option<T> {
    let n = system.residual().len();
    let exponent = |shift: i64| (0..n).map(|j| system.unit(j) + shift).collect();
    if system.residual().is_zero() && system.errors().is_empty() {
        // Only a nonsingular matrix has one solution.
        if n > 0 && system.approximate().is_none() {
            system.inverse(&system.primes().field())?;
        }
        return question(&View {
            mid: vec![BigInt::ZERO; n],
            rad: vec![BigInt::ZERO; n],
            den: BigUint::from(1u8),
            exponent: exponent(0),
        });
    }
    if let Some(Approx(approximate)) = system.approximate() {
        let mut state = Enclosure {
            residual: system.residual().clone(),
            mid: vec![BigInt::ZERO; n],
            shift: 0,
        };
        for bits in [90, 210] {
            let Some(rad) = state.refine(system, &approximate, bits) else {
                break;
            };
            let view = View {
                mid: state.mid.clone(),
                rad,
                den: BigUint::from(1u8),
                exponent: exponent(-state.shift),
            };
            if let Some(answer) = question(&view) {
                return Some(answer);
            }
        }
    }
    if !system.errors().is_empty() {
        return None;
    }
    question(&fraction(system)?)
}

/// A point `mid 2^-shift` with its exact residual.
struct Enclosure {
    residual: Limbs,
    mid: Vec<BigInt>,
    shift: i64,
}

impl Enclosure {
    /// Correct the point until its error is below `2^-bits` of its size, and
    /// bound the error.
    fn refine(
        &mut self,
        system: &impl Operator,
        approximate: &Approximate,
        bits: i64,
    ) -> Option<Vec<BigInt>> {
        const EXCESS: i64 = 1024;
        let limit = 64 * system.residual().width as i64 + EXCESS;
        for _ in 0..2 * bits / 8 {
            let (residual, exponent) = self.scaled(system);
            let errors = approximate.errors(&residual);
            let most = errors.iter().copied().fold(0.0, f64::max);
            if errors.iter().any(|x| !x.is_finite()) {
                return None;
            }
            let size = self.mid.iter().map(|x| x.bits() as i64).max().unwrap_or(0);
            if most == 0.0 || libm::frexp(most).1 as i64 + exponent + bits <= size {
                let (errors, exponent) = if system.errors().is_empty() {
                    (errors, exponent)
                } else {
                    let (residual, exponent) = self.widened(system);
                    (approximate.errors(&residual), exponent)
                };
                if errors.iter().any(|x| !x.is_finite()) {
                    return None;
                }
                return errors
                    .iter()
                    .map(|&error| {
                        let (f, e) = libm::frexp(error * OUTWARD);
                        let e = i64::from(e) + exponent;
                        if e <= 0 {
                            return Some(BigInt::from(u8::from(error != 0.0)));
                        }
                        // 32 bits, rounded up.
                        let units = (f * 4294967296.0).ceil() as u64;
                        let units = BigInt::from(units) << e;
                        Some((units >> 32) + 1)
                    })
                    .collect();
            }
            let step = approximate.correct(&self.pairs(system, exponent));
            let most = step.iter().fold(0.0, |max: f64, x| max.max(x.0.abs()));
            if !most.is_finite() || most == 0.0 {
                return None;
            }
            let top = i64::from(libm::frexp(most).1);
            let lowest = top + exponent - 100;
            // Both parts of the next residual, in its new unit.
            let room = (system.growth() + lowest.max(0) + 102)
                .max(self.residual.bits() + (-lowest).max(0))
                + 1;
            if room > limit {
                return None;
            }
            self.residual.widen(room);
            if lowest < 0 {
                self.residual.shift(-lowest);
                self.shift -= lowest;
                for x in &mut self.mid {
                    *x <<= -lowest;
                }
            }
            let lowest = lowest.max(0);
            // In units of `2^lowest` the largest correction has 100 bits. Most
            // corrections have no more than the first 50.
            let first: Vec<i64> = (step.iter())
                .map(|x| libm::rint(scale(x.0, 50 - top)) as i64)
                .collect();
            let second: Vec<i64> = (step.iter().zip(&first))
                .map(|(x, &q)| {
                    let rest = (x.0 - scale(q as f64, top - 50)) + x.1;
                    libm::rint(scale(rest, 100 - top)) as i64
                })
                .collect();
            for (units, shift) in [(first, lowest + 50), (second, lowest)] {
                if units.iter().all(|&q| q == 0) {
                    continue;
                }
                for (x, &q) in self.mid.iter_mut().zip(&units) {
                    *x += BigInt::from(q) << shift;
                }
                system.subtract(&mut self.residual, &units, shift as u32);
            }
        }
        None
    }
}

impl Enclosure {
    /// The residual in units of `2^exponent` of the last place of the point.
    fn scaled(&self, system: &impl Operator) -> (Vec<f64>, i64) {
        let part = |i: usize| {
            let (x, e) = self.residual.leading(i);
            (x, e - system.power(i))
        };
        Self::common((0..self.mid.len()).map(part).collect())
    }

    /// The residual in the same units, with twice the bits.
    fn pairs(&self, system: &impl Operator, exponent: i64) -> Vec<Pair> {
        (0..self.mid.len())
            .map(|i| {
                let ((x, rest), e) = self.residual.leading_pair(i);
                let e = e - system.power(i) - exponent;
                (scale(x, e), scale(rest, e))
            })
            .collect()
    }

    /// The sizes of the residual and the errors of the right-hand side.
    fn widened(&self, system: &impl Operator) -> (Vec<f64>, i64) {
        let part = |i: usize| {
            let (x, e) = self.residual.leading(i);
            let (y, f) = system.errors()[i];
            let f = f + self.shift;
            let top = if x == 0.0 { f } else { e.max(f) };
            let sum = scale(x.abs(), e - top) + scale(y, f - top);
            (sum * OUTWARD + f64::MIN_POSITIVE, top - system.power(i))
        };
        Self::common((0..self.mid.len()).map(part).collect())
    }

    fn common(parts: Vec<(f64, i64)>) -> (Vec<f64>, i64) {
        let exponent = (parts.iter().filter(|(x, _)| *x != 0.0))
            .map(|(x, e)| i64::from(libm::frexp(*x).1) + e)
            .max()
            .unwrap_or(0);
        (
            parts.iter().map(|&(x, e)| scale(x, e - exponent)).collect(),
            exponent,
        )
    }
}

/// The solution in fractions with a common denominator, or nothing for a
/// singular matrix.
fn fraction(system: &impl Operator) -> Option<View> {
    let field = system.primes().field();
    lift(&field, system, &system.inverse(&field)?, WORK)
}

/// The solution in fractions for `inverse`, an inverse `C` modulo the prime.
/// The digits of the solution in base `p` follow from `d = C r mod p` and
/// `r = (r - V d) / p`. Two fractions with bounded parts that agree modulo a
/// large enough power of `p` are equal. A solution with short parts is found
/// with fewer digits and tested in the system. Evaluates to nothing beyond the
/// given limit of work.
fn lift(field: &Field, system: &impl Operator, inverse: &[u64], work: f64) -> Option<View> {
    let n = system.residual().len();
    let view = |(mid, den)| View {
        rad: vec![BigInt::ZERO; n],
        mid,
        den,
        exponent: (0..n).map(|j| system.unit(j)).collect(),
    };
    if n == 0 {
        return Some(view((Vec::new(), BigUint::from(1u8))));
    }
    // The prime exceeds two to this power.
    let bits = 62.9;
    let (den_bits, num_bits) = system.bounds();
    let digits = ((den_bits + num_bits + 2.0) / bits).ceil() + 1.0;
    let mut residual = system.residual().clone();
    let mut expansion: Vec<Vec<u64>> = Vec::new();
    let mut early = 3;
    while (expansion.len() as f64) < digits && !residual.is_zero() {
        let count = expansion.len() as f64;
        if count * (system.cost() + count * n as f64) > work {
            return None;
        }
        if expansion.len() == early {
            let half = 0.5 * early as f64 * bits - 3.0;
            if let Some((mid, den)) = reconstruct(field, &expansion, (n, early), half, half) {
                if system.holds(&mid, &BigInt::from(den.clone())) {
                    return Some(view((mid, den)));
                }
            }
            early *= 2;
        }
        let r = residual.residues(field);
        let digit: Vec<u64> = (0..n)
            .map(|i| {
                let row = inverse[i * n..(i + 1) * n].iter().zip(&r);
                row.fold(0, |sum, (&a, &b)| field.add(sum, field.mul(a, b)))
            })
            .collect();
        let units: Vec<_> = digit.iter().map(|&d| d as i64).collect();
        system.subtract(&mut residual, &units, 0);
        residual.divide(field);
        expansion.push(digit);
    }
    reconstruct(field, &expansion, (n, digits as usize), den_bits, num_bits).map(view)
}

/// The fractions with a common denominator and parts of the given sizes that
/// equal the digits in base `p` modulo `p^count`.
fn reconstruct(
    field: &Field,
    expansion: &[Vec<u64>],
    (n, count): (usize, usize),
    den_bits: f64,
    num_bits: f64,
) -> Option<(Vec<BigInt>, BigUint)> {
    let modulus = BigUint::from(field.prime()).pow(count as u32);
    let half = &modulus >> 1u32;
    let limit = |bits: f64| BigUint::from(1u8) << (bits.ceil() as u64 + 1);
    let (den_limit, num_limit) = (limit(den_bits), limit(num_bits));
    let centered = |x: BigUint| {
        if x > half {
            BigInt::from(x) - BigInt::from(modulus.clone())
        } else {
            BigInt::from(x)
        }
    };
    let mut den = BigUint::from(1u8);
    let mut out: Vec<BigInt> = Vec::with_capacity(n);
    for j in 0..n {
        let image = (expansion.iter().rev()).fold(BigUint::ZERO, |x, d| x * field.prime() + d[j]);
        let image = image * &den % &modulus;
        let near = centered(image.clone());
        if *near.magnitude() <= num_limit {
            out.push(near);
            continue;
        }
        let (num, factor) = nearest_fraction(&modulus, image, &num_limit)?;
        for x in &mut out {
            *x *= BigInt::from(factor.clone());
        }
        den *= factor;
        if den > den_limit {
            return None;
        }
        out.push(num);
    }
    Some((out, den))
}

/// The fraction with a numerator of at most `limit` that equals `image` modulo
/// `modulus`.
fn nearest_fraction(
    modulus: &BigUint,
    image: BigUint,
    limit: &BigUint,
) -> Option<(BigInt, BigUint)> {
    let (mut r0, mut r1) = (modulus.clone(), image);
    let (mut t0, mut t1) = (BigUint::ZERO, BigUint::from(1u8));
    // The cofactors alternate in sign.
    let mut negative = false;
    while r1 > *limit {
        let q = &r0 / &r1;
        let r = r0 - &q * &r1;
        let t = t0 + &q * &t1;
        (r0, r1) = (r1, r);
        (t0, t1) = (t1, t);
        negative = !negative;
    }
    let sign = if negative { Sign::Minus } else { Sign::Plus };
    (t1.bits() > 0).then(|| (BigInt::from_biguint(sign, r1), t1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn number(&mut self, class: u64) -> f64 {
            let unit = (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
            match class {
                0 => unit,
                1 => (self.next() % 7) as f64 - 3.0,
                2 => unit * scale(1.0, (self.next() % 60) as i64 - 30),
                _ => unit * scale(1.0, (self.next() % 1800) as i64 - 900),
            }
        }
    }

    fn rational(x: f64) -> BigRational {
        BigRational::from_float(x).unwrap()
    }

    /// Gauss elimination in fractions.
    fn reference(mut a: Vec<Vec<BigRational>>) -> Option<Vec<BigRational>> {
        let n = a.len();
        for k in 0..n {
            let pivot = (k..n).find(|&i| a[i][k] != rational(0.0))?;
            a.swap(k, pivot);
            let row: Vec<_> = a[k].iter().map(|x| x / &a[k][k]).collect();
            a[k] = row.clone();
            for i in (0..n).filter(|&i| i != k) {
                let factor = a[i][k].clone();
                for (x, y) in a[i].iter_mut().zip(&row) {
                    *x -= &factor * y;
                }
            }
        }
        Some(a.into_iter().map(|row| row[n].clone()).collect())
    }

    fn solve(system: &impl Operator) -> Option<View> {
        decide(system, |view| view.is_exact().then(|| view.clone()))
    }

    fn compare(system: &impl Operator, expected: Option<Vec<BigRational>>, what: &str) {
        let n = system.residual().len();
        let exact = |mid: &BigInt, den: &BigUint, e: i64| {
            let two = BigRational::from_integer(BigInt::from(2));
            let power = if e < 0 { two.recip() } else { two };
            BigRational::new(mid.clone(), den.clone().into())
                * num_traits::pow(power, e.unsigned_abs() as usize)
        };
        let Some(expected) = expected else {
            assert!(solve(system).is_none(), "{what}");
            return;
        };
        let view = solve(system).unwrap_or_else(|| panic!("{what}"));
        let rounded: Vec<_> = (0..n)
            .map(|j| view.get(j).nearest(&view.den).unwrap())
            .collect();
        for (j, x) in expected.iter().enumerate() {
            assert_eq!(
                exact(&view.mid[j], &view.den, view.exponent[j]),
                *x,
                "{what}"
            );
            nearest(rounded[j], x);
        }
        let decided = decide(system, |view| {
            for (j, x) in expected.iter().enumerate() {
                let distance = exact(&view.mid[j], &view.den, view.exponent[j]) - x;
                let bound = exact(&view.rad[j], &view.den, view.exponent[j]);
                assert!(distance <= bound && -distance <= bound, "{what}");
            }
            (0..n)
                .map(|j| view.get(j).nearest(&view.den))
                .collect::<Option<Vec<_>>>()
        });
        assert_eq!(decided.unwrap(), rounded, "{what}");
    }

    /// No neighbor of the rounded number is nearer to the exact one.
    fn nearest(rounded: f64, exact: &BigRational) {
        if rounded.is_infinite() {
            assert!(*exact > rational(f64::MAX) || -exact > rational(f64::MAX));
            return;
        }
        let distance = |x: f64| {
            let d = rational(x) - exact;
            if d < rational(0.0) {
                -d
            } else {
                d
            }
        };
        for other in [rounded.next_up(), rounded.next_down()] {
            if other.is_finite() {
                let (here, there) = (distance(rounded), distance(other));
                assert!(here < there || (here == there && rounded.to_bits() & 1 == 0));
            }
        }
    }

    #[test]
    fn solutions_equal_those_of_elimination_in_fractions() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for case in 0..600 {
            let class = case % 4;
            let n = 1 + (case / 4 % if class == 3 { 3 } else { 6 }) as usize;
            let a: Vec<_> = (0..n * n).map(|_| random.number(class)).collect();
            let b: Vec<_> = (0..n).map(|_| random.number(class)).collect();
            let units: Vec<_> = (0..n).map(|_| (random.next() % 9) as i64 - 4).collect();
            let system = Square::new(
                |i, j| a[i * n + j],
                &Exact::residual(|_, _| 0.0, &b, &[]),
                &units,
                &units,
            );
            let rows = (0..n).map(|i| {
                let row = a[i * n..(i + 1) * n].iter().chain([&b[i]]);
                row.map(|&x| rational(x)).collect()
            });
            compare(
                &system,
                reference(rows.collect()),
                &format!("square {case}"),
            );

            let m = n + 1;
            let a: Vec<_> = (0..m * n).map(|_| random.number(class)).collect();
            let b: Vec<_> = (0..m).map(|_| random.number(class)).collect();
            let product = |u: &dyn Fn(usize) -> f64, v: &dyn Fn(usize) -> f64| {
                (0..m).fold(rational(0.0), |sum, i| {
                    sum + rational(u(i)) * rational(v(i))
                })
            };
            let rows = (0..n).map(|j| {
                let column = |i: usize| a[i * n + j];
                let row = (0..n).map(|k| product(&column, &|i| a[i * n + k]));
                row.chain([product(&column, &|i| b[i])]).collect()
            });
            let columns: Vec<_> = (0..n).collect();
            let (rhs, exponent) = moments(
                |i, j| a[i * n + j],
                m,
                &columns,
                &Exact::residual(|_, _| 0.0, &b, &[]),
            );
            let system = Gram::new(|i, j| a[i * n + j], m, &units, &rhs, exponent);
            compare(&system, reference(rows.collect()), &format!("gram {case}"));
        }
    }

    #[test]
    fn bounds_that_overflow_count_as_none() {
        // The product of the first row is infinite in both columns.
        let r = [1e200, 1e200, 0.0, 1.0];
        let v = [1e200, -1e200, -1e200, 1e200];
        assert_eq!(inverse_defect(&r, &v, 2, 0.0), None);
        let unit = [1.0, 0.0, 0.0, 1.0];
        assert!(inverse_defect(&unit, &unit, 2, 0.0).is_some());
        assert_eq!(inverse_defect(&unit, &unit, 2, f64::NAN), None);
        for sum in [f64::NAN, f64::INFINITY] {
            assert_eq!(inverse_sums(&[1.0, sum], 0.1), None);
        }
        assert!(inverse_sums(&[1.0, 2.0], 0.1).is_some());
    }

    #[test]
    fn nearly_singular_systems_get_a_second_inverse() {
        // Hilbert matrices, whose condition number exceeds 1e17 from 13 rows on.
        for n in [13, 16] {
            let a = |i: usize, j: usize| 1.0 / (1 + i + j) as f64;
            let b = Exact::from_integers(&vec![BigInt::from(1); n], 0);
            let system = Square::new(a, &b, &vec![0; n], &vec![0; n]);
            let Some(Approx(Approximate::Dense { second, .. })) = system.approximate() else {
                panic!("no inverse for {n} rows");
            };
            assert!(second.is_some());
        }
    }

    #[test]
    fn roots_and_ratios_are_rounded_once() {
        let mut random = Random(7);
        for case in 0..4000 {
            let bits = |random: &mut Random| {
                let shift = random.next() % 60;
                BigUint::from((random.next() >> shift).max(1))
            };
            let (mut num, den) = (bits(&mut random), bits(&mut random));
            if case % 3 == 0 {
                // Squares of ties and of representable numbers.
                num = &num * &num * &den;
            }
            let e = (random.next() % 2300) as i64 - 1150;
            let two = BigRational::from_integer(BigInt::from(2));
            let power = if e < 0 { two.recip() } else { two };
            let exact = BigRational::new(num.clone().into(), den.clone().into())
                * num_traits::pow(power, e.unsigned_abs() as usize);
            nearest(round_ratio(&num.clone().into(), &den, e), &exact);
            let root = round_root(&num, &den, e);
            if root.is_finite() && root > 0.0 {
                let middle = |other: f64| {
                    let sum = (rational(root) + rational(other)) / rational(2.0);
                    &sum * &sum
                };
                let (low, high) = (middle(root.next_down()), middle(root.next_up()));
                assert!(low <= exact && exact <= high, "{num} {den} {e}");
                assert!(low != exact && exact != high || root.to_bits() & 1 == 0);
            }
        }
    }
}
