//! Several doubles, one for each of several numbers that take the same operations.
//!
//! The compiler turns these loops of a fixed length into vector instructions where
//! a processor has them. The results do not depend on that.

use std::cmp::Ordering;
use std::ops::{Add, Div, Index, Mul, Neg, Sub};

use super::{dd, elementary};

/// One double in each of `N` lanes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lane<const N: usize>(pub(crate) [f64; N]);

impl<const N: usize> Lane<N> {
    /// `x` in every lane. `[x; N]` may become a call of a library function.
    #[inline(always)]
    pub(super) fn of(x: f64) -> Self {
        Self(std::array::from_fn(|_| x))
    }

    /// `M` lanes from the `M` values of each number.
    #[inline(always)]
    pub(super) fn columns<const M: usize>(rows: [[f64; M]; N]) -> [Self; M] {
        std::array::from_fn(|column| Self(std::array::from_fn(|i| rows[i][column])))
    }

    #[inline(always)]
    fn zip(self, rhs: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], rhs.0[i])))
    }

    #[inline(always)]
    pub(super) fn abs(self) -> Self {
        Self(self.0.map(f64::abs))
    }

    #[inline(always)]
    pub(super) fn sqrt(self) -> Self {
        Self(self.0.map(f64::sqrt))
    }

    #[inline(always)]
    pub(super) fn larger(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| if a > b { a } else { b })
    }

    /// Whether every number is below that of `rhs`. False with a NaN.
    #[inline(always)]
    pub(super) fn all_below(self, rhs: Self) -> bool {
        (0..N).fold(true, |all, i| all & (self.0[i] < rhs.0[i]))
    }

    /// Whether every number is at most that of `rhs`. False with a NaN.
    #[inline(always)]
    pub(super) fn all_at_most(self, rhs: Self) -> bool {
        (0..N).fold(true, |all, i| all & (self.0[i] <= rhs.0[i]))
    }

    /// The order to `rhs`, if it is the same in every lane.
    #[inline(always)]
    pub(super) fn order(self, rhs: Self) -> Option<Ordering> {
        let first = self.0[0].partial_cmp(&rhs.0[0]);
        (1..N)
            .all(|i| self.0[i].partial_cmp(&rhs.0[i]) == first)
            .then_some(first)
            .flatten()
    }
}

impl<const N: usize> Index<usize> for Lane<N> {
    type Output = f64;

    #[inline(always)]
    fn index(&self, i: usize) -> &f64 {
        &self.0[i]
    }
}

impl<const N: usize> Neg for Lane<N> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0.map(|x| -x))
    }
}

/// An operation on two lanes, and on a lane and a double.
macro_rules! operation {
    ($trait:ident, $name:ident) => {
        impl<const N: usize> $trait for Lane<N> {
            type Output = Self;

            #[inline(always)]
            fn $name(self, rhs: Self) -> Self {
                self.zip(rhs, f64::$name)
            }
        }

        impl<const N: usize> $trait<f64> for Lane<N> {
            type Output = Self;

            #[inline(always)]
            fn $name(self, rhs: f64) -> Self {
                Self(self.0.map(|x| f64::$name(x, rhs)))
            }
        }
    };
}
operation!(Add, add);
operation!(Sub, sub);
operation!(Mul, mul);
operation!(Div, div);

/// [`dd::two_sum`] in each lane.
#[inline(always)]
pub(super) fn two_sum<const N: usize>(a: Lane<N>, b: Lane<N>) -> (Lane<N>, Lane<N>) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// [`dd::fast_two_sum`] in each lane.
#[inline(always)]
pub(super) fn fast_two_sum<const N: usize>(a: Lane<N>, b: Lane<N>) -> (Lane<N>, Lane<N>) {
    let s = a + b;
    (s, b - (s - a))
}

/// [`dd::two_prod`] in each lane.
#[inline(always)]
pub(super) fn two_prod<const N: usize>(a: Lane<N>, b: Lane<N>) -> (Lane<N>, Lane<N>) {
    let both: [_; N] = std::array::from_fn(|i| dd::two_prod(a.0[i], b.0[i]));
    (Lane(both.map(|x| x.0)), Lane(both.map(|x| x.1)))
}

/// [`elementary::nearest_integer`] in each lane.
#[inline(always)]
pub(super) fn nearest_integer<const N: usize>(x: Lane<N>) -> Lane<N> {
    Lane(x.0.map(elementary::nearest_integer))
}
