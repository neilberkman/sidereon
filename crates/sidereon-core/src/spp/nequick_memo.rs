//! NeQuick-G delays kept while a solve runs.
//!
//! A solve evaluates the same ray more than once: a finite-difference column of a
//! receiver clock leaves the receiver in place, a trust-region solve returns to its
//! last accepted state, the selection, the residuals and the influence of a single
//! satellite are formed at the same states, and the solves without one satellite or
//! epoch start from the same state. The delay is a function of its arguments, so it is
//! looked up by their bits and has the same bits as a new evaluation.
//!
//! # Memory
//!
//! The delays are in two maps. A new one goes into the first map. When that holds
//! [`GENERATION`] delays, it becomes the second one, whose delays are discarded. A
//! delay found in the second map moves to the first. So at most `2 GENERATION` delays
//! are kept, each is found in constant time, and a delay is discarded only after
//! [`GENERATION`] others were used since its last use. A solve with at most
//! [`GENERATION`] different rays evaluates each of them once.

use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;

use crate::ionex::{
    nequick_g_delay_m_with_arithmetic, GalileoNequickCoeffs, NequickGArithmetic, NequickGRayEval,
};

/// Delays in one map: 7/8 of `2^17`, which fill a hash table of that size. A table
/// takes 15 MB then.
const GENERATION: usize = 7 << 14;

/// Every argument, by its bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Arguments {
    arithmetic: NequickGArithmetic,
    month: u8,
    numbers: [u64; 11],
}

/// Delays, `None` for a ray that the model refuses.
type Delays = HashMap<Arguments, Option<f64>>;

#[derive(Default)]
struct Kept {
    solves: usize,
    latest: Delays,
    earlier: Delays,
}

impl Kept {
    fn find(&mut self, arguments: &Arguments, generation: usize) -> Option<Option<f64>> {
        if let Some(&delay) = self.latest.get(arguments) {
            return Some(delay);
        }
        let delay = self.earlier.remove(arguments)?;
        self.keep(*arguments, delay, generation);
        Some(delay)
    }

    fn keep(&mut self, arguments: Arguments, delay: Option<f64>, generation: usize) {
        if self.latest.len() >= generation {
            self.earlier = std::mem::take(&mut self.latest);
        }
        self.latest.insert(arguments, delay);
    }
}

thread_local! {
    static KEPT: RefCell<Kept> = RefCell::default();
}

/// While one of these exists, [`delay_m`] keeps delays on this thread. The last one
/// to go discards them.
pub(crate) struct KeepDelays(PhantomData<*const ()>);

impl KeepDelays {
    pub(crate) fn new() -> Self {
        KEPT.with_borrow_mut(|kept| kept.solves += 1);
        Self(PhantomData)
    }
}

impl Drop for KeepDelays {
    fn drop(&mut self) {
        KEPT.with_borrow_mut(|kept| {
            kept.solves -= 1;
            if kept.solves == 0 {
                *kept = Kept::default();
            }
        });
    }
}

/// The delay in metres, or `None` where the model refuses the ray.
pub(crate) fn delay_m(
    coeffs: &GalileoNequickCoeffs,
    ray: &NequickGRayEval,
    frequency_hz: f64,
    arithmetic: NequickGArithmetic,
) -> Option<f64> {
    let evaluate = || nequick_g_delay_m_with_arithmetic(coeffs, ray, frequency_hz, arithmetic).ok();
    if KEPT.with_borrow(|kept| kept.solves == 0) {
        return evaluate();
    }
    let arguments = Arguments {
        arithmetic,
        month: ray.month,
        numbers: [
            coeffs.ai0,
            coeffs.ai1,
            coeffs.ai2,
            ray.utc_hours,
            ray.station_lon_deg,
            ray.station_lat_deg,
            ray.station_height_m,
            ray.satellite_lon_deg,
            ray.satellite_lat_deg,
            ray.satellite_height_m,
            frequency_hz,
        ]
        .map(f64::to_bits),
    };
    let known = KEPT.with_borrow_mut(|kept| kept.find(&arguments, GENERATION));
    known.unwrap_or_else(|| {
        let delay = evaluate();
        KEPT.with_borrow_mut(|kept| kept.keep(arguments, delay, GENERATION));
        delay
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_delays_have_the_bits_of_a_new_evaluation() {
        let coeffs = GalileoNequickCoeffs {
            ai0: 90.0,
            ai1: 0.1,
            ai2: 0.005,
        };
        let ray = |i: u32| NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: 10.0 + f64::from(i) * 1.0e-6,
            station_lat_deg: 45.0,
            station_height_m: 100.0,
            satellite_lon_deg: 25.0,
            satellite_lat_deg: 35.0,
            satellite_height_m: 23_222_000.0,
        };
        let count = || KEPT.with_borrow(|kept| kept.latest.len() + kept.earlier.len());
        let frequency = crate::constants::F_L1_HZ;
        for arithmetic in [NequickGArithmetic::Exact, NequickGArithmetic::Fast] {
            let fresh = |i| delay_m(&coeffs, &ray(i), frequency, arithmetic).map(f64::to_bits);
            let expected: Vec<_> = (0..10).map(fresh).collect();
            assert!(expected.iter().all(Option::is_some));
            assert_eq!(count(), 0, "nothing is kept outside a solve");
            let outer = KeepDelays::new();
            {
                let _inner = KeepDelays::new();
                for i in [0, 1, 2, 0, 3, 3, 1, 4, 5, 6, 7, 8, 9, 0, 9] {
                    assert_eq!(fresh(i), expected[i as usize]);
                }
            }
            assert_eq!(count(), 10, "each different ray once");
            // A ray that the model refuses is kept as such.
            let below = NequickGRayEval {
                satellite_height_m: -1.0,
                ..ray(0)
            };
            for _ in 0..2 {
                assert_eq!(delay_m(&coeffs, &below, frequency, arithmetic), None);
            }
            assert_eq!(count(), 11);
            drop(outer);
            assert_eq!(count(), 0, "the end of the solve discards them");
        }
    }

    #[test]
    fn memory_is_bounded_and_used_delays_stay() {
        let arguments = |i: u64| Arguments {
            arithmetic: NequickGArithmetic::Fast,
            month: 1,
            numbers: [i; 11],
        };
        let generation = 10;
        let mut kept = Kept::default();
        kept.keep(arguments(0), Some(0.0), generation);
        for i in 1..1_000 {
            assert_eq!(kept.find(&arguments(i), generation), None);
            kept.keep(arguments(i), Some(i as f64), generation);
            assert!(kept.latest.len() + kept.earlier.len() <= 2 * generation);
            // The latest ten are there.
            let oldest = i.saturating_sub(9);
            let known = |i| kept.latest.contains_key(&i) || kept.earlier.contains_key(&i);
            assert!((oldest..=i).map(arguments).all(known));
            // One that is used again and again is not discarded.
            if i % 5 == 0 {
                assert_eq!(kept.find(&arguments(0), generation), Some(Some(0.0)));
            }
        }
        assert_eq!(kept.find(&arguments(500), generation), None);
    }
}
