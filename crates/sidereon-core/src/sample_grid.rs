//! Regular time grids of a length the caller's numbers set.
//!
//! A start, an end and a step name a list whose length can be anything. This
//! module forms the list, or says why it cannot, before it takes memory for it.

/// Bytes a request may take by default: 64 GiB, and 1 GiB where an address has
/// 32 bits.
///
/// Every default limit of the crate's sampled series is the number of entries
/// that fill this much memory with the lists the function builds for every
/// entry, so a request that is refused needs more than this.
pub(crate) const DEFAULT_LIST_BYTES: u64 = default_list_bytes(usize::BITS);

/// The bytes of [`DEFAULT_LIST_BYTES`] for addresses of `address_bits` bits.
///
/// 32 bits address 4 GiB in all, and one list there has less than 2 GiB. A list
/// of entries whose size is a power of two that grows by doubling therefore ends
/// at 1 GiB, and is copied from one of half that size, which leaves room for the
/// results of the request.
const fn default_list_bytes(address_bits: u32) -> u64 {
    if address_bits < 64 {
        1 << 30
    } else {
        1 << 36
    }
}

/// The most bytes a function may take whose caller has no way to state another
/// limit, for addresses of `address_bits` bits: 64 GiB, and with 32 bits the
/// 4 GiB they address. What is below that and still has no room is found by
/// [`reserved`].
const fn stated_size_bytes(address_bits: u32) -> u64 {
    if address_bits < 64 {
        1 << 32
    } else {
        default_list_bytes(address_bits)
    }
}

/// Refuse a stated size of `entries` entries of at least `entry_bytes` bytes that
/// no memory holds, see [`stated_size_bytes`].
pub(crate) fn check_stated_size(entries: u128, entry_bytes: usize) -> Result<(), GridError> {
    stated_size_fits(usize::BITS, entries, entry_bytes)
        .then_some(())
        .ok_or(GridError::TooMany)
}

fn stated_size_fits(address_bits: u32, entries: u128, entry_bytes: usize) -> bool {
    entries <= u128::from(stated_size_bytes(address_bits)) / entry_bytes as u128
}

/// What to do with a step so short that it does not move the time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RepeatedTime {
    /// Keep the same time again.
    Keep,
    /// Refuse the grid.
    Refuse,
}

/// Why a grid is not formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GridError {
    /// It has more entries than the limit.
    TooMany,
    /// Two consecutive entries are the same `f64`, under
    /// [`RepeatedTime::Refuse`].
    Repeated,
    /// The allocator has no room for it.
    OutOfMemory,
}

impl GridError {
    /// The reason, for errors that carry a text.
    pub(crate) const fn reason(self) -> &'static str {
        match self {
            Self::TooMany => "too many samples",
            Self::Repeated => "does not advance the time",
            Self::OutOfMemory => "not enough memory for the samples",
        }
    }
}

/// An empty list with room for `len` entries.
pub(crate) fn reserved<T>(len: usize) -> Result<Vec<T>, GridError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| GridError::OutOfMemory)?;
    Ok(out)
}

/// `format!` that reports a text the memory has no room for.
pub(crate) fn reserved_text(text: core::fmt::Arguments<'_>) -> Result<String, GridError> {
    struct Reserving(String);
    impl core::fmt::Write for Reserving {
        fn write_str(&mut self, part: &str) -> core::fmt::Result {
            self.0
                .try_reserve(part.len())
                .map_err(|_| core::fmt::Error)?;
            self.0.push_str(part);
            Ok(())
        }
    }
    let mut out = Reserving(String::new());
    core::fmt::write(&mut out, text).map_err(|_| GridError::OutOfMemory)?;
    Ok(out.0)
}

/// Make room for one more entry, growing the list as `Vec::push` does.
pub(crate) fn reserve_one<T>(list: &mut Vec<T>) -> Result<(), GridError> {
    list.try_reserve(1).map_err(|_| GridError::OutOfMemory)
}

/// `Vec::push` that reports a list the memory has no room for.
pub(crate) fn try_push<T>(list: &mut Vec<T>, value: T) -> Result<(), GridError> {
    reserve_one(list)?;
    list.push(value);
    Ok(())
}

/// Steps after the first entry of the grid `start + step k <= end`, to within
/// one step: `start <= end`, all finite, `step` positive.
///
/// The sum rounds to `end` from as far as half a unit in the last place above
/// it, which counts where the step is shorter than that unit.
fn steps_to_end(start: f64, end: f64, step: f64) -> f64 {
    let above = end.next_up();
    let unit = if above.is_finite() {
        above - end
    } else {
        end - end.next_down()
    };
    let width = end - start;
    let steps = if width.is_finite() {
        (width + 0.5 * unit) / step
    } else {
        (0.5 * end - 0.5 * start + 0.25 * unit) / (0.5 * step)
    };
    // The grid also ends where `step k` is no longer finite.
    steps.min(f64::MAX / step)
}

/// The times `start + step k` for `k = 0, 1, ...` that do not pass `end`, then
/// `end` where the last falls short of it. Empty where `start > end`.
///
/// The three numbers are finite and `step` is positive. A grid of more than
/// `limit` entries is refused, before any memory is taken for it where the
/// length is above the limit by more than the rounding of the count.
pub(crate) fn regular_times(
    start: f64,
    end: f64,
    step: f64,
    limit: u64,
    repeated: RepeatedTime,
) -> Result<Vec<f64>, GridError> {
    if start > end {
        return Ok(Vec::new());
    }
    let steps = steps_to_end(start, end, step);
    // The grid has at least `steps - 1` entries.
    if steps >= limit as f64 + 2.0 {
        return Err(GridError::TooMany);
    }
    // `steps + 3` is room for the first entry, the last one and the rounding.
    let room = (steps as u64).saturating_add(3).min(limit);
    let mut times = reserved(usize::try_from(room).map_err(|_| GridError::OutOfMemory)?)?;
    let push = |times: &mut Vec<f64>, time: f64| {
        if times.len() as u64 >= limit {
            return Err(GridError::TooMany);
        }
        times.push(time);
        Ok(())
    };
    let mut index = 0_usize;
    loop {
        let time = start + step * index as f64;
        if time > end {
            break;
        }
        if repeated == RepeatedTime::Refuse && times.last().is_some_and(|&last| time <= last) {
            return Err(GridError::Repeated);
        }
        push(&mut times, time)?;
        index += 1;
    }
    if times.last().is_some_and(|&last| last < end) {
        push(&mut times, end)?;
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::{
        default_list_bytes, regular_times, reserved, stated_size_fits, steps_to_end, try_push,
        GridError, RepeatedTime,
    };

    #[test]
    fn the_default_fits_the_address_space() {
        assert_eq!(default_list_bytes(64), 1 << 36);
        // The largest power of two that one list may take there.
        assert_eq!(default_list_bytes(32), 1 << 30);
        assert!(2 * default_list_bytes(32) > u64::from(u32::MAX / 2));
    }

    /// Sizes that 32-bit targets hold, and the first above 4 GiB.
    #[test]
    fn a_stated_size_may_fill_the_address_space() {
        let gravity = |degree: u128| (degree + 1) * (degree + 2) / 2;
        for (entries, entry_bytes) in [
            // Three tables of a gravity model.
            (gravity(5_900), 64),
            (gravity(10_800), 64),
            (gravity(11_583), 64),
            // Candidates of an integer search.
            (201_326_593, 8),
            // Names of 12 bytes with a text of 8.
            (33_554_435, 20),
            // A matrix.
            (14_000 * 14_000, 8),
            (1 << 29, 8),
        ] {
            assert!(stated_size_fits(32, entries, entry_bytes), "{entries}");
            assert!(stated_size_fits(64, entries, entry_bytes), "{entries}");
        }
        for (entries, entry_bytes) in [(gravity(11_584), 64), ((1 << 29) + 1, 8)] {
            assert!(!stated_size_fits(32, entries, entry_bytes), "{entries}");
            assert!(stated_size_fits(64, entries, entry_bytes), "{entries}");
        }
        assert!(stated_size_fits(64, 1 << 33, 8));
        assert!(!stated_size_fits(64, (1 << 33) + 1, 8));
        assert!(!stated_size_fits(64, u128::MAX, 1));
    }

    #[test]
    fn a_list_without_room_is_an_error() {
        assert_eq!(reserved::<u64>(usize::MAX), Err(GridError::OutOfMemory));
        // Entries without a size let a list have the largest length there is.
        let mut full = vec![(); usize::MAX];
        assert_eq!(try_push(&mut full, ()), Err(GridError::OutOfMemory));
        let mut list = vec![1];
        assert_eq!(try_push(&mut list, 2), Ok(()));
        assert_eq!(list, [1, 2]);
    }

    /// The loop the sampled series used before they had a limit.
    fn unlimited(start: f64, end: f64, step: f64) -> Vec<f64> {
        let mut out = Vec::new();
        if start > end {
            return out;
        }
        let mut index = 0_usize;
        loop {
            let time = start + step * index as f64;
            if time > end {
                break;
            }
            out.push(time);
            index += 1;
        }
        if out.last().is_some_and(|&last| last < end) {
            out.push(end);
        }
        out
    }

    fn bits(times: &[f64]) -> Vec<u64> {
        times.iter().map(|time| time.to_bits()).collect()
    }

    /// Windows of every size of number, with the length of the grid between one
    /// and a few thousand entries.
    fn windows() -> Vec<(f64, f64, f64)> {
        let mut out = vec![
            (0.0, 0.0, 1.0),
            (0.0, 25.0, 10.0),
            (0.0, 20.0, 10.0),
            (5.0, 1.0, 1.0),
            (-0.0, 0.0, 5.0e-324),
            (0.0, 1.0e-323, 5.0e-324),
            (-f64::MAX, f64::MAX, 1.0e306),
            (f64::MAX, f64::MAX, 1.0e290),
            (f64::MAX.next_down(), f64::MAX, 1.0e291),
            // One entry of 7e8 is repeated: a unit in the last place there is
            // 1.2e-7.
            (7.0e8, 7.0e8, 1.0e-8),
            (7.0e8, 7.0e8 + 1.0e-6, 1.0e-9),
            (18_014_398_509_481_984.0, 18_014_398_509_482_084.0, 1.0),
            (-18_014_398_509_481_984.0, -18_014_398_509_481_984.0, 1.0),
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for _ in 0..2_000 {
            let start = (unit() - 0.5) * libm::exp2(unit() * 80.0 - 10.0);
            let step = libm::exp2(unit() * 60.0 - 30.0) * (0.5 + unit());
            let end = start + step * (unit() * 300.0);
            let short = (end.next_up() - end) / step;
            if short < 4_000.0 {
                out.push((start, end, step));
            }
        }
        out
    }

    #[test]
    fn a_grid_within_the_limit_has_the_bits_of_the_unlimited_loop() {
        for (start, end, step) in windows() {
            let expected = unlimited(start, end, step);
            let length = expected.len() as u64;
            for limit in [length, length + 1, u64::MAX] {
                let times = regular_times(start, end, step, limit, RepeatedTime::Keep)
                    .unwrap_or_else(|error| panic!("{start} {end} {step} {limit}: {error:?}"));
                assert_eq!(bits(&times), bits(&expected), "{start} {end} {step}");
            }
            if length > 0 {
                assert_eq!(
                    regular_times(start, end, step, length - 1, RepeatedTime::Keep),
                    Err(GridError::TooMany),
                    "{start} {end} {step}"
                );
            }
        }
    }

    #[test]
    fn the_estimate_is_within_one_step_of_the_count() {
        for (start, end, step) in windows() {
            if start > end {
                continue;
            }
            let steps = unlimited(start, end, step)
                .iter()
                .enumerate()
                .filter(|&(index, &time)| time == start + step * index as f64)
                .count() as f64
                - 1.0;
            let estimate = steps_to_end(start, end, step);
            assert!(
                estimate > steps - 1.0 && estimate < steps + 2.0,
                "{start} {end} {step}: {estimate} for {steps}"
            );
        }
    }

    #[test]
    fn a_grid_without_an_end_is_refused_at_once() {
        for (start, end, step) in [
            (0.0, 1.0, 5.0e-324),
            (7.0e8, 7.0e8, 1.0e-300),
            (0.0, f64::MAX, 1.0),
            (-f64::MAX, f64::MAX, 5.0e-324),
            (1.0e300, 1.1e300, 1.0),
            (f64::MAX, f64::MAX, 1.0),
        ] {
            for repeated in [RepeatedTime::Keep, RepeatedTime::Refuse] {
                assert_eq!(
                    regular_times(start, end, step, 1 << 33, repeated),
                    Err(GridError::TooMany),
                    "{start} {end} {step}"
                );
            }
        }
    }

    #[test]
    fn a_repeated_time_is_refused_where_asked() {
        let (start, step) = (7.0e8, 1.0e-8);
        assert_eq!(
            regular_times(start, start, step, 100, RepeatedTime::Refuse),
            Err(GridError::Repeated)
        );
        let kept = regular_times(start, start, step, 100, RepeatedTime::Keep).expect("grid");
        assert!(kept.len() > 1 && kept.iter().all(|&time| time == start));
    }
}
