/// A continuous epoch with separate integer and fractional seconds for RTKLIB
/// time arithmetic. Whole seconds are measured from J2000 in the time system
/// of the source product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtklibEpoch {
    whole_j2000_s: i64,
    fraction_s: f64,
}

impl RtklibEpoch {
    /// Construct an epoch from whole J2000 seconds and a fraction in `[0, 1)`.
    pub fn new(whole_j2000_s: i64, fraction_s: f64) -> Option<Self> {
        (0.0..1.0).contains(&fraction_s).then_some(Self {
            whole_j2000_s,
            fraction_s,
        })
    }

    /// Return the integer J2000 seconds and the separate fractional second.
    /// Arithmetic can round the fractional part to `1.0`, as in RTKLIB.
    pub const fn parts(self) -> (i64, f64) {
        (self.whole_j2000_s, self.fraction_s)
    }

    /// Add elapsed seconds to the fraction, then carry into the integer field.
    /// Returns `None` if the carry is non-finite or the whole seconds after
    /// applying the carry are outside the signed 64-bit range.
    pub fn checked_add_seconds(self, seconds: f64) -> Option<Self> {
        let fraction = self.fraction_s + seconds;
        let carry = fraction.floor();
        if !(-18_446_744_073_709_551_616.0..18_446_744_073_709_551_616.0).contains(&carry) {
            return None;
        }
        Some(Self {
            whole_j2000_s: i64::try_from(i128::from(self.whole_j2000_s) + carry as i128).ok()?,
            fraction_s: fraction - carry,
        })
    }

    /// Difference in seconds, adding and subtracting the fractions separately.
    pub fn seconds_since(self, other: Self) -> f64 {
        let whole = i128::from(self.whole_j2000_s) - i128::from(other.whole_j2000_s);
        (whole as f64 + self.fraction_s) - other.fraction_s
    }

    /// Construct from a civil date and time in a continuous time scale such as GPST.
    /// Seconds must be in `[0, 60)`. Invalid dates or times return `None`.
    /// The fractional second is split before computing the whole J2000 seconds.
    pub fn from_civil(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        seconds: f64,
    ) -> Option<Self> {
        use crate::validate::{civil_datetime_with_second_policy, CivilSecondPolicy};

        civil_datetime_with_second_policy(
            year.into(),
            month.into(),
            day.into(),
            hour.into(),
            minute.into(),
            seconds,
            CivilSecondPolicy::Continuous,
        )
        .ok()?;
        Self::from_valid_civil(year, month, day, hour, minute, seconds)
    }

    pub(crate) fn from_valid_civil(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        seconds: f64,
    ) -> Option<Self> {
        let midnight = super::scales::julian_day_number(year, month, day) - 2_451_545;
        let whole = midnight * 86_400 - 43_200
            + i64::from(hour) * 3600
            + i64::from(minute) * 60
            + seconds.floor() as i64;
        Self::new(whole, seconds - seconds.floor())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn epoch_addition_checks_the_result_after_carrying() {
        let limit = libm::scalbn(1.0, 63);
        let minimum = RtklibEpoch::new(i64::MIN, 0.0).unwrap();
        let maximum = RtklibEpoch::new(i64::MAX, 0.0).unwrap();
        for (epoch, seconds, expected) in [(minimum, limit, 0), (maximum, -limit, -1)] {
            let (whole, fraction) = epoch.checked_add_seconds(seconds).unwrap().parts();
            assert_eq!(whole, expected);
            assert_eq!(fraction.to_bits(), 0);
        }
        assert!(minimum.checked_add_seconds(-1.0).is_none());
        assert!(maximum.checked_add_seconds(1.0).is_none());
    }
}
