//! Civil date and time fields.
/// Civil date/time fields used by PPP correction tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CivilDateTime {
    /// Gregorian calendar year passed to civil-time validation, tide evaluation,
    /// and Julian-date conversion.
    pub year: i32,
    /// One-based Gregorian calendar month passed to civil-time validation, tide
    /// evaluation, and Julian-date conversion.
    pub month: u8,
    /// Gregorian calendar day passed to civil-time validation, tide evaluation,
    /// and Julian-date conversion.
    pub day: u8,
    /// Civil-time hour used directly and in the fractional hour sent to tide
    /// routines.
    pub hour: u8,
    /// Civil-time minute used directly and in the fractional hour sent to tide
    /// routines.
    pub minute: u8,
    /// Fractional civil seconds validated with the selected time-scale policy,
    /// converted to Julian-date time, and included in the tide fractional hour.
    pub second: f64,
}
