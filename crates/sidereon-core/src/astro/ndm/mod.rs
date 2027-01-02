//! Shared CCSDS Navigation Data Message primitives.
//!
//! [`TextIssue`] describes why a writer refuses a text value. The internal
//! helpers handle epochs, KVN lines and units, scoped XML access and covariance
//! blocks. OEM and OPM readers keep the lower triangle of each 6×6 state
//! covariance as read and mirror it for validation.

/// Shared CCSDS NDM covariance-block helpers.
pub(crate) mod covariance_block;
/// Shared CCSDS NDM epoch helpers.
pub(crate) mod epoch;
/// Shared CCSDS KVN line classification and unit helpers.
pub(crate) mod kvn;
/// Shared writer text checks.
pub(crate) mod text;
/// Shared scoped NDM/XML element access.
pub(crate) mod xml_tree;

/// Why a CCSDS NDM writer refuses a text value.
pub use text::TextIssue;

pub(crate) use crate::format::kvn::FieldMap;
pub(crate) use covariance_block::{
    covariance6_unit, mirror_lower_triangle6, read_lower_triangle6, COVARIANCE6_KEYS,
};
/// Re-export the shared CCSDS NDM epoch value.
pub(crate) use epoch::NdmEpoch;
/// Re-export the shared KVN line classifier and unit helpers.
pub(crate) use kvn::{
    check_unit, classify, expected_unit_label, kvn_lines, physical_lines, source_line_number,
    split_unit, KvnLine, PhysicalLine, UnitMismatch,
};
/// Re-export the scoped NDM/XML element helpers.
pub(crate) use xml_tree::{
    carries_data, comment_text, element_children, leaf_text, message_elements, nested_element,
    units_attribute,
};

#[cfg(test)]
pub(crate) use xml_tree::leaf_descendants;

// Each message has its own public error type. The field checks and their
// descriptions are common to the four readers.
macro_rules! impl_input_error_kind {
    ($kind:ident) => {
        impl core::fmt::Display for $kind {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                let label = match self {
                    Self::Missing => "missing",
                    Self::NonFinite => "not finite",
                    Self::FloatParse => "invalid float",
                    Self::IntParse => "invalid integer",
                    Self::NotPositive => "not positive",
                    Self::Negative => "negative",
                    Self::OutOfRange => "out of range",
                    Self::InvalidCivilDate => "invalid civil date",
                    Self::InvalidCivilTime => "invalid civil time",
                };
                f.write_str(label)
            }
        }

        impl From<&$crate::validate::FieldError> for $kind {
            fn from(error: &$crate::validate::FieldError) -> Self {
                match error {
                    $crate::validate::FieldError::Missing { .. } => Self::Missing,
                    $crate::validate::FieldError::NonFinite { .. } => Self::NonFinite,
                    $crate::validate::FieldError::FloatParse { .. } => Self::FloatParse,
                    $crate::validate::FieldError::IntParse { .. } => Self::IntParse,
                    $crate::validate::FieldError::NotPositive { .. } => Self::NotPositive,
                    $crate::validate::FieldError::Negative { .. } => Self::Negative,
                    $crate::validate::FieldError::OutOfRange { .. } => Self::OutOfRange,
                    $crate::validate::FieldError::InvalidCivilDate { .. } => Self::InvalidCivilDate,
                    $crate::validate::FieldError::InvalidCivilTime { .. } => Self::InvalidCivilTime,
                }
            }
        }
    };
}

pub(crate) use impl_input_error_kind;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::xml::{escape, first_illegal_xml_1_0_char};
    use crate::validate::CivilSecondPolicy;

    #[test]
    fn epoch_and_xml_text_helpers() {
        let epoch =
            NdmEpoch::parse("2026-06-17T04:32:52.099296Z", CivilSecondPolicy::UtcLike).unwrap();
        assert_eq!(epoch.to_iso8601(), "2026-06-17T04:32:52.099296");

        assert_eq!(escape("<&>"), "&lt;&amp;&gt;");
        assert_eq!(first_illegal_xml_1_0_char("\u{0}"), Some('\u{0}'));
    }
}
