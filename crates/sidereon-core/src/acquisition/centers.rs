//! Centers that contribute nothing to a combined product.

/// What a fetch over several centers does when one center fails.
///
/// A center whose product is not there never stops the fetch. This policy is
/// about failures only; see [`CenterAbsenceReason::is_failure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum CenterFailurePolicy {
    /// The first failure ends the whole fetch with its error.
    #[default]
    Stop,
    /// The failed center is recorded with its reason and the others go on.
    Record,
}

/// Why one center contributes nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CenterAbsenceReason {
    /// The catalog names no candidate for the center and date.
    NoCandidate,
    /// The center has no cataloged naming convention for the date.
    CatalogUnavailable,
    /// The cache does not hold the product and network access was not allowed.
    OfflineCacheMiss,
    /// The archive does not have the product.
    ProductNotPublished,
    /// The bytes do not have the expected checksum.
    ChecksumMismatch,
    /// The archive answered with an HTTP error status.
    HttpStatus,
    /// Any other failure. A report states its detail as text.
    Unclassified,
}

impl CenterAbsenceReason {
    /// Stable code used in fetch reports.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::NoCandidate => "no_candidate",
            Self::CatalogUnavailable => "catalog_unavailable",
            Self::OfflineCacheMiss => "offline_cache_miss",
            Self::ProductNotPublished => "product_not_published",
            Self::ChecksumMismatch => "checksum_mismatch",
            Self::HttpStatus => "http_status",
            Self::Unclassified => "unclassified",
        }
    }

    /// Whether the center failed, as opposed to not having the product.
    #[must_use]
    pub const fn is_failure(self) -> bool {
        match self {
            Self::ChecksumMismatch | Self::HttpStatus | Self::Unclassified => true,
            Self::NoCandidate
            | Self::CatalogUnavailable
            | Self::OfflineCacheMiss
            | Self::ProductNotPublished => false,
        }
    }
}
