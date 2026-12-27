//! Fallback over the ordered source list of a catalog fetch.

/// How the attempt at one source of a catalog fetch ended without a product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProductSourceOutcome {
    /// The source does not have the product (yet).
    NotPublished,
    /// The cache does not hold the product and network access was not allowed.
    OfflineMiss,
    /// The source has withdrawn the product or its location for good.
    Retired,
    /// The catalog has no location for the product at this source.
    NotCarried,
    /// The source could not be used now: timeout, connection failure, or HTTP
    /// status 408, 429 or 5xx.
    Unavailable,
    /// The attempt must not be covered up by another source: wrong checksum or
    /// content, refused redirect, an HTTP status that no other outcome names, or
    /// any other failure that is not one of the archive's availability.
    Rejected,
    /// The login at the source failed, see
    /// [`AcquisitionFailure::outcome`](super::AcquisitionFailure::outcome).
    LoginFailed,
    /// The caller's own cache cannot be read, locked or written, see
    /// [`AcquisitionFailureKind::is_own_host`](super::AcquisitionFailureKind::is_own_host).
    /// It says nothing about the source.
    CacheFailed,
}

impl ProductSourceOutcome {
    /// Every outcome.
    pub const ALL: &'static [Self] = &[
        Self::NotPublished,
        Self::OfflineMiss,
        Self::Retired,
        Self::NotCarried,
        Self::Unavailable,
        Self::Rejected,
        Self::LoginFailed,
        Self::CacheFailed,
    ];

    /// Stable name used in fetch reports.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::NotPublished => "not_published",
            Self::OfflineMiss => "offline_miss",
            Self::Retired => "retired",
            Self::NotCarried => "not_carried",
            Self::Unavailable => "unavailable",
            Self::Rejected => "rejected",
            Self::LoginFailed => "login_failed",
            Self::CacheFailed => "cache_failed",
        }
    }

    /// The outcome with exactly this [`code`](Self::code).
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|outcome| outcome.code() == code)
    }
}

/// What a catalog fetch does after a source gave no product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProductSourceAction {
    /// Ask the next source of the list.
    Continue,
    /// End the fetch with the error of this source.
    Stop,
}

/// Result of a catalog fetch in which no source gave the product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProductSourceSummary {
    /// The product is not there; no source failed.
    Absent,
    /// The fetch failed with the error of one attempt.
    Failed {
        /// Zero-based position of that attempt.
        attempt: usize,
    },
}

/// Decide whether a catalog fetch asks its next source.
///
/// Only [`ProductSourceOutcome::Rejected`], [`ProductSourceOutcome::LoginFailed`]
/// and [`ProductSourceOutcome::CacheFailed`] stop the list. This is the rule for
/// one exact product; [`candidate_walk_step`](super::candidate_walk_step) has the
/// one for a walk over several candidates, in which a failed login does not, and a
/// rejected attempt only if no earlier source answered that it does not have the
/// candidate, or, without network access and with no failure before, the cache
/// lacks it for an earlier source.
#[must_use]
pub const fn catalog_source_action(outcome: ProductSourceOutcome) -> ProductSourceAction {
    match outcome {
        ProductSourceOutcome::Rejected
        | ProductSourceOutcome::LoginFailed
        | ProductSourceOutcome::CacheFailed => ProductSourceAction::Stop,
        ProductSourceOutcome::NotPublished
        | ProductSourceOutcome::OfflineMiss
        | ProductSourceOutcome::Retired
        | ProductSourceOutcome::NotCarried
        | ProductSourceOutcome::Unavailable => ProductSourceAction::Continue,
    }
}

/// Summarize the attempts of a catalog fetch that ended without a product.
///
/// The first attempt that stops the list decides, else the first unavailable
/// one, else the first retired one. Without any of these the product is absent
/// if at least one source that carries it was asked. If no source carries it, the
/// first attempt is the failure. An empty list gives `None`.
#[must_use]
pub fn summarize_catalog_sources(
    outcomes: &[ProductSourceOutcome],
) -> Option<ProductSourceSummary> {
    if outcomes.is_empty() {
        return None;
    }
    let first = |kind| outcomes.iter().position(|outcome| *outcome == kind);
    let deciding = outcomes
        .iter()
        .position(|outcome| catalog_source_action(*outcome) == ProductSourceAction::Stop)
        .or_else(|| first(ProductSourceOutcome::Unavailable))
        .or_else(|| first(ProductSourceOutcome::Retired));
    if let Some(attempt) = deciding {
        return Some(ProductSourceSummary::Failed { attempt });
    }
    let asked = outcomes.iter().any(|outcome| {
        matches!(
            outcome,
            ProductSourceOutcome::NotPublished | ProductSourceOutcome::OfflineMiss
        )
    });
    Some(if asked {
        ProductSourceSummary::Absent
    } else {
        ProductSourceSummary::Failed { attempt: 0 }
    })
}
