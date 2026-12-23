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
    /// content, failed login, refused redirect, or failed cache write.
    Rejected,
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
/// Only [`ProductSourceOutcome::Rejected`] stops the list.
#[must_use]
pub const fn catalog_source_action(outcome: ProductSourceOutcome) -> ProductSourceAction {
    match outcome {
        ProductSourceOutcome::Rejected => ProductSourceAction::Stop,
        ProductSourceOutcome::NotPublished
        | ProductSourceOutcome::OfflineMiss
        | ProductSourceOutcome::Retired
        | ProductSourceOutcome::NotCarried
        | ProductSourceOutcome::Unavailable => ProductSourceAction::Continue,
    }
}

/// Summarize the attempts of a catalog fetch that ended without a product.
///
/// The first rejected attempt decides, else the first unavailable one, else
/// the first retired one. Without any of these the product is absent if at
/// least one source that carries it was asked. If no source carries it, the
/// first attempt is the failure. An empty list gives `None`.
#[must_use]
pub fn summarize_catalog_sources(
    outcomes: &[ProductSourceOutcome],
) -> Option<ProductSourceSummary> {
    if outcomes.is_empty() {
        return None;
    }
    let deciding = [
        ProductSourceOutcome::Rejected,
        ProductSourceOutcome::Unavailable,
        ProductSourceOutcome::Retired,
    ]
    .into_iter()
    .find_map(|kind| outcomes.iter().position(|outcome| *outcome == kind));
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
