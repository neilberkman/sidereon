//! Walk over the candidates of a product, newest first.

use core::fmt;

use super::ProductSourceOutcome;

/// One attempt of a walk, made with [`failed`](Self::failed) or
/// [`delivered`](Self::delivered).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct CandidateAttempt {
    /// Zero-based position of the candidate, newest first.
    pub candidate: usize,
    /// Zero-based position of the source in the list of the caller.
    pub source: usize,
    /// How the attempt ended, or `None` if the source gave the product.
    pub outcome: Option<ProductSourceOutcome>,
}

impl CandidateAttempt {
    /// An attempt without a product.
    #[must_use]
    pub const fn failed(candidate: usize, source: usize, outcome: ProductSourceOutcome) -> Self {
        Self {
            candidate,
            source,
            outcome: Some(outcome),
        }
    }

    /// An attempt that gave the product.
    #[must_use]
    pub const fn delivered(candidate: usize, source: usize) -> Self {
        Self {
            candidate,
            source,
            outcome: None,
        }
    }
}

/// What a walk over candidates does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CandidateWalkStep {
    /// Ask this source for this candidate.
    Ask {
        /// Zero-based position of the candidate.
        candidate: usize,
        /// Zero-based position of the source.
        source: usize,
    },
    /// The walk ends with an attempt that is the result: a rejected one or a
    /// failure of the cache that ends it at once, else the first failure, else the
    /// first attempt for a candidate that no source carries.
    Stopped {
        /// Zero-based position of that attempt.
        attempt: usize,
    },
    /// There is no further candidate. This speaks of the candidates that were not
    /// delivered.
    Exhausted {
        /// Zero-based position of the first failed attempt, `None` if no source
        /// failed. In a walk without a delivery it is the result, and `None`
        /// says that the product is absent.
        failure: Option<usize>,
    },
}

/// Refusal of the attempts given to [`candidate_walk_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CandidateWalkError {
    /// The list of sources is empty.
    NoSources,
    /// The attempt at this position is not the one the walk asked for.
    UnexpectedAttempt {
        /// Zero-based position of that attempt.
        attempt: usize,
    },
}

impl fmt::Display for CandidateWalkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSources => f.write_str("the source list is empty"),
            Self::UnexpectedAttempt { attempt } => {
                write!(f, "attempt {attempt} is not the one the walk asked for")
            }
        }
    }
}

impl std::error::Error for CandidateWalkError {}

/// The next step of a walk over candidates, such as the issues of an
/// ultra-rapid center from the newest to the oldest.
///
/// The caller repeats two actions: get the step, and for
/// [`CandidateWalkStep::Ask`] ask that source and add the outcome to
/// `attempts`. A walk ends with the first product: the caller has it and does
/// not call this function again. Without a product it ends with another step.
///
/// The rule:
///
/// - The sources are asked for a candidate in their order. If an archive answers
///   that it does not have the candidate and no source gives it, the walk goes on
///   to the next candidate, also if another source failed. An older product is
///   then returned, and the failure stands in the attempts of the report.
/// - A source that failed with its login or was unavailable (timeout, no
///   connection, HTTP status 408, 429 or 5xx) is not asked again in the walk of
///   this center. The walk of another center asks it again. No entry says so for
///   the later candidates. For them the source counts as failed.
/// - If no archive answers that it does not have the candidate, the walk ends.
///   This includes the failure of an only source and a candidate that no source
///   carries. Without network access the walk goes on if the cache lacks the
///   candidate and no source failed.
/// - An answer that must not be covered up is a wrong checksum or content, a
///   refused redirect, a final refusal of an FTP server, or any other HTTP status
///   except 410. No further source is asked for that candidate. If an earlier
///   source answered that it does not have the candidate, the walk goes on to the
///   next one and asks this source again there. Without network access it also
///   does if the cache lacks the candidate for an earlier source and none before
///   failed. Otherwise the walk ends at once, with this failure as its result.
/// - A cache that cannot be read or written always ends the walk at once and is
///   its result.
/// - Otherwise, if no candidate gives a product, the result is the first failure.
///   The product is absent only if no source failed.
///
/// So a further source at the end of the list does not end a walk that goes on
/// without it, unless the cache cannot be used.
///
/// A fetch of one exact product does not walk, see
/// [`catalog_source_action`](super::catalog_source_action).
///
/// Only the search for a common issue goes on after a product. There a
/// [`CommonIssuePlan`](super::CommonIssuePlan) names one issue after the other,
/// and `candidates` grows with each. The attempts of the earlier issues of the
/// center stay in the list, and an issue that a source gave ends with
/// [`CandidateAttempt::delivered`]. With such an entry
/// [`CandidateWalkStep::Exhausted`] says nothing about a missing product, only
/// that the plan has to name the next issue.
///
/// ```
/// use sidereon_core::acquisition::{
///     candidate_walk_step, CandidateAttempt, CandidateWalkStep, ProductSourceOutcome,
/// };
///
/// // The first source does not have the newest candidate and the login at the
/// // second fails: go on with the older candidate, at the first source only.
/// let mut attempts = vec![
///     CandidateAttempt::failed(0, 0, ProductSourceOutcome::NotPublished),
///     CandidateAttempt::failed(0, 1, ProductSourceOutcome::LoginFailed),
/// ];
/// let ask = |candidate, source| Ok(CandidateWalkStep::Ask { candidate, source });
/// assert_eq!(candidate_walk_step(3, 2, &attempts), ask(1, 0));
/// attempts.push(CandidateAttempt::failed(1, 0, ProductSourceOutcome::NotPublished));
/// assert_eq!(candidate_walk_step(3, 2, &attempts), ask(2, 0));
///
/// // A wrong file at the second source is about one candidate: both sources are
/// // asked for the older one.
/// attempts[1].outcome = Some(ProductSourceOutcome::Rejected);
/// attempts.truncate(2);
/// assert_eq!(candidate_walk_step(3, 2, &attempts), ask(1, 0));
/// attempts.push(CandidateAttempt::failed(1, 0, ProductSourceOutcome::NotPublished));
/// assert_eq!(candidate_walk_step(3, 2, &attempts), ask(1, 1));
/// ```
pub fn candidate_walk_step(
    candidates: usize,
    sources: usize,
    attempts: &[CandidateAttempt],
) -> Result<CandidateWalkStep, CandidateWalkError> {
    use ProductSourceOutcome as Outcome;
    if sources == 0 {
        return Err(CandidateWalkError::NoSources);
    }
    let mut given = attempts.iter().enumerate();
    // The sources that are not asked again.
    let mut left: Vec<usize> = Vec::new();
    let mut first_failure = None;
    'candidates: for candidate in 0..candidates {
        let mut first_attempt = None;
        let mut not_there = false;
        let mut offline_miss = false;
        let mut failed = false;
        for source in 0..sources {
            if left.contains(&source) {
                failed = true;
                continue;
            }
            let Some((position, attempt)) = given.next() else {
                return Ok(CandidateWalkStep::Ask { candidate, source });
            };
            if (attempt.candidate, attempt.source) != (candidate, source) {
                return Err(CandidateWalkError::UnexpectedAttempt { attempt: position });
            }
            first_attempt.get_or_insert(position);
            let Some(outcome) = attempt.outcome else {
                continue 'candidates;
            };
            match outcome {
                Outcome::NotPublished => not_there = true,
                Outcome::OfflineMiss => offline_miss = true,
                Outcome::NotCarried => {}
                Outcome::Retired => {
                    failed = true;
                    first_failure.get_or_insert(position);
                }
                Outcome::Unavailable | Outcome::LoginFailed => {
                    failed = true;
                    first_failure.get_or_insert(position);
                    left.push(source);
                }
                Outcome::Rejected if not_there || (offline_miss && !failed) => {
                    first_failure.get_or_insert(position);
                    continue 'candidates;
                }
                Outcome::Rejected | Outcome::CacheFailed => {
                    return end(
                        given.next(),
                        CandidateWalkStep::Stopped { attempt: position },
                    );
                }
            }
        }
        if !not_there && (failed || !offline_miss) {
            let attempt = first_failure.or(first_attempt).unwrap_or_default();
            return end(given.next(), CandidateWalkStep::Stopped { attempt });
        }
    }
    let failure = first_failure;
    end(given.next(), CandidateWalkStep::Exhausted { failure })
}

/// The last step, unless there is an attempt after it.
fn end(
    next: Option<(usize, &CandidateAttempt)>,
    step: CandidateWalkStep,
) -> Result<CandidateWalkStep, CandidateWalkError> {
    match next {
        Some((attempt, _)) => Err(CandidateWalkError::UnexpectedAttempt { attempt }),
        None => Ok(step),
    }
}
