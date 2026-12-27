//! Sans-IO decisions for fetching GNSS products.
//!
//! This module sends no request and reads no file. It decides which address a
//! request or a redirect may go to, how an ordered source list ends, how a
//! center that cannot be used is described, and which issue several
//! centers have in common. The caller owns transport, credentials and
//! cache, and asks these functions at each step.
//!
//! - [`product_request_target`] and [`resolve_product_redirect`] check every
//!   address before it is requested. They never return an `http` URL.
//! - [`is_retryable_product_status`] and the `DEFAULT_` constants define how
//!   often, after which wait and for how long an address is tried.
//! - [`catalog_source_action`] and [`summarize_catalog_sources`] define the
//!   fallback over an ordered source list for one exact product.
//! - [`candidate_walk_step`] defines a walk over several candidates, newest
//!   first, when a source does not have one or fails.
//! - [`AcquisitionFailureKind`] and [`TransportFailureKind`] name every failure
//!   as fetch reports do, and [`AcquisitionFailure::outcome`] says how it counts
//!   for the next source and the next candidate.
//! - [`CenterFailurePolicy`] and [`CenterAbsenceReason`] describe centers that
//!   contribute nothing to a combined product.
//! - [`CommonIssuePlan`] finds the newest issue that all, or a stated number
//!   of, the centers with listed issues have: the ultra-rapid ones and
//!   `wum_nrt`.

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

mod centers;
mod failures;
mod issues;
mod redirect;
mod retry;
mod sources;
mod walk;

pub use centers::{CenterAbsenceReason, CenterFailurePolicy};
pub use failures::{AcquisitionFailure, AcquisitionFailureKind, TransportFailureKind};
pub use issues::{
    CenterIssueOutcome, CommonIssueError, CommonIssuePlan, CommonIssueRequirement, CommonIssueStep,
};
pub use redirect::{
    product_request_target, resolve_product_redirect, ProductCredentialScope,
    ProductRequestRefusal, ProductRequestTarget, MAX_PRODUCT_REDIRECTS,
};
pub use retry::{
    is_retryable_product_status, DEFAULT_EXACT_CACHE_LOCK_TIMEOUT,
    DEFAULT_PRODUCT_REQUEST_ATTEMPTS, DEFAULT_PRODUCT_RETRY_WAIT, DEFAULT_PRODUCT_STALL_TIMEOUT,
    DEFAULT_PRODUCT_TOTAL_TIMEOUT, MAX_PRODUCT_REQUEST_ATTEMPTS,
};
pub use sources::{
    catalog_source_action, summarize_catalog_sources, ProductSourceAction, ProductSourceOutcome,
    ProductSourceSummary,
};
pub use walk::{candidate_walk_step, CandidateAttempt, CandidateWalkError, CandidateWalkStep};
