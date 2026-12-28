//! Event searches over a time window.
//!
//! # The search window
//!
//! One rule holds for every function of this crate that searches or samples a
//! window given by its start and its end (passes, rise and set, transits,
//! almanac events, eclipse seasons, close approaches, visibility and DOP series,
//! ephemeris samples and comparisons):
//!
//! - An end before the start is an error, never an empty result.
//! - Equal ends are a valid window of one instant. A search for events finds
//!   none in it, a sampled series has one sample, and a search for spans, such
//!   as [`eclipse_seasons`](crate::astro::events::season::eclipse_seasons), gives
//!   the span under way at that instant with equal ends.
//!
//! Where a length is part of the task, as for the fit window of a reduced orbit,
//! equal ends are an error too, and the function says so.

pub(crate) mod discrete;
pub mod eclipse;
pub mod root;
pub mod season;
pub mod r#trait;

pub(crate) use r#trait::check_window_order;
pub use r#trait::{
    CrossingDirection, CrossingEvent, DiscreteEventPredicate, EventFinder, EventFinderError,
    ExtremumEvent, ExtremumKind, ScalarEventPredicate, StateChangeEvent,
};

#[derive(Debug, Clone)]
/// Event record stored in [`crate::astro::propagator::PropagationResult::events`].
///
/// The built-in RK4 and DP54 integrators currently return an empty event vector,
/// so no built-in propagation path constructs this record.
pub struct DetectedEvent {
    /// No built-in propagation path currently populates this field: RK4 and
    /// DP54 return an empty [`crate::astro::propagator::PropagationResult::events`]
    /// vector.
    pub epoch_tdb_seconds: f64,
    /// No built-in propagation path currently populates this field: RK4 and
    /// DP54 return an empty [`crate::astro::propagator::PropagationResult::events`]
    /// vector.
    pub name: String,
    // Additional fields as needed
}
