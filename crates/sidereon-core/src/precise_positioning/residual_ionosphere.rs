//! The condition on the residual ionosphere states of a static float solve.
//!
//! A residual ionosphere state holds for a whole ambiguity arc. It adds to the code and
//! is subtracted from the phase, so that a shift `s` of the receiver clocks, `-s` of the
//! ionosphere states and `-2 s` of the ambiguities leaves every observation unchanged.
//! Each group of arcs connected by common epochs has one such shift. The solve removes it
//! with the condition that the states of the group sum to zero. The condition acts along
//! the shift alone: the position, the troposphere states and the residuals are the ones
//! of every other condition that removes it.

use std::collections::BTreeMap;

use crate::ambiguity::AmbiguityId;

use super::normal::{clock_eliminated_normal_equations, PppNormalLayout, Row};
use super::{FixedSolveError, FloatEpoch, FloatSolveError, FloatState};

/// Smallest share of its own weight that a parameter keeps after the parameters before
/// it are eliminated. Rounding leaves about 1e-14 where the observations do not determine
/// a parameter; two epochs of four satellites one second apart leave about 1e-9.
const MIN_RELATIVE_PIVOT: f64 = 1.0e-12;

/// The arcs of each group connected by common epochs, as indices into `ambiguity_ids`,
/// which is sorted.
pub(super) fn connected_arcs(
    epochs: &[FloatEpoch],
    ambiguity_ids: &[AmbiguityId],
) -> Vec<Vec<usize>> {
    let index = ambiguity_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (id.as_str(), index))
        .collect::<BTreeMap<_, _>>();
    // The first arc of its group for every arc, joined over the epochs.
    let mut first = (0..ambiguity_ids.len()).collect::<Vec<_>>();
    fn root(first: &mut [usize], mut arc: usize) -> usize {
        while first[arc] != arc {
            first[arc] = first[first[arc]];
            arc = first[arc];
        }
        arc
    }
    for epoch in epochs {
        let mut previous: Option<usize> = None;
        for obs in &epoch.observations {
            let Some(&arc) = index.get(obs.ambiguity_id.as_str()) else {
                continue;
            };
            let arc = root(&mut first, arc);
            if let Some(other) = previous {
                let other = root(&mut first, other);
                first[arc.max(other)] = arc.min(other);
            }
            previous = Some(arc);
        }
    }
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for arc in 0..ambiguity_ids.len() {
        groups.entry(root(&mut first, arc)).or_default().push(arc);
    }
    groups.into_values().collect()
}

/// The least number of observations with which `n_static` parameters, the position and the
/// troposphere, can be solved beside the states of the arcs in `epochs`.
///
/// The code of an arc and its phase each have a constant of their own, so that code minus
/// phase says nothing about the position. What remains is one range per observation, less
/// one constant per arc and one clock per epoch, of which one per group is not
/// independent.
pub(super) fn required_observations(epochs: &[FloatEpoch], n_static: usize) -> usize {
    let ids = arc_ids(epochs);
    let groups = connected_arcs(epochs, &ids).len();
    let solved_epochs = epochs.iter().filter(|e| !e.observations.is_empty()).count();
    n_static + ids.len() + solved_epochs - groups
}

fn arc_ids(epochs: &[FloatEpoch]) -> Vec<AmbiguityId> {
    epochs
        .iter()
        .flat_map(|epoch| &epoch.observations)
        .map(|obs| obs.ambiguity_id.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .map(AmbiguityId::new)
        .collect()
}

/// Append the condition of every group to the observation `rows`, or refuse an arc whose
/// observations do not determine the other parameters.
pub(super) fn append_conditions(
    rows: &mut Vec<Row>,
    layout: PppNormalLayout,
    epochs: &[FloatEpoch],
    ambiguity_ids: &[AmbiguityId],
    state: &FloatState,
) -> Result<(), FloatSolveError> {
    let groups = connected_arcs(epochs, ambiguity_ids);
    let observations = epochs.iter().map(|e| e.observations.len()).sum::<usize>();
    if observations < required_observations(epochs, layout.static_dim())
        || !determines_the_position(rows, layout, &groups)?
    {
        return Err(FloatSolveError::SingularGeometry);
    }
    let start = layout.ionosphere_start();
    let conditions = groups
        .iter()
        .map(|arcs| {
            let sum = arcs
                .iter()
                .filter_map(|&arc| state.residual_ionosphere_m.get(ambiguity_ids[arc].as_str()))
                .sum::<f64>();
            condition(rows, layout.full_dim(), start, arcs, -sum)
        })
        .collect::<Vec<_>>();
    rows.extend(conditions);
    Ok(())
}

/// The row `sum of the columns start + arc = y`, with the mean weight of the rows of an
/// arc, so that the normal matrix stays as well conditioned as without it. The solution
/// does not depend on the weight, because the row can always be met exactly.
fn condition(rows: &[Row], dim: usize, start: usize, arcs: &[usize], y: f64) -> Row {
    let total = rows
        .iter()
        .filter(|row| arcs.iter().any(|&arc| row.h[start + arc] != 0.0))
        .map(|row| row.weight * row.weight)
        .sum::<f64>();
    let mut h = vec![0.0; dim];
    for &arc in arcs {
        h[start + arc] = 1.0;
    }
    Row {
        h,
        y,
        weight: total.sqrt() / arcs.len() as f64,
    }
}

/// Whether the phase rows determine the position and the troposphere beside one constant
/// per arc and one clock per epoch. The code rows have the same columns, scaled by one
/// factor per arc, and can add nothing.
fn determines_the_position(
    rows: &[Row],
    layout: PppNormalLayout,
    groups: &[Vec<usize>],
) -> Result<bool, FloatSolveError> {
    let phase_layout = layout.without_ionosphere();
    let (ionosphere, ambiguities) = (layout.ionosphere_start(), layout.ambiguity_start());
    let mut phase = rows
        .iter()
        .filter(|row| row.h[ambiguities..].iter().any(|value| *value != 0.0))
        .map(|row| Row {
            h: [&row.h[..ionosphere], &row.h[ambiguities..]].concat(),
            ..row.clone()
        })
        .collect::<Vec<_>>();
    let conditions = groups
        .iter()
        .map(|arcs| condition(&phase, phase_layout.full_dim(), ionosphere, arcs, 0.0))
        .collect::<Vec<_>>();
    phase.extend(conditions);
    let (mut normal, _) = clock_eliminated_normal_equations(&phase, phase_layout)?;
    // The weight of each parameter before anything is eliminated.
    let n = normal.len();
    let mut own = vec![0.0; n];
    for row in &phase {
        for (full, value) in row.h.iter().enumerate() {
            if let Some(reduced) = phase_layout.reduced_index(full) {
                let weighted = value * row.weight;
                own[reduced] += weighted * weighted;
            }
        }
    }
    // Eliminate the arcs first and the position last, so that a direction the geometry
    // leaves open shows in the last pivots.
    for k in (0..n).rev() {
        let pivot = normal[k][k];
        if pivot.is_nan() || pivot <= MIN_RELATIVE_PIVOT * own[k] {
            return Ok(false);
        }
        let row = normal[k].clone();
        for (i, target) in normal.iter_mut().enumerate().take(k) {
            let factor = row[i] / pivot;
            for (cell, value) in target.iter_mut().zip(&row).take(i + 1) {
                *cell -= factor * value;
            }
        }
    }
    Ok(true)
}

/// Refuse a fixed solve that estimates the states (`estimates`), or that starts from a float
/// solution which did (`float_has_states`).
pub(super) fn refuse_in_fixed_solve(
    estimates: bool,
    float_has_states: bool,
) -> Result<(), FixedSolveError> {
    let field = match (estimates, float_has_states) {
        (true, _) => "estimate_residual_ionosphere",
        (false, true) => "ppp float_solution residual_ionosphere_m",
        (false, false) => return Ok(()),
    };
    Err(FixedSolveError::Float(FloatSolveError::InvalidInput {
        field,
        reason: "not available in a fixed solve: the observations do not separate a common \
                 shift of the ambiguities from the residual ionosphere, so that they are \
                 not integers",
    }))
}

#[cfg(test)]
mod tests;
