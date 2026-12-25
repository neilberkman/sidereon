//! Newest issue that several centers have in common.

use core::fmt;

use crate::data::{
    center_catalog, ultra_issue_candidates, AnalysisCenter, DataCatalogError, ProductDateTime,
    UltraIssue,
};

/// How many of the centers must have an issue for it to be selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CommonIssueRequirement {
    /// Every center with issues that has not failed.
    All,
    /// At least this many centers with issues.
    AtLeast(usize),
}

/// Result of asking one center for one issue.
///
/// With [`candidate_walk_step`](super::candidate_walk_step) over the sources of
/// the center, [`CandidateWalkStep::Exhausted`](super::CandidateWalkStep::Exhausted)
/// is [`Absent`](Self::Absent), also if a source failed, and
/// [`CandidateWalkStep::Stopped`](super::CandidateWalkStep::Stopped) is
/// [`Failed`](Self::Failed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CenterIssueOutcome {
    /// The center has the issue.
    Available,
    /// The center does not have the issue.
    Absent,
    /// Asking failed. The center leaves the plan for every issue.
    Failed,
}

/// Next step of a [`CommonIssuePlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CommonIssueStep {
    /// Ask this center for this issue and record the outcome.
    Probe {
        /// Center to ask.
        center: AnalysisCenter,
        /// Issue to ask for.
        issue: UltraIssue,
    },
    /// The issue meets the requirement. Every remaining center that catalogs
    /// it has been asked.
    Selected {
        /// Selected issue.
        issue: UltraIssue,
        /// Centers that have it, in the order given to the plan.
        available: Vec<AnalysisCenter>,
    },
    /// No issue can meet the requirement.
    Exhausted,
}

/// Refusal of a common-issue plan or of a recorded outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CommonIssueError {
    /// None of the centers publishes separate issues.
    NoIssueCenters,
    /// The stated number is zero or above the number of centers with issues.
    InvalidRequirement,
    /// The outcome does not answer the current [`CommonIssueStep::Probe`].
    UnexpectedOutcome,
    /// The catalog refused the target time.
    Catalog(DataCatalogError),
}

impl fmt::Display for CommonIssueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoIssueCenters => write!(f, "no center in the list publishes separate issues"),
            Self::InvalidRequirement => write!(
                f,
                "the required number of centers must be between one and the number of centers with issues"
            ),
            Self::UnexpectedOutcome => {
                write!(f, "the outcome does not belong to the current issue probe")
            }
            Self::Catalog(source) => write!(f, "issue candidates are not available: {source}"),
        }
    }
}

impl std::error::Error for CommonIssueError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Catalog(source) => Some(source),
            _ => None,
        }
    }
}

impl From<DataCatalogError> for CommonIssueError {
    fn from(source: DataCatalogError) -> Self {
        Self::Catalog(source)
    }
}

#[derive(Debug, Clone)]
struct PlanCenter {
    center: AnalysisCenter,
    failed: bool,
    /// Cataloged issues with the recorded availability, `None` before asking.
    issues: Vec<(UltraIssue, Option<bool>)>,
}

/// Search for the newest issue that enough centers have.
///
/// Every center whose catalog entry lists issues takes part: the ultra-rapid
/// centers `igs_ult`, `cod_ult`, `esa_ult` and `gfz_ult`, and the near-real-time
/// center `wum_nrt` with its hourly issues.
///
/// The plan asks for nothing itself. [`step`](Self::step) names the next
/// center and issue, the caller fetches that product through its cache and
/// reports the outcome with [`record`](Self::record), until the step is
/// [`CommonIssueStep::Selected`] or [`CommonIssueStep::Exhausted`].
///
/// Issues are the cataloged ones of the target day and the day before, at or
/// before the target time, newest first. An issue that a center does not
/// catalog is absent there without being asked for. An issue is left as soon
/// as it can no longer meet the requirement. A center without the selected
/// issue is absent; it never contributes an older one.
///
/// A failed center leaves the plan. [`CommonIssueRequirement::All`] then means
/// all remaining centers, so a newer issue that only the failed center lacked
/// is selected.
///
/// Centers without separate issues, such as final product lines, are not part
/// of the plan and do not count. A repeated center counts once.
///
/// Limits: `cod_ult` catalogs only issue `0000`. As long as `cod_ult` is in the
/// plan, `All` can only select a `0000` issue. The same issue does not mean the
/// same sampling: today the default is 15 minutes for IGS and 5 minutes for the
/// other centers.
#[derive(Debug, Clone)]
pub struct CommonIssuePlan {
    requirement: CommonIssueRequirement,
    centers: Vec<PlanCenter>,
    /// Every cataloged issue of any center, newest first.
    issues: Vec<UltraIssue>,
}

impl CommonIssuePlan {
    /// Plan the search for a target time.
    ///
    /// A center whose series starts after the target day catalogs no issue; it
    /// counts for the requirement and is absent for every issue.
    pub fn new(
        centers: &[AnalysisCenter],
        target: ProductDateTime,
        requirement: CommonIssueRequirement,
    ) -> Result<Self, CommonIssueError> {
        let mut planned: Vec<PlanCenter> = Vec::new();
        for &center in centers {
            let has_issues = center_catalog(center).is_some_and(|entry| !entry.issues.is_empty());
            if !has_issues || planned.iter().any(|known| known.center == center) {
                continue;
            }
            let candidates = match ultra_issue_candidates(center, target) {
                Ok(candidates) => candidates,
                Err(DataCatalogError::UnsupportedProductEra { .. }) => Vec::new(),
                Err(error) => return Err(error.into()),
            };
            planned.push(PlanCenter {
                center,
                failed: false,
                issues: candidates.into_iter().map(|issue| (issue, None)).collect(),
            });
        }
        if planned.is_empty() {
            return Err(CommonIssueError::NoIssueCenters);
        }
        if let CommonIssueRequirement::AtLeast(count) = requirement {
            if count == 0 || count > planned.len() {
                return Err(CommonIssueError::InvalidRequirement);
            }
        }

        let mut issues: Vec<UltraIssue> = planned
            .iter()
            .flat_map(|center| center.issues.iter().map(|(issue, _)| issue.clone()))
            .collect();
        // `HHMM` text of equal length sorts as time.
        issues.sort_by(|a, b| (b.date, &b.issue).cmp(&(a.date, &a.issue)));
        issues.dedup();
        Ok(Self {
            requirement,
            centers: planned,
            issues,
        })
    }

    /// The next step for the outcomes recorded so far.
    #[must_use]
    pub fn step(&self) -> CommonIssueStep {
        let remaining = || self.centers.iter().filter(|center| !center.failed);
        let required = match self.requirement {
            CommonIssueRequirement::All => remaining().count().max(1),
            CommonIssueRequirement::AtLeast(count) => count,
        };
        for issue in &self.issues {
            let mut available = Vec::new();
            let mut unasked = Vec::new();
            for center in remaining() {
                match center.issues.iter().find(|(known, _)| known == issue) {
                    Some((_, Some(true))) => available.push(center.center),
                    Some((_, None)) => unasked.push(center.center),
                    Some((_, Some(false))) | None => {}
                }
            }
            if available.len() + unasked.len() < required {
                continue;
            }
            return match unasked.first() {
                Some(&center) => CommonIssueStep::Probe {
                    center,
                    issue: issue.clone(),
                },
                None => CommonIssueStep::Selected {
                    issue: issue.clone(),
                    available,
                },
            };
        }
        CommonIssueStep::Exhausted
    }

    /// Record the outcome of the current [`CommonIssueStep::Probe`].
    ///
    /// Any other center or issue, and any outcome after the search has ended,
    /// is [`CommonIssueError::UnexpectedOutcome`] and changes nothing.
    pub fn record(
        &mut self,
        center: AnalysisCenter,
        issue: &UltraIssue,
        outcome: CenterIssueOutcome,
    ) -> Result<(), CommonIssueError> {
        let current = CommonIssueStep::Probe {
            center,
            issue: issue.clone(),
        };
        if self.step() != current {
            return Err(CommonIssueError::UnexpectedOutcome);
        }
        let planned = self
            .centers
            .iter_mut()
            .find(|known| known.center == center)
            .ok_or(CommonIssueError::UnexpectedOutcome)?;
        let available = match outcome {
            CenterIssueOutcome::Available => true,
            CenterIssueOutcome::Absent => false,
            CenterIssueOutcome::Failed => {
                planned.failed = true;
                return Ok(());
            }
        };
        let slot = planned
            .issues
            .iter_mut()
            .find(|(known, _)| known == issue)
            .ok_or(CommonIssueError::UnexpectedOutcome)?;
        slot.1 = Some(available);
        Ok(())
    }
}
