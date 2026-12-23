# Window-scoped SP3 continuity

`check_continuity`, `assess_continuity` and the optional continuity post-condition
on `merge` are product-wide reporters. They retain every defect.
`assess_continuity` also names every sample the residual check did not judge,
with the reason. All refuse options whose speed bound or residual tolerance is not a
finite number at least zero (`ContinuityOptionsError`), since no sample exceeds
a NaN or infinite bound. A bounded evaluator can ask those reports which findings
and which samples without a judgement can enter an interpolation neighbourhood
for a requested inclusive epoch window.

## Decision

`EpochWindow` is expressed in seconds since J2000 on the SP3 product's own time
scale. `StencilExtent::for_sp3` derives the reach from the position
interpolator's own selection rules applied to each satellite's actual nodes: the
farthest a selected node can sit from a served query is one window span plus one
nominal spacing. The window holds `NEVILLE_POINTS = 11` consecutive nodes and
slides inward at the edges of a contiguous run, a run tolerates consecutive gaps
up to the product's gap threshold factor times the nominal spacing
(`Sp3InterpolationOptions`, 1.5 by default; `Sp3::with_interpolation_options`
changes it, and the reach follows), and a query is served up to one nominal
spacing outside a run or across a coverage gap. The span is measured from the
nodes themselves rather than from the node count, because an irregular run can
span far more than eleven nominal spacings. The reported reach is the largest
value over the product's satellites, with a floor of eleven header intervals;
the header interval must be positive and finite. The bounds are measured from
the window bounds directly; snapping them to the header grid first let a
selected node fall outside the upper bound.

A defect influences the window when its recorded epoch or epoch pair intersects
the evaluation window expanded by that derived reach. The bounds are inclusive,
so a finding exactly at the outermost stencil node influences the verdict. The
existing `SingleSampleSeries` finding has no epoch. It therefore influences every
window conservatively because a query over an existing report cannot assign it a
location.

`ContinuityAssessment::verdict_for_window` and
`MergeContinuityReport::verdict_for_window` return `Accept` only when no recorded
defect and no sample that was not judged influences the expanded window.
Otherwise they return `Refuse`. A `Refuse` without an influencing defect means
that nothing was found and that not every sample was verified;
`untested_influencing` names those samples. `ContinuityReport::verdict_for_window`
does not know where they are, so it refuses every window when there are any. A merge
verdict also reports contributor-changing violations as splices. Both verdicts
retain the complete defect list, and merge verdicts retain the complete splice
list, so accepted findings outside the requested reach remain available for
logging and archive review. `MergeReport` preserves `None` when its continuity
post-condition was not requested.

## Contract boundary

The verdict answers whether a finding already recorded by the checker, or a sample
it could not judge, can affect an epoch in the requested window through the
nominal interpolation stencil. It does not rerun continuity checks, validate the
caller's actual evaluation epochs, or guarantee interpolation is possible across a
coverage gap. It does not alter merge output, continuity tolerances or
interpolation arithmetic.

The CLI form is:

```text
sidereon inspect PRODUCT.SP3 --window FROM THROUGH
```

`FROM` and `THROUGH` are product-scale J2000 seconds. The command prints the
product-wide continuity summary and the window decision with the derived reach. The
summary says `attested`, `defects`, or `not_judged` when nothing was found and not
every sample was judged. The decision counts `influencing_defects` and
`influencing_not_judged`.

## Validation fixture

The integration test uses the committed public CODE MGEX final product
`COD0MGXFIN_20201770000_01D_05M_ORB.SP3`, SHA-256
`54b70fa009a840ecf8cec25fbd4d749c9aaef7c95bdf463484e115f74d802215`,
from the repository's established IGS fixture set and the canonical CDDIS MGEX
week 2111 archive. The digest was verified with `shasum -a 256` on 2026-08-21.

No consecutive daily pair is committed. The seam test constructs only its
second day by advancing every epoch to the next civil day on its whole-day
boundary, advancing the line-2 day fields by the same day, serializing with
Sidereon's SP3 writer, and reparsing. Adding the day through the day *fraction*
instead can move an epoch onto an instant no epoch record states, which the
writer refuses. The test injects a structured seam finding into the merge
report. This derived day is test input for window selection, not an external
continuity oracle. The untouched real product remains the primary
continuity fixture and attests under the existing checker.
