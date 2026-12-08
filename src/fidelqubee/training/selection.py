"""The checkpoint selection rule, fixed before the experiment ran.

Two properties the obvious rule does not have.

**It is direction-balanced.** Maximizing the mean of the two directions'
chrF++ lets one direction gain three points while the other loses five and still
reports an improvement. The rule here admits a checkpoint only if *neither*
direction falls below its own pretrained development score by more than
:data:`REGRESSION_TOLERANCE`, and ranks the admissible ones by the lower of the
two scores.

**It never compares the two directions against each other.** chrF++ counts
character n-grams, so its scale depends on the reference language's character
statistics; Amharic and Afaan Oromoo references are in different scripts and
their chrF++ values are not on one scale. Every comparison here is
within-direction and against that direction's own pretrained baseline, measured
on the same development examples with the same decoding.

**The pretrained checkpoint is a candidate.** If no adapted checkpoint is
admissible, :func:`select` returns the pretrained model as the recommendation.
A round that produces no usable adapter has a result -- that result -- and the
rule is what makes it reportable rather than embarrassing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

REGRESSION_TOLERANCE = 0.5
"""chrF++ points either direction may lose and still be admissible.

Not zero: the development set is small, so a fraction of a point is noise. Set
to the same 0.5 Round 05's decoding selection used for its ``decisive`` flag,
for the same reason and from the same measurement.
"""

PRETRAINED = "pretrained"
"""The candidate name for the unadapted checkpoint."""


class SelectionError(ValueError):
    """A selection cannot be made from the recorded history."""


def _as_float(value: object) -> float:
    """A float from a JSON value, or 0.0 when the field is absent or null."""
    return float(value) if isinstance(value, int | float | str) else 0.0


@dataclass(frozen=True, slots=True)
class Candidate:
    """One checkpoint's development scores, per direction."""

    name: str
    step: int
    epoch: float
    chrf_plus: dict[str, float]

    @property
    def balanced(self) -> float:
        return min(self.chrf_plus.values())

    def describe(self) -> dict[str, object]:
        return {
            "candidate": self.name,
            "step": self.step,
            "epoch": round(self.epoch, 4),
            "development_chrf_plus": {k: round(v, 4) for k, v in self.chrf_plus.items()},
            "balanced_chrf_plus": round(self.balanced, 4),
        }


@dataclass(frozen=True, slots=True)
class Selection:
    """What was selected, why, and what every candidate scored."""

    selected: str
    reason: str
    tolerance: float
    baseline: Candidate
    candidates: tuple[Candidate, ...]
    admissible: tuple[str, ...]
    rejected: dict[str, str]

    @property
    def adapted_was_selected(self) -> bool:
        return self.selected != PRETRAINED

    def deltas(self) -> dict[str, dict[str, float]]:
        """Each candidate's within-direction change against the pretrained baseline."""
        return {
            candidate.name: {
                direction: round(score - self.baseline.chrf_plus[direction], 4)
                for direction, score in candidate.chrf_plus.items()
            }
            for candidate in self.candidates
        }

    def describe(self) -> dict[str, object]:
        return {
            "selected": self.selected,
            "selected_an_adapted_checkpoint": self.adapted_was_selected,
            "reason": self.reason,
            "rule": (
                "admissible when no direction falls more than "
                f"{self.tolerance} chrF++ below its own pretrained development score; "
                "ranked by the lower of the two directions"
            ),
            "regression_tolerance_chrf_plus": self.tolerance,
            "selection_data": "development only; no final-test score was consulted",
            "pretrained_baseline": self.baseline.describe(),
            "candidates": [candidate.describe() for candidate in self.candidates],
            "development_deltas_against_pretrained": self.deltas(),
            "admissible": list(self.admissible),
            "rejected": self.rejected,
        }


def candidate_from_evaluation(
    evaluation: Mapping[str, object], *, name: str | None = None
) -> Candidate:
    """Read one entry of a development history into a candidate.

    :raises SelectionError: if the entry has no chrF++ for a direction. A
        candidate missing one direction's score cannot be judged by a
        direction-balanced rule, and defaulting the missing one to zero or to
        the other direction's value would decide the comparison silently.
    """
    per_direction = evaluation.get("per_direction")
    if not isinstance(per_direction, dict) or not per_direction:
        raise SelectionError(f"evaluation at step {evaluation.get('step')} has no per_direction")
    scores: dict[str, float] = {}
    for direction, metrics in per_direction.items():
        if not isinstance(metrics, dict) or "chrF++" not in metrics:
            raise SelectionError(f"{direction} has no chrF++ at step {evaluation.get('step')}")
        scores[str(direction)] = float(metrics["chrF++"])
    recorded_step = evaluation.get("step", 0)
    step = int(recorded_step) if isinstance(recorded_step, int | float | str) else 0
    return Candidate(
        name=name or f"checkpoint-{step}",
        step=step,
        epoch=_as_float(evaluation.get("epoch", 0.0)),
        chrf_plus=scores,
    )


def select(
    baseline: Candidate,
    candidates: Sequence[Candidate],
    *,
    tolerance: float = REGRESSION_TOLERANCE,
) -> Selection:
    """Apply the rule. Returns the pretrained checkpoint when nothing qualifies.

    :raises SelectionError: if a candidate is scored on a different set of
        directions from the baseline. Comparing a two-direction candidate
        against a one-direction baseline would silently drop a direction from
        the balance.
    """
    if not candidates:
        return Selection(
            selected=PRETRAINED,
            reason="no adapted checkpoint was evaluated on development data",
            tolerance=tolerance,
            baseline=baseline,
            candidates=(),
            admissible=(),
            rejected={},
        )

    admissible: list[Candidate] = []
    rejected: dict[str, str] = {}
    for candidate in candidates:
        if set(candidate.chrf_plus) != set(baseline.chrf_plus):
            raise SelectionError(
                f"{candidate.name} scores {sorted(candidate.chrf_plus)} but the baseline "
                f"scores {sorted(baseline.chrf_plus)}"
            )
        regressions = {
            direction: round(score - baseline.chrf_plus[direction], 4)
            for direction, score in candidate.chrf_plus.items()
            if score < baseline.chrf_plus[direction] - tolerance
        }
        if regressions:
            detail = ", ".join(f"{k} {v:+}" for k, v in regressions.items())
            rejected[candidate.name] = f"regressed beyond tolerance in {detail}"
        else:
            admissible.append(candidate)

    if not admissible:
        return Selection(
            selected=PRETRAINED,
            reason=(
                "every adapted checkpoint regressed beyond tolerance in at least one "
                "direction; the pretrained checkpoint remains the recommended model"
            ),
            tolerance=tolerance,
            baseline=baseline,
            candidates=tuple(candidates),
            admissible=(),
            rejected=rejected,
        )

    best = max(admissible, key=lambda candidate: (candidate.balanced, -candidate.step))
    if best.balanced <= baseline.balanced:
        selected = PRETRAINED
        reason = (
            f"the best admissible checkpoint, {best.name}, does not exceed the pretrained "
            f"balanced development score ({best.balanced:.4f} against {baseline.balanced:.4f}); "
            "the pretrained checkpoint remains the recommended model"
        )
    else:
        selected = best.name
        reason = (
            f"{best.name} has the highest balanced development chrF++ "
            f"({best.balanced:.4f} against the pretrained {baseline.balanced:.4f}) with no "
            f"direction regressing beyond {tolerance}"
        )
    return Selection(
        selected=selected,
        reason=reason,
        tolerance=tolerance,
        baseline=baseline,
        candidates=tuple(candidates),
        admissible=tuple(candidate.name for candidate in admissible),
        rejected=rejected,
    )
