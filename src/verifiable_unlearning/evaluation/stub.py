"""Evidence-shaped evaluation stub that never fabricates research metrics."""

from dataclasses import dataclass

from verifiable_unlearning.domain.enums import VerificationLevel


@dataclass(frozen=True, slots=True)
class StubEvaluationResult:
    level: VerificationLevel
    passed_for_demo: bool
    is_stub: bool = True


class StubEvaluator:
    """Exercise the review pipeline while clearly marking results as synthetic."""

    def evaluate(self, *, has_reference: bool) -> StubEvaluationResult:
        return StubEvaluationResult(
            level=VerificationLevel.FULL if has_reference else VerificationLevel.PARTIAL,
            passed_for_demo=True,
        )

