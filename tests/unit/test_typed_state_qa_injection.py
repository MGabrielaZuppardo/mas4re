"""Fault-injection experiment: does the typed-state contract actually do
anything, or is Pydantic validation decorative?

Context: during the real experiment grid (n=625 x 3 models x 2 langs),
LLM outputs almost never violated the ClassificationOutput/BaselineOutput
schemas (temperature=0, well-behaved local models), so the reported
metrics contain no direct evidence that Pydantic validation ever fired.
This module injects the violation synthetically instead of waiting for a
model to produce it, and traces what each architecture does with it end
to end:

  * ClassificationAgent (typed pipeline, ADR-005): ClassificationOutput is
    a Pydantic model with confidence=Field(ge=0.0, le=1.0). A response
    that is syntactically valid JSON but semantically out-of-range
    (confidence=1.4) is rejected at construction time, caught by the
    agent's own except-block, and downgraded to a safe, low-confidence
    fallback that survives into the shared state.

  * TwoCallBaselineAgent (untyped ablation, agents/two_call_baseline.py):
    the intermediate result between the two LLM calls is a plain
    dataclass with no field constraints. The same out-of-range value is
    never rejected there -- it is only checked, unrecoverably, when the
    *very last* line of _process_single builds the shared BaselineOutput.
    Because nothing upstream anticipates that failure, it surfaces as an
    uncaught exception that drops the requirement from the batch with no
    failure record (see _run_batch's bare "except Exception: log and
    move on" in both agents/baseline.py and agents/two_call_baseline.py).

Net effect demonstrated below: typed state does not prevent the model
from emitting a malformed number, but it changes *where* and *how
gracefully* the pipeline degrades -- catch-and-flag near the source
(pipeline) vs. crash-and-lose-silently three stages downstream (ablation).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from agents.classifier import ClassificationAgent
from agents.two_call_baseline import TwoCallBaselineAgent
from domain.enums import MoSCoWPriority, RequirementType
from domain.models import BaselineOutput, ClassificationOutput, PipelineState, Requirement

_BAD_CONFIDENCE_JSON = (
    '{"requirement_type": "NF", "nfr_category": "SE", "confidence": 1.4,'
    ' "justification": "Requisito de seguranca."}'
)


def _mock_response(content: str) -> MagicMock:
    mock = MagicMock()
    mock.content = content
    return mock


@pytest.fixture
def classifier_agent():
    with patch("agents.classifier.build_llm"):
        return ClassificationAgent(model="ollama/qwen2.5:7b")


@pytest.fixture
def two_call_agent():
    with patch("agents.two_call_baseline.build_llm"):
        return TwoCallBaselineAgent(model="ollama/qwen2.5:7b")


@pytest.fixture
def sample_requirement():
    return Requirement(id="req-01", text="O sistema deve autenticar usuarios via OAuth2.")


class TestPydanticBoundaryFiresOnSemanticViolation:
    """Sanity check: the constraint is real, not just documentation.

    A confidence of 1.4 is syntactically fine (it is a JSON number) but
    violates the Field(ge=0.0, le=1.0) contract shared by every typed
    output model. This is the exact violation class the reviewer asked
    for evidence of ("forcamos confidence = 1.4")."""

    def test_classification_output_rejects_confidence_above_one(self):
        with pytest.raises(ValidationError):
            ClassificationOutput(
                requirement_id="req-01",
                requirement_type=RequirementType.NON_FUNCTIONAL,
                confidence=1.4,
                justification="x",
            )

    def test_baseline_output_rejects_confidence_above_one(self):
        with pytest.raises(ValidationError):
            BaselineOutput(
                requirement_id="req-01",
                requirement_type=RequirementType.NON_FUNCTIONAL,
                confidence=1.4,
                priority=MoSCoWPriority.COULD_HAVE,
                priority_score=0.5,
                priority_rank=1,
            )


class TestTypedPipelineCatchesAndDegradesGracefully:
    """ClassificationAgent: the violation is caught right at the LLM/state
    boundary and converted into a safe, low-confidence fallback -- the
    requirement is NOT dropped, and its confidence=0.0 will trip the
    <0.70 uncertainty routing in the next stage's prompt automatically."""

    def test_out_of_range_confidence_is_absorbed_into_safe_fallback(self, classifier_agent):
        output = classifier_agent._parse_response(_BAD_CONFIDENCE_JSON, "req-01")

        assert output.confidence == 0.0
        assert output.requirement_type == RequirementType.FUNCTIONAL
        assert "Parse falhou" in output.justification

    def test_requirement_survives_the_batch_despite_the_violation(
        self, classifier_agent, sample_requirement
    ):
        classifier_agent._llm.invoke = MagicMock(return_value=_mock_response(_BAD_CONFIDENCE_JSON))

        results = classifier_agent.classify_batch([sample_requirement])

        assert len(results) == 1
        assert results[0].confidence == 0.0


class TestUntypedAblationLetsTheViolationThrough:
    """TwoCallBaselineAgent: the intermediate dataclass performs no
    validation, so the same out-of-range value is stored untouched and
    forwarded to the second LLM call as if it were legitimate."""

    def test_intermediate_dataclass_stores_out_of_range_value_unchecked(self, two_call_agent):
        result = two_call_agent._parse_classification(_BAD_CONFIDENCE_JSON, "req-01")

        assert result.confidence == 1.4  # never clamped, never rejected


class TestUntypedAblationFailsLateAndSilently:
    """The violation is only caught three steps later, when _process_single
    assembles the shared (Pydantic) BaselineOutput -- and by then nothing
    in the call stack expects it, so it surfaces as a raw, uncaught
    ValidationError instead of a structured fallback."""

    def test_process_single_raises_uncaught_validation_error(
        self, two_call_agent, sample_requirement
    ):
        two_call_agent._llm.invoke = MagicMock(
            side_effect=[
                _mock_response(_BAD_CONFIDENCE_JSON),
                _mock_response(
                    '{"priority": "M", "priority_score": 0.9, "priority_rank": 1,'
                    ' "justification": "ok"}'
                ),
            ]
        )

        # call the undecorated body directly (bypasses tenacity's retry/
        # backoff wrapper, which would otherwise retry the same
        # deterministic failure 3x with up to 240s of sleep in between)
        with pytest.raises(ValidationError):
            two_call_agent._process_single.__wrapped__(two_call_agent, sample_requirement)

    def test_run_batch_drops_the_requirement_with_no_failure_record(
        self, two_call_agent, sample_requirement
    ):
        """Reproduces the ADR-003-documented anti-pattern end to end: the
        broad `except Exception: log and continue` in _run_batch means an
        invalid value that reaches BaselineOutput does not just fail to
        validate -- it erases the requirement from the run's output with
        no FailureRecord, no metric, nothing but a log line."""

        def _side_effect(req: Requirement) -> BaselineOutput:
            # exercises the real Pydantic constraint (not a mocked
            # exception) so the failure mode matches production exactly
            return BaselineOutput(
                requirement_id=req.id,
                requirement_type=RequirementType.NON_FUNCTIONAL,
                confidence=1.4,
                priority=MoSCoWPriority.COULD_HAVE,
                priority_score=0.5,
                priority_rank=1,
            )

        with patch.object(two_call_agent, "_process_single", side_effect=_side_effect):
            state = PipelineState(raw_requirements=[sample_requirement])
            result = two_call_agent.run(state)

        assert result.prioritized_requirements == []


class TestTraceLevelBlindSpot:
    """Documents a real observability gap surfaced by this experiment:
    even on the typed-pipeline path, `_call_and_trace`'s parsed_ok flag
    (evaluation/trace_writer.py) stays True for this violation, because
    ClassificationAgent._parse_response fully absorbs the ValidationError
    before _call_and_trace ever sees an exception. The DetectorChain in
    evaluation/failure_detectors.py (which has a dedicated SCHEMA_INVALID
    mode for exactly this case) is unit-tested in isolation but is never
    invoked from any agent or pipeline node -- so today, neither the
    trace file nor the failure taxonomy would show this event happened,
    even though the fallback logic above proves it did."""

    def test_parsed_ok_stays_true_even_though_pydantic_rejected_the_value(
        self, classifier_agent, sample_requirement
    ):
        from evaluation.trace_writer import TraceWriter

        trace = MagicMock(spec=TraceWriter)
        classifier_agent._trace = trace
        classifier_agent._llm.invoke = MagicMock(return_value=_mock_response(_BAD_CONFIDENCE_JSON))

        classifier_agent._call_and_trace("classify", sample_requirement)

        written_event = trace.write.call_args.args[0]
        assert written_event.parsed_ok is True
