from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from agents.agentic.classifier import AgenticClassifier
from agents.agentic.prioritizer import AgenticPrioritizer
from agents.agentic.runtime import DEFAULT_MAX_STEPS
from agents.baseline import BaselineAgent
from agents.classifier import ClassificationAgent
from agents.memory import WarmupSeed
from agents.prioritizer import PrioritizationAgent
from domain.enums import CoordinationProtocol, Lang
from domain.models import PipelineState, Requirement
from pipeline.graph import build_pipeline_graph
from pipeline.mediation import DEFAULT_MAX_REQUESTS, MUST_SHARE_LIMIT
from pipeline.protocol_spec import PROTOCOL_SPECS
from pipeline.protocols import build_protocol_graph

if TYPE_CHECKING:
    from evaluation.trace_writer import TraceWriter


def _coerce_state(result: object) -> PipelineState:
    """LangGraph may return a dict; normalize back to PipelineState."""
    if isinstance(result, PipelineState):
        return result
    if isinstance(result, dict):
        return PipelineState.model_validate(result)
    raise TypeError(f"Unexpected pipeline result type: {type(result)!r}")


class OrchestrationStrategy(ABC):
    """Strategy that turns raw requirements into a processed PipelineState.

    Isolates the architectural variable for SQ2: every strategy receives
    the same requirements and returns the same state shape, so the only
    thing that differs between runs is the orchestration design.

    The optional trace_writer parameter in execute() is injected by
    ExperimentRunner so all agent calls are recorded in the run's JSONL.
    """

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def execute(
        self,
        requirements: list[Requirement],
        trace_writer: TraceWriter | None = None,
    ) -> PipelineState: ...


class BaselineStrategy(OrchestrationStrategy):
    """Single-agent baseline: classify + prioritize in one LLM call."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        nfr_categories: list[tuple[str, str]] | None = None,
        lang: Lang = Lang.PT,
    ) -> None:
        self._agent = BaselineAgent(
            model=model,
            temperature=temperature,
            nfr_categories=nfr_categories,
            lang=lang,
        )

    @property
    def name(self) -> str:
        return "baseline"

    def execute(
        self,
        requirements: list[Requirement],
        trace_writer: TraceWriter | None = None,
    ) -> PipelineState:
        self._agent._trace = trace_writer
        state = PipelineState(raw_requirements=requirements)
        return self._agent.run(state)


class PipelineStrategy(OrchestrationStrategy):
    """Multi-agent pipeline: classifier -> prioritizer via LangGraph."""

    def __init__(
        self,
        classifier_model: str,
        prioritizer_model: str,
        temperature: float = 0.0,
        nfr_categories: list[tuple[str, str]] | None = None,
        lang: Lang = Lang.PT,
    ) -> None:
        self._classifier = ClassificationAgent(
            model=classifier_model,
            temperature=temperature,
            nfr_categories=nfr_categories,
            lang=lang,
        )
        self._prioritizer = PrioritizationAgent(
            model=prioritizer_model,
            temperature=temperature,
            lang=lang,
        )
        self._graph = build_pipeline_graph(self._classifier, self._prioritizer)

    @property
    def name(self) -> str:
        return "pipeline"

    def execute(
        self,
        requirements: list[Requirement],
        trace_writer: TraceWriter | None = None,
    ) -> PipelineState:
        self._classifier._trace = trace_writer
        self._prioritizer._trace = trace_writer
        state = PipelineState(raw_requirements=requirements)
        return _coerce_state(self._graph.invoke(state))


_AGENTIC_NAMES: dict[CoordinationProtocol, str] = {
    CoordinationProtocol.FIXED: "pipeline_agentic",
    CoordinationProtocol.PEERS: "pipeline_agentic_p2",
    CoordinationProtocol.MEDIATED: "pipeline_agentic_p3",
}
AGENTIC_STRATEGY_PROTOCOLS: dict[str, CoordinationProtocol] = {
    name: protocol for protocol, name in _AGENTIC_NAMES.items()
}


class AgenticPipelineStrategy(OrchestrationStrategy):
    """Autonomous agents under one coordination protocol.

    Inside their turn each agent decides its own tools and when it is done, and the prioritizer
    learns about the classification only through the classifier's message. The protocol decides
    what else the agents may do (see pipeline/protocols.py): P0 nothing (condition A), P2 ask each
    other, P3 answer a mediator. The agents are the same under all three.
    """

    def __init__(
        self,
        classifier_model: str,
        prioritizer_model: str,
        temperature: float = 0.0,
        nfr_categories: list[tuple[str, str]] | None = None,
        lang: Lang = Lang.PT,
        max_steps: int = DEFAULT_MAX_STEPS,
        protocol: CoordinationProtocol = CoordinationProtocol.FIXED,
        max_requests: int = DEFAULT_MAX_REQUESTS,
        must_limit: float = MUST_SHARE_LIMIT,
        low_confidence_share: float = 0.0,
        prioritizer_warmup_seed: WarmupSeed | None = None,
    ) -> None:
        self._protocol = protocol
        self._classifier = AgenticClassifier(
            model=classifier_model,
            temperature=temperature,
            nfr_categories=nfr_categories,
            lang=lang,
            max_steps=max_steps,
        )
        self._prioritizer = AgenticPrioritizer(
            model=prioritizer_model,
            temperature=temperature,
            lang=lang,
            max_steps=max_steps,
            protocol=protocol,
            warmup_seed=prioritizer_warmup_seed,
        )
        self._graph = build_protocol_graph(
            protocol,
            self._classifier,
            self._prioritizer,
            lang,
            max_requests,
            must_limit,
            low_confidence_share,
        )

    @property
    def name(self) -> str:
        return _AGENTIC_NAMES[self._protocol]

    def execute(
        self,
        requirements: list[Requirement],
        trace_writer: TraceWriter | None = None,
    ) -> PipelineState:
        self._classifier._trace = trace_writer
        self._prioritizer._trace = trace_writer
        state = PipelineState(raw_requirements=requirements)
        state.metrics["protocol"] = self._protocol.value
        state.metrics["architecture"] = PROTOCOL_SPECS[self._protocol].describe()
        return _coerce_state(self._graph.invoke(state))
