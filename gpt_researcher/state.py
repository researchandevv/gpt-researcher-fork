"""Research state machine for tracking provenance and research progress.

This module provides a structured state tracker that maintains provenance
for each piece of information gathered during research. It tracks sources
consulted, claims extracted, confidence per claim, and the causal chain
of how each finding was reached.

Designed to integrate alongside the existing research flow without
modifying core logic -- the GPTResearcher agent can optionally attach
a ResearchState to gain full observability into its research process.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Union


class ResearchPhase(Enum):
    """Phases of the research state machine."""
    INITIALIZED = "initialized"
    PLANNING = "planning"
    SEARCHING = "searching"
    SCRAPING = "scraping"
    ANALYZING = "analyzing"
    SYNTHESIZING = "synthesizing"
    REPORTING = "reporting"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SourceRecord:
    """Record of a single source consulted during research.

    Attributes:
        source_id: Unique identifier for this source.
        url: URL of the source.
        domain: Domain name extracted from the URL.
        retriever: Name of the retriever that found this source.
        query: The query that led to this source.
        timestamp: When the source was consulted.
        content_hash: Hash of the scraped content for deduplication.
        status: Whether the source was successfully scraped.
        error: Error message if scraping failed.
    """
    source_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    url: str = ""
    domain: str = ""
    retriever: str = ""
    query: str = ""
    timestamp: float = field(default_factory=time.time)
    content_hash: str = ""
    status: str = "pending"  # pending, success, failed, timeout
    error: Optional[str] = None

    @staticmethod
    def extract_domain(url: str) -> str:
        """Extract domain from a URL.

        Args:
            url: The URL to extract domain from.

        Returns:
            The domain string, or empty string if extraction fails.
        """
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            return parsed.netloc or ""
        except Exception:
            return ""

    @classmethod
    def from_url(cls, url: str, retriever: str = "", query: str = "") -> "SourceRecord":
        """Create a SourceRecord from a URL.

        Args:
            url: The source URL.
            retriever: Name of the retriever.
            query: The query that found this source.

        Returns:
            A new SourceRecord instance.
        """
        return cls(
            url=url,
            domain=cls.extract_domain(url),
            retriever=retriever,
            query=query,
        )


@dataclass
class Claim:
    """A claim extracted during research with provenance tracking.

    Attributes:
        claim_id: Unique identifier for this claim.
        text: The claim text.
        source_ids: IDs of sources that support this claim.
        query_origin: The sub-query that led to this claim.
        confidence: Confidence score (0.0 to 1.0).
        supporting_count: Number of sources that agree.
        contradicting_count: Number of sources that disagree.
        extraction_step: Which research step extracted this claim.
        timestamp: When the claim was extracted.
    """
    claim_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    text: str = ""
    source_ids: list[str] = field(default_factory=list)
    query_origin: str = ""
    confidence: float = 0.5
    supporting_count: int = 0
    contradicting_count: int = 0
    extraction_step: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class ResearchStep:
    """Record of a single step in the research process.

    Attributes:
        step_id: Unique identifier for this step.
        phase: The research phase during this step.
        action: Description of what was done.
        input_data: What went into this step.
        output_summary: Summary of what came out.
        sources_consulted: Source IDs consulted in this step.
        claims_produced: Claim IDs produced in this step.
        duration_seconds: How long the step took.
        timestamp: When the step started.
        error: Error message if the step failed.
    """
    step_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    phase: ResearchPhase = ResearchPhase.INITIALIZED
    action: str = ""
    input_data: str = ""
    output_summary: str = ""
    sources_consulted: list[str] = field(default_factory=list)
    claims_produced: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    timestamp: float = field(default_factory=time.time)
    error: Optional[str] = None


class ResearchState:
    """Structured research state machine tracking provenance and progress.

    Maintains a complete audit trail of the research process including
    sources consulted, claims extracted, confidence scores, and the
    causal chain linking queries to findings.

    Usage:
        state = ResearchState(query="What is quantum computing?")
        state.transition_to(ResearchPhase.PLANNING)

        # Record a source
        source = state.add_source("https://example.com/quantum", retriever="tavily")

        # Record a claim from that source
        claim = state.add_claim(
            text="Quantum computers use qubits",
            source_ids=[source.source_id],
            query_origin="What are the basics of quantum computing?"
        )

        # Get state summary
        summary = state.get_summary()
    """

    def __init__(self, query: str, research_id: str = ""):
        """Initialize the research state.

        Args:
            query: The original research query.
            research_id: Optional unique ID for this research session.
        """
        self.query = query
        self.research_id = research_id or str(uuid.uuid4())[:12]
        self.phase = ResearchPhase.INITIALIZED
        self.sub_queries: list[str] = []

        self._sources: dict[str, SourceRecord] = {}
        self._claims: dict[str, Claim] = {}
        self._steps: list[ResearchStep] = []
        self._phase_history: list[tuple[ResearchPhase, float]] = [
            (ResearchPhase.INITIALIZED, time.time())
        ]

        self._start_time = time.time()
        self._current_step_start: Optional[float] = None

    # -- Phase transitions --

    def transition_to(self, phase: ResearchPhase) -> None:
        """Transition to a new research phase.

        Args:
            phase: The phase to transition to.

        Raises:
            ValueError: If the transition is invalid.
        """
        valid_transitions = {
            ResearchPhase.INITIALIZED: {ResearchPhase.PLANNING, ResearchPhase.SEARCHING, ResearchPhase.FAILED},
            ResearchPhase.PLANNING: {ResearchPhase.SEARCHING, ResearchPhase.FAILED},
            ResearchPhase.SEARCHING: {ResearchPhase.SCRAPING, ResearchPhase.ANALYZING, ResearchPhase.SEARCHING, ResearchPhase.FAILED},
            ResearchPhase.SCRAPING: {ResearchPhase.ANALYZING, ResearchPhase.SEARCHING, ResearchPhase.FAILED},
            ResearchPhase.ANALYZING: {ResearchPhase.SYNTHESIZING, ResearchPhase.SEARCHING, ResearchPhase.FAILED},
            ResearchPhase.SYNTHESIZING: {ResearchPhase.REPORTING, ResearchPhase.FAILED},
            ResearchPhase.REPORTING: {ResearchPhase.COMPLETED, ResearchPhase.FAILED},
            ResearchPhase.COMPLETED: set(),
            ResearchPhase.FAILED: set(),
        }

        allowed = valid_transitions.get(self.phase, set())
        if phase not in allowed:
            raise ValueError(
                f"Invalid phase transition: {self.phase.value} -> {phase.value}. "
                f"Allowed: {[p.value for p in allowed]}"
            )

        self.phase = phase
        self._phase_history.append((phase, time.time()))

    # -- Source tracking --

    def add_source(
        self, url: str, retriever: str = "", query: str = ""
    ) -> SourceRecord:
        """Record a source consulted during research.

        Args:
            url: URL of the source.
            retriever: Name of the retriever that found it.
            query: The query that led to this source.

        Returns:
            The created SourceRecord.
        """
        source = SourceRecord.from_url(url, retriever=retriever, query=query)
        self._sources[source.source_id] = source
        return source

    def mark_source_status(
        self, source_id: str, status: str, error: Optional[str] = None
    ) -> None:
        """Update the status of a source.

        Args:
            source_id: The source to update.
            status: New status (success, failed, timeout).
            error: Optional error message.
        """
        if source_id in self._sources:
            self._sources[source_id].status = status
            self._sources[source_id].error = error

    def get_sources(self) -> list[SourceRecord]:
        """Get all recorded sources.

        Returns:
            List of all SourceRecord instances.
        """
        return list(self._sources.values())

    def get_unique_domains(self) -> set[str]:
        """Get the set of unique domains consulted.

        Returns:
            Set of domain strings.
        """
        return {s.domain for s in self._sources.values() if s.domain}

    # -- Claim tracking --

    def add_claim(
        self,
        text: str,
        source_ids: list[str] | None = None,
        query_origin: str = "",
        confidence: float = 0.5,
    ) -> Claim:
        """Record a claim extracted during research.

        Args:
            text: The claim text.
            source_ids: IDs of supporting sources.
            query_origin: The sub-query that produced this claim.
            confidence: Initial confidence score.

        Returns:
            The created Claim.
        """
        claim = Claim(
            text=text,
            source_ids=source_ids or [],
            query_origin=query_origin,
            confidence=confidence,
            supporting_count=len(source_ids) if source_ids else 0,
            extraction_step=self.phase.value,
        )
        self._claims[claim.claim_id] = claim
        return claim

    def update_claim_confidence(self, claim_id: str, new_confidence: float) -> None:
        """Update the confidence score for a claim.

        Args:
            claim_id: The claim to update.
            new_confidence: New confidence score (0.0 to 1.0).
        """
        if claim_id in self._claims:
            self._claims[claim_id].confidence = max(0.0, min(1.0, new_confidence))

    def add_support(self, claim_id: str, source_id: str) -> None:
        """Add a supporting source to a claim, increasing confidence.

        Args:
            claim_id: The claim being supported.
            source_id: The source providing support.
        """
        if claim_id in self._claims:
            claim = self._claims[claim_id]
            if source_id not in claim.source_ids:
                claim.source_ids.append(source_id)
            claim.supporting_count += 1
            # Increase confidence with diminishing returns
            claim.confidence = min(1.0, claim.confidence + 0.1 * (1.0 - claim.confidence))

    def add_contradiction(self, claim_id: str, source_id: str) -> None:
        """Record a contradicting source for a claim, decreasing confidence.

        Args:
            claim_id: The claim being contradicted.
            source_id: The source providing contradiction.
        """
        if claim_id in self._claims:
            claim = self._claims[claim_id]
            claim.contradicting_count += 1
            # Decrease confidence
            claim.confidence = max(0.0, claim.confidence - 0.15)

    def get_claims(self) -> list[Claim]:
        """Get all recorded claims.

        Returns:
            List of all Claim instances.
        """
        return list(self._claims.values())

    def get_claims_by_confidence(self, min_confidence: float = 0.0) -> list[Claim]:
        """Get claims filtered by minimum confidence.

        Args:
            min_confidence: Minimum confidence threshold.

        Returns:
            List of claims meeting the threshold, sorted by confidence descending.
        """
        filtered = [c for c in self._claims.values() if c.confidence >= min_confidence]
        return sorted(filtered, key=lambda c: c.confidence, reverse=True)

    # -- Step tracking --

    def begin_step(self, action: str, input_data: str = "") -> ResearchStep:
        """Begin recording a research step.

        Args:
            action: Description of the action being performed.
            input_data: Input to this step.

        Returns:
            The created ResearchStep.
        """
        step = ResearchStep(
            phase=self.phase,
            action=action,
            input_data=input_data,
        )
        self._current_step_start = time.time()
        self._steps.append(step)
        return step

    def end_step(
        self,
        step: ResearchStep,
        output_summary: str = "",
        sources: list[str] | None = None,
        claims: list[str] | None = None,
        error: Optional[str] = None,
    ) -> None:
        """Complete a research step with results.

        Args:
            step: The step to complete.
            output_summary: Summary of the step's output.
            sources: Source IDs consulted.
            claims: Claim IDs produced.
            error: Error message if the step failed.
        """
        step.output_summary = output_summary
        step.sources_consulted = sources or []
        step.claims_produced = claims or []
        step.error = error
        if self._current_step_start:
            step.duration_seconds = time.time() - self._current_step_start
            self._current_step_start = None

    def get_steps(self) -> list[ResearchStep]:
        """Get all recorded research steps.

        Returns:
            List of all ResearchStep instances.
        """
        return list(self._steps)

    # -- Sub-query tracking --

    def add_sub_queries(self, queries: list[str]) -> None:
        """Record sub-queries generated during planning.

        Args:
            queries: List of sub-query strings.
        """
        self.sub_queries.extend(queries)

    def get_answered_queries(self) -> list[str]:
        """Get sub-queries that have at least one claim.

        Returns:
            List of answered sub-query strings.
        """
        answered_origins = {c.query_origin for c in self._claims.values() if c.query_origin}
        return [q for q in self.sub_queries if q in answered_origins]

    def get_unanswered_queries(self) -> list[str]:
        """Get sub-queries that have no claims yet.

        Returns:
            List of unanswered sub-query strings.
        """
        answered_origins = {c.query_origin for c in self._claims.values() if c.query_origin}
        return [q for q in self.sub_queries if q not in answered_origins]

    # -- Summary and export --

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of the current research state.

        Returns:
            Dictionary containing state summary metrics.
        """
        elapsed = time.time() - self._start_time
        sources = self.get_sources()
        claims = self.get_claims()

        successful_sources = [s for s in sources if s.status == "success"]
        failed_sources = [s for s in sources if s.status == "failed"]
        high_confidence = [c for c in claims if c.confidence >= 0.7]
        contradicted = [c for c in claims if c.contradicting_count > 0]

        return {
            "research_id": self.research_id,
            "query": self.query,
            "phase": self.phase.value,
            "elapsed_seconds": round(elapsed, 2),
            "sources": {
                "total": len(sources),
                "successful": len(successful_sources),
                "failed": len(failed_sources),
                "unique_domains": len(self.get_unique_domains()),
            },
            "claims": {
                "total": len(claims),
                "high_confidence": len(high_confidence),
                "contradicted": len(contradicted),
                "avg_confidence": (
                    round(sum(c.confidence for c in claims) / len(claims), 3)
                    if claims else 0.0
                ),
            },
            "sub_queries": {
                "total": len(self.sub_queries),
                "answered": len(self.get_answered_queries()),
                "unanswered": len(self.get_unanswered_queries()),
            },
            "steps": len(self._steps),
        }

    def to_dict(self) -> dict[str, Any]:
        """Export the full research state as a dictionary.

        Returns:
            Complete state dictionary suitable for serialization.
        """
        return {
            "research_id": self.research_id,
            "query": self.query,
            "phase": self.phase.value,
            "sub_queries": self.sub_queries,
            "sources": [
                {
                    "source_id": s.source_id,
                    "url": s.url,
                    "domain": s.domain,
                    "retriever": s.retriever,
                    "query": s.query,
                    "status": s.status,
                    "error": s.error,
                }
                for s in self._sources.values()
            ],
            "claims": [
                {
                    "claim_id": c.claim_id,
                    "text": c.text,
                    "source_ids": c.source_ids,
                    "query_origin": c.query_origin,
                    "confidence": c.confidence,
                    "supporting_count": c.supporting_count,
                    "contradicting_count": c.contradicting_count,
                }
                for c in self._claims.values()
            ],
            "steps": [
                {
                    "step_id": s.step_id,
                    "phase": s.phase.value,
                    "action": s.action,
                    "duration_seconds": s.duration_seconds,
                    "error": s.error,
                }
                for s in self._steps
            ],
            "phase_history": [
                {"phase": p.value, "timestamp": t}
                for p, t in self._phase_history
            ],
            "summary": self.get_summary(),
        }

    # -- Persistence --

    def save(self, path: Union[str, Path]) -> Path:
        """Save the research state to a JSON file.

        Args:
            path: File path to save to. Parent directories are created
                  automatically if they do not exist.

        Returns:
            The resolved Path where the state was saved.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        state_data = {
            "_version": 1,
            "_saved_at": time.time(),
            "research_id": self.research_id,
            "query": self.query,
            "phase": self.phase.value,
            "sub_queries": self.sub_queries,
            "start_time": self._start_time,
            "sources": {
                sid: {
                    "source_id": s.source_id,
                    "url": s.url,
                    "domain": s.domain,
                    "retriever": s.retriever,
                    "query": s.query,
                    "timestamp": s.timestamp,
                    "content_hash": s.content_hash,
                    "status": s.status,
                    "error": s.error,
                }
                for sid, s in self._sources.items()
            },
            "claims": {
                cid: {
                    "claim_id": c.claim_id,
                    "text": c.text,
                    "source_ids": c.source_ids,
                    "query_origin": c.query_origin,
                    "confidence": c.confidence,
                    "supporting_count": c.supporting_count,
                    "contradicting_count": c.contradicting_count,
                    "extraction_step": c.extraction_step,
                    "timestamp": c.timestamp,
                }
                for cid, c in self._claims.items()
            },
            "steps": [
                {
                    "step_id": s.step_id,
                    "phase": s.phase.value,
                    "action": s.action,
                    "input_data": s.input_data,
                    "output_summary": s.output_summary,
                    "sources_consulted": s.sources_consulted,
                    "claims_produced": s.claims_produced,
                    "duration_seconds": s.duration_seconds,
                    "timestamp": s.timestamp,
                    "error": s.error,
                }
                for s in self._steps
            ],
            "phase_history": [
                {"phase": p.value, "timestamp": t}
                for p, t in self._phase_history
            ],
        }

        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state_data, indent=2))
        tmp.rename(path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ResearchState":
        """Load a research state from a JSON file.

        Args:
            path: File path to load from.

        Returns:
            A restored ResearchState instance with all sources, claims,
            steps, and phase history intact.

        Raises:
            FileNotFoundError: If the path does not exist.
            ValueError: If the file format is invalid.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"State file not found: {path}")

        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in state file: {e}")

        version = data.get("_version", 0)
        if version != 1:
            raise ValueError(f"Unsupported state version: {version}")

        state = cls(query=data["query"], research_id=data.get("research_id", ""))
        state.phase = ResearchPhase(data["phase"])
        state.sub_queries = data.get("sub_queries", [])
        state._start_time = data.get("start_time", time.time())

        # Restore sources
        for sid, s_data in data.get("sources", {}).items():
            source = SourceRecord(
                source_id=s_data["source_id"],
                url=s_data.get("url", ""),
                domain=s_data.get("domain", ""),
                retriever=s_data.get("retriever", ""),
                query=s_data.get("query", ""),
                timestamp=s_data.get("timestamp", 0),
                content_hash=s_data.get("content_hash", ""),
                status=s_data.get("status", "pending"),
                error=s_data.get("error"),
            )
            state._sources[sid] = source

        # Restore claims
        for cid, c_data in data.get("claims", {}).items():
            claim = Claim(
                claim_id=c_data["claim_id"],
                text=c_data.get("text", ""),
                source_ids=c_data.get("source_ids", []),
                query_origin=c_data.get("query_origin", ""),
                confidence=c_data.get("confidence", 0.5),
                supporting_count=c_data.get("supporting_count", 0),
                contradicting_count=c_data.get("contradicting_count", 0),
                extraction_step=c_data.get("extraction_step", ""),
                timestamp=c_data.get("timestamp", 0),
            )
            state._claims[cid] = claim

        # Restore steps
        for s_data in data.get("steps", []):
            step = ResearchStep(
                step_id=s_data["step_id"],
                phase=ResearchPhase(s_data["phase"]),
                action=s_data.get("action", ""),
                input_data=s_data.get("input_data", ""),
                output_summary=s_data.get("output_summary", ""),
                sources_consulted=s_data.get("sources_consulted", []),
                claims_produced=s_data.get("claims_produced", []),
                duration_seconds=s_data.get("duration_seconds", 0.0),
                timestamp=s_data.get("timestamp", 0),
                error=s_data.get("error"),
            )
            state._steps.append(step)

        # Restore phase history
        state._phase_history = [
            (ResearchPhase(ph["phase"]), ph["timestamp"])
            for ph in data.get("phase_history", [])
        ]

        return state
