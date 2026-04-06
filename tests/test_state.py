"""Tests for the ResearchState module."""

import time
import pytest
from gpt_researcher.state import (
    Claim,
    ResearchPhase,
    ResearchState,
    ResearchStep,
    SourceRecord,
)


class TestSourceRecord:
    """Tests for SourceRecord dataclass."""

    def test_extract_domain(self):
        assert SourceRecord.extract_domain("https://example.com/page") == "example.com"
        assert SourceRecord.extract_domain("https://sub.example.com/page") == "sub.example.com"
        assert SourceRecord.extract_domain("") == ""
        assert SourceRecord.extract_domain("not-a-url") == ""

    def test_from_url(self):
        source = SourceRecord.from_url(
            "https://arxiv.org/abs/1234",
            retriever="arxiv",
            query="quantum computing",
        )
        assert source.url == "https://arxiv.org/abs/1234"
        assert source.domain == "arxiv.org"
        assert source.retriever == "arxiv"
        assert source.query == "quantum computing"
        assert source.status == "pending"
        assert source.source_id  # Should have auto-generated ID

    def test_default_values(self):
        source = SourceRecord()
        assert source.url == ""
        assert source.status == "pending"
        assert source.error is None


class TestClaim:
    """Tests for Claim dataclass."""

    def test_default_values(self):
        claim = Claim(text="Test claim")
        assert claim.text == "Test claim"
        assert claim.confidence == 0.5
        assert claim.supporting_count == 0
        assert claim.contradicting_count == 0
        assert claim.source_ids == []
        assert claim.claim_id  # Auto-generated

    def test_with_sources(self):
        claim = Claim(text="Claim", source_ids=["s1", "s2"], confidence=0.8)
        assert len(claim.source_ids) == 2
        assert claim.confidence == 0.8


class TestResearchState:
    """Tests for the ResearchState class."""

    def setup_method(self):
        self.state = ResearchState(query="What is quantum computing?")

    def test_initialization(self):
        assert self.state.query == "What is quantum computing?"
        assert self.state.phase == ResearchPhase.INITIALIZED
        assert self.state.research_id
        assert len(self.state.get_sources()) == 0
        assert len(self.state.get_claims()) == 0

    def test_phase_transitions_valid(self):
        self.state.transition_to(ResearchPhase.PLANNING)
        assert self.state.phase == ResearchPhase.PLANNING

        self.state.transition_to(ResearchPhase.SEARCHING)
        assert self.state.phase == ResearchPhase.SEARCHING

        self.state.transition_to(ResearchPhase.SCRAPING)
        assert self.state.phase == ResearchPhase.SCRAPING

        self.state.transition_to(ResearchPhase.ANALYZING)
        assert self.state.phase == ResearchPhase.ANALYZING

        self.state.transition_to(ResearchPhase.SYNTHESIZING)
        assert self.state.phase == ResearchPhase.SYNTHESIZING

        self.state.transition_to(ResearchPhase.REPORTING)
        assert self.state.phase == ResearchPhase.REPORTING

        self.state.transition_to(ResearchPhase.COMPLETED)
        assert self.state.phase == ResearchPhase.COMPLETED

    def test_phase_transition_invalid(self):
        with pytest.raises(ValueError, match="Invalid phase transition"):
            self.state.transition_to(ResearchPhase.COMPLETED)

    def test_phase_transition_to_failed(self):
        """Any phase can transition to FAILED."""
        self.state.transition_to(ResearchPhase.PLANNING)
        self.state.transition_to(ResearchPhase.FAILED)
        assert self.state.phase == ResearchPhase.FAILED

    def test_add_source(self):
        source = self.state.add_source(
            "https://example.com/article",
            retriever="tavily",
            query="quantum",
        )
        assert source.url == "https://example.com/article"
        assert source.domain == "example.com"
        assert len(self.state.get_sources()) == 1

    def test_mark_source_status(self):
        source = self.state.add_source("https://example.com")
        self.state.mark_source_status(source.source_id, "success")
        assert self.state.get_sources()[0].status == "success"

        self.state.mark_source_status(source.source_id, "failed", error="404")
        assert self.state.get_sources()[0].status == "failed"
        assert self.state.get_sources()[0].error == "404"

    def test_unique_domains(self):
        self.state.add_source("https://example.com/page1")
        self.state.add_source("https://example.com/page2")
        self.state.add_source("https://arxiv.org/paper")
        assert len(self.state.get_unique_domains()) == 2

    def test_add_claim(self):
        source = self.state.add_source("https://example.com")
        claim = self.state.add_claim(
            text="Quantum computers use qubits",
            source_ids=[source.source_id],
            query_origin="What are qubits?",
            confidence=0.7,
        )
        assert claim.text == "Quantum computers use qubits"
        assert claim.confidence == 0.7
        assert len(self.state.get_claims()) == 1

    def test_add_support_increases_confidence(self):
        claim = self.state.add_claim(text="Test", confidence=0.5)
        original_conf = claim.confidence
        self.state.add_support(claim.claim_id, "source_1")
        updated = self.state.get_claims()[0]
        assert updated.confidence > original_conf
        assert updated.supporting_count == 1

    def test_add_contradiction_decreases_confidence(self):
        claim = self.state.add_claim(text="Test", confidence=0.5)
        original_conf = claim.confidence
        self.state.add_contradiction(claim.claim_id, "source_1")
        updated = self.state.get_claims()[0]
        assert updated.confidence < original_conf
        assert updated.contradicting_count == 1

    def test_confidence_bounds(self):
        claim = self.state.add_claim(text="Test", confidence=0.95)
        # Multiple supports shouldn't exceed 1.0
        for i in range(20):
            self.state.add_support(claim.claim_id, f"src_{i}")
        assert self.state.get_claims()[0].confidence <= 1.0

        claim2 = self.state.add_claim(text="Test2", confidence=0.1)
        # Multiple contradictions shouldn't go below 0.0
        for i in range(20):
            self.state.add_contradiction(claim2.claim_id, f"src_{i}")
        assert self.state.get_claims()[1].confidence >= 0.0

    def test_get_claims_by_confidence(self):
        self.state.add_claim(text="Low", confidence=0.2)
        self.state.add_claim(text="High", confidence=0.9)
        self.state.add_claim(text="Medium", confidence=0.5)

        high_claims = self.state.get_claims_by_confidence(0.7)
        assert len(high_claims) == 1
        assert high_claims[0].text == "High"

    def test_sub_queries(self):
        self.state.add_sub_queries(["What are qubits?", "How fast are quantum computers?"])
        assert len(self.state.sub_queries) == 2

        self.state.add_claim(text="Qubits answer", query_origin="What are qubits?")
        assert self.state.get_answered_queries() == ["What are qubits?"]
        assert self.state.get_unanswered_queries() == ["How fast are quantum computers?"]

    def test_step_tracking(self):
        step = self.state.begin_step("search_web", input_data="quantum computing")
        assert step.action == "search_web"

        self.state.end_step(
            step,
            output_summary="Found 5 results",
            sources=["s1", "s2"],
            claims=["c1"],
        )
        assert step.output_summary == "Found 5 results"
        assert step.duration_seconds >= 0
        assert len(self.state.get_steps()) == 1

    def test_get_summary(self):
        self.state.add_source("https://example.com", retriever="tavily")
        self.state.add_claim(text="Test claim", confidence=0.8)
        self.state.add_sub_queries(["q1", "q2"])

        summary = self.state.get_summary()
        assert summary["query"] == "What is quantum computing?"
        assert summary["sources"]["total"] == 1
        assert summary["claims"]["total"] == 1
        assert summary["sub_queries"]["total"] == 2

    def test_to_dict(self):
        self.state.add_source("https://example.com")
        self.state.add_claim(text="Test")
        data = self.state.to_dict()

        assert "research_id" in data
        assert "sources" in data
        assert "claims" in data
        assert "steps" in data
        assert "phase_history" in data
        assert "summary" in data
        assert len(data["sources"]) == 1
        assert len(data["claims"]) == 1


class TestResearchStateEdgeCases:
    """Edge case tests for state machine boundary conditions.

    Subset: subset_opensource_tracking (auto_006)
    """

    def test_transition_from_completed_raises(self):
        """COMPLETED is a terminal state -- no transitions allowed."""
        state = ResearchState(query="test")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)
        state.transition_to(ResearchPhase.SCRAPING)
        state.transition_to(ResearchPhase.ANALYZING)
        state.transition_to(ResearchPhase.SYNTHESIZING)
        state.transition_to(ResearchPhase.REPORTING)
        state.transition_to(ResearchPhase.COMPLETED)

        for phase in ResearchPhase:
            with pytest.raises(ValueError, match="Invalid phase transition"):
                state.transition_to(phase)

    def test_transition_from_failed_raises(self):
        """FAILED is a terminal state -- no transitions allowed."""
        state = ResearchState(query="test")
        state.transition_to(ResearchPhase.FAILED)

        for phase in ResearchPhase:
            with pytest.raises(ValueError, match="Invalid phase transition"):
                state.transition_to(phase)

    def test_invalid_forward_skip(self):
        """Cannot skip phases (e.g., INITIALIZED -> SYNTHESIZING)."""
        state = ResearchState(query="test")
        with pytest.raises(ValueError):
            state.transition_to(ResearchPhase.SYNTHESIZING)

    def test_phase_history_records_all_transitions(self):
        """Phase history should contain every transition including the initial one."""
        state = ResearchState(query="test")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)
        state.transition_to(ResearchPhase.FAILED)

        # INITIALIZED + 3 transitions = 4 entries
        assert len(state._phase_history) == 4
        phases = [p.value for p, _ in state._phase_history]
        assert phases == ["initialized", "planning", "searching", "failed"]

    def test_mark_source_status_nonexistent_id(self):
        """Marking a nonexistent source ID should be a no-op, not crash."""
        state = ResearchState(query="test")
        state.mark_source_status("nonexistent_id", "success")
        assert len(state.get_sources()) == 0

    def test_update_claim_confidence_nonexistent_id(self):
        """Updating confidence for a nonexistent claim should be a no-op."""
        state = ResearchState(query="test")
        state.update_claim_confidence("nonexistent_id", 0.9)
        assert len(state.get_claims()) == 0

    def test_add_support_nonexistent_claim(self):
        """Adding support to nonexistent claim should be a no-op."""
        state = ResearchState(query="test")
        state.add_support("nonexistent_id", "source_1")

    def test_add_contradiction_nonexistent_claim(self):
        """Adding contradiction to nonexistent claim should be a no-op."""
        state = ResearchState(query="test")
        state.add_contradiction("nonexistent_id", "source_1")

    def test_get_summary_empty_state(self):
        """Summary on a fresh state should have all zero counts."""
        state = ResearchState(query="empty")
        summary = state.get_summary()
        assert summary["sources"]["total"] == 0
        assert summary["claims"]["total"] == 0
        assert summary["claims"]["avg_confidence"] == 0.0
        assert summary["sub_queries"]["total"] == 0

    def test_duplicate_sub_queries(self):
        """add_sub_queries should append, allowing duplicates."""
        state = ResearchState(query="test")
        state.add_sub_queries(["q1", "q1"])
        assert len(state.sub_queries) == 2

    def test_searching_self_loop(self):
        """SEARCHING -> SEARCHING is valid (multiple search rounds)."""
        state = ResearchState(query="test")
        state.transition_to(ResearchPhase.SEARCHING)
        state.transition_to(ResearchPhase.SEARCHING)
        assert state.phase == ResearchPhase.SEARCHING
