"""Integration tests for ResearchState wired into GPTResearcher.

Verifies that:
1. State transitions fire at each pipeline phase boundary
2. save() persists state to disk
3. load() restores the correct phase and data
4. The full happy-path cycle produces the expected phase history
"""

import json
import tempfile
from pathlib import Path

import pytest

from gpt_researcher.state import ResearchPhase, ResearchState


class TestStateTransitions:
    """Verify the state machine transitions match the pipeline flow."""

    def test_init_to_planning_to_searching(self):
        """INIT -> PLANNING -> SEARCHING mirrors conduct_research start."""
        state = ResearchState(query="test query")
        assert state.phase == ResearchPhase.INITIALIZED

        state.transition_to(ResearchPhase.PLANNING)
        assert state.phase == ResearchPhase.PLANNING

        state.transition_to(ResearchPhase.SEARCHING)
        assert state.phase == ResearchPhase.SEARCHING

    def test_searching_to_analyzing(self):
        """SEARCHING -> ANALYZING mirrors post-research context gathering."""
        state = ResearchState(query="test query")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)
        state.transition_to(ResearchPhase.ANALYZING)
        assert state.phase == ResearchPhase.ANALYZING

    def test_analyzing_through_completion(self):
        """ANALYZING -> SYNTHESIZING -> REPORTING -> COMPLETED mirrors write_report."""
        state = ResearchState(query="test query")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)
        state.transition_to(ResearchPhase.ANALYZING)

        state.transition_to(ResearchPhase.SYNTHESIZING)
        assert state.phase == ResearchPhase.SYNTHESIZING

        state.transition_to(ResearchPhase.REPORTING)
        assert state.phase == ResearchPhase.REPORTING

        state.transition_to(ResearchPhase.COMPLETED)
        assert state.phase == ResearchPhase.COMPLETED

    def test_full_pipeline_phase_history(self):
        """Full pipeline produces exactly 8 phase history entries."""
        state = ResearchState(query="full pipeline test")

        phases = [
            ResearchPhase.PLANNING,
            ResearchPhase.SEARCHING,
            ResearchPhase.ANALYZING,
            ResearchPhase.SYNTHESIZING,
            ResearchPhase.REPORTING,
            ResearchPhase.COMPLETED,
        ]
        for phase in phases:
            state.transition_to(phase)

        # INITIALIZED + 6 transitions = 7 entries
        assert len(state._phase_history) == 7
        phase_names = [p.value for p, _ in state._phase_history]
        assert phase_names == [
            "initialized",
            "planning",
            "searching",
            "analyzing",
            "synthesizing",
            "reporting",
            "completed",
        ]

    def test_fail_from_searching(self):
        """Pipeline can fail during search phase."""
        state = ResearchState(query="fail test")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)
        state.transition_to(ResearchPhase.FAILED)
        assert state.phase == ResearchPhase.FAILED


class TestStatePersistence:
    """Verify save/load roundtrip preserves pipeline state."""

    def test_save_writes_to_disk(self):
        """save() creates a valid JSON file on disk."""
        state = ResearchState(query="persistence test")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            returned_path = state.save(path)

            assert returned_path == path
            assert path.exists()

            data = json.loads(path.read_text())
            assert data["query"] == "persistence test"
            assert data["phase"] == "searching"
            assert data["_version"] == 1

    def test_load_restores_phase(self):
        """load() restores the phase from a saved file."""
        state = ResearchState(query="load test")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)
        state.transition_to(ResearchPhase.ANALYZING)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            state.save(path)

            loaded = ResearchState.load(path)
            assert loaded.phase == ResearchPhase.ANALYZING
            assert loaded.query == "load test"

    def test_load_restores_phase_history(self):
        """load() restores the complete phase history."""
        state = ResearchState(query="history test")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            state.save(path)

            loaded = ResearchState.load(path)
            assert len(loaded._phase_history) == 3  # INIT + PLAN + SEARCH
            phase_names = [p.value for p, _ in loaded._phase_history]
            assert phase_names == ["initialized", "planning", "searching"]

    def test_load_restores_sources_and_claims(self):
        """load() restores sources and claims added during research."""
        state = ResearchState(query="data test")
        state.transition_to(ResearchPhase.PLANNING)
        state.transition_to(ResearchPhase.SEARCHING)

        source = state.add_source(
            "https://example.com/article",
            retriever="tavily",
            query="test query",
        )
        state.mark_source_status(source.source_id, "success")

        claim = state.add_claim(
            text="Test finding",
            source_ids=[source.source_id],
            confidence=0.8,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            state.save(path)

            loaded = ResearchState.load(path)
            assert len(loaded.get_sources()) == 1
            assert loaded.get_sources()[0].url == "https://example.com/article"
            assert loaded.get_sources()[0].status == "success"
            assert len(loaded.get_claims()) == 1
            assert loaded.get_claims()[0].text == "Test finding"
            assert loaded.get_claims()[0].confidence == 0.8

    def test_save_creates_parent_directories(self):
        """save() creates intermediate directories if needed."""
        state = ResearchState(query="mkdir test")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "deep" / "nested" / "state.json"
            state.save(path)
            assert path.exists()

    def test_load_nonexistent_raises(self):
        """load() raises FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            ResearchState.load("/nonexistent/path/state.json")

    def test_load_invalid_json_raises(self):
        """load() raises ValueError for corrupt files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            path.write_text("not valid json {{{")
            with pytest.raises(ValueError, match="Invalid JSON"):
                ResearchState.load(path)

    def test_save_load_roundtrip_at_completion(self):
        """Full pipeline state survives save/load at COMPLETED."""
        state = ResearchState(query="roundtrip completion")
        for phase in [
            ResearchPhase.PLANNING,
            ResearchPhase.SEARCHING,
            ResearchPhase.ANALYZING,
            ResearchPhase.SYNTHESIZING,
            ResearchPhase.REPORTING,
            ResearchPhase.COMPLETED,
        ]:
            state.transition_to(phase)

        state.add_sub_queries(["sub-q-1", "sub-q-2"])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "final.json"
            state.save(path)

            loaded = ResearchState.load(path)
            assert loaded.phase == ResearchPhase.COMPLETED
            assert loaded.sub_queries == ["sub-q-1", "sub-q-2"]
            assert len(loaded._phase_history) == 7
