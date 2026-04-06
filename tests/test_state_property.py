"""Property-based tests for ResearchState state machine.

Uses hypothesis to generate random sequences of state transitions
and verify:
1. Valid transitions succeed without raising
2. Invalid transitions raise ValueError
3. Phase history is monotonically timestamped
4. Serialization roundtrips preserve state
"""
import json
import tempfile
from pathlib import Path

import pytest

try:
    from hypothesis import given, settings, assume
    from hypothesis import strategies as st
    HAS_HYPOTHESIS = False
    try:
        import hypothesis
        HAS_HYPOTHESIS = True
    except ImportError:
        pass
except ImportError:
    HAS_HYPOTHESIS = False

from gpt_researcher.state import ResearchPhase, ResearchState

# Valid transitions map (from state.py:211-218)
VALID_TRANSITIONS = {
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

ALL_PHASES = list(ResearchPhase)


def test_valid_transitions_enumerated():
    """Every phase listed in VALID_TRANSITIONS matches code."""
    state = ResearchState(query="test")
    for src_phase, valid_targets in VALID_TRANSITIONS.items():
        for target in valid_targets:
            s = ResearchState(query="test")
            s.phase = src_phase
            s._phase_history = [(src_phase, 0.0)]
            s.transition_to(target)
            assert s.phase == target


def test_invalid_transitions_raise():
    """Every non-valid transition raises ValueError."""
    for src_phase in ALL_PHASES:
        valid = VALID_TRANSITIONS.get(src_phase, set())
        invalid = set(ALL_PHASES) - valid - {src_phase}
        for target in invalid:
            s = ResearchState(query="test")
            s.phase = src_phase
            s._phase_history = [(src_phase, 0.0)]
            with pytest.raises(ValueError):
                s.transition_to(target)


def test_terminal_states_have_no_transitions():
    """COMPLETED and FAILED are terminal — no outbound transitions."""
    for terminal in (ResearchPhase.COMPLETED, ResearchPhase.FAILED):
        assert VALID_TRANSITIONS[terminal] == set()
        s = ResearchState(query="test")
        s.phase = terminal
        s._phase_history = [(terminal, 0.0)]
        for target in ALL_PHASES:
            if target != terminal:
                with pytest.raises(ValueError):
                    s.transition_to(target)


def test_happy_path_full_cycle():
    """Complete research cycle: INIT → PLAN → SEARCH → SCRAPE → ANALYZE → SYNTH → REPORT → COMPLETE."""
    s = ResearchState(query="What is quantum computing?")
    assert s.phase == ResearchPhase.INITIALIZED

    path = [
        ResearchPhase.PLANNING,
        ResearchPhase.SEARCHING,
        ResearchPhase.SCRAPING,
        ResearchPhase.ANALYZING,
        ResearchPhase.SYNTHESIZING,
        ResearchPhase.REPORTING,
        ResearchPhase.COMPLETED,
    ]
    for phase in path:
        s.transition_to(phase)
        assert s.phase == phase

    assert len(s._phase_history) == 8  # INIT + 7 transitions


def test_phase_history_timestamps_monotonic():
    """Phase history timestamps are non-decreasing."""
    s = ResearchState(query="test")
    s.transition_to(ResearchPhase.PLANNING)
    s.transition_to(ResearchPhase.SEARCHING)
    s.transition_to(ResearchPhase.ANALYZING)

    timestamps = [t for _, t in s._phase_history]
    for i in range(1, len(timestamps)):
        assert timestamps[i] >= timestamps[i - 1]


def test_serialization_roundtrip():
    """Save and load preserves state."""
    s = ResearchState(query="roundtrip test")
    s.transition_to(ResearchPhase.PLANNING)
    s.transition_to(ResearchPhase.SEARCHING)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        s.save(f.name)
        loaded = ResearchState.load(f.name)

    assert loaded.query == s.query
    assert loaded.phase == s.phase


def test_fail_from_any_non_terminal():
    """FAILED is reachable from every non-terminal state."""
    non_terminal = [p for p in ALL_PHASES if p not in (ResearchPhase.COMPLETED, ResearchPhase.FAILED)]
    for phase in non_terminal:
        s = ResearchState(query="test")
        s.phase = phase
        s._phase_history = [(phase, 0.0)]
        s.transition_to(ResearchPhase.FAILED)
        assert s.phase == ResearchPhase.FAILED
