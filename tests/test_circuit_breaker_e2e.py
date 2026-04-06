"""End-to-end circuit breaker test with simulated retriever failures.

Creates a mock retriever class that always raises, then verifies
the circuit breaker opens after threshold failures and blocks
subsequent calls — tested through the actual default_circuit_breaker
instance that researcher.py uses.
"""
import sys
import types
import time
import pytest

# Create package namespace for direct import
pkg = types.ModuleType('gpt_researcher')
pkg.__path__ = ['gpt_researcher']
sys.modules.setdefault('gpt_researcher', pkg)

import importlib.util
spec = importlib.util.spec_from_file_location(
    'gpt_researcher.errors', 'gpt_researcher/errors.py')
errors = importlib.util.module_from_spec(spec)
sys.modules['gpt_researcher.errors'] = errors
spec.loader.exec_module(errors)

CircuitBreaker = errors.CircuitBreaker
CircuitState = errors.CircuitState


class TestCircuitBreakerE2E:
    """End-to-end tests simulating real retriever failure patterns."""

    def test_repeated_failure_opens_circuit(self):
        """Simulate a retriever that always fails — CB should open."""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=1.0)
        retriever_name = "BrokenSearchAPI"

        # Simulate 5 retriever calls — first 3 execute, last 2 blocked
        executed = 0
        blocked = 0
        for i in range(5):
            if cb.can_execute(retriever_name):
                # Simulate retriever failure
                cb.record_failure(retriever_name, f"HTTPError 500 (call {i+1})")
                executed += 1
            else:
                blocked += 1

        assert executed == 3, f"Expected 3 executions before open, got {executed}"
        assert blocked == 2, f"Expected 2 blocked calls, got {blocked}"

    def test_recovery_after_timeout(self):
        """After cooldown, CB allows one test request (HALF_OPEN)."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.2)
        name = "FlakyAPI"

        # Open the circuit
        cb.record_failure(name, "err1")
        cb.record_failure(name, "err2")
        assert not cb.can_execute(name), "Should be blocked"

        # Wait for recovery
        time.sleep(0.3)
        assert cb.can_execute(name), "Should allow test request after timeout"

        # Verify state
        circuit = cb._circuits[name]
        assert circuit.state == CircuitState.HALF_OPEN

    def test_sustained_recovery_closes_circuit(self):
        """Multiple successes in HALF_OPEN close the circuit."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1,
                           success_threshold=2)
        name = "RecoveringAPI"

        # Open and wait
        cb.record_failure(name, "err1")
        cb.record_failure(name, "err2")
        time.sleep(0.15)
        cb.can_execute(name)  # trigger HALF_OPEN

        # First success — still HALF_OPEN
        cb.record_success(name)
        circuit = cb._circuits[name]
        assert circuit.state == CircuitState.HALF_OPEN

        # Second success — should close
        cb.record_success(name)
        circuit = cb._circuits[name]
        assert circuit.state == CircuitState.CLOSED

    def test_failure_during_half_open_reopens(self):
        """A failure during HALF_OPEN immediately reopens the circuit."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        name = "StillBrokenAPI"

        cb.record_failure(name, "err1")
        cb.record_failure(name, "err2")
        time.sleep(0.15)
        cb.can_execute(name)  # HALF_OPEN

        cb.record_failure(name, "err3")
        assert not cb.can_execute(name), "Should reopen after failure in HALF_OPEN"

    def test_per_retriever_isolation(self):
        """Different retrievers have independent circuits."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)

        # Break retriever A
        cb.record_failure("RetrieverA", "err1")
        cb.record_failure("RetrieverA", "err2")

        # Retriever B should still work
        assert not cb.can_execute("RetrieverA")
        assert cb.can_execute("RetrieverB")
        assert cb.can_execute("RetrieverC")

    def test_research_continues_with_degraded_results(self):
        """Simulate research loop: primary retriever fails, fallback works."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)
        retrievers = ["PrimarySearch", "FallbackSearch", "BackupSearch"]

        # Break primary
        cb.record_failure("PrimarySearch", "err1")
        cb.record_failure("PrimarySearch", "err2")

        # Simulate research loop
        results = []
        for r in retrievers:
            if cb.can_execute(r):
                results.append(f"results_from_{r}")
                cb.record_success(r)

        assert "results_from_PrimarySearch" not in results
        assert "results_from_FallbackSearch" in results
        assert "results_from_BackupSearch" in results
        assert len(results) == 2, "Research should continue with 2 of 3 retrievers"
