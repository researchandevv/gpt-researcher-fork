"""Tests for CircuitBreaker state machine in errors.py.

Covers: state transitions (CLOSED→OPEN→HALF_OPEN→CLOSED),
failure threshold, cooldown period, success reset, per-name isolation.
"""
import time
import pytest
from gpt_researcher.errors import (
    CircuitBreaker,
    CircuitState,
    default_circuit_breaker,
)


class TestCircuitBreakerStates:
    def test_initial_state_closed(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=1.0)
        assert cb.can_execute("svc") is True

    def test_opens_after_threshold_failures(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=10.0)
        for i in range(3):
            cb.record_failure("svc", f"error {i}")
        assert cb.can_execute("svc") is False

    def test_below_threshold_stays_closed(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=10.0)
        cb.record_failure("svc", "error 1")
        cb.record_failure("svc", "error 2")
        assert cb.can_execute("svc") is True

    def test_half_open_after_cooldown(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        cb.record_failure("svc", "err1")
        cb.record_failure("svc", "err2")
        assert cb.can_execute("svc") is False
        time.sleep(0.15)
        # After cooldown, should transition to HALF_OPEN and allow one try
        assert cb.can_execute("svc") is True

    def test_success_after_half_open_closes(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        cb.record_failure("svc", "err1")
        cb.record_failure("svc", "err2")
        time.sleep(0.15)
        cb.can_execute("svc")  # triggers HALF_OPEN
        cb.record_success("svc")
        # Should be CLOSED now
        assert cb.can_execute("svc") is True

    def test_failure_in_half_open_reopens(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        cb.record_failure("svc", "err1")
        cb.record_failure("svc", "err2")
        time.sleep(0.15)
        cb.can_execute("svc")  # triggers HALF_OPEN
        cb.record_failure("svc", "err3")
        assert cb.can_execute("svc") is False


class TestCircuitBreakerIsolation:
    def test_per_name_isolation(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)
        cb.record_failure("svc_a", "err1")
        cb.record_failure("svc_a", "err2")
        assert cb.can_execute("svc_a") is False
        assert cb.can_execute("svc_b") is True  # different name, still closed

    def test_success_resets_failure_count(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=10.0)
        cb.record_failure("svc", "err1")
        cb.record_failure("svc", "err2")
        cb.record_success("svc")
        # After success, failure count should reset — need 3 more to open
        cb.record_failure("svc", "err3")
        assert cb.can_execute("svc") is True


class TestDefaultCircuitBreaker:
    def test_default_instance_exists(self):
        assert default_circuit_breaker is not None
        assert isinstance(default_circuit_breaker, CircuitBreaker)

    def test_default_allows_new_services(self):
        assert default_circuit_breaker.can_execute("brand_new_service_xyz") is True
