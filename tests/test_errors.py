"""Tests for the errors module (exceptions and circuit breaker)."""

import asyncio
import pytest
from gpt_researcher.errors import (
    CircuitBreaker,
    CircuitState,
    ConfigurationError,
    LLMError,
    ResearcherError,
    RetrieverError,
    ScrapingError,
    SourceTimeoutError,
    default_circuit_breaker,
    execute_with_fallback,
    retry_with_backoff,
)


class TestExceptionHierarchy:
    """Tests for the custom exception hierarchy."""

    def test_researcher_error_is_base(self):
        err = ResearcherError("test error", source="test_source")
        assert str(err) == "test error"
        assert err.source == "test_source"
        assert isinstance(err, Exception)

    def test_retriever_error(self):
        err = RetrieverError("API failed", retriever_name="tavily", status_code=429)
        assert err.retriever_name == "tavily"
        assert err.status_code == 429
        assert isinstance(err, ResearcherError)

    def test_source_timeout_error(self):
        err = SourceTimeoutError(url="https://slow.com", timeout_seconds=30)
        assert err.url == "https://slow.com"
        assert err.timeout_seconds == 30
        assert "30s" in str(err)
        assert isinstance(err, ResearcherError)

    def test_scraping_error(self):
        err = ScrapingError("Parse failed", url="https://broken.com")
        assert err.url == "https://broken.com"
        assert isinstance(err, ResearcherError)

    def test_llm_error(self):
        err = LLMError("Rate limited", provider="openai", model="gpt-4")
        assert err.provider == "openai"
        assert err.model == "gpt-4"
        assert isinstance(err, ResearcherError)

    def test_configuration_error(self):
        err = ConfigurationError("Missing API key")
        assert isinstance(err, ResearcherError)

    def test_catch_all_researcher_errors(self):
        """All custom exceptions should be catchable as ResearcherError."""
        errors = [
            RetrieverError("test"),
            SourceTimeoutError("test"),
            ScrapingError("test"),
            LLMError("test"),
            ConfigurationError("test"),
        ]
        for err in errors:
            try:
                raise err
            except ResearcherError:
                pass  # Should catch all


class TestCircuitBreaker:
    """Tests for the CircuitBreaker class."""

    def test_initial_state_is_closed(self):
        cb = CircuitBreaker()
        assert cb.can_execute("test") is True
        status = cb.get_status("test")
        assert status["state"] == "closed"

    def test_opens_after_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        for _ in range(3):
            cb.record_failure("test", "error")

        assert cb.can_execute("test") is False
        status = cb.get_status("test")
        assert status["state"] == "open"

    def test_stays_closed_below_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")
        assert cb.can_execute("test") is True

    def test_success_resets_failure_count(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")
        cb.record_success("test")

        # Should need 3 more consecutive failures to open
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")
        assert cb.can_execute("test") is True

    def test_half_open_after_recovery_timeout(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")
        assert cb.can_execute("test") is False

        # Wait for recovery timeout
        import time
        time.sleep(0.15)
        assert cb.can_execute("test") is True
        status = cb.get_status("test")
        assert status["state"] == "half_open"

    def test_half_open_success_closes(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1, success_threshold=1)
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")

        import time
        time.sleep(0.15)
        cb.can_execute("test")  # Triggers half-open

        cb.record_success("test")
        status = cb.get_status("test")
        assert status["state"] == "closed"

    def test_half_open_failure_reopens(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")

        import time
        time.sleep(0.15)
        cb.can_execute("test")  # Triggers half-open

        cb.record_failure("test", "error")
        status = cb.get_status("test")
        assert status["state"] == "open"

    def test_independent_circuits(self):
        cb = CircuitBreaker(failure_threshold=2)
        cb.record_failure("tavily", "error")
        cb.record_failure("tavily", "error")

        assert cb.can_execute("tavily") is False
        assert cb.can_execute("google") is True

    def test_get_all_statuses(self):
        cb = CircuitBreaker()
        cb.record_success("tavily")
        cb.record_failure("google", "error")
        statuses = cb.get_all_statuses()
        assert len(statuses) == 2

    def test_reset_single(self):
        cb = CircuitBreaker(failure_threshold=2)
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")
        assert cb.can_execute("test") is False

        cb.reset("test")
        assert cb.can_execute("test") is True

    def test_reset_all(self):
        cb = CircuitBreaker(failure_threshold=2)
        cb.record_failure("a", "error")
        cb.record_failure("a", "error")
        cb.record_failure("b", "error")
        cb.record_failure("b", "error")

        cb.reset_all()
        assert cb.can_execute("a") is True
        assert cb.can_execute("b") is True

    def test_total_counts(self):
        cb = CircuitBreaker(failure_threshold=10)
        cb.record_success("test")
        cb.record_success("test")
        cb.record_failure("test", "error")
        cb.record_success("test")

        status = cb.get_status("test")
        assert status["total_successes"] == 3
        assert status["total_failures"] == 1


class TestRetryWithBackoff:
    """Tests for the retry_with_backoff function."""

    @pytest.mark.asyncio
    async def test_succeeds_immediately(self):
        call_count = 0

        async def good_func():
            nonlocal call_count
            call_count += 1
            return "result"

        result = await retry_with_backoff(good_func, max_retries=3, base_delay=0.01)
        assert result == "result"
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_retries_on_failure(self):
        call_count = 0

        async def flaky_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RetrieverError("transient error")
            return "recovered"

        result = await retry_with_backoff(
            flaky_func,
            max_retries=3,
            base_delay=0.01,
            retry_on=(RetrieverError,),
        )
        assert result == "recovered"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_exhausts_retries(self):
        async def bad_func():
            raise RetrieverError("always fails")

        with pytest.raises(RetrieverError):
            await retry_with_backoff(
                bad_func,
                max_retries=2,
                base_delay=0.01,
                retry_on=(RetrieverError,),
            )

    @pytest.mark.asyncio
    async def test_circuit_breaker_blocks(self):
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure("test", "error")  # Open the circuit

        async def func():
            return "result"

        with pytest.raises(RetrieverError, match="Circuit breaker open"):
            await retry_with_backoff(
                func,
                max_retries=0,
                circuit_breaker=cb,
                circuit_name="test",
            )


class TestExecuteWithFallback:
    """Tests for the execute_with_fallback function."""

    @pytest.mark.asyncio
    async def test_collects_from_all_retrievers(self):
        async def search_a(query):
            return [{"url": "a.com", "content": "result a"}]

        async def search_b(query):
            return [{"url": "b.com", "content": "result b"}]

        retrievers = [
            {"name": "retriever_a", "search_func": search_a},
            {"name": "retriever_b", "search_func": search_b},
        ]
        cb = CircuitBreaker()

        results = await execute_with_fallback(retrievers, cb, "test query")
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_skips_open_circuit(self):
        async def search_a(query):
            return [{"url": "a.com"}]

        async def search_b(query):
            return [{"url": "b.com"}]

        retrievers = [
            {"name": "bad_retriever", "search_func": search_a},
            {"name": "good_retriever", "search_func": search_b},
        ]
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure("bad_retriever", "error")

        results = await execute_with_fallback(retrievers, cb, "test")
        assert len(results) == 1
        assert results[0]["url"] == "b.com"

    @pytest.mark.asyncio
    async def test_continues_after_failure(self):
        async def failing_search(query):
            raise RetrieverError("API down")

        async def working_search(query):
            return [{"url": "works.com"}]

        retrievers = [
            {"name": "failing", "search_func": failing_search},
            {"name": "working", "search_func": working_search},
        ]
        cb = CircuitBreaker(failure_threshold=10)

        results = await execute_with_fallback(retrievers, cb, "test")
        assert len(results) == 1
        assert results[0]["url"] == "works.com"


class TestCircuitBreakerEdgeCases:
    """Edge case tests for circuit breaker boundary conditions.

    Subset: subset_opensource_tracking (auto_006)
    """

    def test_half_open_requires_multiple_successes(self):
        """With success_threshold=2, one success in half-open should NOT close the circuit."""
        import time
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1, success_threshold=2)
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")

        time.sleep(0.15)
        cb.can_execute("test")  # Triggers half-open

        cb.record_success("test")
        status = cb.get_status("test")
        assert status["state"] == "half_open", "Should remain half_open after 1 success when threshold is 2"

        cb.record_success("test")
        status = cb.get_status("test")
        assert status["state"] == "closed", "Should close after 2 consecutive successes"

    def test_half_open_failure_resets_success_count(self):
        """A failure in half-open should reset success_count and reopen."""
        import time
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1, success_threshold=3)
        cb.record_failure("test", "error")
        cb.record_failure("test", "error")

        time.sleep(0.15)
        cb.can_execute("test")  # half-open

        cb.record_success("test")  # 1 of 3
        cb.record_failure("test", "error")  # Reopen

        status = cb.get_status("test")
        assert status["state"] == "open"

        # After reopening, success_count should be 0
        time.sleep(0.15)
        cb.can_execute("test")  # half-open again

        # Now need full success_threshold again
        cb.record_success("test")
        status = cb.get_status("test")
        assert status["state"] == "half_open"

    def test_circuit_breaker_zero_failure_threshold(self):
        """With failure_threshold=0, circuit should never open from failures alone.
        (threshold check is >=, so 0 failures >= 0 would open immediately --
        but first failure sets failure_count to 1 which is >= 0.)"""
        cb = CircuitBreaker(failure_threshold=0, recovery_timeout=0.1)
        # Even before any failures, a new circuit is closed
        assert cb.can_execute("test") is True
        # After one failure with threshold=0, failure_count=1 >= 0 so it opens
        cb.record_failure("test", "error")
        # The implementation checks failure_count >= failure_threshold
        # So with threshold=0, even 1 failure opens it
        status = cb.get_status("test")
        assert status["state"] == "open"

    def test_record_success_on_fresh_circuit(self):
        """Recording success on a never-failed circuit should keep it closed."""
        cb = CircuitBreaker()
        cb.record_success("fresh")
        status = cb.get_status("fresh")
        assert status["state"] == "closed"
        assert status["total_successes"] == 1

    def test_exception_details_preserved(self):
        """ResearcherError should preserve the details dict."""
        err = ResearcherError("test", source="src", details={"code": 42, "retry": True})
        assert err.details["code"] == 42
        assert err.details["retry"] is True

    def test_retriever_error_inherits_source(self):
        """RetrieverError should set source from retriever_name."""
        err = RetrieverError("fail", retriever_name="tavily")
        assert err.source == "tavily"


class TestDefaultCircuitBreaker:
    """Tests for the module-level default circuit breaker."""

    def test_default_exists_and_configured(self):
        """default_circuit_breaker should be a CircuitBreaker with sensible defaults."""
        assert isinstance(default_circuit_breaker, CircuitBreaker)
        assert default_circuit_breaker.failure_threshold == 3
        assert default_circuit_breaker.recovery_timeout == 60

    def test_default_tracks_state(self):
        """default_circuit_breaker should track per-name state."""
        # Use a unique name to avoid cross-test pollution
        name = "test_default_retriever_unique"
        assert default_circuit_breaker.can_execute(name) is True
        for _ in range(3):
            default_circuit_breaker.record_failure(name, "timeout")
        assert default_circuit_breaker.can_execute(name) is False
