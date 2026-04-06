"""Tests for the @retry_api decorator."""

import asyncio
import pytest
from gpt_researcher.errors import (
    retry_api,
    RetrieverError,
    SourceTimeoutError,
    ScrapingError,
    CircuitBreaker,
)


@pytest.fixture
def circuit_breaker():
    return CircuitBreaker(failure_threshold=2, recovery_timeout=1.0)


class TestRetryApiDecorator:
    @pytest.mark.asyncio
    async def test_succeeds_on_first_try(self):
        call_count = 0

        @retry_api(max_retries=3)
        async def succeed():
            nonlocal call_count
            call_count += 1
            return "ok"

        result = await succeed()
        assert result == "ok"
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_retries_on_transient_error(self):
        call_count = 0

        @retry_api(max_retries=3, base_delay=0.01, retry_on=(RetrieverError,))
        async def fail_twice():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RetrieverError("transient", retriever_name="test")
            return "recovered"

        result = await fail_twice()
        assert result == "recovered"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_non_retryable_error_propagates(self):
        @retry_api(max_retries=3, base_delay=0.01, retry_on=(RetrieverError,))
        async def raise_value_error():
            raise ValueError("not retryable")

        with pytest.raises(ValueError, match="not retryable"):
            await raise_value_error()

    @pytest.mark.asyncio
    async def test_exhausts_retries_then_raises(self):
        call_count = 0

        @retry_api(max_retries=2, base_delay=0.01, retry_on=(RetrieverError,))
        async def always_fail():
            nonlocal call_count
            call_count += 1
            raise RetrieverError("permanent", retriever_name="test")

        with pytest.raises(RetrieverError, match="permanent"):
            await always_fail()
        assert call_count == 3  # initial + 2 retries

    @pytest.mark.asyncio
    async def test_preserves_function_metadata(self):
        @retry_api()
        async def my_documented_func():
            """This is my docstring."""
            pass

        assert my_documented_func.__name__ == "my_documented_func"
        assert "docstring" in my_documented_func.__doc__

    @pytest.mark.asyncio
    async def test_circuit_breaker_integration(self, circuit_breaker):
        call_count = 0

        @retry_api(
            max_retries=0,
            base_delay=0.01,
            retry_on=(RetrieverError,),
            circuit_breaker=circuit_breaker,
            circuit_name="test_api",
        )
        async def flaky_api():
            nonlocal call_count
            call_count += 1
            raise RetrieverError("fail", retriever_name="test_api")

        # First call fails and records failure
        with pytest.raises(RetrieverError):
            await flaky_api()

        # Second call fails and opens the circuit (threshold=2)
        with pytest.raises(RetrieverError):
            await flaky_api()

        # Third call should be blocked by circuit breaker
        with pytest.raises(RetrieverError, match="Circuit breaker open"):
            await flaky_api()

        # Only 2 actual calls were made (3rd was blocked)
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_passes_arguments(self):
        @retry_api(max_retries=0)
        async def add(a: int, b: int) -> int:
            return a + b

        result = await add(3, b=4)
        assert result == 7

    @pytest.mark.asyncio
    async def test_scraper_error_retried(self):
        call_count = 0

        @retry_api(max_retries=1, base_delay=0.01)
        async def scrape():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ScrapingError("timeout", url="http://test.example")
            return "scraped"

        result = await scrape()
        assert result == "scraped"
        assert call_count == 2
