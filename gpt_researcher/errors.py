"""Custom exceptions and circuit breaker for resilient error handling.

This module provides:
- Custom exception hierarchy for GPT Researcher errors
- Circuit breaker pattern to temporarily disable failing retrievers/sources
- Per-source retry with exponential backoff
- Graceful degradation when individual sources fail

The circuit breaker tracks consecutive failures per retriever. After N
failures, the retriever is temporarily disabled ("open" state). After a
cooldown period, it enters "half-open" state allowing a single test request.
If that succeeds, the circuit closes again; if it fails, it reopens.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Any, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


# -- Exception hierarchy --


class ResearcherError(Exception):
    """Base exception for all GPT Researcher errors.

    All custom exceptions in this module inherit from this class,
    allowing callers to catch any researcher-related error with
    a single except clause.
    """

    def __init__(self, message: str = "", source: str = "", details: dict | None = None):
        self.source = source
        self.details = details or {}
        super().__init__(message)


class RetrieverError(ResearcherError):
    """Error from a search retriever (e.g., API failure, auth error).

    Attributes:
        retriever_name: The name of the retriever that failed.
        status_code: HTTP status code if applicable.
    """

    def __init__(
        self,
        message: str = "",
        retriever_name: str = "",
        status_code: int | None = None,
        **kwargs,
    ):
        self.retriever_name = retriever_name
        self.status_code = status_code
        super().__init__(message, source=retriever_name, **kwargs)


class SourceTimeoutError(ResearcherError):
    """Timeout when accessing a source URL.

    Attributes:
        url: The URL that timed out.
        timeout_seconds: The timeout threshold that was exceeded.
    """

    def __init__(
        self, message: str = "", url: str = "", timeout_seconds: float = 0, **kwargs
    ):
        self.url = url
        self.timeout_seconds = timeout_seconds
        super().__init__(
            message or f"Timeout after {timeout_seconds}s accessing {url}",
            source=url,
            **kwargs,
        )


class ScrapingError(ResearcherError):
    """Error during web page scraping.

    Attributes:
        url: The URL that failed to scrape.
    """

    def __init__(self, message: str = "", url: str = "", **kwargs):
        self.url = url
        super().__init__(message, source=url, **kwargs)


class LLMError(ResearcherError):
    """Error from the LLM provider.

    Attributes:
        provider: The LLM provider name.
        model: The model that was being used.
    """

    def __init__(
        self, message: str = "", provider: str = "", model: str = "", **kwargs
    ):
        self.provider = provider
        self.model = model
        super().__init__(message, source=f"{provider}/{model}", **kwargs)


class ConfigurationError(ResearcherError):
    """Error in researcher configuration."""
    pass


# -- Circuit breaker --


class CircuitState(Enum):
    """States of the circuit breaker."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, requests blocked
    HALF_OPEN = "half_open"  # Testing if recovery happened


@dataclass
class CircuitStats:
    """Statistics for a single circuit.

    Attributes:
        name: Identifier for the circuit (e.g., retriever name).
        state: Current circuit state.
        failure_count: Consecutive failure count.
        success_count: Consecutive success count since last failure.
        total_failures: Lifetime failure count.
        total_successes: Lifetime success count.
        last_failure_time: Timestamp of last failure.
        last_success_time: Timestamp of last success.
        opened_at: When the circuit was last opened.
    """
    name: str = ""
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    total_failures: int = 0
    total_successes: int = 0
    last_failure_time: float = 0.0
    last_success_time: float = 0.0
    opened_at: float = 0.0


class CircuitBreaker:
    """Circuit breaker for retriever/source resilience.

    Tracks consecutive failures per named circuit. After `failure_threshold`
    consecutive failures, the circuit opens and blocks requests for
    `recovery_timeout` seconds. After the timeout, one test request is
    allowed (half-open state).

    Args:
        failure_threshold: Consecutive failures before opening circuit.
        recovery_timeout: Seconds to wait before half-open test.
        success_threshold: Consecutive successes in half-open to close.

    Example:
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60)

        if cb.can_execute("tavily"):
            try:
                result = await search_tavily(query)
                cb.record_success("tavily")
            except Exception as e:
                cb.record_failure("tavily", str(e))
        else:
            # Skip tavily, use fallback retriever
            pass
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        success_threshold: int = 2,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.success_threshold = success_threshold
        self._circuits: dict[str, CircuitStats] = {}

    def _get_circuit(self, name: str) -> CircuitStats:
        """Get or create a circuit by name.

        Args:
            name: The circuit identifier.

        Returns:
            The CircuitStats for this circuit.
        """
        if name not in self._circuits:
            self._circuits[name] = CircuitStats(name=name)
        return self._circuits[name]

    def can_execute(self, name: str) -> bool:
        """Check if a request can be made through this circuit.

        Args:
            name: The circuit identifier.

        Returns:
            True if the request should proceed, False if blocked.
        """
        circuit = self._get_circuit(name)

        if circuit.state == CircuitState.CLOSED:
            return True

        if circuit.state == CircuitState.OPEN:
            # Check if recovery timeout has passed
            if time.time() - circuit.opened_at >= self.recovery_timeout:
                circuit.state = CircuitState.HALF_OPEN
                logger.info(f"Circuit '{name}' entering half-open state for test request")
                return True
            return False

        if circuit.state == CircuitState.HALF_OPEN:
            # Allow one test request in half-open
            return True

        return False

    def record_success(self, name: str) -> None:
        """Record a successful request.

        Args:
            name: The circuit identifier.
        """
        circuit = self._get_circuit(name)
        circuit.total_successes += 1
        circuit.last_success_time = time.time()
        circuit.failure_count = 0

        if circuit.state == CircuitState.HALF_OPEN:
            circuit.success_count += 1
            if circuit.success_count >= self.success_threshold:
                circuit.state = CircuitState.CLOSED
                circuit.success_count = 0
                logger.info(f"Circuit '{name}' closed after recovery")
        else:
            circuit.state = CircuitState.CLOSED
            circuit.success_count = 0

    def record_failure(self, name: str, error: str = "") -> None:
        """Record a failed request.

        Args:
            name: The circuit identifier.
            error: Description of the error.
        """
        circuit = self._get_circuit(name)
        circuit.failure_count += 1
        circuit.total_failures += 1
        circuit.last_failure_time = time.time()
        circuit.success_count = 0

        if circuit.state == CircuitState.HALF_OPEN:
            # Failed during test -- reopen
            circuit.state = CircuitState.OPEN
            circuit.opened_at = time.time()
            logger.warning(f"Circuit '{name}' reopened after half-open failure: {error}")
        elif circuit.failure_count >= self.failure_threshold:
            circuit.state = CircuitState.OPEN
            circuit.opened_at = time.time()
            logger.warning(
                f"Circuit '{name}' opened after {circuit.failure_count} consecutive "
                f"failures: {error}"
            )

    def get_status(self, name: str) -> dict[str, Any]:
        """Get the status of a circuit.

        Args:
            name: The circuit identifier.

        Returns:
            Dictionary with circuit status details.
        """
        circuit = self._get_circuit(name)
        return {
            "name": circuit.name,
            "state": circuit.state.value,
            "failure_count": circuit.failure_count,
            "total_failures": circuit.total_failures,
            "total_successes": circuit.total_successes,
            "last_failure_time": circuit.last_failure_time,
            "last_success_time": circuit.last_success_time,
        }

    def get_all_statuses(self) -> list[dict[str, Any]]:
        """Get status of all tracked circuits.

        Returns:
            List of circuit status dictionaries.
        """
        return [self.get_status(name) for name in self._circuits]

    def reset(self, name: str) -> None:
        """Reset a circuit to closed state.

        Args:
            name: The circuit identifier.
        """
        if name in self._circuits:
            self._circuits[name] = CircuitStats(name=name)

    def reset_all(self) -> None:
        """Reset all circuits to closed state."""
        self._circuits.clear()


# -- Retry with exponential backoff --


async def retry_with_backoff(
    func: Callable,
    *args,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    backoff_factor: float = 2.0,
    retry_on: tuple[type[Exception], ...] = (Exception,),
    circuit_breaker: Optional[CircuitBreaker] = None,
    circuit_name: str = "",
    **kwargs,
) -> Any:
    """Execute an async function with exponential backoff retry.

    Args:
        func: The async function to execute.
        *args: Positional arguments for func.
        max_retries: Maximum number of retry attempts.
        base_delay: Initial delay between retries in seconds.
        max_delay: Maximum delay between retries in seconds.
        backoff_factor: Multiplier for delay on each retry.
        retry_on: Tuple of exception types to retry on.
        circuit_breaker: Optional CircuitBreaker instance.
        circuit_name: Name for the circuit breaker tracking.
        **kwargs: Keyword arguments for func.

    Returns:
        The return value of the function.

    Raises:
        The last exception if all retries are exhausted.
    """
    last_exception = None
    delay = base_delay

    for attempt in range(max_retries + 1):
        # Check circuit breaker
        if circuit_breaker and circuit_name:
            if not circuit_breaker.can_execute(circuit_name):
                raise RetrieverError(
                    f"Circuit breaker open for '{circuit_name}'",
                    retriever_name=circuit_name,
                )

        try:
            result = await func(*args, **kwargs)
            # Record success
            if circuit_breaker and circuit_name:
                circuit_breaker.record_success(circuit_name)
            return result

        except retry_on as e:
            last_exception = e
            # Record failure
            if circuit_breaker and circuit_name:
                circuit_breaker.record_failure(circuit_name, str(e))

            if attempt < max_retries:
                jitter = delay * 0.1  # 10% jitter
                actual_delay = min(delay + jitter, max_delay)
                logger.warning(
                    f"Attempt {attempt + 1}/{max_retries + 1} failed for "
                    f"'{circuit_name or func.__name__}': {e}. "
                    f"Retrying in {actual_delay:.1f}s..."
                )
                await asyncio.sleep(actual_delay)
                delay = min(delay * backoff_factor, max_delay)
            else:
                logger.error(
                    f"All {max_retries + 1} attempts failed for "
                    f"'{circuit_name or func.__name__}': {e}"
                )

    raise last_exception  # type: ignore[misc]


# -- Retry decorator --


def retry_api(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    backoff_factor: float = 2.0,
    retry_on: tuple[type[Exception], ...] = (
        RetrieverError, SourceTimeoutError, ScrapingError,
    ),
    circuit_breaker: Optional[CircuitBreaker] = None,
    circuit_name: str = "",
) -> Callable:
    """Decorator for async functions that call external APIs.

    Wraps the function with retry_with_backoff using the specified parameters.
    Preserves the original function's signature and docstring.

    Usage:
        @retry_api(max_retries=3, circuit_name="tavily")
        async def search_tavily(query: str) -> list[dict]:
            ...

    Args:
        max_retries: Maximum retry attempts.
        base_delay: Initial delay between retries in seconds.
        max_delay: Maximum delay cap.
        backoff_factor: Multiplier per retry.
        retry_on: Exception types that trigger a retry.
        circuit_breaker: Optional CircuitBreaker instance.
        circuit_name: Name for circuit breaker tracking.
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            return await retry_with_backoff(
                func,
                *args,
                max_retries=max_retries,
                base_delay=base_delay,
                max_delay=max_delay,
                backoff_factor=backoff_factor,
                retry_on=retry_on,
                circuit_breaker=circuit_breaker,
                circuit_name=circuit_name or func.__name__,
                **kwargs,
            )
        return wrapper
    return decorator


# -- Graceful degradation helper --


async def execute_with_fallback(
    retrievers: list[dict[str, Any]],
    circuit_breaker: CircuitBreaker,
    query: str,
) -> list[dict[str, Any]]:
    """Execute search across multiple retrievers with graceful degradation.

    Tries each retriever in order. If a retriever's circuit is open or it
    fails, moves to the next one. Collects results from all available
    retrievers.

    Args:
        retrievers: List of dicts with 'name' and 'search_func' keys.
            Each search_func is an async callable accepting a query string.
        circuit_breaker: CircuitBreaker instance for tracking failures.
        query: The search query.

    Returns:
        Aggregated list of search results from all successful retrievers.
    """
    all_results: list[dict[str, Any]] = []
    attempted = 0
    succeeded = 0

    for retriever in retrievers:
        name = retriever["name"]
        search_func = retriever["search_func"]

        if not circuit_breaker.can_execute(name):
            logger.info(f"Skipping '{name}' -- circuit breaker open")
            continue

        attempted += 1
        try:
            results = await retry_with_backoff(
                search_func,
                query,
                max_retries=2,
                base_delay=1.0,
                circuit_breaker=circuit_breaker,
                circuit_name=name,
                retry_on=(RetrieverError, SourceTimeoutError, Exception),
            )
            if results:
                all_results.extend(results)
                succeeded += 1
        except (RetrieverError, SourceTimeoutError, Exception) as e:
            logger.warning(f"Retriever '{name}' failed after retries: {e}")
            continue

    logger.info(
        f"Executed {attempted} retrievers, {succeeded} succeeded, "
        f"collected {len(all_results)} total results"
    )

    return all_results


# Module-level default circuit breaker for retriever resilience.
# Shared across deep_research.py and any other module that calls retrievers.
default_circuit_breaker = CircuitBreaker(
    failure_threshold=3,
    recovery_timeout=60,
    success_threshold=1,
)
