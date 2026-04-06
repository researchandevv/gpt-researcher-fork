# GPT Researcher Fork — Resilient Research with Quality Metrics

This fork adds three capabilities to [gpt-researcher](https://github.com/assafelovic/gpt-researcher) that make autonomous research more reliable and measurable.

## What's Different

### Circuit Breaker for Retriever Failures

When a retriever (web search, academic source, etc.) fails repeatedly, the circuit breaker temporarily disables it instead of crashing the entire research pipeline. After a cooldown, it tests with a single request before re-enabling.

- Per-source failure tracking with configurable thresholds
- Exponential backoff on retries
- Graceful degradation: research continues with remaining sources
- Custom exception hierarchy for structured error handling

```python
from gpt_researcher.errors import CircuitBreaker, ResearcherError

breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=60)
```

### Research Quality Metrics

Quantitative assessment of research output quality, computed from research state:

- **Source diversity**: unique domains, retriever spread across sources
- **Claim coverage**: percentage of sub-questions actually answered
- **Contradiction detection**: flags disagreeing sources on the same claim
- **Confidence scoring**: per-claim confidence based on source agreement

```python
from gpt_researcher.quality import QualityMetrics

metrics = QualityMetrics.from_state(research_state)
print(f"Source diversity: {metrics.source_diversity:.2f}")
print(f"Claim coverage: {metrics.claim_coverage:.2f}")
print(f"Contradictions found: {len(metrics.contradictions)}")
```

### Research State Machine

Structured state transitions for the research pipeline, making it possible to pause, resume, inspect, and replay research at any stage.

### API Retry Decorator

Wraps async API calls with configurable retry logic (exponential backoff) so transient failures don't abort research mid-run.

```python
from gpt_researcher.errors import retry_api

@retry_api(max_retries=3, base_delay=1.0)
async def fetch_from_source(query: str):
    # Retries on timeout/network errors, propagates other exceptions
    ...
```

## CI

Tests run automatically on push/PR via GitHub Actions:
- Python 3.11, 3.12, 3.13 matrix
- Fork-specific tests always run (110 tests)
- Upstream-dependent tests gracefully skip when optional deps missing
- Flake8 linting on fork modules

```bash
make test   # local: pytest tests/ --timeout=30
make lint   # local: flake8 gpt_researcher/ --max-line-length=120
```

## Compatibility

This fork tracks upstream closely. All upstream features (multi-agent, LangGraph, MCP server, Docker deployment) work unchanged. The additions are new modules that do not modify existing code paths.

## Installation

```bash
# Clone the fork
git clone https://github.com/researchandevv/gpt-researcher-fork.git
cd gpt-researcher-fork

# Install
pip install -e .
```

## Tests

```bash
# Run fork-specific tests
pytest tests/test_errors.py tests/test_quality.py tests/test_state.py -v

# Run full test suite
pytest tests/ -v
```

## Upstream

Based on [assafelovic/gpt-researcher](https://github.com/assafelovic/gpt-researcher) (26K+ stars). See the upstream README.md for full documentation on configuration, multi-agent mode, and deployment options.
