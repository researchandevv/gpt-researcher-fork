# Contributing to GPT Researcher (Fork)

This fork adds provenance tracking, quality metrics, and resilient error
handling to GPT Researcher. This guide explains how to extend these systems.
For general contribution mechanics (fork, branch, PR), see the upstream
project's workflow.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt  # if it exists
pytest tests/
```

## Architecture Overview

The fork adds three modules to the core `gpt_researcher/` package:

| Module       | Purpose                                | Lines |
|-------------|----------------------------------------|-------|
| `state.py`  | Research state machine + provenance    | ~540  |
| `quality.py`| Source diversity, contradictions, scoring| ~560  |
| `errors.py` | Exception hierarchy + circuit breaker  | ~460  |

These integrate alongside the existing agent flow without modifying core
logic. The `GPTResearcher` agent can optionally attach a `ResearchState`
to gain full observability.

## Extending the State Machine

The state machine in `state.py` tracks research phases from INITIALIZED
through COMPLETED. Each phase transition records provenance: which sources
were consulted, what claims were extracted, and how confidence was assigned.

### Adding a New Phase

1. Add the phase to the `ResearchPhase` enum:

```python
class ResearchPhase(Enum):
    INITIALIZED = "initialized"
    PLANNING = "planning"
    SEARCHING = "searching"
    SCRAPING = "scraping"
    ANALYZING = "analyzing"
    VALIDATING = "validating"    # <-- new phase
    SYNTHESIZING = "synthesizing"
    REPORTING = "reporting"
    COMPLETED = "completed"
    FAILED = "failed"
```

2. Define valid transitions. The state machine enforces that phases
   proceed in order. A new phase between ANALYZING and SYNTHESIZING
   means the transition table must allow ANALYZING -> VALIDATING
   and VALIDATING -> SYNTHESIZING.

3. Add any phase-specific record types (like `SourceRecord` or
   `ClaimRecord`) as dataclasses in the same module.

4. Write tests covering:
   - Valid transitions into and out of the new phase
   - Invalid transitions (e.g., jumping from INITIALIZED to VALIDATING)
   - Provenance records created during the phase

### Key State Machine Concepts

- **SourceRecord**: Tracks every URL consulted, including which retriever
  found it, the query used, content hash for deduplication, and status.
- **ClaimRecord**: Tracks individual claims extracted from sources, with
  confidence scores and supporting source IDs.
- **Provenance chain**: Each record links back to its causal predecessor,
  creating a DAG of how findings were reached.

## Adding a New Retriever

Retrievers live in `gpt_researcher/retrievers/`. Each retriever is a
subdirectory with an `__init__.py` and a main module.

### 1. Create the retriever directory

```
gpt_researcher/retrievers/your_service/
    __init__.py
    your_service.py
```

### 2. Implement the retriever class

```python
# gpt_researcher/retrievers/your_service/your_service.py
import os
from typing import Optional

class YourServiceSearch:
    """Search retriever for YourService API."""

    def __init__(self, query: str, **kwargs):
        self.query = query
        self.api_key = os.environ.get("YOUR_SERVICE_API_KEY")

    async def search(
        self, max_results: int = 10, **kwargs
    ) -> list[dict]:
        """
        Execute search and return results.

        Returns:
            List of dicts with at least 'href' and 'body' keys.
        """
        # Your API call here
        results = await self._call_api(self.query, max_results)
        return [
            {"href": r["url"], "body": r["snippet"]}
            for r in results
        ]
```

### 3. Register in `__init__.py`

Add the import and export to `gpt_researcher/retrievers/__init__.py`:

```python
from .your_service.your_service import YourServiceSearch
# Add to __all__ list
```

### 4. Add to the retriever factory

The agent selects retrievers by name. Register yours in the factory
(typically in `gpt_researcher/actions/` or the config system).

### 5. Wire up the circuit breaker

The circuit breaker in `errors.py` protects retrievers from cascading
failures. When a retriever fails consecutively, it is temporarily
disabled instead of blocking the entire research flow.

```python
from gpt_researcher.errors import CircuitBreaker, RetrieverError

# Create a circuit breaker for your retriever
breaker = CircuitBreaker(
    name="your_service",
    failure_threshold=3,      # open after 3 consecutive failures
    recovery_timeout=60.0,    # try again after 60 seconds
)

async def search_with_protection(query, max_results=10):
    if not breaker.allow_request():
        raise RetrieverError(
            "YourService circuit breaker is open",
            retriever_name="your_service",
        )
    try:
        results = await YourServiceSearch(query).search(max_results)
        breaker.record_success()
        return results
    except Exception as e:
        breaker.record_failure()
        raise RetrieverError(
            str(e), retriever_name="your_service"
        ) from e
```

### Circuit Breaker States

- **CLOSED** (normal): Requests pass through. Failures are counted.
- **OPEN** (after N failures): All requests are blocked. Timer starts.
- **HALF_OPEN** (after timeout): One test request allowed. Success closes
  the circuit; failure reopens it.

## Quality Metrics

`quality.py` provides `QualityAnalyzer` which computes:

- **Source diversity**: Unique domains, retriever spread, geographic
  distribution. A research report citing 5 sources from 1 domain is
  weaker than 5 sources from 5 domains.
- **Claim coverage**: What percentage of the research sub-questions
  received at least one supporting claim.
- **Contradiction detection**: Identifies pairs of claims that disagree,
  flagging them for human review or deeper investigation.
- **Confidence scoring**: Per-claim confidence based on source agreement
  (multiple independent sources = higher confidence).

### Using Quality Metrics

```python
from gpt_researcher.quality import QualityAnalyzer, QualityReport

analyzer = QualityAnalyzer()

# From a ResearchState instance
report: QualityReport = analyzer.analyze(research_state)

print(f"Source diversity: {report.source_diversity_score:.2f}")
print(f"Claim coverage: {report.claim_coverage:.0%}")
print(f"Contradictions: {len(report.contradictions)}")
```

### Adding a New Quality Metric

1. Add a computation method to `QualityAnalyzer`.
2. Add the result field to the `QualityReport` dataclass.
3. Write tests with known inputs that produce predictable scores.

## Error Handling

The exception hierarchy in `errors.py`:

```
ResearcherError (base)
  ├── RetrieverError      — search API failures
  ├── SourceTimeoutError  — URL scraping timeouts
  ├── QualityError        — quality threshold violations
  └── StateError          — invalid state transitions
```

When adding new error types, subclass `ResearcherError` so callers can
catch all researcher errors with a single `except ResearcherError`.

## Testing

```bash
pytest tests/                     # all tests
pytest tests/test_state.py        # state machine tests
pytest tests/test_quality.py      # quality metric tests
pytest tests/test_errors.py       # circuit breaker tests
```

When writing tests for new features:
- State transitions: test both valid and invalid paths.
- Retrievers: mock external API calls, test error handling.
- Quality metrics: use fixtures with known scores.
- Circuit breaker: test state transitions (closed -> open -> half-open -> closed).

## Pull Request Checklist

- [ ] Tests pass locally (`pytest tests/`)
- [ ] New retriever has circuit breaker protection
- [ ] State machine changes maintain valid transition ordering
- [ ] Quality metric changes include test fixtures with expected scores
- [ ] No API keys or credentials in test fixtures
- [ ] Module docstrings updated if public API changed
