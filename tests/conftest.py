"""Conftest: pre-load fork modules to avoid __init__.py dependency chain.

The gpt_researcher/__init__.py imports GPTResearcher which pulls in the
entire dependency tree (langchain, json_repair, etc.). Our fork modules
(state, errors, quality) are self-contained. We register them in sys.modules
before pytest collection so test imports resolve without triggering __init__.
"""
import importlib.util
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

_FORK_MODULES = ["state", "errors", "quality"]
_PKG = "gpt_researcher"
_BASE = Path(__file__).resolve().parent.parent / _PKG

# Register the package itself as a namespace so sub-imports work
if _PKG not in sys.modules:
    import types
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = [str(_BASE)]
    pkg.__package__ = _PKG
    sys.modules[_PKG] = pkg

for name in _FORK_MODULES:
    fullname = f"{_PKG}.{name}"
    if fullname not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            fullname, _BASE / f"{name}.py"
        )
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[fullname] = mod
            spec.loader.exec_module(mod)


# ---------------------------------------------------------------------------
# Safety fixtures: prevent real API calls during tests
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _fake_api_keys(monkeypatch):
    """Set dummy API keys so no test accidentally hits a real provider."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")


@pytest.fixture(autouse=True)
def _block_httpx(monkeypatch):
    """Mock httpx.AsyncClient to prevent real HTTP calls in tests."""
    try:
        import httpx

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: mock_client)
    except ImportError:
        pass
