"""Timeout must return to the caller without joining the worker thread."""

import time

import pytest

from smolagents.local_python_executor import evaluate_python_code


def test_timeout_returns_before_worker_finishes():
    start = time.monotonic()
    with pytest.raises(Exception, match="maximum execution time"):
        evaluate_python_code(
            "import time\ntime.sleep(3)",
            authorized_imports=["time"],
            timeout_seconds=0.2,
        )
    elapsed = time.monotonic() - start
    assert elapsed < 1.5, f"timeout took {elapsed:.1f}s; it joined the worker thread"
