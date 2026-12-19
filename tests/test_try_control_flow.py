"""return/break/continue inside try must not be swallowed by except Exception."""

from smolagents import LocalPythonExecutor


def run(code: str):
    executor = LocalPythonExecutor([])
    executor(code)
    return executor.state


def test_return_inside_try_is_not_swallowed():
    state = run(
        """
def f():
    try:
        return 42
    except Exception:
        return -1
result = f()
"""
    )
    assert state["result"] == 42


def test_break_inside_try_leaves_loop():
    state = run(
        """
count = 0
for i in [0, 1, 2, 3, 4]:
    try:
        break
    except Exception:
        pass
    count += 1
"""
    )
    assert state["count"] == 0


def test_continue_inside_try_still_continues():
    state = run(
        """
seen = []
for i in [0, 1, 2]:
    try:
        continue
    except Exception:
        pass
    seen.append(i)
"""
    )
    assert state["seen"] == []
