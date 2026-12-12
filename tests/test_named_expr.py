"""LocalPythonExecutor supports the walrus operator."""

from smolagents.local_python_executor import evaluate_python_code


def test_walrus_in_condition():
    result, _ = evaluate_python_code(
        """
if (n := 3) > 2:
    result = n
else:
    result = 0
""",
        static_tools={},
        state={},
    )
    assert result == 3


def test_walrus_in_comprehension():
    result, _ = evaluate_python_code(
        "result = [y for x in [1, 2, 3] if (y := x * 2) > 2]",
        static_tools={},
        state={},
    )
    assert result == [4, 6]
