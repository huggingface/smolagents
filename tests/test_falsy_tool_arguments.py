"""Falsy scalar tool arguments must not be replaced by an empty dict."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from smolagents import ToolCallingAgent, tool
from smolagents.memory import ActionStep
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole


@tool
def echo_flag(flag: Any) -> str:
    """Return the flag received.

    Args:
        flag: The value to echo.
    """
    return f"flag={flag!r}"


@pytest.mark.parametrize("value", [False, 0, ""])
def test_process_tool_calls_keeps_falsy_scalar(value):
    agent = ToolCallingAgent(tools=[echo_flag], model=MagicMock())
    message = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[
            ChatMessageToolCall(
                id="call_1",
                type="function",
                function=ChatMessageToolCallFunction(name="echo_flag", arguments=value),
            )
        ],
    )
    step = ActionStep(step_number=1, timing="mock", model_output="")

    outputs = list(agent.process_tool_calls(message, step))

    results = [o.output for o in outputs if hasattr(o, "output")]
    assert results == [f"flag={value!r}"]
