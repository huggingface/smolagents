"""A truncated final_answer JSON fragment must not become the answer."""

from unittest.mock import MagicMock

import pytest

from smolagents import ToolCallingAgent
from smolagents.memory import ActionStep
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole
from smolagents.utils import AgentToolCallError


def _message(arguments):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[
            ChatMessageToolCall(
                id="c1",
                type="function",
                function=ChatMessageToolCallFunction(name="final_answer", arguments=arguments),
            )
        ],
    )


def test_truncated_json_fragment_is_rejected():
    agent = ToolCallingAgent(tools=[], model=MagicMock(), verbosity_level=-1)
    step = ActionStep(step_number=1, timing="mock", model_output="")

    with pytest.raises(AgentToolCallError, match="incomplete final_answer"):
        list(agent.process_tool_calls(_message('{"answer": "Order 42 is currently in'), step))


def test_plain_scalar_final_answer_still_works():
    agent = ToolCallingAgent(tools=[], model=MagicMock(), verbosity_level=-1)
    step = ActionStep(step_number=1, timing="mock", model_output="")

    outputs = list(agent.process_tool_calls(_message("image.png"), step))

    assert outputs[-1].output == "image.png"
