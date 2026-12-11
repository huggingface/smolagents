# coding=utf-8
# Copyright 2024 HuggingFace Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from smolagents.agents import CodeAgent, ToolCallingAgent
from smolagents.local_python_executor import evaluate_python_code
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole, Model
from smolagents.tools import Tool, tool


class ReturnDirectTool(Tool):
    name = "return_direct_tool"
    description = "A tool that returns its output directly as the final answer."
    inputs = {"value": {"type": "string", "description": "The value to return."}}
    output_type = "string"
    return_direct = True

    def forward(self, value: str) -> str:
        return value


class NormalTool(Tool):
    name = "normal_tool"
    description = "A normal tool."
    inputs = {"value": {"type": "string", "description": "A value."}}
    output_type = "string"

    def forward(self, value: str) -> str:
        return value


def _tool_call_response(tool_name: str, arguments: dict, call_id: str = "call_1") -> ChatMessage:
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[
            ChatMessageToolCall(
                id=call_id,
                type="function",
                function=ChatMessageToolCallFunction(name=tool_name, arguments=arguments),
            )
        ],
    )


class FakeToolCallModelSingleCall(Model):
    """Always returns a single tool call to the tool name given at init."""

    def __init__(self, tool_name: str, arguments: dict):
        super().__init__()
        self.tool_name = tool_name
        self.arguments = arguments
        self.call_count = 0

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        self.call_count += 1
        return _tool_call_response(self.tool_name, self.arguments)


class FakeToolCallModelThenFinalAnswer(Model):
    """First call uses a normal tool, second call returns the final answer."""

    def __init__(self):
        super().__init__()
        self.call_count = 0

    def generate(self, messages, tools_to_call_from=None, stop_sequences=None):
        self.call_count += 1
        if self.call_count == 1:
            return _tool_call_response("normal_tool", {"value": "intermediate"})
        return _tool_call_response("final_answer", {"answer": "done"})


class FakeCodeModelReturnDirect(Model):
    """Returns code calling the return_direct tool."""

    def generate(self, messages, stop_sequences=None):
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="""
Thought: The tool output is the answer.
<code>
return_direct_tool(value="direct result")
</code>
""",
        )


class FakeCodeModelNormalThenFinal(Model):
    """First step calls a normal tool, second step calls final_answer."""

    def __init__(self):
        super().__init__()
        self.call_count = 0

    def generate(self, messages, stop_sequences=None):
        self.call_count += 1
        if self.call_count == 1:
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content="""
Thought: I will call the normal tool first.
<code>
result = normal_tool(value="intermediate")
</code>
""",
            )
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content="""
Thought: I can now answer.
<code>
final_answer("done")
</code>
""",
        )


class TestReturnDirectToolCallingAgent:
    def test_return_direct_tool_output_is_final(self):
        """When a return_direct tool is called, its output is the agent's final answer."""
        model = FakeToolCallModelSingleCall("return_direct_tool", {"value": "direct result"})
        agent = ToolCallingAgent(tools=[ReturnDirectTool()], model=model, max_steps=3)
        result = agent.run("Return something directly")

        assert result == "direct result"
        # The model is only called once: no extra LLM call to rewrite the answer.
        assert model.call_count == 1

    def test_normal_tool_not_final(self):
        """A tool without return_direct does not produce a final answer: the model is called again."""
        model = FakeToolCallModelThenFinalAnswer()
        agent = ToolCallingAgent(tools=[NormalTool()], model=model, max_steps=5)
        result = agent.run("Do something normal")

        assert result == "done"
        assert model.call_count == 2

    def test_multiple_tools_one_return_direct(self):
        """When mixing return_direct and normal tools, only return_direct triggers final answer."""
        model = FakeToolCallModelSingleCall("return_direct_tool", {"value": "early exit"})
        agent = ToolCallingAgent(tools=[ReturnDirectTool(), NormalTool()], model=model, max_steps=3)
        result = agent.run("Use tools")

        assert result == "early exit"

    def test_return_direct_attribute_default(self):
        """Tools have return_direct=False by default."""
        assert NormalTool().return_direct is False

    def test_return_direct_validation_rejects_non_bool(self):
        """return_direct must be a bool; non-bool values are rejected at validation time."""
        with pytest.raises(TypeError, match="return_direct should have type bool"):

            class BadTool(Tool):
                name = "bad_tool"
                description = "Bad tool."
                inputs = {"x": {"type": "string", "description": "x"}}
                output_type = "string"
                return_direct = "yes"

                def forward(self, x: str) -> str:
                    return x

            BadTool()

    def test_tool_decorator_return_direct(self):
        """@tool(return_direct=True) sets the flag; bare @tool leaves the default False."""

        @tool(return_direct=True)
        def direct_tool(value: str) -> str:
            """Return the value directly.

            Args:
                value: The value to return.
            """
            return value

        assert direct_tool.return_direct is True

        @tool
        def plain_tool(value: str) -> str:
            """Return the value.

            Args:
                value: The value to return.
            """
            return value

        assert plain_tool.return_direct is False

        model = FakeToolCallModelSingleCall("direct_tool", {"value": "decorated"})
        agent = ToolCallingAgent(tools=[direct_tool], model=model, max_steps=3)
        assert agent.run("Return something directly") == "decorated"


class TestReturnDirectCodeAgent:
    def test_code_agent_return_direct_tool_output_is_final(self):
        """In a CodeAgent, calling a return_direct tool short-circuits to the final answer."""
        agent = CodeAgent(tools=[ReturnDirectTool()], model=FakeCodeModelReturnDirect(), max_steps=3)
        result = agent.run("Return something directly")

        assert result == "direct result"

    def test_code_agent_normal_tool_not_final(self):
        """In a CodeAgent, a normal tool's output goes back to the model, not to the final answer."""
        model = FakeCodeModelNormalThenFinal()
        agent = CodeAgent(tools=[NormalTool()], model=model, max_steps=5)
        result = agent.run("Do something normal")

        assert result == "done"
        assert model.call_count == 2


class TestReturnDirectExecutor:
    def test_evaluate_python_code_return_direct(self):
        """evaluate_python_code flags a return_direct tool call as a final answer."""
        output, is_final_answer = evaluate_python_code(
            'my_tool(value="hello")',
            static_tools={"my_tool": lambda value: value, "final_answer": lambda answer: answer},
            return_direct_tool_names={"my_tool"},
        )
        assert output == "hello"
        assert is_final_answer is True

    def test_evaluate_python_code_normal_tool_not_final(self):
        """Without the flag, the same call is not a final answer."""
        output, is_final_answer = evaluate_python_code(
            'my_tool(value="hello")',
            static_tools={"my_tool": lambda value: value, "final_answer": lambda answer: answer},
        )
        assert output == "hello"
        assert is_final_answer is False


class TestReturnDirectSerialization:
    @pytest.mark.parametrize("direct", [False, True])
    def test_decorated_return_direct_serialization_roundtrip(self, direct):
        """@tool(return_direct=...) survives to_dict() -> from_dict() round-trip without IndentationError."""

        @tool(return_direct=direct)
        def echo(value: str) -> str:
            """Echo a value.

            Args:
                value: The value to echo.
            """
            return value

        serialized = echo.to_dict()
        compile(serialized["code"], "saved_tool.py", "exec")
        restored = Tool.from_dict(serialized)
        assert restored.return_direct is direct
        assert restored("payload") == "payload"

    def test_subclass_return_direct_serialization_roundtrip(self):
        """A Tool subclass with return_direct=True preserves the flag across to_dict() -> from_dict()."""
        serialized = ReturnDirectTool().to_dict()
        compile(serialized["code"], "saved_tool.py", "exec")
        restored = Tool.from_dict(serialized)
        assert restored.return_direct is True
        assert restored("payload") == "payload"
