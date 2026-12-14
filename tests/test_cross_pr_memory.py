"""Cross-PR tests for ToolCallingAgent.process_tool_calls, with real worker threads."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock

import pytest

from smolagents.agents import ToolCall, ToolCallingAgent, ToolOutput
from smolagents.memory import ActionStep
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole
from smolagents.monitoring import LogLevel, Timing
from smolagents.tools import Tool
from smolagents.utils import AgentToolExecutionError


TIMEOUT = 5


@pytest.mark.parametrize("ids", [("same", "same"), ("", ""), ("z", "a")], ids=["duplicate", "empty", "distinct"])
@pytest.mark.parametrize("mode", ["drain", "completed", "shutdown", "failure-close", "failure-raise"])
def test_cross_pr_memory(monkeypatch, ids, mode):
    failure = mode.startswith("failure")
    plan = [("A", ids[0]), ("B", ids[1])]
    if failure:
        plan.append(("C", "fail"))
    step = ActionStep(step_number=1, timing=Timing(start_time=0), observations="prior\n")
    started, release_a, release_c = Event(), Event(), Event()
    executions, futures, shutdown_states = [], {}, []

    def snapshot():
        return [(call.arguments["item"], call.id) for call in step.tool_calls or []]

    class Echo(Tool):
        name = "echo"
        description = "Return one label."
        inputs = {"item": {"type": "string", "description": "Label"}}
        output_type = "string"

        def forward(self, item):
            executions.append((item, snapshot()))
            if item == "A":
                started.set()
                if not release_a.wait(TIMEOUT):
                    raise TimeoutError("A was not released")
            if item == "C":
                if not release_c.wait(TIMEOUT):
                    raise TimeoutError("C was not released")
                raise ValueError("C failed")
            return item

    class ObservedPool(ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            futures[args[-1].arguments["item"]] = future
            return future

        def shutdown(self, wait=True, **kwargs):
            if "A" in futures:
                shutdown_states.append((wait, futures["A"].done()))
            release_a.set()
            super().shutdown(wait=wait, **kwargs)

    monkeypatch.setattr("smolagents.agents.ThreadPoolExecutor", ObservedPool)
    model = MagicMock()
    model.generate.return_value = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[
            ChatMessageToolCall(
                id=identifier,
                type="function",
                function=ChatMessageToolCallFunction(name="echo", arguments={"item": item}),
            )
            for item, identifier in plan
        ],
    )
    agent = ToolCallingAgent(tools=[Echo()], model=model, max_tool_threads=3, verbosity_level=LogLevel.OFF)
    stream = agent.process_tool_calls(model.generate([]), step)
    try:
        for item, identifier in plan:
            assert next(stream) == ToolCall(name="echo", arguments={"item": item}, id=identifier)
        first = next(stream)
        assert isinstance(first, ToolOutput)
        assert (first.output, first.id) == ("B", ids[1])
        # Freeze evidence now, assert after shutdown so a missing write cannot mask a second defect.
        at_yield = (snapshot(), step.observations)
        if "A" in futures:
            assert started.wait(TIMEOUT)
            assert futures["A"].running()
        if mode == "drain":
            release_a.set()
            remaining = [(output.output, output.id) for output in stream]
        elif mode == "completed":
            release_a.set()
            if "A" in futures:
                assert futures["A"].result(timeout=TIMEOUT).output == "A"
                assert futures["A"].done()
            stream.close()
        elif mode == "shutdown":
            stream.close()
        else:
            release_c.set()
            assert isinstance(futures["C"].exception(timeout=TIMEOUT), AgentToolExecutionError)
            if mode == "failure-close":
                stream.close()
            else:
                with pytest.raises(AgentToolExecutionError, match="C failed") as exc:
                    next(stream)
                assert isinstance(exc.value.__cause__, ValueError)
    finally:
        release_a.set()
        release_c.set()
        stream.close()

    if "A" in futures:
        assert futures["A"].done()
        assert futures["A"].result(timeout=TIMEOUT).output == "A"

    actual = {
        "executed": sorted(item for item, _ in executions),
        "shutdown (wait, A done)": shutdown_states,
        "final plan": snapshot(),
        "final observations": step.observations,
    }
    expected = {
        "executed": [item for item, _ in plan],
        "shutdown (wait, A done)": [(True, mode in ("completed", "drain"))],
        "final plan": plan,
        "final observations": "prior\nA\nB",
    }
    if mode == "drain":
        actual["remaining"] = remaining
        expected["remaining"] = [("A", ids[0])]
    else:
        actual["planned before execution"] = all(calls == plan for _, calls in executions)
        expected["planned before execution"] = True
        actual["at B"] = at_yield
        expected["at B"] = (plan, "prior\nB")
    assert actual == expected
