"""CLI --verbosity-level must reach the agent logger."""

import sys
from unittest.mock import patch

from smolagents import cli
from smolagents.models import ChatMessageStreamDelta, Model
from smolagents.monitoring import LogLevel


class OfflineModel(Model):
    model_id = "offline"

    def __init__(self):
        super().__init__()

    def generate_stream(self, messages, **kwargs):
        yield ChatMessageStreamDelta(content='<code>final_answer("done")</code>')


def test_verbosity_level_is_forwarded():
    seen = []
    original = cli.CodeAgent

    def capture(*args, **kwargs):
        seen.append(kwargs.get("verbosity_level"))
        return original(*args, **kwargs)

    with (
        patch.object(sys, "argv", ["smolagent", "Return done", "--verbosity-level", "0"]),
        patch.object(cli, "load_model", return_value=OfflineModel()),
        patch.object(cli, "TOOL_MAPPING", {}),
        patch.object(cli, "parse_arguments", return_value=cli.argparse.Namespace(
            prompt="Return done", tools=[], model_type="inference_client", model_id="x",
            provider=None, api_base=None, api_key=None, imports=[], action_type="code",
            verbosity_level=0,
        )),
        patch.object(cli, "CodeAgent", side_effect=capture),
    ):
        cli.main()

    assert seen == [LogLevel.ERROR]
