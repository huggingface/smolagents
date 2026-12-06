"""Tool.save must round-trip string attributes exactly."""

import importlib.util

from smolagents import Tool
from smolagents.utils import instance_to_source


class SavedValueTool(Tool):
    name = "saved_value_tool"
    description = "Return saved text."
    inputs = {}
    output_type = "string"
    message = "default"

    def forward(self) -> str:
        return self.message


def _roundtrip(value, tmp_path):
    SavedValueTool.message = value
    source = instance_to_source(SavedValueTool(), base_cls=Tool)
    path = tmp_path / "tool.py"
    path.write_text(source, encoding="utf8")
    spec = importlib.util.spec_from_file_location("saved_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SavedValueTool().message


def test_emoji_roundtrip(tmp_path):
    assert _roundtrip("\U0001f600", tmp_path) == "\U0001f600"


def test_multiline_backslash_roundtrip(tmp_path):
    value = "First\nC:\\new\\test"
    result = _roundtrip(value, tmp_path)
    assert result == value
    assert "\nC:\\new\\test" in result
