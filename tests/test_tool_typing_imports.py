"""Exported tool code must import every typing name its signature uses."""

from smolagents.tools import _typing_import_for


class OptionalTool:
    def forward(self, city: str, unit: __import__("typing").Optional[str] = None) -> str:
        return city


class LiteralTool:
    def forward(self, mode: __import__("typing").Literal["fast", "deep"] = "fast") -> str:
        return mode


def test_optional_signature():
    assert "Optional" in _typing_import_for(OptionalTool.forward)


def test_literal_signature():
    assert "Literal" in _typing_import_for(LiteralTool.forward)
