"""MethodChecker must record keyword-only args and list/starred targets."""

from smolagents.tools import Tool
from smolagents.tool_validation import validate_tool_attributes


def test_keyword_only_and_list_targets():
    class KwOnlyTool(Tool):
        name = "kw_only_tool"
        description = "Sums pairs."
        inputs = {"pairs": {"type": "array", "description": "pairs"}}
        output_type = "integer"

        def _total(self, pairs, *, start=0):
            total = start
            for [left, right] in pairs:
                total += left + right
            return total

        def forward(self, pairs):
            return self._total(pairs, start=1)

    validate_tool_attributes(KwOnlyTool)


def test_positional_only_and_starred_targets():
    class PosOnlyTool(Tool):
        name = "pos_only_tool"
        description = "Builds a list."
        inputs = {"items": {"type": "array", "description": "items"}}
        output_type = "array"

        def _collect(self, items, /):
            result = []
            for first, *rest in items:
                result.append((first, rest))
            return result

        def forward(self, items):
            return self._collect(items)

    validate_tool_attributes(PosOnlyTool)
