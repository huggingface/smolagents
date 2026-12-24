import ast
from textwrap import dedent
from typing import Optional

import pytest

from smolagents.default_tools import (
    DuckDuckGoSearchTool,
    GoogleSearchTool,
    SpeechToTextTool,
    VisitWebpageTool,
    WebSearchTool,
)
from smolagents.tool_validation import MethodChecker, validate_tool_attributes
from smolagents.tools import Tool, tool


UNDEFINED_VARIABLE = "undefined_variable"


@pytest.mark.parametrize(
    "tool_class", [DuckDuckGoSearchTool, GoogleSearchTool, SpeechToTextTool, VisitWebpageTool, WebSearchTool]
)
def test_validate_tool_attributes_with_default_tools(tool_class):
    assert validate_tool_attributes(tool_class) is None, f"failed for {tool_class.name} tool"


class ValidTool(Tool):
    name = "valid_tool"
    description = "A valid tool"
    inputs = {"input": {"type": "string", "description": "input"}}
    output_type = "string"
    simple_attr = "string"
    dict_attr = {"key": "value"}

    def __init__(self, optional_param="default"):
        super().__init__()
        self.param = optional_param

    def forward(self, input: str) -> str:
        return input.upper()


@tool
def valid_tool_function(input: str) -> str:
    """A valid tool function.

    Args:
        input (str): Input string.
    """
    return input.upper()


@pytest.mark.parametrize("tool_class", [ValidTool, valid_tool_function.__class__])
def test_validate_tool_attributes_valid(tool_class):
    assert validate_tool_attributes(tool_class) is None


class InvalidToolName(Tool):
    name = "invalid tool name"
    description = "Tool with invalid name"
    inputs = {"input": {"type": "string", "description": "input"}}
    output_type = "string"

    def __init__(self):
        super().__init__()

    def forward(self, input: str) -> str:
        return input


class InvalidToolComplexAttrs(Tool):
    name = "invalid_tool"
    description = "Tool with complex class attributes"
    inputs = {"input": {"type": "string", "description": "input"}}
    output_type = "string"
    complex_attr = [x for x in range(3)]  # Complex class attribute

    def __init__(self):
        super().__init__()

    def forward(self, input: str) -> str:
        return input


class InvalidToolRequiredParams(Tool):
    name = "invalid_tool"
    description = "Tool with required params"
    inputs = {"input": {"type": "string", "description": "input"}}
    output_type = "string"

    def __init__(self, required_param, kwarg1=1):  # No default value
        super().__init__()
        self.param = required_param

    def forward(self, input: str) -> str:
        return input


class InvalidToolNonLiteralDefaultParam(Tool):
    name = "invalid_tool"
    description = "Tool with non-literal default parameter value"
    inputs = {"input": {"type": "string", "description": "input"}}
    output_type = "string"

    def __init__(self, default_param=UNDEFINED_VARIABLE):  # UNDEFINED_VARIABLE as default is non-literal
        super().__init__()
        self.default_param = default_param

    def forward(self, input: str) -> str:
        return input


class InvalidToolUndefinedNames(Tool):
    name = "invalid_tool"
    description = "Tool with undefined names"
    inputs = {"input": {"type": "string", "description": "input"}}
    output_type = "string"

    def forward(self, input: str) -> str:
        return UNDEFINED_VARIABLE  # Undefined name


@pytest.mark.parametrize(
    "tool_class, expected_error",
    [
        (
            InvalidToolName,
            "Class attribute 'name' must be a valid Python identifier and not a reserved keyword, found 'invalid tool name'",
        ),
        (InvalidToolComplexAttrs, "Complex attributes should be defined in __init__, not as class attributes"),
        (InvalidToolRequiredParams, "Parameters in __init__ must have default values, found required parameters"),
        (
            InvalidToolNonLiteralDefaultParam,
            "Parameters in __init__ must have literal default values, found non-literal defaults",
        ),
        (InvalidToolUndefinedNames, "Name 'UNDEFINED_VARIABLE' is undefined"),
    ],
)
def test_validate_tool_attributes_exceptions(tool_class, expected_error):
    with pytest.raises(ValueError, match=expected_error):
        validate_tool_attributes(tool_class)


class MultipleAssignmentsTool(Tool):
    name = "multiple_assignments_tool"
    description = "Tool with multiple assignments"
    inputs = {"input": {"type": "string", "description": "input"}}
    output_type = "string"

    def __init__(self):
        super().__init__()

    def forward(self, input: str) -> str:
        a, b = "1", "2"
        return a + b


def test_validate_tool_attributes_multiple_assignments():
    validate_tool_attributes(MultipleAssignmentsTool)


@tool
def tool_function_with_multiple_assignments(input: str) -> str:
    """A valid tool function.

    Args:
        input (str): Input string.
    """
    a, b = "1", "2"
    return input.upper() + a + b


@pytest.mark.parametrize("tool_instance", [MultipleAssignmentsTool(), tool_function_with_multiple_assignments])
def test_tool_to_dict_validation_with_multiple_assignments(tool_instance):
    tool_instance.to_dict()


class TestMethodChecker:
    def test_multiple_assignments(self):
        source_code = dedent(
            """
            def forward(self) -> str:
                a, b = "1", "2"
                return a + b
            """
        )
        method_checker = MethodChecker(set())
        method_checker.visit(ast.parse(source_code))
        assert method_checker.errors == []


class NestedDefTool(Tool):
    name = "nested_def_tool"
    description = "Tool with a nested helper function."
    inputs = {"payload": {"type": "string", "description": "text"}}
    output_type = "string"

    def forward(self, payload: str) -> str:
        def shout(text: str) -> str:
            return text.upper()

        return shout(payload)


def test_nested_def_keeps_enclosing_scope():
    assert validate_tool_attributes(NestedDefTool) is None


@tool
def lambda_body_tool(items: list, weight: float) -> float:
    """Weighted sum of a list.

    Args:
        items: numbers to weight
        weight: multiplier
    """
    return sum(map(lambda x: x * weight, items))


def test_lambda_body_keeps_enclosing_scope():
    assert lambda_body_tool.to_dict()


def test_nested_def_keyword_only_param_is_in_scope():
    source_code = dedent(
        """
        def forward(self, x):
            def inner(*, flag):
                return flag
            return inner(flag=x)
        """
    )
    method_checker = MethodChecker(set())
    method_checker.visit(ast.parse(source_code))
    assert method_checker.errors == []


def test_lambda_keyword_only_param_is_in_scope():
    source_code = dedent(
        """
        def forward(self, x):
            f = lambda *, flag: flag
            return f(flag=x)
        """
    )
    method_checker = MethodChecker(set())
    method_checker.visit(ast.parse(source_code))
    assert method_checker.errors == []


def test_nested_def_positional_only_param_is_in_scope():
    source_code = dedent(
        """
        def forward(self, x):
            def inner(flag, /, y):
                return flag + y
            return inner(x, x)
        """
    )
    method_checker = MethodChecker(set())
    method_checker.visit(ast.parse(source_code))
    assert method_checker.errors == []


def test_inner_scope_args_do_not_leak():
    source_code = dedent(
        """
        def forward(self, x):
            def inner(y):
                return y
            return inner(x) + y
        """
    )
    method_checker = MethodChecker(set())
    method_checker.visit(ast.parse(source_code))
    assert any("Name 'y' is undefined." in error for error in method_checker.errors)
    assert not any("Name 'inner' is undefined." in error for error in method_checker.errors)


def test_undefined_names_in_decorators_and_return_annotations_still_reported():
    # Regression guard for the scope-stack handlers: generic_visit used to
    # walk decorator_list and returns; the nested-scope handlers must keep
    # checking them (both evaluate in the enclosing scope).
    source_code = dedent(
        """
        import functools


        @not_a_real_decorator
        def forward(self, items: list) -> MissingReturn:
            return items
        """
    )
    method_checker = MethodChecker(set())
    method_checker.visit(ast.parse(source_code))
    assert any("Name 'not_a_real_decorator' is undefined." in error for error in method_checker.errors)
    assert any("Name 'MissingReturn' is undefined." in error for error in method_checker.errors)


def test_undefined_names_in_nested_def_decorators_and_return_annotation_reported():
    source_code = dedent(
        """
        def forward(self, x):
            @missing_dec
            def inner(y: MissingAnn) -> MissingRet:
                return y
            return inner(x)
        """
    )
    method_checker = MethodChecker(set())
    method_checker.visit(ast.parse(source_code))
    assert any("Name 'missing_dec' is undefined." in error for error in method_checker.errors)
    assert any("Name 'MissingRet' is undefined." in error for error in method_checker.errors)
    # Parameter annotations are not checked, matching main's visit_arguments.
    assert not any("Name 'MissingAnn' is undefined." in error for error in method_checker.errors)


@tool
def greet(name: Optional[str] = None) -> str:
    """Greet someone.

    Args:
        name: who to greet
    """
    return f"Hello {name}"


def test_undefined_name_in_parameter_annotation_not_reported():
    # Regression guard for a supported pattern: `Optional` is intentionally
    # undefined here, and main's visit_arguments never looked inside
    # parameters, so this tool must still validate.
    assert greet.to_dict()
