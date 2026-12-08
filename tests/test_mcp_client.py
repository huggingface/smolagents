import json
import sys
from textwrap import dedent

import pytest
from mcp import StdioServerParameters

from smolagents.mcp_client import MCPClient


@pytest.fixture
def echo_server_script():
    return dedent(
        '''
        from mcp.server.fastmcp import FastMCP

        mcp = FastMCP("Echo Server")

        @mcp.tool()
        def echo_tool(text: str) -> str:
            """Echo the input text"""
            return f"Echo: {text}"

        mcp.run()
        '''
    )


@pytest.fixture
def structured_output_server_script():
    return dedent(
        '''
        from mcp.server.fastmcp import FastMCP
        from typing import Any

        mcp = FastMCP("Structured Output Server")

        @mcp.tool()
        def user_info_tool(name: str) -> dict[str, Any]:
            """Get user information as structured data"""
            user_data = {
                "name": name,
                "age": 25,
                "email": f"{name.lower()}@example.com",
                "active": True
            }
            return user_data

        mcp.run()
        '''
    )


# Ignore FutureWarning about structured_output default value change: this test intentionally uses default behavior
@pytest.mark.filterwarnings("ignore:.*structured_output:FutureWarning")
def test_mcp_client_with_syntax(echo_server_script: str):
    """Test the MCPClient with the context manager syntax."""
    server_parameters = StdioServerParameters(command=sys.executable, args=["-c", echo_server_script])
    with MCPClient(server_parameters) as tools:
        assert len(tools) == 1
        assert tools[0].name == "echo_tool"
        assert tools[0].forward(**{"text": "Hello, world!"}) == "Echo: Hello, world!"


def test_mcp_client_with_structured_output(structured_output_server_script: str):
    """Test the MCPClient with structured_output=True parameter."""
    server_parameters = StdioServerParameters(command=sys.executable, args=["-c", structured_output_server_script])
    with MCPClient(server_parameters, structured_output=True) as tools:
        assert len(tools) == 1
        assert tools[0].name == "user_info_tool"
        assert tools[0].output_type == "object"  # Should be object due to outputSchema

        # Check the output schema {'additionalProperties': True, 'title': 'user_info_toolDictOutput', 'type': 'object'}
        assert tools[0].output_schema is not None
        schema = tools[0].output_schema
        assert isinstance(schema, dict)
        assert schema.get("type") == "object"

        # Test that structured output is properly parsed
        result = tools[0].forward(**{"name": "Alice"})
        assert isinstance(result, dict)
        assert result["name"] == "Alice"
        assert result["age"] == 25
        assert result["email"] == "alice@example.com"
        assert result["active"] is True


def test_mcp_client_without_structured_output(structured_output_server_script: str):
    """Test the MCPClient with structured_output=False (default) for comparison."""
    server_parameters = StdioServerParameters(command=sys.executable, args=["-c", structured_output_server_script])
    with MCPClient(server_parameters, structured_output=False) as tools:
        assert len(tools) == 1
        assert tools[0].name == "user_info_tool"
        assert tools[0].output_type == "object"

        # Test that output is returned as raw text
        result = tools[0].forward(**{"name": "Alice"})
        assert isinstance(result, str)
        # Should be JSON string, not parsed object
        parsed_result = json.loads(result)
        assert parsed_result["name"] == "Alice"


# Ignore FutureWarning about structured_output default value change: this test intentionally uses default behavior
@pytest.mark.filterwarnings("ignore:.*structured_output:FutureWarning")
def test_mcp_client_try_finally_syntax(echo_server_script: str):
    """Test the MCPClient with the try ... finally syntax."""
    server_parameters = StdioServerParameters(command=sys.executable, args=["-c", echo_server_script])
    mcp_client = MCPClient(server_parameters)
    try:
        tools = mcp_client.get_tools()
        assert len(tools) == 1
        assert tools[0].name == "echo_tool"
        assert tools[0].forward(**{"text": "Hello, world!"}) == "Echo: Hello, world!"
    finally:
        mcp_client.disconnect()


# Ignore FutureWarning about structured_output default value change: this test intentionally uses default behavior
@pytest.mark.filterwarnings("ignore:.*structured_output:FutureWarning")
def test_multiple_servers(echo_server_script: str):
    """Test the MCPClient with multiple servers."""
    server_parameters = [
        StdioServerParameters(command=sys.executable, args=["-c", echo_server_script]),
        StdioServerParameters(command=sys.executable, args=["-c", echo_server_script]),
    ]
    with MCPClient(server_parameters) as tools:
        assert len(tools) == 2
        assert tools[0].name == "echo_tool"
        assert tools[1].name == "echo_tool"
        assert tools[0].forward(**{"text": "Hello, world!"}) == "Echo: Hello, world!"
        assert tools[1].forward(**{"text": "Hello, world!"}) == "Echo: Hello, world!"


# ---------------------------------------------------------------------------
# Regression tests for issue #3420: MCPClient must not crash when an MCP tool's
# inputSchema has no "properties" key.  The MCP spec permits this for tools that
# take no arguments (e.g. ``{"type": "object", "additionalProperties": false}``),
# and several SDKs emit exactly that shape.
# ---------------------------------------------------------------------------

# MCP low-level server, same shape as the reproducer in issue #3420.
_NO_PROPS_SERVER = dedent(
    """
    import anyio
    import mcp.types as types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    server = Server("clock")

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(
                name="get_current_time",
                description="Returns the current server time",
                # No "properties" key — MCP spec says this is valid for
                # no-argument tools.
                inputSchema={"type": "object", "additionalProperties": False},
            )
        ]

    @server.call_tool()
    async def call_tool(name, arguments):
        return [types.TextContent(type="text", text="12:00")]

    async def main():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
    """
)


# MCP server mixing a no-properties tool and a normal tool with properties.
_MIXED_SERVER = dedent(
    """
    import anyio
    import mcp.types as types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    server = Server("mixed")

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(
                name="no_args",
                description="A no-argument tool",
                inputSchema={"type": "object", "additionalProperties": False},
            ),
            types.Tool(
                name="greet",
                description="A tool with one argument",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Name to greet"},
                    },
                    "required": ["name"],
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name, arguments):
        if name == "no_args":
            return [types.TextContent(type="text", text="done")]
        return [types.TextContent(type="text", text=f"hi, {arguments['name']}")]

    async def main():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
    """
)


@pytest.mark.filterwarnings("ignore:.*structured_output:FutureWarning")
def test_no_properties_schema_loads_and_calls():
    """A tool whose inputSchema has no "properties" key must still load and call."""
    server_params = StdioServerParameters(command=sys.executable, args=["-c", _NO_PROPS_SERVER])
    with MCPClient(server_params) as tools:
        assert len(tools) == 1
        tool = tools[0]
        assert tool.name == "get_current_time"
        # Empty inputs dict — no parameters expected.
        assert tool.inputs == {}
        # Calling with no kwargs should work.
        assert tool.forward() == "12:00"


@pytest.mark.filterwarnings("ignore:.*structured_output:FutureWarning")
def test_mixed_properties_and_no_properties_tools():
    """A server mixing both shapes of inputSchema must load every tool."""
    server_params = StdioServerParameters(command=sys.executable, args=["-c", _MIXED_SERVER])
    with MCPClient(server_params, structured_output=False) as tools:
        assert len(tools) == 2

        no_args = next(t for t in tools if t.name == "no_args")
        greet = next(t for t in tools if t.name == "greet")

        # No-properties tool → empty inputs dict, works with no args.
        assert no_args.inputs == {}
        assert no_args.forward() == "done"

        # Normal tool → keeps its properties intact.
        assert "name" in greet.inputs
        assert greet.inputs["name"]["type"] == "string"
        assert greet.forward(name="world") == "hi, world"
