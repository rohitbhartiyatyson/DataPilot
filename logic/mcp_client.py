"""
MCP client: connect to the SQLite MCP server as subprocess, list tools, and call tools.
Uses mcp.client.stdio.stdio_client and ClientSession; provides sync wrappers for use from Streamlit.
"""
import asyncio
from pathlib import Path

import anyio
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = PROJECT_ROOT / "mcp_server" / "sqlite_server.py"


def _server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command="python",
        args=[str(SERVER_SCRIPT)],
        cwd=str(PROJECT_ROOT),
    )


async def _with_session(async_fn):
    """Run an async function with a single MCP session (connect, init, call fn, disconnect)."""
    params = _server_params()
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            return await async_fn(session)


async def _get_mcp_tools_async() -> list[dict]:
    """Connect to MCP server, list tools, return them in OpenAI tools JSON schema format."""
    async def _do(session):
        result = await session.list_tools()
        out = []
        for tool in result.tools:
            out.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema,
                },
            })
        return out
    return await _with_session(_do)


async def _call_mcp_tool_async(tool_name: str, tool_args: dict) -> str:
    """Connect to MCP server and execute the given tool; return result as string."""
    async def _do(session):
        result = await session.call_tool(tool_name, tool_args)
        if result.isError:
            return str(result.content) if result.content else "Tool error."
        parts = []
        for block in result.content or []:
            if hasattr(block, "text"):
                parts.append(block.text)
        return "\n".join(parts) if parts else ""
    return await _with_session(_do)


def get_mcp_tools() -> list[dict]:
    """Sync wrapper: fetch MCP tools in OpenAI schema format. Uses anyio with asyncio backend."""
    return anyio.run(_get_mcp_tools_async, backend="asyncio")


def call_mcp_tool(tool_name: str, tool_args: dict) -> str:
    """Sync wrapper: execute an MCP tool and return its result as string."""
    return anyio.run(
        _call_mcp_tool_async,
        tool_name,
        tool_args,
        backend="asyncio",
    )
