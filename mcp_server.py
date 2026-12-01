"""Read-only MCP access to the same in-process research registry."""
import argparse
import asyncio
import inspect
import os
import sys
from functools import partial
from typing import Any

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools import Tool
from mcp.server.stdio import stdio_server
from mcp.types import ToolAnnotations

from common.backtesting import ENGINE_VERSION
from common.text_to_sql import SEMANTIC_VIEW_DDL
from common.tools import get_tool_registry


def _mcp_tool(definition):
    async def invoke(**kwargs):
        return await anyio.to_thread.run_sync(partial(definition.invoke, kwargs))

    # FastMCP uses the signature to turn protocol arguments into call kwargs.
    parameters = [
        inspect.Parameter(
            name, inspect.Parameter.KEYWORD_ONLY, annotation=field.annotation,
            default=inspect.Parameter.empty if field.is_required() else field.default,
        )
        for name, field in definition.arguments_model.model_fields.items()
    ]
    invoke.__signature__ = inspect.Signature(parameters, return_annotation=dict[str, Any])
    tool = Tool.from_function(
        invoke, name=definition.name, description=definition.description,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True),
        structured_output=True,
    )
    # The registry includes constraints and nested models absent from the signature.
    tool.parameters = definition.schema
    return tool


def create_server(*, host='127.0.0.1', port=8000, registry=None):
    registry = registry if registry is not None else get_tool_registry()
    server = FastMCP('Portfolio Pulse', host=host, port=port,
                     tools=[_mcp_tool(definition) for definition in registry.values()])

    @server._mcp_server.call_tool()
    async def call_validated_tool(name, arguments):
        # Preserve strictness before FastMCP's signature parser can coerce inputs.
        model = registry[name].arguments_model
        validated = model.model_validate(arguments, strict=True)
        return await server.call_tool(name, validated.model_dump(mode='json'))

    @server.resource('portfolio://schema/views')
    def views_schema() -> str:
        return SEMANTIC_VIEW_DDL

    @server.resource('portfolio://meta/engine-version')
    def engine_version() -> str:
        return ENGINE_VERSION

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--http', action='store_true', help='Serve Streamable HTTP instead of stdio')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--check', action='store_true', help='List registered tools and exit')
    args = parser.parse_args()
    registry = get_tool_registry()
    server = create_server(host=args.host, port=args.port, registry=registry)
    if args.check:
        print('\n'.join(tool.name for tool in asyncio.run(server.list_tools())))
        return
    if args.http:
        server.run(transport='streamable-http')
    else:
        # Preserve a dedicated protocol stream while library diagnostics use stderr.
        with os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8', buffering=1) as protocol_stdout:
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

            async def run_stdio():
                async with stdio_server(stdout=anyio.wrap_file(protocol_stdout)) as (reader, writer):
                    await server._mcp_server.run(
                        reader, writer, server._mcp_server.create_initialization_options(),
                    )

            asyncio.run(run_stdio())


if __name__ == '__main__':
    main()
