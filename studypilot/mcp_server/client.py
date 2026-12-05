"""MCP client: connects to the StudyPilot MCP server and turns its tools into
LangChain tools, so the agent can call them at runtime next to the local ones.

    python -m studypilot.mcp_server.client --list
    python -m studypilot.mcp_server.client --call make_study_plan '{"course":"IAS","days":2}'
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import Field, create_model

JSON_TYPES = {
    "string": (str, ...),
    "integer": (int, ...),
    "number": (float, ...),
    "boolean": (bool, ...),
    "array": (list, ...),
    "object": (dict, ...),
}


def _schema_to_model(name: str, schema: dict) -> type:
    """Turn an MCP tool JSON schema into a Pydantic model for LangChain."""
    fields: dict[str, Any] = {}
    required = set(schema.get("required", []))
    for prop, spec in (schema.get("properties") or {}).items():
        py_type = JSON_TYPES.get(str(spec.get("type", "string")), (str, ...))[0]
        default = ... if prop in required else None
        fields[prop] = (py_type | None if default is None else py_type, Field(default, description=spec.get("description", "")))
    return create_model(f"{name.title().replace('_', '')}Input", **fields)  # type: ignore[call-overload]


class MCPToolBridge:
    """Keeps one MCP session open on a background thread and exposes sync calls."""

    def __init__(self, command: str | None = None, args: list[str] | None = None):
        self.command = command or sys.executable
        self.args = args or ["-m", "studypilot.mcp_server.server"]
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._session: ClientSession | None = None
        self._tools: list[Any] = []
        self._error: BaseException | None = None

    # -- lifecycle ---------------------------------------------------------
    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except BaseException as exc:  # surface startup errors to start()
            self._error = exc
            self._ready.set()

    async def _serve(self) -> None:
        params = StdioServerParameters(command=self.command, args=self.args)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self._session = session
                self._tools = list((await session.list_tools()).tools)
                self._stop_event = asyncio.Event()
                self._ready.set()
                await self._stop_event.wait()

    def start(self) -> "MCPToolBridge":
        self._thread.start()
        if not self._ready.wait(timeout=30):
            raise RuntimeError("MCP server did not answer in 30s")
        if self._error is not None:
            raise RuntimeError(f"MCP server failed to start: {self._error}")
        return self

    def close(self) -> None:
        if self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        self._thread.join(timeout=10)

    # -- calls -------------------------------------------------------------
    def tool_names(self) -> list[str]:
        return [t.name for t in self._tools]

    def call_tool(self, name: str, arguments: dict) -> str:
        if self._session is None:
            raise RuntimeError("MCP bridge is not started")
        future = asyncio.run_coroutine_threadsafe(
            self._session.call_tool(name, arguments), self._loop
        )
        result = future.result(timeout=60)
        texts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
        return "\n".join(texts) if texts else json.dumps({"content": str(result.content)})

    def as_langchain_tools(self) -> list[BaseTool]:
        tools: list[BaseTool] = []
        for meta in self._tools:
            schema = getattr(meta, "inputSchema", None) or {"type": "object", "properties": {}}
            name = f"mcp_{meta.name}"

            def _run(_name=meta.name, **kwargs: Any) -> str:
                payload = {k: v for k, v in kwargs.items() if v is not None}
                try:
                    return self.call_tool(_name, payload)
                except Exception as exc:
                    return json.dumps({"error": f"MCP call failed: {exc.__class__.__name__}: {exc}"})

            tools.append(
                StructuredTool.from_function(
                    func=_run,
                    name=name,
                    description=f"[MCP] {meta.description or meta.name}",
                    args_schema=_schema_to_model(name, schema),
                )
            )
        return tools


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StudyPilot MCP client")
    parser.add_argument("--list", action="store_true", help="list the tools the server exposes")
    parser.add_argument("--call", nargs=2, metavar=("TOOL", "JSON_ARGS"), help="call one tool")
    args = parser.parse_args(argv)

    bridge = MCPToolBridge().start()
    try:
        print(f"connected to MCP server - tools: {bridge.tool_names()}")
        if args.call:
            tool, raw = args.call
            print(bridge.call_tool(tool, json.loads(raw))[:1200])
        elif args.list:
            for t in bridge._tools:
                print(f"- {t.name}: {(t.description or '').splitlines()[0]}")
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
