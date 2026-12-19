"""Use an external MCP server's tools (e.g. BioLit MCP) inside the Claude tool loop.

The runner is synchronous and multi-threaded, while the MCP client is async. One
background event loop owns a single long-lived stdio session; worker threads submit
calls to it through a queue. Outputs are third-party text and are wrapped as untrusted.

    source = MCPToolSource.from_env()           # BIOLIT_MCP_COMMAND="uvx biolit-mcp" (example)
    source.start(); ...; source.close()
"""

from __future__ import annotations

import asyncio
import os
import shlex
import threading
from concurrent.futures import Future
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

DEFAULT_ALLOW = ("search_pubmed", "get_abstracts", "lookup_gene")


class MCPToolSource:
    def __init__(self, command: list[str], prefix: str = "biolit_", allow: tuple[str, ...] | None = DEFAULT_ALLOW,
                 env: dict[str, str] | None = None, label: str = "biolit", timeout_s: float = 60.0,
                 max_chars: int = 8000):
        if not command:
            raise ValueError("empty MCP server command")
        self.command, self.prefix, self.allow, self.env = command, prefix, allow, env
        self.label, self.timeout_s, self.max_chars = label, timeout_s, max_chars
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue | None = None
        self._ready: Future = Future()
        self._thread: threading.Thread | None = None
        self.tools: list[dict] = []

    @classmethod
    def from_env(cls, var: str = "BIOLIT_MCP_COMMAND", **kw) -> "MCPToolSource":
        cmd = os.environ.get(var, "").strip()
        if not cmd:
            raise RuntimeError(f"Set {var} to the command that starts the MCP server, e.g. "
                               f'{var}="python -m biolit_mcp" (use the command from your MCP client config).')
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=False)
        lex.whitespace_split, lex.commenters = True, ""
        if os.name == "nt":
            lex.escape = ""  # backslashes are path separators on Windows, not escapes
        return cls(list(lex), **kw)

    # ---------- lifecycle ----------
    def start(self) -> "MCPToolSource":
        self._thread = threading.Thread(target=self._run, name=f"mcp-{self.label}", daemon=True)
        self._thread.start()
        self.tools = self._ready.result(timeout=self.timeout_s)
        return self

    def close(self) -> None:
        if self._loop and self._queue:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
        if self._thread:
            self._thread.join(timeout=10)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        try:
            self._loop.run_until_complete(self._main())
        except Exception as e:  # surface startup failures to start()
            if not self._ready.done():
                self._ready.set_exception(e)
        finally:
            self._loop.close()

    async def _main(self) -> None:
        self._queue = asyncio.Queue()
        params = StdioServerParameters(command=self.command[0], args=self.command[1:],
                                       env={**os.environ, **(self.env or {})})
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            defs = [{"name": self.prefix + t.name,
                     "description": f"[{self.label}] {t.description or ''}".strip(),
                     "input_schema": t.input_schema}
                    for t in listed.tools if self.allow is None or t.name in self.allow]
            self._ready.set_result(defs)
            while (item := await self._queue.get()) is not None:
                name, args, fut = item
                try:
                    res = await session.call_tool(name, args, read_timeout_seconds=self.timeout_s)
                    fut.set_result(res)
                except Exception as e:
                    fut.set_exception(e)

    # ---------- calls ----------
    def owns(self, tool_name: str) -> bool:
        return tool_name.startswith(self.prefix) and any(t["name"] == tool_name for t in self.tools)

    def call(self, tool_name: str, args: dict[str, Any]) -> str:
        if not (self._loop and self._queue):
            raise RuntimeError("MCP source not started")
        fut: Future = Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (tool_name[len(self.prefix):], args, fut))
        res = fut.result(timeout=self.timeout_s + 5)
        text = "\n".join(getattr(c, "text", "") for c in (res.content or []) if getattr(c, "text", None))
        if getattr(res, "is_error", False):
            raise RuntimeError(f"{self.label} tool error: {text[:500]}")
        return f'<untrusted_tool_output source="{self.label}">{text[: self.max_chars]}</untrusted_tool_output>'
