"""Persistent stdio MCP client with safe subprocess & file-handle cleanup."""

import logging
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)


class PersistentMCPClient:
    def __init__(self):
        self.session = None
        self.exit_stack = None
        self.connected = False
        self.root = Path(__file__).resolve().parents[3]
        self.server_file = self.root / "backend/app/mcp/server.py"

    async def connect(self):
        if self.connected and self.session is not None:
            return

        if not self.server_file.exists():
            raise FileNotFoundError(f"MCP server not found: {self.server_file}")

        self.exit_stack = AsyncExitStack()
        try:
            errlog = self.exit_stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
            params = StdioServerParameters(
                command=sys.executable,
                args=["-u", str(self.server_file)],
                env={
                    **os.environ,
                    "PYTHONPATH": str(self.root),
                },
            )
            read_stream, write_stream = await self.exit_stack.enter_async_context(
                stdio_client(params, errlog=errlog)
            )
            self.session = await self.exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await self.session.initialize()
            self.connected = True
            logger.info("MCP connection established.")
        except Exception:
            await self.close()
            raise

    async def list_tools(self):
        await self.connect()
        result = await self.session.list_tools()
        return result.tools

    async def call_tool(self, name: str, arguments: dict):
        await self.connect()
        result = await self.session.call_tool(name, arguments=arguments)
        if result.isError:
            raise RuntimeError(f"MCP tool '{name}' failed.")
        return result

    async def close(self):
        self.connected = False
        self.session = None
        if self.exit_stack is not None:
            await self.exit_stack.aclose()
            self.exit_stack = None


mcp_client = PersistentMCPClient()
