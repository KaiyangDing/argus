"""MCP 客户端接线：stdio 拉起语料检索服务器子进程，把 search_corpus 工具适配成 SearchFn。

图代码只依赖 SearchFn 这个函数签名（见 argus/graph_s2.py），不知道 MCP 存在——
本模块负责两级适配：
- stdio_search_fn()：CLI 用。拉起 `python -m argus.mcp_server` 子进程（stdio 传输），
  Client 进入上下文即完成 initialize 握手，tools/list 校验工具在位后 yield 检索函数，
  退出上下文即关子进程；
- client_search_fn(client)：Client → 函数的适配层，测试用 Client(server) 内存直连
  同一逻辑（tests/test_mcp_corpus.py），零子进程。
"""

import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from argus.core.types import ArgusError
from argus.graph_s2 import SearchFn
from argus.search import Evidence

TOOL_NAME = "search_corpus"


def _to_evidence(item: Any) -> Evidence:
    """工具返回的 JSON 条目 → Evidence：跨进程边界不信任形状，缺字段就报错。"""
    if not isinstance(item, dict):
        raise ArgusError(f"MCP 检索结果条目不是对象：{item!r}")
    try:
        page = item["page"]
        return Evidence(
            source_id=str(item["source_id"]),
            doc_title=str(item["doc_title"]),
            page=int(page) if page is not None else None,
            text=str(item["text"]),
            score=int(item["score"]),
        )
    except KeyError as exc:
        raise ArgusError(f"MCP 检索结果缺字段 {exc}：{str(item)[:200]}") from exc


def client_search_fn(client: Client) -> SearchFn:
    """把一条已握手的 MCP 客户端连接适配成图可注入的检索函数（tools/call → list[Evidence]）。"""

    async def search(queries: list[str], company: str, k: int) -> list[Evidence]:
        result = await client.call_tool(TOOL_NAME, {"queries": queries, "company": company, "k": k})
        text = "".join(c.text for c in result.content if isinstance(c, TextContent))
        if result.is_error:
            raise ArgusError(f"MCP 工具 {TOOL_NAME} 调用失败：{text[:200]}")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ArgusError(f"MCP 工具返回非 JSON：{text[:200]!r}") from exc
        if not isinstance(data, list):
            raise ArgusError(f"MCP 工具返回不是数组：{text[:200]!r}")
        return [_to_evidence(item) for item in data]

    return search


@asynccontextmanager
async def stdio_search_fn() -> AsyncIterator[SearchFn]:
    """CLI 接线：stdio 子进程起 MCP 服务器 → 握手 → 校验工具在位 → yield 检索函数。"""
    params = StdioServerParameters(command=sys.executable, args=["-m", "argus.mcp_server"])
    async with Client(stdio_client(params)) as client:
        listed = await client.list_tools()
        names = [tool.name for tool in listed.tools]
        if TOOL_NAME not in names:
            raise ArgusError(f"MCP 服务器未提供工具 {TOOL_NAME}（现有：{names}）")
        yield client_search_fn(client)
