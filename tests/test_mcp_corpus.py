"""MCP 语料服务器测试（Client 内存直连，零子进程零网络）：工具形状、往返一致性、错误面。

stdio 子进程形态不在此测（拉起真进程慢且依赖运行环境），由 CLI 每次运行实测覆盖——
内存直连与 stdio 走同一套 MCPServer 路由与工具代码，只有传输层不同。
"""

import pytest

from argus.core.types import ArgusError
from argus.search import DEFAULT_CHUNKS_PATH, CorpusIndex

mcp_pkg = pytest.importorskip("mcp", reason="mcp 未安装：uv add mcp")
argus_mcp_server = pytest.importorskip("argus.mcp_server", reason="S2 源码未应用")
argus_mcp_client = pytest.importorskip("argus.mcp_client", reason="S2 源码未应用")

_needs_corpus = pytest.mark.skipif(
    not DEFAULT_CHUNKS_PATH.exists(),
    reason="封版语料未就位：按 reports/m0_corpus_manifest.md 复现命令恢复 corpus/derived",
)


async def test_search_corpus_tool_shape() -> None:
    async with mcp_pkg.Client(argus_mcp_server.mcp) as client:
        listed = await client.list_tools()
        tools = {tool.name: tool for tool in listed.tools}
        assert argus_mcp_client.TOOL_NAME in tools
        schema = tools[argus_mcp_client.TOOL_NAME].input_schema
        assert set(schema["properties"]) == {"queries", "company", "k"}
        assert schema["required"] == ["queries", "company"]  # k 有默认值，非必填
        assert tools[argus_mcp_client.TOOL_NAME].description  # docstring 即工具说明


@_needs_corpus
async def test_roundtrip_matches_direct_index() -> None:
    queries = ["坚果 营收", "门店 关闭"]
    async with mcp_pkg.Client(argus_mcp_server.mcp) as client:
        search = argus_mcp_client.client_search_fn(client)
        got = await search(queries, "良品铺子", 5)
        empty = await search(["坚果 营收"], "语料外公司", 5)
    direct = CorpusIndex.load().search_many(queries, company="良品铺子", k_total=5)
    assert got == direct  # 跨 MCP 边界与直连字节级一致
    assert got and all(ev["source_id"].startswith("lpz") for ev in got)
    assert empty == []


async def test_missing_required_arg_is_tool_error() -> None:
    async with mcp_pkg.Client(argus_mcp_server.mcp) as client:
        raw = await client.call_tool(argus_mcp_client.TOOL_NAME, {"company": "良品铺子"})
    assert raw.is_error  # 协议层错误结果，不是异常：框架代管参数校验


def test_to_evidence_rejects_bad_shapes() -> None:
    with pytest.raises(ArgusError, match="缺字段"):
        argus_mcp_client._to_evidence({"source_id": "x"})
    with pytest.raises(ArgusError, match="不是对象"):
        argus_mcp_client._to_evidence("junk")
