"""语料检索 MCP 服务器（stdio）：把 S1 的 CorpusIndex 检索包成标准 MCP 工具。

MCP（Model Context Protocol）验收讲法：AI 应用与工具/数据源之间的开放协议——服务器经
JSON-RPC 暴露 tools / resources / prompts 三类原语，客户端 initialize 握手后用
tools/list 发现工具、tools/call 调用。本服务器走 stdio 传输，由 CLI 作为子进程拉起
（`python -m argus.mcp_server`）；researcher 不 import 检索代码，只经会话调工具，
检索进程因此可独立替换（换向量库、换语言实现，图代码零改动）。

MCPServer 是官方 SDK（mcp>=2）的高层服务器：@tool 装饰的函数签名自动生成 JSON Schema，
协议握手/路由/错误包装全部框架代管（铁律①：不自研协议层）。
"""

import json
from functools import lru_cache

from mcp.server import MCPServer

from argus.search import CorpusIndex

mcp = MCPServer("argus-corpus")


@lru_cache(maxsize=1)
def _get_index() -> CorpusIndex:
    return CorpusIndex.load()


@mcp.tool()
def search_corpus(queries: list[str], company: str, k: int = 8) -> str:
    """检索封版尽调语料：多查询词组合并去重，返回按分数排序的证据 JSON 数组。

    Args:
        queries: 中文检索查询词组列表，词组内关键词以空格分隔。
        company: 目标公司名（语料含：良品铺子 / 永辉超市 / 三只松鼠）。
        k: 返回证据条数上限。
    """
    evidence = _get_index().search_many(queries, company=company, k_total=k)
    return json.dumps(evidence, ensure_ascii=False)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
