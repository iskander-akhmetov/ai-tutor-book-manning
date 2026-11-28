"""Expose the course search as a Model Context Protocol (MCP) tool.

Needs the optional extra:  pip install -e ".[mcp]"
Try it in the MCP Inspector:  mcp dev examples/mcp_server.py
Any MCP client can then launch it over stdio:  python examples/mcp_server.py
"""
import os

try:
    from mcp.server.fastmcp import FastMCP as MCPServer
except ImportError:
    from mcp.server import MCPServer  # type: ignore[no-redef]

from aitutor.pipeline import Tutor

CHUNKS = os.environ.get("AITUTOR_CHUNKS", "data/chunks_rome_en.jsonl")
# offline=True keeps the server dependency-free (hashing embedder, lexical reranker)
tutor = Tutor.from_chunks_file(CHUNKS, offline=os.environ.get("AITUTOR_OFFLINE", "1") == "1")
mcp = MCPServer("ai-tutor-course")


@mcp.tool()
def search_course(query: str, k: int = 5) -> list[dict]:
    """Search the course materials; return passages with source, page and URL for citation."""
    return [{"marker": i, "source": p.chunk.source, "page": p.chunk.page, "url": p.chunk.url,
             "text": p.chunk.text[:800]}
            for i, p in enumerate(tutor.retrieve(query)[:max(1, min(k, 10))], start=1)]


if __name__ == "__main__":
    mcp.run()
