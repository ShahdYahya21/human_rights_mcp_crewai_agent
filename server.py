from __future__ import annotations
import os
from agent_server import create_agent_mcp_server

mcp = create_agent_mcp_server(
    retriever_mcp_url=os.environ.get("RETRIEVER_MCP_URL", "http://127.0.0.1:8000/mcp"),
    out_dir=os.environ.get("RAG_OUT_DIR", "rag_out"),
    writer_provider=os.environ.get("WRITER_PROVIDER", "github_models"),
    writer_model=os.environ.get("WRITER_MODEL", "openai/gpt-4o-mini"),
)

if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8001")),
    )
