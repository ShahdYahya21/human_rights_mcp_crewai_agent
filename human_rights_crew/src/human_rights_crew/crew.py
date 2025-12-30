import asyncio, json, os, random, time
from typing import Any, Dict, Set
from fastmcp import Client

async def mcp_allowed_args(tool_name: str = "rag_ask") -> Set[str]:
    mcp_url = (os.getenv("MCP_URL") or "").strip()
    if not mcp_url:
        raise RuntimeError("MCP_URL is not set.")
    async with Client(mcp_url) as c:
        tools = await asyncio.wait_for(c.list_tools(), timeout=30)
        for t in tools:
            if getattr(t, "name", None) == tool_name:
                schema = getattr(t, "inputSchema", None) or {}
                props = schema.get("properties", {}) or {}
                return set(props.keys())
    return set()

async def mcp_call_with_retry(tool: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    mcp_url = (os.getenv("MCP_URL") or "").strip()
    if not mcp_url:
        raise RuntimeError("MCP_URL is not set.")

    max_retries = int(os.environ.get("MCP_MAX_RETRIES", "6"))
    base_delay = float(os.environ.get("MCP_BASE_DELAY", "2.0"))
    max_delay = float(os.environ.get("MCP_MAX_DELAY", "20.0"))
    call_timeout = float(os.environ.get("MCP_CALL_TIMEOUT", "180"))

    last_err = None
    for attempt in range(max_retries):
        try:
            async with Client(mcp_url) as c:
                r = await asyncio.wait_for(c.call_tool(tool, payload), timeout=call_timeout)

            if not getattr(r, "content", None):
                return {"answer": "", "sources": []}

            text = r.content[0].text
            try:
                return json.loads(text)
            except Exception:
                return {"answer": text, "sources": []}

        except Exception as e:
            last_err = e
            msg = str(e).lower()
            retryable = ("readtimeout" in msg) or ("timeout" in msg) or ("timed out" in msg) or ("502" in msg) or ("503" in msg) or ("connection" in msg)
            if not retryable:
                raise
            delay = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0, 0.6)
            time.sleep(delay)

    raise RuntimeError(f"MCP retrieval failed after retries. Last error: {last_err}")
