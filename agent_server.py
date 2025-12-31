#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastmcp import Client, FastMCP


# =========================
# Async helpers
# =========================
_ASYNC_EXEC = concurrent.futures.ThreadPoolExecutor(max_workers=1)


def run_coro_sync(coro, timeout: int = 120):
    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False

    if not in_loop:
        return asyncio.run(asyncio.wait_for(coro, timeout=timeout))

    fut = _ASYNC_EXEC.submit(lambda: asyncio.run(asyncio.wait_for(coro, timeout=timeout)))
    return fut.result(timeout=timeout + 10)


def _dbg(msg: str):
    if os.environ.get("AGENT_DEBUG", "0") == "1":
        print(msg, flush=True)


# =========================
# Cache
# =========================
def _cache_dir() -> Path:
    d = Path(os.environ.get("AGENT_CACHE_DIR", ".cache_agent")).resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(question: str, k: int, retriever_url: str, writer_provider: str, writer_model: str) -> str:
    h = hashlib.sha1()
    h.update(question.strip().encode("utf-8", "ignore"))
    h.update(f"|k={k}|".encode())
    h.update(f"|retriever={retriever_url}|".encode())
    h.update(f"|prov={writer_provider}|model={writer_model}|".encode())
    return h.hexdigest()


def cache_get(key: str) -> Optional[dict]:
    p = _cache_dir() / f"{key}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def cache_set(key: str, value: dict):
    p = _cache_dir() / f"{key}.json"
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


# =========================
# Small JSON extraction helper (defensive)
# =========================
def _extract_first_json_obj(s: str) -> Optional[dict]:
    if not isinstance(s, str):
        return None
    txt = s.strip()
    first = txt.find("{")
    if first < 0:
        return None

    depth = 0
    in_str = False
    esc = False
    for i in range(first, len(txt)):
        ch = txt[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = txt[first : i + 1]
                    try:
                        obj = json.loads(cand)
                        return obj if isinstance(obj, dict) else None
                    except Exception:
                        return None
    return None


# =========================
# MCP retriever client (NO timeout kwarg!)
# =========================
async def mcp_call_tool_json(mcp_url: str, tool_name: str, payload: dict, timeout_s: float = 45.0) -> dict:
    async with Client(mcp_url) as c:
        r = await asyncio.wait_for(c.call_tool(tool_name, payload), timeout=timeout_s)

        if not getattr(r, "content", None):
            return {}

        text = (r.content[0].text or "").strip()
        if not text:
            return {}

        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else {"raw": text}
        except Exception:
            obj = _extract_first_json_obj(text)
            return obj if obj else {"raw": text}


def mcp_call_tool_json_sync(mcp_url: str, tool_name: str, payload: dict, timeout_s: float = 45.0) -> dict:
    return run_coro_sync(
        mcp_call_tool_json(mcp_url, tool_name, payload, timeout_s=timeout_s),
        timeout=int(timeout_s) + 10,
    )


# =========================
# Writer client (OpenAI or GitHub Models)
# =========================
def _openai_client(provider: str):
    from openai import OpenAI

    provider = (provider or "").strip().lower()
    base_url = (os.environ.get("OPENAI_BASE_URL") or "").strip() or None

    http_client = httpx.Client(
        timeout=httpx.Timeout(connect=10, read=30, write=10, pool=10)
    )

    if provider == "github_models":
        token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("OPENAI_API_KEY") or "").strip()
        if not token:
            raise RuntimeError("Missing GITHUB_TOKEN (or OPENAI_API_KEY fallback) for github_models.")
        return OpenAI(
            api_key=token,
            base_url=base_url or "https://models.github.ai/inference",
            default_headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            http_client=http_client,
        )

    token = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not token:
        raise RuntimeError("Missing OPENAI_API_KEY for provider=openai.")
    return OpenAI(api_key=token, base_url=base_url, http_client=http_client)


def _compact_sources(evidence: dict, max_sources: int = 5, max_chars_each: int = 650) -> List[dict]:
    out: List[dict] = []
    for s in (evidence.get("sources") or [])[:max_sources]:
        out.append(
            {
                "title": s.get("title", ""),
                "url": s.get("url", ""),
                "text": (s.get("text", "") or "")[:max_chars_each],
                "score": s.get("score", None),
                "rank": s.get("rank", None),
            }
        )
    return out


def _writer_prompt(question: str, evidence: dict) -> str:
    compact = {"sources": _compact_sources(evidence)}
    return f"""
Return STRICT JSON only:
{{
  "answer": "3-7 sentences, paraphrased",
  "citations": [
    {{"title":"...","url":"...","article":"...optional"}}
  ]
}}

Rules:
- Use ONLY the evidence JSON.
- Do NOT paste long treaty text. Paraphrase.
- If not supported: "Not sure based on the provided evidence."
- Put article number if visible (e.g., "19").

QUESTION:
{question}

EVIDENCE (JSON):
{json.dumps(compact, ensure_ascii=False)}
""".strip()


def write_with_llm(question: str, evidence: dict, provider: str, model: str) -> dict:
    client = _openai_client(provider)

    provider = (provider or "").strip().lower()
    model = (model or "").strip()
    if provider == "github_models" and "/" not in model:
        model = f"openai/{model}"

    prompt = _writer_prompt(question, evidence)

    max_retries = int(os.environ.get("WRITER_MAX_RETRIES", "2"))
    base_delay = float(os.environ.get("WRITER_BASE_DELAY", "1.0"))
    max_delay = float(os.environ.get("WRITER_MAX_DELAY", "3.0"))

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a precise legal assistant specialized in international human rights law."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=450,
                response_format={"type": "json_object"},
            )
            txt = (resp.choices[0].message.content or "").strip()
            if not txt:
                return {"answer": "", "citations": []}

            try:
                obj = json.loads(txt)
                return obj if isinstance(obj, dict) else {"answer": txt, "citations": []}
            except Exception:
                obj = _extract_first_json_obj(txt)
                return obj if obj else {"answer": txt, "citations": []}

        except Exception as e:
            last_err = e
            msg = str(e).lower()
            retryable = (
                "rate limit" in msg
                or "too many requests" in msg
                or "429" in msg
                or "timeout" in msg
                or "503" in msg
                or "502" in msg
            )
            if not retryable or attempt == max_retries - 1:
                raise
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0, 0.4)
            time.sleep(delay)

    raise RuntimeError(f"Writer failed: {last_err!r}")


def fallback_answer(question: str, evidence: dict) -> dict:
    srcs = (evidence.get("sources") or [])[:2]
    cites = [{"title": s.get("title", ""), "url": s.get("url", ""), "article": ""} for s in srcs]
    return {"answer": "Not sure based on the provided evidence.", "citations": cites}


# =========================
# MCP server factory (Pattern 1 Agent)
# =========================
def create_agent_mcp_server(
    retriever_mcp_url: str,
    out_dir: str,
    writer_provider: str,
    writer_model: str,
) -> FastMCP:
    m = FastMCP("Human Rights Agent (Pattern 1)")

    @m.tool()
    def agent_ask(question: str, k: int = 8) -> dict:
        key = _cache_key(question, int(k), retriever_mcp_url, writer_provider, writer_model)
        cached = cache_get(key)
        if cached:
            cached["_cached"] = True
            return cached

        try:
            _dbg(f"[AGENT] agent_ask start k={k}")

            # 1) Retrieve evidence (NO LLM)
            payload = {"question": question, "out_dir": out_dir, "k": int(k), "use_llm": False}
            evidence = mcp_call_tool_json_sync(retriever_mcp_url, "rag_ask", payload, timeout_s=45.0)
            sources = evidence.get("sources", []) or []
            _dbg(f"[AGENT] retrieved sources={len(sources)}")

            if not sources:
                out = {
                    "answer": "No sources returned from retriever. Check retriever server, index files, and RETRIEVER_MCP_URL.",
                    "citations": [],
                    "sources": [],
                    "_cached": False,
                    "debug": {"retriever_url": retriever_mcp_url},
                }
                cache_set(key, out)
                return out

            # 2) Write final answer (LLM)
            try:
                out = write_with_llm(question, evidence, provider=writer_provider, model=writer_model)
            except Exception as e:
                out = fallback_answer(question, evidence)
                out.setdefault("debug", {})
                out["debug"]["writer_error"] = repr(e)

            out.setdefault("answer", "")
            out.setdefault("citations", [])
            out["sources"] = sources

            out["_cached"] = False
            cache_set(key, out)
            _dbg("[AGENT] done")
            return out

        except Exception as e:
            return {
                "answer": "Agent returned an error ❌",
                "citations": [],
                "sources": [],
                "error_type": type(e).__name__,
                "error": repr(e),
                "trace": traceback.format_exc(),
            }

    return m


# =========================
# Local runner
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--retriever_mcp_url", default=os.environ.get("RETRIEVER_MCP_URL", "http://127.0.0.1:8000/mcp"))
    ap.add_argument("--out_dir", default=os.environ.get("RAG_OUT_DIR", "rag_out"))
    ap.add_argument("--writer_provider", default=os.environ.get("WRITER_PROVIDER", "github_models"))
    ap.add_argument("--writer_model", default=os.environ.get("WRITER_MODEL", "openai/gpt-4o-mini"))
    args = ap.parse_args()

    mcp = create_agent_mcp_server(
        retriever_mcp_url=args.retriever_mcp_url,
        out_dir=args.out_dir,
        writer_provider=args.writer_provider,
        writer_model=args.writer_model,
    )
    mcp.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
