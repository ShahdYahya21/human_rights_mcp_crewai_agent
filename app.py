from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Set, Optional


# ============================================================
# Shared: tiny helpers
# ============================================================

_ASYNC_EXEC = concurrent.futures.ThreadPoolExecutor(max_workers=1)


def run_async(coro, timeout: int = 60):
    def _runner():
        return asyncio.run(coro)

    fut = _ASYNC_EXEC.submit(_runner)
    return fut.result(timeout=timeout)


def fallback_answer_from_sources(question: str, evidence: dict) -> dict:
    sources = evidence.get("sources", []) or []
    top = sources[:2]
    answer_lines = [
        "GitHub Models is rate-limiting or not accessible right now. Here is a grounded summary from the retrieved evidence:",
        "",
    ]
    citations = []
    for s in top:
        title = s.get("title", "")
        url = s.get("url", "")
        text = (s.get("text", "") or "").strip()
        snippet = text[:400] + ("…" if len(text) > 400 else "")
        answer_lines.append(f"- **{title}**: {snippet}")
        citations.append({"title": title, "url": url})
    return {"answer": "\n".join(answer_lines), "citations": citations}


# ============================================================
# Writer mode (subprocess entry) ✅ NO Streamlit imported here
# ============================================================

def _writer_github_models_call(question: str, evidence: dict, model: str) -> dict:
    import httpx
    from openai import OpenAI

    token = (os.getenv("GITHUB_TOKEN") or os.getenv("OPENAI_API_KEY") or "").strip()
    if not token:
        raise RuntimeError("Missing GITHUB_TOKEN")

    base_url = (os.environ.get("OPENAI_BASE_URL") or "").strip() or "https://models.github.ai/inference"

    sources = (evidence.get("sources") or [])[:3]
    compact = []
    for s in sources:
        compact.append(
            {
                "title": s.get("title", ""),
                "url": s.get("url", ""),
                "text": (s.get("text", "") or "")[:450],
            }
        )

    prompt = f"""
Return STRICT JSON only:
{{
  "answer": "3-7 sentences",
  "citations": [
    {{"title":"...","url":"...","article":"...optional"}}
  ]
}}

Rules:
- Use ONLY the evidence below.
- Produce ONE final answer.
- Paraphrase; do NOT paste long treaty text.
- Add article number if visible.
- If not supported: "Not sure based on the provided evidence."

QUESTION:
{question}

EVIDENCE (JSON):
{json.dumps({"sources": compact}, ensure_ascii=False)}
""".strip()

    http_client = httpx.Client(timeout=httpx.Timeout(connect=10.0, read=35.0, write=10.0, pool=10.0))

    client = OpenAI(
        api_key=token,
        base_url=base_url,
        default_headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"},
        http_client=http_client,
    )

    candidates = []
    if model:
        candidates.append(model)
    candidates += [
        "openai/gpt-4o",
        "openai/gpt-4.1-mini",
        "openai/gpt-4.1",
    ]

    def norm(m: str) -> str:
        return m if "/" in m else f"openai/{m}"

    max_retries = int(os.environ.get("WRITER_MAX_RETRIES", "8"))
    base_delay = float(os.environ.get("WRITER_BASE_DELAY", "2.0"))
    max_delay = float(os.environ.get("WRITER_MAX_DELAY", "30.0"))

    last_err = None
    for m in candidates:
        m = norm(m)

        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    model=m,
                    messages=[
                        {"role": "system", "content": "You are a precise legal assistant specialized in international human rights law."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=320,
                    response_format={"type": "json_object"},
                )
                text = (resp.choices[0].message.content or "").strip()
                return json.loads(text) if text else {"answer": "", "citations": []}

            except Exception as e:
                last_err = e
                msg = str(e).lower()

                if "no access" in msg or "no_access" in msg or "permission" in msg or "403" in msg:
                    break

                retryable = (
                    "too many requests" in msg
                    or "rate limit" in msg
                    or "429" in msg
                    or "timeout" in msg
                    or "timed out" in msg
                    or "502" in msg
                    or "503" in msg
                    or "connection" in msg
                )
                if not retryable:
                    break

                delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0, 0.6)
                time.sleep(delay)

    raise RuntimeError(f"Writer failed. Last error: {last_err}")


def _writer_main() -> int:
    payload_path = sys.argv[2]
    model = sys.argv[3]

    payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    out = _writer_github_models_call(payload["question"], payload["evidence"], model)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if len(sys.argv) >= 2 and sys.argv[1] == "--writer":
    raise SystemExit(_writer_main())


def run_writer_subprocess_polling(question: str, evidence: dict, model: str, timeout_s: int = 120) -> dict:
    payload = {"question": question, "evidence": evidence}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        payload_path = f.name

    cmd = [sys.executable, __file__, "--writer", payload_path, model]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    t0 = time.time()
    while True:
        if p.poll() is not None:
            break
        if (time.time() - t0) > timeout_s:
            try:
                p.kill()
            except Exception:
                pass
            raise RuntimeError(f"Writer timed out after {timeout_s}s")
        time.sleep(0.5)

    out, err = p.communicate()
    try:
        Path(payload_path).unlink(missing_ok=True)
    except Exception:
        pass

    if p.returncode != 0:
        raise RuntimeError(f"Writer subprocess failed (rc={p.returncode}).\nSTDERR:\n{err}\nSTDOUT:\n{out}")

    out = (out or "").strip()
    return json.loads(out) if out else {"answer": "", "citations": []}


# ============================================================
# Streamlit app mode ✅ (minimal UI)
# ============================================================

import streamlit as st
from fastmcp import Client


def show_err(prefix: str, e: Exception):
    st.error(f"{prefix}: {type(e).__name__}: {repr(e)}")
    st.code(traceback.format_exc())


async def mcp_list_tools(mcp_url: str):
    async with Client(mcp_url) as c:
        return await asyncio.wait_for(c.list_tools(), timeout=25)


async def mcp_allowed_args(mcp_url: str, tool_name: str = "rag_ask") -> Set[str]:
    tools = await mcp_list_tools(mcp_url)
    for t in tools:
        if getattr(t, "name", None) == tool_name:
            schema = getattr(t, "inputSchema", None) or {}
            props = schema.get("properties", {}) or {}
            return set(props.keys())
    return set()


async def mcp_rag_ask(mcp_url: str, payload: dict) -> dict:
    async with Client(mcp_url) as c:
        r = await asyncio.wait_for(c.call_tool("rag_ask", payload), timeout=90)
        if not getattr(r, "content", None):
            return {"answer": "", "sources": []}
        text = r.content[0].text
        try:
            return json.loads(text)
        except Exception:
            return {"answer": text, "sources": []}


def mcp_rag_ask_with_retry(mcp_url: str, payload: dict, tries: int = 4) -> dict:
    last = None
    for i in range(tries):
        try:
            return run_async(mcp_rag_ask(mcp_url, payload), timeout=120)
        except Exception as e:
            last = e
            time.sleep(1.5 * (2**i) + random.uniform(0, 0.4))
    raise RuntimeError(f"MCP retrieval failed: {last}")


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Human Rights RAG", layout="wide")
st.title("📚 Human Rights RAG — Search → Answer")

MCP_URL = os.environ.get("MCP_URL", "https://deliberate-blue-whale.fastmcp.app/mcp")
OUT_DIR = os.environ.get("RAG_OUT_DIR", "rag_out")
TOP_K = int(os.environ.get("TOP_K", "8"))
WRITER_MODEL = os.environ.get("WRITER_MODEL", "openai/gpt-4o")

question = st.text_area(
    "✍️ Ask a question",
    value="What does ICCPR say about freedom of expression?",
    height=120,
)

btn_ask = st.button("🚀 Ask", use_container_width=True)

if btn_ask:
    payload_full = {"question": question, "out_dir": OUT_DIR, "k": TOP_K, "use_llm": False}

    with st.spinner("Step 1/2: Retrieving evidence from MCP (no LLM)..."):
        try:
            allowed = run_async(mcp_allowed_args(MCP_URL, "rag_ask"), timeout=60)
            payload = {kk: vv for kk, vv in payload_full.items() if kk in allowed}
            evidence = mcp_rag_ask_with_retry(MCP_URL, payload, tries=4)
        except Exception as e:
            show_err("MCP retrieval failed", e)
            st.stop()

    sources = evidence.get("sources", []) or []
    if not sources:
        st.warning("No sources returned from retrieval.")
        st.stop()

    with st.spinner("Step 2/2: Writing final answer (GitHub LLM)..."):
        try:
            out = run_writer_subprocess_polling(question, evidence, WRITER_MODEL, timeout_s=120)
        except Exception as e:
            msg = str(e).lower()
            if ("too many requests" in msg) or ("rate limit" in msg) or ("429" in msg) or ("no_access" in msg) or ("no access" in msg) or ("403" in msg):
                st.warning("⚠️ Writer unavailable (rate-limit/no-access). Showing grounded fallback from evidence.")
                out = fallback_answer_from_sources(question, evidence)
            else:
                show_err("Writer failed", e)
                st.stop()

    st.subheader("✅ Answer")
    st.write(out.get("answer", ""))

    st.subheader("📄 Retrieved Chunks")
    for i, s in enumerate(sources):
        title = s.get("title", "Untitled")
        url = s.get("url", "")
        score = s.get("score", None)
        text = (s.get("text", "") or "").strip()
        with st.expander(f"{i+1}) {title} | score={score}"):
            if url:
                st.markdown(f"**URL:** {url}")
            st.write(text)

    st.subheader("📚 Citations")
    cites = out.get("citations", []) or []
    if not cites:
        st.info("No citations returned.")
    else:
        st.json(cites)
