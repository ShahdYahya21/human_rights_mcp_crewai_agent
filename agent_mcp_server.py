#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import time
from typing import Any, Dict, List, Tuple

import streamlit as st
from fastmcp import Client

_ASYNC_EXEC = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def run_async(coro, timeout: int = 60):
    def _runner():
        return asyncio.run(asyncio.wait_for(coro, timeout=timeout))

    fut = _ASYNC_EXEC.submit(_runner)
    return fut.result(timeout=timeout + 5)


async def mcp_list_tools(mcp_url: str, timeout_s: float = 15.0):
    async with Client(mcp_url) as c:
        return await asyncio.wait_for(c.list_tools(), timeout=timeout_s)


async def mcp_agent_ask(mcp_url: str, question: str, k: int, timeout_s: float = 120.0) -> dict:
    async with Client(mcp_url) as c:
        r = await asyncio.wait_for(
            c.call_tool("agent_ask", {"question": question, "k": int(k)}),
            timeout=timeout_s,
        )

        if not getattr(r, "content", None):
            return {"answer": "", "citations": [], "sources": []}

        text = (r.content[0].text or "").strip()
        if not text:
            return {"answer": "", "citations": [], "sources": []}

        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else {"answer": text, "citations": [], "sources": []}
        except Exception:
            return {"answer": text, "citations": [], "sources": []}


def mcp_agent_ask_once(mcp_url: str, question: str, k: int) -> dict:
    return run_async(mcp_agent_ask(mcp_url, question, k), timeout=140)


def _try_json_loads(s: Any) -> Tuple[bool, Any]:
    if not isinstance(s, str):
        return False, s
    ss = s.strip()
    if not (ss.startswith("{") or ss.startswith("[")):
        return False, s
    try:
        return True, json.loads(ss)
    except Exception:
        return False, s


def _force_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def _normalize_out(raw: Any) -> Dict[str, Any]:
    ok, parsed = _try_json_loads(raw)
    out = parsed if ok else raw

    if not isinstance(out, dict):
        out = {"answer": str(out), "citations": [], "sources": []}

    out.setdefault("answer", "")
    out.setdefault("citations", [])
    out.setdefault("sources", [])

    okc, pc = _try_json_loads(out.get("citations"))
    if okc:
        out["citations"] = pc
    oks, ps = _try_json_loads(out.get("sources"))
    if oks:
        out["sources"] = ps

    out["citations"] = _force_list(out.get("citations"))
    out["sources"] = _force_list(out.get("sources"))
    out["answer"] = out.get("answer", "")

    return out


def _is_empty(out: Dict[str, Any]) -> bool:
    ans = (out.get("answer") or "").strip()
    cites = out.get("citations") or []
    srcs = out.get("sources") or []
    return (not ans) and (len(cites) == 0) and (len(srcs) == 0)


def section(title: str):
    st.markdown(f"### {title}\n---")


def _render_citations(cites: List[Any]):
    if not cites:
        st.write("(no citations)")
        return

    for i, c in enumerate(cites, 1):
        if isinstance(c, dict):
            title = c.get("title", "") or "Unknown"
            url = c.get("url", "") or ""
            article = c.get("article", "") or ""
            line = f"{i}. {title}"
            if article:
                line += f" (Article {article})"
            if url:
                line += f" — {url}"
            st.write(line)
        else:
            st.write(f"{i}. {c}")


def _render_sources(srcs: List[Any], top_k: int):
    if not srcs:
        st.write("(no sources)")
        return

    for i, s in enumerate(srcs[:top_k], 1):
        if isinstance(s, dict):
            title = s.get("title", "") or "Unknown"
            url = s.get("url", "") or ""
            score = s.get("score", None)
            text = (s.get("text", "") or "").strip()

            header = f"{i}. {title}"
            if score is not None:
                try:
                    header += f" (score {float(score):.3f})"
                except Exception:
                    pass
            if url:
                header += f" — {url}"

            with st.expander(header):
                st.write(text if text else "(empty text)")
        else:
            st.write(f"{i}. {s}")


st.set_page_config(page_title="Human Rights Agent — MCP", layout="wide")
st.title("🤖 Human Rights Agent — MCP")

MCP_URL = os.environ.get("MCP_URL", "http://127.0.0.1:8001/mcp")
TOP_K = int(os.environ.get("TOP_K", "8"))

if "out" not in st.session_state:
    st.session_state.out = {"answer": "", "citations": [], "sources": []}
if "last_question" not in st.session_state:
    st.session_state.last_question = ""

question = st.text_area("✍️ Ask a legal question", height=140)

# ✅ clear old output when the question changes
if question.strip() != st.session_state.last_question.strip():
    st.session_state.out = {"answer": "", "citations": [], "sources": []}

col1, col2 = st.columns([1, 1])
btn_ask = col1.button("🚀 Ask Agent", use_container_width=True)
btn_ping = col2.button("🧪 Ping MCP", use_container_width=True)

if btn_ping:
    try:
        tools = run_async(mcp_list_tools(MCP_URL, timeout_s=15.0), timeout=20)
        names = [getattr(t, "name", str(t)) for t in tools]
        st.success("MCP OK ✅ tools: " + ", ".join(names))
    except Exception as e:
        st.error(f"Ping failed ❌ {e!r}")

if btn_ask:
    q = question.strip()
    if not q:
        st.warning("Type a question first 🙂")
        st.stop()

    # ✅ clear before fetching new answer
    st.session_state.last_question = q
    st.session_state.out = {"answer": "", "citations": [], "sources": []}

    with st.spinner("Calling agent..."):
        raw1 = mcp_agent_ask_once(MCP_URL, q, int(TOP_K))
        out1 = _normalize_out(raw1)

        if _is_empty(out1):
            st.info("No response yet… auto-retry in 20 seconds ⏳")
            time.sleep(20)
            raw2 = mcp_agent_ask_once(MCP_URL, q, int(TOP_K))
            out2 = _normalize_out(raw2)
            st.session_state.out = out2
        else:
            st.session_state.out = out1

out = _normalize_out(st.session_state.get("out") or {})
if out and (out.get("answer") or out.get("citations") or out.get("sources") or out.get("error")):
    section("ANSWER")
    st.write(out.get("answer") or "(empty answer)")

    section("CITATIONS")
    _render_citations(out.get("citations", []))

    section("SOURCES")
    _render_sources(out.get("sources", []), top_k=int(TOP_K))

    if out.get("error"):
        section("ERROR")
        st.write(out.get("error"))
