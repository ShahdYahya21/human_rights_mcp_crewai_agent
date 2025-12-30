from __future__ import annotations

import argparse
import json
import os
import sys

from human_rights_crew.crew import ensure_github_models_env, researcher_search, writer_compose


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question", required=True)
    ap.add_argument("--out_dir", default=os.environ.get("RAG_OUT_DIR", "rag_out"))
    ap.add_argument("--k", type=int, default=int(os.environ.get("TOP_K", "8")))
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL_NAME", "openai/gpt-4o-mini"))
    args = ap.parse_args()

    ensure_github_models_env()

    if not os.getenv("MCP_URL"):
        print("[ERROR] MCP_URL is not set.", file=sys.stderr)
        sys.exit(1)

    print("Step 1/2: Retrieving evidence from MCP (no LLM)...")
    evidence = researcher_search(question=args.question, out_dir=args.out_dir, k=args.k)

    sources = evidence.get("sources", []) or []
    print(f"[OK] sources={len(sources)}")

    print("Step 2/2: Writing final answer (GitHub LLM)...")
    out = writer_compose(question=args.question, evidence=evidence, model=args.model)

    print("\nFINAL (JSON):")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
