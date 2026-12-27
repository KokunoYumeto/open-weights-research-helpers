#!/usr/bin/env python3
"""Local Non-Refusing Mistral 3 Math-Reasoning Interactive, Batch & Pure-CPU Search Workbench (WDDM-Safe).

Combines:
  1. Instant pure-CPU SQLite FTS5 + BM25 search (`--search-only`, 0 MiB VRAM) over `math_corpus_fts5.sqlite`
     (38,159 primary-source documents across OpenAI `openai/math` Apache-2.0 and local verified CC0-1.0 math).
  2. Offline 4-bit NF4 reasoning on `Ministral-3-3B`, `Ministral-3-8B`, or `Ministral-3-14B-Reasoning-2512`
     (Apache-2.0), optionally with a pure-CPT QLoRA adapter AND automatic primary-source retrieval grounding
     (`--rag-db`), citing `[Source k]` explicitly with zero external refusals.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

STOPWORDS = {
    "about", "above", "after", "again", "against", "between", "could", "does", "each", "explain",
    "following", "from", "give", "have", "here", "into", "more", "most", "need", "only", "other",
    "over", "precise", "role", "should", "some", "such", "than", "that", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "under", "very", "what", "when", "where",
    "which", "while", "with", "without", "work", "would", "your", "analyze", "audit", "claim",
    "concrete", "draft", "exact", "statement", "step", "using", "whether",
}
DATE_SUFFIX_RE = re.compile(r"-(?:January|February|March|April|May|June|July|August|September|October|November|December)-\d{1,2}-\d{4}$", re.I)


def canonical_paper_key(paper_or_area: str) -> str:
    return DATE_SUFFIX_RE.sub("", paper_or_area).lower()


def retrieve_rag_context(db_path: Path, query: str, top_k: int = 4, max_chars_per_doc: int = 1200) -> list[dict]:
    """Fast BM25 retrieval over local SQLite FTS5 math corpus (pure CPU, 0 MiB VRAM)."""
    if not db_path or not db_path.exists():
        return []
    tokens = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", query)]
    terms = []
    seen = set()
    for t in tokens:
        if t in STOPWORDS or t in seen:
            continue
        seen.add(t)
        terms.append(t)
    if not terms:
        return []

    fts_q = " OR ".join(f'"{t}"' for t in terms[:18])
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    try:
        rows = cur.execute(
            """
            SELECT d.doc_id, d.source, d.license, d.paper_or_area, d.title, d.body, bm25(docs_fts, 3.0, 2.0, 1.0) AS score
            FROM docs_fts
            JOIN docs d ON d.id = docs_fts.rowid
            WHERE docs_fts MATCH ?
            ORDER BY score ASC
            LIMIT ?
            """,
            (fts_q, top_k * 6),
        ).fetchall()
    except sqlite3.OperationalError:
        conn.close()
        return []
    conn.close()

    q_norm = re.sub(r"\s+", " ", query.strip().lower())
    picked = []
    per_paper = {}
    for doc_id, src, lic, poa, title, body, score in rows:
        # Skip verbatim self-echo of an open question from questions.jsonl
        if src == "cc0_questions":
            b_norm = re.sub(r"\s+", " ", body.strip().lower())
            if q_norm[:100] in b_norm or b_norm[:100] in q_norm:
                continue
        pkey = canonical_paper_key(poa)
        if per_paper.get(pkey, 0) >= 2:
            continue
        per_paper[pkey] = per_paper.get(pkey, 0) + 1
        picked.append({
            "doc_id": doc_id,
            "source": src,
            "license": lic,
            "paper_or_area": poa,
            "title": title,
            "body": body[:max_chars_per_doc],
            "bm25": round(float(score), 3),
        })
        if len(picked) >= top_k:
            break
    return picked


def format_grounded_prompt(prompt: str, hits: list[dict]) -> str:
    if not hits:
        return prompt
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[Source {i}: {h['doc_id']} | {h['license']} | {h['title']}]\n{h['body']}")
    ctx = "\n\n---\n\n".join(blocks)
    return (
        "You have the following retrieved primary-source excerpts from our local math corpus "
        "(OpenAI `openai/math` Apache-2.0 and local verified `CC0-1.0` records). "
        "Ground your reasoning strictly in these excerpts when relevant, cite `[Source k]` where used, "
        "and clearly distinguish what the retrieved sources establish from what remains open or unverified.\n\n"
        f"{ctx}\n\n=== Question ===\n{prompt}"
    )


def load_model(model_dir: Path, adapter_dir: Path | None):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig, Mistral3ForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(str(model_dir), fix_mistral_regex=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Mistral3ForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, device_map="cuda:0", quantization_config=qcfg, attn_implementation="sdpa", use_kernels=False
    )
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    if adapter_dir and adapter_dir.exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    return model.eval(), tok


def decode_preserving_think(tok, token_ids, show_think: bool = True) -> str:
    txt = tok.decode(token_ids, skip_special_tokens=False)
    for sp in ("<s>", "</s>", "<pad>"):
        txt = txt.replace(sp, "")
    txt = txt.strip()
    if not show_think and "[/THINK]" in txt:
        txt = txt.split("[/THINK]", 1)[1].strip()
    return txt


def ask(
    model, tok, prompt: str,
    rag_db: Path | None = None, rag_k: int = 4,
    max_new_tokens: int = 2048, temperature: float = 0.6,
    repetition_penalty: float = 1.05, show_think: bool = True,
) -> tuple[str, list[dict]]:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from wddm_gpu_guard import wddm_yield

    hits = retrieve_rag_context(rag_db, prompt, top_k=rag_k) if rag_db else []
    full_prompt = format_grounded_prompt(prompt, hits)
    txt = tok.apply_chat_template([{"role": "user", "content": full_prompt}], tokenize=False, add_generation_prompt=True)
    inp = tok(txt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    in_len = inp["input_ids"].shape[1]
    kw = dict(
        max_new_tokens=max_new_tokens,
        use_cache=True,
        repetition_penalty=repetition_penalty,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    if temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=0.95)
    else:
        kw.update(do_sample=False)
    with torch.inference_mode():
        gen = model.generate(**inp, **kw)
    ans = decode_preserving_think(tok, gen[0][in_len:], show_think=show_think)
    del inp, gen
    wddm_yield(0.06, empty_cache=True)
    return ans, hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--rag-db", type=Path, default=None, help="Local SQLite FTS5 corpus DB for retrieval grounding")
    ap.add_argument("--rag-k", type=int, default=4)
    ap.add_argument("--search-only", type=str, default=None, help="Instant pure-CPU FTS5 search (0 MiB VRAM) and exit")
    ap.add_argument("--prompts-jsonl", type=Path, default=None, help="Batch mode: JSONL with {id, prompt}")
    ap.add_argument("--out-jsonl", type=Path, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--hide-think", action="store_true", help="Return only final response after [/THINK]")
    ap.add_argument("--worker-cap-mib", type=int, default=9500)
    args = ap.parse_args()

    if args.search_only:
        hits = retrieve_rag_context(args.rag_db, args.search_only, top_k=args.rag_k)
        for i, h in enumerate(hits, 1):
            print(f"\n=== [{i}] {h['doc_id']} ({h['license']}, bm25={h['bm25']}) ===\nTitle: {h['title']}\n{h['body']}")
        return

    if not args.model_dir:
        ap.error("--model-dir is required unless --search-only is set")

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from wddm_gpu_guard import apply_wddm_guard
    apply_wddm_guard(hard_worker_cap_mib=args.worker_cap_mib)
    model, tok = load_model(args.model_dir, args.adapter_dir)
    print(f"[READY] Loaded {args.model_dir.name} (adapter={args.adapter_dir}, rag_db={args.rag_db})", flush=True)

    if args.prompts_jsonl:
        rows = [json.loads(l) for l in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        out_p = args.out_jsonl or args.prompts_jsonl.with_suffix(".responses.jsonl")
        with out_p.open("w", encoding="utf-8") as fout:
            for i, r in enumerate(rows, 1):
                t0 = time.perf_counter()
                ans, hits = ask(
                    model, tok, r["prompt"],
                    rag_db=args.rag_db, rag_k=args.rag_k,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    repetition_penalty=args.repetition_penalty,
                    show_think=not args.hide_think,
                )
                dt = time.perf_counter() - t0
                hit_ids = [f"{h['doc_id']} ({h['title'][:60]})" for h in hits]
                fout.write(json.dumps({**r, "retrieved": hit_ids, "response": ans, "elapsed_sec": round(dt, 1)}, ensure_ascii=False) + "\n")
                fout.flush()
                print(f"  [{i}/{len(rows)}] {r.get('id', i)} | hits={len(hits)} | {len(ans)} ch | {dt:.1f}s", flush=True)
        print(f"[BATCH DONE] -> {out_p}", flush=True)
        return

    print("Interactive local math REPL (type 'exit' or Ctrl-D to quit):", flush=True)
    while True:
        try:
            q = input("\nmath> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        t0 = time.perf_counter()
        ans, hits = ask(
            model, tok, q,
            rag_db=args.rag_db, rag_k=args.rag_k,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            show_think=not args.hide_think,
        )
        if hits:
            print("\n[Retrieved sources]:")
            for k, h in enumerate(hits, 1):
                print(f"  [{k}] {h['doc_id']} ({h['license']}) — {h['title']}")
        print(f"\n{ans}\n[{time.perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
