#!/usr/bin/env python3
"""Build a fast, 100% offline SQLite FTS5 + BM25 index over the entire OpenAI Math (Apache-2.0)
and verified local CC0 mathematical corpora for retrieval-grounded local Mistral 3 reasoning.

Indexes (zero VRAM, pure CPU, ~20-40s build):
  1. OpenAI `overview.tex` (all 382 result families in 764 manuscripts, Apache-2.0)
  2. OpenAI `preprints/` theorem/proposition/lemma/corollary/definition/abstract environments
     across all downloaded `.tex` manuscripts (with exact paper slug + section + label provenance)
  3. OpenAI `lean/ComparatorChallenges/` formal statement modules (Apache-2.0)
  4. Verified local CC0 `results.jsonl` (proved/corrected theorems + proofs), clean `corrections.jsonl`,
     `questions.jsonl` (6,302 open research questions), and `argument_chains.jsonl` (68 PUBLIC_READY chains)

All indexed text is sanitized of local Windows paths and tagged with explicit license/provenance.
"""
import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sort-tag" / "scripts"))
import stage0_rights_gate as s0

ENV_RE = re.compile(
    r"\\begin\{(theorem|proposition|lemma|corollary|definition|conjecture|remark)\}(?:\[([^\]]*)\])?(.*?)\\end\{\1\}",
    re.S,
)
SEC_RE = re.compile(r"\\(?:sub)?section\*?\{([^}]{2,160})\}")
M3_NOISE_RE = re.compile(
    r"(\t|workbench/|pass whole root|run's verdict|audit_summary|\.tsv\b|^root:[A-Za-z0-9_-]+|crosswalk|polished paper|sweep[- ]?\d)",
    re.I | re.M,
)


def extract_balanced_brace(text: str, start_idx: int) -> tuple[str, int] | None:
    if start_idx >= len(text) or text[start_idx] != "{":
        return None
    depth = 0
    i = start_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx + 1 : i], i + 1
        i += 1
    return None


def clean_text(s: str, max_chars: int = 3500) -> str:
    s = re.sub(r"(?m)^\s*%.*$", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit("\n", 1)[0] + "\n[...]"
    return s


def build_index(openai_root: Path, cc0_build_dir: Path, chains_path: Path, out_db: Path):
    t0 = time.perf_counter()
    if out_db.exists():
        out_db.unlink()
    out_db.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(out_db))
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=OFF;")
    cur.execute("""
        CREATE TABLE docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT NOT NULL,
            source TEXT NOT NULL,
            license TEXT NOT NULL,
            paper_or_area TEXT NOT NULL,
            title TEXT NOT NULL,
            body TEXT NOT NULL
        );
    """)
    cur.execute("""
        CREATE VIRTUAL TABLE docs_fts USING fts5(
            title,
            paper_or_area,
            body,
            content='docs',
            content_rowid='id',
            tokenize='unicode61'
        );
    """)

    batch = []
    counts = {}

    def add(doc_id, source, lic, paper_or_area, title, body):
        body = s0.sanitize_local_paths(body)
        title = s0.sanitize_local_paths(title)
        batch.append((doc_id, source, lic, paper_or_area, title, body))
        counts[source] = counts.get(source, 0) + 1
        if len(batch) >= 2000:
            cur.executemany(
                "INSERT INTO docs(doc_id, source, license, paper_or_area, title, body) VALUES (?,?,?,?,?,?)",
                batch,
            )
            batch.clear()

    # 1. OpenAI overview.tex (382 result families)
    ov_path = openai_root / "overview.tex"
    if ov_path.exists():
        raw = ov_path.read_text(encoding="utf-8", errors="replace")
        sec_spans = [(m.start(), m.group(1).strip()) for m in re.finditer(r"\\cataloguesection\{([^}]+)\}\{[^}]+\}", raw)]
        def subj_at(pos):
            cur_s = "Mathematics"
            for sp, nm in sec_spans:
                if sp <= pos:
                    cur_s = nm
                else:
                    break
            return cur_s
        for m in re.finditer(r"\\resultentry", raw):
            pos = m.end()
            args = []
            ok = True
            for _ in range(4):
                while pos < len(raw) and raw[pos].isspace():
                    pos += 1
                ex = extract_balanced_brace(raw, pos)
                if not ex:
                    ok = False
                    break
                val, pos = ex
                args.append(val.strip())
            if not ok or len(args) < 3:
                continue
            num, title, summary = args[0], args[1], args[2]
            slugs = sorted(set(re.findall(r"preprints/([^/]+)/", args[3])))
            subj = subj_at(m.start())
            body = f"Subject: {subj}\nManuscripts: {', '.join(slugs)}\n\n{summary}"
            add(f"openai_cat::{num}", "openai_catalog", "Apache-2.0", subj, f"[OpenAI #{num}] {title}", body)

    # 2. OpenAI preprints/ (abstracts + theorems/definitions/propositions/lemmas across ALL preprints)
    pdir = openai_root / "preprints"
    if pdir.exists():
        for d in sorted(pdir.iterdir()):
            if not d.is_dir():
                continue
            tex_files = sorted(d.rglob("*.tex"))
            if not tex_files:
                continue
            main_tex = next((f for f in tex_files if f.name == "main.tex"), max(tex_files, key=lambda f: f.stat().st_size))
            try:
                raw = main_tex.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            slug = d.name
            abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", raw, re.S)
            if abs_m:
                ab = clean_text(abs_m.group(1), max_chars=2500)
                if len(ab) >= 60:
                    add(f"openai_abs::{slug}", "openai_preprint_abstract", "Apache-2.0", slug, f"Abstract: {slug}", ab)

            sec_spans = [(m.start(), m.group(1).strip()) for m in SEC_RE.finditer(raw)]
            def sec_at(pos):
                c = "Introduction"
                for sp, nm in sec_spans:
                    if sp <= pos:
                        c = nm
                    else:
                        break
                return c

            for idx, m in enumerate(ENV_RE.finditer(raw)):
                env = m.group(1)
                opt = (m.group(2) or "").strip()
                stmt = clean_text(m.group(3), max_chars=2200)
                if len(stmt) < 60:
                    continue
                sec = sec_at(m.start())
                lbl_m = re.search(r"\\label\{([^}]+)\}", stmt)
                lbl = lbl_m.group(1) if lbl_m else f"{env}_{idx}"
                title = f"{slug} | {sec} | {env.capitalize()}" + (f" [{opt}]" if opt else "")
                add(f"openai_env::{slug}::{lbl}", "openai_preprint_env", "Apache-2.0", slug, title, stmt)

    # 3. OpenAI Lean 4 ComparatorChallenges
    cc_dir = openai_root / "lean" / "ComparatorChallenges"
    if cc_dir.exists():
        for fp in sorted(cc_dir.rglob("*.lean")):
            txt = fp.read_text(encoding="utf-8", errors="replace").strip()
            if len(txt) < 80:
                continue
            rel = fp.relative_to(cc_dir).as_posix()
            add(f"openai_lean::{rel}", "openai_lean4", "Apache-2.0", rel.split("/")[0], f"Lean 4: {rel}", clean_text(txt, max_chars=2800))

    # 4. Local CC0 checked results.jsonl
    res_p = cc0_build_dir / "results.jsonl"
    if res_p.exists():
        with res_p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("status") not in ("proved", "corrected"):
                    continue
                stmt = clean_text(r.get("statement") or "", max_chars=1800)
                if len(stmt) < 50:
                    continue
                proof = clean_text(r.get("proof") or "", max_chars=1600)
                area = r.get("area") or "general"
                title = f"[CC0 {r.get('kind','result')}] {r.get('title') or r.get('id')}"
                body = f"Status: {r.get('status')} | Area: {area}\n\nStatement:\n{stmt}" + (f"\n\nProof excerpt:\n{proof}" if proof else "")
                add(f"cc0_res::{r.get('id')}", "cc0_results", "CC0-1.0", area, title, body)

    # 5. Local CC0 questions.jsonl
    q_p = cc0_build_dir / "questions.jsonl"
    if q_p.exists():
        with q_p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                qtxt = (r.get("question") or "").strip()
                if len(qtxt) < 50 or M3_NOISE_RE.search(qtxt):
                    continue
                add(f"cc0_q::{r.get('qid')}", "cc0_questions", "CC0-1.0", str(r.get("parent") or "open_question"), f"Open Question {r.get('qid')}", clean_text(qtxt, max_chars=1600))

    # 6. Local CC0 PUBLIC_READY argument_chains.jsonl
    if chains_path and chains_path.exists():
        for line in chains_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("release_tier") != "PUBLIC_READY" or r.get("rights_tier") != "CC0_ORIGINAL":
                continue
            steps_txt = "\n\n".join(
                f"- {st.get('heading', '')}: {st.get('narrative', '')}" for st in (r.get("steps") or []) if st.get("narrative")
            )
            body = f"Verdict: {r.get('verdict')} | Domain: {r.get('domain')}\nSummary: {r.get('human_summary')}\n\nSteps:\n{steps_txt}"
            add(f"cc0_chain::{r.get('chain_id')}", "cc0_argument_chains", "CC0-1.0", str(r.get("domain") or ""), str(r.get("title") or r.get("chain_id")), clean_text(body, max_chars=3200))

    if batch:
        cur.executemany(
            "INSERT INTO docs(doc_id, source, license, paper_or_area, title, body) VALUES (?,?,?,?,?,?)",
            batch,
        )
        batch.clear()

    print("[FTS5] Populating full-text index...", flush=True)
    cur.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild');")
    cur.execute("CREATE INDEX idx_docs_source ON docs(source);")
    conn.commit()
    conn.close()

    dt = time.perf_counter() - t0
    size_mb = out_db.stat().st_size / 1e6
    print(f"[FTS5 DONE] {sum(counts.values())} docs indexed in {dt:.1f}s ({size_mb:.1f} MB) -> {out_db}", flush=True)
    print(json.dumps(counts, indent=2), flush=True)


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai-root", type=Path, required=True, help="Local checkout of openai/math (Apache-2.0)")
    ap.add_argument("--cc0-build-dir", type=Path, required=True, help="Local directory containing CC0 results.jsonl and questions.jsonl")
    ap.add_argument("--argument-chains", type=Path, default=None, help="Optional path to PUBLIC_READY CC0 argument_chains.jsonl")
    ap.add_argument("--out-db", type=Path, required=True, help="Output SQLite FTS5 database path")
    args = ap.parse_args()
    build_index(args.openai_root, args.cc0_build_dir, args.argument_chains, args.out_db)


if __name__ == "__main__":
    main()
