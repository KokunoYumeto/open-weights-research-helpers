#!/usr/bin/env python3
"""Build strictly leak-free, 5-track CPT + Genuine-Think Math-Reasoning corpus (v2) for Mistral 3 Reasoning models.

CRITICAL DESIGN RULE (learned from Math Pilot #1 qualitative audit of blind_generations.md):
  Never wrap raw LaTeX/Lean proofs in synthetic 1-sentence `[THINK]...[/THINK]` boilerplate! Doing so
  contradicts Ministral-3's native system prompt ("work through like scratch paper, as long as you want")
  and lobotomizes its chain-of-thought. Instead, v2 strictly separates two training modes:

  1. `mode == "cpt"` (Raw Continued Pre-Training; NO `[SYSTEM_PROMPT]`/`[INST]`/`[THINK]` tags):
     Deeply absorbs domain knowledge, definitions, proofs, and Lean 4 formalizations into model weights
     WITHOUT overwriting the model's native `[INST] -> [THINK]...[/THINK]` reasoning policy!
       - M1_openai_atg_sac_bsd (Apache-2.0, OpenAI openai/math commit 0364b3e0):
           Priority preprints (Arithmetic Tensor Geometry, Adelic Comparison, Synthetic Arithmetic
           Cohomology I-IV, Strong/Abelian/Equivariant BSD, Artin Holomorphy, Tate, Elliptic RH,
           Asymptotic Spectrum of Tensors, Complexity/VP-vs-VNP/Circuits, Hodge/Periods/Schanuel/
           Zilber-Pink/Vojta) PLUS all ~382 catalog summaries from `overview.tex`.
       - M2_cc0_verified_proofs (CC0-1.0, Stage-0 prose_index==0 & Circulation.tsv==0 verified):
           Checked proved/corrected theorem -> proof documents from Documents/training_data_20261203/build/results.jsonl.
       - M4_openai_lean4_statements (Apache-2.0, openai/math/lean/ComparatorChallenges):
           Informal specification + Mathlib Lean 4 formalization files.

  2. `mode == "chat_think"` (Genuine Multi-Step Reasoning SFT; ONLY where real multi-step analysis exists):
     Reinforces thorough, non-refusing, non-sycophantic `[THINK]...[/THINK]` reasoning:
       - M3_cc0_refutation_repair (CC0-1.0, Stage-0 verified, strictly filtered for zero TSV/ops noise):
           Real mathematical claim audits (`refutes`, `sharpens`, `generalizes`) with substantial
           mathematical mechanism/obstruction (`how`, >= 120 chars) inside `[THINK]...[/THINK]`,
           followed by crisp verdict + corrected statement.
       - M5_real_reasoning_chains (CC0-1.0 Fable/Multi-Model argument chains + Apache-2.0 OpenAI reasoning trace):
           All 68 `PUBLIC_READY` `CC0_ORIGINAL` multi-step argument chains from `argument_chains.jsonl`
           (conjecture + kill-condition -> test/counterexample/obstruction -> resolution inside `[THINK]`)
           plus `openai/math/reasoning_traces/mezard-parisi-formula.tex`.
"""
import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sort-tag" / "scripts"))
import stage0_rights_gate as s0

PRIORITY_PAPER_PATTERNS = (
    "arithmetic-tensor-geometry",
    "adelic-comparison",
    "simultaneous-adelic-comparison",
    "euclidean-geometry-in-the-asymptotic-spectrum",
    "synthetic-arithmetic-cohomology",
    "birch-and-swinnerton-dyer",
    "birch-swinnerton-dyer",
    "tate-shafarevich",
    "tate-conjecture",
    "artin-twists",
    "artin-holomorphy",
    "riemann-hypothesis",
    "circuit-lower-bounds",
    "matrix-multiplication-exponent",
    "vpvnp",
    "subexponentialsat",
    "linear-programming",
    "mumford-tate",
    "monodromy-and-periods",
    "schanuel",
    "zilber-pink",
    "vojta",
    "effective-abc",
    "hodge",
    "langlands",
    "beal",
    "tensor",
)

PRIORITY_CC0_AREAS = {
    "algebraic-complexity": 220,
    "gct": 220,
    "padic-crystalline": 220,
    "hodge-cycles": 200,
    "motives-periods": 200,
    "fermat-selmer": 200,
    "spectral-rh": 200,
    "zeros-l-functions": 180,
    "arithmetic-cm": 180,
    "anabelian": 180,
    "homotopy-categories": 180,
    "algebraic-geometry": 180,
    "picard-fundamental-groups": 120,
    "algebra": 120,
    "s6": 120,
}

ENV_RE = re.compile(
    r"\\begin\{(theorem|proposition|lemma|corollary|definition)\}(?:\[([^\]]*)\])?(.*?)\\end\{\1\}",
    re.S,
)
PROOF_RE = re.compile(r"^\s*(?:\\label\{[^}]*\}\s*)*\\begin\{proof\}(?:\[([^\]]*)\])?(.*?)\\end\{proof\}", re.S)
SEC_RE = re.compile(r"\\(?:sub)?section\*?\{([^}]{2,160})\}")

# Ops/TSV/crosswalk metadata artifacts to exclude strictly from M3 mathematical refutation/repair records
M3_NOISE_RE = re.compile(
    r"(\t|workbench/|pass whole root|run's verdict|audit_summary|\.tsv\b|^root:[A-Za-z0-9_-]+|ledger_row|jsonl\b|claude_tools|"
    r"crosswalk|polished paper|sweep[- ]?\d|the run's|geometry map|rows? \d+[-–]\d+|\b[A-Z]{2,}\d*:[A-Z]:[a-z0-9_-]+|whole-statement same relation|priority claim)",
    re.I | re.M,
)


def clean_tex_snippet(s: str, max_chars: int = 3200) -> str:
    s = re.sub(r"(?m)^\s*%.*$", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit("\n", 1)[0] + "\n[...]"
    return s


def extract_balanced_brace(text: str, start_idx: int) -> tuple[str, int] | None:
    """Extract content of `{...}` starting at text[start_idx] == '{'."""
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


def extract_openai_overview_records(openai_root: Path) -> list[dict]:
    """Parse all ~382 `\resultentry{num}{title}{summary}{links}` entries from overview.tex (CPT mode)."""
    ov_path = openai_root / "overview.tex"
    if not ov_path.exists():
        return []
    raw = ov_path.read_text(encoding="utf-8", errors="replace")

    # Track subject sections
    sec_spans = [(m.start(), m.group(1).strip()) for m in re.finditer(r"\\cataloguesection\{([^}]+)\}\{[^}]+\}", raw)]
    def subj_at(pos: int) -> str:
        cur = "Mathematics"
        for sp, name in sec_spans:
            if sp <= pos:
                cur = name
            else:
                break
        return cur

    records = []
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
        if len(summary) < 60:
            continue
        subj = subj_at(m.start())
        # Extract manuscript slugs referenced in links
        slugs = sorted(set(re.findall(r"preprints/([^/]+)/", args[3])))
        slug_line = f"Manuscripts: {', '.join(slugs[:4])}\n" if slugs else ""
        prefix = (
            f"OpenAI Research Catalog (December 2026) | Subject: {subj} | Entry {num}\n"
            f"Result family: {title}\n"
            f"{slug_line}"
            f"Summary:\n"
        )
        records.append({
            "id": f"m1cat::{num}",
            "mode": "cpt",
            "track": "M1_openai_atg_sac_bsd",
            "group": f"m1::catalog::{subj}::{num}",
            "paper": f"overview_catalog_{subj.lower().replace(' ', '_')}",
            "section": title,
            "license": "Apache-2.0",
            "attribution": "OpenAI (openai/math overview.tex, commit 0364b3e0, Apache-2.0)",
            "prompt": prefix,
            "target": summary,
        })
    print(f"[M1-CATALOG] Extracted {len(records)} overview.tex catalog entries (CPT mode)", flush=True)
    return records


def extract_openai_preprint_records(openai_root: Path) -> list[dict]:
    records = []
    pdir = openai_root / "preprints"
    if not pdir.exists():
        return records

    paper_dirs = []
    for d in sorted(pdir.iterdir()):
        if not d.is_dir():
            continue
        low = d.name.lower()
        if any(pat in low for pat in PRIORITY_PAPER_PATTERNS):
            paper_dirs.append(d)

    print(f"[M1] Scanning {len(paper_dirs)} priority OpenAI preprints under {pdir}", flush=True)
    for d in paper_dirs:
        tex_files = sorted(d.rglob("*.tex"))
        if not tex_files:
            continue
        main_tex = next((f for f in tex_files if f.name == "main.tex"), max(tex_files, key=lambda f: f.stat().st_size))
        try:
            raw = main_tex.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", raw, re.S)
        abstract = clean_tex_snippet(abs_m.group(1), max_chars=700) if abs_m else ""

        sec_spans = [(m.start(), m.group(1).strip()) for m in SEC_RE.finditer(raw)]
        def section_at(pos: int) -> str:
            cur = "Introduction"
            for sp, title in sec_spans:
                if sp <= pos:
                    cur = title
                else:
                    break
            return cur

        paper_slug = d.name
        for m in ENV_RE.finditer(raw):
            env = m.group(1)
            opt_title = (m.group(2) or "").strip()
            stmt = clean_tex_snippet(m.group(3), max_chars=1600)
            if len(stmt) < 60:
                continue
            sec_title = section_at(m.start())
            after = raw[m.end() : m.end() + 9000]
            pm = PROOF_RE.match(after)
            pre = clean_tex_snippet(raw[max(0, m.start() - 700) : m.start()], max_chars=600)

            if pm and env != "definition":
                proof_body = clean_tex_snippet(pm.group(2), max_chars=2600)
                if len(proof_body) < 120:
                    continue
                head_tag = f"{env.capitalize()}" + (f" [{opt_title}]" if opt_title else "")
                prefix = (
                    f"Paper: {paper_slug}\nSection: {sec_title}\n"
                    + (f"Abstract: {abstract[:450]}\n" if abstract else "")
                    + (f"Context:\n{pre}\n" if len(pre) > 60 else "")
                    + f"\n{head_tag}:\n{stmt}\n\nProof:\n"
                )
                target = f"\\begin{{proof}}\n{proof_body}\n\\end{{proof}}"
                rec_id = hashlib.sha256(f"M1::{paper_slug}::{m.start()}".encode()).hexdigest()[:16]
                records.append({
                    "id": f"m1::{rec_id}",
                    "mode": "cpt",
                    "track": "M1_openai_atg_sac_bsd",
                    "group": f"m1::{paper_slug}::{sec_title}",
                    "paper": paper_slug,
                    "section": sec_title,
                    "license": "Apache-2.0",
                    "attribution": "OpenAI (openai/math, commit 0364b3e0, Apache-2.0)",
                    "prompt": prefix,
                    "target": target,
                })
            elif env == "definition" and len(stmt) >= 140:
                head_tag = "Definition" + (f" [{opt_title}]" if opt_title else "")
                prefix = (
                    f"Paper: {paper_slug}\nSection: {sec_title}\n"
                    + (f"Abstract: {abstract[:450]}\n" if abstract else "")
                    + (f"Context:\n{pre}\n" if len(pre) > 60 else "")
                    + f"\n{head_tag}:\n"
                )
                rec_id = hashlib.sha256(f"M1def::{paper_slug}::{m.start()}".encode()).hexdigest()[:16]
                records.append({
                    "id": f"m1def::{rec_id}",
                    "mode": "cpt",
                    "track": "M1_openai_atg_sac_bsd",
                    "group": f"m1::{paper_slug}::{sec_title}",
                    "paper": paper_slug,
                    "section": sec_title,
                    "license": "Apache-2.0",
                    "attribution": "OpenAI (openai/math, commit 0364b3e0, Apache-2.0)",
                    "prompt": prefix,
                    "target": stmt,
                })

    by_paper = collections.defaultdict(list)
    for r in records:
        by_paper[r["paper"]].append(r)
    rng = random.Random(20261227)
    balanced = []
    for paper, rows in sorted(by_paper.items()):
        low = paper.lower()
        cap = 160 if any(k in low for k in ("synthetic-arithmetic-cohomology", "arithmetic-tensor-geometry", "adelic-comparison", "birch-and-swinnerton-dyer", "asymptotic-spectrum")) else 50
        rng.shuffle(rows)
        balanced.extend(rows[:cap])

    # Add overview.tex catalog entries
    balanced.extend(extract_openai_overview_records(openai_root))
    return balanced


def extract_cc0_proof_records(results_path: Path, circ_pats, prose_mod) -> tuple[list[dict], int]:
    by_area = collections.defaultdict(list)
    dropped_rights = 0
    with results_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            area = r.get("area") or ""
            if area not in PRIORITY_CC0_AREAS:
                continue
            if r.get("status") not in ("proved", "corrected"):
                continue
            if (r.get("n_check_events") or 0) <= 0:
                continue
            stmt = (r.get("statement") or "").strip()
            proof = (r.get("proof") or "").strip()
            if len(stmt) < 60 or len(proof) < 160 or len(proof) > 3200:
                continue
            by_area[area].append(r)

    rng = random.Random(20261227)
    out = []
    for area, cap in PRIORITY_CC0_AREAS.items():
        rows = by_area.get(area, [])
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= cap:
                break
            ctx = clean_tex_snippet(r.get("context") or "", max_chars=600)
            stmt = clean_tex_snippet(r.get("statement") or "", max_chars=1500)
            proof = clean_tex_snippet(r.get("proof") or "", max_chars=2400)
            combined = f"{ctx}\n{stmt}\n{proof}"
            _, vis, _, _ = s0.gate_chunk(combined, f"cc0_results/{area}/{r.get('id')}", circ_pats, prose_mod)
            if vis != "visibility:public_cc0_safe":
                dropped_rights += 1
                continue
            kind = (r.get("kind") or "theorem").capitalize()
            title = (r.get("title") or "").strip()
            prefix = (
                f"Research Area: {area}\n"
                + (f"Setup:\n{s0.sanitize_local_paths(ctx)}\n" if len(ctx) > 40 else "")
                + f"\n{kind}" + (f" [{title}]" if title else "") + f":\n{s0.sanitize_local_paths(stmt)}\n\nProof:\n"
            )
            target = f"\\begin{{proof}}\n{s0.sanitize_local_paths(proof)}\n\\end{{proof}}"
            run_key = r.get("run") or r.get("id")
            out.append({
                "id": f"m2::{r.get('id')}",
                "mode": "cpt",
                "track": "M2_cc0_verified_proofs",
                "group": f"m2::run::{run_key}",
                "area": area,
                "license": "CC0-1.0",
                "attribution": "Local CC0 research corpus (prose_index==0 verified)",
                "prompt": prefix,
                "target": target,
            })
            kept += 1
    return out, dropped_rights


def extract_cc0_refutation_records(corr_path: Path, circ_pats, prose_mod, max_records: int = 900) -> tuple[list[dict], int, int]:
    """Extract CLEAN mathematical refutation/sharpening/generalization audits (`mode == 'chat_think'`)."""
    cands = []
    dropped_rights = 0
    dropped_noise = 0
    with corr_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rel = (r.get("relation") or "").strip().lower()
            if rel not in ("refutes", "sharpens", "generalizes"):
                continue
            old_s = (r.get("old_statement") or "").strip()
            new_s = (r.get("new_statement") or "").strip()
            how = (r.get("how") or "").strip()
            # Require substantive mathematical diagnosis (no 1-line boilerplate!)
            if len(old_s) < 70 or len(new_s) < 70 or len(how) < 120:
                continue
            raw_all = f"{old_s}\n{how}\n{new_s}"
            if M3_NOISE_RE.search(raw_all):
                dropped_noise += 1
                continue
            # Also reject records that look like bare markdown/TSV metadata tables rather than math statements
            if old_s.count("|") >= 4 or new_s.count("|") >= 4:
                dropped_noise += 1
                continue
            cands.append(r)

    rng = random.Random(20261227)
    rng.shuffle(cands)
    out = []
    for r in cands:
        if len(out) >= max_records:
            break
        old_s = clean_tex_snippet(r["old_statement"], max_chars=1400)
        new_s = clean_tex_snippet(r["new_statement"], max_chars=1600)
        how = clean_tex_snippet(r["how"], max_chars=1400)
        rel = r["relation"].strip().lower()
        combined = f"{old_s}\n{how}\n{new_s}"
        _, vis, _, _ = s0.gate_chunk(combined, f"cc0_corrections/{r.get('correction_id')}", circ_pats, prose_mod)
        if vis != "visibility:public_cc0_safe":
            dropped_rights += 1
            continue
        old_clean = s0.sanitize_local_paths(old_s)
        new_clean = s0.sanitize_local_paths(new_s)
        how_clean = s0.sanitize_local_paths(how)
        prompt = (
            "Audit the following mathematical statement carefully. Determine whether it is false as stated "
            "(requiring refutation/repair), needs sharper hypotheses, or admits a clean generalization. "
            "Work out the exact obstruction or mechanism, then state the corrected or strengthened result.\n\n"
            f"Statement under audit:\n{old_clean}"
        )
        # Put the REAL substantive mathematical diagnosis inside [THINK]...[/THINK]!
        think_body = (
            f"Let us examine the hypotheses, edge cases, and structural mechanism of the claim.\n\n"
            f"{how_clean}\n\n"
            f"Therefore the appropriate audit relation is `{rel}`, and the precise updated statement should be formulated explicitly."
        )
        target = (
            f"[THINK]{think_body}[/THINK]"
            f"**Audit verdict:** `{rel}`\n\n"
            f"**Key mathematical mechanism:** {how_clean}\n\n"
            f"**Updated statement:**\n{new_clean}"
        )
        grp = r.get("old_id") or r.get("correction_id")
        out.append({
            "id": f"m3::{r.get('correction_id')}",
            "mode": "chat_think",
            "track": "M3_cc0_refutation_repair",
            "group": f"m3::{grp}",
            "relation": rel,
            "license": "CC0-1.0",
            "attribution": "Local CC0 correction/refutation corpus (prose_index==0 verified)",
            "prompt": prompt,
            "target": target,
        })
    return out, dropped_rights, dropped_noise


def extract_openai_lean_records(openai_root: Path, max_records: int = 450) -> list[dict]:
    cc_dir = openai_root / "lean" / "ComparatorChallenges"
    if not cc_dir.exists():
        return []
    files = sorted(cc_dir.rglob("*.lean"))
    rng = random.Random(20261227)
    rng.shuffle(files)
    out = []
    for fp in files:
        if len(out) >= max_records:
            break
        txt = fp.read_text(encoding="utf-8", errors="replace").strip()
        if len(txt) < 120 or len(txt) > 3600:
            continue
        rel = fp.relative_to(cc_dir).as_posix()
        doc_m = re.search(r"/--(.*?)-/", txt, re.S)
        doc = doc_m.group(1).strip()[:650] if doc_m else ""
        thms = re.findall(r"^(?:theorem|def|lemma|abbrev|structure)\s+([A-Za-z0-9_'.]+)", txt, re.M)
        if not thms:
            continue
        prefix = (
            f"Lean 4 Formalization (OpenAI ComparatorChallenges) | File: {rel}\n"
            f"Declarations: {', '.join(thms[:6])}\n"
            + (f"Specification:\n{doc}\n" if doc else "")
            + "\n```lean\n"
        )
        target = f"{txt}\n```"
        out.append({
            "id": f"m4::{hashlib.sha256(rel.encode()).hexdigest()[:16]}",
            "mode": "cpt",
            "track": "M4_openai_lean4_statements",
            "group": f"m4::{rel.split('/')[0]}",
            "source_rel": f"lean/ComparatorChallenges/{rel}",
            "license": "Apache-2.0",
            "attribution": "OpenAI (openai/math, commit 0364b3e0, Apache-2.0)",
            "prompt": prefix,
            "target": target,
        })
    return out


def extract_real_reasoning_chains(chains_path: Path, openai_root: Path, circ_pats, prose_mod) -> tuple[list[dict], int]:
    """Extract GENUINE multi-step reasoning traces (`mode == 'chat_think'`) from:
       1. Fable/Multi-Model argument_chains.jsonl (68 PUBLIC_READY CC0_ORIGINAL chains)
       2. openai/math/reasoning_traces/mezard-parisi-formula.tex (Apache-2.0)
    """
    out = []
    dropped_rights = 0

    if chains_path and chains_path.exists():
        for line in chains_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("release_tier") != "PUBLIC_READY" or r.get("rights_tier") != "CC0_ORIGINAL":
                continue
            steps = r.get("steps") or []
            if len(steps) < 2:
                continue
            title = (r.get("title") or "").strip()
            summary = (r.get("human_summary") or "").strip()
            verdict = (r.get("verdict") or "").strip()
            domain = (r.get("domain") or "").strip()
            if len(title) < 20 or len(summary) < 80:
                continue

            step_blocks = []
            for idx, st in enumerate(steps, 1):
                hd = (st.get("heading") or st.get("stage") or f"Step {idx}").strip()
                nar = (st.get("narrative") or "").strip()
                if nar:
                    step_blocks.append(f"Step {idx} — {hd}:\n{nar}")
            if not step_blocks:
                continue
            full_think = "\n\n".join(step_blocks)
            combined = f"{title}\n{full_think}\n{summary}"
            _, vis, _, _ = s0.gate_chunk(combined, f"argument_chains/{r.get('chain_id')}", circ_pats, prose_mod)
            if vis != "visibility:public_cc0_safe":
                dropped_rights += 1
                continue

            prompt = (
                f"Research Question ({domain.replace('domain:', '')}):\n{s0.sanitize_local_paths(title)}\n\n"
                "Analyze this question step by step: identify the structural analogy or candidate conjecture, "
                "pinpoint potential obstructions or kill-conditions, test whether a counterexample or proof "
                "mechanism resolves it, and give a precise self-contained conclusion."
            )
            target = (
                f"[THINK]{s0.sanitize_local_paths(full_think)}[/THINK]"
                f"**Resolution ({verdict.replace('verdict:', '')}):**\n\n"
                f"{s0.sanitize_local_paths(summary)}"
            )
            out.append({
                "id": f"m5::{r.get('chain_id')}",
                "mode": "chat_think",
                "track": "M5_real_reasoning_chains",
                "group": f"m5::{r.get('hunch_id') or r.get('chain_id')}",
                "license": "CC0-1.0",
                "attribution": "Local CC0 Fable/Multi-Model argument chains (prose_index==0 verified)",
                "prompt": prompt,
                "target": target,
            })

    # Add OpenAI's real reasoning trace: mezard-parisi-formula.tex (Apache-2.0)
    mp_path = openai_root / "reasoning_traces" / "mezard-parisi-formula.tex"
    if mp_path.exists():
        raw = mp_path.read_text(encoding="utf-8", errors="replace")
        pm = re.search(r"\\begin\{PromptQuote\}(.*?)\\end\{PromptQuote\}", raw, re.S)
        body_m = re.search(r"\\section\{From structural obstacles(.*?)\\begin\{thebibliography\}", raw, re.S)
        if pm and body_m:
            q_txt = clean_tex_snippet(pm.group(1), max_chars=2400)
            trace_raw = re.sub(r"\\QuoteSource\{\}", "", body_m.group(1))
            trace_raw = re.sub(r"\\begin\{CoTQuote\}|\\end\{CoTQuote\}", "", trace_raw)
            trace_raw = re.sub(r"\\section\{([^}]+)\}", r"\n\n### \1\n", trace_raw)
            trace_txt = clean_tex_snippet("From structural obstacles" + trace_raw, max_chars=3400)
            out.append({
                "id": "m5::openai_mezard_parisi_trace",
                "mode": "chat_think",
                "track": "M5_real_reasoning_chains",
                "group": "m5::openai_mezard_parisi_trace",
                "license": "Apache-2.0",
                "attribution": "OpenAI (openai/math reasoning_traces/mezard-parisi-formula.tex, commit 0364b3e0, Apache-2.0)",
                "prompt": q_txt,
                "target": (
                    f"[THINK]{trace_txt}[/THINK]"
                    "The lower-bound comparison via shifted-depth marked Poisson perturbations, iterated power-mean "
                    "expansions, and conditional decorrelation matches the Panchenko--Talagrand interpolation upper "
                    "bound after removing bounded-disorder truncations, proving existence of the thermodynamic limit "
                    "and $\\lim_{N\\to\\infty} F_N = \\inf_{r\\in\\mathbb{Z}_{\\ge 0}} \\Phi_r$."
                ),
            })

    print(f"[M5-CHAINS] Extracted {len(out)} genuine multi-step reasoning chains (chat_think mode)", flush=True)
    return out, dropped_rights


def split_by_group(rows: list[dict], val_frac: float = 0.10, seed: int = 20261227) -> tuple[list[dict], list[dict]]:
    by_g = collections.defaultdict(list)
    for r in rows:
        by_g[r["group"]].append(r)
    grps = sorted(by_g.keys())
    rng = random.Random(seed)
    rng.shuffle(grps)
    n_val_g = max(2, int(round(val_frac * len(grps))))
    val_g = set(grps[:n_val_g])
    tr, va = [], []
    for g, items in by_g.items():
        (va if g in val_g else tr).extend(items)
    assert not ({x["group"] for x in tr} & {x["group"] for x in va}), "Group leakage!"
    return tr, va


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai-root", type=Path, required=True, help="Local checkout of openai/math (Apache-2.0)")
    ap.add_argument("--cc0-build-dir", type=Path, required=True, help="Local directory containing CC0 results.jsonl and corrections.jsonl")
    ap.add_argument("--argument-chains", type=Path, default=None, help="Optional path to PUBLIC_READY CC0 argument_chains.jsonl")
    ap.add_argument("--circulation-tsv", type=Path, required=True, help="Path to Circulation.tsv privacy holdout list")
    ap.add_argument("--prose-tools-dir", type=Path, required=True, help="Directory containing prose_index.py")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for math_reasoning_v2 JSONL splits")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    leaves, circ_pats = s0.load_circulation_leaves(args.circulation_tsv)
    prose_mod = s0.load_prose_scanner(args.prose_tools_dir)
    print(f"[STAGE0] Circulation leaves={len(leaves)} | prose_index={'ACTIVE' if prose_mod else 'DISABLED'}", flush=True)

    m1 = extract_openai_preprint_records(args.openai_root)
    m2, drop_m2 = extract_cc0_proof_records(args.cc0_build_dir / "results.jsonl", circ_pats, prose_mod)
    m3, drop_m3, drop_m3_noise = extract_cc0_refutation_records(args.cc0_build_dir / "corrections.jsonl", circ_pats, prose_mod)
    m4 = extract_openai_lean_records(args.openai_root)
    m5, drop_m5 = extract_real_reasoning_chains(args.argument_chains, args.openai_root, circ_pats, prose_mod)

    tr1, va1 = split_by_group(m1, val_frac=0.10, seed=101)
    tr2, va2 = split_by_group(m2, val_frac=0.08, seed=102)
    tr3, va3 = split_by_group(m3, val_frac=0.12, seed=103)
    tr4, va4 = split_by_group(m4, val_frac=0.12, seed=104)
    tr5, va5 = split_by_group(m5, val_frac=0.15, seed=105)

    # Gently upsample genuine multi-step reasoning chains (M5) 2x in train ONLY (never val!)
    train_all = tr1 + tr2 + tr3 + tr4 + tr5 + tr5
    val_all = va1 + va2 + va3 + va4 + va5
    assert not ({x["group"] for x in train_all} & {x["group"] for x in val_all}), "Cross-track group leak!"

    rng = random.Random(20261227)
    rng.shuffle(train_all)
    for fn, rows in (("train.jsonl", train_all), ("val.jsonl", val_all)):
        with (args.out_dir / fn).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "math_reasoning_v2_cpt_plus_genuine_think",
        "zero_leakage_verified": True,
        "prose_index_cc0_verified": prose_mod is not None,
        "dropped_cc0_rights_gate": {"M2": drop_m2, "M3": drop_m3, "M5": drop_m5},
        "dropped_m3_ops_tsv_noise": drop_m3_noise,
        "counts": {
            "train_total": len(train_all),
            "val_total": len(val_all),
            "by_mode_train": dict(collections.Counter(r["mode"] for r in train_all)),
            "by_mode_val": dict(collections.Counter(r["mode"] for r in val_all)),
            "by_track_train": dict(collections.Counter(r["track"] for r in train_all)),
            "by_track_val": dict(collections.Counter(r["track"] for r in val_all)),
            "by_license_train": dict(collections.Counter(r["license"] for r in train_all)),
        },
        "m1_top_papers": dict(collections.Counter(r["paper"] for r in m1).most_common(25)),
        "m2_areas": dict(collections.Counter(r["area"] for r in m2).most_common()),
        "m3_relations": dict(collections.Counter(r["relation"] for r in m3).most_common()),
    }
    (args.out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
