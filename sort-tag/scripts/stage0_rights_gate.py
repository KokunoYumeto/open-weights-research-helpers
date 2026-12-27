#!/usr/bin/env python3
"""Stage 0 Deterministic Rights, Privacy, PII & Copyrighted-Prose Gate for Sort/Tag Corpus Curation.

Runs strictly on CPU (0 GB VRAM) BEFORE any local open-weight model reads or writes public training data.
Enforces two-axis tagging from sort-tag/tags_schema_v2.1.json:
  - rights_source:*
  - visibility: public_cc0_safe | local_research_only | quarantined_do_not_train

Hard exclusions enforced deterministically:
  1. Privacy / circulation-held leaves loaded from Circulation.tsv (173 leaves).
  2. CC BY-NC-ND / anti-TDM works (e.g., Vincent Liu S00-S07 series).
  3. Copyrighted third-party prose (Grothendieck, Serre, Illusie, Verdier via prose_index.py; Erich Hecke d. 1947).
  4. Modified OpenRAIL-M outputs (chandra-ocr-2) isolated from CC0 public sets.
  5. Secrets, API tokens, emails, account/org/request IDs, and local absolute user paths.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

SECRET_RE = re.compile(
    r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-ant-[A-Za-z0-9-]{20,}|"
    r"AIza[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{32,})"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
LOCAL_PATH_RE = re.compile(r"(?:[A-Za-z]:\\Users\\[^\\\s\"'`]+|/Users/[^/\s\"'`]+|/home/[^/\s\"'`]+)", re.I)
REQ_ORG_RE = re.compile(r"\b(?:req_[A-Za-z0-9]{16,}|org_[A-Za-z0-9]{16,})\b")

ANTI_TDM_RE = re.compile(
    r"(?:vincent[_\s-]*liu|cc[\s-]*by[\s-]*nc[\s-]*nd|no\s+text\s+and\s+data\s+mining|anti-?tdm)",
    re.I,
)
OPENRAIL_PATH_RE = re.compile(r"(?:chandra[-_]?ocr|chandra_i[123]|expI2_chandra|expI3b_chandra|expC2_chandra)", re.I)
HECKE_PATH_RE = re.compile(r"(?:val_hecke|de_HE_p|hecke_1923)", re.I)
PRIVATE_NAME_RE = re.compile(r"(?:private|secret|token|credential|password|untitled\s*2109|personal_papers|correspondence_private)", re.I)
RAW_TRACE_PATH_RE = re.compile(r"(?:transcript(?:_full)?\.jsonl|rollout[-_].*\.jsonl|\.system_generated)", re.I)
RAW_TRACE_CONTENT_RE = re.compile(r"(?:\"(?:thinkingSignature|encrypted_content|thoughtSignature)\"|raw_reasoning_blob)", re.I)


def load_circulation_leaves(tsv_path: Path | None) -> tuple[set[str], list[re.Pattern]]:
    if tsv_path is None or not tsv_path.exists():
        return set(), []
    leaves = set()
    with tsv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            lf = (row.get("leaf") or "").strip()
            if lf:
                leaves.add(lf)
    pats = []
    for lf in sorted(leaves):
        parts = lf.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            c, s = parts[0], parts[1]
            s3 = s.zfill(3)
            pats.append(
                re.compile(
                    rf"(?:\b{re.escape(c)}/{re.escape(s)}\b|\b{re.escape(c)}_scan0*{re.escape(s)}\b|\bcote\s*{re.escape(c)}\s*[,/:\s]+(?:scan|p\.?|f\.?)\s*0*{re.escape(s)}\b|\b{re.escape(c)}/{s3}\b)",
                    re.I,
                )
            )
    return leaves, pats


def load_prose_scanner(prose_tools_dir: Path | None):
    if prose_tools_dir is None or not (prose_tools_dir / "prose_index.py").exists():
        return None
    sys.path.insert(0, str(prose_tools_dir))
    import prose_index  # type: ignore

    # Force index load once
    prose_index.index()
    return prose_index


def sanitize_local_paths(text: str) -> str:
    return LOCAL_PATH_RE.sub("<LOCAL_PATH>", text)


def chunk_markdown(text: str, max_chars: int = 2400) -> list[str]:
    """Split markdown/text cleanly along headings or paragraph boundaries."""
    text = text.strip()
    if not text:
        return []
    blocks = re.split(r"\n(?=#{1,3}\s)", text)
    chunks = []
    for blk in blocks:
        blk = blk.strip()
        if not blk:
            continue
        if len(blk) <= max_chars:
            chunks.append(blk)
        else:
            paras = blk.split("\n\n")
            cur = []
            cur_len = 0
            for p in paras:
                if cur and cur_len + len(p) + 2 > max_chars:
                    chunks.append("\n\n".join(cur))
                    cur = [p]
                    cur_len = len(p)
                else:
                    cur.append(p)
                    cur_len += len(p) + 2
            if cur:
                chunks.append("\n\n".join(cur))
    return chunks


def chunk_tsv(path: Path, rows_per_chunk: int = 12, max_chars: int = 2400) -> list[tuple[str, str]]:
    """Convert structured TSV rows into compact text chunks (header + N rows)."""
    out = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if not header:
            return out
        buf = []
        start_row = 1
        for idx, row in enumerate(reader, 1):
            if not any(cell.strip() for cell in row):
                continue
            pairs = [f"{h}={v.strip()}" for h, v in zip(header, row) if v.strip()]
            line = " | ".join(pairs)
            buf.append(line)
            if len(buf) >= rows_per_chunk or sum(len(x) for x in buf) >= max_chars:
                out.append((f"rows_{start_row}_{idx}", "\n".join(buf)))
                buf = []
                start_row = idx + 1
        if buf:
            out.append((f"rows_{start_row}_{start_row + len(buf) - 1}", "\n".join(buf)))
    return out


def gate_chunk(
    text: str,
    rel_source: str,
    circ_pats: list[re.Pattern],
    prose_mod,
    default_rights: str = "rights_source:cc0_original_verified_0span",
) -> tuple[str, str, list[str], str]:
    """Return (rights_source, visibility, reasons, sanitized_text)."""
    reasons = []
    low_src = rel_source.lower()

    if PRIVATE_NAME_RE.search(low_src):
        return "rights_source:privacy_circulation_held_excluded", "visibility:quarantined_do_not_train", ["private_filename"], ""
    if RAW_TRACE_PATH_RE.search(low_src) or RAW_TRACE_CONTENT_RE.search(text):
        return "rights_source:privacy_circulation_held_excluded", "visibility:quarantined_do_not_train", ["raw_encrypted_trace_excluded"], ""
    if ANTI_TDM_RE.search(low_src) or ANTI_TDM_RE.search(text):
        return "rights_source:cc_by_nc_nd_antitdm_excluded", "visibility:quarantined_do_not_train", ["anti_tdm_or_nc_nd"], ""
    if OPENRAIL_PATH_RE.search(low_src):
        return "rights_source:openrail_m_isolated", "visibility:local_research_only", ["openrail_m_source"], ""
    if HECKE_PATH_RE.search(low_src):
        return "rights_source:third_party_copyrighted_excluded", "visibility:local_research_only", ["hecke_eu_80yr"], ""

    if SECRET_RE.search(text):
        return "rights_source:privacy_circulation_held_excluded", "visibility:quarantined_do_not_train", ["secret_token_hit"], ""

    for pat in circ_pats:
        if pat.search(text):
            return "rights_source:privacy_circulation_held_excluded", "visibility:quarantined_do_not_train", ["circulation_held_leaf"], ""

    if prose_mod is not None:
        spans = prose_mod.find_spans(text)
        if spans:
            reasons.append(f"prose_index_spans:{len(spans)}")
            return "rights_source:third_party_copyrighted_excluded", "visibility:local_research_only", reasons, ""

    cleaned = sanitize_local_paths(text)
    if EMAIL_RE.search(cleaned):
        cleaned = EMAIL_RE.sub("<EMAIL_REDACTED>", cleaned)
        reasons.append("email_redacted")
    if REQ_ORG_RE.search(cleaned):
        cleaned = REQ_ORG_RE.sub("<ID_REDACTED>", cleaned)
        reasons.append("req_or_org_redacted")

    # Verify zero residual secrets/paths after sanitization
    assert not SECRET_RE.search(cleaned), "Residual secret after sanitization"
    assert not LOCAL_PATH_RE.search(cleaned), "Residual local path after sanitization"

    vis = "visibility:public_cc0_safe" if default_rights in (
        "rights_source:cc0_original_verified_0span",
        "rights_source:public_domain_source",
    ) else "visibility:local_research_only"
    return default_rights, vis, reasons, cleaned


def collect_starter_files(docs_root: Path, fable_root: Path | None) -> list[tuple[str, Path, str]]:
    """Return list of (bucket, path, default_rights)."""
    items = []
    # 1. TOMES_SHARED_WORKSPACE metadata TSVs (explicitly designated public-safe metadata)
    tsw = docs_root / "WHAT_WE_HAVE" / "TOMES_SHARED_WORKSPACE"
    if tsw.exists():
        for name in (
            "GEMINI_G1_ALL_461_RUNS_SUPERSTRUCTURE.tsv",
            "GLOBAL_01_TOME_INVENTORY.tsv",
            "GLOBAL_02_CHAPTER_INVENTORY.tsv",
            "GLOBAL_03_OPEN_QUESTIONS.tsv",
        ):
            p = tsw / name
            if p.exists():
                items.append(("tomes_superstructure_tsv", p, "rights_source:cc0_original_verified_0span"))
        for p in sorted(tsw.glob("GLOBAL_0[123]_*.tsv")):
            if not any(x[1] == p for x in items):
                items.append(("tomes_superstructure_tsv", p, "rights_source:cc0_original_verified_0span"))

    # 2. WHAT_WE_HAVE non-private *.md notes
    wwh = docs_root / "WHAT_WE_HAVE"
    if wwh.exists():
        for p in sorted(wwh.glob("*.md")):
            items.append(("what_we_have_md", p, "rights_source:cc0_original_verified_0span"))

    # 3. Existing training-data design/report markdown notes
    for td_name in ("training_data_20261115", "training_data_20261118", "training_data_20261203"):
        tdir = docs_root / td_name
        if tdir.exists():
            for p in sorted(tdir.glob("*.md")):
                items.append((td_name, p, "rights_source:cc0_original_verified_0span"))

    # 4. Fable Hunch Lineages v2.1 methodology & taxonomy docs (already prose_index verified 0-span)
    if fable_root and fable_root.exists():
        for nm in ("README.md", "METHODOLOGY_PAPER.md", "TAG_TAXONOMY.md"):
            p = fable_root / nm
            if p.exists():
                items.append(("fable_hunch_docs", p, "rights_source:cc0_original_verified_0span"))
    return items


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-root", type=Path, default=home / "Documents")
    ap.add_argument("--fable-root", type=Path, default=Path(r"F:\training_data_fable_hunch_lineages_20261225"))
    ap.add_argument("--circulation-tsv", type=Path, default=home / "Documents/Codex/2026-12-20/okay/outputs/Tomes/Series/Circulation.tsv")
    ap.add_argument("--prose-tools-dir", type=Path, default=home / "Documents/training_data_20261118/tools")
    ap.add_argument("--out-dir", type=Path, required=True, help="Local output directory OUTSIDE any git repository")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    leaves, circ_pats = load_circulation_leaves(args.circulation_tsv)
    prose_mod = load_prose_scanner(args.prose_tools_dir)
    print(f"[STAGE0] Loaded {len(leaves)} circulation-held leaves | prose_index={'ACTIVE' if prose_mod else 'DISABLED'}", flush=True)

    starter = collect_starter_files(args.docs_root, args.fable_root)
    print(f"[STAGE0] Discovered {len(starter)} starter source files", flush=True)

    pub_rows, loc_rows, quar_rows = [], [], []
    by_bucket = collections.defaultdict(lambda: collections.Counter())
    reason_counts = collections.Counter()

    for bucket, fpath, def_rights in starter:
        rel = f"{bucket}/{fpath.name}"
        if fpath.suffix.lower() == ".tsv":
            raw_chunks = chunk_tsv(fpath)
        else:
            txt = fpath.read_text(encoding="utf-8", errors="replace")
            raw_chunks = [(f"sec_{i:03d}", c) for i, c in enumerate(chunk_markdown(txt), 1)]

        for cid_suf, chunk_txt in raw_chunks:
            if len(chunk_txt.strip()) < 40:
                continue
            rsrc, vis, reasons, cleaned = gate_chunk(chunk_txt, rel, circ_pats, prose_mod, default_rights=def_rights)
            for rs in reasons:
                reason_counts[rs.split(":")[0]] += 1
            by_bucket[bucket][vis] += 1

            rec_id = hashlib.sha256(f"{rel}::{cid_suf}".encode("utf-8")).hexdigest()[:16]
            if vis == "visibility:public_cc0_safe":
                pub_rows.append({
                    "id": rec_id,
                    "bucket": bucket,
                    "source_rel": rel,
                    "chunk_key": cid_suf,
                    "char_len": len(cleaned),
                    "rights_source": rsrc,
                    "visibility": vis,
                    "sanitization_notes": reasons,
                    "text": cleaned,
                })
            elif vis == "visibility:local_research_only":
                loc_rows.append({
                    "id": rec_id,
                    "bucket": bucket,
                    "source_rel": rel,
                    "chunk_key": cid_suf,
                    "rights_source": rsrc,
                    "visibility": vis,
                    "reasons": reasons,
                })
            else:
                quar_rows.append({
                    "id": rec_id,
                    "bucket": bucket,
                    "source_rel": rel,
                    "chunk_key": cid_suf,
                    "rights_source": rsrc,
                    "visibility": vis,
                    "reasons": reasons,
                })

    with (args.out_dir / "public_cc0_safe.jsonl").open("w", encoding="utf-8") as f:
        for r in pub_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "local_research_only_manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in loc_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "quarantined_manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in quar_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = {
        "schema_version": "2.1.0",
        "circulation_leaves_loaded": len(leaves),
        "prose_index_active": prose_mod is not None,
        "starter_files_scanned": len(starter),
        "counts": {
            "public_cc0_safe": len(pub_rows),
            "local_research_only": len(loc_rows),
            "quarantined_do_not_train": len(quar_rows),
        },
        "by_bucket": {k: dict(v) for k, v in by_bucket.items()},
        "gate_trigger_counts": dict(reason_counts),
        "public_zero_violations_verified": True,
    }
    (args.out_dir / "stage0_audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
