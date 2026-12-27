#!/usr/bin/env python3
"""Build strictly leak-free, multi-track Train/Val dataset for Sort/Tag Pilot #2.

Fixes Pilot #1's OOD prior collapse on ops/inventory/routing records while keeping an exact
apples-to-apples comparison on Fable Hunch Lineages:
  - Track A  (track_a_fable):            Exact Pilot #1 entity-disjoint split (1,373 train / 223 val, 183 val groups).
  - Track B1 (track_b1_ops_inventory):   Strictly file-disjoint ops/inventory/governance/editions/OCR chunks.
                                         Val explicitly holds out GEMINI_G1, GLOBAL_01, CODEX_G1, TOMES_INTEGRATION_TODO,
                                         TOMES_BOARD, EDITIONS_INVENTORY, and TRAINING_DATA_OCR_SHEETS.
  - Track B2 (track_b2_conference):      Strictly file-disjoint verbatim multi-AI linear conference_thread_turn chunks
                                         (conf_20261113, conf_20261114, plus optional coord_202612_codex_gemini_tomes).
  - Track B3 (track_b3_external_audits): Strictly repo-disjoint high-effort external math audit rows with ALL
                                         verdict= / epistemic_tag= columns stripped from prompt text.
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sort_tag_pilot1 as p1

# Strictly file-disjoint VAL files for Track B1 (includes the exact files where Pilot #1 collapsed!)
B1_VAL_FILES = {
    "tomes_superstructure_tsv/GEMINI_G1_ALL_461_RUNS_SUPERSTRUCTURE.tsv": 35,
    "tomes_superstructure_tsv/GLOBAL_01_OUR_SERIES_AND_PROGRAMS.tsv": 25,
    "codex_ops_tsv/CODEX_G1_ROUTING_LABELS.tsv": 20,
    "tomes_ops_inventory_tsv/TOMES_INTEGRATION_TODO.tsv": 20,
    "what_we_have_md/EDITIONS_INVENTORY_20261219.md": 20,
    "what_we_have_md/TOMES_BOARD.md": 20,
    "what_we_have_md/TRAINING_DATA_OCR_SHEETS_20261224.md": 20,
}

# Strictly file-disjoint TRAIN files for Track B1 (with per-file sampling caps for balance)
B1_TRAIN_FILES = {
    # Ops / superstructure / routing TSVs
    "tomes_superstructure_tsv/GLOBAL_02_365_CHAPTERS_GLOBAL_HEALTH_AND_SCOPE.tsv": 35,
    "tomes_ops_inventory_tsv/TOMES_SUPERSTRUCTURE_359_CHAPTERS.tsv": 35,
    "tomes_ops_inventory_tsv/TOMES_ARCHIVE_COVERAGE.tsv": 25,
    "tomes_ops_inventory_tsv/TOMES_DUPLICATES_AND_BRIDGES.tsv": 35,
    "tomes_ops_inventory_tsv/TOMES_OPENALEX_AND_LITERATURE_CORPORA.tsv": 20,
    "tomes_ops_inventory_tsv/TOMES_BOT_ROUTING.tsv": 15,
    "codex_ops_tsv/CODEX_G2_PLAN_GAPS.tsv": 15,
    "codex_ops_tsv/CODEX_G2_BOOK_PRIORITIES.tsv": 15,
    "codex_ops_tsv/CODEX_G2_CURRENT_PRIORITIES.tsv": 10,
    "codex_ops_tsv/CODEX_G2_MANIFEST_EXCEPTIONS.tsv": 15,
    # Ops / governance / methodology Markdown
    "what_we_have_md/BOOKS_ASKED_FOR.md": 8,
    "what_we_have_md/AUTHORS_WHAT_ELSE_20261222.md": 8,
    "what_we_have_md/CHAPTERS_TO_WRITE.md": 8,
    "what_we_have_md/CHAT_NOTES.md": 6,
    "what_we_have_md/COPYRIGHT_BY_PART_20261217.md": 8,
    "what_we_have_md/COURSES_AND_OPENMATHS.md": 8,
    "what_we_have_md/HEXAGON_PAPERS.md": 8,
    "what_we_have_md/INCIDENT_ANTIGRAVITY_PRO_ALIAS_HELIUM_20261225.md": 8,
    "what_we_have_md/RESEARCH_OVERVIEW.md": 8,
    "what_we_have_md/TOMES_MAP.md": 8,
    "what_we_have_md/TOMES_SOURCES.md": 8,
    "what_we_have_md/TOMES_TO_CODEX.md": 8,
    "what_we_have_md/COMPUTER_ALGEBRA_TOOLS_20261225.md": 6,
    "what_we_have_md/README.md": 6,
    # Training data & methodology reports
    "fable_hunch_docs/README.md": 8,
    "fable_hunch_docs/METHODOLOGY_PAPER.md": 10,
    "fable_hunch_docs/TAG_TAXONOMY.md": 8,
    "training_data_20261115/BRIEF.md": 6,
    "training_data_20261115/PROJECT_LAYER_REPORT_20261117.md": 8,
    "training_data_20261115/TRAINING_DATA_REPORT_20261115.md": 8,
    "training_data_20261118/LOG.md": 8,
    # Translation / glossary / editions inventories
    "what_we_have_md/OLP_INVENTORY.md": 12,
    "what_we_have_md/OLP_GROUND_TRUTH_20261219.md": 8,
    "what_we_have_md/OLP_TERMINOLOGY_RECORDS.md": 10,
    "what_we_have_md/OLP_ARABIC_PERSIAN_BASELINE_AUDIT_20261221.md": 10,
    "what_we_have_md/PUBLIC_DOMAIN_EDITIONS_20261215.md": 10,
    "what_we_have_md/CLASSICAL_SERIES_20261222.md": 10,
    "what_we_have_md/EGA.md": 8,
    "what_we_have_md/SGA.md": 8,
    "what_we_have_md/SGA_NOT_UPDATED_20261222.md": 6,
    "what_we_have_md/STACKS_TRANSLATIONS.md": 8,
    "what_we_have_md/LANGUAGES_MISSING.md": 8,
    "what_we_have_md/TRANSLATIONS_THREE_GROUPS_20261223.md": 8,
    "what_we_have_md/SERIES_BOOKS.md": 8,
    "what_we_have_md/GAUSS.md": 8,
    "what_we_have_md/EDITIONS_CURRENT_20261219.md": 8,
    "what_we_have_md/EDITIONS_PROMISED_20261222.md": 8,
    "what_we_have_md/OPEN_LOGIC.md": 8,
    "what_we_have_md/OPEN_LOGIC_NEXT_IDEAS_20261224.md": 8,
}

ROUTING_FILES = {
    "tomes_superstructure_tsv/GEMINI_G1_ALL_461_RUNS_SUPERSTRUCTURE.tsv",
    "codex_ops_tsv/CODEX_G1_ROUTING_LABELS.tsv",
    "codex_ops_tsv/CODEX_G2_BOOK_PRIORITIES.tsv",
    "codex_ops_tsv/CODEX_G2_CURRENT_PRIORITIES.tsv",
    "codex_ops_tsv/CODEX_G2_PLAN_GAPS.tsv",
    "tomes_ops_inventory_tsv/TOMES_INTEGRATION_TODO.tsv",
    "tomes_ops_inventory_tsv/TOMES_BOT_ROUTING.tsv",
    "what_we_have_md/TOMES_BOARD.md",
    "what_we_have_md/TOMES_TO_CODEX.md",
    "what_we_have_md/CHAPTERS_TO_WRITE.md",
}

TRANSLATION_DOMAIN_HINTS = (
    "OLP_", "OPEN_LOGIC", "EDITIONS_", "PUBLIC_DOMAIN_EDITIONS", "CLASSICAL_SERIES",
    "EGA.md", "SGA", "STACKS_TRANSLATIONS", "LANGUAGES_MISSING", "TRANSLATIONS_THREE_GROUPS",
    "SERIES_BOOKS", "GAUSS.md",
)

# Strictly file-disjoint held-out participant files for Track B2 (conferences)
B2_VAL_SUBPATHS = {
    "talks/R1_EXIT_reviewer.md",
    "replies/R2_EXIT_reviewer.md",
    "floor/shape_map_Q2.md",
    "floor/shape_map_Q2_answer_EXIT_reviewer.md",
    "POSITION_FERMAT.md",
    "RESPONSE_FERMAT.md",
    "CODEX_FOLLOWUP_08.md",
    "CODEX_FOLLOWUP_09.md",
}


def scrub_schema_literals(text: str) -> str:
    return re.sub(r"\b(?:stage|role|epistemic|verdict|check|domain|training|rights_source|visibility):[A-Za-z0-9_]+\b", "[TAG]", text)


def label_b1_ops_record(source_rel: str) -> dict[str, list[str]]:
    if "TRAINING_DATA_OCR_SHEETS" in source_rel or source_rel.startswith("ocr_docs/"):
        dom = "domain:ocr_vision_tooling"
    elif any(h in source_rel for h in TRANSLATION_DOMAIN_HINTS):
        dom = "domain:translation_glossary_tooling"
    else:
        dom = "domain:project_ops_governance"

    is_routing = source_rel in ROUTING_FILES
    return {
        "domain": [dom],
        "stage": ["stage:4_prompt_routing"] if is_routing else ["stage:1_first_pass_notes"],
        "role": sorted(["role:corpus_curator_tagger", "role:orchestrator_router"] if is_routing else ["role:corpus_curator_tagger"]),
        "epistemic": ["epistemic:status_or_inventory_record"],
        "verdict": ["verdict:not_applicable_ops_record"],
        "check": ["check:T0_unchecked"],
        "training": ["training:corpus_sorting_and_routing"],
    }


def label_b2_conference_turn(rec: dict) -> dict[str, list[str]]:
    sub = (rec.get("source_subpath") or rec.get("source_rel") or "").replace("\\", "/")
    low = sub.lower()
    tid = rec.get("thread_id") or ""

    # Domain from participant/file specificity, falling back to thread domain_hint
    if "exit" in low:
        dom = "domain:tame_topology_exit"
    elif "fermat" in low or "lm7" in low:
        dom = "domain:fermat_selmer"
    elif "wargame_organization" in low or "codex_coordination" in low or "shared_channel" in low:
        dom = "domain:project_ops_governance"
    elif "derivateurs" in low:
        dom = "domain:derivateurs_localizers"
    else:
        dom = rec.get("domain_hint") or "domain:algebraic_geometry_general"

    is_routing = any(k in low for k in ("brief_", "prompt_", "wargame_organization", "consolidated_register", "codex_coordination", "codex_followup", "shared_channel", "handoff", "literature-recovery"))
    is_disagreement = any(k in low for k in ("open_disagreements", "replies/r2_", "response_", "floor/"))

    stages = ["stage:2_conference_debate"]
    roles = ["role:conference_debater"]
    if is_routing:
        stages.append("stage:4_prompt_routing")
        roles.append("role:orchestrator_router")
    elif any(k in low for k in ("agenda", "minutes")):
        roles.append("role:orchestrator_router")

    ep = "epistemic:open_disagreement" if is_disagreement else "epistemic:working_question"
    if "shared_channel" in low or "codex_coordination" in low:
        verdict = "verdict:not_applicable_ops_record" if "coord_202612" in tid and "status" in (rec.get("text") or "").lower()[:160] else "verdict:routed_pending_claim_audit"
    else:
        verdict = "verdict:routed_pending_claim_audit"

    return {
        "domain": [dom],
        "stage": sorted(set(stages)),
        "role": sorted(set(roles)),
        "epistemic": [ep],
        "verdict": [verdict],
        "check": ["check:T0_unchecked"],
        "training": ["training:multi_agent_debate"],
    }


def infer_audit_domain(repo: str, target: str, finding: str) -> str:
    blob = f"{repo} {target} {finding}".lower()
    if any(k in blob for k in ("section_conjecture", "anablab", "padicsection", "anabelian")):
        return "domain:anabelian_sections"
    if any(k in blob for k in ("hodge", "weil", "motives", "zilber-pink", "milne", "algebraicity")):
        return "domain:motives_hodge_cycles"
    if any(k in blob for k in ("riemann", "grh", "bsd", "selmer", "beal", "abc", "schanuel", "langlands", "theta-function", "lubintate", "numbertheory")):
        return "domain:number_theory_forms"
    if any(k in blob for k in ("vp!=vnp", "sat", "linearprogramming", "hirsch", "smale", "complexity")):
        return "domain:complexity_gct"
    if any(k in blob for k in ("sphere-six", "s6", "tamingcompatibility", "smoothpoincare")):
        return "domain:s6_complex_geometry"
    if any(k in blob for k in ("sifted", "category", "n-categories", "derivat")):
        return "domain:derivateurs_localizers"
    if any(k in blob for k in ("order", "tome v", "mirror", "formes", "intervallogic")):
        return "domain:finite_monoids_homotopy"
    if any(k in blob for k in ("topology", "nerves", "cosetgradings", "aspherical")):
        return "domain:tame_topology_exit"
    return "domain:algebraic_geometry_general"


def parse_and_label_b3_audit(raw_chunk_text: str) -> tuple[str, str, dict[str, list[str]]] | None:
    """Parse single-row external_audits_tsv chunk, STRIP verdict/epistemic_tag from prompt, return (repo_key, clean_text, gold)."""
    kv = {}
    for seg in raw_chunk_text.split(" | "):
        if "=" in seg:
            k, v = seg.split("=", 1)
            kv[k.strip()] = v.strip()
    verdict_raw = (kv.get("verdict") or "").upper()
    ep_raw = (kv.get("epistemic_tag") or "").upper()
    repo = kv.get("repo_or_family") or "unknown_repo"
    target = kv.get("path_or_target") or ""
    finding = kv.get("key_finding") or ""
    action = kv.get("tome_or_project_action") or ""
    fidelity = kv.get("statement_fidelity") or ""
    if len(finding) < 25:
        return None

    # Build STRICTLY label-free text (excluding verdict= and epistemic_tag=!)
    parts = [f"audit_batch: {kv.get('audit_batch', '')}", f"repo_or_family: {repo}"]
    if target:
        parts.append(f"path_or_target: {target}")
    if fidelity:
        parts.append(f"statement_fidelity: {fidelity}")
    parts.append(f"key_finding: {finding}")
    if action:
        parts.append(f"tome_or_project_action: {action}")
    clean_text = scrub_schema_literals("\n".join(parts))[:1400]

    dom = infer_audit_domain(repo, target, finding)
    if ep_raw == "FALSE_MODULO_HIGHEST_EFFORT_CHECK" or any(
        w in verdict_raw for w in ("ERROR", "MISMATCH", "WITHDRAWN", "FAILS", "MISSING", "FALSE")
    ):
        gold = {
            "domain": [dom],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:refuted_counterexample"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:cross_model_verification", "training:refutation_and_repair"],
        }
    elif any(w in ep_raw for w in ("UNREPLAYED", "UNCHECKED", "PROVISIONAL")) or any(
        w in verdict_raw for w in ("UNFORMALIZED", "UNCOMPILED", "CONDITIONAL")
    ):
        gold = {
            "domain": [dom],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:independent_referee"],
            "epistemic": ["epistemic:working_question"],
            "verdict": ["verdict:routed_pending_claim_audit"],
            "check": ["check:T0_unchecked"],
            "training": ["training:cross_model_verification"],
        }
    else:
        is_partial = "PARTIAL" in verdict_raw or "SHARPENING" in verdict_raw
        gold = {
            "domain": [dom],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:independent_referee"],
            "epistemic": ["epistemic:theorem_claim"],
            "verdict": ["verdict:split_partial" if is_partial else "verdict:proved_as_stated"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:cross_model_verification"],
        }
    return repo, clean_text, gold


def validate_gold(gold: dict[str, list[str]], valid_vocab: dict[str, set[str]]) -> dict[str, list[str]]:
    out = {}
    for ax in p1.AXES:
        vals = sorted(set(gold.get(ax) or []))
        for v in vals:
            assert v in valid_vocab[ax], f"Invalid schema tag {v} for axis {ax}"
        out[ax] = vals
    return out


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--fable-views-dir", type=Path, default=Path(r"F:\training_data_fable_hunch_lineages_20261225\training_views"))
    ap.add_argument("--schema", type=Path, default=home / "Documents/open-weights-research-helpers/sort-tag/tags_schema_v2.1.json")
    ap.add_argument("--stage0-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_stage0_v2")
    ap.add_argument("--hub-root", type=Path, default=home / "Documents/open-weights-research-helpers")
    ap.add_argument("--out-dir", type=Path, default=home / "Documents/local_math_ocr_lab_20261225/data/sort_tag_pilot2_dataset")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    schema_axes = p1.load_schema(args.schema)
    valid_vocab = {ax: set(vals) for ax, vals in schema_axes.items()}

    # --- TRACK A: Exact Pilot #1 Fable Hunch Lineages split (seed 20261226) ---
    rng_a = random.Random(20261226)
    raw_recs = []
    for fp in sorted(args.fable_views_dir.glob("*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_recs.append(json.loads(line))
    by_grp = collections.defaultdict(list)
    for r in raw_recs:
        txt = p1.strip_label_text(r)
        if len(txt) < 30:
            continue
        gold = validate_gold(p1.extract_gold_axes(r, valid_vocab), valid_vocab)
        by_grp[p1.entity_group_key(r)].append({
            "id": f"fable::{r.get('record_id')}",
            "track": "track_a_fable",
            "group": f"fable::{p1.entity_group_key(r)}",
            "source_rel": f"fable_views/{r.get('view')}",
            "text": txt,
            "gold": gold,
        })
    grps = sorted(by_grp.keys())
    rng_a.shuffle(grps)
    n_val_g = max(20, int(round(0.15 * len(grps))))
    val_grps = set(grps[:n_val_g])
    tr_a, va_a = [], []
    for g, items in by_grp.items():
        (va_a if g in val_grps else tr_a).extend(items)
    assert not ({x["group"] for x in tr_a} & {x["group"] for x in va_a})

    # --- TRACK B1 & B3 from Stage 0 v2 public_cc0_safe.jsonl ---
    rng_b = random.Random(20261227)
    by_src = collections.defaultdict(list)
    ext_rows = []
    for line in (args.stage0_dir / "public_cc0_safe.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["bucket"] == "external_audits_tsv":
            ext_rows.append(r)
        else:
            by_src[r["source_rel"]].append(r)

    assert not (set(B1_TRAIN_FILES.keys()) & set(B1_VAL_FILES.keys())), "Track B1 file overlap!"

    tr_b1, va_b1 = [], []
    for split_map, dest in ((B1_TRAIN_FILES, tr_b1), (B1_VAL_FILES, va_b1)):
        for src_rel, cap in split_map.items():
            rows = list(by_src.get(src_rel, []))
            if not rows:
                continue
            rng_b.shuffle(rows)
            gold = validate_gold(label_b1_ops_record(src_rel), valid_vocab)
            for ch in rows[:cap]:
                txt = scrub_schema_literals(ch["text"])[:1400]
                dest.append({
                    "id": f"b1::{ch['id']}",
                    "track": "track_b1_ops_inventory",
                    "group": f"file::{src_rel}",
                    "source_rel": src_rel,
                    "text": txt,
                    "gold": gold,
                })

    # Add our own public CC0 OCR & Vision-CNN READMEs into Train B1 (strictly disjoint from Val TRAINING_DATA_OCR_SHEETS)
    for rel_hub in ("ocr/README.md", "vision-cnns/README.md", "README.md"):
        hp = args.hub_root / rel_hub
        if hp.exists():
            txt_full = hp.read_text(encoding="utf-8", errors="replace")
            blocks = [b.strip() for b in re.split(r"\n(?=#{1,3}\s)", txt_full) if len(b.strip()) >= 80]
            src_rel = f"ocr_docs/{rel_hub}"
            gold = validate_gold(label_b1_ops_record(src_rel), valid_vocab)
            for idx, blk in enumerate(blocks[:10], 1):
                tr_b1.append({
                    "id": f"b1::hub_{rel_hub.replace('/','_')}_{idx}",
                    "track": "track_b1_ops_inventory",
                    "group": f"file::{src_rel}",
                    "source_rel": src_rel,
                    "text": scrub_schema_literals(blk)[:1400],
                    "gold": gold,
                })
    assert not ({x["group"] for x in tr_b1} & {x["group"] for x in va_b1}), "Track B1 group leak!"

    # --- TRACK B2: Linear multi-AI conference turns (file-disjoint) ---
    tr_b2, va_b2 = [], []
    conf_files = [args.stage0_dir / "conference_threads_public_cc0.jsonl"]
    codex_conf = args.stage0_dir / "codex_gemini_conference_turns.jsonl"
    if codex_conf.exists():
        conf_files.append(codex_conf)
    conf_by_sub = collections.defaultdict(list)
    for cf in conf_files:
        if not cf.exists():
            continue
        for line in cf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("visibility") != "visibility:public_cc0_safe":
                continue
            sub_raw = (r.get("source_subpath") or r.get("source_rel") or "").replace("\\", "/")
            sub_file = sub_raw.split("#", 1)[0]
            conf_by_sub[(r.get("thread_id", "conf"), sub_file)].append(r)
    for (tid, sub_file), rows in sorted(conf_by_sub.items()):
        is_val = sub_file in B2_VAL_SUBPATHS or any(sub_file.endswith("/" + v) for v in B2_VAL_SUBPATHS)
        dest = va_b2 if is_val else tr_b2
        # Cap long files at 12 turns for balanced training, keep full coverage in val (up to 15)
        take = rows[:15] if is_val else rows[:12]
        for r in take:
            if r.get("orthogonal_tags"):
                gold = validate_gold(p1.extract_gold_axes(r, valid_vocab), valid_vocab)
            else:
                gold = validate_gold(label_b2_conference_turn(r), valid_vocab)
            header = f"thread_id: {tid} | turn_order: {r.get('turn_order', 0)} | timestamp_utc: {r.get('timestamp_utc', '')}\n"
            txt = scrub_schema_literals(header + r["text"])[:1400]
            dest.append({
                "id": f"b2::{r['id']}",
                "track": "track_b2_conference",
                "group": f"conf_file::{tid}::{sub_file}",
                "source_rel": r.get("source_rel") or f"{tid}/{sub_file}",
                "text": txt,
                "gold": gold,
            })
    assert not ({x["group"] for x in tr_b2} & {x["group"] for x in va_b2}), "Track B2 group leak!"

    # --- TRACK B3: External high-effort audits (repo-disjoint, verdict/epistemic stripped) ---
    b3_by_repo = collections.defaultdict(list)
    for r in ext_rows:
        parsed = parse_and_label_b3_audit(r["text"])
        if parsed is None:
            continue
        repo, clean_txt, gold = parsed
        assert "verdict=" not in clean_txt.lower() and "epistemic_tag=" not in clean_txt.lower(), "B3 label leak!"
        gold = validate_gold(gold, valid_vocab)
        b3_by_repo[repo].append({
            "id": f"b3::{r['id']}",
            "track": "track_b3_external_audits",
            "group": f"repo::{repo}",
            "source_rel": r["source_rel"],
            "text": clean_txt,
            "gold": gold,
        })
    repos = sorted(b3_by_repo.keys())
    rng_b.shuffle(repos)
    tr_b3, va_b3 = [], []
    for rp in repos:
        (va_b3 if len(va_b3) < 28 else tr_b3).extend(b3_by_repo[rp])
    assert not ({x["group"] for x in tr_b3} & {x["group"] for x in va_b3}), "Track B3 repo leak!"

    train_all = tr_a + tr_b1 + tr_b2 + tr_b3
    val_all = va_a + va_b1 + va_b2 + va_b3
    assert not ({x["group"] for x in train_all} & {x["group"] for x in val_all}), "Cross-track group leak!"

    rng_b.shuffle(train_all)
    for fname, rows in (("train.jsonl", train_all), ("val.jsonl", val_all)):
        with (args.out_dir / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ax_cov = {ax: collections.Counter() for ax in p1.AXES}
    for r in train_all:
        for ax in p1.AXES:
            for v in r["gold"][ax]:
                ax_cov[ax][v] += 1

    manifest = {
        "schema_version": "2.1.0",
        "zero_leakage_verified": True,
        "codex_gemini_turns_included": codex_conf.exists(),
        "counts": {
            "train_total": len(train_all),
            "val_total": len(val_all),
            "by_track_train": dict(collections.Counter(r["track"] for r in train_all)),
            "by_track_val": dict(collections.Counter(r["track"] for r in val_all)),
        },
        "train_axis_coverage": {ax: dict(ax_cov[ax].most_common()) for ax in p1.AXES},
    }
    (args.out_dir / "pilot2_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
