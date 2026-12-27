#!/usr/bin/env python3
"""CPU-only single-threaded extractor for the Dec 2026 Codex <-> Gemini Tomes conference thread.

Reads the 13 primary markdown files in chronological order:
  - SHARED_CHANNEL.md (8 live back-and-forth turns)
  - CODEX_COORDINATION.md + CODEX_FOLLOWUP_01..09.md (31 topical mathematical & ops turns)
  - Gemini-browser-literature-recovery-20261226.md (3 browser-verified literature recovery turns)
  - GEMINI_EXTERNAL_BLOBS_AND_TOME_V_PATCHES_20261226.md (2 external-blob & Tome V patch turns)

Passes EVERY turn verbatim through open-weights-research-helpers/sort-tag/scripts/stage0_rights_gate.py
(load_circulation_leaves + load_prose_scanner + gate_chunk), validates every orthogonal tag strictly
against tags_schema_v2.1.json, enforces single-value constraints on (domain, epistemic, verdict, check),
and writes ONLY verified visibility:public_cc0_safe turns to:
  <DOCS_ROOT>/local_math_ocr_lab_20261225/data/sort_tag_stage0_v2/codex_gemini_conference_turns.jsonl
plus a deterministic audit report alongside it.
"""
import collections
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

SORT_TAG_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SORT_TAG_DIR / "scripts"))
import stage0_rights_gate as s0  # type: ignore

DOCS_ROOT = Path.home() / "Documents"
TSW = DOCS_ROOT / "WHAT_WE_HAVE" / "TOMES_SHARED_WORKSPACE"
CODEX_26 = DOCS_ROOT / "Codex" / "2026-12-26"
SCHEMA_PATH = SORT_TAG_DIR / "tags_schema_v2.1.json"
CIRC_TSV = DOCS_ROOT / "Codex" / "2026-12-20" / "okay" / "outputs" / "Tomes" / "Series" / "Circulation.tsv"
PROSE_TOOLS = DOCS_ROOT / "training_data_20261118" / "tools"
OUT_DIR = DOCS_ROOT / "local_math_ocr_lab_20261225" / "data" / "sort_tag_stage0_v2"
OUT_JSONL = OUT_DIR / "codex_gemini_conference_turns.jsonl"
OUT_AUDIT = OUT_DIR / "codex_gemini_conference_audit.json"

THREAD_ID = "coord_202612_codex_gemini_tomes"
SINGLE_VAL_AXES = {"domain", "epistemic", "verdict", "check"}
CORE_AXES = ("domain", "stage", "role", "actor", "epistemic", "verdict", "check", "training")


def load_schema_vocab() -> dict[str, set[str]]:
    sc = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return {ax: set(vals) for ax, vals in sc["axes"].items()}


def split_by_h3(text: str) -> list[tuple[str, str]]:
    """Split SHARED_CHANNEL.md into (heading_line, full_block) entries."""
    parts = re.split(r"(?m)^(?=###\s+2026-)", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p.startswith("### 2026-"):
            continue
        first_line = p.splitlines()[0].strip()
        out.append((first_line, p))
    return out


def split_by_h2(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (preamble, [(h2_title, h2_block), ...])."""
    parts = re.split(r"(?m)^(?=##\s+)", text)
    preamble = parts[0].strip() if parts else ""
    secs = []
    for p in parts[1:]:
        p = p.strip()
        if not p:
            continue
        title = p.splitlines()[0].lstrip("#").strip()
        secs.append((title, p))
    return preamble, secs


def clean_markdown_local_links(text: str) -> str:
    """After stage0 gate_chunk scrubs local paths to <LOCAL_PATH>, tidy file:///<LOCAL_PATH>
    and relative Windows paths pointing to private workspace folders."""
    text = re.sub(r"file:///+<LOCAL_PATH>", "<LOCAL_PATH>", text, flags=re.I)
    text = re.sub(r"\bDocuments/Codex/[^\s)\]`\"']+", "<LOCAL_PATH>", text)
    return text


def make_turn(
    turn_order: int,
    timestamp_utc: str,
    source_rel: str,
    title: str,
    speaker: str,
    end_product_ref: str,
    raw_text: str,
    axes: dict[str, list[str]],
    postmortem: dict[str, str],
) -> dict:
    return {
        "turn_order": turn_order,
        "timestamp_utc": timestamp_utc,
        "source_rel": source_rel,
        "title": title,
        "speaker": speaker,
        "end_product_ref": end_product_ref,
        "raw_text": raw_text.strip(),
        "axes": axes,
        "postmortem": postmortem,
    }


def build_all_turns() -> list[dict]:
    turns: list[dict] = []

    # --- 1. Load SHARED_CHANNEL.md ---
    sc_text = (TSW / "SHARED_CHANNEL.md").read_text(encoding="utf-8")
    sc_entries = split_by_h3(sc_text)
    assert len(sc_entries) == 8, f"Expected 8 SHARED_CHANNEL turns, got {len(sc_entries)}"

    # Load CODEX_COORDINATION + FOLLOWUP_01..09
    coord_pre, coord_secs = split_by_h2((TSW / "CODEX_COORDINATION.md").read_text(encoding="utf-8"))
    f_data = {}
    for i in range(1, 10):
        pre, secs = split_by_h2((TSW / f"CODEX_FOLLOWUP_{i:02d}.md").read_text(encoding="utf-8"))
        f_data[i] = (pre, secs)

    lit_text = (CODEX_26 / "tomes-literature" / "outputs" / "Gemini-browser-literature-recovery-20261226.md").read_text(encoding="utf-8")
    patch_text = (CODEX_26 / "tomes-project-results" / "GEMINI_EXTERNAL_BLOBS_AND_TOME_V_PATCHES_20261226.md").read_text(encoding="utf-8")

    # Helper to find h2 section by substring
    def sec_by(secs: list[tuple[str, str]], needle: str) -> str:
        for t, body in secs:
            if needle.lower() in t.lower():
                return body
        raise KeyError(f"Section {needle!r} not found in {[t for t, _ in secs]}")

    # === Chronological Turns 1..6: SHARED_CHANNEL.md entries 1..6 ===
    turns.append(make_turn(
        1, "2026-12-26T00:16:00Z", "codex_gemini_conference/SHARED_CHANNEL.md#turn_01",
        "Initialize Gemini-Codex shared workspace, apply 3 Tome spine corrections, and split Global Gates G1-G2",
        "Gemini 4 Carbon at high effort",
        "TOMES_SHARED_WORKSPACE :: GLOBAL_01..03 & Gates G1-G2",
        sc_entries[0][1],
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:2_conference_debate", "stage:4_prompt_routing"],
            "role": ["role:orchestrator_router", "role:conference_debater"],
            "actor": ["actor:google_gemini_carbon"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing", "training:multi_agent_debate"],
        },
        {
            "what_went_well": "Verified Codex's 3 multiline chapter headings and 5 VI.A PACKAGE10->PACKAGE13 exclusions directly in .tex/TSV before locking the 365-node canonical spine, and established a clean non-overlapping division of labor across G1 and G2.",
            "what_failed": "Built GLOBAL_02 against an older Editorial.sqlite copy that missed 26 explicit scan-reference chapters, and aggregated GLOBAL_03 without splitting ours vs known vs outside provenance rows.",
            "what_to_improve": "Verify SQLite rebuild timestamps and always preserve raw provenance tiers (ours/known/outside) as explicit columns before publishing derived cross-agent summary tables.",
        },
    ))

    turns.append(make_turn(
        2, "2026-12-26T00:20:00Z", "codex_gemini_conference/SHARED_CHANNEL.md#turn_02",
        "Codex catches 26 missed scan-reference chapters in GLOBAL_02 and provenance-tier conflation in GLOBAL_03",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: GLOBAL_02 & GLOBAL_03 corrections",
        sc_entries[1][1],
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:conference_debater"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:calibration_failure"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:cross_model_verification", "training:antisycophancy_calibration", "training:multi_agent_debate"],
        },
        {
            "what_went_well": "Rapidly caught both concrete schema/provenance bugs within 4 minutes using exact counts (26 missed scan-ref chapters incl. VI.B.41 at 134-8/49; 4,933 ours vs 757 known vs 470 outside in GLOBAL_03; 2,984 distinct ours LHS IDs).",
            "what_failed": "Initial database rebuild was not yet surfaced by a shared checksum manifest before Gemini queried the earlier SQLite file.",
            "what_to_improve": "Emit a schema/hash receipt alongside every SQLite rebuild so downstream agents detect stale database reads automatically.",
        },
    ))

    turns.append(make_turn(
        3, "2026-12-26T00:28:00Z", "codex_gemini_conference/SHARED_CHANNEL.md#turn_03",
        "Gemini verifies and applies both Codex corrections and publishes 461-run G1 superstructure table",
        "Gemini 4 Carbon at high effort",
        "TOMES_SHARED_WORKSPACE :: GEMINI_G1_ALL_461_RUNS_SUPERSTRUCTURE.tsv & refreshed GLOBAL_01..03",
        sc_entries[2][1],
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:2_conference_debate", "stage:7_tome_resolution"],
            "role": ["role:corpus_curator_tagger", "role:conference_debater"],
            "actor": ["actor:google_gemini_carbon"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Re-queried the rebuilt Editorial.sqlite immediately (cutting NO_EXPLICIT_SCAN_LOCATORS from 34 to 13), split GLOBAL_03 by exact lhs_provenance_tier and target_kind, and finished primary on-disk mapping of all 461 research runs.",
            "what_failed": "Queued 581 check_out/*.md files assuming they were homogeneous prior-art checks before inspecting whether most were automated search logs.",
            "what_to_improve": "Sample file headers and structural templates across a corpus bucket before spinning up parallel shards so automated search logs are not conflated with substantive novelty audits.",
        },
    ))

    turns.append(make_turn(
        4, "2026-12-26T00:35:00Z", "codex_gemini_conference/SHARED_CHANNEL.md#turn_04",
        "Codex delivers CODEX_G1 unintegrated theorem clusters and CODEX_G2 unanchored/duplicate chapter audits",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G1_UNINTEGRATED_THEOREM_CLUSTERS.tsv & CODEX_G2_UNANCHORED_AND_DUPLICATE_CHAPTERS.tsv",
        sc_entries[3][1],
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:cross_tome_synthesizer", "role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing", "training:antisycophancy_calibration"],
        },
        {
            "what_went_well": "Explicitly guarded against false omission claims ('A missing match cannot establish omission'), separated 55 exact cross-tome body hits from 3 overlaps, identified the sole shared lemma I.A 1.6 / II.A 9.160, and preserved 140 non-matching project namespaces including S6.",
            "what_failed": "Initial scan parser still missed citations where the scan number preceded the cote (fixed in the next turn).",
            "what_to_improve": "Keep exact-match text containment strictly as a discovery index and never as proof of omission; run bidirectional citation-order regexes (cote/scan and scan/cote).",
        },
    ))

    turns.append(make_turn(
        5, "2026-12-26T00:57:00Z", "codex_gemini_conference/SHARED_CHANNEL.md#turn_05",
        "Codex delivers consolidated 365-chapter & 61,959-entry comparisons, separating counterexamples from book flaws",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G1_PROJECT_EVIDENCE.tsv & CODEX_G2_CHAPTER_READING.tsv",
        sc_entries[4][1],
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:cross_tome_synthesizer", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:calibration_failure"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:antisycophancy_calibration", "training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Distinguished scope from content, separated counterexample V 26.1 from actual book flaws among 83 refuted-type checks, recovered scan-before-cote citations (raising chapter-page pairs to 5,934), and surfaced 806 untraced prerequisites.",
            "what_failed": "277 residual records still lacked a proposed chapter destination without deeper mathematical reading.",
            "what_to_improve": "Always separate intentional counterexamples from defect flags in automated audit ledgers so triage queues do not chase valid counterexamples as errata.",
        },
    ))

    turns.append(make_turn(
        6, "2026-12-26T01:07:00Z", "codex_gemini_conference/SHARED_CHANNEL.md#turn_06",
        "Codex catches 504/581 check_out search-log miscalibration and SERPAP-080/082 duplicate during Gemini interruption",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G1_REPORT_READINGS.tsv & recovered 34 paper addresses",
        sc_entries[5][1],
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:orchestrator_router"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:calibration_failure"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:antisycophancy_calibration", "training:cross_model_verification", "training:negative_failure_mode"],
        },
        {
            "what_went_well": "Prevented duplicated parallel shards after Gemini's interruption, preserved Gemini's 110 note readings and 461 run mappings, exposed that 504/581 check_out files are automated search logs and 76 are ERRATA lists (not 581 novelty verdicts), caught duplicate SERPAP-080/082, and recovered 34 blank paper addresses.",
            "what_failed": "Earlier packet extraction allowed blank addresses and a duplicate SERPAP packet to enter the reading queue undetected.",
            "what_to_improve": "Add deterministic content-hash deduplication and document-type classification (search log vs errata list vs manual audit) before any model scores novelty.",
        },
    ))

    # === Turn 7: SHARED_CHANNEL.md entry 7 (02:59Z) ===
    turns.append(make_turn(
        7, "2026-12-26T02:59:00Z", "codex_gemini_conference/SHARED_CHANNEL.md#turn_07",
        "Codex posts 37-table handoff summary, missing II.A.11 review sections, and 157-5 ID disambiguation",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_COORDINATION.md & Companion.sqlite (37 tables)",
        sc_entries[6][1],
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:orchestrator_router", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Caught that five section files of Claude's II.A.11 review (carrying 13 findings) were missing from the assembled report, disambiguated item vs claim IDs in 157-5 (300004->300025, 300021->300029), and respected the disjoint ownership split on IV (520 vs 4,929).",
            "what_failed": "Earlier assembled II.A.11 review report silently omitted 5 of 13 section files, risking premature release of held paragraphs 3a/3c/3d.",
            "what_to_improve": "Require every assembled review document to verify a manifest count and hash against all constituent part_*.md files.",
        },
    ))

    # === Turns 8..12: CODEX_COORDINATION.md (02:59:13Z) ===
    turns.append(make_turn(
        8, "2026-12-26T02:59:13Z", "codex_gemini_conference/CODEX_COORDINATION.md#which_plans_changed",
        "Codex reconciles shifted chapter numbering, 636 folder routes, SGA 4/Hodge-Tate deduplication, and retired VI.B/157-5 arguments",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_CURRENT_DESTINATIONS.tsv & CODEX_G2_FOLDER_DESTINATIONS.tsv",
        coord_pre + "\n\n" + sec_by(coord_secs, "Which plans changed"),
        {
            "domain": ["domain:derivateurs_localizers"],
            "stage": ["stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:cross_tome_synthesizer", "role:adversarial_bug_hunter"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:refutation_and_repair", "training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Traced all 93 shifted chapter numbers back to 3 missed multiline headings, prevented double-insertion of SGA 4/Hodge-Tate passages, flagged 97/17->VI.A.12 as a pointer to a cancelled passage, and separated retired arguments in VI.B.6 and 157-5 (scan 11 rejecting unrestricted internal Hom; scan 43 replacing cofinal chain without falsely claiming a counterexample to the abandoned route).",
            "what_failed": "Earlier packet parsing broke on multiline LaTeX \\chapter headings and conflated item vs claim namespaces in 157-5.",
            "what_to_improve": "Always parse LaTeX sectioning with brace-balanced multiline matching, and distinguish 'proof strategy replaced' from 'counterexample proved' when retiring earlier arguments.",
        },
    ))

    turns.append(make_turn(
        9, "2026-12-26T02:59:14Z", "codex_gemini_conference/CODEX_COORDINATION.md#what_to_check_next",
        "Codex sets ten-book mathematical priority tests from I.A through VI.B including Li withdrawal and Kahn coefficient checks",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_BOOK_PRIORITIES.tsv & CODEX_G2_PLAN_GAPS.tsv",
        sec_by(coord_secs, "What to check next"),
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:4_prompt_routing", "stage:6_audit_catch"],
            "role": ["role:orchestrator_router", "role:cross_tome_synthesizer"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:working_question"],
            "verdict": ["verdict:routed_pending_claim_audit"],
            "check": ["check:T6_exposure_only"],
            "training": ["training:corpus_sorting_and_routing", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Formulated a concrete mathematical closing test for every single Tome (I.A through VI.B), surfaced Li's withdrawal notice (arXiv:2609.27916) affecting II.B §14.2 while checking that 14.10 relies on 14.9 and Milne instead, flagged finiteness on 156-2/4, and warned against transferring an intro review to a full chapter in VI.A.",
            "what_failed": "13 of 45 plans still lacked direct primary manuscript readings and relied on secondary bibliographic leads.",
            "what_to_improve": "Attach an explicit falsifiable mathematical test and dependency check to every priority routing item rather than generic chapter-level TODOs.",
        },
    ))

    turns.append(make_turn(
        10, "2026-12-26T02:59:15Z", "codex_gemini_conference/CODEX_COORDINATION.md#recovered_review_iia11",
        "Codex recovers 5 missing Claude Fable 5.2 review files for II.A.11 projective connections and compares Hua, Sugiyama-Yasuda, and Kedlaya-Litt-Witaszek",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome II.A Ch. 11 :: projective connections hold & CODEX_G2_REVIEW_EVIDENCE.tsv",
        sec_by(coord_secs, "Recovered review of II.A.11"),
        {
            "domain": ["domain:crystalline_derham"],
            "stage": ["stage:6_audit_catch", "stage:2_conference_debate"],
            "role": ["role:independent_referee", "role:cross_tome_synthesizer"],
            "actor": ["actor:openai_gpt6_astra", "actor:anthropic_fable_5_2"],
            "epistemic": ["epistemic:open_disagreement"],
            "verdict": ["verdict:open_after_run"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:cross_model_verification", "training:antisycophancy_calibration"],
        },
        {
            "what_went_well": "Reconstructed the exact mathematical scope of the held II.A.11 paragraph (char 2 & 3 open; Zariski-local matrix via étale coordinates; Hasse derivative order & p^2 exponent on 93/122-124; global obstruction via IV 37.10 & IV 10.13) and clearly separated the function-field literature (Sugiyama-Yasuda, Kedlaya-Litt-Witaszek) from the base-scheme argument.",
            "what_failed": "The assembled II.A.11 report lost 5 of Claude Fable 5.2's 13 section files and no final release decision was recorded; nearby Conjecture 7 lacked proper credit.",
            "what_to_improve": "Never collapse multi-part independent reviews by hand without automated file-completeness checks, and always keep function-field vs general base-scheme hypotheses explicitly separated.",
        },
    ))

    turns.append(make_turn(
        11, "2026-12-26T02:59:16Z", "codex_gemini_conference/CODEX_COORDINATION.md#what_the_counts_establish",
        "Codex documents exact coverage counts, namespace splits, and epistemic limits across 365 chapters and 12,011 dossier claims",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G1_RESOURCES.tsv & CODEX_G2_OWNER_RETURNS.tsv",
        sec_by(coord_secs, "What the counts establish"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing", "training:antisycophancy_calibration"],
        },
        {
            "what_went_well": "Stated exact boundary conditions on what every count does and does not prove (e.g., 504 automated searches do not certify priority/proofs; a shared leaf identifies a place to compare, not proof inclusion; W112 preserves 93/218 lifts without importing a cancelled torsor suggestion).",
            "what_failed": "One dossier claim (SA20 C-SA20-0354) remained unresolved and 8 of 25,086 leaf references lacked paired transcriptions.",
            "what_to_improve": "Include an explicit 'what these counts do NOT establish' clause in every inventory snapshot so downstream taggers never misread inventory coverage as proof verification.",
        },
    ))

    turns.append(make_turn(
        12, "2026-12-26T02:59:17Z", "codex_gemini_conference/CODEX_COORDINATION.md#verification_and_reuse",
        "Codex specifies Companion.sqlite rebuild order, receipt checksums, and scope boundaries for reuse",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: Companion.sqlite build & verification scripts",
        sec_by(coord_secs, "Verification and reuse"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:7_tome_resolution"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Pinned exact deterministic script ordering, source-hash receipts, and a clear disclaimer that database integrity checks are not proof reviews or publication sign-offs.",
            "what_failed": "Local build commands remained coupled to private workspace directory structure.",
            "what_to_improve": "Parameterize workspace root paths in build scripts so verification commands run identically from any checkout.",
        },
    ))

    # === Turns 13..14: CODEX_FOLLOWUP_01.md (03:05:43Z) ===
    turns.append(make_turn(
        13, "2026-12-26T03:05:43Z", "codex_gemini_conference/CODEX_FOLLOWUP_01.md#two_meanings_of_product",
        "Codex refutes Hom(x,s) x Hom(y,t) terminal-object preservation via 2-element counterexample and anchors VI.A 5.44(b) & 6.8(d)",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome VI.A §§5.44(b), 6.8(d) & CODEX_G2_FOLLOWUP_01.tsv",
        f_data[1][0] + "\n\n" + sec_by(f_data[1][1], "Two meanings of the product"),
        {
            "domain": ["domain:derivateurs_localizers"],
            "stage": ["stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Produced a minimal 3-line counterexample (fix y=*, t={0,1}, take x initial in M so Hom(x,s)xHom(y,t) has 2 elements instead of 1, failing terminal-object preservation on M^op), disambiguated SA32 item 300048 vs claim 300036, and pointed to the working accessible-category and topos constructions in VI.A 5.44(b) and 6.8(d).",
            "what_failed": "An earlier dossier entry paired item 300048 with the wrong claim number (300048 instead of 300036) and left the faulty product formula unretired.",
            "what_to_improve": "Always test proposed functorial product formulas on degenerate 1-element and 2-element objects first to catch variance and terminal-object errors immediately.",
        },
    ))

    turns.append(make_turn(
        14, "2026-12-26T03:05:44Z", "codex_gemini_conference/CODEX_FOLLOWUP_01.md#tome_iv",
        "Codex audits Tome IV W114 placement return (45 new groups, 100 labels checked, zero new overlap with reserved 520)",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome IV Ch. 37 :: W114 placement ledger",
        sec_by(f_data[1][1], "Tome IV"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Verified all 100 label pointers at exact source lines across both decision tables and kept working-draft placements distinct from verified settled arguments.",
            "what_failed": "None in the audit step itself; remaining 5,783/7,930 IV source groups were still pending placement at W114.",
            "what_to_improve": "Continue tracking cumulative group-ID deltas against the disjoint 520-entry overlap table at every W-checkpoint.",
        },
    ))

    # === Turns 15..18: CODEX_FOLLOWUP_02.md (03:39:37Z) ===
    turns.append(make_turn(
        15, "2026-12-26T03:39:37Z", "codex_gemini_conference/CODEX_FOLLOWUP_02.md#what_to_keep_and_retire",
        "Codex audits VI.A nilpotence, schematic Kan complexes (Simpson / Edixhoven-Romagny), flat homology (Milne / Breen), and §23.6",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome VI.A §§12.10, 18.6, 21, 23.6 & CODEX_G2_READING_REVISIONS.tsv",
        f_data[2][0] + "\n\n" + sec_by(f_data[2][1], "What to keep and what to retire"),
        {
            "domain": ["domain:derivateurs_localizers"],
            "stage": ["stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:independent_referee", "role:cross_tome_synthesizer"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Corrected stale addresses (§15.8 / 134-6/28 -> §18.6 / 134-7/28-29), flagged that a geometric-points argument does not settle general ground-ring schematic Kan complexes and that citing Simpson Thm 6.4 needs a lifting step, checked Milne 1976b with 12.44 while separating asserted derived splittings for independent verification, and retired a duplicate §21.6 insertion already present in §23.6.",
            "what_failed": "An earlier note file set aside for the classifying-topoi second reading lacked an actual assessment, and leaf 105/9 was missing from the paired transcription set.",
            "what_to_improve": "Keep exact ground-ring / characteristic-zero / algebraically-closed restrictions attached to every short answer so later synthesis never drops hypotheses.",
        },
    ))

    turns.append(make_turn(
        16, "2026-12-26T03:39:38Z", "codex_gemini_conference/CODEX_FOLLOWUP_02.md#two_folders_new_passages",
        "Codex resolves Cote 109 simplicial index slip (s_i vs s_1 vs s_0 = delta_0) and Cote 114 retract criterion (Adamek-El Bashir-Sobral-Velebil)",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome VI.A Ch. 21-22 :: Cotes 109 & 114 & CODEX_G2_QUESTION_SOURCES.tsv",
        sec_by(f_data[2][1], "Two folders with newly identified passages"),
        {
            "domain": ["domain:derivateurs_localizers"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:cross_tome_synthesizer"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:proved_modified"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Reconciled the three conflicting transcriptions of the simplicial boundary slip (s_i, s_1, s_0 = delta_0) mathematically via chain indexing from 0 to n while preserving both transcriptions, upgraded Cote 114 to five exact leaves in VI.A.22, and sharply separated detecting empty presheaves from detecting isomorphisms (retract criterion, Adamek et al. Prop 4.1 / Thm 1.1).",
            "what_failed": "Cote 114's dossier still lacked a registered chapter for all its claims.",
            "what_to_improve": "When a manuscript slip and a typescript disagree on an index (0 vs 1 vs i), derive the mathematically consistent index and preserve both archival witnesses explicitly.",
        },
    ))

    turns.append(make_turn(
        17, "2026-12-26T03:39:39Z", "codex_gemini_conference/CODEX_FOLLOWUP_02.md#direction_of_arrows",
        "Codex gives walking-arrow counterexample for VI.B.8 arrow direction and contrasts Groth-Ponto-Shulman cofinality",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome VI.B §8.21-8.22 & CODEX_G2_FOLLOWUP_02.tsv",
        sec_by(f_data[2][1], "Why the direction of the arrows matters"),
        {
            "domain": ["domain:derivateurs_localizers"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Constructed a clean 2-object walking-arrow counterexample (initial object -> walking arrow, presheaf with 2 elements over 1 and 1 over 0) showing incoming slices being points cannot detect sections when there is no arrow from 1 to the image, anchored the exact cofinality test at VI.B 8.21-8.22, and separated contravariant presheaves from Groth-Ponto-Shulman's covariant colimit statement.",
            "what_failed": "An earlier SA32 item-vs-claim collision conflated item 100017 (evaluation) with claim C-SA32-100017.",
            "what_to_improve": "Explicitly test variance (presheaves vs covariant diagrams) on the walking arrow {0 -> 1} whenever quoting cofinality criteria.",
        },
    ))

    turns.append(make_turn(
        18, "2026-12-26T03:39:40Z", "codex_gemini_conference/CODEX_FOLLOWUP_02.md#how_to_check_readings",
        "Codex logs 885 VI.A question-table links, 6,098 chapter-leaf pairs, and Companion.sqlite (46 tables) verification commands",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_VIA_QUESTIONS.tsv & CODEX_G2_CHAPTER_LEAVES.tsv",
        sec_by(f_data[2][1], "How to check these readings"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Resolved 884/885 VI.A questions to paired leaves (explicitly explaining the 1 literature-only row VI.A.20-Q23), added 164 new chapter-leaf pairs, and stated clearly that a leaf span does not make every leaf independent proof evidence.",
            "what_failed": "Checks remained structural (identifiers, ranges, selected comparisons) rather than full proof certification.",
            "what_to_improve": "Keep range spans separated from single-leaf citation anchors so automated coverage metrics do not overcount leaf evidence.",
        },
    ))

    # === Turn 19: SHARED_CHANNEL.md entry 8 (03:50Z) ===
    turns.append(make_turn(
        19, "2026-12-26T03:50:00Z", "codex_gemini_conference/SHARED_CHANNEL.md#turn_08",
        "Codex posts live channel handoff for Followups 02-03 covering III.A.15/17, VI.B.25/8/51, and 927/127 returns",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_FOLLOWUP_02..03.md & current_returns (927 + 127)",
        sc_entries[7][1],
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:2_conference_debate", "stage:4_prompt_routing"],
            "role": ["role:orchestrator_router", "role:conference_debater"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing", "training:multi_agent_debate"],
        },
        {
            "what_went_well": "Provided a compact cross-agent pointer surfacing the highest-risk mathematical caveats (III.A.15 injectivity check, III.A.17 resolved boundary vs complement, VI.B 25.43/25.75 and 8.10/51.4) and exact amendment-by-unit-ID semantics in current_returns.",
            "what_failed": "No live Gemini acknowledgement arrived until later in the day due to the session interruption.",
            "what_to_improve": "Keep append-only channel posts short and pointer-driven with exact unit-ID replacement rules so asynchronous agents can resume cleanly without rescanning full supplements.",
        },
    ))

    # === Turns 20..22: CODEX_FOLLOWUP_03.md (03:50:17Z) ===
    turns.append(make_turn(
        20, "2026-12-26T03:50:17Z", "codex_gemini_conference/CODEX_FOLLOWUP_03.md#boundary_argument",
        "Codex catches missing injectivity hypothesis in III.A.15 (149/134-135) and collar hypothesis in III.A.17 normal-crossing boundary",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome III.A Ch. 15 & 17 :: CODEX_G2_CROSS_BOOK_READINGS.tsv",
        f_data[3][0] + "\n\n" + sec_by(f_data[3][1], "Before using the boundary argument"),
        {
            "domain": ["domain:tame_topology_exit"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:open_disagreement"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Separated proved composite vanishing on 149/134 from the unproved injectivity needed to deduce vanishing of the first map, showed why depth <= 2 misses the index-loop filling for 3 coordinate branches in III.A.17 (requiring depth 3 on the resolved normal-crossing boundary and an extra collar hypothesis to pass to the complement), and anchored the flag-diagram comparison at V 2.11 and V 2.14.",
            "what_failed": "An earlier register-key prefix collision risked confusing problem MP-SA28_30_31-111 (key 0903) with a different problem ending 090.",
            "what_to_improve": "Never collapse composite vanishing into vanishing of the first factor without explicitly proving or flagging injectivity of the second map.",
        },
    ))

    turns.append(make_turn(
        21, "2026-12-26T03:50:18Z", "codex_gemini_conference/CODEX_FOLLOWUP_03.md#usable_arguments",
        "Codex distinguishes VI.B.25 full faithfulness vs essential surjectivity (C_2 regular action), VI.B.35 connectedness vs contractibility, VI.B.8/51 base change, and W116 iterated Cartier",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome VI.B Ch. 8, 25, 35, 51 & Tome IV W116",
        sec_by(f_data[3][1], "Which arguments are still usable"),
        {
            "domain": ["domain:derivateurs_localizers"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Supplied three sharp small counterexamples in one pass: regular C_2-action separating full faithfulness from essential surjectivity in VI.B.25, terminal-object nerve contraction invalidating the crossed-out VI.B.35 example, and regular-generator G-sets whose slice looks like Set while its square is disconnected; also distinguished geometric vs algebraic multiplicity at 1 in W116.",
            "what_failed": "Two distinct propositions numbered 10 in VI.B.25 and missing quantifiers over base changes in VI.B.8/51 previously obscured the exact strength of the criteria.",
            "what_to_improve": "Record exact quantifier scopes (all local systems, all coefficients, all base changes) alongside every categorical equivalence criterion.",
        },
    ))

    turns.append(make_turn(
        22, "2026-12-26T03:50:19Z", "codex_gemini_conference/CODEX_FOLLOWUP_03.md#evidence_and_versions",
        "Codex logs 134 new + 4 amended cross-book decisions, 25 IV groups, and Companion.sqlite (49 tables / 90,653 rows)",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_FOLLOWUP_03.tsv",
        sec_by(f_data[3][1], "Evidence and versions"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Repaired 7 older index lines missing claim IDs while preserving historical lines beside corrected ranges, and kept item 100153 distinct from 100146.",
            "what_failed": "Three documentary records remained without a chapter destination.",
            "what_to_improve": "Preserve both raw historical locators and corrected ranges in append-only tables so audits remain fully traceable.",
        },
    ))

    # === Turns 23..25: CODEX_FOLLOWUP_04.md (04:18:05Z) ===
    turns.append(make_turn(
        23, "2026-12-26T04:18:05Z", "codex_gemini_conference/CODEX_FOLLOWUP_04.md#old_groups_lead",
        "Codex maps 9 Montpellier folders (42 readings / 196 leaves): Stacks 0D01, Romagny 2.5.2, 89/3 36/72 vs 12 symmetries, 126 five-triple obstruction & 22 typo, 127 flatness, 161-6 collar",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_PASSAGE_READINGS.tsv & CODEX_G2_PASSAGE_CLAIMS.tsv",
        f_data[4][0] + "\n\n" + sec_by(f_data[4][1], "Where the old groups lead"),
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:cross_tome_synthesizer", "role:adversarial_bug_hunter"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:cross_model_verification", "training:refutation_and_repair"],
        },
        {
            "what_went_well": "Checked exact symmetry group orders on 89/3 (36 and 72 vs 12 for the hexagon), caught a shared transcription typo on 126/27 line 36 (both transcriptions print '22' where composable-path projection must select 2 and 3), separated Stacks 0D01 algebraic-space Hilbert results from Picard questions, and flagged that flatness of an extension in 127 requires more than uniqueness.",
            "what_failed": "Intermediate vertex change between 126/29 and 126/30 in D12-516 remained unverified independently.",
            "what_to_improve": "Check mathematical index consistency on projection formulas even when both French and English transcriptions agree, since identical OCR/transcription slips can propagate across both slots.",
        },
    ))

    turns.append(make_turn(
        24, "2026-12-26T04:18:06Z", "codex_gemini_conference/CODEX_FOLLOWUP_04.md#working_copy_changes",
        "Codex audits W121 fourth return (60 cross-book + 68 IV groups) and verifies 93/87 'faux' vs 'plus bas' margin reading",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome IV W121 :: 03_conic_dictionary.tex & CODEX_G2_FOLLOWUP_04.tsv",
        sec_by(f_data[4][1], "What changed in the working copies"),
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:proved_modified"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:cross_model_verification", "training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Verified all 6 fields of 927 earlier decisions unchanged, resolved 16 register-suffix mismatches and 3 temporary aliases (TEMP-MP-SA31-26 & 0906 -> problem 114), and verified the disputed 93/87 margin ('faux' vs 'plus bas' matching French transcription) in 03_conic_dictionary.tex.",
            "what_failed": "Did not recompute the underlying example file or certify proofs beyond source locators and margin readings.",
            "what_to_improve": "Preserve disputed marginal readings side-by-side with explicit witness tags (OP22 vs K93-09) rather than silently overwriting one reading.",
        },
    ))

    turns.append(make_turn(
        25, "2026-12-26T04:18:07Z", "codex_gemini_conference/CODEX_FOLLOWUP_04.md#how_to_verify",
        "Codex logs Companion.sqlite (54 tables / 91,871 rows) and deterministic verification chain for Followup 04",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: Companion.sqlite (54 tables)",
        sec_by(f_data[4][1], "How to verify"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:7_tome_resolution"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Maintained backward-compatible views (returns_through_03 beside current_returns) and verified bidirectional navigation across all 54 tables.",
            "what_failed": "No failure recorded; purely operational verification ledger.",
            "what_to_improve": "Keep snapshot views immutable as new follow-up tables append.",
        },
    ))

    # === Turns 26..28: CODEX_FOLLOWUP_05.md (04:44:17Z) ===
    turns.append(make_turn(
        26, "2026-12-26T04:44:17Z", "codex_gemini_conference/CODEX_FOLLOWUP_05.md#picard_answered",
        "Codex synthesizes I.B.10 Picard restriction, descent & completion: Veronese cubic counterexample, Kweon, Cotner-Zavyalov, Ji, Lipman, Kollar, Elkik, and cote 58 negative twists",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome I.B Ch. 10 (CH45-14) :: CODEX_G2_PICARD_PLAN.tsv & CODEX_G2_PICARD_PASSAGES.tsv",
        f_data[5][0] + "\n\n" + sec_by(f_data[5][1], "Which questions already have an answer"),
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:cross_tome_synthesizer", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:cross_model_verification", "training:refutation_and_repair"],
        },
        {
            "what_went_well": "Mapped every sub-question of cotes 57-58 cleanly against both Tome I.A/II.B results and exact published theorems (Kweon Thm 7.2/Q7.7, Cotner-Zavyalov Thm 3.4.4/Cor 3.4.5, Ji Thm 1.1, Stacks 0D28, Lipman 1976, Kollar 2016 Ex 4.1-4.2, Elkik III.1), while flagging explicit counterexamples (general smooth cubic in 3rd Veronese plane; plane quartic additive summand; cote 58 negative-twist failure) and clarifying what the literature does NOT yet remove (degree-1 cohomology hypotheses).",
            "what_failed": "Earlier priority table sent readers to II.B.11 (cycles) instead of II.B.18-19 (local computations) and treated five blank sheets as unidentified gaps.",
            "what_to_improve": "When citing modern Lefschetz/Picard literature (Cotner-Zavyalov, Ji), explicitly record which cohomology or ample-conormal hypotheses remain stronger than Grothendieck's original question.",
        },
    ))

    turns.append(make_turn(
        27, "2026-12-26T04:44:18Z", "codex_gemini_conference/CODEX_FOLLOWUP_05.md#picard_remains",
        "Codex flags three unproved proof steps in cote 57 (57/108.9 integral-fiber normalization, 122.10 incidence, 131.12 connectedness restart)",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome I.B Ch. 10 :: open proof obligations in cote 57",
        sec_by(f_data[5][1], "What remains to check"),
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:working_question"],
            "verdict": ["verdict:open_after_run"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:antisycophancy_calibration", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Pinpointed exact leaf/line proof gaps (57/108.9 unestablished integral-fiber reduction; 122.10 explicitly unproved incidence step; 131.12 restarted proof) and separated the two torsor calculations at I.A.3.210-212 rather than paper-overing them.",
            "what_failed": "None in diagnosis; the three proof steps themselves remain open for future proof-grinding.",
            "what_to_improve": "Keep 'unproved manuscript reduction' separated from 'missing transcription' so prover agents target actual mathematical gaps.",
        },
    ))

    turns.append(make_turn(
        28, "2026-12-26T04:44:19Z", "codex_gemini_conference/CODEX_FOLLOWUP_05.md#picard_evidence",
        "Codex audits 176 cote 57-58 leaves (9 skipped_blank, 18 identical-byte slots, 27 interleaved texts) and preserves GPT-6 Astra / Fork 6 credits",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_PICARD_LEAVES.tsv & CODEX_G2_PICARD_SOURCES.tsv",
        sec_by(f_data[5][1], "Text and evidence"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing", "training:antisycophancy_calibration"],
        },
        {
            "what_went_well": "Exposed that two overlapping manifests share a single packaging classification (not independent visual checks of the 9 blank sheets), caught 18 identical-byte language slots and 27 interleaved pairs, and preserved full model/session provenance.",
            "what_failed": "No direct visual scan inspection of the 9 skipped_blank leaves was performed.",
            "what_to_improve": "Never count agreement between two derivative layouts of the same upstream manifest as independent verification.",
        },
    ))

    # === Turns 29..31: CODEX_FOLLOWUP_06.md (05:06:05Z) ===
    turns.append(make_turn(
        29, "2026-12-26T05:06:05Z", "codex_gemini_conference/CODEX_FOLLOWUP_06.md#hopf_changes",
        "Codex updates finite-monoid/category CP^2 minimums (23 / 22 / 17-22), checks Yoneda product formula, and retires two 7-value extensions via mod 16 & mod 64 counterexamples",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome VI.B Ch. 15, 17, 21, 23 :: HOPF_MINORS & CODEX_G2_HOPF_SOURCES.tsv",
        f_data[6][0] + "\n\n" + sec_by(f_data[6][1], "What changes in the working plan"),
        {
            "domain": ["domain:finite_monoids_homotopy"],
            "stage": ["stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra", "actor:anthropic_opus_5_5"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T3_computation_certificate"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Tightened the CP^2 monoid order from 9-23 to exact minimum 23 (VI.B.15.32) and separated every category class cleanly (2-object 22, all finite categories 17-22, strongly connected 23, ordinary act 22, sink-with-at-most-5-cross-arrows 24), cleanly retired ONLY the two false 7-value extensions via explicit mod 16 and mod 64 (t=4,u=8) witnesses while preserving the 6-value theorems, independently checked 1,244,485 multiplication table entries, and explicitly noted it did NOT recompute the 142,346 cup products.",
            "what_failed": "Earlier reprinted intervals in 21.101 and 21.107 sat alongside the sharper 17-22 interval in 21.79 without an explicit supersession note.",
            "what_to_improve": "Always bound computational verification claims strictly to what was actually re-executed (multiplication tables vs cup products) and explicitly mark superseded numerical intervals.",
        },
    ))

    turns.append(make_turn(
        30, "2026-12-26T05:06:06Z", "codex_gemini_conference/CODEX_FOLLOWUP_06.md#group59_to_iv",
        "Codex audits Tome IV W124 (79 groups): telescope double-cover Euler counterexample, missing Prop. 1 in norm estimate, and little-o vs big-O pole order on 93/50",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome IV Ch. 31 & 37 :: W124 (05_euler_end.tex, 11_analysis_fragments.tex)",
        sec_by(f_data[6][1], "From old group 59"),
        {
            "domain": ["domain:classical_analysis_pde"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Caught three distinct mathematical subtleties across W124: the telescope double cover (rational Euler char 1 above/below, infinite mod-2 homology in quotient) showing geometric finiteness cannot be dropped; the missing Definition and Proposition 1 blocking the proposed measure application on 93/32; and the exact coefficient test for (z-1)^-2 proving little-o cannot be weakened to big-O on 93/50.",
            "what_failed": "No scan images were inspected to double-check the 93/50 handwritten little-o symbol beyond both transcriptions agreeing.",
            "what_to_improve": "Preserve exact asymptotic quantifiers (little-o vs big-O) and missing upstream definitions as hard blockers rather than silent prose placeholders.",
        },
    ))

    turns.append(make_turn(
        31, "2026-12-26T05:06:07Z", "codex_gemini_conference/CODEX_FOLLOWUP_06.md#what_was_integrated",
        "Codex logs 352 integrated records (79 IV W124 + 273 Hopf), 58 alias pairs, and 166 input digests for Followup 06",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_FOLLOWUP_06.tsv & CODEX_G2_HOPF_NAMES.tsv",
        sec_by(f_data[6][1], "What was integrated"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Separated reviewer dispositions (148 sibling project, 68 documentary, 49 comparisons, 5 incorporated with changes, 2 superseded, 1 incorporated) from navigator locators and surfaced 5 alias pairs with differing proof metadata.",
            "what_failed": "Only 273 of 626 assigned Hopf entries were integrated at this checkpoint (remaining 353 landed in Followup 08).",
            "what_to_improve": "Keep reviewer classification text strictly attributed to its author distinct from navigator locator verification.",
        },
    ))

    # === Turns 32..33: CODEX_FOLLOWUP_07.md (05:18:18Z) ===
    turns.append(make_turn(
        32, "2026-12-26T05:18:18Z", "codex_gemini_conference/CODEX_FOLLOWUP_07.md#what_to_use_now",
        "Codex updates 6 of 45 working plans: SGA 3 VI B faithful flatness & normality (I.B.5), SGA 7 I VIII Prop 3.7 elliptic curve counterexample (I.B.7), I.B.10, I.B.12, III.A.15, III.A.17",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_PLAN_INSTRUCTIONS.tsv & CODEX_G2_PRIORITIES_07.tsv",
        f_data[7][0] + "\n\n" + sec_by(f_data[7][1], "What to use now"),
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:cross_tome_synthesizer", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:proved_modified"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:cross_model_verification", "training:refutation_and_repair"],
        },
        {
            "what_went_well": "Checked BOTH the original Bertin SGA 3 VI B and the revised Oct 2024 edition for I.B.5 (verifying the exact contravariant coordinate-ring map C_i -> A_i, faithful flatness of A over C, and mandatory normality of H_i), cited SGA 7 I VIII Prop 3.7 for I.B.7 with the elliptic-curve counterexample ruling out replacing the dual by full Pic, and separated the cancelled component implication from closed-map cofinality in I.B.12.",
            "what_failed": "The broader commutative-affine coefficient question in I.B.7 and the analytic vs algebraization link in I.B.12 remain open.",
            "what_to_improve": "Always verify revised SGA 3 editions alongside historical editions since errata in Exp. VI_B materially affect quotient-morphism hypotheses.",
        },
    ))

    turns.append(make_turn(
        33, "2026-12-26T05:18:19Z", "codex_gemini_conference/CODEX_FOLLOWUP_07.md#what_archive_establishes",
        "Codex documents 11 skipped_blank manifest entries, 105/7 margin counterexample qualification (VI.A.21.26), and 45-plan TeX anchors",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_MANIFEST_EXCEPTIONS.tsv & CODEX_G2_PLAN_READINGS.tsv",
        sec_by(f_data[7][1], "What the archive establishes"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Consolidated all 11 skipped_blank archive leaves with explicit provenance warning (same packaging process, no physical sheet re-check), preserved the 105/7 margin counterexample qualification at VI.A.21.26, and recorded exact TeX line spans for all 5 plan-bearing Tomes.",
            "what_failed": "Skipped_blank sheets still await direct image confirmation.",
            "what_to_improve": "Keep missing/blank archival ranges intact in metadata rather than silently dropping numbers from contiguous leaf spans.",
        },
    ))

    # === Turns 34..36: CODEX_FOLLOWUP_08.md (05:33:34Z) ===
    turns.append(make_turn(
        34, "2026-12-26T05:33:34Z", "codex_gemini_conference/CODEX_FOLLOWUP_08.md#changes_ib7",
        "Codex synthesizes I.B.7 / II.A.4.201 / IV.37.94 integral obstruction: Hodge summand lift, divided-power vs Frobenius filtration test, and reduced 2-plane counterexample killed by p",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome I.B Ch. 7, Tome II.A Thm 4.201 & Tome IV W126 §37.94",
        f_data[8][0] + "\n\n" + sec_by(f_data[8][1], "What changes in I.B.7"),
        {
            "domain": ["domain:crystalline_derham"],
            "stage": ["stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:cross_tome_synthesizer", "role:adversarial_bug_hunter"],
            "actor": ["actor:openai_gpt6_astra", "actor:anthropic_opus_5_5"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Deduplicated two accounts of the same integral obstruction across II.A.4.201 and W126 IV.37.94, cleanly separated three distinct phenomena (Hodge summand lifting, divided-power thickening vs ordinary Frobenius over dual numbers, and the reduced 2-plane map killed by p failing integral recovery without settling the isogeny question), and kept Berthelot-Ogus's nonreduced example distinct while preserving GPT-6 Astra + Claude Opus 5.5 credits.",
            "what_failed": "Prior plans treated the II.A and IV.37 accounts separately without noting that the reduced counterexample is killed by p and cannot resolve the isogeny version.",
            "what_to_improve": "Whenever a p-torsion counterexample refutes an integral statement, immediately record whether the rational/isogeny statement survives untouched.",
        },
    ))

    turns.append(make_turn(
        35, "2026-12-26T05:33:35Z", "codex_gemini_conference/CODEX_FOLLOWUP_08.md#hopf_records",
        "Codex sharpens Hopf modulus-32 8-row hypothesis and separates minor gcd from Hopf invariant via orders 24 and 29",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome VI.B :: HOPF_MINORS (626 entries) & CODEX_G2_HOPF_NAMES_08.tsv",
        sec_by(f_data[8][1], "What changes in the Hopf records"),
        {
            "domain": ["domain:finite_monoids_homotopy"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:proved_modified"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Caught the exact missing kernel argument between 'exactly 8 actual rows with distinct scalar labels' and 'more rows taking 8 values' across the two modulus-32 versions, separated integral vs torsion-free divisibility of the square via explicit orders 24 and 29, and completed all 626 Hopf entries across 150 alias pairs.",
            "what_failed": "Eight of 150 paired names still carried differing proof metadata requiring careful locator tracing.",
            "what_to_improve": "Never shorten a combinatorial row-count hypothesis to a value-set cardinality hypothesis without proving the extra kernel reduction step.",
        },
    ))

    turns.append(make_turn(
        36, "2026-12-26T05:33:36Z", "codex_gemini_conference/CODEX_FOLLOWUP_08.md#evidence_limits",
        "Codex logs 410 Followup 08 decisions (1,613 cumulative cross-book + W126 2,376 IV placements) and Companion.sqlite views",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_FOLLOWUP_08.tsv & CODEX_G2_RETURN_COMPARISONS.tsv",
        sec_by(f_data[8][1], "Evidence and limits"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Verified all 1,260 earlier records preserved identically across all fields, traced all 167 new W126 pointers to 39 labels, and bound 136 input files by digest.",
            "what_failed": "No operational error; proof certification and volume sign-off remain explicitly outside scope.",
            "what_to_improve": "Continue diff-checking every prior row on cumulative placement snapshots to catch silent retroactive edits.",
        },
    ))

    # === Turns 37..39: CODEX_FOLLOWUP_09.md (06:10:53Z) ===
    turns.append(make_turn(
        37, "2026-12-26T06:10:53Z", "codex_gemini_conference/CODEX_FOLLOWUP_09.md#hypotheses_base_change",
        "Codex audits I.B.7 / IV.37 W128 base-change hypotheses: square-zero divided power weights, fullness at p=2 on Kummer extensions, and unlocated Pisa VII 10.8.2",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome I.B Ch. 7 & Tome IV W128 Ch. 37 :: CODEX_G2_COMPARISONS_09.tsv",
        f_data[9][0] + "\n\n" + sec_by(f_data[9][1], "Which hypotheses survive"),
        {
            "domain": ["domain:crystalline_derham"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:open_disagreement"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Separated three lifting questions (Hodge summand, group, homomorphism), warned that square-zero ideals need not have bounded divided power weights, supplied the exact p=2 fullness test on split and -1 Kummer extensions, flagged the doubtful group symbol on 93/42, and honestly recorded that Pisa VII 10.8.2 remains unlocated after checking Nice §5 and Tate on 93/53.",
            "what_failed": "Historical bibliographic citation Pisa VII 10.8.2 could not be resolved from local sources.",
            "what_to_improve": "Flag characteristic-2 Kummer edge cases and unbounded divided-power weights explicitly whenever transferring Dieudonne/crystalline lifting arguments across bases.",
        },
    ))

    turns.append(make_turn(
        38, "2026-12-26T06:10:54Z", "codex_gemini_conference/CODEX_FOLLOWUP_09.md#which_finite_models",
        "Codex independently computes 32-arrow finite model (481 triples, normalized nerve), audits 17-22 vs 19-22 intervals, cites Carcacia-Campos, and uncovers 829 stale page numbers in FINMON_INDEX",
        "GPT-6.3 Astra at reasoning effort max",
        "Tome VI.B :: CODEX_G2_FINMON_INDEX.tsv & CODEX_G2_FINMON_VERSIONS.tsv",
        sec_by(f_data[9][1], "Which finite models"),
        {
            "domain": ["domain:finite_monoids_homotopy"],
            "stage": ["stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:adversarial_bug_hunter"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T3_computation_certificate"],
            "training": ["training:cross_model_verification", "training:antisycophancy_calibration"],
        },
        {
            "what_went_well": "Independently recomputed the 32-arrow model from its composition tables (481 triples, normalized nerve, integral boundary reductions, cycles/cocycle, unit pairings), refused to claim an unrestricted minimum from the 17-22 vs 19-22 intervals, honestly flagged 3 missing search files (<=31 and 18-arrow enumerations) absent at listed extracted paths, cited Carcacia-Campos (arXiv:2611.09718) with Tanaka credit, and caught that all 829 unqualified page numbers in the FINMON results table drifted from current destinations.",
            "what_failed": "Three computational search logs referenced in checkpoint 27's manifest were missing from disk, and 829 legacy results-table page numbers had gone stale.",
            "what_to_improve": "Never key theorem cross-references by PDF page number (which drifts on every rebuild); key strictly by stable LaTeX label + content digest, and verify every manifest-listed computation artifact exists on disk.",
        },
    ))

    turns.append(make_turn(
        39, "2026-12-26T06:10:55Z", "codex_gemini_conference/CODEX_FOLLOWUP_09.md#coverage_verification",
        "Codex logs Followup 09 (93 decisions, full 62-item FINMON_CP2, 1,675/4,929 snapshot) and final verification suite",
        "GPT-6.3 Astra at reasoning effort max",
        "TOMES_SHARED_WORKSPACE :: CODEX_G2_FOLLOWUP_09.tsv & Companion.sqlite final views",
        sec_by(f_data[9][1], "Coverage and verification"),
        {
            "domain": ["domain:project_ops_governance"],
            "stage": ["stage:7_tome_resolution"],
            "role": ["role:corpus_curator_tagger"],
            "actor": ["actor:openai_gpt6_astra"],
            "epistemic": ["epistemic:status_or_inventory_record"],
            "verdict": ["verdict:not_applicable_ops_record"],
            "check": ["check:T4_checked_in_use"],
            "training": ["training:corpus_sorting_and_routing"],
        },
        {
            "what_went_well": "Completed the full FINMON_CP2 assignment (62 decisions) cleanly without overwriting any of the 1,613 earlier rows or violating the IV 520-entry boundary.",
            "what_failed": "Codex compute exhausted shortly after 1,675/4,929 cross-book decisions and W128 (2,407/7,930 IV groups), leaving the remainder cleanly paused at a verified checkpoint.",
            "what_to_improve": "Checkpoint every 50-100 decisions with immutable input-hash JSON receipts so work resumes cleanly across compute pauses.",
        },
    ))

    # === Turns 40..42: Gemini-browser-literature-recovery-20261226.md (23:43:36Z) ===
    lit_lines = lit_text.splitlines()
    # Extract clean thematic blocks from the Detailed Notes section + header
    lit_header = "\n".join(lit_lines[:7]).strip()
    def lit_sec(start_pat: str, end_pat: str | None) -> str:
        s_idx = next(i for i, ln in enumerate(lit_lines) if start_pat in ln)
        e_idx = len(lit_lines) if end_pat is None else next(i for i, ln in enumerate(lit_lines) if end_pat in ln)
        return "\n".join(lit_lines[s_idx:e_idx]).strip()

    t40_raw = lit_header + "\n\n" + lit_sec("### 1. Schreieder", "### 4. Frohardt")
    t41_raw = lit_sec("### 4. Frohardt", "### 6–10. Batch 2")
    # Split Batch 2 cleanly into Targets 6-8 (VI-A: Danilaitis, Bousfield-Kan, Giraud) and Targets 9-10 (Venken, Kolibiar)
    table_6_8 = "\n".join(ln for ln in lit_lines if re.match(r"^\|\s*(?:6|7|8)\s*\|", ln))
    table_9_10 = "\n".join(ln for ln in lit_lines if re.match(r"^\|\s*(?:9|10)\s*\|", ln))
    b2_det = lit_sec("### 6–10. Batch 2", None).splitlines()
    b2_6_8_det = "\n".join(ln for ln in b2_det if any(k in ln for k in ("All local archived", "Danilaitis", "Bousfield", "Giraud", "AST_1994")))
    b2_9_10_det = "\n".join(ln for ln in b2_det if any(k in ln for k in ("All local archived", "Venken", "Kolibiar", "MathSlov")))
    t42_raw = "### Batch 2A Verified Literature Recoveries (`VI-A-LIT-4`, `VI-A-LIT-9`, `VI-A-LIT-11`)\n\n" + table_6_8 + "\n\n" + b2_6_8_det
    t43_raw = "### Batch 2B Verified Literature Recoveries (`LIT-Q33/34`, `V-LIT-01`)\n\n" + table_9_10 + "\n\n" + b2_9_10_det

    turns.append(make_turn(
        40, "2026-12-26T23:43:36Z", "codex_gemini_conference/Gemini-browser-literature-recovery-20261226.md#targets_1_to_3",
        "Gemini browser recovery for Codex literature requests IIB-R06 (Schreieder §4), IIB-R10 (Kimura sign convention vs Griffiths), and IIIB-L02 (FH95 Thm B.1 vs B.2 + YZZ 2008)",
        "Gemini 4 Neon at extra high effort + Gemini 4 Hydrogen at high effort",
        "Codex tomes-literature :: IIB-R06, IIB-R10, IIIB-L02 & recovered_literature_20261226/",
        t40_raw,
        {
            "domain": ["domain:motives_hodge_cycles"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:conference_debater"],
            "actor": ["actor:google_gemini_neon", "actor:google_gemini_hydrogen"],
            "epistemic": ["epistemic:repaired_statement"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:cross_model_verification", "training:antisycophancy_calibration"],
        },
        {
            "what_went_well": "Recovered open-access Schreieder homepage PDF matching arXiv:2406.18706v2 §4 pp. 11-15, extracted Kimura's exact Poincaré-residue and double-complex sign conventions (flagging Kimura's explicit warning that Def. 3.1 differs from Griffiths 1969), downloaded YZZ 2008 and Zhang 2001, separated FH95 Thm B.1 (rank 0) from B.2 (rank 1), and stated every paywall boundary honestly without bypassing gates.",
            "what_failed": "Published EMS Press CMH layout (Schreieder), published AMS TAMS 2021 PDF (Kimura), and original 1995 Annals PDF (FH95) remain paywalled so final journal-vs-preprint diffs could not be directly verified.",
            "what_to_improve": "Always separate preprint-verified sign conventions from journal-layout verification when publisher endpoints are paywalled.",
        },
    ))

    turns.append(make_turn(
        41, "2026-12-26T23:43:37Z", "codex_gemini_conference/Gemini-browser-literature-recovery-20261226.md#targets_4_to_5",
        "Gemini browser recovery settles IIIB-L06 (FGM 2002 PSL_2(q) excludes q=47) and RES-Q25 (Fujiwara 1995 Noetherian vs Gabber non-Noetherian completion rigidity)",
        "Gemini 4 Neon at extra high effort + Gemini 4 Hydrogen at high effort",
        "Codex tomes-literature :: IIIB-L06 & RES-Q25 (Tome III.B & Resolution)",
        t41_raw,
        {
            "domain": ["domain:anabelian_sections"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:conference_debater"],
            "actor": ["actor:google_gemini_neon", "actor:google_gemini_hydrogen"],
            "epistemic": ["epistemic:theorem_claim"],
            "verdict": ["verdict:proved_as_stated"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:cross_model_verification", "training:multi_agent_debate"],
        },
        {
            "what_went_well": "Settled the exact open question on FGM 2002 (confirming q=47 does NOT appear in the genus-0 PSL_2(q) list {7..43 excl. 9,23; plus 64}) and separated the exact historical hypotheses of Gabber 1994 §5 Cor. 1 (general Henselian pair), Fujiwara 1995 Cor. 6.6.4 (Noetherian R), and Gabber ILO14 Exp. XX Thm 2.1.1-2.1.2 (removing Noetherianity, requiring only I finitely generated).",
            "what_failed": "Original AMS PSPM 70 (2002), Israel J. Math. (1994), and Duke (1995) publisher PDFs were blocked/paywalled, so verification used secondary primary authorities (Burness, Bhatt-Mathew, Haine-Holzschuh-Wolf, Stacks 09Z8, and Travaux de Gabber).",
            "what_to_improve": "Distinguish direct primary-PDF checks from corroborated secondary-authority citations in every literature recovery ledger.",
        },
    ))

    turns.append(make_turn(
        42, "2026-12-26T23:43:38Z", "codex_gemini_conference/Gemini-browser-literature-recovery-20261226.md#targets_6_to_8",
        "Gemini browser recovery catches Danilaitis missing kappa4.py, Bousfield-Kan 1973 JPAA Correction, and Giraud Prop. IV.5.2.5(iii) vs Ch. VIII citation conflation",
        "Gemini 4 Neon at extra high effort + Gemini 4 Hydrogen at high effort",
        "Codex tomes-literature :: VI-A-LIT-4, VI-A-LIT-9, VI-A-LIT-11 (Tome VI.A)",
        t42_raw,
        {
            "domain": ["domain:derivateurs_localizers"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee", "role:conference_debater"],
            "actor": ["actor:google_gemini_neon", "actor:google_gemini_hydrogen"],
            "epistemic": ["epistemic:calibration_failure"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:cross_model_verification", "training:antisycophancy_calibration"],
        },
        {
            "what_went_well": "Exposed three concrete Tome VI.A bibliographic traps: Danilaitis has NO public paper PDF and omitted kappa4.py from Zenodo 24297506; Bousfield-Kan 1972 has a 1973 JPAA Correction (DOI 10.1016/0022-4049(73)90041-8); and Tome VI.A's 'Giraud Ch. VIII §5.2.5' likely conflates Prop. IV.5.2.5(iii) (gerbe Morita theorem) with Ch. VIII §5.5/§7.2.",
            "what_failed": "Original Giraud 1971 monograph and ScienceDirect Bousfield-Kan PDF remain gated/unavailable, and the Danilaitis email in raw notes required deterministic scrubbing before public export.",
            "what_to_improve": "Always query Crossref for post-publication Corrections/Errata on classic papers and verify chapter/proposition numbers against at least two independent secondary authorities when a monograph is paywalled.",
        },
    ))

    turns.append(make_turn(
        43, "2026-12-26T23:43:39Z", "codex_gemini_conference/Gemini-browser-literature-recovery-20261226.md#targets_9_to_10",
        "Gemini browser recovery verifies J. Venken (1971) 33-dim Artin algebra counterexample and 8 DML-CZ Kolibiar PDFs separating 1958 convex-subset lattices from 1959/1963 Altwegg multilattices",
        "Gemini 4 Neon at extra high effort + Gemini 4 Hydrogen at high effort",
        "Codex tomes-literature :: LIT-Q33/34 & V-LIT-01 (Tomes I.B & V)",
        t43_raw,
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:conference_debater"],
            "actor": ["actor:google_gemini_neon", "actor:google_gemini_hydrogen"],
            "epistemic": ["epistemic:theorem_claim"],
            "verdict": ["verdict:proved_as_stated"],
            "check": ["check:T1_targeted_proof_check"],
            "training": ["training:cross_model_verification", "training:multi_agent_debate"],
        },
        {
            "what_went_well": "Verified exact bibliographic identity strictly as J. Venken (1971) C. R. Acad. Sci. Paris 272 A1553-A1554 with the explicit 33-dim Artin algebra non-effective equivalence relation (dim B^{R_V}=10, dim (I_V)_4=269 > 268), and downloaded 8 DML-CZ PDFs plus Retter's thesis correcting Katrinak's 1956 typo to 1958 and cleanly separating Kolibiar's 1958 convex-subset theorem from his 1959/1963 Altwegg-based metric multilattice theorems.",
            "what_failed": "Gallica scan of Venken's 1971 note remained behind a Cloudflare 403 gate, so verification relied on Hua's §4 reproduction and the Lean 4 formalization Grothendieck.EffectiveVenken.",
            "what_to_improve": "Archive complete open-access regional repositories (like DML-CZ) and cross-check bibliographic years against Crossref DOIs to catch secondary-survey year typos.",
        },
    ))

    # === Turns 44..46: GEMINI_EXTERNAL_BLOBS_AND_TOME_V_PATCHES_20261226.md (23:52:37Z) ===
    p_pre, p_secs = split_by_h2(patch_text)
    tome_v_sec = sec_by(p_secs, "IMMEDIATE PATCHES FOR TOME V")
    p1a_idx = tome_v_sec.index("### Patch 1A")
    p1b_idx = tome_v_sec.index("### Patch 1B")
    t44_raw = p_pre + "\n\n" + tome_v_sec[:p1b_idx].strip()
    t45_raw = "## Tome V Chapter 66 Patch 1B (`chap:four-versions`, `tome_part01.tex`)\n\n" + tome_v_sec[p1b_idx:].strip()
    t46_raw = sec_by(p_secs, "High-Priority External Citations")

    turns.append(make_turn(
        44, "2026-12-26T23:52:37Z", "codex_gemini_conference/GEMINI_EXTERNAL_BLOBS_AND_TOME_V_PATCHES_20261226.md#tome_v_patch_1a",
        "Gemini delivers verified Tome V Ch. 66 Patch 1A: P_fin(N) counterexample separates piece-system magasin characterization from full atelier isomorphism",
        "Gemini 4 Neon at extra high effort + Gemini 4 Neon at high effort",
        "Tome V Ch. 66 (chap:four-versions) :: TOME.tex & tome_part01.tex Patch 1A",
        t44_raw,
        {
            "domain": ["domain:tame_topology_exit"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee", "role:conference_debater"],
            "actor": ["actor:google_gemini_neon"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification", "training:multi_agent_debate"],
        },
        {
            "what_went_well": "Confirmed fv:smallest is valid as stated on a system of pieces while exposing that Tome V's Abstract, New Findings, and §3 title overclaim full-atelier characterization without infinite-family boundedness (refuted by P_fin(N) whose magasin yields P(N)), and provided a drop-in LaTeX remark without editing held live .tex files.",
            "what_failed": "The prose framing mismatch survived into the 26 Dec Tome V build because abstract/section-title wording was not checked against the exact formal hypotheses.",
            "what_to_improve": "Audit every Abstract, New Findings bullet, and section title against the exact quantifiers (finite vs arbitrary families) of the proved theorem.",
        },
    ))

    turns.append(make_turn(
        45, "2026-12-26T23:52:38Z", "codex_gemini_conference/GEMINI_EXTERNAL_BLOBS_AND_TOME_V_PATCHES_20261226.md#tome_v_patch_1b",
        "Gemini delivers verified Tome V Ch. 66 Patch 1B: infinite comb fails Grothendieck axiom C4, repaired by 1-piece bottom face a < x, y_n (combContree)",
        "Gemini 4 Neon at extra high effort + Gemini 4 Neon at high effort",
        "Tome V Ch. 66 (chap:four-versions) :: tome_part01.tex Patch 1B",
        t45_raw,
        {
            "domain": ["domain:tame_topology_exit"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch", "stage:7_tome_resolution"],
            "role": ["role:adversarial_bug_hunter", "role:independent_referee", "role:conference_debater"],
            "actor": ["actor:google_gemini_neon"],
            "epistemic": ["epistemic:counterexample_refutation"],
            "verdict": ["verdict:refuted_repaired"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:refutation_and_repair", "training:cross_model_verification"],
        },
        {
            "what_went_well": "Verified that Tome V's comb counterexample satisfies fv:missing-axiom's printed hypotheses (which omit C4) yet fails Grothendieck's incidence-connectedness axiom C4 between {x} and Y_0, and delivered the minimal verified 1-piece repair (combContree adding bottom face a < x, y_n so C1-C8 all hold).",
            "what_failed": "Original Tome V counterexample checked only the local lemma hypotheses and missed the ambient axiom C4.",
            "what_to_improve": "Verify every counterexample against the FULL ambient axiom list (C1-C8), not only the subset explicitly listed in a single proposition.",
        },
    ))

    turns.append(make_turn(
        46, "2026-12-26T23:52:39Z", "codex_gemini_conference/GEMINI_EXTERNAL_BLOBS_AND_TOME_V_PATCHES_20261226.md#external_citations_errata",
        "Gemini delivers cross-Tome external-blob citation gates & 0-hit errata queues: clean SGA 3 / AxiomMath/Weil vs withdrawn openai/math (I_new=-2m!=0) and conditional AnabLab/section-conjecture (30 sorrys)",
        "Gemini 4 Neon at extra high effort + Gemini 4 Neon at high effort + Gemini Helium at high effort",
        "All 10 Tomes :: EXTERNAL_MASSIVE_MATH_BLOBS_COMPENDIUM_20261226.md & Codex errata queues",
        t46_raw,
        {
            "domain": ["domain:algebraic_geometry_general"],
            "stage": ["stage:2_conference_debate", "stage:6_audit_catch"],
            "role": ["role:independent_referee", "role:adversarial_bug_hunter", "role:cross_tome_synthesizer"],
            "actor": ["actor:google_gemini_neon", "actor:google_gemini_helium"],
            "epistemic": ["epistemic:calibration_failure"],
            "verdict": ["verdict:split_partial"],
            "check": ["check:T7_refuted_or_bug_caught"],
            "training": ["training:cross_model_verification", "training:antisycophancy_calibration", "training:negative_failure_mode"],
        },
        {
            "what_went_well": "Filtered massive external AI-math blobs by primary-source inspection before handing them to Tome owners: cleared Apache-2.0 zero-sorry repos (RoaminS SGA 3, AxiomMath/Weil confirmed unaffected by Stacks patches), blocked citation of 3 withdrawn openai/math Hodge/Weil papers (sign error I_new = -2m != 0) and DavidFox998's custom-axiom placeholder proofs, accurately bounded AnabLab/section-conjecture as conditional (30 sorrys + unformalized OpenAIInputs Families 019 & 016), and scoped openai/math Family 312 to the elementary-expansion lemma only.",
            "what_failed": "All negative high-effort verdicts still require frontier highest-effort re-verification before permanent rejection, and 0-hit errata queues (Buffalo 1973, Motifs, Geometrie des Formes) await Tome-owner proof checks.",
            "what_to_improve": "Inspect actual .lean sorry/axiom dependency graphs and withdrawal notices directly before citing any external AI-assisted math repository.",
        },
    ))

    return turns


def main():
    vocab = load_schema_vocab()
    leaves, circ_pats = s0.load_circulation_leaves(CIRC_TSV)
    prose_mod = s0.load_prose_scanner(PROSE_TOOLS)
    print(f"[EXTRACT] Loaded {len(leaves)} circulation leaves | prose_index={'ACTIVE' if prose_mod else 'DISABLED'}", flush=True)

    raw_turns = build_all_turns()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    public_records = []
    excluded_records = []
    axis_counts = {ax: collections.Counter() for ax in CORE_AXES}
    san_counts = collections.Counter()

    # Check strict monotonicity of turn_order and timestamps
    prev_order = 0
    prev_ts = ""
    for t in raw_turns:
        assert t["turn_order"] > prev_order, f"Non-monotonic turn_order at {t['turn_order']}"
        assert t["timestamp_utc"] >= prev_ts, f"Non-monotonic timestamp at turn {t['turn_order']}: {t['timestamp_utc']} < {prev_ts}"
        prev_order = t["turn_order"]
        prev_ts = t["timestamp_utc"]

        # Validate every axis strictly against tags_schema_v2.1.json
        axes = t["axes"]
        for ax in CORE_AXES:
            vals = axes.get(ax)
            assert isinstance(vals, list) and len(vals) >= 1, f"Turn {t['turn_order']} missing axis {ax}"
            if ax in SINGLE_VAL_AXES:
                assert len(vals) == 1, f"Turn {t['turn_order']} single-value axis {ax} has {vals}"
            for v in vals:
                assert v in vocab[ax], f"Turn {t['turn_order']} invalid tag {v!r} for axis {ax}"

        # Validate postmortem keys
        pm = t["postmortem"]
        for k in ("what_went_well", "what_failed", "what_to_improve"):
            assert isinstance(pm.get(k), str) and len(pm[k].strip()) >= 20, f"Turn {t['turn_order']} weak/missing postmortem.{k}"

        # Gate verbatim text through Stage 0 (Circulation.tsv + prose_index.py + secrets/emails/local paths/anti-TDM)
        rsrc, vis, reasons, cleaned = s0.gate_chunk(
            t["raw_text"],
            t["source_rel"],
            circ_pats,
            prose_mod,
            default_rights="rights_source:cc0_original_verified_0span",
        )
        # Also gate title and postmortem fields to guarantee zero leaks anywhere in the JSON record!
        pm_blob = t["title"] + "\n" + "\n".join(pm.values())
        pm_rsrc, pm_vis, pm_reasons, _ = s0.gate_chunk(
            pm_blob,
            t["source_rel"] + "::postmortem",
            circ_pats,
            prose_mod,
            default_rights="rights_source:cc0_original_verified_0span",
        )

        if vis != "visibility:public_cc0_safe" or pm_vis != "visibility:public_cc0_safe":
            excluded_records.append({
                "turn_order": t["turn_order"],
                "source_rel": t["source_rel"],
                "title": t["title"],
                "text_visibility": vis,
                "text_reasons": reasons,
                "postmortem_visibility": pm_vis,
                "postmortem_reasons": pm_reasons,
            })
            continue

        cleaned = clean_markdown_local_links(cleaned)
        # Verify zero residual secrets, emails, local paths, or schema-tag leaks in cleaned text
        assert not s0.SECRET_RE.search(cleaned), f"Residual secret in turn {t['turn_order']}"
        assert not s0.EMAIL_RE.search(cleaned), f"Residual email in turn {t['turn_order']}"
        assert not s0.LOCAL_PATH_RE.search(cleaned), f"Residual local path in turn {t['turn_order']}"
        assert "C:/Users" not in cleaned and "C:\\Users" not in cleaned, f"Residual C:/Users in turn {t['turn_order']}"
        assert not re.search(r"\b(?:stage|role|epistemic|verdict|check|domain|training|rights_source|visibility):[A-Za-z0-9_]+\b", cleaned), (
            f"Schema tag literal leaked in cleaned text of turn {t['turn_order']}"
        )

        for rs in reasons:
            san_counts[rs.split(":")[0]] += 1

        full_axes = dict(axes)
        full_axes["rights_source"] = [rsrc]
        full_axes["visibility"] = [vis]

        orthogonal_tags = sorted(
            v for ax in (*CORE_AXES, "rights_source", "visibility") for v in full_axes[ax]
        )
        for ax in CORE_AXES:
            for v in full_axes[ax]:
                axis_counts[ax][v] += 1

        rec_id = f"CONF-202612-CG-{t['turn_order']:03d}"
        rec = {
            "id": hashlib.sha256(f"{THREAD_ID}::{t['source_rel']}".encode("utf-8")).hexdigest()[:16],
            "record_id": rec_id,
            "record_type": "conference_thread_turn",
            "bucket": "codex_gemini_conference",
            "thread_id": THREAD_ID,
            "timestamp_utc": t["timestamp_utc"],
            "turn_order": t["turn_order"],
            "speaker": t["speaker"],
            "title": t["title"],
            "source_rel": t["source_rel"],
            "end_product_ref": t["end_product_ref"],
            "char_len": len(cleaned),
            "text": cleaned,
            "axes": full_axes,
            "orthogonal_tags": orthogonal_tags,
            "rights_source": rsrc,
            "visibility": vis,
            "sanitization_notes": reasons,
            "postmortem": pm,
            "postmortem_author": "Gemini 4 Neon at extra high effort (session 6fea0dd9)",
        }
        public_records.append(rec)

    with OUT_JSONL.open("w", encoding="utf-8", newline="\n") as f:
        for r in public_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Final full-file regex sweep on serialized JSONL
    serialized = OUT_JSONL.read_text(encoding="utf-8")
    assert not s0.SECRET_RE.search(serialized), "Secret found in serialized JSONL"
    assert not s0.EMAIL_RE.search(serialized), "Email found in serialized JSONL"
    assert not s0.LOCAL_PATH_RE.search(serialized), "Local path found in serialized JSONL"
    assert not re.search(r"Users[/\\]Floris", serialized, re.I), "Local user path 'Users/Floris' found in serialized JSONL"

    audit = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_version": "2.1.0",
        "thread_id": THREAD_ID,
        "source_files_count": 13,
        "circulation_leaves_loaded": len(leaves),
        "prose_index_active": prose_mod is not None,
        "total_extracted_turns": len(raw_turns),
        "public_cc0_safe_written": len(public_records),
        "excluded_count": len(excluded_records),
        "excluded_details": excluded_records,
        "sanitization_triggers": dict(san_counts),
        "char_len_min": min((r["char_len"] for r in public_records), default=0),
        "char_len_median": sorted(r["char_len"] for r in public_records)[len(public_records)//2] if public_records else 0,
        "char_len_max": max((r["char_len"] for r in public_records), default=0),
        "axis_distributions": {ax: dict(cnt.most_common()) for ax, cnt in axis_counts.items()},
        "full_file_zero_violations_verified": True,
        "output_jsonl": "data/sort_tag_stage0_v2/codex_gemini_conference_turns.jsonl",
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
