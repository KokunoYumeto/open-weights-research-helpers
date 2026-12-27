"""Build, train, and strictly benchmark Wave 1 of our Generalized 19th-Century Specialist Vision CNN Web.

Trains strictly on 100% public-domain (US + EU incl. Spain) pre-1930 scans (`multiauthor_19c_v2_4lang/train.json`,
1,696 pages across 67 sources in DE/EN/FR/IT — ZERO pages from benchmark_18p, B2, M2, M3, M7, or Cauchy).
Evaluates strictly out-of-sample on `val.json` (77 unseen pages across DE/EN/FR/IT).

Specialists trained (each 2-round self-cleaning 3-fold OOF `ContextGlyphNet`, ~510K params, ~2.05 MB/fold, CC0-1.0):
  1. `accent_eu_v1`             : 3-class acute/grave/plain accent disambiguator (`é`, `è`, `e`)
  2. `turn_un_v1`               : 2-class turned-letter ink verifier (`u`, `n` — catches `iudichiamo`/`Nnll`)
  3. `digits_confusables_v1`    : 13-class multi-publisher 19c digit & confusable verifier (`0`..`9`, `o`, `I`, `l`)
  4. `math_greek_fraktur_v1`    : targeted math symbol disambiguator (`v`, `\\nu`, `w`, `\\omega`, `\\Gamma`, `\\delta`, `\\mathfrak`)

Runs strictly on CPU (`BELOW_NORMAL_PRIORITY_CLASS`, 0 MiB VRAM) so it never contends with active GPU training.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import extract as E
import oof_trainer as T

DATA_ROOT = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
MODELS_ROOT = KIT_DIR.parent / "models"

PROSE_TARGETS = {"é", "è", "e", "u", "n", "v", "w", "o", "l", "I"}
MATH_TARGETS = set("0123456789") | {r"\omega", "w", r"\nu", "v", "o", "I", "l", r"\Gamma", r"\delta", r"\partial", "__MATHFRAK__"}


def _harvest_worker(row: dict) -> list[dict]:
    T.set_below_normal_priority()
    return E.harvest_page(row["id"], row["image"], row["tex"], PROSE_TARGETS, MATH_TARGETS)


def harvest_split(rows: list[dict], split_name: str, cache_path: Path, workers: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        print(f"Loaded cached {split_name}: {len(z['X'])} crops from {cache_path}", flush=True)
        return z["X"], z["G"], z["labels"], z["page_ids"]

    t0 = time.time()
    all_samps = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_harvest_worker, rows, chunksize=8), 1):
            all_samps.extend(res)
            if i % 250 == 0 or i == len(rows):
                print(f"  [{split_name}] {i}/{len(rows)} pages -> {len(all_samps)} crops ({time.time()-t0:.1f}s)", flush=True)

    # Cap ultra-abundant prose classes per split to keep memory/disk tight (<250 MB) while keeping 100% of rare math/accent classes!
    rng = random.Random(42)
    by_lbl: dict[str, list[dict]] = collections.defaultdict(list)
    for s in all_samps:
        lbl = s["label"]
        # Collapse all math:\mathfrak{X} into math:\mathfrak for the specialist family tag
        if lbl.startswith("math:\\mathfrak{"):
            lbl = "math:\\mathfrak"
            s["label"] = lbl
        by_lbl[lbl].append(s)

    kept = []
    cap_prose = 18000 if split_name == "train" else 4000
    for lbl, items in sorted(by_lbl.items()):
        if lbl.startswith("prose:") and lbl not in {"prose:é", "prose:è", "prose:I"} and len(items) > cap_prose:
            items = rng.sample(items, cap_prose)
        kept.extend(items)
        print(f"    {lbl:20s}: raw={len(by_lbl[lbl]):6d}  kept={len(items):6d}", flush=True)

    X = np.stack([s["patch"] for s in kept], axis=0).astype(np.uint8)
    G = np.stack([s["geo"] for s in kept], axis=0).astype(np.float32)
    labels = np.array([s["label"] for s in kept], dtype=object)
    page_ids = np.array([s["page_id"] for s in kept], dtype=object)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, G=G, labels=labels, page_ids=page_ids)
    print(f"Saved {split_name} cache ({len(X)} crops) -> {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return X, G, labels, page_ids


def select_specialist_data(
    X: np.ndarray,
    G: np.ndarray,
    labels: np.ndarray,
    page_ids: np.ndarray,
    class_spec: list[tuple[str, list[str], int]],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Filter and optionally subsample classes according to [(class_name, [raw_labels], max_n), ...]."""
    rng = np.random.default_rng(seed)
    sel_idx = []
    sel_y = []
    class_names = [c[0] for c in class_spec]
    for ci, (cname, raw_lbls, max_n) in enumerate(class_spec):
        mask = np.isin(labels, raw_lbls)
        idx = np.flatnonzero(mask)
        if max_n > 0 and len(idx) > max_n:
            idx = rng.choice(idx, size=max_n, replace=False)
        sel_idx.append(idx)
        sel_y.append(np.full(len(idx), ci, dtype=np.int64))
    idx_all = np.concatenate(sel_idx)
    y_all = np.concatenate(sel_y)
    order = rng.permutation(len(idx_all))
    idx_all = idx_all[order]
    y_all = y_all[order]
    return X[idx_all], G[idx_all], y_all, [str(page_ids[i]) for i in idx_all], class_names


def save_contact_sheet(X: np.ndarray, labels: np.ndarray, show_lbls: list[str], out_path: Path) -> None:
    cell_w, cell_h, cols = 92, 46, 10
    rows_img = []
    for lbl in show_lbls:
        idx = np.flatnonzero(labels == lbl)
        if len(idx) == 0:
            continue
        strip = np.full((cell_h, 155 + cols * cell_w), 245, dtype=np.uint8)
        cv2.putText(strip, f"{lbl} ({len(idx)})", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.40, 0, 1, cv2.LINE_AA)
        for ci, ii in enumerate(idx[:cols]):
            ch0 = 255 - X[ii, 0]
            ch1 = 255 - X[ii, 1]
            x0 = 155 + ci * cell_w
            strip[3:43, x0 + 2 : x0 + 42] = ch0
            strip[3:43, x0 + 46 : x0 + 86] = ch1
            cv2.rectangle(strip, (x0 + 1, 2), (x0 + 42, 43), 180, 1)
            cv2.rectangle(strip, (x0 + 45, 2), (x0 + 86, 43), 120, 1)
        rows_img.append(strip)
    if rows_img:
        cv2.imwrite(str(out_path), np.vstack(rows_img))


def main() -> None:
    T.set_below_normal_priority()
    train_rows = json.loads((DATA_ROOT / "train.json").read_text(encoding="utf-8"))
    val_rows = json.loads((DATA_ROOT / "val.json").read_text(encoding="utf-8"))

    # Strict zero-leakage assertion (train vs val page IDs completely disjoint)
    tr_ids = {r["id"] for r in train_rows}
    va_ids = {r["id"] for r in val_rows}
    assert tr_ids.isdisjoint(va_ids), "Train/val page leakage!"
    assert not any(pid.startswith(("it_B2_", "de_M2_", "de_M3_", "de_M7_")) for pid in tr_ids), "Benchmark page leaked into train!"

    print(f"=== Harvesting 1,696 PD train pages & 77 unseen val pages ===", flush=True)
    X_tr, G_tr, L_tr, P_tr = harvest_split(train_rows, "train", CACHE_DIR / "train_1696p.npz", workers=6)
    X_va, G_va, L_va, P_va = harvest_split(val_rows, "val", CACHE_DIR / "val_77p.npz", workers=6)

    save_contact_sheet(
        X_tr, L_tr,
        ["prose:é", "prose:è", "prose:u", "prose:n", "math:0", "prose:o", "math:1", "prose:I", "prose:l",
         "math:2", "math:3", "math:5", "math:8", "math:\\omega", "math:\\nu", "math:v", "prose:v", "prose:w",
         "math:\\Gamma", "math:\\delta", "math:\\mathfrak"],
        CACHE_DIR / "train_harvest_contact_sheet.png",
    )

    summary = {}

    # 1. Specialist #1: European Accent Disambiguator (é vs è vs e)
    print("\n=== Training Specialist #1: accent_eu_v1 (é vs è vs e) ===", flush=True)
    spec1 = [
        ("e_acute", ["prose:é"], 8000),
        ("e_grave", ["prose:è"], 8000),
        ("e_plain", ["prose:e"], 10000),
    ]
    x1, g1, y1, p1, c1 = select_specialist_data(X_tr, G_tr, L_tr, P_tr, spec1, seed=11)
    x1t, g1t, y1t, _, _ = select_specialist_data(X_va, G_va, L_va, P_va, [(a, b, 0) for a, b, _ in spec1], seed=11)
    summary["accent_eu_v1"] = T.run_2round_oof(
        x1, g1, y1, p1, c1, MODELS_ROOT / "accent_eu_v1",
        X_test=x1t, G_test=g1t, y_test=y1t,
        epochs_r1=8, epochs_r2=10, batch_size=256, clean_thresh=0.15, device="cpu", n_threads=8,
    )

    # 2. Specialist #2: Turned-Letter Ink Verifier (u vs n)
    print("\n=== Training Specialist #2: turn_un_v1 (u vs n) ===", flush=True)
    spec2 = [
        ("u", ["prose:u"], 12000),
        ("n", ["prose:n"], 12000),
    ]
    x2, g2, y2, p2, c2 = select_specialist_data(X_tr, G_tr, L_tr, P_tr, spec2, seed=22)
    x2t, g2t, y2t, _, _ = select_specialist_data(X_va, G_va, L_va, P_va, [(a, b, 0) for a, b, _ in spec2], seed=22)
    summary["turn_un_v1"] = T.run_2round_oof(
        x2, g2, y2, p2, c2, MODELS_ROOT / "turn_un_v1",
        X_test=x2t, G_test=g2t, y_test=y2t,
        epochs_r1=7, epochs_r2=9, batch_size=256, clean_thresh=0.15, device="cpu", n_threads=8,
    )

    # 3. Specialist #3: Universal Multi-Publisher 19c Digits + 0/o & 1/I/l Confusables (13 classes)
    print("\n=== Training Specialist #3: digits_confusables_v1 (0-9 + o, I, l) ===", flush=True)
    spec3 = [(f"digit_{d}", [f"math:{d}"], 6000) for d in "0123456789"] + [
        ("letter_o", ["prose:o", "math:o"], 6000),
        ("letter_I", ["prose:I", "math:I"], 6000),
        ("letter_l", ["prose:l", "math:l"], 6000),
    ]
    x3, g3, y3, p3, c3 = select_specialist_data(X_tr, G_tr, L_tr, P_tr, spec3, seed=33)
    x3t, g3t, y3t, _, _ = select_specialist_data(X_va, G_va, L_va, P_va, [(a, b, 0) for a, b, _ in spec3], seed=33)
    summary["digits_confusables_v1"] = T.run_2round_oof(
        x3, g3, y3, p3, c3, MODELS_ROOT / "digits_confusables_v1",
        X_test=x3t, G_test=g3t, y_test=y3t,
        epochs_r1=8, epochs_r2=10, batch_size=256, clean_thresh=0.15, device="cpu", n_threads=8,
    )

    # 4. Specialist #4: Math Greek / Italic / Fraktur Confusables (only include classes with >= 40 train samples)
    print("\n=== Training Specialist #4: math_greek_fraktur_v1 ===", flush=True)
    cand4 = [
        ("latin_v", ["math:v", "prose:v"], 4000),
        ("greek_nu", ["math:\\nu"], 4000),
        ("latin_w", ["math:w", "prose:w"], 4000),
        ("greek_omega", ["math:\\omega"], 4000),
        ("greek_Gamma", ["math:\\Gamma"], 4000),
        ("greek_delta", ["math:\\delta"], 4000),
        ("mathfrak", ["math:\\mathfrak"], 4000),
    ]
    spec4 = []
    for cname, raw_lbls, cap in cand4:
        cnt = int(np.isin(L_tr, raw_lbls).sum())
        print(f"  candidate {cname:14s}: train_n={cnt}", flush=True)
        if cnt >= 30:
            spec4.append((cname, raw_lbls, cap))
    if len(spec4) >= 3:
        x4, g4, y4, p4, c4 = select_specialist_data(X_tr, G_tr, L_tr, P_tr, spec4, seed=44)
        x4t, g4t, y4t, _, _ = select_specialist_data(X_va, G_va, L_va, P_va, [(a, b, 0) for a, b, _ in spec4], seed=44)
        summary["math_greek_fraktur_v1"] = T.run_2round_oof(
            x4, g4, y4, p4, c4, MODELS_ROOT / "math_greek_fraktur_v1",
            X_test=x4t, G_test=g4t, y_test=y4t,
            epochs_r1=8, epochs_r2=10, batch_size=256, clean_thresh=0.15, device="cpu", n_threads=8,
        )

    out_sum = MODELS_ROOT / "WAVE1_SUMMARY.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== WAVE 1 COMPLETE ->", out_sum, "===", flush=True)


if __name__ == "__main__":
    main()
