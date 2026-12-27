r"""Live Unseen-Scan Audit for Wave 2 Math-Symbol Specialist CNNs (CC0-1.0).

Tests our Wave 2 Round-2 3-fold ensembles directly on real unseen historical scans where
3B-8B local VLMs repeatedly failed:
  1. `gamma_vs_lookalikes_v2` on unseen Minkowski `M3_p312.png` & `M3_p313.png` (6x `\Gamma -> I'`
     persistent VLM blind spot!) and unseen Bianchi `B2_p271.png` / `B2_p274.png` (full-page scan
     to verify BOTH recall AND false-positive suppression via `other_glyph`).
  2. `partial_delta_d_v2` on completely unseen 1882 French Cauchy S1 V01 `p0026`:
     (a) fraction-bar `6x \partial` in eq. (1), AND
     (b) full scan of both display equations (`6x \delta`, `6x \partial`, `9x d`, plus all other
         equation symbols as live negative controls!).
  3. `greek_omega_nu_v2` on:
     (a) unseen Cauchy `p0026` display equations (`2x v_0`, `2x w_0` Didot italic controls), AND
     (b) unseen `val.json` pages containing `\omega` or `\nu` (full-page scan of x-height CCs).

Emits a 1:1 visual verification contact sheet (`wave2_live_traps_audit.png`) + JSON ledger.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import extract as E
import harvest_wave2_math as H2
import oof_trainer as T

MODELS_ROOT = KIT_DIR.parent / "models"
DATA_ROOT = Path(os.environ.get("MATH_OCR_4LANG_DIR", "./data/multiauthor_19c_v2_4lang"))
PILOT = Path(os.environ.get("BENCHMARK_18P_DIR", "./data/benchmark_18p"))
OUT_DIR = Path(os.environ.get("AUDIT_OUT_DIR", "./audit_out"))


def add_vis(rows: list, title: str, patch: np.ndarray, note: str) -> None:
    strip = np.full((52, 780), 245, dtype=np.uint8)
    strip[6:46, 8:48] = 255 - patch[0]
    strip[6:46, 54:94] = 255 - patch[1]
    cv2.rectangle(strip, (7, 5), (48, 46), 160, 1)
    cv2.rectangle(strip, (53, 5), (94, 46), 100, 1)
    cv2.putText(strip, title[:95], (104, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, 0, 1, cv2.LINE_AA)
    cv2.putText(strip, note[:95], (104, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.36, 45, 1, cv2.LINE_AA)
    rows.append(strip)


def _extract_band_ccs(
    gray: np.ndarray,
    bw: np.ndarray,
    med_h: float,
    lines: list[dict],
    y_min: int,
    y_max: int,
    h_min_mul: float,
    h_max_mul: float,
    w_min_mul: float,
    w_max_mul: float,
):
    num, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    line_ys = [(ln["y0"], ln["y1"]) for ln in lines]
    xs, gs, boxes = [], [], []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if y < y_min or (y + h1) > y_max:
            continue
        if ar < 30 or not (h_min_mul * med_h <= h1 <= h_max_mul * med_h) or not (w_min_mul * med_h <= w1 <= w_max_mul * med_h):
            continue
        yc = y + 0.5 * h1
        ly0, ly1 = y, y + h1
        for a, b in line_ys:
            if a - med_h <= yc <= b + med_h:
                ly0, ly1 = a, b
                break
        mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
        p2, g6 = E.make_2ch_patch(gray, {"x": x, "y": y, "w": w1, "h": h1, "mask": mask}, med_h, ly0, ly1)
        xs.append(p2); gs.append(g6); boxes.append([x, y, w1, h1])
    return xs, gs, boxes


def main() -> None:
    T.set_below_normal_priority()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    vis_rows: list[np.ndarray] = []

    # ---- 1. Minkowski M3_p312 / M3_p313 & Bianchi B2_p271 / B2_p274 Gamma scan ----
    if (MODELS_ROOT / "gamma_vs_lookalikes_v2" / "round2" / "net_2.pt").exists():
        m_ga, c_ga = T.load_ensemble(MODELS_ROOT / "gamma_vs_lookalikes_v2", device="cpu")
        ga_hits = []
        ga_counts = {}
        pages = [
            ("M3_p312", PILOT / "scans" / "M3_p312.png"),
            ("M3_p313", PILOT / "pack_c" / "scans" / "M3_p313.png"),
            ("B2_p271", PILOT / "pack_b" / "scans" / "B2_p271.png"),
            ("B2_p274", PILOT / "pack_b" / "scans" / "B2_p274.png"),
        ]
        for pid, pth in pages:
            if not pth.exists():
                continue
            gray = cv2.imread(str(pth), cv2.IMREAD_GRAYSCALE)
            H, W = gray.shape
            bw = E.binarize_page(gray)
            lines = E.run_tesseract_tsv(gray, lang="eng")
            med_h = E.estimate_med_h(bw, lines)
            xs, gs, boxes = _extract_band_ccs(
                gray, bw, med_h, lines, int(0.07 * H), int(0.93 * H), 0.85, 2.0, 0.35, 1.5
            )
            if not xs:
                continue
            probs = T.ensemble_predict(m_ga, np.stack(xs), np.stack(gs), device="cpu")
            p_gam = probs[:, 0]
            n70 = int((p_gam >= 0.70).sum())
            n90 = int((p_gam >= 0.90).sum())
            ga_counts[pid] = {"n_cap_ccs": len(xs), "n_p70": n70, "n_p90": n90}
            top_idx = np.flatnonzero(p_gam >= 0.70)
            top_idx = top_idx[np.argsort(-p_gam[top_idx])][:10]
            for idx in top_idx:
                rec = {"page": pid, "box": boxes[idx], "p_Gamma": round(float(p_gam[idx]), 5), "pred": c_ga[int(probs[idx].argmax())]}
                ga_hits.append(rec)
                add_vis(vis_rows, f"[Gamma] {pid} p_Gamma={rec['p_Gamma']:.4f} box={rec['box']}", xs[idx], f"pred={rec['pred']} (n70={n70}, n90={n90} on full page)")
        report["gamma_live_counts"] = ga_counts
        report["gamma_live_detections"] = ga_hits
        print(f"=== gamma_vs_lookalikes_v2 live counts: {ga_counts} ===", flush=True)

    # ---- 2. Cauchy p0026 display equations: 6x \partial + 6x \delta + 9x d + controls ----
    c26_path = OUT_DIR / "cauchy_p26_top.png"
    if (MODELS_ROOT / "partial_delta_d_v2" / "round2" / "net_2.pt").exists() and c26_path.exists():
        m_pd, c_pd = T.load_ensemble(MODELS_ROOT / "partial_delta_d_v2", device="cpu")
        gray = cv2.imread(str(c26_path), cv2.IMREAD_GRAYSCALE)
        H, W = gray.shape
        bw = E.binarize_page(gray)
        lines = E.run_tesseract_tsv(gray, lang="eng")
        med_h = E.estimate_med_h(bw, lines)
        bars = H2.detect_fraction_bars(bw, med_h)
        pd_frac_hits = []
        for bi, (bx, by, bw1, bh1) in enumerate(bars):
            for rk, ry0, ry1 in [("num", max(0, by - int(2.1 * med_h)), max(0, by - 2)), ("den", min(H, by + bh1 + 2), min(H, by + bh1 + int(2.1 * med_h)))]:
                rx0, rx1 = max(0, bx - 4), min(W, bx + bw1 + 4)
                ccs = [c for c in E.merge_vertical_components(bw[ry0:ry1, rx0:rx1], rx0, ry0, med_h) if 0.60 * med_h <= c["h"] <= 1.75 * med_h and 0.25 * med_h <= c["w"] <= 1.25 * med_h]
                if ccs:
                    c0 = ccs[0]
                    p2, g6 = E.make_2ch_patch(gray, c0, med_h, ry0, ry1)
                    pr = T.ensemble_predict(m_pd, p2[None], g6[None], device="cpu")[0]
                    pred = c_pd[int(pr.argmax())]
                    rec = {"kind": f"cauchy_p26_frac{bi}_{rk}", "true": "partial", "pred": pred, "probs": {k: round(float(v), 4) for k, v in zip(c_pd, pr)}, "correct": pred == "partial"}
                    pd_frac_hits.append(rec)
                    add_vis(vis_rows, f"[PD-frac] Cauchy p26 eq(1) {bi}_{rk} [true=partial]: pred={pred} ({pr.max():.4f})", p2, str(rec["probs"]))
        report["cauchy_p26_partial_live"] = pd_frac_hits
        print("=== partial_delta_d_v2 Cauchy p26 fraction bars ===", json.dumps(pd_frac_hits, indent=2), flush=True)

        # Full scan of both display equations on cauchy_p26_top.png (y in 53%..79%): 6x \delta, 6x \partial, 9x d + all other glyphs
        xs_eq, gs_eq, bx_eq = _extract_band_ccs(
            gray, bw, med_h, lines, int(0.53 * H), int(0.79 * H), 0.60, 1.85, 0.22, 1.35
        )
        eq_scan = []
        if xs_eq:
            pr_eq = T.ensemble_predict(m_pd, np.stack(xs_eq), np.stack(gs_eq), device="cpu")
            counts_eq = {k: 0 for k in c_pd}
            for i in range(len(xs_eq)):
                ci = int(pr_eq[i].argmax())
                pred = c_pd[ci]
                counts_eq[pred] += 1
                if pred != "other_glyph" and float(pr_eq[i, ci]) >= 0.60:
                    rec = {"box": bx_eq[i], "pred": pred, "p": round(float(pr_eq[i, ci]), 4), "probs": {k: round(float(v), 3) for k, v in zip(c_pd, pr_eq[i])}}
                    eq_scan.append(rec)
                    if len(eq_scan) <= 24:
                        add_vis(vis_rows, f"[PD-eqscan] Cauchy p26 pred={pred} p={rec['p']:.4f} box={rec['box']}", xs_eq[i], str(rec["probs"]))
            report["cauchy_p26_eq_band_counts"] = counts_eq
            report["cauchy_p26_eq_band_hits"] = eq_scan
            print("=== partial_delta_d_v2 Cauchy p26 full eq band counts ===", counts_eq, flush=True)

    # ---- 3. greek_omega_nu_v2 on unseen Cauchy p26 (v_0, w_0 controls) + unseen val.json pages ----
    if (MODELS_ROOT / "greek_omega_nu_v2" / "round2" / "net_2.pt").exists():
        m_gr, c_gr = T.load_ensemble(MODELS_ROOT / "greek_omega_nu_v2", device="cpu")
        gr_report = {}
        if c26_path.exists():
            gray = cv2.imread(str(c26_path), cv2.IMREAD_GRAYSCALE)
            H, W = gray.shape
            bw = E.binarize_page(gray)
            lines = E.run_tesseract_tsv(gray, lang="eng")
            med_h = E.estimate_med_h(bw, lines)
            xs_eq, gs_eq, bx_eq = _extract_band_ccs(
                gray, bw, med_h, lines, int(0.53 * H), int(0.79 * H), 0.45, 1.35, 0.25, 1.60
            )
            c26_gr = []
            if xs_eq:
                pr_g = T.ensemble_predict(m_gr, np.stack(xs_eq), np.stack(gs_eq), device="cpu")
                for i in range(len(xs_eq)):
                    ci = int(pr_g[i].argmax())
                    pred = c_gr[ci]
                    if pred != "other_glyph" and float(pr_g[i, ci]) >= 0.60:
                        rec = {"box": bx_eq[i], "pred": pred, "p": round(float(pr_g[i, ci]), 4)}
                        c26_gr.append(rec)
                        add_vis(vis_rows, f"[Greek-c26] Cauchy p26 pred={pred} p={rec['p']:.4f} box={rec['box']}", xs_eq[i], "Cauchy p26 eq band (has 2x v_0, 2x w_0, 0x nu/omega)")
            gr_report["cauchy_p26_eq_band"] = c26_gr

        # Unseen val.json pages containing \omega or \nu
        val_json = DATA_ROOT / "val.json"
        if val_json.exists():
            val_rows = json.loads(val_json.read_text(encoding="utf-8"))
            val_hits = []
            for sym_name, pat, cidx in [("greek_omega", r"\\omega\b", 3), ("greek_nu", r"\\nu\b", 1)]:
                n_pages = 0
                for r in val_rows:
                    t = Path(r["tex"]).read_text(encoding="utf-8", errors="ignore")
                    cnt = len(re.findall(pat, t))
                    if cnt == 0:
                        continue
                    n_pages += 1
                    if n_pages > 3:
                        break
                    gray = cv2.imread(r["image"], cv2.IMREAD_GRAYSCALE)
                    if gray is None:
                        continue
                    H, W = gray.shape
                    bw = E.binarize_page(gray)
                    lines = E.run_tesseract_tsv(gray, lang="eng")
                    med_h = E.estimate_med_h(bw, lines)
                    xs, gs, boxes = _extract_band_ccs(
                        gray, bw, med_h, lines, int(0.08 * H), int(0.92 * H), 0.45, 1.25, 0.25, 1.60
                    )
                    if not xs:
                        continue
                    pr = T.ensemble_predict(m_gr, np.stack(xs), np.stack(gs), device="cpu")
                    ps = pr[:, cidx]
                    top = np.flatnonzero(ps >= 0.80)
                    top = top[np.argsort(-ps[top])][:4]
                    for idx in top:
                        rec = {"page": r["id"], "gold_cnt": cnt, "target": sym_name, "p": round(float(ps[idx]), 4), "box": boxes[idx]}
                        val_hits.append(rec)
                        add_vis(vis_rows, f"[Greek-val] {r['id']} (gold {sym_name}={cnt}) p={rec['p']:.4f}", xs[idx], f"box={rec['box']} (verify visually)")
            gr_report["unseen_val_detections"] = val_hits
        report["greek_omega_nu_live"] = gr_report
        print("=== greek_omega_nu_v2 live summary ===", {k: len(v) for k, v in gr_report.items()}, flush=True)

    if vis_rows:
        cv2.imwrite(str(OUT_DIR / "wave2_live_traps_audit.png"), np.vstack(vis_rows))
        print("Saved visual audit sheet ->", OUT_DIR / "wave2_live_traps_audit.png")
    (MODELS_ROOT / "WAVE2_LIVE_TRAPS_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
