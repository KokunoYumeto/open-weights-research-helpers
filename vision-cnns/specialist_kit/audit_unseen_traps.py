"""Live unseen-scan audit of Wave 1 Specialist Vision CNNs on real historical-math traps.

Tests our trained 3-fold Round-2 specialist ensembles on completely unseen scans that tripped
up 3B-8B local VLMs and low-effort frontier models:
  1. `turn_un_v1` (2-ch context) vs `turn_un_iso_v1` (1-ch isolated ink, blind to neighbors) on:
     - `M2_p051.png` (`Nnll` printed with turned u; uses ink-valley splitting on fused `nll`)
     - `B2_p573.png` (`iudichiamo` printed with turned n -> u)
     - `B2_p094.png` (`indichiamo` printed with normal n, negative control)
  2. `accent_eu_v1` on unseen Bianchi Vol. II (`B2_p232`, `B2_p417`) where Tesseract misread `cioè` as `cioé`.
  3. `digits_confusables_v1` on unseen 1882 French Cauchy S1 V01 `p0028` (honest cross-foundry test
     on Gauthier-Villars oldstyle x-height `0` vs lining `0` training distribution).

Saves a 1:1 visual verification contact sheet + JSON report.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import extract as E
import oof_trainer as T

import os
MODELS_ROOT = KIT_DIR.parent / "models"
PILOT = Path(os.environ.get("BENCHMARK_18P_DIR", "./data/benchmark_18p"))
SCRATCH = Path(os.environ.get("AUDIT_OUT_DIR", "./audit_out"))


def split_fused_blob(cc: dict, k_parts: int) -> list[dict]:
    """Split a horizontally fused connected component (e.g. `nll`) into `k_parts` at ink valleys."""
    mask = cc["mask"]
    h1, w1 = mask.shape
    ink = (mask > 0).sum(axis=0).astype(np.float64)
    ink = np.convolve(ink, [0.25, 0.5, 0.25], mode="same")
    # For `nll`, `n` is wider (~45% of width) than `l` (~27% each); scan local valley near proportional cuts
    cuts = []
    for q in range(1, k_parts):
        p_est = w1 * (0.44 if (k_parts == 3 and q == 1) else (0.72 if (k_parts == 3 and q == 2) else q / float(k_parts)))
        rad = max(3.0, 0.16 * w1)
        a2, b2 = int(max(3, p_est - rad)), int(min(w1 - 3, p_est + rad))
        local = ink[a2 : b2 + 1] + 0.03 * np.abs(np.arange(a2, b2 + 1) - p_est)
        cuts.append(a2 + int(np.argmin(local)))
    edges = [0] + cuts + [w1]
    parts = []
    for u, z in zip(edges, edges[1:]):
        sub = mask[:, u:z]
        rs, cs = np.flatnonzero(sub.any(axis=1)), np.flatnonzero(sub.any(axis=0))
        if len(rs) < 4 or len(cs) < 2:
            continue
        r0, r1 = int(rs[0]), int(rs[-1]) + 1
        c0, c1 = int(cs[0]), int(cs[-1]) + 1
        parts.append({
            "x": cc["x"] + u + c0,
            "y": cc["y"] + r0,
            "w": c1 - c0,
            "h": r1 - r0,
            "mask": sub[r0:r1, c0:c1],
        })
    return parts


def find_word_ccs(img_path: Path, target_regex: str, expected_len: int | None = None):
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return gray, 28.0, []
    H, W = gray.shape
    bw = E.binarize_page(gray)
    tsv_lines = E.run_tesseract_tsv(gray, lang="eng")
    med_h = E.estimate_med_h(bw, tsv_lines)
    hits = []
    for ln in tsv_lines:
        ly0, ly1 = ln["y0"], ln["y1"]
        for w in ln["words"]:
            raw = re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ0-9]+|[^A-Za-zÀ-ÖØ-öø-ÿ0-9]+$", "", w["text"])
            if re.fullmatch(target_regex, raw, flags=re.I):
                x0, x1 = max(0, w["x0"] - 4), min(W, w["x1"] + 4)
                y0, y1 = max(0, w["y0"] - int(0.45 * med_h)), min(H, w["y1"] + int(0.30 * med_h))
                ccs = E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h)
                ccs = [c for c in ccs if c["h"] >= 0.42 * med_h and c["w"] >= 0.12 * med_h]
                if expected_len is None or len(ccs) == expected_len:
                    hits.append((raw, ly0, ly1, ccs, w))
    return gray, med_h, hits


def score_cc(models, class_names, gray, cc, med_h, ly0, ly1, iso_only: bool = False, neutral_y_geo: bool = False):
    patch, geo = E.make_2ch_patch(gray, cc, med_h, ly0, ly1)
    if neutral_y_geo:
        geo = geo.copy()
        geo[3:5] = 0.5
    xin = patch[0:1][None] if iso_only else patch[None]
    probs = T.ensemble_predict(models, xin, geo[None], device="cpu")[0]
    top_i = int(probs.argmax())
    return {
        "pred": class_names[top_i],
        "p_top": round(float(probs[top_i]), 5),
        "probs": {c: round(float(p), 5) for c, p in zip(class_names, probs)},
        "patch": patch,
    }


def main():
    T.set_below_normal_priority()
    report = {}
    vis_rows = []

    def add_vis(title: str, patch: np.ndarray, note: str):
        strip = np.full((52, 700), 245, dtype=np.uint8)
        ch0 = 255 - patch[0]
        ch1 = 255 - patch[1]
        strip[6:46, 8:48] = ch0
        strip[6:46, 54:94] = ch1
        cv2.rectangle(strip, (7, 5), (48, 46), 160, 1)
        cv2.rectangle(strip, (53, 5), (94, 46), 100, 1)
        cv2.putText(strip, title, (104, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 0, 1, cv2.LINE_AA)
        cv2.putText(strip, note, (104, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 40, 1, cv2.LINE_AA)
        vis_rows.append(strip)

    # 1. Turned-letter u vs n audit: 2-channel context vs 1-channel isolated ink
    has_2ch = (MODELS_ROOT / "turn_un_v1" / "round2" / "net_2.pt").exists()
    has_1ch = (MODELS_ROOT / "turn_un_iso_v1" / "round2" / "net_2.pt").exists()
    if has_2ch or has_1ch:
        m2, c2 = T.load_ensemble(MODELS_ROOT / "turn_un_v1", device="cpu") if has_2ch else (None, None)
        m1, c1 = T.load_ensemble(MODELS_ROOT / "turn_un_iso_v1", device="cpu") if has_1ch else (None, None)
        un_results = []
        tests = [
            ("M2_p051_Nnll", PILOT / "scans" / "M2_p051.png", r"N[un]ll", 4, 1, "n", "Steinitz M2_p051 printed 'Nnll' (turned u -> n; split fused nll)"),
            ("B2_p573_iudichiamo", PILOT / "pack_b" / "scans" / "B2_p573.png", r"i[un]dichiamo", 10, 1, "u", "Bianchi B2_p573 printed 'iudichiamo' (turned n -> u)"),
            ("B2_p094_indichiamo", PILOT / "pack_c" / "scans" / "B2_p094.png", r"i[un]dichiamo", 10, 1, "n", "Bianchi B2_p094 control 'indichiamo' (normal n)"),
        ]
        for tid, pth, rgx, elen, char_idx, true_ink, desc in tests:
            gray, med_h, hits = find_word_ccs(pth, rgx, expected_len=elen)
            if not hits:
                gray, med_h, hits = find_word_ccs(pth, rgx, expected_len=None)
            if not hits:
                un_results.append({"test": tid, "error": "word not found"})
                continue
            raw, ly0, ly1, ccs, _ = hits[0]
            # Handle Steinitz M2_p051 fused `nll` (2 CCs: `N` and `nll`) via ink-valley split!
            if tid == "M2_p051_Nnll" and len(ccs) == 2:
                parts = split_fused_blob(ccs[1], 3)
                target_cc = parts[0] if parts else ccs[1]
            else:
                target_cc = ccs[char_idx]
            row = {"test": tid, "desc": desc, "tess_word": raw, "true_ink": true_ink}
            patch_vis = None
            if has_2ch:
                r2 = score_cc(m2, c2, gray, target_cc, med_h, ly0, ly1, iso_only=False)
                row["turn_un_2ch"] = {"pred": r2["pred"], "p_top": r2["p_top"], "probs": r2["probs"], "correct": r2["pred"] == true_ink}
                patch_vis = r2["patch"]
            if has_1ch:
                r1 = score_cc(m1, c1, gray, target_cc, med_h, ly0, ly1, iso_only=True, neutral_y_geo=True)
                row["turn_un_iso_1ch"] = {"pred": r1["pred"], "p_top": r1["p_top"], "probs": r1["probs"], "correct": r1["pred"] == true_ink}
                patch_vis = r1["patch"]
            un_results.append(row)
            s2 = f"2ch={row['turn_un_2ch']['pred']}({row['turn_un_2ch']['p_top']:.3f})" if has_2ch else ""
            s1 = f"1ch_iso={row['turn_un_iso_1ch']['pred']}({row['turn_un_iso_1ch']['p_top']:.3f})" if has_1ch else ""
            add_vis(f"{tid} [true={true_ink}]: {s1}  |  {s2}", patch_vis, f"tess='{raw}' | {desc}")
        report["turn_un_live"] = un_results
        print("=== turn_un LIVE TRAPS ===", json.dumps(un_results, indent=2))

    # 2. Accent audit on unseen Bianchi Vol. II (cioè where Tesseract misread cioé)
    if (MODELS_ROOT / "accent_eu_v1" / "round2" / "net_2.pt").exists():
        m_ac, c_ac = T.load_ensemble(MODELS_ROOT / "accent_eu_v1", device="cpu")
        ac_results = []
        for pid, pth in [
            ("B2_p232", PILOT / "scans" / "B2_p232.png"),
            ("B2_p417", PILOT / "scans" / "B2_p417.png"),
        ]:
            gray, med_h, hits = find_word_ccs(pth, r"cio[eèé]", expected_len=4)
            for raw, ly0, ly1, ccs, _ in hits[:2]:
                res = score_cc(m_ac, c_ac, gray, ccs[3], med_h, ly0, ly1)
                ok = res["pred"] == "e_grave"
                ac_results.append({
                    "page": pid, "word": "cioè", "tess": raw, "true": "e_grave",
                    "pred": res["pred"], "p_top": res["p_top"], "probs": res["probs"], "correct": ok,
                })
                add_vis(f"{pid} cioe: pred={res['pred']} ({res['p_top']:.4f}) true=e_grave [{'OK' if ok else 'MISS'}]",
                        res["patch"], f"tess='{raw}' | Bianchi Vol. II unseen page")
        report["accent_eu_v1_live"] = ac_results
        print("=== accent_eu_v1 LIVE TRAPS ===", json.dumps(ac_results, indent=2))

    # 3. Foundry-adapted Cauchy oldstyle `0` vs Roman `o` on completely unseen Cauchy S1 V01 p0028!
    #    Tests all 6 oldstyle `0`s (`da, 0, 0`, `0, db, 0`, `0, 0, dc`) where BOTH dots.mocr and
    #    Qwen3-VL-8B failed 0/6, PLUS 6 Roman prose `o` negative controls from the exact same page!
    if (MODELS_ROOT / "cauchy_didot_0o_iso_v1" / "round2" / "net_2.pt").exists() and (SCRATCH / "cauchy_p0028.png").exists():
        m_c0, c_c0 = T.load_ensemble(MODELS_ROOT / "cauchy_didot_0o_iso_v1", device="cpu")
        gray = cv2.imread(str(SCRATCH / "cauchy_p0028.png"), cv2.IMREAD_GRAYSCALE)
        H, W = gray.shape
        bw = E.binarize_page(gray)
        lines = E.run_tesseract_tsv(gray, lang="eng")
        med_h = E.estimate_med_h(bw, lines)
        c0_results = []
        prose_o_done = 0
        for li, ln in enumerate(lines):
            ly0, ly1 = ln["y0"], ln["y1"]
            s_low = " ".join(w["text"] for w in ln["words"]).lower()
            # (a) Oldstyle 0s on lines L07/L08/L09 (`pour la première arête ... da, 0, 0`, `pour la seconde ...`, `pour la troisième ...`)
            if 950 <= ly0 <= 1350:
                for w in ln["words"]:
                    tok = w["text"].strip(",.;:()")
                    if tok in ("0", "o", "O"):
                        x0, x1 = max(0, w["x0"] - 4), min(W, w["x1"] + 4)
                        y0, y1 = max(0, w["y0"] - int(0.45 * med_h)), min(H, w["y1"] + int(0.35 * med_h))
                        ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h) if c["h"] >= 0.55 * med_h and c["w"] >= 0.40 * med_h]
                        if len(ccs) == 1:
                            res = score_cc(m_c0, c_c0, gray, ccs[0], med_h, ly0, ly1, iso_only=True)
                            ok = res["pred"] == "oldstyle_0"
                            c0_results.append({
                                "kind": "oldstyle_0_trap", "line": li, "tess": w["text"], "box": [ccs[0]["w"], ccs[0]["h"]],
                                "true": "oldstyle_0", "pred": res["pred"], "p_top": res["p_top"], "probs": res["probs"], "correct": ok,
                            })
                            add_vis(f"Cauchy p28 0 (L{li}): pred={res['pred']} ({res['p_top']:.4f}) [{'OK' if ok else 'MISS'}]",
                                    res["patch"], f"box={ccs[0]['w']}x{ccs[0]['h']} | {s_low[:52]}")
            # (b) Negative controls: 6 Roman prose `o`s from clean French words on the same unseen page p0028
            elif prose_o_done < 6 and ly0 < 950:
                for w in ln["words"]:
                    clean_w = re.sub(r"^[^A-Za-zÀ-ÖØ-öø-ÿ]+|[^A-Za-zÀ-ÖØ-öø-ÿ]+$", "", w["text"])
                    if len(clean_w) >= 4 and "o" in clean_w and clean_w.isalpha() and prose_o_done < 6:
                        x0, x1 = max(0, w["x0"] - 3), min(W, w["x1"] + 3)
                        y0, y1 = max(0, w["y0"] - int(0.45 * med_h)), min(H, w["y1"] + int(0.30 * med_h))
                        ccs = [c for c in E.merge_vertical_components(bw[y0:y1, x0:x1], x0, y0, med_h) if c["h"] >= 0.45 * med_h and c["w"] >= 0.14 * med_h]
                        if len(ccs) == len(clean_w):
                            for ch, cc in zip(clean_w, ccs):
                                if ch == "o" and prose_o_done < 6:
                                    res = score_cc(m_c0, c_c0, gray, cc, med_h, ly0, ly1, iso_only=True)
                                    ok = res["pred"] == "letter_o"
                                    c0_results.append({
                                        "kind": "prose_o_control", "line": li, "word": clean_w, "box": [cc["w"], cc["h"]],
                                        "true": "letter_o", "pred": res["pred"], "p_top": res["p_top"], "probs": res["probs"], "correct": ok,
                                    })
                                    add_vis(f"Cauchy p28 prose 'o' ({clean_w}): pred={res['pred']} ({res['p_top']:.4f}) [{'OK' if ok else 'MISS'}]",
                                            res["patch"], f"box={cc['w']}x{cc['h']} | negative control on unseen p28")
                                    prose_o_done += 1
                                    break
        report["cauchy_didot_0o_live"] = c0_results
        print("=== cauchy_didot_0o_iso_v1 LIVE TRAPS ===", json.dumps(c0_results, indent=2))

    if vis_rows:
        out_img = SCRATCH / "wave1_live_traps_audit.png"
        cv2.imwrite(str(out_img), np.vstack(vis_rows))
        print("Saved live audit sheet ->", out_img)
    out_json = MODELS_ROOT / "WAVE1_LIVE_TRAPS_AUDIT.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
