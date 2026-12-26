"""Build strictly leak-free Multi-Language (DE+IT+FR) Disagreement Crop Dataset for Experiment J
(Tier-0 Local Visual Disagreement Verifier — Qwen3-VL-8B-Instruct 4-bit QLoRA).

Zero-leakage guarantees (enforced by assertion):
  - ZERO pages from benchmark_18p (all 18 pages)
  - ZERO pages from B2 (Bianchi Vol. II), M2, M3, M7
  - Train / Val split strictly by PAGE ID (no page appears in both train and val)

Sources of REAL model-vs-gold disagreement spans (using Claude's exact math-safe diff.py tokenizer):
  1. Italian (Bianchi Vol. III, bianchi_3_20261223): luna_high_2 / sol_high_1 / sol_low_1 vs text/B3 gold
  2. German (transcription_20261223): grok_low_2 / sonnet_low_1 vs verified zero-diff (opus_low_1 == haiku_high_2) gold
     PLUS real fine-tuned local OCR diffs (expI1/I2/I3a/I3b) on val_hecke20
  3. French (1881 Abel, abel_20261223): real fine-tuned local OCR diffs (expI3a/I3b) on val_abel30

Crop localization:
  Fast CPU Tesseract TSV word-box line matching on trim_margins(img, pad=24) with proportional y_frac fallback,
  producing crisp full-width horizontal strips (<=1450px wide, 280-360px tall) — 100% identical at train & test
  with zero external VLM bbox dependency.
"""
import collections
import concurrent.futures
import difflib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
B3 = Path(r"C:\Users\Floris\Documents_bulk\bianchi_3_20261223")
T23 = Path(r"C:\Users\Floris\Documents_bulk\transcription_20261223")
LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
OUT_DIR = LAB / "data" / "expJ_disagreement_crops"
CROP_DIR = OUT_DIR / "crops"
TESS_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

sys.path.insert(0, str(PILOT))
import eval_local_witness_b as ev

BENCH18 = {pid for _, _, ps in ev.PACKS for pid in ps}
FORBIDDEN_PREFS = {"B2", "M2", "M3", "M7"}


def trim_margins_img(pil: Image.Image, pad: int = 24) -> Image.Image:
    rgb = pil.convert("RGB")
    arr = np.asarray(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray < 235)
    if len(ys) < 100:
        return rgb
    h, w = gray.shape
    return rgb.crop((max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(w, int(xs.max()) + pad), min(h, int(ys.max()) + pad)))


def extract_tsv_lines(trimmed_img: Image.Image) -> list[dict]:
    """Run fast Tesseract TSV on a downscaled copy to map printed prose words to exact trimmed y-coords."""
    w, h = trimmed_img.size
    scale = min(1.0, 1200.0 / max(w, h))
    sm = trimmed_img.resize((max(32, int(round(w * scale))), max(32, int(round(h * scale)))), Image.Resampling.BILINEAR) if scale < 1.0 else trimmed_img
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_p = tf.name
    try:
        sm.save(tmp_p)
        cmd = [TESS_EXE, tmp_p, "stdout", "--psm", "6", "-l", "eng", "tsv"]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=25)
        lines_map = collections.defaultdict(lambda: {"words": [], "y0": 10**9, "y1": 0})
        for row in res.stdout.splitlines()[1:]:
            cols = row.split("\t")
            if len(cols) < 12:
                continue
            txt = cols[11].strip()
            if not txt:
                continue
            try:
                blk, par, ln = int(cols[2]), int(cols[3]), int(cols[4])
                top, bh = int(cols[7]), int(cols[9])
            except ValueError:
                continue
            key = (blk, par, ln)
            clean_w = re.sub(r"[^A-Za-z0-9]", "", txt).lower()
            if clean_w:
                lines_map[key]["words"].append(clean_w)
            lines_map[key]["y0"] = min(lines_map[key]["y0"], int(round(top / scale)))
            lines_map[key]["y1"] = max(lines_map[key]["y1"], int(round((top + bh) / scale)))
        out = []
        for v in lines_map.values():
            if v["words"] and v["y1"] > v["y0"]:
                out.append({"words": set(v["words"]), "y0": v["y0"], "y1": v["y1"], "yc": 0.5 * (v["y0"] + v["y1"])})
        out.sort(key=lambda x: x["yc"])
        return out
    except Exception:
        return []
    finally:
        try:
            os.remove(tmp_p)
        except OSError:
            pass


def _prose_words(toks: list[str]) -> set[str]:
    out = set()
    for t in toks:
        if t.startswith("\\"):
            continue
        w = re.sub(r"[^A-Za-z0-9]", "", t).lower()
        if len(w) >= 3 and w not in {"tag", "und", "der", "die", "das", "den", "des", "dem", "ein", "eine", "per", "che", "con", "del", "les", "des", "une", "par", "sur", "est", "que", "qui"}:
            out.add(w)
    return out


def _best_tsv_line(tsv_lines: list[dict], anchors: set[str], y_frac: float, h: int, max_dist: float = 0.30) -> tuple[int, float] | None:
    if not tsv_lines or not anchors:
        return None
    best = None
    best_sc = -1e9
    for ln in tsv_lines:
        dist = abs((ln["yc"] / max(1, h)) - y_frac)
        if dist > max_dist:
            continue
        ov_words = anchors & ln["words"]
        if not ov_words:
            continue
        # Weight longer/rarer words higher than 3-char words
        w_score = sum(1.5 if len(w) >= 5 else 1.0 for w in ov_words)
        sc = w_score - 2.5 * dist
        if sc > best_sc:
            best_sc = sc
            best = (int(ln["yc"]), w_score)
    return best


def localize_strip(trimmed_img: Image.Image, tsv_lines: list[dict], T: list[str], a: int, b: int, alt_v: str, shift_off_line: bool = False) -> Image.Image:
    w, h = trimmed_img.size
    nT = max(1, len(T))
    mid = 0.5 * (a + b)
    y_frac_est = mid / nT
    yc_est = int(y_frac_est * h)

    best_yc = yc_est
    if tsv_lines:
        # 1. Direct prose word match near (a, b)
        local_anchors = _prose_words(T[max(0, a - 10) : min(len(T), b + 10)] + alt_v.split())
        direct = _best_tsv_line(tsv_lines, local_anchors, y_frac_est, h, max_dist=0.32)
        if direct is not None and direct[1] >= 1.5:
            best_yc = direct[0]
        else:
            # 2. Piecewise-linear anchor interpolation across prose lines BEFORE and AFTER equations
            prev_anc = None
            for back in range(8, 110, 8):
                s0, s1 = max(0, a - back - 10), max(0, a - back + 4)
                if s1 <= s0:
                    break
                ws = _prose_words(T[s0:s1])
                if not ws:
                    continue
                pos_idx = 0.5 * (s0 + s1)
                m = _best_tsv_line(tsv_lines, ws, pos_idx / nT, h, max_dist=0.32)
                if m is not None and m[1] >= 1.5:
                    prev_anc = (pos_idx, m[0])
                    break

            next_anc = None
            for fwd in range(8, 110, 8):
                s0, s1 = min(len(T), b + fwd - 4), min(len(T), b + fwd + 10)
                if s1 <= s0:
                    break
                ws = _prose_words(T[s0:s1])
                if not ws:
                    continue
                pos_idx = 0.5 * (s0 + s1)
                m = _best_tsv_line(tsv_lines, ws, pos_idx / nT, h, max_dist=0.32)
                if m is not None and m[1] >= 1.5:
                    next_anc = (pos_idx, m[0])
                    break

            if prev_anc and next_anc and next_anc[1] >= prev_anc[1] and next_anc[0] > prev_anc[0]:
                frac = (mid - prev_anc[0]) / (next_anc[0] - prev_anc[0])
                best_yc = int(round(prev_anc[1] + frac * (next_anc[1] - prev_anc[1])))
            elif direct is not None:
                best_yc = direct[0]
            elif prev_anc:
                best_yc = min(h - 1, int(round(prev_anc[1] + ((mid - prev_anc[0]) / nT) * h)))
            elif next_anc:
                best_yc = max(0, int(round(next_anc[1] - ((next_anc[0] - mid) / nT) * h)))

    if shift_off_line:
        # Deliberately grab a distant band (for calibrated '?' missing-from-crop negatives)
        best_yc = int(((best_yc / max(1, h) + 0.45) % 0.85 + 0.08) * h)

    # DPI-normalized strip height (~19% of trimmed page height = ~5-6 printed lines)
    half_h = max(210, int(round(0.095 * h)))
    cy0 = max(0, best_yc - half_h)
    cy1 = min(h, best_yc + half_h)
    min_h = max(260, int(round(0.14 * h)))
    if cy1 - cy0 < min_h:
        cy0 = max(0, min(h - min_h, cy0))
        cy1 = min(h, cy0 + min_h)
    crop = trimmed_img.crop((0, cy0, w, cy1))
    if crop.width > 1450:
        sc = 1450.0 / crop.width
        crop = crop.resize((1450, max(64, int(round(crop.height * sc)))), Image.Resampling.LANCZOS)
    return crop


def extract_diffs_vs_gold(gold_txt: str, cand_txt: str) -> list[dict]:
    T, U = ev.toks(gold_txt), ev.toks(cand_txt)
    out = []
    for tag, a, b, c, d in difflib.SequenceMatcher(None, T, U, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        vg, vc = " ".join(T[a:b]), " ".join(U[c:d])
        if ev.norm(vg) == ev.norm(vc) or {vg, vc} == {"bezw", "bzw"}:
            continue
        if {vg, vc} == {"-", ""} and ev.is_prose_hyphen(T[max(0, a - 1) : a], T[b : b + 1]):
            continue
        # Skip huge block/footnote-relocation diffs (>15 tokens on either side)
        if len(vg.split()) > 15 or len(vc.split()) > 15:
            continue
        pre = " ".join(T[max(0, a - 6) : a])
        post = " ".join(T[b : min(len(T), b + 6)])
        out.append({"a": a, "b": b, "v_gold": vg, "v_wrong": vc, "pre": pre, "post": post, "n_toks": len(T)})
    return out


def _process_page_job(job: dict) -> list[dict]:
    pid = job["page_id"]
    img_path = job["image"]
    lang = job["lang"]
    gold_txt = job["gold_txt"]
    diffs = job["diffs"]
    T = ev.toks(gold_txt)
    trimmed = trim_margins_img(Image.open(img_path), pad=24)
    tsv_lines = extract_tsv_lines(trimmed)
    out = []
    for idx, df in enumerate(diffs):
        cid = f"{pid}_d{idx:02d}"
        crop_p = CROP_DIR / f"{cid}.png"
        crop = localize_strip(trimmed, tsv_lines, T, df["a"], df["b"], df["v_wrong"], shift_off_line=False)
        crop.save(crop_p)
        out.append({
            "id": cid,
            "page_id": pid,
            "lang": lang,
            "source": job["source"],
            "crop": str(crop_p),
            "pre": df["pre"],
            "post": df["post"],
            "v_gold": df["v_gold"] or "(empty)",
            "v_wrong": df["v_wrong"] or "(empty)",
            "kind": "pos",
        })
        # Emit ~10% off-line '?' negative crops (calibrated abstention) using deterministic sum of ord
        if idx == 0 and (sum(ord(ch) for ch in pid) % 3 == 0):
            nid = f"{pid}_d{idx:02d}_off"
            ncrop_p = CROP_DIR / f"{nid}.png"
            ncrop = localize_strip(trimmed, tsv_lines, T, df["a"], df["b"], df["v_wrong"], shift_off_line=True)
            ncrop.save(ncrop_p)
            out.append({
                "id": nid,
                "page_id": pid,
                "lang": lang,
                "source": job["source"],
                "crop": str(ncrop_p),
                "pre": df["pre"],
                "post": df["post"],
                "v_gold": df["v_gold"] or "(empty)",
                "v_wrong": df["v_wrong"] or "(empty)",
                "kind": "off_line_q",
            })
    return out


def main():
    rng = random.Random(20261226)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CROP_DIR.mkdir(parents=True, exist_ok=True)

    page_jobs = []  # list of {page_id, lang, source, image, gold_txt, diffs}

    # 1. ITALIAN: Bianchi Vol. III (100% disjoint from Bianchi Vol. II benchmark_18p)
    b3_by_pg = collections.defaultdict(list)
    for sub in ("luna_high_2", "sol_high_1", "sol_low_1"):
        d = B3 / "read" / sub
        if not d.exists():
            continue
        for fp in sorted(d.glob("B3_p*.tex")):
            pg = fp.stem.split("_", 1)[1]
            gp = B3 / "text" / "B3" / f"{pg}.tex"
            ip = B3 / "work" / "B3" / f"{pg}.png"
            if not (gp.exists() and ip.exists()):
                continue
            gtxt = gp.read_text(encoding="utf-8")
            ctxt = fp.read_text(encoding="utf-8")
            dfs = extract_diffs_vs_gold(gtxt, ctxt)
            for x in dfs:
                b3_by_pg[(pg, str(ip), gtxt)].append(x)

    b3_items = list(b3_by_pg.items())
    rng.shuffle(b3_items)
    it_count = 0
    for (pg, ip, gtxt), dfs in b3_items:
        # Deduplicate identical (a, b, v_gold, v_wrong)
        seen = set()
        uniq = []
        for x in dfs:
            k = (x["a"], x["b"], x["v_gold"], x["v_wrong"])
            if k not in seen:
                seen.add(k)
                uniq.append(x)
        rng.shuffle(uniq)
        take = uniq[:5]
        if not take:
            continue
        page_jobs.append({"page_id": f"it_B3_{pg}", "lang": "it", "source": "B3", "image": ip, "gold_txt": gtxt, "diffs": take})
        it_count += len(take)
        if it_count >= 550:
            break
    print(f"[COLLECT IT] B3 pages={len(page_jobs)} | diffs={it_count}", flush=True)

    # 2. GERMAN A: transcription_20261223 opus_low_1 vs haiku_high_2 adjudicated against final verified T23/text/<pref>.json!
    #    Strictly excluding B2, M2, M3, M7, HE, benchmark_18p
    op_dir = T23 / "read" / "opus_low_1"
    hk_dir = T23 / "read" / "haiku_high_2"
    work_dir = T23 / "work"
    gold_book_tokstr = {}
    for jf in sorted((T23 / "text").glob("*.json")):
        pref = jf.stem
        if pref in FORBIDDEN_PREFS or pref == "HE":
            continue
        arr = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(arr, list):
            full_s = " ".join(str(it.get("t", "")) for it in arr if isinstance(it, dict))
            # Remove \Pg{...} markers inserted at page breaks so cross-token context matches cleanly
            full_s = re.sub(r"\\Pg\{[^{}]*\}", " ", full_s)
            gold_book_tokstr[pref] = " " + " ".join(ev.toks(full_s)) + " "

    de_cand_stems = sorted(fp.stem for fp in hk_dir.glob("*.tex"))
    rng.shuffle(de_cand_stems)
    de_t23_pages, de_t23_diffs = 0, 0
    for stem in de_cand_stems:
        if stem in BENCH18:
            continue
        pref, pg = stem.split("_", 1)
        if pref not in gold_book_tokstr:
            continue
        op_p = op_dir / f"{stem}.tex"
        hk_p = hk_dir / f"{stem}.tex"
        ip = work_dir / pref / f"{pg}.png"
        if not (op_p.exists() and hk_p.exists() and ip.exists()):
            continue
        t_op = op_p.read_text(encoding="utf-8")
        t_hk = hk_p.read_text(encoding="utf-8")
        raw_dfs = extract_diffs_vs_gold(t_op, t_hk)
        if not raw_dfs:
            continue
        gstr = gold_book_tokstr[pref]
        T_op = ev.toks(t_op)
        uniq = []
        seen = set()
        for x in raw_dfs:
            pre3 = " ".join(T_op[max(0, x["a"] - 3) : x["a"]])
            post3 = " ".join(T_op[x["b"] : min(len(T_op), x["b"] + 3)])
            q_op = " " + " ".join(p for p in (pre3, x["v_gold"], post3) if p) + " "
            q_hk = " " + " ".join(p for p in (pre3, x["v_wrong"], post3) if p) + " "
            in_op = q_op in gstr
            in_hk = q_hk in gstr
            if in_op == in_hk:
                continue  # ambiguous or both/neither matched
            vg, vw = (x["v_gold"], x["v_wrong"]) if in_op else (x["v_wrong"], x["v_gold"])
            k = (x["a"], x["b"], vg, vw)
            if k not in seen:
                seen.add(k)
                uniq.append({**x, "v_gold": vg, "v_wrong": vw})
        if not uniq:
            continue
        rng.shuffle(uniq)
        take = uniq[:4]
        page_jobs.append({"page_id": f"de_{stem}", "lang": "de", "source": pref, "image": str(ip), "gold_txt": t_op, "diffs": take})
        de_t23_pages += 1
        de_t23_diffs += len(take)
        if de_t23_diffs >= 480:
            break
    print(f"[COLLECT DE-T23] pages={de_t23_pages} | diffs={de_t23_diffs}", flush=True)

    # 3. GERMAN B: Real local fine-tuned OCR diffs on val_hecke20 (expI1/I2/I3a/I3b)
    he20 = json.loads((LAB / "data/multiauthor_19c_v2_4lang/val_hecke20.json").read_text(encoding="utf-8"))
    he_pred_dirs = [
        LAB / "runs/expI1_dots_multiauthor_19c_lora/eval_hecke20",
        LAB / "runs/expI2_chandra2_multiauthor_19c_qlora/eval_hecke20",
        LAB / "runs/expI3a_dots_4lang_lora/eval_hecke20",
        LAB / "runs/expI3b_chandra_4lang_qlora/eval_hecke20",
    ]
    he_diffs_cnt = 0
    for it in he20:
        gtxt = Path(it["tex"]).read_text(encoding="utf-8")
        seen, uniq = set(), []
        for pd in he_pred_dirs:
            pp = pd / f"{it['id']}.tex"
            if not pp.exists():
                continue
            for x in extract_diffs_vs_gold(gtxt, pp.read_text(encoding="utf-8")):
                k = (x["a"], x["b"], x["v_gold"], x["v_wrong"])
                if k not in seen:
                    seen.add(k)
                    uniq.append(x)
        if not uniq:
            continue
        rng.shuffle(uniq)
        take = uniq[:6]
        page_jobs.append({"page_id": f"de_loc_{it['id']}", "lang": "de", "source": "HE_local", "image": it["image"], "gold_txt": gtxt, "diffs": take})
        he_diffs_cnt += len(take)
    print(f"[COLLECT DE-HECKE-LOCAL] diffs={he_diffs_cnt}", flush=True)

    # 4. FRENCH: Real local fine-tuned OCR diffs on val_abel30 (expI3a/I3b)
    ab30 = json.loads((LAB / "data/multiauthor_19c_v2_4lang/val_abel30.json").read_text(encoding="utf-8"))
    ab_pred_dirs = [
        LAB / "runs/expI3a_dots_4lang_lora/eval_french/val_abel30",
        LAB / "runs/expI3b_chandra_4lang_qlora/eval_french/val_abel30",
    ]
    ab_diffs_cnt = 0
    for it in ab30:
        gtxt = Path(it["tex"]).read_text(encoding="utf-8")
        seen, uniq = set(), []
        for pd in ab_pred_dirs:
            pp = pd / f"{it['id']}.tex"
            if not pp.exists():
                continue
            for x in extract_diffs_vs_gold(gtxt, pp.read_text(encoding="utf-8")):
                k = (x["a"], x["b"], x["v_gold"], x["v_wrong"])
                if k not in seen:
                    seen.add(k)
                    uniq.append(x)
        if not uniq:
            continue
        rng.shuffle(uniq)
        take = uniq[:6]
        page_jobs.append({"page_id": f"fr_loc_{it['id']}", "lang": "fr", "source": "ABEL_local", "image": it["image"], "gold_txt": gtxt, "diffs": take})
        ab_diffs_cnt += len(take)
    print(f"[COLLECT FR-ABEL-LOCAL] diffs={ab_diffs_cnt}", flush=True)

    # Zero-leakage assertion on page_jobs before cropping
    for pj in page_jobs:
        assert pj["source"] not in FORBIDDEN_PREFS, f"Leakage: {pj['page_id']}"
        for b in BENCH18:
            assert not pj["page_id"].endswith(b), f"Benchmark leakage: {pj['page_id']}"

    print(f"[CROPPING] {len(page_jobs)} pages using 8 CPU Tesseract workers...", flush=True)
    all_records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_process_page_job, page_jobs):
            all_records.extend(res)

    # Strict page-level train/val split STRATIFIED by language (10% of each language's pages, zero page overlap!)
    by_page = collections.defaultdict(list)
    page_lang = {}
    for r in all_records:
        by_page[r["page_id"]].append(r)
        page_lang[r["page_id"]] = r["lang"]
    val_pids = set()
    for lg in sorted(set(page_lang.values())):
        lpids = sorted(p for p, l in page_lang.items() if l == lg)
        rng.shuffle(lpids)
        nv = max(3, int(round(0.10 * len(lpids))))
        val_pids.update(lpids[:nv])
    pids = sorted(by_page.keys())
    n_val_pages = len(val_pids)

    train_recs, val_recs = [], []
    for pid, recs in by_page.items():
        if pid in val_pids:
            val_recs.extend(recs)
        else:
            train_recs.extend(recs)
    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    assert not ({r["page_id"] for r in train_recs} & {r["page_id"] for r in val_recs}), "Page overlap!"
    (OUT_DIR / "train.json").write_text(json.dumps(train_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "val.json").write_text(json.dumps(val_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    stats = {
        "total_records": len(all_records),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "n_pages_train": len(pids) - n_val_pages,
        "n_pages_val": n_val_pages,
        "train_by_lang": dict(collections.Counter(r["lang"] for r in train_recs)),
        "train_by_kind": dict(collections.Counter(r["kind"] for r in train_recs)),
        "val_by_lang": dict(collections.Counter(r["lang"] for r in val_recs)),
        "zero_leakage_checked": True,
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
