"""Experiment F: Complete 13-volume Cayley draft-vs-scan triage (CPU-only, 6 workers).

Maps every volume's JP2 scan archive against all available draft .tex files in
F:\\ai_transcripts_20261118\\files, computes 4-word / 3-word / unigram recall per sampled page
(stride=4 + all Claude §7 spot-check pages), and outputs per-volume TSVs + summary JSON/MD.
"""
import glob
import io
import json
import os
import re
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter

from PIL import Image

SCAN_DIR = r"C:\Users\Floris\Documents\Chat Interl Src\Cayley\Cayley_PRO_SOURCE_STAGING_20260629\01_best_source_masters"
TEX_DIR = r"F:\ai_transcripts_20261118\files"
OUT_DIR = r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\cayley_triage_all13"
TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

os.makedirs(OUT_DIR, exist_ok=True)

# Claude §7 spot-check printed pages (vol -> printed page)
SPOT_CHECKS = {
    1: 185, 2: 113, 4: 175, 5: 218, 6: 520,
    8: 411, 9: 16, 10: 581, 11: 240, 12: 348, 13: 177,
}


def strip_tex_to_words(tex: str) -> list[str]:
    if r"\begin{document}" in tex:
        tex = tex.split(r"\begin{document}", 1)[1]
    if r"\end{document}" in tex:
        tex = tex.split(r"\end{document}", 1)[0]
    # remove comments
    tex = re.sub(r"(?<!\\)%.*", " ", tex)
    # remove latex commands
    tex = re.sub(r"\\[A-Za-z]+\*?", " ", tex)
    # extract lowercase alpha words len >= 2
    return re.findall(r"[a-z]{2,}", tex.lower())


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_vol_draft_index(vol: int):
    """Build combined word/3-gram/4-gram index across ALL non-source-checked draft files for vol,
    plus separate index of source-checked files if any (for Vol 1 & 2)."""
    all_files = glob.glob(os.path.join(TEX_DIR, "*[Cc]ayley*.tex"))
    draft_files = []
    sc_files = []
    vol_pat = re.compile(rf"vol0?{vol}(?!\d)", re.I)
    for p in all_files:
        bn = os.path.basename(p)
        if not vol_pat.search(bn):
            continue
        if "source_checked" in bn.lower():
            sc_files.append(p)
        else:
            draft_files.append(p)

    # Concatenate all draft words per file and union n-grams
    g4, g3, g1 = set(), set(), set()
    file_ng4 = []
    total_chars = 0
    for p in draft_files:
        txt = open(p, encoding="utf-8", errors="replace").read()
        total_chars += len(txt)
        ws = strip_tex_to_words(txt)
        s4 = ngrams(ws, 4)
        s3 = ngrams(ws, 3)
        g4 |= s4
        g3 |= s3
        g1 |= set(ws)
        if len(s4) >= 10:
            file_ng4.append((os.path.basename(p), s4))

    return {
        "vol": vol,
        "n_draft_files": len(draft_files),
        "n_sc_files": len(sc_files),
        "total_draft_chars": total_chars,
        "g4": g4,
        "g3": g3,
        "g1": g1,
        "file_ng4": file_ng4,
    }


def list_vol_jp2_entries(vol: int) -> list[tuple[str, str, int]]:
    """Return sorted list of (zip_path, member_name, jp2_seq_num) for a Cayley volume."""
    zips = sorted(glob.glob(os.path.join(SCAN_DIR, f"cayley_source_master_vol{vol:02d}_*.zip")))
    zips = [z for z in zips if "raw_jp2" not in os.path.basename(z).lower() and "scandata" not in os.path.basename(z).lower()]
    entries = []
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".jp2"):
                    m = re.search(r"_(\d+)\.jp2$", name, re.I)
                    seq = int(m.group(1)) if m else len(entries)
                    entries.append((z, name, seq))
    entries.sort(key=lambda x: x[2])
    return entries


def ocr_jp2_worker(args):
    """Worker: extract JP2 from zip, run fast tesseract --psm 6, return OCR text + header page guess."""
    zip_path, member, seq = args
    try:
        with zipfile.ZipFile(zip_path) as zf:
            data = zf.read(member)
        im = Image.open(io.BytesIO(data)).convert("L")
        # Downscale moderately for fast CPU OCR (~1200px wide is plenty for prose triage)
        if im.width > 1400:
            scale = 1400 / im.width
            im = im.resize((1400, int(round(im.height * scale))), Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        proc = subprocess.run(
            [TESSERACT, "stdin", "stdout", "--psm", "6", "-l", "eng", "--oem", "1"],
            input=buf.getvalue(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        txt = proc.stdout.decode("utf-8", errors="replace")
        # Try to extract printed page number from first 2 lines
        head_lines = [ln.strip() for ln in txt.splitlines()[:3] if ln.strip()]
        pg_guess = None
        for ln in head_lines[:2]:
            m = re.match(r"^(\d{1,3})\b", ln) or re.search(r"\b(\d{1,3})$", ln)
            if m:
                val = int(m.group(1))
                if 1 <= val <= 700:
                    pg_guess = val
                    break
        return seq, txt, pg_guess, None
    except Exception as e:
        return seq, "", None, str(e)


def estimate_offset(results: list[tuple[int, str, int | None, str | None]]) -> int:
    """Estimate median (jp2_seq - printed_page) offset from OCR header page numbers."""
    diffs = []
    for seq, txt, pg_guess, err in results:
        if pg_guess is not None and 5 <= pg_guess <= 650:
            d = seq - pg_guess
            if 0 <= d <= 60:
                diffs.append(d)
    if not diffs:
        return 20
    # Mode / median of diffs within +-2 of mode
    c = Counter(diffs)
    best_d, _ = c.most_common(1)[0]
    return best_d


def score_ocr_text(txt: str, vol_idx: dict):
    ws = re.findall(r"[a-z]{2,}", txt.lower())
    n_words = len(ws)
    if n_words < 25:
        return {
            "n_words": n_words,
            "r4": 0.0,
            "r3": 0.0,
            "r1": 0.0,
            "tier": "FRONT_OR_SPARSE",
            "best_file": "",
        }
    s4 = ngrams(ws, 4)
    s3 = ngrams(ws, 3)
    s1 = set(ws)
    r4 = len(s4 & vol_idx["g4"]) / max(1, len(s4))
    r3 = len(s3 & vol_idx["g3"]) / max(1, len(s3))
    r1 = len(s1 & vol_idx["g1"]) / max(1, len(s1))

    best_file = ""
    best_hit = 0
    if s4:
        for fn, f4 in vol_idx["file_ng4"]:
            h = len(s4 & f4)
            if h > best_hit:
                best_hit = h
                best_file = fn

    # Calibrated thresholds against Claude §7 (complete printed English prose ~55-75% 4-gram recall under Tesseract noise)
    if r4 >= 0.42:
        tier = "GREEN_SALVAGE_DRAFT"
    elif r4 >= 0.18:
        tier = "YELLOW_PARTIAL_DRIFT"
    else:
        tier = "RED_RETRANSCRIBE_FRESH"

    return {
        "n_words": n_words,
        "r4": round(r4, 4),
        "r3": round(r3, 4),
        "r1": round(r1, 4),
        "tier": tier,
        "best_file": best_file,
    }


def main():
    t_all = time.time()
    summary = {}
    spot_report = {}

    for vol in range(1, 14):
        tv = time.time()
        entries = list_vol_jp2_entries(vol)
        vol_idx = load_vol_draft_index(vol)
        # Sample every 4th page across the whole volume
        sampled = entries[::4]
        sampled_seqs = {e[2] for e in sampled}

        # Run OCR on sampled pages using 6 CPU workers
        ocr_map = {}
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(ocr_jp2_worker, e) for e in sampled]
            for fut in as_completed(futs):
                seq, txt, pg_guess, err = fut.result()
                ocr_map[seq] = (txt, pg_guess, err)

        offset = estimate_offset([(s, ocr_map[s][0], ocr_map[s][1], ocr_map[s][2]) for s in sorted(ocr_map)])

        # Also explicitly OCR Claude §7 spot-check page if not already in sampled!
        if vol in SPOT_CHECKS:
            target_pg = SPOT_CHECKS[vol]
            target_seq = target_pg + offset
            # Find entry closest to target_seq (and +-1 just in case offset is off by 1)
            by_seq = {e[2]: e for e in entries}
            extra = [by_seq[s] for s in range(target_seq - 1, target_seq + 2) if s in by_seq and s not in ocr_map]
            for e in extra:
                seq, txt, pg_guess, err = ocr_jp2_worker(e)
                ocr_map[seq] = (txt, pg_guess, err)

        # Score every OCR'd page and write TSV
        rows = []
        tier_counts = Counter()
        r4_body = []
        for seq in sorted(ocr_map):
            txt, pg_guess, err = ocr_map[seq]
            est_pg = seq - offset
            sc = score_ocr_text(txt, vol_idx)
            # Filter out front/back matter (< page 1) for volume body stats
            is_body = (est_pg >= 1) and (sc["tier"] != "FRONT_OR_SPARSE")
            if is_body:
                tier_counts[sc["tier"]] += 1
                r4_body.append(sc["r4"])
            rows.append((vol, seq, est_pg, pg_guess if pg_guess is not None else -1, sc["n_words"], sc["r4"], sc["r3"], sc["r1"], sc["tier"], sc["best_file"]))

        tsv_p = os.path.join(OUT_DIR, f"vol{vol:02d}.tsv")
        with open(tsv_p, "w", encoding="utf-8") as f:
            f.write("vol\tjp2_seq\test_page\tocr_hdr_pg\tn_words\tr4\tr3\tr1\ttier\tbest_file\n")
            for r in rows:
                f.write("\t".join(map(str, r)) + "\n")

        # Spot check evaluation
        if vol in SPOT_CHECKS:
            tp = SPOT_CHECKS[vol]
            # Pick best matching seq near tp + offset
            cands = [r for r in rows if abs(r[2] - tp) <= 2 or r[3] == tp]
            if cands:
                # Prefer exact header match else closest est_page
                cands.sort(key=lambda r: (0 if r[3] == tp else 1, abs(r[2] - tp)))
                best_r = cands[0]
                spot_report[f"vol{vol:02d}_p{tp}"] = {
                    "jp2_seq": best_r[1], "est_page": best_r[2], "ocr_hdr_pg": best_r[3],
                    "n_words": best_r[4], "r4": best_r[5], "r3": best_r[6], "tier": best_r[8], "best_file": best_r[9],
                }

        n_body = sum(tier_counts.values())
        vol_stat = {
            "vol": vol,
            "total_jp2": len(entries),
            "sampled_n": len(rows),
            "est_offset": offset,
            "n_draft_files": vol_idx["n_draft_files"],
            "n_sc_files": vol_idx["n_sc_files"],
            "body_sampled": n_body,
            "mean_r4": round(sum(r4_body) / max(1, len(r4_body)), 4),
            "green_n": tier_counts["GREEN_SALVAGE_DRAFT"],
            "yellow_n": tier_counts["YELLOW_PARTIAL_DRIFT"],
            "red_n": tier_counts["RED_RETRANSCRIBE_FRESH"],
            "green_pct": round(100 * tier_counts["GREEN_SALVAGE_DRAFT"] / max(1, n_body), 1),
            "yellow_pct": round(100 * tier_counts["YELLOW_PARTIAL_DRIFT"] / max(1, n_body), 1),
            "red_pct": round(100 * tier_counts["RED_RETRANSCRIBE_FRESH"] / max(1, n_body), 1),
            "elapsed_sec": round(time.time() - tv, 1),
        }
        summary[f"vol{vol:02d}"] = vol_stat
        print(
            f"Vol {vol:02d}: jp2={len(entries):3d} off={offset:2d} body={n_body:3d} | "
            f"mean_r4={vol_stat['mean_r4']*100:4.1f}% | "
            f"GREEN={vol_stat['green_pct']:4.1f}% YELLOW={vol_stat['yellow_pct']:4.1f}% RED={vol_stat['red_pct']:4.1f}% | {vol_stat['elapsed_sec']}s",
            flush=True,
        )

    tot_body = sum(v["body_sampled"] for v in summary.values())
    tot_g = sum(v["green_n"] for v in summary.values())
    tot_y = sum(v["yellow_n"] for v in summary.values())
    tot_r = sum(v["red_n"] for v in summary.values())

    out = {
        "elapsed_sec": round(time.time() - t_all, 1),
        "totals": {
            "total_jp2_pages": sum(v["total_jp2"] for v in summary.values()),
            "body_sampled": tot_body,
            "green_n": tot_g, "green_pct": round(100 * tot_g / max(1, tot_body), 1),
            "yellow_n": tot_y, "yellow_pct": round(100 * tot_y / max(1, tot_body), 1),
            "red_n": tot_r, "red_pct": round(100 * tot_r / max(1, tot_body), 1),
        },
        "volumes": summary,
        "spot_checks": spot_report,
    }
    json.dump(out, open(os.path.join(OUT_DIR, "SUMMARY_ALL13.json"), "w", encoding="utf-8"), indent=2)
    print(f"\nALL 13 VOLS DONE in {out['elapsed_sec']}s -> GREEN={out['totals']['green_pct']}% YELLOW={out['totals']['yellow_pct']}% RED={out['totals']['red_pct']}%", flush=True)


if __name__ == "__main__":
    main()
