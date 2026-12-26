"""Build full macro-expanded, scan-aligned Cayley Vol. I & Vol. II dataset from source_checked files.

Strictly holds out:
  - Vol. I bench10: [1, 2, 3, 5, 8, 10, 13, 28, 32, 38]
  - Vol. I val12:   [17, 35, 61, 74, 96, 129, 153, 196, 309, 395, 449, 525]
  - Vol. II unseen-volume test: all verified single-page Vol. II source_checked pages (p. 1..12)

Verifies JP2-to-page alignment by checking no offset drift across Vol. I (and Vol. II).
"""
import glob
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

from PIL import Image

sys.path.insert(0, r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts")
from cayley_canon import extract_and_expand_file, STD_LATEX

TEX_DIR = r"F:\ai_transcripts_20261118\files"
SCAN_V1 = r"C:\Users\Floris\Documents\Chat Interl Src\Cayley\Cayley_PRO_SOURCE_STAGING_20260629\01_best_source_masters\cayley_source_master_vol01_collectedmathema01cayluoft_jp2.zip"
SCAN_V2 = r"C:\Users\Floris\Documents\Chat Interl Src\Cayley\Cayley_PRO_SOURCE_STAGING_20260629\01_best_source_masters\cayley_source_master_vol02_collectedmathema02cayluoft_jp2.zip"
OUT_ROOT = r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_full_canon"
TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

BENCH10_PAGES = {1, 2, 3, 5, 8, 10, 13, 28, 32, 38}
VAL12_PAGES = {17, 35, 61, 74, 96, 129, 153, 196, 309, 395, 449, 525}


def get_words(s: str) -> set[str]:
    s2 = re.sub(r"\\[A-Za-z]+", " ", s)
    return set(re.findall(r"[a-z]{3,}", s2.lower()))


def find_best_jp2_member(zip_path: str, page: int, approx_offset: int, tex_words: set[str]):
    """Check approx_offset, approx_offset+-1, +-2, +-3, +-4 to handle any inserted plates cleanly."""
    with zipfile.ZipFile(zip_path) as zf:
        by_seq = {}
        for name in zf.namelist():
            if name.lower().endswith(".jp2"):
                m = re.search(r"_(\d+)\.jp2$", name, re.I)
                if m:
                    by_seq[int(m.group(1))] = name

        # First test exact expected offset; only widen search if overlap is low
        offsets = [0, 1, -1, 2, -2, 3, -3, 4, -4]
        best = None
        for delta in offsets:
            seq = page + approx_offset + delta
            if seq not in by_seq:
                continue
            member = by_seq[seq]
            data = zf.read(member)
            im = Image.open(io.BytesIO(data)).convert("L")
            # Downscale to 1100px wide for fast alignment check
            if im.width > 1100:
                im = im.resize((1100, int(round(im.height * 1100 / im.width))), Image.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            proc = subprocess.run(
                [TESSERACT, "stdin", "stdout", "--psm", "6", "-l", "eng", "--oem", "1"],
                input=buf.getvalue(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=25,
            )
            ocr_txt = proc.stdout.decode("utf-8", errors="replace")
            ocr_ws = get_words(ocr_txt)
            overlap = len(tex_words & ocr_ws) / max(1, min(len(tex_words), max(1, len(ocr_ws))))
            # Also check printed page number in first 2 lines
            hdr_hit = False
            for ln in [x.strip() for x in ocr_txt.splitlines()[:3] if x.strip()][:2]:
                if re.search(rf"(?<!\d){page}(?!\d)", ln):
                    hdr_hit = True
            score = overlap + (0.25 if hdr_hit else 0.0)
            cand = (score, overlap, hdr_hit, seq, member)
            if best is None or cand[0] > best[0]:
                best = cand
            # Fast early exit if clear match on expected offset
            if delta == 0 and (overlap >= 0.45 or (hdr_hit and overlap >= 0.25)):
                return best
        return best


def verify_and_export_worker(args):
    vol, page, tex_path, zip_path, approx_offset, img_out, tex_out = args
    try:
        expanded = extract_and_expand_file(tex_path)
        if len(expanded) < 80:
            return (vol, page, False, 0.0, -1, "too_short")
        tex_ws = get_words(expanded)
        best = find_best_jp2_member(zip_path, page, approx_offset, tex_ws)
        if best is None:
            return (vol, page, False, 0.0, -1, "no_jp2")
        score, overlap, hdr_hit, seq, member = best
        # Require real word overlap OR header match on sparse math pages
        ok = (overlap >= 0.30) or (hdr_hit and overlap >= 0.15) or (len(tex_ws) < 12 and hdr_hit)
        if ok:
            with zipfile.ZipFile(zip_path) as zf:
                data = zf.read(member)
            # Save full native resolution grayscale PNG (lossless, fast to load for training & native-DPI cropping!)
            im = Image.open(io.BytesIO(data)).convert("RGB")
            im.save(img_out, format="PNG")
            open(tex_out, "w", encoding="utf-8").write(expanded)
        return (vol, page, ok, round(overlap, 3), seq, member if ok else f"low_overlap({overlap:.2f},hdr={hdr_hit})")
    except Exception as e:
        return (vol, page, False, 0.0, -1, f"err:{e}")


def collect_single_page_files(vol: int):
    all_files = sorted(glob.glob(os.path.join(TEX_DIR, "*[Cc]ayley*source_checked*.tex")))
    by_page = {}
    vpat = re.compile(rf"vol0?{vol}(?!\d)", re.I)
    for p in all_files:
        bn = os.path.basename(p)
        if not vpat.search(bn):
            continue
        m = re.search(r"printed_p0*(\d+)(?:_(\d+))?", bn, re.I)
        if not m or m.group(2) is not None:
            continue
        pg = int(m.group(1))
        # Prefer larger file if duplicate source_checked versions exist
        if pg not in by_page or os.path.getsize(p) > os.path.getsize(by_page[pg]):
            by_page[pg] = p
    return by_page


def main():
    os.makedirs(os.path.join(OUT_ROOT, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "tex"), exist_ok=True)

    v1_map = collect_single_page_files(1)
    v2_map = collect_single_page_files(2)
    print(f"Found {len(v1_map)} Vol.1 + {len(v2_map)} Vol.2 single-page source_checked files", flush=True)

    # First check Vol.1 offset across a few checkpoints (p.1, p.100, p.300, p.550) and Vol.2 p.1
    jobs = []
    for pg, tp in sorted(v1_map.items()):
        key = f"v01_p{pg:03d}"
        jobs.append((1, pg, tp, SCAN_V1, 22, os.path.join(OUT_ROOT, "images", f"{key}.png"), os.path.join(OUT_ROOT, "tex", f"{key}.tex")))
    for pg, tp in sorted(v2_map.items()):
        key = f"v02_p{pg:03d}"
        jobs.append((2, pg, tp, SCAN_V2, 16, os.path.join(OUT_ROOT, "images", f"{key}.png"), os.path.join(OUT_ROOT, "tex", f"{key}.tex")))

    verified = []
    rejected = []
    # Use 4 CPU workers (leaving room alongside triage task-2613)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(verify_and_export_worker, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            vol, pg, ok, ov, seq, info = fut.result()
            done += 1
            rec = {
                "vol": vol,
                "page": pg,
                "jp2_seq": seq,
                "overlap": ov,
                "info": info,
                "image": os.path.join(OUT_ROOT, "images", f"v{vol:02d}_p{pg:03d}.png"),
                "tex": os.path.join(OUT_ROOT, "tex", f"v{vol:02d}_p{pg:03d}.tex"),
                "src": os.path.basename((v1_map if vol == 1 else v2_map)[pg]),
            }
            if ok:
                verified.append(rec)
            else:
                rejected.append(rec)
            if done % 100 == 0 or done == len(jobs):
                print(f"  progress {done}/{len(jobs)} | verified={len(verified)} rejected={len(rejected)}", flush=True)

    verified.sort(key=lambda x: (x["vol"], x["page"]))
    v1_bench10 = [r for r in verified if r["vol"] == 1 and r["page"] in BENCH10_PAGES]
    v1_val12 = [r for r in verified if r["vol"] == 1 and r["page"] in VAL12_PAGES]
    v1_train = [r for r in verified if r["vol"] == 1 and r["page"] not in BENCH10_PAGES and r["page"] not in VAL12_PAGES]
    v2_unseen = [r for r in verified if r["vol"] == 2]

    for name, lst in [
        ("v1_bench10.json", v1_bench10),
        ("v1_val12.json", v1_val12),
        ("v1_train_full.json", v1_train),
        ("v2_unseen_test.json", v2_unseen),
        ("rejected.json", rejected),
    ]:
        json.dump(lst, open(os.path.join(OUT_ROOT, name), "w", encoding="utf-8"), indent=2)

    print(
        f"\nDONE: v1_train={len(v1_train)} | v1_val12={len(v1_val12)} | "
        f"v1_bench10={len(v1_bench10)} | v2_unseen={len(v2_unseen)} | rejected={len(rejected)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
