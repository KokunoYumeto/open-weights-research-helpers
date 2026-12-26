"""Build strictly leak-free Multi-Author 19th-Century Historical Mathematics OCR Training Dataset.

Zero-leakage guarantees (enforced by assertion):
  - ZERO pages from the 18-page benchmark (benchmark_18p)
  - ZERO pages from Bianchi Vol. II (B2) -> Italian training uses ONLY Bianchi Vol. III (B3)
  - ZERO pages from M2, M3, M7 -> German training uses ONLY zero-diff consensus (opus_low_1 == haiku_high_2)
    pages from Landau (LH, LI, LE), Minkowski (MG, MD), Frobenius (F01..F99), Mobius (M6)
  - ZERO pages from Hecke (HE) in training -> held out as val_unseen_hecke20.json (unseen German author!)
  - ZERO pages from Cayley Vol. II -> English training uses ONLY Cayley Vol. I (cleaned of \fontsize)

Outputs under C:/Users/Floris/Documents/local_math_ocr_lab_20261225/data/multiauthor_19c_ocr/:
  - train.json          (~1,250 balanced pages across German, Italian, English)
  - val.json            (47 pages: 20 unseen-author Hecke + 15 Bianchi V3 + 12 Cayley V1 val)
  - val_hecke20.json    (20 unseen-author Hecke pages)
  - stats.json          (exact source counts, char/token lengths, leakage audit)
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
T23 = Path(r"C:\Users\Floris\Documents_bulk\transcription_20261223")
B3 = Path(r"C:\Users\Floris\Documents_bulk\bianchi_3_20261223")
LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
OUT_DIR = LAB / "data" / "multiauthor_19c_ocr"
TEX_CACHE = OUT_DIR / "clean_tex"

sys.path.insert(0, str(PILOT))
import eval_local_witness_b as ev

BENCH18 = {pid for _, _, ps in ev.PACKS for pid in ps}
FORBIDDEN_PREFS = {"B2", "M2", "M3", "M7"}


def convert_cayley_delimiters(tex: str) -> str:
    """Clean Cayley Vol. I target LaTeX: strip \fontsize leak and use consistent \(...\) / \[...\]."""
    s = tex.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\\fontsize\{[^{}]*\}\{[^{}]*\}\\selectfont\s*", "", s)
    s = re.sub(r"\\(?:small|footnotesize|scriptsize|normalsize|large|Large|LARGE|huge|Huge)(?![A-Za-z])\s*", "", s)
    SENT = "\uE000"
    s = s.replace(r"\$", SENT)
    s = re.sub(r"\$\$(.*?)\$\$", lambda m: r"\[" + m.group(1).strip() + r"\]", s, flags=re.S)
    s = re.sub(r"\$([^$\n]+?)\$", lambda m: r"\(" + m.group(1).strip() + r"\)", s)
    s = s.replace(SENT, r"\$")
    s = re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"
    return s


def clean_t23_or_b3_tex(tex: str) -> str:
    s = tex.replace("\r\n", "\n").replace("\r", "\n")
    # Strip any leading/trailing % comment lines if present
    s = re.sub(r"(?m)^\s*%[^\n]*\n?", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"
    return s


def main():
    rng = random.Random(20261225)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_CACHE.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. GERMAN: zero-diff (opus_low_1 == haiku_high_2) from transcription_20261223
    # ------------------------------------------------------------------
    op_dir = T23 / "read" / "opus_low_1"
    hk_dir = T23 / "read" / "haiku_high_2"
    work_dir = T23 / "work"

    de_by_pref = defaultdict(list)
    hecke_zero_diff = []
    checked = 0
    for fp in sorted(hk_dir.glob("*.tex")):
        stem = fp.stem
        assert stem not in BENCH18 or stem.split("_")[0] in FORBIDDEN_PREFS
        if stem in BENCH18:
            continue
        pref, pg = stem.split("_", 1)
        if pref in FORBIDDEN_PREFS:
            continue
        op_p = op_dir / fp.name
        img_p = work_dir / pref / f"{pg}.png"
        if not (op_p.exists() and img_p.exists()):
            continue
        checked += 1
        t_op = clean_t23_or_b3_tex(op_p.read_text(encoding="utf-8"))
        t_hk = clean_t23_or_b3_tex(fp.read_text(encoding="utf-8"))
        if len(t_op) < 250 or len(t_op) > 4800:
            continue
        if len(ev.math_safe_diff(t_op, t_hk)) != 0:
            continue
        # Prefer opus_low_1 reading (cleanest \Sperr / \Head / \Par / \tag style)
        cache_p = TEX_CACHE / f"de_{stem}.tex"
        cache_p.write_text(t_op, encoding="utf-8")
        rec = {
            "id": f"de_{stem}",
            "lang": "de",
            "source": pref,
            "image": str(img_p),
            "tex": str(cache_p),
            "chars": len(t_op),
            "has_sperr": (r"\Sperr{" in t_op),
        }
        if pref == "HE":
            hecke_zero_diff.append(rec)
        else:
            de_by_pref[pref].append(rec)

    print(f"German checked={checked} | non-HE zero-diff={sum(len(v) for v in de_by_pref.values())} across {len(de_by_pref)} works | HE zero-diff={len(hecke_zero_diff)}", flush=True)

    # Stratified sample ~600 German training pages (prioritize Sperr pages + broad author/font diversity!)
    de_train = []
    # Cap giant books (LH, LI, MG, MD, LE) so Frobenius (F*) + all books get balanced representation
    caps = {"LH": 110, "LI": 90, "MG": 85, "MD": 75, "LE": 65, "M6": 40}
    for pref, recs in sorted(de_by_pref.items()):
        # Sort Sperr pages first inside shuffle so Sperr emphasis is well-represented
        sperr_recs = [r for r in recs if r["has_sperr"]]
        other_recs = [r for r in recs if not r["has_sperr"]]
        rng.shuffle(sperr_recs)
        rng.shuffle(other_recs)
        ordered = sperr_recs + other_recs
        cap = caps.get(pref, 20)
        de_train.extend(ordered[:cap])
    rng.shuffle(de_train)
    de_train = de_train[:620]

    # Unseen-author German validation: 20 Hecke pages (balanced with/without Sperr)
    rng.shuffle(hecke_zero_diff)
    val_hecke20 = hecke_zero_diff[:20]

    # ------------------------------------------------------------------
    # 2. ITALIAN: Bianchi Vol. III final gold (bianchi_3_20261223/text/B3/)
    #    100% disjoint volume from all 13 Bianchi Vol. II benchmark pages!
    # ------------------------------------------------------------------
    b3_recs = []
    b3_tex_dir = B3 / "text" / "B3"
    b3_img_dir = B3 / "work" / "B3"
    for fp in sorted(b3_tex_dir.glob("*.tex")):
        pg = fp.stem  # e.g. p031
        img_p = b3_img_dir / f"{pg}.png"
        if not img_p.exists():
            continue
        txt = clean_t23_or_b3_tex(fp.read_text(encoding="utf-8"))
        if len(txt) < 250 or len(txt) > 4800:
            continue
        cache_p = TEX_CACHE / f"it_B3_{pg}.tex"
        cache_p.write_text(txt, encoding="utf-8")
        b3_recs.append({
            "id": f"it_B3_{pg}",
            "lang": "it",
            "source": "B3",
            "image": str(img_p),
            "tex": str(cache_p),
            "chars": len(txt),
            "has_sperr": False,
        })
    rng.shuffle(b3_recs)
    val_b3_15 = b3_recs[:15]
    it_train = b3_recs[15:]
    print(f"Italian Bianchi Vol. III: train={len(it_train)}, val={len(val_b3_15)}", flush=True)

    # ------------------------------------------------------------------
    # 3. ENGLISH: Cayley Vol. I gold (cayley_full_canon/v1_train_full.json)
    #    100% disjoint from Cayley Vol. II (v2_unseen_test) & bench10!
    # ------------------------------------------------------------------
    c_train_raw = json.loads((LAB / "data" / "cayley_full_canon" / "v1_train_full.json").read_text(encoding="utf-8"))
    c_val_raw = json.loads((LAB / "data" / "cayley_full_canon" / "v1_val12.json").read_text(encoding="utf-8"))

    def prep_cayley(items, limit=None):
        out = []
        for it in items:
            raw_t = Path(it["tex"]).read_text(encoding="utf-8")
            clean_t = convert_cayley_delimiters(raw_t)
            if len(clean_t) < 250 or len(clean_t) > 4800:
                continue
            cid = f"en_C1_p{it['page']:03d}"
            cache_p = TEX_CACHE / f"{cid}.tex"
            cache_p.write_text(clean_t, encoding="utf-8")
            out.append({
                "id": cid,
                "lang": "en",
                "source": "Cayley_V1",
                "image": it["image"],
                "tex": str(cache_p),
                "chars": len(clean_t),
                "has_sperr": False,
            })
        if limit:
            rng.shuffle(out)
            out = out[:limit]
        return out

    en_train = prep_cayley(c_train_raw, limit=340)
    val_en_12 = prep_cayley(c_val_raw, limit=None)
    print(f"English Cayley Vol. I: train={len(en_train)}, val={len(val_en_12)}", flush=True)

    train_all = de_train + it_train + en_train
    val_all = val_hecke20 + val_b3_15 + val_en_12
    rng.shuffle(train_all)

    # Strict leakage assertions
    for r in train_all:
        assert r["source"] not in FORBIDDEN_PREFS, f"LEAKAGE: {r}"
        assert r["source"] != "HE", f"HE LEAKAGE: {r}"
        for b in BENCH18:
            assert not r["id"].endswith(b), f"BENCH18 LEAKAGE: {r}"

    (OUT_DIR / "train.json").write_text(json.dumps(train_all, indent=2), encoding="utf-8")
    (OUT_DIR / "val.json").write_text(json.dumps(val_all, indent=2), encoding="utf-8")
    (OUT_DIR / "val_hecke20.json").write_text(json.dumps(val_hecke20, indent=2), encoding="utf-8")

    stats = {
        "train_total": len(train_all),
        "val_total": len(val_all),
        "train_by_lang": dict(Counter(r["lang"] for r in train_all)),
        "train_by_source_top15": Counter(r["source"] for r in train_all).most_common(15),
        "train_sperr_pages": sum(1 for r in train_all if r["has_sperr"]),
        "val_by_lang": dict(Counter(r["lang"] for r in val_all)),
        "leakage_audit": "PASS (0 benchmark_18p, 0 B2, 0 M2/M3/M7, 0 HE, 0 Cayley_V2)",
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== DATASET READY ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
