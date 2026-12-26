"""Build strictly leak-free 4-Language (DE+IT+EN+FR) 19th-Century Historical Math OCR Dataset (v2).

Extends data/multiauthor_19c_ocr/ (1,300 pages: 620 DE + 340 IT Bianchi V3 + 340 EN Cayley V1) with:
  1. +up to 50 extra verified German zero-diff (opus_low_1 == haiku_high_2) pages containing \\Gamma
     from transcription_20261223 (strictly outside M2/M3/M7/HE/benchmark_18p) — directly targeting
     the 6 shared \\Gamma -> I' errors on M3_p312/M3_p313!
  2. +400 arbiter-verified 1881 French Abel Oeuvres Completes pages (abel_20261223/text/fr + work/pages,
     strictly outside Cauchy/Lagrange/Laplace/benchmark_18p):
     - 370 French train pages + 30 French validation pages (val_abel30.json)
     - Clean brace-balanced expansion of edition macros to literal printed ink:
       \\Mis{id}{printed}{right} -> printed, \\Mit{printed}{right} -> printed,
       \\Obs{id}{text} -> text, \\Slp{id}{text} -> text,
       \\Sum{m}{a}{b} -> \\sum_{m=a}^{b}, \\Prod{m}{a}{b} -> \\prod_{m=a}^{b}, \\Dots -> \\ldots
     - Excludes \\Figure / \\FnCont pages and verifies 0 leftover custom macros!

Strict zero-leakage assertions enforced against benchmark_18p, B2, M2, M3, M7, HE, Cayley V2, Cauchy, Lagrange.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
T23 = Path(r"C:\Users\Floris\Documents_bulk\transcription_20261223")
ABEL = Path(r"C:\Users\Floris\Documents_bulk\abel_20261223")
LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
V1_DIR = LAB / "data" / "multiauthor_19c_ocr"
OUT_DIR = LAB / "data" / "multiauthor_19c_v2_4lang"
TEX_CACHE = OUT_DIR / "clean_tex"

sys.path.insert(0, str(PILOT))
import eval_local_witness_b as ev

BENCH18 = {pid for _, _, ps in ev.PACKS for pid in ps}
FORBIDDEN_PREFS = {"B2", "M2", "M3", "M7", "HE"}


def _read_braced(s: str, idx: int) -> tuple[str, int]:
    """Read a balanced {...} group starting at idx; returns (inner, next_idx)."""
    assert idx < len(s) and s[idx] == "{", f"Expected '{{' at {idx}: {s[idx:idx+30]!r}"
    depth = 0
    start = idx + 1
    i = idx
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    raise ValueError(f"Unclosed brace starting at {idx}: {s[idx:idx+60]!r}")


def _replace_macro(s: str, name: str, nargs: int, fn) -> str:
    token = "\\" + name
    out = []
    i = 0
    n = len(s)
    while i < n:
        pos = s.find(token, i)
        if pos == -1:
            out.append(s[i:])
            break
        after = pos + len(token)
        # Ensure exact macro boundary (next char is not a letter)
        if after < n and s[after].isalpha():
            out.append(s[i:after])
            i = after
            continue
        out.append(s[i:pos])
        j = after
        args = []
        ok = True
        for _ in range(nargs):
            while j < n and s[j] in " \t":
                j += 1
            if j >= n or s[j] != "{":
                ok = False
                break
            arg, j = _read_braced(s, j)
            args.append(arg)
        if not ok:
            out.append(s[pos:after])
            i = after
            continue
        out.append(fn(*args))
        i = j
    return "".join(out)


def clean_abel_tex(raw: str) -> str:
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Repeat up to 3 times in case macros are nested (e.g. \Mis inside \Obs or \Sum inside \Sum)
    for _ in range(3):
        s = _replace_macro(s, "Mis", 3, lambda _id, printed, _right: printed)
        s = _replace_macro(s, "Mit", 2, lambda printed, _right: printed)
        s = _replace_macro(s, "Obs", 2, lambda _id, txt: txt)
        s = _replace_macro(s, "Slp", 2, lambda _id, txt: txt)
        s = _replace_macro(s, "Pg", 1, lambda _p: "")
        s = _replace_macro(s, "Sum", 3, lambda idx, lo, hi: f"\\sum_{{{idx}={lo}}}^{{{hi}}}")
        s = _replace_macro(s, "Prod", 3, lambda idx, lo, hi: f"\\prod_{{{idx}={lo}}}^{{{hi}}}")
    s = re.sub(r"\\Dots(?![A-Za-z])", r"\\ldots", s)
    s = re.sub(r"(?m)^\s*%[^\n]*\n?", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"
    return s


def main():
    rng = random.Random(20261226)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_CACHE.mkdir(parents=True, exist_ok=True)

    v1_train = json.loads((V1_DIR / "train.json").read_text(encoding="utf-8"))
    v1_val = json.loads((V1_DIR / "val.json").read_text(encoding="utf-8"))
    v1_hecke = json.loads((V1_DIR / "val_hecke20.json").read_text(encoding="utf-8"))
    existing_ids = {x["id"] for x in v1_train} | {x["id"] for x in v1_val}

    # 1. Extra verified German zero-diff \Gamma pages (strictly outside B2/M2/M3/M7/HE/benchmark_18p)
    op_dir = T23 / "read" / "opus_low_1"
    hk_dir = T23 / "read" / "haiku_high_2"
    work_dir = T23 / "work"
    extra_de_gamma = []
    for fp in sorted(hk_dir.glob("*.tex")):
        stem = fp.stem
        if stem in BENCH18:
            continue
        pref, pg = stem.split("_", 1)
        if pref in FORBIDDEN_PREFS:
            continue
        rid = f"de_{stem}"
        if rid in existing_ids:
            continue
        op_p = op_dir / fp.name
        img_p = work_dir / pref / f"{pg}.png"
        if not (op_p.exists() and img_p.exists()):
            continue
        t_op = op_p.read_text(encoding="utf-8").replace("\r\n", "\n").strip() + "\n"
        if r"\Gamma" not in t_op:
            continue
        if len(t_op) < 250 or len(t_op) > 4800:
            continue
        t_hk = fp.read_text(encoding="utf-8").replace("\r\n", "\n").strip() + "\n"
        if len(ev.math_safe_diff(t_op, t_hk)) != 0:
            continue
        cp = TEX_CACHE / f"{rid}.tex"
        cp.write_text(t_op, encoding="utf-8")
        extra_de_gamma.append({
            "id": rid,
            "lang": "de",
            "source": pref,
            "image": str(img_p),
            "tex": str(cp),
            "chars": len(t_op),
            "has_sperr": (r"\Sperr{" in t_op),
            "has_gamma": True,
        })
    rng.shuffle(extra_de_gamma)
    extra_de_gamma = extra_de_gamma[:50]
    print(f"[EXTRA DE GAMMA] selected={len(extra_de_gamma)} verified zero-diff German \\Gamma pages")

    # 2. Arbiter-verified 1881 French Abel Oeuvres Completes (abel_20261223)
    abel_tex_dir = ABEL / "text" / "fr"
    abel_img_dir = ABEL / "work" / "pages"
    abel_all = []
    skipped_fig = 0
    for fp in sorted(abel_tex_dir.glob("*.tex")):
        stem = fp.stem  # e.g. I_031, II_145
        img_p = abel_img_dir / f"{stem}.png"
        if not img_p.exists():
            continue
        raw = fp.read_text(encoding="utf-8")
        if r"\Figure" in raw or r"\FnCont" in raw:
            skipped_fig += 1
            continue
        cleaned = clean_abel_tex(raw)
        # Strict check: zero leftover Abel edition macros
        for bad in (r"\Mis{", r"\Mit{", r"\Obs{", r"\Slp{", r"\Sum{", r"\Prod{", r"\Dots", r"\Pg{"):
            assert bad not in cleaned, f"Leftover macro {bad} in {stem}"
        if len(cleaned) < 300 or len(cleaned) > 4600:
            continue
        rid = f"fr_ABEL_{stem}"
        cp = TEX_CACHE / f"{rid}.tex"
        cp.write_text(cleaned, encoding="utf-8")
        # Priority score: pages with \Gamma, \delta, \omega, \nu, display math, and rich French prose
        prio = (
            (2 if r"\Gamma" in cleaned else 0)
            + (1 if r"\delta" in cleaned else 0)
            + (1 if r"\omega" in cleaned or r"\varpi" in cleaned else 0)
            + (1 if r"\[" in cleaned else 0)
        )
        abel_all.append({
            "id": rid,
            "lang": "fr",
            "source": f"ABEL_{stem.split('_')[0]}",
            "image": str(img_p),
            "tex": str(cp),
            "chars": len(cleaned),
            "has_sperr": False,
            "prio": prio,
        })

    print(f"[FR ABEL] eligible={len(abel_all)} (skipped_fig={skipped_fig})")
    rng.shuffle(abel_all)
    # Deterministic held-out 30-page French Abel val set (15 Vol I + 15 Vol II)
    ab_v1 = [x for x in abel_all if x["source"] == "ABEL_I"]
    ab_v2 = [x for x in abel_all if x["source"] == "ABEL_II"]
    val_abel30 = ab_v1[:15] + ab_v2[:15]
    val_ids = {x["id"] for x in val_abel30}
    rem_abel = [x for x in abel_all if x["id"] not in val_ids]
    # Sort high-priority math/symbol pages first within shuffled order, take 370 balanced across Vol I & II
    rem_v1 = sorted([x for x in rem_abel if x["source"] == "ABEL_I"], key=lambda x: -x["prio"])
    rem_v2 = sorted([x for x in rem_abel if x["source"] == "ABEL_II"], key=lambda x: -x["prio"])
    fr_train = rem_v1[:220] + rem_v2[:150]
    rng.shuffle(fr_train)
    for x in fr_train + val_abel30:
        x.pop("prio", None)

    train_all = list(v1_train) + extra_de_gamma + fr_train
    val_all = list(v1_val) + val_abel30
    rng.shuffle(train_all)

    # Strict zero-leakage assertions
    train_ids = {x["id"] for x in train_all}
    val_all_ids = {x["id"] for x in val_all}
    assert not (train_ids & val_all_ids), "Train/val overlap!"
    for x in train_all:
        assert x["source"] not in FORBIDDEN_PREFS, f"Forbidden source in train: {x}"
        for b in BENCH18:
            assert not x["id"].endswith(b), f"Benchmark leakage: {x}"
        assert "cauchy" not in x["image"].lower() and "lagrange" not in x["image"].lower(), f"Leakage: {x}"
        assert Path(x["image"]).exists() and Path(x["tex"]).exists(), f"Missing file: {x}"

    (OUT_DIR / "train.json").write_text(json.dumps(train_all, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "val.json").write_text(json.dumps(val_all, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "val_hecke20.json").write_text(json.dumps(v1_hecke, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "val_abel30.json").write_text(json.dumps(val_abel30, indent=2, ensure_ascii=False), encoding="utf-8")

    stats = {
        "n_train": len(train_all),
        "n_val": len(val_all),
        "train_by_lang": dict(Counter(x["lang"] for x in train_all)),
        "val_by_lang": dict(Counter(x["lang"] for x in val_all)),
        "n_train_sources": len({x["source"] for x in train_all}),
        "n_train_with_sperr": sum(1 for x in train_all if x.get("has_sperr")),
        "n_train_with_gamma": sum(1 for x in train_all if r"\Gamma" in Path(x["tex"]).read_text(encoding="utf-8")),
        "extra_de_gamma": len(extra_de_gamma),
        "fr_abel_train": len(fr_train),
        "fr_abel_val": len(val_abel30),
        "zero_leakage_checked": True,
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
