"""Experiment E (Part 2): High-precision CAS & structural verifier for Cayley LaTeX.

Fixes the false-positive bugs found in the earlier raw CAS sweep:
  1. Strips @{...} spacing specifiers in array colspecs (eliminates 60+ fake colspec warnings).
  2. Distinguishes single-bar determinants |...| from Cayley's double-bar rectangular minor arrays ||...||.
  3. Restricts symbolic determinant identity checks strictly to CLOSED same-variable identities
     (free_symbols(LHS) == free_symbols(RHS), excluding inverse/cofactor substitutions).
  4. Adds near-symmetric matrix anomaly detection (catches corrupted symmetric conic/Hessian matrices
     like vol08 L299 'a, b, f; h, b, f; p, f, c' where off-diagonals almost match except 1-2 OCR slips).

Benchmarks false-positive rate on the 600 verified source_checked Cayley pages vs. catch rate on
all 13 unverified Cayley draft volumes!
"""
import glob
import json
import os
import re
import time
from collections import Counter

import sympy as sp

SC_DIR = r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_full_canon\tex"
ALL_TEX_DIR = r"F:\ai_transcripts_20261118\files"
OUT_JSON = r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\expE_cas_high_precision.json"

ANY_MAT_PAT = re.compile(
    r"\\begin\{(vmatrix|Vmatrix|pmatrix|bmatrix|matrix|array)\}(?:\{([^}]*)\})?(.*?)\\end\{\1\}",
    re.S,
)


def clean_colspec(spec: str) -> int:
    if not spec:
        return 0
    s = re.sub(r"[@!><]\{[^{}]*\}", "", spec)
    s = re.sub(r"\*\{(\d+)\}\{([lcrp])\}", lambda m: m.group(2) * int(m.group(1)), s)
    s = re.sub(r"p\{[^{}]*\}", "p", s)
    return len(re.findall(r"[lcrp]", s))


def split_row_cols_safe(row: str) -> list[str]:
    return [c.strip().rstrip(",;.") for c in re.split(r"(?<!\\)&", row)]


def split_matrix_cells(body: str) -> list[list[str]]:
    if r"\begin{" in body or r"\multicolumn" in body:
        return []
    body = re.sub(r"\\\\\s*\[[^\]]*\]", r"\\\\", body)
    body = re.sub(r"\\hline\b|\\cline\{[^}]*\}", "", body)
    raw_rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
    return [split_row_cols_safe(rr) for rr in raw_rows]


def norm_entry(e: str) -> str:
    e = re.sub(r"\\(?:quad|qquad|,|;|!|:|~)", "", e)
    e = re.sub(r"\s+", "", e)
    e = re.sub(r"_\{([A-Za-z0-9])\}", r"_\1", e)
    e = re.sub(r"\^\{([A-Za-z0-9])\}", r"^\1", e)
    return e


def parse_simple_sympy(expr_str: str):
    s = expr_str.strip().rstrip(",;.")
    if not s or any(bad in s for bad in [r"\ldots", r"\cdots", r"\vdots", r"\dots", "&c", r"\int", r"\sum", r"\frac", r"\sqrt", r"\partial", r"\overline", r"\sin", r"\cos"]):
        return None
    s = re.sub(r"\\([A-Za-z]+)", r"_\1_", s)
    s = re.sub(r"([A-Za-z0-9_]+)_\{([A-Za-z0-9]+)\}", r"\1__\2", s)
    s = re.sub(r"([A-Za-z0-9_]+)_([A-Za-z0-9])", r"\1__\2", s)
    s = s.replace("'''", "_ppp").replace("''", "_pp").replace("'", "_p")
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    if not re.match(r"^[A-Za-z0-9_+\-*() \t]+$", s):
        return None
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[+\-*()]", s)
    out_toks = []
    for tok in tokens:
        if re.match(r"^[a-z]{2,4}$", tok):
            out_toks.extend(list("*".join(tok)))
        else:
            out_toks.append(tok)
    expr_txt = ""
    for i, tok in enumerate(out_toks):
        if i > 0:
            prev = out_toks[i - 1]
            if (prev not in "+-*(") and (tok not in "+-*)"):
                expr_txt += "*"
        expr_txt += tok
    try:
        # Map every identifier token to an explicit Symbol so Q, I, E, S, N, O, beta, gamma never collide with SymPy builtins!
        id_names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr_txt))
        loc = {nm: sp.Symbol(nm) for nm in id_names}
        val = sp.sympify(expr_txt, locals=loc)
        if not isinstance(val, sp.Expr):
            return None
        return val
    except Exception:
        return None


def audit_file(path: str) -> tuple[list[dict], dict]:
    txt = open(path, encoding="utf-8", errors="replace").read()
    if r"\begin{document}" in txt:
        txt = txt.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]
    fn = os.path.basename(path)
    findings = []
    stats = Counter()

    for m in ANY_MAT_PAT.finditer(txt):
        env, colspec, body = m.group(1), m.group(2) or "", m.group(3)
        # Skip colspec check when colspec contains nested braces like @{...} that regex truncated
        colspec_truncated = ("@{" in colspec and colspec.count("{") != colspec.count("}")) or colspec.endswith("\\;")
        rows = split_matrix_cells(body)
        if len(rows) < 2:
            continue
        stats["matrices_parsed"] += 1
        line_no = txt[: m.start()].count("\n") + 1
        lens = [len(r) for r in rows]

        if env == "array" and colspec and not colspec_truncated:
            ncols_spec = clean_colspec(colspec)
            if ncols_spec > 0 and max(lens) > ncols_spec:
                findings.append({
                    "file": fn, "line": line_no, "check": "colspec_overflow", "severity": "ERROR",
                    "msg": f"Array row has {max(lens)} cols but colspec '{colspec}' defines {ncols_spec}",
                    "snippet": body.strip()[:160],
                })

        if len(set(lens)) > 1:
            is_bordered = (len(lens) >= 3 and lens[0] == lens[1] - 1 and len(set(lens[1:])) == 1)
            has_dots_row = any(all(c in ("", r"\vdots", r"\ldots", r"\cdots", r"\ddots", ".") for c in r) for r in rows)
            if not is_bordered and not has_dots_row:
                findings.append({
                    "file": fn, "line": line_no, "check": "jagged_matrix", "severity": "ERROR",
                    "msg": f"Jagged {env} row lengths: {lens}",
                    "snippet": body.strip()[:160],
                })

        n = len(rows)
        if 3 <= n <= 6 and all(len(r) == n for r in rows):
            stats["square_3to6"] += 1
            norm_r = [[norm_entry(c) for c in r] for r in rows]
            if any(any(c == "" or "dots" in c for c in r) for r in norm_r):
                continue
            pairs, mismatches = [], []
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = norm_r[i][j], norm_r[j][i]
                    pairs.append((i, j, a, b))
                    if a != b:
                        mismatches.append((i, j, a, b))
            n_pairs = len(pairs)
            n_match = n_pairs - len(mismatches)
            non_trivial_matches = sum(1 for i, j, a, b in pairs if a == b and a not in ("0", "1", "-1"))
            if non_trivial_matches >= 2 and (n_match / n_pairs) >= 0.65 and 1 <= len(mismatches) <= 2:
                real_mm = []
                for i, j, a, b in mismatches:
                    if a == f"-{b}" or b == f"-{a}":
                        continue
                    if re.sub(r"(\d)(\d)", lambda mm: "".join(sorted(mm.groups())), a) == re.sub(r"(\d)(\d)", lambda mm: "".join(sorted(mm.groups())), b):
                        continue
                    real_mm.append(f"({i+1},{j+1})='{a}' vs ({j+1},{i+1})='{b}'")
                if real_mm:
                    findings.append({
                        "file": fn, "line": line_no, "check": "near_symmetric_matrix_slip", "severity": "HIGH",
                        "msg": f"{n}x{n} symmetric matrix ({non_trivial_matches} non-trivial sym pairs) breaks symmetry at: " + "; ".join(real_mm),
                        "snippet": body.strip()[:180],
                    })

    displays = re.findall(r"(?:\\\[|\$\$)(.*?)(?:\\\]|\$\$)", txt, re.S)
    for disp in displays:
        if r"\begin{vmatrix}" not in disp or "=" not in disp:
            continue
        if r"^{-1}" in disp or r"\ldots" in disp or r"\cdots" in disp:
            continue
        parts = disp.split("=")
        if len(parts) != 2:
            continue
        lhs_s, rhs_s = parts[0].strip(), parts[1].strip()

        def eval_side(side: str):
            m = re.fullmatch(r"([+-]?)\s*\\begin\{vmatrix\}(.*?)\\end\{vmatrix\}\s*(?:\^\{?2\}?)?", side.strip(), re.S)
            if m:
                rows = split_matrix_cells(m.group(2))
                n = len(rows)
                if n in (2, 3) and all(len(r) == n for r in rows):
                    mat = []
                    for r in rows:
                        pr = [parse_simple_sympy(c) for c in r]
                        if any(x is None for x in pr):
                            return None
                        mat.append(pr)
                    d = sp.Matrix(mat).det()
                    if m.group(1) == "-":
                        d = -d
                    if side.strip().endswith("^2") or side.strip().endswith("^{2}"):
                        d = d**2
                    return sp.expand(d)
            return parse_simple_sympy(side)

        L = eval_side(lhs_s)
        R = eval_side(rhs_s)
        if L is None or R is None:
            continue
        if L.free_symbols != R.free_symbols or len(L.free_symbols) < 2:
            continue
        stats["closed_det_ids_checked"] += 1
        diff = sp.expand(L - R)
        if diff == 0:
            stats["closed_det_ids_verified"] += 1
        else:
            sign_flip = (sp.expand(L + R) == 0)
            findings.append({
                "file": fn, "line": 0, "check": "closed_det_identity_fail",
                "severity": "ERROR_SIGN_FLIP" if sign_flip else "ERROR",
                "msg": "Closed same-variable det identity OPPOSITE SIGN (LHS == -RHS)!" if sign_flip else f"Closed same-variable det identity FAILED (diff terms={len(sp.Add.make_args(diff))})",
                "snippet": disp.strip()[:180],
            })

    for m in re.finditer(r"\\overline\{[^}]*[\[\]<>][^}]*\}", txt):
        line_no = txt[: m.start()].count("\n") + 1
        findings.append({
            "file": fn, "line": line_no, "check": "corrupted_overline", "severity": "HIGH",
            "msg": f"Suspicious bracket/symbol inside \\overline: {m.group(0)}",
            "snippet": txt[max(0, m.start() - 40) : m.end() + 40].replace("\n", " "),
        })

    return findings, stats


def run_suite(files: list[str], label: str):
    t0 = time.time()
    all_f = []
    tot_stats = Counter()
    for p in files:
        fs, st = audit_file(p)
        all_f.extend(fs)
        tot_stats += st
    by_chk = Counter(f["check"] for f in all_f)
    print(f"\n=== {label} ({len(files)} files, {time.time()-t0:.1f}s) ===", flush=True)
    print(f"  stats: {dict(tot_stats)}")
    print(f"  findings ({len(all_f)} total): {dict(by_chk)}")
    for chk in sorted(by_chk):
        sub = [f for f in all_f if f["check"] == chk]
        print(f"  -- {chk} (n={len(sub)}, first 4):")
        for f in sub[:4]:
            print(f"     {f['file']} L{f['line']}: {f['msg']}")
    return {"n_files": len(files), "stats": dict(tot_stats), "by_check": dict(by_chk), "findings": all_f}


if __name__ == "__main__":
    sc_files = sorted(glob.glob(os.path.join(SC_DIR, "*.tex")))
    draft_files = sorted(
        p for p in glob.glob(os.path.join(ALL_TEX_DIR, "*[Cc]ayley*.tex"))
        if "source_checked" not in os.path.basename(p).lower() and re.search(r"vol0?[1-9]|vol1[0-3]", os.path.basename(p), re.I)
    )
    r_sc = run_suite(sc_files, "SOURCE-CHECKED VOL.1+2 (600 CLEAN PAGES — FALSE POSITIVE BENCHMARK)")
    r_dr = run_suite(draft_files, "UNVERIFIED CAYLEY VOL.1-13 DRAFTS")
    json.dump({"source_checked_600": r_sc, "unverified_drafts_all13": r_dr}, open(OUT_JSON, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved -> {OUT_JSON}")
