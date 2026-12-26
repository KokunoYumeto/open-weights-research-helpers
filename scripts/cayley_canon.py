"""Per-file LaTeX macro expander, canonicalizer, and honest mathematical OCR scorer for Cayley.

Fixes the critical flaw in raw body comparison where per-file preamble macros
(\\sd, \\sqdist, \\xsq, \\caydet, \\dd, \\frA, \\br, etc.) were stripped without expansion.
"""
import glob
import json
import os
import re
from collections import Counter
from difflib import SequenceMatcher

STD_LATEX = {
    "frac", "dfrac", "tfrac", "sqrt", "overline", "underline", "bar", "hat", "tilde", "dot", "ddot",
    "vec", "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr",
    "begin", "end", "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "varpi", "rho", "varrho",
    "sigma", "varsigma", "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
    "sum", "prod", "int", "iint", "iiint", "oint", "lim", "sin", "cos", "tan", "cot", "sec", "csc",
    "log", "ln", "exp", "det", "dim", "deg", "gcd", "max", "min", "inf", "sup", "arg", "ker",
    "partial", "nabla", "infty", "pm", "mp", "times", "div", "cdot", "cdots", "ldots", "vdots", "ddots",
    "leq", "le", "geq", "ge", "neq", "ne", "approx", "equiv", "sim", "simeq", "propto",
    "in", "notin", "subset", "supset", "subseteq", "supseteq", "cup", "cap", "forall", "exists",
    "to", "rightarrow", "leftarrow", "Rightarrow", "Leftarrow", "leftrightarrow", "Leftrightarrow",
    "mathrm", "mathbf", "mathit", "mathcal", "mathfrak", "mathbb", "mathsf", "operatorname", "text", "textrm", "textit", "textbf", "textsc", "emph",
    "quad", "qquad", "enspace", "thinspace", "hspace", "vspace", "noindent", "tag", "label", "ref", "eqref",
    "over", "choose", "atop", "binom", "tbinom", "dbinom", "substack", "limits", "nolimits",
    "overset", "underset", "stackrel", "phantom", "hphantom", "vphantom", "mathstrut",
    "array", "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "aligned", "align", "cases", "split", "equation", "gather",
    "prime", "circ", "degree", "dagger", "ddagger", "ast", "star", "oplus", "otimes", "perp", "parallel", "angle", "triangle", "square", "Box",
}


def read_braced(s: str, pos: int):
    if pos >= len(s) or s[pos] != "{":
        return None, pos
    depth = 0
    i = pos
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[pos + 1 : i], i + 1
        i += 1
    return None, pos


def skip_ws(s: str, pos: int) -> int:
    while pos < len(s) and s[pos] in " \t\r\n":
        pos += 1
    return pos


def parse_preamble_macros(preamble: str) -> dict[str, tuple[int, str]]:
    clean_lines = []
    for ln in preamble.splitlines():
        out = []
        i = 0
        while i < len(ln):
            if ln[i] == "\\" and i + 1 < len(ln):
                out.append(ln[i : i + 2])
                i += 2
                continue
            if ln[i] == "%":
                break
            out.append(ln[i])
            i += 1
        clean_lines.append("".join(out))
    p = "\n".join(clean_lines)

    macros = {}
    i = 0
    while i < len(p):
        m = re.search(r"\\(?:re)?newcommand\*?|\\providecommand\*?|\\DeclareMathOperator\*?|\\def(?=[\\])", p[i:])
        if not m:
            break
        kind = m.group(0)
        pos = i + m.end()
        pos = skip_ws(p, pos)
        if kind.startswith("\\DeclareMathOperator"):
            name_inner, pos = read_braced(p, pos)
            if not name_inner:
                i = pos + 1
                continue
            pos = skip_ws(p, pos)
            body, pos = read_braced(p, pos)
            if body is not None:
                cname = name_inner.strip().lstrip("\\")
                macros[cname] = (0, f"\\operatorname{{{body.strip()}}}")
            i = pos
        elif kind == "\\def":
            nm = re.match(r"\\([A-Za-z]+)", p[pos:])
            if not nm:
                i = pos + 1
                continue
            cname = nm.group(1)
            pos += nm.end()
            arg_str = ""
            while pos < len(p) and p[pos] != "{":
                arg_str += p[pos]
                pos += 1
            nargs = len(re.findall(r"#\d", arg_str))
            body, pos = read_braced(p, pos)
            if body is not None and cname not in ("arraystretch", "headrulewidth", "footrulewidth", "baselinestretch"):
                macros[cname] = (nargs, body)
            i = pos
        else:
            if pos < len(p) and p[pos] == "{":
                name_inner, pos = read_braced(p, pos)
                cname = name_inner.strip().lstrip("\\") if name_inner else ""
            else:
                nm = re.match(r"\\([A-Za-z]+)", p[pos:])
                if nm:
                    cname = nm.group(1)
                    pos += nm.end()
                else:
                    i = pos + 1
                    continue
            pos = skip_ws(p, pos)
            nargs = 0
            if pos < len(p) and p[pos] == "[":
                end_b = p.find("]", pos)
                if end_b != -1:
                    try:
                        nargs = int(p[pos + 1 : end_b].strip())
                    except ValueError:
                        nargs = 0
                    pos = end_b + 1
            pos = skip_ws(p, pos)
            if pos < len(p) and p[pos] == "[":
                end_b = p.find("]", pos)
                if end_b != -1:
                    pos = end_b + 1
            pos = skip_ws(p, pos)
            body, pos = read_braced(p, pos)
            if body is not None and cname and cname not in (
                "arraystretch", "headrulewidth", "footrulewidth", "baselinestretch", "thepage", "theequation"
            ):
                macros[cname] = (nargs, body)
            i = pos
    return macros


def expand_macros(body: str, macros: dict[str, tuple[int, str]], max_passes: int = 4) -> str:
    if not macros:
        return body
    s = body
    names = sorted(macros.keys(), key=len, reverse=True)
    pat = re.compile(r"\\(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z])")
    for _ in range(max_passes):
        out = []
        i = 0
        changed = False
        while i < len(s):
            m = pat.search(s, i)
            if not m:
                out.append(s[i:])
                break
            out.append(s[i : m.start()])
            cname = m.group(1)
            nargs, tmpl = macros[cname]
            pos = m.end()
            if nargs == 0:
                rep = tmpl
                if pos < len(s) and s[pos].isalpha() and rep and rep[-1].isalpha():
                    rep += " "
                out.append(rep)
                i = pos
                changed = True
            else:
                args = []
                cur = pos
                ok = True
                for _a in range(nargs):
                    cur = skip_ws(s, cur)
                    if cur < len(s) and s[cur] == "{":
                        val, cur = read_braced(s, cur)
                        if val is None:
                            ok = False
                            break
                        args.append(val)
                    elif cur < len(s):
                        if s[cur] == "\\":
                            tm = re.match(r"\\[A-Za-z]+|\\.", s[cur:])
                            args.append(tm.group(0))
                            cur += tm.end()
                        else:
                            args.append(s[cur])
                            cur += 1
                    else:
                        ok = False
                        break
                if ok:
                    rep = tmpl
                    for idx, val in enumerate(args, 1):
                        rep = rep.replace(f"#{idx}", val)
                    out.append(rep)
                    i = cur
                    changed = True
                else:
                    out.append(m.group(0))
                    i = pos
        s = "".join(out)
        if not changed:
            break
    return s


def extract_and_expand_file(tex_path: str) -> str:
    raw = open(tex_path, encoding="utf-8", errors="replace").read()
    if r"\begin{document}" in raw:
        pre, rest = raw.split(r"\begin{document}", 1)
        body = rest.split(r"\end{document}", 1)[0]
    else:
        pre, body = "", raw
    lines = []
    for ln in body.splitlines():
        if ln.lstrip().startswith("%"):
            continue
        lines.append(ln)
    body = "\n".join(lines).strip()
    macros = parse_preamble_macros(pre)
    expanded = expand_macros(body, macros)
    expanded = re.sub(r"\\thispagestyle\{[^}]*\}", "", expanded)
    expanded = re.sub(r"\\pagestyle\{[^}]*\}", "", expanded)
    expanded = re.sub(r"\\setcounter\{[^}]*\}\{[^}]*\}", "", expanded)
    expanded = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", expanded)
    expanded = re.sub(r"\\renewcommand\{\\arraystretch\}\{[^}]*\}", "", expanded)
    expanded = re.sub(r"\\vspace\*?\{[^}]*\}", "", expanded)
    expanded = re.sub(r"\\hspace\*?\{[^}]*\}", "", expanded)
    expanded = re.sub(r"\\begin\{center\}|\\end\{center\}", "", expanded)
    expanded = re.sub(r"\\begingroup|\\endgroup", "", expanded)
    expanded = re.sub(r"\\noindent\b", "", expanded)
    expanded = re.sub(r"\\(?:tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge)\b", "", expanded)
    expanded = re.sub(r"\\(?:medskip|bigskip|smallskip|hfill|vfill|centering|raggedright)\b", "", expanded)
    expanded = re.sub(r"\n{3,}", "\n\n", expanded).strip()
    return expanded


def canonicalize_for_scoring(text: str) -> str:
    s = text
    # CRITICAL: Strip LaTeX row-spacing \\[0.55em] BEFORE replacing \[ with $$!
    s = re.sub(r"\\\\\s*\[[^\]]*\]", r"\\\\", s)
    # Normalize single-token shorthand \frac12 -> \frac{1}{2}
    s = re.sub(r"\\(?:d|t)?frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\(?:textit|textbf|textsc|textrm|emph)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:textit|textbf|textsc|textrm|emph)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*\n]+)\*", r"\1", s)
    s = re.sub(r"^#{1,6}\s+", "", s, flags=re.M)
    s = s.replace(r"\[", "$$").replace(r"\]", "$$")
    s = s.replace(r"\(", "$").replace(r"\)", "$")
    s = re.sub(r"\\begin\{(?:equation|align|aligned|gather)\*?\}", "$$", s)
    s = re.sub(r"\\end\{(?:equation|align|aligned|gather)\*?\}", "$$", s)
    s = re.sub(r"\\left\s*\|\s*\\begin\{(?:matrix|array)\}(?:\{[^}]*\})?", r"\\begin{vmatrix}", s)
    s = re.sub(r"\\end\{(?:matrix|array)\}\s*\\right\s*\|", r"\\end{vmatrix}", s)
    s = re.sub(r"\\begin\{array\}\{[^}]*\}", r"\\begin{matrix}", s)
    s = re.sub(r"\\end\{array\}", r"\\end{matrix}", s)
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = re.sub(r"\\(?:dots|cdots)\b", r"\\ldots", s)
    s = re.sub(r"\\(?:qquad|quad|enspace|thinspace|;|,|!|:)", " ", s)
    s = s.replace("~", " ")
    s = s.replace("—", "--").replace("–", "--").replace("---", "--")
    s = s.replace("``", '"').replace("''", '"').replace("“", '"').replace("”", '"').replace("’", "'")
    s = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\\resizebox\{[^}]*\}\{[^}]*\}\{", "", s)
    s = re.sub(r"(?:\\ldots\s*){3,}\((\d+)\)", r"(\1)", s)
    s = re.sub(r"\\tag\{([^}]*)\}", r"(\1)", s)
    s = re.sub(r"_\{([A-Za-z0-9])\}", r"_\1", s)
    s = re.sub(r"\^\{([A-Za-z0-9])\}", r"^\1", s)
    s = re.sub(r"\\(?:text|mathrm)\{([A-Za-z0-9\s.,;:-]+)\}", r"\1", s)
    s = s.replace(r"\&c", "&c")
    s = re.sub(r"\\(?:thispagestyle|pagestyle|vspace|hspace|setlength)\*?\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:noindent|begingroup|endgroup|scriptsize|small|large|Large|footnotesize|normalsize|hfill|centering|displaystyle|textstyle|itshape|bfseries|rmfamily|scshape|limits|nolimits|mathop)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def lev_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


GREEK_PAT = re.compile(
    r"\\(alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|varpi|rho|varrho|sigma|varsigma|tau|upsilon|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega)\b"
)


def extract_math_tokens(canon: str) -> Counter:
    c = Counter()
    c["greek"] = len(GREEK_PAT.findall(canon))
    c["vmatrix"] = len(re.findall(r"\\begin\{vmatrix\}", canon))
    c["frac"] = len(re.findall(r"\\frac\b", canon))
    c["overline"] = len(re.findall(r"\\overline\b", canon))
    c["prime"] = canon.count("'")
    c["sub"] = canon.count("_")
    c["sup"] = canon.count("^")
    c["eq"] = canon.count("=")
    c["plus"] = canon.count("+")
    c["minus"] = len(re.findall(r"(?<!-)-(?!-)", canon))
    return c


def score_pair(gold_canon: str, hyp_canon: str) -> dict:
    ed = lev_dist(gold_canon, hyp_canon)
    cer = ed / max(1, len(gold_canon))

    def words(s):
        s2 = re.sub(r"\\[A-Za-z]+", " ", s)
        return re.findall(r"[A-Za-z]{2,}", s2.lower())

    gw = Counter(words(gold_canon))
    hw = Counter(words(hyp_canon))
    matched_w = sum((gw & hw).values())
    w_rec = matched_w / max(1, sum(gw.values()))
    w_prec = matched_w / max(1, sum(hw.values()))

    gg = Counter(GREEK_PAT.findall(gold_canon))
    hg = Counter(GREEK_PAT.findall(hyp_canon))
    g_ref = sum(gg.values())
    g_err = sum((gg - hg).values()) + sum((hg - gg).values())

    gm = extract_math_tokens(gold_canon)
    hm = extract_math_tokens(hyp_canon)
    deltas = {k: abs(gm[k] - hm[k]) for k in gm}

    def math_only(s):
        segs = re.findall(r"\$\$(.*?)\$\$|\$([^$]+)\$", s)
        return " ".join((a or b).strip() for a, b in segs)

    gm_str = math_only(gold_canon)
    hm_str = math_only(hyp_canon)
    math_cer = lev_dist(gm_str, hm_str) / max(1, len(gm_str)) if gm_str else 0.0

    return {
        "cer_canon": round(cer, 4),
        "math_cer": round(math_cer, 4),
        "word_rec": round(w_rec, 4),
        "word_prec": round(w_prec, 4),
        "greek_ref": g_ref,
        "greek_err": g_err,
        "deltas": deltas,
        "gold_len": len(gold_canon),
        "hyp_len": len(hyp_canon),
    }


def score_prediction_dir(pred_dir: str, manifest_path: str, canon_gold_dir: str) -> dict:
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    per_page = []
    tot_ed = 0
    tot_glen = 0
    tot_med = 0
    tot_mlen = 0
    tot_gref = 0
    tot_gerr = 0
    tot_wref = 0
    tot_wmatch = 0
    tot_whyp = 0
    tot_deltas = Counter()

    for item in manifest:
        pg = item["page"]
        key = f"v01_p{pg:03d}"
        gold_raw = open(os.path.join(canon_gold_dir, f"{key}.tex"), encoding="utf-8").read()
        gold_c = canonicalize_for_scoring(gold_raw)
        pred_p = os.path.join(pred_dir, f"{key}.tex")
        if not os.path.exists(pred_p):
            pred_p = os.path.join(pred_dir, f"{key}.md")
        hyp_raw = open(pred_p, encoding="utf-8", errors="replace").read() if os.path.exists(pred_p) else ""
        hyp_c = canonicalize_for_scoring(hyp_raw)

        sc = score_pair(gold_c, hyp_c)
        sc["page"] = pg
        per_page.append(sc)

        tot_ed += int(round(sc["cer_canon"] * sc["gold_len"]))
        tot_glen += sc["gold_len"]

        def math_only(s):
            segs = re.findall(r"\$\$(.*?)\$\$|\$([^$]+)\$", s)
            return " ".join((a or b).strip() for a, b in segs)

        gms, hms = math_only(gold_c), math_only(hyp_c)
        tot_med += lev_dist(gms, hms)
        tot_mlen += len(gms)

        tot_gref += sc["greek_ref"]
        tot_gerr += sc["greek_err"]
        for k, v in sc["deltas"].items():
            tot_deltas[k] += v

        def words(s):
            return re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", s).lower())

        gw, hw = Counter(words(gold_c)), Counter(words(hyp_c))
        tot_wmatch += sum((gw & hw).values())
        tot_wref += sum(gw.values())
        tot_whyp += sum(hw.values())

    return {
        "cer_canon": round(tot_ed / max(1, tot_glen), 4),
        "math_cer": round(tot_med / max(1, tot_mlen), 4),
        "word_rec": round(tot_wmatch / max(1, tot_wref), 4),
        "word_prec": round(tot_wmatch / max(1, tot_whyp), 4),
        "greek_ref": tot_gref,
        "greek_err": tot_gerr,
        "math_deltas": dict(tot_deltas),
        "per_page": per_page,
    }


if __name__ == "__main__":
    lab_root = r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_canon"
    b10_manifest = r"C:\Users\Floris\Documents\elf_workshop_20261225\cayley_lab\bench10\manifest.json"
    tr_json = r"C:\Users\Floris\Documents\elf_workshop_20261225\cayley_lab\train120\train.json"
    va_json = r"C:\Users\Floris\Documents\elf_workshop_20261225\cayley_lab\train120\val.json"
    src_root = r"F:\ai_transcripts_20261118\files"

    for sub in ["bench10_gold", "train120_gold", "val12_gold"]:
        os.makedirs(os.path.join(lab_root, sub), exist_ok=True)

    b10 = json.load(open(b10_manifest, encoding="utf-8"))
    for it in b10:
        exp = extract_and_expand_file(it["gold_src"])
        out_p = os.path.join(lab_root, "bench10_gold", f"v01_p{it['page']:03d}.tex")
        open(out_p, "w", encoding="utf-8").write(exp)

    for split_name, jpath, subdir in [
        ("train120", tr_json, "train120_gold"),
        ("val12", va_json, "val12_gold"),
    ]:
        items = json.load(open(jpath, encoding="utf-8"))
        out_items = []
        for it in items:
            src_p = os.path.join(src_root, it["src"])
            exp = extract_and_expand_file(src_p)
            out_p = os.path.join(lab_root, subdir, f"v01_p{it['page']:03d}.tex")
            open(out_p, "w", encoding="utf-8").write(exp)
            it2 = dict(it)
            it2["canon_tex"] = out_p
            it2["canon_chars"] = len(exp)
            out_items.append(it2)
        json.dump(out_items, open(os.path.join(lab_root, f"{split_name}.json"), "w", encoding="utf-8"), indent=2)

    rem_macros = Counter()
    for fn in glob.glob(os.path.join(lab_root, "bench10_gold", "*.tex")):
        txt = open(fn, encoding="utf-8").read()
        for m in re.findall(r"\\([A-Za-z]+)", txt):
            if m not in STD_LATEX:
                rem_macros[m] += 1
    print("Remaining non-standard macros in bench10_gold after expansion:", rem_macros.most_common(20))

    print("\n=== HONEST MACRO-EXPANDED CANONICAL SCORES ON BENCH10 ===")
    pred_root = r"C:\Users\Floris\Documents\elf_workshop_20261225\cayley_lab\bench10\preds"
    scores_all = {}
    for model_name in ["tesseract", "texocr_rl", "dots_mocr_zs"]:
        sc = score_prediction_dir(os.path.join(pred_root, model_name), b10_manifest, os.path.join(lab_root, "bench10_gold"))
        scores_all[model_name] = sc
        print(f"  {model_name:14s}: cer_canon={sc['cer_canon']*100:5.2f}% | math_cer={sc['math_cer']*100:5.2f}% | "
              f"w_rec={sc['word_rec']*100:5.2f}% | greek_err={sc['greek_err']}/{sc['greek_ref']} | deltas={sc['math_deltas']}")

    print("\n=== DOTS.MOCR ZERO-SHOT PER-PAGE TRUE SCORES ===")
    for pp in scores_all["dots_mocr_zs"]["per_page"]:
        print(f"  p.{pp['page']:03d}: cer={pp['cer_canon']*100:5.2f}% math_cer={pp['math_cer']*100:5.2f}% "
              f"w_rec={pp['word_rec']*100:5.1f}% greek={pp['greek_err']}/{pp['greek_ref']} deltas={pp['deltas']}")

    print("\n=== SAMPLE REAL DIFFS (dots_mocr_zs vs macro-expanded gold on p.001, p.003, worst) ===")
    worst_pg = max(scores_all["dots_mocr_zs"]["per_page"], key=lambda x: x["cer_canon"])["page"]
    for pg in [1, 3, worst_pg]:
        g = canonicalize_for_scoring(open(os.path.join(lab_root, "bench10_gold", f"v01_p{pg:03d}.tex"), encoding="utf-8").read())
        h = canonicalize_for_scoring(open(os.path.join(pred_root, "dots_mocr_zs", f"v01_p{pg:03d}.tex"), encoding="utf-8").read())
        sm = SequenceMatcher(None, g, h, autojunk=False)
        diffs = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                diffs.append((tag, g[max(0,i1-15):min(len(g),i2+15)], h[max(0,j1-15):min(len(h),j2+15)]))
        print(f"\n--- p.{pg:03d} ({len(diffs)} edit hunks, first 10) ---")
        for tag, gs, hs in diffs[:10]:
            print(f"  [{tag:7s}] GOLD: {gs!r}\n            HYP : {hs!r}")
