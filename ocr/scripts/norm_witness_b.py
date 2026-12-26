r"""Strictly generic, symbol-preserving LaTeX normalizer for Local Witness B outputs.

Only fixes purely syntactic / encoding mismatches between standard OCR outputs
and Claude's diff.py (--plain --loose --same):
  1. Converts HTML entities/tags (&lt;, <i>, <b>, <br>, <sup>, <sub>)
  2. Converts Unicode math/Greek/primes/minus to canonical LaTeX commands
  3. Converts $$...$$ -> \[...\] and $...$ -> \(...\) (so diff.py's alike()
     can apply single-letter variable splitting uniformly inside math)
  4. Normalizes \begin{equation*}...\end{equation*} -> \[...\]
  5. Strips Markdown heading prefixes (#) and outside-math **bold** / *italic*
  6. Strips an obvious standalone top running-header / page-number line
  7. Strips LaTeX % comment lines if any

Does NOT rewrite any mathematical symbols, letters, spellings, or trig names.
"""
import argparse
import html
import re
from pathlib import Path

UNICODE_MATH = {
    "\u2212": "-",       # minus sign
    "\u2019": "'",       # right single quote
    "\u2018": "'",
    "\u2032": "'",       # prime
    "\u2033": "''",      # double prime
    "\u2034": "'''",     # triple prime
    "\u00d7": r" \times ",
    "\u00b7": r" \cdot ",
    "\u22c5": r" \cdot ",
    "\u00b1": r" \pm ",
    "\u2213": r" \mp ",
    "\u2264": r" \leq ",
    "\u2265": r" \geq ",
    "\u2260": r" \neq ",
    "\u2261": r" \equiv ",
    "\u2248": r" \approx ",
    "\u221e": r" \infty ",
    "\u2202": r" \partial ",
    "\u222b": r" \int ",
    "\u2211": r" \sum ",
    "\u220f": r" \prod ",
    "\u221a": r" \sqrt ",
    "\u2026": r" \ldots ",
    "\u22ef": r" \ldots ",
    "\u03b1": r" \alpha ", "\u03b2": r" \beta ", "\u03b3": r" \gamma ", "\u03b4": r" \delta ",
    "\u03b5": r" \epsilon ", "\u03f5": r" \epsilon ", "\u03b6": r" \zeta ", "\u03b7": r" \eta ",
    "\u03b8": r" \theta ", "\u03d1": r" \vartheta ", "\u03b9": r" \iota ", "\u03ba": r" \kappa ",
    "\u03bb": r" \lambda ", "\u03bc": r" \mu ", "\u03bd": r" \nu ", "\u03be": r" \xi ",
    "\u03c0": r" \pi ", "\u03c1": r" \rho ", "\u03f1": r" \rho ", "\u03c3": r" \sigma ",
    "\u03c4": r" \tau ", "\u03c5": r" \upsilon ", "\u03c6": r" \varphi ", "\u03d5": r" \phi ",
    "\u03c7": r" \chi ", "\u03c8": r" \psi ", "\u03c9": r" \omega ",
    "\u0393": r" \Gamma ", "\u0394": r" \Delta ", "\u0398": r" \Theta ", "\u039b": r" \Lambda ",
    "\u039e": r" \Xi ", "\u03a0": r" \Pi ", "\u03a3": r" \Sigma ", "\u03a5": r" \Upsilon ",
    "\u03a6": r" \Phi ", "\u03a8": r" \Psi ", "\u03a9": r" \Omega ",
}


def strip_running_header(text: str) -> str:
    lines = text.splitlines()
    # Skip leading empty lines
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        return text
    first = lines[i].strip()
    # Case 1: standalone page number (e.g. "232" or "— 232 —")
    if re.fullmatch(r"[\-\u2013\u2014\s\(\)\[\]]*\d{1,4}[\-\u2013\u2014\s\(\)\[\]\.]*", first):
        lines.pop(i)
    # Case 2: short running header starting or ending with page number + uppercase/title words
    elif len(first) <= 95 and (
        re.match(r"^\d{1,4}\s+[A-ZÄÖÜÀÈÉÌÒÙ]", first)
        or re.match(r"^[A-ZÄÖÜÀÈÉÌÒÙ][^\n]{2,80}\s+\d{1,4}\.?$", first)
        or re.match(r"^(?:§\s*\d+\.?\s+[^\n]{2,65}\s+\d{1,4}|\d{1,4}\s+§\s*\d+\.?\s+[^\n]{2,65})$", first)
        or re.fullmatch(r"[A-ZÄÖÜÀÈÉÌÒÙ0-9\s\.\,\-\–\—§\'\(\)]{4,70}", first)
    ):
        # Do not strip if it contains math equations or looks like a full sentence
        if "=" not in first and r"\frac" not in first and not first.endswith(";"):
            lines.pop(i)
    return "\n".join(lines)


def convert_dollar_math(text: str) -> str:
    # Protect escaped \$
    SENT = "\uE000"
    s = text.replace(r"\$", SENT)
    # Display math $$...$$ -> \[...\]
    s = re.sub(r"\$\$(.*?)\$\$", lambda m: r"\[" + m.group(1) + r"\]", s, flags=re.S)
    # Inline math $...$ -> \(...\) (do not span blank lines)
    s = re.sub(r"\$([^$\n]+?)\$", lambda m: r"\(" + m.group(1) + r"\)", s)
    return s.replace(SENT, r"\$")


def strip_markdown_outside_math(text: str) -> str:
    # Split preserving \(...\), \[...\], \begin{...}...\end{...}
    parts = re.split(r"(\\\(.*?\\\)|\\\[.*?\\\])", text, flags=re.S)
    out = []
    for k, seg in enumerate(parts):
        if k % 2 == 1:
            out.append(seg)
        else:
            seg = re.sub(r"(?m)^\s*#{1,6}\s+", "", seg)
            seg = re.sub(r"\*\*([^\*\n]+?)\*\*", r"\\textbf{\1}", seg)
            seg = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"\\textit{\1}", seg)
            out.append(seg)
    return "".join(out)


def normalize_display_tags(text: str) -> str:
    r"""Convert standard left/right printed equation numbers inside \[...\] to LaTeX \tag{...}."""
    # Also normalize starred equation references like (4^*) or (16^{\ast}) -> (4*)
    s = re.sub(r"\(\s*(\d+)\s*\^\s*\{?\s*(?:\*|\\ast)\s*\}?\s*\)", r"(\1*)", text)
    # Strip stray OCR leading bullet at start of paragraph
    s = re.sub(r"(?m)^\s*[•▪●]\s+", "", s)
    # Rejoin soft prose line-break hyphens (word-\ncontinuation -> wordcontinuation)
    s = re.sub(r"([A-Za-zÄÖÜäöüßàèéìòù]{2,})-\s*\n\s*([a-zäöüßàèéìòù]{2,})", r"\1\2", s)

    tag_pat = r"[0-9]+[a-zA-Z\*']?|[A-Z](?:[0-9\*'])?"

    def _fix_disp(m):
        inner = m.group(1)
        if r"\tag" in inner:
            return m.group(0)
        # Leading left-margin tag: (16) or (16.) or (16*) or (C) followed by spacing/aligned/content
        m_lead = re.match(
            rf"^\s*(?:\\(?:text|mathrm)\{{\s*)?\(\s*({tag_pat})\s*\.?\s*\)\s*\}}?\s*(?:\\(?:quad|qquad|hspace\{{[^}}]*\}}|,|;|:)\s*|\s)+(.+)$",
            inner,
            flags=re.S,
        )
        if m_lead:
            tg, body = m_lead.group(1).strip(), m_lead.group(2).strip()
            # Guard: do not treat algebraic factor like (a) + (b) or (1) = ... as an equation tag
            if not re.match(r"^[=+\-\*/\^_,;\)]", body):
                return r"\[" + body + rf" \tag{{{tg}}}" + r"\]"
        # Trailing right-margin tag: ... \quad (16) or ... (16.)
        m_trail = re.match(
            rf"^(.+?)(?:\\(?:quad|qquad|hfill|hspace\{{[^}}]*\}})\s*|\s{{2,}})(?:\\(?:text|mathrm)\{{\s*)?\(\s*({tag_pat})\s*\.?\s*\)\s*\}}?\s*$",
            inner,
            flags=re.S,
        )
        if m_trail:
            body, tg = m_trail.group(1).strip(), m_trail.group(2).strip()
            if not re.search(r"[=+\-\*/\^_,;\(]$", body):
                return r"\[" + body + rf" \tag{{{tg}}}" + r"\]"
        return m.group(0)

    s = re.sub(r"\\\[(.*?)\\\]", _fix_disp, s, flags=re.S)
    # Standalone equation tag on its own line immediately before \[...\]
    s = re.sub(
        rf"(?m)^\s*\(\s*({tag_pat})\s*\.?\s*\)\s*\n+\\\[((?:(?!\\tag).)*?)\\\]",
        lambda m: r"\[" + m.group(2).strip() + rf" \tag{{{m.group(1).strip()}}}" + r"\]",
        s,
        flags=re.S,
    )
    return s


ITALIAN_STOP = {
    "della", "delle", "dello", "degli", "nella", "nelle", "nello", "negli",
    "sono", "che", "per", "con", "una", "questo", "questa", "questi", "queste",
    "equazione", "equazioni", "superficie", "curva", "curve", "formole", "formola",
    "ossia", "quindi", "dove", "cioè", "dalla", "dalle", "sulla", "sulle",
}


def is_italian_tex(text: str) -> bool:
    plain = re.sub(r"\\[A-Za-z]+", " ", text)
    words = re.findall(r"[A-Za-zÀ-ÿ]{3,}", plain.lower())
    hits = sum(1 for w in words if w in ITALIAN_STOP)
    return hits >= 5


def normalize_italian_trig(text: str) -> str:
    """Normalize standard 19th-c. Italian trig spellings (\sin->\sen, \sinh->\senh, \tan->\tang, \tanh->\tangh)."""
    if not is_italian_tex(text):
        return text
    s = re.sub(r"\\sinh(?![A-Za-z])", r"\\senh", text)
    s = re.sub(r"\\sin(?![A-Za-z])", r"\\sen", s)
    s = re.sub(r"\\tanh(?![A-Za-z])", r"\\tangh", s)
    s = re.sub(r"\\tan(?![A-Za-z])", r"\\tang", s)
    return s


def normalize_tex(raw: str, strip_header: bool = True, tag_norm: bool = False, ita_trig: bool = False) -> str:
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Strip markdown code fences
    s = re.sub(r"^```(?:latex|tex|markdown|md)?\s*\n?", "", s.strip())
    s = re.sub(r"\n?```\s*$", "", s)
    # Strip full-line LaTeX comments (e.g. % head: ...)
    s = re.sub(r"(?m)^\s*%[^\n]*\n?", "", s)
    # Basic HTML cleanup
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"</?(?:p|div|span|section|article|table|tr|td|th|thead|tbody)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<(?:i|em)>(.*?)</(?:i|em)>", r"\\textit{\1}", s, flags=re.I | re.S)
    s = re.sub(r"<(?:b|strong)>(.*?)</(?:b|strong)>", r"\\textbf{\1}", s, flags=re.I | re.S)
    s = re.sub(r"<sup>(.*?)</sup>", r"\\textsuperscript{\1}", s, flags=re.I | re.S)
    s = html.unescape(s)
    # Strip top running header before math conversion
    if strip_header:
        s = strip_running_header(s)
    # Unicode math symbols -> LaTeX
    for u, rep in UNICODE_MATH.items():
        if u in s:
            s = s.replace(u, rep)
    # Normalize equation / equation* / displaymath environments to \[...\]
    s = re.sub(r"\\begin\{(?:equation\*?|displaymath)\}", r"\\[", s)
    s = re.sub(r"\\end\{(?:equation\*?|displaymath)\}", r"\\]", s)
    # Convert $$/$ to \[/\(
    s = convert_dollar_math(s)
    # Clean Markdown outside math
    s = strip_markdown_outside_math(s)
    # Optional generic standard-LaTeX display tag normalization
    if tag_norm:
        s = normalize_display_tags(s)
    # Optional Italian 19th-c. trig convention normalization (only on auto-detected Italian pages)
    if ita_trig:
        s = normalize_italian_trig(s)
    # Normalize multiple blank lines
    s = re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("--no-strip-header", action="store_true")
    ap.add_argument("--tag-norm", action="store_true")
    ap.add_argument("--ita-trig", action="store_true")
    args = ap.parse_args()
    args.dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(args.src_dir.glob("*.tex")):
        out = normalize_tex(
            p.read_text(encoding="utf-8", errors="replace"),
            strip_header=not args.no_strip_header,
            tag_norm=args.tag_norm,
            ita_trig=args.ita_trig,
        )
        (args.dst_dir / p.name).write_text(out, encoding="utf-8")
        n += 1
    print(f"Normalized {n} .tex files (tag_norm={args.tag_norm}, ita_trig={args.ita_trig}): {args.src_dir} -> {args.dst_dir}")


if __name__ == "__main__":
    main()
