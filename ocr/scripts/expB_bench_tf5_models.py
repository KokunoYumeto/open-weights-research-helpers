"""Experiment B: Unified zero-shot Cayley OCR benchmark for transformers 5.x models.

Supports:
  - lighton2  : lightonai/LightOnOCR-2-1B (1B, Mistral3/Pixtral architecture — fast distinct witness!)
  - paddle15  : PaddlePaddle/PaddleOCR-VL-1.5 (0.9B, ERNIE+NaViT — fast distinct witness!)
  - glm_ocr   : zai-org/GLM-OCR (0.9B, CogViT+GLM — fast distinct witness!)
  - chandra2  : datalab-to/chandra-ocr-2 (5.3B, Qwen3.5 hybrid — our Lie winner!)
  - lighton3  : lightonai/LightOnOCR-3-4B (4.5B, Qwen3.5 hybrid — 2026 flagship!)
  - unimumer_blocks : phxember/Uni-MuMER-Qwen3.5-4B on native-DPI bench10 display blocks!

Scores every model with our exact macro-expanded math-spacing-invariant canonical evaluator
on BOTH bench10 (10 Vol. I pages) and v2_unseen_test (12 unseen Vol. II pages).
"""
import argparse
import gc
import html
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag
import torch
from PIL import Image

CHANDRA_PROMPT = """OCR this image to HTML, arranged as layout blocks. Each layout block should be a div with the data-bbox attribute representing the bounding box of the block in x0 y0 x1 y1 format. Bboxes are normalized 0-1000. The data-label attribute is the label for the block. Use the following labels:
- Caption
- Footnote
- Equation-Block
- List-Group
- Page-Header
- Page-Footer
- Image
- Section-Header
- Table
- Text
- Complex-Block
- Code-Block
- Form
- Table-Of-Contents
- Figure
- Chemical-Block
- Diagram
- Bibliography
- Blank-Page

* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Text: join lines together properly into paragraphs using <p>...</p> tags. Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret. Reading order should be correct and natural."""


def _html_node_to_tex(node) -> str:
    if isinstance(node, NavigableString):
        return html.unescape(str(node))
    if not isinstance(node, Tag):
        return ""
    name = node.name.lower()
    if name == "math":
        inner = html.unescape(node.get_text()).strip()
        disp = (node.get("display") or "").lower()
        if disp == "block":
            if inner.startswith(r"\begin{") or inner.startswith(r"\[") or inner.startswith("$$"):
                return f"\n{inner}\n"
            return f"\n\\[ {inner} \\]\n"
        if inner.startswith("$") and inner.endswith("$"):
            return inner
        return f"${inner}$"
    if name == "br":
        return "\n"
    inner = "".join(_html_node_to_tex(c) for c in node.children)
    if name in ("i", "em"):
        s = inner.strip()
        return f"\\textit{{{s}}}" if s else ""
    if name in ("b", "strong"):
        s = inner.strip()
        return f"\\textbf{{{s}}}" if s else ""
    if name in ("p", "h1", "h2", "h3", "h4", "h5", "h6", "li"):
        return inner.strip() + "\n\n"
    return inner


def clean_chandra(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"^```(?:html)?\s*\n?", "", s)
    s = re.sub(r"\n?```\s*$", "", s)
    soup = BeautifulSoup(s, "html.parser")
    divs = soup.find_all("div", attrs={"data-label": True}, recursive=False)
    if not divs:
        divs = soup.find_all("div", attrs={"data-label": True})
    if not divs:
        return re.sub(r"\n{3,}", "\n\n", _html_node_to_tex(soup)).strip() + "\n"
    out = []
    for d in divs:
        label = (d.get("data-label") or "").strip()
        tex = _html_node_to_tex(d).strip()
        if not tex:
            continue
        if label in ("Page-Header", "Page-Footer"):
            continue
        if label == "Equation-Block":
            if not (tex.startswith(r"\[") or tex.startswith("$$") or tex.startswith(r"\begin{")):
                tex = r"\[ " + (tex[1:-1].strip() if tex.startswith("$") and tex.endswith("$") else tex) + r" \]"
        out.append(tex)
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(out)).strip() + "\n"

sys.path.insert(0, r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\scripts")
from cayley_canon import extract_math_tokens, GREEK_PAT, lev_dist
from expC_finetune_cayley_ocr import semantic_normalize

HF_LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\hf_models")
HF_F = Path(r"F:\user\Documents\ag_reader\gemini\hf_models")
DATA_ROOT = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\cayley_full_canon")
OUT_ROOT = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\expB_zeroshot")


def resize_max(img: Image.Image, max_side: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    sc = max_side / float(max(w, h))
    return img.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), Image.Resampling.LANCZOS)


def score_pages(items: list[dict], pred_dir: Path, times: list[float], toks: list[int], peak_alloc: float, peak_res: float) -> dict:
    tot_ed = tot_len = tot_gref = tot_gerr = tot_wm = tot_wr = 0
    tot_deltas = Counter()
    per_page = []

    for it, dt, nt in zip(items, times, toks):
        key = f"v{it['vol']:02d}_p{it['page']:03d}"
        g = semantic_normalize(Path(it["tex"]).read_text(encoding="utf-8"))
        h_raw = (pred_dir / f"{key}.tex").read_text(encoding="utf-8", errors="replace")
        h = semantic_normalize(h_raw)
        ed = lev_dist(g, h)
        tot_ed += ed
        tot_len += len(g)

        gg, hg = Counter(GREEK_PAT.findall(g)), Counter(GREEK_PAT.findall(h))
        g_ref = sum(gg.values())
        g_err = sum((gg - hg).values()) + sum((hg - gg).values())
        tot_gref += g_ref
        tot_gerr += g_err

        gm, hm = extract_math_tokens(g), extract_math_tokens(h)
        deltas = {k: abs(gm[k] - hm[k]) for k in gm}
        for k, v in deltas.items():
            tot_deltas[k] += v

        def words(s):
            return re.findall(r"[a-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", s).lower())

        gw, hw = Counter(words(g)), Counter(words(h))
        wm = sum((gw & hw).values())
        tot_wm += wm
        tot_wr += sum(gw.values())

        per_page.append({
            "key": key, "sec": round(dt, 2), "tok": nt,
            "sem_cer": round(ed / max(1, len(g)), 4),
            "word_rec": round(wm / max(1, sum(gw.values())), 4),
            "greek_err": g_err, "greek_ref": g_ref, "deltas": deltas,
        })

    return {
        "n_pages": len(items),
        "avg_sec_per_page": round(sum(times) / max(1, len(times)), 2),
        "peak_vram_alloc_gb": round(peak_alloc, 2),
        "peak_vram_res_gb": round(peak_res, 2),
        "sem_cer": round(tot_ed / max(1, tot_len), 4),
        "word_rec": round(tot_wm / max(1, tot_wr), 4),
        "greek_err": tot_gerr,
        "greek_ref": tot_gref,
        "math_deltas": dict(tot_deltas),
        "per_page": per_page,
    }


def load_model_and_runner(kind: str):
    device = "cuda:0"
    dtype = torch.bfloat16

    if kind == "lighton2":
        from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
        mpath = str(HF_LAB / "lightonai__LightOnOCR-2-1B")
        proc = LightOnOcrProcessor.from_pretrained(mpath)
        model = LightOnOcrForConditionalGeneration.from_pretrained(mpath, dtype=dtype, attn_implementation="sdpa", use_kernels=False).to(device).eval()

        def run_one(pil: Image.Image, max_tok: int = 2048):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}]}]
            inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            inp = {k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device) for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False)
            gen = out[0, in_len:]
            txt = proc.decode(gen, skip_special_tokens=True)
            return txt, int(len(gen))

        return model, run_one, 1540

    if kind in ("paddle15", "paddle15_blocks"):
        from transformers import PaddleOCRVLForConditionalGeneration, AutoProcessor
        mpath = str(HF_LAB / "PaddlePaddle__PaddleOCR-VL-1.5")
        proc = AutoProcessor.from_pretrained(mpath)
        model = PaddleOCRVLForConditionalGeneration.from_pretrained(mpath, dtype=dtype, device_map="cuda:0", attn_implementation="sdpa", use_kernels=False).eval()

        def run_one(pil: Image.Image, max_tok: int = 2048):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": "OCR:"}]}]
            p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[p_txt], images=[pil], return_tensors="pt").to(device)
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False)
            gen = out[0, in_len:]
            txt = proc.decode(gen, skip_special_tokens=True)
            return txt, int(len(gen))

        return model, run_one, 1536

    if kind in ("glm_ocr", "glm_ocr_blocks"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        mpath = str(HF_LAB / "zai-org__GLM-OCR")
        proc = AutoProcessor.from_pretrained(mpath, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(mpath, dtype=dtype, device_map="cuda:0", attn_implementation="sdpa", use_kernels=False, trust_remote_code=True).eval()

        def run_one(pil: Image.Image, max_tok: int = 2048):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": "Text Recognition:"}]}]
            inp = proc.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
            inp.pop("token_type_ids", None)
            inp = {k: v.to(device) for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False)
            gen = out[0, in_len:]
            txt = proc.decode(gen, skip_special_tokens=True)
            return txt, int(len(gen))

        return model, run_one, 1536

    if kind in ("chandra2", "lighton3"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        mpath = str(HF_LAB / ("datalab-to__chandra-ocr-2" if kind == "chandra2" else "lightonai__LightOnOCR-3-4B"))
        proc = AutoProcessor.from_pretrained(mpath)
        model = AutoModelForImageTextToText.from_pretrained(mpath, dtype=dtype, device_map="cuda:0", attn_implementation="sdpa", use_kernels=False).eval()

        eos_ids = []
        for cand in (
            getattr(model.generation_config, "eos_token_id", None),
            getattr(proc.tokenizer, "eos_token_id", None),
            proc.tokenizer.convert_tokens_to_ids("<|im_end|>"),
            proc.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        ):
            if isinstance(cand, int) and cand >= 0 and cand not in eos_ids:
                eos_ids.append(cand)
            elif isinstance(cand, (list, tuple)):
                for x in cand:
                    if isinstance(x, int) and x >= 0 and x not in eos_ids:
                        eos_ids.append(x)

        def run_one(pil: Image.Image, max_tok: int = 3072):
            if kind == "lighton3":
                conv = [{"role": "user", "content": [{"type": "image", "image": pil}]}]
            else:
                conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": CHANDRA_PROMPT}]}]
            p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[p_txt], images=[pil], return_tensors="pt")
            inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, eos_token_id=eos_ids or None)
            gen = out[0, in_len:]
            raw_txt = proc.decode(gen, skip_special_tokens=True)
            txt = clean_chandra(raw_txt) if kind == "chandra2" else raw_txt
            return txt, int(len(gen))

        return model, run_one, 1536

    if kind == "unimumer_blocks":
        from transformers import AutoModelForImageTextToText, AutoProcessor
        mpath = str(HF_F / "phxember__Uni-MuMER-Qwen3.5-4B")
        proc = AutoProcessor.from_pretrained(mpath)
        model = AutoModelForImageTextToText.from_pretrained(mpath, dtype=dtype, device_map="cuda:0", attn_implementation="sdpa", use_kernels=False).eval()
        eos_ids = [x for x in [proc.tokenizer.eos_token_id, proc.tokenizer.convert_tokens_to_ids("<|im_end|>")] if isinstance(x, int) and x >= 0]

        def run_one(pil: Image.Image, max_tok: int = 1024):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": "Convert this mathematical expression image to LaTeX."}]}]
            p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[p_txt], images=[pil], return_tensors="pt")
            inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, eos_token_id=eos_ids or None)
            gen = out[0, in_len:]
            txt = proc.decode(gen, skip_special_tokens=True)
            return txt, int(len(gen))

        return model, run_one, 1024

    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["v1_bench10", "v2_unseen_test"])
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_res = {}
    summary_p = OUT_ROOT / "expB_summary.json"
    if summary_p.exists():
        all_res = json.loads(summary_p.read_text(encoding="utf-8"))

    for kind in args.models:
        print(f"\n================ BENCHMARKING: {kind} ================", flush=True)
        t_load = time.perf_counter()
        try:
            model, run_one, default_side = load_model_and_runner(kind)
        except Exception as e:
            print(f"FAILED TO LOAD {kind}: {type(e).__name__}: {e}", flush=True)
            all_res[kind] = {"error": f"{type(e).__name__}: {e}"}
            summary_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
            continue
        load_sec = time.perf_counter() - t_load
        print(f"Loaded {kind} in {load_sec:.1f}s | vram={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

        if kind in ("unimumer_blocks", "paddle15_blocks", "glm_ocr_blocks"):
            mf = json.loads(Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\data\bench10_display_eval\manifest.json").read_text(encoding="utf-8"))
            b10_items = json.loads((DATA_ROOT / "v1_bench10.json").read_text(encoding="utf-8"))
            pred_dir = OUT_ROOT / kind / "v1_bench10"
            pred_dir.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            times, toks = [], []
            for it, m_rec in zip(b10_items, mf):
                t0 = time.perf_counter()
                parts = []
                n_t = 0
                for b in m_rec["blocks"]:
                    pil = resize_max(Image.open(b["path"]), 1536 if kind != "unimumer_blocks" else 1024)
                    txt, nt = run_one(pil, max_tok=768)
                    parts.append(txt.strip())
                    n_t += nt
                dt = time.perf_counter() - t0
                key = f"v{it['vol']:02d}_p{it['page']:03d}"
                (pred_dir / f"{key}.tex").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
                times.append(dt)
                toks.append(n_t)
                print(f"  {key} ({len(m_rec['blocks'])} blks): {dt:.1f}s, {n_t} tok", flush=True)
            sc = score_pages(b10_items, pred_dir, times, toks, torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9)
            all_res[kind] = {"load_sec": round(load_sec, 1), "v1_bench10": sc}
            print(f"RESULT {kind} v1_bench10: sem_cer={sc['sem_cer']*100:.2f}% | w_rec={sc['word_rec']*100:.2f}% | greek={sc['greek_err']}/{sc['greek_ref']} | {sc['avg_sec_per_page']}s/pg", flush=True)
        else:
            all_res[kind] = {"load_sec": round(load_sec, 1)}
            for sp_name in args.splits:
                items = json.loads((DATA_ROOT / f"{sp_name}.json").read_text(encoding="utf-8"))
                pred_dir = OUT_ROOT / kind / sp_name
                pred_dir.mkdir(parents=True, exist_ok=True)
                torch.cuda.reset_peak_memory_stats()
                times, toks = [], []
                for idx, it in enumerate(items, 1):
                    pil = resize_max(Image.open(it["image"]), default_side)
                    t0 = time.perf_counter()
                    txt, nt = run_one(pil, max_tok=2048)
                    dt = time.perf_counter() - t0
                    key = f"v{it['vol']:02d}_p{it['page']:03d}"
                    (pred_dir / f"{key}.tex").write_text(txt.strip() + "\n", encoding="utf-8")
                    times.append(dt)
                    toks.append(nt)
                    print(f"  [{sp_name} {idx:2d}/{len(items)}] {key}: {dt:5.1f}s | {nt:4d} tok | {len(txt):4d} chars", flush=True)
                sc = score_pages(items, pred_dir, times, toks, torch.cuda.max_memory_allocated() / 1e9, torch.cuda.max_memory_reserved() / 1e9)
                all_res[kind][sp_name] = sc
                print(
                    f"RESULT {kind} {sp_name}: sem_cer={sc['sem_cer']*100:.2f}% | w_rec={sc['word_rec']*100:.2f}% | "
                    f"greek={sc['greek_err']}/{sc['greek_ref']} | {sc['avg_sec_per_page']}s/pg | vram={sc['peak_vram_alloc_gb']}/{sc['peak_vram_res_gb']}GB",
                    flush=True,
                )

        summary_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
