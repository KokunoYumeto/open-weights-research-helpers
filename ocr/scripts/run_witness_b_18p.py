"""Strictly blind 18-page Local Witness B benchmark runner.

Runs open-weight local GPU OCR/VLM models on the 18 benchmark scan PNGs
(C:/Users/Floris/Documents_bulk/gemini_transcription_pilot_20261225/{scans,pack_b/scans,pack_c/scans})
without touching gold/ or reads/.

Saves per-model raw outputs + parsed .tex files + exact timing & peak VRAM telemetry under:
  C:/Users/Floris/Documents/local_math_ocr_lab_20261225/results/witness_b_18p/<model_tag>/

Run tf5 models with:
  C:/Users/Floris/Documents/local_math_ocr_lab_20261225/.venv_tf5/Scripts/python.exe scripts/run_witness_b_18p.py --models glm_ocr glm_ocr_blocks lighton2 paddle15 lighton3_4bit chandra2

Run tf4 models with:
  C:/Users/Floris/miniconda3/envs/ocr_consolidate/python.exe scripts/run_witness_b_18p.py --models dots_mocr texocr_rl qwen3_vl_8b_4bit
"""
import argparse
import gc
import html
import json
import os
import re
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from bs4 import BeautifulSoup, NavigableString, Tag
from PIL import Image

PILOT_ROOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
OUT_ROOT = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\witness_b_18p")
HF_LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\hf_models")
HF_F = Path(r"F:\user\Documents\ag_reader\gemini\hf_models")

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

DOTS_PROMPT = """Please output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.

1. Bbox format: [x1, y1, x2, y2]

2. Layout Categories: The possible categories are ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].

3. Text Extraction & Formatting Rules:
    - Picture: For the 'Picture' category, the text field should be omitted.
    - Formula: Format its text as LaTeX.
    - Table: Format its text as HTML.
    - All Others (Text, Title, etc.): Format their text as Markdown.

4. Constraints:
    - The output text must be the original text from the image, with no translation.
    - All layout elements must be sorted according to human reading order.

5. Final Output: The entire output must be a single JSON object.
"""

TEXOCR_PROMPT = "Convert this document page image into compilable LaTeX code. "

GENERIC_DIPLOMATIC_PROMPT = (
    "Transcribe this scanned historical mathematics book page literally into standard LaTeX.\n"
    "Rules:\n"
    "- Transcribe the exact printed characters verbatim, including original language, spelling, accents, and any typographical misprints; do not silently correct or modernize.\n"
    "- Use \\(...\\) for inline math and \\[...\\] for display math.\n"
    "- Preserve every mathematical symbol, Greek/Fraktur letter, prime, subscript, superscript, sign, and differential exactly as printed.\n"
    "- Omit the running page header and page number at the top margin.\n"
    "- Output ONLY the LaTeX body text without markdown fences or commentary."
)


def list_18_scans() -> list[tuple[str, Path]]:
    items = []
    for sub in ("scans", r"pack_b\scans", r"pack_c\scans"):
        for p in sorted((PILOT_ROOT / sub).glob("*.png")):
            if p.stem.endswith("a") or p.stem.endswith("b"):
                continue
            items.append((p.stem, p))
    assert len(items) == 18, f"Expected 18 scans, got {len(items)}"
    return items


def trim_margins(pil: Image.Image, pad: int = 24) -> Image.Image:
    """Trim empty white margins around the printed page area so vision tokens focus on ink."""
    rgb = pil.convert("RGB")
    arr = np.asarray(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    mask = gray < 235
    ys, xs = np.where(mask)
    if len(ys) < 100:
        return rgb
    h, w = gray.shape
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad)
    return rgb.crop((x0, y0, x1, y1))


def resize_max(img: Image.Image, max_side: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    sc = max_side / float(max(w, h))
    return img.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), Image.Resampling.LANCZOS)


def slice_disjoint_bands(pil: Image.Image, target_bands: int = 2, max_band_h: int = 0) -> list[Image.Image]:
    """Slice a trimmed page into disjoint horizontal bands strictly at white-space valleys."""
    trimmed = trim_margins(pil, pad=20)
    arr = np.asarray(trimmed)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    # Row ink count (ignore tiny 1-2px dust specks)
    row_ink = (gray < 215).sum(axis=1)
    is_blank = row_ink <= max(2, int(0.0015 * w))

    # Find blank runs (gaps between lines)
    gaps = []
    in_gap = False
    g_start = 0
    for y in range(h):
        if is_blank[y] and not in_gap:
            in_gap = True
            g_start = y
        elif not is_blank[y] and in_gap:
            in_gap = False
            if y - g_start >= 4:
                gaps.append((g_start, y, (g_start + y) // 2, y - g_start))
    if not gaps:
        return [trimmed]

    if max_band_h > 0:
        # Multi-block slicing: cut at widest gap before each max_band_h window
        cuts = [0]
        cur = 0
        while h - cur > max_band_h:
            lo = cur + int(0.55 * max_band_h)
            hi = min(h - 60, cur + max_band_h)
            cands = [g for g in gaps if lo <= g[2] <= hi]
            if not cands:
                cands = [g for g in gaps if cur + 150 <= g[2] <= min(h - 40, cur + int(1.35 * max_band_h))]
            if not cands:
                break
            # Prefer widest vertical gap near target height
            best = max(cands, key=lambda g: (g[3], -abs(g[2] - (cur + int(0.85 * max_band_h)))))
            cuts.append(best[2])
            cur = best[2]
        cuts.append(h)
    else:
        # Target K roughly equal disjoint bands
        cuts = [0]
        for k in range(1, target_bands):
            target_y = int(round(h * k / target_bands))
            lo = max(cuts[-1] + 150, target_y - int(0.15 * h))
            hi = min(h - 150, target_y + int(0.15 * h))
            cands = [g for g in gaps if lo <= g[2] <= hi]
            if not cands:
                cands = [g for g in gaps if cuts[-1] + 100 <= g[2] <= h - 100]
            if cands:
                # Score: wide gap close to target_y
                best = min(cands, key=lambda g: abs(g[2] - target_y) - 3.0 * min(g[3], 40))
                cuts.append(best[2])
        cuts.append(h)

    bands = []
    for y0, y1 in zip(cuts[:-1], cuts[1:]):
        if y1 - y0 < 30:
            continue
        crop = trimmed.crop((0, max(0, y0 - 4), w, min(h, y1 + 4)))
        bands.append(crop)
    return bands if bands else [trimmed]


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


def _extract_dots_blocks(raw: str):
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*\n?", "", s)
    s = re.sub(r"\n?```\s*$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            for k in ("layout", "blocks", "elements", "items"):
                if isinstance(obj.get(k), list):
                    return obj[k]
            return [obj]
    except Exception:
        pass
    blocks = []
    decoder = json.JSONDecoder()
    idx = 0
    n = len(s)
    while idx < n:
        pos = s.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, pos)
            if isinstance(obj, dict) and ("category" in obj or "text" in obj):
                blocks.append(obj)
            idx = end
        except Exception:
            idx = pos + 1
    return blocks


def clean_dots(raw: str) -> str:
    blocks = _extract_dots_blocks(raw)
    if not blocks:
        return raw.strip() + "\n"
    out = []
    for b in blocks:
        cat = str(b.get("category", "")).strip()
        txt = str(b.get("text", "") or "").strip()
        if not txt:
            continue
        if cat in ("Page-header", "Page-footer"):
            continue
        if cat == "Formula":
            if txt.startswith("$$") or txt.startswith(r"\[") or txt.startswith(r"\begin{"):
                out.append(txt)
            elif txt.startswith("$") and txt.endswith("$") and len(txt) > 2:
                out.append(r"\[ " + txt[1:-1].strip() + r" \]")
            else:
                out.append(r"\[ " + txt + r" \]")
        else:
            out.append(txt)
    return "\n\n".join(out).strip() + "\n"


def clean_texocr(raw: str) -> str:
    t = raw.strip()
    t = re.sub(r"^```(?:latex|tex)?\s*\n?", "", t)
    t = re.sub(r"\n?```\s*$", "", t)
    m = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", t, flags=re.S)
    if m:
        t = m.group(1).strip()
    else:
        m2 = re.search(r"\\begin\{document\}(.*)", t, flags=re.S)
        if m2:
            t = m2.group(1).strip()
    t = re.sub(r"(?m)^\s*\\(?:thispagestyle|pagestyle|setcounter|maketitle)\b[^\n]*\n?", "", t)
    return t.strip() + "\n"


def load_runner(kind: str):
    device = "cuda:0"
    dtype = torch.bfloat16

    if kind in ("glm_ocr", "glm_ocr_blocks"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        mpath = str(HF_LAB / "zai-org__GLM-OCR")
        proc = AutoProcessor.from_pretrained(mpath, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            mpath, dtype=dtype, device_map=device, attn_implementation="sdpa", use_kernels=False, trust_remote_code=True
        ).eval()

        def run_one(pil: Image.Image, max_tok: int = 2560):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": "Text Recognition:"}]}]
            inp = proc.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
            inp.pop("token_type_ids", None)
            inp = {k: v.to(device) for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, max_time=90.0)
            gen = out[0, in_len:]
            txt = proc.decode(gen, skip_special_tokens=True)
            del inp, out
            return txt, txt, int(len(gen))

        return model, run_one, 1536

    if kind == "lighton2":
        from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
        mpath = str(HF_LAB / "lightonai__LightOnOCR-2-1B")
        proc = LightOnOcrProcessor.from_pretrained(mpath)
        model = LightOnOcrForConditionalGeneration.from_pretrained(
            mpath, dtype=dtype, attn_implementation="sdpa", use_kernels=False
        ).to(device).eval()

        def run_one(pil: Image.Image, max_tok: int = 2560):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}]}]
            inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            inp = {k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device) for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, max_time=90.0)
            gen = out[0, in_len:]
            txt = proc.decode(gen, skip_special_tokens=True)
            del inp, out
            return txt, txt, int(len(gen))

        return model, run_one, 1540

    if kind in ("paddle15", "paddle15_blocks"):
        from transformers import AutoProcessor, PaddleOCRVLForConditionalGeneration
        mpath = str(HF_LAB / "PaddlePaddle__PaddleOCR-VL-1.5")
        proc = AutoProcessor.from_pretrained(mpath)
        model = PaddleOCRVLForConditionalGeneration.from_pretrained(
            mpath, dtype=dtype, device_map=device, attn_implementation="sdpa", use_kernels=False
        ).eval()

        def run_one(pil: Image.Image, max_tok: int = 2560):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": "OCR:"}]}]
            p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[p_txt], images=[pil], return_tensors="pt").to(device)
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, max_time=90.0)
            gen = out[0, in_len:]
            txt = proc.decode(gen, skip_special_tokens=True)
            del inp, out
            return txt, txt, int(len(gen))

        return model, run_one, 1536

    if kind in ("lighton3_cap", "lighton3_4bit", "chandra2", "chandra2_2bands"):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        is_chandra = kind.startswith("chandra2")
        mpath = str(HF_LAB / ("datalab-to__chandra-ocr-2" if is_chandra else "lightonai__LightOnOCR-3-4B"))
        proc = AutoProcessor.from_pretrained(mpath)
        kwargs = dict(dtype=dtype, device_map=device, attn_implementation="sdpa", use_kernels=False)
        if kind == "lighton3_4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        model = AutoModelForImageTextToText.from_pretrained(mpath, **kwargs).eval()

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

        def run_one(pil: Image.Image, max_tok: int = 3584):
            if is_chandra:
                conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": CHANDRA_PROMPT}]}]
            else:
                conv = [{"role": "user", "content": [{"type": "image", "image": pil}]}]
            p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[p_txt], images=[pil], return_tensors="pt")
            inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, eos_token_id=eos_ids or None, max_time=180.0)
            gen = out[0, in_len:]
            raw_txt = proc.decode(gen, skip_special_tokens=True)
            clean_txt = clean_chandra(raw_txt) if is_chandra else raw_txt
            del inp, out
            torch.cuda.empty_cache()
            return raw_txt, clean_txt, int(len(gen))

        default_side = 1280 if kind == "lighton3_cap" else (1600 if kind == "chandra2_2bands" else 1536)
        return model, run_one, default_side

    if kind in ("dots_mocr", "dots_mocr_2bands"):
        import torch.nn.functional as F_nn
        from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
        from qwen_vl_utils import process_vision_info

        if "flash_attn" not in sys.modules:
            fa = types.ModuleType("flash_attn")
            fa.flash_attn_varlen_func = None
            sys.modules["flash_attn"] = fa
        mpath = str(HF_F / "dots-studio__dots.mocr")
        cfg = AutoConfig.from_pretrained(mpath, trust_remote_code=True)
        cfg.attn_implementation = "sdpa"
        if hasattr(cfg, "vision_config") and cfg.vision_config is not None:
            cfg.vision_config.attn_implementation = "sdpa"
        proc = AutoProcessor.from_pretrained(mpath, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            mpath, config=cfg, dtype=dtype, device_map=device, trust_remote_code=True, attn_implementation="sdpa"
        ).eval()

        v_head_dim = cfg.vision_config.embed_dim // cfg.vision_config.num_attention_heads
        rot_dim = v_head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=model.device) / rot_dim))
        model.vision_tower.rotary_pos_emb.inv_freq.copy_(inv_freq)

        def _fast_sdpa_fwd(self, hidden_states, cu_seqlens, rotary_pos_emb=None):
            seq_length = hidden_states.shape[0]
            q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            mod = sys.modules[type(self).__module__]
            q = mod.apply_rotary_pos_emb_vision(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
            k = mod.apply_rotary_pos_emb_vision(k.unsqueeze(0), rotary_pos_emb).squeeze(0)
            q, k, v = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            if len(cu_seqlens) == 2:
                out = F_nn.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
            else:
                mask = torch.zeros([1, 1, seq_length, seq_length], device=q.device, dtype=torch.bool)
                for i in range(1, len(cu_seqlens)):
                    mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
                out = F_nn.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
            return self.proj(out.squeeze(0).transpose(0, 1).reshape(seq_length, -1))

        for blk in model.vision_tower.blocks:
            blk.attn.forward = types.MethodType(_fast_sdpa_fwd, blk.attn)

        eos_ids = set()
        for cand in (
            getattr(proc.tokenizer, "eos_token_id", None),
            getattr(model.config, "eos_token_id", None),
            proc.tokenizer.convert_tokens_to_ids("<|endofassistant|>"),
            proc.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        ):
            if isinstance(cand, int) and cand >= 0:
                eos_ids.add(cand)
            elif isinstance(cand, (list, tuple)):
                eos_ids.update(int(x) for x in cand if isinstance(x, int) and x >= 0)

        def run_one(pil: Image.Image, max_tok: int = 3584):
            user_msg = {"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": DOTS_PROMPT}]}
            txt = proc.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=True)
            imgs, vids = process_vision_info([user_msg])
            inputs = proc(text=[txt], images=imgs, videos=vids, padding=True, return_tensors="pt")
            inputs.pop("mm_token_type_ids", None)
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            gen_toks = []
            with torch.inference_mode():
                out = model(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    image_grid_thw=inputs["image_grid_thw"],
                    attention_mask=inputs["attention_mask"],
                    use_cache=True,
                )
                nxt = int(out.logits[0, -1].argmax())
                pkv = out.past_key_values
                for _ in range(max_tok):
                    if nxt in eos_ids:
                        break
                    gen_toks.append(nxt)
                    out = model(
                        input_ids=torch.tensor([[nxt]], device=model.device, dtype=torch.long),
                        past_key_values=pkv,
                        use_cache=True,
                    )
                    nxt = int(out.logits[0, -1].argmax())
                    pkv = out.past_key_values
            raw_txt = proc.tokenizer.decode(gen_toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            clean_txt = clean_dots(raw_txt)
            del inputs, out, pkv
            torch.cuda.empty_cache()
            return raw_txt, clean_txt, len(gen_toks)

        return model, run_one, (1600 if kind == "dots_mocr_2bands" else 1536)

    if kind == "texocr_rl":
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        mpath = str(HF_F / "chengyewang__TexOCR-RL")
        proc = AutoProcessor.from_pretrained(mpath)
        model = Qwen3VLForConditionalGeneration.from_pretrained(mpath, dtype=dtype, device_map=device).eval()

        def run_one(pil: Image.Image, max_tok: int = 3072):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": TEXOCR_PROMPT}]}]
            p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[p_txt], images=[pil], return_tensors="pt").to(device)
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, max_time=90.0)
            gen = out[0, in_len:]
            raw_txt = proc.decode(gen, skip_special_tokens=True)
            del inp, out
            torch.cuda.empty_cache()
            return raw_txt, clean_texocr(raw_txt), int(len(gen))

        return model, run_one, 1536

    if kind == "qwen3_vl_8b_4bit":
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        mpath = str(HF_F / "Qwen__Qwen3-VL-8B-Instruct")
        proc = AutoProcessor.from_pretrained(mpath)
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            mpath, dtype=dtype, device_map=device, quantization_config=bnb
        ).eval()

        def run_one(pil: Image.Image, max_tok: int = 3072):
            conv = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": GENERIC_DIPLOMATIC_PROMPT}]}]
            p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[p_txt], images=[pil], return_tensors="pt").to(device)
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_tok, do_sample=False, max_time=90.0)
            gen = out[0, in_len:]
            raw_txt = proc.decode(gen, skip_special_tokens=True)
            clean_txt = re.sub(r"^```(?:latex|tex)?\s*\n?", "", raw_txt.strip())
            clean_txt = re.sub(r"\n?```\s*$", "", clean_txt).strip() + "\n"
            del inp, out
            torch.cuda.empty_cache()
            return raw_txt, clean_txt, int(len(gen))

        return model, run_one, 1536

    raise ValueError(f"Unknown model kind: {kind}")


def run_model_on_18(kind: str, skip_existing: bool = True):
    scans = list_18_scans()
    out_dir = OUT_ROOT / kind
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n==================== {kind} ====================", flush=True)
    t_load = time.perf_counter()
    model, run_one, default_side = load_runner(kind)
    load_sec = time.perf_counter() - t_load
    print(f"Loaded {kind} in {load_sec:.1f}s | init_alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    torch.cuda.reset_peak_memory_stats()
    meta_pages = []
    for idx, (stem, spath) in enumerate(scans, 1):
        tex_p = out_dir / f"{stem}.tex"
        raw_p = raw_dir / f"{stem}.raw.txt"
        if skip_existing and tex_p.exists() and tex_p.stat().st_size > 20:
            print(f"  [{idx:2d}/18] {stem}: SKIP (exists)", flush=True)
            continue

        orig = Image.open(spath)
        t0 = time.perf_counter()
        if kind.endswith("_blocks"):
            bands = slice_disjoint_bands(orig, max_band_h=650)
            raw_parts, clean_parts, tot_tok = [], [], 0
            for b in bands:
                bpil = resize_max(b, 1600)
                r, c, nt = run_one(bpil, max_tok=1024)
                raw_parts.append(r.strip())
                clean_parts.append(c.strip())
                tot_tok += nt
            raw_txt = "\n\n---BLOCK---\n\n".join(raw_parts)
            clean_txt = "\n\n".join(p for p in clean_parts if p) + "\n"
            n_chunks = len(bands)
        elif kind.endswith("_2bands"):
            bands = slice_disjoint_bands(orig, target_bands=2)
            raw_parts, clean_parts, tot_tok = [], [], 0
            for b in bands:
                bpil = resize_max(b, default_side)
                r, c, nt = run_one(bpil, max_tok=2560)
                raw_parts.append(r.strip())
                clean_parts.append(c.strip())
                tot_tok += nt
            raw_txt = "\n\n---BAND---\n\n".join(raw_parts)
            clean_txt = "\n\n".join(p for p in clean_parts if p) + "\n"
            n_chunks = len(bands)
        else:
            pil = resize_max(trim_margins(orig, pad=24), default_side)
            raw_txt, clean_txt, tot_tok = run_one(pil)
            n_chunks = 1
        dt = time.perf_counter() - t0
        peak_a = torch.cuda.max_memory_allocated() / 1e9
        peak_r = torch.cuda.max_memory_reserved() / 1e9

        raw_p.write_text(raw_txt, encoding="utf-8")
        tex_p.write_text(clean_txt, encoding="utf-8")
        meta_pages.append({
            "page": stem, "sec": round(dt, 2), "tok": tot_tok, "chars": len(clean_txt), "chunks": n_chunks,
            "peak_alloc_gb": round(peak_a, 2), "peak_res_gb": round(peak_r, 2),
        })
        print(
            f"  [{idx:2d}/18] {stem:8s} ({n_chunks}x) | {dt:5.1f}s | {tot_tok:4d} tok | {len(clean_txt):4d} chars | vram={peak_a:.2f}/{peak_r:.2f}GB",
            flush=True,
        )

        # Safety guard against RAM spill thrashing on 16GB GPU
        if idx == 1 and kind == "lighton3_cap" and (peak_r > 15.2 or dt > 120):
            print(f"  [GUARD] {kind} spilled VRAM ({peak_r:.2f}GB) or too slow ({dt:.1f}s) on page 1; aborting this config.", flush=True)
            break

    meta = {
        "model": kind,
        "load_sec": round(load_sec, 2),
        "n_run": len(meta_pages),
        "avg_sec_per_page": round(sum(p["sec"] for p in meta_pages) / max(1, len(meta_pages)), 2),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peak_vram_res_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "pages": meta_pages,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"DONE {kind}: avg={meta['avg_sec_per_page']}s/pg | peak_vram={meta['peak_vram_alloc_gb']}/{meta['peak_vram_res_gb']}GB",
        flush=True,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        run_model_on_18(m, skip_existing=not args.overwrite)


if __name__ == "__main__":
    main()
