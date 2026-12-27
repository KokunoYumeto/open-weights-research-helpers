r"""Experiment I: Multi-Author, Multi-Language 19th-Century Historical Mathematics ViT+LLM LoRA.

Trains dots.mocr (3B, BF16, ocr_consolidate) or chandra-ocr-2 (5.3B, BF16, .venv_tf5) on
data/multiauthor_19c_ocr/ (~1,300 verified gold pages across German, Italian, English) with:
  - STRICT ZERO LEAKAGE:
      * 0 pages from benchmark_18p
      * 0 pages from Bianchi Vol. II (trained on Bianchi Vol. III only -> B2 is 100% unseen vol!)
      * 0 pages from M2/M3/M7 (100% unseen German works!)
      * 0 pages from Hecke HE (100% unseen German author used for val!)
      * 0 pages from Cayley Vol. II (trained on Cayley Vol. I only!)
  - Margin-trimmed high-resolution inputs (trim_margins + max_side=1536) for max pixels/glyph
  - Strictly universal diplomatic LaTeX prompt (zero book/language names)
  - Model selection strictly on val.json (unseen Hecke + B3 val + Cayley V1 val)
  - Automatic post-training blind evaluation on:
      1. benchmark_18p (eval_local_witness_b.py — full-page AND optional 2-bands)
      2. val_hecke20 (unseen German author)
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageEnhance

LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
DATA_DIR = LAB / "data" / "multiauthor_19c_ocr"

sys.path.insert(0, str(LAB / "scripts"))
from wddm_gpu_guard import apply_wddm_guard, wddm_yield
sys.path.insert(0, str(PILOT))
from expC_finetune_cayley_ocr import (
    build_train_inputs,
    generate_one,
    get_lora_target_regex,
    load_base_model,
    resize_image,
    target_only_loss,
)
from run_witness_b_18p import list_18_scans, slice_disjoint_bands, trim_margins
import eval_local_witness_b as ev

MULTIAUTHOR_PROMPT = (
    "Transcribe this scanned 19th/early-20th-century mathematics book page literally into diplomatic LaTeX.\n"
    "Rules:\n"
    "- Preserve original language, spelling, accents, punctuation, and typographical misprints verbatim; do not modernize or silently correct.\n"
    "- Use \\(...\\) for inline math, \\[...\\] for display math, and \\tag{...} for equation numbers.\n"
    "- Preserve every symbol, Greek/Fraktur (\\mathfrak{...}) letter, prime, subscript, superscript, overline (\\overline{...}), fraction, determinant, sign, and differential.\n"
    "- Mark German letter-spaced emphasis with \\Sperr{...} and italic emphasis with \\emph{...}.\n"
    "- Omit the top running page header and page number."
)


def cap_image_pixels(im: Image.Image, max_side: int, max_pixels: int = 920_000) -> Image.Image:
    im = resize_image(im, max_side)
    w, h = im.size
    if w * h > max_pixels:
        sc = math.sqrt(max_pixels / float(w * h))
        im = im.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), Image.Resampling.LANCZOS)
    return im


def prep_train_img(img_path: str, rng: random.Random, max_side: int, max_pixels: int = 920_000) -> Image.Image:
    im = trim_margins(Image.open(img_path), pad=24)
    lo = max(960, max_side - 128)
    side = rng.choice([lo, max_side, max_side])
    im = cap_image_pixels(im, side, max_pixels=max_pixels)
    if rng.random() < 0.5:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.94, 1.06))
    if rng.random() < 0.5:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.94, 1.06))
    return im


def eval_bench18(kind: str, model, processor, out_dir: Path, max_side: int, max_new_tokens: int, mode: str = "1x"):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    scans = list_18_scans()
    torch.cuda.reset_peak_memory_stats()
    pages_meta = []
    for idx, (stem, spath) in enumerate(scans, 1):
        orig = Image.open(spath)
        t0 = time.perf_counter()
        if mode == "2bands":
            bands = slice_disjoint_bands(orig, target_bands=2)
            parts, tot_tok = [], 0
            for b in bands:
                bpil = resize_image(b, max_side)
                raw, _, nt = generate_one(kind, model, processor, bpil, MULTIAUTHOR_PROMPT, max_new_tokens=2048)
                parts.append(raw.strip())
                tot_tok += nt
            txt = "\n\n".join(parts).strip() + "\n"
        else:
            pil = resize_image(trim_margins(orig, pad=24), max_side)
            raw, _, tot_tok = generate_one(kind, model, processor, pil, MULTIAUTHOR_PROMPT, max_new_tokens=max_new_tokens)
            txt = raw.strip() + "\n"
        dt = time.perf_counter() - t0
        (out_dir / f"{stem}.tex").write_text(txt, encoding="utf-8")
        pages_meta.append({"page": stem, "sec": round(dt, 2), "tok": tot_tok, "chars": len(txt)})
        print(f"  [B18-{mode} {idx:2d}/18] {stem:8s} | {dt:5.1f}s | {tot_tok:4d} tok | {len(txt):4d} chars", flush=True)

    meta = {
        "model": f"{kind}_multiauthor_lora_{mode}",
        "avg_sec_per_page": round(sum(p["sec"] for p in pages_meta) / len(pages_meta), 2),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peak_vram_res_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "pages": pages_meta,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # Immediately invoke unmodified eval_local_witness_b.py
    py_eval = r"C:\Users\Floris\miniconda3\envs\ocr_consolidate\python.exe"
    res = subprocess.run([py_eval, str(PILOT / "eval_local_witness_b.py"), str(out_dir), "--label", meta["model"]], capture_output=True, text=True, encoding="utf-8")
    print(res.stdout, flush=True)
    (out_dir / "eval_raw.txt").write_text(res.stdout, encoding="utf-8")
    return meta


def eval_hecke20(kind: str, model, processor, items: list[dict], out_dir: Path, max_side: int, max_new_tokens: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    tot_diffs = 0
    per_page = []
    for i, it in enumerate(items, 1):
        pil = resize_image(trim_margins(Image.open(it["image"]), pad=24), max_side)
        raw, dt, nt = generate_one(kind, model, processor, pil, MULTIAUTHOR_PROMPT, max_new_tokens=max_new_tokens)
        (out_dir / f"{it['id']}.tex").write_text(raw.strip() + "\n", encoding="utf-8")
        gtxt = Path(it["tex"]).read_text(encoding="utf-8")
        nd = len(ev.math_safe_diff(gtxt, raw))
        tot_diffs += nd
        per_page.append({"id": it["id"], "sec": round(dt, 2), "tok": nt, "diffs_vs_gold": nd})
        print(f"  [HECKE {i:2d}/{len(items)}] {it['id']:12s} | {dt:5.1f}s | diffs={nd:2d}", flush=True)
    avg_d = tot_diffs / max(1, len(items))
    summ = {"n_pages": len(items), "total_diffs": tot_diffs, "avg_diffs_per_pg": round(avg_d, 2), "per_page": per_page}
    (out_dir / "hecke20_eval.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"=== UNSEEN AUTHOR HECKE20: total={tot_diffs} ({avg_d:.2f} diffs/pg) ===", flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", required=True, choices=["dots", "chandra", "unimumer", "lighton3"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--max-train", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--vit-lr-scale", type=float, default=0.35)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-side", type=int, default=1536)
    ap.add_argument("--max-pixels", type=int, default=920000)
    ap.add_argument("--max-seq", type=int, default=2800)
    ap.add_argument("--max-new-tokens", type=int, default=2560)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--tune-vit-top", action="store_true")
    ap.add_argument("--eval-only-adapter", default=None)
    ap.add_argument("--eval-2bands", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    apply_wddm_guard(hard_worker_cap_mib=9500)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_all = json.loads((args.data_dir / "train.json").read_text(encoding="utf-8"))
    val_items = json.loads((args.data_dir / "val.json").read_text(encoding="utf-8"))
    hecke20 = json.loads((args.data_dir / "val_hecke20.json").read_text(encoding="utf-8"))

    for x in train_all:
        x["target"] = Path(x["tex"]).read_text(encoding="utf-8").strip()
    for x in val_items:
        x["target"] = Path(x["tex"]).read_text(encoding="utf-8").strip()

    rng = random.Random(args.seed)
    rng.shuffle(train_all)
    train_items = train_all[: args.max_train]
    print(f"[DATA] train={len(train_items)} / {len(train_all)} | val={len(val_items)} (incl. 20 unseen Hecke)", flush=True)

    if args.eval_only_adapter:
        from peft import PeftModel
        base_m, processor, _ = load_base_model(args.model_kind, args.load_4bit)
        m = PeftModel.from_pretrained(base_m, args.eval_only_adapter) if args.eval_only_adapter != "NONE" else base_m
        m.eval()
        eval_bench18(args.model_kind, m, processor, run_dir / "eval_bench18_1x", args.max_side, args.max_new_tokens, mode="1x")
        if args.eval_2bands:
            eval_bench18(args.model_kind, m, processor, run_dir / "eval_bench18_2bands", 1600, args.max_new_tokens, mode="2bands")
        eval_hecke20(args.model_kind, m, processor, hecke20, run_dir / "eval_hecke20", args.max_side, args.max_new_tokens)
        return

    from peft import LoraConfig, PeftModel, get_peft_model

    model, processor, mpath = load_base_model(args.model_kind, args.load_4bit)
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.model_kind == "dots" and args.tune_vit_top:
        model.vision_tower.gradient_checkpointing = True
    model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=get_lora_target_regex(args.model_kind, tune_vit_top=args.tune_vit_top),
    )
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"[LORA] {args.model_kind}: trainable={trainable/1e6:.2f}M / {total_p/1e6:.1f}M ({100*trainable/total_p:.2f}%)", flush=True)

    vit_params = [p for n, p in model.named_parameters() if p.requires_grad and (".visual.blocks." in n or ".vision_tower.blocks." in n)]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not (".visual.blocks." in n or ".vision_tower.blocks." in n)]
    if args.load_4bit:
        import bitsandbytes as bnb
        opt_cls = bnb.optim.PagedAdamW8bit
    else:
        opt_cls = torch.optim.AdamW
    if vit_params and args.vit_lr_scale != 1.0:
        opt = opt_cls([{"params": other_params, "lr": args.lr}, {"params": vit_params, "lr": args.lr * args.vit_lr_scale}], weight_decay=0.01)
    else:
        opt = opt_cls([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    steps_per_ep = math.ceil(len(train_items) / args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(10, int(0.06 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    def eval_val_loss():
        model.eval()
        losses = []
        with torch.inference_mode():
            for vi, it in enumerate(val_items, 1):
                pil = cap_image_pixels(trim_margins(Image.open(it["image"]), pad=24), args.max_side, max_pixels=args.max_pixels)
                inp, labels, p_len = build_train_inputs(args.model_kind, processor, pil, MULTIAUTHOR_PROMPT, it["target"])
                if labels.shape[1] > args.max_seq:
                    del inp, labels
                    continue
                inp = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inp.items()}
                labels = labels.to(model.device)
                lv = target_only_loss(model, inp, labels, p_len)
                losses.append(float(lv.detach().cpu()))
                del inp, labels, lv
                if vi % 5 == 0:
                    torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        return sum(losses) / max(1, len(losses))

    torch.cuda.reset_peak_memory_stats()
    v0 = eval_val_loss()
    print(f"[EP 0] val_loss={v0:.4f} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    best_val = v0
    best_dir = run_dir / "best"
    latest_dir = run_dir / "latest"
    history = [{"epoch": 0, "val_loss": round(v0, 4)}]
    opt_step = 0
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        ep_losses = []
        ooms = 0
        skipped = 0
        t_ep = time.perf_counter()

        for idx_i, pos in enumerate(order, 1):
            it = train_items[pos]
            pil = prep_train_img(it["image"], rng, args.max_side, max_pixels=args.max_pixels)
            inp, labels, p_len = build_train_inputs(args.model_kind, processor, pil, MULTIAUTHOR_PROMPT, it["target"])
            if labels.shape[1] > args.max_seq:
                skipped += 1
                del inp, labels
                continue
            loss = None
            try:
                inp = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inp.items()}
                labels = labels.to(model.device)
                raw_loss = target_only_loss(model, inp, labels, p_len)
                loss = raw_loss / args.grad_accum
                loss.backward()
                ep_losses.append(float(raw_loss.detach().cpu()))
                del raw_loss
            except torch.cuda.OutOfMemoryError:
                ooms += 1
                print(f"  [OOM] ep {ep} {it['id']} seq={labels.shape[1]} — skipping", flush=True)
                opt.zero_grad(set_to_none=True)
            finally:
                del inp, labels
                if loss is not None:
                    del loss
                gc.collect()
                torch.cuda.empty_cache()

            if (idx_i % args.grad_accum == 0) or (idx_i == len(order)):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                wddm_yield(0.06)

            if idx_i % 25 == 0 or idx_i == len(order):
                avg_l = sum(ep_losses[-25:]) / max(1, len(ep_losses[-25:]))
                print(
                    f"  [EP {ep}/{args.epochs}] {idx_i:4d}/{len(order)} | step={opt_step:3d} | lr={sched.get_last_lr()[0]:.2e} | "
                    f"loss={avg_l:.4f} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}/{torch.cuda.max_memory_reserved()/1e9:.2f}GB | {time.perf_counter()-t_ep:.0f}s",
                    flush=True,
                )

            # Mid-epoch checkpoint save on long epochs
            if idx_i == len(order) // 2:
                vl_mid = eval_val_loss()
                print(f"  [EP {ep}.5 MID-VAL] val_loss={vl_mid:.4f} (best={best_val:.4f})", flush=True)
                model.save_pretrained(str(latest_dir))
                if vl_mid < best_val:
                    best_val = vl_mid
                    model.save_pretrained(str(best_dir))
                    print(f"    -> Saved new best/ (val={best_val:.4f})", flush=True)
                model.train()

        vl = eval_val_loss()
        dt_ep = time.perf_counter() - t_ep
        tr_l = sum(ep_losses) / max(1, len(ep_losses))
        history.append({"epoch": ep, "train_loss": round(tr_l, 4), "val_loss": round(vl, 4), "sec": round(dt_ep, 1), "ooms": ooms, "skipped": skipped})
        print(f"[EP {ep} DONE] train={tr_l:.4f} | val={vl:.4f} | {dt_ep:.1f}s | ooms={ooms} | skipped={skipped}", flush=True)
        model.save_pretrained(str(latest_dir))
        if ep == 1 or vl < best_val:
            best_val = vl
            model.save_pretrained(str(best_dir))
            print(f"  -> Saved new best/ (val={best_val:.4f})", flush=True)

    summary = {
        "model_kind": args.model_kind,
        "model_path": mpath,
        "quantization": "4-bit NF4" if args.load_4bit else "bf16",
        "n_train": len(train_items),
        "n_val": len(val_items),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "max_side": args.max_side,
        "tune_vit_top": args.tune_vit_top,
        "best_val_loss": round(best_val, 4),
        "total_train_sec": round(time.perf_counter() - t_start, 1),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "history": history,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Reload best adapter and evaluate blindly on benchmark_18p (1x) + unseen Hecke20!
    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    base_m, processor, _ = load_base_model(args.model_kind, args.load_4bit)
    best_m = PeftModel.from_pretrained(base_m, str(best_dir))
    if not args.load_4bit:
        best_m = best_m.merge_and_unload()
    best_m.eval()

    eval_side = max(1536, args.max_side)
    b18_meta = eval_bench18(args.model_kind, best_m, processor, run_dir / "eval_bench18_1x", eval_side, args.max_new_tokens, mode="1x")
    b18_2b_meta = eval_bench18(args.model_kind, best_m, processor, run_dir / "eval_bench18_2bands", 1600, args.max_new_tokens, mode="2bands")
    he_meta = eval_hecke20(args.model_kind, best_m, processor, hecke20, run_dir / "eval_hecke20", eval_side, args.max_new_tokens)
    summary["eval_bench18_1x_meta"] = {k: v for k, v in b18_meta.items() if k != "pages"}
    summary["eval_bench18_2bands_meta"] = {k: v for k, v in b18_2b_meta.items() if k != "pages"}
    summary["eval_hecke20_meta"] = {k: v for k, v in he_meta.items() if k != "per_page"}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ALL COMPLETE] {run_dir}", flush=True)


if __name__ == "__main__":
    main()
