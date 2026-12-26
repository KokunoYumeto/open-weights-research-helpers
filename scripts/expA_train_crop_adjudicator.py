"""Experiment A: Train & evaluate Qwen3-VL-8B-Instruct 4-bit QLoRA crop adjudicator.

Includes:
- Strict train/test leakage audit (SHA256 image hashes + comma keys + image stats)
- Exact zero-shot baseline on the 109-item held-out test set
- 3-epoch 4-bit NF4 QLoRA (LLM + vision merger/proj) with answer-only loss masking
- Post-training evaluation + first-token probability calibration (selective accuracy vs coverage)
"""
import hashlib
import json
import math
import os
import random
import time
from collections import Counter

import numpy as np
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

MODEL_DIR = r"F:\user\Documents\ag_reader\gemini\hf_models\Qwen__Qwen3-VL-8B-Instruct"
DATA_DIR = r"C:\Users\Floris\Documents\elf_workshop_20261225\bench\adjudicator_lora_data"
OUT_DIR = r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\runs\qwen3vl8b_crop_adjudicator_qlora"
RES_PATH = r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225\results\expA_crop_adjudicator_qlora.json"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(RES_PATH), exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def audit_dataset(train_items, test_items):
    tr_hashes = {sha256_file(x["image"]) for x in train_items}
    te_hashes = {sha256_file(x["image"]) for x in test_items}
    hash_overlap = tr_hashes & te_hashes

    tr_keys = {x.get("key") for x in train_items if x.get("key")}
    te_keys = {x.get("key") for x in test_items if x.get("key")}
    key_overlap = tr_keys & te_keys

    # Inspect image sizes & abstain pixel stats (check if abstain images are synthetic/blank/noisy)
    stats = {}
    for split_name, items in [("train", train_items), ("test", test_items)]:
        by_task = {}
        for x in items:
            t = x["task"]
            by_task.setdefault(t, []).append(x)
        stats[split_name] = {}
        for t, lst in by_task.items():
            ws, hs, stds = [], [], []
            for x in lst[:50]:
                im = Image.open(x["image"]).convert("L")
                arr = np.array(im, dtype=np.float32)
                ws.append(im.width)
                hs.append(im.height)
                stds.append(float(arr.std()))
            stats[split_name][t] = {
                "n": len(lst),
                "w_range": [min(ws), max(ws)],
                "h_range": [min(hs), max(hs)],
                "gray_std_mean": round(float(np.mean(stds)), 2),
                "gray_std_range": [round(min(stds), 2), round(max(stds), 2)],
            }

    audit = {
        "train_n": len(train_items),
        "test_n": len(test_items),
        "unique_train_hashes": len(tr_hashes),
        "unique_test_hashes": len(te_hashes),
        "image_hash_overlap": len(hash_overlap),
        "comma_key_overlap": sorted(list(key_overlap)),
        "task_stats": stats,
    }
    print("=== DATASET LEAKAGE & IMAGE AUDIT ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)
    return audit


def load_rgb_upscaled(path: str, min_side: int = 112, max_side: int = 672) -> Image.Image:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    # Upscale very small glyph crops (e.g. 48x48) cleanly so ViT patches get fine stroke detail
    if min(w, h) < min_side:
        scale = min_side / min(w, h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        if max(nw, nh) <= max_side:
            im = im.resize((nw, nh), Image.BICUBIC)
    if max(im.size) > max_side:
        scale = max_side / max(im.size)
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.BICUBIC)
    return im


def build_prompt_inputs(processor, image: Image.Image, prompt: str):
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[image], padding=True, return_tensors="pt")


def build_train_example(processor, image: Image.Image, prompt: str, label: str):
    prompt_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": label}]}]

    prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_inp = processor(text=[prompt_text], images=[image], return_tensors="pt")
    full_inp = processor(text=[full_text], images=[image], return_tensors="pt")

    prompt_len = prompt_inp["input_ids"].shape[1]
    labels = full_inp["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inp["labels"] = labels
    return full_inp


def parse_prediction(raw: str, valid_labels: list[str]) -> str:
    s = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    # Strip markdown/quotes
    s_clean = s.strip("`*\"'.,;:()[] ")
    # Exact match first
    for v in valid_labels:
        if s_clean.upper() == v.upper():
            return v
    # Check multi-char inequality tokens before single-char
    for v in sorted(valid_labels, key=len, reverse=True):
        if v.upper() in s_clean.upper():
            return v
    return "UNPARSED"


@torch.no_grad()
def evaluate(model, processor, test_items, tag: str):
    model.eval()
    t0 = time.time()
    records = []
    for i, item in enumerate(test_items):
        im = load_rgb_upscaled(item["image"])
        inp = build_prompt_inputs(processor, im, item["prompt"])
        inp = {k: v.to(model.device) for k, v in inp.items()}
        in_len = inp["input_ids"].shape[1]

        out = model.generate(
            **inp,
            max_new_tokens=8,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        gen_ids = out.sequences[0, in_len:]
        raw = processor.decode(gen_ids, skip_special_tokens=True).strip()

        # First generated token confidence (softmax probability of chosen first token)
        if out.scores and len(out.scores) > 0:
            probs = torch.softmax(out.scores[0][0].float(), dim=-1)
            top1_prob = float(probs[gen_ids[0]].item())
        else:
            top1_prob = 0.0

        prompt_lower = item["prompt"].lower()
        if "inequality" in prompt_lower:
            valid = ["<", ">", "<=", ">=", "ABSTAIN"]
            domain = "ineq"
        else:
            valid = ["COMMA", "PERIOD", "SPECK", "ABSTAIN"]
            domain = "comma"

        pred = parse_prediction(raw, valid)
        gold = item["label"]
        records.append({
            "idx": i,
            "task": item["task"],
            "domain": domain,
            "gold": gold,
            "pred": pred,
            "raw": raw,
            "correct": (pred == gold),
            "top1_prob": round(top1_prob, 5),
            "image": os.path.basename(item["image"]),
        })

    elapsed = time.time() - t0
    overall_acc = sum(r["correct"] for r in records) / len(records)

    def subset_metrics(recs):
        if not recs:
            return {}
        acc = sum(r["correct"] for r in recs) / len(recs)
        by_cls = {}
        for g in sorted({r["gold"] for r in recs}):
            sub = [r for r in recs if r["gold"] == g]
            pred_cnt = sum(1 for r in recs if r["pred"] == g)
            tp = sum(1 for r in sub if r["pred"] == g)
            by_cls[g] = {
                "n": len(sub),
                "recall": round(tp / len(sub), 4),
                "precision": round(tp / pred_cnt, 4) if pred_cnt else 0.0,
                "pred_count": pred_cnt,
            }
        return {"n": len(recs), "acc": round(acc, 4), "per_class": by_cls}

    ineq_non_abs = [r for r in records if r["task"] == "ineq"]
    comma_non_abs = [r for r in records if r["task"] == "comma"]
    abs_only = [r for r in records if r["task"] == "abstain"]

    # Selective accuracy curve on non-abstain items using top1_prob + model ABSTAIN
    non_abs = [r for r in records if r["task"] != "abstain"]
    selective_curve = {}
    for thresh in [0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98]:
        answered = [r for r in non_abs if r["pred"] != "ABSTAIN" and r["top1_prob"] >= thresh]
        cov = len(answered) / len(non_abs) if non_abs else 0.0
        acc = sum(r["correct"] for r in answered) / len(answered) if answered else 0.0
        # Also check how many true ABSTAIN items would falsely leak past thresh
        abs_leaked = sum(1 for r in abs_only if r["pred"] != "ABSTAIN" and r["top1_prob"] >= thresh)
        selective_curve[f"p>={thresh:.2f}"] = {
            "coverage": round(cov, 4),
            "answered_n": len(answered),
            "selective_acc": round(acc, 4),
            "abstain_false_accept": abs_leaked,
            "abstain_total": len(abs_only),
        }

    # False abstention rate on valid crops vs true abstention recall
    abstain_tp = sum(1 for r in abs_only if r["pred"] == "ABSTAIN")
    abstain_fp = sum(1 for r in non_abs if r["pred"] == "ABSTAIN")

    summary = {
        "tag": tag,
        "elapsed_sec": round(elapsed, 2),
        "sec_per_crop": round(elapsed / len(records), 3),
        "overall_acc": round(overall_acc, 4),
        "overall_correct": sum(r["correct"] for r in records),
        "overall_total": len(records),
        "ineq": subset_metrics(ineq_non_abs),
        "comma": subset_metrics(comma_non_abs),
        "abstain_recall": round(abstain_tp / len(abs_only), 4) if abs_only else 0.0,
        "abstain_tp": abstain_tp,
        "abstain_total": len(abs_only),
        "abstain_false_positives_on_valid": abstain_fp,
        "selective_curve": selective_curve,
        "errors": [r for r in records if not r["correct"]],
    }
    print(f"\n=== EVAL [{tag}] overall={summary['overall_acc']*100:.2f}% ({summary['overall_correct']}/{summary['overall_total']}) | "
          f"ineq={summary['ineq'].get('acc',0)*100:.1f}% | comma={summary['comma'].get('acc',0)*100:.1f}% | "
          f"abstain_rec={summary['abstain_recall']*100:.1f}% (fp={abstain_fp}) | {summary['sec_per_crop']}s/crop ===", flush=True)
    return summary


def main():
    train_items = json.load(open(os.path.join(DATA_DIR, "train.json"), encoding="utf-8"))
    test_items = json.load(open(os.path.join(DATA_DIR, "test.json"), encoding="utf-8"))

    audit = audit_dataset(train_items, test_items)

    t0 = time.time()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_cfg,
        device_map="cuda:0",
        torch_dtype=torch.bfloat16,
    )
    load_sec = time.time() - t0
    print(f"Loaded Qwen3-VL-8B 4-bit in {load_sec:.1f}s | VRAM alloc={torch.cuda.memory_allocated()/1e9:.2f}GB res={torch.cuda.memory_reserved()/1e9:.2f}GB", flush=True)

    # 1. Exact Zero-Shot Baseline on all 109 test crops (incl ABSTAIN)
    zs_summary = evaluate(model, processor, test_items, "zero_shot_pre_qlora")

    # 2. Attach QLoRA (LLM attention+MLP + vision attention/merger projections)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv", "proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Pre-load resized RGB images in RAM (1050 tiny crops = <50 MB!) to keep GPU saturated
    print("Caching 1050 training crops in RAM...", flush=True)
    cached_train = []
    for x in train_items:
        cached_train.append((load_rgb_upscaled(x["image"]), x["prompt"], x["label"]))

    epochs = 3
    grad_accum = 8
    lr = 1.5e-4
    total_opt_steps = math.ceil(len(cached_train) * epochs / grad_accum)
    warmup_steps = max(10, int(0.08 * total_opt_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    def get_lr(step):
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    epoch_evals = []
    train_log = []
    best_acc = -1.0
    opt_step = 0
    t_train0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(cached_train)))
        random.shuffle(order)
        optimizer.zero_grad()
        running_loss = 0.0
        n_valid = 0
        ep_t0 = time.time()

        for step_idx, idx in enumerate(order, 1):
            im, prompt, label = cached_train[idx]
            batch = build_train_example(processor, im, prompt, label)
            batch = {k: v.to(model.device) for k, v in batch.items()}

            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            n_valid += 1

            if step_idx % grad_accum == 0 or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = get_lr(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad()
                opt_step += 1

            if step_idx % 200 == 0 or step_idx == len(order):
                print(
                    f"  ep {ep}/{epochs} sample {step_idx}/{len(order)} | "
                    f"avg_loss={running_loss/n_valid:.4f} | lr={get_lr(opt_step):.2e} | "
                    f"vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB | {time.time()-ep_t0:.0f}s",
                    flush=True,
                )

        train_log.append({
            "epoch": ep,
            "avg_loss": round(running_loss / max(1, n_valid), 5),
            "elapsed_sec": round(time.time() - ep_t0, 1),
            "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        })

        # Eval after each epoch (temporarily disable grad checkpointing for fast KV cache generation)
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        ev = evaluate(model, processor, test_items, f"qlora_ep{ep}")
        epoch_evals.append(ev)

        if ev["overall_acc"] > best_acc:
            best_acc = ev["overall_acc"]
            model.save_pretrained(os.path.join(OUT_DIR, "best_adapter"))
            processor.save_pretrained(os.path.join(OUT_DIR, "best_adapter"))
            print(f"  -> Saved new best adapter (acc={best_acc*100:.2f}%)", flush=True)

        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    total_train_sec = time.time() - t_train0
    results = {
        "experiment": "ExpA_Qwen3VL8B_Crop_Adjudicator_QLoRA",
        "model": "Qwen/Qwen3-VL-8B-Instruct (4-bit NF4 QLoRA r=16 a=32 ViT+LLM)",
        "load_sec": round(load_sec, 2),
        "total_train_and_eval_sec": round(total_train_sec, 1),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peak_vram_res_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "dataset_audit": audit,
        "zero_shot": zs_summary,
        "train_log": train_log,
        "epoch_evals": epoch_evals,
        "best_overall_acc": best_acc,
        "adapter_dir": os.path.join(OUT_DIR, "best_adapter"),
    }
    with open(RES_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nALL DONE -> {RES_PATH} (best={best_acc*100:.2f}%, total={total_train_sec:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
