"""Experiment J: Fine-Tuned FREE Local Tier-0 Disagreement Crop Verifier (Qwen3-VL-8B-Instruct 4-bit QLoRA).

Trains directly on calibrated 3-class cross-entropy over the exact first-token choice logits [1, 2, ?]
using strictly leak-free multi-language (DE+IT+FR) disagreement crops (data/expJ_disagreement_crops/),
with symmetric order augmentation (A/B flipped across orders so option bias is zero).

Evaluates strictly blind on benchmark_18p for BOTH zero-shot (Epoch 0) and fine-tuned best checkpoint:
  - Union A: 1/2-union (dots_i3a_2bands + chandra_i3b_1x)  [48/63 = 76.2% raw, 4.69 flags/pg]
  - Union B: 1/2-union (dots_i3a_2bands + chandra_i3b_2bands) [41/63 = 65.1% raw, 3.42 flags/pg]
across all 6 Frontier-at-Low Witness A baselines, printing exact Batch API c/pg vs 2-Frontier (2.63 c/pg).
"""
import argparse
import collections
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

PILOT = Path(r"C:\Users\Floris\Documents_bulk\gemini_transcription_pilot_20261225")
LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
DATA_DIR = LAB / "data" / "expJ_disagreement_crops"
HF_F = Path(r"F:\user\Documents\ag_reader\gemini\hf_models")

sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(LAB / "scripts"))
import eval_local_witness_b as ev
import eval_local_consensus as ec
import eval_finetuned_pair as fp
import expH_tier0_crop_filter as eh
import build_expJ_crop_dataset as bj

ALL_PAGES = ec.ALL_PAGES
PROMPT_TMPL = (
    "Inspect this zoomed horizontal strip from a scanned 19th-century mathematics page.\n"
    "Two candidate transcriptions disagree ONLY at the bracketed [[...]] span:\n"
    "  Option 1: {pre} [[{opt1}]] {post}\n"
    "  Option 2: {pre} [[{opt2}]] {post}\n"
    "Compare ONLY against the actual printed ink in the scan (do not auto-correct misprints, "
    "preserve exact spelling, exponents, subscripts, primes, and Greek/Latin letters).\n"
    "Reply with a single character: 1 (if Option 1 matches ink), 2 (if Option 2 matches ink), "
    "or ? (if unclear, missing from crop, or neither matches)."
)


def make_inputs(proc, crop: Image.Image, pre: str, post: str, opt1: str, opt2: str, device):
    prompt = PROMPT_TMPL.format(pre=pre, opt1=opt1, opt2=opt2, post=post)
    conv = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": prompt}]}]
    p_txt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[p_txt], images=[crop], return_tensors="pt")
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}


def eval_val_set(model, proc, choice_ids, val_recs: list[dict], device) -> dict:
    model.eval()
    losses = []
    pos_tot, pos_ok = 0, 0
    q_tot, q_ok = 0, 0
    with torch.inference_mode():
        for r in val_recs:
            crop = Image.open(r["crop"]).convert("RGB")
            if r["kind"] == "off_line_q":
                inp = make_inputs(proc, crop, r["pre"], r["post"], r["v_gold"], r["v_wrong"], device)
                out = model(**inp, use_cache=False, logits_to_keep=1)
                logits3 = out.logits[0, -1, choice_ids].float()
                lv = F.cross_entropy(logits3.unsqueeze(0), torch.tensor([2], device=device))
                losses.append(float(lv.cpu()))
                q_tot += 1
                if int(logits3.argmax().item()) == 2:
                    q_ok += 1
                del inp, out
            else:
                # Symmetrized eval: both orders (gold, wrong) -> 0 and (wrong, gold) -> 1
                inp1 = make_inputs(proc, crop, r["pre"], r["post"], r["v_gold"], r["v_wrong"], device)
                out1 = model(**inp1, use_cache=False, logits_to_keep=1)
                l1 = out1.logits[0, -1, choice_ids].float()
                p1 = F.softmax(l1, dim=-1).cpu().tolist()
                lv1 = F.cross_entropy(l1.unsqueeze(0), torch.tensor([0], device=device))
                del inp1, out1

                inp2 = make_inputs(proc, crop, r["pre"], r["post"], r["v_wrong"], r["v_gold"], device)
                out2 = model(**inp2, use_cache=False, logits_to_keep=1)
                l2 = out2.logits[0, -1, choice_ids].float()
                p2 = F.softmax(l2, dim=-1).cpu().tolist()
                lv2 = F.cross_entropy(l2.unsqueeze(0), torch.tensor([1], device=device))
                del inp2, out2

                losses.append(0.5 * (float(lv1.cpu()) + float(lv2.cpu())))
                p_gold = 0.5 * (p1[0] + p2[1])
                p_wrong = 0.5 * (p1[1] + p2[0])
                p_u = 0.5 * (p1[2] + p2[2])
                pos_tot += 1
                if p_gold > p_wrong and p_gold > p_u:
                    pos_ok += 1
    torch.cuda.empty_cache()
    return {
        "val_loss": round(sum(losses) / max(1, len(losses)), 4),
        "pos_sym_acc": round(pos_ok / max(1, pos_tot), 4),
        "pos_ok": pos_ok,
        "pos_tot": pos_tot,
        "q_acc": round(q_ok / max(1, q_tot), 4),
        "q_ok": q_ok,
        "q_tot": q_tot,
    }


def eval_bench18_tier0(model, proc, choice_ids, device, union_name: str, loc_sets: list[dict], use_tess_crops: bool = False) -> dict:
    model.eval()
    gold = ev.load_witness_a("gold")
    wa_names = ["helium_low_1_P1", "carbon_low_2", "neon_low_2_P1", "neon_low_1_P1", "hydrogen_low_2_P1", "claude_opus_low_1"]
    trimmed_imgs = {pid: eh.trim_margins_coords(Image.open(eh.SCAN_MAP[pid]), pad=24) for pid in ALL_PAGES}
    if use_tess_crops:
        tsv_by_page = {pid: bj.extract_tsv_lines(trimmed_imgs[pid]) for pid in ALL_PAGES}
    else:
        blocks_by_page = {pid: eh.parse_chandra_blocks(pid) for pid in ALL_PAGES}

    def score_pair(crop: Image.Image, pre: str, post: str, va: str, vb: str):
        with torch.inference_mode():
            inp1 = make_inputs(proc, crop, pre, post, va, vb, device)
            out1 = model(**inp1, use_cache=False, logits_to_keep=1)
            pf = F.softmax(out1.logits[0, -1, choice_ids].float(), dim=-1).cpu().tolist()
            del inp1, out1

            inp2 = make_inputs(proc, crop, pre, post, vb, va, device)
            out2 = model(**inp2, use_cache=False, logits_to_keep=1)
            pr = F.softmax(out2.logits[0, -1, choice_ids].float(), dim=-1).cpu().tolist()
            del inp2, out2

        p_a = 0.5 * (pf[0] + pr[1])
        p_b = 0.5 * (pf[1] + pr[0])
        p_u = 0.5 * (pf[2] + pr[2])
        agree_a = (pf[0] > pf[1] and pf[0] > pf[2]) and (pr[1] > pr[0] and pr[1] > pr[2])
        return {"p_a": round(p_a, 4), "p_b": round(p_b, 4), "p_u": round(p_u, 4), "agree_a": agree_a}

    score_cache = {}
    out_by_wa = {}
    thresholds = [
        ("ALL_RAW", lambda p: True),
        ("p_a < 0.98", lambda p: p["p_a"] < 0.98),
        ("p_a < 0.95", lambda p: p["p_a"] < 0.95),
        ("p_a < 0.90", lambda p: p["p_a"] < 0.90),
        ("p_a < 0.80", lambda p: p["p_a"] < 0.80),
        ("p_a < 0.70", lambda p: p["p_a"] < 0.70),
        ("p_a < 0.60", lambda p: p["p_a"] < 0.60),
        ("p_a < 0.50", lambda p: p["p_a"] < 0.50),
        ("not agree_a", lambda p: not p["agree_a"]),
        ("p_b >= 0.40", lambda p: p["p_b"] >= 0.40),
        ("2/2 OR p_a<0.70", lambda p: p["n_dis"] >= 2 or p["p_a"] < 0.70),
        ("2/2 OR p_a<0.50", lambda p: p["n_dis"] >= 2 or p["p_a"] < 0.50),
    ]

    for wa_name in wa_names:
        wa = ev.load_witness_a(wa_name)
        scored_by_page = {}
        gerrs_by_page = {}
        tot_g = 0
        for pid in ALL_PAGES:
            T, places = ec.align_others_to_base(wa[pid], [ls[pid] for ls in loc_sets])
            gerrs = ec.gold_error_spans(wa[pid], gold[pid])
            gerrs_by_page[pid] = gerrs
            tot_g += len(gerrs)
            kept = [p for p in places if not eh.is_stage0_macro_noise(p["v_base"], p["readings"], wa[pid], [ls[pid] for ls in loc_sets])]
            sp = []
            for p in kept:
                a, b = p["a"], p["b"]
                va = p["v_base"]
                dis_rs = [r for r in p["readings"] if ev.norm(r) != ev.norm(va)]
                vb = collections.Counter(dis_rs).most_common(1)[0][0] if dis_rs else ""
                pre = " ".join(T[max(0, a - 6) : a])
                post = " ".join(T[b : min(len(T), b + 6)])
                ckey = (pid, pre, va, vb, post)
                if ckey not in score_cache:
                    if use_tess_crops:
                        crop = bj.localize_strip(trimmed_imgs[pid], tsv_by_page[pid], T, a, b, vb)
                    else:
                        crop = eh.crop_strip_for_place(trimmed_imgs[pid], blocks_by_page[pid], T, a, b, vb)
                    score_cache[ckey] = score_pair(crop, pre, post, va or "(empty)", vb or "(empty)")
                sp.append({"a": a, "b": b, "n_dis": p["n_dis"], "top_agree": p["top_agree"], **score_cache[ckey]})
            scored_by_page[pid] = sp

        sweep = {}
        for tname, pred_fn in thresholds:
            flags_tot, caught_tot, p004_f = 0, 0, 0
            for pid in ALL_PAGES:
                fl = [x for x in scored_by_page[pid] if pred_fn(x)]
                flags_tot += len(fl)
                if pid == "B2_p004":
                    p004_f = len(fl)
                for ge in gerrs_by_page[pid]:
                    ga, gb = ge["a"], ge["b"]
                    hit = any(x["a"] <= ga <= x["b"] for x in fl) if ga == gb else any(x["a"] < gb and x["b"] > ga for x in fl)
                    if hit:
                        caught_tot += 1
            fpg = round(flags_tot / 18.0, 2)
            wa_c = eh.BATCH_WA_CENTS.get(wa_name, 0.0)
            tot_c = round(wa_c + fpg * eh.ARBITER_CENTS_PER_PLACE, 2) if wa_c > 0 else None
            sweep[tname] = {
                "flags_per_pg": fpg,
                "p004": p004_f,
                "caught": caught_tot,
                "total": tot_g,
                "recall": round(caught_tot / max(1, tot_g), 4),
                "batch_cpg": tot_c,
            }
        out_by_wa[wa_name] = sweep

    # Aggregate 6-baseline summary
    agg = {}
    for tname, _ in thresholds:
        c_sum = sum(out_by_wa[w][tname]["caught"] for w in wa_names)
        t_sum = sum(out_by_wa[w][tname]["total"] for w in wa_names)
        f_avg = sum(out_by_wa[w][tname]["flags_per_pg"] for w in wa_names) / 6.0
        he = out_by_wa["helium_low_1_P1"][tname]
        ca = out_by_wa["carbon_low_2"][tname]
        agg[tname] = {
            "avg_flags_per_pg": round(f_avg, 2),
            "caught": c_sum,
            "total": t_sum,
            "recall": round(c_sum / max(1, t_sum), 4),
            "helium_caught": he["caught"],
            "helium_batch_cpg": he["batch_cpg"],
            "carbon_caught": ca["caught"],
            "carbon_batch_cpg": ca["batch_cpg"],
        }
    print(f"\n=== BENCH18 TIER-0 SWEEP: {union_name} (unique crops scored={len(score_cache)}) ===", flush=True)
    for tname, a in agg.items():
        print(
            f"  {tname:18s} | avg={a['avg_flags_per_pg']:4.2f}/pg | 6-base={a['caught']:2d}/{a['total']} ({100*a['recall']:5.1f}%) | "
            f"He={a['helium_caught']}/8 ({a['helium_batch_cpg']:4.2f}c) | Ca={a['carbon_caught']}/7 ({a['carbon_batch_cpg']:4.2f}c)",
            flush=True,
        )
    return {"by_wa": out_by_wa, "aggregate": agg, "n_unique_crops": len(score_cache)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=LAB / "runs/expJ_tier0_crop_verifier_qlora")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    train_recs = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    val_recs = json.loads((DATA_DIR / "val.json").read_text(encoding="utf-8"))
    print(f"[DATA] train={len(train_recs)} | val={len(val_recs)}", flush=True)

    mpath = str(HF_F / "Qwen__Qwen3-VL-8B-Instruct")
    proc = AutoProcessor.from_pretrained(mpath)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_m = Qwen3VLForConditionalGeneration.from_pretrained(
        mpath, dtype=torch.bfloat16, device_map="cuda:0", quantization_config=bnb
    )
    tok = proc.tokenizer
    choice_ids = torch.tensor(
        [tok.encode("1", add_special_tokens=False)[-1], tok.encode("2", add_special_tokens=False)[-1], tok.encode("?", add_special_tokens=False)[-1]],
        device="cuda:0",
        dtype=torch.long,
    )

    # Zero-shot baseline on val.json AND benchmark_18p BEFORE training!
    v0 = eval_val_set(base_m, proc, choice_ids, val_recs, "cuda:0")
    print(f"[EP 0 ZERO-SHOT VAL] {v0}", flush=True)

    d_i3_2b = fp.load_dir(LAB / "runs/expI3a_dots_4lang_lora/eval_bench18_2bands")
    c_i3_1x = fp.load_dir(LAB / "runs/expI3b_chandra_4lang_qlora/eval_bench18_1x")
    c_i3_2b = fp.load_dir(LAB / "runs/expI3b_chandra_4lang_qlora/eval_bench18_2bands")

    zs_b18 = eval_bench18_tier0(base_m, proc, choice_ids, "cuda:0", "ZERO-SHOT on i3a_2b+i3b_1x (chandra bbox)", [d_i3_2b, c_i3_1x], use_tess_crops=False)
    zs_b18_ts = eval_bench18_tier0(base_m, proc, choice_ids, "cuda:0", "ZERO-SHOT on i3a_2b+i3b_1x (tesseract crop)", [d_i3_2b, c_i3_1x], use_tess_crops=True)

    # Prepare 4-bit QLoRA training
    base_m = prepare_model_for_kbit_training(base_m, use_gradient_checkpointing=True)
    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*(?:layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)|merger\.linear_fc[12]|visual\.blocks\.(?:2[1-6])\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12]))$",
    )
    model = get_peft_model(base_m, lcfg)
    tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot_p = sum(p.numel() for p in model.parameters())
    print(f"[LORA] Qwen3-VL-8B Tier-0: trainable={tr_p/1e6:.2f}M / {tot_p/1e6:.1f}M ({100*tr_p/tot_p:.2f}%)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    # Build symmetric training pairs: each positive item gives BOTH order 0 and order 1 (balanced 50/50!)
    # Wait: sample 1 random order per epoch on Ep 1 and opposite order on Ep 2 -> exact 50/50 symmetry in half the time!
    steps_per_ep = math.ceil(len(train_recs) / args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    warmup = max(8, int(0.08 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
    )

    best_loss = v0["val_loss"]
    best_dir = args.run_dir / "best"
    history = [{"epoch": 0, **v0}]
    opt_step = 0
    t_all = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    # Deterministic per-record initial flip so Ep 1 and Ep 2 see exact opposite orders!
    init_flips = {r["id"]: rng.randint(0, 1) for r in train_recs}

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_recs)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        ep_losses = []
        ooms = 0
        t_ep = time.perf_counter()

        for idx, pos in enumerate(order, 1):
            r = train_recs[pos]
            crop = Image.open(r["crop"]).convert("RGB")
            if r["kind"] == "off_line_q":
                flip = (init_flips[r["id"]] + ep) % 2
                o1, o2 = (r["v_gold"], r["v_wrong"]) if flip == 0 else (r["v_wrong"], r["v_gold"])
                tgt = 2
            else:
                flip = (init_flips[r["id"]] + ep) % 2
                o1, o2 = (r["v_gold"], r["v_wrong"]) if flip == 0 else (r["v_wrong"], r["v_gold"])
                tgt = 0 if flip == 0 else 1

            try:
                inp = make_inputs(proc, crop, r["pre"], r["post"], o1, o2, "cuda:0")
                out = model(**inp, use_cache=False, logits_to_keep=1)
                logits3 = out.logits[0, -1, choice_ids].float()
                raw_loss = F.cross_entropy(logits3.unsqueeze(0), torch.tensor([tgt], device="cuda:0"))
                loss = raw_loss / args.grad_accum
                loss.backward()
                ep_losses.append(float(raw_loss.detach().cpu()))
                del inp, out, logits3, raw_loss, loss
            except torch.cuda.OutOfMemoryError:
                ooms += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

            if (idx % args.grad_accum == 0) or (idx == len(order)):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

            if idx % 100 == 0 or idx == len(order):
                al = sum(ep_losses[-100:]) / max(1, len(ep_losses[-100:]))
                print(
                    f"  [EP {ep}/{args.epochs}] {idx:4d}/{len(order)} | step={opt_step:3d} | lr={sched.get_last_lr()[0]:.2e} | "
                    f"loss={al:.4f} | vram={torch.cuda.max_memory_allocated()/1e9:.2f}/{torch.cuda.max_memory_reserved()/1e9:.2f}GB | {time.perf_counter()-t_ep:.0f}s",
                    flush=True,
                )
            if idx % 25 == 0:
                torch.cuda.empty_cache()

        vm = eval_val_set(model, proc, choice_ids, val_recs, "cuda:0")
        tr_l = sum(ep_losses) / max(1, len(ep_losses))
        print(f"[EP {ep} DONE] train_loss={tr_l:.4f} | {vm} | ooms={ooms} | {time.perf_counter()-t_ep:.1f}s", flush=True)
        history.append({"epoch": ep, "train_loss": round(tr_l, 4), "ooms": ooms, **vm})
        if ep == 1 or vm["val_loss"] < best_loss:
            best_loss = vm["val_loss"]
            model.save_pretrained(str(best_dir))
            print(f"  -> Saved new best/ (val_loss={best_loss:.4f})", flush=True)

    # Reload best checkpoint cleanly and run full blind benchmark_18p evaluation!
    del model, base_m, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    base2 = Qwen3VLForConditionalGeneration.from_pretrained(
        mpath, dtype=torch.bfloat16, device_map="cuda:0", quantization_config=bnb
    )
    best_m = PeftModel.from_pretrained(base2, str(best_dir)).eval()

    ft_1x_ch = eval_bench18_tier0(best_m, proc, choice_ids, "cuda:0", "EXP-J QLORA on i3a_2b+i3b_1x (chandra bbox)", [d_i3_2b, c_i3_1x], use_tess_crops=False)
    ft_1x_ts = eval_bench18_tier0(best_m, proc, choice_ids, "cuda:0", "EXP-J QLORA on i3a_2b+i3b_1x (tesseract crop)", [d_i3_2b, c_i3_1x], use_tess_crops=True)
    ft_2b_ch = eval_bench18_tier0(best_m, proc, choice_ids, "cuda:0", "EXP-J QLORA on i3a_2b+i3b_2b (chandra bbox)", [d_i3_2b, c_i3_2b], use_tess_crops=False)

    final_out = {
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "total_train_sec": round(time.perf_counter() - t_all, 1),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "history": history,
        "zero_shot_i3a2b_i3b1x": zs_b18,
        "zero_shot_i3a2b_i3b1x_tess_crop": zs_b18_ts,
        "expJ_i3a2b_i3b1x_chandra_bbox": ft_1x_ch,
        "expJ_i3a2b_i3b1x_tess_crop": ft_1x_ts,
        "expJ_i3a2b_i3b2b_chandra_bbox": ft_2b_ch,
    }
    out_p = LAB / "results/expJ_tier0_qlora_eval.json"
    out_p.write_text(json.dumps(final_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[EXP J COMPLETE] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
