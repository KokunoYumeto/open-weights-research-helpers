r"""Wave 3A Non-European Specialist CNN: Classical Chinese Counting-Rod (`Suanchou`) Numerals (CC0-1.0).

Trains a 20-class 1-channel isolated-ink micro-CNN (`suanchou_rods_v1`, ~510K params, ~2.0 MB/fold,
CPU-only, 0 MiB VRAM) using Claude Opus 5.6's 2-round self-cleaning 3-fold page-disjoint OOF recipe
on 600 DPI `PD_WOODBLOCK` scans of Qin Jiushao's *Shushu Jiuzhang* (1247 CE):

  - Classes (20): `zero` (`〇`), vertical *zong* `z1`..`z9`, horizontal *heng* `h1`..`h9`, `other_hanzi`.
  - Strict Volume-Disjoint Split:
      * Train : `Juan 1-6` (`773` pp., `6,574` balanced crops after capping `other_hanzi` at 3,000)
      * Test  : `Juan 7-9` (`374` completely unseen pp., `5,217` held-out crops across all 20 classes!)
  - Live Unseen Board Decoder + Deterministic Positional-Parity Sieve:
      * Decodes complete multi-digit rod rows on strictly unseen `Juan 7-9` woodblock pages and checks
        the canonical Song-Yuan alternating `z <-> h` orientation parity across adjacent non-zero digits!

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import collections
import io
import json
import os
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import harvest_suanchou_rods as HS
import oof_trainer as T
from model import ContextGlyphNet, count_params

QIN_DIR = Path(os.environ.get("QIN_JIUSHAO_DIR", "./non_european_scans/B_EastAsia/QinJiushao_ShushuJiuzhang"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
AUDIT_OUT = Path(os.environ.get("AUDIT_OUT_DIR", "./audit_out"))
MODELS_ROOT = KIT_DIR.parent / "models"

CLASSES = HS.CLASSES
VAL_OF = {"zero": 0, **{f"z{k}": k for k in range(1, 10)}, **{f"h{k}": k for k in range(1, 10)}}
ORI_OF = {"zero": "0", **{f"z{k}": "z" for k in range(1, 10)}, **{f"h{k}": "h" for k in range(1, 10)}}


def _train_fold_suanchou(X_tr, G_tr, y_tr, X_va, G_va, n_cls: int, seed: int, epochs: int = 12, bs: int = 128):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    net = ContextGlyphNet(n_classes=n_cls, in_channels=1, n_geo=G_tr.shape[1])
    cw = T.compute_class_weights(y_tr, n_cls, power=0.5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    steps = max(1, (len(X_tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps * epochs + 1)
    rng = np.random.default_rng(seed + 1234)
    n = len(X_tr)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for k in range(0, n, bs):
            idx = perm[k : k + bs]
            if len(idx) < 4:
                continue
            xb = torch.from_numpy(X_tr[idx]).float().div_(255.0)
            sx, sy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if sx != 0 or sy != 0:
                xb = torch.roll(xb, shifts=(sx, sy), dims=(2, 3))
            # Mild morphological thin/thick woodblock-wear augmentation
            r = float(rng.random())
            if r < 0.25:
                xb = 0.65 * xb + 0.35 * F.max_pool2d(xb, 3, 1, 1)
            elif r < 0.50:
                xb = 0.65 * xb + 0.35 * (-F.max_pool2d(-xb, 3, 1, 1))
            gb = torch.from_numpy(G_tr[idx]).float()
            yb = torch.from_numpy(y_tr[idx]).long()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb, gb), yb, weight=cw, label_smoothing=0.02)
            loss.backward()
            opt.step()
            sched.step()
    return net, T._predict_probs(net, X_va, G_va, device="cpu")


def check_suanchou_parity(labels: list[str]) -> tuple[bool, str]:
    """Verify Song-Yuan alternating vertical/horizontal orientation parity across adjacent non-zero digits."""
    # In canonical positional rod notation, place 10^p uses z for even p and h for odd p, so two
    # digits separated by d places MUST have same orientation iff d is even (and opposite iff d is odd)!
    non_zero = [(i, ORI_OF[lbl]) for i, lbl in enumerate(labels) if lbl in ORI_OF and ORI_OF[lbl] in ("z", "h")]
    if len(non_zero) < 2:
        return True, "single_or_zero"
    base_pos, base_ori = non_zero[0]
    for pos, ori in non_zero[1:]:
        same_parity = ((pos - base_pos) % 2 == 0)
        expected = base_ori if same_parity else ("h" if base_ori == "z" else "z")
        if ori != expected:
            return False, f"parity_mismatch_at_pos_{pos}({ori}!=exp_{expected})"
    return True, "ok"


def decode_unseen_board_pages(models: list, out_dir: Path) -> list[dict[str, Any]]:
    """Run live full-board decoding + parity check on top rod-dense strictly unseen Juan 7-9 pages."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Find the 2 richest rod-board pages in strictly unseen Juan 7-9!
    cands = []
    for zn in HS.TEST_ZIPS:
        zp = QIN_DIR / zn
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as zf:
            tifs = sorted(n for n in zf.namelist() if n.lower().endswith(".tif"))
            for idx, tn in enumerate(tifs):
                im = np.asarray(Image.open(io.BytesIO(zf.read(tn))).convert("L"))
                H, W = im.shape
                bw = (im < 180).astype(np.uint8) * 255
                bw_c, vmask = HS._strip_woodblock_rules(bw)
                ry0, ry1, rx0, rx1 = int(0.11 * H), int(0.89 * H), int(0.14 * W), int(0.86 * W)
                roi = bw_c[ry0:ry1, rx0:rx1]
                digs, _, _ = HS._analyze_rod_page(roi, vmask[rx0:rx1])
                if len(digs) >= 20:
                    cands.append((len(digs), str(zp), tn, idx))
    cands.sort(reverse=True)
    decoded_pages = []
    for rank, (_, zp_s, tn, idx) in enumerate(cands[:2]):
        with zipfile.ZipFile(zp_s) as zf:
            im = np.asarray(Image.open(io.BytesIO(zf.read(tn))).convert("L"))
        H, W = im.shape
        bw = (im < 180).astype(np.uint8) * 255
        bw_c, vmask = HS._strip_woodblock_rules(bw)
        ry0, ry1, rx0, rx1 = int(0.11 * H), int(0.89 * H), int(0.14 * W), int(0.86 * W)
        roi = bw_c[ry0:ry1, rx0:rx1]
        digs, _, _ = HS._analyze_rod_page(roi, vmask[rx0:rx1])
        xs, gs = [], []
        for d in digs:
            p2, g6 = HS._make_rod_patch(roi, d["x0"], d["y0"], d["x1"], d["y1"])
            xs.append(p2[0:1]); gs.append(g6)
        probs = T.ensemble_predict(models, np.stack(xs), np.stack(gs), device="cpu")
        preds = [CLASSES[int(p.argmax())] for p in probs]
        confs = [float(p.max()) for p in probs]

        # Group predicted rod digits into horizontal rows (by cy clustering within 65px) & read left-to-right!
        items = []
        for d, pr_l, cf in zip(digs, preds, confs):
            if pr_l == "other_hanzi":
                continue
            items.append({
                "x0": d["x0"] + rx0, "y0": d["y0"] + ry0, "x1": d["x1"] + rx0, "y1": d["y1"] + ry0,
                "cx": 0.5 * (d["x0"] + d["x1"]) + rx0, "cy": 0.5 * (d["y0"] + d["y1"]) + ry0,
                "pred": pr_l, "conf": round(cf, 4), "geom_lbl": d["lbl"],
            })
        items.sort(key=lambda z: z["cy"])
        rows: list[list[dict]] = []
        for it in items:
            if not rows or abs(it["cy"] - np.mean([r["cy"] for r in rows[-1]])) > 75:
                rows.append([it])
            else:
                rows[-1].append(it)

        vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        row_summaries = []
        for row in rows:
            row.sort(key=lambda z: z["cx"])
            # Split into separate column-numbers if x-gap > 220px
            sub_nums: list[list[dict]] = [[row[0]]]
            for it in row[1:]:
                if it["x0"] - sub_nums[-1][-1]["x1"] > 220:
                    sub_nums.append([it])
                else:
                    sub_nums[-1].append(it)
            for sn in sub_nums:
                lbls = [z["pred"] for z in sn]
                val_str = "".join(str(VAL_OF[l]) for l in lbls if l in VAL_OF)
                ok_par, par_note = check_suanchou_parity(lbls)
                agree = sum(1 for z in sn if z["pred"] == z["geom_lbl"])
                row_summaries.append({
                    "decoded_int": val_str, "rod_tokens": lbls, "parity_ok": ok_par, "parity_note": par_note,
                    "cnn_geom_agree": f"{agree}/{len(sn)}", "min_conf": round(min(z["conf"] for z in sn), 4),
                })
                color = (0, 160, 0) if ok_par else (0, 0, 220)
                for z in sn:
                    cv2.rectangle(vis, (z["x0"], z["y0"]), (z["x1"], z["y1"]), color, 3)
                    cv2.putText(vis, z["pred"], (z["x0"], max(20, z["y0"] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
                cv2.putText(vis, f"=> {val_str} ({'OK' if ok_par else 'PAR!'})", (sn[0]["x0"], min(H - 12, sn[0]["y1"] + 34)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 40, 0) if ok_par else (0, 0, 220), 2, cv2.LINE_AA)

        vis_s = cv2.resize(vis, (1200, int(H * (1200.0 / W))), interpolation=cv2.INTER_AREA)
        out_img = out_dir / f"suanchou_unseen_j7_9_board_{rank}.png"
        cv2.imwrite(str(out_img), vis_s)
        decoded_pages.append({
            "source_zip": Path(zp_s).name, "tif": tn, "page_idx": idx,
            "n_digits": len(items), "n_rows_decoded": len(row_summaries),
            "n_parity_ok": sum(1 for r in row_summaries if r["parity_ok"]),
            "rows": row_summaries,
        })
    return decoded_pages


def main() -> None:
    T.set_below_normal_priority()
    torch.set_num_threads(8)
    t0 = time.time()

    z_tr = np.load(CACHE_DIR / "suanchou_qin_train.npz", allow_pickle=True)
    z_te = np.load(CACHE_DIR / "suanchou_qin_test.npz", allow_pickle=True)
    lbl2i = {c: i for i, c in enumerate(CLASSES)}

    # Balance `other_hanzi` cap to 2,500 on train (keeping 100% of all 19 rod digit classes!)
    rng = np.random.default_rng(42)
    keep_idx = []
    for cname in CLASSES:
        idx = np.flatnonzero(z_tr["labels"] == cname)
        if cname == "other_hanzi" and len(idx) > 2500:
            idx = rng.choice(idx, 2500, replace=False)
        keep_idx.append(idx)
    keep_idx = np.concatenate(keep_idx)

    X_tr = z_tr["X"][keep_idx, 0:1]
    G_tr = z_tr["G"][keep_idx]
    Y_tr = np.array([lbl2i[str(l)] for l in z_tr["labels"][keep_idx]], dtype=np.int64)
    P_tr = [str(p) for p in z_tr["page_ids"][keep_idx]]

    X_te = z_te["X"][:, 0:1]
    G_te = z_te["G"]
    Y_te = np.array([lbl2i[str(l)] for l in z_te["labels"]], dtype=np.int64)

    out_dir = MODELS_ROOT / "suanchou_rods_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "round1").mkdir(exist_ok=True)
    (out_dir / "round2").mkdir(exist_ok=True)
    folds = np.array([T.page_fold(p, 3) for p in P_tr], dtype=np.int64)
    print(f"Training suanchou_rods_v1 (20 classes, 1-ch isolated ink, CPU-only): train={len(X_tr)} (Juan 1-6), test={len(X_te)} (Juan 7-9)", flush=True)

    oof_r1 = np.zeros((len(X_tr), len(CLASSES)), dtype=np.float32)
    r1_acc = []
    for f in range(3):
        tr, va = folds != f, folds == f
        net, pr = _train_fold_suanchou(X_tr[tr], G_tr[tr], Y_tr[tr], X_tr[va], G_tr[va], len(CLASSES), seed=100 + f, epochs=10)
        oof_r1[va] = pr
        torch.save({"state_dict": net.state_dict(), "class_names": CLASSES, "in_channels": 1, "n_geo": int(G_tr.shape[1])}, out_dir / "round1" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == Y_tr[va]).mean())
        r1_acc.append(round(acc, 5))
        print(f"  [{time.time()-t0:5.1f}s] R1 fold {f}: {acc:.4%}", flush=True)

    keep = oof_r1[np.arange(len(Y_tr)), Y_tr] >= 0.15
    Xk, Gk, yk, fk = X_tr[keep], G_tr[keep], Y_tr[keep], folds[keep]
    print(f"  [{time.time()-t0:5.1f}s] Self-clean: kept {int(keep.sum())}/{len(Y_tr)}, dropped {int((~keep).sum())}", flush=True)

    oof_r2 = np.zeros((len(Xk), len(CLASSES)), dtype=np.float32)
    r2_models, r2_acc = [], []
    for f in range(3):
        tr, va = fk != f, fk == f
        net, pr = _train_fold_suanchou(Xk[tr], Gk[tr], yk[tr], Xk[va], Gk[va], len(CLASSES), seed=200 + f, epochs=14)
        oof_r2[va] = pr
        r2_models.append(net)
        torch.save({"state_dict": net.state_dict(), "class_names": CLASSES, "in_channels": 1, "n_geo": int(Gk.shape[1])}, out_dir / "round2" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == yk[va]).mean())
        r2_acc.append(round(acc, 5))
        print(f"  [{time.time()-t0:5.1f}s] R2 fold {f}: {acc:.4%}", flush=True)

    # Evaluate strictly unseen Juan 7-9 (5,217 crops across all 20 classes!)
    ens = T.ensemble_predict(r2_models, X_te, G_te, device="cpu")
    pte = ens.argmax(1)
    pmax = ens.max(1)
    # Also compute rod-only accuracy (excluding other_hanzi) so Hanzi abundance doesn't mask rod errors!
    rod_m = Y_te != lbl2i["other_hanzi"]
    rod_acc = float((pte[rod_m] == Y_te[rod_m]).mean())
    rod_p95 = rod_m & (pmax >= 0.95)
    rod_p95_acc = float((pte[rod_p95] == Y_te[rod_p95]).mean()) if rod_p95.any() else None

    sel = {
        f"p>={tau:.2f}": {
            "coverage": round(float((pmax >= tau).mean()), 4),
            "acc": round(float((pte[pmax >= tau] == Y_te[pmax >= tau]).mean()), 5) if (pmax >= tau).any() else None,
            "n": int((pmax >= tau).sum()),
        }
        for tau in (0.70, 0.85, 0.95)
    }
    te_pc = {}
    for ci, cname in enumerate(CLASSES):
        m = Y_te == ci
        tp = int(((pte == ci) & m).sum())
        fp = int(((pte == ci) & (~m)).sum())
        fn = int(((pte != ci) & m).sum())
        te_pc[cname] = {"n": int(m.sum()), "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4)}

    decoded_boards = decode_unseen_board_pages(r2_models, AUDIT_OUT)

    rep = {
        "class_names": CLASSES,
        "params": count_params(r2_models[0]),
        "in_channels": 1,
        "device": "cpu",
        "elapsed_sec": round(time.time() - t0, 1),
        "train_split": "Qin Jiushao Shushu Jiuzhang Juan 1-6 (773 pp., PD_WOODBLOCK)",
        "test_split": "Qin Jiushao Shushu Jiuzhang Juan 7-9 (374 strictly unseen pp., PD_WOODBLOCK)",
        "n_train_raw": int(len(X_tr)),
        "n_dropped_r1": int((~keep).sum()),
        "n_train_r2_clean": int(len(Xk)),
        "round1_fold_acc": r1_acc,
        "round1_oof_acc": round(float((oof_r1.argmax(1) == Y_tr).mean()), 5),
        "round2_fold_acc": r2_acc,
        "round2_oof_acc": round(float((oof_r2.argmax(1) == yk).mean()), 5),
        "heldout_juan7_9": {
            "n_samples": int(len(X_te)),
            "ensemble_acc": round(float((pte == Y_te).mean()), 5),
            "rod_digits_only_n": int(rod_m.sum()),
            "rod_digits_only_acc": round(rod_acc, 5),
            "rod_digits_p95_cov": round(float(rod_p95.sum() / max(1, rod_m.sum())), 4),
            "rod_digits_p95_acc": round(rod_p95_acc, 5) if rod_p95_acc is not None else None,
            "selective": sel,
            "per_class": te_pc,
        },
        "unseen_board_decoding_demo": decoded_boards,
    }
    (out_dir / "train_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== suanchou_rods_v1 COMPLETE ===", flush=True)
    print(f"R2 OOF: {rep['round2_oof_acc']:.4%} | Unseen Juan 7-9 ALL: {rep['heldout_juan7_9']['ensemble_acc']:.4%} | RODS-ONLY ({int(rod_m.sum())}): {rod_acc:.4%} (p>=0.95: {rod_p95_acc:.4%} @ {rep['heldout_juan7_9']['rod_digits_p95_cov']:.1%} cov)", flush=True)
    for b in decoded_boards:
        print(f"Board {b['source_zip']} p{b['page_idx']}: {b['n_digits']} digits, {b['n_rows_decoded']} numbers decoded, parity_ok={b['n_parity_ok']}/{b['n_rows_decoded']}", flush=True)


if __name__ == "__main__":
    main()
