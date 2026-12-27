"""Train 1-channel ISOLATED-INK, 180-degree turned-type-equivariant `u` vs `n` specialist (`turn_un_iso_v1`).

Two visual-audit discoveries built directly into this specialist:
  1. Isolated Channel 0 ONLY (blind to flanking letters): prevents the 2-channel model's
     trigram language-prior bias (`i_d -> n` on Bianchi `B2_p573: iudichiamo` and
     `N_ll -> u` on Steinitz `M2_p051: Nnll`).
  2. Physical turned-type augmentation (`rot180` + label swap `u <-> n` on 50% of training
     samples): in 19th-century movable metal type, a turned `n` printed as `u` carries `n`'s
     inverted serifs (not a normal `u`'s serifs). Augmenting with `rot180(u) -> n` and
     `rot180(n) -> u` forces pure arch-orientation geometry (bottom arch = u, top arch = n)
     and eliminates serif-shortcut overfitting!

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import oof_trainer as T
from model import ContextGlyphNet, count_params
from build_19c_specialists import CACHE_DIR, MODELS_ROOT, select_specialist_data


def train_fold_rot180(
    X_tr: np.ndarray,
    G_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    G_va: np.ndarray,
    seed: int = 0,
    epochs: int = 6,
    batch_size: int = 256,
    device: str = "cpu",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Use ONLY size-invariant/orientation-free geometry [w/med_h, h/med_h, aspect, ink_mean]
    # (zero out line_top/line_bot slots or keep 6 floats with neutral 0.5 so model stays API-compatible with ContextGlyphNet)
    G_tr_n = G_tr.copy()
    G_tr_n[:, 3:5] = 0.5
    G_va_n = G_va.copy()
    G_va_n[:, 3:5] = 0.5

    net = ContextGlyphNet(n_classes=2, in_channels=1, n_geo=6).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    steps = max(1, (len(X_tr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps * epochs + 1)

    n = len(X_tr)
    rng = np.random.default_rng(seed + 777)
    for _ep in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for k in range(0, n, batch_size):
            idx = perm[k : k + batch_size]
            if len(idx) < 4:
                continue
            xb = torch.from_numpy(X_tr[idx]).float().div_(255.0).to(device)
            gb = torch.from_numpy(G_tr_n[idx]).float().to(device)
            yb = torch.from_numpy(y_tr[idx]).long().to(device)

            # Physical turned-type augmentation: rotate 50% of batch by 180 deg and flip u <-> n!
            flip_m = torch.from_numpy(rng.random(len(idx)) < 0.5).to(device)
            if flip_m.any():
                xb[flip_m] = torch.flip(xb[flip_m], dims=(2, 3))
                yb[flip_m] = 1 - yb[flip_m]

            sx, sy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if sx != 0 or sy != 0:
                xb = torch.roll(xb, shifts=(sx, sy), dims=(2, 3))

            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb, gb), yb, label_smoothing=0.02)
            loss.backward()
            opt.step()
            sched.step()

    probs_va = T._predict_probs(net, X_va, G_va_n, device=device)
    return net, probs_va


def main():
    T.set_below_normal_priority()
    torch.set_num_threads(12)
    t0 = time.time()

    ztr = np.load(CACHE_DIR / "train_1696p.npz", allow_pickle=True)
    zva = np.load(CACHE_DIR / "val_77p.npz", allow_pickle=True)
    spec = [("u", ["prose:u"], 12000), ("n", ["prose:n"], 12000)]
    X, G, y, pids, cnames = select_specialist_data(ztr["X"], ztr["G"], ztr["labels"], ztr["page_ids"], spec, seed=22)
    Xt, Gt, yt, _, _ = select_specialist_data(zva["X"], zva["G"], zva["labels"], zva["page_ids"], [("u", ["prose:u"], 0), ("n", ["prose:n"], 0)], seed=22)
    X = X[:, 0:1, :, :]
    Xt = Xt[:, 0:1, :, :]
    Gt_n = Gt.copy()
    Gt_n[:, 3:5] = 0.5

    out_dir = MODELS_ROOT / "turn_un_iso_v1"
    (out_dir / "round1").mkdir(parents=True, exist_ok=True)
    (out_dir / "round2").mkdir(parents=True, exist_ok=True)
    folds = np.array([T.page_fold(pid, 3) for pid in pids], dtype=np.int64)

    # Round 1
    oof_r1 = np.zeros((len(X), 2), dtype=np.float32)
    r1_acc = []
    for f in range(3):
        tr, va = folds != f, folds == f
        net, pr = train_fold_rot180(X[tr], G[tr], y[tr], X[va], G[va], seed=100 + f, epochs=4, batch_size=256)
        oof_r1[va] = pr
        torch.save({"state_dict": net.state_dict(), "class_names": cnames, "in_channels": 1, "n_geo": 6}, out_dir / "round1" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == y[va]).mean())
        r1_acc.append(round(acc, 5))
        print(f"[{time.time()-t0:5.1f}s] Round 1 fold {f}: unseen-page acc = {acc:.4%}", flush=True)

    keep = oof_r1[np.arange(len(y)), y] >= 0.15
    Xk, Gk, yk, fk = X[keep], G[keep], y[keep], folds[keep]
    print(f"[{time.time()-t0:5.1f}s] Self-clean: kept {int(keep.sum())}/{len(y)}, dropped {int((~keep).sum())}", flush=True)

    # Round 2
    oof_r2 = np.zeros((len(Xk), 2), dtype=np.float32)
    r2_models, r2_acc = [], []
    for f in range(3):
        tr, va = fk != f, fk == f
        net, pr = train_fold_rot180(Xk[tr], Gk[tr], yk[tr], Xk[va], Gk[va], seed=200 + f, epochs=6, batch_size=256)
        oof_r2[va] = pr
        r2_models.append(net)
        torch.save({"state_dict": net.state_dict(), "class_names": cnames, "in_channels": 1, "n_geo": 6}, out_dir / "round2" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == yk[va]).mean())
        r2_acc.append(round(acc, 5))
        print(f"[{time.time()-t0:5.1f}s] Round 2 fold {f}: unseen-page acc = {acc:.4%}", flush=True)

    # Held-out unseen 77-page test (normal + 180-deg synthetic turned-type test!)
    ens = sum(T._predict_probs(m, Xt, Gt_n, device="cpu") for m in r2_models) / 3.0
    Xt_rot = np.ascontiguousarray(np.rot90(Xt, 2, axes=(2, 3)))
    ens_rot = sum(T._predict_probs(m, Xt_rot, Gt_n, device="cpu") for m in r2_models) / 3.0
    acc_te = float((ens.argmax(1) == yt).mean())
    acc_rot = float((ens_rot.argmax(1) == (1 - yt)).mean())
    pmax = ens.max(1)
    sel = {
        f"p>={tau:.2f}": {
            "coverage": round(float((pmax >= tau).mean()), 4),
            "acc": round(float((ens.argmax(1)[pmax >= tau] == yt[pmax >= tau]).mean()), 5) if (pmax >= tau).any() else None,
            "n": int((pmax >= tau).sum()),
        }
        for tau in (0.70, 0.85, 0.95)
    }
    print(f"[{time.time()-t0:5.1f}s] HELD-OUT UNSEEN TEST: normal={acc_te:.4%}, rot180-turned={acc_rot:.4%} | p>=0.95: {sel['p>=0.95']}", flush=True)

    rep = {
        "class_names": cnames,
        "params": count_params(r2_models[0]),
        "device": "cpu",
        "augmentation": "rot180_label_swap_50pct_plus_shift2px",
        "elapsed_sec": round(time.time() - t0, 1),
        "n_train_raw": int(len(X)),
        "n_train_pages": len(set(pids)),
        "n_dropped_r1": int((~keep).sum()),
        "n_train_r2_clean": int(len(Xk)),
        "round1_fold_acc": r1_acc,
        "round1_oof_acc": round(float((oof_r1.argmax(1) == y).mean()), 5),
        "round2_fold_acc": r2_acc,
        "round2_oof_acc": round(float((oof_r2.argmax(1) == yk).mean()), 5),
        "heldout_test": {
            "n_samples": int(len(Xt)),
            "ensemble_acc": round(acc_te, 5),
            "rot180_turned_acc": round(acc_rot, 5),
            "selective": sel,
        },
    }
    (out_dir / "train_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
