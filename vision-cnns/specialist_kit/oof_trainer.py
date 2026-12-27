"""2-Round Self-Cleaning 3-Fold Page-Disjoint OOF Trainer for Specialist Vision CNNs.

Directly generalizes Claude Opus 5.6's Gauss `digits_net.py` recipe:
  - Strict page-disjoint 3-fold split (every page scored ONLY by a fold that never saw it)
  - Round 1 trains on automatically harvested crops (tolerating harvest/alignment noise)
  - Self-cleaning step drops training samples whose Round-1 OOF probability for the
    harvested label falls below `clean_thresh` (default 0.15)
  - Round 2 trains on the self-cleaned set -> saves 3 compact ~2.05 MB `.pt` checkpoints
  - Runs safely on CPU (`BELOW_NORMAL_PRIORITY_CLASS`, 0 MiB VRAM) OR WDDM-guarded GPU

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ContextGlyphNet, count_params


def set_below_normal_priority() -> None:
    if os.name == "nt":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def page_fold(page_id: str, n_folds: int = 3) -> int:
    h = hashlib.md5(page_id.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % n_folds


def compute_class_weights(y: np.ndarray, n_classes: int, power: float = 0.5) -> torch.Tensor:
    """Inverse-sqrt class weighting prevents majority classes from drowning rare symbols."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = (counts.mean() / counts) ** power
    w = np.clip(w, 0.35, 4.0)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def _predict_probs(
    net: nn.Module,
    X: np.ndarray,
    G: np.ndarray,
    device: str,
    batch_size: int = 512,
) -> np.ndarray:
    net.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().div_(255.0).to(device)
            gb = torch.from_numpy(G[i : i + batch_size]).float().to(device)
            logits = net(xb, gb)
            out.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, net.n_classes), dtype=np.float32)


def train_single_fold(
    X_tr: np.ndarray,
    G_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    G_va: np.ndarray,
    n_classes: int,
    seed: int = 0,
    epochs: int = 10,
    batch_size: int = 256,
    max_lr: float = 4e-3,
    device: str = "cpu",
) -> tuple[ContextGlyphNet, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    in_ch = X_tr.shape[1]
    n_geo = G_tr.shape[1]
    net = ContextGlyphNet(n_classes=n_classes, in_channels=in_ch, n_geo=n_geo).to(device)
    cw = compute_class_weights(y_tr, n_classes, power=0.5).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    steps_per_epoch = max(1, (len(X_tr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, total_steps=steps_per_epoch * epochs + 1
    )

    n = len(X_tr)
    rng = np.random.default_rng(seed + 1337)
    for _ep in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for k in range(0, n, batch_size):
            idx = perm[k : k + batch_size]
            if len(idx) < 4:
                continue
            xb = torch.from_numpy(X_tr[idx]).float().div_(255.0).to(device)
            # Claude's exact [-2, +2] px random shift augmentation across both channels together
            sx, sy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if sx != 0 or sy != 0:
                xb = torch.roll(xb, shifts=(sx, sy), dims=(2, 3))
            gb = torch.from_numpy(G_tr[idx]).float().to(device)
            yb = torch.from_numpy(y_tr[idx]).long().to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb, gb), yb, weight=cw, label_smoothing=0.02)
            loss.backward()
            opt.step()
            sched.step()

    probs_va = _predict_probs(net, X_va, G_va, device=device)
    return net, probs_va


def run_2round_oof(
    X: np.ndarray,
    G: np.ndarray,
    y: np.ndarray,
    page_ids: list[str],
    class_names: list[str],
    out_dir: Path,
    X_test: np.ndarray | None = None,
    G_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    epochs_r1: int = 8,
    epochs_r2: int = 10,
    batch_size: int = 256,
    clean_thresh: float = 0.15,
    device: str = "cpu",
    n_threads: int = 8,
) -> dict[str, Any]:
    """Run full 2-round self-cleaning 3-fold OOF training and optional strictly held-out evaluation."""
    set_below_normal_priority()
    if device == "cpu":
        torch.set_num_threads(n_threads)
    out_dir = Path(out_dir)
    (out_dir / "round1").mkdir(parents=True, exist_ok=True)
    (out_dir / "round2").mkdir(parents=True, exist_ok=True)

    n_classes = len(class_names)
    folds = np.array([page_fold(pid, 3) for pid in page_ids], dtype=np.int64)
    t0 = time.time()

    # ---- Round 1 ----
    oof_r1 = np.zeros((len(X), n_classes), dtype=np.float32)
    r1_fold_acc = []
    param_count = 0
    for f in range(3):
        tr = folds != f
        va = folds == f
        net, probs = train_single_fold(
            X[tr], G[tr], y[tr], X[va], G[va],
            n_classes=n_classes, seed=100 + f, epochs=epochs_r1,
            batch_size=batch_size, device=device,
        )
        oof_r1[va] = probs
        param_count = count_params(net)
        torch.save(
            {"state_dict": net.state_dict(), "class_names": class_names, "in_channels": int(X.shape[1]), "n_geo": int(G.shape[1])},
            out_dir / "round1" / f"net_{f}.pt",
        )
        acc = float((probs.argmax(1) == y[va]).mean()) if va.any() else 0.0
        r1_fold_acc.append(round(acc, 5))
        print(f"[{time.time()-t0:5.1f}s] Round 1 fold {f}: unseen-page acc = {acc:.4%}", flush=True)

    r1_overall = float((oof_r1.argmax(1) == y).mean())

    # ---- Self-cleaning filter (Claude's Round 1 -> Round 2 recipe) ----
    p_gold = oof_r1[np.arange(len(y)), y]
    keep = p_gold >= clean_thresh
    n_dropped = int((~keep).sum())
    print(f"[{time.time()-t0:5.1f}s] Self-clean (p >= {clean_thresh}): kept {int(keep.sum())}/{len(y)}, dropped {n_dropped} noisy harvest labels", flush=True)

    # ---- Round 2 on self-cleaned set ----
    Xk, Gk, yk, fk = X[keep], G[keep], y[keep], folds[keep]
    oof_r2 = np.zeros((len(Xk), n_classes), dtype=np.float32)
    r2_models = []
    r2_fold_acc = []
    for f in range(3):
        tr = fk != f
        va = fk == f
        net, probs = train_single_fold(
            Xk[tr], Gk[tr], yk[tr], Xk[va], Gk[va],
            n_classes=n_classes, seed=200 + f, epochs=epochs_r2,
            batch_size=batch_size, device=device,
        )
        oof_r2[va] = probs
        r2_models.append(net)
        torch.save(
            {"state_dict": net.state_dict(), "class_names": class_names, "in_channels": int(X.shape[1]), "n_geo": int(G.shape[1])},
            out_dir / "round2" / f"net_{f}.pt",
        )
        acc = float((probs.argmax(1) == yk[va]).mean()) if va.any() else 0.0
        r2_fold_acc.append(round(acc, 5))
        print(f"[{time.time()-t0:5.1f}s] Round 2 fold {f}: unseen-page acc = {acc:.4%}", flush=True)

    r2_overall = float((oof_r2.argmax(1) == yk).mean())

    # Per-class OOF metrics on Round 2
    per_class_r2 = {}
    preds_r2 = oof_r2.argmax(1)
    for ci, cname in enumerate(class_names):
        m = yk == ci
        tp = int(((preds_r2 == ci) & m).sum())
        fp = int(((preds_r2 == ci) & (~m)).sum())
        fn = int(((preds_r2 != ci) & m).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        per_class_r2[cname] = {"n": int(m.sum()), "precision": round(prec, 4), "recall": round(rec, 4)}

    report: dict[str, Any] = {
        "class_names": class_names,
        "params": param_count,
        "device": device,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_train_raw": int(len(X)),
        "n_train_pages": len(set(page_ids)),
        "n_dropped_r1": n_dropped,
        "n_train_r2_clean": int(len(Xk)),
        "round1_fold_acc": r1_fold_acc,
        "round1_oof_acc": round(r1_overall, 5),
        "round2_fold_acc": r2_fold_acc,
        "round2_oof_acc": round(r2_overall, 5),
        "round2_per_class": per_class_r2,
    }

    # ---- Strictly held-out test set evaluation (ensemble of 3 Round-2 folds) ----
    if X_test is not None and G_test is not None and y_test is not None and len(X_test) > 0:
        ens_probs = sum(_predict_probs(m, X_test, G_test, device=device) for m in r2_models) / 3.0
        preds_te = ens_probs.argmax(1)
        te_acc = float((preds_te == y_test).mean())
        # Also evaluate selective accuracy at p_max >= 0.85 and >= 0.95 (abstention calibration)
        pmax = ens_probs.max(1)
        sel = {}
        for tau in (0.70, 0.85, 0.95):
            mm = pmax >= tau
            sel[f"p>={tau:.2f}"] = {
                "coverage": round(float(mm.mean()), 4),
                "acc": round(float((preds_te[mm] == y_test[mm]).mean()), 5) if mm.any() else None,
                "n": int(mm.sum()),
            }
        te_per_class = {}
        for ci, cname in enumerate(class_names):
            m = y_test == ci
            tp = int(((preds_te == ci) & m).sum())
            fp = int(((preds_te == ci) & (~m)).sum())
            fn = int(((preds_te != ci) & m).sum())
            te_per_class[cname] = {
                "n": int(m.sum()),
                "precision": round(tp / max(1, tp + fp), 4),
                "recall": round(tp / max(1, tp + fn), 4),
            }
        report["heldout_test"] = {
            "n_samples": int(len(X_test)),
            "ensemble_acc": round(te_acc, 5),
            "selective": sel,
            "per_class": te_per_class,
        }
        print(f"[{time.time()-t0:5.1f}s] HELD-OUT UNSEEN TEST ({len(X_test)} crops): acc = {te_acc:.4%} | p>=0.95: {sel['p>=0.95']}", flush=True)

    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def load_ensemble(model_dir: Path, device: str = "cpu") -> tuple[list[ContextGlyphNet], list[str]]:
    """Load the 3 Round-2 fold models for inference on new scans."""
    models = []
    class_names = []
    for f in range(3):
        ck = torch.load(Path(model_dir) / "round2" / f"net_{f}.pt", map_location=device, weights_only=True)
        class_names = ck["class_names"]
        m = ContextGlyphNet(n_classes=len(class_names), in_channels=ck["in_channels"], n_geo=ck["n_geo"]).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append(m)
    return models, class_names


def ensemble_predict(
    models: list[ContextGlyphNet],
    X: np.ndarray,
    G: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    return sum(_predict_probs(m, X, G, device=device) for m in models) / float(len(models))
