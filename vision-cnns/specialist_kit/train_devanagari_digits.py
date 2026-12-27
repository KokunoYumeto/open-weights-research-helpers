r"""Wave 3B Non-European Specialist CNN: Printed Devanagari Numerals `0-9` (`devanagari_digits_v1`, CC0-1.0).

Trains an 11-class 1-channel isolated-ink micro-CNN (`d0`..`d9` = `०`..`९` + `other_devanagari`,
~508K params, ~2.0 MB/fold, CPU-only, 0 MiB VRAM) using Claude Opus 5.6's 2-round self-cleaning
3-fold page-disjoint OOF recipe with ZERO manual labeling and ZERO Tesseract dependency:

  - Exact deterministic self-supervision from sequential recto/verso Devanagari page headers
    (`page_num = pdf_idx - offset`, keeping only pages with exact 1-to-1 `len(ccs) == len(str(page_num))`)
    across 100% US+EU public-domain pre-1930 Indian mathematical prints:
      * Train (`3` distinct Benares/Bombay prints):
          - Kamalakara *Siddhantatattvaviveka* (Sudhakara Dvivedin, Benares 1885, `PD_PRINT_1885`)
          - Bhaskara II *Siddhantasiromani* (Bapu Deva Sastri, Benares 1891, `PD_PRINT_1891`)
          - Jagannatha Samrat *Rekhaganita* Vol. 1 (Trivedi, Bombay 1901, `PD_PRINT_1901`)
      * Strictly Unseen Held-Out Test #1 (separate volume):
          - Jagannatha Samrat *Rekhaganita* Vol. 2 (Trivedi, Bombay 1902, `PD_PRINT_1902`)
      * Strictly Unseen Held-Out Test #2 (completely unseen 4th publisher/typeface!):
          - Bhaskara II *Siddhantasiromani* (Muralidhara Jha, Benares 1917, `PD_PRINT_1917`)

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pypdfium2 as pdfium
import torch
import torch.nn.functional as F

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))
import extract as E
import oof_trainer as T
from model import ContextGlyphNet, count_params

INDIA_DIR = Path(os.environ.get("INDIA_SCANS_DIR", "./non_european_scans/A_India"))
CACHE_DIR = Path(os.environ.get("SPECIALIST_CNN_CACHE_DIR", "./data/specialist_cnns_v1_cache"))
AUDIT_OUT = Path(os.environ.get("AUDIT_OUT_DIR", "./audit_out"))
MODELS_ROOT = KIT_DIR.parent / "models"

CLASSES = [f"d{k}" for k in range(10)] + ["other_devanagari"]

BOOKS = {
    "kamalakara_1885": {
        "rel": "Kamalakara_Siddhantatattvaviveka/siddhantatattvavivekabhattakamalakarahisownsheshavasanaed.sudhakardubechowkambha1885_673_Siddhanta_Tattva_Viveka_Bhatta_Kamalakara_his_own_Shesha_Vasana_Ed._Sudhakar_Dube_Chowkamb.pdf",
        "layout": "corner",
        "segments": [(20, 420, 11)],
        "y_band": (0.04, 0.14),
    },
    "bhaskara_1891": {
        "rel": "BhaskaraII_Siddhantasiromani/iecl-siddhanta-shiromani-vasana-bhashya-by-bhaskarachar_Siddhanta_Shiromani_Vasana_Bhashya_By_Bhaskaracharya_Edited_By_Bapu_Deva_Sastri_Sanskrit_a.pdf",
        "layout": "corner",
        "segments": [(22, 425, 20)],
        "y_band": (0.06, 0.17),
    },
    "jagannatha_1901": {
        "rel": "Jagannatha_Samrat/Jagannatha_Samrat_The_Rekhaganita_VOL_1_Rekhaganita_VOL_I.pdf",
        "layout": "center",
        "segments": [(75, 265, 64)],
        "y_band": (0.04, 0.13),
    },
    "jagannatha_1902": {
        "rel": "Jagannatha_Samrat/in.ernet.dli.2015.326935_2015.326935.The-Rekhaganita.pdf",
        "layout": "center",
        "segments": [(16, 222, 14)],
        "y_band": (0.04, 0.13),
    },
    "bhaskara_1917": {
        "rel": "BhaskaraII_Siddhantasiromani/in.ernet.dli.2015.485404_2015.485404.Siddhanta-Siromani.pdf",
        "layout": "boxed_corner",
        "segments": [(18, 65, 4), (175, 225, 0)],
        "y_band": (0.05, 0.16),
    },
}


def _make_1ch_digit_patch(gray_crop: np.ndarray, mask: np.ndarray, bw1: int, bh1: int) -> tuple[np.ndarray, np.ndarray]:
    """Build 1-channel 40x40 isolated-ink patch + 6 strictly scale-invariant intrinsic shape ratios."""
    inv = np.clip(255 - gray_crop, 0, 255).astype(np.uint8)
    iso = cv2.bitwise_and(inv, inv, mask=mask)
    side = max(bw1, bh1)
    pad = max(2, int(round(0.12 * side)))
    sq = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.uint8)
    oy = pad + (side - bh1) // 2
    ox = pad + (side - bw1) // 2
    sq[oy : oy + bh1, ox : ox + bw1] = iso
    ch0 = cv2.resize(sq, (40, 40), interpolation=cv2.INTER_AREA)

    m_bin = mask > 0
    ink_dens = float(m_bin.mean())
    top_ink = float(m_bin[: max(1, bh1 // 3), :].mean())
    bot_ink = float(m_bin[max(0, bh1 - max(1, bh1 // 3)) :, :].mean())
    left_ink = float(m_bin[:, : max(1, bw1 // 3)].mean())
    right_ink = float(m_bin[:, max(0, bw1 - max(1, bw1 // 3)) :].mean())
    geo = np.array(
        [
            min(bw1 / max(1.0, float(bh1)), 3.0),
            ink_dens,
            top_ink,
            bot_ink,
            left_ink,
            right_ink,
        ],
        dtype=np.float32,
    )
    return ch0[None, :, :], geo


def _harvest_book_chunk(args: tuple[str, str, str, tuple[float, float], list[tuple[int, int]], bool]) -> list[dict[str, Any]]:
    T.set_below_normal_priority()
    book_name, pdf_s, layout, y_band, page_pairs, harvest_neg = args
    doc = pdfium.PdfDocument(pdf_s)
    out: list[dict[str, Any]] = []
    n_pages = len(doc)

    for pdf_idx, expected_num in page_pairs:
        if not (0 <= pdf_idx < n_pages) or expected_num <= 0:
            continue
        try:
            im = np.asarray(doc[pdf_idx].render(scale=3.0).to_pil().convert("L"))
        except Exception:
            continue
        H, W = im.shape
        bw = E.binarize_page(im)
        # Strip long frame lines (critical for boxed Bhaskara II 1917 & borders)
        h_rule = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, max(80, W // 6)), np.uint8))
        v_rule = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((max(80, H // 8), 1), np.uint8))
        bw_c = cv2.bitwise_and(bw, cv2.bitwise_not(cv2.dilate(h_rule, np.ones((7, 5), np.uint8)) | cv2.dilate(v_rule, np.ones((5, 7), np.uint8))))

        # Find the TOPMOST running-header text line across the top 16% of the page (avoiding body line 1!)
        y_start = int(0.065 * H) if book_name == "bhaskara_1891" else int(0.025 * H)
        y_end = int(0.145 * H)
        if layout == "center":
            x0, x1 = int(0.40 * W), int(0.60 * W)
        else:
            if expected_num % 2 == 0:
                x0, x1 = int(0.04 * W), int(0.28 * W)
            else:
                x0, x1 = int(0.72 * W), int(0.96 * W)

        roi_bw = bw_c[y_start:y_end, x0:x1]
        roi_gr = im[y_start:y_end, x0:x1]
        num, lab, st, _ = cv2.connectedComponentsWithStats(roi_bw, connectivity=8)
        cands = []
        for i in range(1, num):
            cx, cy, cw, ch, ar = [int(v) for v in st[i]]
            # Allow tiny Devanagari `०` (down to 10x10 px, area >= 30)!
            if ar < 30 or not (10 <= ch <= 64) or not (8 <= cw <= 52):
                continue
            if cw / float(ch) > 1.45 or ch / float(cw) > 3.2:
                continue
            cands.append({"id": i, "x": cx, "y": cy, "w": cw, "h": ch, "cy": cy + 0.5 * ch})

        s = str(expected_num)
        if not cands:
            continue
        # Cluster vertically within 20px and ONLY inspect the TOPMOST non-tiny cluster (running header line!)
        cands.sort(key=lambda c: c["cy"])
        clusters: list[list[dict]] = [[cands[0]]]
        for c in cands[1:]:
            if abs(c["cy"] - np.mean([z["cy"] for z in clusters[-1]])) <= 20:
                clusters[-1].append(c)
            else:
                clusters.append([c])

        # Only look at the topmost horizontal line (never fall down into body Sanskrit text!)
        top_cl = clusters[0]
        top_cl.sort(key=lambda c: c["x"])
        sub_cl: list[list[dict]] = [[top_cl[0]]]
        for c in top_cl[1:]:
            if c["x"] - (sub_cl[-1][-1]["x"] + sub_cl[-1][-1]["w"]) <= 28:
                sub_cl[-1].append(c)
            else:
                sub_cl.append([c])

        chosen = None
        # For corner layouts, pick the outermost cluster (leftmost for even, rightmost for odd)
        if layout != "center":
            sub_cl = [sub_cl[0]] if (expected_num % 2 == 0) else [sub_cl[-1]]
        for sc in sub_cl:
            if len(sc) == len(s):
                hs = [z["h"] for z in sc]
                max_ratio = 2.4 if "0" in s else 1.45
                if max(hs) / max(1.0, float(min(hs))) <= max_ratio:
                    # Reject accidental 2-letter Sanskrit header words (shirorekha top bar makes top_ink > 0.65!)
                    ok_digs = True
                    for ch_d, z in zip(s, sc):
                        m_z = (lab[z["y"] : z["y"] + z["h"], z["x"] : z["x"] + z["w"]] == z["id"])
                        if float(m_z[: max(1, z["h"] // 5), :].mean()) > 0.72:
                            ok_digs = False
                            break
                        # Reject tiny stray specks claiming to be non-zero digits!
                        if ch_d != "0" and z["h"] < 15:
                            ok_digs = False
                            break
                    if ok_digs:
                        chosen = sc
                        break

        pid = f"{book_name}_p{pdf_idx:04d}"
        if chosen is not None:
            for ch_d, c in zip(s, chosen):
                x, y, w1, h1 = c["x"], c["y"], c["w"], c["h"]
                mask = (lab[y : y + h1, x : x + w1] == c["id"]).astype(np.uint8) * 255
                p1, g6 = _make_1ch_digit_patch(roi_gr[y : y + h1, x : x + w1], mask, w1, h1)
                out.append({"page_id": pid, "label": f"d{ch_d}", "patch": p1, "geo": g6})

        # Harvest `other_devanagari` INCLUDING digit-sized single aksharas, shirorekha chunks, and dandas!
        # Exclude pages with dense inline digits by sampling wide shirorekha words + single aksharas with top-bar!
        if harvest_neg and (pdf_idx % 4 == 0):
            by0, by1 = int(0.24 * H), int(0.84 * H)
            bx0, bx1 = int(0.12 * W), int(0.88 * W)
            body_bw = bw_c[by0:by1, bx0:bx1]
            body_gr = im[by0:by1, bx0:bx1]
            nb, blab, bst, _ = cv2.connectedComponentsWithStats(body_bw, connectivity=8)
            neg_c = []
            for i in range(1, nb):
                x, y, w1, h1, ar = [int(v) for v in bst[i]]
                if ar < 55:
                    continue
                # (a) Multi-letter shirorekha words, (b) dandas, (c) SINGLE digit-sized Devanagari aksharas (has top headline bar!)
                if (w1 >= 42 and 16 <= h1 <= 75 and w1 <= 150) or (4 <= w1 <= 13 and 24 <= h1 <= 65):
                    neg_c.append((i, x, y, w1, h1))
                elif 14 <= w1 <= 44 and 18 <= h1 <= 56:
                    m_i = (blab[y : y + h1, x : x + w1] == i)
                    # Strong horizontal shirorekha headline bar across top 22% guarantees it's a Devanagari letter, not a digit!
                    if float(m_i[: max(1, h1 // 4), :].max(axis=0).mean()) >= 0.78 and float(m_i[: max(1, h1 // 5), :].mean()) >= 0.42:
                        neg_c.append((i, x, y, w1, h1))
            rng = random.Random(pdf_idx * 97 + (hash(book_name) & 0xFFFF))
            if len(neg_c) > 20:
                neg_c = rng.sample(neg_c, 20)
            for i, x, y, w1, h1 in neg_c:
                mask = (blab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
                p1, g6 = _make_1ch_digit_patch(body_gr[y : y + h1, x : x + w1], mask, w1, h1)
                out.append({"page_id": pid, "label": "other_devanagari", "patch": p1, "geo": g6})
    return out


def harvest_books(book_keys: list[str], out_npz: Path, harvest_neg: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.time()
    jobs = []
    for bk in book_keys:
        cfg = BOOKS[bk]
        pdf_p = INDIA_DIR / cfg["rel"]
        if not pdf_p.exists():
            continue
        pairs = []
        for lo, hi, off in cfg["segments"]:
            for idx in range(lo, hi + 1):
                pairs.append((idx, idx - off))
        # Split into 25-page chunks across 6 CPU workers
        for k in range(0, len(pairs), 25):
            jobs.append((bk, str(pdf_p), cfg["layout"], cfg["y_band"], pairs[k : k + 25], harvest_neg))
    samples = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_harvest_book_chunk, jobs):
            samples.extend(res)
    X = np.stack([s["patch"] for s in samples], axis=0)
    G = np.stack([s["geo"] for s in samples], axis=0)
    L = np.array([s["label"] for s in samples], dtype=object)
    P = np.array([s["page_id"] for s in samples], dtype=object)
    print(f"Harvested {book_keys} in {time.time()-t0:.1f}s -> {len(X)} crops ({len(set(P))} pp): {dict(sorted(collections.Counter(L).items()))}", flush=True)
    np.savez_compressed(out_npz, X=X, G=G, labels=L, page_ids=P)
    return X, G, L, P


def _save_sheet_1ch(X: np.ndarray, L: np.ndarray, classes: list[str], out_png: Path, cols: int = 14) -> None:
    rows = []
    rng = np.random.default_rng(42)
    for cname in classes:
        idx = np.flatnonzero(L == cname)
        if len(idx) == 0:
            continue
        sel = rng.choice(idx, min(cols, len(idx)), replace=False)
        row = np.full((50, 150 + cols * 46), 245, dtype=np.uint8)
        cv2.putText(row, f"{cname} ({len(idx)})", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.44, 0, 1, cv2.LINE_AA)
        for j, k in enumerate(sel):
            ox = 150 + j * 46
            row[5:45, ox : ox + 40] = 255 - X[k, 0]
            cv2.rectangle(row, (ox - 1, 4), (ox + 40, 45), 160, 1)
        rows.append(row)
    if rows:
        cv2.imwrite(str(out_png), np.vstack(rows))


def _train_fold_dev(X_tr, G_tr, y_tr, X_va, G_va, n_cls: int, seed: int, epochs: int = 14, bs: int = 128):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    net = ContextGlyphNet(n_classes=n_cls, in_channels=1, n_geo=G_tr.shape[1])
    cw = T.compute_class_weights(y_tr, n_cls, power=0.5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    steps = max(1, (len(X_tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps * epochs + 1)
    rng = np.random.default_rng(seed + 4321)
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
            # Stroke-weight + contrast jitter for cross-foundry generalization (thick 1885 -> thin 1917!)
            xb = torch.clamp(xb * float(rng.uniform(0.65, 1.35)), 0.0, 1.0)
            r = float(rng.random())
            if r < 0.30:
                xb = 0.58 * xb + 0.42 * F.max_pool2d(xb, 3, 1, 1)
            elif r < 0.60:
                xb = 0.60 * xb + 0.40 * (-F.max_pool2d(-xb, 3, 1, 1))
            gb = torch.from_numpy(G_tr[idx]).float()
            yb = torch.from_numpy(y_tr[idx]).long()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb, gb), yb, weight=cw, label_smoothing=0.02)
            loss.backward()
            opt.step()
            sched.step()
    return net, T._predict_probs(net, X_va, G_va, device="cpu")


def _eval_split(models: list, X: np.ndarray, G: np.ndarray, L: np.ndarray, lbl2i: dict[str, int]) -> dict[str, Any]:
    Y = np.array([lbl2i[str(l)] for l in L], dtype=np.int64)
    ens = T.ensemble_predict(models, X, G, device="cpu")
    pte = ens.argmax(1)
    pmax = ens.max(1)
    dig_m = Y < 10
    dig_acc = float((pte[dig_m] == Y[dig_m]).mean()) if dig_m.any() else 0.0
    d95 = dig_m & (pmax >= 0.95)
    d95_acc = float((pte[d95] == Y[d95]).mean()) if d95.any() else None
    pc = {}
    for ci, cname in enumerate(CLASSES):
        m = Y == ci
        if not m.any():
            continue
        tp = int(((pte == ci) & m).sum())
        fp = int(((pte == ci) & (~m)).sum())
        fn = int(((pte != ci) & m).sum())
        pc[cname] = {"n": int(m.sum()), "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4)}
    return {
        "n_total": int(len(X)),
        "all_acc": round(float((pte == Y).mean()), 5),
        "digits_only_n": int(dig_m.sum()),
        "digits_only_acc": round(dig_acc, 5),
        "digits_p95_cov": round(float(d95.sum() / max(1, dig_m.sum())), 4),
        "digits_p95_acc": round(d95_acc, 5) if d95_acc is not None else None,
        "per_class": pc,
    }


def _demo_inline_astronomical_numbers(models: list, out_dir: Path) -> None:
    """Visual verification on completely unseen Bhaskara II 1911 p380 (contains 56° 36' 23\" and 2870' 13\"!)."""
    pdf_p = INDIA_DIR / "BhaskaraII_Siddhantasiromani/in.ernet.dli.2015.406050_2015.406050.Siddhanta-Siromani.pdf"
    if not pdf_p.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_p))
    im = np.asarray(doc[380].render(scale=3.0).to_pil().convert("L"))
    H, W = im.shape
    roi_gr = im[int(0.05 * H) : int(0.35 * H), :]
    bw = E.binarize_page(roi_gr)
    num, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    vis = cv2.cvtColor(roi_gr, cv2.COLOR_GRAY2BGR)
    xs, gs, boxes = [], [], []
    for i in range(1, num):
        x, y, w1, h1, ar = [int(v) for v in st[i]]
        if ar < 30 or not (10 <= h1 <= 58) or not (8 <= w1 <= 46):
            continue
        mask = (lab[y : y + h1, x : x + w1] == i).astype(np.uint8) * 255
        p1, g6 = _make_1ch_digit_patch(roi_gr[y : y + h1, x : x + w1], mask, w1, h1)
        xs.append(p1); gs.append(g6); boxes.append((x, y, w1, h1))
    if xs:
        pr = T.ensemble_predict(models, np.stack(xs), np.stack(gs), device="cpu")
        for (x, y, w1, h1), p in zip(boxes, pr):
            ci = int(p.argmax())
            if ci < 10 and float(p[ci]) >= 0.85:
                cv2.rectangle(vis, (x, y), (x + w1, y + h1), (0, 150, 0), 2)
                cv2.putText(vis, str(ci), (x, max(16, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 120, 220), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "devanagari_unseen_bhaskara1911_inline.png"), vis)


def main() -> None:
    T.set_below_normal_priority()
    torch.set_num_threads(8)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X_tr, G_tr, L_tr, P_tr = harvest_books(["kamalakara_1885", "bhaskara_1891", "jagannatha_1901"], CACHE_DIR / "devanagari_train.npz", harvest_neg=True)
    X_t1, G_t1, L_t1, _ = harvest_books(["jagannatha_1902"], CACHE_DIR / "devanagari_test_jag1902.npz", harvest_neg=True)
    X_t2, G_t2, L_t2, _ = harvest_books(["bhaskara_1917"], CACHE_DIR / "devanagari_test_bhas1917.npz", harvest_neg=True)

    _save_sheet_1ch(X_tr, L_tr, CLASSES, CACHE_DIR / "devanagari_harvest_sheet.png", cols=14)
    _save_sheet_1ch(X_t2, L_t2, CLASSES[:10], CACHE_DIR / "devanagari_bhas1917_test_sheet.png", cols=12)

    lbl2i = {c: i for i, c in enumerate(CLASSES)}
    Y_tr = np.array([lbl2i[str(l)] for l in L_tr], dtype=np.int64)
    folds = np.array([T.page_fold(str(p), 3) for p in P_tr], dtype=np.int64)

    out_dir = MODELS_ROOT / "devanagari_digits_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "round1").mkdir(exist_ok=True)
    (out_dir / "round2").mkdir(exist_ok=True)

    oof_r1 = np.zeros((len(X_tr), len(CLASSES)), dtype=np.float32)
    r1_acc = []
    for f in range(3):
        tr, va = folds != f, folds == f
        net, pr = _train_fold_dev(X_tr[tr], G_tr[tr], Y_tr[tr], X_tr[va], G_tr[va], len(CLASSES), seed=100 + f, epochs=12)
        oof_r1[va] = pr
        torch.save({"state_dict": net.state_dict(), "class_names": CLASSES, "in_channels": 1, "n_geo": int(G_tr.shape[1])}, out_dir / "round1" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == Y_tr[va]).mean())
        r1_acc.append(round(acc, 5))
        print(f"  [{time.time()-t0:5.1f}s] R1 fold {f}: {acc:.4%}", flush=True)

    keep = oof_r1[np.arange(len(Y_tr)), Y_tr] >= 0.15
    Xk, Gk, yk, fk = X_tr[keep], G_tr[keep], Y_tr[keep], folds[keep]
    print(f"  [{time.time()-t0:5.1f}s] Self-clean (auto-drops leaf-skip offset shifts!): kept {int(keep.sum())}/{len(Y_tr)}, dropped {int((~keep).sum())}", flush=True)

    oof_r2 = np.zeros((len(Xk), len(CLASSES)), dtype=np.float32)
    r2_models, r2_acc = [], []
    for f in range(3):
        tr, va = fk != f, fk == f
        net, pr = _train_fold_dev(Xk[tr], Gk[tr], yk[tr], Xk[va], Gk[va], len(CLASSES), seed=200 + f, epochs=16)
        oof_r2[va] = pr
        r2_models.append(net)
        torch.save({"state_dict": net.state_dict(), "class_names": CLASSES, "in_channels": 1, "n_geo": int(Gk.shape[1])}, out_dir / "round2" / f"net_{f}.pt")
        acc = float((pr.argmax(1) == yk[va]).mean())
        r2_acc.append(round(acc, 5))
        print(f"  [{time.time()-t0:5.1f}s] R2 fold {f}: {acc:.4%}", flush=True)

    ev_j02 = _eval_split(r2_models, X_t1, G_t1, L_t1, lbl2i)
    ev_b17 = _eval_split(r2_models, X_t2, G_t2, L_t2, lbl2i)
    _demo_inline_astronomical_numbers(r2_models, AUDIT_OUT)

    rep = {
        "class_names": CLASSES,
        "params": count_params(r2_models[0]),
        "in_channels": 1,
        "device": "cpu",
        "elapsed_sec": round(time.time() - t0, 1),
        "train_books": ["kamalakara_1885 (Benares)", "bhaskara_1891 (Benares)", "jagannatha_1901 (Bombay)"],
        "n_train_raw": int(len(X_tr)),
        "n_dropped_r1": int((~keep).sum()),
        "n_train_r2_clean": int(len(Xk)),
        "round1_oof_acc": round(float((oof_r1.argmax(1) == Y_tr).mean()), 5),
        "round2_oof_acc": round(float((oof_r2.argmax(1) == yk).mean()), 5),
        "heldout_jagannatha_1902": ev_j02,
        "heldout_cross_publisher_bhaskara_1917": ev_b17,
    }
    (out_dir / "train_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== devanagari_digits_v1 COMPLETE ===", flush=True)
    print(f"R2 OOF: {rep['round2_oof_acc']:.4%}", flush=True)
    print(f"Unseen Jagannatha 1902: ALL={ev_j02['all_acc']:.4%} | DIGITS ({ev_j02['digits_only_n']}): {ev_j02['digits_only_acc']:.4%} (p>=0.95: {ev_j02['digits_p95_acc']} @ {ev_j02['digits_p95_cov']:.1%})", flush=True)
    print(f"Unseen 4th Publisher Bhaskara II 1917: ALL={ev_b17['all_acc']:.4%} | DIGITS ({ev_b17['digits_only_n']}): {ev_b17['digits_only_acc']:.4%} (p>=0.95: {ev_b17['digits_p95_acc']} @ {ev_b17['digits_p95_cov']:.1%})", flush=True)


if __name__ == "__main__":
    main()
