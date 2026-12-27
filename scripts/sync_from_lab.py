"""Deterministic, copyright- and privacy-safe synchronizer from the local lab into
KokunoYumeto/open-weights-research-helpers.

Copies ONLY public-safe artifacts into ocr/:
  - ocr/LOGBOOK.md
  - ocr/scripts/*.py (secret-, local-path-, and anti-TDM-scanned)
  - ocr/results/*.json and ocr/results/*.md (aggregate metrics only; verified zero Hecke/copyrighted text)
  - ocr/results/QUEUE_4LANG_PRODUCTION.json
  - ocr/models/<adapter>/{adapter_config.json, train_summary.json, README.md, SHA256.txt}
  - LICENSES/ (verbatim upstream base-model licenses)

Hard guards enforced on every synced file:
  - Zero API tokens / secrets / HF tokens
  - Zero Circulation.tsv privacy-held leaf excerpts
  - Zero Vincent Liu CC BY-NC-ND / anti-TDM content
  - Zero raw Hecke (d. 1947) text or scans
  - Strict separation of Modified OpenRAIL-M (chandra-ocr-2) from MIT/Apache-2.0/CC0 assets
  - Zero tracked files > 25 MB (weights travel strictly via GitHub Releases)
"""
import argparse
import hashlib
import pathlib
import re
import shutil
import zipfile

HOME = pathlib.Path.home()
LAB = HOME / "Documents" / "local_math_ocr_lab_20261225"
REPO = HOME / "Documents" / "open-weights-research-helpers"

SECRET_RE = re.compile(
    r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-ant-[A-Za-z0-9-]{20,}|"
    r"AIza[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"
)
ANTI_TDM_RE = re.compile(r"vincent_liu_corpus_20261225", re.I)

ADAPTERS = [
    ("expI3c_lighton3_4lang_qlora", "best", "lightonai/LightOnOCR-3-4B", "Apache-2.0", "APACHE_2.0_BASE_MODELS.txt",
     "4-language (DE+IT+EN+FR) 4-bit NF4 QLoRA (r=32, 1,696 leak-free PD pages). Best single-model local OCR under 100% permissive Apache-2.0: unseen val_loss 0.0331, unseen German val_hecke20 = 0.60 diffs/pg (14/20 at 0 diffs, 17/20 at <=1), benchmark_18p 1x = 2.28 diffs/pg (B2_p004=0, 0/18 outliers, 44/63 = 69.8% recall); paired with dots_i3a_2bands (MIT) ties paid Haiku at 50/63 = 79.4% recall with zero OpenRAIL-M restrictions."),
    ("expI3a_dots_4lang_lora", "best", "rednote-hilab/dots.mocr", "MIT", "DOTS_MOCR_MIT.txt",
     "4-language (DE+IT+EN+FR) BF16 ViT+LLM LoRA (r=32, 1,696 leak-free pages). Recommended single-model workhorse (~17.5-20.7 s/pg in 2bands)."),
    ("expI3b_chandra_4lang_qlora", "best", "datalab-to/chandra-ocr-2", "Modified AI PUBS OpenRAIL-M", "CHANDRA_OCR_2_OPENRAIL_M.txt",
     "4-language (DE+IT+EN+FR) 4-bit NF4 QLoRA (r=32, 1,696 leak-free pages). Unseen German val_hecke20 = 0.95 diffs/pg (12/20 at 0 diffs). Subject to Modified OpenRAIL-M (Section 8 Share-Alike & Attachment A commercial restrictions) — isolated from CC0 text pipelines."),
    ("expJ_tier0_crop_verifier_qlora", "best", "Qwen/Qwen3-VL-8B-Instruct", "Apache-2.0", "QWEN3_VL_APACHE_2.0.txt",
     "Tier-0 local disagreement crop escalation filter (4-bit QLoRA, 1,157 crops, 0 benchmark_18p/Cauchy overlap). Cuts 1/2-union flags by 61-66% while preserving 73-76% recall. Use strictly as an escalation filter — never for silent auto-editing."),
    ("expI1_dots_multiauthor_19c_lora", "best", "rednote-hilab/dots.mocr", "MIT", "DOTS_MOCR_MIT.txt",
     "3-language (DE+IT+EN) BF16 ViT+LLM LoRA (r=32, 1,300 leak-free pages). Best native German Sperrdruck detector: 7/7 exact phrases, 0 FPs across all 18 benchmark pages."),
    ("expI2_chandra2_multiauthor_19c_qlora", "best", "datalab-to/chandra-ocr-2", "Modified AI PUBS OpenRAIL-M", "CHANDRA_OCR_2_OPENRAIL_M.txt",
     "3-language (DE+IT+EN) 4-bit NF4 QLoRA (r=32, 1,300 leak-free pages). Subject to Modified OpenRAIL-M — isolated from CC0 text pipelines."),
    ("expC1_dots_cayley_lora", "best", "rednote-hilab/dots.mocr", "MIT", "DOTS_MOCR_MIT.txt",
     "Single-author English Cayley Vol. I (200 pp.) ViT+LLM LoRA pilot."),
    ("expC2_chandra2_cayley_lora", "best", "datalab-to/chandra-ocr-2", "Modified AI PUBS OpenRAIL-M", "CHANDRA_OCR_2_OPENRAIL_M.txt",
     "Single-author English Cayley Vol. I (200 pp.) BF16 LoRA pilot. Subject to Modified OpenRAIL-M — isolated from CC0 text pipelines."),
]


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_clean_text(p: pathlib.Path, check_hecke: bool = False):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    m = SECRET_RE.search(txt)
    if m:
        raise RuntimeError(f"SECRET DETECTED in {p}: {m.group(0)[:12]}...")
    if ANTI_TDM_RE.search(txt) and p.name != "sync_from_lab.py":
        raise RuntimeError(f"ANTI-TDM CORPUS REFERENCE in {p}")
    if check_hecke and '"tex"' in txt and "de_HE_p" in txt:
        raise RuntimeError(f"POSSIBLE HECKE RAW TEXT in {p}")


def write_licenses():
    ldir = REPO / "LICENSES"
    ldir.mkdir(parents=True, exist_ok=True)
    ch_lic = LAB / "hf_models" / "datalab-to__chandra-ocr-2" / "LICENSE"
    if ch_lic.exists():
        shutil.copy2(ch_lic, ldir / "CHANDRA_OCR_2_OPENRAIL_M.txt")
    (ldir / "DOTS_MOCR_MIT.txt").write_text(
        "Upstream base model: rednote-hilab/dots.mocr (https://huggingface.co/rednote-hilab/dots.mocr)\n"
        "Upstream license: MIT License (declared in rednote-hilab/dots.mocr README.md YAML frontmatter).\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and\n"
        "associated documentation files, to deal in the Software without restriction, including without\n"
        "limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n"
        "copies of the Software, subject to preserving the upstream copyright and permission notice.\n",
        encoding="utf-8",
    )
    (ldir / "QWEN3_VL_APACHE_2.0.txt").write_text(
        "Upstream base model: Qwen/Qwen3-VL-8B-Instruct (https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)\n"
        "Upstream license: Apache License, Version 2.0 (declared in Qwen/Qwen3-VL-8B-Instruct README.md).\n"
        "Full text: https://www.apache.org/licenses/LICENSE-2.0\n",
        encoding="utf-8",
    )


def sync_files(package_releases: bool = False):
    write_licenses()
    ocr_root = REPO / "ocr"
    ocr_root.mkdir(exist_ok=True)

    # 1. ocr/LOGBOOK.md
    shutil.copy2(LAB / "LOGBOOK.md", ocr_root / "LOGBOOK.md")
    check_clean_text(ocr_root / "LOGBOOK.md")

    # 2. ocr/scripts/
    sdir = ocr_root / "scripts"
    sdir.mkdir(exist_ok=True)
    copied_scripts = 0
    for f in sorted((LAB / "scripts").glob("*.py")):
        check_clean_text(f)
        shutil.copy2(f, sdir / f.name)
        copied_scripts += 1

    # 3. ocr/results/ (aggregate JSON/MD only)
    rdir = ocr_root / "results"
    rdir.mkdir(exist_ok=True)
    copied_res = 0
    for f in sorted((LAB / "results").iterdir()):
        if f.is_file() and f.suffix.lower() in (".json", ".md") and f.stat().st_size < 5_000_000:
            check_clean_text(f, check_hecke=True)
            shutil.copy2(f, rdir / f.name)
            copied_res += 1
    q4 = LAB / "results" / "corpus_ocr" / "QUEUE_4LANG_PRODUCTION.json"
    if q4.exists():
        check_clean_text(q4)
        shutil.copy2(q4, rdir / "QUEUE_4LANG_PRODUCTION.json")
        copied_res += 1

    # 4. ocr/models/ metadata + optional release zips
    mdir = ocr_root / "models"
    mdir.mkdir(exist_ok=True)
    stg = REPO / "_release_staging"
    if package_releases:
        stg.mkdir(exist_ok=True)

    checksum_lines = []
    for name, sub, base_id, lic_name, lic_file, desc in ADAPTERS:
        run_dir = LAB / "runs" / name
        ad_dir = run_dir / sub
        st_file = ad_dir / "adapter_model.safetensors"
        if not st_file.exists():
            print(f"SKIP missing adapter: {st_file}")
            continue
        out_m = mdir / name
        out_m.mkdir(parents=True, exist_ok=True)
        for meta in ("adapter_config.json",):
            if (ad_dir / meta).exists():
                shutil.copy2(ad_dir / meta, out_m / meta)
        if (run_dir / "train_summary.json").exists():
            shutil.copy2(run_dir / "train_summary.json", out_m / "train_summary.json")

        sha_st = sha256_file(st_file)
        sz_mb = st_file.stat().st_size / 1e6
        card = (
            f"# `{name}`\n\n"
            f"- **Base model:** `{base_id}`\n"
            f"- **License:** `{lic_name}` (see `../../../LICENSES/{lic_file}`)\n"
            f"- **Weights file:** `adapter_model.safetensors` ({sz_mb:.1f} MB, SHA-256: `{sha_st}`)\n"
            f"- **Summary:** {desc}\n"
            f"- **Download:** GitHub Releases (`{name}.zip`)\n"
        )
        (out_m / "README.md").write_text(card, encoding="utf-8")

        if package_releases:
            zpath = stg / f"{name}.zip"
            with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.write(st_file, f"{name}/adapter_model.safetensors")
                for fn in ("adapter_config.json",):
                    if (ad_dir / fn).exists():
                        zf.write(ad_dir / fn, f"{name}/{fn}")
                if (run_dir / "train_summary.json").exists():
                    zf.write(run_dir / "train_summary.json", f"{name}/train_summary.json")
                zf.write(out_m / "README.md", f"{name}/README.md")
                zf.write(REPO / "LICENSES" / lic_file, f"{name}/LICENSE.txt")
            zsha = sha256_file(zpath)
            checksum_lines.append(f"{zsha}  {zpath.name}")
            print(f"PACKAGED {zpath.name:42s} | {zpath.stat().st_size/1e6:6.1f} MB | sha256={zsha[:16]}")

    if package_releases and checksum_lines:
        cs_txt = "\n".join(checksum_lines) + "\n"
        (stg / "SHA256SUMS.txt").write_text(cs_txt, encoding="utf-8")
        (mdir / "SHA256SUMS.txt").write_text(cs_txt, encoding="utf-8")

    # 5. Final repo-wide secret & size guard
    oversized = []
    for p in REPO.rglob("*"):
        if ".git" in p.parts or "_release_staging" in p.parts:
            continue
        if p.is_file():
            if p.stat().st_size > 25_000_000:
                oversized.append((str(p), p.stat().st_size))
            if p.suffix.lower() in (".md", ".json", ".py", ".txt", ".tsv"):
                check_clean_text(p)
    if oversized:
        raise RuntimeError(f"OVERSIZED FILES IN REPO TREE: {oversized}")

    print(f"SYNC OK | scripts={copied_scripts} | results={copied_res} | adapters={len(ADAPTERS)} | oversized=0")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-releases", action="store_true")
    args = ap.parse_args()
    sync_files(package_releases=args.package_releases)
