"""Package trained Wave 1 Specialist Vision CNN checkpoints (CC0-1.0) for GitHub Releases.

Packages each specialist's Round-2 3-fold ensemble (`round2/net_{0,1,2}.pt`) + `train_report.json`
+ `SHA256SUMS.txt` into a compact zip archive under `_release_staging/vision_cnns_wave1/` and
emits a verified top-level `SHA256SUMS_VISION_CNNS.txt`.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_ROOT = REPO_ROOT / "vision-cnns" / "models"
STAGE_DIR = REPO_ROOT / "_release_staging" / "vision_cnns_wave1"

SPECIALISTS = [
    "accent_eu_v1",
    "turn_un_iso_v1",
    "turn_un_v1",
    "digits_confusables_v1",
    "cauchy_didot_0o_iso_v1",
    "math_greek_fraktur_v1",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Per-checkpoint SHA256SUMS.txt inside vision-cnns/models/
    ckpt_rows = []
    for sp in SPECIALISTS:
        sp_dir = MODELS_ROOT / sp
        for f in range(3):
            pt = sp_dir / "round2" / f"net_{f}.pt"
            assert pt.exists(), f"Missing checkpoint: {pt}"
            rel = pt.relative_to(MODELS_ROOT).as_posix()
            ckpt_rows.append(f"{sha256_file(pt)}  {rel}")
    (MODELS_ROOT / "SHA256SUMS.txt").write_text("\n".join(ckpt_rows) + "\n", encoding="utf-8")

    # 2. Bundle all 6 specialists' Round-2 weights + reports into one compact zip + per-specialist zips
    zip_rows = []
    bundle_path = STAGE_DIR / "vision_cnns_wave1_all_round2.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zb:
        for sp in SPECIALISTS:
            sp_dir = MODELS_ROOT / sp
            z_one = STAGE_DIR / f"{sp}_round2.zip"
            with zipfile.ZipFile(z_one, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for rel_p in [
                    Path("train_report.json"),
                    Path("round2/net_0.pt"),
                    Path("round2/net_1.pt"),
                    Path("round2/net_2.pt"),
                ]:
                    src = sp_dir / rel_p
                    if src.exists():
                        zf.write(src, arcname=f"{sp}/{rel_p.as_posix()}")
                        zb.write(src, arcname=f"{sp}/{rel_p.as_posix()}")
            zip_rows.append(f"{sha256_file(z_one)}  {z_one.name}")
            print(f"Packaged {z_one.name} ({z_one.stat().st_size / 1e6:.2f} MB)")
        for extra in ["WAVE1_SUMMARY.json", "WAVE1_LIVE_TRAPS_AUDIT.json", "SHA256SUMS.txt"]:
            ep = MODELS_ROOT / extra
            if ep.exists():
                zb.write(ep, arcname=extra)
    zip_rows.append(f"{sha256_file(bundle_path)}  {bundle_path.name}")
    print(f"Packaged {bundle_path.name} ({bundle_path.stat().st_size / 1e6:.2f} MB)")
    (STAGE_DIR / "SHA256SUMS_VISION_CNNS.txt").write_text("\n".join(zip_rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
