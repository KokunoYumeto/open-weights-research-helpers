r"""Package trained Wave 2 Math-Symbol Specialist Vision CNN checkpoints (CC0-1.0) for GitHub Releases.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_ROOT = REPO_ROOT / "vision-cnns" / "models"
STAGE_DIR = REPO_ROOT / "_release_staging" / "vision_cnns_wave2"

WAVE2_SPECIALISTS = [
    "gamma_vs_lookalikes_v2",
    "partial_delta_d_v2",
    "greek_omega_nu_v2",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    # Refresh complete SHA256SUMS.txt across all Round-2 checkpoints in vision-cnns/models/
    all_rows = []
    for p in sorted(MODELS_ROOT.rglob("round2/net_*.pt")):
        rel = p.relative_to(MODELS_ROOT).as_posix()
        all_rows.append(f"{sha256_file(p)}  {rel}")
    (MODELS_ROOT / "SHA256SUMS.txt").write_text("\n".join(all_rows) + "\n", encoding="utf-8")

    zip_rows = []
    bundle_path = STAGE_DIR / "vision_cnns_wave2_all_round2.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zb:
        for sp in WAVE2_SPECIALISTS:
            sp_dir = MODELS_ROOT / sp
            if not (sp_dir / "round2" / "net_2.pt").exists():
                print(f"SKIP {sp} (not trained yet)")
                continue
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
        for extra in ["WAVE2_SUMMARY.json", "WAVE2_LIVE_TRAPS_AUDIT.json", "SHA256SUMS.txt"]:
            ep = MODELS_ROOT / extra
            if ep.exists():
                zb.write(ep, arcname=extra)
    zip_rows.append(f"{sha256_file(bundle_path)}  {bundle_path.name}")
    print(f"Packaged {bundle_path.name} ({bundle_path.stat().st_size / 1e6:.2f} MB)")
    (STAGE_DIR / "SHA256SUMS_VISION_CNNS_WAVE2.txt").write_text("\n".join(zip_rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
