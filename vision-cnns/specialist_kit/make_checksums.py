"""Generate SHA256SUMS.txt for all trained specialist CNN checkpoints in vision-cnns/models/.

License: CC0 1.0 Universal (Public Domain Dedication).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

MODELS_ROOT = Path(__file__).resolve().parent.parent / "models"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    for p in sorted(MODELS_ROOT.rglob("*.pt")):
        rel = p.relative_to(MODELS_ROOT).as_posix()
        digest = sha256_file(p)
        size = p.stat().st_size
        rows.append(f"{digest}  {rel}  ({size} bytes)")
    out = MODELS_ROOT / "SHA256SUMS.txt"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} SHA-256 entries -> {out}")


if __name__ == "__main__":
    main()
