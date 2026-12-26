"""Unattended resumable multi-volume production OCR queue runner for RTX 4080 SUPER.

Runs corpus_worker.py sequentially across verified, non-quarantined ex-Euler volumes
(Cauchy Oeuvres S1, Sylvester Vol. II 360 DPI RGB, Mobius Werke I-IV, Steiner Vol. II,
Laplace Tome 10 RGB, etc.), skipping already completed pages/volumes automatically.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(r"C:\Users\Floris\Documents\local_math_ocr_lab_20261225")
PY_DOTS = r"C:\Users\Floris\miniconda3\envs\ocr_consolidate\python.exe"
PY_CHANDRA = str(LAB / ".venv_tf5" / "Scripts" / "python.exe")
WORKER = str(LAB / "scripts" / "corpus_worker.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--status-out", type=Path, default=LAB / "results" / "corpus_ocr" / "QUEUE_STATUS.json")
    args = ap.parse_args()

    jobs = json.loads(args.queue.read_text(encoding="utf-8"))
    status = {"queue": str(args.queue), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "jobs": []}
    args.status_out.parent.mkdir(parents=True, exist_ok=True)

    for idx, j in enumerate(jobs, 1):
        name = j["name"]
        src = Path(j["source"])
        out_dir = Path(j["out_dir"])
        kind = j["model_kind"]
        adapter = j.get("adapter", "NONE")
        mode = j.get("mode", "1x")
        max_side = int(j.get("max_side", 1600))
        lang = j.get("lang", "auto")
        py = PY_DOTS if kind == "dots" else PY_CHANDRA

        if not src.exists():
            print(f"[QUEUE {idx}/{len(jobs)}] SKIP MISSING: {name} -> {src}", flush=True)
            status["jobs"].append({"name": name, "state": "MISSING_SOURCE", "source": str(src)})
            args.status_out.write_text(json.dumps(status, indent=2), encoding="utf-8")
            continue

        cmd = [
            py, "-u", WORKER,
            "--source", str(src),
            "--out-dir", str(out_dir),
            "--model-kind", kind,
            "--adapter", str(adapter),
            "--mode", mode,
            "--max-side", str(max_side),
            "--lang", lang,
        ]
        if j.get("start_page"):
            cmd += ["--start-page", str(j["start_page"])]
        if j.get("end_page"):
            cmd += ["--end-page", str(j["end_page"])]
        if j.get("apply_cv_sperr"):
            cmd += ["--apply-cv-sperr"]

        print(f"\n[QUEUE {idx}/{len(jobs)}] START {name} | kind={kind} mode={mode} max_side={max_side} lang={lang}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd).returncode
        dt = time.perf_counter() - t0
        st_file = out_dir / "STATUS.json"
        wstat = json.loads(st_file.read_text(encoding="utf-8")) if st_file.exists() else {}
        rec = {
            "name": name,
            "state": "DONE" if rc == 0 else f"ERR_{rc}",
            "elapsed_min": round(dt / 60.0, 1),
            "out_dir": str(out_dir),
            "worker_status": wstat,
        }
        status["jobs"].append(rec)
        status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        args.status_out.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"[QUEUE {idx}/{len(jobs)}] END {name} | rc={rc} | {dt/60.0:.1f} min", flush=True)

    print("[QUEUE ALL COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
