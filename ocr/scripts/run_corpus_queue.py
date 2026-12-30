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

HOME = Path.home()
LAB = HOME / "Documents" / "local_math_ocr_lab_20261225"
PY_DOTS = str(HOME / "miniconda3" / "envs" / "ocr_consolidate" / "python.exe")
PY_CHANDRA = str(LAB / ".venv_tf5" / "Scripts" / "python.exe")
WORKER = str(LAB / "scripts" / "corpus_worker.py")
CNN_AUDITOR = Path(__file__).resolve().parents[2] / "vision-cnns" / "specialist_kit" / "audit_transcribed_volume.py"
BELOW_NORMAL_FLAGS = 0x00004000 if sys.platform == "win32" else 0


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

        # Fast-skip already completed volumes without reloading the GPU model
        st_file = out_dir / "STATUS.json"
        if st_file.exists():
            try:
                prev_st = json.loads(st_file.read_text(encoding="utf-8"))
                n_tex = len(list((out_dir / "pages").glob("*.tex"))) if (out_dir / "pages").exists() else 0
                tot_p = int(prev_st.get("total_in_range") or prev_st.get("done_pages") or prev_st.get("total_pages") or prev_st.get("processed") or 0)
                if prev_st.get("completed") is True and tot_p > 0 and n_tex >= tot_p:
                    print(f"[QUEUE {idx}/{len(jobs)}] SKIP COMPLETED: {name} ({n_tex}/{tot_p} pages)", flush=True)
                    status["jobs"].append({"name": name, "state": "DONE_SKIPPED", "out_dir": str(out_dir), "worker_status": prev_st})
                    args.status_out.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    continue
            except Exception:
                pass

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

        # Spawn zero-VRAM CPU Specialist CNN post-volume auditor (BELOW_NORMAL, non-blocking)
        if rc == 0 and CNN_AUDITOR.exists():
            audit_dir = out_dir.parent / "specialist_cnn_audit"
            already_audited = (audit_dir / "specialist_cnn_audit.json").exists() or (audit_dir / "audit_summary.json").exists()
            if not already_audited:
                acmd = [
                    PY_DOTS, "-I", "-B", str(CNN_AUDITOR),
                    "--source", str(src),
                    "--tex-dir", str(out_dir / "pages"),
                    "--out-dir", str(audit_dir),
                    "--workers", "4",
                    "--threads", "6",
                    "--math-deriv",
                    "--fraktur",
                ]
                if lang == "fr":
                    acmd += ["--didot-0o", "--didot-vw"]
                try:
                    audit_dir.mkdir(parents=True, exist_ok=True)
                    log_f = (audit_dir / "audit_stdout.log").open("w", encoding="utf-8")
                    subprocess.Popen(acmd, stdout=log_f, stderr=subprocess.STDOUT, creationflags=BELOW_NORMAL_FLAGS)
                    print(f"  [POST-AUDIT] Spawned CPU Specialist CNN audit -> {audit_dir}", flush=True)
                except Exception as exc:
                    print(f"  [POST-AUDIT] Failed to launch CNN audit: {exc}", flush=True)

    print("[QUEUE ALL COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
