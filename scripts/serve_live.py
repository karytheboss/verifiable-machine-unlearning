"""Launch the protected T4 demo or run a short real-inference benchmark."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--original-dir", type=Path, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--check-only", action="store_true", help="Validate saved artifacts and benchmark without loading a model")
    p.add_argument("--resume", action="store_true", help="Reuse persistent state and cached deltas (also the default)")
    p.add_argument("--port", type=int, default=8501)
    a = p.parse_args()
    a.state_dir.mkdir(parents=True, exist_ok=True)
    from verifiable_unlearning.deployment import inspect_original, validate_benchmark
    identity = inspect_original(a.original_dir)
    if a.benchmark_only:
        import torch
        import yaml
        from verifiable_unlearning.live_inference import LiveInference
        artists = {x["id"]: x["canonical_name"] for x in yaml.safe_load((ROOT / "configs/artists.final.yaml").read_text())["artists"]}
        if not torch.cuda.is_available():
            raise SystemExit("Benchmark requires a T4 GPU runtime")
        torch.cuda.reset_peak_memory_stats()
        engine = LiveInference(a.original_dir, a.state_dir / "deltas", artists)
        _, timing = engine.generate({"id": "original", "revoked": []}, "vincent-van-gogh", "a house beside a tree", 42, 4, .55)
        report = {"steps": 4, "iterations_per_second": 4/timing["seconds"], "peak_vram_gib": torch.cuda.max_memory_allocated()/1024**3, "recommended_steps": min(22, max(4, int(45*4/timing["seconds"]))) , "batch_size": 1, "images_saved": False}
        report["artifact_identity"] = identity
        report["base_revision"] = engine.base_revision
        (a.state_dir / "benchmark.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    benchmark_report = validate_benchmark(a.state_dir / "benchmark.json", identity)
    if a.check_only:
        print(json.dumps({"status": "artifact_preflight_passed", "identity": identity, "gpu_inference_tested_by_this_check": False}, indent=2))
        return
    if len(os.environ.get("UNLEARNING_PASSWORD", "")) < 12:
        raise SystemExit("Set UNLEARNING_PASSWORD to at least 12 characters before exposing the live demo")
    env = dict(os.environ, UNLEARNING_ORIGINAL_DIR=str(a.original_dir.resolve()), UNLEARNING_STATE=str((a.state_dir / "runtime.db").resolve()), UNLEARNING_DELTAS=str((a.state_dir / "deltas").resolve()))
    env["UNLEARNING_MAX_STEPS"] = str(benchmark_report["recommended_steps"])
    env["UNLEARNING_BASE_REVISION"] = benchmark_report["base_revision"]
    child = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app/streamlit_app.py"), "--server.address=0.0.0.0", f"--server.port={a.port}", "--server.headless=true", "--browser.gatherUsageStats=false", "--server.maxUploadSize=10"], env=env, cwd=ROOT)
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        child.wait(timeout=50*60)
        if child.returncode:
            raise SystemExit(child.returncode)
    except subprocess.TimeoutExpired:
        print("50-minute session limit reached. Restart with --resume; state is preserved.")
    except KeyboardInterrupt:
        print("Stopping demo")
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
