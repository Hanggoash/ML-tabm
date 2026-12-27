"""Run paired D configurations from paper/, with one worker per visible GPU."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path("exp/course/D/posthoc")
GROUPS = {
    0: ["churn", "higgs-small", "california", "otto", "ecom-offers"],
    1: ["house", "diamond", "adult", "sberbank-housing"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=int, choices=GROUPS, required=True)
    parser.add_argument("--seeds", type=int, choices=(5, 15), default=15)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose a single GPU with CUDA_VISIBLE_DEVICES")
    logs = Path("local/course_d")
    logs.mkdir(exist_ok=True, parents=True)
    missing = [n for n in GROUPS[args.group] if not (Path("data") / n / "info.json").exists()]
    print("Missing data:", missing, flush=True)
    failed = []
    for seed in range(args.seeds):
        for dataset in GROUPS[args.group]:
            if dataset in missing:
                continue
            folder = ROOT / dataset
            d = folder / "0-evaluation" / str(seed)
            w = folder / "0-weighted-evaluation" / str(seed)
            if all((p / "DONE").exists() for p in [d, w]):
                continue
            if d.exists() or w.exists():
                raise RuntimeError(f"Review incomplete output before retrying {dataset}/{seed}")
            cmd = [sys.executable, "bin/model.py", str(d.with_suffix(".toml"))]
            print(time.strftime("%FT%T"), "start", dataset, seed, flush=True)
            with (logs / f"{dataset}-{seed}.log").open("a") as log:
                status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            if status or not all((p / "DONE").exists() for p in (d, w)):
                failed.append((dataset, seed))
                print("FAILED", dataset, seed, flush=True)
                if len(failed) >= 2:
                    break
                continue
            baseline, weighted = [json.loads((p / "report.json").read_text()) for p in (d, w)]
            if (
                baseline["best_step"] != weighted["best_step"]
                or baseline["config"] != weighted["config"]
            ):
                raise ValueError("Unmatched checkpoints")
            print(time.strftime("%FT%T"), "done", dataset, seed, baseline["time"], flush=True)
        if len(failed) >= 2:
            break
    print("Missing:", missing, "Failed:", failed, flush=True)
    if missing or failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
