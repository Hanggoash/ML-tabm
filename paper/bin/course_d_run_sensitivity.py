"""Run D sensitivity on one visible GPU, from paper/. Reuse only completed runs."""

import argparse
import contextlib
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
import lib
from bin import model

BASE = Path("exp/course/D/posthoc")
ROOT = BASE.with_name("sensitivity")
GROUPS = {
    0: ("churn", "ecom-offers", "california", "higgs-small"),
    1: ("sberbank-housing", "house", "adult", "diamond", "otto"),
}


def prepare(name, seed):
    src = BASE / name / "0-evaluation" / f"{seed}.toml"
    cfg = ROOT / src.relative_to(BASE)
    original = src.read_text()
    if original.count("course_d_weighting = true") != 1:
        raise ValueError(f"Unexpected source {src}")
    text = original.replace("course_d_weighting = true", "course_d_sensitivity = true")
    cfg.parent.mkdir(parents=True, exist_ok=True)
    if cfg.exists():
        if cfg.read_text() != text:
            raise ValueError(f"Modified configuration {cfg}")
    else:
        cfg.write_text(text)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=int, choices=GROUPS, required=True)
    parser.add_argument("--seeds", type=int, choices=(5, 15), default=15)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    configs = [prepare(name, seed) for seed in range(args.seeds) for name in GROUPS[args.group]]
    if args.prepare_only:
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU per worker")
    lib.configure_libraries()
    logs = Path("local/sensitivity")
    logs.mkdir(exist_ok=True, parents=True)
    failures = []
    for cfg in configs:
        out = cfg.with_suffix("")
        dataset = cfg.parent.parent.name
        if (out / "DONE").exists():
            report = json.loads((out / "report.json").read_text())
            if report["config"] != lib.load_config(cfg):
                raise ValueError(f"Mismatched existing run {out}")
            continue
        if out.exists():
            raise RuntimeError(f"Inspect incomplete run before resuming: {out}")
        print(time.strftime("%FT%T"), "start", dataset, cfg.stem, flush=True)
        started = time.monotonic()
        try:
            with (logs / f"{dataset}-{cfg.stem}.log").open("a") as f:
                with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                    report = model.main(cfg)
            if not (out / "DONE").exists() or report is None:
                raise RuntimeError(f"No completed report in {out}")
            splits = report["course_d_sensitivity"]
            if not all(s["stop_step"] for s in splits.values()):
                raise RuntimeError(f"Missing early stopping in {out}")
            print(time.strftime("%FT%T"), "done", dataset, cfg.stem,
                  round(time.monotonic() - started, 2), flush=True)
        except Exception:
            traceback.print_exc()
            failures.append(str(cfg))
            if len(failures) > 1:
                break
        gc.collect()
        torch.cuda.empty_cache()
    if failures:
        raise RuntimeError(f"Failed: {failures}")
    print(time.strftime("%FT%T"), "all done", flush=True)


if __name__ == "__main__":
    main()
