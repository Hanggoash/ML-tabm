"""Reproduce D's eight-dataset OpenML pilot from paper/ (separate from common9)."""

import argparse
import copy
import importlib.metadata
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from course_d_data import DATASETS, SPLIT_SEED, prepare
from course_d_weights import fit_weights
from tabm import TabM
from threadpoolctl import threadpool_limits
from torch import nn

SEEDS = (11, 29, 47)
TUNE_SEED = 7
CONFIGS = ({"width": 48, "lr": 0.002}, {"width": 96, "lr": 0.001})
MEMBERS = 8


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def score(task, y, prediction):
    if task == "classification":
        return float(np.mean(prediction.argmax(axis=-1) == y))
    return float(np.sqrt(np.mean((prediction[..., 0] - y) ** 2)))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def predict(model, x, classification, batch_size):
    batches = []
    for batch in x.split(batch_size):
        raw = model(batch)
        if raw.ndim == 2:
            raw = raw[:, None, :]
        batches.append((raw.softmax(dim=-1) if classification else raw).cpu())
    return torch.cat(batches).numpy()


class Experiment:
    def __init__(self, name, args):
        self.x, self.y, self.meta = prepare(name, args.cache)
        self.classification = self.meta["task"] == "classification"
        self.device = torch.device(args.device)
        self.batch_size = args.batch_size
        self.epochs = args.epochs
        self.patience = args.patience
        self.n_outputs = len(np.unique(self.y[0])) if self.classification else 1
        self.target_mean = float(self.y[0].mean()) if not self.classification else 0.0
        self.target_std = float(self.y[0].std()) if not self.classification else 1.0
        self.x_t = tuple(torch.as_tensor(x, device=self.device) for x in self.x)
        y_dtype = torch.long if self.classification else torch.float32
        self.y_t = tuple(
            torch.as_tensor(
                (y - self.target_mean) / self.target_std, dtype=y_dtype, device=self.device
            )
            for y in self.y[:2]
        )

    def metric(self, part, values):
        return score(self.meta["task"], self.y[part], values * self.target_std + self.target_mean)

    def neural(self, config, seed, members=MEMBERS):
        torch.manual_seed(seed)
        n_features = self.x[0].shape[1]
        width = config["width"]
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        model = TabM.make(
            n_num_features=n_features,
            d_out=self.n_outputs,
            k=members,
            n_blocks=2,
            d_block=width,
            dropout=0.1,
            arch_type="tabm",
        )
        model = model.to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0003)
        criterion = nn.CrossEntropyLoss() if self.classification else nn.MSELoss()
        best, best_state, best_epoch = float("inf"), None, 0
        x, y = self.x_t[0], self.y_t[0]
        sync(self.device)
        start = time.perf_counter()
        for epoch in range(1, self.epochs + 1):
            model.train()
            for index in torch.randperm(len(y), device=self.device).split(self.batch_size):
                optimizer.zero_grad(set_to_none=True)
                values = model(x[index]).reshape(-1, self.n_outputs)
                targets = y[index].repeat_interleave(members)
                loss = criterion(values, targets if self.classification else targets[:, None])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.eval()
            estimate = predict(model, self.x_t[1], self.classification, self.batch_size).mean(
                axis=1
            )
            if self.classification:
                val_loss = -np.log(
                    np.clip(estimate[np.arange(len(estimate)), self.y[1]], 1e-8, 1.0)
                ).mean()
            else:
                val_loss = np.mean((estimate[:, 0] - self.y_t[1].cpu().numpy()) ** 2)
            if val_loss < best - 1e-6:
                best, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
            elif epoch - best_epoch >= self.patience:
                break
        sync(self.device)
        elapsed = time.perf_counter() - start
        if best_state is None:
            raise ValueError(f"No finite validation loss for {self.meta['dataset']} / TabM")
        model.load_state_dict(best_state)
        memory = (
            torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None
        )
        return model, {
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_seconds": elapsed,
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "cuda_peak_bytes": memory,
        }

    def predict_neural(self, model, part):
        return predict(model, self.x_t[part], self.classification, self.batch_size)

    def fit(self, config, seed, evaluate):
        model, run = self.neural(config, seed)
        select = self.predict_neural(model, 1)
        run["selection_score"] = self.metric(1, select.mean(axis=1))
        if evaluate:
            calibration = self.predict_neural(model, 2)
            weights = fit_weights(
                calibration, self.y[2], self.classification, self.target_mean, self.target_std
            )
            test = self.predict_neural(model, 3)
            run["test_score"] = self.metric(3, test.mean(axis=1))
            run.update(self.analyze_heads(select, weights, test))
        return run

    def analyze_heads(self, select, weights, test):
        direction = 1 if self.classification else -1
        select_scores = [self.metric(1, select[:, i]) for i in range(select.shape[1])]
        member_scores = [self.metric(3, test[:, i]) for i in range(test.shape[1])]
        best_head = int(np.argmax(np.asarray(select_scores) * direction))
        return {
            "head_scores": member_scores,
            "mean_head_score": float(np.mean(member_scores)),
            "best_validation_head": best_head,
            "best_validation_head_test": member_scores[best_head],
            "weighted_test_score": self.metric(3, np.einsum("nko,k->no", test, weights)),
            "head_weights": weights.tolist(),
        }


def baseline(experiment):
    trials = [dict(config=c, **experiment.fit(c, TUNE_SEED, evaluate=False)) for c in CONFIGS]
    direction = 1 if experiment.classification else -1
    winner = max(trials, key=lambda trial: direction * trial["selection_score"])["config"]
    runs = [dict(seed=seed, **experiment.fit(winner, seed, evaluate=True)) for seed in SEEDS]
    return [{"model": "tabm", "config": winner, "trials": trials, "runs": runs}]


def run_dataset(name, args):
    directory = args.output / name
    if (directory / "report.json").exists() or (directory / "DONE").exists():
        raise FileExistsError(f"{directory} already has results. Use a new --output directory.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        experiment = Experiment(name, args)
        content = baseline(experiment)
        versions = {
            pkg: importlib.metadata.version(pkg)
            for pkg in ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "torch", "tabm")
        }
        settings = {
            "seeds": SEEDS,
            "tune_seed": TUNE_SEED,
            "split_seed": SPLIT_SEED,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "threads": 1,
            "jobs": 1,
            "device": args.device,
            "os": platform.platform(),
            "python": platform.python_version(),
            "packages": versions,
            "cpu": platform.processor() or platform.machine(),
            "cuda_gpu": torch.cuda.get_device_name(args.device)
            if args.device.startswith("cuda")
            else None,
        }
        write_json(
            directory / "report.json",
            {"data": experiment.meta, "settings": settings, "results": content},
        )
        (directory / "DONE").touch()
        print(f"{name} -> {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", choices=DATASETS, nargs="+", default=list(DATASETS))
    parser.add_argument("--cache", type=Path, default=Path("data/openml-pilot"))
    parser.add_argument("--output", type=Path, default=Path("exp/course/D/openml-rerun"))
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.patience) < 1:
        parser.error("Batch size, epochs and patience must be positive.")
    for name in args.datasets:
        run_dataset(name, args)


if __name__ == "__main__":
    main()
