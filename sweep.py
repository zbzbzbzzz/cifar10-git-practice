#!/usr/bin/env python
"""Hyperparameter sweep for the tutorial CNN on CIFAR-10.

Only training hyperparameters change; the network itself is untouched.
Results are written to ``runs/sweep_results.json`` and printed as a table.

Usage:
    python sweep.py
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from train import run

BASE = {
    "data_dir": "data",
    "out_dir": "runs",
    "epochs": 20,
    "batch_size": 64,
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.9,
    "nesterov": False,
    "weight_decay": 5e-4,
    "label_smoothing": 0.0,
    "scheduler": "cosine",
    "norm": "cifar",
    "augment": False,
    "num_workers": 0,
    "threads": 8,
    "seed": 0,
}

CONFIGS = [
    # 20 epochs, Adam family, all with standard CIFAR normalization.
    dict(tag="adam-cifar", optimizer="adam", lr=1e-3),
    dict(tag="adam-cifar-reg", optimizer="adam", lr=1e-3,
         label_smoothing=0.1, weight_decay=5e-3),
    dict(tag="adam-cifar-lr2e-3", optimizer="adam", lr=2e-3),
    dict(tag="adam-cifar-bs128", optimizer="adam", lr=2e-3, batch_size=128),
    dict(tag="adamw-cifar-reg", optimizer="adamw", lr=1e-3,
         label_smoothing=0.1, weight_decay=1e-2),
]


def main() -> None:
    results = []
    out = Path("runs")
    out.mkdir(exist_ok=True)
    started = time.time()

    for overrides in CONFIGS:
        cfg = {**BASE, **overrides}
        print(f"\n===== {cfg['tag']} =====", flush=True)
        try:
            metrics = run(cfg)
            results.append(
                {
                    "tag": cfg["tag"],
                    "config": cfg,
                    "final_accuracy": metrics["final_accuracy"],
                    "best_accuracy": metrics["best_accuracy"],
                    "best_epoch": metrics["best_epoch"],
                    "train_seconds": metrics["train_seconds"],
                    "per_class": metrics["per_class"],
                }
            )
        except Exception:
            traceback.print_exc()
            results.append({"tag": cfg["tag"], "error": traceback.format_exc()})
        (out / "sweep_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )

    print(f"\nTotal sweep time: {time.time() - started:.0f}s\n", flush=True)
    print(f"{'tag':24s} {'final':>7s} {'best':>7s} {'best_ep':>7s} {'sec':>7s}")
    for row in sorted(results, key=lambda r: r.get("final_accuracy", 0), reverse=True):
        print(
            f"{row['tag']:24s} {row.get('final_accuracy', 0):7.4f} "
            f"{row.get('best_accuracy', 0):7.4f} {row.get('best_epoch', 0):7d} "
            f"{row.get('train_seconds', 0):7.1f}"
        )


if __name__ == "__main__":
    main()
