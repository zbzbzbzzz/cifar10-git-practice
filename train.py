#!/usr/bin/env python
"""Train the tutorial's small CNN on CIFAR-10.

The network definition is exactly the one in ``cifar10_tutorial.ipynb``
(3 -> 6 -> 16 channels, 120 -> 84 -> 10 fully connected).  Only training
hyperparameters are configurable: batch size, optimizer, learning rate,
weight decay, epoch count, LR schedule, label smoothing, input normalization
and (optionally) data augmentation.

Example
-------
    python train.py --tag adam-cifar --optimizer adam --lr 1e-3 --epochs 30
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2

CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

# Per-channel mean / std of the CIFAR-10 training set.
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
HALF_MEAN = (0.5, 0.5, 0.5)
HALF_STD = (0.5, 0.5, 0.5)


class Net(nn.Module):
    """The tutorial CNN, unchanged."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(norm: str = "cifar", augment: bool = False) -> v2.Compose:
    if norm == "cifar":
        mean, std = CIFAR_MEAN, CIFAR_STD
    elif norm == "half":
        mean, std = HALF_MEAN, HALF_STD
    else:
        raise ValueError(f"unknown norm: {norm}")

    ops = [v2.ToImage()]
    if augment:
        ops += [v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()]
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    return v2.Compose(ops)


def _normalized_tensor_dataset(root: str, train: bool, mean, std) -> TensorDataset:
    """Load CIFAR-10 once and normalize the whole set up front.

    Saves a per-image transform on every epoch, which dominates CPU time for a
    network this small.  The result is identical to applying
    ``ToImage + ToDtype + Normalize`` sample by sample.
    """
    raw = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
    images = torch.from_numpy(raw.data).permute(0, 3, 1, 2).contiguous()
    images = images.to(torch.float32).div_(255.0)
    mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    images.sub_(mean).div_(std)
    return TensorDataset(images, torch.tensor(raw.targets, dtype=torch.long))


def build_loaders(cfg: dict):
    if cfg["augment"] is True:
        # Per-sample augmentation through the transform pipeline (slowest).
        train_tf = build_transforms(cfg["norm"], True)
        trainset = torchvision.datasets.CIFAR10(
            root=cfg["data_dir"], train=True, download=True, transform=train_tf
        )
    else:
        mean, std = (CIFAR_MEAN, CIFAR_STD) if cfg["norm"] == "cifar" else (HALF_MEAN, HALF_STD)
        trainset = _normalized_tensor_dataset(cfg["data_dir"], True, mean, std)

    if cfg["norm"] == "cifar":
        test_mean, test_std = CIFAR_MEAN, CIFAR_STD
    else:
        test_mean, test_std = HALF_MEAN, HALF_STD
    testset = _normalized_tensor_dataset(cfg["data_dir"], False, test_mean, test_std)

    generator = torch.Generator().manual_seed(cfg["seed"])
    workers = cfg["num_workers"]
    pin = torch.cuda.is_available()
    trainloader = DataLoader(
        trainset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=workers,
        pin_memory=pin,
        persistent_workers=workers > 0,
        generator=generator,
    )
    testloader = DataLoader(
        testset,
        batch_size=256,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin,
        persistent_workers=workers > 0,
    )
    return trainset, testset, trainloader, testloader


def make_optimizer(cfg: dict, model: nn.Module):
    params = model.parameters()
    name = cfg["optimizer"]
    if name == "sgd":
        return optim.SGD(
            params,
            lr=cfg["lr"],
            momentum=cfg["momentum"],
            weight_decay=cfg["weight_decay"],
            nesterov=cfg["nesterov"],
        )
    if name == "adam":
        return optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if name == "adamw":
        return optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    raise ValueError(f"unknown optimizer: {name}")


def make_scheduler(cfg: dict, optimizer, epochs: int):
    name = cfg["scheduler"]
    if name == "none":
        return None
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    if name == "step":
        milestones = [max(1, int(epochs * 0.5)), max(2, int(epochs * 0.75))]
        return optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.2)
    raise ValueError(f"unknown scheduler: {name}")


def train_one_epoch(model, loader, criterion, optimizer, device, augment=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in loader:
        if augment is not None:
            inputs = augment(inputs)
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device, criterion, collect_examples: bool = False):
    model.eval()
    confusion = torch.zeros(10, 10, dtype=torch.long)
    total_loss = 0.0
    total = 0
    misclassified = []
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(inputs)
        total_loss += criterion(outputs, labels).item() * labels.size(0)

        probs = outputs.softmax(dim=1)
        confidences, predicted = probs.max(dim=1)
        labels_cpu = labels.cpu()
        predicted_cpu = predicted.cpu()
        confusion += torch.bincount(
            labels_cpu * 10 + predicted_cpu, minlength=100
        ).reshape(10, 10)
        if collect_examples:
            wrong = predicted_cpu != labels_cpu
            for i in torch.nonzero(wrong).flatten()[: 50 - len(misclassified)].tolist():
                misclassified.append(
                    {
                        "index": total + i,
                        "true": CLASSES[labels_cpu[i]],
                        "predicted": CLASSES[predicted_cpu[i]],
                        "confidence": round(float(confidences[i]), 4),
                    }
                )
        total += labels.size(0)

    accuracy = confusion.diag().sum().item() / total
    per_class = {
        CLASSES[c]: confusion[c, c].item() / confusion[c].sum().item()
        for c in range(10)
    }
    return {
        "loss": total_loss / total,
        "accuracy": accuracy,
        "confusion": confusion.tolist(),
        "per_class": per_class,
        "misclassified": misclassified,
    }


def run(cfg: dict, verbose: bool = True) -> dict:
    seed_everything(cfg["seed"])
    if cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["out_dir"]) / cfg["tag"]
    out_dir.mkdir(parents=True, exist_ok=True)

    _, _, trainloader, testloader = build_loaders(cfg)
    batch_augment = None
    if cfg["augment"] == "batch":
        # Random crop + flip applied to a whole batch of tensors at once: the
        # same augmentation as the transform pipeline, without the per-image
        # Python overhead.
        batch_augment = v2.Compose(
            [v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()]
        )
    model = Net().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(cfg, model)
    scheduler = make_scheduler(cfg, optimizer, cfg["epochs"])

    history = []
    best = {"accuracy": 0.0, "epoch": 0, "state": None}
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, trainloader, criterion, optimizer, device, augment=batch_augment
        )
        test = evaluate(model, testloader, device, eval_criterion)
        if scheduler is not None:
            scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test["loss"],
                "test_acc": test["accuracy"],
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": round(time.time() - epoch_start, 2),
            }
        )
        if test["accuracy"] > best["accuracy"]:
            best = {
                "accuracy": test["accuracy"],
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
        if verbose:
            print(
                f"epoch {epoch:3d}/{cfg['epochs']} "
                f"train_loss={train_loss:.3f} train_acc={train_acc:.3f} "
                f"test_acc={test['accuracy']:.4f} ({time.time() - epoch_start:.1f}s)",
                flush=True,
            )

    final = evaluate(model, testloader, device, eval_criterion, collect_examples=True)
    torch.save(model.state_dict(), out_dir / "net.pt")
    metrics = {
        "config": cfg,
        "device": str(device),
        "final_accuracy": final["accuracy"],
        "final_loss": final["loss"],
        "best_accuracy": best["accuracy"],
        "best_epoch": best["epoch"],
        "per_class": final["per_class"],
        "confusion": final["confusion"],
        "misclassified": final["misclassified"],
        "history": history,
        "train_seconds": round(time.time() - start, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if verbose:
        print(
            f"FINAL {cfg['tag']}: test_acc={final['accuracy']:.4f} "
            f"(best={best['accuracy']:.4f} @ epoch {best['epoch']}, "
            f"{metrics['train_seconds']}s, {device})",
            flush=True,
        )
    return metrics


def parse_args(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--nesterov", action="store_true")
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--scheduler", choices=["none", "cosine", "step"], default="cosine")
    parser.add_argument("--norm", choices=["cifar", "half"], default="cifar")
    parser.add_argument("--augment", choices=["none", "batch", "sample"], default="none")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cfg = vars(args)
    cfg["augment"] = {"none": False, "batch": "batch", "sample": True}[cfg["augment"]]
    return cfg


if __name__ == "__main__":
    run(parse_args())
