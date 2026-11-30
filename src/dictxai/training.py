"""Training and evaluation logic for the classifier."""

import csv
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader

from dictxai.data import (
    DATA_DIR,
    BloodCellDataset,
    channel_stats,
    load_split,
    remove_train_duplicates,
)
from dictxai.model import BloodMNISTClassifier

PROJECT_ROOT = DATA_DIR.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def random_flip_rotate(images: torch.Tensor) -> torch.Tensor:
    """Apply one of the 8 flip / 90 degree rotation symmetries to each image of a batch."""
    n = len(images)
    flip = torch.rand(n, device=images.device) < 0.5
    images = torch.where(flip[:, None, None, None], images.flip(-1), images)
    turns = torch.randint(0, 4, (n,), device=images.device)
    result = images.clone()
    for k in range(1, 4):
        mask = turns == k
        result[mask] = torch.rot90(images[mask], k, dims=(-2, -1))
    return result


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    augment: bool = True,
) -> float:
    """Train for one epoch and return the mean loss per sample."""
    model.train()
    total_loss, count = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if augment:
            images = random_flip_rotate(images)
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        count += len(labels)
    return total_loss / count


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    """Return (logits, labels) for all samples, on the CPU."""
    model.eval()
    logits, labels = [], []
    for images, batch_labels in loader:
        logits.append(model(images.to(device)).cpu())
        labels.append(batch_labels)
    return torch.cat(logits), torch.cat(labels)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    logits, labels = predict(model, loader, device)
    predictions = logits.argmax(dim=1)
    return {
        "loss": nn.functional.cross_entropy(logits, labels).item(),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
    }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    output_dir: Path,
) -> dict:
    """Train the model and keep the checkpoint with the best val balanced accuracy.

    `config` is the `training` section of the YAML file. Writes `best.pt` and
    `history.csv` to `output_dir` and returns the history row of the best epoch.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    best = None
    history = []
    for epoch in range(1, config["epochs"] + 1):
        learning_rate = scheduler.get_last_lr()[0]
        train_loss = train_one_epoch(model, train_loader, optimizer, device, config["augment"])
        val = evaluate(model, val_loader, device)
        scheduler.step()

        row = {"epoch": epoch, "learning_rate": learning_rate, "train_loss": train_loss}
        row.update({f"val_{name}": value for name, value in val.items()})
        history.append(row)
        # Rewritten every epoch so that an interrupted run still has a history.
        with open(output_dir / "history.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)

        if best is None or row["val_balanced_accuracy"] > best["val_balanced_accuracy"]:
            best = row
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": model.config,
                    "metrics": row,
                },
                output_dir / "best.pt",
            )

        print(
            f"epoch {epoch:2d}/{config['epochs']}  train loss {train_loss:.4f}  "
            f"val loss {val['loss']:.4f}  val acc {val['accuracy']:.4f}  "
            f"val bal. acc {val['balanced_accuracy']:.4f}",
            flush=True,
        )
    return best


def run_training(config: dict) -> Path:
    """Full training run from a config dict (see `configs/model.yaml`).

    Used by `scripts/train_model.py` and the model notebook. Overwrites the results in
    `config["training"]["output_dir"]` and returns that directory.
    """
    training = config["training"]
    set_seed(training["seed"])

    device_name = training["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    # The test split is deliberately not used for training or model selection.
    train, val = load_split("train"), load_split("val")
    if training["deduplicate_train"]:
        # Test images are only compared pixelwise, to drop their copies from train.
        before = len(train)
        train = remove_train_duplicates(train, [val, load_split("test")])
        print(f"removed {before - len(train)} duplicate images from train")

    mean, std = channel_stats(train.images)
    model = BloodMNISTClassifier(mean=mean, std=std, **config["model"])
    parameters = sum(p.numel() for p in model.parameters())
    print(f"device {device}  parameters {parameters:,}  train {len(train)}  val {len(val)}")

    loader_options = {
        "batch_size": training["batch_size"],
        "num_workers": training["num_workers"],
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(BloodCellDataset(train), shuffle=True, **loader_options)
    val_loader = DataLoader(BloodCellDataset(val), **loader_options)

    output_dir = PROJECT_ROOT / training["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    best = fit(model, train_loader, val_loader, training, device, output_dir)
    print(
        f"best epoch {best['epoch']}: val acc {best['val_accuracy']:.4f}, "
        f"val balanced acc {best['val_balanced_accuracy']:.4f}"
    )
    print(f"saved to {output_dir}")
    return output_dir
