"""Loading BloodMNIST."""

import hashlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from medmnist import BloodMNIST
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SPLITS = ("train", "val", "test")
IMAGE_SIZE = 64

# Index = label id. Short English names for the entries in medmnist's INFO["bloodmnist"].
CLASS_NAMES = (
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocyte",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
)


@dataclass(frozen=True)
class Split:
    """One dataset split as raw arrays."""

    images: np.ndarray  # (N, H, W, 3), uint8
    labels: np.ndarray  # (N,), int64

    def __len__(self) -> int:
        return len(self.labels)


def load_split(split: str, size: int = IMAGE_SIZE, root: Path = DATA_DIR) -> Split:
    """Load one split, downloading it into `root` on first use.

    `size` can be 28, 64, 128 or 224.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    root.mkdir(parents=True, exist_ok=True)
    dataset = BloodMNIST(split=split, size=size, root=str(root), download=True)
    return Split(images=dataset.imgs, labels=dataset.labels.squeeze(1).astype(np.int64))


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """Convert (..., H, W, 3) uint8 images to (..., 3, H, W) floats in [0, 1].

    No mean/std normalisation here: attribution methods and the dictionary work in
    [0, 1] pixel space, so any normalisation belongs inside the model.
    """
    return torch.from_numpy(np.array(images)).movedim(-1, -3).float() / 255.0


class BloodCellDataset(Dataset):
    """Torch dataset over a `Split`.

    `transform` receives (image tensor, label) and returns an image tensor. Passing the
    label allows class-dependent modifications, e.g. injecting a controlled shortcut.
    """

    def __init__(
        self,
        split: Split,
        transform: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    ):
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = to_tensor(self.split.images[index])
        label = int(self.split.labels[index])
        if self.transform is not None:
            image = self.transform(image, label)
        return image, label


def channel_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over all pixels, in [0, 1]."""
    pixels = images.reshape(-1, 3)
    return pixels.mean(axis=0) / 255.0, pixels.std(axis=0) / 255.0


def find_exact_duplicates(splits: dict[str, Split]) -> list[list[tuple[str, int]]]:
    """Groups of pixel-identical images, each as a list of (split name, index)."""
    seen: dict[bytes, list[tuple[str, int]]] = defaultdict(list)
    for name, split in splits.items():
        for index, image in enumerate(split.images):
            seen[hashlib.sha256(image.tobytes()).digest()].append((name, index))
    return [group for group in seen.values() if len(group) > 1]


def remove_train_duplicates(train: Split, held_out: list[Split]) -> Split:
    """Drop train images that also occur in `held_out`, and repeated copies within train.

    Only exact pixel duplicates are found. The first copy within train is kept.
    The held-out splits are not modified.
    """
    seen = {image.tobytes() for split in held_out for image in split.images}
    keep = []
    for index, image in enumerate(train.images):
        key = image.tobytes()
        if key not in seen:
            keep.append(index)
            seen.add(key)
    return Split(images=train.images[keep], labels=train.labels[keep])
