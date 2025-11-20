"""Dataset utilities for uterine measurement ultrasound tasks.

This module defines a JSON-lines backed dataset for ultrasound images where
annotations describe uterine horn bounding boxes and endometrium measurements.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms


BoundingBox = Tuple[float, float, float, float]


@dataclass
class MeasurementRecord:
    """Single sample description.

    Attributes:
        image_path: Relative path to the ultrasound image file.
        uterine_horn_left_bbox: Bounding box for the left uterine horn in (x, y, w, h) pixel units.
        uterine_horn_right_bbox: Bounding box for the right uterine horn in (x, y, w, h) pixel units.
        endometrium_thickness_mm: Measured endometrium thickness in millimeters.
        luminal_diameter_mm: Measured luminal diameter in millimeters.
    """

    image_path: str
    uterine_horn_left_bbox: BoundingBox
    uterine_horn_right_bbox: BoundingBox
    endometrium_thickness_mm: float
    luminal_diameter_mm: float

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "MeasurementRecord":
        required_fields = [
            "image_path",
            "uterine_horn_left_bbox",
            "uterine_horn_right_bbox",
            "endometrium_thickness_mm",
            "luminal_diameter_mm",
        ]
        missing = [field for field in required_fields if field not in data]
        if missing:
            raise ValueError(f"Missing required fields in annotation: {missing}")
        return cls(
            image_path=data["image_path"],
            uterine_horn_left_bbox=tuple(data["uterine_horn_left_bbox"]),
            uterine_horn_right_bbox=tuple(data["uterine_horn_right_bbox"]),
            endometrium_thickness_mm=float(data["endometrium_thickness_mm"]),
            luminal_diameter_mm=float(data["luminal_diameter_mm"]),
        )


class UltrasoundMeasurementDataset(Dataset):
    """PyTorch dataset for uterine horn and endometrium measurements.

    The dataset expects a JSON Lines manifest where each line contains a JSON
    object compatible with :class:`MeasurementRecord`. Bounding boxes are
    automatically normalized to `[0, 1]` relative to the resized image, making
    them resolution agnostic for the regression model.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        images_root: str | Path,
        image_size: int = 512,
        normalize_stats: Tuple[Tuple[float, float, float], Tuple[float, float, float]]
        | None = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.images_root = Path(images_root)
        self.image_size = image_size
        self.normalize_stats = normalize_stats
        self.records: List[MeasurementRecord] = []
        self._load_manifest()
        self.transform = self._build_transforms()

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                record = MeasurementRecord.from_json(data)
                self.records.append(record)
        if not self.records:
            raise ValueError("Manifest contains no samples")

    def _build_transforms(self) -> transforms.Compose:
        ops: List[Any] = [
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
        ]
        if self.normalize_stats is not None:
            mean, std = self.normalize_stats
            ops.append(transforms.Normalize(mean=mean, std=std))
        return transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Dict[str, Tensor]]:
        record = self.records[idx]
        image_path = self.images_root / record.image_path
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        # Convert to tensor early to know target scaling relative to resized dimensions.
        image_tensor = self.transform(image)
        target: Dict[str, Tensor] = {
            "uterine_horn_left_bbox": self._normalize_bbox(record.uterine_horn_left_bbox, width, height),
            "uterine_horn_right_bbox": self._normalize_bbox(record.uterine_horn_right_bbox, width, height),
            "endometrium_thickness_mm": torch.tensor([record.endometrium_thickness_mm], dtype=torch.float32),
            "luminal_diameter_mm": torch.tensor([record.luminal_diameter_mm], dtype=torch.float32),
        }
        return image_tensor, target

    @staticmethod
    def _normalize_bbox(bbox: BoundingBox, width: int, height: int) -> Tensor:
        x, y, w, h = bbox
        if width == 0 or height == 0:
            raise ValueError("Image dimensions must be non-zero")
        return torch.tensor(
            [x / width, y / height, w / width, h / height], dtype=torch.float32
        )

    @staticmethod
    def denormalize_bbox(bbox: Tensor, width: int, height: int) -> Tensor:
        """Denormalize a bounding box tensor back to pixel units."""
        x, y, w, h = bbox.unbind(-1)
        return torch.stack((x * width, y * height, w * width, h * height), dim=-1)


def collate_records(batch: Iterable[Tuple[Tensor, Dict[str, Tensor]]]):
    images, targets = zip(*batch)
    stacked_images = torch.stack(images)
    collated_targets: Dict[str, Tensor] = {}
    for key in targets[0].keys():
        collated_targets[key] = torch.stack([t[key] for t in targets])
    return stacked_images, collated_targets
