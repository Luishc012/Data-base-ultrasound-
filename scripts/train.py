"""Training loop for uterine horn and endometrium measurement model."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split

from src.dataset import UltrasoundMeasurementDataset, collate_records
from src.model import UterineMeasurementModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to JSON Lines annotation manifest")
    parser.add_argument("images_root", type=Path, help="Root directory containing ultrasound images")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Mini-batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--val-split", type=float, default=0.2, help="Fraction of data used for validation")
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet34"], help="Backbone architecture")
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pre-trained weights")
    parser.add_argument("--output", type=Path, default=Path("artifacts"), help="Directory to write checkpoints")
    return parser.parse_args()


def compute_loss(outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
    criterion = nn.SmoothL1Loss()
    losses = []
    for key in ["uterine_horn_left_bbox", "uterine_horn_right_bbox"]:
        losses.append(criterion(outputs[key], targets[key]))
    for key in ["endometrium_thickness_mm", "luminal_diameter_mm"]:
        losses.append(criterion(outputs[key], targets[key]))
    return torch.stack(losses).sum()


def train_epoch(
    model: UterineMeasurementModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images = images.to(device)
        batch_targets = {k: v.to(device) for k, v in targets.items()}
        optimizer.zero_grad()
        outputs = model(images)
        loss = compute_loss(outputs, batch_targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def evaluate(
    model: UterineMeasurementModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            batch_targets = {k: v.to(device) for k, v in targets.items()}
            outputs = model(images)
            loss = compute_loss(outputs, batch_targets)
            total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = UltrasoundMeasurementDataset(args.manifest, args.images_root)
    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_records
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_records
    )

    model = UterineMeasurementModel(backbone=args.backbone, pretrained=args.pretrained).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)

    args.output.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    checkpoint_path = args.output / "uterine_measurements.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state_dict": model.state_dict()}, checkpoint_path)
            print(f"Saved improved checkpoint to {checkpoint_path}")

    print(f"Training complete. Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
