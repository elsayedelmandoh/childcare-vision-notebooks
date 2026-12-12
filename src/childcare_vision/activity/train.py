"""Fine-tune a frame classifier on your own activity folders.

This is the method the notebook used: a pretrained ResNet50 with a two-class head,
trained on frames extracted from the videos. Point it at a folder per class:

    frames/learning/*.jpg
    frames/playing/*.jpg

    python -m childcare_vision.activity.train --data frames --epochs 10

It needs your videos: the frame dumps are not in this repository, so the numbers in
the README come from the shipped Kinetics model and from the notebook, not from here.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights, resnet50


def build_model(num_classes: int, freeze_backbone: bool = True) -> torch.nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(model.fc.in_features, 1024),
        torch.nn.ReLU(),
        torch.nn.Linear(1024, num_classes),
    )
    return model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="childcare-activity-train", description=__doc__)
    parser.add_argument("--data", required=True, help="folder with one sub-folder per activity")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="runs/activity", help="where to write the weights")
    args = parser.parse_args(argv)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dataset = ImageFolder(args.data, transform=train_tf)
    if len(dataset) == 0:
        raise SystemExit(f"no images found under {args.data}")
    val_size = max(1, int(len(dataset) * args.val_split))
    train_set, val_set = random_split(
        dataset, [len(dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    val_set.dataset = ImageFolder(args.data, transform=eval_tf)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=0)
    print(f"{len(dataset)} frames, {len(dataset.classes)} classes: {dataset.classes}")

    device = torch.device(args.device)
    model = build_model(len(dataset.classes)).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    best = 0.0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        running = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            running += loss.item() * images.size(0)
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                correct += (model(images).argmax(1) == targets).sum().item()
                total += targets.size(0)
        accuracy = correct / max(total, 1)
        print(f"epoch {epoch}/{args.epochs}  loss {running / len(train_set):.4f}  "
              f"val accuracy {accuracy:.4f}  ({time.time() - started:.0f}s)")
        if accuracy >= best:
            best = accuracy
            torch.save({"model": model.state_dict(), "classes": dataset.classes},
                       out_dir / "best.pt")
    print(f"best validation accuracy {best:.4f}, weights at {out_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
