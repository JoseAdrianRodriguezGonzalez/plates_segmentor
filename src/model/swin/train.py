import os

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.model.swin.config import CONFIG
from src.model.swin.dataloader import build_dataloaders
from src.model.swin.detector import LicensePlateDetector
from src.model.swin.evaluate import evaluate_model, print_metrics


CHECKPOINT_DIR = os.path.join(
    "checkpoints",
    "swin_faster_rcnn",
)


def move_targets_to_device(targets, device):
    return [
        {key: value.to(device) for key, value in target.items()} for target in targets
    ]


def train_one_epoch(model, data_loader, optimizer, device, epoch):
    model.train()

    running_loss = 0.0
    loss_components = {}

    for step, (images, targets) in enumerate(data_loader):
        images = [image.to(device) for image in images]

        targets = move_targets_to_device(targets, device)

        optimizer.zero_grad(set_to_none=True)

        loss_dict = model(images, targets)

        total_loss = sum(loss for loss in loss_dict.values())

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite loss detected at epoch {epoch}, "
                f"step {step}: {total_loss.item()}"
            )

        total_loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=CONFIG.grad_clip_norm,
        )

        optimizer.step()

        running_loss += total_loss.item()

        for name, value in loss_dict.items():
            loss_components[name] = (
                loss_components.get(name, 0.0) + value.detach().item()
            )

        if (step + 1) % 20 == 0:
            print(
                f"Epoch [{epoch}] "
                f"Step [{step + 1}/{len(data_loader)}] "
                f"Loss: {total_loss.item():.4f}"
            )

    num_batches = len(data_loader)

    average_loss = running_loss / num_batches

    average_components = {
        name: value / num_batches for name, value in loss_components.items()
    }

    return average_loss, average_components


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_map,
):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_map": best_map,
        },
        path,
    )


from dataclasses import replace


def train(dataset):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device(CONFIG.device)

    print(f"Device: {device}")

    train_loader, val_loader, _ = build_dataloaders(
        batch_size=CONFIG.batch_size, num_workers=CONFIG.num_workers, dataset=dataset
    )

    print(f"Training images:   {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")

    num_classes = {
        "cars": 2,
        "lps": 37,
    }

    if dataset not in num_classes:
        raise ValueError(f"Unknown dataset: {dataset}")

    model_config = replace(
        CONFIG,
        num_classes=num_classes[dataset],
    )

    model = LicensePlateDetector(model_config).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG.learning_rate,
        weight_decay=CONFIG.weight_decay,
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    best_map = float("-inf")

    for epoch in range(1, CONFIG.epochs + 1):
        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch}/{CONFIG.epochs}")
        print(f"{'=' * 50}")

        train_loss, components = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch,
        )

        print(f"\nTraining loss: {train_loss:.4f}")

        for name, value in components.items():
            print(f"{name}: {value:.4f}")

        val_metrics = evaluate_model(
            model,
            val_loader,
            device,
        )

        print_metrics(val_metrics)

        current_map = val_metrics["map"]

        scheduler.step(current_map)

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Learning rate: {current_lr:.7f}")

        save_checkpoint(
            os.path.join(CHECKPOINT_DIR, f"last_{dataset}.pth"),
            model,
            optimizer,
            scheduler,
            epoch,
            best_map,
        )

        if current_map > best_map:
            best_map = current_map

            save_checkpoint(
                os.path.join(CHECKPOINT_DIR, f"best_{dataset}.pth"),
                model,
                optimizer,
                scheduler,
                epoch,
                best_map,
            )

            print(f"\nNew best model! mAP: {best_map:.4f}")

    print("\nTraining finished.")
    print(f"Best validation mAP: {best_map:.4f}")
