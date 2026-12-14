import os
import torch
from torchmetrics.detection import MeanAveragePrecision
from src.model.swin.config import CONFIG
from src.model.swin.dataloader import build_dataloaders
from src.model.swin.detector import LicensePlateDetector
from dataclasses import replace


@torch.inference_mode()
def evaluate_model(model, data_loader, device):
    model.eval()

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
    )

    for images, targets in data_loader:
        images = [image.to(device) for image in images]

        predictions = model(images)

        predictions = [
            {key: value.detach().cpu() for key, value in prediction.items()}
            for prediction in predictions
        ]

        targets = [
            {key: value.detach().cpu() for key, value in target.items()}
            for target in targets
        ]

        metric.update(predictions, targets)

    results = metric.compute()
    metric.reset()

    return {
        "map": results["map"].item(),
        "map_50": results["map_50"].item(),
        "map_75": results["map_75"].item(),
        "mar_100": results["mar_100"].item(),
    }


def print_metrics(metrics):
    print("\nEvaluation metrics")
    print("-" * 35)
    print(f"mAP@0.50:       {metrics['map_50']:.4f}")
    print(f"mAP@0.75:       {metrics['map_75']:.4f}")
    print(f"mAP@0.50:0.95:  {metrics['map']:.4f}")
    print(f"mAR@100:        {metrics['mar_100']:.4f}")
    print("-" * 35)


def evaluate_test(dataset):
    device = torch.device(CONFIG.device)

    _, _, test_loader = build_dataloaders(
        batch_size=CONFIG.batch_size, num_workers=CONFIG.num_workers, dataset=dataset
    )

    checkpoint_path = os.path.join(
        "checkpoints", "swin_faster_rcnn", f"best_{dataset}.pth"
    )

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    # Los pesos preentrenados no son necesarios:
    # vamos a cargar los pesos completos del checkpoint.

    model_config = replace(CONFIG, pretrained=False)

    model = LicensePlateDetector(model_config).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation mAP: {checkpoint['best_map']:.4f}")

    metrics = evaluate_model(
        model,
        test_loader,
        device,
    )

    print("\nFinal test results")
    print_metrics(metrics)

    return metrics
