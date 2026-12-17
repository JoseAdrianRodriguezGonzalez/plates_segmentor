import os
import torch

from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from src.model.swin.config import CONFIG
from src.model.swin.dataloader import build_dataloaders
from src.model.swin.detector import LicensePlateDetector

from dataclasses import replace


def match_predictions(
    prediction,
    target,
    iou_threshold=0.5,
    confidence_threshold=0.5,
):
    """
    Empareja predicciones y anotaciones reales mediante IoU.

    El matching es:
    - Independiente por imagen.
    - Ordenado por confianza descendente.
    - Una predicción por anotación.
    - Restringido a coincidencias de clase.
    """

    pred_boxes = prediction["boxes"]
    pred_labels = prediction["labels"]
    pred_scores = prediction["scores"]

    gt_boxes = target["boxes"]
    gt_labels = target["labels"]

    # Filtrar por confianza
    valid = pred_scores >= confidence_threshold

    pred_boxes = pred_boxes[valid]
    pred_labels = pred_labels[valid]
    pred_scores = pred_scores[valid]

    # Ordenar por confianza descendente
    order = torch.argsort(pred_scores, descending=True)

    pred_boxes = pred_boxes[order]
    pred_labels = pred_labels[order]

    matched_gt = set()

    tp = 0
    fp = 0

    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0

    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)

    ious = box_iou(pred_boxes, gt_boxes)

    for pred_idx in range(len(pred_boxes)):
        # Considerar únicamente anotaciones de la misma clase
        same_class = gt_labels == pred_labels[pred_idx]

        # Excluir anotaciones previamente emparejadas
        available = torch.tensor(
            [
                same_class[i].item() and i not in matched_gt
                for i in range(len(gt_boxes))
            ],
            dtype=torch.bool,
            device=gt_boxes.device,
        )

        if not available.any():
            fp += 1
            continue

        candidate_ious = ious[pred_idx].clone()
        candidate_ious[~available] = -1

        best_iou, best_gt_idx = candidate_ious.max(dim=0)

        if best_iou.item() >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_idx.item())
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)

    return tp, fp, fn


def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0

    recall = tp / (tp + fn) if tp + fn > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


@torch.inference_mode()
def evaluate_model(
    model,
    data_loader,
    device,
    iou_threshold=0.5,
    confidence_threshold=0.5,
):
    model.eval()

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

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

        # Evaluación mAP/mAR: no aplicar el umbral
        metric.update(predictions, targets)

        # Evaluación Precision/Recall/F1
        for prediction, target in zip(predictions, targets):
            tp, fp, fn = match_predictions(
                prediction,
                target,
                iou_threshold=iou_threshold,
                confidence_threshold=confidence_threshold,
            )

            total_tp += tp
            total_fp += fp
            total_fn += fn

    results = metric.compute()
    metric.reset()

    detection_metrics = calculate_metrics(
        total_tp,
        total_fp,
        total_fn,
    )

    return {
        "map": results["map"].item(),
        "map_50": results["map_50"].item(),
        "map_75": results["map_75"].item(),
        "mar_100": results["mar_100"].item(),
        **detection_metrics,
        "iou_threshold": iou_threshold,
        "confidence_threshold": confidence_threshold,
    }


def print_metrics(metrics):

    print("\nEvaluation metrics")
    print("-" * 40)

    print(f"Precision:      {metrics['precision']:.4f}")
    print(f"Recall:         {metrics['recall']:.4f}")
    print(f"F1-score:       {metrics['f1']:.4f}")

    print(f"TP:             {metrics['tp']}")
    print(f"FP:             {metrics['fp']}")
    print(f"FN:             {metrics['fn']}")

    print("-" * 40)

    print(f"mAP@0.50:       {metrics['map_50']:.4f}")
    print(f"mAP@0.75:       {metrics['map_75']:.4f}")
    print(f"mAP@0.50:0.95:  {metrics['map']:.4f}")
    print(f"mAR@100:        {metrics['mar_100']:.4f}")

    print("-" * 40)

    print(f"IoU threshold:         {metrics['iou_threshold']}")
    print(f"Confidence threshold:  {metrics['confidence_threshold']}")


from dataclasses import replace

NUM_CLASSES = {
    "cars": 2,
    "lps": 37,
}


def evaluate_test(dataset):
    if dataset not in NUM_CLASSES:
        raise ValueError(f"Unknown dataset: {dataset}")

    model_config = replace(CONFIG, num_classes=NUM_CLASSES[dataset])

    model = LicensePlateDetector(model_config).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation mAP: {checkpoint['best_map']:.4f}")

    metrics = evaluate_model(
        model,
        test_loader,
        device,
        iou_threshold=0.5,
        confidence_threshold=0.5,
    )

    print("\nFinal test results")
    print_metrics(metrics)

    return metrics
