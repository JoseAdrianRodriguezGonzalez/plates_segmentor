import os
import torch
import numpy as np
from dataclasses import replace
from src.model.swin.config import CONFIG
from src.model.swin.dataloader import build_dataloaders
from src.model.swin.detector import LicensePlateDetector


CLASSES = list("abcdefghijklmnopqrstuvwxyz0123456789")


def decode_labels(labels):
    """
    Decode Faster R-CNN labels (1-36) into characters.
    Label 0 is reserved for background.
    """
    characters = []

    for label in labels:
        label = int(label)

        if label < 1 or label > len(CLASSES):
            continue

        characters.append(CLASSES[label - 1])

    return "".join(characters)


def sort_characters(boxes, labels, scores=None, row_threshold=0.6):
    if len(boxes) == 0:
        return []

    boxes = boxes.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()

    if scores is not None:
        scores = scores.detach().cpu().numpy()

    items = []

    for i, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = box

        items.append(
            {
                "label": int(label),
                "x_center": (x1 + x2) / 2,
                "y_center": (y1 + y2) / 2,
                "height": max(y2 - y1, 1),
                "score": float(scores[i]) if scores is not None else 1.0,
            }
        )

    # Sort by vertical position.
    items.sort(key=lambda item: item["y_center"])

    median_height = float(np.median([item["height"] for item in items]))

    threshold = median_height * row_threshold

    rows = []

    for item in items:
        if not rows:
            rows.append([item])
            continue

        current_row_center = np.mean([character["y_center"] for character in rows[-1]])

        if abs(item["y_center"] - current_row_center) <= threshold:
            rows[-1].append(item)
        else:
            rows.append([item])

    # Sort each row from left to right.
    ordered = []

    for row in rows:
        row.sort(key=lambda item: item["x_center"])
        ordered.extend(row)

    return ordered


def reconstruct_text(boxes, labels, scores=None, row_threshold=0.6):

    ordered = sort_characters(
        boxes,
        labels,
        scores,
        row_threshold,
    )

    return "".join(
        CLASSES[item["label"] - 1]
        for item in ordered
        if 1 <= item["label"] <= len(CLASSES)
    )


@torch.inference_mode()
def evaluate_lprr_real(
    model,
    data_loader,
    device,
    confidence_threshold=0.5,
):
    model.eval()

    total_plates = 0
    correct_plates = 0

    results = []

    for images, targets in data_loader:
        images = [image.to(device) for image in images]

        predictions = model(images)

        for prediction, target in zip(predictions, targets):
            # Ground truth sequence.
            gt_text = reconstruct_text(
                target["boxes"],
                target["labels"],
            )

            # Filter predicted characters by confidence.
            scores = prediction["scores"].detach().cpu()

            keep = scores >= confidence_threshold

            pred_boxes = prediction["boxes"].detach().cpu()[keep]
            pred_labels = prediction["labels"].detach().cpu()[keep]
            pred_scores = scores[keep]

            pred_text = reconstruct_text(
                pred_boxes,
                pred_labels,
                pred_scores,
            )

            is_correct = pred_text == gt_text

            total_plates += 1
            correct_plates += int(is_correct)

            results.append(
                {
                    "ground_truth": gt_text,
                    "prediction": pred_text,
                    "correct": is_correct,
                }
            )

    lprr = correct_plates / total_plates if total_plates > 0 else 0.0

    return {
        "lprr_real": lprr,
        "correct_plates": correct_plates,
        "total_plates": total_plates,
        "results": results,
    }


def evaluate_lprr_test(
    confidence_threshold=0.5,
    checkpoint_path="checkpoints/swin_faster_rcnn/best_lps.pth",
):
    device = torch.device(CONFIG.device)

    _, _, test_loader = build_dataloaders(
        batch_size=CONFIG.batch_size,
        num_workers=CONFIG.num_workers,
        dataset="lps",
    )

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    model_config = replace(CONFIG, pretrained=False)

    model = LicensePlateDetector(model_config).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = evaluate_lprr_real(
        model,
        test_loader,
        device,
        confidence_threshold,
    )

    print("\nLPRR Real Evaluation")
    print("=" * 40)
    print(f"Correct plates: {metrics['correct_plates']}")
    print(f"Total plates:   {metrics['total_plates']}")
    print(f"LPRR real:      {metrics['lprr_real']:.4f}")
    print("=" * 40)

    return metrics
