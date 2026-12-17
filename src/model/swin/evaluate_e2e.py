import os
import cv2
import torch
import numpy as np
import pandas as pd

from dataclasses import replace

from src.model.swin.config import CONFIG
from src.model.swin.detector import LicensePlateDetector


CLASSES = list("abcdefghijklmnopqrstuvwxyz0123456789")


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])

    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])

    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def load_detector(checkpoint_path, num_classes, device):
    config = replace(
        CONFIG,
        num_classes=num_classes,
        pretrained=False,
    )

    model = LicensePlateDetector(config)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def load_image_tensor(image_path, device):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    tensor = torch.from_numpy(image)
    tensor = tensor.permute(2, 0, 1).float() / 255.0

    return tensor.to(device), image


def cluster_characters_into_rows(characters):
    """
    Each character:
        {
            "label": int,
            "x1": float,
            "y1": float,
            "x2": float,
            "y2": float,
        }
    """

    if not characters:
        return []

    heights = [max(1.0, char["y2"] - char["y1"]) for char in characters]

    row_tolerance = float(np.median(heights)) * 0.6

    ordered = sorted(
        characters,
        key=lambda char: (char["y1"] + char["y2"]) / 2,
    )

    rows = []

    for character in ordered:
        center_y = (character["y1"] + character["y2"]) / 2

        best_row = None
        best_distance = float("inf")

        for row in rows:
            distance = abs(center_y - row["center_y"])

            if distance <= row_tolerance and distance < best_distance:
                best_distance = distance
                best_row = row

        if best_row is None:
            rows.append(
                {
                    "characters": [character],
                    "center_y": center_y,
                }
            )
        else:
            best_row["characters"].append(character)

            centers = [(char["y1"] + char["y2"]) / 2 for char in best_row["characters"]]

            best_row["center_y"] = float(np.median(centers))

    rows.sort(key=lambda row: row["center_y"])

    return [row["characters"] for row in rows]


def reconstruct_text(characters):
    rows = cluster_characters_into_rows(characters)

    text = []

    for row in rows:
        row.sort(key=lambda char: (char["x1"] + char["x2"]) / 2)

        for character in row:
            label = int(character["label"])

            if 0 <= label < len(CLASSES):
                text.append(CLASSES[label])

    return "".join(text)


def reconstruct_ground_truth(annotation_df):
    characters = []

    for _, annotation in annotation_df.iterrows():
        characters.append(
            {
                "label": int(annotation["class_id"]),
                "x1": float(annotation["x_center"] - annotation["width"] / 2),
                "y1": float(annotation["y_center"] - annotation["height"] / 2),
                "x2": float(annotation["x_center"] + annotation["width"] / 2),
                "y2": float(annotation["y_center"] + annotation["height"] / 2),
            }
        )

    return reconstruct_text(characters)


def predict_characters(
    model,
    crop,
    device,
    confidence_threshold=0.5,
):
    crop_tensor = torch.from_numpy(crop)
    crop_tensor = crop_tensor.permute(2, 0, 1).float() / 255.0
    crop_tensor = crop_tensor.to(device)

    with torch.inference_mode():
        prediction = model([crop_tensor])[0]

    characters = []

    boxes = prediction["boxes"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    scores = prediction["scores"].detach().cpu().numpy()

    for box, label, score in zip(boxes, labels, scores):
        if score < confidence_threshold:
            continue

        # Label 0 is background.
        if label < 1 or label > len(CLASSES):
            continue

        characters.append(
            {
                "label": int(label) - 1,
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
            }
        )

    return reconstruct_text(characters)


def match_predictions_to_ground_truth(
    predictions,
    ground_truth,
    iou_threshold=0.5,
):
    """
    Greedy one-to-one matching.

    predictions: list of xyxy boxes
    ground_truth: list of xyxy boxes

    Returns:
        dict {gt_index: prediction_index}
    """

    candidates = []

    for pred_idx, pred_box in enumerate(predictions):
        for gt_idx, gt_box in enumerate(ground_truth):
            iou = calculate_iou(pred_box, gt_box)

            if iou >= iou_threshold:
                candidates.append((iou, pred_idx, gt_idx))

    candidates.sort(reverse=True)

    matched_predictions = set()
    matched_ground_truth = set()

    matches = {}

    for iou, pred_idx, gt_idx in candidates:
        if pred_idx in matched_predictions:
            continue

        if gt_idx in matched_ground_truth:
            continue

        matches[gt_idx] = pred_idx

        matched_predictions.add(pred_idx)
        matched_ground_truth.add(gt_idx)

    return matches


def evaluate_lprr_e2e(
    mapping_df,
    lps_annotations,
    cars_model,
    lps_model,
    device,
    cars_confidence_threshold=0.5,
    lps_confidence_threshold=0.5,
    iou_threshold=0.5,
    output_path="data/results/lprr_e2e_predictions.csv",
):
    ground_truth_texts = {}

    for image_path, annotations in lps_annotations.groupby("image_path"):
        ground_truth_texts[image_path] = reconstruct_ground_truth(annotations)

    if mapping_df.empty:
        raise ValueError("Ground truth mapping is empty.")

    missing_text = set(mapping_df["lps_image_path"]) - set(ground_truth_texts)

    if missing_text:
        raise ValueError(f"Missing LPS annotations for {len(missing_text)} crops.")

    image_groups = mapping_df.groupby("car_image_path")

    results = []

    total_ground_truth = len(mapping_df)
    detected_ground_truth = 0
    correctly_recognized = 0

    for car_image_path, group in image_groups:
        image_tensor, car_image = load_image_tensor(
            car_image_path,
            device,
        )

        with torch.inference_mode():
            prediction = cars_model([image_tensor])[0]

        pred_boxes = prediction["boxes"].detach().cpu().numpy()
        pred_labels = prediction["labels"].detach().cpu().numpy()
        pred_scores = prediction["scores"].detach().cpu().numpy()

        valid_predictions = []

        for box, label, score in zip(
            pred_boxes,
            pred_labels,
            pred_scores,
        ):
            if label != 1:
                continue

            if score < cars_confidence_threshold:
                continue

            valid_predictions.append(
                {
                    "box": box.astype(float).tolist(),
                    "score": float(score),
                }
            )

        gt_boxes = []

        for _, row in group.iterrows():
            gt_boxes.append(
                [
                    float(row["gt_x1"]),
                    float(row["gt_y1"]),
                    float(row["gt_x2"]),
                    float(row["gt_y2"]),
                ]
            )

        predicted_boxes = [item["box"] for item in valid_predictions]

        matches = match_predictions_to_ground_truth(
            predicted_boxes,
            gt_boxes,
            iou_threshold,
        )

        for gt_idx, (_, gt_row) in enumerate(group.iterrows()):
            ground_truth_text = ground_truth_texts[gt_row["lps_image_path"]]

            predicted_text = ""
            car_score = None
            matched = gt_idx in matches

            if matched:
                detected_ground_truth += 1

                pred_idx = matches[gt_idx]

                pred_box = valid_predictions[pred_idx]["box"]
                car_score = valid_predictions[pred_idx]["score"]

                x1, y1, x2, y2 = pred_box

                height, width = car_image.shape[:2]

                x1 = max(0, int(np.floor(x1)))
                y1 = max(0, int(np.floor(y1)))
                x2 = min(width, int(np.ceil(x2)))
                y2 = min(height, int(np.ceil(y2)))

                crop = car_image[y1:y2, x1:x2]

                if crop.size > 0:
                    predicted_text = predict_characters(
                        lps_model,
                        crop,
                        device,
                        lps_confidence_threshold,
                    )

            exact_match = predicted_text == ground_truth_text and bool(
                ground_truth_text
            )

            if exact_match:
                correctly_recognized += 1

            results.append(
                {
                    "group_id": gt_row["group_id"],
                    "car_image_path": car_image_path,
                    "lps_image_path": gt_row["lps_image_path"],
                    "ground_truth_text": ground_truth_text,
                    "predicted_text": predicted_text,
                    "cars_detected": matched,
                    "cars_confidence": car_score,
                    "exact_match": exact_match,
                }
            )

    results_df = pd.DataFrame(results)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df.to_csv(output_path, index=False)

    lprr_e2e = (
        correctly_recognized / total_ground_truth if total_ground_truth > 0 else 0.0
    )

    detection_recall = (
        detected_ground_truth / total_ground_truth if total_ground_truth > 0 else 0.0
    )

    recognition_given_detection = (
        correctly_recognized / detected_ground_truth
        if detected_ground_truth > 0
        else 0.0
    )

    print("\nE2E Evaluation")
    print("=" * 45)
    print(f"Ground-truth plates:       {total_ground_truth}")
    print(f"Detected plates:           {detected_ground_truth}")
    print(f"Correctly recognized:      {correctly_recognized}")
    print("-" * 45)
    print(f"Detection Recall:          {detection_recall:.4f}")
    print(f"Recognition | Detection:   {recognition_given_detection:.4f}")
    print(f"LPRR E2E:                  {lprr_e2e:.4f}")
    print("=" * 45)

    print(f"Predictions saved: {output_path}")

    return {
        "total_ground_truth": total_ground_truth,
        "detected_ground_truth": detected_ground_truth,
        "correctly_recognized": correctly_recognized,
        "detection_recall": detection_recall,
        "recognition_given_detection": recognition_given_detection,
        "lprr_e2e": lprr_e2e,
        "predictions": results_df,
    }
