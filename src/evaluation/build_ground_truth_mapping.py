import os
import cv2
import numpy as np
import pandas as pd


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


def locate_crop_in_image(car_image_path, lps_image_path):
    car_image = cv2.imread(car_image_path, cv2.IMREAD_GRAYSCALE)
    lps_image = cv2.imread(lps_image_path, cv2.IMREAD_GRAYSCALE)

    if car_image is None:
        raise ValueError(f"Cannot read Cars image: {car_image_path}")

    if lps_image is None:
        raise ValueError(f"Cannot read LPS image: {lps_image_path}")

    car_height, car_width = car_image.shape
    crop_height, crop_width = lps_image.shape

    if crop_height > car_height or crop_width > car_width:
        return None, 0.0

    result = cv2.matchTemplate(
        car_image,
        lps_image,
        cv2.TM_CCOEFF_NORMED,
    )

    _, max_score, _, max_location = cv2.minMaxLoc(result)

    x1, y1 = max_location
    x2 = x1 + crop_width
    y2 = y1 + crop_height

    crop_box = [x1, y1, x2, y2]

    return crop_box, float(max_score)


def yolo_to_xyxy(annotation, image_width, image_height):
    x_center = annotation["x_center"] * image_width
    y_center = annotation["y_center"] * image_height

    width = annotation["width"] * image_width
    height = annotation["height"] * image_height

    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    return [x1, y1, x2, y2]


def find_best_ground_truth_box(crop_box, car_annotations, image_shape):
    image_height, image_width = image_shape

    best_iou = 0.0
    best_annotation = None
    best_box = None

    for _, annotation in car_annotations.iterrows():
        gt_box = yolo_to_xyxy(
            annotation,
            image_width,
            image_height,
        )

        iou = calculate_iou(crop_box, gt_box)

        if iou > best_iou:
            best_iou = iou
            best_annotation = annotation
            best_box = gt_box

    return best_annotation, best_box, best_iou


def build_ground_truth_mapping(
    cars_images,
    cars_annotations,
    lps_images,
    iou_threshold=0.5,
    output_path="data/metadata/ground_truth_mapping.csv",
):
    mapping = []

    cars_by_group = {
        group_id: group.iloc[0] for group_id, group in cars_images.groupby("group_id")
    }

    lps_by_group = {
        group_id: group.iloc[0] for group_id, group in lps_images.groupby("group_id")
    }

    annotations_by_group = {
        group_id: group for group_id, group in cars_annotations.groupby("group_id")
    }

    shared_groups = sorted(set(cars_by_group) & set(lps_by_group))

    for group_id in shared_groups:
        car = cars_by_group[group_id]
        lps = lps_by_group[group_id]

        car_image_path = car["image_path"]
        lps_image_path = lps["image_path"]

        car_annotations = annotations_by_group.get(group_id)

        if car_annotations is None or car_annotations.empty:
            continue

        car_image = cv2.imread(
            car_image_path,
            cv2.IMREAD_GRAYSCALE,
        )

        if car_image is None:
            print(f"Cannot read Cars image: {car_image_path}")
            continue

        crop_box, match_score = locate_crop_in_image(
            car_image_path,
            lps_image_path,
        )

        if crop_box is None:
            print(f"Cannot locate crop: {group_id}")
            continue

        annotation, gt_box, best_iou = find_best_ground_truth_box(
            crop_box,
            car_annotations,
            car_image.shape,
        )

        if annotation is None:
            continue

        mapping.append(
            {
                "group_id": group_id,
                "car_image_path": car_image_path,
                "lps_image_path": lps_image_path,
                "crop_x1": crop_box[0],
                "crop_y1": crop_box[1],
                "crop_x2": crop_box[2],
                "crop_y2": crop_box[3],
                "object_id": annotation["object_id"],
                "gt_x1": gt_box[0],
                "gt_y1": gt_box[1],
                "gt_x2": gt_box[2],
                "gt_y2": gt_box[3],
                "match_score": match_score,
                "gt_iou": best_iou,
                "matched": best_iou >= iou_threshold,
            }
        )

    mapping_df = pd.DataFrame(mapping)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mapping_df.to_csv(output_path, index=False)

    print("\nGround truth mapping statistics")
    print("-" * 45)
    print(f"Shared groups: {len(shared_groups)}")
    print(f"Mapped crops: {len(mapping_df)}")

    if not mapping_df.empty:
        print(f"IoU >= {iou_threshold}: {mapping_df['matched'].sum()}")

        print(f"IoU < {iou_threshold}: {(~mapping_df['matched']).sum()}")

        print(f"Mean template score: {mapping_df['match_score'].mean():.4f}")

        print(f"Mean mapping IoU: {mapping_df['gt_iou'].mean():.4f}")

    print(f"\nMapping saved: {output_path}")

    return mapping_df
