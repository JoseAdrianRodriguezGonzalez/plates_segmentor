import pandas as pd
import os


def save_annotation_metadata(
    annotation_metadata, output_path="data/metadata/annotation_metadata.csv"
):

    df = pd.DataFrame(annotation_metadata)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Annotation metadata saved: {output_path}")
    print(f"Total bounding boxes: {len(df)}")
    return df


def read_yolo_annotation(annotation_path):
    annotations = []
    with open(annotation_path, "r", encoding="utf-8") as file:
        for object_id, line in enumerate(file, start=1):
            values = line.strip().split()
            if len(values) != 5:
                continue
            class_id, x_center, y_center, width, height = values
            annotations.append(
                {
                    "object_id": object_id,
                    "class_id": int(class_id),
                    "x_center": float(x_center),
                    "y_center": float(y_center),
                    "width": float(width),
                    "height": float(height),
                }
            )
    return annotations


def extract_annotation_metadata(metadata):
    annotation_metadata = []
    for item in metadata:
        annotations = read_yolo_annotation(item["annotation_path"])
        for annotation in annotations:
            width = annotation["width"]
            height = annotation["height"]
            annotation_metadata.append(
                {
                    "country": item["country"],
                    "category": item["category"],
                    "image_path": item["image_path"],
                    "annotation_path": item["annotation_path"],
                    **annotation,
                    "bbox_area": width * height,
                    "aspect_ratio": width / height if height > 0 else None,
                }
            )
    return annotation_metadata


def annotation_pipeline(metadata, dataset):
    annotation_metadata = extract_annotation_metadata(metadata)
    df = save_annotation_metadata(
        annotation_metadata,
        output_path=f"data/metadata/annotation_metadata_{dataset}.csv",
    )
    return df
