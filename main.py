from model.swin.evaluate import evaluate_test
from src.preprocessing.extract_annotation_metadata import annotation_pipeline
from src.preprocessing.extract_metadata import pipeline
from src.model.swin.train import train
from splitting.save_splits import (
    split_paired_datasets,
    save_paired_splits,
)

import pandas as pd

from src.evaluation.build_ground_truth_mapping import (
    build_ground_truth_mapping,
)


from src.model.swin.evaluate_e2e import (
    load_detector,
    evaluate_lprr_e2e,
)
import torch


def evaluate_e2e_test(
    cars_checkpoint,
    lps_checkpoint,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Evaluation device: {device}")

    # Test metadata.
    mapping_df = pd.read_csv("data/metadata/ground_truth_mapping.csv")

    lps_annotations = pd.read_csv("data/splits/test_annotations_lps.csv")

    lps_images = pd.read_csv("data/splits/test_images_lps.csv")

    # Verify mapping coverage.
    mapped_images = set(mapping_df["lps_image_path"])
    test_images = set(lps_images["image_path"])

    if mapped_images != test_images:
        missing = test_images - mapped_images
        extra = mapped_images - test_images

        raise ValueError(
            f"Invalid mapping coverage. Missing: {len(missing)}, Extra: {len(extra)}"
        )

    # Load Cars detector: background + license plate.
    cars_model = load_detector(
        cars_checkpoint,
        num_classes=2,
        device=device,
    )

    # Load LPS detector: background + 36 characters.
    lps_model = load_detector(
        lps_checkpoint,
        num_classes=37,
        device=device,
    )

    results = evaluate_lprr_e2e(
        mapping_df=mapping_df,
        lps_annotations=lps_annotations,
        cars_model=cars_model,
        lps_model=lps_model,
        device=device,
        cars_confidence_threshold=0.5,
        lps_confidence_threshold=0.5,
        iou_threshold=0.5,
    )

    return results


def prepare_datasets():

    print("\nExtracting Cars metadata...")
    cars_df = pipeline("./data/raw/cars/", "cars")

    cars_annotations = annotation_pipeline(
        cars_df.to_dict("records"),
        "cars",
    )

    print("\nExtracting LPS metadata...")
    lps_df = pipeline("./data/raw/lps/", "lps")

    lps_annotations = annotation_pipeline(
        lps_df.to_dict("records"),
        "lps",
    )

    return (
        cars_df,
        cars_annotations,
        lps_df,
        lps_annotations,
    )


def prepare_paired_splits():

    (
        cars_df,
        cars_annotations,
        lps_df,
        lps_annotations,
    ) = prepare_datasets()

    cars_splits, lps_splits = split_paired_datasets(
        cars_df,
        lps_df,
        group_column="group_id",
        test_size=0.15,
        val_size=0.15,
        random_state=42,
    )

    save_paired_splits(
        cars_splits,
        cars_annotations,
        lps_splits,
        lps_annotations,
    )

    return cars_splits, lps_splits


def prepare_e2e_mapping():

    cars_images = pd.read_csv("data/splits/test_images_cars.csv")

    cars_annotations = pd.read_csv("data/splits/test_annotations_cars.csv")

    lps_images = pd.read_csv("data/splits/test_images_lps.csv")

    mapping = build_ground_truth_mapping(
        cars_images=cars_images,
        cars_annotations=cars_annotations,
        lps_images=lps_images,
    )

    return mapping


def train_and_evaluate(dataset):

    print(f"\n{'=' * 50}")
    print(f"Training {dataset.upper()}")
    print(f"{'=' * 50}")

    train(dataset)

    print(f"\nEvaluating {dataset.upper()}")

    metrics = evaluate_test(dataset)

    return metrics


from src.model.swin.evaluate_lprr import evaluate_lprr_test


def main():

    prepare_paired_splits()
    mapping = prepare_e2e_mapping()

    cars_metrics = train_and_evaluate("cars")
    lps_metrics = train_and_evaluate("lps")

    print("\nFinal results")
    print("=" * 50)

    print("\nCars detector:")
    print(cars_metrics)

    print("\nLPS character detector:")
    print(lps_metrics)
    lprr_metrics = evaluate_lprr_test(
        confidence_threshold=0.5,
    )
    print("\nLPRR real:")
    print(f"{lprr_metrics['lprr_real']:.4f}")
    results = evaluate_e2e_test(
        cars_checkpoint="./checkpoints/swin_faster_rcnn/best_cars.pth",
        lps_checkpoint="./checkpoints/swin_faster_rcnn/best_lps.pth",
    )


if __name__ == "__main__":
    main()
