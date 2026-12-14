import os
import pandas as pd


def save_splits(
    train_df, val_df, test_df, annotation_df, dataset, output_dir="data/splits"
):
    splits = {"train": train_df, "validation": val_df, "test": test_df}

    os.makedirs(output_dir, exist_ok=True)

    for name, images_df in splits.items():
        image_paths = set(images_df["image_path"])

        # Recuperar todas las anotaciones
        split_annotations = annotation_df[
            annotation_df["image_path"].isin(image_paths)
        ].copy()

        # Guardar metadata de imágenes
        images_df.to_csv(
            os.path.join(output_dir, f"{name}_images_{dataset}.csv"), index=False
        )

        # Guardar metadata de bounding boxes
        split_annotations.to_csv(
            os.path.join(output_dir, f"{name}_annotations_{dataset}.csv"), index=False
        )

        # print(f"\n{name.upper()}")
        # print(f"Images: {len(images_df)}")
        # print(f"Bounding boxes: {len(split_annotations)}")
