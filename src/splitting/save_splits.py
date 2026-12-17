import os
import pandas as pd
from sklearn.model_selection import train_test_split


def validate_image_metadata(df, name, group_column):
    if group_column not in df.columns:
        raise ValueError(f"{group_column} missing from {name} image metadata.")

    if df[group_column].isna().any():
        raise ValueError(f"Missing group IDs in {name} image metadata.")

    if df[group_column].duplicated().any():
        duplicates = df.loc[
            df[group_column].duplicated(keep=False), group_column
        ].unique()

        raise ValueError(
            f"Duplicate group IDs found in {name} image metadata: {duplicates[:10]}"
        )


def split_paired_datasets(
    cars_df,
    lps_df,
    group_column="group_id",
    test_size=0.15,
    val_size=0.15,
    random_state=42,
):
    # Validate image-level metadata.
    validate_image_metadata(cars_df, "Cars", group_column)
    validate_image_metadata(lps_df, "LPS", group_column)

    cars_groups = set(cars_df[group_column])
    lps_groups = set(lps_df[group_column])

    # Keep only vehicles present in both datasets.
    groups = sorted(cars_groups & lps_groups)

    if not groups:
        raise ValueError("No shared vehicles found.")

    print("\nPaired dataset statistics")
    print("-" * 40)
    print(f"Cars vehicles:    {len(cars_groups)}")
    print(f"LPS vehicles:     {len(lps_groups)}")
    print(f"Shared vehicles:  {len(groups)}")
    print(f"Cars excluded:    {len(cars_groups - lps_groups)}")
    print(f"LPS excluded:     {len(lps_groups - cars_groups)}")

    # Split shared vehicles into train, validation and test.
    train_val, test = train_test_split(
        groups,
        test_size=test_size,
        random_state=random_state,
    )

    relative_val_size = val_size / (1 - test_size)

    train, validation = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=random_state,
    )

    splits = {
        "train": set(train),
        "validation": set(validation),
        "test": set(test),
    }

    # Verify that splits are disjoint and complete.
    assert not (splits["train"] & splits["validation"])
    assert not (splits["train"] & splits["test"])
    assert not (splits["validation"] & splits["test"])

    assert (splits["train"] | splits["validation"] | splits["test"]) == set(groups)

    cars_splits = {}
    lps_splits = {}

    for split_name, group_ids in splits.items():
        cars_splits[split_name] = cars_df[cars_df[group_column].isin(group_ids)].copy()

        lps_splits[split_name] = lps_df[lps_df[group_column].isin(group_ids)].copy()

        # Verify paired groups.
        cars_split_groups = set(cars_splits[split_name][group_column])

        lps_split_groups = set(lps_splits[split_name][group_column])

        assert cars_split_groups == lps_split_groups

        print(f"{split_name.upper():12} | Vehicles: {len(group_ids)}")

    return cars_splits, lps_splits


def save_paired_splits(
    cars_splits,
    cars_annotations,
    lps_splits,
    lps_annotations,
    output_dir="data/splits",
):
    os.makedirs(output_dir, exist_ok=True)

    datasets = {
        "cars": (cars_splits, cars_annotations),
        "lps": (lps_splits, lps_annotations),
    }

    for dataset, (splits, annotation_df) in datasets.items():
        for split_name, images_df in splits.items():
            image_paths = set(images_df["image_path"])

            split_annotations = annotation_df[
                annotation_df["image_path"].isin(image_paths)
            ].copy()

            # Save image metadata.
            images_df.to_csv(
                os.path.join(
                    output_dir,
                    f"{split_name}_images_{dataset}.csv",
                ),
                index=False,
            )

            # Save annotation metadata.
            split_annotations.to_csv(
                os.path.join(
                    output_dir,
                    f"{split_name}_annotations_{dataset}.csv",
                ),
                index=False,
            )

            print(
                f"{dataset.upper()} | {split_name.upper()} | "
                f"Images: {len(images_df)} | "
                f"Annotations: {len(split_annotations)}"
            )
