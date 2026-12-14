from sklearn.model_selection import train_test_split


def split_dataset(metadata_df, test_size=0.15, val_size=0.15, random_state=42):
    # Una fila por imagen
    images_df = metadata_df.drop_duplicates(subset="image_path").copy()

    # Primer split: train + validation / test
    train_val, test = train_test_split(
        images_df,
        test_size=test_size,
        random_state=random_state,
        stratify=images_df["country"],
    )
    # Segundo split: train / validation
    relative_val_size = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=train_val["country"],
    )

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
