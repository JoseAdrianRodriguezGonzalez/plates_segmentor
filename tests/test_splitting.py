import pandas as pd
from splitting.train_test import split_dataset


def create_mock_dataset():
    countries = ["Albania", "Austria", "France"]
    data = []
    for country in countries:
        for i in range(100):
            data.append(
                {
                    "country": country,
                    "category": "private",
                    "image_path": f"images/{country}/{i}.jpg",
                    "annotation_path": f"annotations/{country}/{i}.txt",
                }
            )

    return pd.DataFrame(data)


def test_split_sizes():
    df = create_mock_dataset()

    train, val, test = split_dataset(df)

    assert len(train) == 210
    assert len(val) == 45
    assert len(test) == 45


def test_no_image_overlap():
    df = create_mock_dataset()

    train, val, test = split_dataset(df)

    train_images = set(train["image_path"])
    val_images = set(val["image_path"])
    test_images = set(test["image_path"])

    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)


def test_all_images_preserved():
    df = create_mock_dataset()

    train, val, test = split_dataset(df)

    original_images = set(df["image_path"])

    split_images = (
        set(train["image_path"]) | set(val["image_path"]) | set(test["image_path"])
    )

    assert original_images == split_images


def test_country_distribution():
    df = create_mock_dataset()

    train, val, test = split_dataset(df)

    for country in df["country"].unique():
        assert country in train["country"].values
        assert country in val["country"].values
        assert country in test["country"].values


def test_reproducibility():
    df = create_mock_dataset()

    first = split_dataset(df)
    second = split_dataset(df)

    for first_df, second_df in zip(first, second):
        assert first_df["image_path"].tolist() == second_df["image_path"].tolist()
