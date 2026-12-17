import pandas as pd


def bounding_boxes(annotation_df, df):
    print("\n--- GENERAL STATISTICS ---")

    print(f"Images: {df['image_path'].nunique()}")
    print(f"Bounding boxes: {len(annotation_df)}")

    print("\n--- BBOX STATISTICS ---")

    print(annotation_df[["width", "height", "bbox_area", "aspect_ratio"]].describe())

    print("\n--- OBJECTS PER IMAGE ---")

    print(annotation_df.groupby("image_path").size().value_counts().sort_index())

    print("\n--- BBOXES PER COUNTRY ---")

    print(annotation_df["country"].value_counts())


def pipeline_analysis(annotation_df: pd.DataFrame, df: pd.DataFrame):
    print(df["country"].value_counts())

    # Distribución por categoría
    print(df["category"].value_counts())

    # Número de países
    print(df["country"].nunique())

    # Número de categorías
    print(df["category"].nunique())

    # Primeros registros
    print(df.head())
    bounding_boxes(annotation_df, df)
