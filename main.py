from plotting.audit_visualize_bounding import inspect_multiple_annotations
from src.analysis.dataframes import pipeline_analysis
from src.preprocessing.extract_annotation_metadata import annotation_pipeline
from src.preprocessing.extract_metadata import pipeline
from splitting.train_test import split_dataset
from splitting.save_splits import save_splits
from src.model.swin.dataloader import build_dataloaders


def auditage_process(df, annotation_df):
    # si quieres hacer un analisis de distribucion

    pipeline_analysis(annotation_df, df)
    inspect_multiple_annotations(annotation_df)
    inspect_multiple_annotations(annotation_df)


def main():
    df = pipeline("./data/raw/cars/")
    annotation_df = annotation_pipeline(df.to_dict("records"))
    # auditage_process(df, annotation_df)
    train_df, val_df, test_df = split_dataset(df)
    save_splits(train_df, val_df, test_df, annotation_df)
    train_loader, val_loader, test_loader = build_dataloaders()

    images, targets = next(iter(train_loader))

    print("Batch size:", len(images))

    for i, (image, target) in enumerate(zip(images, targets)):
        print(f"\nImage {i}")
        print("Shape:", image.shape)
        print("Bounding boxes:", target["boxes"].shape)
        print("Labels:", target["labels"])


if __name__ == "__main__":
    main()
