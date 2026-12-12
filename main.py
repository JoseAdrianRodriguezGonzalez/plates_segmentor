from model.swin.evaluate import evaluate_test
from plotting.audit_visualize_bounding import inspect_multiple_annotations
from src.analysis.dataframes import pipeline_analysis
from src.preprocessing.extract_annotation_metadata import annotation_pipeline
from src.preprocessing.extract_metadata import pipeline
from splitting.train_test import split_dataset
from splitting.save_splits import save_splits
from src.model.swin.dataloader import build_dataloaders
from src.model.swin.train import train


def auditage_process(df, annotation_df):
    # si quieres hacer un analisis de distribucion

    pipeline_analysis(annotation_df, df)
    inspect_multiple_annotations(annotation_df)


def prepare_data(dataset: str):

    df = pipeline(f"./data/raw/{dataset}/", dataset)
    annotation_df = annotation_pipeline(df.to_dict("records"), dataset)

    train_df, val_df, test_df = split_dataset(df)
    save_splits(train_df, val_df, test_df, annotation_df, dataset)


def swin_plates():

    prepare_data("cars")
    train("cars")
    evaluate_test("cars")


def charachters_swin():
    prepare_data("lps")
    train("lps")
    evaluate_test("lps")


def main():
    # auditage_process(df, annotation_df)
    # swin_plates()
    charachters_swin()


if __name__ == "__main__":
    main()
