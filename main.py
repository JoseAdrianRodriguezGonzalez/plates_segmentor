from src.analysis.dataframes import pipeline_analysis
from src.preprocessing.extract_annotation_metadata import annotation_pipeline
from src.preprocessing.extract_metadata import pipeline
from plotting.audit_visualize_bounding import inspect_multiple_annotations


def main():
    df = pipeline("./data/raw/cars/")
    # si quieres hacer un analisis de distribucion
    annotation_df = annotation_pipeline(df.to_dict("records"))

    pipeline_analysis(annotation_df, df)
    inspect_multiple_annotations(annotation_df)

    inspect_multiple_annotations(annotation_df)


if __name__ == "__main__":
    main()
