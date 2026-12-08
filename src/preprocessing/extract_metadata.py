import os
import pandas as pd


def extract_folders(root="data/raw/cars", subfolder="annotations"):
    PATH_DIR = os.path.join(root, subfolder)
    countries_list = sorted(os.listdir(PATH_DIR))
    complete_path = [os.path.join(PATH_DIR, country) for country in countries_list]
    return complete_path


def extract_subfolders(paths):
    subfolders = {
        os.path.basename(country): [
            os.path.join(country, folder)
            for folder in sorted(os.listdir(country))
            if os.path.isdir(os.path.join(country, folder))
        ]
        or [country]
        for country in paths
    }

    return subfolders


def extract_files(paths):
    files = {
        key: {
            os.path.basename(folder): [
                os.path.join(folder, file)
                for file in sorted(os.listdir(folder))
                if os.path.isfile(os.path.join(folder, file))
            ]
            for folder in values
        }
        for key, values in paths.items()
    }

    return files


def normalize_filename(path):
    filename = os.path.splitext(os.path.basename(path))[0]

    if filename.startswith("fr_"):
        filename = filename.removeprefix("fr_")

    return filename


def match_files(annotations, images):
    metadata = []
    unmatched_annotations = []
    unmatched_images = []
    for country, categories in images.items():
        for category, image_paths in categories.items():
            annotation_paths = annotations.get(country, {}).get(category, [])
            annotation_index = {
                normalize_filename(path): path for path in annotation_paths
            }
            for image_path in image_paths:
                filename = normalize_filename(image_path)
                annotation_path = annotation_index.get(filename)
                if annotation_path is None:
                    unmatched_images.append(image_path)
                    continue
                metadata.append(
                    {
                        "country": country,
                        "category": None if category == country else category,
                        "image_path": image_path,
                        "annotation_path": annotation_path,
                    }
                )
            image_names = {
                os.path.splitext(os.path.basename(path))[0] for path in image_paths
            }

            for annotation_path in annotation_paths:
                filename = normalize_filename(annotation_path)

                if filename not in image_names:
                    unmatched_annotations.append(annotation_path)
    return metadata, unmatched_images, unmatched_annotations


def save_metadata(metadata, output_path="data/metadata/metadata.csv"):
    df = pd.DataFrame(metadata)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Metadata saved: {output_path}")
    print(f"Total records: {len(df)}")

    return df


def pipeline(root):
    annotations_path = extract_files(
        extract_subfolders(extract_folders(root, "annotations"))
    )

    images_path = extract_files(extract_subfolders(extract_folders(root, "images")))
    metadata, unmatched_images, unmatched_annotations = match_files(
        annotations_path, images_path
    )

    print(f"Matched pairs: {len(metadata)}")
    print(f"Unmatched images: {len(unmatched_images)}")
    print(f"Unmatched annotations: {len(unmatched_annotations)}")
    df = save_metadata(metadata)
    return df
