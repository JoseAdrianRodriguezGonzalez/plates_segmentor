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


def extract_group_id(country, category, image_path):
    filename = normalize_filename(image_path)
    category = category if category is not None else country

    return f"{country}_{category}_{filename}"


def normalize_filename(path):
    filename = os.path.splitext(os.path.basename(path))[0]

    if filename.startswith("fr_"):
        filename = filename.removeprefix("fr_")
    return filename


def can_normalize_filename(name_a, name_b):
    if name_a == name_b:
        return True

    if len(name_a) > len(name_b):
        longer, shorter = name_a, name_b
    else:
        longer, shorter = name_b, name_a

    difference = len(longer) - len(shorter)

    if difference == 0:
        return False

    for start in range(len(longer) - difference + 1):
        candidate = longer[:start] + longer[start + difference :]

        if candidate == shorter:
            return True

    return False


def edge_case_normalize_filename(annotations, images):
    unmatched_annotations = annotations.copy()
    unmatched_images = images.copy()

    matched_pairs = []

    annotation_names = {
        path: os.path.splitext(os.path.basename(path))[0]
        for path in unmatched_annotations
    }

    image_names = {
        path: os.path.splitext(os.path.basename(path))[0] for path in unmatched_images
    }

    for annotation_path in annotations:
        if annotation_path not in unmatched_annotations:
            continue

        annotation_name = annotation_names[annotation_path]

        candidates = [
            image_path
            for image_path in unmatched_images
            if can_normalize_filename(annotation_name, image_names[image_path])
        ]

        if len(candidates) != 1:
            continue

        image_path = candidates[0]

        reverse_candidates = [
            path
            for path in unmatched_annotations
            if can_normalize_filename(annotation_names[path], image_names[image_path])
        ]

        if len(reverse_candidates) != 1:
            continue

        matched_pairs.append((annotation_path, image_path))

        unmatched_annotations.remove(annotation_path)
        unmatched_images.remove(image_path)

    return matched_pairs, unmatched_annotations, unmatched_images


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

            matched_annotations = set()
            matched_images = set()
            for image_path in image_paths:
                filename = normalize_filename(image_path)
                annotation_path = annotation_index.get(filename)
                if annotation_path is None:
                    continue
                metadata.append(
                    {
                        "country": country,
                        "category": None if category == country else category,
                        "image_path": image_path,
                        "annotation_path": annotation_path,
                        "group_id": extract_group_id(
                            country,
                            None if category == country else category,
                            image_path,
                        ),
                    }
                )
                matched_annotations.add(annotation_path)
                matched_images.add(image_path)
            remaining_annotations = [
                path for path in annotation_paths if path not in matched_annotations
            ]

            remaining_images = [
                path for path in image_paths if path not in matched_images
            ]
            edge_pairs, remaining_annotations, remaining_images = (
                edge_case_normalize_filename(remaining_annotations, remaining_images)
            )
            for annotation_path, image_path in edge_pairs:
                metadata.append(
                    {
                        "country": country,
                        "category": None if category == country else category,
                        "image_path": image_path,
                        "annotation_path": annotation_path,
                        "group_id": extract_group_id(
                            country,
                            None if category == country else category,
                            image_path,
                        ),
                    }
                )

            unmatched_annotations.extend(remaining_annotations)
            unmatched_images.extend(remaining_images)

    return metadata, unmatched_images, unmatched_annotations


def save_metadata(metadata, output_path="data/metadata/metadata.csv"):
    df = pd.DataFrame(metadata)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Metadata saved: {output_path}")
    print(f"Total records: {len(df)}")

    return df


def pipeline(root, dataset):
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
    for image, anotation in zip(unmatched_images, unmatched_annotations):
        print(f"Image:{image}")
        print(f"anotation:{anotation}")
    df = save_metadata(metadata, output_path=f"data/metadata/metadata_{dataset}.csv")
    return df
