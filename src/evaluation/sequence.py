import pandas as pd

CLASSES = list("abcdefghijklmnopqrstuvwxyz0123456789")


def get_ground_truth_sequences(annotations_df):
    sequences = {}
    for image_path, group in annotations_df.groupby("image_path"):
        group = group.sort_values("object_id")
        characters = [CLASSES[int(class_id)] for class_id in group["class_id"]]

        sequences[image_path] = "".join(characters)

    return sequences


def levenshtein_distance(reference, prediction):
    rows = len(reference) + 1
    cols = len(prediction) + 1

    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[-1][-1]


def calculate_recognition_metrics(
    ground_truths,
    predictions,
):
    total_plates = len(ground_truths)
    correct_plates = 0
    total_characters = 0
    total_errors = 0

    for image_path, reference in ground_truths.items():
        prediction = predictions.get(image_path, "")

        if prediction == reference:
            correct_plates += 1

        total_errors += levenshtein_distance(
            reference,
            prediction,
        )

        total_characters += len(reference)

    lprr = correct_plates / total_plates if total_plates else 0.0

    character_accuracy = (
        1 - total_errors / total_characters if total_characters else 0.0
    )

    return {
        "lprr_real": lprr,
        "character_accuracy": character_accuracy,
        "correct_plates": correct_plates,
        "total_plates": total_plates,
        "character_errors": total_errors,
        "total_characters": total_characters,
    }
