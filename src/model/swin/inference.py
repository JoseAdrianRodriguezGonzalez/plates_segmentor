import os
from dataclasses import replace
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_tensor
from src.model.swin.config import CONFIG
from src.model.swin.detector import LicensePlateDetector

CLASSES = list("abcdefghijklmnopqrstuvwxyz0123456789")


def get_project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError("El checkpoint no contiene un state_dict válido.")
    state_dict = {}
    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        state_dict[key] = value
    return state_dict


def load_checkpoint(model, checkpoint_path, device):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"No se encontró el checkpoint: {checkpoint_path}")
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # Compatibilidad con versiones anteriores de PyTorch.
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )
    state_dict = extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    print(f"Weights loaded: {checkpoint_path}")


def load_models(
    cars_checkpoint=None,
    lps_checkpoint=None,
    device=None,
):
    root = get_project_root()

    if cars_checkpoint is None:
        cars_checkpoint = os.path.join(
            root,
            "checkpoints",
            "swin_faster_rcnn",
            "best_cars.pth",
        )

    if lps_checkpoint is None:
        lps_checkpoint = os.path.join(
            root,
            "checkpoints",
            "swin_faster_rcnn",
            "best_lps.pth",
        )

    if device is None:
        device = CONFIG.device

    device = torch.device(device)
    cars_config = replace(
        CONFIG,
        num_classes=2,
        pretrained=False,
    )
    lps_config = replace(
        CONFIG,
        num_classes=37,
        pretrained=False,
    )
    print("Building Cars detector...")
    cars_model = LicensePlateDetector(cars_config)
    print("Building LPS detector...")
    lps_model = LicensePlateDetector(lps_config)
    print("Loading Cars weights...")
    load_checkpoint(cars_model, cars_checkpoint, device)
    print("Loading LPS weights...")
    load_checkpoint(lps_model, lps_checkpoint, device)
    return cars_model, lps_model, device


def load_image(image_path):
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"No se encontró la imagen: {image_path}")

    image = Image.open(image_path)
    return image.convert("RGB")


def image_to_tensor(image, device):
    return to_tensor(image).to(device)


def detect_plates(
    image,
    cars_model,
    device,
    score_threshold=0.5,
):
    image_tensor = image_to_tensor(image, device)

    with torch.inference_mode():
        predictions = cars_model([image_tensor])[0]

    boxes = predictions["boxes"].detach().cpu()
    scores = predictions["scores"].detach().cpu()

    results = []

    width, height = image.size

    for box, score in zip(boxes, scores):
        score_value = float(score)

        if score_value < score_threshold:
            continue

        x1, y1, x2, y2 = box.tolist()

        # Limitar las coordenadas a las dimensiones originales.
        x1 = max(0, min(int(x1), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        x2 = max(0, min(int(x2), width))
        y2 = max(0, min(int(y2), height))

        if x2 <= x1 or y2 <= y1:
            continue

        crop = image.crop((x1, y1, x2, y2))

        results.append(
            {
                "box": (x1, y1, x2, y2),
                "score": score_value,
                "crop": crop,
            }
        )

    return results


def order_characters(characters):
    if not characters:
        return []

    if len(characters) == 1:
        return characters

    centers = []

    for character in characters:
        x1, y1, x2, y2 = character["box"]

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        char_height = y2 - y1

        centers.append(
            {
                "character": character,
                "center_x": center_x,
                "center_y": center_y,
                "height": char_height,
            }
        )

    centers.sort(key=lambda item: item["center_y"])

    heights = sorted(item["height"] for item in centers)
    median_height = heights[len(heights) // 2]

    largest_gap = 0
    split_index = None

    for index in range(len(centers) - 1):
        gap = centers[index + 1]["center_y"] - centers[index]["center_y"]

        if gap > largest_gap:
            largest_gap = gap
            split_index = index

    if split_index is None or largest_gap < median_height * 0.6:
        return [
            item["character"]
            for item in sorted(
                centers,
                key=lambda item: item["center_x"],
            )
        ]

    first_row = centers[: split_index + 1]
    second_row = centers[split_index + 1 :]

    first_row.sort(key=lambda item: item["center_x"])
    second_row.sort(key=lambda item: item["center_x"])

    return [item["character"] for item in first_row + second_row]


def recognize_characters(
    plate_crop,
    lps_model,
    device,
    score_threshold=0.5,
):
    image_tensor = image_to_tensor(plate_crop, device)

    with torch.inference_mode():
        predictions = lps_model([image_tensor])[0]

    boxes = predictions["boxes"].detach().cpu()
    labels = predictions["labels"].detach().cpu()
    scores = predictions["scores"].detach().cpu()

    characters = []

    for box, label, score in zip(boxes, labels, scores):
        score_value = float(score)
        label_value = int(label)

        if score_value < score_threshold:
            continue

        if label_value < 1 or label_value > len(CLASSES):
            continue

        x1, y1, x2, y2 = box.tolist()

        character = CLASSES[label_value - 1]

        characters.append(
            {
                "character": character,
                "box": (x1, y1, x2, y2),
                "score": score_value,
            }
        )

    return order_characters(characters)


def predict_image(
    image_path,
    cars_model,
    lps_model,
    device,
    cars_threshold=0.5,
    lps_threshold=0.5,
):
    image = load_image(image_path)

    plates = detect_plates(
        image=image,
        cars_model=cars_model,
        device=device,
        score_threshold=cars_threshold,
    )

    predictions = []

    for plate_index, plate in enumerate(plates):
        characters = recognize_characters(
            plate_crop=plate["crop"],
            lps_model=lps_model,
            device=device,
            score_threshold=lps_threshold,
        )

        text = "".join(character["character"] for character in characters)

        predictions.append(
            {
                "plate_index": plate_index,
                "box": plate["box"],
                "score": plate["score"],
                "text": text,
                "characters": characters,
            }
        )

    return image, predictions


def draw_predictions(image, predictions):
    output = image.copy()
    draw = ImageDraw.Draw(output)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for prediction in predictions:
        x1, y1, x2, y2 = prediction["box"]

        plate_text = prediction["text"]

        # Caja de la matrícula.
        draw.rectangle(
            (x1, y1, x2, y2),
            outline="lime",
            width=3,
        )

        label_text = (
            f"{plate_text} ({prediction['score']:.2f})"
            if plate_text
            else f"Plate ({prediction['score']:.2f})"
        )

        text_bbox = draw.textbbox(
            (x1, max(0, y1 - 22)),
            label_text,
            font=font,
        )

        draw.rectangle(
            text_bbox,
            fill="lime",
        )

        draw.text(
            (x1, max(0, y1 - 22)),
            label_text,
            fill="black",
            font=font,
        )

        for character in prediction["characters"]:
            cx1, cy1, cx2, cy2 = character["box"]
            cx1 += x1
            cx2 += x1
            cy1 += y1
            cy2 += y1
            draw.rectangle(
                (cx1, cy1, cx2, cy2),
                outline="red",
                width=2,
            )

    return output
