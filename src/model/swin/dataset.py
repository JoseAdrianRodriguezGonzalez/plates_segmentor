import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class LicensePlateDataset(Dataset):
    def __init__(self, images_csv, annotations_csv, transforms=None):
        self.images_df = pd.read_csv(images_csv)
        self.annotations_df = pd.read_csv(annotations_csv)

        self.transforms = transforms

        # Agrupar anotaciones por imagen
        self.annotations = {
            image_path: group
            for image_path, group in self.annotations_df.groupby("image_path")
        }

        # Verificar que todas las imágenes tengan su archivo
        missing_images = [
            path
            for path in self.images_df["image_path"]
            if not Image.open(path).verify() is None
        ]
        if missing_images:
            raise FileNotFoundError(f"Missing images : {missing_images[:5]}")
        self.image_paths = self.images_df["image_path"].tolist()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]

        # Cargar imagen
        image = Image.open(image_path).convert("RGB")
        img_width, img_height = image.size

        image = to_tensor(image)

        # Recuperar anotaciones de la imagen
        annotations = self.annotations.get(image_path, pd.DataFrame())

        boxes = []
        labels = []

        for _, annotation in annotations.iterrows():
            x_center = annotation["x_center"] * img_width
            y_center = annotation["y_center"] * img_height

            width = annotation["width"] * img_width
            height = annotation["height"] * img_height

            x_min = x_center - width / 2
            y_min = y_center - height / 2
            x_max = x_center + width / 2
            y_max = y_center + height / 2

            boxes.append([x_min, y_min, x_max, y_max])

            # 0 está reservado para background
            labels.append(int(annotation["class_id"]) + 1)

        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)

        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index]),
            "area": ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target
