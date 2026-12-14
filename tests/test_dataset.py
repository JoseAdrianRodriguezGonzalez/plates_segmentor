import torch

from model.swin.dataset import LicensePlateDataset


def test_dataset_sample():

    dataset = LicensePlateDataset(
        images_csv="data/splits/train_images.csv",
        annotations_csv="data/splits/train_annotations.csv",
    )

    image, target = dataset[0]

    assert isinstance(image, torch.Tensor)
    assert image.ndim == 3
    assert image.shape[0] == 3
    assert image.dtype == torch.float32

    assert isinstance(target, dict)

    assert target["boxes"].ndim == 2
    assert target["boxes"].shape[1] == 4
    assert target["boxes"].dtype == torch.float32

    assert target["labels"].dtype == torch.int64

    assert len(target["boxes"]) == len(target["labels"])

    assert torch.all(target["boxes"][:, 2] > target["boxes"][:, 0])
    assert torch.all(target["boxes"][:, 3] > target["boxes"][:, 1])

    assert torch.all(target["labels"] == 1)
