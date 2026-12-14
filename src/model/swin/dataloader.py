import torch
from torch.utils.data import DataLoader
from src.model.swin.dataset import LicensePlateDataset


def collate_fn(batch):
    return tuple(zip(*batch))


def build_dataloaders(
    data_dir="data/splits", batch_size=2, num_workers=2, dataset="cars"
):
    train_dataset = LicensePlateDataset(
        images_csv=f"{data_dir}/train_images_{dataset}.csv",
        annotations_csv=f"{data_dir}/train_annotations_{dataset}.csv",
    )

    val_dataset = LicensePlateDataset(
        images_csv=f"{data_dir}/validation_images_{dataset}.csv",
        annotations_csv=f"{data_dir}/validation_annotations_{dataset}.csv",
    )

    test_dataset = LicensePlateDataset(
        images_csv=f"{data_dir}/test_images_{dataset}.csv",
        annotations_csv=f"{data_dir}/test_annotations_{dataset}.csv",
    )

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader, test_loader
