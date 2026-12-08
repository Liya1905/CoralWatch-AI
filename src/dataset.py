
"""Подготовка данных для семантической сегментации."""

import numpy as np
import torch
import cv2
import albumentations as A

from torch.utils.data import Dataset, DataLoader


def create_lut(class_mapping, ignore_index=255):
    """Создание таблицы преобразования классов."""
    lut = np.full(256, ignore_index, dtype=np.uint8)

    for old_id, new_id in class_mapping.items():
        lut[int(old_id)] = int(new_id)

    return lut


def remap_mask(mask, lut, valid_ids):
    """Преобразование исходной маски в экологические классы."""
    mask = np.asarray(mask)

    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Некорректный формат маски")

    unknown_ids = set(np.unique(mask)) - valid_ids

    if unknown_ids:
        raise ValueError(f"Неизвестные классы: {unknown_ids}")

    return lut[mask]


def create_transforms(config):
    """Создание обучающих и валидационных преобразований."""
    height = config["image_height"]
    width = config["image_width"]
    aug = config["augmentation"]
    ignore_index = config["ignore_index"]

    train_transform = A.Compose([
        A.Resize(height=height, width=width,
                 interpolation=cv2.INTER_LINEAR,
                 mask_interpolation=cv2.INTER_NEAREST),
        A.HorizontalFlip(p=aug["horizontal_flip"]),
        A.Rotate(limit=aug["rotation_limit"],
                 border_mode=cv2.BORDER_CONSTANT,
                 fill=0, fill_mask=ignore_index,
                 p=aug["rotation_probability"]),
        A.RandomBrightnessContrast(
            brightness_limit=aug["brightness_limit"],
            contrast_limit=aug["contrast_limit"],
            p=aug["brightness_contrast_probability"])],
        seed=config["seed"])

    val_transform = A.Compose([
        A.Resize(height=height, width=width,
                 interpolation=cv2.INTER_LINEAR,
                 mask_interpolation=cv2.INTER_NEAREST)])

    return train_transform, val_transform


class CoralDataset(Dataset):
    """Датасет подводных изображений и масок сегментации."""

    def __init__(self, data, transform, processor, class_mapping, ignore_index=255):
        self.data = data
        self.transform = transform
        self.processor = processor
        self.lut = create_lut(class_mapping, ignore_index)
        self.valid_ids = {int(key) for key in class_mapping}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        image = np.asarray(sample["image"].convert("RGB"))

        mask = remap_mask(
            np.asarray(sample["label"]), self.lut, self.valid_ids)

        transformed = self.transform(image=image, mask=mask)

        encoded = self.processor(
            images=transformed["image"],
            segmentation_maps=transformed["mask"],
            return_tensors="pt")

        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "labels": encoded["labels"].squeeze(0)}


def create_dataloaders(train_dataset, val_dataset, config, device):
    """Создание загрузчиков обучающей и валидационной выборок."""
    generator = torch.Generator().manual_seed(config["seed"])

    common = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": device.type == "cuda"}

    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **common)

    val_loader = DataLoader(
        val_dataset, shuffle=False, **common)

    return train_loader, val_loader
