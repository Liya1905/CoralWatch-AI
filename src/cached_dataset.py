# Реализация кешированного датасета

import cv2
import albumentations as A
from torch.utils.data import Dataset


def create_cached_transforms(config):
    """Создание аугментаций без повторного изменения разрешения."""
    aug = config["augmentation"]

    train_transform = A.Compose([
        A.HorizontalFlip(p=aug["horizontal_flip"]),
        A.Rotate(
            limit=aug["rotation_limit"],
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=config["ignore_index"],
            p=aug["rotation_probability"]),
        A.RandomBrightnessContrast(
            brightness_limit=aug["brightness_limit"],
            contrast_limit=aug["contrast_limit"],
            p=aug["brightness_contrast_probability"])],
        seed=config["seed"])

    return train_transform, None


class CachedCoralDataset(Dataset):
    """Датасет с предварительно обработанными изображениями и масками."""

    def __init__(self, images, masks, transform, processor):
        assert len(images) == len(masks)

        self.images = images
        self.masks = masks
        self.transform = transform
        self.processor = processor

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].copy()
        mask = self.masks[idx].copy()

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        encoded = self.processor(
            images=image, segmentation_maps=mask,
            return_tensors="pt")

        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "labels": encoded["labels"].squeeze(0)}
