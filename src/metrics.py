"""Метрики качества семантической сегментации."""

import numpy as np
import pandas as pd
import torch


def compute_confusion_matrix(target, prediction, num_classes,
                             ignore_index=255):
    """Расчёт матрицы ошибок на CPU."""
    if target.shape != prediction.shape:
        raise ValueError("Размеры эталона и предсказания не совпадают")
    if num_classes <= 0:
        raise ValueError("Количество классов должно быть положительным")

    valid = target != ignore_index

    target = target[valid].astype(np.int64)
    prediction = prediction[valid].astype(np.int64)

    invalid = ((target < 0) | (target >= num_classes) |
               (prediction < 0) | (prediction >= num_classes))
    if invalid.any():
        raise ValueError("Обнаружены недопустимые идентификаторы классов")

    indices = num_classes * target + prediction

    matrix = np.bincount(indices, minlength=num_classes**2)

    return matrix.reshape(num_classes, num_classes)


@torch.no_grad()
def compute_confusion_matrix_gpu(target, prediction, num_classes,
                                 ignore_index=255):
    """Расчёт матрицы ошибок средствами PyTorch."""
    if target.shape != prediction.shape:
        raise ValueError("Размеры эталона и предсказания не совпадают")
    if num_classes <= 0:
        raise ValueError("Количество классов должно быть положительным")

    valid = target != ignore_index

    target = target[valid].long()
    prediction = prediction[valid].long()

    invalid = ((target < 0) | (target >= num_classes) |
               (prediction < 0) | (prediction >= num_classes))
    if invalid.any():
        raise ValueError("Обнаружены недопустимые идентификаторы классов")

    indices = num_classes * target + prediction

    matrix = torch.bincount(indices, minlength=num_classes**2)

    return matrix.reshape(num_classes, num_classes)


def safe_divide(numerator, denominator):
    """Деление с обработкой отсутствующих классов."""
    return np.divide(
        numerator, denominator,
        out=np.full(numerator.shape, np.nan, dtype=np.float64),
        where=denominator > 0)


def calculate_metrics(matrix, id2label):
    """Расчёт общих и поклассовых метрик."""
    num_classes = len(id2label)

    tp = np.diag(matrix).astype(np.float64)
    true_pixels = matrix.sum(axis=1)
    predicted_pixels = matrix.sum(axis=0)

    fp = predicted_pixels - tp
    fn = true_pixels - tp

    metrics_df = pd.DataFrame({
        "class_id": range(num_classes),
        "class_name": [id2label[i] for i in range(num_classes)],
        "true_pixels": true_pixels,
        "predicted_pixels": predicted_pixels,
        "iou": safe_divide(tp, tp + fp + fn),
        "dice": safe_divide(2 * tp, 2 * tp + fp + fn),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn)})

    coral_metrics = metrics_df[metrics_df["class_id"].isin(range(5))]

    summary = {
        "pixel_accuracy": (float(tp.sum() / matrix.sum())
                           if matrix.sum() else np.nan),
        "miou": float(metrics_df["iou"].mean()),
        "mean_dice": float(metrics_df["dice"].mean()),
        "mean_precision": float(metrics_df["precision"].mean()),
        "mean_recall": float(metrics_df["recall"].mean()),
        "coral_health_miou": float(coral_metrics["iou"].mean()),
        "coral_health_dice": float(coral_metrics["dice"].mean())}

    return metrics_df, summary
