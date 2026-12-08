
"""Настройка модели семантической сегментации."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import AdamW
from transformers import SegformerForSemanticSegmentation
from transformers import SegformerImageProcessor
from transformers import get_cosine_schedule_with_warmup


def create_model(config, id2label, device):
    """Адаптация предобученной SegFormer к целевым классам."""
    label2id = {name: idx for idx, name in id2label.items()}

    model = SegformerForSemanticSegmentation.from_pretrained(
        config["model_id"],
        num_labels=config["num_classes"],
        id2label=id2label,
        label2id=label2id,
        semantic_loss_ignore_index=config["ignore_index"],
        ignore_mismatched_sizes=True)

    return model.to(device)


def create_processor(config):
    """Создание процессора изображений."""
    return SegformerImageProcessor.from_pretrained(
        config["model_id"], do_resize=False, do_reduce_labels=False)


def freeze_encoder(model):
    """Заморозка параметров энкодера."""
    for param in model.segformer.parameters():
        param.requires_grad = False

    for param in model.decode_head.parameters():
        param.requires_grad = True


def unfreeze_encoder(model):
    """Разморозка всех параметров модели."""
    for param in model.parameters():
        param.requires_grad = True


def set_training_mode(model, stage):
    """Настройка режима обучения для текущего этапа."""
    model.train()

    if stage == 1:
        model.segformer.eval()


def create_optimizer(model, config, stage):
    """Создание оптимизатора для выбранного этапа."""
    if stage == 1:
        freeze_encoder(model)

        return AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config["stage1_lr"], weight_decay=config["weight_decay"])

    if stage == 2:
        unfreeze_encoder(model)

        groups = [
            {"params": model.segformer.parameters(), "lr": config["encoder_lr"]},
            {"params": model.decode_head.parameters(), "lr": config["decoder_lr"]}]

        return AdamW(groups, weight_decay=config["weight_decay"])

    raise ValueError("Неизвестный этап обучения")


def create_scheduler(optimizer, config, stage):
    """Создание косинусного планировщика с прогревом."""
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config[f"stage{stage}_warmup"],
        num_training_steps=config[f"stage{stage}_steps"])


def create_criterion(weights_config, num_classes, ignore_index, device):
    """Создание взвешенной функции потерь."""
    weights = [weights_config["weights"][str(i)] for i in range(num_classes)]

    weights = torch.tensor(weights, dtype=torch.float32, device=device)

    return nn.CrossEntropyLoss(weight=weights, ignore_index=ignore_index)


def compute_loss(logits, labels, criterion):
    """Вычисление функции потерь после восстановления разрешения."""
    logits = F.interpolate(
        logits.float(), size=labels.shape[-2:],
        mode="bilinear", align_corners=False)

    return criterion(logits, labels)


def predict_masks(logits, size):
    """Преобразование логитов в маски предсказаний."""
    logits = F.interpolate(
        logits.float(), size=size,
        mode="bilinear", align_corners=False)

    return logits.argmax(dim=1)


def count_parameters(model):
    """Подсчёт параметров модели."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {"total": total, "trainable": trainable, "frozen": total - trainable}
