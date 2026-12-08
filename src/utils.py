
"""Вспомогательные функции проекта CoralWatch AI."""

import json
import random

import numpy as np
import torch


def load_config(path):
    """Загрузка конфигурации из JSON."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_config(config, path):
    """Сохранение конфигурации в JSON."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=4)


def set_seed(seed=42):
    """Настройка случайных состояний."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Определение доступного вычислительного устройства."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def supports_bf16(device):
    """Проверка поддержки смешанной точности BF16."""
    return device.type == "cuda" and torch.cuda.is_bf16_supported()
