from typing import Sequence

import torch


def average(data: Sequence[torch.Tensor]) -> torch.Tensor:
    return sum(data, start=torch.tensor(0.0)) / len(data)


def variance(data: Sequence[torch.Tensor]) -> torch.Tensor:
    mean = average(data)
    return sum((x - mean).pow(2) for x in data) / (len(data) - 1)