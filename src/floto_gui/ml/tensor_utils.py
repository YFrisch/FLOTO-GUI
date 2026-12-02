"""Tensor preparation shared by multimodal fusion strategies."""

import torch


def standardize(i):
    x = i.clone()
    valid_mask = ~torch.isnan(x).all(dim=tuple(range(1, len(x.shape))))
    if valid_mask.any():
        valid_values = x[valid_mask]
        mean_val = valid_values.mean()
        std_val = valid_values.std()
        x[valid_mask] = (valid_values - mean_val) / (std_val + 1e-8)
    return x
