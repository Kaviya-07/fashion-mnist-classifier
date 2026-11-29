import random
import numpy as np
import torch

from src.config import RANDOM_SEED


def set_seed(seed=RANDOM_SEED):
    """
    Set random seeds for reproducible results.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    """
    Count the total trainable parameters in a model.
    """

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def get_device_name():
    """
    Return the available training device name.
    """

    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)

    return "CPU"
