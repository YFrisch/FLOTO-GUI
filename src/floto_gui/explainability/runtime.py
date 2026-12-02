"""Construction of datasets and models for offline explainability commands."""

import sys
from typing import NamedTuple

import torch

from floto_gui.config import load_config
from floto_gui.device import handle_cuda_out_of_memory, select_application_device
from floto_gui.services.load_model import ModelLoader


class ExplainabilityRuntime(NamedTuple):
    """Resources shared by explainability and evaluation commands."""

    model: object
    demographics: object
    dataset: object
    dataset_path: object
    device: torch.device
    config: dict
    test_dataset: object
    training_dataset: object
    training_demographics: object
    test_demographics: object


def prepare_environment(
    config_path, *, use_application_device: bool = True
) -> ExplainabilityRuntime:
    """Loads config, dataset, and model, preparing the environment.

    Reads the config file, dataset, feature/preprocessing definitions, and
    the trained model checkpoint.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        tuple: (model, df, ds, dataset_path, device, config) where ``model``
        is the loaded and evaluated model, ``df`` is the demographics
        DataFrame, ``ds`` is the dataset object, ``dataset_path`` is the
        dataset's base path, ``device`` is the torch device, and ``config``
        is the parsed configuration dict.
    """
    config = load_config(config_path)
    loader = ModelLoader(config=config, prepare_evaluation_splits=True)
    device = (
        select_application_device(config)
        if use_application_device
        else torch.device("cpu")
    )
    print(f"FLOTO compute device: {device}", file=sys.stderr, flush=True)
    with handle_cuda_out_of_memory(device, "loading the FLOTO model"):
        model = loader.load_model().eval().to(device)

    return ExplainabilityRuntime(
        model,
        loader.demographics,
        loader.dataset,
        loader.dataset_path,
        device,
        config,
        loader.test_dataset,
        loader.training_dataset,
        loader.training_demographics,
        loader.test_demographics,
    )
