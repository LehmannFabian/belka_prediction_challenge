import logging
import os
import random
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch

import pandas as pd
from src.datasets.general import ProteinName

SEED = 42

RandomState = Union[np.random.Generator, np.random.RandomState, int, None]


def set_seeds(seed: int = SEED):
    """
    Set seed for various random generators.

    RandomGenerators affected: ``HASHSEED``, ``random``, ``torch``, ``torch.cuda``,
    ``numpy.random``
    :param seed: Integer seed to set random generators to
    :raises ValueError: If the seed is not an integer
    """
    if not isinstance(seed, int):
        raise ValueError(f"Expect seed to be an integer, but got {type(seed)}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_library_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent

def walk_and_collect(base_path: str, extensions: Sequence[str]):
    if not isinstance(base_path, str) or not isinstance(extensions, Sequence):
        raise TypeError(
            f"Expected base_path of type str or extensions of type sequence of"
            f" strings, but got {type(base_path)} and {type(extensions)}."
        )
    return [
        os.path.join(path, name)
        for path, _, files in os.walk(base_path)
        for name in files
        if any(name.endswith(s) for s in extensions)
    ]


def pad_sequence(batch, batch_as_features: bool = False):
    # Make all tensor in a batch the same length by padding with zeros
    if batch_as_features:
        permute_tuple = (2, 1, 0)
    else:
        permute_tuple = (1, 0)
    batch = [item.permute(*permute_tuple) for item in batch]
    batch = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=0.0)
    if batch_as_features:
        permute_tuple = (0, 3, 2, 1)
    else:
        permute_tuple = (0, 2, 1)
    return batch.permute(*permute_tuple)


def collate_fn(batch):
    # A data tuple has the form:
    # waveform, label, (optional info)
    tensors, targets = [], []
    # Gather in lists, and encode labels as indices
    for waveform, label, *_ in batch:
        tensors += [waveform]
        targets += [label]
    # check if the waveform contains features
    # len(shape) == 2: waveform
    # len(shape) > 2: features
    batch_as_features = len(tensors[0].shape) > 2
    # Group the list of tensors into a batched tensor
    tensors = pad_sequence(tensors, batch_as_features=batch_as_features)
    targets = torch.Tensor(targets)
    return tensors, targets


def collate_segments(batch):
    # A data tuple with segments has the form:
    # waveforms, labels, (optional info)
    tensors, targets = None, None
    # Gather in lists, and encode labels as indices
    # As we have segments and labels as a return of __get_item__ we need to concatenate
    # instead of appending
    for waveforms, labels, *_ in batch:
        if tensors is not None and targets is not None:
            tensors = torch.cat([tensors, waveforms], dim=0)
            targets = torch.cat([targets, labels], dim=0)
        else:
            tensors = waveforms
            targets = labels
    # check if the waveform contains features
    # len(shape) == 2: waveform
    # len(shape) > 2: features
    batch_as_features = len(tensors[0].shape) > 2
    # Group the list of tensors into a batched tensor
    tensors = pad_sequence(tensors, batch_as_features=batch_as_features)
    targets = torch.Tensor(targets)
    return tensors, targets


def collate_tuples(batch):
    return torch.cat(batch, dim=0)


def initialise_logging_config():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s :: %(name)s :: %(levelname)s :: %(message)s",
    )


def set_requires_grad(model, val):
    for p in model.parameters():
        p.requires_grad = val


def create_dir_if_not_exists(folder_path):
    dataset_dir_temp_root_path = Path(folder_path)
    dataset_dir_temp_root_path.mkdir(parents=True, exist_ok=True)


def is_empty(obj):
    return_value = (obj is None) or (obj is np.nan) or (torch.is_tensor(obj) and obj.isnan())

    if torch.is_tensor(return_value):
        return return_value.item()
    return return_value


def get_evaluation_dataframe_from_datapoints_where_some_targets_have_null_values(
        predictions,
        targets,
        model
) -> pd.DataFrame:
    indexes_brd4 = [index for index, target in enumerate(targets[:, 0]) if
                    not is_empty(target)]
    indexes_hsa = [index for index, target in enumerate(targets[:, 1]) if
                   not is_empty(target)]
    indexes_seh = [index for index, target in enumerate(targets[:, 2]) if
                   not is_empty(target)]

    predictions_brd4 = predictions[indexes_brd4, 0].cpu()
    predictions_hsa = predictions[indexes_hsa, 1].cpu()
    predictions_seh = predictions[indexes_seh, 2].cpu()

    class_predictions_brd4 = model.get_class_predictions_from_model_outputs(predictions_brd4)
    class_predictions_hsa = model.get_class_predictions_from_model_outputs(predictions_hsa)
    class_predictions_seh = model.get_class_predictions_from_model_outputs(predictions_seh)

    targets_brd4 = targets[indexes_brd4, 0].cpu().numpy()
    targets_hsa = targets[indexes_hsa, 1].cpu().numpy()
    targets_seh = targets[indexes_seh, 2].cpu().numpy()

    return pd.DataFrame(data={
        'protein_name': [
            *[ProteinName.BRD4.value for _ in range(len(indexes_brd4))],
            *[ProteinName.HSA.value for _ in range(len(indexes_hsa))],
            *[ProteinName.sEH.value for _ in range(len(indexes_seh))],
        ],
        'binds': [
            *targets_brd4,
            *targets_hsa,
            *targets_seh
        ],
        'model_predictions': [
            *class_predictions_brd4.numpy(),
            *class_predictions_hsa.numpy(),
            *class_predictions_seh.numpy()
        ],
        'model_prediction_probabilities': [
            *predictions_brd4.numpy(),
            *predictions_hsa.numpy(),
            *predictions_seh.numpy()
        ]
    })
