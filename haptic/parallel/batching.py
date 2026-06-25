from __future__ import annotations

from typing import Any

import numpy as np
import torch


def merge_loader_batches(batches: list[Any]) -> Any:
    first = batches[0]

    if torch.is_tensor(first):
        return torch.cat(batches, dim=0)
    if isinstance(first, np.ndarray):
        return np.concatenate(batches, axis=0)
    if isinstance(first, dict):
        return {key: merge_loader_batches([batch[key] for batch in batches]) for key in first}
    if isinstance(first, list):
        if len(first) == 0:
            return []
        first_elem = first[0]
        if torch.is_tensor(first_elem):
            return [torch.cat([batch[i] for batch in batches], dim=0) for i in range(len(first))]
        if isinstance(first_elem, np.ndarray):
            return [np.concatenate([batch[i] for batch in batches], axis=0) for i in range(len(first))]
        if isinstance(first_elem, (list, tuple)) and len(first_elem) > 0 and isinstance(first_elem[0], str):
            return [tuple(item for batch in batches for item in batch[i]) for i in range(len(first))]
        if isinstance(first_elem, str):
            return [item for batch in batches for item in batch]
        return [merge_loader_batches([batch[i] for batch in batches]) for i in range(len(first))]
    if isinstance(first, tuple):
        if len(first) == 0:
            return tuple()
        if isinstance(first[0], str):
            return tuple(item for batch in batches for item in batch)
        return tuple(merge_loader_batches([batch[i] for batch in batches]) for i in range(len(first)))
    return batches


def slice_loader_batch(batch: Any, sample_idx: int) -> Any:
    if torch.is_tensor(batch):
        return batch[sample_idx : sample_idx + 1]
    if isinstance(batch, np.ndarray):
        return batch[sample_idx : sample_idx + 1]
    if isinstance(batch, dict):
        return {key: slice_loader_batch(value, sample_idx) for key, value in batch.items()}
    if isinstance(batch, list):
        if len(batch) == 0:
            return []
        first_elem = batch[0]
        if torch.is_tensor(first_elem):
            return [elem[sample_idx : sample_idx + 1] for elem in batch]
        if isinstance(first_elem, np.ndarray):
            return [elem[sample_idx : sample_idx + 1] for elem in batch]
        if isinstance(first_elem, (list, tuple)) and len(first_elem) > 0 and isinstance(first_elem[0], str):
            return [[elem[sample_idx]] for elem in batch]
        if isinstance(first_elem, str):
            return [batch[sample_idx]]
        return [slice_loader_batch(elem, sample_idx) for elem in batch]
    if isinstance(batch, tuple):
        if len(batch) > 0 and isinstance(batch[0], str):
            return (batch[sample_idx],)
        return tuple(slice_loader_batch(elem, sample_idx) for elem in batch)
    return batch


def slice_prediction(prediction: Any, sample_idx: int, total_samples: int, frames_per_clip: int) -> Any:
    if torch.is_tensor(prediction):
        if prediction.ndim == 0:
            return prediction
        if prediction.shape[0] == total_samples * frames_per_clip:
            start = sample_idx * frames_per_clip
            end = start + frames_per_clip
            return prediction[start:end]
        if prediction.shape[0] == total_samples:
            return prediction[sample_idx : sample_idx + 1]
        return prediction
    if isinstance(prediction, dict):
        return {
            key: slice_prediction(value, sample_idx, total_samples, frames_per_clip)
            for key, value in prediction.items()
        }
    return prediction


def extract_temporal_strings(batch_value: list[Any], sample_idx: int) -> list[str]:
    result = []
    for elem in batch_value:
        if isinstance(elem, (list, tuple)):
            result.append(str(elem[sample_idx]))
        else:
            result.append(str(elem))
    return result
