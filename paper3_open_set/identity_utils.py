"""Stable sample/source identities and content hashes for Paper 3 evaluation."""

from __future__ import annotations

import hashlib
import os

import numpy as np


def waveform_sha256(value) -> str:
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode('ascii'))
    digest.update(str(array.shape).encode('ascii'))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dataset_identities(ds, test_seed: int, protocol: str) -> dict:
    mixture_ids, source_ids_1, source_ids_2 = [], [], []
    mixture_hashes, source_hashes_1, source_hashes_2 = [], [], []
    mod1, mod2, ood1, ood2, snr = [], [], [], [], []
    for index, sample in enumerate(ds.samples):
        mixture_id = f'ts{test_seed}:{protocol}:m{index:06d}'
        mixture_ids.append(mixture_id)
        source_ids_1.append(mixture_id + ':s1')
        source_ids_2.append(mixture_id + ':s2')
        mixture_hashes.append(waveform_sha256(sample['mixture']))
        source_hashes_1.append(waveform_sha256(sample['source1']))
        source_hashes_2.append(waveform_sha256(sample['source2']))
        mod1.append(sample['mod1_idx'])
        mod2.append(sample['mod2_idx'])
        ood1.append(sample['mod1_is_ood'])
        ood2.append(sample['mod2_is_ood'])
        snr.append(sample['snr'])
    out = {
        'mixture_id': np.asarray(mixture_ids),
        'source_id_1': np.asarray(source_ids_1),
        'source_id_2': np.asarray(source_ids_2),
        'mixture_sha256': np.asarray(mixture_hashes),
        'source_sha256_1': np.asarray(source_hashes_1),
        'source_sha256_2': np.asarray(source_hashes_2),
        'mod1': np.asarray(mod1, dtype=np.int64),
        'mod2': np.asarray(mod2, dtype=np.int64),
        'ood1': np.asarray(ood1, dtype=bool),
        'ood2': np.asarray(ood2, dtype=bool),
        'snr': np.asarray(snr, dtype=np.float64),
    }
    if len(np.unique(out['mixture_id'])) != len(ds):
        raise AssertionError('non-unique mixture IDs')
    if len(np.unique(np.concatenate([out['source_id_1'], out['source_id_2']]))) != 2 * len(ds):
        raise AssertionError('non-unique source IDs')
    return out


def raw_head_source_indices(pit_swap) -> tuple[np.ndarray, np.ndarray]:
    swap = np.asarray(pit_swap, dtype=bool)
    return np.where(swap, 2, 1), np.where(swap, 1, 2)


def ids_from_source_indices(identity: dict, source_indices) -> np.ndarray:
    indices = np.asarray(source_indices)
    return np.where(indices == 2, identity['source_id_2'], identity['source_id_1'])


def max_abs_diff(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError(f'shape mismatch: {a.shape} versus {b.shape}')
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def checkpoint_metadata(path) -> dict:
    return {
        'file': os.path.basename(path),
        'sha256': file_sha256(path),
        'bytes': os.path.getsize(path),
    }
