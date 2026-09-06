"""Metrics used for reproducible CCC benchmarking."""

from __future__ import annotations

import numpy as np


def hit_at_k(scores: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    scores = np.asarray(scores)
    labels = np.asarray(labels).astype(bool)
    if scores.shape != labels.shape or scores.ndim != 1:
        raise ValueError("scores and labels must be one-dimensional and equally sized")
    if not labels.any():
        return 0.0
    return float(labels[np.argsort(scores)[::-1][:k]].any())


def attention_entropy(attention: np.ndarray, edge_targets: np.ndarray) -> float:
    """Mean incoming-neighborhood entropy for an ``[edges, heads]`` matrix."""
    values = np.asarray(attention, dtype=float)
    targets = np.asarray(edge_targets)
    entropies = []
    for target in np.unique(targets):
        block = values[targets == target]
        if len(block) > 1:
            probabilities = np.clip(block / block.sum(axis=0, keepdims=True), 1e-12, 1.0)
            entropies.append(float(-(probabilities * np.log(probabilities)).sum(axis=0).mean()))
    return float(np.mean(entropies)) if entropies else 0.0