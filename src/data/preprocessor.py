"""AnnData and ligand-receptor preprocessing helpers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd


def load_anndata(path: str | Path):
    """Load an AnnData object through Scanpy without importing it for table-only use."""
    try:
        import scanpy as sc
    except ImportError as error:
        raise ImportError("load_anndata requires scanpy; install the project requirements first") from error
    return sc.read_h5ad(path)


def load_ligand_receptor_table(path: str | Path) -> pd.DataFrame:
    """Load CellPhoneDB interactions with stable, explicit column names."""
    table = pd.read_csv(path)
    required = {"partner_a", "partner_b"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Interaction table is missing columns: {sorted(missing)}")
    return table.copy()


def normalize_expression(expression: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Library-size normalize and log1p-transform a dense expression matrix."""
    values = np.asarray(expression, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("expression must be a two-dimensional matrix")
    totals = values.sum(axis=1, keepdims=True)
    scaled = np.divide(values, np.maximum(totals, 1e-12)) * target_sum
    return np.log1p(scaled)


def map_ligand_receptors(
    gene_names: Iterable[str], interaction_table: pd.DataFrame
) -> dict[str, list[str]]:
    """Return expressed ligand/receptor names represented in an interaction table."""
    available = set(gene_names)
    mapping: dict[str, list[str]] = {}
    for column in ("partner_a", "partner_b"):
        mapping[column] = sorted(
            {str(value) for value in interaction_table[column].dropna() if str(value) in available}
        )
    return mapping