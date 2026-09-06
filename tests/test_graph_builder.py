import pytest
import torch

from src.data.graph_builder import build_cell_graph


def test_graph_builder_validates_edge_lengths():
    with pytest.raises(ValueError):
        build_cell_graph(torch.ones(3, 2), [0, 1], [1, 2], [0.8])