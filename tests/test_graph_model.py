import torch

from src.models.gat_layer import AffinityGATLayer


def test_attention_is_normalized_per_target_and_exported():
    layer = AffinityGATLayer(3, 2, heads=2)
    x = torch.randn(4, 3)
    edge_index = torch.tensor([[0, 2, 1], [1, 1, 3]])
    affinity = torch.tensor([0.5, 0.9, 0.8])
    output, alpha = layer(x, edge_index, affinity, return_attention=True)
    assert output.shape == (4, 4)
    assert torch.allclose(alpha[edge_index[1] == 1].sum(dim=0), torch.ones(2))
    assert torch.equal(alpha, layer.export_attention())