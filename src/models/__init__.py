"""Graph neural network models for CCC inference."""

from .ccc_gat import CCCGAT
from .gat_layer import AffinityGATLayer

__all__ = ["CCCGAT", "AffinityGATLayer"]