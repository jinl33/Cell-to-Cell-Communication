"""Unified entry point for demo, training, and visualization workflows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from src.data.graph_builder import build_cell_graph
from src.models.ccc_gat import CCCGAT
from src.visualization.plot_attention import generate_attention_panel


def run_demo() -> None:
    torch.manual_seed(7)
    graph = build_cell_graph(torch.randn(8, 6),
                             [0, 1, 2, 3, 4, 5, 6, 7, 0, 2],
                             [1, 2, 3, 4, 5, 6, 7, 0, 4, 6],
                             [0.95, 0.7, 0.5, 0.8, 0.35, 0.9, 0.45, 0.6, 0.99, 0.92])
    model = CCCGAT(in_channels=6, hidden_channels=8, heads=3)
    with torch.no_grad():
        scores, attention = model(**graph)
    paths = model.top_communication_paths(graph["edge_index"], attention, top_k=3)
    figure = generate_attention_panel("assets/gat_attention_panel.png")
    print("CCC GAT demo complete")
    print(f"nodes={graph['x'].shape[0]} edges={graph['edge_index'].shape[1]} scores={tuple(scores.shape)}")
    print(f"top_paths={paths}")
    print(f"figure={figure}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Run a deterministic end-to-end graph smoke test")
    parser.add_argument("--train", action="store_true", help="Training entry point reserved for configured datasets")
    parser.add_argument("--visualize", action="store_true", help="Generate the attention panel")
    args = parser.parse_args()
    if args.demo:
        run_demo()
    elif args.visualize:
        print(f"Saved {generate_attention_panel('assets/gat_attention_panel.png')}")
    elif args.train:
        raise NotImplementedError("Training orchestration is dataset/config dependent; use the model API in src/models.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()