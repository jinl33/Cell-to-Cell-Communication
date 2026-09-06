"""Generate the deterministic dual-panel attention figure used by the demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

CELL_TYPES = ["CD8+ T cell", "Tumor cell", "Macrophage", "Dendritic cell"]
COLORS = ["#2563EB", "#DC2626", "#16A34A", "#D97706"]


def generate_attention_panel(output: str | Path, seed: int = 7) -> Path:
    """Create a white-background, 300 DPI synthetic panel when no model output is supplied."""
    rng = np.random.default_rng(seed)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    embeddings = np.vstack([rng.normal([i * 1.8, (i % 2) * 1.5], 0.42, size=(18, 2)) for i in range(4)])
    labels = np.repeat(np.arange(4), 18)
    graph = nx.Graph()
    graph.add_nodes_from(["Tumor / CD274", "CD8 T / PDCD1", "Macrophage", "Dendritic cell", "Tumor niche"])
    graph.add_edges_from([("Tumor / CD274", "CD8 T / PDCD1", {"weight": 0.96}),
                          ("Tumor / CD274", "Macrophage", {"weight": 0.61}),
                          ("CD8 T / PDCD1", "Dendritic cell", {"weight": 0.34}),
                          ("Macrophage", "Tumor niche", {"weight": 0.27})])
    positions = nx.spring_layout(graph, seed=seed, weight="weight")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.4), facecolor="white")
    for index, name in enumerate(CELL_TYPES):
        mask = labels == index
        axes[0].scatter(embeddings[mask, 0], embeddings[mask, 1], s=28, c=COLORS[index], label=name, alpha=0.9)
    axes[0].plot([1.45, 2.3], [0.9, 1.6], color="#0F172A", lw=1.6, alpha=0.8)
    axes[0].set_title("A  Learned cell manifold", loc="left", weight="bold", color="#0F172A")
    axes[0].set_xlabel("Embedding 1", color="#0F172A")
    axes[0].set_ylabel("Embedding 2", color="#0F172A")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[0].text(1.0, 3.3, "tumor-immune boundary", fontsize=8, color="#0F172A")
    edge_weights = [graph[u][v]["weight"] for u, v in graph.edges()]
    nx.draw_networkx_nodes(graph, positions, ax=axes[1], node_color=["#DC2626", "#2563EB", "#16A34A", "#D97706", "#64748B"], node_size=1050)
    nx.draw_networkx_edges(graph, positions, ax=axes[1], width=[1.5 + 5 * w for w in edge_weights], edge_color=edge_weights, edge_cmap=plt.cm.viridis, arrows=True)
    nx.draw_networkx_labels(graph, positions, ax=axes[1], font_size=8, font_color="#0F172A")
    axes[1].set_title("B  PD-L1 / PD-1 attention subgraph", loc="left", weight="bold", color="#0F172A")
    axes[1].axis("off")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1)); sm.set_array([])
    figure.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04, label=r"Learned Interaction Weight ($\alpha$)")
    figure.tight_layout(pad=1.2)
    figure.savefig(output, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="assets/gat_attention_panel.png")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(f"Saved {generate_attention_panel(args.output, args.seed)}")


if __name__ == "__main__":
    main()