import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from config import DatasetConfig


@dataclass(frozen=True)
class ExperimentData:
    class_names: list[str]
    labels: torch.Tensor
    test_ids: torch.Tensor
    edge_index: torch.Tensor


def load_dataset(root: Path, name: str, config: DatasetConfig) -> ExperimentData:
    dataset_dir = root / config.directory
    class_names = pd.read_csv(dataset_dir / "categories.csv").iloc[:, 0].astype(str).tolist()

    if config.graph_name is not None:
        import dgl

        graph = dgl.load_graphs(str(dataset_dir / f"{config.graph_name}.pt"))[0][0]
        labels = torch.as_tensor(graph.ndata["label"], dtype=torch.long)
        return ExperimentData(
            class_names=class_names,
            labels=labels,
            test_ids=torch.arange(labels.numel()),
            edge_index=torch.stack(graph.edges()).long(),
        )

    graph = torch.load(dataset_dir / "processed_data.pt", weights_only=False)
    test_ids = torch.where(graph.test_mask)[0] if name == "WikiCS" else graph.test_id
    return ExperimentData(
        class_names=class_names,
        labels=torch.as_tensor(graph.y, dtype=torch.long),
        test_ids=torch.as_tensor(test_ids, dtype=torch.long),
        edge_index=torch.as_tensor(graph.edge_index, dtype=torch.long),
    )


def load_embeddings(root: Path, config: DatasetConfig, test_ids: torch.Tensor, num_nodes: int) -> torch.Tensor:
    path = root / config.directory / "llmgpt_text-embedding-3-large_x.pt"
    embeddings = torch.load(path, map_location="cpu", weights_only=False)
    if embeddings.shape[0] != num_nodes:
        raise ValueError(f"Expected {num_nodes} embeddings, found {embeddings.shape[0]} in {path}.")
    return embeddings[test_ids]


def load_pseudo_labels(root: Path, config: DatasetConfig, class_names: list[str]) -> torch.Tensor:
    path = root / "results" / f"nc_{config.directory}" / "4o" / "llm_baseline" / "response_0.pkl"
    with path.open("rb") as file:
        responses = pickle.load(file)

    def parse(response) -> int:
        content = response.content if hasattr(response, "content") else str(response)
        answer = -1
        for class_id, class_name in enumerate(class_names):
            pattern = re.sub(r"\(.*?\)", "", class_name)
            if re.search(pattern, content, re.IGNORECASE):
                if answer != -1:
                    return -2
                answer = class_id
        return answer

    return torch.tensor([parse(response) for response in responses], dtype=torch.long)


def make_bidirectional_test_graph(
    edge_index: torch.Tensor,
    test_ids: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Restrict the graph to test nodes, remove loops, then append reverse edges."""
    node_map = torch.full((num_nodes,), -1, dtype=torch.long, device=edge_index.device)
    node_map[test_ids] = torch.arange(test_ids.numel(), device=edge_index.device)
    src, dst = edge_index
    keep = (node_map[src] >= 0) & (node_map[dst] >= 0)
    local_edges = torch.stack([node_map[src[keep]], node_map[dst[keep]]])
    src, dst = local_edges
    local_edges = local_edges[:, src != dst]
    return torch.cat([local_edges, local_edges.flip(0)], dim=1)

