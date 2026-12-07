from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetConfig:
    directory: str
    proto_num: int
    top_n: int
    gamma: float
    eta: float
    edge_batch_size: int = 50_000
    graph_name: str | None = None


@dataclass(frozen=True)
class MethodConfig:
    proto_num: int
    top_n: int
    gamma: float
    eta: float
    edge_batch_size: int
    kmeans_iter: int = 50
    prompt_epochs: int = 200
    prompt_lr: float = 0.01
    prompt_temperature: float = 0.1
    lambda_contrast: float = 1.0
    lambda_topology: float = 1.0
    lambda_norm: float = 1.0
    prompt_norm_cap: float = 1.0
    prototype_temperature: float = 0.1
    propagation_temperature: float = 0.2


DATASETS = {
    "Cora": DatasetConfig("cora", 5, 10, 0.50, 0.00),
    "Citeseer": DatasetConfig("citeseer", 10, 50, 0.75, 0.00),
    "PubMed": DatasetConfig("pubmed", 50, 100, 0.50, 0.50),
    "WikiCS": DatasetConfig("wikics", 50, 10, 1.00, 0.00),
    "History": DatasetConfig("bookhis", 50, 100, 1.00, 0.25),
    "Children": DatasetConfig("bookchild", 50, 100, 0.50, 0.00),
    "Sportsfit": DatasetConfig("sportsfit", 50, 100, 1.00, 0.00, 100_000),
    "Cornell": DatasetConfig("cornell", 1, 20, 0.00, 0.50, graph_name="Cornell"),
    "Texas": DatasetConfig("texas", 1, 100, 0.00, 1.00, graph_name="Texas"),
    "Wisconsin": DatasetConfig("wisconsin", 1, 10, 0.00, 1.00, graph_name="Wisconsin"),
    "Washington": DatasetConfig("washington", 1, 20, 0.00, 1.00, graph_name="Washington"),
}


def method_config(dataset: DatasetConfig) -> MethodConfig:
    return MethodConfig(
        proto_num=dataset.proto_num,
        top_n=dataset.top_n,
        gamma=dataset.gamma,
        eta=dataset.eta,
        edge_batch_size=dataset.edge_batch_size,
    )

