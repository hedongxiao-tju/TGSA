import torch

from config import MethodConfig

from .adaptation import TopologyGuidedPrototypeAdapter
from .utils import class_scores, neighbor_mean
from .propagation import TaskAdaptivePropagation
from .prototypes import SemanticPrototypeConstructor


def predict(
    features: torch.Tensor,
    edge_index: torch.Tensor,
    pseudo_labels: torch.Tensor,
    class_count: int,
    config: MethodConfig,
    seed: int,
) -> torch.Tensor:
    constructor = SemanticPrototypeConstructor(class_count, config)
    raw_prototypes, prototype_classes, members, training_nodes = constructor(features, pseudo_labels, seed)
    highpass_signal = features - neighbor_mean(features, edge_index, config.edge_batch_size)
    prototypes = TopologyGuidedPrototypeAdapter(config)(
        features,
        raw_prototypes,
        prototype_classes,
        members,
        training_nodes,
        highpass_signal,
    )
    propagated = TaskAdaptivePropagation(config)(
        features,
        edge_index,
        prototypes,
        prototype_classes,
        class_count,
    )
    return class_scores(propagated, prototypes, prototype_classes, class_count).argmax(dim=1)

