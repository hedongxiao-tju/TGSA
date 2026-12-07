from collections.abc import Iterator

import torch


def chunks(total: int, size: int) -> Iterator[tuple[int, int]]:
    for start in range(0, total, size):
        yield start, min(start + size, total)


def neighbor_mean(features: torch.Tensor, edge_index: torch.Tensor, batch_size: int) -> torch.Tensor:
    output = torch.zeros_like(features)
    degree = torch.zeros(features.shape[0], dtype=features.dtype, device=features.device)
    src, dst = edge_index
    for start, end in chunks(src.numel(), batch_size):
        source, target = src[start:end], dst[start:end]
        output.index_add_(0, target, features[source])
        degree.index_add_(0, target, torch.ones(target.numel(), dtype=features.dtype, device=features.device))
    has_neighbors = degree > 0
    output[has_neighbors] /= degree[has_neighbors].unsqueeze(1)
    return output


def class_scores(
    features: torch.Tensor,
    prototypes: torch.Tensor,
    prototype_classes: torch.Tensor,
    class_count: int,
) -> torch.Tensor:
    prototype_scores = features @ prototypes.T
    scores = torch.full(
        (features.shape[0], class_count),
        -1e9,
        dtype=prototype_scores.dtype,
        device=features.device,
    )
    for class_id in range(class_count):
        class_prototypes = torch.where(prototype_classes == class_id)[0]
        if class_prototypes.numel() > 0:
            scores[:, class_id] = prototype_scores[:, class_prototypes].max(dim=1).values
    return scores

