import torch
import torch.nn.functional as F

from config import MethodConfig

from .utils import chunks, class_scores


class TaskAdaptivePropagation:
    def __init__(self, config: MethodConfig):
        self.config = config

    @staticmethod
    def grouped_softmax(scores: torch.Tensor, dst: torch.Tensor, node_count: int, temperature: float):
        scaled = scores / temperature
        maximum = torch.full((node_count,), -torch.inf, dtype=scaled.dtype, device=scaled.device)
        maximum.scatter_reduce_(0, dst, scaled, reduce="amax", include_self=True)
        exponentials = torch.exp(scaled - maximum[dst])
        denominator = torch.zeros(node_count, dtype=scaled.dtype, device=scaled.device)
        denominator.index_add_(0, dst, exponentials)
        return exponentials / denominator[dst].clamp_min(1e-12)

    def weighted_neighbor_sum(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(features)
        src, dst = edge_index
        for start, end in chunks(src.numel(), self.config.edge_batch_size):
            source, target = src[start:end], dst[start:end]
            output.index_add_(0, target, features[source] * weights[start:end].unsqueeze(1))
        return output

    def __call__(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        prototypes: torch.Tensor,
        prototype_classes: torch.Tensor,
        class_count: int,
    ) -> torch.Tensor:
        if self.config.gamma == 0 and self.config.eta == 0:
            return features

        distribution = F.softmax(
            class_scores(features, prototypes, prototype_classes, class_count) / self.config.prototype_temperature,
            dim=1,
        )
        src, dst = edge_index
        similarity = torch.empty(src.numel(), dtype=features.dtype, device=features.device)
        for start, end in chunks(src.numel(), self.config.edge_batch_size):
            similarity[start:end] = (distribution[src[start:end]] * distribution[dst[start:end]]).sum(dim=1)

        output = features
        if self.config.gamma != 0:
            weights = self.grouped_softmax(
                similarity, dst, features.shape[0], self.config.propagation_temperature
            )
            output = output + self.config.gamma * self.weighted_neighbor_sum(features, edge_index, weights)

        if self.config.eta != 0:
            weights = self.grouped_softmax(
                1.0 - similarity, dst, features.shape[0], self.config.propagation_temperature
            )
            background = self.weighted_neighbor_sum(features, edge_index, weights)
            contrast = features - background
            degree = torch.zeros(features.shape[0], dtype=features.dtype, device=features.device)
            for start, end in chunks(dst.numel(), self.config.edge_batch_size):
                target = dst[start:end]
                degree.index_add_(0, target, torch.ones(target.numel(), dtype=features.dtype, device=features.device))
            contrast[degree == 0] = 0
            output = output + self.config.eta * contrast

        return F.normalize(output, dim=-1)

