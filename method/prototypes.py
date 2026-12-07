import torch
import torch.nn.functional as F

from config import MethodConfig


def spherical_kmeans(features: torch.Tensor, cluster_count: int, iterations: int, seed: int) -> torch.Tensor:
    node_count = features.shape[0]
    cluster_count = min(cluster_count, node_count)
    if cluster_count <= 1:
        return torch.zeros(node_count, dtype=torch.long, device=features.device)

    generator = torch.Generator(device=features.device).manual_seed(seed)
    initial = torch.randperm(node_count, generator=generator, device=features.device)[:cluster_count]
    centers = F.normalize(features[initial], dim=-1)
    assignments = torch.zeros(node_count, dtype=torch.long, device=features.device)

    for _ in range(iterations):
        next_assignments = torch.argmax(features @ centers.T, dim=1)
        if torch.equal(assignments, next_assignments):
            break
        assignments = next_assignments
        next_centers = []
        for cluster_id in range(cluster_count):
            members = assignments == cluster_id
            if members.any().item():
                center = F.normalize(features[members].mean(dim=0, keepdim=True), dim=-1)
            else:
                replacement = torch.randint(0, node_count, (1,), generator=generator, device=features.device)
                center = features[replacement]
            next_centers.append(center)
        centers = torch.cat(next_centers, dim=0)
    return assignments


class SemanticPrototypeConstructor:
    def __init__(self, class_count: int, config: MethodConfig):
        self.class_count = class_count
        self.config = config

    def __call__(self, features: torch.Tensor, pseudo_labels: torch.Tensor, seed: int):
        prototypes = []
        prototype_classes = []
        prototype_members = []
        prototype_training_nodes = []

        for class_id in range(self.class_count):
            class_nodes = torch.where(pseudo_labels == class_id)[0]
            if class_nodes.numel() == 0:
                continue
            class_features = features[class_nodes]
            assignments = spherical_kmeans(
                class_features,
                self.config.proto_num,
                self.config.kmeans_iter,
                seed + class_id * 1009,
            )
            for cluster_id in sorted(torch.unique(assignments).tolist()):
                cluster_nodes = torch.where(assignments == cluster_id)[0]
                cluster_features = class_features[cluster_nodes]
                centroid = F.normalize(cluster_features.mean(dim=0, keepdim=True), dim=-1)
                similarity = cluster_features @ centroid.squeeze(0)
                central_nodes = torch.argsort(similarity, descending=True)[: self.config.top_n]
                prototype = F.normalize(cluster_features[central_nodes].mean(dim=0, keepdim=True), dim=-1)
                global_nodes = class_nodes[cluster_nodes]

                prototypes.append(prototype)
                prototype_classes.append(class_id)
                prototype_members.append(global_nodes)
                prototype_training_nodes.append(global_nodes[central_nodes])

        if not prototypes:
            raise ValueError("No valid pseudo-label candidates were found.")
        return (
            torch.cat(prototypes, dim=0),
            torch.tensor(prototype_classes, dtype=torch.long, device=features.device),
            prototype_members,
            prototype_training_nodes,
        )

