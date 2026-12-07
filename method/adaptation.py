import torch
import torch.nn.functional as F

from config import MethodConfig


class TopologyGuidedPrototypeAdapter:
    def __init__(self, config: MethodConfig):
        self.config = config

    def __call__(
        self,
        features: torch.Tensor,
        raw_prototypes: torch.Tensor,
        prototype_classes: torch.Tensor,
        prototype_members: list[torch.Tensor],
        prototype_training_nodes: list[torch.Tensor],
        highpass_signal: torch.Tensor,
    ) -> torch.Tensor:
        directions = torch.cat(
            [F.normalize(highpass_signal[nodes].mean(dim=0, keepdim=True), dim=-1) for nodes in prototype_members]
        )
        training_nodes = torch.cat(prototype_training_nodes)
        targets = torch.cat(
            [
                torch.full((nodes.numel(),), prototype_id, dtype=torch.long, device=features.device)
                for prototype_id, nodes in enumerate(prototype_training_nodes)
            ]
        )

        prompts = torch.zeros_like(raw_prototypes, requires_grad=True)
        optimizer = torch.optim.Adam([prompts], lr=self.config.prompt_lr)
        target_classes = prototype_classes[targets]
        class_match = prototype_classes.unsqueeze(0) == target_classes.unsqueeze(1)
        prototype_ids = torch.arange(raw_prototypes.shape[0], device=features.device).unsqueeze(0)
        prototype_match = prototype_ids == targets.unsqueeze(1)
        valid_logits = (~class_match) | prototype_match

        for _ in range(self.config.prompt_epochs):
            optimizer.zero_grad()
            adapted = F.normalize(raw_prototypes + prompts, dim=-1)
            logits = features[training_nodes] @ adapted.T / self.config.prompt_temperature
            contrastive_loss = F.cross_entropy(logits.masked_fill(~valid_logits, -1e9), targets)
            topology_loss = -(prompts * directions).sum(dim=1).mean()
            norm_loss = prompts.pow(2).sum(dim=1).mean()
            loss = (
                self.config.lambda_contrast * contrastive_loss
                + self.config.lambda_topology * topology_loss
                + self.config.lambda_norm * norm_loss
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                norms = prompts.norm(dim=1, keepdim=True).clamp_min(1e-12)
                prompts.mul_(torch.clamp(self.config.prompt_norm_cap / norms, max=1.0))

        return F.normalize(raw_prototypes + prompts, dim=-1).detach()

