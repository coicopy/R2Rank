"""Type-aware residual scoring and prior-preserving constraints."""

import numpy as np
import torch
from projection import JointProjector
from features import seed_all


def bernkl(q, logits):
    return (
        torch.nn.functional.softplus(logits)
        - q * logits
        + q * torch.log(q)
        + (1 - q) * torch.log1p(-q)
    )


class ProjectedRanker(torch.nn.Module):
    def __init__(self, features, valid, device, seed, teacher, gate):
        super().__init__()
        self.device = device
        self.register_buffer("features", features.clone().detach(), persistent=False)
        self.register_buffer("valid", valid.clone(), persistent=False)
        self.register_buffer(
            "base", torch.tensor(teacher, device=self.device, dtype=torch.float64)
        )
        self.register_buffer(
            "gate", torch.tensor(gate, device=self.device, dtype=torch.float64)
        )
        self.scale = float(np.std(teacher))
        seed_all(seed)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(47, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)
        ).to(self.device)
        torch.nn.init.zeros_(self.head[-1].weight)
        torch.nn.init.zeros_(self.head[-1].bias)

    def configure_projection(self, con, group_labels):
        self.projector = JointProjector(
            self.base.cpu().numpy(),
            self.gate.cpu().numpy(),
            group_labels,
            tuple(x.cpu().numpy() for x in con),
        )
        self.projected_base = self.base.detach().clone()

    def project(self, raw):
        return self.base + self.projector(raw - self.base)


class PriorConstrainedRanker(ProjectedRanker):
    def configure_trust(self, a, b, epsilon):
        self.pa = a
        self.pb = b
        self.epsilon = epsilon
        self.q0 = torch.sigmoid((self.base[a] - self.base[b]) / self.scale)

    def prior(self, delta):
        return bernkl(
            self.q0,
            (self.base[self.pa] - self.base[self.pb] + delta[self.pa] - delta[self.pb])
            / self.scale,
        ).mean()

    def trust(self, delta):
        with torch.no_grad():
            raw = float(self.prior(delta))
            lo = 0.0
            hi = 1.0
            if raw <= self.epsilon:
                return delta
            for _ in range(45):
                mid = (lo + hi) / 2
                if float(self.prior(delta * mid)) <= self.epsilon:
                    lo = mid
                else:
                    hi = mid
            alpha = lo
            m = (
                self.base[self.pa]
                - self.base[self.pb]
                + alpha * (delta[self.pa] - delta[self.pb])
            ) / self.scale
            denominator = (
                (torch.sigmoid(m) - self.q0)
                * (delta[self.pa] - delta[self.pb])
                / self.scale
            ).mean()
        kl = self.prior(alpha * delta)
        differentiable_alpha = alpha - (kl - kl.detach()) / denominator.clamp_min(1e-14)
        return differentiable_alpha * delta


class TypeAttentionRanker(PriorConstrainedRanker):
    def __init__(self, features, valid, device, seed, teacher, gate, rna_types):
        super().__init__(features, valid, device, seed, teacher, gate)
        self.trunk = self.head[:2]
        self.type_heads = torch.nn.ModuleList(
            [torch.nn.Linear(64, 1).to(self.device) for _ in range(3)]
        )
        for head in self.type_heads:
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
        del self.head
        self.register_buffer("rna_types", torch.tensor(rna_types, device=self.device))
        self.attention = torch.nn.Sequential(
            torch.nn.Linear(47, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
        ).to(self.device)
        torch.nn.init.zeros_(self.attention[-1].weight)
        torch.nn.init.zeros_(self.attention[-1].bias)

    def weights(self):
        logits = self.attention(self.features[1:]).squeeze(-1).double()
        mask = self.valid[1:].bool()
        # All-invalid columns must stay finite and have exactly zero weights.
        masked = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(masked, dim=0) * mask
        return weights / weights.sum(0).clamp_min(1e-15)

    def forward(self):
        hidden = self.trunk(self.features)
        all_type_values = torch.cat([head(hidden) for head in self.type_heads], dim=-1)
        kind = self.rna_types[None, :, None].expand(hidden.shape[0], -1, 1)
        raw = all_type_values.gather(-1, kind).squeeze(-1).double()
        later = (self.weights() * raw[1:]).sum(0)
        delta = self.scale * (0.5 * raw[0] + 0.5 * later) * self.gate
        projected = self.project(self.base + delta) - self.projected_base
        projected = self.trust(projected)
        return self.base + projected, projected
