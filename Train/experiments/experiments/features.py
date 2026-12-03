"""Construct the five scoring contexts and the frozen node representations."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import torch
from torch import nn
from workspace import workspace, PRIOR_MODELS, PRIOR_ORDER

ROOT = workspace()
from rna_controlrank.ranker import RNARanker
from rna_controlrank.references import prepare_references
from rna_controlrank.runtime import seed_all

SEEDS = tuple(range(2026, 2031))
GEOMETRY = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fuse(scores):
    n = len(scores[0])
    ids = np.arange(n)
    values = []
    for score in scores:
        order = np.lexsort((ids, -score))
        p = np.empty(n)
        p[order] = np.linspace(1, 0, n)
        values.append(p)
    value = np.mean(values, axis=0)
    return value, np.lexsort((ids, -value))


def load_prior_scores(data):
    scores, orders, sources = {}, {}, {}
    for seed in SEEDS:
        path = ROOT / PRIOR_MODELS / f"seed{seed}/rna_ranking.csv"
        frame = pd.read_csv(
            path, usecols=["rank", "compact_id", "rna_name", "ranking_score"]
        )
        orders[seed] = frame.sort_values("rank").compact_id.to_numpy()
        frame = frame.sort_values("compact_id")
        np.testing.assert_array_equal(frame.compact_id, np.arange(data.nodes))
        np.testing.assert_array_equal(frame.rna_name, data.mapping.rna_name)
        scores[seed] = frame.ranking_score.to_numpy(dtype=np.float64)
        sources[str(path)] = sha(path)
    percentile, order = fuse([scores[seed] for seed in SEEDS])
    expected_path = ROOT / PRIOR_ORDER
    expected = pd.read_csv(expected_path, usecols=["rank", "compact_id"]).sort_values(
        "rank"
    )
    np.testing.assert_array_equal(order, expected.compact_id)
    ranks = []
    for seed in SEEDS:
        o = orders[seed]
        p = np.empty(data.nodes)
        p[o] = np.linspace(1, 0, data.nodes)
        ranks.append(p)
    return scores, orders, percentile, np.std(ranks, axis=0, ddof=1), sources


class GlobalRanker(RNARanker):
    def __init__(self, reference_ranker):
        super().__init__(
            reference_ranker.graph,
            reference_ranker.anchor_mask.nonzero().flatten().cpu().numpy(),
            reference_ranker.contexts,
            reference_ranker.features,
            reference_ranker.reference_probability.cpu().numpy(),
            reference_ranker.reference_logs,
        )
        self.load_state_dict(reference_ranker.state_dict())
        self.type_bias = nn.Parameter(torch.zeros(3, device=self.graph.device))
        self.log_reference_scale = nn.Parameter(
            torch.zeros((), device=self.graph.device)
        )
        self.register_buffer(
            "node_types",
            torch.as_tensor(self.graph.data.true_types, device=self.graph.device),
            persistent=False,
        )
        self.register_buffer(
            "reference_head",
            torch.argsort(self.base, descending=True)[:0],
            persistent=False,
        )


def geometry(graph):
    key = graph.data.asset_sha256
    if key not in GEOMETRY:
        a = sp.csr_matrix(graph.data.adjacency.astype(np.float64))
        n = a.shape[0]
        values, vectors = eigsh(a, k=8, which="LA", v0=np.ones(n), tol=1e-8)
        order = np.argsort(values)[::-1]
        values = values[order]
        vectors = np.abs(vectors[:, order])
        degree = np.asarray(a.sum(1)).ravel()
        raw = np.column_stack(
            [
                np.log1p(vectors * np.sqrt(n)),
                np.log1p(vectors[:, 0] / np.sqrt(np.maximum(degree, 1)) * np.sqrt(n)),
            ]
        )
        features = (
            ((raw - raw.mean(0)) / np.maximum(raw.std(0), 1e-6))
            .clip(-5, 5)
            .astype(np.float32)
        )
        loop = a + sp.eye(n)
        d = np.asarray(loop.sum(1)).ravel()
        propagation = sp.diags(1 / np.sqrt(d)) @ loop @ sp.diags(1 / np.sqrt(d))
        np.testing.assert_allclose(features.mean(0), 0, atol=0.02)
        assert np.isfinite(features).all()
        GEOMETRY[key] = (features, propagation.tocsr(), values)
    return GEOMETRY[key]


class MultiScaleRanker(GlobalRanker):
    def __init__(self, reference_ranker):
        super().__init__(reference_ranker)
        del self.adapter
        del self.scorer
        g = self.graph
        struct, prop, eigenvalues = geometry(g)
        n = g.data.nodes
        c = len(self.contexts)
        # The operator is fixed, but every view projection and fusion gate is trained.
        hidden = self.features[:, :, :32].detach().cpu().numpy()
        h0 = hidden
        h1 = np.stack([prop @ x for x in h0])
        h2 = np.stack([prop @ x for x in h1])
        views = np.stack([h0, h1, h2], axis=2).astype(np.float32)
        self.register_buffer(
            "multi_scale_views",
            torch.as_tensor(views, device=g.device),
            persistent=False,
        )
        self.register_buffer(
            "spectral_features",
            torch.as_tensor(struct, device=g.device),
            persistent=False,
        )
        self.scale_projection = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.LayerNorm(32))
                for _ in range(3)
            ]
        )
        self.structure_projection = nn.Sequential(
            nn.Linear(9, 32), nn.GELU(), nn.LayerNorm(32)
        )
        self.type_embedding = nn.Embedding(3, 8)
        gate_input = 32 * 4 + 4 + 8
        self.scale_gate = nn.Sequential(
            nn.Linear(gate_input, 32), nn.GELU(), nn.Linear(32, 3)
        )
        self.structure_gate = nn.Sequential(
            nn.Linear(gate_input, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.output_head = nn.Sequential(nn.Linear(44, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.output_head[-1].weight)
        nn.init.zeros_(self.output_head[-1].bias)
        self.eigenvalues = eigenvalues.tolist()

    def encode(self):
        c, n, _, _ = self.multi_scale_views.shape
        scales = torch.stack(
            [
                p(self.multi_scale_views[:, :, j])
                for j, p in enumerate(self.scale_projection)
            ],
            dim=2,
        )
        structural = self.structure_projection(self.spectral_features)[None].expand(
            c, -1, -1
        )
        typ = self.type_embedding(self.node_types)[None].expand(c, -1, -1)
        auxiliary = self.features[:, :, 32:]
        gate_input = torch.cat([scales.flatten(2), structural, auxiliary, typ], -1)
        attention = self.scale_gate(gate_input).softmax(-1)
        local = (scales * attention[:, :, :, None]).sum(2)
        structure_weight = self.structure_gate(gate_input).sigmoid()
        mixed = (1 - structure_weight) * local + structure_weight * structural
        return torch.cat([mixed, auxiliary, typ], -1), attention, structure_weight


@torch.no_grad()
def frozen_inputs(graph, seed, prior_scores, consensus, disagreement):
    seed_all(seed)
    _, baseline, _, contexts, _, _, _ = prepare_references(graph, seed)
    encoder = MultiScaleRanker(baseline).to(graph.device)
    checkpoint = ROOT / PRIOR_MODELS / f"seed{seed}/checkpoint.pt"
    saved = torch.load(checkpoint, map_location=graph.device, weights_only=True)
    assert saved["seed"] == seed and saved["asset_sha256"] == graph.data.asset_sha256
    encoder.load_state_dict(saved["model"], strict=True)
    encoder.eval()
    values = encoder.encode()[0]
    auxiliary = np.column_stack(
        [
            (prior_scores - prior_scores.mean()) / max(prior_scores.std(), 1e-6),
            (consensus - consensus.mean()) / max(consensus.std(), 1e-6),
            disagreement,
        ]
    ).astype(np.float32)
    aux = torch.as_tensor(auxiliary, device=graph.device)[None].expand(
        len(contexts), -1, -1
    )
    features = torch.cat([values, aux], dim=-1).detach()
    assert torch.isfinite(features).all()
    valid = torch.as_tensor(
        np.stack([~context["black"] for context in contexts]), device=graph.device
    )
    return features, valid
