"""Euclidean score projection onto evidence-group equalities and ordinal bounds.

Forward: sparse OSQP. Backward: tangent-space projection for its active set.
At active-set boundaries this selects a piecewise-linear generalized derivative.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr
import torch, osqp


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, projector):
        x = raw.detach().cpu().numpy().astype(np.float64)
        value, C = projector.solve(x)
        ctx.C = C
        ctx.device = raw.device
        ctx.dtype = raw.dtype
        return torch.as_tensor(value, device=raw.device, dtype=raw.dtype)

    @staticmethod
    def backward(ctx, gradient):
        g = gradient.detach().cpu().numpy().astype(np.float64)
        # Project onto ker(C), using sparse least squares instead of dense inverse.
        fit = lsmr(ctx.C.T, g, atol=1e-11, btol=1e-11, maxiter=10000)
        if fit[1] not in [0, 1, 2, 4, 5]:
            raise RuntimeError(f"projection backward lsmr status {fit[1]}")
        result = g - ctx.C.T @ fit[0]
        return torch.as_tensor(result, device=ctx.device, dtype=ctx.dtype), None


class JointProjector:
    def __init__(self, base, gate, labels, con):
        self.base = np.asarray(base)
        self.gate = np.asarray(gate, bool)
        self.labels = np.asarray(labels)
        a, b, gap = con
        n = len(base)
        self.groups = [
            np.flatnonzero(self.gate & (labels == c))
            for c in np.unique(labels[self.gate])
        ]
        rr = []
        cc = []
        vv = []
        for k, ids in enumerate(self.groups):
            rr.extend([k] * len(ids))
            cc.extend(ids)
            vv.extend([1 / np.sqrt(len(ids))] * len(ids))
        fixed = np.flatnonzero(~self.gate)
        offset = len(self.groups)
        for k, node in enumerate(fixed):
            rr.append(offset + k)
            cc.append(node)
            vv.append(1.0)
        self.E = sp.coo_matrix((vv, (rr, cc)), shape=(offset + len(fixed), n)).tocsc()
        m = len(a)
        self.D = sp.coo_matrix(
            (
                np.r_[np.ones(m), -np.ones(m)],
                (np.r_[np.arange(m), np.arange(m)], np.r_[a, b]),
            ),
            shape=(m, n),
        ).tocsc()
        self.lower = np.minimum(np.asarray(gap) - base[a] + base[b], 0.0)
        self.A = sp.vstack([self.E, self.D], format="csc")
        eq = self.E.shape[0]
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=sp.eye(n, format="csc"),
            q=np.zeros(n),
            A=self.A,
            l=np.r_[np.zeros(eq), self.lower],
            u=np.r_[np.zeros(eq), np.full(m, np.inf)],
            verbose=False,
            eps_abs=1e-12,
            eps_rel=1e-12,
            max_iter=100000,
            polishing=True,
        )
        self.calls = 0
        self.max_mean = 0.0
        self.max_ineq = 0.0
        self.max_iterations = 0

    def solve(self, x):
        if np.count_nonzero(x) == 0:
            return np.zeros_like(x), self.E
        self.solver.update(q=-x)
        result = self.solver.solve(raise_error=False)
        if result.info.status_val not in [1, 2]:
            raise RuntimeError(f"OSQP failed: {result.info.status}")
        z = result.x.copy()
        z[~self.gate] = 0.0
        eq = float(np.max(np.abs(self.E @ z)))
        violation = float(np.max(self.lower - self.D @ z))
        if eq > 1e-10 or violation > 1e-10:
            raise RuntimeError(f"Joint constraint residual eq={eq} ordinal={violation}")
        self.calls += 1
        self.max_mean = max(self.max_mean, eq)
        self.max_ineq = max(self.max_ineq, violation)
        self.max_iterations = max(self.max_iterations, result.info.iter)
        # OSQP lower-bound duals have negative sign. Zero-dual ties are degenerate.
        active = np.flatnonzero(result.y[self.E.shape[0] :] < -1e-9)
        C = sp.vstack([self.E, self.D[active]], format="csc")
        return z, C

    def __call__(self, x):
        return _Projection.apply(x, self)

    def audit(self, z):
        value = z.detach().cpu().numpy() if torch.is_tensor(z) else z
        return {
            "max_group_mean": max(abs(float(value[ids].mean())) for ids in self.groups),
            "max_fixed_delta": float(np.abs(value[~self.gate]).max()),
            "max_ordinal_violation": float((self.lower - self.D @ value).max()),
            "groups": len(self.groups),
        }
