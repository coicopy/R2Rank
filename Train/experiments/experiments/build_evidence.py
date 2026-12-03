"""Rebuild the paired evidence from the archived candidate panels and continuation plans."""

from collections import deque
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from workspace import workspace, SHARED_PANELS, CONSTRAINT_INPUTS

R = workspace()
from rna_controlrank.data import Data
from rna_controlrank.environment import Simulator


class GlobalClosure:
    def __init__(self, adj):
        self.adj = csr_matrix(adj, dtype=np.int32)
        self.neighbors = [
            self.adj.indices[self.adj.indptr[i] : self.adj.indptr[i + 1]]
            for i in range(len(adj))
        ]
        self.calls = 0

    def close(self, black, reverse=False):
        self.calls += 1
        black = black.copy()
        white = np.asarray(self.adj @ (~black).astype(np.int32)).ravel()
        eligible = np.flatnonzero(black & (white == 1))
        queue = deque(eligible[::-1] if reverse else eligible)
        witness = []
        while queue:
            source = int(queue.popleft())
            if not black[source] or white[source] != 1:
                continue
            choices = self.neighbors[source][~black[self.neighbors[source]]]
            assert len(choices) == 1
            target = int(choices[0])
            black[target] = True
            witness.append((source, target))
            affected = self.neighbors[target]
            white[affected] -= 1
            queue.extend(affected[black[affected] & (white[affected] == 1)].tolist())
            if white[target] == 1:
                queue.append(target)
        assert not np.any(
            black & (np.asarray(self.adj @ (~black).astype(np.int32)).ravel() == 1)
        )
        return black, witness

    def select(self, black, node):
        start = black.copy()
        start[int(node)] = True
        return self.close(start)[0]

    def sequence(self, black, plan):
        state = black.copy()
        for node in plan:
            if not state[node]:
                state = self.select(state, node)
        return state


def reachable_context(data, seed, index, target):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 102731, index]))
    order = rng.permutation(data.nodes)
    sim = Simulator(data)
    state = np.zeros(data.nodes, dtype=bool)
    path, calls = [], 0
    best = {"black": state.copy(), "path": [], "error": target}
    for node in order:
        if state[node]:
            continue
        state, _, done = sim.transition(state, int(node))
        path.append(int(node))
        calls += 1
        error = abs(float(state.mean()) - target)
        if not done and error < best["error"]:
            best = {"black": state.copy(), "path": path.copy(), "error": error}
        if state.mean() >= target or done:
            break
    assert not best["black"].all() and best["black"].any()
    name = f"coverage_{int(target*100)}_random_path{index}"
    return {"name": name, "black": best["black"], "path": best["path"]}, {
        "name": name,
        "requested_coverage": target,
        "actual_coverage": float(best["black"].mean()),
        "absolute_error": float(best["error"]),
        "controlled": int(best["black"].sum()),
        "selected_actions": len(best["path"]),
        "construction_calls": calls,
        "source_path_index": index,
        "source": "independent all-node random legal path",
    }


def make_contexts(data, seed):
    contexts = [
        {"name": "initial", "black": np.zeros(data.nodes, dtype=bool), "path": []}
    ]
    reports, calls = [], 0
    for index, target in enumerate((0.2, 0.4, 0.6, 0.8)):
        context, report = reachable_context(data, seed, index, target)
        contexts.append(context)
        reports.append(report)
        calls += report["construction_calls"]
    assert len({context["black"].tobytes() for context in contexts}) == 5
    return contexts, {
        "background_construction_calls": calls,
        "all_states_reachable": True,
        "historical_anchor_used_for_contexts": False,
        "source_uses_biomarker_labels": False,
        "coverage_selection": reports,
        "contexts": [
            {
                "name": context["name"],
                "controlled": int(context["black"].sum()),
                "path": context["path"],
            }
            for context in contexts
        ],
    }


def robust_target(initial, later):
    initial = float(initial)
    later = list(map(float, later))
    assert -1 - 1e-12 <= initial <= 1 + 1e-12 and later
    mean = float(np.mean(later))
    votes = []
    for k in range(len(later)):
        rest = later[:k] + later[k + 1 :]
        leave = float(np.mean(rest)) if rest else 0.0
        votes.append(leave * mean > 1e-12)
    reliability = float(np.mean(votes)) if abs(mean) > 1e-12 else 0.0
    return 0.5 * initial + 0.5 * reliability * mean, reliability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    O = parser.parse_args().out
    O.mkdir(parents=True, exist_ok=False)
    write = lambda p, v: p.write_text(
        json.dumps(v, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    start = time.perf_counter()
    data = Data("cpu")
    sim = GlobalClosure(data.adjacency)
    adj = data.adjacency
    types = data.true_types
    n = data.nodes
    path = R / SHARED_PANELS
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    original = [json.loads(line) for line in path.read_text().splitlines()]
    contexts, _ = make_contexts(data, 1031031)
    states = {f"base{k}": sim.close(c["black"])[0] for k, c in enumerate(contexts)}
    records = []
    for panel, original_panel in enumerate(original):
        observations = []
        for context in original_panel["contexts"]:
            index = context["context_index"]
            assert (
                hashlib.sha256(contexts[index]["black"].tobytes()).hexdigest()
                == context["state_sha256"]
            )
            black = states[f"base{index}"]
            plans = [entry["planned"] for entry in context["baselines"]]
            baselines = [sim.sequence(black, plan) for plan in plans]
            roots = []
            for entry in context["results"]:
                node = entry["root"]
                if black[node]:
                    continue
                first = sim.select(black, node)
                gains = []
                for plan, baseline in zip(plans, baselines):
                    after = sim.sequence(first, plan)
                    assert np.all(~baseline | after)
                    gains.append(int(after.sum() - baseline.sum()))
                roots.append(
                    {
                        "root": node,
                        "gain1": int(first.sum() - black.sum()),
                        "delta": gains,
                    }
                )
            observations.append(
                {"context_index": index, "roots": roots, "plans": plans}
            )
        records.append({"panel": panel, "contexts": observations})
    panel_closure_calls = sim.calls - len(contexts)
    pool = pd.read_csv(R / CONSTRAINT_INPUTS / "full_pool.csv")
    write(
        O / "protocol.json",
        {
            "method": "R2Rank paired global zero-forcing simulation",
            "labels_loaded": False,
            "rule": "global ZFS closure; same initial candidates and three shared continuation plans; skip already controlled actions",
            "supplements": "random global-closure paths conditional on leaving all 22 initial candidates white; new seeded paths, not unconditional iid samples",
            "coverage": "every original shared pair must have initial plus >=2 later common legal backgrounds; supplements until at least three are available",
            "target_coverage": "original 10,673 weighted pair occurrences; same grouped crossfit structural baseline and robust evidence formula",
            "supplement_target": 0.20,
            "max_supplements_per_panel": 2,
            "new_data": False,
            "source_bank_sha256": source_hash,
        },
    )

    def support(rec, roots):
        valid = [set(v["root"] for v in c["roots"]) for c in rec["contexts"]]
        return min(
            sum(a in s and b in s for s in valid)
            for ix, a in enumerate(roots)
            for b in roots[ix + 1 :]
        )

    supplements = []
    for panel, (rec, orig) in enumerate(zip(records, original)):
        for c in rec["contexts"]:
            c["state_key"] = f"base{c['context_index']}"
        shared = orig["shared_roots"]
        protected = np.array(orig["contexts"][0]["roots"], int)
        assert set(shared) <= set(protected)
        count = 0
        while support(rec, shared) < 3:
            assert count < 2
            rng = np.random.default_rng(np.random.SeedSequence([201101, panel, count]))
            black = np.zeros(n, bool)
            path_nodes = []
            rejected = 0
            for node in rng.permutation(n):
                if black[node] or node in protected:
                    continue
                after = sim.select(black, int(node))
                if after[protected].any():
                    rejected += 1
                    continue
                black = after
                path_nodes.append(int(node))
                if black.mean() >= 0.20:
                    break
            assert 0.17 <= black.mean() <= 0.23 and not black[protected].any()
            assert all(
                not np.array_equal(black, states[c["state_key"]])
                for c in rec["contexts"]
            )
            replay = np.zeros(n, bool)
            for node in path_nodes:
                assert not replay[node]
                replay = sim.select(replay, node)
            np.testing.assert_array_equal(replay, black)
            key = f"panel{panel}_supp{count}"
            states[key] = black
            plans = [v["planned"] for v in orig["contexts"][0]["baselines"]]
            baselines = [sim.sequence(black, plan) for plan in plans]
            rows = []
            for node in protected:
                first = sim.select(black, int(node))
                after = [sim.sequence(first, plan) for plan in plans]
                for aa, bb in zip(after, baselines):
                    assert np.all(~bb | aa)
                delta = [int(aa.sum() - bb.sum()) for aa, bb in zip(after, baselines)]
                assert min(delta) >= 0
                rows.append(
                    {
                        "root": int(node),
                        "gain1": int(first.sum() - black.sum()),
                        "delta": delta,
                    }
                )
            rec["contexts"].append(
                {
                    "context_index": len(rec["contexts"]),
                    "state_key": key,
                    "plans": plans,
                    "roots": rows,
                }
            )
            supplements.append(
                {
                    "panel": panel,
                    "index": count,
                    "state_key": key,
                    "selected_path": path_nodes,
                    "rejected_actions": rejected,
                    "controlled": int(black.sum()),
                    "protected_candidates": protected.tolist(),
                }
            )
            count += 1
        if (panel + 1) % 100 == 0:
            print(
                json.dumps(
                    {"panels": panel + 1, "supplemental_backgrounds": len(supplements)}
                ),
                flush=True,
            )
    np.savez_compressed(O / "states.npz", **states)
    (O / "questions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    write(O / "supplements.json", supplements)
    # Fit structural expectations using the exact closed state of each observation.
    fold = (
        pd.read_csv(R / CONSTRAINT_INPUTS / "node_folds.csv")
        .sort_values("node")
        .fold.to_numpy()
    )
    X = []
    Y = []
    keys = []
    cache = {}
    lookup = {}
    for rec in records:
        for c in rec["contexts"]:
            sk = c["state_key"]
            black = states[sk]
            if sk not in cache:
                white = adj @ ((~black)[:, None] * np.eye(3)[types])
                continuous = np.c_[
                    np.log1p(adj.sum(1)), np.log1p(white), np.full(n, black.mean())
                ]
                onehot = np.eye(3)[types]
                cache[sk] = np.c_[
                    continuous,
                    continuous**2,
                    onehot,
                    (onehot[:, :, None] * continuous[:, None, :]).reshape(n, -1),
                ]
            for row in c["roots"]:
                node = row["root"]
                assert not black[node]
                for plan, delta in enumerate(row["delta"]):
                    keys.append((rec["panel"] + 1, c["context_index"], node, plan))
                    X.append(cache[sk][node])
                    Y.append(np.arcsinh(delta))
    X = np.array(X)
    Y = np.array(Y)
    keys = np.array(keys)
    z = np.empty(len(Y))
    audits = []
    for f in range(5):
        test = fold[keys[:, 2]] == f
        train = ~test
        assert not set(keys[train, 2]) & set(keys[test, 2])
        scaler = StandardScaler().fit(X[train])
        model = Ridge(alpha=1.0).fit(scaler.transform(X[train]), Y[train])
        scale = max(
            float(np.std(Y[train] - model.predict(scaler.transform(X[train])))), 1e-6
        )
        z[test] = (Y[test] - model.predict(scaler.transform(X[test]))) / scale
        audits.append(
            {
                "fold": f,
                "train_nodes": len(set(keys[train, 2])),
                "test_nodes": len(set(keys[test, 2])),
                "test_MSE": float(
                    np.mean((Y[test] - model.predict(scaler.transform(X[test]))) ** 2)
                ),
            }
        )
        np.savez(
            O / f"baseline{f}.npz",
            mean=scaler.mean_,
            scale=scaler.scale_,
            coef=model.coef_,
            intercept=model.intercept_,
            residual_scale=scale,
        )
    lookup = {tuple(key): value for key, value in zip(keys, z)}
    by_panel = {r["panel"] + 1: r for r in records}
    rows = []
    for row in pool.itertuples():
        rec = by_panel[row.panel]
        values = []
        indices = []
        for c in rec["contexts"]:
            index = c["context_index"]
            if (row.panel, index, row.first, 0) in lookup and (
                row.panel,
                index,
                row.second,
                0,
            ) in lookup:
                values.append(
                    float(
                        np.mean(
                            [
                                np.tanh(
                                    lookup[(row.panel, index, row.first, p)]
                                    - lookup[(row.panel, index, row.second, p)]
                                )
                                for p in range(3)
                            ]
                        )
                    )
                )
                indices.append(index)
        assert indices[0] == 0 and len(values) >= 3
        target, reliability = robust_target(values[0], values[1:])
        rows.append(
            {
                "panel": row.panel,
                "first": row.first,
                "second": row.second,
                "target": target,
                "coefficient": row.coefficient,
                "common_contexts": len(values),
                "reliability": reliability,
            }
        )
    new = pd.DataFrame(rows)
    new.to_csv(O / "full_pool.csv", index=False)
    active = new[abs(new.target) > 1e-12]
    nodes = set(active["first"]) | set(active["second"])
    coverage = [int((types[list(nodes)] == t).sum()) for t in range(3)]
    assert all(a >= 0.8 * b for a, b in zip(coverage, [596, 72, 2163]))
    assert len(new) == 10673 and new.common_contexts.min() >= 3
    assert source_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "passed": True,
        "supplemental_backgrounds": len(supplements),
        "states": len(states),
        "original_pairs_retained": len(new),
        "minimum_common_contexts": int(new.common_contexts.min()),
        "nonzero_pairs": len(active),
        "nonzero_nodes": len(nodes),
        "type_coverage": coverage,
        "baseline_audits": audits,
        "raw_gain_nonnegative": True,
        "supplement_paths_replayed": True,
        "old_bank_unchanged": True,
        "labels_loaded": False,
        "panel_closure_calls": panel_closure_calls,
        "new_global_closure_calls": sim.calls - panel_closure_calls,
        "total_global_closure_calls": sim.calls,
        "seconds": time.perf_counter() - start,
    }
    write(O / "checks.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
