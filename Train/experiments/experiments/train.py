"""Fit the final ranker on cached paired evidence and frozen reference features."""

from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import pandas as pd
import torch
from features import ROOT as R, SEEDS, frozen_inputs, load_prior_scores, sha
from workspace import CONSTRAINT_INPUTS, PAIRED_EVIDENCE, TRAINING_CHECK
from ranker import TypeAttentionRanker, bernkl
from rna_controlrank.data import Data
from rna_controlrank.graph_encoder import FullGraph


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def preserved_hashes():
    paths = []
    for folder in ["src", "models", "data", "results/rankings", "results/components"]:
        paths.extend(
            p
            for p in (R / folder).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )
    return {str(p.relative_to(R)): sha(p) for p in paths}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["check", "train"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--evidence",
        type=Path,
        default=R / PAIRED_EVIDENCE,
    )
    parser.add_argument(
        "--preflight",
        type=Path,
        default=R / TRAINING_CHECK,
    )
    args = parser.parse_args()
    out = args.out
    new_bank = args.evidence
    if args.mode == "train":
        assert json.loads(args.preflight.read_text())["passed"]
    assert json.loads((new_bank / "checks.json").read_text())["passed"]
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    start = time.perf_counter()
    before = preserved_hashes()
    source = R / CONSTRAINT_INPUTS
    graph = FullGraph(Data("cuda:0"))
    scores, _, teacher, disagreement, sources = load_prior_scores(graph.data)
    pool = pd.read_csv(new_bank / "full_pool.csv")
    pool.to_csv(out / "full_pool.csv", index=False)
    con0 = np.load(source / "ordinal_constraints.npz")
    np.testing.assert_array_equal(teacher, con0["base"])
    gate = con0["gate"]
    con = tuple(
        torch.tensor(con0[k], device=graph.device) for k in ["winner", "loser", "lower"]
    )
    group_labels = np.array(
        json.loads((source / "evidence_components.json").read_text())["labels"]
    )
    np.savez(out / "ordinal_constraints.npz", **{k: con0[k] for k in con0.files})
    pairs = np.load(source / "prior_pairs.npz")
    a = torch.tensor(pairs["first"], device=graph.device)
    b = torch.tensor(pairs["second"], device=graph.device)
    input_protocol = json.loads((source / "protocol.json").read_text())
    epsilon = input_protocol["epsilon"]
    protocol = {
        "method": "R2Rank",
        "epsilon": epsilon,
        "optimizer": "Adam",
        "lr": 3e-4,
        "optimizer_eps": 1e-5,
        "value_head": "shared 47->64 GELU trunk + three 64->1 RNA type outputs; no type quotas",
        "attention_head": "47 -> 32 Tanh -> 1; final layer zero initialization",
        "target_source": "global closure bank with reachable supplemental common states",
        "target_sha256": hashlib.sha256(
            (new_bank / "full_pool.csv").read_bytes()
        ).hexdigest(),
        "attention_temperature": 1.0,
        "initial_state_weight": 0.5,
        "later_total_weight": 0.5,
        "new_simulations": "counted separately in bank/checks.json; this training reuses bank",
        "new_PPO_updates": 0,
        "labels_in_training": False,
        "selection": "fixed 600 steps and last ten cycle mean; no checkpoint selection by evaluation",
        "fusion": "shared rank-percentile prior + equal mean of five residuals",
        "seed_scope": "incremental ranker only; shared frozen pretraining",
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }
    write(out / "protocol.json", protocol)
    base = torch.tensor(teacher, device=graph.device)
    scale = float(teacher.std())
    i = torch.tensor(pool["first"].to_numpy(), device=graph.device)
    j = torch.tensor(pool["second"].to_numpy(), device=graph.device)
    w = torch.tensor(pool.coefficient.to_numpy(), device=graph.device)
    e = torch.tensor(pool.target.to_numpy(), device=graph.device)
    qstar = torch.sigmoid((base[i] - base[j]) / scale + e)

    def loss(net):
        score, delta = net()
        return (w * bernkl(qstar, (score[i] - score[j]) / scale)).sum()

    def step(net, opt):
        value = loss(net)
        opt.zero_grad()
        value.backward()
        attention_grad = float(
            sum(
                (
                    x.grad.square().sum()
                    for x in net.attention.parameters()
                    if x.grad is not None
                )
            ).sqrt()
        )
        expert_gradients = [float(head.weight.grad.norm()) for head in net.type_heads]
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            score, delta = net()
            prior = float(net.prior(delta))
            joint = net.projector.audit(delta)
        assert (
            prior <= epsilon + 1e-10
            and joint["max_group_mean"] < 1e-10
            and joint["max_ordinal_violation"] < 1e-10
        )
        return {
            "loss": float(value.detach()),
            "attention_gradient_norm": attention_grad,
            "lncRNA_head_gradient": expert_gradients[0],
            "miRNA_head_gradient": expert_gradients[1],
            "mRNA_head_gradient": expert_gradients[2],
            "prior_KL": prior,
            "max_ordinal_violation": joint["max_ordinal_violation"],
            "pair_occurrences": len(i),
            "prior_pair_occurrences": len(a),
        }

    nets = {}
    for seed in SEEDS:
        features, valid = frozen_inputs(
            graph, seed, scores[seed], teacher, disagreement
        )
        net = TypeAttentionRanker(
            features, valid, graph.device, seed, teacher, gate, graph.data.true_types
        )
        net.configure_projection(con, group_labels)
        net.configure_trust(a, b, epsilon)
        nets[seed] = net
        np.testing.assert_array_equal(net()[0].detach().cpu(), teacher)
        weights = net.weights().detach()
        uniform = net.valid[1:].double() / net.valid[1:].sum(0).clamp_min(1)
        torch.testing.assert_close(weights, uniform, rtol=0, atol=1e-15)
    if args.mode == "check":
        net = nets[2026]
        # Zero attention logits give equal weight to each valid background.
        test_values = (
            torch.linspace(-2, 3, net.valid.numel(), device=graph.device)
            .reshape(net.valid.shape)
            .double()
        )
        weighted = (net.weights() * test_values[1:]).sum(0)
        mean = (test_values[1:] * net.valid[1:]).sum(0) / net.valid[1:].sum(
            0
        ).clamp_min(1)
        torch.testing.assert_close(weighted, mean, rtol=0, atol=1e-12)
        opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
        initial = float(loss(net).detach())
        logs = [step(net, opt) for _ in range(60)]
        final = float(loss(net).detach())
        weights = net.weights().detach()
        uniform = net.valid[1:].double() / net.valid[1:].sum(0).clamp_min(1)
        attention_change = float((weights - uniform).abs().max())
        assert final < initial and attention_change > 1e-5
        assert max(x["attention_gradient_norm"] for x in logs) > 1e-8
        assert float(weights[~net.valid[1:].bool()].abs().sum()) == 0
        torch.testing.assert_close(
            weights.sum(0), net.valid[1:].any(0).double(), rtol=0, atol=1e-12
        )
        expert_max = {
            key: max(row[key] for row in logs)
            for key in [
                "lncRNA_head_gradient",
                "miRNA_head_gradient",
                "mRNA_head_gradient",
            ]
        }
        assert all(value > 1e-8 for value in expert_max.values())
        report = {
            **expert_max,
            "passed": True,
            "zero_output_recovers_prior": True,
            "uniform_recovers_original_pooling": True,
            "invalid_background_weight_zero": True,
            "loss_before": initial,
            "loss_after": final,
            "max_attention_change": attention_change,
            "max_attention_gradient": max(x["attention_gradient_norm"] for x in logs),
            "trainable_parameters": sum(x.numel() for x in net.parameters()),
            "labels_loaded": False,
        }
        write(out / "preflight_checks.json", report)
        print(json.dumps(report), flush=True)
    else:
        for seed, net in nets.items():
            dest = out / f"seed{seed}"
            dest.mkdir()
            st = time.perf_counter()
            opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
            logs = []
            window = []
            attention_window = []
            initial = float(loss(net).detach())
            for cycle in range(30):
                for _ in range(20):
                    logs.append({"optimizer_step": len(logs) + 1, **step(net, opt)})
                if cycle >= 20:
                    window.append(net()[1].detach().cpu().numpy())
                    attention_window.append(net.weights().detach().cpu().numpy())
                if cycle % 10 == 9:
                    print(
                        json.dumps({"seed": seed, "cycle": cycle + 1, **logs[-1]}),
                        flush=True,
                    )
            delta = np.mean(window, axis=0)
            score = teacher + delta
            assert (
                float(net.prior(torch.tensor(delta, device=graph.device)))
                <= epsilon + 1e-10
            )
            att = np.mean(attention_window, axis=0)
            np.savez(
                dest / "final_components.npz",
                score=score,
                correction=delta,
                base=teacher,
                attention_weights=att,
                valid=net.valid.detach().cpu().numpy(),
            )
            torch.save(
                {"head": net.state_dict(), "seed": seed, "config": protocol},
                dest / "checkpoint.pt",
            )
            pd.DataFrame(logs).to_csv(dest / "training_log.csv", index=False)
            frame = graph.data.mapping.copy()
            frame["ranking_score"] = score
            frame = frame.sort_values(
                ["ranking_score", "compact_id"], ascending=[False, True]
            )
            frame["rank"] = np.arange(1, len(frame) + 1)
            frame.to_csv(dest / "rna_ranking.csv", index=False)
            write(
                dest / "summary.json",
                {
                    "steps": 600,
                    "seconds": time.perf_counter() - st,
                    "initial_loss": initial,
                    "final_loss": float(loss(net).detach()),
                    "trainable_parameters": sum(x.numel() for x in net.parameters()),
                    "attention_nonzero_gradient_steps": sum(
                        x["attention_gradient_norm"] > 1e-8 for x in logs
                    ),
                    "pair_occurrences": 600 * len(i),
                    "prior_pair_occurrences": 600 * len(a),
                    "joint": net.projector.audit(delta),
                    "prior_KL": float(
                        net.prior(torch.tensor(delta, device=graph.device))
                    ),
                },
            )
    assert before == preserved_hashes()
    assert all(sha(path) == expected for path, expected in sources.items())
    write(
        out / "preservation_checks.json",
        {"passed": True, "unchanged_inputs": len(before) + len(sources)},
    )
    write(
        out / "runtime.json",
        {
            "seconds": time.perf_counter() - start,
            "mode": args.mode,
            "new_simulation_calls": 0,
            "upstream_pretraining_included": False,
            "new_PPO_updates": 0,
        },
    )


if __name__ == "__main__":
    main()
