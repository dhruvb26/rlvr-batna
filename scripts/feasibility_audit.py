"""Exact utility-feasibility audit of saved evaluations. Offline; no model calls.

For every evaluation scenario, enumerate the legal contract space and check
whether the learner's normalizing maximum is attainable when both parties must
receive at least a fraction q of their own maximum (q = 0, .2, .4). Then score
every saved episode against those feasible sets.

    .venv/bin/python scripts/feasibility_audit.py --output DIR

--cells names a JSON file holding {"cells": [...]}, one entry per saved
evaluation cell with panel, opponent, method, tau, seed, dataset and
episodes_file. Paths that contain logs/eval/ are resolved against this
repository. The default is the cell list of the paper's audit.
"""

import argparse
import gzip
import itertools
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.envs import _JI_COMPANIES, _JI_POSITIONS, _JI_WORKPLACES, get_env  # noqa: E402
from src.eval.harness import DEFAULT_DATA_PATHS  # noqa: E402
from src.eval.manifest import load_manifest  # noqa: E402

FLOORS = (0.0, 0.2, 0.4)
JI_ISSUES = ("Salary", "Position", "Company", "Workplace", "Weekly holiday")
SEED_KEYS = ("panel", "opponent", "method", "tau", "seed", "floor_fraction")
MACRO_METRICS = (
    "feasible_deal_rate",
    "infeasible_deal_rate",
    "feasible_conditional_gain_ratio",
    "feasible_conditional_nash_efficiency",
    "all_episode_nash_efficiency",
    "pareto_rate_among_feasible",
)


def read(path):
    return json.loads(Path(path).read_text())


def mean(values):
    return float(np.mean(values)) if len(values) else None


def local_path(path):
    """Resolve a saved absolute path against this checkout's logs/eval."""
    path = str(path)
    marker = "logs/eval/"
    return ROOT / path[path.index(marker):] if marker in path else Path(path)


def feasible_summary(points, mx, q):
    floors = np.array(mx) * q
    ok = (points >= floors - 1e-9).all(axis=1)
    f = points[ok]
    if not len(f):
        return dict(
            empty=True,
            learner_max=None,
            learner_gain_max=None,
            nash_max=None,
            legal_count=len(points),
            feasible_count=0,
        )
    m = float(f[:, 0].max())
    return dict(
        empty=False,
        learner_max=m,
        learner_gain_max=float(m - floors[0]),
        nash_max=float(np.prod(f - floors, axis=1).max()),
        legal_count=len(points),
        feasible_count=len(f),
    )


def legal_contracts(dataset, env, scenario):
    """Exact finite legal utility space; price offers use integer prices as the evaluator does."""
    if dataset in ("amazon", "craigslist"):
        # Only nonnegative joint utility prices needed. Any price outside violates zero participation.
        low = max(0, math.ceil(scenario["seller_cost"]))
        return [dict(price=p) for p in range(low, math.floor(scenario["buyer_budget"]) + 1)]
    if dataset == "casino":
        return list(env._all_allocations())
    if dataset == "dnd":
        return list(env._all_allocations(scenario))
    values = itertools.product(
        range(20, 51), _JI_POSITIONS, _JI_COMPANIES, _JI_WORKPLACES, range(2, 7)
    )
    return [dict(zip(JI_ISSUES, v)) for v in values]


def score_episodes(cells):
    pools = {
        d: get_env(d).load_scenarios(str(ROOT / p)) for d, p in DEFAULT_DATA_PATHS.items()
    }
    cache, audit, epstats = {}, [], []
    for index, c in enumerate(cells):
        ds = c["dataset"]
        env = get_env(ds)
        path = local_path(c["episodes_file"])
        manifest = load_manifest(path.parent.parent / "manifest.json", ds, env, pools[ds])
        entries = {e["episode_id"]: e for e in manifest["episodes"]}
        for ep in read(path):
            sc = pools[ds][entries[ep["episode_id"]]["scenario_index"]]
            lid, oid = ep["learner_agent_id"], ep["opponent_agent_id"]
            key = (ds, ep["scenario_id"], lid)
            if key not in cache:
                mx = [env.max_points(sc, lid), env.max_points(sc, oid)]
                assert min(mx) > 0
                allocs = legal_contracts(ds, env, sc)
                assert all(env.validate_deal(a, sc) for a in allocs)
                points = np.array(
                    [
                        [
                            env.compute_points(a, sc, lid),
                            env.compute_points(env.invert_alloc(a, sc), sc, oid),
                        ]
                        for a in allocs
                    ],
                    dtype=float,
                )
                regimes = {str(q): feasible_summary(points, mx, q) for q in FLOORS}
                audit.append(
                    dict(
                        dataset=ds,
                        scenario_id=ep["scenario_id"],
                        learner_role=lid,
                        current_denominators=mx,
                        enumerated_count=len(points),
                        enumeration_scope="zero-participation interval of integer prices"
                        if ds in ("amazon", "craigslist")
                        else "entire legal contract space",
                        legal_learner_max=float(points[:, 0].max()),
                        regimes=regimes,
                    )
                )
                cache[key] = (points, mx, regimes)
            points, mx, regimes = cache[key]
            u, v = ep["learner_points"], ep["opponent_points"]
            deal = ep["outcome"] == "deal"
            for q in FLOORS:
                f = regimes[str(q)]
                feasible = bool(deal and u >= q * mx[0] - 1e-9 and v >= q * mx[1] - 1e-9)
                gain = f["learner_gain_max"]
                ratio = (u - q * mx[0]) / gain if feasible and gain is not None and gain > 0 else None
                nash = f["nash_max"]
                ne = (
                    (u - q * mx[0]) * (v - q * mx[1]) / nash
                    if feasible and nash is not None and nash > 0
                    else None
                )
                if ratio is not None:
                    assert -1e-9 <= ratio <= 1 + 1e-9
                if ne is not None:
                    assert -1e-9 <= ne <= 1 + 1e-9
                dominated = None
                if q == 0 and feasible:
                    no_worse = (points[:, 0] >= u - 1e-9) & (points[:, 1] >= v - 1e-9)
                    better = (points[:, 0] > u + 1e-9) | (points[:, 1] > v + 1e-9)
                    dominated = bool(np.any(no_worse & better))
                epstats.append(
                    dict(
                        panel=c["panel"],
                        opponent=c["opponent"],
                        method=c["method"],
                        tau=c["tau"],
                        seed=c["seed"],
                        dataset=ds,
                        scenario_id=ep["scenario_id"],
                        episode_id=ep["episode_id"],
                        source=str(path),
                        floor_fraction=q,
                        nash_denominator_valid=nash is not None and nash > 0,
                        deal=deal,
                        feasible=feasible,
                        learner_points=u,
                        opponent_points=v,
                        current_br=ep["bargained_ratio"],
                        feasible_gain_ratio=ratio,
                        nash_product_efficiency=ne,
                        pareto_efficient=not dominated if dominated is not None else None,
                        empty_feasible_set=f["empty"],
                        denominator_zero=gain == 0,
                    )
                )
        if index % 75 == 0:
            print("Feasibility scored", index + 1, "/", len(cells), flush=True)
    return audit, epstats


def summarize(epstats):
    """Dataset/seed summaries, then equal-dataset macro means and checkpoint SDs."""
    grouped = defaultdict(list)
    keys = (*SEED_KEYS, "dataset")
    for e in epstats:
        grouped[tuple(e[k] for k in keys)].append(e)
    dsstats = []
    for key, rs in sorted(grouped.items()):
        deals = [r for r in rs if r["deal"]]
        good = [r for r in rs if r["feasible"]]
        ratios = [r["feasible_gain_ratio"] for r in good if r["feasible_gain_ratio"] is not None]
        nash = [r["nash_product_efficiency"] for r in good if r["nash_product_efficiency"] is not None]
        pareto = [r["pareto_efficient"] for r in good if r["pareto_efficient"] is not None]
        dsstats.append(
            dict(
                zip(keys, key),
                n=len(rs),
                deals=len(deals),
                feasible_deals=len(good),
                feasible_deal_rate=len(good) / len(rs),
                infeasible_deal_rate=(len(deals) - len(good)) / len(rs),
                feasible_conditional_gain_ratio=mean(ratios),
                feasible_conditional_nash_efficiency=mean(nash),
                nash_eligible_episodes=sum(r["nash_denominator_valid"] for r in rs),
                nash_eligible_deals=len(nash),
                all_episode_nash_efficiency=mean(
                    [
                        r["nash_product_efficiency"] if r["feasible"] else 0
                        for r in rs
                        if r["nash_denominator_valid"]
                    ]
                ),
                pareto_rate_among_feasible=mean(pareto),
                empty_scenarios=sum(r["empty_feasible_set"] for r in rs),
                zero_gain_denominators=sum(r["denominator_zero"] for r in rs),
            )
        )
    seedgroups = defaultdict(list)
    for d in dsstats:
        seedgroups[tuple(d[k] for k in SEED_KEYS)].append(d)
    seedstats = []
    for key, rows in sorted(seedgroups.items()):
        out = dict(zip(SEED_KEYS, key))
        out["n"] = sum(x["n"] for x in rows)
        for m in MACRO_METRICS:
            vals = [d[m] for d in rows]
            out["macro_" + m] = mean(vals) if all(v is not None for v in vals) else None
        seedstats.append(out)
    by_condition = defaultdict(list)
    condition_keys = ("panel", "opponent", "method", "tau", "floor_fraction")
    for s in seedstats:
        by_condition[tuple(s[k] for k in condition_keys)].append(s)
    summary = []
    for key, ss in sorted(by_condition.items()):
        out = dict(zip(condition_keys, key))
        for m in ss[0]:
            if not m.startswith("macro_"):
                continue
            vals = [s[m] for s in ss]
            out[m] = (
                dict(mean=mean(vals), sample_sd=st.stdev(vals) if len(vals) > 1 else None)
                if all(v is not None for v in vals)
                else None
            )
        summary.append(out)
    return dsstats, seedstats, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cells",
        default=str(ROOT / "ijpr-submission/statistics-feasibility-2026-10-04/cells.json"),
        help="JSON file with a 'cells' list",
    )
    parser.add_argument("--output", default="logs/feasibility", help="Output directory")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    audit, epstats = score_episodes(read(args.cells)["cells"])
    dsstats, seedstats, summary = summarize(epstats)
    result = dict(
        scenario_audit=audit,
        dataset_statistics=dsstats,
        seed_statistics=seedstats,
        summary=summary,
        episodes=len(epstats) // len(FLOORS),
    )
    (output / "feasibility_results.json").write_text(json.dumps(result, indent=2))
    with gzip.open(output / "episode_feasibility.jsonl.gz", "wt") as f:
        for e in epstats:
            f.write(json.dumps(e) + "\n")
    print(
        "Complete:",
        len(audit),
        "scenario-role utility spaces;",
        len(epstats) // len(FLOORS),
        "episodes",
    )


if __name__ == "__main__":
    main()
