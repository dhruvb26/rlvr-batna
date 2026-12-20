"""Paired statistics from saved evaluation logs; no inference or network calls.

Use ``python main.py stats --help``. Model aliases, source selection, seeds and
contrasts belong in YAML, while this module is independent of revision dates.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import yaml

METRICS = (
    "macro_all_episode_utility",
    "pooled_closure",
    "macro_deal_conditional_quality",
)
ASSIGNMENTS = (
    "learner_agent_id",
    "opponent_agent_id",
    "learner_goes_first",
    "persona",
)


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def episode_key(episode):
    sid, repeat = episode.get("scenario_id"), episode.get("repeat")
    if not isinstance(sid, str) or not sid or type(repeat) is not int or repeat < 0:
        raise ValueError("Statistics require stable scenario_id and repeat fields")
    return sid, repeat


def load_cell(path, meta):
    """Require the entire saved schedule, including failed negotiations."""
    failed = path.with_name("failed.json")
    if meta.get("failed_episodes") != 0 or (failed.exists() and read(failed)):
        raise ValueError(f"Execution failures or missing failure metadata: {path}")
    manifest = read(path.parent.parent / "manifest.json")
    if (
        manifest.get("dataset") != meta.get("dataset")
        or type(meta.get("economic_regulation")) is not bool
    ):
        raise ValueError(f"Missing or inconsistent dataset/regulation metadata: {path}")
    if digest(manifest) != meta.get("manifest_sha256"):
        raise ValueError(f"Manifest hash mismatch: {path}")
    raw = path.read_bytes()
    episodes = json.loads(raw)
    wanted = {episode_key(e): e for e in manifest["episodes"]}
    actual = {episode_key(e): e for e in episodes}
    if (
        not episodes
        or len(actual) != len(episodes)
        or len(wanted) != len(manifest["episodes"])
    ):
        raise ValueError(f"Empty or duplicate episodes: {path}")
    if actual.keys() != wanted.keys() or len(episodes) != meta.get(
        "scheduled_episodes"
    ):
        raise ValueError(f"Incomplete scenario coverage: {path}")
    # Repeated decodes of one scenario must not masquerade as independent clusters.
    if len({sid for sid, _ in actual}) != len(actual):
        raise ValueError(f"Only one decoding trial per scenario is supported: {path}")
    if not meta.get("protocol_version") or not meta.get("comparison_group"):
        raise ValueError(f"Missing protocol/comparison metadata: {path}")
    for key, episode in actual.items():
        if any(episode.get(k) != wanted[key].get(k) for k in ASSIGNMENTS):
            raise ValueError(f"Scenario assignments differ: {path}, {key}")
        if episode.get("protocol_version") != meta["protocol_version"] or episode.get(
            "economic_regulation"
        ) != meta.get("economic_regulation"):
            raise ValueError(f"Episode protocol or regulation mismatch: {path}")
        if episode.get("outcome") == "deal":
            score = episode.get("bargained_ratio")
            if not isinstance(score, (float, int)) or not math.isfinite(score):
                raise ValueError(f"Missing or nonfinite deal score: {path}, {key}")
    return actual, hashlib.sha256(raw).hexdigest()


def discover(log_dir, config, *, minimum_models=2):
    """Select named policies; reject duplicates rather than choosing a run by date."""
    root = Path(log_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Log directory does not exist: {root}")
    models = config.get("models", {})
    if len(models) < minimum_models:
        raise ValueError(
            f"Configure at least {minimum_models} model aliases and learner patterns"
        )
    paths = set()
    for pattern in config.get("sources", ["."]):
        if pattern == ".":
            selected = [root]
        elif Path(pattern).is_absolute():
            selected = [Path(pattern)]
        else:
            selected = list(root.glob(pattern))
        selected = [p for p in selected if p.is_dir()]
        if not selected:
            raise ValueError(
                f"Configured source does not exist under {root}: {pattern}"
            )
        for directory in selected:
            paths.update(p.resolve() for p in directory.rglob("metrics.json"))
    groups, sources = {}, []
    opponent_labels = config.get("opponents", {})
    for metrics_path in sorted(paths):
        meta = read(metrics_path)
        matches = []
        for name, spec in models.items():
            spec = {"pattern": spec} if isinstance(spec, str) else spec
            match = re.fullmatch(spec["pattern"], meta.get("learner", ""))
            if match:
                matches.append((name, spec, match))
        if not matches:
            continue
        if len(matches) != 1:
            raise ValueError(f"Ambiguous learner patterns: {metrics_path}")
        name, spec, match = matches[0]
        seed = spec.get("seed", match.groupdict().get("seed", meta.get("seed")))
        if seed is None:
            raise ValueError(
                f"Provide a named (?P<seed>...) pattern or explicit seed: {metrics_path}"
            )
        seed = int(seed)
        fixed_reference = spec.get("fixed_reference", False)
        if not fixed_reference and "seeds" in config and seed not in config["seeds"]:
            continue
        dataset = meta["dataset"]
        if "datasets" in config and dataset not in config["datasets"]:
            continue
        opponent = opponent_labels.get(meta["opponent"], meta["opponent"])
        if (
            "include_opponents" in config
            and opponent not in config["include_opponents"]
        ):
            continue
        key = opponent, name, seed, dataset
        if key in groups:
            raise ValueError(
                f"Duplicate policy/seed/dataset/opponent: {key}; narrow sources in YAML"
            )
        path = metrics_path.with_name("episodes.json")
        episodes, sha = load_cell(path, meta)
        # Keep the fields needed for pairing, not entire conversation transcripts.
        groups[key] = {
            "route": meta["opponent"],
            "episodes": {
                k: {f: e.get(f) for f in (*ASSIGNMENTS, "outcome", "bargained_ratio")}
                for k, e in episodes.items()
            },
            "signature": (
                meta["comparison_group"],
                meta["protocol_version"],
                meta.get("economic_regulation"),
                digest(meta.get("evaluation_settings")),
            ),
        }
        sources.append(
            {
                "opponent": opponent,
                "model": name,
                "seed": seed,
                "dataset": dataset,
                "path": str(path),
                "sha256": sha,
                "episodes": len(episodes),
                "protocol": meta["protocol_version"],
            }
        )
    if not groups:
        raise ValueError("No saved evaluations match the configured models")
    pool_routes(groups, config.get("opponent_routes", {}))
    return groups, sources


def pool_routes(groups, routes):
    """Treat one opponent served through another API route as the same opponent.

    ``routes`` maps a saved opponent label to the label whose cells it joins,
    such as the same model reached through a different gateway. Only the
    comparison group may differ; protocol, regulation and decoding must match.
    """
    for route, target in routes.items():
        for cell in groups.values():
            if cell["route"] != route:
                continue
            # Only the comparison group may differ from the target route's cells.
            matches = {
                g["signature"]
                for g in groups.values()
                if g["route"] == target and g["signature"][1:] == cell["signature"][1:]
            }
            if len(matches) != 1:
                raise ValueError(
                    f"Route {route} needs exactly one matching {target} signature, found {len(matches)}"
                )
            (cell["signature"],) = matches
            cell["pooled_route"] = route


def make_arrays(
    groups,
    opponent,
    reference,
    treatment,
    seeds,
    datasets,
    reference_seed=None,
    treatment_seed=None,
):
    arrays = []
    for dataset in sorted(datasets):
        seed_arrays = []
        common_ids = None
        common_signature = None
        common_assignments = None
        for seed in seeds:
            try:
                a = groups[
                    opponent,
                    reference,
                    seed if reference_seed is None else reference_seed,
                    dataset,
                ]
                b = groups[
                    opponent,
                    treatment,
                    seed if treatment_seed is None else treatment_seed,
                    dataset,
                ]
            except KeyError as exc:
                raise ValueError(f"Missing comparison cell: {exc.args[0]}") from exc
            if a["signature"] != b["signature"] or (
                common_signature is not None and a["signature"] != common_signature
            ):
                raise ValueError(
                    f"Incompatible protocol, opponent, regulation or decoding: {opponent}/{dataset}"
                )
            common_signature = a["signature"]
            a, b = a["episodes"], b["episodes"]
            if a.keys() != b.keys() or (
                common_ids is not None and a.keys() != common_ids
            ):
                raise ValueError(
                    f"Unmatched scenarios across policies or seeds: {opponent}/{dataset}"
                )
            common_ids = a.keys()
            assignments = {
                sid: tuple(e[k] for k in ASSIGNMENTS) for sid, e in a.items()
            }
            if common_assignments is not None and assignments != common_assignments:
                raise ValueError(
                    f"Scenario assignments differ across seeds: {opponent}/{dataset}"
                )
            common_assignments = assignments
            rows = []
            for sid in sorted(a):
                if any(a[sid][k] != b[sid][k] for k in ASSIGNMENTS):
                    raise ValueError(
                        f"Unmatched role/persona/first mover: {opponent}/{dataset}/{sid}"
                    )
                rows.append(
                    [
                        value
                        for e in (a[sid], b[sid])
                        for value in (
                            max(-1.0, min(1.0, e["bargained_ratio"]))
                            if e["outcome"] == "deal"
                            else 0.0,
                            int(e["outcome"] == "deal"),
                        )
                    ]
                )
            seed_arrays.append(rows)
        array = np.asarray(seed_arrays, dtype=float)
        if not (array[:, :, [1, 3]].sum(axis=1) > 0).all():
            raise ValueError(
                f"Conditional BR undefined: a policy has no deals in {opponent}/{dataset}"
            )
        arrays.append(array)
    return arrays


def holm(ps):
    order = np.argsort(ps)
    out = np.empty(len(ps))
    prev = 0
    for i, j in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = prev
    return out.tolist()


def seed_signflip(d):
    if len(d) > 16:
        raise ValueError("Exact seed tests support at most 16 seed pairs")
    d = np.array(d)
    observed = abs(d.mean())
    null = np.array(list(itertools.product([-1, 1], repeat=len(d)))) @ d / len(d)
    return float(np.mean(abs(null) >= observed - 1e-12))


def summarize_arrays(arrays):
    # Arrays are dataset x (seeds, cases, 4), columns utilityA, dealA, utilityB, dealB.
    means = np.array([a.mean(axis=1) for a in arrays])
    sizes = np.array([a.shape[1] for a in arrays])
    utility = (means[:, :, 2] - means[:, :, 0]).mean(axis=0)
    closure = np.average(means[:, :, 3] - means[:, :, 1], axis=0, weights=sizes)
    quality = (means[:, :, 2] / means[:, :, 3] - means[:, :, 0] / means[:, :, 1]).mean(
        axis=0
    )
    return np.array([utility, closure, quality])


def paired_test(arrays, rng, reps=20000):
    seed_d = summarize_arrays(arrays)
    obs = seed_d.mean(axis=1)
    extreme = np.zeros(3, dtype=int)
    total = sum(a.shape[1] for a in arrays)
    for start in range(0, reps, 250):
        n = min(250, reps - start)
        agg = np.zeros((n, 3))
        for arr in arrays:
            # One swap per scenario shared across all seed pairs: scenarios, not turns/seeds, are clusters.
            swaps = rng.integers(0, 2, (n, arr.shape[1])).astype(bool)
            sign = 1 - 2 * swaps
            diff = (arr[:, :, 2] - arr[:, :, 0]).mean(axis=0)
            dd = (arr[:, :, 3] - arr[:, :, 1]).mean(axis=0)
            agg[:, 0] += (sign @ diff / arr.shape[1]) / len(arrays)
            agg[:, 1] += sign @ dd / total
            ua = arr[:, :, 0][None, :, :]
            da = arr[:, :, 1][None, :, :]
            ub = arr[:, :, 2][None, :, :]
            db = arr[:, :, 3][None, :, :]
            sw = swaps[:, None, :]
            au = np.where(sw, ub, ua).sum(axis=2)
            ad = np.where(sw, db, da).sum(axis=2)
            bu = np.where(sw, ua, ub).sum(axis=2)
            bd = np.where(sw, da, db).sum(axis=2)
            assert (ad > 0).all() and (bd > 0).all()
            agg[:, 2] += (bu / bd - au / ad).mean(axis=1) / len(arrays)
        extreme += (abs(agg) >= abs(obs) - 1e-12).sum(axis=0)
    return obs, seed_d, (extreme + 1) / (reps + 1)


def bootstrap(arrays, rng, reps=4000):
    """Resample scenarios within dataset, sharing each draw across all seeds."""
    estimates = np.zeros((reps, 3))
    total = sum(a.shape[1] for a in arrays)
    for a in arrays:
        for start in range(0, reps, 200):
            stop = min(start + 200, reps)
            ix = rng.integers(0, a.shape[1], (stop - start, a.shape[1]))
            means = a[:, ix, :].mean(axis=2)  # seed, resample, outcome
            assert (means[:, :, (1, 3)] > 0).all()
            estimates[start:stop, 0] += (means[:, :, 2] - means[:, :, 0]).mean(
                axis=0
            ) / len(arrays)
            estimates[start:stop, 1] += (
                (means[:, :, 3] - means[:, :, 1]).mean(axis=0) * a.shape[1] / total
            )
            estimates[start:stop, 2] += (
                means[:, :, 2] / means[:, :, 3] - means[:, :, 0] / means[:, :, 1]
            ).mean(axis=0) / len(arrays)
    return np.quantile(estimates, [0.025, 0.975], axis=0).T


def decomposition(arrays):
    """Accounting identity on matched scenarios; not causal mediation."""
    values = []
    for a in arrays:
        u, da, v, db = (a[:, :, i] for i in range(4))
        both = np.where((da == 1) & (db == 1), v - u, 0).mean()
        lost = np.where((da == 1) & (db == 0), -u, 0).mean()
        gained = np.where((da == 0) & (db == 1), v, 0).mean()
        values.append([both, lost, gained])
    both, lost, gained = np.mean(values, axis=0)
    return {
        "both_deal": float(both),
        "lost_deals": float(lost),
        "gained_deals": float(gained),
        "net": float(both + lost + gained),
    }


def print_results(result):
    """Print complete numeric results without report files or truncated tables."""
    print(
        f"{len(result['tests'])} tests in one Holm family; {len(result['sources'])} saved cells."
    )
    metric_names = {
        "macro_all_episode_utility": "Utility",
        "pooled_closure": "Deal rate (pp)",
        "macro_deal_conditional_quality": "Conditional BR",
    }
    previous = None
    for test in result["tests"]:
        scope = ", ".join(test.get("datasets", []))
        key = test["opponent"], test["reference"], test["treatment"], scope
        if key != previous:
            print(
                f"\n{test['opponent']}: {test['treatment']} - {test['reference']}"
                + (f" [{scope}]" if scope else "")
            )
            previous = key
        scale = 100 if test["metric"] == "pooled_closure" else 1
        lo, hi = (x * scale for x in test["scenario_bootstrap_ci95"])
        seed_p = test["seed_exact_signflip_p"]
        seed_text = "N/A (fixed baseline)" if seed_p is None else f"{seed_p:.4f}"
        print(
            f"  {metric_names[test['metric']]}: {test['delta'] * scale:+.6f}; "
            f"95% CI [{lo:.6f}, {hi:.6f}]; raw p={test['scenario_permutation_p']:.6f}; "
            f"Holm p={test['scenario_holm_p']:.6f}; exact seed p={seed_text}"
        )
    print("\nMatched-scenario accounting (not causal effects):")
    for item in result["decompositions"]:
        scope = ", ".join(item.get("datasets", []))
        print(
            f"  {item['opponent']}: {item['treatment']} - {item['reference']}"
            f"{f' [{scope}]' if scope else ''}: "
            f"both={item['both_deal']:+.6f}, lost={item['lost_deals']:+.6f}, "
            f"gained={item['gained_deals']:+.6f}, net={item['net']:+.6f}"
        )
    print(
        "Intervals are unadjusted and conditional on saved evaluations; fixed baselines have no training-seed test."
    )
    for unavailable in result["skipped_comparisons"]:
        print(f"Unavailable: {unavailable}")


FAMILY_EXTENSIONS = {"add_sources": "sources", "add_models": "models", "add_opponents": "opponents"}


def family_configs(config):
    """Yield (name, config) for the top-level family and each listed family.

    Every family is its own Holm correction family. A family inherits the
    top-level settings; its keys replace them, except add_sources (appended),
    add_models and add_opponents (merged).
    """
    base = {k: v for k, v in config.items() if k not in ("families", "name")}
    yield config.get("name", "main"), base
    for family in config.get("families", []):
        merged = dict(base)
        for key, value in family.items():
            if key == "name":
                continue
            if key in FAMILY_EXTENSIONS:
                target = FAMILY_EXTENSIONS[key]
                current = merged.get(target, [] if key == "add_sources" else {})
                merged[target] = current + value if key == "add_sources" else {**current, **value}
            else:
                merged[key] = value
        yield family["name"], merged


def run_statistics(
    log_dir="logs/eval",
    config_path="configs/stats.yaml",
    output_dir="logs/stats",
    permutations=20000,
    bootstrap_reps=4000,
    families=None,
):
    """Run every configured family; each gets its own Holm correction and folder.

    A config without ``families`` writes to output_dir itself, as before.
    ``families`` limits the run to the named families.
    """
    config = yaml.safe_load(Path(config_path).read_text())
    if "families" not in config:
        if families:
            raise ValueError("--family needs a config with a families list")
        return run_family(config, log_dir, output_dir, permutations, bootstrap_reps)
    configured = dict(family_configs(config))
    unknown = sorted(set(families or ()) - set(configured))
    if unknown:
        raise ValueError(f"Unknown families {unknown}; configured: {sorted(configured)}")
    results = {}
    for name, family in configured.items():
        if families and name not in families:
            continue
        print(f"\n=== Family {name} ===", flush=True)
        results[name] = run_family(
            family, log_dir, Path(output_dir) / name, permutations, bootstrap_reps
        )
    return results


def run_family(config, log_dir, output_dir, permutations=20000, bootstrap_reps=4000):
    if permutations < 1 or bootstrap_reps < 1:
        raise ValueError("Resampling counts must be positive")
    metrics = config.get("metrics", list(METRICS))
    if not metrics or any(m not in METRICS for m in metrics):
        raise ValueError(f"metrics must be a nonempty subset of {METRICS}")
    per_dataset = config.get("per_dataset", False)
    groups, sources = discover(log_dir, config)
    print(
        f"Loaded {len(sources)} saved dataset cells; computing paired statistics.",
        flush=True,
    )
    seeds = sorted(config.get("seeds", {k[2] for k in groups}))
    datasets = sorted(config.get("datasets", {k[3] for k in groups}))
    # Per-dataset families test each dataset separately, in the listed order.
    dataset_sets = (
        [[d] for d in config.get("datasets", datasets)] if per_dataset else [datasets]
    )
    if not seeds or not datasets:
        raise ValueError("At least one seed and dataset are required")
    batches = config.get("batches", [{"comparisons": config.get("comparisons", [])}])
    tests, decompositions, skipped, seen = [], [], [], set()
    for batch in batches:
        rng = np.random.default_rng(batch.get("permutation_seed", 20261005))
        brng = np.random.default_rng(batch.get("bootstrap_seed", 20261009))
        for opponent in sorted({k[0] for k in groups}):
            available = {k[1] for k in groups if k[0] == opponent}
            for comparison in batch["comparisons"]:
                reference, treatment = comparison["reference"], comparison["treatment"]
                if (
                    comparison.get("opponents") is not None
                    and opponent not in comparison["opponents"]
                ):
                    continue
                if (
                    reference not in config["models"]
                    or treatment not in config["models"]
                    or reference == treatment
                ):
                    raise ValueError(f"Invalid comparison: {comparison}")
                if reference not in available or treatment not in available:
                    skipped.append(
                        f"{opponent}: {treatment} − {reference}; policy absent"
                    )
                    continue
                key = opponent, reference, treatment
                if key in seen:
                    raise ValueError(
                        f"Duplicate comparison in correction family: {key}"
                    )
                seen.add(key)
                reference_spec = config["models"][reference]
                fixed_reference = isinstance(
                    reference_spec, dict
                ) and reference_spec.get("fixed_reference", False)
                reference_seed = reference_spec["seed"] if fixed_reference else None
                treatment_spec = config["models"][treatment]
                fixed_treatment = isinstance(
                    treatment_spec, dict
                ) and treatment_spec.get("fixed_reference", False)
                treatment_seed = treatment_spec["seed"] if fixed_treatment else None
                comparison_seeds = (
                    [treatment_seed] if fixed_reference and fixed_treatment else seeds
                )
                for dataset_set in dataset_sets:
                    arrays = make_arrays(
                        groups,
                        opponent,
                        reference,
                        treatment,
                        comparison_seeds,
                        dataset_set,
                        reference_seed=reference_seed,
                        treatment_seed=treatment_seed,
                    )
                    observed, seed_d, ps = paired_test(arrays, rng, reps=permutations)
                    ci = bootstrap(arrays, brng, reps=bootstrap_reps)
                    contribution = decomposition(arrays)
                    if not math.isclose(contribution["net"], observed[0], abs_tol=1e-12):
                        raise ValueError(
                            "Decomposition does not reconcile with utility difference"
                        )
                    scope = {"datasets": dataset_set} if per_dataset else {}
                    decompositions.append(
                        {
                            "opponent": opponent,
                            **scope,
                            "reference": reference,
                            "treatment": treatment,
                            **contribution,
                        }
                    )
                    for i, metric in enumerate(METRICS):
                        if metric not in metrics:
                            continue
                        tests.append(
                            {
                                "opponent": opponent,
                                **scope,
                                "reference": reference,
                                "treatment": treatment,
                                "metric": metric,
                                "delta": float(observed[i]),
                                "seed_differences": seed_d[i].tolist(),
                                "seed_difference_sample_sd": float(
                                    np.std(seed_d[i], ddof=1)
                                )
                                if len(comparison_seeds) > 1
                                else None,
                                "scenario_permutation_p": float(ps[i]),
                                "seed_exact_signflip_p": None
                                if fixed_reference or fixed_treatment
                                else seed_signflip(seed_d[i]),
                                "reference_mode": "fixed_evaluation"
                                if fixed_reference
                                else "paired_training_seeds",
                                "reference_seeds": [reference_seed]
                                if fixed_reference
                                else seeds,
                                "treatment_seeds": [treatment_seed]
                                if fixed_treatment
                                else seeds,
                                "treatment_mode": "fixed_evaluation"
                                if fixed_treatment
                                else "paired_training_seeds",
                                "scenario_bootstrap_ci95": ci[i].tolist(),
                            }
                        )
    if not tests:
        raise ValueError("No requested comparisons are available")
    expected = config.get("expected_test_count")
    if expected is not None and len(tests) != expected:
        raise ValueError(
            f"Incomplete test family: expected {expected}, found {len(tests)}"
        )
    for test, adjusted in zip(
        tests, holm([t["scenario_permutation_p"] for t in tests])
    ):
        test["scenario_holm_p"] = adjusted
    result = {
        "log_dir": str(Path(log_dir).resolve()),
        "config": config,
        "seeds": seeds,
        "datasets": datasets,
        "permutation_replicates": permutations,
        "bootstrap_replicates": bootstrap_reps,
        "holm_family_size": len(tests),
        "per_dataset": per_dataset,
        "pooled_route_cells": sorted(
            [list(k) for k, g in groups.items() if "pooled_route" in g]
        ),
        "sources": sources,
        "tests": tests,
        "decompositions": decompositions,
        "skipped_comparisons": skipped,
    }
    output = Path(output_dir)
    if any(output.resolve().is_relative_to(Path(s["path"]).parent) for s in sources):
        raise ValueError("Output directory must not overwrite an input cell")
    output.mkdir(parents=True, exist_ok=True)
    (output / "statistical_tests.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print_results(result)
    print(
        f"Saved {len(tests)} tests and {len(decompositions)} decompositions to {output}"
    )
    return result
