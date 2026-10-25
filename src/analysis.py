"""Replay saved negotiations for descriptive behavior and JI failure analysis.

No model calls. Use ``python main.py analysis --help``. Selection uses the same
source/model/seed schema as the paired statistics command.
"""

from __future__ import annotations

import gzip
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from src.envs import _JI_COMPANIES, _JI_POSITIONS, _JI_WORKPLACES, get_env
from src.eval.harness import DEFAULT_DATA_PATHS
from src.eval.manifest import load_manifest
from src.eval.runner import extract_section, strip_think_block
from src.protocol import parse_response
from src.stats import ASSIGNMENTS, discover, read


def mean(values):
    return statistics.mean(values) if values else None


def check(condition, message):
    if not condition:
        raise ValueError(message)


def clip(value):
    return max(-1.0, min(1.0, value))


def replay_episode(ep, entry, dataset, env, scenario, maxima):
    """Score the offers actually encountered, including regulated replacements.

    A response needs an active partner offer at the START of the learner turn.
    A terminal offer without a subsequent learner turn is never a declined offer.
    """
    lid, oid = ep["learner_agent_id"], ep["opponent_agent_id"]
    check(
        all(
            ep[k] == entry[k]
            for k in (*ASSIGNMENTS, "scenario_id", "repeat", "episode_id")
        ),
        f"Manifest assignments differ: {ep['episode_id']}",
    )
    messages = {
        w: [m for m in ep[w + "_messages"] if m["role"] == "assistant"]
        for w in ("learner", "opponent")
    }
    indices, actions, checks = Counter(), Counter(), Counter()
    pending, owner, replayed = None, None, None
    offers, responses, trace, events, rejects = [], [], [], [], 0
    history, streaks, reject_events = defaultdict(list), Counter(), []
    textual_history, textual_events = defaultdict(list), []

    def scores(alloc, speaker):
        learner_alloc = (
            alloc if speaker == "learner" else env.invert_alloc(alloc, scenario)
        )
        opponent_alloc = env.invert_alloc(learner_alloc, scenario)
        points = [
            env.compute_points(learner_alloc, scenario, lid),
            env.compute_points(opponent_alloc, scenario, oid),
        ]
        return points, [points[0] / maxima[lid], points[1] / maxima[oid]]

    for t in range(ep["num_turns"]):
        who = "learner" if (t % 2 == 0) == ep["learner_goes_first"] else "opponent"
        check(indices[who] < len(messages[who]), "Missing assistant message")
        msg = messages[who][indices[who]]
        indices[who] += 1
        active = pending is not None and owner != who
        parsed = parse_response(msg["content"], env, scenario, active)
        kind = parsed.kind or "INVALID"
        # The evaluator's saved diagnostic compares raw Action strings and
        # includes past malformed submit text. Reproduce that diagnostic
        # separately; the handoff analysis counts identical VALID contracts.
        raw_action = extract_section(strip_think_block(msg["content"]), "Action")
        if raw_action and "[SUBMIT_DEAL]" in raw_action:
            textual_history[who].append(raw_action)
        if (
            not parsed.error
            and kind == "SUBMIT_DEAL"
            and len(textual_history[who]) >= 3
            and len(set(textual_history[who][-3:])) == 1
        ):
            textual_events.append({"turn": t + 1, "speaker": who})
        checks["assistant_turns"] += 1
        checks["parser_validity_mismatches"] += bool(
            msg.get("format_ok", not parsed.error)
        ) != bool(not parsed.error)
        rec = {"turn": t + 1, "speaker": who, "kind": kind, "error": parsed.error}
        if active:
            _, normalized = scores(pending, owner)
            rec.update(
                pending_learner_rho=normalized[0], pending_opponent_rho=normalized[1]
            )
            if who == "learner":
                responses.append({"rho": normalized[0], "kind": kind, "turn": t + 1})
        if who == "learner":
            actions[kind] += 1
        if parsed.error or kind in ("REJECT_DEAL", "WALK_AWAY"):
            rejects += kind == "REJECT_DEAL" and not parsed.error
            pending, owner = None, None
        elif kind == "SUBMIT_DEAL":
            pending, owner = env.parse_deal(parsed.action), who
            _, normalized = scores(pending, owner)
            rec.update(
                contract=pending, learner_rho=normalized[0], opponent_rho=normalized[1]
            )
            if who == "learner":
                offers.append(
                    {"rho": normalized[0], "opponent_rho": normalized[1], "turn": t + 1}
                )
            history[who].append(pending)
            if (
                len(history[who]) >= 3
                and history[who][-1] == history[who][-2] == history[who][-3]
            ):
                events.append({"turn": t + 1, "speaker": who, "contract": pending})
        elif kind == "ACCEPT_DEAL":
            check(active, "Acceptance without active partner offer")
            replayed, _ = scores(pending, owner)
            check(t == ep["num_turns"] - 1, "Conversation continued after agreement")
        streaks[who] = (
            streaks[who] + 1 if kind == "REJECT_DEAL" and not parsed.error else 0
        )
        if streaks[who] >= 2:
            reject_events.append(
                {
                    "turn": t + 1,
                    "speaker": who,
                    "consecutive_own_turn_rejects": streaks[who],
                }
            )
        trace.append(rec)
    check(
        all(indices[w] == len(messages[w]) for w in messages),
        "Extra assistant messages",
    )
    check(
        checks["parser_validity_mismatches"] == 0,
        "Saved format flags differ from replay",
    )
    deal = ep["outcome"] == "deal"
    if deal:
        check(
            replayed is not None
            and all(
                math.isclose(x, y, abs_tol=1e-6)
                for x, y in zip(replayed, [ep["learner_points"], ep["opponent_points"]])
            ),
            "Replay differs from saved agreement utilities",
        )
        check(
            math.isclose(
                ep["learner_points"] / maxima[lid],
                ep["bargained_ratio"],
                abs_tol=0.000051,
            ),
            "Normalized deal utility differs from saved BR",
        )
        checks["deals_replayed"] += 1
    else:
        check(replayed is None, "Saved non-deal replays as an agreement")
    if dataset == "ji":
        stored = {
            (e["turn_index"] + 1, e["speaker"])
            for e in ep.get("repeated_offer_events", [])
        }
        canonical = {(e["turn"], e["speaker"]) for e in events}
        checks.update(
            stored_repeat_events=len(stored),
            canonical_repeat_events=len(canonical),
            stored_only_repeat_events=len(stored - canonical),
            canonical_only_repeat_events=len(canonical - stored),
        )
        textual = {(e["turn"], e["speaker"]) for e in textual_events}
        checks.update(
            textual_repeat_events=len(textual),
            stored_not_reproduced_repeat_events=len(stored - textual),
            reproduced_not_stored_repeat_events=len(textual - stored),
            repetition_definition_difference_episodes=int(stored != canonical),
        )
        if "repeated_offer_events" in ep:
            check(
                stored == textual,
                "Saved textual JI repetition events differ from replay",
            )
    return {
        "dataset": dataset,
        "scenario_id": ep["scenario_id"],
        "repeat": ep["repeat"],
        "episode_id": ep["episode_id"],
        "learner_role": lid,
        "first": ep["learner_goes_first"],
        "persona": ep["persona"],
        "deal": deal,
        "outcome": ep["outcome"],
        "terminator": ep["who_terminated"],
        "rho": ep["bargained_ratio"],
        "turns": ep["num_turns"],
        "offers": offers,
        "responses": responses,
        "actions": dict(actions),
        "learner_turns": ep["learner_total_turns"],
        "learner_invalid": ep["learner_total_turns"] - ep["learner_format_ok"],
        "opponent_turns": ep["opponent_total_turns"],
        "opponent_invalid": ep["opponent_total_turns"] - ep["opponent_format_ok"],
        "interventions": len(ep.get("regulation_interventions", [])),
        "literal_rejects": rejects,
        "canonical_repeat_events": events,
        "textual_repeat_events": textual_events if dataset == "ji" else [],
        "stored_repeat_events": ep.get("repeated_offer_events", [])
        if dataset == "ji"
        else [],
        "reject_streak_events": reject_events,
        "trace": trace if dataset == "ji" else [],
    }, checks


def behavior_metrics(rows):
    deals = [r for r in rows if r["deal"]]
    offers = [r for r in rows if r["offers"]]
    multiple = [r for r in offers if len(r["offers"]) >= 2]
    starts = [r for r in offers if r["first"]]
    responses = [a for r in rows for a in r["responses"]]
    bins = {}
    for name, lo, hi in [
        ("negative", -math.inf, 0),
        ("0_to_0.4", 0, 0.4),
        ("0.4_to_0.6", 0.4, 0.6),
        ("0.6_plus", 0.6, math.inf),
    ]:
        selected = [a for a in responses if lo <= a["rho"] < hi]
        bins[name] = {
            "n": len(selected),
            "actions": dict(Counter(a["kind"] for a in selected)),
        }
    return {
        "n": len(rows),
        "deals": len(deals),
        "conditional_br": mean([clip(r["rho"]) for r in deals]),
        "all_episode_br": mean([clip(r["rho"]) if r["deal"] else 0 for r in rows]),
        "deal_rate": len(deals) / len(rows),
        "low_quality_deal_rate": sum(r["rho"] < 0.4 for r in deals) / len(rows),
        "negative_deal_rate": sum(r["rho"] < 0 for r in deals) / len(rows),
        "learner_format_failure_rate": sum(r["learner_invalid"] for r in rows)
        / sum(r["learner_turns"] for r in rows),
        "opponent_format_failure_rate": (
            sum(r["opponent_invalid"] for r in rows)
            / sum(r["opponent_turns"] for r in rows)
        )
        if sum(r["opponent_turns"] for r in rows)
        else None,
        "first_proposal_own": mean([r["offers"][0]["rho"] for r in offers]),
        "first_proposal_opponent": mean(
            [r["offers"][0]["opponent_rho"] for r in offers]
        ),
        "opening_own_when_starts": mean([r["offers"][0]["rho"] for r in starts]),
        "concession_first_last": mean(
            [r["offers"][0]["rho"] - r["offers"][-1]["rho"] for r in multiple]
        ),
        "proposal_episodes": len(offers),
        "multiple_proposal_episodes": len(multiple),
        "learner_starts_proposal_episodes": len(starts),
        "own_proposal_closed_rate": sum(r["terminator"] == "opponent" for r in deals)
        / len(rows),
        "learner_accept_closed_rate": sum(r["terminator"] == "learner" for r in deals)
        / len(rows),
        "failed_with_declined_offer_ge04": sum(
            not r["deal"]
            and any(
                a["rho"] >= 0.4 and a["kind"] != "ACCEPT_DEAL" for a in r["responses"]
            )
            for r in rows
        )
        / len(rows),
        "accepted_own_proposal_br": mean(
            [clip(r["rho"]) for r in deals if r["terminator"] == "opponent"]
        ),
        "accepted_opponent_proposal_br": mean(
            [clip(r["rho"]) for r in deals if r["terminator"] == "learner"]
        ),
        "first_proposal_both_nonnegative": mean(
            [
                int(r["offers"][0]["rho"] >= 0 and r["offers"][0]["opponent_rho"] >= 0)
                for r in offers
            ]
        ),
        "response_bins": bins,
        "actions": dict(sum((Counter(r["actions"]) for r in rows), Counter())),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "regulation_interventions": sum(r["interventions"] for r in rows),
    }


MACRO_METRICS = (
    "conditional_br",
    "all_episode_br",
    "first_proposal_own",
    "first_proposal_opponent",
    "opening_own_when_starts",
    "concession_first_last",
    "own_proposal_closed_rate",
    "learner_accept_closed_rate",
    "failed_with_declined_offer_ge04",
    "low_quality_deal_rate",
    "negative_deal_rate",
    "accepted_own_proposal_br",
    "accepted_opponent_proposal_br",
    "first_proposal_both_nonnegative",
)


def aggregate_behavior(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["panel"], row["opponent"], row["model"], row["seed"]].append(row)
    seeds, datasets, summary = [], [], []
    for key, selected in sorted(groups.items()):
        meta = dict(zip(("panel", "opponent", "model", "seed"), key))
        ds = {
            d: behavior_metrics([r for r in selected if r["dataset"] == d])
            for d in sorted({r["dataset"] for r in selected})
        }
        pooled = behavior_metrics(selected)
        record = {**meta, "n": len(selected)}
        for metric in MACRO_METRICS:
            values = [m[metric] for m in ds.values()]
            record["macro_" + metric] = (
                mean(values) if all(v is not None for v in values) else None
            )
        for metric in (
            "deal_rate",
            "learner_format_failure_rate",
            "opponent_format_failure_rate",
        ):
            record["pooled_" + metric] = pooled[metric]
        seeds.append(record)
        datasets.extend({**meta, "dataset": d, **metrics} for d, metrics in ds.items())
    for key in sorted({(s["panel"], s["opponent"], s["model"]) for s in seeds}):
        selected = [s for s in seeds if (s["panel"], s["opponent"], s["model"]) == key]
        record = dict(zip(("panel", "opponent", "model"), key))
        record["seeds"] = [s["seed"] for s in selected]
        for metric in selected[0]:
            if metric.startswith(("macro_", "pooled_")):
                values = [s[metric] for s in selected]
                record[metric] = (
                    {
                        "mean": mean(values),
                        "sample_sd": statistics.stdev(values)
                        if len(values) > 1
                        else None,
                    }
                    if all(v is not None for v in values)
                    else None
                )
        summary.append(record)
    return {
        "summary": summary,
        "seed_statistics": seeds,
        "dataset_statistics": datasets,
    }


def scenario_conflict(env, scenarios):
    allocations = [
        dict(
            zip(
                ("Salary", "Position", "Company", "Workplace", "Weekly holiday"), values
            )
        )
        for values in itertools.product(
            range(20, 51), _JI_POSITIONS, _JI_COMPANIES, _JI_WORKPLACES, range(2, 7)
        )
    ]
    difficulty = []
    for sid, scenario in sorted(scenarios.items()):
        points = np.array(
            [
                [
                    env.compute_points(a, scenario, "worker"),
                    env.compute_points(a, scenario, "recruiter"),
                ]
                for a in allocations
            ],
            dtype=float,
        )
        maxima = points.max(axis=0)
        normalized = points / maxima
        balanced = float(normalized.min(axis=1).max())
        difficulty.append(
            {
                "scenario_id": sid,
                "maxima": maxima.tolist(),
                "max_mutual_normalized_utility": balanced,
                "conflict": 1 - balanced,
                "both_ge04_fraction": float(
                    np.mean((normalized >= 0.4 - 1e-12).all(axis=1))
                ),
                "both_ge06_fraction": float(
                    np.mean((normalized >= 0.6 - 1e-12).all(axis=1))
                ),
                "enumerated_contracts": len(points),
            }
        )
    bounds = np.quantile([d["conflict"] for d in difficulty], [1 / 3, 2 / 3]).tolist()
    for d in difficulty:
        d.update(
            stratum="lower"
            if d["conflict"] <= bounds[0]
            else "middle"
            if d["conflict"] <= bounds[1]
            else "higher",
            cutpoints=bounds,
        )
    return difficulty


def ji_metrics(rows):
    deals = [r for r in rows if r["deal"]]
    failed = [r for r in rows if not r["deal"]]
    result = {
        "n": len(rows),
        "deals": len(deals),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "failure_terminators": dict(
            Counter(r["terminator"] or "turn_limit" for r in failed)
        ),
        "conditional_br": mean([r["rho"] for r in deals]),
        "all_episode_br": mean([r["rho"] if r["deal"] else 0 for r in rows]),
        "deal_rate": len(deals) / len(rows),
        "deals_below04": sum(r["rho"] < 0.4 for r in deals),
        "deals_below06": sum(r["rho"] < 0.6 for r in deals),
        "mean_turns": mean([r["turns"] for r in rows]),
        **{
            name: sum(r[name] for r in rows)
            for name in (
                "learner_invalid",
                "opponent_invalid",
                "learner_turns",
                "opponent_turns",
            )
        },
        "repeat_episodes": sum(bool(r["canonical_repeat_events"]) for r in rows),
        "failed_repeat_episodes": sum(
            bool(r["canonical_repeat_events"]) for r in failed
        ),
        "repeated_learner_episodes": sum(
            any(e["speaker"] == "learner" for e in r["canonical_repeat_events"])
            for r in rows
        ),
        "repeated_opponent_episodes": sum(
            any(e["speaker"] == "opponent" for e in r["canonical_repeat_events"])
            for r in rows
        ),
        "literal_reject_episodes": sum(r["literal_rejects"] > 0 for r in rows),
        "two_literal_reject_episodes": sum(r["literal_rejects"] >= 2 for r in rows),
        "literal_reject_turns": sum(r["literal_rejects"] for r in rows),
        "reject_streak_episodes": sum(bool(r["reject_streak_events"]) for r in rows),
        "failed_reject_streak_episodes": sum(
            bool(r["reject_streak_events"]) for r in failed
        ),
        "failed_declined_ge04": sum(
            any(a["rho"] >= 0.4 and a["kind"] != "ACCEPT_DEAL" for a in r["responses"])
            for r in failed
        ),
        "failed_declined_ge06": sum(
            any(a["rho"] >= 0.6 and a["kind"] != "ACCEPT_DEAL" for a in r["responses"])
            for r in failed
        ),
        "learner_accepted_deals": sum(r["terminator"] == "learner" for r in deals),
        "own_offer_accepted_deals": sum(r["terminator"] == "opponent" for r in deals),
    }
    result["loop_onsets"] = {}
    for name, field in [
        ("repeated_offer", "canonical_repeat_events"),
        ("reject_streak", "reject_streak_events"),
    ]:
        onsets = [r["trace"][r[field][0]["turn"] - 1] for r in rows if r[field]]
        values = [
            t["pending_learner_rho"]
            if t["speaker"] == "learner"
            else t["pending_opponent_rho"]
            for t in onsets
            if "pending_learner_rho" in t
        ]
        result["loop_onsets"][name] = {
            "episodes": len(onsets),
            "with_active_partner_offer": len(values),
            "below04": sum(v < 0.4 for v in values),
            "from04_to06": sum(0.4 <= v < 0.6 for v in values),
            "ge06": sum(v >= 0.6 for v in values),
        }
    responses = [a for r in rows for a in r["responses"]]
    result["response_bins"] = {}
    for label, lo, hi in [
        ("below04", -math.inf, 0.4),
        ("04_to06", 0.4, 0.6),
        ("ge06", 0.6, math.inf),
    ]:
        selected = [a for a in responses if lo <= a["rho"] < hi]
        result["response_bins"][label] = {
            "n": len(selected),
            "actions": dict(Counter(a["kind"] for a in selected)),
        }
    return result


def aggregate_ji(rows, difficulty):
    diff = {d["scenario_id"]: d for d in difficulty}
    for r in rows:
        r.update(
            stratum=diff[r["scenario_id"]]["stratum"],
            conflict=diff[r["scenario_id"]]["conflict"],
        )
    seeds, summaries, strata = [], [], []
    groups = defaultdict(list)
    for r in rows:
        groups[r["panel"], r["opponent"], r["model"]].append(r)
    for key, selected in sorted(groups.items()):
        meta = dict(zip(("panel", "opponent", "model"), key))
        ss = [
            {
                **meta,
                "seed": seed,
                **ji_metrics([r for r in selected if r["seed"] == seed]),
            }
            for seed in sorted({r["seed"] for r in selected})
        ]
        seeds.extend(ss)
        summary = {**meta, **ji_metrics(selected), "seeds": [s["seed"] for s in ss]}
        summary["seed_statistics"] = {}
        for metric in ("conditional_br", "all_episode_br", "deal_rate"):
            values = [s[metric] for s in ss]
            summary["seed_statistics"][metric] = (
                {
                    "mean": mean(values),
                    "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                }
                if all(v is not None for v in values)
                else None
            )
        summaries.append(summary)
        for band in ("lower", "middle", "higher"):
            subset = [r for r in selected if r["stratum"] == band]
            if subset:
                strata.append({**meta, "stratum": band, **ji_metrics(subset)})
    return {
        "episodes": len(rows),
        "unique_scenarios": len(difficulty),
        "seed_statistics": seeds,
        "summary": summaries,
        "strata": strata,
        "definitions": {
            "conflict": "1 - max over legal contracts of min(worker normalized utility, recruiter normalized utility)",
            "strata": "Empirical tertiles over unique selected scenarios, ties kept together; boundaries do not depend on outcomes",
            "repetition": "Three successive valid proposals by the same speaker with identical parsed terms; intervening non-proposal actions do not reset proposal history",
            "reject_streak": "At least two consecutive own turns with valid REJECT_DEAL actions; partner turns intervene",
            "below04": "Diagnostic utility cutoff, not a JI training threshold or measured outside option",
            "scope": "Descriptive; overlapping failure diagnostics are not causal explanations or significance tests",
        },
    }


def print_analysis(behavior, ji):
    if behavior:
        print(
            "\nBehavior: equal-dataset, then equal-seed means; response counts pool turns."
        )
        print(
            "Panel | Opponent | Learner | Own proposal closed % | Accept [0,.4) | Counteroffer [0,.4)"
        )
        for s in behavior["summary"]:
            ds = [
                d
                for d in behavior["dataset_statistics"]
                if (d["panel"], d["opponent"], d["model"])
                == (s["panel"], s["opponent"], s["model"])
            ]
            bins = [d["response_bins"]["0_to_0.4"] for d in ds]
            n = sum(b["n"] for b in bins)
            a = sum(b["actions"].get("ACCEPT_DEAL", 0) for b in bins)
            c = sum(b["actions"].get("SUBMIT_DEAL", 0) for b in bins)
            print(
                f"{s['panel']} | {s['opponent']} | {s['model']} | {100 * s['macro_own_proposal_closed_rate']['mean']:.2f} | {a}/{n} | {c}/{n}"
            )
    if ji:
        print(
            f"\nJI conflict cutpoints: {ji['cutpoints']}; scenarios: {ji['scenario_groups']}"
        )
        print(
            "\nJI: pooled episode counts; agreement and utility averaged equally across seeds."
        )
        print(
            "Panel | Opponent | Learner | Episodes | Timeouts | Walks | Repeat (failed) | Reject streak (failed) | Failed declined >=.6"
        )
        for s in ji["summary"]:
            walks = s["failure_terminators"].get("learner", 0) + s[
                "failure_terminators"
            ].get("opponent", 0)
            print(
                f"{s['panel']} | {s['opponent']} | {s['model']} | {s['n']} | {s['outcomes'].get('max_turns', 0)} | {walks} | {s['repeat_episodes']} ({s['failed_repeat_episodes']}) | {s['reject_streak_episodes']} ({s['failed_reject_streak_episodes']}) | {s['failed_declined_ge06']}"
            )


def run_analysis(
    *,
    log_dir="logs/eval",
    config_path="configs/stats.yaml",
    output_dir="logs/analysis",
    kind="all",
):
    check(kind in ("all", "ji", "behavior"), "kind must be all, ji or behavior")
    config = yaml.safe_load(Path(config_path).read_text())
    check(isinstance(config, dict), "Analysis config must be a YAML mapping")
    root = Path(log_dir).resolve()
    output = Path(output_dir).resolve()
    check(
        output != root and root not in output.parents,
        "Output must be outside input evaluation logs",
    )
    repo = Path(__file__).resolve().parents[1]
    data_paths = {**DEFAULT_DATA_PATHS, **config.get("data_paths", {})}
    datasets = config.get("datasets", list(DEFAULT_DATA_PATHS))
    if kind == "ji":
        datasets = [d for d in datasets if d == "ji"]
    check(bool(datasets), "No datasets selected for analysis")
    pools = {d: get_env(d).load_scenarios(str(repo / data_paths[d])) for d in datasets}
    envs = {d: get_env(d) for d in datasets}
    panels = config.get("panels", [{"name": "main"}])
    check(len({p["name"] for p in panels}) == len(panels), "Panel names must be unique")
    rows, sources, checks, ji_checks, scenarios, maxcache = (
        [],
        [],
        Counter(),
        Counter(),
        {},
        {},
    )
    signatures, schedules = {}, {}
    for panel in panels:
        selection = {**config, **panel}
        selection["datasets"] = [
            d for d in panel.get("datasets", datasets) if d in datasets
        ]
        if not selection["datasets"]:
            continue
        _, selected = discover(root, selection, minimum_models=1)
        counts = Counter(s["dataset"] for s in selected)
        for d in selection["datasets"]:
            expected = panel.get("expected_cells", {}).get(d)
            check(
                counts[d] > 0 and (expected is None or counts[d] == expected),
                f"Unexpected {panel['name']}/{d} cell count: {counts[d]}, expected {expected}",
            )
        # A requested model must be present; expected_cells optionally freezes
        # the entire historical panel. Other selections need not be rectangular.
        check(
            set(selection["models"]) <= {s["model"] for s in selected},
            f"Configured learner absent from {panel['name']}",
        )
        by_cell = defaultdict(set)
        for source in selected:
            by_cell[source["opponent"], source["model"], source["dataset"]].add(
                source["seed"]
            )
        for (_, model, _), observed in by_cell.items():
            spec = selection["models"][model]
            spec = {"pattern": spec} if isinstance(spec, str) else spec
            wanted = (
                {int(spec["seed"])}
                if spec.get("fixed_reference")
                else set(selection.get("seeds", observed))
            )
            check(
                observed == wanted,
                f"Missing configured seeds for {panel['name']}/{model}: {observed}, expected {wanted}",
            )
        for source in selected:
            path = Path(source["path"])
            d, env = source["dataset"], envs[source["dataset"]]
            manifest = load_manifest(
                path.parent.parent / "manifest.json", d, env, pools[d]
            )
            entries = {e["episode_id"]: e for e in manifest["episodes"]}
            meta = read(path.with_name("metrics.json"))
            groupkey = panel["name"], source["opponent"], d
            signature = (
                meta["comparison_group"],
                meta["protocol_version"],
                meta["economic_regulation"],
                meta["evaluation_settings"],
            )
            schedule = {
                e["scenario_id"]: tuple(e[k] for k in ASSIGNMENTS)
                for e in entries.values()
            }
            check(
                groupkey not in signatures or signatures[groupkey] == signature,
                f"Incompatible evaluation settings in panel {groupkey}",
            )
            check(
                groupkey not in schedules or schedules[groupkey] == schedule,
                f"Unmatched scenarios/roles in panel {groupkey}",
            )
            signatures[groupkey], schedules[groupkey] = signature, schedule
            episodes = read(path)
            start = len(rows)
            for ep in episodes:
                entry = entries[ep["episode_id"]]
                scenario = pools[d][entry["scenario_index"]]
                sid = entry["scenario_id"]
                if d == "ji":
                    scenarios[sid] = scenario
                key = d, sid
                if key not in maxcache:
                    maxcache[key] = {
                        role: env.max_points(scenario, role)
                        for role in scenario["agent_ids"]
                    }
                try:
                    row, counts = replay_episode(
                        ep, entry, d, env, scenario, maxcache[key]
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"{path}, episode {ep['episode_id']}: {exc}"
                    ) from exc
                row.update(
                    panel=panel["name"],
                    model=source["model"],
                    seed=source["seed"],
                    opponent=source["opponent"],
                    source=str(path),
                )
                rows.append(row)
                checks.update(counts)
                if d == "ji":
                    ji_checks.update(counts)
            metrics = behavior_metrics(rows[start:])
            saved = meta["overall"]
            # Saved metrics round BR to four decimals; replay uses full precision.
            check(
                metrics["deals"] == saved["deal_count"],
                f"Saved deal count differs: {path}",
            )
            if metrics["conditional_br"] is not None:
                check(
                    abs(metrics["conditional_br"] - saved["avg_bargained_ratio"])
                    <= 0.000051,
                    f"Saved conditional BR differs: {path}",
                )
            source.update(
                panel=panel["name"],
                comparison_group=meta["comparison_group"],
                regulation=meta["economic_regulation"],
            )
            sources.append(source)
            if len(sources) % 25 == 0:
                print(
                    f"Replayed {len(sources)} cells / {len(rows)} episodes", flush=True
                )
    check(bool(rows), "No episodes selected")
    behavior = aggregate_behavior(rows) if kind != "ji" else None
    ji_rows = [r for r in rows if r["dataset"] == "ji"]
    difficulty = (
        scenario_conflict(envs["ji"], scenarios)
        if ji_rows and kind != "behavior"
        else []
    )
    ji = aggregate_ji(ji_rows, difficulty) if difficulty else None
    # Write results only after all replay and panel checks pass.
    output.mkdir(parents=True, exist_ok=True)
    common = {
        "config": config,
        "log_dir": str(root),
        "sources": sources,
        "checks": dict(checks),
        "episodes": len(rows),
    }
    if behavior:
        behavior.update(common)
        (output / "behavior.json").write_text(
            json.dumps(behavior, indent=2, allow_nan=False) + "\n"
        )
    if ji:
        ji.update(
            cutpoints=difficulty[0]["cutpoints"],
            scenario_groups=dict(Counter(d["stratum"] for d in difficulty)),
            config=config,
            log_dir=str(root),
            checks=dict(ji_checks),
            sources=[s for s in sources if s["dataset"] == "ji"],
        )
        (output / "ji.json").write_text(
            json.dumps(ji, indent=2, allow_nan=False) + "\n"
        )
        (output / "scenario_difficulty.json").write_text(
            json.dumps(difficulty, indent=2, allow_nan=False) + "\n"
        )
    with gzip.open(output / "episode_features.jsonl.gz", "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    print_analysis(behavior, ji)
    print(
        f"\nVerified {len(sources)} cells / {len(rows)} episodes. Saved JSON and features to {output}"
    )
    return behavior, ji
