"""Reproduce the R1 #3 (training without economic regulation) numbers from the saved data.

Run it from the root of the rlvr-batna repository (https://github.com/dhruvb26/rlvr-batna),
after unzipping r1-3-regulation-off-raw-data.zip there (it fills logs/eval, logs/negotiation
and logs/stats):

    uv run python path/to/reproduce.py              # the manuscript table (seconds)
    uv run python path/to/reproduce.py --tests      # also reruns the three 36-test families (1-2 minutes)
    uv run python path/to/reproduce.py --training   # also recounts below-cost deals in the four new training runs

--tests is the same as `python main.py stats --family regulation-off-five-dataset
--family regulation-off-price --family regulation-off-multi-issue`. Nothing calls a model
or the network. Each number is checked against regulation-off-training-results.md and
marked OK or DIFF.
"""
import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path.cwd()
DATA = REPO / "logs" / "eval"
DATASETS = ["amazon", "craigslist", "casino", "dnd", "ji"]
OPPONENTS = {
    "gpt-5.4-openai": "GPT-5.4", "gpt-5.4-asu-createai": "GPT-5.4",
    "gpt-5.4-mini": "GPT-5.4-mini", "gpt-5.4-mini-asu-createai": "GPT-5.4-mini",
    "qwen3.6-35b-a3b-tinker-nonthinking": "Qwen3.6",
}
CONDITIONS = [  # (reward, training regulation, learner-label regex); seeds 43 and 44 only
    ("Surplus", "On", r"qwen3\.6-35b-a3b-surplus-temp1-seed(4[34])-step80"),
    ("Surplus", "Off", r"qwen3\.6-35b-a3b-regoff-surplus-seed(4[34])-step80"),
    ("Selective", "On", r"qwen3\.6-35b-a3b-selective-tau0\.4-temp1-seed(4[34])-step80"),
    ("Selective", "Off", r"qwen3\.6-35b-a3b-regoff-selective-tau0\.4-seed(4[34])-step80"),
]
# tab:regulation_training: (opponent, reward, regulation) -> quality, utility, deal rate, then their sample SDs.
EXPECTED = {
    ("GPT-5.4", "Surplus", "On"): [.5147, .4952, 95.65, .0073, .0069, 2.60],
    ("GPT-5.4", "Surplus", "Off"): [.6008, .5524, 91.01, .0080, .0073, 3.15],
    ("GPT-5.4", "Selective", "On"): [.5950, .5400, 89.85, .0532, .0701, 3.97],
    ("GPT-5.4", "Selective", "Off"): [.5870, .5246, 88.49, .0211, .0302, 2.33],
    ("GPT-5.4-mini", "Surplus", "On"): [.5710, .5196, 91.39, .0356, .0581, 4.51],
    ("GPT-5.4-mini", "Surplus", "Off"): [.6766, .5980, 88.78, .0147, .0030, 2.46],
    ("GPT-5.4-mini", "Selective", "On"): [.6607, .5783, 87.43, .0334, .0759, 7.11],
    ("GPT-5.4-mini", "Selective", "Off"): [.7049, .6261, 89.36, .0000, .0540, 7.39],
    ("Qwen3.6", "Surplus", "On"): [.7787, .7209, 91.88, .0229, .0268, 0.82],
    ("Qwen3.6", "Surplus", "Off"): [.8267, .7532, 90.52, .0137, .0073, 2.19],
    ("Qwen3.6", "Selective", "On"): [.8123, .7308, 89.36, .0043, .0120, 0.82],
    ("Qwen3.6", "Selective", "Off"): [.8067, .7387, 91.39, .0125, .0257, 4.79],
}
# Five-dataset utility tests: (opponent, treatment, reference) -> (difference, Holm p).
EXPECTED_TESTS = {
    ("GPT-5.4", "Selective .4 regOff", "Surplus regOff"): (-.0278, .0480),
    ("GPT-5.4", "Selective .4", "Surplus"): (.0449, .0018),
    ("GPT-5.4", "Surplus regOff", "Surplus"): (.0572, .0018),
    ("GPT-5.4", "Selective .4 regOff", "Selective .4"): (-.0154, .8742),
    ("GPT-5.4-mini", "Selective .4 regOff", "Surplus regOff"): (.0281, .5062),
    ("GPT-5.4-mini", "Selective .4", "Surplus"): (.0587, .0018),
    ("GPT-5.4-mini", "Surplus regOff", "Surplus"): (.0784, .0018),
    ("GPT-5.4-mini", "Selective .4 regOff", "Selective .4"): (.0478, .0024),
    ("Qwen3.6 native", "Selective .4 regOff", "Surplus regOff"): (-.0145, 1.0),
    ("Qwen3.6 native", "Selective .4", "Surplus"): (.0099, 1.0),
    ("Qwen3.6 native", "Surplus regOff", "Surplus"): (.0323, .0480),
    ("Qwen3.6 native", "Selective .4 regOff", "Selective .4"): (.0078, 1.0),
}
FAMILIES = ["regulation-off-five-dataset", "regulation-off-price", "regulation-off-multi-issue"]
# Price-task training episodes that closed below the seller's cost: run folder -> (below-cost deals, price episodes).
EXPECTED_TRAINING = {
    "ijpr-regoff-qwen3.6-35b-a3b-surplus-all-regOff-seed43-20261218-185858-593480": (241, 20400),
    "ijpr-regoff-qwen3.6-35b-a3b-selective-tau0.4-all-regOff-seed43-20261219-145649-047264": (357, 20400),
    "ijpr-regoff-qwen3.6-35b-a3b-surplus-all-regOff-seed44-20261220-010648-264388": (330, 20616),
    "ijpr-regoff-qwen3.6-35b-a3b-selective-tau0.4-all-regOff-seed44-20261220-010653-348508": (336, 20616),
}

problems = 0


def check(got, want, tol=0.00006):
    global problems
    ok = abs(got - want) <= tol
    problems += not ok
    return "OK" if ok else f"DIFF (expected {want})"


def source_files():
    """metrics.json files of the evaluation runs the regulation-off test families use.

    Uses the source list of those families in configs/stats.yaml, so other runs saved
    under logs/eval (older or diagnostic evaluations of the same models) are never picked up.
    """
    import yaml

    config = yaml.safe_load((REPO / "configs" / "stats.yaml").read_text())
    family = next(f for f in config["families"] if f["name"] == FAMILIES[0])
    files = set()
    for pattern in family["sources"]:
        folders = [d for d in DATA.glob(pattern) if d.is_dir()]
        if not folders:
            sys.exit(f"Evaluation run not found under logs/eval: {pattern}. Unzip the raw-data zip in the repository root.")
        for folder in folders:
            files.update(folder.rglob("metrics.json"))
    return sorted(files)


def load_cells():
    """(opponent, reward, regulation, seed) -> {dataset: (deal quality, utility, deals, episodes)}."""
    cells = defaultdict(dict)
    for metrics in source_files():
        meta = json.loads(metrics.read_text())
        opponent = OPPONENTS.get(meta["opponent"])
        hit = next(((r, g, re.fullmatch(rx, meta["learner"])) for r, g, rx in CONDITIONS if re.fullmatch(rx, meta["learner"])), None)
        if opponent is None or hit is None or meta["dataset"] not in DATASETS or meta.get("failed_episodes", 0):
            continue
        key = (opponent, hit[0], hit[1], int(hit[2].group(1)))
        if meta["dataset"] in cells[key]:
            sys.exit(f"Duplicate evaluation cell: {key} {meta['dataset']}")
        episodes = json.loads((metrics.parent / "episodes.json").read_text())
        # Bargained ratio clipped to [-1, 1], as in src/stats.py; a failed negotiation scores 0.
        deals = [max(-1.0, min(1.0, e["bargained_ratio"])) for e in episodes if e["outcome"] == "deal"]
        cells[key][meta["dataset"]] = (st.mean(deals), sum(deals) / len(episodes), len(deals), len(episodes))
    return cells


def table(cells):
    print("tab:regulation_training: two-seed mean ± sample SD (seeds 43, 44)\n")
    print(f"{'Opponent':<14}{'Reward':<11}{'Train reg.':<12}{'Deal quality':>18}{'Utility':>18}{'Deal rate %':>16}")
    for (opponent, reward, regulation), want in EXPECTED.items():
        per_seed = []
        for seed in (43, 44):
            c = cells.get((opponent, reward, regulation, seed), {})
            if sorted(c) != sorted(DATASETS):
                sys.exit(f"Missing evaluation cells for {opponent}, {reward}, regulation {regulation}, seed {seed}")
            per_seed.append((st.mean(c[d][0] for d in DATASETS), st.mean(c[d][1] for d in DATASETS),
                             100 * sum(c[d][2] for d in DATASETS) / sum(c[d][3] for d in DATASETS)))
        got = [st.mean(v) for v in zip(*per_seed)] + [st.stdev(v) for v in zip(*per_seed)]
        status = [check(g, w, 0.006 if i in (2, 5) else 0.00006) for i, (g, w) in enumerate(zip(got, want))]
        bad = [s for s in status if s != "OK"]
        print(f"{opponent:<14}{reward:<11}{regulation:<12}{got[0]:>9.4f} ± {got[3]:.4f}{got[1]:>9.4f} ± {got[4]:.4f}"
              f"{got[2]:>9.2f} ± {got[5]:.2f}   {'OK' if not bad else '; '.join(bad)}")
    print()


def tests():
    global problems
    sys.path.insert(0, str(REPO))
    from src import stats  # the repository's significance-test code

    print("Rerunning the three 36-test families (20,000 permutations per test)...")
    result = stats.run_statistics(
        log_dir=str(DATA), config_path=str(REPO / "configs" / "stats.yaml"), output_dir=str(REPO / "logs" / "stats"),
        families=FAMILIES,
    )
    for name in FAMILIES:
        rows = result[name]["tests"] if isinstance(result[name], dict) else result[name]
        print(f"{name}: {len(rows)} tests (expected 36)")
        problems += len(rows) != 36
    rows = result[FAMILIES[0]]["tests"] if isinstance(result[FAMILIES[0]], dict) else result[FAMILIES[0]]
    by_key = {(t["opponent"], t["treatment"], t["reference"]): t for t in rows if t["metric"] == "macro_all_episode_utility"}
    print("\nFive-dataset utility tests (difference, Holm-adjusted p):")
    for key, (d, p) in EXPECTED_TESTS.items():
        t = by_key[key]
        print(f"  {key[0]:<14} {key[1]} − {key[2]:<15} {t['delta']:+.4f} {check(t['delta'], d)}   "
              f"p={t['scenario_holm_p']:.4f} {check(t['scenario_holm_p'], p)}")
    print(f"\nFull results: {REPO / 'logs' / 'stats'}/regulation-off-*/statistical_tests.json\n")


def training():
    global problems
    print("Recounting below-cost deals in the four regulation-off training runs (reads about 1.8 GB)...")
    for run, (want_deals, want_episodes) in EXPECTED_TRAINING.items():
        deals = episodes = replaced = 0
        for it in range(80):
            path = REPO / "logs" / "negotiation" / run / f"iteration_{it:06d}" / "train_rollout_summaries.jsonl"
            if not path.exists():
                sys.exit(f"Missing rollouts: {path}")
            for line in path.open():
                step = json.loads(line)["steps"][-1]
                m = step["metrics"]
                if not any(k in m for k in ("outcome_deal/amazon", "outcome_deal/craigslist")):
                    continue
                episodes += 1
                deals += bool(m["outcome_deal"] and m.get("bargained_ratio", 0) > 1)
                replaced += bool(json.loads(step["logs"]["negotiation"])["regulation_interventions"])
        ok = deals == want_deals and episodes == want_episodes and replaced == 0
        problems += not ok
        print(f"  {run[12:70]:<60} {deals} of {episodes:,} price episodes ({100 * deals / episodes:.2f}%), "
              f"{replaced} replaced   {'OK' if ok else f'DIFF (expected {want_deals} of {want_episodes})'}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tests", action="store_true", help="also rerun the three 36-test families")
    parser.add_argument("--training", action="store_true", help="also recount below-cost deals in the new training runs")
    args = parser.parse_args()
    if not DATA.is_dir() or not (REPO / "src" / "stats.py").exists():
        sys.exit("Run this from the repository root, after unzipping the raw-data zip there.")
    table(load_cells())
    if args.tests:
        tests()
    if args.training:
        training()
    print("All numbers match the markdown." if not problems else f"{problems} number(s) differ; see DIFF lines above.")
    sys.exit(1 if problems else 0)
