"""Reproduce the R1 #4 (multi-only Surplus control) numbers from the saved episodes.

Run it from the root of the rlvr-batna repository (https://github.com/dhruvb26/rlvr-batna),
after unzipping r1-4-multi-only-surplus-raw-data.zip there (it fills logs/eval and logs/negotiation):

    uv run python path/to/reproduce.py            # tables and price averages (seconds)
    uv run python path/to/reproduce.py --tests    # also reruns the 288-test family (1-2 minutes)

--tests is the same as `python main.py stats --family main-with-multi-only-surplus`.
Everything is computed from logs/eval/.../episodes.json. Nothing calls a model or
the network. Each printed number is checked against the value reported in
multi-only-surplus-table-and-tests.md and marked OK or DIFF.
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
# Joint-training runs against GPT-5.4-mini, used only for the reference table.
MINI_JOINT_RUN = "opponents/gpt-5.4-mini-all-seeds/run_20261001_165840_762178"
DATASETS = ["amazon", "craigslist", "casino", "dnd", "ji"]
SHORT = {"amazon": "AHP", "craigslist": "CRA", "casino": "CA", "dnd": "DnD", "ji": "JI"}
OPPONENTS = {
    "gpt-5.4-openai": "GPT-5.4", "gpt-5.4-asu-createai": "GPT-5.4",
    "gpt-5.4-mini": "GPT-5.4-mini", "gpt-5.4-mini-asu-createai": "GPT-5.4-mini",
    "qwen3.6-35b-a3b-tinker-nonthinking": "Qwen3.6",
}
CONDITIONS = [  # (row name, learner-label regex)
    ("Untrained", r"qwen3\.6-35b-a3b-untrained-nonthinking"),
    ("Surplus", r"qwen3\.6-35b-a3b-surplus-temp1-seed\d+-step80"),
    ("Multi-only Surplus (new)", r"qwen3\.6-35b-a3b-multi-only-surplus-seed\d+-step80"),
    ("Selective (tau=.4)", r"qwen3\.6-35b-a3b-selective-tau0\.4-temp1-seed\d+-step80"),
    ("Uniform (tau=.4)", r"qwen3\.6-35b-a3b-uniform-tau0\.4-temp1-seed\d+-step80"),
    ("Multi-only (tau=.4)", r"qwen3\.6-35b-a3b-multi-only-selective-tau0\.4-seed\d+-step80"),
]

# Values reported in the markdown: (opponent, row) -> five dataset means (AHP CRA CA DnD JI).
EXPECTED = {
    ("GPT-5.4", "Untrained"): [.0913, .0234, .4881, .5990, .5927],
    ("GPT-5.4", "Surplus"): [.3530, .2899, .5753, .7313, .6490],
    ("GPT-5.4", "Multi-only Surplus (new)"): [.0425, -.0189, .6496, .7510, .6905],
    ("GPT-5.4", "Selective (tau=.4)"): [.4124, .3810, .5845, .7343, .6520],
    ("GPT-5.4", "Uniform (tau=.4)"): [.4178, .3791, .5911, .7070, .6900],
    ("GPT-5.4", "Multi-only (tau=.4)"): [.1157, .0107, .6197, .7217, .7122],
    ("GPT-5.4-mini", "Surplus"): [.4677, .4035, .6125, .7073, .5105],
    ("GPT-5.4-mini", "Multi-only Surplus (new)"): [.1492, .0199, .6478, .7560, .6717],
    ("GPT-5.4-mini", "Selective (tau=.4)"): [.5723, .5035, .6078, .7483, .5553],
    ("GPT-5.4-mini", "Uniform (tau=.4)"): [.5453, .4959, .6070, .7423, .5101],
    ("GPT-5.4-mini", "Multi-only (tau=.4)"): [.1829, .0574, .5881, .7293, .6128],
    ("Qwen3.6", "Untrained"): [.2991, .2544, .4832, .6030, .4555],
    ("Qwen3.6", "Surplus"): [.8277, .8997, .6122, .7790, .5410],
    ("Qwen3.6", "Multi-only Surplus (new)"): [.3204, .2275, .7011, .8317, .5834],
    ("Qwen3.6", "Selective (tau=.4)"): [.8741, .9217, .6009, .7567, .5660],
    ("Qwen3.6", "Uniform (tau=.4)"): [.8686, .9160, .5829, .7780, .5626],
    ("Qwen3.6", "Multi-only (tau=.4)"): [.3952, .3313, .6892, .8200, .6189],
}
# Expected 18 new tests in the 288-test family: (opponent, treatment, reference, metric) -> (difference, Holm p).
EXPECTED_TESTS = {
    ("GPT-5.4", "Multi-only Selective .4", "Multi-only Surplus"): [(.0131, 1.0), (.0129, 1.0), (.0404, .0144)],
    ("GPT-5.4", "Multi-only Surplus", "Qwen3.6-35B"): [(.0640, .0144), (.0458, .2040), (.0441, .0144)],
    ("GPT-5.4", "Multi-only Surplus", "Surplus"): [(-.0968, .0144), (-.0593, .0144), (-.1078, .0144)],
    ("Qwen3.6 native", "Multi-only Selective .4", "Multi-only Surplus"): [(.0381, .0339), (-.0161, 1.0), (.0524, .0144)],
    ("Qwen3.6 native", "Multi-only Surplus", "Qwen3.6-35B"): [(.1137, .0144), (.0587, .0144), (.0834, .0144)],
    ("Qwen3.6 native", "Multi-only Surplus", "Surplus"): [(-.1991, .0144), (.0052, 1.0), (-.2009, .0144)],
}
METRICS = ["macro_all_episode_utility", "pooled_closure", "macro_deal_conditional_quality"]

problems = 0


def check(got, want, tol=0.00006):
    global problems
    ok = abs(got - want) <= tol
    problems += not ok
    return "OK" if ok else f"DIFF (expected {want:.4f})"


def utility(episodes):
    """All-episode utility: bargained ratio clipped to [-1, 1]; a failed negotiation scores 0."""
    return st.mean(max(-1.0, min(1.0, e["bargained_ratio"])) if e["outcome"] == "deal" else 0.0 for e in episodes)


def source_files():
    """The evaluation cells of the 288-test family plus the joint GPT-5.4-mini runs.

    Uses the same source list as configs/stats.yaml, so other runs saved under
    logs/eval (older or diagnostic evaluations) are never picked up.
    """
    import yaml

    config = yaml.safe_load((REPO / "configs" / "stats.yaml").read_text())
    family = next(f for f in config["families"] if f["name"] == "main-with-multi-only-surplus")
    patterns = config["sources"] + family["add_sources"] + [MINI_JOINT_RUN]
    files = set()
    for pattern in patterns:
        folders = [d for d in DATA.glob(pattern) if d.is_dir()]
        if not folders:
            sys.exit(f"Missing evaluation folder under logs/eval: {pattern}")
        for folder in folders:
            files.update(folder.rglob("metrics.json"))
    return sorted(files)


def load_cells():
    cells = defaultdict(list)  # (opponent, row, dataset) -> [cell utility per seed]
    seen = set()
    for metrics in source_files():
        meta = json.loads(metrics.read_text())
        opponent = OPPONENTS.get(meta["opponent"])
        row = next((name for name, rx in CONDITIONS if re.fullmatch(rx, meta["learner"])), None)
        if opponent is None or row is None or meta["dataset"] not in DATASETS:
            continue
        key = (opponent, meta["learner"], meta["dataset"])
        if key in seen:
            sys.exit(f"Duplicate evaluation cell: {key}")
        seen.add(key)
        episodes = json.loads((metrics.parent / "episodes.json").read_text())
        cells[opponent, row, meta["dataset"]].append(utility(episodes))
    return cells


def tables(cells):
    print("All-episode utility, mean ± sample SD over seeds (one evaluation for Untrained)\n")
    for opponent in ["GPT-5.4", "GPT-5.4-mini", "Qwen3.6"]:
        print(f"== {opponent} ==" + ("   <- Table 6 (tab:mechanism_utility)" if opponent == "GPT-5.4" else ""))
        print(f"{'Condition':<26}" + "".join(f"{SHORT[d]:>17}" for d in DATASETS))
        for row, _ in CONDITIONS:
            if (opponent, row, "amazon") not in cells:
                continue
            out = []
            for i, d in enumerate(DATASETS):
                v = cells[opponent, row, d]
                m = st.mean(v)
                out.append(f"{m:.4f}" + (f" ± {st.stdev(v):.4f}" if len(v) > 1 else ""))
                status = check(m, EXPECTED[opponent, row][i])
                if status != "OK":
                    out[-1] += " !"
                    print(f"   {row} {SHORT[d]}: {status}")
            print(f"{row:<26}" + "".join(f"{x:>17}" for x in out))
        print()


def price_averages(cells):
    print("Price-task averages (mean of AHP and CRA), as in the rev:multionly paragraph")
    want = {
        ("GPT-5.4", "Multi-only (tau=.4)"): .0632, ("GPT-5.4", "Selective (tau=.4)"): .3967,
        ("GPT-5.4", "Multi-only Surplus (new)"): .0118, ("GPT-5.4", "Surplus"): .3215, ("GPT-5.4", "Untrained"): .0574,
        ("GPT-5.4-mini", "Multi-only (tau=.4)"): .1202, ("GPT-5.4-mini", "Selective (tau=.4)"): .5379,
        ("GPT-5.4-mini", "Multi-only Surplus (new)"): .0845, ("GPT-5.4-mini", "Surplus"): .4356,
        ("Qwen3.6", "Multi-only (tau=.4)"): .3633, ("Qwen3.6", "Selective (tau=.4)"): .8979,
        ("Qwen3.6", "Multi-only Surplus (new)"): .2739, ("Qwen3.6", "Surplus"): .8637, ("Qwen3.6", "Untrained"): .2768,
    }
    for (opponent, row), w in want.items():
        v = (st.mean(cells[opponent, row, "amazon"]) + st.mean(cells[opponent, row, "craigslist"])) / 2
        print(f"  {opponent:<13} {row:<26} {v:.4f}  {check(v, w)}")
    print()


def tests():
    sys.path.insert(0, str(REPO))
    from src import stats  # the repository's significance-test code

    print("Rerunning the 288-test family (20,000 permutations per test)...")
    result = stats.run_statistics(
        log_dir=str(DATA), config_path=str(REPO / "configs" / "stats.yaml"), output_dir=str(REPO / "logs" / "stats"),
        families=["main-with-multi-only-surplus"],
    )
    family = result["main-with-multi-only-surplus"]
    rows = family["tests"] if isinstance(family, dict) else family
    print(f"\nTests in the family: {len(rows)} (expected 288)")
    if len(rows) != 288:
        global problems
        problems += 1
    print("\nThe 18 new tests (difference, Holm-adjusted p):")
    by_key = {(t["opponent"], t["treatment"], t["reference"], t["metric"]): t for t in rows}
    for (opponent, treatment, reference), values in EXPECTED_TESTS.items():
        for metric, (d, p) in zip(METRICS, values):
            t = by_key[opponent, treatment, reference, metric]
            print(f"  {opponent:<14} {treatment} − {reference:<20} {metric:<31} "
                  f"{t['delta']:+.4f} {check(t['delta'], d)}   p={t['scenario_holm_p']:.4f} {check(t['scenario_holm_p'], p)}")
    print(f"\nFull results: {REPO / 'logs' / 'stats' / 'main-with-multi-only-surplus' / 'statistical_tests.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tests", action="store_true", help="also rerun the 288-test family")
    args = parser.parse_args()
    if not DATA.is_dir() or not (REPO / "src" / "stats.py").exists():
        sys.exit("Run this from the repository root, after unzipping the raw-data zip there.")
    cells = load_cells()
    tables(cells)
    price_averages(cells)
    if args.tests:
        tests()
    print("All numbers match the markdown." if not problems else f"{problems} number(s) differ; see DIFF lines above.")
    sys.exit(1 if problems else 0)
