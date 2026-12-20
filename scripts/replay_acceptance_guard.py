"""Replay saved GPT-5.4 evaluations with the runtime acceptance guard.

The guard acts only when a deal is about to close, so a saved episode it never
blocks is already a valid guarded episode. This script (1) verifies that every
saved multi-issue episode reproduces exactly from its recorded replies, (2) finds
the episodes the guard blocks, and (3) with --run, resamples only what follows the
first block, --repeats times each. Without --run no API is called.

    uv run --locked python scripts/replay_acceptance_guard.py
    uv run --locked python scripts/replay_acceptance_guard.py --run
"""
import argparse
import glob
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.envs import get_env  # noqa: E402
from src.eval.generator import CREATEAI_BASE_URL, make_generator  # noqa: E402
from src.eval.harness import _serialize_episodes  # noqa: E402
from src.eval.manifest import load_manifest  # noqa: E402
from src.eval.runner import compute_episode_metrics, run_episode  # noqa: E402

DATA = {"casino": "data/casino/ca.test.csv", "dnd": "data/dnd/dnd.test.csv", "ji": "data/ji/ji.test.json"}
PANELS = {
    42: "seed42-main-rewards-vs-gpt54-v3/run_20261024_014315_573311",
    43: {"surplus": "surplus-seed43-gpt54-openai/run_20260930_003426_461259",
         "selective-tau0.4": "selective-seed43-gpt54-openai/run_20260930_003431_868766",
         "uniform-tau0.4": "uniform-seed43-gpt54-openai/run_20260930_003436_695868"},
    44: {"surplus": "surplus-seed44-gpt54-openai/run_20260930_205033_077559",
         "selective-tau0.4": "selective-seed44-gpt54-openai/run_20260930_205036_113426",
         "uniform-tau0.4": "uniform-seed44-gpt54-openai/run_20260930_205039_805273"},
}
CONDITIONS = ("surplus", "selective-tau0.4", "uniform-tau0.4")
# Saved prefixes used direct OpenAI GPT-5.4; continuations use the ASU CreateAI
# route, which this project treats as the same opponent.
OPPONENT_MODEL = "openai/gpt5_4_thinking"
TINKER_PROJECT = "0f0bd816-b353-44c0-8faf-356f84ef16d0"


class NeedsLive(Exception):
    """The replay went past the recorded replies."""


def sampler_path(condition, seed):
    """Step-80 sampler checkpoint from the retained 80-update training run."""
    found = []
    for path in glob.glob(str(ROOT / f"logs/negotiation/ijpr-qwen3.6-35b-a3b-{condition}-all-regOn-seed{seed}-*/checkpoints.jsonl")):
        found += [r["sampler_path"] for r in map(json.loads, open(path)) if r["batch"] == 80 and r["name"] == "final"]
    if len(set(found)) != 1:
        raise ValueError(f"Expected one step-80 checkpoint for {condition} seed {seed}: {found}")
    return found[0]


def recorded_then(live, messages, stats):
    """Return recorded assistant replies in order, then call the live model."""
    replies = [m["content"] for m in messages if m["role"] == "assistant"]
    expected = [m["content"] for m in messages if m["role"] != "assistant"]
    position = 0

    def generate(prompt, temperature, top_p):
        nonlocal position
        if position < len(replies):
            seen = [m["content"] for m in prompt if m["role"] != "assistant"]
            if seen != expected[:len(seen)]:
                raise ValueError("Rebuilt prompt differs from the saved prompt")
            position += 1
            return replies[position - 1]
        if live is None:
            raise NeedsLive
        stats["live_calls"] += 1
        return live(prompt, temperature, top_p)

    return generate


def play(item, threshold, learner=None, opponent=None, repeat=None):
    saved, settings = item["saved"], item["settings"]
    stats = Counter()
    env = get_env(item["dataset"])
    scenario = deepcopy(item["scenario"])
    episode = run_episode(
        env, recorded_then(learner, saved["learner_messages"], stats),
        recorded_then(opponent, saved["opponent_messages"], stats),
        scenario, scenario["agent_ids"], saved["persona"], saved["episode_id"],
        item["learner"], "gpt-5.4-openai", max_turns=settings["max_turns"],
        temperature=settings["temperature"], top_p=settings["top_p"],
        learner_agent_id=saved["learner_agent_id"],
        learner_goes_first=saved["learner_goes_first"],
        scenario_id=saved["scenario_id"], repeat=saved["repeat"],
        economic_regulation=saved["economic_regulation"], acceptance_threshold=threshold,
    )
    compute_episode_metrics(episode, env, scenario)
    record = _serialize_episodes([episode])[0]
    record.update(condition=item["condition"], training_seed=item["seed"],
                  dataset=item["dataset"], replay=repeat, live_calls=stats["live_calls"])
    return record


def load_items():
    items = []
    for dataset, data_path in DATA.items():
        env = get_env(dataset)
        scenarios = env.load_scenarios(str(ROOT / data_path))
        for seed, panel in PANELS.items():
            for condition in CONDITIONS:
                run = panel if isinstance(panel, str) else panel[condition]
                base = ROOT / "logs/eval" / run / dataset
                learner = f"qwen3.6-35b-a3b-{condition}-temp1-seed{seed}-step80"
                cell = base / f"{learner}_vs_gpt-5.4-openai"
                manifest = load_manifest(str(base / "manifest.json"), dataset, env, scenarios)
                index = {e["episode_id"]: e["scenario_index"] for e in manifest["episodes"]}
                settings = json.loads((cell / "metrics.json").read_text())["evaluation_settings"]
                for saved in json.loads((cell / "episodes.json").read_text()):
                    items.append({"dataset": dataset, "seed": seed, "condition": condition,
                                  "learner": learner, "saved": saved, "settings": settings,
                                  "scenario": scenarios[index[saved["episode_id"]]],
                                  "source": str((cell / "episodes.json").relative_to(ROOT))})
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--run", action="store_true", help="Make paid Tinker and OpenAI calls")
    parser.add_argument("--smoke", action="store_true", help="One live sample per checkpoint and opponent")
    parser.add_argument("--max-concurrent", type=int, default=16)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=True)

    items = load_items()
    affected = []
    for item in items:
        replayed = play(item, None)
        for key in ("outcome", "learner_points", "opponent_points", "num_turns", "bargained_ratio",
                    "learner_messages", "opponent_messages"):
            if replayed[key] != item["saved"][key]:
                raise ValueError(f"Replay mismatch in {item['source']} episode {item['saved']['episode_id']}: {key}")
        try:
            guarded = play(item, args.threshold)
            blocked = bool(guarded["guard_blocks"])
        except NeedsLive:
            blocked = True
        ratio = item["saved"]["bargained_ratio"]
        if blocked != (ratio is not None and ratio < args.threshold):
            raise ValueError("Guard disagrees with the saved bargained ratio")
        if blocked:
            affected.append(item)
    print(f"{len(items)} saved episodes reproduce exactly; the guard blocks {len(affected)}:")
    print(dict(Counter((i["condition"], i["dataset"]) for i in affected)))
    if not (args.run or args.smoke):
        return

    opponent = make_generator({"model": OPPONENT_MODEL, "base_url": CREATEAI_BASE_URL,
                               "api_key_env": "OPENAI_API_KEY", "max_tokens": 512})
    learners = {}
    for key in sorted({(i["condition"], i["seed"]) for i in affected}):
        learners[key] = make_generator({
            "provider": "tinker", "model": sampler_path(*key), "max_tokens": 512,
            "renderer_name": "qwen3_5_disable_thinking", "tinker_project_id": TINKER_PROJECT})
    if args.smoke:
        sample = next(i for i in affected if i["dataset"] == "dnd")["saved"]
        for key, learner in learners.items():
            print(key, repr(learner(sample["learner_messages"][:2], 0.7, 1.0)[:160]))
        print("gpt-5.4", repr(opponent(sample["opponent_messages"][:2], 0.7, 1.0)[:160]))
        return

    output = ROOT / "logs/eval/acceptance-guard-replay-gpt54" / f"run_{datetime.now(UTC):%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    records, failed = [], []
    with ThreadPoolExecutor(max_workers=args.max_concurrent) as pool:
        jobs = {pool.submit(play, item, args.threshold, learners[item["condition"], item["seed"]], opponent, r): (item, r)
                for item in affected for r in range(args.repeats)}
        for done, future in enumerate(as_completed(jobs), 1):
            item, r = jobs[future]
            try:
                records.append(future.result())
            except Exception as error:  # noqa: BLE001 - report, never drop silently
                failed.append({"source": item["source"], "episode_id": item["saved"]["episode_id"],
                               "replay": r, "error": repr(error)})
            if done % 20 == 0:
                print(f"{done}/{len(jobs)} done, {len(failed)} failed", flush=True)
    records.sort(key=lambda r: (r["condition"], r["training_seed"], r["dataset"], r["episode_id"], r["replay"]))
    (output / "episodes.json").write_text(json.dumps(records, indent=2) + "\n")
    (output / "run.json").write_text(json.dumps({
        "threshold": args.threshold, "repeats": args.repeats, "saved_episodes": len(items),
        "blocked_episodes": len(affected), "replays": len(records), "failed": failed,
        "live_calls": sum(r["live_calls"] for r in records), "opponent": f"{OPPONENT_MODEL} ({CREATEAI_BASE_URL})",
        "checkpoints": {f"{c}-seed{s}": sampler_path(c, s) for c, s in learners},
        "sources": sorted({i["source"] for i in items}),
    }, indent=2) + "\n")
    print(f"{len(records)} replays saved to {output}; {len(failed)} failed")


if __name__ == "__main__":
    main()
