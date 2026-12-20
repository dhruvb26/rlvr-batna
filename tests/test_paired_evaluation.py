import json
import random
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import yaml

from src.envs import get_env
from src.eval.harness import retry_failed, run_evaluation
from src.eval.manifest import build_manifest, load_manifest
from src.eval.runner import run_episode
from src.scenarios import deserialize_scenario, scenario_id, serialize_scenario

ROOT = Path(__file__).resolve().parents[1]


def price_scenarios(n=7):
    return [
        {
            "title": f"Product {i}",
            "category": "test",
            "description": "",
            "listing_price": 100,
            "buyer_budget": 90,
            "seller_cost": 30 + i,
            "agent_ids": ["buyer", "seller"],
        }
        for i in range(n)
    ]


def walk_away(*args):
    return "Thought: No deal.\nTalk: Goodbye.\nAction: [WALK_AWAY]"


class ManifestTests(unittest.TestCase):
    def test_sampling_unique_explicit_repeats_and_balance(self):
        sc = price_scenarios()
        sc.append(deepcopy(sc[0]))
        m = build_manifest("amazon", get_env("amazon"), sc, num_episodes=100, repeats=3)
        self.assertEqual(m["selected_unique_scenarios"], 7)
        self.assertEqual(len(m["episodes"]), 21)
        self.assertEqual(
            set(Counter(e["scenario_id"] for e in m["episodes"]).values()), {3}
        )
        for trial in range(3):
            entries = [e for e in m["episodes"] if e["repeat"] == trial]
            self.assertTrue(all(e["learner_agent_id"] == "buyer" for e in entries))
            self.assertLessEqual(
                abs(2 * sum(e["learner_goes_first"] for e in entries) - 7), 1
            )

    def test_local_rng_and_source_order_independent_selection(self):
        sc = price_scenarios()
        env = get_env("amazon")
        state = random.getstate()
        a = build_manifest("amazon", env, sc, num_episodes=5, seed=7)
        random.seed(231)
        b = build_manifest("amazon", env, list(reversed(sc)), num_episodes=5, seed=7)
        for key in ["scenario_id", "persona", "learner_agent_id", "learner_goes_first"]:
            self.assertEqual(
                [e[key] for e in a["episodes"]], [e[key] for e in b["episodes"]]
            )
        state = random.getstate()
        build_manifest("amazon", env, sc)
        self.assertEqual(state, random.getstate())

    def test_allocation_roles_balanced_and_swapped_duplicates(self):
        env = get_env("dnd")
        sc = env.load_scenarios(str(ROOT / "data/dnd/dnd.test.csv"))[:12]
        reverse = deepcopy(sc[0])
        reverse["agents"]["agent_0"], reverse["agents"]["agent_1"] = (
            reverse["agents"]["agent_1"],
            reverse["agents"]["agent_0"],
        )
        self.assertEqual(scenario_id("dnd", sc[0]), scenario_id("dnd", reverse))
        m = build_manifest("dnd", env, sc + [reverse], num_episodes=20)
        counts = Counter(e["learner_agent_id"] for e in m["episodes"])
        self.assertLessEqual(abs(counts["agent_0"] - counts["agent_1"]), 1)
        self.assertEqual(len(m["episodes"]), len({scenario_id("dnd", s) for s in sc}))

    def test_manifest_replay_and_changed_pool_rejected(self):
        sc = price_scenarios()
        env = get_env("amazon")
        m = build_manifest("amazon", env, sc)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "manifest.json"
            p.write_text(json.dumps(m))
            self.assertEqual(load_manifest(p, "amazon", env, sc), m)
            sc[0]["seller_cost"] += 1
            with self.assertRaises(ValueError):
                load_manifest(p, "amazon", env, sc)

    def test_invalid_schedule_settings(self):
        for kwargs in [
            {"num_episodes": 0},
            {"repeats": 0},
            {"persona_weights": {"none": -1}},
            {"persona_weights": {"bogus": 1}},
        ]:
            with self.assertRaises(ValueError):
                build_manifest("amazon", get_env("amazon"), price_scenarios(), **kwargs)
        with self.assertRaises(ValueError):
            build_manifest("amazon", get_env("amazon"), [])

    def test_runner_preserves_explicit_assignments_in_threads(self):
        env = get_env("dnd")
        sc = env.load_scenarios(str(ROOT / "data/dnd/dnd.test.csv"))[0]

        def run(i):
            return run_episode(
                env,
                walk_away,
                walk_away,
                sc,
                sc["agent_ids"],
                "none",
                i,
                "a",
                "b",
                learner_agent_id="agent_1",
                learner_goes_first=bool(i % 2),
                scenario_id="stable",
            )

        with (
            patch("random.random", side_effect=AssertionError("global RNG used")),
            ThreadPoolExecutor(4) as pool,
        ):
            episodes = list(pool.map(run, range(12)))
        self.assertTrue(
            all(
                e.learner_agent_id == "agent_1" and e.scenario_id == "stable"
                for e in episodes
            )
        )
        self.assertEqual(
            [e.learner_goes_first for e in episodes], [bool(i % 2) for i in range(12)]
        )

    def test_ji_json_roundtrip(self):
        env = get_env("ji")
        sc = env.load_scenarios(str(ROOT / "data/ji/ji.test.json"))[0]
        recovered = deserialize_scenario(
            "ji", json.loads(json.dumps(serialize_scenario("ji", sc)))
        )
        self.assertEqual(scenario_id("ji", recovered), scenario_id("ji", sc))
        for role in sc["agent_ids"]:
            self.assertEqual(
                env.build_system_prompt(sc, role),
                env.build_system_prompt(recovered, role),
            )
        with self.assertRaises(ValueError):
            deserialize_scenario("ji", {"users": {"worker": "<object>"}})


class HarnessTests(unittest.TestCase):
    def config(self, directory, reverse=False):
        matchups = [
            {"learner": {"label": x}, "opponent": {"label": "opponent"}}
            for x in ["A", "B"]
        ]
        return {
            "datasets": [{"name": "amazon", "data_path": "unused", "num_episodes": 5}],
            "storage_dir": directory,
            "seed": 17,
            "num_episodes": 3,
            "repeats": 2,
            "max_concurrent": 4,
            "matchups": list(reversed(matchups)) if reverse else matchups,
        }

    def run_mocked(self, cfg):
        with (
            patch("src.eval.harness.make_generator", return_value=walk_away),
            patch(
                "src.envs.AmazonPriceEnv.load_scenarios", return_value=price_scenarios()
            ),
            patch("src.eval.harness.print_matchup_report"),
            patch("src.eval.harness.print_comparison_table"),
        ):
            return run_evaluation(cfg)

    def test_matchups_order_concurrency_and_manifest_replay(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.config(str(Path(d) / "first"))
            first = self.run_mocked(cfg)
            root = next((Path(d) / "first").glob("run_*"))
            manifest = root / "amazon/manifest.json"
            cfg2 = self.config(str(Path(d) / "second"), reverse=True)
            cfg2["max_concurrent"] = 1
            cfg2["datasets"][0]["manifest_path"] = str(manifest)
            second = self.run_mocked(cfg2)
            root2 = next((Path(d) / "second").glob("run_*"))
            for label in ["A", "B"]:
                p = f"amazon/{label}_vs_opponent/episodes.json"
                self.assertEqual(
                    json.loads((root / p).read_text()),
                    json.loads((root2 / p).read_text()),
                )
            a = json.loads((root / "amazon/A_vs_opponent/episodes.json").read_text())
            b = json.loads((root / "amazon/B_vs_opponent/episodes.json").read_text())
            self.assertEqual(a, b)
            self.assertEqual(len(a), 10)
            self.assertEqual([e["episode_id"] for e in a], list(range(10)))
            self.assertEqual(
                first["amazon/A_vs_opponent"]["manifest_sha256"],
                second["amazon/B_vs_opponent"]["manifest_sha256"],
            )

    def test_failed_retry_preserves_pairing(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.config(d)
            cfg["economic_regulation"] = False
            manifest = build_manifest(
                "amazon",
                get_env("amazon"),
                price_scenarios(),
                seed=17,
                num_episodes=5,
                repeats=2,
            )
            chosen = [e for e in manifest["episodes"] if e["episode_id"] % 5 < 3]
            comparison = dict(
                manifest,
                requested_unique_scenarios=3,
                selected_unique_scenarios=3,
                episodes=[dict(e, episode_id=i) for i, e in enumerate(chosen)],
            )
            comparison_path = Path(d) / "comparison.json"
            comparison_path.write_text(json.dumps(comparison))
            cfg["datasets"][0]["comparison_manifest_path"] = str(comparison_path)

            def fail_one(**kwargs):
                if kwargs["episode_id"] == 2 and kwargs["learner_label"] == "A":
                    raise RuntimeError("test failure")
                return run_episode(**kwargs)

            with patch("src.eval.harness.run_episode", side_effect=fail_one):
                self.run_mocked(cfg)
            root = next(Path(d).glob("run_*"))
            failure = root / "amazon/A_vs_opponent/failed.json"
            entry = json.loads(failure.read_text())[0]
            shared_path = root / "shared_summary.json"
            shared = json.loads(shared_path.read_text())
            self.assertEqual(shared["amazon/A_vs_opponent"]["status"], "incomplete")
            self.assertEqual(shared["amazon/B_vs_opponent"]["status"], "complete")
            cfg["economic_regulation"] = (
                True  # retries must preserve the original False
            )
            config = Path(d) / "config.yaml"
            config.write_text(yaml.safe_dump(cfg))
            with patch("src.eval.harness.make_generator", return_value=walk_away):
                retry_failed(str(root), str(config))
            self.assertFalse(failure.exists())
            episodes = json.loads((failure.parent / "episodes.json").read_text())
            ep = next(e for e in episodes if e["episode_id"] == 2)
            for key in [
                "scenario_id",
                "repeat",
                "persona",
                "learner_agent_id",
                "learner_goes_first",
            ]:
                self.assertEqual(ep[key], entry[key])
            self.assertEqual(len(episodes), 10)
            metrics = json.loads((failure.parent / "metrics.json").read_text())
            self.assertEqual(metrics["failed_episodes"], 0)
            self.assertEqual(metrics["overall"]["total_episodes"], 10)
            self.assertFalse(ep["economic_regulation"])
            shared = json.loads(shared_path.read_text())
            self.assertEqual(shared["amazon/A_vs_opponent"]["status"], "complete")
            self.assertEqual(
                shared["amazon/A_vs_opponent"]["overall"]["total_episodes"], 6
            )
            self.assertFalse(shared["amazon/A_vs_opponent"]["economic_regulation"])


if __name__ == "__main__":
    unittest.main()
