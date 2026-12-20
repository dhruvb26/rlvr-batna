"""Exact statistical cases and reusable saved-log/CLI validation."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from src.stats import (
    bootstrap,
    digest,
    discover,
    holm,
    paired_test,
    run_statistics,
    seed_signflip,
    summarize_arrays,
)


class StatisticalMethodTests(unittest.TestCase):
    def test_holm_original_order(self):
        np.testing.assert_allclose(holm([0.04, 0.001, 0.03]), [0.06, 0.003, 0.06])

    def test_identical_policies(self):
        a = np.array([[[0.5, 1, 0.5, 1], [0, 0, 0, 0], [0.8, 1, 0.8, 1]]] * 3)
        obs, _, p = paired_test([a], np.random.default_rng(1), reps=250)
        np.testing.assert_allclose(obs, 0)
        np.testing.assert_allclose(p, 1)

    def test_seed_resolution(self):
        self.assertEqual(seed_signflip([1, 2, 3]), 0.25)
        self.assertEqual(seed_signflip([0, 0, 0]), 1)

    def test_conditional_br_uses_ratio(self):
        a = np.array([[[0.5, 1, 1, 1], [0, 0, 0.5, 1]]] * 3)
        np.testing.assert_allclose(
            summarize_arrays([a]), [[0.5] * 3, [0.5] * 3, [0.25] * 3]
        )

    def test_bootstrap_shared_seed_draws(self):
        a = np.array([[[0.3, 1, 0.5, 1], [0.4, 1, 0.2, 1], [0.2, 1, 0.9, 1]]])
        one = bootstrap([a], np.random.default_rng(2), 200)
        repeated = bootstrap([np.repeat(a, 3, axis=0)], np.random.default_rng(2), 200)
        np.testing.assert_allclose(one, repeated, atol=1e-14)


class SavedLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.logs = self.root / "different-location"
        dataset = self.logs / "run1" / "toy"
        dataset.mkdir(parents=True)
        entries = [
            {
                "scenario_id": f"s{i}",
                "repeat": 0,
                "persona": "none",
                "learner_agent_id": "a",
                "opponent_agent_id": "b",
                "learner_goes_first": True,
            }
            for i in range(3)
        ]
        manifest = {"dataset": "toy", "schema_version": 1, "episodes": entries}
        self.write(dataset / "manifest.json", manifest)
        self.cells = {}
        for model, scores in [("alpha", [0.2, 0.4, 0.6]), ("beta", [0.4, 0.6, 0.8])]:
            for seed in [7, 8]:
                folder = dataset / f"{model}-seed{seed}"
                folder.mkdir()
                self.cells[model, seed] = folder
                episodes = [
                    dict(
                        e,
                        outcome="deal",
                        bargained_ratio=score,
                        protocol_version="test-v1",
                        economic_regulation=True,
                    )
                    for e, score in zip(entries, scores)
                ]
                self.write(folder / "episodes.json", episodes)
                self.write(
                    folder / "metrics.json",
                    {
                        "learner": f"{model}-seed{seed}",
                        "opponent": "other-opponent",
                        "dataset": "toy",
                        "failed_episodes": 0,
                        "scheduled_episodes": 3,
                        "protocol_version": "test-v1",
                        "economic_regulation": True,
                        "comparison_group": "same",
                        "evaluation_settings": {},
                        "manifest_sha256": digest(manifest),
                    },
                )
        self.config = {
            "models": {
                "Reference": r"alpha-seed(?P<seed>\d+)",
                "Treatment": r"beta-seed(?P<seed>\d+)",
            },
            "seeds": [7, 8],
            "datasets": ["toy"],
            "comparisons": [{"reference": "Reference", "treatment": "Treatment"}],
        }
        self.cfg = self.root / "custom.yaml"
        self.cfg.write_text(yaml.safe_dump(self.config))
        self.out = self.root / "output"

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def run_stats(self):
        return run_statistics(
            self.logs, self.cfg, self.out, permutations=100, bootstrap_reps=100
        )

    def test_other_models_seeds_dataset_and_path(self):
        result = self.run_stats()
        self.assertEqual(result["holm_family_size"], 3)
        self.assertEqual(result["seeds"], [7, 8])
        self.assertAlmostEqual(result["tests"][0]["delta"], 0.2)
        self.assertAlmostEqual(result["decompositions"][0]["net"], 0.2)
        self.assertEqual(
            {p.name for p in self.out.iterdir()}, {"statistical_tests.json"}
        )

    def test_incomplete_test_family_rejected(self):
        self.cfg.write_text(yaml.safe_dump(dict(self.config, expected_test_count=6)))
        with self.assertRaisesRegex(ValueError, "Incomplete test family"):
            self.run_stats()
        self.assertFalse(self.out.exists())

    def test_single_fixed_baseline_is_not_replicated_as_training_seeds(self):
        shutil.rmtree(self.cells["alpha", 8])
        meta_path = self.cells["alpha", 7] / "metrics.json"
        meta = json.loads(meta_path.read_text())
        meta["learner"] = "alpha-seed0"
        self.write(meta_path, meta)
        self.config["models"]["Reference"] = {
            "pattern": r"alpha-seed0",
            "seed": 0,
            "fixed_reference": True,
        }
        self.cfg.write_text(yaml.safe_dump(self.config))
        result = self.run_stats()
        self.assertEqual(len(result["sources"]), 3)
        self.assertEqual(len(result["tests"]), 3)
        for test in result["tests"]:
            self.assertEqual(test["reference_mode"], "fixed_evaluation")
            self.assertEqual(test["reference_seeds"], [0])
            self.assertEqual(test["treatment_seeds"], [7, 8])
            self.assertIsNone(test["seed_exact_signflip_p"])
        self.assertAlmostEqual(result["tests"][0]["delta"], 0.2)

    def test_two_single_evaluation_learners_use_one_scenario_pair(self):
        for model in ("alpha", "beta"):
            shutil.rmtree(self.cells[model, 8])
            path = self.cells[model, 7] / "metrics.json"
            meta = json.loads(path.read_text())
            meta["learner"] = f"{model}-seed0"
            self.write(path, meta)
        self.config["models"] = {
            "Reference": {"pattern": "alpha-seed0", "seed": 0, "fixed_reference": True},
            "Treatment": {"pattern": "beta-seed0", "seed": 0, "fixed_reference": True},
        }
        self.cfg.write_text(yaml.safe_dump(self.config))
        result = self.run_stats()
        self.assertEqual(len(result["sources"]), 2)
        for test in result["tests"]:
            self.assertEqual(test["reference_seeds"], [0])
            self.assertEqual(test["treatment_seeds"], [0])
            self.assertEqual(len(test["seed_differences"]), 1)
            self.assertIsNone(test["seed_difference_sample_sd"])
            self.assertIsNone(test["seed_exact_signflip_p"])
        self.assertAlmostEqual(result["tests"][0]["delta"], 0.2)

    def test_opponent_filter_is_explicit(self):
        groups, _ = discover(
            self.logs, {**self.config, "include_opponents": ["other-opponent"]}
        )
        self.assertEqual(len(groups), 4)
        with self.assertRaisesRegex(ValueError, "No saved evaluations match"):
            discover(
                self.logs, {**self.config, "include_opponents": ["different-opponent"]}
            )

    def test_duplicate_runs_rejected(self):
        shutil.copytree(self.logs / "run1", self.logs / "run2")
        with self.assertRaisesRegex(ValueError, "Duplicate policy"):
            self.run_stats()
        self.assertFalse(self.out.exists())

    def test_failure_records_rejected(self):
        self.write(self.cells["alpha", 7] / "failed.json", [{"error": "timeout"}])
        with self.assertRaisesRegex(ValueError, "Execution failures"):
            self.run_stats()

    def test_partial_seed_panel_rejected(self):
        shutil.rmtree(self.cells["beta", 8])
        with self.assertRaisesRegex(ValueError, "Missing comparison cell"):
            self.run_stats()

    def test_unmatched_roles_rejected(self):
        p = self.cells["beta", 7] / "episodes.json"
        episodes = json.loads(p.read_text())
        episodes[0]["learner_goes_first"] = False
        self.write(p, episodes)
        with self.assertRaisesRegex(ValueError, "assignments differ"):
            self.run_stats()

    def test_incompatible_opponent_settings_rejected(self):
        p = self.cells["beta", 7] / "metrics.json"
        meta = json.loads(p.read_text())
        meta["comparison_group"] = "different-opponent-or-cap"
        self.write(p, meta)
        with self.assertRaisesRegex(ValueError, "Incompatible protocol"):
            self.run_stats()

    def serve_beta_through_other_route(self, **changes):
        for seed in (7, 8):
            p = self.cells["beta", seed] / "metrics.json"
            meta = json.loads(p.read_text())
            meta.update(opponent="other-route", comparison_group="route", **changes)
            self.write(p, meta)
        self.config["opponents"] = {"other-route": "other-opponent"}
        self.cfg.write_text(yaml.safe_dump(self.config))

    def test_opponent_route_is_pooled_only_when_configured(self):
        self.serve_beta_through_other_route()
        with self.assertRaisesRegex(ValueError, "Incompatible protocol"):
            self.run_stats()
        self.config["opponent_routes"] = {"other-route": "other-opponent"}
        self.cfg.write_text(yaml.safe_dump(self.config))
        result = self.run_stats()
        self.assertEqual(len(result["pooled_route_cells"]), 2)
        self.assertAlmostEqual(result["tests"][0]["delta"], 0.2)

    def test_pooled_route_must_match_every_other_setting(self):
        self.serve_beta_through_other_route(evaluation_settings={"max_turns": 99})
        self.config["opponent_routes"] = {"other-route": "other-opponent"}
        self.cfg.write_text(yaml.safe_dump(self.config))
        with self.assertRaisesRegex(ValueError, "exactly one matching"):
            self.run_stats()

    def test_families_have_separate_holm_corrections_and_folders(self):
        self.config["families"] = [
            {
                "name": "utility-by-dataset",
                "per_dataset": True,
                "metrics": ["macro_all_episode_utility"],
                "expected_test_count": 1,
            }
        ]
        self.cfg.write_text(yaml.safe_dump(self.config))
        results = self.run_stats()
        self.assertEqual(set(results), {"main", "utility-by-dataset"})
        self.assertEqual(results["main"]["holm_family_size"], 3)
        family = results["utility-by-dataset"]
        self.assertEqual(family["holm_family_size"], 1)
        self.assertEqual(family["tests"][0]["datasets"], ["toy"])
        self.assertEqual(
            family["tests"][0]["scenario_holm_p"],
            family["tests"][0]["scenario_permutation_p"],
        )
        for name in results:
            self.assertTrue((self.out / name / "statistical_tests.json").exists())

    def test_family_selection(self):
        self.config["families"] = [{"name": "second"}]
        self.cfg.write_text(yaml.safe_dump(self.config))
        results = run_statistics(
            self.logs, self.cfg, self.out, 100, 100, families=["second"]
        )
        self.assertEqual(set(results), {"second"})
        self.assertFalse((self.out / "main").exists())
        with self.assertRaisesRegex(ValueError, "Unknown families"):
            run_statistics(self.logs, self.cfg, self.out, 100, 100, families=["other"])

    def test_unknown_metric_rejected(self):
        self.cfg.write_text(yaml.safe_dump(dict(self.config, metrics=["utility"])))
        with self.assertRaisesRegex(ValueError, "metrics must be"):
            self.run_stats()

    def test_manifest_hash_checked(self):
        p = self.cells["alpha", 7] / "metrics.json"
        meta = json.loads(p.read_text())
        meta["manifest_sha256"] = "changed"
        self.write(p, meta)
        with self.assertRaisesRegex(ValueError, "Manifest hash mismatch"):
            self.run_stats()

    def test_selection_can_exclude_other_runs(self):
        shutil.copytree(self.logs / "run1", self.logs / "run2")
        groups, _ = discover(self.logs, dict(self.config, sources=["run1"]))
        self.assertEqual(len(groups), 4)

    def test_cli_custom_locations(self):
        root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [
                sys.executable,
                str(root / "main.py"),
                "stats",
                "--config",
                str(self.cfg),
                "--log-dir",
                str(self.logs),
                "--output-dir",
                str(self.out),
                "--permutations",
                "100",
                "--bootstrap-reps",
                "100",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue((self.out / "statistical_tests.json").exists())


if __name__ == "__main__":
    unittest.main()
