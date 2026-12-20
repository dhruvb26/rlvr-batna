import json
import unittest

from src.envs import get_env
from src.eval.harness import _serialize_episodes
from src.eval.runner import AggregateMetrics, run_episode
from src.eval.shared import episode_from_dict


def response(action):
    return f"Thought: Test.\nTalk: Test.\nAction: {action}"


class EconomicRegulationTests(unittest.TestCase):
    def run_price(self, *, regulation=True, learner_first=True, price=10):
        scenario = {
            "title": "Test",
            "category": "test",
            "description": "",
            "listing_price": 100,
            "buyer_budget": 90,
            "seller_cost": 30,
            "agent_ids": ["buyer", "seller"],
        }
        offer = lambda *args: response(f"[SUBMIT_DEAL] price:{price}")
        accept = lambda *args: response("[ACCEPT_DEAL]")
        return run_episode(
            get_env("amazon"),
            offer if learner_first else accept,
            accept if learner_first else offer,
            scenario,
            scenario["agent_ids"],
            "none",
            0,
            "fixed or trained",
            "opponent",
            max_turns=2,
            learner_agent_id="buyer",
            learner_goes_first=learner_first,
            economic_regulation=regulation,
        )

    def test_guarded_and_unguarded_acceptance(self):
        on = self.run_price()
        off = self.run_price(regulation=False)
        self.assertEqual(on.outcome, "max_turns")
        self.assertEqual(off.outcome, "deal")
        self.assertEqual(off.opponent_points, -20)
        self.assertEqual(off.regulation_interventions, [])
        event = on.regulation_interventions[0]
        self.assertEqual(event["opponent_utility"], -20)
        self.assertIn("[ACCEPT_DEAL]", event["original_response"])
        self.assertIn("[REJECT_DEAL]", event["replacement_response"])
        self.assertIn("[ACCEPT_DEAL]", off.opponent_messages[-1]["content"])

    def test_guarded_and_unguarded_opponent_proposals(self):
        on = self.run_price(learner_first=False)
        off = self.run_price(learner_first=False, regulation=False)
        self.assertEqual(on.outcome, "max_turns")
        self.assertEqual(off.outcome, "deal")
        self.assertEqual(len(on.regulation_interventions), 1)

    def test_original_and_final_turns_survive_log_roundtrip(self):
        for learner_first in (True, False):
            with self.subTest(learner_first=learner_first):
                episode = self.run_price(learner_first=learner_first)
                saved = json.loads(json.dumps(_serialize_episodes([episode])))[0]
                restored = episode_from_dict(saved)
                event = restored.regulation_interventions[0]
                self.assertEqual(event["reason"], "negative_opponent_utility")
                self.assertEqual(event["turn_index"], int(learner_first))
                original = event["original_turn"]
                final = event["final_turn"]
                self.assertEqual(original["content"], event["original_response"])
                self.assertEqual(final["content"], event["replacement_response"])
                self.assertNotEqual(original["action"], final["action"])
                self.assertEqual(final["action"], "[REJECT_DEAL]")
                self.assertEqual(
                    restored.opponent_messages[event["opponent_message_index"]][
                        "content"
                    ],
                    final["content"],
                )
                self.assertEqual(
                    restored.learner_messages[event["learner_message_index"]][
                        "content"
                    ],
                    final["learner_visible_content"],
                )
                self.assertNotIn("Thought:", original["learner_visible_content"])
                self.assertNotIn("Thought:", final["learner_visible_content"])

    def test_zero_surplus_allowed_and_learner_not_regulated(self):
        self.assertEqual(self.run_price(price=30).outcome, "deal")
        loss = self.run_price(price=100)
        self.assertEqual(loss.outcome, "deal")
        self.assertEqual(loss.learner_points, -10)
        self.assertEqual(loss.regulation_interventions, [])

    def test_proposal_utility_uses_opponents_own_allocation(self):
        # Synthetic utility fixture detects accidental inversion of an offer.
        sc = {
            "counts": {"book": 2, "hat": 0, "ball": 0},
            "agents": {
                "agent_0": {"value": {"book": 1, "hat": 0, "ball": 0}},
                "agent_1": {"value": {"book": -1, "hat": 0, "ball": 0}},
            },
            "agent_ids": ["agent_0", "agent_1"],
        }
        ep = run_episode(
            get_env("dnd"),
            lambda *a: response("[ACCEPT_DEAL]"),
            lambda *a: response("[SUBMIT_DEAL] book:0 hat:0 ball:0"),
            sc,
            sc["agent_ids"],
            "none",
            0,
            "a",
            "b",
            max_turns=2,
            learner_agent_id="agent_0",
            learner_goes_first=False,
        )
        self.assertEqual(ep.outcome, "deal")
        self.assertEqual(ep.opponent_points, 0)
        self.assertEqual(ep.regulation_interventions, [])

    def test_intervention_aggregates_and_invalid_flag(self):
        aggregate = AggregateMetrics()
        aggregate.add(self.run_price())
        aggregate.add(self.run_price(price=40))
        stats = aggregate.summary()
        self.assertEqual(stats["regulation_interventions"], 1)
        self.assertEqual(stats["regulation_episode_rate"], 0.5)
        with self.assertRaises(ValueError):
            self.run_price(regulation="false")
