import json
import unittest

from src.envs import get_env
from src.eval.harness import _serialize_episodes, run_evaluation
from src.eval.runner import GUARD_REJECTION, GUARD_VOID_LEARNER, GUARD_VOID_OPPONENT, run_episode
from src.eval.shared import episode_from_dict

SCENARIO = {
    "counts": {"book": 1, "hat": 1, "ball": 1},
    "agents": {
        "a": {"value": {"book": 2, "hat": 4, "ball": 4}},
        "b": {"value": {"book": 5, "hat": 5, "ball": 0}},
    },
    "agent_ids": ["a", "b"],
}


def say(action):
    return f"Thought: T.\nTalk: T.\nAction: {action}"


def script(*actions):
    replies = iter(actions)
    prompts = []

    def generate(messages, temperature, top_p):
        prompts.append([dict(m) for m in messages])
        return say(next(replies))

    generate.prompts = prompts
    return generate


OFFER = "[SUBMIT_DEAL] book:{} hat:{} ball:{}"


class AcceptanceGuardTests(unittest.TestCase):
    def play(self, learner, opponent, *, threshold=0.4, learner_first=True, max_turns=4):
        return run_episode(
            get_env("dnd"), learner, opponent, json.loads(json.dumps(SCENARIO)), ["a", "b"],
            "none", 0, "learner", "opponent", max_turns=max_turns,
            learner_agent_id="a", learner_goes_first=learner_first,
            acceptance_threshold=threshold,
        )

    def test_blocked_learner_acceptance_becomes_rejection_and_play_continues(self):
        # Opponent keeps hat+ball, leaving the learner the book: 2/10.
        opponent = script(OFFER.format(0, 1, 1), OFFER.format(1, 0, 0))
        learner = script("[ACCEPT_DEAL]", "[ACCEPT_DEAL]")
        ep = self.play(learner, opponent, learner_first=False)
        self.assertEqual(ep.outcome, "deal")
        self.assertEqual(ep.learner_points, 8)
        self.assertEqual(len(ep.guard_blocks), 1)
        self.assertEqual(ep.guard_blocks[0]["accepted_by"], "learner")
        self.assertEqual(ep.guard_blocks[0]["bargained_ratio"], 0.2)
        self.assertIn("[ACCEPT_DEAL]", ep.guard_blocks[0]["original_response"])
        self.assertEqual(ep.learner_messages[2]["content"], GUARD_REJECTION)
        self.assertIn("[REJECT_DEAL]", opponent.prompts[1][-1]["content"])

    def test_blocked_opponent_acceptance_voids_agreement_for_both_sides(self):
        learner = script(OFFER.format(1, 0, 0), OFFER.format(0, 1, 1))
        opponent = script("[ACCEPT_DEAL]", "[ACCEPT_DEAL]")
        ep = self.play(learner, opponent)
        self.assertEqual(ep.outcome, "deal")
        self.assertEqual(ep.learner_points, 8)
        self.assertEqual(ep.guard_blocks[0]["accepted_by"], "opponent")
        self.assertTrue(learner.prompts[1][-1]["content"].endswith(GUARD_VOID_LEARNER))
        self.assertTrue(opponent.prompts[1][-1]["content"].startswith(GUARD_VOID_OPPONENT))

    def test_voided_offer_cannot_be_accepted_again(self):
        learner = script(OFFER.format(1, 0, 0), "[REJECT_DEAL]")
        opponent = script("[ACCEPT_DEAL]", "[ACCEPT_DEAL]")
        ep = self.play(learner, opponent)
        self.assertEqual(ep.outcome, "max_turns")
        self.assertEqual(ep.format_failures[-1]["reason"], "accept_without_offer")

    def test_block_on_last_turn_ends_without_agreement(self):
        ep = self.play(script(OFFER.format(1, 0, 0)), script("[ACCEPT_DEAL]"), max_turns=2)
        self.assertEqual(ep.outcome, "max_turns")
        self.assertIsNone(ep.learner_points)

    def test_threshold_is_inclusive_and_guard_is_off_by_default(self):
        # Hat alone is worth exactly 4/10.
        at = self.play(script(OFFER.format(0, 1, 0)), script("[ACCEPT_DEAL]"))
        self.assertEqual((at.outcome, at.guard_blocks), ("deal", []))
        off = self.play(script(OFFER.format(1, 0, 0)), script("[ACCEPT_DEAL]"), threshold=None)
        self.assertEqual((off.outcome, off.learner_points, off.guard_blocks), ("deal", 2, []))

    def test_low_proposal_is_not_blocked_before_closing(self):
        ep = self.play(script(OFFER.format(1, 0, 0)), script("[WALK_AWAY]"))
        self.assertEqual((ep.outcome, ep.guard_blocks), ("walk_away", []))

    def test_price_tasks_and_bad_thresholds_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "hidden seller cost"):
            run_episode(get_env("amazon"), None, None, {}, ["buyer", "seller"], "none", 0,
                        "l", "o", acceptance_threshold=0.4)
        for bad in (0, 1.5, "0.4", True):
            with self.assertRaises(ValueError):
                self.play(None, None, threshold=bad)
        with self.assertRaisesRegex(ValueError, "price tasks"):
            run_evaluation({"acceptance_threshold": 0.4,
                            "datasets": [{"name": "amazon", "data_path": "unused"}]})

    def test_blocks_survive_log_roundtrip(self):
        ep = self.play(script(OFFER.format(1, 0, 0)), script("[ACCEPT_DEAL]"), max_turns=2)
        restored = episode_from_dict(json.loads(json.dumps(_serialize_episodes([ep])))[0])
        self.assertEqual(restored.guard_blocks, ep.guard_blocks)
        self.assertEqual(restored.acceptance_threshold, 0.4)


if __name__ == "__main__":
    unittest.main()
