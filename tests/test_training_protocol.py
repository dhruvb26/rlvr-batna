"""Regression tests against real Cookbook types; model responses are local fakes."""
import asyncio
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.envs import get_env
from src.eval.runner import run_episode
from src.train import (
    CLIConfig, NegotiationDataset, NegotiationEnv, NegotiationGroupBuilder,
    Scenario, build_config, load_all_scenarios, load_config, save_run_manifest,
)


def response(action):
    return f"Thought: Test.\nTalk: Test.\nAction: {action}"


class Renderer:
    def parse_response(self, action):
        return {"role": "assistant", "content": action}, True

    def build_generation_prompt(self, messages):
        return messages

    def get_stop_sequences(self):
        return []


class Opponent:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.calls = 0

    async def __call__(self, messages):
        self.calls += 1
        return {"role": "assistant", "content": response(next(self.actions))}


def price_scenario():
    data = dict(title="Test", category="Test", description="", listing_price=100,
                buyer_budget=90, seller_cost=30, agent_ids=["buyer", "seller"])
    return Scenario(get_env("amazon"), data, data['agent_ids'], 'amazon')


def allocation_scenario():
    data = dict(counts=dict(book=1, hat=1, ball=1), agents={
        "agent_0": {"value": dict(book=5, hat=1, ball=1)},
        "agent_1": {"value": dict(book=0, hat=5, ball=5)},
    }, agent_ids=["agent_0", "agent_1"])
    return Scenario(get_env('dnd'), data, data['agent_ids'], 'dnd')


class TrainingProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_learner_allocation_cannot_earn_reward(self):
        opp = Opponent('[ACCEPT_DEAL]')
        env = NegotiationEnv(opp, allocation_scenario(), Renderer(), learner_id='agent_0')
        result = await env.step(response('[SUBMIT_DEAL] book:2 hat:0 ball:0'))
        self.assertEqual(result.reward, -1)
        self.assertEqual(result.metrics['outcome_format_violation'], 1)
        self.assertEqual(opp.calls, 0)
        self.assertIsNone(env.last_submit_deal)

    async def test_invalid_opponent_offer_cannot_be_accepted(self):
        opp = Opponent('[SUBMIT_DEAL] book:2 hat:0 ball:0')
        env = NegotiationEnv(opp, allocation_scenario(), Renderer(), learner_id='agent_0')
        await env.step(response('[SUBMIT_DEAL] book:1 hat:0 ball:0'))
        result = await env.step(response('[ACCEPT_DEAL]'))
        self.assertEqual(result.reward, -1)
        self.assertIsNone(env.last_submit_deal)

    async def test_rejected_offer_cannot_be_revived(self):
        opp = Opponent('[REJECT_DEAL]', '[ACCEPT_DEAL]')
        env = NegotiationEnv(opp, price_scenario(), Renderer(), max_rounds=2)
        await env.step(response('[SUBMIT_DEAL] price:40'))
        result = await env.step(response('[REJECT_DEAL]'))
        self.assertEqual(result.metrics['outcome_max_turns'], 1)
        self.assertEqual(result.reward, 0)

    async def test_last_round_opponent_can_accept(self):
        opp = Opponent('[ACCEPT_DEAL]')
        env = NegotiationEnv(opp, price_scenario(), Renderer(), max_rounds=1)
        result = await env.step(response('[SUBMIT_DEAL] price:40'))
        self.assertEqual(opp.calls, 1)
        self.assertEqual(result.metrics['outcome_deal'], 1)
        self.assertEqual(result.metrics['episode_length'], 2)
        self.assertAlmostEqual(result.reward, 50 / 60)
        saved = json.loads(result.logs['negotiation'])
        self.assertEqual(saved['deal'], {'price': 40})
        self.assertTrue(saved['scenario_id'])
        self.assertIn('buyer_budget', saved['scenario'])

    async def test_timeout_after_exactly_six_pairs(self):
        opp = Opponent(*(['[REJECT_DEAL]'] * 6))
        env = NegotiationEnv(opp, price_scenario(), Renderer(), max_rounds=6)
        for i in range(6):
            result = await env.step(response('[SUBMIT_DEAL] price:40'))
            self.assertEqual(result.episode_done, i == 5)
        self.assertEqual(opp.calls, 6)
        self.assertEqual(result.metrics['episode_length'], 12)

    async def test_price_reward_scope_and_tau(self):
        for scope, tau, expected in [('selective', .4, 1/6), ('uniform', .4, -.5), ('uniform', 0., 1/6)]:
            env = NegotiationEnv(Opponent('[ACCEPT_DEAL]'), price_scenario(), Renderer(),
                                 batna_threshold=tau, threshold_scope=scope)
            result = await env.step(response('[SUBMIT_DEAL] price:80'))
            self.assertAlmostEqual(result.reward, expected)
        for scope in ['selective','uniform']:
            env = NegotiationEnv(Opponent('[ACCEPT_DEAL]'), allocation_scenario(), Renderer(),
                                 learner_id='agent_0', batna_threshold=.4, threshold_scope=scope)
            result = await env.step(response('[SUBMIT_DEAL] book:0 hat:1 ball:1'))
            self.assertEqual(result.reward, -.5)

    async def test_regulation_on_off_and_original_response_logged(self):
        for on in [True,False]:
            env = NegotiationEnv(Opponent('[ACCEPT_DEAL]'), price_scenario(), Renderer(),
                                 max_rounds=1, economic_regulation=on)
            result = await env.step(response('[SUBMIT_DEAL] price:10'))
            self.assertEqual(result.metrics['outcome_deal'], int(not on))
            saved = json.loads(result.logs['negotiation'])
            self.assertEqual(len(saved['regulation_interventions']), int(on))
            if on:
                event = saved['regulation_interventions'][0]
                self.assertIn('[ACCEPT_DEAL]', event['original_response'])
                self.assertIn('[REJECT_DEAL]', event['replacement_response'])

    async def test_uniform_and_selective_have_same_zero_no_deal_reward(self):
        for scope in ['selective','uniform']:
            env = NegotiationEnv(Opponent(), price_scenario(), Renderer(), threshold_scope=scope,
                                 batna_threshold=.4)
            result = await env.step(response('[WALK_AWAY]'))
            self.assertEqual(result.reward, 0)

    async def test_group_prompts_identical_and_global_rng_unused(self):
        group = NegotiationGroupBuilder(Opponent(), allocation_scenario(), Renderer(), 8, seed=123)
        with patch('random.random', side_effect=AssertionError('global RNG')):
            envs = await group.make_envs()
        observations = [await env.initial_observation() for env in envs]
        self.assertTrue(all(ob == observations[0] for ob in observations))
        self.assertEqual(len({env.seed for env in envs}), 8)
        repeat = await group.make_envs()
        self.assertEqual([e.learner_id for e in envs], [e.learner_id for e in repeat])

    async def test_roles_stable_across_batch_order(self):
        ds = NegotiationDataset(Opponent(), [allocation_scenario()] * 8, Renderer(), 4, 4, seed=123)
        a = ds.get_batch(0); ds.get_batch(1); b = ds.get_batch(0)
        self.assertEqual([x.seed for x in a], [x.seed for x in b])
        self.assertEqual(len({x.seed for x in a}), 4)
        aroles = [(await g.make_envs())[0].learner_id for g in a]
        broles = [(await g.make_envs())[0].learner_id for g in b]
        self.assertEqual(aroles, broles)


class ConfigTests(unittest.TestCase):
    def test_data_seed_reproducible_and_global_rng_unchanged(self):
        specs = [dict(name='amazon', data_path='data/ahp/train')]
        state = random.getstate()
        a = load_all_scenarios(specs, target_size=20, seed=42)
        b = load_all_scenarios(specs, target_size=20, seed=42)
        c = load_all_scenarios(specs, target_size=20, seed=43)
        self.assertEqual([x.data for x in a], [x.data for x in b])
        self.assertNotEqual([x.data for x in a], [x.data for x in c])
        self.assertEqual(state, random.getstate())

    def test_unknown_settings_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'config.yaml'
            path.write_text('sead: 17\n')
            with self.assertRaisesRegex(ValueError, 'sead'):
                load_config(path)

    def test_heldout_ji_rejected(self):
        with self.assertRaisesRegex(ValueError, 'held out'):
            load_all_scenarios([dict(name='ji',data_path='data/ji/ji.test.json')])

    def test_real_config_builds_without_api_calls(self):
        cli = load_config('configs/train.yaml')
        with patch('tinker.ServiceClient', side_effect=AssertionError('API call')):
            cfg, name = build_config(cli)
        self.assertEqual(cfg.model_name, 'Qwen/Qwen3.6-35B-A3B')
        self.assertIsNone(cli.resume_run)
        self.assertEqual(cfg.dataset_builder.seed, cli.seed)
        self.assertEqual(cfg.dataset_builder.threshold_scope, 'selective')
        self.assertEqual(cfg.dataset_builder.batna_threshold, 0)
        self.assertIn(f'seed{cli.seed}',name)

    def test_smoke_project_routes_learner_and_opponent_and_restores_environment(self):
        from src.train import main
        # Build the smoke fixture locally; archived per-run configs are optional.
        import yaml
        directory = self.enterContext(tempfile.TemporaryDirectory())
        smoke_path = Path(directory) / 'smoke.yaml'
        smoke = yaml.safe_load(Path('configs/train.yaml').read_text())
        smoke.update(recipe_name='rlvr_batna_revision_smoke', run_label='smoke',
                     max_steps=2, batch_size=4, group_size=4,
                     train_temperature=0.7, save_every=1)
        smoke_path.write_text(json.dumps(smoke))
        cli = load_config(smoke_path)
        cfg, name = build_config(cli)
        self.assertTrue(name.startswith('smoke-'))
        self.assertEqual(cfg.max_steps * cfg.dataset_builder.batch_size * cfg.dataset_builder.group_size, 32)
        self.assertEqual(cfg.dataset_builder.tinker_project_id, cli.tinker_project_id)

        async def fail_after_checking_project(config):
            self.assertEqual(os.environ['TINKER_PROJECT_ID'], cli.tinker_project_id)
            self.assertEqual(config.dataset_builder.tinker_project_id, cli.tinker_project_id)
            raise RuntimeError('simulated service failure')

        for original in (None, '11111111-1111-4111-8111-111111111111'):
            with patch.dict(os.environ, {}, clear=False):
                if original is None:
                    os.environ.pop('TINKER_PROJECT_ID', None)
                else:
                    os.environ['TINKER_PROJECT_ID'] = original
                with patch('src.train.train.main', side_effect=fail_after_checking_project), \
                     patch('src.train.save_run_manifest'), patch('src.train.record_execution'), \
                     patch('src.train.cli_utils.check_log_dir'):
                    with self.assertRaisesRegex(RuntimeError, 'simulated'):
                        main(str(smoke_path))
                self.assertEqual(os.environ.get('TINKER_PROJECT_ID'), original)

    def test_project_environment_fallback_is_resolved_and_config_takes_precedence(self):
        project = '11111111-1111-4111-8111-111111111111'
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'TINKER_PROJECT_ID': project}):
            path = Path(d) / 'train.yaml'
            path.write_text('datasets: casino:data/casino/ca.train.csv\n')
            self.assertEqual(load_config(path).tinker_project_id, project)
            self.assertNotEqual(load_config('configs/train.yaml').tinker_project_id, project)

    def test_manifest_resume_rejects_seed_and_legacy_changes(self):
        cli=load_config('configs/train.yaml')
        with tempfile.TemporaryDirectory() as d:
            cfg=SimpleNamespace(log_path=d)
            save_run_manifest(cli,cfg)
            values={name:getattr(cli,name) for name in cli.__chz_fields__}
            values['resume_run']='example'
            save_run_manifest(CLIConfig(**values),cfg)
            values['seed']=cli.seed + 1
            with self.assertRaisesRegex(ValueError,'identical'):
                save_run_manifest(CLIConfig(**values),cfg)
            (Path(d)/'training_manifest.json').unlink()
            with self.assertRaisesRegex(ValueError,'identical'):
                save_run_manifest(CLIConfig(**values),cfg)

    def test_evaluation_rejects_invalid_allocation_with_guard_off(self):
        sc=allocation_scenario()
        ep=run_episode(sc.env,lambda *a:response('[SUBMIT_DEAL] book:2 hat:0 ball:0'),
                       lambda *a:response('[ACCEPT_DEAL]'),sc.data,sc.agent_ids,'none',0,'a','b',
                       max_turns=2,learner_agent_id='agent_0',learner_goes_first=True,
                       economic_regulation=False)
        self.assertNotEqual(ep.outcome,'deal')
        self.assertIsNone(ep.deal)

    def test_evaluation_rejected_offer_not_revived(self):
        sc=price_scenario()
        learner=iter(['[SUBMIT_DEAL] price:40','[REJECT_DEAL]'])
        opponent=iter(['[REJECT_DEAL]','[ACCEPT_DEAL]'])
        ep=run_episode(sc.env,lambda *a:response(next(learner)),lambda *a:response(next(opponent)),
                       sc.data,sc.agent_ids,'none',0,'a','b',max_turns=4,
                       learner_agent_id='buyer',learner_goes_first=True)
        self.assertNotEqual(ep.outcome,'deal')
