# R1 #4, multi-only Surplus control: new results and raw data

Last updated 2026-12-19.

**Targets: reviewer comment 4, "Add experiments".** The reviewer says the multi-issue-only ablation has no matching multi-issue-only Surplus control. Without one, the held-out Job Interview performance cannot be attributed to threshold training rather than to the different training data.

## 1. Result

We trained the missing control: the Surplus reward on CaSiNo and DnD only, seeds 42, 43 and 44 (80 steps, the same setup as multi-only Selective). We then evaluated it on all five datasets against GPT-5.4, GPT-5.4-mini and Qwen3.6.

In short, four things (numbers are utility against GPT-5.4 unless noted):

1. **Job Interview: the gain comes from the training mix, not the threshold.** Multi-only Surplus also beats joint Surplus on JI (.6905 vs .6490). Between the two multi-only agents there is no consistent winner on JI.
2. **Price tasks: the threshold helps a little, even with no price training.** Multi-only Selective beats multi-only Surplus on AHP (+.0732) and CRA (+.0297), and on price tasks against all three opponents. These are descriptive gaps. Per-dataset tests of these gaps were chosen after the results were seen; they are in section 5 as an optional addition.
3. **Price tasks: the big gains still need price data.** Price average: multi-only Surplus .0118, untrained .0574, multi-only Selective .0632, joint Surplus .3215, joint Selective .3967.
4. **CaSiNo and DnD: Surplus is better.** Multi-only Surplus has the best CA (.6496) and DnD (.7510) scores in Table 6.

## 2. Updated tables

### Table 6 (`tab:mechanism_utility`), against GPT-5.4

| Condition | AHP | CRA | CA | DnD | JI |
| --- | --- | --- | --- | --- | --- |
| Untrained | .0913 | .0234 | .4881 | .5990 | .5927 |
| Surplus | .3530 ± .1231 | .2899 ± .1113 | .5753 ± .0486 | .7313 ± .0393 | .6490 ± .0448 |
| **Multi-only Surplus (new)** | .0425 ± .0302 | −.0189 ± .0213 | **.6496** ± .0246 | **.7510** ± .0364 | .6905 ± .0255 |
| Selective (τ=.4) | .4124 ± .1001 | **.3810** ± .0576 | .5845 ± .0547 | .7343 ± .0205 | .6520 ± .0810 |
| Uniform (τ=.4) | **.4178** ± .0483 | .3791 ± .0178 | .5911 ± .0186 | .7070 ± .0125 | .6900 ± .0163 |
| Multi-only (τ=.4) | .1157 ± .0449 | .0107 ± .0151 | .6197 ± .0771 | .7217 ± .0273 | **.7122** ± .0203 |

### Price-task averages for the `rev:multionly` paragraph

These are the AHP and CRA means, in the same form as the manuscript's existing numbers. Each one is computed from the saved episodes.

| Opponent | Multi-only Selective | Joint Selective | Multi-only Surplus (new) | Joint Surplus | Untrained |
| --- | --- | --- | --- | --- | --- |
| GPT-5.4 | .0632 | .3967 | .0118 | .3215 | .0574 |
| GPT-5.4-mini | .1202 | .5379 | .0845 | .4356 | no run |
| Qwen3.6 (frozen) | .3633 | .8979 | .2739 | .8637 | .2768 |

### Against GPT-5.4-mini and Qwen3.6 (reference only, not in the manuscript)

The manuscript has no per-dataset table for these two opponents. For them, the `rev:multionly` paragraph (line 392) gives only the price-task average (AHP and CRA) of multi-only Selective against joint Selective: ".1202 versus .5379" for GPT-5.4-mini and ".3633 versus .8979" for the frozen opponent.

| Opponent | Condition | AHP | CRA | CA | DnD | JI |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-5.4-mini | Surplus | .4677 ± .1250 | .4035 ± .0963 | .6125 ± .0298 | .7073 ± .0301 | .5105 ± .0835 |
| | **Multi-only Surplus (new)** | .1492 ± .0348 | .0199 ± .0200 | **.6478** ± .0171 | **.7560** ± .0465 | **.6717** ± .0742 |
| | Selective (τ=.4) | **.5723** ± .0396 | **.5035** ± .1218 | .6078 ± .0245 | .7483 ± .0332 | .5553 ± .1412 |
| | Uniform (τ=.4) | .5453 ± .0370 | .4959 ± .0490 | .6070 ± .0016 | .7423 ± .0330 | .5101 ± .0052 |
| | Multi-only (τ=.4) | .1829 ± .0708 | .0574 ± .0135 | .5881 ± .0570 | .7293 ± .0529 | .6128 ± .0544 |
| Qwen3.6 | Untrained | .2991 | .2544 | .4832 | .6030 | .4555 |
| | Surplus | .8277 ± .0297 | .8997 ± .0164 | .6122 ± .0484 | .7790 ± .0195 | .5410 ± .0587 |
| | **Multi-only Surplus (new)** | .3204 ± .0565 | .2275 ± .0679 | **.7011** ± .0424 | **.8317** ± .0321 | .5834 ± .0526 |
| | Selective (τ=.4) | **.8741** ± .0292 | **.9217** ± .0273 | .6009 ± .0150 | .7567 ± .0501 | .5660 ± .0898 |
| | Uniform (τ=.4) | .8686 ± .0132 | .9160 ± .0300 | .5829 ± .0426 | .7780 ± .0321 | .5626 ± .0924 |
| | Multi-only (τ=.4) | .3952 ± .0171 | .3313 ± .0455 | .6892 ± .0454 | .8200 ± .0069 | **.6189** ± .0408 |

### Significance tests

Each test is a paired scenario permutation test with 20,000 label swaps. A scenario's swap is shared across its three seeds. Bold means Holm p < .05.

**Main family (288 tests).** These are the 18 tests added to the paper's 270. They cover GPT-5.4 and Qwen3.6, over all five datasets. Adding them changes no existing conclusion.

| Opponent | Comparison | Utility | Deal rate | Deal quality |
| --- | --- | --- | --- | --- |
| GPT-5.4 | multi-only Selective − multi-only Surplus | +.0131 (p = 1.0) | +1.29 pp (p = 1.0) | +.0404 (**p = .0144**) |
| GPT-5.4 | multi-only Surplus − untrained | +.0640 (**p = .0144**) | +4.58 pp (p = .2040) | +.0441 (**p = .0144**) |
| GPT-5.4 | multi-only Surplus − joint Surplus | −.0968 (**p = .0144**) | −5.93 pp (**p = .0144**) | −.1078 (**p = .0144**) |
| Qwen3.6 | multi-only Selective − multi-only Surplus | +.0381 (**p = .0339**) | −1.61 pp (p = 1.0) | +.0524 (**p = .0144**) |
| Qwen3.6 | multi-only Surplus − untrained | +.1137 (**p = .0144**) | +5.87 pp (**p = .0144**) | +.0834 (**p = .0144**) |
| Qwen3.6 | multi-only Surplus − joint Surplus | −.1991 (**p = .0144**) | +0.52 pp (p = 1.0) | −.2009 (**p = .0144**) |

The two GPT opponents were reached through ASU CreateAI for these runs. All earlier runs used OpenAI directly. The tests treat the two routes as the same opponent.

## 3. Raw data for the new runs

Training (multi-only Surplus):

| Seed | Run directory (`logs/negotiation/`) | W&B |
| --- | --- | --- |
| 42 | `ijpr-multi-ablation-qwen3.6-35b-a3b-surplus-multiOnly-regOn-seed42-20261215-130649-962449` | https://wandb.ai/dhruvb26-asu/rlvr-batna-maj-revision/runs/214b3dc8 |
| 43 | `ijpr-multi-ablation-qwen3.6-35b-a3b-surplus-multiOnly-regOn-seed43-20261215-162121-868133` | https://wandb.ai/dhruvb26-asu/rlvr-batna-maj-revision/runs/acc5a0d6 |
| 44 | `ijpr-multi-ablation-qwen3.6-35b-a3b-surplus-multiOnly-regOn-seed44-20261215-191659-423410` | https://wandb.ai/dhruvb26-asu/rlvr-batna-maj-revision/runs/ea4e1e2b |

Evaluations (`logs/eval/`). In each run, results are in `<dataset>/<learner>_vs_<opponent>/`: `episodes.json` holds the conversations and `metrics.json` holds the scores.

| Seed | Opponents | Run directory |
| --- | --- | --- |
| 42 | GPT-5.4, GPT-5.4-mini | `multi-only-surplus-seed42-step80-gpt-asu-createai/run_20261215_215040_402952` |
| 42 | Qwen3.6 only (its GPT folders are empty) | `multi-only-surplus-seed42-step80-three-opponents/run_20261215_212515_765220` |
| 43 | All three | `multi-only-surplus-seed43-step80-three-opponents/run_20261216_003318_216841` |
| 44 | All three | `multi-only-surplus-seed44-step80-three-opponents/run_20261216_030553_346751` |

Tests:
- 288-test family: `files/multi-only-surplus-2026-12-15/stats-cross-route/full-panel-288/statistical_tests.json`. To regenerate, run `python main.py stats --family main-with-multi-only-surplus`.
- Per-dataset tests (optional, section 5): `per_dataset_tests.json` in this folder.

`logs/` and `files/` are ignored by git, so no commit backs them up. A copy of everything above, plus the saved evaluations of every condition these results are compared with, is in `r1-4-multi-only-surplus-raw-data.zip` in this folder: 175 MB zipped, 3.0 GB unzipped. Each file keeps its repo-relative path, so unzipping it at the repository root fills `logs/`. Then `uv run python <this folder>/reproduce.py --tests` recomputes every number in this file and marks each one OK or DIFF.

## 4. Where this goes in the manuscript

Line numbers refer to `IJPR-ReinfLearning4NegotiationBots.tex` on the local Overleaf branch `r1-4-multi-only-surplus-numbers-2026-12-20`.

**Already changed, in green, in local commit `eba0bf1` (not pushed):**

| Where | Change |
| --- | --- |
| Table 6, `tab:mechanism_utility` (row at line 400) | Multi-only Surplus row added after Surplus. Bold moved to it for CA and DnD |
| `rev:multionly` (line 392) | Multi-only Surplus price averages added after the existing Selective ones: .0118 vs .3215, .0845 vs .4356, .2739 vs .8637 (multi-only vs joint Surplus) |
| Statistics paragraph, `rev:stats` (line 214) | 270 → 288, twice |
| Provider paragraph, `rev:providers` (line 562) | "all 270 cells" → 288 |
| `rev:bootstrap` (line 360) | Holm p .0135 → .0144 and .5616 → .5928 |
| `rev:uniform` (390), `rev:multionly` (392), nine-opponent appendix paragraph (926) | Holm p .0135 → .0144 |

**Needs changes:**

| Where | Issue |
| --- | --- |
| Section 4.5 opening (line 384) | Says multi-only training uses only the Threshold reward |
| Table 6 caption (line 395) | Same. |
| `rev:multionly` (line 392) | "Because no multi-only \Surplus control was trained…" is now false. |
| `rev:mechconc` (line 413) | "only when price data are present in joint training" is contradicted by the small price effect above |
| `rev:providers` (line 562) | Says the GPT opponents ran through the OpenAI API. The new runs used ASU CreateAI |
| Setup, `rev:conditions` (line 191) | The list of ablation conditions does not mention multi-only training |
| `correspondence_letter.tex`, R1 #4 reply | Still says 270 and .0135, and still says no multi-only Surplus control was trained |
