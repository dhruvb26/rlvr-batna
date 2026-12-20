# R1 #3, training without economic regulation: new results and raw data

Last updated 2026-12-20. Nothing in Overleaf has been edited.

**Targets: reviewer comment 3, "The regulation-related confound has been reduced but not eliminated."** The reviewer asks for "at least one limited training-side comparison where a relevant condition is trained without regulation".

## 1. What we ran

- Surplus and Selective (τ=.4), each retrained with regulation off, on seeds 43 and 44. Nothing else changed.
- Each was evaluated on all five datasets against GPT-5.4, GPT-5.4-mini and Qwen3.6, with evaluation regulation on as in the main panel.
- Four training runs and 6,204 evaluation episodes, with no failures. Tinker training cost $733.29.

## 2. Results

- **Neither agent got worse without regulation.** The trained policies do not depend on it.
- **Surplus got better.** Its five-dataset utility rose against all three opponents in both seeds: +.0572, +.0784 and +.0323 (all significant).
- **Selective changed little:** −.0154, +.0478 and +.0078. Only the gain against GPT-5.4-mini is significant.
- **So Selective no longer beats Surplus.** With both trained without regulation, the utility difference is −.0278 against GPT-5.4 (significant, Selective behind), +.0281 against GPT-5.4-mini and −.0145 against Qwen3.6 (neither significant). With both regulated, on the same seeds, it is +.0449, +.0587 (both significant) and +.0099.
- **The deal-quality advantage goes too.** Without regulation, Selective's deal quality is level with Surplus against GPT-5.4, higher against GPT-5.4-mini (not significant) and lower against Qwen3.6 (significant).
- **Below-cost deals did occur in training:** 1.18% to 1.75% of price-task episodes in the four new runs, and none in the regulated runs.
- **In the original runs, regulation touched 3.05% to 3.29% of price-task training episodes**, about equally for both rewards. These are the figures already in the manuscript.

## 3. Key tests

All-episode utility on all five datasets, two-seed means. Paired scenario permutation tests, Holm-corrected within a family of 36 tests. Bold means Holm p < .05.

| Comparison | Opponent | Utility difference | By seed (43, 44) | 95% CI | Holm p |
| --- | --- | --- | --- | --- | --- |
| Selective − Surplus, both trained without regulation | GPT-5.4 | -.0278 | -.0013, -.0543 | [-.0455, -.0098] | **.0480** |
| Selective − Surplus, both trained without regulation | GPT-5.4-mini | +.0281 | +.0684, -.0122 | [+.0031, +.0553] | .5062 |
| Selective − Surplus, both trained without regulation | Qwen3.6 | -.0145 | +.0088, -.0379 | [-.0344, +.0056] | 1.0 |
| Selective − Surplus, both regulated (same seeds) | GPT-5.4 | +.0449 | +.0896, +.0002 | [+.0264, +.0637] | **.0018** |
| Selective − Surplus, both regulated (same seeds) | GPT-5.4-mini | +.0587 | +.0712, +.0461 | [+.0327, +.0864] | **.0018** |
| Selective − Surplus, both regulated (same seeds) | Qwen3.6 | +.0099 | -.0175, +.0374 | [-.0112, +.0320] | 1.0 |
| Surplus: without − with regulation | GPT-5.4 | +.0572 | +.0472, +.0673 | [+.0385, +.0760] | **.0018** |
| Surplus: without − with regulation | GPT-5.4-mini | +.0784 | +.0351, +.1216 | [+.0507, +.1059] | **.0018** |
| Surplus: without − with regulation | Qwen3.6 | +.0323 | +.0081, +.0565 | [+.0121, +.0539] | **.0480** |
| Selective: without − with regulation | GPT-5.4 | -.0154 | -.0436, +.0128 | [-.0320, +.0005] | .8742 |
| Selective: without − with regulation | GPT-5.4-mini | +.0478 | +.0323, +.0633 | [+.0243, +.0715] | **.0024** |
| Selective: without − with regulation | Qwen3.6 | +.0078 | +.0345, -.0188 | [-.0141, +.0296] | 1.0 |

## 4. Tables for the manuscript

**No number in an existing table changes.** `tab:regulation` (evaluation with regulation on and off) stays as it is. The new results need one new table.

### New table, `tab:regulation_training`

Two-seed means ± sample SD (seeds 43 and 44). Deal quality and utility weight the five datasets equally. The regulation-on rows are the two matching seeds of the main experiments, so they differ from the three-seed means elsewhere in the paper.

| Opponent | Reward | Training regulation | Deal quality | All-episode utility | Deal rate (%) |
| --- | --- | --- | --- | --- | --- |
| GPT-5.4 | Surplus | On | .5147 ± .0073 | .4952 ± .0069 | 95.65 ± 2.60 |
| GPT-5.4 | Surplus | Off | .6008 ± .0080 | .5524 ± .0073 | 91.01 ± 3.15 |
| GPT-5.4 | Selective (τ=.4) | On | .5950 ± .0532 | .5400 ± .0701 | 89.85 ± 3.97 |
| GPT-5.4 | Selective (τ=.4) | Off | .5870 ± .0211 | .5246 ± .0302 | 88.49 ± 2.33 |
| GPT-5.4-mini | Surplus | On | .5710 ± .0356 | .5196 ± .0581 | 91.39 ± 4.51 |
| GPT-5.4-mini | Surplus | Off | .6766 ± .0147 | .5980 ± .0030 | 88.78 ± 2.46 |
| GPT-5.4-mini | Selective (τ=.4) | On | .6607 ± .0334 | .5783 ± .0759 | 87.43 ± 7.11 |
| GPT-5.4-mini | Selective (τ=.4) | Off | .7049 ± .0000 | .6261 ± .0540 | 89.36 ± 7.39 |
| Qwen3.6 | Surplus | On | .7787 ± .0229 | .7209 ± .0268 | 91.88 ± 0.82 |
| Qwen3.6 | Surplus | Off | .8267 ± .0137 | .7532 ± .0073 | 90.52 ± 2.19 |
| Qwen3.6 | Selective (τ=.4) | On | .8123 ± .0043 | .7308 ± .0120 | 89.36 ± 0.82 |
| Qwen3.6 | Selective (τ=.4) | Off | .8067 ± .0125 | .7387 ± .0257 | 91.39 ± 4.79 |

```latex
\begin{table}[!t]
\tbl{\revnew{Training without economic regulation. \Surplus and Selective ($\tau{=}.4$) agents trained with regulation on or off, evaluated on all five datasets with evaluation regulation on. Entries are two-seed means $\pm 1$ sample SD (training seeds 43 and 44; 517 scenarios per seed). Deal quality and all-episode utility weight the five datasets equally; deal rate pools episodes within a seed. The regulation-on rows are the two matching seeds of the main experiments, so they differ from the three-seed means reported elsewhere.}}
{\begin{tabular}{lll>{\color[rgb]{0,0.55,0}}c>{\color[rgb]{0,0.55,0}}c>{\color[rgb]{0,0.55,0}}c} \toprule
\textbf{Opponent} & \textbf{Reward} & \textbf{Training regulation} & \multicolumn{1}{c}{\textbf{Deal quality}} & \multicolumn{1}{c}{\textbf{All-episode utility}} & \multicolumn{1}{c}{\textbf{Deal rate (\%)}} \\ \midrule
\model{GPT-5.4} & \Surplus & On & .5147 $\pm$ .0073 & .4952 $\pm$ .0069 & 95.65 $\pm$ 2.60 \\
 & \Surplus & Off & .6008 $\pm$ .0080 & .5524 $\pm$ .0073 & 91.01 $\pm$ 3.15 \\
 & Selective & On & .5950 $\pm$ .0532 & .5400 $\pm$ .0701 & 89.85 $\pm$ 3.97 \\
 & Selective & Off & .5870 $\pm$ .0211 & .5246 $\pm$ .0302 & 88.49 $\pm$ 2.33 \\ \midrule
\model{GPT-5.4-mini} & \Surplus & On & .5710 $\pm$ .0356 & .5196 $\pm$ .0581 & 91.39 $\pm$ 4.51 \\
 & \Surplus & Off & .6766 $\pm$ .0147 & .5980 $\pm$ .0030 & 88.78 $\pm$ 2.46 \\
 & Selective & On & .6607 $\pm$ .0334 & .5783 $\pm$ .0759 & 87.43 $\pm$ 7.11 \\
 & Selective & Off & .7049 $\pm$ .0000 & .6261 $\pm$ .0540 & 89.36 $\pm$ 7.39 \\ \midrule
\model{Qwen3.6} & \Surplus & On & .7787 $\pm$ .0229 & .7209 $\pm$ .0268 & 91.88 $\pm$ 0.82 \\
 & \Surplus & Off & .8267 $\pm$ .0137 & .7532 $\pm$ .0073 & 90.52 $\pm$ 2.19 \\
 & Selective & On & .8123 $\pm$ .0043 & .7308 $\pm$ .0120 & 89.36 $\pm$ 0.82 \\
 & Selective & Off & .8067 $\pm$ .0125 & .7387 $\pm$ .0257 & 91.39 $\pm$ 4.79 \\
\bottomrule
\end{tabular}}
\label{tab:regulation_training}
\end{table}
```

The table uses the green `\revnew` colour for round-2 changes.

## 5. Manuscript edits if these results go in

Line numbers are for `IJPR-ReinfLearning4NegotiationBots.tex` on the Overleaf branch `minimal-number-updates` (commit d4e723d). Wording is a suggestion.

### Must change: the current text would be wrong

| Line | Where | Current text | Change to |
| --- | --- | --- | --- |
| 432 | Sec. `sec:regulation`, `rev:regpanel`, last sentence | "Training without regulation, relaxed-regime training, and broad multi-dataset regulation experiments were not performed." | "Relaxed-regime training was not performed; training without regulation is reported next." |
| 489 | Discussion, `rev:regulation` | "All learners were trained with regulation, so whether a policy trained without it would come to rely on the protection remains untested, and testing it requires a redesigned opponent model." | "Policies trained without regulation did not degrade (Table `tab:regulation_training`), but the \Threshold utility advantage over \Surplus was not observed there, on two seeds." |
| 500 | Future work, "Third, …" | "training should be repeated without the simulator's deal-regulation safeguard, evaluation extended beyond the price-only panel where regulation was disabled" | "training without the deal-regulation safeguard should be extended to more seeds, the Uniform condition and the threshold sweep" |
| 555 | Appendix `sec:mdp`, Deal regulation | "tests the sensitivity of the results to this safeguard at evaluation" | "tests the sensitivity of the results to this safeguard at evaluation and in training" |

### Add: new paragraph and table

Insert after line 434 (`rev:regopp`), before the next subsection, followed by the table in section 4:

```latex
\revnew{To test the training side directly, we retrained \Surplus and Selective ($\tau{=}.4$) with regulation disabled, on training seeds 43 and 44 with no other change, and evaluated them on all five datasets against \model{GPT-5.4}, \model{GPT-5.4-mini}, and the frozen training opponent, with evaluation regulation on (Table~\ref{tab:regulation_training}). Without regulation, 1.18--1.75\% of price-task training episodes closed below the seller's cost. Neither agent degraded. \Surplus improved: its all-episode utility rose by $.0572$, $.0784$, and $.0323$ against the three opponents (Holm-adjusted $p=.0018$, $.0018$, and $.0480$ in a separate family of 36 paired tests). Selective changed little ($-.0154$, $+.0478$, and $+.0078$; only the second is significant, $p=.0024$). The Selective advantage over \Surplus under regulated training ($+.0449$ and $+.0587$ against the two GPT opponents on these seeds, both $p=.0018$) was therefore not observed when both rewards were trained without regulation: $-.0278$ against \model{GPT-5.4} ($p=.0480$), $+.0281$ against \model{GPT-5.4-mini} ($p=.5062$), and $-.0145$ against the frozen opponent ($p=1.0$). With two seed pairs an exact whole-seed test cannot go below $p=.5$, and the GPT opponents were served through a different API route than in the regulated runs, so these results describe the observed checkpoints.\label{rev:regtrain}}
```

### Claims to qualify: true only for regulated training

| Line | Where | Current text | Suggested qualification |
| --- | --- | --- | --- |
| 67 | Abstract | "Adding the threshold yields fewer low-value acceptances and higher earnings per negotiation, with gains surviving multiple-comparison correction." | Add the condition, for example "…under the benchmark's deal-regulation safeguard; without it in training, the surplus-trained agent improves and the earnings gain is not observed." |
| 102 | Introduction, "Second, walk-away discipline pays: … earns more per negotiation than its surplus-trained counterpart" | Same claim | Same condition, with a pointer to Section `sec:regulation` |
| 390 | `rev:uniform`: "both conditions improve observed all-episode utility over \Surplus against all nine opponents" | Regulated training only | Add "under regulated training" or a pointer to the new paragraph |
| 413 | `rev:mechconc`: "threshold training makes the policy more assertive and more selective across the whole task mix" | Regulated training only | Same |

### Optional

| Line | Where | Change |
| --- | --- | --- |
| 214 | `rev:stats` | Add: "The training-regulation comparison uses a separate Holm family of 36 tests on two seed pairs, where the minimum whole-seed $p$ is $.5$." The 288-test family and its p-values do not change. |
| 417 | `sec:regulation`, opening | "All policies were trained with regulation on; this is an evaluation sensitivity check" still holds for `tab:regulation`. Add "The second part of this section varies training." |

## 6. Raw data and how to reproduce

Training runs without regulation (`logs/negotiation/`):

| Reward | Seed | Run directory | W&B | Below-cost deals in training |
| --- | --- | --- | --- | --- |
| Surplus | 43 | `ijpr-regoff-qwen3.6-35b-a3b-surplus-all-regOff-seed43-20261218-185858-593480` | https://wandb.ai/dhruvb26-asu/rlvr-batna-maj-revision/runs/91a64e99 | 241 of 20,400 price episodes (1.18%) |
| Selective | 43 | `ijpr-regoff-qwen3.6-35b-a3b-selective-tau0.4-all-regOff-seed43-20261219-145649-047264` | https://wandb.ai/dhruvb26-asu/rlvr-batna-maj-revision/runs/b0320692 | 357 of 20,400 (1.75%) |
| Surplus | 44 | `ijpr-regoff-qwen3.6-35b-a3b-surplus-all-regOff-seed44-20261220-010648-264388` | https://wandb.ai/dhruvb26-asu/rlvr-batna-maj-revision/runs/66a5520f | 330 of 20,616 (1.60%) |
| Selective | 44 | `ijpr-regoff-qwen3.6-35b-a3b-selective-tau0.4-all-regOff-seed44-20261220-010653-348508` | https://wandb.ai/dhruvb26-asu/rlvr-batna-maj-revision/runs/ee37f337 | 336 of 20,616 (1.63%) |

The Surplus seed-43 run was resumed once from its update-60 checkpoint, so its `metrics.jsonl` has two rows for updates 60 to 64.

Evaluations (`logs/eval/`). In each run, results are in `<dataset>/<learner>_vs_<opponent>/`: `episodes.json` holds the conversations and `metrics.json` holds the scores.

| Runs | Run directory |
| --- | --- |
| Surplus, regulation off, seed 43 | `regoff-surplus-seed43-step80-three-opponents/run_20261219_183159_880534` |
| Selective, regulation off, seed 43 | `regoff-selective-seed43-step80-three-opponents/run_20261220_052513_211508` |
| Both rewards, regulation off, seed 44 | `regoff-seed44-step80-three-opponents/run_20261220_174416_316851` |
| Regulated, GPT-5.4 | `surplus-seed43-gpt54-openai/run_20260930_003426_461259`, `surplus-seed44-gpt54-openai/run_20260930_205033_077559`, `selective-seed43-gpt54-openai/run_20260930_003431_868766`, `selective-seed44-gpt54-openai/run_20260930_205036_113426` |
| Regulated, GPT-5.4-mini | `opponents/gpt-5.4-mini-all-seeds/run_20261001_165840_762178` |
| Regulated, Qwen3.6 | `opponents/qwen3.6-35b-a3b-tinker-all-seeds/run_20261001_050210_578506` |

Tests: `logs/stats/regulation-off-five-dataset`, `regulation-off-price` and `regulation-off-multi-issue`, 36 tests each. The families are defined at the end of `configs/stats.yaml`.

`logs/` is ignored by git, so no commit backs these up. `r1-3-regulation-off-raw-data.zip` in this folder holds everything above: 100 MB zipped, 2.1 GB unzipped. Each file keeps its repo-relative path, so the zip unpacks into the repository root. For the two regulated all-seeds runs it holds only the Surplus and Selective cells of seeds 43 and 44. It also holds the rollouts of the four new training runs, the regulation counts for the original runs (`logs/stats/regulation-off-training-counts/`), and the Selective training config (`logs/launch/regoff-selective-train.yaml`).

To check the numbers, unzip it in the repository root and run:

```
uv run python ijpr-submission/r1-3-regulation-off-training-2026-12-20/reproduce.py --tests --training
```

It recomputes the table in section 4, the twelve tests in section 3 and the below-cost counts above, and marks each OK or DIFF. The code comes from the repository; the regulation-off test families need the current `configs/stats.yaml` and `src/stats.py`.
