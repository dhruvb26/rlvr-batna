# R1 #2, runtime acceptance guard: results

Last updated 2026-12-20. Nothing in Overleaf has been edited. No training was run. Every number below is in `results.json` in this folder.

**Targets: reviewer comment 2, "A training time penalty doesn't guarantee that the manager's acceptance rule will be followed."** The threshold changes the reward during training, but nothing stops the deployed agent from closing a deal below τ. The reviewer says a claim of binding control needs an acceptance check at inference time, with a clear, observable criterion. Without one, the paper should call the reward a soft training signal.

## 1. Result

We added that check and tested it on the existing checkpoints against GPT-5.4.

1. **The guard works.** It blocked every deal below .4 on CaSiNo, DnD and JI.
2. **It costs almost nothing.** All-episode utility moved by at most .0033 in any condition. If every blocked deal had ended with no agreement, the loss would be at most .0050.
3. **It rarely fires.** It blocked 17 (Surplus), 12 (Selective) and 5 (Uniform) of 972 episodes each.
4. **With the guard on, Surplus and Selective have the same utility** on these tasks (.6552 and .6551). So this test does not show that threshold training adds multi-issue utility beyond a hard rule. Selective keeps higher deal quality.
5. **Price tasks were not tested.** Their ratio uses the seller's hidden cost, which the buyer cannot observe.

## 2. Tables

### New table, `tab:guard`

Each condition has 972 episodes: 324 scenarios × training seeds 42, 43 and 44. Guarded values average ten replays of each blocked episode. A failed negotiation scores 0 utility. Utility and quality weight the three tasks equally, then the seeds.

| Condition | Blocked | Utility, no guard | Utility, guard | Quality, no guard | Quality, guard | Deal rate, no guard | Deal rate, guard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Surplus | 17 (1.7%) | .6519 | .6552 | .6698 | .6780 | 97.33% | 96.71% |
| Selective (τ=.4) | 12 (1.2%) | .6570 | .6551 | .6832 | .6889 | 95.88% | 94.94% |
| Uniform (τ=.4) | 5 (0.5%) | .6627 | .6635 | .6904 | .6930 | 96.19% | 95.98% |

Worst case, with every blocked deal ending in no agreement: utility .6469, .6531 and .6612. Differences are descriptive; no significance test was run.

```latex
\begin{table}[!t]
\tbl{\revnew{Runtime acceptance guard on the multi-issue tasks (CaSiNo, DnD, JI) against \model{GPT-5.4}. The guard blocks any closing deal whose learner bargained ratio is below $.4$. Each condition has 972 episodes (324 scenarios, three training seeds). Guarded values average ten resampled continuations of each blocked episode; all other episodes are unchanged. Utility and quality weight tasks, then seeds, equally. Differences are descriptive.}}
{\begin{tabular}{lccccccc} \toprule
 & & \multicolumn{2}{c}{\textbf{All-episode utility}} & \multicolumn{2}{c}{\textbf{Deal quality}} & \multicolumn{2}{c}{\textbf{Deal rate (\%)}} \\
\textbf{Condition} & \textbf{Blocked} & No guard & Guard & No guard & Guard & No guard & Guard \\ \midrule
\Surplus & 17 (1.7\%) & .6519 & .6552 & .6698 & .6780 & 97.33 & 96.71 \\
Selective ($\tau{=}.4$) & 12 (1.2\%) & .6570 & .6551 & .6832 & .6889 & 95.88 & 94.94 \\
Uniform ($\tau{=}.4$) & 5 (0.5\%) & .6627 & .6635 & .6904 & .6930 & 96.19 & 95.98 \\
\bottomrule
\end{tabular}}
\label{tab:guard}
\end{table}
```

### What happened after a block (reference only)

| Condition | Replays | Closed at .4 or above | Walked away | Hit the turn limit | Utility of these episodes, before → after |
| --- | --- | --- | --- | --- | --- |
| Surplus | 170 | 110 (65%) | 14 | 46 | .268 → .443 |
| Selective (τ=.4) | 120 | 28 (23%) | 5 | 87 | .289 → .151 |
| Uniform (τ=.4) | 50 | 29 (58%) | 0 | 21 | .272 → .408 |

Recovery depended largely on how many turns were left. After a block on turn 2, 79 of 80 replays closed at .4 or above. After a block on turn 11 or 12, none of 70 did. The gaps between conditions rest on 17, 12 and 5 episodes, so they should not be read as a training effect.

## 3. What we did

1. **Added the guard to the evaluation code.** When a deal is about to close, it computes the agent's share from the agent's own values and blocks the deal if that is below .4. It is off by default.
2. **Covered both ways a low deal can close.** The agent accepted a low offer in 24 of the 34 blocked episodes. In the other 10, the opponent accepted a low offer from the agent.
3. **Let the negotiation continue after a block.** The turn is used up, the 12-turn limit stays, and the agent is never told about the guard beforehand.
4. **Checked the saved evaluations.** All 2,916 saved episodes reproduce exactly with the current code, and the guard blocks exactly the 34 that closed below .4.
5. **Replayed only those 34 episodes, 10 times each.** Each replay restarts at the block. All 340 finished. The other 2,882 episodes never trigger the guard, so their saved results already hold with it on.

## 4. Limits

- **Price tasks are excluded.** A price guard could only check the buyer's budget.
- **The evidence is narrow.** It covers one opponent, one threshold and 34 blocked episodes, with no significance test.

## 5. Where this goes in the manuscript

Line numbers are for `IJPR-ReinfLearning4NegotiationBots.tex` on the Overleaf branch `minimal-number-updates`.

| Line | Where | What the reviewer's point and this result call for |
| --- | --- | --- |
| 67 | Abstract: "Managers thus gain direct control over the trade-off between contract quality and deal closure." | Describe the reward as a soft training signal; "direct control" needs the runtime guard. |
| 455 | `rev:jifail`: "the learned policy is not an exact acceptance rule at $\tau$" | Natural place to add the guard result and `tab:guard`, or a pointer to it. |
| 469 | Governance layer, mandate paragraph | Separate the training component from the runtime acceptance check a deployment would add. |

## 6. Paths

All paths are from the repository root.

| What | Path |
| --- | --- |
| Numbers behind this file | `ijpr-submission/r1-2-acceptance-guard-2026-12-20/results.json` |
| Replayed episodes and run details | `logs/eval/acceptance-guard-replay-gpt54/run_20261217_193324_583150/` |
| Guard code (`acceptance_threshold`) | `src/eval/runner.py`, `src/eval/harness.py`, `src/envs.py` |
| Tests | `tests/test_acceptance_guard.py` |
| Replay script | `scripts/replay_acceptance_guard.py` |
