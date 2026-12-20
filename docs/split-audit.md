# Split audit and paired evaluation changes

Audit date: September 27, 2026. Scope: source/scenario overlap audit, paired evaluation, DnD loader repair, and Craigslist revision splits. Original source files are unchanged; training/evaluation data paths now use the repaired Craigslist copies. No paid inference or training was run.

## AHP: current split is correct under the checked identities

- All 930 raw products have distinct ASINs, extracted from Amazon/camelcamelcamel links.
- Train has 743 raw products; test has 187. There are **zero shared ASINs**.
- Both split files exactly reproduce `scripts/split_ahp.py` using seed 42 and per-category 20% test allocation. Their combined records exactly cover the original category files, with no missing or extra records.
- The loader retains **422 train / 93 test** scenarios after price parsing and positive-margin filtering. There is **zero overlap** in loaded scenario content or model prompt pairs.
- No AHP rewrite is needed. This verifies the current files; it does not undo historical training exposure or validate the old May results.

## Other datasets

| Dataset | Loaded train / validation / test rows | Exact cross-split loaded-context overlap |
|---|---|---|
| CaSiNo | 906 / — / 124 | None |
| DnD | 1,884 / — / 200 | None, including seat-swapped allocation contexts |
| Craigslist (revision) | 3,973 / 462 / 637 | None in listing content, post IDs, dialogue IDs, loaded contexts, or prompt pairs |
| JI | 2,157 / — / 295 | None; JI files audited for provenance, not authorization to train on JI |

CaSiNo dialogue content and JI negotiation IDs also show no cross-split overlap. Checks are exact identity/content checks, not a claim that near-duplicates or all shared latent task structures have been ruled out.

**Craigslist repaired.** `data/craigslist/revision/` contains derived train/validation/test files. The repair groups records transitively by dialogue UUID, listing post ID, normalized listing content (category/title/full description, independent of budget/price), or identical loaded negotiation context. Test takes priority, then validation, then training. Lower-priority records are excluded rather than moved into the test set.

- Removed **57 raw training records** (47 passed the loader) and **4 validation records** (all passed the loader).
- Raw revised counts: **5,190 train / 593 validation / 838 test**. Loaded counts: **3,973 / 462 / 637**.
- The test file is preserved byte-for-byte. All original split files are retained.
- `data/craigslist/revision/repair-manifest.json` records source/output hashes, excluded row indices and identities, and the higher-priority rows that caused each exclusion.
- The original four shared train/test loaded contexts and the broader listing-content overlaps are absent from the revised splits.

**Scenario UUID reuse is diagnostic only.** Source inspection confirmed that identical scenario UUIDs can refer to unrelated listings (for example, a car and a watch). Grouping by these IDs alone would discard unrelated data. The audit still reports 21/26/2 UUID intersections across train–validation/train–test/validation–test, but they are not classified as leakage without matching trusted identity/content. Exact content checks do not establish that every near-duplicate has been excluded.

**DnD loader repaired.** The loader now reads every CSV row and deduplicates on item counts plus both agents' valuations, treating swapped seats as equivalent. The first occurrence supplies the agent ordering. Mismatched item counts or incorrect vector lengths fail with a file/row diagnostic.

The previous every-second-row logic omitted 15 distinct training contexts and one test context. The repaired loader returns **1,884 unique training / 200 unique test contexts**, with zero omissions, duplicates or cross-split context overlap. The audit now measures coverage against actual loader output; nonmatching adjacent rows are retained only as a historical diagnostic, not a failure of the repaired loader.

This changes DnD training weights: every unique scenario now appears once rather than being weighted by repeated dialogue rows. All new training conditions must use this same loader. Old checkpoints retain their original exposure. Old DnD evaluation manifests correctly reject the changed pool. New revision manifests have been generated and validated.

Revised Craigslist has 2,554 / 314 / 396 unique loaded train/validation/test contexts. Repeated dialogues within a split are retained; paired evaluation samples each loaded scenario identity once by default.

## Paired evaluation implementation

- Build one schedule per dataset before any matchups for that dataset.
- Sample unique loaded scenario identities without replacement. Cap requested count at the available unique pool and warn; `repeats` explicitly schedules further trials.
- Reuse scenario, persona, learner role and first mover across every matchup. Balance variable roles and first mover over each trial's manifest; respect fixed buyer/worker roles.
- Use a local deterministic RNG for schedule creation; threaded episodes consume explicit assignments rather than the module-global RNG.
- Write `manifest.json`, a loaded-pool hash, stable scenario IDs, repeat indices, and scheduled/failed counts. Sort saved episodes by ID.
- Permit per-dataset `manifest_path` replay, validating the loaded pool and episode assignments before that dataset's inference. The saved manifest is authoritative over selection settings.
- Preserve assignments on failed-episode retry and restore JI utility objects from JSON-safe contexts. Refresh retry metrics and summaries. Old failures lacking assignments are explicitly warned as unpaired.

Model sampling itself is not made deterministic by this patch. Provider RNG seeds and model/version pinning are separate work. If episodes fail, metric denominators still contain successful executions only; preserve the failure counts and compare common completed manifest IDs, or finish retries before reporting paired results.

## Generated revision manifests

`data/evaluation_manifests/revision/index.json` records every schedule hash and dataset path. Generation is offline and checks the split audit first.

| Dataset | Main panel | Baseline/ablation panel |
|---|---:|---:|
| AHP | 93 | 50 |
| CaSiNo | 124 | 50 |
| DnD | 100 | 50 |
| Craigslist | 100 | 50 |
| JI | 100 | 50 |
| **Total per matchup** | **517** | **250** |

Seed 42, one trial per scenario, no additional persona by default. Each baseline subset preserves the parent's role, persona and first mover. Baseline first mover is exactly balanced 25/25 per dataset; variable allocation roles are also 25/25. Parent episode IDs are recorded because episode IDs are local to a panel. Join across panels using `scenario_id` plus `repeat`; compare main and baseline models on their shared 250 scenarios.

`configs/eval.yaml` now selects all five main-panel manifests. To use the baseline panel, replace `/main/` with `/baseline/` in its manifest paths. Model/matchup settings are unchanged and still need the planned model migration; generating schedules does not launch or authorize those runs. Existing training resume settings are also unchanged: clean revision training must start from the new base, not an old adapter exposed to original data.

The manifests freeze inputs and assignments, not LLM responses. They detect loaded-pool changes but do not pin model versions, prompts, scoring code, or provider decoding settings; those remain separate protocol controls.

Regenerate offline after intentional data changes:

```sh
.venv/bin/python -m scripts.repair_craigslist_splits
.venv/bin/python -m scripts.generate_eval_manifests
```

Do not regenerate after seeing test results to choose a more favorable scenario sample.

## Verification and review

Run the read-only audit:

```sh
.venv/bin/python -m scripts.audit_splits --output ijpr-submission/split-audit.json
```

Add `--strict` for a nonzero exit on overlap or failed checked invariants. It now passes for the revision splits. `--original-craigslist --strict` still fails for the preserved original files. Reused Craigslist scenario UUIDs are explicitly nonblocking diagnostics.

Run offline regression tests:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The tests exercise unique sampling, explicit repeats, fixed/balanced roles, RNG isolation, manifest replay and changed-pool rejection, matchup-order/concurrency independence, runner assignments, failed retries, JI serialization, AHP source coverage and product disjointness, and DnD all-row coverage, nonadjacent mirrored rows, odd row counts, valuation identity, invalid input, and train/test disjointness. Additional tests verify transitive Craigslist exclusion groups, UUID collisions, budget variants, truncated descriptions, unchanged sources/test bytes, deterministic repair, and nested balanced evaluation panels.

A local Python 3.13 environment was prepared with lightweight evaluation dependencies. The complete locked training environment could not be installed offline because the Torch wheel was not cached; training was not exercised. Dependency manifests and `uv.lock` are unchanged.
