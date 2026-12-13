# Reproducing the Leduc working paper

[v4 PDF](manuscript-v4-2026-12-14.pdf) · [Typst source](manuscript.typ) · [Protocol draft](../PREREG.md) · [Theorem audit](interaction-priority.md) · [Delivery plan](../docs/paper-roadmap.md)

## 14 December 2026 development update

Sections 1.2–1.5 introduce the [proofs](interaction-proofs.md). Sections 13.8–13.9 give [six-seed localization](../docs/mccfr-local-results.md). The [proposed allocation rule](../docs/adaptive-budget-v4.md) has no measured performance yet. From the repository root these commands verify the new evidence without creating a run or overwriting a receipt.

```powershell
.\.venv\Scripts\python.exe scripts\verify_interaction_rank.py
.\.venv\Scripts\python.exe scripts\verify_mccfr_local.py
```

The first reconstructs `results/interaction_rank_2026-12-14.json`. The second projects the 96 policies in `results/mccfr_local_2026-12-14.json` onto terminal histories. To recompute those policies and compare the receipt byte for byte, run `.\.venv\Scripts\python.exe src\leduc_mccfr_local.py`. Both generators require `--write` for fresh creation and use exclusive file creation. The [v3 PDF](manuscript.pdf) and [v3 archive](leduc-development-2026-12-13-v3.zip) retain the earlier manuscript and reproduction instructions.

The 19-page draft of 13 December 2026 reports a development rehearsal and follow-up analyses. Its four main opponents form three families. The other three opponents provide two matched controls and one stress case. All seven were known during development. Sections 11–13 cover large-budget search, round schedules and replanning. The extra six policy variants share a generator. Independent policies and a public protocol commitment remain outstanding.

## Verify the archived data

From the repository root, both commands use only Python's standard library. The first checks the run receipt against the completion digest and recomputes the primary contrast, interval and paired secondary contrast from model selections and hand totals. `--check-sources` compares working files to the versions used for this rehearsal. The second checks the 17 extension receipts, their inputs and derived contrasts.

```powershell
python scripts/verify_leduc_study.py --check-sources
python scripts/verify_mechanism.py
```

For the numerical checks, use Python 3.13.7 with [the locked packages](requirements-win-py313.lock). These checks use the saved action streams and run without a C++ compiler.

```powershell
python scripts/verify_search_tables.py
python scripts/verify_replanning.py
python -m unittest discover -s tests -v
```

The first script projects all 32,768 original adaptive policies onto terminal histories. The second projects the round schedules and continuation policies, regenerates the nine sets of public histories and bootstraps, and checks the budget comparator by linear programming. It also calculates best responses independently of OpenSpiel's best-response solver by eliminating player decisions backwards on terminal paths. Both implementations use OpenSpiel game rules and the same opponent tables.

The expected family-weighted `H` is `+0.043058` chips per decision with a fixed-panel interval `[+0.038118, +0.047998]`. The paired change is `+0.155762` chips per hand. The 229,376 fitting hands and 114,688 paired evaluation hands per method include the three controls. Each primary panel estimate uses four opponents, with the CFR temperature variants sharing one third of the weight. There were 65,536 evaluation hands per method on this subset. Repeated methods playing the same deal do not create additional independent deals.

### Evidence index

| Paper item | Source and computation |
|---|---|
| Local counterexample | [Finite-sample tests](../tests/test_leduc_audit.py) compare a binomial tail with the action convolution. Fold has deterministic value −5 |
| Abstract, Figure 1, Table 1 | [Rehearsal receipt](../results/rehearsal_v1_2026-12-13/receipt.json), `primary_panel.estimate.R{cell}_{budget}`, `D00`, `D11`, `H` and `opponents.*.scores`. The full table for every possible fit is under `cells_by_model` |
| History sensitivity | `opponents.*.map_by_batch`, `primary_panel.H_hoeffding_95`, `H_single_model_bounds`, `leave_one_family_out`. The [earlier development run](../results/history_precision_2026-12-13.json) used different seeds and yielded +0.042733. The new rehearsal selected uniform in one of 128 batches each for the softer CFR opponent and the MCCFR opponent |
| Table 2 | `batch_chips_ref_24_96_384`, `closed_loop_totals`, `primary_panel.estimate.chips_change` and `expected_chips_change`. The reference uses budget code `0`. Counts of equivalent rollouts describe the action distribution. The evaluator samples from precomputed probabilities, so its runtime does not measure online planning latency |
| Numerical checks | `leaf_checks` reports the maximum error for each distribution under an independent terminal-path traversal. The two traversals share OpenSpiel, the policy tables and the information-state encoding |
| Adaptive root allocation | [UCB receipt](../results/ucb_sensitivity_2026-12-13.json), `panel.H`, `panel.H_mc_se`, `opponents.*.H_replicates`. The standard error is conditional on the rehearsal's MAP frequencies and describes simulation noise only |
| Local losses | [Local effects receipt](../results/local_effects_2026-12-13.json), `panel.11.harm_mass`, `gross_harm` and `gross_benefit`. Take the sign of each conditional expected change before averaging over information sets and fitted models. The denominator is normalized reference reach, with equal seat and family weights. These percentages describe the incidence of a change in expectation |
| Table 3 and Proposition 1 | [Population likelihood](../results/likelihood_audit_2026-12-13.json) records the seat-averaged visible-hand KL, greedy regret, minimum model gap and original eight batches replayed on the hand-written opponent. Its eight opponents come from the earlier CPU gate |
| Table 4 and Proposition 2 | [Extended grid](../results/budget_audit_2026-12-13.json) uses the four-model population KL winner per opponent. Each `curve` records unconditional contributions from better and worse deviations relative to the model maximizer and the expected return with replanning. The FFT correction is a numerical diagnostic, not a rigorous roundoff bound |
| Proposition 3 | [Mixture audit](../results/mixture_audit_2026-12-13.json) records unnormalized differences by seat and policy. `verify_mechanism.py` reconstructs the symmetric coefficients using the polarization identity and checks both sides of the whole-percentage grid boundary |
| Table 5 | [Value selector](../results/value_selector_2026-12-13.json) replays the rehearsal streams and saves model selections, direct baselines, exact returns and timing. The decision log contains only the observer’s information, actions, logging probabilities and final chip return. Selector latency excludes log generation and table construction |
| Switching sensitivity | [Switch pilot](../results/switch_pilot_2026-12-13.json) records the proposed advantage and hand-clustered standard error for all disagreements. Its random comparison averages over equally sized subsets of disagreements within each opponent. The two-SE penalty is a heuristic chosen after seeing Table 5. The data also determine the candidate and the MAP, so it carries no coverage guarantee |
| Table 6 | [Budget selection](../results/budget_selector_2026-12-13.json) uses fresh batches under `budget-choice-public-v1` on the same seven opponents. [Matched comparators](../results/budget_comparison_2026-12-13.json) use the observed panel mean of 6,003. Bootstrap replicates recompute the random endpoint rate and keep the near-constant policy fixed. Selection costs cover the entire offline grid and the per-batch score, with MAP fitting separate |
| Table 7 | [Tree pilot](../results/tree_pilot_2026-12-13.json) gives simulation replicates, transitions and below-root choices in the true and fitted cells. Each repetition shares a budget prefix. Counts include all simulated transitions after the sampled hidden history |
| Section 10.2 | [Dice pilot](../results/dice_transfer_2026-12-13.json) records four-cell risks at 60, 240, 960 and 3,840 samples, including forced moves. `H` uses 60 and 960. Full post-hand revelation permits a chain-rule KL calculation |
| Tables 8–9, Figure 2 | [Search design](../docs/search-extension-design.md) and [adaptive search](../results/search_extension_2026-12-13.json), `results.{root,tree}.{00,10,01,11}.metrics`. Each stream is indexed by sorted information state, repetition, then budget. The four fitted contrasts use paired differences and the recorded `critical_t`. Flat MC uses Table 4 |
| Table 10 | [Post hoc schedule exchange](../results/round_budgets_2026-12-13.json), `opponents.*.*.schedules` and `effects`. Divide HL by HH expected simulations before subtracting from one. The two letters give first- and second-round budgets at every actual decision |
| Tables 11–12 | [Round design](../docs/round-allocation-design.md) and [new history and search streams](../results/round_allocation_2026-12-13.json), `opponents.*.history`, `by_replicate`, `panels.{known,tilted}`. Each score pair is chips and simulations per hand. The best mixture can leave budget unspent. Its point estimate uses privileged panel averages. Resampling reoptimizes that comparator |
| Proposition 4, Tables 13–14 | [Matched replanning](../results/replanning_2026-12-13.json), `two_stage`, `scores.*.by_seat`, `decomposition` and `tables`. [Tests](../tests/test_replanning.py) enumerate the small example and check showdown scoring against OpenSpiel deals. The verifier uses the odd-majority recurrence through 31 samples and reconstructs the three contributions using terminal returns |
| Table 15 | [Transfer design](../docs/continuation-transfer-design.md) and [continuation transfer](../results/continuation_transfer_2026-12-13.json), `plans`, `opponents`, `panel_chips`, `checks`. The four matched and five misspecified cases share four sets of policies. The uniform row repeats Table 14. Each aligned table was put back through the choice calculation to check self-consistency |
| Proposition 5 | [Numerical verifier](../scripts/verify_replanning.py) reconstructs the aligned action values by integrating terminal rewards with the continuation after each action. It checks the local maximum gap, the performance difference with best-response reach and the resulting bound at both budgets for all four matched models. The proof uses the range bound and allows nonmonotone finite-budget changes |
| Table 16 | [Factorial design](../docs/continuation-cells-design.md) and [continuation cells](../results/continuation_cells_2026-12-13.json), `opponents.*.cells`, `G`, `belief`, `response`, `interaction`, `panel`. The verifier checks all 64 policies by terminal paths. The fitted cell uses the same policy laws as Table 15. The budget contrast in this table uses chips per hand |
| Table 17 | [Dice continuation design](../docs/dice-continuation-design.md) and [matched dice results](../results/dice_continuation_2026-12-13.json), `opponents.*.{reference,aligned}.values`, `delta`, `late_delta` and `gap`. Terminal evaluation checks 32 policies and four best responses on the ±1 scale |
| Table 18 | [Seed sensitivity](../results/continuation_seeds_2026-12-13.json) reuses `plans.self_ref` from the continuation transfer. `opponents.*.{reference,aligned}.delta` gives the 11-cell change. All five seeds appeared in the earlier likelihood analysis. Only seed 1 enters Table 16 |

The evaluation took 51.73 process CPU seconds and 52.10 wall seconds on the development machine. The exploratory UCB check took 51.81 CPU seconds. These times exclude dependency installation, the independent replay and previous calibration work. A second full development run in an isolated Python environment matched all receipt fields except `start_utc`, `wall_seconds` and `cpu_seconds`.

## Run a public rehearsal

The recorded environment used Windows and Python 3.13.7. The [dependency lock](requirements-win-py313.lock) includes transitive versions. Use fresh output names. Each attempt directory is created exclusively. The run preserves `started.json`, `receipt.json` and `completed.json` on success, or a failure record for a handled exception. A hard interruption can leave just the start marker.

```powershell
uv run --isolated --no-project --python 3.13.7 --with-requirements paper/requirements-win-py313.lock python -m unittest discover -s tests -v
uv run --isolated --no-project --python 3.13.7 --with-requirements paper/requirements-win-py313.lock python src/leduc_sealed_confirmatory.py development results/local-replay
python scripts/verify_leduc_study.py results/local-replay --check-sources
uv run --isolated --no-project --python 3.13.7 --with-requirements paper/requirements-win-py313.lock python src/leduc_ucb_sensitivity.py results/local-ucb.json
uv run --isolated --no-project --python 3.13.7 --with-requirements paper/requirements-win-py313.lock python src/leduc_local_effects.py results/local-effects-replay.json
```

The UCB script reads the archived development receipt to hold the model frequencies fixed. The script pairs per-step uniforms for the two simulators and uses 256 independent repetitions. The [scalar trajectory test](../tests/test_ucb_sensitivity.py) checks the vectorized implementation on two- and three-action supports at all three budgets.

## Replay the exploratory extensions

Use the same locked Python environment. Each command reads the archived inputs identified in its `sha256_lf` field and writes a fresh comparison file. Budget and mixture runs read the dated upstream receipts in `results/`. Compare numerical fields separately from CPU time, wall time and selector latency. The standard-library verifier checks input digests and recomputes derived contrasts. Regenerating the primitive game distributions requires OpenSpiel.

```powershell
python src/leduc_likelihood_audit.py results/local-likelihood.json
python src/leduc_budget_audit.py results/local-budget.json
python src/leduc_mixture_audit.py results/local-mixture.json
python src/leduc_value_selector.py results/local-selector.json
python src/leduc_switch_pilot.py results/local-switch.json
python src/leduc_budget_selector.py results/local-budget-selector.json
python src/leduc_budget_comparison.py results/local-budget-comparison.json
python src/leduc_tree_pilot.py results/local-tree.json
python src/dice_transfer_pilot.py results/local-dice.json
python src/leduc_search_extension.py results/local-search.json
python src/leduc_round_budgets.py results/local-rounds.json
python src/leduc_round_allocation.py results/local-allocation.json
python src/leduc_replanning.py results/local-replanning.json
python src/leduc_continuation_transfer.py results/local-transfer.json
python src/leduc_continuation_cells.py results/local-cells.json
python src/dice_continuation.py results/local-dice-continuation.json
python src/leduc_continuation_seeds.py results/local-seeds.json
```

The search extension and round allocation scripts compile [the kernel](../src/leduc_search.cpp) in a temporary directory with `g++` on `PATH`. The recorded compiler was MinGW-w64 GCC 13.2.0, x86-64, with C++17, OpenMP, `-O3` and `-ffp-contract=off`. The binary protocol uses little-endian records. The scripts use up to 12 CPU threads. Compiler, floating-point library and platform differences can affect near ties. Compare `action_sha256` first. The original search run used 439.78 worker and 11.70 Python CPU seconds. The new schedule test used 58.97 worker and 15.28 Python CPU seconds. The matched and transfer runs used 15.53 and 66.64 CPU seconds. All times exclude dependency setup. These experiments required no GPU.

The dated inputs remain fixed when producing `local-*` files. To check a new search action stream directly, pass its path to `python scripts/verify_search_tables.py results/local-search.json`. The schedule and continuation checks target the archived data. The hashes in the receipts normalize CRLF to LF. All exploratory schedules condition on a fixed uniform simulator, while the transfer experiment uses the most frequent rehearsal model for each misspecified case.

## Build the paper

Typst reads the archived development data and the new theory and localization receipts. From the repository root the following command rebuilds v4 in memory, checks for warnings, compares the full PDF and verifies [the input manifest](../results/paper_v4_2026-12-14.json).

```powershell
.\.venv\Scripts\python.exe scripts\verify_v4_paper.py
```

The compiler binding is Typst 0.15.2. The verifier also recognizes the local Windows uv wheel cache. The earlier archive packager is specific to v3. Use its version inside the v3 snapshot for that release. Blinded policy authors receive only the separate kit below.

## Independent panel handoff

The [blind author kit](blind-author-kit.zip) contains only the [author brief](../docs/blind-policy-brief.md) and the [288-state template](../docs/leduc_legal_actions.json). Keep raw submissions and declarations outside the working tree. The evaluation expects `blind_a.json` and `blind_b.json` alongside the custodian's manifest. A distinct name alone cannot establish authorship or independence. The custodian needs to check source declarations, license terms, prior exposure and strategy equivalence before registering the manifest.

The custodian's `declarations.json` maps each of `blind_a` and `blind_b` to an object containing `author_id`, `independent` (boolean), `license`, `submitted_utc` and `sha256` from the original author declaration. After protocol freeze, [prepare_leduc_manifest.py](../scripts/prepare_leduc_manifest.py) accepts the private submission folder, validates the submitted bytes and computes policy digests without scoring. Record the manifest digest separately with the dated study registration before evaluation.

The manifest binds the study ID, [implementation](../src/leduc_sealed_confirmatory.py), environment, library, author IDs, declarations and policy digests. The `policy_sha256` map additionally covers `mccfr_201` through `mccfr_205`. Raw file commitments hash the original bytes. Policy digests use the repository's canonical table representation after smoothing. Source digests normalize CRLF to LF.

An exclusive local directory protects against accidental retries in the designated checkout. The registration and designated execution host provide the external record across machines. An independent attempt is unavailable while the protocol is in draft. The rehearsal and all checks here use public policies only.

The optional [full integration test](../tests/rehearse_panel_fixture.py) exercises manifest creation, evaluation, and receipt verification using temporary synthetic policies and a temporary protocol file. It substitutes all five target solver calls, checks that the substitution took place during both preparation and evaluation, and discards the temporary outputs. Run `python tests/rehearse_panel_fixture.py` in the paper environment. This checks the data flow. It cannot verify the independence of eventual contributors.
