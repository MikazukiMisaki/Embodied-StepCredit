# Reproducing the Leduc working paper

[v5.3 PDF](manuscript-v5.3-2026-12-18.pdf) · [v5.3 Typst source](manuscript-v5.3.typ) · [v5.3 build receipt](../results/paper_v5_3_2026-12-18.json) · [v5.3 standalone archive](leduc-development-2026-12-18-v5.3.zip) · [ZIP SHA-256](leduc-development-2026-12-18-v5.3.zip.sha256) · [arXiv ASCII abstract](arxiv-abstract-v5.3.txt) · [v5.1 frozen PDF](manuscript-v5.1-2026-12-14.pdf)

## v5.3 release of 18 December 2026 (public development release candidate)

The [v5.3 paper](manuscript-v5.3-2026-12-18.pdf) preserves all frozen v5 / v5.1 / v5.2 artifacts untouched, integrates the 2026-12-16 literature boundaries (plus LAMIR and NashDreamer) and the pre-specified P2 Stage 0/1 larger-game null screen (`724dd77`, permanently closing Stage 2), and closes both the v5.2 P0 errata and the Step 4 release-review blockers ([docs/v53-step4-final-review.md](../docs/v53-step4-final-review.md)).

### 1. Standalone public ZIP verification (no parent repository required)

The standalone archive `leduc-development-2026-12-18-v5.3.zip` ships a release-only `README.md` ([paper/PUBLIC_README_v5.3.md](PUBLIC_README_v5.3.md)), the complete Python 3.13.7 release lock [requirements-v5.3-win-py313.lock](requirements-v5.3-win-py313.lock) (including `typst==0.15.2`, which embeds Typst compiler `0.15.1`), metadata-redacted public P2 receipts (`results/*_public.json`), and three standalone read-only verifiers—excluding all internal operational records, host/account paths, GPU UUIDs, and legacy repository commands.

Extract into an empty directory, install strictly from `paper/requirements-v5.3-win-py313.lock` into a clean Python 3.13.7 virtual environment, and run:

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONNOUSERSITE = "1"
python scripts/verify_v5_3_paper.py
python scripts/verify_v5_3_stage0_public.py
python scripts/verify_v5_3_cpu_pool_public.py
```

These commands verify receipt checksums, run receipt-level pure-NumPy checks over the 1,536 archived Stage 1 `(R, V)` pairs (finiteness, 16-path three-budget monotonicity, endpoint differences, 10,000-replicate paired bootstrap intervals, effect gates, and 20-repeat timing medians), and deterministically rebuild the PDF and build receipt byte for byte without regenerating raw `R`/`V` from policies, retraining models, or re-running games.

### 2. Internal repository frozen-release and original-receipt regressions (full repo only)

Within the full repository checkout (not bundled in the standalone v5.3 ZIP), verify that historical frozen releases, untouched original P2 receipts, and derived public P2 copies remain consistent:

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe scripts\prepare_v5_3_public_receipts.py
.\.venv\Scripts\python.exe scripts\verify_p2_stage0.py
.\.venv\Scripts\python.exe scripts\verify_p2_cpu_pool.py
.\.venv\Scripts\python.exe scripts\verify_v5_1_paper.py
.\.venv\Scripts\python.exe scripts\verify_v5_2_paper.py
```

*Note:* Do not run full-tree test discovery against the repository during public or audit verification; full-tree discovery includes sealed-panel protocol tests.

### 3. Original offline generation, provenance, and checksums

- Original Leduc development experiments (v5 + v5.1) recorded `11,323.359375` CPU seconds on Windows (Python 3.13.7, OpenSpiel 2.0.2, NumPy 2.5.5).
- Pre-specified P2 Stage 0 (`10.03` CPU s, 0 GPU) and Stage 1 (`1,968.45` s locked NVIDIA A40 wall time = `0.5468` GPU-h, `9,035.97` CPU s) ran in an isolated Linux environment whose key versions (`Python 3.10.12`, `OpenSpiel 1.6.11`, `NumPy 1.26.4`, `PyTorch 2.6.0+cu124`) are recorded in the surviving receipts; full restoration of that deleted training environment is outside this receipt-level release claim (see [docs/p2-server-closure-2026-12-18-errata.md](../docs/p2-server-closure-2026-12-18-errata.md)).
- `SHA256SUMS` inside the ZIP and the external `leduc-development-2026-12-18-v5.3.zip.sha256` sidecar are **SHA-256 integrity checksums** (not cryptographic digital signatures).

| v5.3 artifact | SHA-256 |
|---|---|
| `manuscript-v5.3-2026-12-18.pdf` | See `../results/paper_v5_3_2026-12-18.json` (`pdf_sha256`) |
| `../results/paper_v5_3_2026-12-18.json` | Verified by `scripts/verify_v5_3_paper.py` |
| `leduc-development-2026-12-18-v5.3.zip` | See external checksum sidecar `leduc-development-2026-12-18-v5.3.zip.sha256` |

## v5.1 release of 14 December 2026 (frozen)

The [v5.1 paper](manuscript-v5.1-2026-12-14.pdf) has 27 pages: six main sections (1–16), references (16–17), and appendices A–E (17–27). It binds four new development receipts, the frozen v5 evidence index and 17 supporting source files.

```powershell
.\.venv\Scripts\python.exe scripts\verify_v51_ablation.py
.\.venv\Scripts\python.exe scripts\verify_v5_1_paper.py
```

| v5.1 item | Location |
|---|---|
| Theorem 1, Proposition 1, Proposition 2, Theorem 2, Proposition 3 | Sections 3.1–3.5, proofs in Appendix A |
| Three-arm estimator ablation | Section 5.1, Table 17, [results note](../docs/v51-results.md) |
| Leave-one-out sensitivity and four-policy public suite | Section 4.1, Table 6 and Table 15 |
| Evidence index and input receipt table | [v51-evidence.csv](v51-evidence.csv), Appendix E |
| Independent evaluation protocol (not executed) | Appendix E |

| File | SHA-256 |
|---|---|
| `manuscript-v5.1-2026-12-14.pdf` | `3b70254235d707672b97dd7e63a38f338c6d7ee9c02ea8edfa64c9b3acdc0fd9` |
| `../results/paper_v5_1_2026-12-14.json` | `162866b7771022ddb9ac23b2c7d41b400e68bacf16411bdae838722d548cfb64` |

Recorded experiment CPU totals 11,323.359375 seconds (3.14538 core-hours): 8,208.609375 archived in v5, plus 3,114.750000 for the v5.1 ablation, public run, public replay and summary. The verifier checks every v5.1 and archived v5 digest, compiles with Typst 0.15.2 without warnings, enforces development-only provenance at compile time, and compares the PDF and receipt byte for byte. `--write` creates both release files exclusively.

The v5 release below and its `manuscript-v5-2026-12-14.pdf`, receipt and ZIP are frozen. `verify_v5_paper.py` binds the historical v5 source and therefore needs the `81a49e5` checkout; the current `manuscript.typ` is the v5.1 source.

## v5 release of 14 December 2026 (archived)

The [development archive](leduc-development-2026-12-14-v5.zip) contains the paper, public evidence, code, tests and `SHA256SUMS`. Run the checks from the repository or extracted root with Python 3.13.7 and the [locked numerical environment](requirements-win-py313.lock). The commands below use the repository virtual environment. In an extracted copy use the absolute path to that same interpreter. Typst 0.15.2 is required only for the paper build. The verifier recognizes the local Windows uv cache.

```powershell
.\.venv\Scripts\python.exe scripts\verify_leduc_study.py --check-sources
.\.venv\Scripts\python.exe scripts\verify_mechanism.py
.\.venv\Scripts\python.exe scripts\verify_search_tables.py
.\.venv\Scripts\python.exe scripts\verify_replanning.py
.\.venv\Scripts\python.exe scripts\verify_interaction_rank.py
.\.venv\Scripts\python.exe scripts\verify_mccfr_local.py
.\.venv\Scripts\python.exe scripts\verify_adaptive.py pilot development sensitivity
.\.venv\Scripts\python.exe scripts\verify_upgrade_diagnosis.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\verify_v5_paper.py
```

| v5 pages | Content and evidence |
|---|---|
| 1–2 | Introduction, four interventions, reference and aligned continuations, choice integral |
| 3–6 | Theorems 1–4 with [mathematical supplement](interaction-proofs.md) and [exact checks](../results/interaction_rank_2026-12-14.json). The original JSON and test identifiers retain the old numbering. For Theorem 2, B has a positive 10 slope and C a positive 01 slope, following the archived receipt. |
| 7–12 | Rehearsal, likelihood and budget curves, continuation changes and [six-seed attribution](../docs/mccfr-local-results.md). The localization verifier projects 96 policies onto terminal histories. |
| 13 | [Budget evaluation and upgrade replay](../docs/adaptive-budget-results.md). The adaptive rule lost 0.00791 chips per hand against matched randomization. In the hand-written case 128/128 batches lost despite unanimous candidate predictions. The fixed-high fit gained 0.03370 over MAP on the main panel. |
| 14–16 | Limitations, conclusion, references and [three](interaction-priority.md) plus [four](../docs/extended-literature-audit-nanami.md) PDF comparisons |
| 17–31 | A proofs, B auxiliary lemmas, C method comparisons and ablations, D transfer and controls, E protocol and full input hashes |

The [Typst checks](v5-data.typ) bind 29 evidence files. Each adaptive summary is checked against its raw development run and summarizer. The replay uses the full development input. The verifier checks 22 earlier digests against the immutable v4 manifest, then validates the entire v5 index, compiles without system fonts at a fixed timestamp, rejects warnings and compares both release files byte for byte. It records 28 supporting file hashes with LF normalization. `--write` creates both release files exclusively. Use the default read-only mode for the published version.

| File | SHA-256 |
|---|---|
| `manuscript-v5-2026-12-14.pdf` | `b50c6dcee10983cb272ec38a4ac00bc9ba1408ddd6d9955abea9429ad624cee1` |
| `../results/paper_v5_2026-12-14.json` | `304e60c7299a697b3a54f4c514734c80916121119352644ab95d1f34e45c0589` |

Recorded experiment CPU totals 8,208.609375 seconds (2.28017 core-hours). The earlier rehearsal and extensions account for 1,104.109375 seconds. The pilot, development, sensitivity and replay add 7,104.50 seconds (1.97347 core-hours). This is a lower bound. The population likelihood audit and the fourth-round rank and localization runs lack complete process time. The sum excludes checks, compilation and packaging. It adds separate search worker totals once and excludes subtotals already in process time.

## Historical evidence and releases

The [v4 PDF](manuscript-v4-2026-12-14.pdf) and [receipt](../results/paper_v4_2026-12-14.json) correspond to the sources at `5afc8f9`. The v4 verifier expects that historical checkout. The [v3 PDF](manuscript.pdf) and [v3 archive](leduc-development-2026-12-13-v3.zip) preserve the earlier article. The historical table and proposition numbers below refer to v3.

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

### Historical evidence index (v3 numbering)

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

## Public rehearsal inputs

The archived public attempt contains `started.json`, `receipt.json` and `completed.json`. All verification commands above work from this archive. No independent-panel execution or author submissions are required.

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

## Build a fresh copy of the v5 archive

`scripts/package_v5_paper.py` writes to a new ZIP path after checking the extracted files and running the complete suite above in a temporary directory. The original `package_leduc_paper.py` belongs to v3. Blinded policy authors receive only the separate kit below.

## Independent panel handoff

The [blind author kit](blind-author-kit.zip) contains only the [author brief](../docs/blind-policy-brief.md) and the [288-state template](../docs/leduc_legal_actions.json). Keep raw submissions and declarations outside the working tree. The evaluation expects `blind_a.json` and `blind_b.json` alongside the custodian's manifest. A distinct name alone cannot establish authorship or independence. The custodian needs to check source declarations, license terms, prior exposure and strategy equivalence before registering the manifest.

The custodian's `declarations.json` maps each of `blind_a` and `blind_b` to an object containing `author_id`, `independent` (boolean), `license`, `submitted_utc` and `sha256` from the original author declaration. After protocol freeze, [prepare_leduc_manifest.py](../scripts/prepare_leduc_manifest.py) accepts the private submission folder, validates the submitted bytes and computes policy digests without scoring. Record the manifest digest separately with the dated study registration before evaluation.

The manifest binds the study ID, [implementation](../src/leduc_sealed_confirmatory.py), environment, library, author IDs, declarations and policy digests. The `policy_sha256` map additionally covers `mccfr_201` through `mccfr_205`. Raw file commitments hash the original bytes. Policy digests use the repository's canonical table representation after smoothing. Source digests normalize CRLF to LF.

An exclusive local directory protects against accidental retries in the designated checkout. The registration and designated execution host provide the external record across machines. An independent attempt is unavailable while the protocol is in draft. The rehearsal and all checks here use public policies only.

The optional [full integration test](../tests/rehearse_panel_fixture.py) exercises manifest creation, evaluation, and receipt verification using temporary synthetic policies and a temporary protocol file. It substitutes all five target solver calls, checks that the substitution took place during both preparation and evaluation, and discards the temporary outputs. Run `python tests/rehearse_panel_fixture.py` in the paper environment. This checks the data flow. It cannot verify the independence of eventual contributors.
