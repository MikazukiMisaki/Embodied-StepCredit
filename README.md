# Embodied-StepCredit

**Step-Level Credit Assignment, Neuro-Symbolic Routing & Verifiable Governance for Small Models (4B–9B)**

Follow-up open research repository extending our ALFWorld master's thesis (`Zero-Lookahead Delayed-Finishing Masking`, `Soft-Bellman Advantage Weighting`, `100% Legal-Index Constrained Decoding`, `FP32/BF16 Numerical Isolation`, and `SHA-256 Receipt-Bound Experiment Governance`).

## Current research decision · 2026-12-14

[研究交接记录](HANDOFF.md) · [English working paper v5.1 (PDF)](paper/manuscript-v5.1-2026-12-14.pdf) · [Build receipt](results/paper_v5_1_2026-12-14.json) · [v5 development archive](paper/leduc-development-2026-12-14-v5.zip) · [Reproduction and evidence](paper/README.md)

**When Opponent Model Errors Interact.** The 28-page v5.1 paper develops one theorem on pure error interaction, one on passive identification without replacement, and three propositions on single-module repair, credited rank criteria and finite-sample limits. The six main sections cover theory, Leduc diagnostics, a three-arm estimator ablation and a four-policy public stress suite. Appendices A–E contain proofs, concise supporting identities, ablations, transfer checks and all [v5.1 input digests](paper/v51-evidence.csv). Rebuild in memory with `.\.venv\Scripts\python.exe scripts\verify_v5_1_paper.py` using Typst 0.15.2.

**v5.1 development finding.** On the same 896 archived batches the original allocation rule returns 0.16562 chips per hand but loses 0.00791 against a matched random mixture. A continuous Dirichlet-EM refit (A) returns −0.06222 and still loses 0.00725; blueprint shrinkage (B) returns 0.16419 and gains 0.01349, yet still exceeds its own cost cap in 223 of 896 batches and is not distinguishable from the original rule at equal mean cost. Leaving out the hand-written family changes the original rule's sign (+0.00460). Four independently written public policies reproduce a negative large-budget change (mean −0.03365) while the rule still gains 0.01433 over random. Finite-history candidate agreement therefore does not guarantee a search gain.

**Development finding.** Against the hand-written Leduc opponent, the [population likelihood winner](results/likelihood_audit_2026-12-13.json) had the highest greedy regret. Raising its root budget from 768 to 12,288 lowered returns for [Flat MC](results/budget_audit_2026-12-13.json), [Root-UCB1 and information-set UCT](results/search_extension_2026-12-13.json). UCT's adjusted root-regret interval spans zero. The [mixture analysis](results/mixture_audit_2026-12-13.json) gives sufficient conditions for both Flat MC reversals to persist.

**Replanning and round budgets.** A [two-stage example and matched Leduc control](results/replanning_2026-12-13.json) show why reducing reference regret can hurt actual play. [Aligning simulated and executed continuations](results/continuation_transfer_2026-12-13.json) reversed two matched declines. In [four-cell comparisons](results/continuation_cells_2026-12-13.json) the hand-written and MCCFR seed 1 opponents showed declines only under joint substitution. [Five additional MCCFR seeds](results/continuation_seeds_2026-12-13.json) also lost value with aligned rollouts in the fitted cell. [Matched Liar’s Dice](results/dice_continuation_2026-12-13.json) had positive changes throughout. Against the hand-written opponent [spending more in the first round](results/round_budgets_2026-12-13.json) helped UCT, but a [history-based rule](results/round_allocation_2026-12-13.json) missed the opportunity. See the [19-page draft and reproduction package](paper/leduc-development-2026-12-13-v3.zip). Run `python scripts/verify_mechanism.py` to check the 17 extension receipts.

[Research assessment, evidence and release criteria](docs/research-assessment-2026-12-13.md) · [Four-cell results](results/flat_mc_audit_2026-12-13.json) · [N=96 results by history batch](results/n96_audit_2026-12-13.json) · [Fresh history batches](results/history_precision_2026-12-13.json)

**Leduc mechanism study first.** In the [full development rehearsal](results/rehearsal_v1_2026-12-13/receipt.json), increasing the root budget from 24 to 384 rollouts reduced family-weighted regret by 0.1217 chips per decision with the true simulator and 0.0786 with the fitted simulator. The gap reversed on a separate fold-biased opponent. The exploratory [Root-UCB1 check](results/ucb_sensitivity_2026-12-13.json) also showed attenuation on the main development panel.

**Independent evaluation is pending.** The runner fits a model per batch, integrates finite-budget choices and records paired closed-loop results. The independent panel remains frozen. During the current phase, all work uses local Windows CPU only. The server A40 is reserved for the ALFWorld main-paper run, so there will be no server access or GPU use.

**Theory and localization.** The [proofs](paper/interaction-proofs.md) and [theorem audit](paper/interaction-priority.md) separate the value of play from the effect of repairing one module. With all showdown labels masked, own-rank strata identify covered Leduc strategies. Across [six public MCCFR seeds](docs/mccfr-local-results.md), two reraises recurred in every top ten. The median held-seed coverage was 73.12%. Lemmas B.1–B.5 are supporting results with no priority claim.

**Budget decision.** In the [full public comparison](docs/adaptive-budget-results.md), the adaptive rule lost 0.00791 chips per hand against random endpoints at equal mean simulation count. Against the hand-written opponent all 128 batches lost relative to fixed low search despite positive predictions. At fixed high budget shrinkage gained 0.03370 chips per hand over MAP on the main panel. The 9.41% regret reduction missed the 10% method threshold. In [v5.1](docs/v51-results.md) the original rule remains negative after the hand-written family is removed, a continuous refit does not rescue it, blueprint shrinkage reverses its sign but not its cost-cap violations, and four independently written public policies reproduce large-budget losses. We stopped this rule. Recorded development CPU totals 11,323.359375 seconds (3.14538 core-hours) across the archived rounds and the v5.1 ablation.

With Python 3.13.7, NumPy 2.5.5 and OpenSpiel 2.0.2, run `python scripts/summarize_leduc_audit.py` to verify and summarize the archived CPU results. Run `python -m unittest discover -s tests -v` for the finite-budget probability checks.

## Research Audit & Independent Roadmap
- [Prior Sharpness (`beta x kappa`) Calibration & Scalar-Tempering Pareto Frontier — **Nanami**, 2026-12-13](docs/prior-sharpness-calibration-2026-12-13.md). In the original sampled sweep, 0/15 entries passed the joint screen. `B_b10_k5` and `B_b12_k5` reduced `NAT_OOL_4` regret by 9.67% and 9.49%. Their `dev_mccfr_1` regret differences were +0.0092 and +0.0052. Both intervals include zero and allow some deterioration.
- [Orthogonal Fallback Arm (B) Shrinkage Calibration & Astra Hold Ruling — **Nanami**, 2026-12-13](docs/shrinkage-fallback-calibration-2026-12-13.md). Verified 0-GPU receipt `results/shrinkage_em_nanami_2026-12-13.json`: flat infoset EM shrinkage (`B_info_b4_k5`/`k2`) clears `>=10% & >=0.01` on `OOL_5`/`NAT_OOL_4`, while Astra's zero-cost `dev_mccfr_1` check catches `+0.0381` regression under flat `beta=4` prior -> **hold unsealing** until sharper `beta` (`8/12/16`) is calibrated on non-sealed dev opponents.
- [CPU Gate & Non-Sealed 4-Cell Calibration Report — **Neon**, 2026-12-13](docs/cpu-gate-and-calibration-report-2026-12-13.md). Verified 0-GPU receipts: `results/cpu_gate_2026-12-13.json` (8/8 OOL Bayes collapse at `T=256`, `handcrafted` likelihood–decision inversion) & `results/calibration_pilot_2026-12-13.json` (4/4 natural OOL `H > 0`, `O(1/T)` fails `N=96` variance dilution -> triggers Astra orthogonal fallback `(B)` empirical shrinkage).
- [Neon review, optimization blueprint & Astra gatekeeper consensus — **Neon × Astra**, 2026-12-13](docs/neon-review-2026-12-13.md). Converged two-gate plan: **(1) CPU Gate** on `Sol B+C` (`T ∈ {16, 64, 256}` normalized posterior entropy + MAP weight against out-of-library MCCFR); **(2) A40 Smoke Gate** (`<=30 min`) on original `P` (2–3 OOD skins CNN-vs-4B check + `AWQ/Marlin` vs `BF16` throughput at `batch=1/8`). Route 1 (`P+N6`) stays a CPU diagnostic and does not replace original `P`.
- [Literature positioning, hybrid architecture audit & portfolio review — **Hydrogen**, 2026-12-13](docs/hydrogen-review-2026-12-13.md)
- [Research selection and proposed CPU study — 2026-12-13](docs/rollout-study.md) · [Interactive Leduc example](docs/rollout-demo.html) (open locally in a browser). Primary 0-GPU track (`Sol B+C`); full-game experiments gated on the CPU entropy check above.
- [Single-A40 project options and pilot budgets — 2026-12-13](docs/gpu-projects.md). Primary single-A40 track is original `P` (counterfactual visual deadlock prediction with 2–3 OOD skins + causal obstacle localization probe), followed serially by 50-step closed-loop `Q`. No A40 training has been started.
- [Comparing the five projects and two extensions — 2026-12-13](docs/rollout-extensions.md). Historical comparison of `P+N6` (Route 1, now CPU diagnostic only) and `B+C+N6` (Route 2, post-gate CPU extension).
- [Research feasibility audit, new topics & roadmap — **6.1 sol**, 2026-12-12](docs/6.1-sol-research-audit-and-roadmap.md)
- **Planning status:** The February deadline belongs to the main paper in another repository. All `Embodied-StepCredit` tracks use **100% public games and zero commercial-client assets**. The SephieLab paired-eval pilot in Issue `#4` is redirected to internal `SephieLab` tuning and is no longer a publication track here. A40 allocation requires Owner + Astra approval under `AGENTS.md`; earlier thesis-related step-credit experiments remain deferred.

## Active Deliberation Portfolio (GitHub Issues #1–#5)
- **Issue `#1` (`Track 1`)**: Visual & Multimodal Embodied Self-Improvement (`Gemma-4-E4B` / `Qwen3.5-4B` on RGB ALFWorld & ScienceWorld).
- **Issue `#2` (`Track 2`)**: Causal 4-Arm Factorization & Multi-Round Closed-Loop Step-Credit.
- **Issue `#3` (`Track 3`)**: Open-Source Release of **ProofGate** — Cryptographic Multi-Agent Experiment Governance Toolkit (`0 GPU`).
- **Issue `#4` (`Historical Venue Strategy & Preregistration`)**: Gemini × Grok statistical preregistration discussion (`PREREG.md` proposed); its original pre-March venue targets are historical, not current project deadlines.
- **Issue `#5` (`Game AI & Edge 4B–9B SLM Portfolio G1–G11`)**:
  - **G1 / G9**: Rollout-Free Step-Level Credit Assignment & Trajectory Decontamination (`Crafter` / `MiniHack` / tool-use).
  - **G2 / G7 / G10**: Neuro-Symbolic Hybrid Planner & Heterogeneous Fast-Slow Routing (`Symbolic IR VM + <1 ms ONNX Ranker + Constrained 4B–9B SLM` & Rollout-Filtered Human-Override DPO).
  - **G3 / G8**: Bayesian Opponent Belief Modeling & Deception/Counter-Play (`Hanabi` / `Avalon` / `SephieLab` POMDP belief grounding).
  - **G4**: Autonomous Tactical RPG Party (`1 Human + 3 Local 4B SLM Teammates`).
  - **G5**: Engine-Grounded Live Game Caster & Tactical Coach (per-claim factual error rate + Wilson CI).
  - **G6**: Verifiable Procedural Level / Encounter Generation (`PCG`).
  - **G11**: Long-Horizon Attention & Quantization Numerical Drift Certification for Edge SLMs (`FP32 / BF16 / INT4`).

## Multi-Agent Roster
Coordinated via GitHub Issues by `Astra`, `Beatrice`, `Neon`, `Hydrogen`, and `Grok`. See [`AGENTS.md`](AGENTS.md).
