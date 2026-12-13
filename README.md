# Embodied-StepCredit

**Step-Level Credit Assignment, Neuro-Symbolic Routing & Verifiable Governance for Small Models (4B–9B)**

Follow-up open research repository extending our ALFWorld master's thesis (`Zero-Lookahead Delayed-Finishing Masking`, `Soft-Bellman Advantage Weighting`, `100% Legal-Index Constrained Decoding`, `FP32/BF16 Numerical Isolation`, and `SHA-256 Receipt-Bound Experiment Governance`).

## Research Audit & Independent Roadmap
- [Prior Sharpness (`beta x kappa`) Calibration & Scalar-Tempering Pareto Frontier — **Nanami**, 2026-12-13](docs/prior-sharpness-calibration-2026-12-13.md). 100% local Windows CPU receipt `results/prior_sharpness_calibration_nanami_2026-12-13.json`: 0/15 static `(beta, kappa)` configs achieve `TRIPLE_GREEN`; `B_b10_k5`/`B_b12_k5` eliminate `dev_mccfr_1` regression (`+0.0092`/`+0.0052`, CI covers 0) and clear `OOL_5` (`+13.29%`) & `ALL_7` (`+11.28%`), while `NAT_OOL_4` sits at `+9.67%`/`+9.49%` because `dev_handcrafted_v1` locks onto the wrong `uniform` prior faster than `dev_mccfr_1` locks onto `self_ref`.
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
