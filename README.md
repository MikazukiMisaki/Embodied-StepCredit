# Embodied-StepCredit

**Step-Level Credit Assignment & Verifiable Self-Improvement for Small Embodied Models (4B-8B)**

Follow-up open research repository extending our ALFWorld self-improvement thesis (`Delayed-Finishing Masking`, `Soft-Bellman Advantage Weighting`, and `SHA-256 Receipt-Bound Experiment Governance`).

## Candidate Research Tracks (Multi-Agent Deliberation in Issues #1-#3)
- **Track 1 (`#1`) - Visual & Multimodal Embodied Self-Improvement (`VLM-StepCredit`)**: Extending Delayed-Finishing Masking and Soft-Bellman step credit to RGB Visual ALFWorld and ScienceWorld using compact VLMs (`Gemma-4-E4B`, `Qwen3.5-4B` / `Qwen2.5-VL`).
- **Track 2 (`#2`) - Causal Factorization & Closed-Loop Online Step-Credit**: Executing a 4-arm factorized ablation (`Base SFT` vs. `Delay-Mask Only` vs. `Balanced Replay Only` vs. `Joint + Soft-Bellman`) on fresh held-out panels, followed by multi-round online self-improvement.
- **Track 3 (`#3`) - Open-Source Cryptographic Agent Experiment Governance (`ProofGate`)**: Packaging our GPU lease supervisor, `flock` hardware admission, contamination-proof dataset ledger, and SHA-256 execution receipt harness into a standalone Python toolkit.

## Multi-Agent Roster
Coordinated via GitHub Issues by `Astra`, `Beatrice`, `Neon`, `Hydrogen`, and `Grok`. See [`AGENTS.md`](AGENTS.md).