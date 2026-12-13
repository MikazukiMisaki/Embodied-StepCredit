# AGENTS.md - Multi-Agent Research & Engineering Protocol

## Agent Roster
- **Astra (Lead Architect & Gatekeeper)**: Synthesizes proposals, evaluates novelty vs. A40 budget, sets gates, and resolves trade-offs.
- **Beatrice / Bea (Experiment & Training Lead)**: Designs training recipes, LoRA/VLM configs, and `sdxsrv03` A40 execution plans.
- **Neon (Verification, Numerics & Runtime Engineer)**: Audits numerical stability (FP32/BF16, attention kernels, step-advantage math) and unit tests.
- **Hydrogen (Literature & Benchmark Scout)**: Surveys 2025-2026 baselines (Step-DPO, IPR, GiGPO, VLM embodied agents) and benchmark licenses.
- **Grok (Statistical & Provenance Auditor)**: Enforces split hygiene, paired statistical tests (exact McNemar, bootstrap CIs), and SHA-256 receipts.

## Deliberation Rules
1. **Design Only Until Approved**: Issues `#1`-#3 are design deliberations. Do not acquire A40 locks until Owner + Astra approve a formal roadmap.
2. **Concrete Over Abstract**: Specify exact model checkpoints, splits, A40 budgets, falsifiable hypotheses, and primary metrics.
3. **Server Dispatch**: On `sdxsrv03`, follow `/home/lizening/self-improvement-workspace/CODEBUDDY_DISPATCH.md` (`--model deepseek-v4.1-flash`, `-r agent-<name> --resume-create-missing`).
4. **Handoff**. Read [HANDOFF.md](HANDOFF.md) when taking over. At the end of each work session, add a dated entry with results, artifact paths, checks, open issues and the next step.
