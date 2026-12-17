# Standalone Public Reproducibility Archive (`v5.3`, 18 December 2026)

This standalone archive accompanies the preprint *When Opponent Model Errors Interact: Identifiability and Search Degradation in Imperfect-Information Games* (`v5.3`, `DEVELOPMENT_ONLY`, `sealed_opponents_touched = false`).

It contains everything required to verify the archived evidence checksums, recompute the Stage 1 summary statistics and deterministic PDF build from the archived receipts, and check the derived public Stage 0 and CPU-pool receipts **without a parent repository checkout, external cache, model retraining, or game re-execution**.

---

## 1. Environment Installation (Python 3.13.7)

Extract this archive into a fresh empty directory and provision an isolated Python 3.13.7 virtual environment using the complete version-specific lock `paper/requirements-v5.3-win-py313.lock` (which pins `typst==0.15.2`, embedding Typst compiler `0.15.1`):

```powershell
python -m venv .venv-v53
.\.venv-v53\Scripts\python.exe -m pip install --no-deps -r paper\requirements-v5.3-win-py313.lock
```

Or with `uv`:

```powershell
uv venv --python 3.13.7 .venv-v53
uv pip install --python .\.venv-v53\Scripts\python.exe --no-deps -r paper\requirements-v5.3-win-py313.lock
```

---

## 2. Three Approved Standalone Read-Only Checks

Run from the extracted archive root with user site packages disabled and CUDA hidden:

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONNOUSERSITE = "1"
.\.venv-v53\Scripts\python.exe scripts\verify_v5_3_paper.py
.\.venv-v53\Scripts\python.exe scripts\verify_v5_3_stage0_public.py
.\.venv-v53\Scripts\python.exe scripts\verify_v5_3_cpu_pool_public.py
```

### Exact Verification Scope

1. **`scripts/verify_v5_3_paper.py`** verifies:
   - LF-normalized SHA-256 checksums of the v5.3 public release sources, the archived `v5.1` build manifest (`results/paper_v5_1_2026-12-14.json`), the four `v5.1` receipts (`paper/v51-evidence.csv`), and the two derived public P2 receipts (`paper/v53-evidence.csv`);
   - Pure-NumPy receipt-level recomputation over all **1,536 archived Stage 1 `(R, V)` pairs**: finiteness checks, three-budget monotonicity of all 16 configuration-by-cell mean paths (`R(64) > R(256) > R(1024)` and `V(64) < V(256) < V(1024)`), per-batch endpoint differences (`D`, `dV`), contrasts (`H`, `I`), 10,000-replicate within-seed paired bootstrap intervals (`seed 31099`), effect-gate decisions, and unrounded 20-repeat CPU/GPU benchmark medians and aggregate speedup (`5.7023x`);
   - Pure-ASCII compliance and length (`<= 1,920` characters) of `paper/arxiv-abstract-v5.3.txt`;
   - Zero-warning deterministic Typst compilation (`ignore_system_fonts=True`, fixed timestamp `1797552000`) matching `paper/manuscript-v5.3-2026-12-18.pdf` and `results/paper_v5_3_2026-12-18.json` byte for byte.
   - *Scope boundary:* this script verifies arithmetic, bootstrap, monotonicity, and deterministic typesetting from the archived receipts; it does **not** regenerate raw `R`/`V` tables from policies, retrain NFSP/MLP/GRU models, or re-run OpenSpiel games.
2. **`scripts/verify_v5_3_stage0_public.py`** checks the tree census, 6-rank Leduc passive recovery bounds, Liar's Dice (1,6) rank-one initial channel, tensor-collision counts, and CPU evaluator routing in `results/p2_stage0_preflight_2026-12-15_public.json`.
3. **`scripts/verify_v5_3_cpu_pool_public.py`** checks the dual-game CPU development pool schema, nine unique full-support policies per game, support/row-sum invariants, and frozen SHA-256 pool commitments in `results/p2_dev_cpu_opponents_2026-12-15_public.json`.

---

## 3. Derived Public P2 Receipts (Field-Level Redactions)

To keep private hostnames, account paths, GPU device UUIDs, and internal audit records out of the public archive while leaving every scientific quantity unchanged, the three P2 JSON receipts included here are deterministic metadata-redacted derivatives (`*_public.json`). Each file records its own `public_redaction` summary and passed automated equality checks against the untouched internal audit originals on 100% of scientific fields:

| Public file under `results/` | Field-level transformations applied |
|---|---|
| `p2_stage0_preflight_2026-12-15_public.json` | Replaced `env.hostname` (`<redacted-linux-host>`) and `env.prefix` (`<redacted-venv>/esc-a40`); removed internal sibling-environment flag and internal repo digest fields (`ruling_sha256`, `source_sha256`). All tree census, Theorem 2 recovery, dice-channel, routing, and timing values are unchanged. |
| `p2_stage1_formal_724dd77_public.json` | Replaced `env.hostname`, GPU UUID fields (`device_reconciliation.*`, `*_gpu_snapshot.uuid`), and reduced temporary artifact paths under `opponents.*.*.artifacts.{policy_file,weights_file}` to basenames; removed internal dispatch/source digest maps. All 1,536 `R`/`V` pairs, `D`/`dV`/`H`/`I`, NLLs, gates, timings, budgets, and benchmark measurements are unchanged. |
| `p2_dev_cpu_opponents_2026-12-15_public.json` | Replaced `env.prefix` (`<redacted-venv>/esc-a40`); removed internal `source_sha256` map. All game parameters, policy recipes, support statistics, timings, and SHA-256 commitments are unchanged. |

The Linux training environment used to generate the original P2 receipts (`Python 3.10.12`, `OpenSpiel 1.6.11`, `NumPy 1.26.4`, `PyTorch 2.6.0+cu124`) is reported at the version level from these surviving receipts; full restoration of that training environment is outside the scope of this receipt-level archive.

---

## 4. Integrity Checksums vs. Digital Signatures

`SHA256SUMS` (inside the ZIP) and the external `.zip.sha256` sidecar file are **SHA-256 integrity checksums** for detecting accidental corruption or drift; they are **not** cryptographic digital signatures and do not establish author identity or non-repudiation on their own.
