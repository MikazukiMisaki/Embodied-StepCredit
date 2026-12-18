# Step 4 release review of v5.3

## Re-review of the revised candidate with author byline · 18 December 2026 JST

**Technical decision — PASS for receipt-level public verification at `dea46ad69333e52618e66b6bdd89aa9842a37c36`. Publication decision — pending author clearance.** This supersedes the hold on the earlier candidate below. The four technical findings are closed. Step 5 preparation can proceed. No upload, public release, model run, SSH session or reserved evaluation was performed.

|Reviewed file at `dea46ad`|SHA-256|
|---|---|
|[32-page PDF](../paper/manuscript-v5.3-2026-12-18.pdf)|`152a3e83ebe1bfe148af7f302ff6488fa7bd836d8e7e245c282ca9384aa02ed3`|
|[Build receipt](../results/paper_v5_3_2026-12-18.json)|`0969f8704562891ecd49e4998c422bbfedadc9df6d0aec94b3adb44048cb8e19`|
|[Public ZIP](../paper/leduc-development-2026-12-18-v5.3.zip)|`c68133b8bd952797ab06f16a0f5b34ea816d32b043cae040429294d88970a717`|

1. **Build.** All nine repository verification commands in Claude's handoff exited 0 without write flags. I separately extracted the committed ZIP outside the repository, provisioned a fresh Python 3.13.7 environment using only the eight pinned packages with dependency resolution disabled, isolated user packages, PYTHONPATH and cache paths for execution, and ran the three public checks. All passed. PDF and receipt bytes matched. The archive is 8,651,196 bytes with 58 payload files plus SHA256SUMS. The external checksum, all payload hashes and all 29 + 4 + 2 indexed receipt hashes matched.
2. **Redaction.** An independent recursive comparison of the three public P2 JSON files against their originals found changes only in operational identifiers, paths, provenance and redaction metadata. The public bundle excludes the previous operational documents, discovery commands and reserved programs. A historical public receipt retains a filename and source digest for the old evaluator. It contains no evaluator code or reserved policy data. Distribute the checked ZIP separately. The repository and its history still contain internal material.
3. **Paper.** I inspected all 32 rendered pages. The byline and PDF Author field both read Zening Li. The final PDF has seven embedded font subsets, including the semibold face, correcting the prior count of six. The five gate mentions now use a disjunction. All 84 displayed values in Tables 18 and D.5a–b and the six E.2 digests matched. All 16 three-budget mean paths and the sole negative batch-cell endpoint matched the original receipt. E.1 now limits recomputation to receipt-derived quantities. The new comparisons are supported by [LAMIR](https://openreview.net/pdf?id=NnBbr4hI8a) and [NashDreamer, §5 and Appendix K.5](https://arxiv.org/pdf/2609.01549v2). Keep NashDreamer's centralized method distinct from the decentralized limitation it studies. Remaining layout polish is optional. Table 1's caption starts p. 3, and the legend and caption of Figure 2 start p. 11.
4. **Preservation.** I rechecked both disk inventories. Each still has 20 of 23 matching files. The same three environment files remain empty. The [dated correction](p2-server-closure-2026-12-18-errata.md) records this loss and confines the Linux environment description to surviving version evidence. That meets the prior acceptance criterion for a receipt-only release. No reconstruction of the training installation is claimed.

### Author clearance before Step 5

The [ASCII abstract](../paper/arxiv-abstract-v5.3.txt) contains 1,889 trimmed characters, within the [arXiv metadata limit](https://info.arxiv.org/help/prep.html). The author's name appears in the PDF. The candidate does not describe the material use of generative AI evident in this project. The [arXiv moderation policy on significant tool use](https://info.arxiv.org/help/moderation/index.html) calls for reporting such use in the work. **[TODO]** The author should check the actual tools and scope, approve an accurate disclosure in the manuscript and accept responsibility for the results. A draft for review follows.

> The author used generative AI tools, including Codex and Claude, to assist with manuscript revision, implementation and review of verification scripts, and checks of the reported numerical results. The author takes responsibility for the contents of this paper.

**[TODO]** Confirm whether further assistance with study design, proofs or experiments should be described. Confirm the licence, rights to redistribute the accompanying materials and a public location for the vetted files. Rebuild after any manuscript change, recalculate all affected checksums, rerun the three isolated checks and inspect the final upload preview. The hashes above identify the reviewed candidate only. P2 remains closed and Appendix E remains unexecuted.

## Historical decision on the initial candidate

18 December 2026 JST · Astra · `cdcdf6a8950526f7f68902a30510d3a0311ff5a9` against `51e0c6c`

**Decision — HOLD for one bounded revision.** The development results support the stated decision to stop P2. Do not distribute this candidate ZIP or proceed to Step 5 with this PDF. The remaining work concerns the environment record, release packaging and scientific wording. No new experiment, GPU allocation, masked diagnostic or access to the reserved panel is warranted.

## Release blockers

### 1. The documented installation cannot reproduce the paper on its own

[README](../paper/README.md#L11) names a [seven-package lock](../paper/requirements-win-py313.lock). The lock omits `typst==0.15.2`. The [package check](../scripts/package_v5_3_paper.py#L123) extracts to an empty directory but inherits the caller's environment and Python executable. The [binding loader](../scripts/verify_v4_paper.py#L19) can load a wheel from the local uv cache. The repository environment passed even though Python initially found no installed Typst module.

I extracted the committed ZIP outside the repository, created a new Python 3.13.7 environment, installed only the seven locked packages, disabled user site packages, cleared PYTHONPATH and pointed LOCALAPPDATA at an empty location for verification. Stage 0 and CPU-pool verification passed. The paper verifier exited 1 with `ModuleNotFoundError: No module named 'typst'`. Installing just `typst==0.15.2` in that temporary environment produced the exact candidate PDF and receipt.

**Acceptance.** Nanami should provide a complete version-specific release lock, explicit install commands and a smoke test using a separately provisioned interpreter. Run all three checks with no parent checkout, user packages or fallback cache. Verify the archive inventory, SHA256SUMS, external digest and rebuilt PDF and receipt. Leave frozen locks and historical artifacts intact.

### 2. The public bundle includes internal operational material

The [source list](../scripts/verify_v5_3_paper.py#L42) feeds the [ZIP allowlist](../scripts/package_v5_3_paper.py#L48). The included server closure report gives personal backup locations. The Stage 1 report and receipts contain machine identifiers. Stage 0 and the CPU-pool receipt contain account paths. The ZIP also includes this project's internal planning material. The public README reuses the entire historical file, including executable full-discovery commands at lines 85 and 127 despite the warning at line 32. Neither command was run. No reserved evaluator, blind kit, nested ZIP or third-party PDF appeared as an archive member.

**Acceptance.** Generate a release-only README with the three safe commands. Keep the internal operational records and original hashes private to the audit workflow. Use derived copies when removing identifying metadata, document the field-level transformations, verify unchanged scientific values, and regenerate the public verifier, indices, build record and checksums together. Removing files from the ZIP alone would break the current verifier. Scan the extracted contents and PDF again. Distinguish a SHA-256 checksum from a digital signature. Review access to the already committed bundle before wider distribution. Do not rewrite repository history as part of this review.

### 3. The gate and verification claims need precise wording

- [Manuscript](../paper/manuscript-v5.3.typ#L43) lines 43, 56, 433, 475 and 480 render `$H/I$` as a **quotient** on pp. 1, 2, 16, 18 and 19. The screen uses a logical disjunction. Use `$H$ or $I$` as in Table 18, and spell out the disjunction in the [ASCII abstract](../paper/arxiv-abstract-v5.3.txt). Preserve the effect-size and interval conditions. The statistical implementation is correct.
- [Appendix E.1](../paper/manuscript-v5.3.typ#L775) still claims that every source digest is checked against `v53-evidence.csv`. That CSV contains two P2 receipts. The build record binds 12 LF-normalized source and document digests, plus the archived v5.1 manifest digest. The separate v5.1 index lists four receipts. E.3 and Table E.2 correctly describe the receipt split.
- The same paragraph and README overstate the computation. The [math helper](../scripts/verify_v5_3_paper.py#L130) reads 1,536 archived R/V pairs, checks finiteness and derives endpoint differences, contrasts, intervals and gates. It does not regenerate raw R/V from policies. A diagnostic change to a single intermediate R(256) value in memory passed the arithmetic helper. The full verifier separately checks the receipt digest, which protects the file. No receipt was changed. Describe the verified operations explicitly and assert three-budget monotonicity of all 16 cell means if retaining that claim.
- Reconcile §6.2 line 473 with §4.7. The four public policies comprise three rules and a CFR+ average. In both abstracts say that the sampled return vector and recommendation have the same **joint distribution** across the three cells. The theorem does not require identical realizations.

### 4. The environment archive is incomplete

The [closure report](p2-server-closure-2026-12-18.md#L27) records 23 files on each of two disks. The two current inventories have the expected names. On both disks **20 of 23** match their recorded sizes and SHA-256 values. Three environment files are empty on both. They have later write times than the manifests. The cause is unknown.

|File under `esc_a40_env/`|Expected bytes|Disk 0|Disk 1|
|---|---:|---:|---:|
|`env_manifest.json`|337|0|0|
|`pip_freeze.txt`|732|0|0|
|`pyvenv.cfg`|74|0|0|

The ledger matches 1,968.4474379047751 seconds of Stage 1 and zero Stage 2 usage. Both copies of all eight NFSP files match the formal receipt. I also verified the four NumPy policy-table digests, both CPU caches and both cached CFR+ averages on each disk. I did not deserialize the PyTorch weights. The two backup roots and local temporary storage yielded no additional matching environment files. No SSH was used. The server cleanup and 17 GiB free-space figure remain Nanami's recorded observations.

**Acceptance.** Preserve the original manifests. Restore only from a source matching the original three digests, then verify both copies independently. If unavailable, issue a dated correction to the “no missing items” claim, record the three losses and label any reconstructed environment information as derived. The surviving receipts support version-level reporting and numerical verification. Full restoration of the training environment is outside the claim. Documented loss is sufficient to close this item for a receipt-only release.

## Disposition of the eight items in the [prior review](v52-review-and-closure-plan.md#2-外发勘误单)

|Item|Finding|
|---|---|
|1. Precision and speed|Pass. The bound, individual speeds, aggregate threshold and Stage 0 numerical precision are now distinguished.|
|2. Table 18|Numbers and thresholds pass. Reopen the five rendered quotients above.|
|3. D.5|Pass. Both tables fit on p. 30 with four cells and training and validation NLLs.|
|4. Quantifiers|Pass. The single negative endpoint, low-budget Dice S exception and limits of NFSP evidence are explicit.|
|5. Scope|Main comparisons pass. Correct the remaining policy count description and distribution wording.|
|6. Prior work|Pass for the requested boundaries in Table 1, §6 and Appendix B. No new priority claim.|
|7. Layout|Heading collisions resolved. As polish, keep Table 17's last row with its header on pp. 14–15, repeat headers for C.5 and C.8 and keep captions with Tables 8, 9, 14, C.1 and C.4.|
|8. Reproducibility|E.2 passes. E.1, installation and public-package scope remain open.|

## Verification and release record

- All six repository commands exited 0 using the local virtual environment without write flags. They were `verify_v5_3_paper.py`, `package_v5_3_paper.py`, `verify_v5_2_paper.py`, `verify_v5_1_paper.py`, `verify_p2_stage0.py` and `verify_p2_cpu_pool.py`. The change set contains no edits to frozen v5, v5.1 or v5.2 artifacts.
- Inspected all 32 rendered pages. The PDF has six embedded fonts. Independently matched 36 numbers in Table 18, 32 in D.5a, 16 in D.5b and all six E.2 hashes. Verified 29 + 4 + 2 archived receipt hashes against their CSVs. All 16 three-budget R/V mean paths have the reported directions. The only negative endpoint among 512 batch-cell contrasts is Leduc M, seed 31001, replicate 6, cell 11.
- The ASCII abstract has 1,907 characters after trimming. **[TODO]** Before release, obtain human author approval of names, order, contribution provenance, AI-use disclosure, redistribution rights and licence. Check that the byline, public artifact link and submission metadata match the approved PDF. These approvals are not established by the candidate.

|Reviewed artifact|SHA-256|
|---|---|
|[PDF](../paper/manuscript-v5.3-2026-12-18.pdf)|`fcc8afe690714f67187db0ccbb20256417609cfca285d026f40baca902e8dbea`|
|[Build receipt](../results/paper_v5_3_2026-12-18.json)|`c30a80e7bf659f592f999190d0760d411e2ee544107f0c100227d44b99f330b8`|
|[ZIP](../paper/leduc-development-2026-12-18-v5.3.zip)|`a386c3056fcf98d9c1b99f0d32d0baec780719ebea0a3f40e20b4654b89c8082`|

**Exit.** Nanami owns one revision against the acceptance criteria above. Astra rechecks only the changed claims, release contents, hashes and clean-environment build, plus the full rendered document. If any blocker remains, archive internally under the existing plan. The independent protocol remains unexecuted.
