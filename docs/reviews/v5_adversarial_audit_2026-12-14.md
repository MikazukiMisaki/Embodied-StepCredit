# Adversarial Audit & Submission Readiness Review: V5 Manuscript (`paper/manuscript.typ`)

- **Target Manuscript:** `paper/manuscript.typ` (`manuscript-v5-2026-12-14.pdf`, 14 December 2026)
- **Frozen Manuscript SHA-256:** `6BF83F715964EE7E83B8996C8B07B9AEFE9C79C6CCC6133A72FD32D2EC5F3C3B` (unmodified)
- **Overall Assessment:** **Borderline Reject** (NeurIPS / ICML / ICLR Main Track) | **Weak Accept** (TMLR / Game-AI Workshops)

---

## Executive Summary

The V5 manuscript investigates **double use of a misspecified opponent model** at root belief inference ($b_0 \to b_1$) and future rollout simulation ($r_0 \to r_1$). Decomposing the $2 \times 2$ factorial intervention (`00`, `10`, `01`, `11`) into first-order belief/response terms plus the bilinear interaction $(\delta b)^\top \delta r$, the paper establishes:
1. **Theorem 1:** Two individually harmless substitutions (`10`, `01`) can reverse the budget slope under joint substitution (`11`) via $(\delta b)^\top \delta r$.
2. **Theorem 2:** Full adaptive transcripts can identify optimal actions while bounding single-module repair sign recovery at $50\%$ marginal ($25\%$ joint) accuracy across four observationally equivalent worlds.
3. **Theorem 3 & Leduc Corollary:** Sequence-form identification $\ker[E;M] \subseteq \ker C$ and passive recovery of all 288 reachable opponent rows in Leduc without showdown/payoff labels ($< 6.54 \times 10^{-15}$ population error) via invertible dealing-without-replacement matrices $K$.
4. **Theorem 4:** Local Cramér–Rao bound $(BB^\top)/(4T)$ and Le Cam minimax risk $\frac{1}{256}\min(1, L^2/T)$ under finite reach.
5. **Empirical Audit (§4–§5):** Small-budget attenuation ($H = +0.043058$), large-budget reversal ($768 \to 12,288$) across Flat MC, Root-UCB1, and UCT, and adaptive budget allocation failure (`-0.06507` chips/hand in `128/128` batches against `dev_handcrafted_v1`).

**Primary Submission Blockers:** (i) zero held-out confirmation experiments (Appendix E states *"There is no independent result in this paper"*); (ii) sensitivity of primary contrast $H$ to `dev_handcrafted_v1` and post-hoc selection of the `768 -> 12,288` window; (iii) missing explicit comparisons against 2025–2026 opponent modeling and safe exploitation baselines (`arXiv:2508.17671`, `arXiv:2604.25796`, `arXiv:2607.28520`).
---

## Six-Dimensional Adversarial Review

### 1. Theoretical Novelty & Literature Positioning
- **Strengths:** The $2 \times 2$ decomposition $Q_{11}-Q_{00}=(\delta b)^\top r_0 + b_0^\top \delta r + (\delta b)^\top \delta r$ cleanly isolates double-use error interaction from single-point placement (Al Mamun et al., 2026). The Leduc zero-showdown passive identification corollary—inverting dealing-without-replacement matrices $K=(2\mathbf{1}\mathbf{1}^\top-I)/5$ (pre-board, $\det K=1/25$) and $(2-[i=j])(2-[i=c]-[j=c])/20$ (post-board) to recover all 288 opponent rows to $<6.54\times 10^{-15}$ error—is genuinely sharp.
- **Weaknesses & Reviewer Attacks:**
  - *Theorem Over-Claiming:* Theorem 3 ($\ker[E;M]\subseteq\ker C \iff \mathrm{rank}[E;M;C]=\mathrm{rank}[E;M]$) restates Guo (2026, App. A.5, Prop. 4) and Nguyen et al. (2026, Eq. 7) in sequence form; Theorem 2 follows directly from observational equivalence fibers (Guo, Prop. 1). Demote Theorems 2–3 to Propositions and foreground Theorem 1, the Leduc without-replacement inverse, and Theorem 4.
  - *Missing 2025–2026 Literature:* Must cite and contrast **Ganzfried (2026, `arXiv:2508.17671`)** (consistency requires observation-model identifiability; Theorem 2 constructs exact failure cases despite identified optimal moves), **Li & Huang (2026, `arXiv:2607.28520`)** (CS-RNR exploitability certificates and *confirmation starvation*, paralleling Theorem 4's low-reach bottleneck), **Caen et al. (2026, `arXiv:2604.25796`, StratFormer)**, **Johanson et al. (NeurIPS 2007)** (Restricted Nash Response), and **Ganzfried & Sandholm (ACM TEAC 2015, `arXiv:1202.4547`)** (Safe Opponent Exploitation).

### 2. Mathematical Rigor & Proof Audit
- **Verified:** Theorem 1's TV–span bound $|(\delta b)^\top \delta r|\le \mathrm{TV}(b_0,b_1)\,\mathrm{span}(\delta r)\le 2\,\mathrm{TV}(b_0,b_1)\|\delta r\|_\infty$, Walsh–Hadamard tightness, and Condorcet odd/even majority identities are airtight. Theorem 4's Cramér–Rao bound $(BB^\top)/(4T)$, Le Cam $\chi^2$/Pinsker minimax lower bound $\frac{1}{256}\min(1,L^2/T)$, and oracle reduction on known $w$ are sound.
- **Scope Gaps:** Theorem 1 governs single-step open-loop action values under fixed continuation $\rho$ and independent Flat MC; multi-street replanning shifts downstream reach via $F(h,l)-F(\rho,\rho)$ (§4.5) without a theoretical multi-step error bound. Theorem 4 bounds unbiased/minimax $\ell_2$ risk, whereas §5 deploys regularized shrinkage inside a discontinuous $\arg\max$ planner.

### 3. Experimental Design & Statistical Validity
- **Single-Opponent Sensitivity of $H$:** In Table 4, family-weighted $H=+0.043058$ chips/decision is heavily driven by `dev_handcrafted_v1`. Leave-one-family-out removal sharply reduces $H$, and `dev_fold_biased` has $H<0$. Because both `dev_handcrafted_v1` and its KL-closest library model (`uniform`) ignore private rank, reviewers may view the pairing as overly favorable.
- **Post-Hoc Large-Budget Window ($768 \to 12,288$):** Section 4.2 notes that $768 \to 12,288$ was fixed *after* inspecting Flat MC's regret minimum at $768$ (Table 6) before evaluating Root-UCB1 and UCT (Table 7); UCT's paired 95% Bonferroni regret interval spans zero.
- **Library Degeneracy in §5 ("Duplicate Opinions"):** Against `dev_handcrafted_v1`, all 5 candidates predict positive upgrade gains in `128/128` batches (mean min `+0.01734`), yet actual return falls in `128/128` batches (`-0.06507` chips/hand, 95% CI `[-0.06857, -0.06144]`) because both cross-validation folds select `uniform` (`7.10/96` prefixes covered).

### 4. Adaptive Search & Continuation Attribution
- Separating **Reference (R)** vs. **Aligned (A)** continuation via reverse-depth DP isolates inner-search mismatch ($F(h,l)=-0.01191$ vs $+0.06665$), and localizing `84.65%` of gross losses to four Round-2 reraise sets (`I231, I184, I93, I46`) gives clear mechanistic insight. However, the Dice control (Table D.2) varies multiple factors simultaneously, and adaptive budget-cap overruns (`13/896` dev; `245/640` sensitivity) show ex-ante reach underestimation.

### 5. Reproducibility & Pre-Registration Hygiene
- Appendix E provides gold-standard SHA-256 verification (`v5-evidence.csv`, `verify_v5_paper.py`, `blind-author-kit.zip`), yet explicitly states *"There is no independent result in this paper."* Without held-out confirmation, main-track top-tier acceptance is unlikely.

### 6. Clarity & Presentation
- Tight Typst formatting and clear separation of per-decision regret $R_{ij}(N)$ from whole-hand return $V$. Adding an early visual walkthrough of `00/10/01/11` in §1 and labeling $768 \to 12,288$ as exploratory in the Abstract will prevent reviewer pushback.

---

## Prioritized Revision Roadmap

1. **[P0] Run Frozen Held-Out Confirmation:** Execute the Appendix E blind evaluation protocol (5 reserved solvers + isolated author policies) on the primary $24 \to 384$ estimand $H$.
2. **[P0] Integrate 2025–2026 Baselines (`references/v5_references.bib`):** Position §3.3 & §6 against Ganzfried (`2508.17671`), Li & Huang (`2607.28520`), Caen et al. (`2604.25796`), Johanson et al. (2007), and Ganzfried & Sandholm (2015).
3. **[P1] Recalibrate Theorem Hierarchy:** Demote Theorems 2–3 to Propositions (crediting Guo 2026 & Nguyen et al. 2026) and foreground Theorem 1, the Leduc without-replacement inverse, and Theorem 4.
4. **[P1] Expand Prior Family Beyond 4 Discrete Templates:** Test continuous Dirichlet or neural opponent predictors (cf. StratFormer) to verify whether consensus failure persists beyond rigid discrete libraries.

---

## Supplementary Literature Expansion Addendum (13 BibTeX Entries / 12 Local PDFs)

To ensure exhaustive boundary coverage across lookahead pathology in imperfect-information games, safe opponent exploitation, subgame replanning, and computation allocation under input uncertainty, seven additional canonical and 2024–2026 works were appended to `references/v5_references.bib` (bringing the total to 13 entries) and archived locally in `references/papers/`:

| BibTeX Key | Authors & Venue | Local PDF Archive (`references/papers/`) | Relevance to V5 Sections |
| :--- | :--- | :--- | :--- |
| `kroer2015limited` | Kroer & Sandholm (IJCAI 2015, `arXiv:1902.06335`) | `kroer2015limited_1902.06335.pdf` | Establishes lookahead pathology directly in imperfect-information extensive-form games (§1, §6) |
| `brown2017safe` | Brown & Sandholm (NeurIPS 2017, `arXiv:1705.02955`) | `brown2017safe_1705.02955.pdf` | Safe/nested subgame solving & blueprint reach consistency for multi-street replanning (§4.5, §6) |
| `johanson2009data` | Johanson & Bowling (AISTATS 2009, PMLR 5) | `johanson2009data.pdf` | Scales exploitability weight $p(i)$ by local info-set observation counts (§3.4, §4.6, §5) |
| `hay2012selecting` | Hay, Russell, Tolpin & Shimony (UAI 2012, `arXiv:1207.5879`) | `hay2012selecting_1207.5879.pdf` | Bayesian value-of-computation allocation baseline for adaptive search budgeting (§5) |
| `li2024opponent` | Li, Zanuttini & Ventos (AAAI 2024, 38(9):9840–9847) | *(BibTeX archived; AAAI/HAL automated PDF download blocked by bot challenge)* | Search over finite opponent-model sets in incomplete-information games (§4, §5) |
| `tuisov2026search` | Tuisov (2026, `arXiv:2607.27871`) | `tuisov2026search_2607.27871.pdf` | Separates posterior information gain from terminal decision value in computation allocation (§5, §6) |
| `wan2024additive` | Wan, Li & Hong (2024, `arXiv:2412.06020`) | `wan2024additive_2412.06020.pdf` | Robust fixed-budget simulation allocation under input distribution uncertainty (§5) |