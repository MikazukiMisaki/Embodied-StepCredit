# Local theorem audit · 14 December 2026

Locations below count PDF pages from one, including the Nguyen contents page (printed page 0). These are the exact local versions reviewed, identified by SHA-256. The comparison covers the three texts and their supplements in the PDFs. It establishes no global priority. See [proofs](interaction-proofs.md) and the [earlier audit](priority-audit.md) for the majority identity and the status of 1–5.

| File under `references/papers/` | Version | SHA-256 |
|---|---|---|
| `almamun2026when_2612.08749.pdf` | v1, 8 pages | `904e3753e14dab4338f759075f18f6e9cf89469d6a5a755d6bb879e2ea0a6786` |
| `nguyen2026scalable_2611.40619.pdf` | v1, 27 pages | `f17ca541063da530de97878a8d6193a4a65a6a5073f5e99e846943a9ae0734b8` |
| `guo2026safe_2608.09954.pdf` | v2, 32 pages | `37660e5b7f9d18761f88a7ca6deeb13c870a7accbdfa7f40a9a62eb4f4bf904b` |

## Al Mamun, Ameen and Islam · 2612.08749

| Location | Prior result | Boundary |
|---|---|---|
| pp. 3–4, Fig. 3, Eqs. 1–3 | PUCT uses an own-action prior and an override gate. Sampled hidden configurations are separate. Later moves for both players use a continuation model. The quality/latency split telescopes. | Their prior is over our actions. In 6 the first switch changes posterior weights on hidden histories. Fixed sample counts remove latency. |
| pp. 4–7, Eq. 4, Table II, E1, §§V-B, V-E, Fig. 7 | Four widths crossed with 0.5, 1, 3 and 6 seconds. Realized iteration slope .0267 logit per doubling [−.0073, .0607]. | Budget association within a procedure. No strict ordering of finite sampling laws follows. |
| pp. 4–5, E2, §V-C, Fig. 4 | 2×2 placement, prior gain 9.8 pp, tree gain 3.8 pp, interaction −.16 logit [−.60, .28]. | Direct precedent for a placement factorial. A small interaction estimate does not give equality of the three return laws or an interaction-only reversal. |
| pp. 6–8, §§V-D–F, Figs. 5–6, §VI | Hindsight AUC inflation, bundle replication and a reserve-invariance check for a payoff representation. | The last check concerns features invisible to a solver. In 7 full monitored play agrees for every policy and two hybrid signs vary. No numbered theorem or appendix in this version. |

## Nguyen, Seo and Wang · 2611.40619

| Location | Prior result | Boundary |
|---|---|---|
| pp. 4–5, §2, p. 7 Eq. 7 | Common learner sequence factors out, $q_o=y_i(s_i(o)) f_o$, and the remaining factor is linear in opponent realization weights. | Direct basis for the observation operator in 8. Same $f_o$ gives the same visible law for every learner. |
| p. 6 Lemma 1, Eq. 4 | Exact EM for SLME from uniform weights, per-play likelihood gap at most $\log M/(k+1)$. | Optimization error after $k$ iterations differs from sampling variance after $T$ hands. |
| pp. 7–9 Eqs. 6–11, Thm. 1, Lemma 2, App. B pp. 18–21 | OISR exact MAP objective convergence with positive coherent pseudocounts and initialization conditions. Gap at most $B_0/k$ with Eq. 11. | EM with partial histories and regularization is established. Generic shrinkage need not meet their coherence inequality. |
| pp. 9–10 §5, **Thm. 2**, Eqs. 12–13, App. C p. 21 | Positive lower bound on average learner realization of each sequence, sublinear likelihood deficit. Martingale law, KL and Pinsker yield convergence of each $f_o$. SLME requires representability for this application. OISR needs vanishing MAP gap per play with fixed prior. | Corrects the earlier dossier's theorem number. The result permits observationally equivalent strategies. In 7 equivalence is exact for every sample size. No estimator can recover the hybrid labels within that fiber. |
| pp. 10–11 Cor. 1 | Observed terminal utility bounds best-response regret by twice the utility-weighted observation error. | Identical utilities under all policies give the same optimal set. Conditional action values require a reachable decision and intervention support. In 7 both actions can be tried at either signal. The mixed deployments use different components across worlds. |
| p. 11 §6.1, pp. 14–15 §6.3, pp. 21–22 Lemma D.1, pp. 24–27 App. D | Leduc includes showdown labels. A KL certificate tests mixture representability. Prior strength and online performance are empirical. | A representability certificate says nothing about injectivity within the observational class. The masked rank-only Leduc calculation uses different rows and a different abstraction. |

## Guo · 2608.09954

| Location | Prior result | Boundary |
|---|---|---|
| pp. 3, 9 Thm. 1 | Selector-independent floor for safe plans. | No analogous safety guarantee is claimed for the planners here. |
| pp. 3–4, 9 Thm. 2, App. B.1 p. 18 Eqs. 2–3 | Normalizing retained showdowns yields $p(a\mid I,R)$. Public rows pool type-specific flows. | The selection bias does not rule out identification by own-rank-stratified action frequencies from **all** hands. |
| pp. 4, 9–10 Def. 1, Lemma 1, Thm. 3, Lemma 2 pp. 12–13 | Known chance and safe reveal certificates pin non-fold children. Prefix closure and flow recover censored actions on positive parent support. | Our passive design uses no reveal row. Invert three linearly independent mixtures per action, then normalize. Both approaches rely on known chance and realization flow. |
| p. 10 Props. 1–2 | Two type-to-signal permutations, payoff zero, same monitored law for every plan. Public counts cannot order hidden types at one state. | **Direct overlap** with all-policy indistinguishability. Our narrower distinction is the four sign combinations for two concrete repairs under one simulator, with nonconstant observed rewards and a unique true best action. The Bayes calculation itself is elementary. |
| pp. 4, 10–11 Thm. 4, p. 10 Prop. 3 | Certified reveal rate $\kappa_\rho\pi_y$ under factorization, with parent estimation also charged. | Inverse reach dependence has prior art. Our $\pi_i$ is the passive probability of an observed row. |
| pp. 5, 14–16 Thm. 5, Lemma 3, Cor. 2, Prop. 8 | Piecewise-linear controlled reach and reveal-forcing frontier under floor slack. | No safety LP or optimized reveal policy in 8–9. |
| pp. 5, 11–14 Defs. 2–3, Thm. 6, Cor. 1, Prop. 7 | Public-preserving directions agree off an informative event. Adaptive KL testing gives $\Omega(\log(1/\delta)/(\Lambda_\rho\epsilon^2))$ hands for confidence width. Kinks relate testing to exploitation. | Same testing principle. In 9 a full-rank passive channel has no such invisible direction. Its least informative direction depends on $\sigma_{\min}(D^{1/2}A)$, yielding an explicit covariance inequality and capped squared-risk bound. |
| pp. 11–12 App. A.5 Props. 4–6 | **Direct overlap** with the rank argument. Residuals satisfy $Ed=Md=0$. Payoff-nullity identifies every safe payoff. Fiber minimax response and residual width can remain meaningful without point identification. | Credit this prior criterion. Our contribution is its application to hybrid functionals and explicit full-rank Leduc blocks. A changed hybrid sign can coexist with payoff-null residuals. |
| pp. 5, 16–17 Thm. 7, Cor. 3 | Recovery under nesting, a reconstruction map and portfolio rates. | Even a linear inverse on the relevant row space has precedent. Here the rank-specific channel is explicit and the estimand is behavioral probability. |
| pp. 5–6, 17–19 Thm. 8, Cor. 4, Props. 9–10 | Universal auditing, rate allocation, simultaneous coverage. | Allocation concerns collecting informative events. Our search budget counts additional simulations after fitting. |
| pp. 25–28 §D.11, §E.1 Props. 11–12, §E.2, Table 20 | Leduc four-target reveal routing, repair and anytime certificates, and a public twin balanced under deployment weights. | Direct Leduc and twin precedents. Matching aggregates under a specified collection plan is weaker than matching every learner strategy. Prop. 1 already supplies the latter in a different game. |

**Decision.** The three versions contain close precedents for equivalence, rank, inverse reach, EM and interaction experiments. We found no matching theorem for the exact operational constructions of 6–7 or the joint masked Leduc calculation in 8–9. Use those as specific results. Do not claim priority for the underlying statistical tools, the linear characterization, or the general phenomenon of search degradation.
