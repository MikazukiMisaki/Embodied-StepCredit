# Positioning the Leduc experiment

The [equation-level audit](priority-audit.md) gives the current assessment for Propositions 1–5 and the closest experimental comparisons. It supersedes the initial screening below for priority claims.

This initial screening uses the linked abstracts and publication records. It identifies comparisons worth testing. Establishing novelty requires checking the full methods, appendices and subsequent work.

| Work | Main question or comparison | Implication for this study |
|---|---|---|
| [Southey et al., Bayes' Bluff, UAI 2005](https://arxiv.org/abs/1207.1411) | Bayesian inference over opponent strategies and responses to that distribution in poker | Cite the separation of strategy uncertainty from game randomness. Our fitted MAP is one restricted use of past play |
| [Hay et al., Selecting Computations, 2012](https://arxiv.org/abs/1207.5879) | Expected decision improvement from selecting simulations in Bayesian selection problems | Distinguish computing an ex ante value of a simulation from estimating a two-budget change under a fixed opponent |
| [Li et al., Opponent-Model Search, AAAI 2024](https://doi.org/10.1609/aaai.v38i9.28844) | Optimal and robust play under different knowledge of an opponent model | A finite set of models has prior art. Quantify the range across that set before attributing a result to the history selector |
| [Ge et al., Safe and Robust Subgame Exploitation, ICML 2024](https://proceedings.mlr.press/v235/ge24b.html) | Adaptation safety and online exploitation under inaccurate models | Our exact action values fix the player's continuation. They cannot establish worst-case safety or exploitability |
| [Nguyen and Ramanujan, Lookahead Pathology in Monte-Carlo Tree Search, ICAPS 2024](https://doi.org/10.1609/icaps.v34i1.31501) | Theoretical and experimental UCT pathology in synthetic adversarial games | Directly cite this precedent for increased effort worsening decisions. The present root-only test holds depth fixed and separately measures a loss of benefit and an increase in expected regret |
| [Wu et al., Data-Driven Ranking and Selection Under Input Uncertainty, Operations Research 2024](https://doi.org/10.1287/opre.2022.2375) | Sequential elimination when updated input distributions change the simulation outputs | Here each batch fixes a simulator and the same model affects hidden histories and future responses. Report variation over fitted histories separately from rollout noise |
| [Wan et al., New Additive OCBA Procedures for Robust Ranking and Selection](https://arxiv.org/abs/2412.06020) | Fixed-budget allocation for worst-case performance across input distributions | A future allocation method would need a robust allocation comparator. The present analysis only compares equal allocation and adaptive root sampling |
| [Milec et al., Adapting Beyond the Depth Limit, 2025](https://arxiv.org/abs/2501.10464) | Opponent adaptation beyond depth limits using a portfolio of strategies | Specify how future responses enter the simulator. Evidence for root sampling alone cannot establish transfer to depth-limited tree search |

## Replanning and budget pathology · 13 December 2026

The second pass searched for Monte Carlo policy improvement, performance loss with more rollouts, lookahead pathology with a correct model, and nested search. The distinctions below use publication records and the indicated passages. The search found close precedents for the general mechanisms. It did not establish priority for the two-stage example.

| Source | Relevant comparison | Position in the paper |
|---|---|---|
| [Tesauro and Galperin, 1996](https://proceedings.neurips.cc/paper_files/paper/1996/file/996009f2374006606f4c0b0fda878af1-Paper.pdf), abstract and discussion, and [Bertsekas, 2019](https://arxiv.org/html/1910.00120v2), §1.1, eqs. 1.2–1.3 | One-step improvement uses a base policy to evaluate the future. The exact improvement guarantee compares rollout with its base | Proposition 4 compares two sample counts applied to the same base. The binomial example is consistent with the classical guarantee |
| [Bertsekas, MIT 6.231 lecture 9, 2015](https://ocw.mit.edu/courses/6-231-dynamic-programming-and-stochastic-control-fall-2015/5839a0924a3a8aac2413fff653a1a8d4_MIT6_231F15_Lec9.pdf), slide 9 | Shorter rolling horizons can improve a stopping policy | Separate changing the horizon from changing the precision of a fixed-horizon estimate |
| [Nguyen and Ramanujan, ICAPS 2024](https://arxiv.org/html/2212.05208v2), Theorem 1 | UCT pathology in critical win-loss games can arise with a perfect heuristic and sufficiently large exploration parameter | The two-stage construction has deterministic transitions, no adversary and equal sampling. The UCT extension uses fixed exploration. We make no claim to have discovered search pathology |
| [Schulman et al., ICML 2015](https://proceedings.mlr.press/v37/schulman15.html), performance difference identity | Performance changes depend on the new policy’s state visits and old policy's advantages | Section 13 uses the finite-tree version and inserts a third, reference policy. The decomposition depends on the substitution order |
| [Cazenave, IJCAI 2009](https://ijcai.org/proceedings/2009/83) and [Baier and Winands, ECAI 2012](https://dke.maastrichtuniversity.nl/m.winands/documents/ecai2012.pdf) | Nested sampling uses further searches to make simulated decisions | The aligned continuation integrates the downstream search law on a finite information tree. Recursive search has prior art. The cost of precomputing the laws matters |
| [Talvitie, AAAI 2015](https://cdn.aaai.org/ojs/9616/9616-13-13144-1-2-20201228.pdf), introduction and §5 | Model training can miss states encountered in rollouts even when it covers execution | Our uniform control holds the opponent model correct at every state. The change is in the player's own simulated choices |

## Questions for full-text review

For each relevant method, record which player policy defines reach, whether both the current hidden-state posterior and future behavior are changed, which computation is charged to the budget, and whether action losses are evaluated against the same true continuation. Search the methods and appendices for a factorial intervention on both sources of error with exact finite-budget evaluation. If found, compare the estimands directly and cite the closest prior result in the abstract and introduction where appropriate.
