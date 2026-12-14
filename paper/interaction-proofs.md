# When Opponent Model Errors Interact

Mathematical supplement · v5.1 · 14 December 2026 · [literature audit](v51-literature-audit.md) · [independent checks](../scripts/verify_interaction_rank.py) · [receipt](../results/interaction_rank_2026-12-14.json)

An evaluator with a known opponent can replace one part of a simulator at a time. An observer with enough play data may already know which action to take. What can that observer say about **which repair would work**? Replacing the response module leaves the simulator in cell 10, replacing the belief tracker leaves it in 01. Those two deployments can have opposite budget slopes despite identical observations of real play. This matters when one module is costly or must be retained in a different environment. Transport to a new signal process also changes the weights on hidden responses. Observational success here supplies no invariance assumption for that change.

Theorem 1, Proposition 1, Proposition 2 with Theorem 2, and Proposition 3 correspond in that order to archived checks 6–9. The general deck proof also uses the [exact multistreet tests](../tests/test_interaction_and_mccfr_nanami.py).

## Theorem 1. A strict reversal invisible to both single interventions

At a fixed decision, let $b_0=b,b_1=\hat b$ be distributions over hidden histories and $r_0=r,r_1=\hat r$ the conditional expected return vectors for one action under fixed continuation. Write $Q_{ij}=b_i^\top r_j$, $\delta b=\hat b-b$, $\delta r=\hat r-r$. Expansion and centering give

$$
|Q_{11}-Q_{10}-Q_{01}+Q_{00}|=|\delta b^\top\delta r|
\le {\rm TV}(b,\hat b)\,\operatorname{span}(\delta r)
\le 2{\rm TV}(b,\hat b)\|\delta r\|_\infty .
$$

Indeed $\delta b^\top\mathbf1=0$. Subtract the midpoint of the extreme entries of $\delta r$, then apply Hölder with $\|\delta b\|_1=2{\rm TV}$. Both constants are attained below. A constant translation of $\delta r$ preserves the first bound and can increase the second. These are bounds on an action mean. Cell-specific downstream replanning generally violates the fixed-continuation premise.

**Theorem 1.** A finite imperfect-information game and one fixed simulator admit identical rollout-return and recommendation laws in 00, 10 and 01 for every positive sample count. With fair ties, whenever $\lceil n_1/2\rceil<\lceil n_2/2\rceil$ for the per-action counts, true expected payoff strictly increases in those cells and strictly decreases in 11.

**Proof.** Let $z=(x,y)$ range over two independent uniform signs before a public signal. Work at signal $+1$. For $0<a<1/4$, $0<d<1/3$, take

$$
b=(1+2ax)/4,\quad \hat b=(1+2ax+2ay)/4,\qquad
r=1/2+dx/2,\quad \hat r=1/2+dx/2-dy.
$$

These posteriors arise when the informed opponent sends the positive signal with probabilities $2b(z)$ or $2\hat b(z)$. Both signals have mass $1/2$. For the negative signal reverse the signs of all deviations from the uniform and half baselines. The same calculations then apply unconditionally. Stop pays $1/2$. Play induces an observable opponent binary move paying its indicator with the specified conditional success probability. No hidden type is revealed. All kernels have interior support. Orthogonality of $1,x,y,xy$ under the uniform law gives

$$
Q_{00}=Q_{10}=Q_{01}=1/2+ad,\quad Q_{11}=1/2-ad,
\quad \mathrm{TV}=a,\quad \operatorname{span}(\delta r)=2d.
$$

Each Play rollout redraws the hidden state and the response independently across simulations. Its marginal law is Bernoulli, so equality of these means gives equality of the entire return samples and hence recommendations. Hidden states inside the simulator can differ. Sample each action $n$ times and choose the larger empirical mean. For $n=2m-1$, Play wins with probability $F_n(q)=\Pr\{\mathrm{Bin}(n,q)\ge m\}$. Adding two draws flips only totals $m-1$ (two successes) and $m$ (two failures). Subtraction gives the classical majority increment

$$
F_{n+2}(q)-F_n(q)={2m-1\choose m}[q(1-q)]^m(2q-1).
$$

With $2m$ draws, deleting a uniformly chosen draw leaves a strict majority unchanged and resolves a tie fairly. Exchangeability therefore gives

$$F_{2m}(q)=\Pr\{\mathrm{Bin}(2m,q)>m\}+\tfrac12\Pr\{\mathrm{Bin}(2m,q)=m\}=F_{2m-1}(q).$$

The executed value is $1/2+ad F_n(Q_{ij})$. Strict ordering follows by summation. At $a=d=1/5$ the means are $.54,.54,.54,.46$. The interaction is $-.08$. ∎

**Scope.** Equal means can hide different variances and higher moments for multivalued payoffs such as Leduc chips. Common random numbers (CRN) across actions can alter the joint law even with identical marginals. The witness has deterministic Stop, so sharing a particle with Stop alone has no effect. Dependence across repeated Play draws would require a new sampling argument.

## Proposition 1. Observationally identical play, four different repair decisions

**Proposition 1.** There are four fixed opponents in one game and a common simulator. Draw $z=(x,y)$ independently afresh every hand and never reveal it, including at termination. All player policies, including adaptive experiments over any number of hands, induce identical visible laws across worlds. Both true action values and the unique optimal action are identified at both signals by the collection of visible laws. Under the uniform prior the two slope signs have joint Bayes accuracy $1/4$ and each marginal has accuracy exactly $1/2$ for count pairs as in Theorem 1.

**Decision problem.** After observing the transcript, a maintainer chooses exactly one of two oracle services. Each costs one unit, the entire budget. The service replaces the selected module by truth and leaves the other fixed. The planner and its action interface are locked. No pre-deployment queries of either service are available. For action $j\in\{10,01\}$ the loss in world $w$ is $\mathbf1\{V_j^w(n_2)-V_j^w(n_1)\le0\}$. A maintainer who knows the world incurs Bayes risk $1/4$ because only D is unsalvageable. Every transcript-based choice has risk $1/2$, hence excess risk $1/4$. Directly choosing Play would solve a different, unconstrained problem.

**Proof.** Draw fresh $z$ as above, let $u=(x,y,xy)$ and code the two signals by $s=\pm1$ (original 1 and 0). Given $z$, the opponent sends $s$ with probability $(1+s\beta^\top u)/2$. After Play the observable success probability is $1/2+s\gamma^\top u$. Stop remains deterministic. Use $\hat\beta=(.15,.15,.15)$, $\hat\gamma=-\hat\beta$ throughout. Each row gives the true coefficients.

| World | $5\beta$ | $5\gamma$ | $Q_{10}$ | $Q_{01}$ | single repair with positive slope |
|---|---|---|---:|---:|---|
| A | (−1,−1,1) | (0,0,1) | .53 | .53 | either |
| B | (1,1,−1) | (1,0,0) | .53 | .47 | response |
| C | (−1,−1,1) | (−1,0,0) | .47 | .53 | belief |
| D | (1,1,−1) | (0,0,−1) | .47 | .47 | neither |

All signal perturbations before division by two have magnitude at most $.6$, all response perturbations at most $.45$. Since $E u=0$ and $E uu^\top=I$, each signal has probability $1/2$ and posterior $(1+s\beta^\top u)/4$. For either sign,

$$Q_{ij}(s)=1/2+s^2\beta_i^\top\gamma_j=1/2+\beta_i^\top\gamma_j.$$

Thus $Q_{00}=.54$, $Q_{11}=.4325$ and the two mixed means are as displayed. Conditional on any previous transcript and learner randomization, write $t_s$ for the probability of Play. The joint probabilities at signal $s$ of Stop, Play-failure, Play-success are respectively $(1-t_s)/2, .46t_s/2, .54t_s/2$. The signal, action, observed move and payoff exhaust the transcript. These kernels coincide at **both** signals. Induction yields equality on every finite cylinder and hence on infinite transcripts, including stopping rules and additional simulations from the common model. Oracle access to the mixed cells would change the observation protocol.

Sampling Play at both signals identifies the true mean and hence the optimal rule. A policy always stopping would supply no such coverage. Theorem 1's majority calculation gives both slope signs because the true Play advantage is $.04$. The joint label is bijective with the world. The likelihood of any transcript is common, so posterior masses remain $1/4$. Any rule returning one pair has success $1/4$ averaged over the prior. For arbitrary priors the optimum is their largest mass. Each single sign is balanced. Even choosing just one module using the transcript restores a positive slope with probability exactly $1/2$. Both single repairs fail in D. This criterion concerns the sign of the budget change within a repaired simulator, distinct from its level relative to 11. ∎

## Proposition 2. Background identification criterion

**Proposition 2 (Nguyen et al., Eq. 7, and Guo, App. A.5, Prop. 4).** In a finite perfect-recall game with one fixed unknown opponent, let $y$ be its realization weights in $Y=\{y\ge0:Ey=e\}$. Ordinary flow constraints admit a fully mixed strategy positive on every legal sequence. Delete structural zeros only if extra support restrictions in $E$ force them. Stack the observation rows from the allowed collection policies as $M$. A target is globally identified over $Y$ exactly when it is constant on every feasible fiber $Y\cap\{My=m\}$. For a linear target $Cy$ this is equivalent to

$$\ker [E;M]\subseteq\ker C,\qquad
\operatorname{rank}[E;M;C]=\operatorname{rank}[E;M]$$

where brackets stack rows. Full column rank identifies all realization weights and all action probabilities on positive parent support. The criterion for nonlinear hybrids is fiber constancy, with full rank sufficient on that support.

**Proof.** Each visible outcome sums known chance and player factors times an opponent sequence weight over compatible histories. This gives the rows of $M$. A common observation yields a unique target exactly under constancy. Differences of compatible plans satisfy both homogeneous systems. Conversely choose a strictly positive feasible point by averaging one feasible witness per remaining coordinate. Any joint null direction admits small perturbations in both signs there. A linear functional varying along it fails identification. Row-space duality gives the rank equality. At a fixed boundary point $y_*$ use only differences $d$ with $y_*+d\in Y$ and $Md=0$. Behavioral probabilities are child-to-parent ratios. In Proposition 1 the signal realization and its success child have only their sums over types observed. The table proves that the hybrid signs vary on this fiber. ∎

## Theorem 2. Passive identification across public streets

Deal a uniformly shuffled deck without replacement to two players with one private card each. Public cards form a fixed ordered prefix of the remaining chance sequence, observed only on paths that reach the street. Policies depend on ranks, public cards and observed actions. Use independent hands, a stationary opponent and a fixed logger with known positive sequence factors for every active own rank at each target prefix. Mask opponent cards and payoffs on every hand. Conditional on the public cards under chance alone, let $m$ list remaining rank multiplicities before removing either private card, $K$ the number of active ranks and $M=\sum_j m_j\ge2$. The opponent distribution given own rank and its inverse are

$$A(m)=\frac{\mathbf1 m^\top-I_K}{M-1},\qquad A(m)^{-1}=\mathbf1 m^\top-(M-1)I_K.$$

Thus passive frequencies identify all next-action probabilities with positive opponent parent reach. For uniform multiplicities and $K\ge2$, $\kappa_2(A)=M-1$. A single active rank has condition number one.

**Proof.** Exchangeability leaves $m_j-\mathbf1\{i=j\}$ copies of rank $j$ after the logger holds $i$. For $U=\mathbf1 m^\top$, $U^2=MU$. The rank-one inverse follows from $(U-I)(U-(M-1)I)=(M-1)I$. With uniform counts the matrix is symmetric, with eigenvalues $1$ and $-1/(M-1)$ on the constant direction and its orthogonal complement. For ordered public history $c$ let $d_i$ be its chance-only probability given own rank. On active rows $d_i>0$, so the joint block $K_c=\mathrm{diag}(d)A(m)$ has inverse $A(m)^{-1}\mathrm{diag}(d)^{-1}$. Dividing out logger reach leaves flows $K_c\mathrm{diag}(w)p_a$. Invert each and divide by its positive sum over actions. The strong law and continuity give consistency. This works separately at every street. ∎

A logger assigning zero probability to a required sequence loses the corresponding observation row. Adaptive collection needs its own coverage and convergence argument. Independent dice give identical rows $\mathbf1\mathbf1^\top/k$ of rank one, so this particular inverse is unavailable. Later public events or terminal labels can still carry information. The general result supplies a concrete injectivity check on covered flows related to Ganzfried (v9, Prop. 4, condition 1). It does not assert persistent exploration or global optimization by EM.

**Leduc corollary.** Use the two-seat, six-card game with two copies per rank, suit-isomorphic strategies, known rules and stationary independent hands. Log own rank, seat, all public action prefixes and any public card. Discard every opponent-card label and every terminal payoff. Include hands regardless of ending. For each prefix of interest require positive known player sequence probabilities for each own rank and positive opponent parent realization weights for the recovered behaviors. These conditions suffice without any showdown information.

**Proof.** Fix a seat, public prefix before an opponent decision, and next action $a$. Index rows by own rank $i$ and columns by opponent rank $j$. Condition on $i$, divide the joint prefix-and-action probability by the player's own realization factor, and denote the resulting vector by $v_a$. Opponent sequence reach through its previous actions is $w_j$, its next action probability $p_{ja}$. The entire identity is

$$v_a=A\,\mathrm{diag}(w)p_a,\qquad \sum_a v_a=Aw.$$

Before the board $A=A_1=(2\mathbf1\mathbf1^\top-I)/5$ by exchangeability. Its eigenvalues are $1,-1/5,-1/5$, and $A_1^{-1}=2\mathbf1\mathbf1^\top-5I$. After board $c$ use $A=M_c$ with entries $(2-[i=j])(2-[i=c]-[j=c])/20$. Equivalently, factor out the chance-only board marginal $d=M_c\mathbf1$ to get $A_c=\mathrm{diag}(d)^{-1}M_c$. This conditional matrix precedes betting selection. With $c$ first on both axes,

$$
M_c={1\over20}\begin{pmatrix}0&2&2\\2&2&4\\2&4&2\end{pmatrix},\quad
M_c^{-1}=\begin{pmatrix}-15&5&5\\5&-5&5\\5&5&-5\end{pmatrix},\quad
A_c^{-1}=\begin{pmatrix}-3&2&2\\1&-2&2\\1&2&-2\end{pmatrix}.
$$

Multiplication verifies the inverses. For $A_1,A_c,M_c$, respectively, determinants are $1/25,1/16,1/500$, inverse infinity norms $7,7,25$, and numerical spectral condition numbers $5,4.5292,6.3423$. Invert the joint flows and normalize each positive row by its recovered sum. The strong law and continuity give consistency for fixed positive supports. Reaching only some prefixes limits recovery to those covered. No assumption of a flat posterior after betting is needed. ∎

Zero revealed labels allow 100% censoring of the opponent card. Filtering for actual folds can select on the target action, even exclude terminal calls, and invalidate the identity. Literal all-fold play cannot cover all behaviors. A fixed passive logger with full support suffices under masking. The independent tree traversal uses a uniform logger and the smoothed public MCCFR seed 1. The 18 first-round and 270 second-round sets have maximum errors $4.45\times10^{-16}$ and $6.54\times10^{-15}$ or smaller.

**Distinct cards.** If the log distinguishes physical own and public cards, the conditional chance matrices without suit isomorphism are $(J_6-I_6)/5$ before the board and $(J_5-I_5)/4$ on the five cards remaining after removing the public card. Here $J_k=\mathbf1\mathbf1^\top$. Since $J_k^2=kJ_k$, the inverses are $J_6-5I_6$ and $J_5-4I_5$. The constant direction has eigenvalue one and its orthogonal complement has eigenvalue $-1/(k-1)$, giving spectral condition numbers 5 and 4. The second-round board marginal is positive on the remaining rows. Suit aggregation reduces dimension while preserving invertibility.

## Proposition 3. A finite-sample benchmark for a masked binary leaf

**Proposition 3 (Cramér–Rao and two-point testing).** Consider the last binary action at a covered prefix with fixed known upstream reach $w$, no revealed labels or payoffs and no informative downstream observations. Either fix integer counts $n_i=T\pi_i>0$ or draw independent observed row indices with known probabilities $\pi_i>0$ and null probability $1-\sum_i\pi_i\ge0$. The design is independent of $\theta$. Given the rows, observe independent Bernoulli draws with means $q=A\theta$, where $A$ is a known invertible row-stochastic matrix and $\theta$ the vector of type-specific probabilities. Unused trials are uninformative. Write $D=\mathrm{diag}(\pi)$, $B=A^{-1}D^{-1/2}$, $L=\|B\|_2$. At $\theta_0=\mathbf1/2$ any locally unbiased estimator (mean and derivative correct there) satisfies

$$\mathrm{Cov}_{0}(\hat\theta)\succeq BB^\top/(4T).$$

For arbitrary, possibly biased estimators,

$$\inf_{\hat\theta}\sup_{\theta\in[1/4,3/4]^k} E_\theta\|\hat\theta-\theta\|_2^2
\ge {1\over256}\min\{1,L^2/T\}.$$

For random rows $T\pi_i$ is the expected count. The inequalities average over the design.

**Proof.** The score at the center is $S=4\sum A_{i\cdot}^\top(Y-1/2)$ over sampled rows and responses. Its covariance is $J=4TA^\top DA$. Differentiate the finite likelihood to obtain $E[(\hat\theta-\theta_0)S^\top]=I$. Nonnegativity of the covariance of $\hat\theta-J^{-1}S$ gives the bound. In fixed design $A^{-1}\bar Y$ attains it at the center, allowing estimates outside the simplex.

For random rows the centered Horvitz–Thompson estimator is

$$\hat q=\tfrac12\mathbf1+T^{-1}D^{-1}\sum_{t:I_t\ne\varnothing} e_{I_t}(Y_t-1/2),\qquad \hat\theta=A^{-1}\hat q.$$

Each summand has mean $D(q-\mathbf1/2)$ and at the center has covariance $D/4$. Hence the estimator is globally unbiased even with empty rows and attains the center covariance without conditioning on counts.

Take a unit left singular vector $u$ of $B$ for $L$, so $\|D^{1/2}Au\|_2=1/L$. Compare $\theta_\pm=\theta_0\pm h u$ with $h=\min\{1/4,L/(8\sqrt T)\}$. Write $x_i=h(Au)_i$, so $|x_i|\le1/4$ by row stochasticity. For each observed row,

$$\mathrm{KL}(\mathrm{Ber}(\tfrac12+x_i)\|\mathrm{Ber}(\tfrac12-x_i))\le\chi^2=\frac{(2x_i)^2}{1/4-x_i^2}\le\frac{64}{3}x_i^2.$$

Summing conditional KLs and averaging row counts gives at most $64Th^2/(3L^2)\le1/3$ even with the random design. Pinsker gives TV below $1/2$. Nearest-point decoding errs with average probability at least $(1-\mathrm{TV})/2\ge1/4$ and error implies Euclidean distance at least $h$. Thus maximum risk is at least $h^2/4$ as required. ∎

**Where the shorthand rate applies.** For a rarest row $i_*$,

$$\|A^{-1}e_{i_*}\|_2^2/\pi_{\min}\le L^2\le\|A^{-1}\|_2^2/\pi_{\min}.$$

For $A_1$ each squared column norm is 17 versus spectral norm squared 25. For $A_c$ the minimum is 11 versus infinity norm squared 49. Thus the worst directional variance is $\Omega(\|A^{-1}\|_\infty^2/(T\pi_{\min}))$ for these designs, and minimax squared error has the corresponding capped rate. A general family needs comparable column leverage or balanced rates. For instance $\mathrm{diag}(1,H_\epsilon)$ with symmetric two-state stochastic block of eigenvalues $1,\epsilon$, first-row frequency $\epsilon^2$ and the rest balanced has $L^2=O(\epsilon^{-2})$ while the shorthand gives order $\epsilon^{-4}$. A constant estimator also precludes any unconditional variance claim for biased estimators.

For a reached Leduc prefix with known previous opponent reach $w$, the **actual** conditional design is $A=\mathrm{diag}(Mw)^{-1}M\mathrm{diag}(w)$ for $M=A_1$ or $M_c$. Row frequencies include seat, rank, own actions and $(Mw)_i$. The clean $A_1,A_c$ rates apply directly for constant positive $w$. With general positive $w$ use $B$ above. A last binary fold/call decision with masked payoffs embeds this experiment in the game. Holding other decisions fixed, all other observations are ancillary for this local parameter. Earlier actions may yield additional information downstream. Showdown labels or payoffs also change the experiment. The joint inverse norm $25/\min w$ bounds deterministic amplification with a **known** denominator and unit input perturbation. It is neither a variance nor the cost of estimating an unknown denominator.

**Oracle reduction.** Fix any admissible positive upstream reach vector $w$ for the masked last decision. Restricting the supremum to this submodel and giving the estimator $w$ for free can only lower minimax risk. With no further informative labels the oracle experiment is precisely the row experiment above. Its lower bound therefore holds in the original unknown-$w$ problem for each such submodel. It need not apply with downstream labels.

In the fixed-design check at $T=256$ with counts $(8,64,64)$ the top-direction variance is .56097 and the empirical value .55839 across 60,000 trials. In the full policy problem $\pi_i$ varies with $(M_c w)_i$ and upstream parameters enter both the design and the action likelihood. Section 5 also uses showdown labels. This benchmark supplies no risk or payoff bound for those fitted policies. The diagnostic elimination argument rules out asymptotic ambiguity at covered Leduc rows. Finite data, restricted model classes, simulated continuation and policy selection remain distinct possible sources of loss. The experiments do not identify an exhaustive causal decomposition.
