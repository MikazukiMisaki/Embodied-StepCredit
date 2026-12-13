#set document(title: "When Opponent Model Errors Interact: Identifiability and Search Degradation in Imperfect-Information Games")
#set page(paper: "a4", margin: (x: 24mm, top: 25mm, bottom: 23mm),
  header: context [#text(size: 8pt, tracking: .7pt, fill: rgb("31596c"))[GAME AI   /   DEVELOPMENT STUDY   /   V4] #h(1fr) #text(size: 8pt)[14 December 2026]],
  footer: context [#text(size: 8pt, fill: rgb("46606c"))[Working paper   ·   Independent evaluation pending] #h(1fr) #counter(page).display()])
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set par(justify: true, leading: .64em)
#set heading(numbering: "1.")
#let ink = rgb("16394b")
#let teal = rgb("006b68")
#let red = rgb("b34a27")
#show heading: it => block(above: 1.25em, below: .7em, text(fill: ink, it))
#set table(stroke: none, inset: (x: 6pt, y: 5pt), fill: (x, y) => if y == 0 { ink } else if calc.odd(y) { rgb("edf3f5") })
#show table.cell.where(y: 0): set text(fill: white, weight: "bold")
#let run = json("../results/rehearsal_v1_2026-12-13/receipt.json")
#assert(run.status == "DEVELOPMENT_ONLY")
#let panel = run.primary_panel
#let scores = panel.estimate
#let local-study = json("../results/local_effects_2026-12-13.json")
#assert(local-study.status == "DEVELOPMENT_ONLY")
#let true-local = local-study.panel.at("00")
#let fit-local = local-study.panel.at("11")
#let likelihood = json("../results/likelihood_audit_2026-12-13.json")
#let extension = json("../results/budget_audit_2026-12-13.json")
#let mixtures = json("../results/mixture_audit_2026-12-13.json")
#let search = json("../results/search_extension_2026-12-13.json")
#let rounds = json("../results/round_budgets_2026-12-13.json")
#let rule = json("../results/round_allocation_2026-12-13.json")
#let replan = json("../results/replanning_2026-12-13.json")
#let transfer = json("../results/continuation_transfer_2026-12-13.json")
#let crossed = json("../results/continuation_cells_2026-12-13.json")
#let dice-check = json("../results/dice_continuation_2026-12-13.json")
#let sensitivity = json("../results/continuation_seeds_2026-12-13.json")
#let theory = json("../results/interaction_rank_2026-12-14.json")
#let localization = json("../results/mccfr_local_2026-12-14.json")
#assert(theory.status == "DEVELOPMENT_ONLY" and theory.p7.uniform_bayes == "1/4")
#assert(localization.status == "DEVELOPMENT_ONLY" and not localization.sealed_opponents_touched)
#let loc = localization.concentration.aligned_forward.info
#assert(loc.common == (1, 19) and not loc.passes)
#for data in (likelihood, extension, mixtures, search, rounds, rule, replan, transfer, crossed, dice-check, sensitivity) {
  assert(data.status == "DEVELOPMENT_ONLY" and not data.sealed_opponents_touched)
}
#let hand = likelihood.opponents.handcrafted
#let curve = extension.opponents.handcrafted.curve
#let bounds = mixtures.lower_bounds
#assert(extension.opponents.handcrafted.model == "uniform")
#assert(mixtures.max_certified_percent_on_grid == 39)
#let fmt(x, digits: 4) = {
  let s = str(int(calc.round(calc.abs(x) * calc.pow(10, digits))))
  s = "0" * calc.max(0, digits + 1 - s.len()) + s
  (if x < 0 { "−" } else { "" }) + s.slice(0, -digits) + "." + s.slice(-digits)
}
#let label(t) = text(size: 9pt, fill: ink, t)
#let note(t) = block(above: .6em, below: .9em, text(size: 9.5pt, fill: ink, t))

#block[#set par(justify: false)
#text(size: 21pt, weight: "bold", fill: ink)[When Opponent Model Errors Interact: Identifiability and Search Degradation in Imperfect-Information Games]]
#v(5pt)
#line(length: 100%, stroke: 1.2pt + teal)

#block(fill: rgb("eff6f5"), inset: 11pt, width: 100%)[
  *Abstract.* Errors in a search agent's hidden-state posterior and opponent responses can jointly reverse the benefit of more simulations even when either substitution alone preserves the entire recommendation law. We construct four opponents that agree on every visible experiment yet disagree on which single repair restores a positive budget effect. In two-player rank-only Leduc, the player's own card supplies enough variation to recover covered behavior without observing showdown cards or payoffs. We quantify the finite-sample cost of weak coverage. Against six public MCCFR opponents, increasing aligned search from 768 to 12,288 simulations reduced whole-hand returns in every jointly misspecified case. Two decisions recurred among the ten largest losses for all six. Independent evaluation remains pending.
]

= Motivation
More rollouts reduce sampling noise. Whether they help the player depends on which action the simulator favors. In poker an observed raise affects both the distribution of the opponent's private card and the likely response to a subsequent bet. An inferred policy can be useful for one prediction and poor for the other. Comparing only the final reward obscures these two roles.

Knowing the best action in this game may suffice for direct play. A developer who can replace only one module also needs to know which repair will help. Changing the signal process can reweight the same hidden responses in a new game. We first separate these questions in explicit constructions. We then test the budget effect at fixed continuation and under repeated decisions. The earlier development study retains its original proposition numbers 1–5 as supporting results, with no priority claim.

== A local counterexample
Consider a final-round decision with two actions. Folding pays $-5$. Calling pays $+9$ against a bluff and $-9$ otherwise. For true bluff probability $p$, the advantage of calling is $g = 18p - 4$. With $n$ simulated calls at assumed probability $q$, the sampled call wins the comparison when $18 X > 4n$ for $X tilde "Binomial"(n,q)$. For $n$ not divisible by nine there are no ties. Expected regret is then
$ R_n = max(0,g) - g Pr(18 X > 4n). $
At $p=0.12$ and $q=0.27$, regret increases from 1.222 at 16 sampled calls to 1.829 at 512. The example uses a known fold value. How often this behavior matters under play depends on the reach and cost of affected decisions.

#pagebreak()
== When two harmless interventions reverse a budget effect
Let $b_0,b_1$ denote true and fitted beliefs and $r_0,r_1$ true and fitted conditional return vectors for Play, with a common continuation. Put $Q_(i j)=b_i^top r_j$, $delta b=b_1-b_0$ and $delta r=r_1-r_0$. The factorial contrast is elementary. Since $delta b$ sums to zero, subtracting the midpoint of the range of $delta r$ gives
$ abs(Q_(11)-Q_(10)-Q_(01)+Q_(00)) = abs((delta b)^top delta r)
  <= "TV"(b_0,b_1) "span"(delta r) <= 2 "TV"(b_0,b_1) norm(delta r)_infinity. $

*Proposition 6.* Both single substitutions can preserve the full return and choice laws, yet joint substitution makes every increase in odd per-action sample count strictly harmful.

*Proof.* Draw two independent fair signs $x,y$. At a positive public signal let
$ b_0=(1+2a x)/4, quad b_1=b_0+a y/2, quad r_0=1/2+d x/2, quad r_1=r_0-d y. $
Take $0<a<1/4$ and $0<d<1/3$. The opponent sends the positive signal with probability $2 b_i(x,y)$. At the negative signal reverse the deviations from uniform and one half. Stop pays one half. Play pays the indicator of an observed binary response. At either signal orthogonality gives $Q_(00)=Q_(10)=Q_(01)=1/2+a d$ and $Q_(11)=1/2-a d$. Both bounds above are tight. Each independent Play return redraws the hidden state, so the mean fixes its Bernoulli law. With $n=2m-1$ draws per action, Play wins a majority with probability $F_n(q)$. Conditioning on the two central totals gives the classical increment [24]
$ F_(n+2)(q)-F_n(q) = binom(2m-1,m) (q(1-q))^m (2q-1). $
Executed value is $1/2+a d F_n(Q_(i j))$, proving both strict signs. #h(1fr) $square$

== Which module should be repaired?
*Proposition 7.* The pair of single-repair slope signs can have uniform-prior Bayes accuracy of exactly 25% even when visible experiments identify true action values.

*Proof.* Set $u=(x,y,x y)$ and $s in {+1,-1}$. The probability of signal $s$ is $(1+s beta^top u)/2$ given type. Play then succeeds with probability $1/2+s gamma^top u$. Fix $hat(beta)=(.15,.15,.15)$ and $hat(gamma)=-hat(beta)$. All kernels below are interior.

#text(size: 9.5pt)[#table(columns: (auto, 1fr, 1fr, auto, auto, 1fr),
  [World], [5β], [5γ], [10], [01], [Repair],
  [A], [(−1,−1,1)], [(0,0,1)], [.53], [.53], [Either],
  [B], [(−1,−1,1)], [(−1,0,0)], [.47], [.53], [Belief],
  [C], [(1,1,−1)], [(1,0,0)], [.53], [.47], [Response],
  [D], [(1,1,−1)], [(0,0,−1)], [.47], [.47], [Neither])]

Since $EE u=0$ and $EE u u^top$ is the identity, each signal has mass one half, posterior $(1+s beta^top u)/4$ and Play mean $1/2+beta_i^top gamma_j$ in cell $i j$. Both signals yield .54 in 00 and .4325 in 11. If the probability of Play given the signal and past is $t$, the joint masses at that signal of Stop, failure and success are $(1-t,.46t,.54t)/2$. The kernels agree for every choice of $t$, so induction gives identical laws for all adaptive transcripts. Play is uniquely optimal. The majority formula gives four different sign pairs. The posterior on worlds stays uniform. #h(1fr) $square$

#pagebreak()
== Which observations distinguish the modules?
*Proposition 8.* Let $E y=e$ encode opponent realization flow, $M y$ the available observation law, and remove structurally zero coordinates. A linear target $C y$ is identified over the feasible plans exactly when $ker E ∩ ker M ⊆ ker C$. A general target must be constant on each feasible observation fiber.

*Proof.* Each visible event sums a known player and chance factor times an opponent realization weight over compatible histories [22]. Differences of equivalent plans lie in both kernels. Conversely, averaging a feasible witness for each coordinate gives a strictly positive feasible plan. Small perturbations along any joint null direction are feasible in both signs. This proves the linear criterion, extending the payoff application in [23, Proposition 4]. In Proposition 7 observed type sums leave the two hybrid signs free to vary. #h(1fr) $square$

*Leduc application.* Retain own rank, public cards and all public prefixes for every hand. Mask the opponent card and terminal payoff even at showdown. Filtering for folds would select on the actions. For a fixed prefix, condition on own rank and divide out the positive probability of the player's action sequence. The vector of joint prefix and next-action probabilities becomes $v_a=M "diag"(w) p_a$, where $w$ is earlier opponent reach by type and $p_a$ the next behavior row by type. Thus $sum_a v_a=M w$. Invert and normalize wherever $w>0$.

Each rank occurs twice. The pre-board matrix has diagonal $1/5$ and off-diagonal $2/5$. Its inverse has diagonal $-3$ and off-diagonal 2. With board rank $c$ ordered first on both axes, drawing without replacement gives
$ M_c=1/20 mat(0,2,2; 2,2,4; 2,4,2), quad M_c^(-1)=mat(-15,5,5; 5,-5,5; 5,5,-5). $
Row normalization before betting gives the conditional deal matrix. Its inverse infinity norm is 7, as in round one, versus 25 for the joint matrix. The strong law gives consistency with positive support. In a population replay against seed 1, all 288 behaviors were recovered within $7 times 10^(-15)$.

== Identification and finite data
*Proposition 9.* At a binary decision, suppose independent outcomes in observed row $i$ have mean $(A theta)_i$ for known invertible stochastic $A$, with counts $T pi_i >0$. Let $D="diag"(pi)$, $B=A^(-1)D^(-1/2)$ and $L=norm(B)_2$. At the all-half vector, locally unbiased estimators have covariance bounded below in positive semidefinite order by $B B^top/(4T)$. For all estimators the minimax squared Euclidean risk on $[1/4,3/4]^k$ is at least $min(1,L^2/T)/256$.

*Proof.* Fisher information at the center is $4T A^top D A$. The covariance bound follows by subtracting the inverse-information-weighted score from the estimator and using local unbiasedness. For a top left singular vector $u$ of $B$, compare perturbations $plus.minus h u$, $h=min(1/4,L/(8 sqrt(T)))$. Each mean shift $x$ has magnitude at most $1/4$. The Bernoulli KL is at most $4x^2/(1/4-x^2)$. The total is at most $64 T h^2/(3L^2) <= 1/3$. Pinsker bounds total variation below one half, so nearest-point decoding incurs average squared loss at least $h^2/4$. #h(1fr) $square$

For rarest row $i$, $L^2 >= norm(A^(-1)e_i)^2/pi_i$. Each first-round squared column norm is 17. After betting use $A="diag"(M w)^(-1) M "diag"(w)$ for known parent weights. This local experiment excludes extra information from later actions or labels. See the mathematical supplement for the random-design argument and its limits.

#pagebreak()
= Experimental design
We use two-player Leduc in OpenSpiel [1] with suit isomorphism. The continuation policy is the average of 1,000 counterfactual regret minimization iterations [2] mixed with 5% uniform random play. The four library models are uniform, call-biased, raise-biased and the continuation itself. When legal, a biased action receives an additional 0.7 probability on top of the 0.3 uniform component. When unavailable, all actions are equally likely.

For each opponent we sample 128 independent batches of 256 hands alternating seats. A uniform prior over library models yields a maximum a posteriori (MAP) choice by maximizing visible-hand likelihood. We sum over compatible opponent cards after folds and condition on the revealed card at showdown. The player's own action probabilities cancel. The selected model remains fixed within the evaluation of a batch.

== Four simulator interventions
At information set $I$, let $b$ be the true distribution of hidden histories and $pi$ the opponent's true response policy. Cell $i j$ uses the fitted posterior if $i=1$ and fitted responses if $j=1$. The mixed cells are diagnostic interventions. All cells use the same exact true action values $Q(I,a)$ under the fixed continuation. We integrate over hidden histories before maximizing.

Let $A_(i j,N)$ be the selected action. Regret $R_(i j)(N)$ averages $max_a Q(I,a) - Q(I,A_(i j,N))$ over sampling randomness and the reference reach distribution against the true opponent. Normalize reach within each seat and then average seats. Each history receives equal weight within opponent. We average opponents within family and weight families equally. The primary contrast is
$ D_(i j) = R_(i j)(384) - R_(i j)(24), quad H = D_(11) - D_(00). $
Positive $H$ means attenuation. Average deterioration under the fitted model requires $D_(11)>0$. The belief contribution is $D_(10)-D_(00)$, the response contribution is $D_(01)-D_(00)$, and their interaction is $D_(11)-D_(10)-D_(01)+D_(00)$.

== Integrating the finite sampling law
Each root has $k in {2,3}$ legal actions. Budgets 24, 96 and 384 permit exactly $N/k$ independent samples per action. For each action $a$, convolving its integer payoff mass function $N/k$ times gives the distribution $p_a$ of its sample sum. Write $G_b (s)$ for the probability that action $b$ has sum strictly below $s$. The probability of choosing $a$ under uniform tie breaking is
$ sum_s p_a (s) integral_0^1 product_(b != a) (G_b (s) + t p_b (s)) dif t. $
Expanding the product, a term with $j$ tied rivals gets weight $integral_0^1 t^j dif t = 1/(j+1)$. This identity includes all ties. It computes a finite-budget expectation even when exact greedy action rankings differ. The evaluation cost of this calculation is separate from the planner's nominal budget.

#pagebreak()
= Development results
Three development families comprise two CFR temperature variants (0.5 and 2), external-sampling MCCFR [3] after 10,000 iterations with seed 1, and a hand-written policy. We also test a fold-biased opponent and two matched controls. Out-of-library policies include 5% legal-uniform smoothing.

#let colors = (teal, rgb("536f9e"), rgb("95701d"), red)
#let cells = ("00", "10", "01", "11")
#let descriptions = ("True", "Fitted belief", "Fitted response", "Both fitted")
#let xpos(j) = (34 + 131*j) * 1pt
#let ypos(r) = (133 - 400*r) * 1pt
#align(center, block(width: 432pt, height: 157pt)[
  #for j in range(4) {
    let y = ypos(j / 10)
    place(top + left, dx: 7pt, dy: y - 4pt, label(fmt(j/10, digits: 1)))
    place(top + left, line(start: (xpos(0),y), end: (xpos(2),y), stroke: 0.5pt + rgb("c9d7db")))
  }
  #for (j, n) in (24, 96, 384).enumerate() {
    place(top + left, dx: xpos(j) - 6pt, dy: 140pt, label(str(n)))
  }
  #for (i, c) in cells.enumerate() {
    let ys = (24,96,384).map(n => ypos(scores.at("R" + c + "_" + str(n))))
    for j in range(2) {
      place(top + left, line(start: (xpos(j),ys.at(j)), end: (xpos(j+1),ys.at(j+1)), stroke: 1.6pt + colors.at(i)))
    }
    for j in range(3) {
      place(top + left, dx: xpos(j) - 2.6pt, dy: ys.at(j) - 2.6pt, circle(radius: 2.6pt, fill: colors.at(i)))
    }
    place(top + left, dx: 305pt, dy: ys.last() - 4pt, text(size: 9pt, fill: colors.at(i), c + "  " + descriptions.at(i)))
  }
])
#note[*Figure 1.* Expected regret in chips per decision versus root budget on a base-four log scale. The family weights are one third each. The true simulator and the fitted simulator both benefit from more samples.]

#let names = ("cfr_temp_0.5", "cfr_temp_2.0", "dev_mccfr_1", "dev_handcrafted_v1", "dev_fold_biased", "call_biased", "raise_biased")
#let labels = ("CFR, 0.5", "CFR, 2.0", "MCCFR", "Hand-written", "Fold stress", "Call control", "Raise control")
#let fields = ("D11", "belief", "response", "interaction", "H")
#let row(name, data) = (name,) + fields.map(k => fmt(data.at(k)))
#text(size: 10pt)[#table(columns: (1fr, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
  [Opponent], [$D_(11)$], [Belief], [Response], [Interaction], [$H$],
  ..names.enumerate().map(pair => row(labels.at(pair.first()), run.opponents.at(pair.last()).scores)).flatten(),
  ..row([*Family mean*], scores))]
#note[*Table 1.* Change from 24 to 384 and its decomposition. The family mean uses the first four rows. Displayed contributions may differ from their sum by rounding.]

The family-weighted gap of #fmt(scores.H) represents #fmt(-100*scores.H/scores.D00, digits: 1)% of the true simulator's gain. Removing the hand-written family reduced the gap to #fmt(panel.leave_one_family_out.handwritten.H) and brought the belief and response contributions within 0.001 chips of each other.

The fold-biased opponent and the fitted uniform model both ignore card strength, so their actions leave the card posterior unchanged. The response term explains the entire negative gap. Despite the steeper improvement, fitted regret at 384 was 0.3451 versus 0.0122 under truth.

== Local losses within an average gain
We split conditional expected changes by sign at each information set and model before averaging. In this exploratory analysis, increases above $10^(-10)$ accounted for #fmt(100*fit-local.harm_mass, digits: 2)% of reference reach under the fitted simulator and #fmt(100*true-local.harm_mass, digits: 2)% under truth. For the fitted simulator, gross increases of #fmt(fit-local.gross_harm) and decreases of #fmt(fit-local.gross_benefit) chips per decision yielded a net improvement of #fmt(-scores.D11).

#pagebreak()
= Robustness and interpretation
== Variation across fitted histories
Two of the 512 main-panel batches selected a different library model from the other batches for the same opponent. For fixed opponent $o$, let $L_o$ denote the range of $H$ across all library models. A weighted Hoeffding bound [4] gives a conservative two-sided 95% interval with half-width
$ sqrt((ln 40)/2 sum_o (w_o^2 L_o^2)/128), $
where $w_o$ is the opponent's family-adjusted weight. The resulting interval is [#fmt(panel.H_hoeffding_95.first()), #fmt(panel.H_hoeffding_95.last())]. It quantifies history variation for the fixed panel. Development opponents were inspected during method design.

Every one of the sixteen main-panel opponent–model combinations had positive $H$. Even selecting the minimum separately for each opponent gives a family-weighted gap of #fmt(panel.H_single_model_bounds.first()). This constrains the explanation. A different history-based selector restricted to the same four models cannot reverse the sign while keeping one model per batch. The calculation does not cover state-dependent switching or policies updated outside the library.

== Replanning during play
For each fitted history we sampled 64 deals with the player in each seat. The four methods shared deals and separate streams of uniforms for opponent and player actions. Each decision drew from its integrated choice distribution. A second calculation evaluated the induced behavioral policies over the entire game tree. The estimates below concern full-hand play. The nominal 96-sample budget allows 576 samples per hand, and neither seat had more than four decisions.

#let methods = ("0", "24", "96", "384")
#text(size: 10pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
  [Chips per hand], [Reference], [24], [96], [384],
  [Seat-paired sample], ..methods.map(m => fmt(scores.at("chips_" + m))),
  [Full-tree expectation], ..methods.map(m => fmt(scores.at("expected_chips_" + m))))]
#note[*Table 2.* Each method attempted 114,688 hands across all seven opponents. The table reports the same family weighting as Figure 1, using 65,536 hands per method.]

Increasing the fitted planner's budget improved paired returns by #fmt(scores.chips_change) chips per hand. Its full-tree expected improvement was #fmt(scores.expected_chips_change). The expected return at 96 remained below the reference return on this panel. The change in returns cannot be inferred by scaling the root contrast, since replanning changes subsequent actions and the reach distribution.

== Numerical checks
An independent terminal-path calculation reconstructed the distributions used by the recursive solver. Across nine distinct policies it checked visible-history probabilities, hidden-card beliefs, reach, action values and payoff distributions. The largest absolute discrepancy was $5.33 times 10^(-15)$. All 90 information sets without a subsequent opponent decision had identical payoff distributions in cells 00 and 01. Both implementations share the OpenSpiel rules and policy tables.

#pagebreak()
= When prediction and decisions disagree
We revisited the original eight public opponents in a separate exploratory analysis. The panel shares both CFR variants and the hand-written opponent with Section 3. It replaces MCCFR seed 1 with seeds 101–105. Here we fix the population likelihood winner, allowing us to vary simulation budget independently of the history length.

== Posterior concentration under misspecification
*Proposition 1 (finite-library specialization of misspecified Bayes [15]).* Let $P_s$ and $P_(s,m)$ denote the true and candidate distributions of a visible hand in seat $s$ under the same fixed reference player. Suppose hands are independent, seats alternate, the finite library has positive priors and all distributions have common finite support within each seat. Write $K_m = 1/2 sum_(s=0)^1 D_("KL")(P_s || P_(s,m))$. If $u$ uniquely minimizes $K_m$, then the posterior mass on $u$ tends to one almost surely.

*Proof.* For each $m != u$, log posterior odds of $m$ against $u$ equal log prior odds plus the sum of visible log likelihood ratios. Own action probabilities cancel. Applying the strong law within each seat and dividing by the total hand count gives limit $K_u - K_m < 0$. Each odds ratio vanishes, and the library is finite. #h(1fr) $square$

We aggregated terminal paths into 792 visible records per seat, summing over hidden cards on folds. Against the hand-written opponent the log odds against the nearest rival grow in favor of uniform at #fmt(hand.visible_KL_nats_per_hand.self_ref - hand.visible_KL_nats_per_hand.uniform, digits: 6) nats per hand asymptotically. The result concerns a fixed observation policy. It need not hold for histories collected by the replanning player.

#let model-names = ("uniform", "call_biased", "raise_biased", "self_ref", "slack_mix")
#let model-labels = ("Uniform", "Call-biased", "Raise-biased", "Reference", "Row mixture")
#text(size: 10pt)[#table(columns: (1fr, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
  [Simulator], [Visible KL], [$R_(24)$], [$R_(96)$], [$R_(384)$], [$R_infinity$],
  ..model-names.enumerate().map(pair => {
    let m = pair.last()
    (model-labels.at(pair.first()), fmt(hand.visible_KL_nats_per_hand.at(m)),
      ..("24", "96", "384").map(n => fmt(hand.finite_regret.at(m).at(n))), fmt(hand.greedy_regret.at(m)))
  }).flatten())]
#note[*Table 3.* Hand-written opponent. KL is in nats per visible hand. Regret is in chips per decision. The last row averages the four policy rows at each information set and only enters an expanded library.]

Uniform won all eight original 256-hand batches. Its largest residual posterior mass on the other three models was $8.49 times 10^(-33)$ or less. It had the greatest greedy regret. Adding the row mixture narrowed the population KL gap to #fmt(hand.visible_KL_nats_per_hand.slack_mix - hand.visible_KL_nats_per_hand.uniform, digits: 6) and changed one batch winner. For each of the seven other opponents, the reference minimized both KL and greedy regret in the original library.

#pagebreak()
= Why finite simulation can help
*Proposition 2.* At each root $I$ let $g_I$ be the unique action maximizing the model mean and let $d_(I a) = Q(I,a) - Q(I,g_I)$ use true action values. Let $p_N (a | I)$ be the finite-budget choice probability and $w_I$ the normalized true reach. Define
$ G_N = sum_(I,a) w_I p_N (a | I) max(d_(I a),0), quad L_N = sum_(I,a) w_I p_N (a | I) max(-d_(I a),0). $
Then $R_N - R_infinity = L_N - G_N$. A finite budget beats the limit exactly when the expected gains from deviating from the model maximizer exceed the expected losses.

*Proof.* With bounded independent samples per action, sample means converge almost surely to model means. Strict gaps and finitely many actions imply eventual selection of $g_I$ along increasing equal allocations. Bounded convergence gives the greedy risk limit. Subtracting the two risks cancels the best true value at every root. Splitting the remaining differences by sign gives the identity. #h(1fr) $square$

The smallest uniform-model gap was #fmt(likelihood.minimum_model_Q_gap.uniform, digits: 6) chips. At 768, beneficial deviations outweighed harmful ones by #fmt(curve.infinity.root_regret - curve.at("768").root_regret) chips per decision. Beyond this point both terms shrank on our grid, with the gains falling faster in absolute terms. The identity uses oracle quantities for diagnosis.

We computed the extended grid by zero-padded FFT convolution on each payoff lattice. At the three original budgets, the largest choice-probability discrepancy from direct convolution was below $8.1 times 10^(-14)$. The largest mass correction across the grid was below $1.5 times 10^(-11)$.

#let budgets = extension.budgets.map(n => str(n)) + ("infinity",)
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
  [Root budget], [Gain $G_N$], [Loss $L_N$], [Regret], [Chips per hand],
  ..budgets.map(n => {
    let r = curve.at(n)
    (if n == "infinity" { [Greedy limit] } else { n }, fmt(r.gain_vs_greedy), fmt(r.loss_vs_greedy), fmt(r.root_regret), fmt(r.closed_loop_chips))
  }).flatten())]
#note[*Table 4.* Uniform simulator against the hand-written opponent. The last column integrates repeated planning with fresh samples at each decision. The best observed budget is specific to this exploratory grid.]

The other opponents illustrate two boundaries. With CFR temperature 0.5, regret rose slightly from 0.15514 at 768 to 0.15590 at 3,072 despite agreement of the KL and greedy winners. Against MCCFR seed 101, regret fell from 0.12008 at 1,536 to 0.11010 at 12,288 while returns fell from −0.04256 to −0.05181 chips per hand. The two metrics use different reach distributions and continuations.

#pagebreak()
= Sensitivity to opponent mixtures
We let a hidden type be drawn independently at the start of each hand and held fixed until the hand ends. The type distribution is the same for both seats. This creates a family of related opponents using the eight previously examined policies. The planner receives no type label. We fix the uniform simulator and check the condition for it to remain the unique population likelihood winner.

*Proposition 3.* Consider the convex hull of the hand-written policy as a pure type and seven distributions assigning fraction $f$ to one other type and $1-f$ to the hand-written type. Visible KL differences and expected closed-loop payoff differences for fixed planners are affine in the mixture. For two fixed choice laws $p$ and $q$, let $A_s$ be the unnormalized seat regret difference and $B_s > 0$ the total reference reach in seat $s$. Both are affine in type weights, and the normalized risk difference is
$ R(p) - R(q) = (A_0 B_1 + A_1 B_0)/(2 B_0 B_1). $
For vertices $i,j$, define $C_(i j) = A_(0 i) B_(1 j) + A_(1 i) B_(0 j)$ and $E_(i j) = 2 B_(0 i) B_(1 j)$. A lower bound throughout the hull is
$ min_(i,j) (C_(i j) + C_(j i))/(E_(i j) + E_(j i)). $

*Proof.* The true entropy cancels in a KL difference, leaving the expectation of a fixed log ratio. Conditioning on type gives linearity for this expectation and for full-hand returns. In the root contrast, the best true value cancels. Multiplying the conditional action value by reach gives an unconditional weighted payoff for forcing that action, so its numerator also mixes linearly. Expand the displayed ratio using vertex weights $lambda_i$. Average the expansion with its transpose. Over all ordered pairs, the result is a weighted average of the symmetrized ratios with weights proportional to $lambda_i lambda_j (E_(i j)+E_(j i))$. #h(1fr) $square$

== A region of simultaneous reversals
At $f=0.39$ the smallest KL advantage over a rival was #fmt(bounds.KL_self_ref_minus_uniform, digits: 6) nats per hand. Uniform had at least 0.0481 more greedy regret than each rival. Increasing its budget from 768 to 12,288 raised root regret by at least 0.0243 chips per decision and reduced expected return by at least 0.0477 chips per hand. The greedy limit exceeded the 768-sample risk by at least 0.0345. These conservative decimal bounds use floating-point enumeration.

At 40% weight on CFR temperature 0.5, reference overtook uniform by #fmt(-mixtures.next_percent_bounds.KL_self_ref_minus_uniform, digits: 6) nats per hand. This boundary depends on the library and the available perturbations. All mixtures share the original policies, so they supply sensitivity evidence only. Resampling a type at each action would change the distribution of histories.

#pagebreak()
= Adaptive allocation and model selection
#let ucb = json("../results/ucb_sensitivity_2026-12-13.json")
#assert(ucb.status == "DEVELOPMENT_ONLY")
We checked whether the development result depends on dividing samples equally. Our exploratory Root-UCB1 variant draws once per action, then maximizes the empirical mean normalized from $[-13,13]$ to $[0,1]$ plus $0.5 sqrt(ln(t)/n_a)$, with $n_a$ the current count. At each budget it recommends the largest empirical mean. A single random permutation resolves ties throughout each repetition. We condition on the rehearsal's empirical MAP frequencies, using 256 independent repetitions per information set and selected model, with paired uniforms across cells.

The family-weighted contrast was #fmt(ucb.panel.H) chips per decision (Monte Carlo standard error #fmt(ucb.panel.H_mc_se)). The fold-biased contrast was #fmt(ucb.opponents.dev_fold_biased.H). The main-panel result is consistent in direction with equal allocation. For the softer CFR opponent alone, the estimate of #fmt(ucb.opponents.at("cfr_temp_2.0").H) was only about 1.45 simulation standard errors from zero. This check isolates adaptive root allocation. It leaves search depth and the continuation policy fixed.

== Can logged outcomes select a better model?
#let selector = json("../results/value_selector_2026-12-13.json")
#assert(selector.status == "DEVELOPMENT_ONLY" and not selector.sealed_opponents_touched)
We used the same 128 batches per opponent as in Section 3. For each budget and library model, we precomputed the root action distribution $p$ using only the model and reference player. Given a logged information set $I$, own action $a$, known reference propensity $b(a | I)$ and final return $Y$, we scored a single deviation using the doubly robust estimator [14]
$ sum_x p(x | I) V(I,x) + (p(a | I))/(b(a | I)) (Y - V(I,a)). $
Here $V$ is the action value under reference self-play. The propensity correction recovers the conditional value of the candidate decision followed by reference play. We averaged over decisions within seat, then over seats, and selected the highest-scoring simulator per batch. The random decision denominator and maximization can introduce finite-sample bias. The score targets a single decision, while the evaluation also measures repeated planning.

#let selection-row(n, method) = {
  let data = selector.results.at(n)
  (n, method, fmt(data.panel.risk.at(method)), fmt(data.panel.chips.at(method)), fmt(data.opponents.dev_handcrafted_v1.risk.at(method)))
}
#text(size: 9.5pt)[#table(columns: (auto, 1fr, auto, auto, auto), align: (left, left, right, right, right),
  [Budget], [Selector], [Panel regret], [Panel chips/hand], [Hand-written regret],
  ..selection-row("96", "MAP"), ..selection-row("96", "DR"),
  ..selection-row("384", "MAP"), ..selection-row("384", "DR"))]
#note[*Table 5.* History-only selection. DR denotes the doubly robust score. Evaluation integrates choice noise and whole-hand play. Nominal rollout counts match. Precomputing the library tables and baseline cost an additional #fmt(selector.precomputation_cpu_seconds, digits: 2) CPU seconds in the development implementation.]

At both budgets DR improved on MAP against the hand-written opponent but raised regret for the other six, including both matched controls. Fixed call-biased simulation had lower panel regret than either selector at both budgets.

#let guard = json("../results/switch_pilot_2026-12-13.json")
#assert(guard.status == "DEVELOPMENT_ONLY" and not guard.sealed_opponents_touched)
#let high = guard.results.at("384").panel.risk
We then reused the batches to switch only when the estimated DR advantage over MAP exceeded two standard errors. We linearized each seat’s ratio of score to decision count, clustering by hand. This is a heuristic after selection. At 384, panel regret was #fmt(high.guarded) versus #fmt(high.random) for randomly accepting the same number of proposed switches within each opponent. Both matched controls deteriorated relative to MAP. The small gain on reused histories warrants independent testing before deployment.

#pagebreak()
= Selecting a budget from visible play
#let allocation = json("../results/budget_selector_2026-12-13.json")
#let comparison = json("../results/budget_comparison_2026-12-13.json")
#for data in (allocation, comparison) {
  assert(data.status == "DEVELOPMENT_ONLY" and not data.sealed_opponents_touched)
}
We used fresh histories for the seven development opponents, with 128 batches of 256 hands each. Within each batch we fitted MAP and compared two action distributions under that model. The rule selects 768 samples when the estimated advantage over 12,288 samples is positive, using the paired difference of the scores in Section 8.1. Otherwise it selects 12,288. It sets a single budget before play and uses that budget at every decision. The two options were chosen after viewing the curve in Table 4.

== Matching expected root samples
The low budget was chosen in #fmt(100*allocation.panel_fraction_low, digits: 2)% of batches by family weight. This corresponds to a mean of 6,003 nominal samples per decision. A random rule selects the low budget with that probability independently of history. A second comparator selects 6,000 or 6,006 with equal probability, allowing equal allocation at both two- and three-action roots. Both comparisons draw once per batch. We integrate over these draws.

#let alloc = allocation.panel
#let near-r = comparison.panel.root_regret.near_constant
#let near-c = comparison.panel.closed_loop_chips.near_constant
#let alloc-row(name, cost, key) = (name, cost, fmt(alloc.root_regret.at(key), digits: 5), fmt(alloc.closed_loop_chips.at(key), digits: 5))
#text(size: 10pt)[#table(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
  [Budget rule], [Mean samples], [Root regret], [Chips per hand],
  ..alloc-row("Fixed low", "768", "low"), ..alloc-row("Fixed high", "12,288", "high"),
  ..alloc-row("Random endpoints", "6,003", "random"),
  [Near constant], [6,003], fmt(near-r.mean, digits: 5), fmt(near-c.mean, digits: 5),
  ..alloc-row("History-based", "6,003", "selected"))]
#note[*Table 6.* Development families weighted as in Table 1. The three matched rules have equal average nominal root counts on this sample. Whole-hand costs depend on how often the planner acts. Precomputing the full library grid and reference values took #fmt(allocation.precomputation_cpu_seconds, digits: 2) CPU seconds.]

Relative to near-constant allocation, the history rule reduced regret by #fmt(-near-r.selected_minus_comparator, digits: 5) chips per decision and increased return by #fmt(near-c.selected_minus_comparator, digits: 5) chips per hand. The paired 95% percentile interval for the signed regret difference was [#fmt(near-r.percentile_95.first(), digits: 5), #fmt(near-r.percentile_95.last(), digits: 5)]. We resampled batches within each opponent 10,000 times, holding the near-constant comparator fixed. This interval covers history variation on the inspected panel. It excludes the choice of budgets and opponents.

The root improvement was about 1% against the stronger matched baseline. The method uses model-specific action distributions precomputed by enumerating the small game. Its practicality in larger games and any advantage at equal wall time remain open.

#pagebreak()
= Exploratory transfer checks
#let tree = json("../results/tree_pilot_2026-12-13.json")
#let dice = json("../results/dice_transfer_2026-12-13.json")
#for data in (tree, dice) {
  assert(data.status == "DEVELOPMENT_ONLY" and not data.sealed_opponents_touched)
}
== Planning beyond the root
We sampled a hidden history from the root posterior for each simulation and used UCT at subsequent player information sets. Each search shared visit counts across hidden histories with the same player information. Opponent and chance moves were sampled. On the first unexpanded player node we initialized counts, selected an unvisited action and followed the reference policy thereafter. Selection used the same exploration constant and payoff scale as Root-UCB1, with randomized action priority per node. Each root recommendation maximized the empirical mean. We scored it against the original fixed-continuation action values, even though tree search adapts the simulated continuation.

#let th = tree.opponents.dev_handcrafted_v1
#let uh = ucb.opponents.dev_handcrafted_v1
#text(size: 10pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
  [Planner], [Fitted 24], [Fitted 384], [$H$], [MC s.e.],
  [Flat MC], fmt(curve.at("24").root_regret), fmt(curve.at("384").root_regret), fmt(run.opponents.dev_handcrafted_v1.scores.H), [Integrated],
  [Root-UCB1], fmt(uh.R11.first()), fmt(uh.R11.last()), fmt(uh.H), fmt(uh.H_mc_se),
  [Tree UCT], fmt(th.R11.first()), fmt(th.R11.last()), fmt(th.H), fmt(th.H_mc_se))]
#note[*Table 7.* Hand-written opponent. The standard errors describe simulation variation for the contrast. Tree UCT used 32 repetitions per root, including #th.counts_00_11.last().below_root_uct_decisions fitted search decisions below the root in total.]

The matched call-biased control yielded zero contrast. This pilot motivated a separate larger-budget experiment with new streams and paired whole-hand evaluation (Section 11).

== A different information structure
In two-player OpenSpiel Liar’s Dice with one three-sided die each, we assumed both dice were revealed after every challenge. A chain-rule calculation sums the opponent’s action KL weighted by its reference-play reach to select the population model. We used uniform play, challenge bias, minimum legal action bias and reference play. The biased rules use the same 0.70 preference weight as in Leduc. CFR and MCCFR use the iteration counts and smoothing of Section 3. We included forced moves among 192 information sets. Each action has binary payoffs, so we compared binomial win counts with uniform ties for one to six actions.

From 60 to 960 rollouts the fitted regret fell for all opponents. The gaps $H$ were #fmt(dice.opponents.at("cfr_temp_0.5").H, digits: 5) and #fmt(dice.opponents.at("cfr_temp_2.0").H, digits: 5) for CFR temperatures 0.5 and 2, and #fmt(dice.opponents.mccfr_1.H, digits: 5) for MCCFR seed 1. The matched challenge control gave zero. With different observations, action counts, budgets and payoff scale, this pilot tests the analysis procedure and provides no consistent direction across games.

#pagebreak()
= Large budgets in adaptive search
We chose the 768 to 12,288 comparison after inspecting Flat MC and before running this extension. We kept the hand-written opponent and uniform fit. For each searcher and cell, #search.repeats independent repetitions produced complete action tables at eight checkpoints. Each root had its own random stream with a common prefix across budgets and the same starting seed across cells and searchers. We integrated returns over both seats, deals and opponent actions. An information set occurs at most once in a hand, so independent row draws reproduce fresh search in expectation.

#let fitted(alg) = search.results.at(alg).at("11").metrics
#let f5(x) = fmt(x, digits: 5)
#let ci(a) = "[" + f5(a.first()) + ", " + f5(a.last()) + "]"
#let effect-row(alg, name, endpoint, label) = {
  let m = fitted(alg).at(endpoint)
  (name, label, f5(m.delta), f5(m.mc_se), ci(m.interval))
}
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, left, right, right, right),
  [Planner], [Outcome], [Change], [MC s.e.], [Adjusted interval],
  [Flat MC], [Regret], f5(curve.at("12288").root_regret - curve.at("768").root_regret), [Integrated], [—],
  [Flat MC], [Return], f5(curve.at("12288").closed_loop_chips - curve.at("768").closed_loop_chips), [Integrated], [—],
  ..effect-row("root", "Root-UCB1", "regret", "Regret"), ..effect-row("root", "Root-UCB1", "chips", "Return"),
  ..effect-row("tree", "Tree UCT", "regret", "Regret"), ..effect-row("tree", "Tree UCT", "chips", "Return"))]
#note[*Table 8.* High minus low under the fitted simulator. Regret is in chips per reference decision, return in chips per hand. Paired two-sided $t$ intervals use 511 degrees of freedom and a Bonferroni correction over the four simulated contrasts for approximate 95% joint coverage of search noise.]

Returns declined for all three planners. For Root-UCB1 the interval for regret also supports deterioration. The UCT regret interval spans zero. UCT adapts its simulated continuation during search, whereas the regret criterion still scores a single decision followed by reference play.

== What changes when only one component is fitted?
#let delta(alg, c, key) = f5(search.results.at(alg).at(c).metrics.at(key).delta)
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
  [Simulator], [UCB regret], [UCB return], [UCT regret], [UCT return],
  ..cells.enumerate().map(pair => {
    let c = pair.last()
    (c + "  " + descriptions.at(pair.first()), ..("root", "tree").map(alg => (delta(alg,c,"regret"), delta(alg,c,"chips"))).flatten())
  }).flatten())]
#note[*Table 9.* Same endpoints by cell. The mixed cells are descriptive. With this opponent, replacing both components reversed the sign of the return change relative to each single substitution.]

For fitted UCT the largest observed mean return among these eight budgets was #f5(fitted("tree").chips.means.at(5)) at 3,072. Increasing only the budget from 768 to 3,072 thus gave a different answer from the planned endpoint contrast. The archive provides the complete curves. Terminal-path projection checked all 32,768 adaptive policy tables against the recursive evaluation. The maximum discrepancy in the checked statistics was $1.22 times 10^(-15)$.

#let budget-plot(alg, key, title, ceiling) = block(width: 108pt, height: 91pt)[
  #let xx(j) = (14 + 9 * calc.log(search.budgets.at(j)/24, base: 2)) * 1pt
  #let yy(v) = (72 - 52*v/ceiling) * 1pt
  #place(top + left, dx: 14pt, dy: 1pt, text(size: 8.5pt, weight: "bold", fill: ink, title))
  #for y in (0, ceiling/2, ceiling) {
    place(top + left, line(start: (xx(0), yy(y)), end: (xx(7), yy(y)), stroke: .4pt + rgb("c9d7db")))
    if y != ceiling/2 { place(top + left, dy: yy(y)-3pt, text(size: 7pt, str(y))) }
  }
  #for j in (0,3,7) {
    place(top + left, dx: xx(j)-5pt, dy: 76pt, text(size: 7pt, str(search.budgets.at(j))))
  }
  #for (j,c) in cells.enumerate() {
    let a = search.results.at(alg).at(c).metrics.at(key).means
    for i in range(7) {
      place(top + left, line(start: (xx(i),yy(a.at(i))), end: (xx(i+1),yy(a.at(i+1))), stroke: 1.1pt + colors.at(j)))
    }
    for i in range(8) {
      place(top + left, dx: xx(i)-1.4pt, dy: yy(a.at(i))-1.4pt, circle(radius: 1.4pt, fill: colors.at(j)))
    }
  }
]
#align(center, grid(columns: 4, gutter: 4pt,
  budget-plot("root", "regret", "Root-UCB1 regret", .5), budget-plot("tree", "regret", "UCT regret", .5),
  budget-plot("root", "chips", "Root-UCB1 return", 1.2), budget-plot("tree", "chips", "UCT return", 1.2)))
#align(center)[#for (i,c) in cells.enumerate() {
  text(size: 8.5pt, weight: "bold", fill: colors.at(i), c + "  " + descriptions.at(i))
  if i < 3 { h(12pt) }
}]
#note[*Figure 2.* Hand-written opponent. Mean outcomes across eight root budgets on a log scale.]

#pagebreak()
= Allocating search by betting round
We crossed low (L, 768) and high (H, 12,288) budgets post hoc. HL uses H at every first-round decision and L at every second-round decision. We reused fitted recommendations from Section 11, always simulating a uniform opponent. Costs sum the samples spent at visited decisions and average over hands, seats and searches.

#let schedules = rounds.order
#let schedule-row(name, opp, alg) = (name, ..schedules.map(s => f5(rounds.opponents.at(opp).at(alg).schedules.at(s).chips.mean)))
#let hc = rounds.opponents.handcrafted.tree
#let fee(s) = hc.schedules.at(s).expected_rollouts.mean
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
  [Opponent and planner], ..schedules,
  ..schedule-row("Hand-written, Flat MC", "handcrafted", "flat"),
  ..schedule-row("Hand-written, Root-UCB1", "handcrafted", "root"),
  ..schedule-row("Hand-written, UCT", "handcrafted", "tree"),
  ..schedule-row("Fold stress, UCT", "fold_stress", "tree"),
  ..schedule-row("Uniform, UCT", "uniform", "tree"),
  [Hand-written, UCT samples], ..schedules.map(s => str(int(calc.round(fee(s))))))]
#note[*Table 10.* Chips per hand, with expected simulations per hand in the last row. Opponents affect evaluation and visits. The uniform simulator is correct in the uniform control.]

Against the hand-written policy, switching from LL to HL increased UCT return by #f5(hc.effects.first_at_low_second.mean) (paired MC s.e. #f5(hc.effects.first_at_low_second.mc_se)). Switching from HL to HH then lost #f5(-hc.effects.second_at_high_first.mean) (s.e. #f5(hc.effects.second_at_high_first.mc_se)). HL saved #fmt(100*(1-fee("HL")/fee("HH")),digits: 2)% of HH samples. HH performed best among the four UCT schedules against both other opponents.

== Can visible history identify when to use HL?
Using new streams, we generated 128 batches of 256 reference hands per opponent and 512 independent UCT tables. For each showdown we scored the opponent's win, tie or loss as 1, ½ or 0. Given our card and the board, we calculated the mean and variance of this score under a uniform draw from the four remaining cards. We summed the residuals and divided by the square root of the summed variances, using zero if the denominator vanished. A score above 2 selected HL for the batch, otherwise HH. We fixed this heuristic before drawing the new histories.

We added six variants of one policy family. Given its private card and any board, let $e$ be the expected showdown score against uniformly dealt remaining cards, ignoring betting. For fold, check or call, and raise, respectively, let $a=-1,0,1$. Legal weights were proportional to $exp(beta (2e-1) a)$ before 5% uniform smoothing, with $beta in {plus.minus 1, plus.minus 2, plus.minus 4}$. Negative slopes favor aggression with weak hands. We report these variants separately from the three known opponents.

#pagebreak()
== Comparison at an expected simulation cap
For each panel we averaged opponents equally. We gave a comparator access to the panel's mean returns and costs. It could randomize once per hand, independently of history and opponent, among constant budgets of 768, 1,536, 3,072, 6,144 and 12,288. A stronger version also admitted LH and HL. We maximized mean return subject to the rule's expected cost cap. With a single cap and probability normalization an optimum uses at most two schedules. We checked the enumeration against linear programming.

#let trial = rule.opponents
#let trials = ("handcrafted", "fold_stress", "uniform", "beta_-4", "beta_-2", "beta_-1", "beta_1", "beta_2", "beta_4")
#let trial-labels = ("Hand-written", "Fold stress", "Uniform", "β = −4", "β = −2", "β = −1", "β = 1", "β = 2", "β = 4")
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
  [Opponent], [HL batches], [HL], [HH], [Rule], [Rule samples],
  ..trials.enumerate().map(pair => {
    let r = trial.at(pair.last())
    (trial-labels.at(pair.first()), str(int(r.fraction_HL*128)), f5(r.schedules.HL.first()), f5(r.schedules.HH.first()), f5(r.rule.first()), str(int(calc.round(r.rule.last()))))
  }).flatten())]
#note[*Table 11.* New UCT streams. The middle three columns report expected chips per hand. The last column counts simulations per hand. History generation and the statistic are additional costs.]

#let panel-row(label, group, key) = {
  let r = rule.panels.at(group)
  let b = r.at(key)
  (label, f5(r.rule.first()), f5(b.chips), f5(b.delta), ci(b.percentile_95))
}
#text(size: 9.2pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
  [Panel and alternatives], [Rule], [Best], [Difference], [Percentiles],
  ..panel-row("Known, constant", "known", "constant"), ..panel-row("Known, add LH/HL", "known", "scheduled"),
  ..panel-row("Variants, constant", "tilted", "constant"), ..panel-row("Variants, add LH/HL", "tilted", "scheduled"))]
#note[*Table 12.* Rule minus the best feasible mixture. Each of 10,000 resamples draws complete search tables jointly across opponents and independently resamples batches within opponent. We recompute the cap and the mixture. Percentiles describe sensitivity on each fixed panel. Changes in the optimizing mixture complicate coverage.]

The new hand-written HL advantage over HH was #f5(trial.handcrafted.schedules.HL.first()-trial.handcrafted.schedules.HH.first()), yet the rule never chose HL there. On the variants HL alone delivered a higher mean return at fewer samples than the rule. The visible statistic failed to identify where additional computation paid off. The variants share a generator, and the two panels have different payoff distributions. Neither supplies independent confirmation.

#pagebreak()
= Replanning under a correct model
Against a uniform opponent, the uniform simulator correctly models the environment. Yet Flat MC and Root-UCB1 lost chips as their budgets grew. UCT gained in this control. A one-step planner estimates the return from handing control back to a reference policy. During play the same planner acts again. This distinction alone can reverse the direction of the budget effect.

== A two-stage construction
*Proposition 4.* For every $0 < p < 1/2$ there is a deterministic two-stage decision problem in which increasing the odd sample count per action strictly decreases both first-stage reference regret and the expected return under replanning.

*Proof.* Stop pays $1/2$. Enter leads to two deterministic actions paying 1 and 0. Simulations follow a reference policy that selects 1 with probability $p$. The model is correct. Replanning in the second stage samples each action at least once and always obtains 1. With $n=2m-1$ independent samples per action at the first stage, let $q_n = Pr("Binomial"(n,p) >= m)$. This is the probability of entering. Thus
$ R_n = (1/2 - p) q_n, quad V_n = 1/2 + q_n/2. $
Couple the next comparison by adding two draws. An entry is lost only with $m$ initial successes and two failures. An entry is gained only with $m-1$ successes and two further successes. Subtraction gives
$ q_n - q_(n+2) = binom(2m-1,m) (p(1-p))^m (1-2p) > 0. $
Both quantities decrease strictly. The law of large numbers gives $q_n -> 0$, hence $R_n -> 0$ and $V_n -> 1/2$. #h(1fr) $square$

#let example(n) = (n, ..replan.two_stage.at(n))
#text(size: 10pt)[#table(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
  [Samples per action], [Enter], [Reference regret], [Return],
  ..example("1"), ..example("3"), ..example("5"), [Limit], [0], [0], [1/2])]
#note[*Table 13.* Exact fractions for $p=1/4$. Exhaustive enumeration checked all odd $n$ through 9. The two-stage budget counts samples per action. Leduc budgets count total samples at a decision.]

If execution also followed the reference after entry, the return would be $1/2-R_n$ and would rise with the budget. Conversely, if simulation anticipated second-stage replanning, every entry sample would pay 1. The example compares two finite sampling budgets. Classical policy improvement [16,17] compares an exact rollout policy to its base policy, a different comparison.

#pagebreak()
== Accounting for the reversal in Leduc
Fix the true opponent. Write $l,h$ for the low- and high-budget behavioral policies and $b$ for the reference. Let $d_x(I)$ be unnormalized reach under $x$, and $Q_y$ the true value of an action followed by $y$. With an equal average over seats understood, define
$ F(x,y) = sum_I d_x(I) sum_a (h(a|I) - l(a|I)) Q_y(I,a). $
The performance difference identity [18] gives $V(h)-V(l)=F(h,l)$. To see this, replace actions from $l$ to $h$ in chronological order. Each change has a prefix under $h$ and a suffix under $l$. Grouping histories into information sets is valid because perfect recall makes the player's own prefix probability common to the hidden histories in a set. Summing these changes telescopes. Splitting the result gives
$ F(b,b) + (F(h,b) - F(b,b)) + (F(h,l) - F(h,b)). $
The first term measures action changes with the reference reach and continuation. The second changes reach, and the third changes the continuation. This ordering fixes how we allocate interactions. All three terms are in chips per hand. The root regret contrast instead normalizes each seat by its expected reference decision count.

#let original = replan.scores.reference
#let aligned = replan.scores.aligned
#let terms = ("reference_gain", "reach_shift", "continuation_shift", "sum")
#let parts-row(label, row) = (label, ..terms.map(k => f5(row.at(k))))
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
  [Flat MC], [Reference], [Reach], [Continuation], [Change],
  ..parts-row("Seat 0", original.by_seat.first()), ..parts-row("Seat 1", original.by_seat.last()),
  ..parts-row("Both seats", original.decomposition), ..parts-row("Aligned, both seats", aligned.decomposition))]
#note[*Table 14.* Uniform opponent and simulator. Each row decomposes the change from 768 to 12,288. The final row changes the simulator's own future decisions at both budgets. The decomposition still uses the same reference policy $b$.]

With reference rollouts, root regret fell from #f5(original.reference_regret.at("768")) to #f5(original.reference_regret.at("12288")). Reach alone preserved the positive contribution of the new decisions. Substituting the low-budget continuation reversed the sign, driven by seat 0. Seat 1 gained overall.

== Aligning the simulated continuation
For each budget separately, we visited information sets in reverse depth order. At each root we computed the payoff distributions using the already computed recommendation probabilities at every later player decision. We applied the same finite-sample choice law as in Section 2. This implements a form of nested Monte Carlo search [19,20] by integrating over the inner searches. The simulator uses information sets throughout. The recursion changes what the returns estimate while retaining the same opponent, root belief and nominal sample count.

Recomputing the recommendations using the final aligned tables reproduced every action probability. We checked the expected payoffs and best responses by a separate terminal-path calculation. Computing and rechecking the policies for the four library models took #fmt(transfer.plan_and_recheck_cpu_seconds,digits: 2) process CPU seconds. An online implementation that resampled every inner search would incur additional costs. The comparison measures the effect of changing the continuation in a small enumerable game.

#pagebreak()
== Transfer across the model library
The aligned planner gained #f5(aligned.delta) chips per hand against uniform. Its reference regret nevertheless rose from #f5(aligned.reference_regret.at("768")) to #f5(aligned.reference_regret.at("12288")). We then extended the check to all four matched models and five misspecified opponents. For the latter we fixed the most frequent MAP choice in the rehearsal. The hand-written and fold-biased cases use uniform, and the remaining three use the reference model.

#let cases = ("uniform", "call_biased", "raise_biased", "self_ref", "dev_handcrafted_v1", "dev_fold_biased", "cfr_temp_0.5", "cfr_temp_2.0", "dev_mccfr_1")
#let case-labels = ("Uniform", "Call-biased", "Raise-biased", "Reference", "Hand-written", "Fold stress", "CFR, 0.5", "CFR, 2.0", "MCCFR")
#text(size: 9.3pt)[#table(columns: (1fr, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right), inset: (x: 4pt, y: 5pt),
  [Opponent], [Ref. Δ], [Aligned Δ], [Swap L], [Swap H], [BR gap H],
  ..cases.enumerate().map(pair => {
    let o = transfer.opponents.at(pair.last())
    (case-labels.at(pair.first()), f5(o.reference.delta), f5(o.aligned.delta),
      f5(o.aligned_minus_reference.at("768")), f5(o.aligned_minus_reference.at("12288")),
      f5(o.best_response - o.aligned.closed_loop_chips.at("12288")))
  }).flatten())]
#note[*Table 15.* Chips per hand. The first four rows have a correct simulator. Δ is high minus low with the indicated continuation. Swap is aligned minus reference at a fixed budget. The last column subtracts high-budget aligned return from the exact best response against the true opponent. The uniform row repeats Table 14.]

The budget change was positive with aligned continuations in all four matched cases. The uniform and raise-biased cases had lost chips with reference rollouts. At the higher budget alignment brought each matched planner closer to its best response. These four observations provide no general monotonicity guarantee.

#let mean-v = transfer.panel_chips
Under misspecification the changes on the hand-written and MCCFR opponents remained negative. For MCCFR the decline increased. On the four main opponents, the family-weighted return went from #f5(mean-v.reference.at("768")) to #f5(mean-v.reference.at("12288")) with reference rollouts and from #f5(mean-v.aligned.at("768")) to #f5(mean-v.aligned.at("12288")) with aligned rollouts. A smaller decline can coexist with lower absolute returns at both endpoints.

== A bound for aligned rollouts
*Proposition 5.* In this finite perfect-recall game let $u$ be a best response to the correct fixed opponent and $pi$ the aligned policy. At $I$, suppose each of $k_I$ actions receives $n_I$ independent draws with the correct posterior, continuation $pi$ and payoff range of width at most $B$. With fresh searches and equal seat averaging,
$ 0 <= V(u)-V(pi) <= B sum_I d_u(I) sqrt((ln k_I)/(2n_I)). $
*Proof.* At one root write $Q_a$ for the true mean under $pi$, $hat(Q)_a$ for its sample mean and $A$ for the empirical maximizer. Since $EE hat(Q)_A >= max_a Q_a$, the loss $max_a Q_a - EE Q_A$ is at most $EE max_a (hat(Q)_a-Q_a)$. Hoeffding's lemma [4] and the exponential maximum bound give $(ln k_I)/t + t B^2/(8n_I)$ for any $t>0$. Minimize in $t$. In the performance difference identity with prefix $u$ and suffix $pi$, the advantage of $u$ at each root is bounded by this local loss. Sum with reach $d_u$. #h(1fr) $square$

The bound tends to zero as all sample counts grow. It allows increases in loss between finite budgets. With a fixed reference suffix, estimates need not target $Q_pi$, as Proposition 4 illustrates.

#pagebreak()
== Crossing the two interventions
We returned to the four main Leduc opponents using the fixed models from Table 15. At each actual decision we applied the same cell's belief rule. Simulated opponent actions used the response component of the cell. In the aligned version, the player's simulated future decisions used the recommendation distribution from the same cell and budget at the later information set. The mixed cells need not correspond to a single opponent policy.

#let cross-row(label, row, mode) = (label, ..cells.map(c => f5(row.cells.at(c).at(mode).delta)))
#let mc-example = crossed.opponents.dev_mccfr_1
#let hand-example = crossed.opponents.dev_handcrafted_v1
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
  [Opponent and continuation], [00], [10], [01], [11],
  ..cross-row("CFR 0.5, reference", crossed.opponents.at("cfr_temp_0.5"), "reference"),
  ..cross-row("CFR 0.5, aligned", crossed.opponents.at("cfr_temp_0.5"), "aligned"),
  ..cross-row("CFR 2.0, reference", crossed.opponents.at("cfr_temp_2.0"), "reference"),
  ..cross-row("CFR 2.0, aligned", crossed.opponents.at("cfr_temp_2.0"), "aligned"),
  ..cross-row("MCCFR, reference", mc-example, "reference"), ..cross-row("MCCFR, aligned", mc-example, "aligned"),
  ..cross-row("Hand-written, reference", hand-example, "reference"), ..cross-row("Hand-written, aligned", hand-example, "aligned"),
  ..cross-row("Family mean, reference", crossed.panel, "reference"), ..cross-row("Family mean, aligned", crossed.panel, "aligned"))]
#note[*Table 16.* Return change from 768 to 12,288 in chips per hand. Columns switch the hidden-state posterior (10), the future opponent policy (01) or both (11). The last column repeats the misspecified cases from Table 15.]

For both MCCFR and the hand-written opponent, only the joint substitution made the budget change negative under either continuation. Let $G$ be the aligned change minus the reference change. For MCCFR, $G_(11) = #f5(mc-example.G.at("11"))$. Its matched, belief, response and interaction terms were #f5(mc-example.matched), #f5(mc-example.belief), #f5(mc-example.response) and #f5(mc-example.interaction), using the contrasts of Section 2. The response and interaction terms account for most of the decline. The same two terms were both positive for the hand-written opponent. These are post hoc contrasts on fixed opponents.

== Matched controls in Liar’s Dice
We repeated the continuation check on the game and four library opponents from Section 10.2. Each opponent was its own simulator. We integrated binary payoff samples with ties and retained forced moves. Early and late changes use the intervals 60 to 960 and 960 to 3,840, respectively.

#let dice-labels = ("Uniform", "Challenge", "Minimum", "Reference")
#text(size: 9pt)[#table(columns: (1fr, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right), inset: (x: 4pt, y: 5pt),
  [Opponent], [Early R], [Early A], [Late R], [Late A], [Gap R], [Gap A],
  ..("uniform", "challenge", "minimum", "self_ref").enumerate().map(pair => {
    let r = dice-check.opponents.at(pair.last())
    (dice-labels.at(pair.first()), ..("delta", "late_delta", "gap").map(k => (fmt(r.reference.at(k), digits: 6), fmt(r.aligned.at(k), digits: 6))).flatten())
  }).flatten())]
#note[*Table 17.* Expected payoff per game with reference (R) and aligned (A) rollouts. Gap is the shortfall from best response at 3,840. The uniform reference gap rounds down to zero.]

All four matched opponents showed positive changes over both intervals under both continuations. Only the challenge-biased case had a smaller final gap under alignment. Thus the Leduc sign reversals did not recur in this small transfer check.

#pagebreak()
== Where additional simulations cost chips
The fitted simulator is fixed across six public MCCFR seeds. We extend the factorial comparison to the other five seeds and integrate each of 96 policies over terminal paths. For each aligned policy, let $D$ here denote the change in whole-hand return. The four columns below show why the aggregate sign alone cannot diagnose a module.

#let public-seeds = ("1", "101", "102", "103", "104", "105")
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right),
  [Seed], [00], [10], [01], [11], [Loss], [Held (%)],
  ..public-seeds.map(s => {
    let r = localization.seeds.at(s)
    let position = loc.rows.at(s)
    (s, ..cells.map(c => f5(r.cells.at(c).aligned.delta)), f5(position.gross_loss), fmt(100 * position.held_coverage, digits: 1))
  }).flatten())]
#note[*Aligned budget effects.* Loss sums the negative parts of information-set contributions in 11. Held gives the fraction covered by the ten worst mean contributions in the other five seeds. All policies share one solver family.]

Seed 101 already loses chips under response substitution alone. Its interaction in the alignment contrast $G$ is positive, whereas the other five interactions are negative. Proposition 6 gives a possible mechanism. Its distributional equalities are stronger than the sign pattern tested here.

For high and low execution laws $h,l$, charge action $a$ at $I$ the contribution
$ 1/2 d_h(I) (h(a|I)-l(a|I)) (Q_l(I,a)-max_b Q_l(I,b)). $
Subtracting a common baseline leaves each information-set total unchanged. The half weights seats equally. Across 288 information sets, the median held coverage was #fmt(100*loc.median_held_coverage, digits: 2)%. Only two sets were among the ten worst in all six seeds, below the five specified in the development design. Reversing the substitution order uses $d_l,Q_h$ and gives #fmt(100*localization.concentration.aligned_reverse.info.median_held_coverage, digits: 2)% with the same two sets.

Both decisions involve the first player holding a jack after checking and facing a bet. In round one the probability of reraising rises from .4965 to .8110. On the line where that raise is called and the board is a queen, the second-round reraise probability rises from .6322 to .9415. Against every seed, reraising has lower value than folding at both decisions under the low-budget continuation. The mean contributions of the two information sets are −.02940 and −.02112 chips per hand. Gains elsewhere partially offset these losses.

== What could a logger learn?
Under the reference logger and 256 alternating hands, the three expected own-rank counts just before the opponent's bet are (38.22, 11.38, 10.53) in the early case and (.283, .153, 1.336) in the late case, averaged over seeds. The corresponding mean values of $L/sqrt(T)$ from Proposition 9 are 1.51 and 15.09. The late decision is difficult to estimate, while the early one carries more visits. Among comparable top-ten entries the median weighted inverse norm was 8.54 versus 12.73 across all eligible entries. Conditioning alone would miss important losses. The simulator was fixed, so this diagnostic cannot attribute the losses to noise in a fitted sample.

Our next development test will combine regularized EM on complete visible histories with a budget choice based on estimated action gaps, visits and support across plausible models. It must charge fitting, planning and diagnostics and compare against fixed and randomized schedules at matched cost. We have no performance result for this proposal.

#pagebreak()
= Relation to previous work and limitations
Al Mamun et al. [21, E1–E2] vary time, in-tree models and a prior on the player's actions. Our first substitution changes the posterior on hidden histories. Nguyen et al. [22, Theorem 2 and Corollary 1] show asymptotic observational equivalence and vanishing regret under exploration and likelihood conditions. Guo [23, Appendix A, Propositions 1 and 4] already gives all-policy indistinguishability and a residual-space criterion for payoffs. Proposition 7 asks about the signs of two interventions within such a class. Guo's Theorems 3 and 6 use reveal certificates and informative-event rates. Our passive design stratifies by own rank and masks every opponent card.

Bayes' Bluff [5] separates uncertainty in poker dynamics from uncertainty about an opponent's strategy. OX-Search [6] studies robust exploitation in the presence of model errors. Adapting Beyond the Depth Limit [7] uses opponent behavior beyond a search cutoff. Our controlled comparison holds the continuation fixed and asks how posterior and response substitutions change the benefit of an additional root sample budget. It provides no exploitability guarantee. The setting also differs from general input uncertainty in ranking and selection [8] because one fitted policy controls two distinct conditional distributions.

Value-aware model learning [9,10] and control-oriented fitting [11] already distinguish prediction from planning. Prior work also identifies pathology in UCT [12] and calibration problems in value-aware losses [13]. The root comparison here holds depth and continuation fixed. Our tree search and continuation interventions relax these assumptions separately.

Monte Carlo policy improvement [16,17] and nested search [19,20] supply precedents for the two continuation choices. In adversarial UCT, over-exploration can make subtrees harder to distinguish as effort increases [12]. Proposition 4 needs neither an adversary nor adaptive tree selection. It isolates the change in how a later decision is made, with a fixed environment and a closed-form sampling law.

== Scope of the evidence
Among the five additional MCCFR seeds, only 101 lost value with reference rollouts. All five lost value with aligned rollouts. The shared solver limits generalization.

#let seeds = (101, 102, 103, 104, 105)
#let seed-row(mode, label) = (label, ..seeds.map(n => f5(sensitivity.opponents.at("mccfr_" + str(n)).at(mode).delta)))
#text(size: 9.5pt)[#table(columns: (1fr, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
  [Continuation], ..seeds.map(n => str(n)), ..seed-row("reference", "Reference"), ..seed-row("aligned", "Aligned"))]
#note[*Table 18.* Cell 11, chips per hand from 768 to 12,288. Section 13.8 adds the component comparisons.]

The primary comparison averages regret over histories. The extended grid fixes the population model. The mixture bound applies to fixed planners with the mixture known to the evaluator.

The extended grid, contrasts and mixture endpoints followed inspection of development results. Only the 24-to-384 family contrast is primary in the draft protocol. Confirmation requires independent policies and public commitments.

== Conclusion
Two individually harmless substitutions can jointly make more search harmful. Visible rewards can identify a best response while leaving the remedy undetermined. In rank-only Leduc the deal allows recovery under coverage, yet sparse branches can be hard to estimate. The development results locate two recurring losses and one seed where a single substitution already reverses the budget effect.

#pagebreak()
#heading(numbering: none, level: 2)[References]
#set text(size: 10pt)
#set par(leading: .58em, spacing: .75em, justify: false)
[1] M. Lanctot et al. (2019). OpenSpiel: A Framework for Reinforcement Learning in Games. #link("https://arxiv.org/abs/1908.09453")[arXiv 1908.09453].

[2] M. Zinkevich et al. (2007). Regret Minimization in Games with Incomplete Information. NeurIPS.

[3] M. Lanctot et al. (2009). Monte Carlo Sampling for Regret Minimization in Extensive Games. NeurIPS.

[4] W. Hoeffding (1963). Probability Inequalities for Sums of Bounded Random Variables. JASA 58, 13–30.

[5] F. Southey et al. (2005). Bayes' Bluff: Opponent Modelling in Poker. UAI. #link("https://arxiv.org/abs/1207.1411")[arXiv 1207.1411].

[6] Z. Ge et al. (2024). #link("https://proceedings.mlr.press/v235/ge24b.html")[Safe and Robust Subgame Exploitation in Imperfect Information Games]. ICML.

[7] D. Milec, V. Kovařík and V. Lisý (2025). Adapting Beyond the Depth Limit: Counter Strategies in Large Imperfect Information Games. #link("https://arxiv.org/abs/2501.10464")[arXiv 2501.10464].

[8] D. Wu, Y. Wang and E. Zhou (2024). #link("https://doi.org/10.1287/opre.2022.2375")[Data-Driven Ranking and Selection Under Input Uncertainty]. Operations Research 72, 781–795.

[9] A.-M. Farahmand, A. Barreto and D. Nikovski (2017). #link("https://proceedings.mlr.press/v54/farahmand17a.html")[Value-Aware Loss Function for Model-based Reinforcement Learning]. AISTATS.

[10] C. Grimm et al. (2020). #link("https://proceedings.neurips.cc/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html")[The Value Equivalence Principle for Model-Based Reinforcement Learning]. NeurIPS.

[11] E. Nikishin et al. (2022). #link("https://doi.org/10.1609/aaai.v36i7.20758")[Control-Oriented Model-Based Reinforcement Learning with Implicit Differentiation]. AAAI.

[12] K. P. N. Nguyen and R. Ramanujan (2024). #link("https://doi.org/10.1609/icaps.v34i1.31501")[Lookahead Pathology in Monte-Carlo Tree Search]. ICAPS.

[13] C. A. Voelcker et al. (2025). #link("https://proceedings.mlr.press/v267/voelcker25a.html")[Calibrated Value-Aware Model Learning with Probabilistic Environment Models]. ICML.

[14] M. Dudík, J. Langford and L. Li (2011). #link("https://arxiv.org/abs/1103.4601")[Doubly Robust Policy Evaluation and Learning]. ICML.

[15] R. H. Berk (1966). #link("https://doi.org/10.1214/aoms/1177699597")[Limiting Behavior of Posterior Distributions when the Model is Incorrect]. Annals of Mathematical Statistics 37, 51–58.

[16] G. Tesauro and G. R. Galperin (1996). #link("https://proceedings.neurips.cc/paper_files/paper/1996/file/996009f2374006606f4c0b0fda878af1-Paper.pdf")[On-line Policy Improvement using Monte-Carlo Search]. NeurIPS.

[17] D. Bertsekas (2019). #link("https://arxiv.org/abs/1910.00120")[Multiagent Rollout Algorithms and Reinforcement Learning]. arXiv 1910.00120.

[18] J. Schulman et al. (2015). #link("https://proceedings.mlr.press/v37/schulman15.html")[Trust Region Policy Optimization]. ICML.

[19] T. Cazenave (2009). #link("https://ijcai.org/proceedings/2009/83")[Nested Monte-Carlo Search]. IJCAI.

[20] H. Baier and M. H. M. Winands (2012). #link("https://dke.maastrichtuniversity.nl/m.winands/documents/ecai2012.pdf")[Nested Monte-Carlo Tree Search for Online Planning in Large MDPs]. ECAI.

[21] S. M. A. Al Mamun, M. R. Ameen and A. Islam (2026). When Better Models Play Worse. #link("https://arxiv.org/abs/2612.08749v1")[arXiv 2612.08749v1].

[22] T.-A. D. Nguyen, G. Seo and X. Wang (2026). Scalable Opponent Strategy Estimation in Imperfect-Information Games. #link("https://arxiv.org/abs/2611.40619v1")[arXiv 2611.40619v1].

[23] J. Guo (2026). Safe Observation Capacity for Opponent Exploitation under Showdown Censoring. #link("https://arxiv.org/abs/2608.09954v2")[arXiv 2608.09954v2].

[24] H. Shteingart et al. (2020). Majority Voting and the Condorcet’s Jury Theorem. #link("https://arxiv.org/abs/2002.03153")[arXiv 2002.03153].
