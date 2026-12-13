#import "v5-data.typ": *
#let title = "When Opponent Model Errors Interact: Identifiability and Search Degradation in Imperfect-Information Games"
#set document(title: title)
#let ink = rgb("16394b")
#let teal = rgb("006b68")
#let red = rgb("ad4527")
#let colors = (teal, rgb("43689d"), rgb("90619b"), red)
#set page(paper: "a4", margin: (x: 24mm, top: 24mm, bottom: 22mm),
  header: [#text(size: 8pt, tracking: .65pt, fill: ink)[GAME AI   /   DEVELOPMENT STUDY   /   V5] #h(1fr) #text(size: 8pt)[14 December 2026]],
  footer: [#text(size: 8pt, fill: ink)[Working paper   ·   Independent evaluation pending] #h(1fr) #context counter(page).display()])
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set par(justify: true, leading: .63em, spacing: .88em)
#set heading(numbering: "1.1")
#show heading: it => block(above: 1.12em, below: .68em, sticky: true, text(fill: ink, it))
#show heading.where(level: 1): set text(size: 16pt)
#show heading.where(level: 2): set text(size: 13pt)
#set table(stroke: none, inset: (x: 5pt, y: 4.4pt), fill: (x,y) => if y == 0 { ink } else if calc.odd(y) { rgb("edf3f5") })
#show table.cell.where(y: 0): set text(fill: white, weight: "bold")
#let fmt(x, n: 5) = {
  let s = str(int(calc.round(calc.abs(x) * calc.pow(10,n))))
  s = "0" * calc.max(0,n + 1 - s.len()) + s
  (if x < 0 { "−" } else { "" }) + s.slice(0,-n) + "." + s.slice(-n)
}
#let f(x) = fmt(x)
#let f2(x) = fmt(x,n:2)
#let f4(x) = fmt(x,n:4)
#let pct(x) = f2(100*x) + "%"
#let plus(x) = (if x > 0 {"+"} else {""}) + f(x)
#let ci(a) = "[" + f(a.first()) + ", " + f(a.last()) + "]"
#let tab(n, size: 9.6pt, ..args) = text(size: size, table(columns: (1fr,) + (auto,)*(n - 1), align: (left,) + (right,)*(n - 1), ..args))
#let note(body) = block(above: .55em, below: .85em, text(size: 9.5pt, fill: ink, body))
#let result(body) = block(width: 100%, inset: 9pt, fill: rgb("eef6f5"), stroke: (left: 2pt + teal), body)
#let marker(name) = context metadata((name: name, page: here().page()))
#marker("1")
#block[#set par(justify: false, leading: .55em)
#text(size: 22pt, fill: ink, weight: "bold")[When Opponent Model Errors Interact:] \
#text(size: 17pt, fill: ink)[Identifiability and Search Degradation \
in Imperfect-Information Games]]
#block(inset: (y: 4pt))[
*Abstract.* A search agent may use one opponent model twice. It infers the hidden state from past actions and simulates the opponent’s next move. We construct a game in which either substitution alone preserves every rollout and choice distribution, while using both reverses the value of additional samples. In a second game the collection of visible experiments identifies the best move yet leaves the effects of the two repairs ambiguous. In Leduc poker, dealing without replacement permits recovery of covered behavior even without showdown labels. We quantify the statistical cost of that recovery. An exact analysis of finite sampling and repeated play locates losses at two recurring reraises across six public solver seeds. With finite histories, five candidate models agree on a budget increase that loses chips in every batch against one hand-written opponent. All empirical findings concern development opponents.]

= Introduction
Suppose a poker agent sees a bet and decides to raise. Is it overestimating the chance that the bettor holds a weak hand, or the chance that the bettor will fold to a raise? More simulations can make the agent more certain of either mistake. A third possibility is harder to diagnose. A small error in each prediction can put too much weight on precisely those hands for which the simulated reply is wrong.

We ask when that interaction can reverse the effect of search, and whether a player who observes only its own games can tell which component to repair. We make three contributions.

+ *A finite-sample reversal.* We give a sharp bound on the interaction in an action mean and exhibit a game attaining it. The direction of the budget effect changes only under joint substitution.
+ *Limits of attribution.* We construct four observationally identical worlds with different repair decisions. We then identify a passive observation channel in Leduc, derive its inverse, and bound estimation error under uneven visitation.
+ *A test in actual play.* We separate single-decision regret from whole-hand return, trace the effect of additional simulations through later decisions, and test a budget rule on fresh histories. The rule fails against a simple randomized comparison.

Al Mamun et al. @almamun2026when study model placement, Nguyen et al. @nguyen2026scalable establish convergence to observational equivalence, and Guo @guo2026safe gives indistinguishability and residual-space criteria. Our question is whether the *signs of two specific repair effects* can be recovered inside an observational equivalence class.

#pagebreak()
#marker("2")
= Problem Setup & Factorial Intervention Framework
Consider a finite two-player zero-sum game with perfect recall, known chance laws and a fixed opponent. At an information set $I$, let $b_0$ be the posterior over compatible hidden histories and $b_1$ the posterior computed from the fitted opponent’s past action probabilities. The player’s own sequence probability is constant across those histories and cancels in Bayes’ rule. Use positive support wherever we condition.

== Two uses of a model
For a fixed action and own continuation $rho$, let $r_j$ list expected returns across hidden histories under true ($j=0$) or fitted ($j=1$) future responses. The simulator mean is $Q_(i j)^rho (I,a)=b_i^top r_j$. We integrate over hidden histories before maximizing. Each cell defines an intervention at every decision. The two mixed cells can require access to the true opponent and serve as diagnostics.

#tab(3, [Posterior at root], [True future responses], [Fitted future responses],
  [True], [*00*  Matched], [*01*  Repair belief],
  [Fitted], [*10*  Repair responses], [*11*  Deploy fit])
#note[*Figure 1.* Starting in 11, a repair replaces one fitted component by truth. Starting in 00, the same mixed cell represents a single error in the other component.]

*Reference continuation (R).* Simulations return control to a fixed policy $rho$ after the root action. During actual play the agent replans at every decision. *Aligned continuation (A).* For each cell and budget $N$, compute recommendation distributions in reverse depth order. At later simulated decisions use the distribution already computed for that information set, cell and budget. This integrates the randomness of fresh inner searches. It changes the action values targeted by simulation. The outer sample count stays fixed and precomputation costs are separate.

== Integrating the sampling law
Flat Monte Carlo (MC) draws $n=N/k$ independent terminal returns per action for $k$ legal actions. Let $p_a (s)$ be the mass of sum $s$ from the $n$-fold convolution of the integer return law. Write $G_b (s)$ for the probability of a sum strictly below $s$. Uniform ties give the recommendation probability
$ P_N (a | I)=sum_s p_a (s) integral_0^1 product_(b != a) (G_b (s)+t p_b (s)) dif t. $
In the product expansion a tie with $j$ rivals has weight $integral_0^1 t^j dif t=1/(j+1)$. Thus convolution evaluates a specified random planner exactly in arithmetic. We use floating-point evaluation and check terminal probabilities independently. Adaptive searchers require separate simulation because their per-action counts depend on past returns.

== What does a budget change measure?
For reference play let $Q=Q_(00)^rho$ and normalize the reach of each information set within its seat to obtain $w_s (I)$. With equal seats the reference simple regret in chips per decision is
$ R_(i j) (N) = 1/2 sum_s sum_(I in s) w_s (I) (max_a Q(I,a)-sum_a P_(i j,N) (a|I) Q(I,a)). $
For the primary window set $D_(i j)=R_(i j) (384)-R_(i j) (24)$ and $H=D_(11)-D_(00)$. Positive $H$ indicates attenuation of a gain under truth. Average deterioration under the fit requires $D_(11)>0$. For whole-hand expected return $V$ against the real opponent we use $Delta V=V("high")-V("low")$. Here a *negative* sign indicates harm.

#pagebreak()
#marker("3")
= Theory: Error Interaction, Non-Identifiability, and Finite-Sample Limits
== Two harmless substitutions can reverse the budget effect
Fix a root and continuation. Write $delta b=b_1-b_0$ and $delta r=r_1-r_0$ for changes in belief and conditional action return. The error in the model’s estimate separates into two first-order terms and an interaction,
$ Q_(11)-Q_(00)=(delta b)^top r_0 + b_0^top delta r + (delta b)^top delta r. $
The first two terms can vanish even when the third changes the preferred action. More strongly, a planner can fail to detect either single substitution from its entire vector of sample returns.

#result[*Theorem 1 (interaction and strict reversal).* For fixed continuation,
$ abs(Q_(11)-Q_(10)-Q_(01)+Q_(00)) &= abs((delta b)^top delta r) \
 &<= "TV"(b_0,b_1) "span"(delta r) <= 2 "TV"(b_0,b_1) norm(delta r)_infinity. $
Both inequalities can be tight in one game. With a single fixed simulator, cells 00, 10 and 01 can have identical return and recommendation laws at every count. Whenever $ceil(n_1/2)<ceil(n_2/2)$, true expected payoff strictly increases in those three cells and strictly decreases in 11 under independent Flat MC with fair ties.]

The witness has a public signal and two hidden independent signs. At either signal the player may Stop for one half or Play for the indicator of an observed opponent move. A belief error changes the weight on the second sign. A response error changes the payoff predicted for the same sign. Individually each change integrates to zero. Together they shift the Play mean from above Stop to below it.

#let example = theory.p6.play_by_odd_samples
#tab(5, [Play probability], [1 draw], [3 draws], [7 draws], [15 draws],
  ..(("00, 10, 01", "27/50"), ("11", "23/50")).map(((label,q)) => (label, ..("1","3","7","15").map(n => f4(example.at(q).at(n))))).flatten())
#note[*Table 1.* Independent samples per action. At the parameters in Appendix A the simulated win probabilities are 0.54 and 0.46 respectively. Execution always faces a win probability of 0.54.]

The true return increases with the probability of Play. The table’s two rows therefore have opposite slopes even though the search procedure is identical. The proof uses a majority calculation, including the equality between each even count and the preceding odd count. In a game with multivalued payoffs a match of means alone need not imply the first row’s distributional equality.

The bound controls a single *mean* under a common continuation. Both the argmax over noisy estimates and changes in the distribution of visited states intervene before a payoff is realized. In particular, a four-cell contrast in closed-loop return can include changes in the agent’s own later actions. We keep these three objects separate throughout.

#pagebreak()
== Knowing the right action can leave the repair unidentified
Assume the learner knows the rules, the observation partition and the simulator. It can experiment adaptively across hands, observe its own actions, all public opponent actions and rewards, and simulate from the common model. Define success of a single repair as restoring a positive return slope when the budget increases as in Theorem 1. This asks a different question from whether a repair increases return at one budget.

#result[*Theorem 2 (observational equivalence of repair signs).* In one game with four possible fixed opponents, draw $z=(x,y)$ independently afresh each hand from two fair signs. There is no showdown or terminal revelation of $z$. Every adaptive policy has the same transcript law in all four worlds. The collection of visible experiments identifies both true action values and the unique optimal move at either signal. Under a uniform prior on worlds, exact joint accuracy for the two mixed-cell signs is 25%, and marginal accuracy for either sign is exactly 50%. Even choosing just one module to repair restores a positive slope with probability exactly 50%.]

Set $u=(x,y,x y)$ and let the opponent send $s in {+1,-1}$ with probability $(1+s beta^top u)/2$. After Play the observable success probability is $1/2+s gamma^top u$. Stop pays one half. Use the same $hat(beta)=(.15,.15,.15)$ and $hat(gamma)=-hat(beta)$ in all worlds. Orthogonality gives $Q_(i j)=1/2+beta_i^top gamma_j$ for either signal, where subscript one selects a fitted coefficient.

#let worlds = (("A","−1, −1, 1","0, 0, 1","Either"),("B","1, 1, −1","1, 0, 0","Response"),("C","−1, −1, 1","−1, 0, 0","Belief"),("D","1, 1, −1","0, 0, −1","Neither"))
#tab(6, [World], [$5 beta$], [$5 gamma$], [$Q_(10)$], [$Q_(01)$], [Effective repair],
  ..worlds.map(((w,b,g,repair)) => {
    let q = theory.p7.cells.at(w).at("1")
    (w,b,g,q.at("10"),q.at("01"),repair)
  }).flatten())
#note[*Table 2.* At both signals the true Play mean is 0.54 and the fitted mean is 0.4325. Repairing the response leaves the fitted belief in 10. In D both single repairs fail.]

The learner can estimate the real value of Play by trying it at both signals. For a fixed policy, the chance of observing any given visible outcome depends only on the frequency of Play and its true mean. Thus even a player who knows the best action cannot use its transcript to distinguish rows of Table 2. A choice between the two repairs still matters when only one component can be replaced. Changing the signal process would also change how the responses are weighted.

This impossibility depends on the observation protocol. Revealing the hidden signs at termination, reusing a persistent type across hands, or granting an oracle that evaluates the mixed cells would change the experiment. The next result asks exactly which observed frequencies distinguish opponent plans under a specified protocol.

#pagebreak()
== When passive logs recover hidden behavior
Let $y$ list opponent sequence realization weights in a finite perfect-recall game. Each visible terminal outcome or prefix has probability linear in $y$ once chance and the collection policy are fixed. Stack those linear maps over allowed loggers in $M$. In particular, all possible active experiments in Theorem 2 leave the four opponents in a common observation fiber.

#result[*Theorem 3 (global identification).* Delete structurally zero coordinates of $Y={y>=0: E y=e}$. A target is identified globally over $Y$ exactly when it is constant on each nonempty fiber $Y ∩ {y:M y=m}$. For a linear target $C y$ this is equivalent to
$ ker [E;M] subset.eq ker C, quad "rank"[E;M;C] = "rank"[E;M], $
where brackets stack rows. At a given boundary point $y_0$ only feasible differences $d$ with $y_0+d in Y$ and $M d=0$ count.]

This is the residual-space argument of Guo (App. A.5, Prop. 4) applied to realization plans. For a nonlinear target such as a hybrid recommendation, a change along a payoff-null direction needs its own demonstration. Table 2 supplies one. Full rank of the stacked flow and observation rows suffices for the plan and for behavior at positive parent reach.

*Leduc corollary.* Deal without replacement from two copies each of J, Q and K. Assume rank-based policies and independent hands against a stationary opponent. Record the seat, own rank, betting sequence and any board card. Mask the opponent card *and payoff on every hand*. A single passive logger with known positive sequence probabilities for all own ranks identifies covered opponent action rows with positive parent reach.

Fix an opponent decision prefix and action $a$. Conditional on own rank $i$, divide the probability of that prefix and action by the logger’s own realization factor. Stack these probabilities as $v_a$. For opponent rank $j$ let $w_j$ be its upstream sequence reach and $p_(j a)$ the next-action probability. With chance block $K$ we obtain
$ v_a=K "diag"(w) p_a, quad sum_a v_a=K w. $
Before the board $K=(2 bold(1) bold(1)^top-I)/5$. After board $c$, its entries are $(2-[i=j])(2-[i=c]-[j=c])/20$. Both matrices are invertible. Invert the joint flows in the population and divide by the recovered parent sums. No assumption of uniform private cards after betting is needed.

Filtering for folded hands could discard terminal calls and bias these frequencies. We retain every ending. On public MCCFR seed 1, independent enumeration recovered all #local.infos.len() rows across both seats with maximum error below $6.54 times 10^(-15)$. This check uses population probabilities. The small counts in an observed log lead to a separate estimation question.

#pagebreak()
== How much information survives at finite reach?
For a binary opponent move write $theta$ for its probabilities across private types. With type-mixture matrix $A$ and observed row $i$, success has probability $(A theta)_i$. Even a full-rank mixture can leave some directions difficult to estimate. A rare row matters most when the inverse matrix amplifies its sampling noise.

#result[*Theorem 4 (local covariance and minimax error).* Let $A$ be known, invertible and row-stochastic. Either fix positive integer row counts $n_i=T pi_i$, or draw rows independently on each trial with known probabilities $pi_i>0$ and a null event of probability $1-sum_i pi_i>=0$. The observed design is parameter-independent. Outcomes given the rows are independent Bernoulli draws. Null trials are uninformative. Put $D="diag"(pi)$, $B=A^(-1)D^(-1/2)$ and $L=norm(B)_2$. At $theta_0=bold(1)/2$, locally unbiased estimators satisfy
$ "Cov"_0 (hat(theta)) ⪰ (B B^top)/(4T). $
For arbitrary estimators, including biased ones,
$ inf_(hat(theta)) sup_(theta in [1/4,3/4]^k) EE_theta norm(hat(theta)-theta)_2^2 >= 1/256 min(1,L^2/T). $]

*Proof of the risk bound.* Choose a unit left singular vector $u$ of $B$ for $L$. Then $norm(D^(1/2) A u)_2=1/L$. Take $theta_±=theta_0 ± h u$ with $h=min(1/4,L/(8 sqrt(T)))$. Explicitly, $x_i=h(A u)_i$ and $abs(x_i)<=1/4$. The two means differ by $2x_i$. For each observed row,
$ "KL"("Ber"(1/2+x_i) parallel "Ber"(1/2-x_i)) <= chi^2 = (2x_i)^2/(1/4-x_i^2) <= 64/3 x_i^2. $
Summing with fixed or expected counts bounds total divergence by $64T h^2/(3L^2)<=1/3$. Pinsker’s inequality gives total variation below one half. A nearest-point test must err at least one quarter of the time on average, incurring squared error at least $h^2$ on each error. Appendix A gives the covariance proof, attainability and scope of the rate.

*Oracle reduction for the second round.* At a reached prefix the actual channel is $A="diag"(K w)^(-1) K "diag"(w)$. Row probabilities include seat, rank, logger actions and $(K w)_i$. Fix any feasible positive $w$ at a last binary fold/call decision with masked labels and payoffs. Giving the true upstream $w$ to the estimator for free can only reduce minimax risk. The remaining observations supply no further information on this action. The oracle lower bound therefore applies when $w$ is unknown. Downstream observations or revealed cards can add information at other decisions.

#let noise = theory.noise.designs.first()
At $T=#noise.T$ with counts (8, 64, 64), the center variance in the worst direction is #f(noise.variance), against #f(noise.empirical) across #theory.noise.trials simulated repetitions. This motivates shrinkage. A covariance bound on unbiased estimates alone cannot predict a regularized planner’s chip loss.

#pagebreak()
#marker("4")
= Empirical Mechanism in Leduc Poker
== Small budgets attenuate improvement on the development panel
We use two-player rank-isomorphic Leduc in OpenSpiel @openspiel2019. The reference averages 1,000 iterations of counterfactual regret minimization (CFR) @cfr2007 with 5% legal-uniform smoothing. The library contains uniform, call-biased, raise-biased and reference play. Bias adds 0.70 to a legal preferred action on top of a 0.30 uniform component, reverting to uniform when unavailable.

We weight three families equally. The two CFR temperature variants split one share. A smoothed external-sampling MCCFR @mccfr2009 average after 10,000 iterations (seed 1) and a hand-written policy each receive another share. We report the fold stress case and two matched controls separately. Each opponent provides #run.batches independent batches of #run.hands_per_batch reference hands alternating seats. MAP selects the most likely library model under equal prior weights. We sum over hidden cards on folds and use revealed ranks at showdown. The choice stays fixed within a batch.

#tab(5, [Cell], [24], [96], [384], [Change],
  ..cells.map(c => (c, ..("24","96","384").map(n => f(scores.at("R"+c+"_"+n))), plus(scores.at("D"+c)))).flatten())
#note[*Table 3.* Exact finite-sampling regret in chips per reference decision, averaged over the observed histories. Every cell improved. The fitted gain was smaller by #f(scores.H), with a fixed-panel Hoeffding interval of #ci(panel.H_hoeffding_95).]

#let effects(name,r) = (name, ..("D11","belief","response","interaction","H").map(k => f4(r.at(k))))
#tab(6, [Opponent], [$D_(11)$], [Belief], [Response], [Interaction], [$H$],
  ..names.enumerate().map(((i,n)) => effects(labels.at(i),run.opponents.at(n).scores)).flatten(),
  ..effects([*Family mean*],scores))
#note[*Table 4.* Belief and response subtract $D_(00)$ from $D_(10)$ and $D_(01)$ respectively. Interaction is the remainder of $H$. Only the first four opponents enter the family mean.]

Leaving out the hand-written opponent reduces $H$ to #f(panel.leave_one_family_out.handwritten.H). The fold stress case changes its sign. Both that opponent and its uniform fit ignore rank, leaving the posterior unchanged. The response term accounts for the gap. Despite its steeper decline, fitted regret at 384 remains higher than under truth.

#let fit-local = evidence.local_effects.panel.at("11")
An average improvement also hides local harm. Taking signs before averaging over models and information sets, fitted regret increases on #pct(fit-local.harm_mass) of reference reach. Gross losses of #f(fit-local.gross_harm) are offset by gains of #f(fit-local.gross_benefit) chips per decision.

#pagebreak()
== A likelihood winner that plays poorly with more search
To separate uncertainty about the fit from search noise, we fix the population likelihood winner for the hand-written opponent. Uniform has the smallest visible-hand KL divergence and the largest greedy regret in the original library. Adding the row-wise average of the four models narrows the KL gap without changing the population winner.

#let models = ("uniform","call_biased","raise_biased","self_ref","slack_mix")
#let model-labels = ("Uniform","Call-biased","Raise-biased","Reference","Row mixture")
#tab(6,[Simulator],[KL (nats)],[$R(24)$],[$R(96)$],[$R(384)$],[$R(infinity)$],
  ..models.enumerate().map(((i,m)) => (model-labels.at(i), f4(hand.visible_KL_nats_per_hand.at(m)),
    ..("24","96","384").map(n => f4(hand.finite_regret.at(m).at(n))), f4(hand.greedy_regret.at(m)))).flatten())
#note[*Table 5.* KL per visible hand under reference collection and simple regret per decision. The row mixture is an extra candidate. The greedy column uses the model’s exact maximizer.]

The distinction matters even with arbitrarily many fitting hands. By Lemma B.1, the posterior concentrates on uniform under repeated reference collection. The planner then samples from the wrong payoff distribution with increasing precision. A finite search can still choose an action that the fitted model ranks lower and the true opponent rewards more.

#let budget-row(n) = {
  let r = curve.at(str(n))
  (str(n), f(r.root_regret), f(r.gain_vs_greedy), f(r.loss_vs_greedy), f(r.closed_loop_chips))
}
#tab(5,[Root samples],[Regret],[Gain vs greedy],[Loss vs greedy],[Chips/hand], ..search.budgets.map(budget-row).flatten())
#note[*Table 6.* Flat MC under joint substitution. Gains and losses split deviations from the uniform model’s greedy action by their true sign at each root. The return column integrates repeated planning over the entire hand.]

The best sampled regret on this grid occurs at 768. At larger budgets beneficial deviations become rarer. The difference between gross gains and gross losses shrinks, raising regret even as simulation error decreases. Lemmas B.2–B.3 quantify this difference and its persistence in mixtures drawn once per hand.

The comparison from 768 to 12,288 was selected after examining this curve. We fixed it before testing the next two planners. The smaller 24 to 384 comparison remains the sole window for the prospective primary analysis.

#pagebreak()
== Does the reversal survive adaptive search?
Root-UCB1 allocates samples at the root and uses the reference afterward. Information-set UCT also learns at later player nodes, expanding at most one new player information set per rollout before reverting to the reference. Both sample a fresh hidden history each time, scale payoffs to the unit interval, use an exploration bonus $0.5 sqrt(ln(t)/n_a)$ and recommend the largest sample mean with a random tie order.

#let plot(alg,key,title,cap) = block(width: 210pt,height: 111pt)[
  #let xx(i) = (22 + 18.5*calc.log(search.budgets.at(i)/24,base:2))*1pt
  #let yy(x) = (89 - 69*x/cap)*1pt
  #place(top+left,dx:22pt,text(size:9pt,weight:"bold",fill:ink,title))
  #for v in (0,cap/2,cap) {
    place(top+left,line(start:(xx(0),yy(v)),end:(xx(7),yy(v)),stroke:.45pt+rgb("bfcfd8")))
    place(top+left,dy:yy(v)-4pt,text(size:7.5pt,str(v)))
  }
  #for i in (0,1,2,3,5,7) { place(top+left,dx:xx(i)-6pt,dy:94pt,text(size:7.5pt,str(search.budgets.at(i)))) }
  #for (j,c) in cells.enumerate() {
    let v = search.results.at(alg).at(c).metrics.at(key).means
    for i in range(7) { place(top+left,line(start:(xx(i),yy(v.at(i))),end:(xx(i+1),yy(v.at(i+1))),stroke:1.25pt+colors.at(j))) }
    for i in range(8) { place(top+left,dx:xx(i)-1.55pt,dy:yy(v.at(i))-1.55pt,circle(radius:1.55pt,fill:colors.at(j))) }
  }
]
#align(center,grid(columns:2,gutter:6pt,
  plot("root","regret","Root-UCB1   /   regret per decision",.5),plot("tree","regret","UCT   /   regret per decision",.5),
  plot("root","chips","Root-UCB1   /   chips per hand",1.2),plot("tree","chips","UCT   /   chips per hand",1.2)))
#align(center)[#for (i,v) in ("00   True", "10   Fitted belief", "01   Fitted response", "11   Both fitted").enumerate() {
  text(size:9pt,weight:"bold",fill:colors.at(i),v)
  if i < 3 { h(15pt) }
}]
#note[*Figure 2.* Hand-written opponent. The horizontal axis gives root samples on a log scale. Each point averages #search.repeats searches per information set. The eight budgets share a search prefix.]

#let metric(alg,k) = search.results.at(alg).at("11").metrics.at(k)
#let changes(alg) = cells.map(c => plus(search.results.at(alg).at(c).metrics.chips.delta))
#let flat-d = curve.at("12288").root_regret - curve.at("768").root_regret
#tab(6,[Planner],[ΔV 00],[ΔV 10],[ΔV 01],[ΔV 11],[ΔR 11],
  [Flat MC], ..cells.map(c => plus(crossed.opponents.dev_handcrafted_v1.cells.at(c).reference.delta)),plus(flat-d),
  [Root-UCB1], ..changes("root"),plus(metric("root","regret").delta),
  [UCT], ..changes("tree"),plus(metric("tree","regret").delta))
#note[*Table 7.* Changes from 768 to 12,288. We integrate terminal paths for each sampled policy. The independent row draws have the expectation of fresh search because each row occurs at most once per hand.]

All three lose chips only in 11. Paired Bonferroni-adjusted intervals for fitted return are #ci(metric("root","chips").interval) for Root-UCB1 and #ci(metric("tree","chips").interval) for UCT. The corresponding regret intervals are #ci(metric("root","regret").interval) and #ci(metric("tree","regret").interval). The latter spans zero. Approximate 95% joint coverage concerns search noise in these four contrasts only.

#pagebreak()
== Separating a wrong opponent from a wrong continuation
Even a correct simulator can lose chips as its budget increases. Against uniform play, let $l,h$ denote low- and high-budget execution laws and $d_x (I)$ unnormalized reach under $x$. With equal seat averaging understood, define
$ F(x,y)=sum_I d_x (I) sum_a (h(a|I)-l(a|I)) Q_y (I,a). $
Replacing decisions in chronological order gives $Delta V=F(h,l)$. Each replacement has the high prefix and low suffix. Perfect recall makes the player’s prefix factor common within the information set. Insert $F(rho,rho)$ and $F(h,rho)$ to distinguish the initial gain, changed reach, and the effect of actually continuing with $l$.

#let original = evidence.replanning.scores.reference
#let aligned = evidence.replanning.scores.aligned
#let parts(name,r) = (name, ..("reference_gain","reach_shift","continuation_shift","sum").map(k => plus(r.decomposition.at(k))))
#tab(5,[Simulation],[Reference],[Reach shift],[Suffix shift],[ΔV],..parts("Reference",original),..parts("Aligned",aligned))
#note[*Table 8.* Uniform opponent and uniform simulator, Flat MC. Each entry is in chips per hand. The reference term uses raw reach. Regret in Table 3 normalizes within seats.]

Here the suffix shift alone outweighs the gain under reference play. Recomputing future actions to agree with execution reverses the decline. Alignment also improves the budget slope’s sign in the matched raise control. The effect changes with a misspecified opponent.

#let cross-row(label,r,mode) = (label, ..cells.map(c => plus(r.cells.at(c).at(mode).delta)))
#tab(5,[Opponent and suffix], ..cells,
  ..names.slice(0,4).enumerate().map(((i,n)) => {
    let r = crossed.opponents.at(n)
    (..cross-row(labels.at(i)+"   R",r,"reference"), ..cross-row(labels.at(i)+"   A",r,"aligned"))
  }).flatten(), ..cross-row("Family mean   R",crossed.panel,"reference"), ..cross-row("Family mean   A",crossed.panel,"aligned"))
#note[*Table 9.* High minus low return with reference (R) or aligned (A) simulation. Each fit is the modal rehearsal MAP. Both endpoints use the same opponent model.]

#let mc = crossed.opponents.dev_mccfr_1
For MCCFR 1, the change in budget effect from alignment is #plus(mc.G.at("11")) in 11. Its matched, belief, response and interaction contributions are #plus(mc.matched), #plus(mc.belief), #plus(mc.response) and #plus(mc.interaction). The last two terms are positive for the hand-written opponent. These policy comparisons share only the sign pattern with Theorem 1. Its distributional equalities would require a separate test.

#pagebreak()
== Where the losses occur across six public MCCFR seeds
We repeat the factorial intervention with a common fitted reference model. Each seed supplies a different true evaluation policy from the same solver family. For the aligned 11 comparison we charge each action its signed contribution
$ c(I,a)=1/2 d_h (I) (h(a|I)-l(a|I)) (Q_l (I,a)-max_b Q_l (I,b)). $
Centering fixes an action-level convention and leaves the sum at $I$ unchanged. Summing over all decisions gives the exact return change. We first aggregate actions at a decision, then sum the negative parts in magnitude to obtain gross loss. Positive contributions are retained separately.

#tab(8,size:8.8pt,[Seed],[A00],[A10],[A01],[A11],[Loss],[Gain],[Held],
  ..seeds.map(s => {
    let row = loc.rows.at(s)
    (s,..cells.map(c => f4(local.seeds.at(s).cells.at(c).aligned.delta)), f4(row.gross_loss),f4(row.gross_gain),pct(row.held_coverage))
  }).flatten())
#note[*Table 10.* Effects in chips per hand. Held is the share of gross loss covered by the ten lowest mean contributions on the other five seeds. Seed 101 already deteriorates in 01.]

#let contribution(s,i) = {
  let a = local.seeds.at(s).cells.at("11").aligned.forward
  local.pairs.enumerate().filter(p => p.last().first() == i).map(p => a.at(p.first())).sum()
}
#let stripe(s) = {
  let r = loc.rows.at(s)
  let x = -contribution(s,1)/r.gross_loss
  let y = -contribution(s,19)/r.gross_loss
  assert(x > 0 and y > 0 and x + y <= 1)
  (text(size:9pt,s), stack(dir:ltr, ..(x,y,1 - x - y).enumerate().map(((i,v)) => rect(width:v*340pt,height:8pt,fill:(teal,red,rgb("dbe5ea")).at(i)))), text(size:9pt,pct(x + y)))
}
#align(center,grid(columns:(24pt,340pt,45pt),gutter:5pt,align:(right,left,right),..seeds.map(stripe).flatten()))
#note[*Figure 3.* Gross loss at #text(fill:teal)[*I1*], #text(fill:red)[*I19*] and all other decisions (grey). Right labels give the combined share of the two recurring decisions.]

Median held coverage reaches #pct(loc.median_held_coverage). Only I1 and I19 occur in all six top tens, short of the planned minimum of five. Reversing the order uses $d_l,Q_h$ and yields #pct(local.concentration.aligned_reverse.info.median_held_coverage) with the same intersection. At the action level the common entries are the reraises at these two decisions. Both are worse than folding under the low continuation against every seed.

These results describe recurring locations within one solver family. Leaving out a seed tests the portability of a ranking across those policies. It supplies no independent opponent family and cannot establish how often a new agent will make the same mistake.

#pagebreak()
== Visitation and the difficulty of estimating a response
The two common decisions occur on a single betting line. Player zero holds J, checks, and faces a bet (I1). After a reraise and call, the public card is Q. The player checks and faces another bet (I19). At both decisions, sampling more often favors reraising. The first decision also changes how often the player reaches the second.

#let site(i,k) = {
  let rows = local.seeds.values().map(r => r.cells.at("11").aligned)
  let q = avg(rows.map(r => r.low.q.at(k) - r.low.q.at(k - 2)))
  let visits = ("low","high").map(m => f(avg(rows.map(r => r.at(m).reach.at(i)))))
  ("I"+str(i), ..("low","high").map(m => f4(rows.first().at(m).p.at(k))), ..visits, f(q), f(avg(seeds.map(s => contribution(s,i)))))
}
#tab(7,[Set],[Raise L],[Raise H],[Reach L],[Reach H],[Q gap],[Net],..site(1,4),..site(19,49))
#note[*Table 11.* Execution reach is conditional on the seat. Q gap subtracts folding from reraising under the low continuation. Net includes every action and the half weight for the seat.]

To ask how well a passive logger might estimate the relevant response, we examine the public prefix immediately before the opponent’s latest move. A reference logger alternates seats for #raw.hands hands. We compute expected own-rank counts $n_i$ and the actual posterior matrix $A$ using the known opponent. Our diagnostic $1/sigma_"min"("diag"(sqrt(n))A)$ equals $L/sqrt(T)$ in Theorem 4. The fixed simulator in this analysis never fits these hypothetical logs.

#let profile(i) = {
  let ds = local.seeds.values().map(r => r.diagnostics.at(i))
  ("I"+str(i), ..range(3).map(j => fmt(avg(ds.map(d => d.counts.at(j))),n:3)), ..("kappa","noise","logger_count").map(k => fmt(avg(ds.map(d => d.at(k))),n:3)))
}
#tab(7,[Set],[J],[Q],[K],[Condition],[Weighted inverse],[Visits],..profile(1),..profile(19))
#note[*Table 12.* Average expected prefix counts by own rank, spectral condition number, weighted inverse norm and expected logger visits to the player’s decision. The last column concerns a later event than the first three columns.]

I19 has little data and a large penalty per mistaken raise. I1 has many more visits and a better conditioned channel. Its smaller per-action penalty accumulates into a larger net loss. Among the #worst.len() top-ten entries with a previous opponent decision, median high-budget reach is #f(med(worst.map(r => r.first()))) versus #f(med(diagnostics.map(r => r.first()))) across #diagnostics.len() comparable entries. Median weighted inverse norm is *lower*, #f2(med(worst.map(r => r.at(1)))) versus #f2(med(diagnostics.map(r => r.at(1)))).

Theorem 4 measures estimation difficulty. The contribution identity also depends on the change in choice probabilities, visitation and the payoff gap. A rule based on ill-conditioning alone can overlook expensive mistakes near the start of play. We therefore tested a rule that estimates all three decision quantities from the available history.

#pagebreak()
#marker("5")
= Why Adaptive Budgeting Fails Under Finite History
Can a player choose where to spend simulations before it knows the true opponent? We fit a regularized model from #raw.hands visible hands, alternating the roles of two folds for prior selection and estimation. Starting at 768 samples everywhere, the rule upgrades one decision at a time to 12,288. It recomputes reach and future values, requiring a positive predicted gain and an expected whole-hand cost within 12,288 under all five candidates. The candidates are the two priors, two fits and their mean fit. Appendix C gives the algorithm and ablations.

The seven development opponents and five sensitivity seeds contribute #raw.batches fresh batches each, or 393,216 fitting hands in total. We keep the original family weights and report the additional seeds separately. All methods use the same histories within a comparison.

#let allocation-row(label,v) = (label,f(v.first()),f2(v.at(1)),f(v.at(2)))
#tab(4,[Allocation with the same fit],[Chips/hand],[Samples/hand],[Root regret],
  ..allocation-row("Adaptive",means.adaptive), ..allocation-row("Fixed 1,536",means.at("1536")),
  ..allocation-row("Random endpoints",trial.random.metrics), ..allocation-row("Best constant mixture",trial.constant.metrics),
  ..allocation-row("Best with round schedules",trial.round.metrics))
#note[*Table 13.* The random baseline chooses the high table with probability #f(trial.random.rate) before play, matched retrospectively to actual mean simulations. Both optimized mixtures use true panel averages. The fixed 1,536 rule needs neither quantity.]

*The allocation loses value.* Relative to random endpoints the change is #f(trial.random.delta) chips per hand, with a paired 95% bootstrap interval of #ci(trial.random.percentile95). Fixed 1,536 also wins more while spending fewer samples. Including fitting, planning and selection, adaptive precomputation costs #fmt(dev.main_cpu_per_fit,n:3) CPU seconds per batch versus #fmt(dev.constant_cpu_per_fit.at("1536"),n:3) for fixed 1,536. Actual expected cost exceeds the predicted cap in #dev.over_cap/#dev.total development batches and #sens.over_cap/#sens.total sensitivity batches.

*Agreement can be misleading.* Against the hand-written opponent the mean of the within-batch minimum predicted gain over the all-low table is #plus(replay.min_candidate_gain). Every candidate predicts an improvement in every batch. All #replay.negative_batches/#raw.batches batches lose, averaging #f(loss.delta) #ci(loss.percentile95). Both folds always choose uniform as prior, so candidate agreement includes duplicate opinions. Replaying upgrades in order gives #plus(replay.round_one.at(3)) in round one and #plus(replay.round_two.at(3)) in round two. Four decisions (#four.map(str).join("/")) account for #pct(share) of gross losses. Each involves reraising with J against a Q board or Q against a J board after two first-round checks.

*Estimation and allocation differ.* Across the seven opponents, only #f2(dev.covered_of_96) of 96 public prefixes per fold on average cover all three rows. This illustrates the gap between Theorems 3 and 4. On the main panel, local shrinkage minus fixed $kappa=20$ gives #plus(trial.paired.at("adaptive-fixed").delta) chips per hand. Removing showdown labels costs #f(trial.paired.at("adaptive-masked").delta). At fixed high budget the regularized fit gains #plus(trial.paired.at("12288-map_12288").delta) over library MAP, but reference regret falls #pct(reduction), below the 10% development threshold. We discontinue this allocation rule.

#pagebreak()
#marker("6")
= Related Work, Limitations, and Conclusion
== What is identified by earlier results?
*Placement and effort.* Al Mamun, Ameen and Islam @almamun2026when (pp. 4–5, E2, Fig. 4) cross an own-action prior with tree placement under time limits. Our first switch changes the posterior over hidden histories. Fixed sample counts remove latency, and Theorem 1 equates three complete sampling laws. Nguyen and Ramanujan @nguyen2024lookahead give a direct precedent for lookahead pathology. The present construction isolates two uses of the same opponent model.

*Equivalence and estimation.* Nguyen, Seo and Wang @nguyen2026scalable (Eq. 7, Thm. 2, Cor. 1) relate realization weights to observation probabilities, establish convergence under coverage and likelihood conditions, and control response regret when utility is observed. Theorem 2 leaves the optimal action identified even with exact observational equivalence. The remaining ambiguity concerns the signs of counterfactual repairs. Guo @guo2026safe (Prop. 1 and App. A.5, Props. 4–6) gives all-policy indistinguishability and linear residual criteria. We use these ideas directly. Our specific results are the four different repair labels and the explicit passive Leduc blocks with all showdown labels masked. Guo’s reveal probes and adaptive testing bounds (Thms. 3, 6) address a different observation design.

*Which component is modeled?* Ge et al. @ge2024safe (Thms. 4.3–4.6) use estimates of entry reach in OX-Search while protecting against optimal replies inside the subgame. Milec, Kovařík and Lisý @milec2025adapting (Prop. 5) incorporate a given opponent beyond a depth limit to compute a restricted Nash response under a portfolio condition. We assess the finite sampling law when errors can enter at both points. We provide no exploitability guarantee.

*Which part of the game is unknown?* Holeček and Lisý @nashdreamer2026 (pp. 3–4, Thms. 1–2) analyze how decentralized modeling can confound environment dynamics with an opponent policy. Aguilar Martín @aguilarmartin2026coverage (Props. 1–3, Thms. 1–2) studies validation coverage of play-critical rules. In particular, Prop. 5 on p. 33 observes that full-state transition tuples omit the observation mask. Observation-to-observation records could constrain that mask. In Theorem 2 the game rules and information partition are already known. Even complete adaptive observation–action transcripts, including observed rewards, leave the hybrid signs unidentified.

*From prediction to choice.* Poker likelihood models @southey2005bayes and misspecified posterior concentration @berk1966limiting explain the role of the logger. Adaptive selection can itself introduce bias @russo2016controlling. We reuse inspected policies across diagnostic experiments, keep the budget window explicit and distinguish a conditional sampling interval from evidence about unseen opponents.

#pagebreak()
== Limits of the evidence
Theorem 1 is an existence result. Leduc exhibits the sign reversal but has multivalued returns and changing visitation. We did not establish equality of the two single-error return laws there. Theorem 2 concerns a different game from the Leduc recovery result. The latter depends on without-replacement dealing, coverage and known collection probabilities. Its local risk bound concerns a masked binary decision. It does not imply that any particular regularizer must fail.

The samples used to choose a model, the simulated trajectories used to select an action and the opponents in a panel are different sources of variation. The intervals in this study quantify the specified history or search randomness. Solver seeds share training code, and the hand-written diagnostic was selected after a pilot. We have no population sample of games or policies. In a secondary Liar’s Dice experiment the fitted small-budget gap changed sign across opponents. All matched continuation checks in that game gained value with more search. Its independent dice and reveal convention alter the observation channel (Appendix D).

The protocol in `PREREG.md` remains a draft. Its sole prospective primary comparison is family-weighted $H$ for 24 to 384 Flat MC samples. Independent authorship, public commitments and an independent evaluation are pending. Neither the large-budget comparisons nor the budget rule enter that test.

== Conclusion
A player can know which action wins while remaining unable to diagnose which simulator component to repair. When the dealing process supplies enough independent observations, the statistical question becomes how frequently those observations occur. The largest chip losses can still arise at common decisions. In this study a better fitted model improved fixed-budget play, yet using its predictions to allocate extra search reduced returns. The practical distinction is between estimating an opponent accurately and predicting the value of changing a decision under the policy that will actually play the rest of the hand.

#block(above:1.6em)[
  #text(size:12pt,weight:"bold",fill:ink)[Guide to the appendices]
  #v(.45em)
  #for (letter,desc) in (("A","Proofs, matrix calculations and sampling assumptions"),("B","Supporting identities and illustrative constructions"),("C","Selection trials, budget comparisons and complete ablations"),("D","Transfer, history sensitivity and matched controls"),("E","Evidence digests, verification and independent protocol")) {
    block(above:.35em,below:.35em)[#text(fill:teal,weight:"bold")[#letter] #h(1em) #desc #h(1fr) #context counter(page).at(label("app-"+letter)).first()]
  }
]

#pagebreak()
#marker("References")
#heading(numbering:none,outlined:false)[References]
#note[Preprint versions used for the theorem comparisons (arXiv) are Al Mamun et al. 2612.08749v1, Nguyen et al. 2611.40619v1, Guo 2608.09954v2, Holeček and Lisý 2609.01549, Aguilar Martín 2607.14169 and Milec et al. 2501.10464. Page numbers in §6 count PDF pages from one.]
#set bibliography(title:none,style:"ieee")
#block[#set text(size:9.5pt)
#bibliography(("../references/references.bib","v5-methods.bib"))]

#pagebreak()
#counter(heading).update(0)
#set heading(numbering:"A.1")
#marker("A")
= Complete Proofs and Sampling Assumptions <app-A>
== Proof of Theorem 1
Since $(delta b)^top bold(1)=0$, subtract the midpoint of the extreme entries of $delta r$ from every entry. The resulting infinity norm is half the span. Hölder’s inequality with $norm(delta b)_1=2 "TV"(b_0,b_1)$ proves the first inequality after expansion. The second follows by bounding both extrema in absolute value. A constant shift preserves the span while the sup norm can increase.

Take independent uniform signs $x,y$ and parameters $0<a<1/4$, $0<d<1/3$. At signal $s in {+1,-1}$ define
$ b_0 (z) &= (1+2s a x)/4, & b_1 (z) &= (1+2s a x+2s a y)/4, \
  r_0 (z) &= 1/2+(s d x)/2, & r_1 (z) &= 1/2+(s d x)/2-s d y. $
The informed opponent sends $s$ with conditional probability $2 b_i (z)$ under model $i$. These probabilities sum to one across signals, have marginal one half and induce the stated posteriors. After Play its binary move has probability $r_j (z)$ of success and pays its indicator. Stop pays one half. No type is revealed. All kernels are interior. Using $EE x=EE y=EE(x y)=0$ and $x^2=y^2=1$ gives
$ Q_(00)=Q_(10)=Q_(01)=1/2+a d, quad Q_(11)=1/2-a d. $
Here $"TV"=a$, $"span"(delta r)=2d$ and $norm(delta r)_infinity=d$. Both bounds are attained. Table 1 takes $a=d=1/5$. Redraw the hidden history and opponent response independently in each Play sample. The marginal Play law is Bernoulli, hence identical means give identical sample vectors in law. Hidden histories themselves can differ.

For $n=2m-1$ the Play probability is $F_n (q)=Pr("Bin"(n,q)>=m)$. After two more draws only an initial count of $m-1$ followed by two successes or $m$ followed by two failures can change the recommendation. Subtraction gives the classical majority increment @shteingart2020majority
$ F_(n+2) (q)-F_n (q)=binom(2m-1,m) [q(1-q)]^m (2q-1). $
Delete a uniformly random draw from $2m$. This preserves any strict majority and breaks a tie fairly. Exchangeability yields
$ F_(2m) (q)=Pr("Bin"(2m,q)>m)+1/2 Pr("Bin"(2m,q)=m)=F_(2m-1) (q). $
The true payoff is $1/2+a d F_n (Q_(i j))$. Summing increments proves strict ordering for the stated counts, including even budgets with different half-counts.

*Sampling limits.* Equal means for multivalued rewards may hide unequal variances or higher moments. Common random numbers across actions may change their joint sample law. Sharing a draw with deterministic Stop alone is harmless. Dependence across Play draws would require a new argument.

#pagebreak()
== Proof of Theorem 2
The absolute signal perturbation before division by two is at most 0.6, and the response perturbation at most 0.45. All rows in Table 2 are feasible. Since $EE u=0$ and $EE u u^top=I$, the posterior given $s$ is $(1+s beta^top u)/4$. Averaging the success kernel against it cancels both linear terms. The remaining product is $s^2 beta^top gamma$, yielding the four entries for each world and either signal. The corresponding mixed-cell values straddle Stop in every possible sign combination.

Condition on the past and the learner’s randomization. Let $t_s$ be the probability of Play given $s$. At that signal the joint probabilities of Stop, Play-failure and Play-success are respectively
$ (1-t_s)/2, quad 0.46t_s/2, quad 0.54t_s/2. $
The signal, action, observed move and reward exhaust the transcript. These probabilities are common to all worlds for both signals. The hidden signs are independently redrawn each hand and never revealed. Induction on hands gives equality on all finite cylinders and hence on infinite transcripts, including stopping rules. Additional samples from a common simulator also have a common conditional law.

Sampling Play at each signal identifies its true advantage of 0.04. A policy that always stops would lack this support. The majority formula now assigns the slope signs according to whether the mixed means exceed one half. Each world has one distinct sign pair. The posterior remains the prior, so optimal pair accuracy equals the largest prior mass. With a uniform prior it is one quarter. For either component the sign is balanced. Any transcript-dependent choice of one repair succeeds with probability one half, by conditioning on that choice. Both choices fail in D. We use the archived receipt’s B and C labels throughout.

== Proof of Theorem 3
Each visible outcome is a sum over compatible histories of the product of known chance and logger reach with an opponent sequence weight. This gives the rows of $M$ @nguyen2026scalable. A common observation yields a unique target precisely under fiber constancy. Two compatible feasible plans differ by a vector in $ker E ∩ ker M$. Inclusion in $ker C$ therefore suffices.

Conversely, for each remaining coordinate choose a feasible witness positive there. Their average $overline(y)$ is strictly positive. Given a joint null direction $d$ with $C d != 0$, both $overline(y) ± epsilon d$ are feasible for sufficiently small positive $epsilon$. They have the same observations and different targets. This proves global necessity. The rank statement follows by row-space duality. At a boundary plan the nonnegative constraints may exclude such directions. Behavioral probabilities are recovered by dividing child weights by positive parent weights. A nonlinear target must still be checked on the feasible fiber itself, as in Table 2.

#pagebreak()
== Proof of the Leduc corollary
Fix seat and public prefix. The joint flow through action $a$ is the product of the logger factor, the chance block, the opponent’s previous actions and the next action, summed over opponent rank. After dividing out the known logger factor we obtain $v_a=K "diag"(w)p_a$. The player’s earlier choices can depend on its private card. Their realization factor is known separately for each row.

Let $J_k=bold(1) bold(1)^top$ in dimension $k$. The first-round block $A_1=(2J_3-I)/5$ counts the remaining cards of each rank. It has eigenvalues $1,-1/5,-1/5$, inverse $2J_3-5I$ and determinant $1/25$. After the board, count ordered opponent-card and board-card draws out of the five remaining cards. With board rank $c$ first along both axes, the joint block and its inverse are
$ M_c=1/20 mat(0,2,2;2,2,4;2,4,2), quad M_c^(-1)=mat(-15,5,5;5,-5,5;5,5,-5). $
The board’s chance-only marginal $d=M_c bold(1)$ is $(1,2,2)^top/5$. Before selection by betting the conditional block and its inverse are
$ A_c="diag"(d)^(-1) M_c, quad A_c^(-1)=mat(-3,2,2;1,-2,2;1,2,-2). $
Direct multiplication checks both inverses. The determinants of $M_c,A_c$ are $1/500,1/16$. The corresponding infinity norms of the inverses are 25 and 7. The joint block incorporates the chance of the board. Conditioning on the observed board after betting would also incorporate the unknown reach $w$.

Invert each joint flow, sum over actions and divide by the recovered positive row sum. The strong law followed by continuity gives consistency at each covered prefix. Zero-reach behaviors remain undefined. Recording no opponent-card labels is compatible with including all hands. Keeping only folds may exclude an entire action and invalidate the flow equation.

*Without suit isomorphism.* If the log distinguishes each physical own and public card, the first block is six by six. After removing the public card, the conditional block on the five remaining cards is five by five. They are respectively
$ A_1^((6))=(J_6-I_6)/5, quad A_c^((5))=(J_5-I_5)/4. $
Using $J_k^2=k J_k$, the inverses are $J_6-5I_6$ and $J_5-4I_5$. The constant direction has eigenvalue one and the orthogonal complement has eigenvalue $-1/(k-1)$. Spectral condition numbers are 5 and 4. The board marginal is positive on the remaining rows. Rank aggregation reduces dimension while preserving invertibility.

These conclusions depend on the observed card resolution. One cannot generally recover suit-dependent policies from rank-only records by applying the physical-card inverse. Independent private draws give identical chance rows, as in the initial die roll in Appendix D.

#pagebreak()
== Proof of Theorem 4
For a sampled row $i$ with binary outcome $Y$, the center score contribution is $4 A_(i dot)^top (Y-1/2)$. A null contributes zero. Its conditional mean is zero. Summing the covariances at fixed counts or averaging over the independent row design gives information $J=4T A^top D A$. For the total score $S$, differentiation of the finite likelihood yields $EE_0[(hat(theta)-theta_0) S^top]=I$ when the estimator’s mean and derivative at the center agree with those of $theta$. Nonnegativity of the covariance of $hat(theta)-J^(-1)S$ gives the bound $J^(-1)=(B B^top)/(4T)$.

*Attainability.* With fixed positive counts, $A^(-1) overline(Y)$ using row means attains the center bound. With random indices $I_t$ a row can be absent with probability $(1-pi_i)^T$. The centered Horvitz–Thompson estimator is defined even then,
$ hat(q)=bold(1)/2+1/T D^(-1) sum_(t:I_t != emptyset) e_(I_t) (Y_t-1/2), quad hat(theta)=A^(-1)hat(q). $
Here $e_i$ is the $i$th coordinate vector. Each summand has mean $D(q-bold(1)/2)$ and center covariance $D/4$, so the estimator is globally unbiased and achieves the center bound unconditionally. Both estimators may leave the parameter cube. Clipping or shrinking changes the bias calculation.

*Two-point bound.* For the unit left singular vector in §3.4, $B^(-1)u=D^(1/2) A u$ has norm $1/L$. The two parameters lie in the stated cube. For $x_i=h(A u)_i$, the inequality $ln t<=t-1$ gives
$ "KL"("Ber"(1/2+x_i) parallel "Ber"(1/2-x_i)) <= chi^2 = (2x_i)^2/(1/4-x_i^2) <= 64/3 x_i^2. $
The row law is common. Summing $T pi_i$ times these bounds gives at most $64 T h^2/(3 L^2)<=1/3$. Total variation is at most $sqrt(1/6)$. Any estimate induces a nearest-point test. An error implies distance at least $h$, and the mean testing error under equal weights is at least $(1-"TV")/2>=1/4$. Thus the maximum risk is at least $h^2/4>=min(1,L^2/T)/256$. Restricting to fixed upstream reach and revealing it only helps estimation in the masked last-decision experiment of §3.4.

*Why rare rows need leverage.* For a rarest row $i$, $norm(A^(-1)e_i)_2^2/pi_i <= L^2 <= norm(A^(-1))_2^2/pi_i$. The minimum squared column norms for $A_1^(-1), A_c^(-1)$ are 17 and 11. For a counterexample take $A="diag"(1,H_e)$ where $H_e$ is a symmetric stochastic two-state block with eigenvalues $1,e$ and $0<e<1/2$. Give the first row mass $e^2$ and split the rest equally. Then $L^2$ grows as $e^(-2)$, whereas $norm(A^(-1))_infinity^2/(min_i pi_i)$ grows as $e^(-4)$. Ill-conditioning and the rarest row need not coincide.

#pagebreak()
#marker("B")
= Supporting Identities and Illustrative Constructions <app-B>
These five lemmas collect supporting arguments for §§2–4. We claim no priority for these results. Their roles are to fix the assumptions of the comparisons and to make the numerical checks interpretable.

*Lemma B.1 (finite misspecified Bayes, Berk @berk1966limiting).* Let $P_s,P_(s,m)$ be the true and candidate distributions of visible hands under the same fixed logger in seat $s$, with common finite support. For independent hands, alternating seats, and a finite library with positive priors, posterior mass concentrates almost surely on a unique minimizer $u$ of $K_m=1/2 sum_s "KL"(P_s parallel P_(s,m))$.

*Proof.* Log posterior odds against $u$ are log prior odds plus the sum of visible log likelihood ratios. Own action factors cancel. The strong law within each seat gives the limit $K_u-K_m<0$ per hand for every rival. Finitely many vanishing odds imply the claim. Changing the collection policy changes the experiment.

*Lemma B.2 (gain and loss relative to the greedy action).* At each root let $g_I$ be the unique maximizer of the model mean, and $z_(I a)=Q(I,a)-Q(I,g_I)$ the true gain from deviating. Let $w_I$ incorporate reference reach normalization and seat weights. Then
$ R_N-R_infinity=L_N-G_N, quad (G_N,L_N)=sum_(I,a) w_I P_N (a|I) (max(z_(I a),0), max(-z_(I a),0)). $
*Proof.* Subtract the two simple regrets. The best true action value cancels. Splitting the remaining expectation into positive and negative parts gives the identity. With independent bounded samples and a unique model maximizer, the strong law makes its choice probability tend to one. This elementary decomposition specializes the performance comparison used in §4.4 @schulman2015.

*Lemma B.3 (mixture certificate, Bernstein bounds @hamadneh2019rational).* Draw a hidden opponent type independently once per hand with the same mixing weights in either seat. For fixed candidate models and fixed planners, visible KL differences and expected whole-hand payoff differences are affine in those weights. For the regret difference between two fixed recommendation laws, let $A_s$ be the unnormalized difference and $B_s>0$ the total reference reach. Then
$ R(p)-R(q)=(A_0 B_1+A_1 B_0)/(2 B_0 B_1) >= min_(i,j) (C_(i j)+C_(j i))/(E_(i j)+E_(j i)), $
where $C_(i j)=A_(0 i) B_(1 j)+A_(1 i) B_(0 j)$, $E_(i j)=2B_(0 i) B_(1 j)$ and $i,j$ index vertices of a mixture polytope.

*Proof.* True entropy cancels from a KL difference, leaving a fixed log ratio averaged over types. Payoffs mix by conditioning on type. In the risk difference, best values cancel and reach times an action value is an unconditional forced-action payoff, making each numerator affine too. Expand the ratio with vertex weights $lambda_i$ and symmetrize. It becomes an average of the displayed ratios with weights proportional to $lambda_i lambda_j (E_(i j)+E_(j i))$.

#pagebreak()
#let bounds = evidence.mixture_audit.lower_bounds
*Application to Table 6.* The vertices are the pure hand-written type and mixtures assigning #evidence.mixture_audit.max_certified_percent_on_grid% to one of seven alternative development types and the rest to that hand-written type. The uniform model retains a visible KL advantage of at least #fmt(bounds.KL_self_ref_minus_uniform,n:6) nats per hand against the nearest rival. The bounds for the increase in regret and the decrease in chips per hand are #f(bounds.R_12288_minus_768) and #f(bounds.chips_768_minus_12288), respectively, rounded to five places. At the next percentage point, the reference beats uniform on the CFR 0.5 edge. This floating-point calculation certifies signs on the specified hull, with shared endpoints. Drawing a new type at each action changes the model.

*Lemma B.4 (two-stage illustration).* For every $0<p<1/2$ a deterministic two-stage decision problem with a correct simulator has strictly decreasing first-stage reference regret and strictly decreasing replanned value as the odd per-action sample count grows.

*Proof.* Stop pays one half. Enter offers two actions paying one and zero. The reference selects one with probability $p$. Replanning samples each action at least once and always takes one. With $n=2m-1$ first-stage samples per action, entry has probability $q_n=F_n (p)$ from Appendix A. Therefore
$ R_n=(1/2-p)q_n, quad V_n=1/2+q_n/2. $
Both decrease by the majority increment. In the limit $R_n$ vanishes and $V_n$ tends to one half. Actually following the reference after entry would give $1/2-R_n$. Classical rollout improvement @tesauro1996 compares an exact rollout to its base policy, a different pair of policies.

#tab(4,[Samples per action],[Enter],[Reference regret],[Executed value],
  ..("1","3","5").map(n => (n,..evidence.replanning.two_stage.at(n))).flatten())
#note[*Table B.1.* Exact probabilities and payoffs for $p=1/4$. Leduc counts total samples at a decision.]

*Lemma B.5 (aligned rollout bound).* Against the correct opponent let $u$ be a best response and $pi$ the aligned policy. At $I$ give each of $k_I$ actions $n_I$ independent samples with the correct posterior, continuation $pi$ and payoff range width at most $B$. With seat averaging understood,
$ 0<=V(u)-V(pi)<=B sum_I d_u (I) sqrt((ln k_I)/(2n_I)). $
*Proof.* At one root let $A$ maximize sample means. Since $EE hat(Q)_A >= max_a Q_a$, expected loss is at most $EE max_a (hat(Q)_a-Q_a)$. Hoeffding’s lemma @hoeffding1963 and the exponential maximum inequality bound this by $(ln k_I)/t+t B^2/(8n_I)$ for $t>0$. Minimize over $t$ and telescope with prefix $u$ and suffix $pi$ @schulman2015. Integrating nested searches @cazenave2009 supplies the required suffix law. The bound vanishes as counts grow and allows nonmonotone finite-budget changes.

#pagebreak()
#marker("C")
= Negative Method Trials and Exploratory Diagnostics <app-C>
== Selecting a simulator or a budget from observed returns
We first reused the main rehearsal batches. For a candidate’s integrated action law $p$, reference logging policy $rho$, logged action $a$, terminal return $Y$ and baseline values $U$ from reference self-play, the doubly robust (DR) score @dudik2011 is
$ sum_x p(x|I) U(I,x) + (p(a|I))/(rho(a|I))(Y-U(I,a)). $
This score estimates a single deviation followed by reference play. We averaged decisions within seat and then seats. The random decision denominator and maximization can bias finite-sample comparisons. Each history selected one library model.

#let selection(n,key) = {
  let r = evidence.value_selector.results.at(n)
  (n+"  "+key, f(r.panel.risk.at(key)), f(r.panel.chips.at(key)), f(r.opponents.dev_handcrafted_v1.risk.at(key)))
}
#tab(4,[Budget and selector],[Panel regret],[Chips/hand],[Hand-written regret],
  ..selection("96","MAP"),..selection("96","DR"),..selection("384","MAP"),..selection("384","DR"))
#note[*Table C.1.* Return-based selection helps the hand-written case and increases panel regret at both budgets.]

#let guard = evidence.switch_pilot.results.at("384").panel.risk
The conservative variant accepts a proposed change only when the score advantage exceeds two hand-clustered standard errors. At 384 the guarded risk was #f(guard.guarded) versus #f(guard.random) under random acceptance of the same number of switches within opponent. Both matched controls deteriorated relative to MAP. We chose the penalty after viewing the original comparison. These standard errors carry no post-selection coverage guarantee.

#let alloc = evidence.budget_selector.panel
#let near = evidence.budget_comparison.panel
We then fixed MAP and compared the low and high budget DR scores on fresh batches. A positive estimated low-budget advantage selected 768, otherwise 12,288. The family-weighted low frequency was #pct(evidence.budget_selector.panel_fraction_low). At the same mean root count, the near-constant comparator mixes 6,000 and 6,006 equally to permit equal action counts.

#tab(3,[Budget choice],[Reference regret],[Chips/hand],
  ..("low","high","random","selected").map(k => (k,f(alloc.root_regret.at(k)),f(alloc.closed_loop_chips.at(k)))).flatten(),
  [Near constant],f(near.root_regret.near_constant.mean),f(near.closed_loop_chips.near_constant.mean))
#note[*Table C.2.* Selected minus near-constant regret is #f(near.root_regret.near_constant.selected_minus_comparator) with paired interval #ci(near.root_regret.near_constant.percentile_95). The modest reduction missed the method threshold. Equal root counts allow different costs per hand.]

#pagebreak()
== A betting-round rule for UCT
We first recombined previously sampled action tables by betting round. L means 768 samples, H means 12,288 and HL spends more in the first round. On the hand-written opponent HL saved #pct(1 - evidence.round_budgets.opponents.handcrafted.tree.schedules.HL.expected_rollouts.mean / evidence.round_budgets.opponents.handcrafted.tree.schedules.HH.expected_rollouts.mean) of the HH samples. HH performed best against the fold stress and uniform controls.

On new histories score the opponent’s win, tie or loss at each showdown as one, one half or zero. Subtract its expectation under a uniform draw from the remaining cards given the observer’s card and board. Divide the sum of residuals by the square root of their summed variances, using zero at a zero denominator. A score above two selected HL, otherwise HH. We fixed the threshold before drawing these batches.

#let rule = evidence.round_allocation
#let variants = ("handcrafted","fold_stress","uniform","beta_-4","beta_-2","beta_-1","beta_1","beta_2","beta_4")
#assert(rule.batches == 128 and rule.repeats == 512 and rule.opponents.handcrafted.fraction_HL == 0)
#tab(6,[Case],[HL batches],[HL],[HH],[Rule],[Samples/hand],
  ..variants.map(n => {
    let r = rule.opponents.at(n)
    (n.replace("beta_","β = "),str(int(rule.batches*r.fraction_HL)),f(r.schedules.HL.first()),f(r.schedules.HH.first()),f(r.rule.first()),f2(r.rule.last()))
  }).flatten())
#note[*Table C.3.* Fresh streams, #rule.batches batches per opponent and #rule.repeats search tables. For the six variants use legal weights proportional to $exp(beta (2e-1)a)$ with uniform smoothing. Here $e$ is chance-only showdown equity and $a$ codes fold, call/check and raise as −1, 0 and 1.]

#let schedule(group,label,key) = {
  let r = rule.panels.at(group).at(key)
  (label, f(r.chips), plus(r.delta), ci(r.percentile_95))
}
#tab(4,[Panel and alternatives],[Best return],[Rule minus best],[95% interval],
  ..schedule("known","Known, constant","constant"),..schedule("known","Known, allow LH/HL","scheduled"),
  ..schedule("tilted","Variants, constant","constant"),..schedule("tilted","Variants, allow LH/HL","scheduled"))
#note[*Table C.4.* Optimize a mixture under the rule’s mean cost using true returns. Resample search tables jointly across opponents and history batches independently within each opponent, recomputing the cap and mixture.]

HL beats HH by #f(rule.opponents.handcrafted.schedules.HL.first() - rule.opponents.handcrafted.schedules.HH.first()) on the hand-written opponent. The statistic never chose it there. The other six variants share a generator. We retained both panel results and discontinued this threshold.

#pagebreak()
== Regularization and the adaptive rule
*Preliminary scans.* Earlier calibration varied the likelihood temperature, prior sharpness and shrinkage strength. Tempering delays posterior concentration but cannot change the population ordering by multiplying all log likelihoods by a positive constant. Soft priors reduced some pooled errors while worsening the public MCCFR case. Sharpening the prior traded away part of that reduction. No setting passed the joint screen. Those exploratory scans have calibration-only provenance. The numerical comparison below uses the separately logged development experiment.

*Fitting.* Split each seat into alternating folds. Choose a library prior $p_0$ on one fold and fit on the other, then exchange roles. At prefix $h$ use the prior for upstream reach in $A$ from §3.4. Set $s_h=sigma_"min"^2 ("diag"(sqrt(n)) A)$, using zero if any row is missing or its denominator vanishes. Use $kappa_h=2+18/(1+s_h)$. In each of three EM updates weight compatible hidden deals by chance times the likelihood of all opponent actions, retaining only the revealed branch at showdown. With expected counts $C$ update
$ p(a|I)=(C_(I a)+kappa_h p_0 (a|I))/(sum_b C_(I b)+kappa_h). $
The final model averages both fitted rows. This finite iteration rule makes no assumption that the general convergence conditions of @nguyen2026scalable hold. Masking removes opponent labels in both prior selection and fitting.

*Allocation.* Precompute both endpoint recommendation tables under the mean fit with a reference suffix. Given the current execution table, compute visit probability $d_m$ and continuation values $Q_m$ under each candidate policy. The proposed gain per visit is $g_m (I)=sum_a (P_H-P_L)(a|I) Q_m (I,a)$. The product $d_m g_m$ is the candidate’s whole-hand change for a single replacement. Rank eligible rows by
$ (min_m d_m (I) g_m (I))/(max_m d_m (I)). $
Skip zero denominators. Require this score to exceed $10^(-10)$ and every candidate’s new expected whole-hand cost to be at most 12,288, including changes in downstream reach. Break ties by minimum gain and then row order. Recompute after each replacement. The common extra cost per upgraded visit cancels from the ranking. At most four player decisions give a path cap of 49,152. The single-model variant scores only the mean fit. Frozen ranking uses initial scores with current cost checks.

*Integration and uncertainty.* The fast convolution retains a central half-window of at least $ceil(4.5 B sqrt(n))$ lattice units for single-draw range $B$ or the entire support. Hoeffding bounds folded tail mass by $2 exp(-40.5)$ per action. We check selected batches against full-support convolution. Intervals resample paired batches within opponents #dev.replicates times. Each replicate rematches the endpoint rate and reoptimizes mixtures under the observed cost. Such optima can switch. Percentiles describe variation on these fixed policies.

#pagebreak()
== Complete policy and estimator comparisons
#let schedules = ("adaptive","single","frozen","768","1536","3072","6144","12288","LH","HL","map_768","map_12288","fixed","fixed_768","fixed_12288","masked","masked_768","masked_12288")
#let schedule-labels = ("Adaptive","Single candidate","Frozen ranking","768","1,536","3,072","6,144","12,288","LH","HL","MAP low","MAP high","Fixed κ, adaptive","Fixed κ, low","Fixed κ, high","Masked, adaptive","Masked, low","Masked, high")
#assert(schedules.sorted() == means.keys().sorted() and schedules.sorted() == sens.panel.means.keys().sorted())
#let triple(r) = (f(r.first()), f2(r.at(1)), f(r.at(2)))
#tab(7,size:8.8pt,inset:(x:4pt,y:3.6pt),[Policy],[Main V],[Cost],[Risk],[Seeds V],[Cost],[Risk],
  ..schedules.enumerate().map(((i,k)) => (schedule-labels.at(i),..triple(means.at(k)),..triple(sens.panel.means.at(k)))).flatten(),
  ..("random","constant","round").map(k => ("Mix, "+k,..triple(trial.at(k).metrics),..triple(sens.panel.at(k).metrics))).flatten())
#note[*Table C.5.* Main uses the three families. The seed panel weights 101–105 equally. V is chips per hand, cost is simulations per hand and risk is regret per reference decision. All mixtures use evaluated costs and the optimized ones also use evaluated returns. Fixed κ uses 20. Unmatched ablations retain their actual costs.]

#let contrasts = ("adaptive-768","adaptive-12288","adaptive-fixed","adaptive-masked","adaptive-single","adaptive-frozen","768-map_768","12288-map_12288","random","constant","round")
#let difference(r,k) = {
  let v = if k in r.paired { r.paired.at(k) } else { r.at(k) }
  (plus(v.delta),ci(v.percentile95))
}
#tab(5,size:8.7pt,inset:(x:3pt,y:3pt),[Signed comparison],[Main],[95% interval],[Seeds],[95% interval],
  ..contrasts.map(k => (if k in trial.paired {k.replace("_"," ")} else {"adaptive-"+k},..difference(trial,k),..difference(sens.panel,k))).flatten())
#note[*Table C.6.* Paired differences in chips per hand. For the two MAP rows, subtract whole-batch MAP from the regularized fit at the indicated common budget. Priors and EM both change.]

#pagebreak()
== Opponent-specific effects and costs
#let opponent-row(name,v) = (name,f(v.means.adaptive.first()),plus(v.paired.at("adaptive-768").delta),plus(v.random.delta),plus(v.paired.at("12288-map_12288").delta),str(v.true_over_cap))
#tab(6,size:9pt,[Opponent],[Adaptive],[vs low],[vs random],[Fit gain H],[Over cap],
  ..names.enumerate().map(((i,n)) => opponent-row(labels.at(i),dev.opponents.at(n))).flatten(),
  ..seeds.slice(1).map(s => opponent-row("MCCFR "+s,sens.opponents.at("mccfr_"+s))).flatten())
#note[*Table C.7.* Opponent-specific random rates match costs within each opponent. Their weighted average can differ from the panel comparison. The fit gain at high budget is positive for each sensitivity seed and negative for CFR 2.0. Over cap counts batches whose true expected cost exceeds 12,288.]

#let trace-row(label,x) = (label,plus(x.min_candidate_gain),plus(x.round_one.at(3)),plus(x.round_two.at(3)),plus(x.mean.at(3)),str(x.negative_batches),pct(x.top_ten_share))
#tab(7,size:8.9pt,[Opponent],[Predicted],[First],[Second],[Net],[Losing],[Top ten],
  ..trace-row("Hand-written",replay),..trace-row("MCCFR 1",audit.opponents.dev_mccfr_1))
#note[*Table C.8.* Predicted takes the minimum over whole-table gains before averaging batches. Replay adds one row at a time in the logged order. Each contribution uses current reach and suffix. Top ten is the share of gross negative increments after grouping losses by row.]

We chose these two opponents after the pilot, which yielded #f(pilot.panel.random.delta) against randomized endpoints on the main panel. Forward replay concerns a different intervention from the simultaneous endpoint comparison of §4.5. The split across upgrades depends on order. The net change is invariant. None of the replay labels are supplied during selection.

#let phase-row(label,r,s) = (label, f2(r.cpu_seconds),f2(r.wall_seconds),fmt(s.main_cpu_per_fit,n:3),fmt(s.selection_cpu_per_fit,n:3))
#tab(5,[Run],[CPU seconds],[Wall seconds],[CPU/batch],[Selection/batch],
  ..phase-row("Pilot",evidence.adaptive_pilot,pilot),..phase-row("Development",raw,dev),..phase-row("Sensitivity",evidence.adaptive_sensitivity,sens))
#note[*Table C.9.* Batch CPU includes fitting, the two planning integrals and selection. Total CPU includes controls and evaluation. The two full runs overlapped. Replay used #f2(audit.cpu_seconds) more CPU seconds, bringing recorded experiment CPU to #f2(cpu5) seconds. These are offline charges. Online latency was not measured.]

#pagebreak()
#marker("D")
= Secondary Game and Robustness Checks <app-D>
== One three-sided die per player
In two-player OpenSpiel Liar’s Dice we reveal both dice after each challenge. A chain-rule calculation weights opponent action KL by reference reach to choose the population fit. The library contains uniform, challenge-biased, minimum-action-biased and reference play. With independent dice the initial chance matrix has identical rows and rank one. Later public play and terminal reveals change the available information. This protocol is distinct from the masked Leduc calculation.

Binary returns allow direct integration of win counts with uniform ties across legal actions, including forced moves. With the same factorial convention as §2 we compare 60 to 960 samples, followed by a matched continuation check extending to 3,840.

#let dice = evidence.dice_transfer.opponents
#assert(dice.challenge.H == 0 and dice.values().all(v => v.D.at("11") < 0))
#tab(6,[Opponent],[D00],[D10],[D01],[D11],[H],
  ..dice.pairs().map(((n,r)) => (n,..cells.map(c => plus(r.D.at(c))),plus(r.H))).flatten())
#note[*Table D.1.* Simple-regret changes in the dice game. The challenge-biased case is matched. Every fitted curve improves over this interval. The direction of attenuation varies.]

#let dice-labels = ("Uniform","Challenge","Minimum","Reference")
#let dice-matched = evidence.dice_continuation.opponents
#assert(dice-matched.values().all(r => (r.reference,r.aligned).all(x => x.delta > 0 and x.late_delta > 0)))
#tab(7,size:9pt,[Matched],[Early R],[Early A],[Late R],[Late A],[Gap R],[Gap A],
  ..("uniform","challenge","minimum","self_ref").enumerate().map(((i,n)) => {
    let r = dice-matched.at(n)
    (dice-labels.at(i),..("delta","late_delta","gap").map(k => (f(r.reference.at(k)),f(r.aligned.at(k)))).flatten())
  }).flatten())
#note[*Table D.2.* Whole-game value changes under reference and aligned simulation. Early uses 60 to 960, late 960 to 3,840. Gap subtracts final return from the exact best response on the unit win/loss scale. Small positive gaps can round to zero.]

All matched opponents gain under both continuations in both intervals. Only the challenge-biased case ends closer to its best response under alignment. The action counts, budget grid, payoff scale and observations differ from Leduc. With these simultaneous changes we cannot attribute the different empirical pattern to independent dealing alone.

== Small-budget search sensitivity
In Leduc a separate Root-UCB1 check conditions on rehearsal MAP frequencies. It gives $H=$ #plus(evidence.ucb_sensitivity.panel.H) with Monte Carlo standard error #f(evidence.ucb_sensitivity.panel.H_mc_se). The fold-stress gap is #plus(evidence.ucb_sensitivity.opponents.dev_fold_biased.H). In the small-budget UCT pilot the hand-written opponent’s fitted regret change is #plus(evidence.tree_pilot.opponents.dev_handcrafted_v1.D11). This provides context for the later change of sign in the large-budget window.

#pagebreak()
== Transfer across the Leduc model library
#let cases = ("uniform","call_biased","raise_biased","self_ref",..names.slice(0,5))
#let case-labels = (..model-labels.slice(0,4),..labels.slice(0,5))
#assert(cases.slice(0,4).all(n => transfer.opponents.at(n).aligned.delta > 0))
#tab(6,[Opponent],[ΔV R],[ΔV A],[Swap L],[Swap H],[Gap H],
  ..cases.enumerate().map(((i,n)) => {
    let r = transfer.opponents.at(n)
    (case-labels.at(i),plus(r.reference.delta),plus(r.aligned.delta),plus(r.aligned_minus_reference.at("768")),plus(r.aligned_minus_reference.at("12288")),f(r.best_response - r.aligned.closed_loop_chips.at("12288")))
  }).flatten())
#note[*Table D.3.* The first four policies match their simulators. Others use the modal rehearsal fit. Swap compares aligned and reference at a fixed budget. Gap H measures best-response shortfall under alignment at 12,288.]

Each aligned table was inserted back into the finite-sample calculation to check consistency. The matched gains are consistent with Lemma B.5, which allows reversals at finite budgets. In the misspecified cases both the hand-written and MCCFR 1 declines persist. The family mean need not track either opponent.

== History variation in the original rehearsal
#let methods = ("0","24","96","384")
#tab(5,[Chips/hand],[Reference],[24],[96],[384],
  [Seat-paired sample],..methods.map(m => f(scores.at("chips_"+m))),
  [Full-tree expectation],..methods.map(m => f(scores.at("expected_chips_"+m))))
#note[*Table D.4.* Each of #run.batches histories per opponent shares #run.deal_pairs_per_batch deals across methods in both seats. The paired change is #plus(scores.chips_change) chips per hand versus #plus(scores.expected_chips_change) by integration. The primary estimate uses the same four opponents as Table 3.]

For opponent $o$ let $L_o$ be the range of $H$ over the library and $w_o$ the panel weight. Independent batch sampling gives the two-sided Hoeffding half-width $sqrt(ln(40)/2 sum_o w_o^2 L_o^2/128)$ @hoeffding1963. Even selecting the lowest contrast separately for each main opponent yields #plus(panel.H_single_model_bounds.first()). The upper counterpart is #plus(panel.H_single_model_bounds.last()). A selector confined to one library model per batch therefore cannot reverse this panel’s sign. Updating behavioral rows or switching by information set changes that constraint.

#pagebreak()
#marker("E")
= Reproducibility and Independent Evaluation <app-E>
== Verification from the archive
The archived environment uses Windows, Python #theory.python, OpenSpiel #theory.spiel and NumPy #theory.numpy. Typst 0.15.2 reads the development receipts through `v5-data.typ`. The verifier checks every input against `v5-evidence.csv` before compilation, treats warnings as errors and compares the PDF and manifest byte for byte. Experiment generation, numerical verification and article compilation are separate operations.

#tab(2,size:9pt,[Check under `scripts/`],[Scope],
  [`verify_leduc_study.py --check-sources`],[Rehearsal and source digests],
  [`verify_mechanism.py`],[Extensions and derived contrasts],
  [`verify_search_tables.py`],[Terminal projections of search policies],
  [`verify_replanning.py`],[Schedules, continuations and best responses],
  [`verify_interaction_rank.py`],[Exact witnesses, recovery and variance],
  [`verify_mccfr_local.py`],[Seed policies and action conservation],
  [`verify_adaptive.py`],[All three stages, fits, costs and mixtures],
  [`verify_upgrade_diagnosis.py`],[Replay sums and signed contributions],
  [`verify_v5_paper.py`],[Inputs, section layout and PDF bytes])
#note[*Table E.1.* Pass `pilot development sensitivity` to the adaptive verifier. Run `python -m unittest discover -s tests -v` for the numerical and protocol fixtures. The package README gives the complete commands.]

The numerical checks share OpenSpiel rules, policy tables and information-set encodings. Independent terminal projection checks the recursive evaluators. Adaptive fitting, convolution and mixture checks include sampled reconstructions alongside aggregate checks. The search curves use archived action streams, so verification does not require recompiling the original C++ search worker.

== Independent protocol remains in draft
The development opponents, solver variants, histories and pilots are ineligible for confirmation. The prospective panel assigns equal weight to two families, with equal members within family. One family consists of five reserved solver policies. The other requires two authors isolated from calibration. Each author receives only `blind-author-kit.zip`, containing the brief and legal-action template. Submissions and declarations stay with the custodian. The custodian checks prior exposure, independence, licenses and duplicates before binding policy digests with the protocol, implementation and environment in a dated public commitment.

The sole primary estimand is $H$ in the original small-budget window. The conservative lower confidence limit must exceed zero to support attenuation. A secondary paired outcome cannot replace it. The designated attempt directory is exclusive. Failure consumes the attempt, requires preservation of the record and a dated amendment before recovery. There is no independent result in this paper.

#pagebreak()
== Input receipt index
Paths below are relative to `results/`. Each digest covers the entire file with LF line endings. The three adaptive summaries inherit development status by matching their input hashes to the corresponding raw runs. The replay is bound to the full development run. The build receipt records these inputs separately from the PDF digest to avoid circular references.

#let file-row(path,digest) = {
  let name = path.replace("_2026-12-13.json", " · 13").replace("_2026-12-14.json", " · 14").replace("rehearsal_v1_2026-12-13/receipt.json","rehearsal receipt · 13")
  (name,text(font:"DejaVu Sans Mono",size:7.2pt,digest))
}
#tab(2,size:8.4pt,inset:(x:3pt,y:4.6pt),[Receipt and day],[SHA-256],..index.pairs().map(((path,digest)) => file-row(path,digest)).flatten())
#note[*Table E.2.* Append `_2026-12-DD.json` to each stem, replacing DD with the indicated day. The first entry is `rehearsal_v1_2026-12-13/receipt.json`. The complete paths are also in the CSV.]
#context metadata((name:"end",page:counter(page).final().first()))
