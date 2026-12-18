#import "v53-data.typ": *
#let title = "When Opponent Model Errors Interact: Identifiability and Search Degradation in Imperfect-Information Games"
#set document(title: title, author: "Zening Li")
#let ink = rgb("16394b")
#let teal = rgb("006b68")
#let red = rgb("ad4527")
#let colors = (teal, rgb("43689d"), rgb("90619b"), red)
#set page(paper: "a4", margin: (x: 24mm, top: 24mm, bottom: 22mm),
  header: [#text(size: 8pt, tracking: .65pt, fill: ink)[GAME AI   /   PUBLIC DEVELOPMENT STUDY   /   V5.3] #h(1fr) #text(size: 8pt)[18 December 2026]],
  footer: [#text(size: 8pt, fill: ink)[Preprint] #h(1fr) #context counter(page).display()])
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set par(justify: true, leading: .63em, spacing: .88em)
#set heading(numbering: "1.1")
#show heading: it => block(above: 1.12em, below: .68em, sticky: true, text(fill: ink, it))
#show heading.where(level: 1): it => {
  block(above: 1.5em, below: .8em, sticky: true, text(size: 16pt, fill: ink, it))
}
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
#let tab(n, size: 9.6pt, ..args) = {
  let pos = args.pos()
  text(size: size, table(
    columns: (1fr,) + (auto,)*(n - 1),
    align: (left,) + (right,)*(n - 1),
    ..args.named(),
    table.header(repeat: true, ..pos.slice(0, n)),
    ..pos.slice(n),
  ))
}
#let note(body) = block(above: .55em, below: .85em, text(size: 9.5pt, fill: ink, body))
#let result(body) = block(width: 100%, inset: 9pt, fill: rgb("eef6f5"), stroke: (left: 2pt + teal), body)
#let marker(name) = context metadata((name: name, page: here().page()))
#let fixed-1536-savings = 1 - means.at("1536").at(1) / means.adaptive.at(1)
#marker("1")
#block[#set par(justify: false, leading: .55em)
#text(size: 22pt, fill: ink, weight: "bold")[When Opponent Model Errors Interact:] \
#text(size: 17pt, fill: ink)[Identifiability and Search Degradation \
in Imperfect-Information Games]
#v(0.55em)
#text(size: 11.5pt, weight: "semibold")[Zening Li]]
#block(inset: (y: 4pt))[
*Abstract.* A search agent may use one opponent model twice: it infers the hidden state from past actions and simulates the opponent’s next move. We construct a game in which either substitution alone preserves the joint distribution of sampled return vectors and recommendations across all three non-joint cells (while hidden histories may differ), whereas joint substitution reverses the value of additional Flat Monte Carlo samples whenever $ceil(n_1/2) < ceil(n_2/2)$. A second game shows that visible experiments can identify the best move yet leave the signs of the two single-module repairs ambiguous, pricing a one-module maintenance budget. For Leduc poker, dealing without replacement identifies covered behaviour from passive logs even when all showdown labels are masked; for uniform card multiplicities with at least two active ranks, the inverse has condition number $M-1$ for $M$ remaining cards, whereas independent dice yield a rank-one initial channel. On 896 replayed Leduc development batches our baseline allocation rule returns 0.16562 chips/hand (change #plus(v51-main.original.vs_random.delta) [#f(v51-main.original.vs_random.percentile95.first()), #f(v51-main.original.vs_random.percentile95.last())] vs. matched random endpoints); a continuous Dirichlet-EM refit returns −0.06222 (#plus(v51-main.A.vs_random.delta) vs. random), whereas shrinking candidates toward a CFR blueprint returns 0.16419 (#plus(v51-main.B.vs_random.delta) vs. its own random mixture, yet #plus(v51-main.B.shared_vs_original.delta) [#f(v51-main.B.shared_vs_original.percentile95.first()), #plus(v51-main.B.shared_vs_original.percentile95.last())] vs. the original rule at shared cost) and still exceeds its cap in 223/896 batches. At fixed 12,288 simulations the original shrinkage fit beats library MAP by #plus(trial.paired.at("12288-map_12288").delta) chips/hand. Four same-author public policies (three rules and CFR+) give mean attenuation #plus(v51-public-H) and large-budget change #plus(v51-public-V11) (#v51-public-over/512 cap violations). Finally, a pre-specified A40 pilot on 6-rank Leduc and six-sided Liar’s Dice pairing NFSP opponents with MLP/GRU predictors passes FP32 parity ($<= 1.1921 times 10^(-7)$) and aggregate #f4(p2-speedup)$times$ speedup gates, yet all four configurations fail the $H$ or $I$ effect gate with positive mean closed-loop gains (#plus(p2s1.results.at("univ_6r2s:S").gate.dV11.mean) to #plus(p2s1.results.at("liars_dice_1x6:M").gate.dV11.mean)), halting Stage 2 expansion.]

= Introduction
Suppose a poker agent sees a bet and decides to raise. Is it overestimating the chance that the bettor holds a weak hand, or the chance that the bettor will fold to a raise? More simulations can make the agent more certain of either mistake. A third possibility is harder to diagnose. A small error in each prediction can put too much weight on precisely those hands for which the simulated reply is wrong.

We ask when that interaction can reverse the effect of search, and whether a player who observes only its own games can tell which component to repair. We make three contributions.

+ *A finite-sample reversal.* We give a sharp bound on the interaction in an action mean and exhibit a game attaining it. The direction of the budget effect changes only under joint substitution, and the sign ordering is strict for every pair of odd counts and every even count with unequal halves.
+ *Limits of attribution.* We construct four observationally identical worlds with different repair decisions and price the loss of a single-module maintenance budget. We then identify a passive Leduc channel without replacement, derive its inverse for an arbitrary remaining deck, and bound estimation error at a masked binary leaf.
+ *A two-sided test in actual play.* We replay 896 paired development batches through three estimators, remove each opponent family in turn, and add four same-author public policies (three rules and a CFR+ average) written after inspecting the development panel. A continuous refit does not rescue the allocation rule; blueprint shrinkage does against the hand-written opponent, yet still overspends its own cap. The failure is therefore not a property of one prior library alone.

#cite(<guo2026safe>, form: "prose") proves all-policy indistinguishability and a linear residual criterion, and #cite(<nguyen2026scalable>, form: "prose") give sequence-form estimation with coherent pseudocounts. #cite(<ganzfried2026consistent>, form: "prose") assumes injectivity of the observation map together with persistent exploration to obtain posterior concentration. Our second game (Proposition 1) exhibits a failure of injectivity for the *signs of two repairs* while both action values remain identified. Our passive-identification result proves injectivity of covered passive flows from a single full-support logger, with an explicit inverse and no global MAP claim.

To test whether this mechanism extends automatically to larger imperfect-information games and neural predictors, we also execute a pre-specified A40 scope-boundary development pilot on 6-rank Leduc and six-sided Liar’s Dice with Neural Fictitious Self-Play opponents @heinrich2016deep and MLP/GRU predictors (§5.3). Full-infoset FP32 parity passes on all four configurations and the aggregate batch-inference speedup passes the $3 times$ gate (while the two small MLP models are near $1 times$ individually), yet none of the four configurations triggers the pre-specified $H$ or $I$ effect gate and all four mean closed-loop gains are positive, halting Stage 2 expansion under our stop rule. The paper’s empirical claim is therefore conditional rather than universal.

The practical comparison is equally narrow. The original allocation has a matched change of #f(v51-main.original.vs_random.delta) chips per hand, whereas the continuous refit has #f(v51-main.A.vs_random.delta) and blueprint shrinkage has #f(v51-main.B.vs_random.delta). At fixed 12,288 simulations the original shrinkage fit gains #f(trial.paired.at("12288-map_12288").delta) over library MAP; Arm B’s #plus(v51-main.B.vs_random.delta) gain is relative to its own matched random mixture, whereas at shared mean cost it trails the original rule by #f(v51-main.B.shared_vs_original.delta) chips per hand; fixed 1,536 uses about #pct(fixed-1536-savings) fewer simulated visits than the original adaptive mean. These are development-panel contrasts, not guarantees for an unseen population.

#block[#set par(justify: false); #text(size: 8.5pt, table(columns: (1.35fr, 1.5fr, 2.15fr), align: (left, left, left), inset: (x: 4.5pt, y: 4pt),
  [Prior work], [Object], [Boundary with this paper],
  [Al Mamun et al. (2026)], [Model accuracy, placement and time-bounded search], [Our first switch perturbs hidden-state posteriors; fixed counts remove latency and Theorem 1 equates three sampling laws],
  [Guo (2026)], [All-policy indistinguishability; linear residual rank test], [Proposition 2 credits the criterion; we add the four repair labels and the card-removal blocks],
  [Ganzfried (2026)], [Bayesian opponent modeling; injectivity and exploration assumptions], [We exhibit sign-level non-injectivity; Theorem 2 gives a covered passive inverse, not a MAP theorem],
  [Nguyen et al. (2026)], [Sequence-form estimation; coherent pseudocounts], [We use the linear observation operator; three EM steps carry no OISR optimality claim],
  [Li and Huang (2026a)], [Confidence-scheduled restricted responses with certificates], [We hold the fit fixed and vary the simulation budget; no worst-case payoff certificate],
  [Caen et al. (2026)], [Neural opponent modeling and exploitation], [Original Leduc panel uses non-neural fits; §5.3 adds MLP/GRU pilot without StratFormer or GTO benchmarks],
  [Johanson et al. (2007); Johanson and Bowling (2009); Ganzfried and Sandholm (2015)], [Restricted Nash responses; safe exploitation], [Our object is a fitted behavioral model before planning, not a re-solved subgame],
  [Chen (2026)], [World-model planner updates hurting PushT success], [Varies updates at one solve after a fixed prefix (subsequent solves fixed at 8); no belief/response split],
  [Kingston et al. (2026)], [Per-node belief and action scoring for LM agents], [Per-node behavioral diagnostics without counterfactual belief/response swaps or budget scaling],
  [Ganzfried et al. (2022)], [Multiplayer Kuhn posterior opponent modeling], [Multiplayer repeated observation setting rather than two-player four-cell budget slopes],
  [Grimm et al. (2020); Voelcker et al. (2025)], [Value equivalence; calibration of value-aware losses], [Distinct models can be value-equivalent and MuZero-like surrogates uncalibrated; we study fixed Flat MC laws and passive deck inverses],
  [Kubíček and Lisý (2026); Holeček and Lisý (2026)], [Learned-model look-ahead (LAMIR); MBRL identifiability (NashDreamer)], [Learn abstracted environment/chance dynamics and flag card-removal hallucinations; we hold chance rules exact and isolate opponent-model errors and passive deck inverses],
  [Kroer and Sandholm (2015); Hay et al. (2012); Tuisov (2026); Wan et al. (2025)], [Limited lookahead; computation allocation], [Inference value and terminal decision value are distinguished; no allocation-optimality claim]))]
#note[*Table 1.* Positioning relative to the nearest 2007–2026 work. Section 6 gives the full comparison, including the multiplayer resolving and belief-mismatch literatures.]

#marker("2")
= Problem Setup & Factorial Intervention Framework
Consider a finite two-player zero-sum game with perfect recall, known chance laws and a fixed opponent. At an information set $I$, let $b_0$ be the posterior over compatible hidden histories and $b_1$ the posterior computed from the fitted opponent’s past action probabilities. The player’s own sequence probability is constant across those histories and cancels in Bayes’ rule. Use positive support wherever we condition.

== Two uses of a model
For a fixed action and own continuation $rho$, let $r_j$ list expected returns across hidden histories under true ($j=0$) or fitted ($j=1$) future responses. The simulator mean is $Q_(i j)^rho (I,a)=b_i^top r_j$. We integrate over hidden histories before maximizing. Each cell defines an intervention at every decision. The two mixed cells (`10` and `01`) require access to the true opponent and serve solely as offline diagnostics rather than deployable methods.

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

#marker("3")
= Theory: Error Interaction, Non-Identifiability, and Finite-Sample Limits
== Two harmless substitutions can reverse the budget effect
Fix a root and continuation. Write $delta b=b_1-b_0$ and $delta r=r_1-r_0$ for changes in belief and conditional action return. The error in the model’s estimate separates into two first-order terms and an interaction,
$ Q_(11)-Q_(00)=(delta b)^top r_0 + b_0^top delta r + (delta b)^top delta r. $
The first two terms can vanish even when the third changes the preferred action. More strongly, a planner can fail to detect either single substitution from its entire vector of sample returns.

#result[*Theorem 1 (interaction and strict reversal).* For fixed continuation,
$ abs(Q_(11)-Q_(10)-Q_(01)+Q_(00)) &= abs((delta b)^top delta r) \
 &<= "TV"(b_0,b_1) "span"(delta r) <= 2 "TV"(b_0,b_1) norm(delta r)_infinity. $
Both inequalities can be tight in one game. With a single fixed simulator, cells 00, 10 and 01 can have identical sampled return-vector and recommendation laws at every count (even while hidden histories differ). Whenever $ceil(n_1/2)<ceil(n_2/2)$, true expected payoff strictly increases in those three cells and strictly decreases in 11 under independent Flat MC with fair ties.]

The witness has a public signal and two hidden independent signs. At either signal the player may Stop for one half or Play for the indicator of an observed opponent move. A belief error changes the weight on the second sign. A response error changes the payoff predicted for the same sign. Individually each change integrates to zero. Together they shift the Play mean from above Stop to below it.

#let example = theory.p6.play_by_odd_samples
#tab(5, [Play probability ↑], [1 draw], [3 draws], [7 draws], [15 draws],
  ..(("00, 10, 01", "27/50"), ("11", "23/50")).map(((label,q)) => (label, ..("1","3","7","15").map(n => f4(example.at(q).at(n))))).flatten())
#note[*Table 2.* Independent samples per action. At the parameters in Appendix A the simulated win probabilities are 0.54 and 0.46 respectively. Execution always faces a win probability of 0.54. The two rows have opposite slopes because joint misspecification in 11 flips the simulated Play mean below 1/2 while 00, 10 and 01 share mean 0.54.]

The true return increases with the probability of Play. The table’s two rows therefore have opposite slopes even though the search procedure is identical. The proof uses a majority calculation, including the equality between each even count and the preceding odd count. In a game with multivalued payoffs a match of means alone need not imply the first row’s distributional equality.

The bound controls a single *mean* under a common continuation. Both the argmax over noisy estimates and changes in the distribution of visited states intervene before a payoff is realized. In particular, a four-cell contrast in closed-loop return can include changes in the agent’s own later actions. We keep these three objects separate throughout.

== What a single repair can and cannot restore
Assume the learner knows the rules, the observation partition and the simulator. It can experiment adaptively across hands, observe its own actions, all public opponent actions and rewards, and simulate from the common model. Define success of a single repair as restoring a positive return slope when the budget increases as in Theorem 1. This asks a different question from whether a repair increases return at one budget.

#result[*Proposition 1 (observational equivalence of repair signs).* In one game with four possible fixed opponents, draw $z=(x,y)$ independently afresh each hand from two fair signs. There is no showdown or terminal revelation of $z$. Every adaptive policy has the same transcript law in all four worlds. The collection of visible experiments identifies both true action values and the unique optimal move at either signal. Under a uniform prior on worlds, exact joint accuracy for the two mixed-cell signs is 25%, and marginal accuracy for either sign is exactly 50%. Even choosing just one module to repair restores a positive slope with probability exactly 50%.]

Set $u=(x,y,x y)$ and let the opponent send $s in {+1,-1}$ with probability $(1+s beta^top u)/2$. After Play the observable success probability is $1/2+s gamma^top u$. Stop pays one half. Use the same $hat(beta)=(.15,.15,.15)$ and $hat(gamma)=-hat(beta)$ in all worlds. Orthogonality gives $Q_(i j)=1/2+beta_i^top gamma_j$ for either signal, where subscript one selects a fitted coefficient.

#let worlds = (("A","−1, −1, 1","0, 0, 1","Either"),("B","1, 1, −1","1, 0, 0","Response"),("C","−1, −1, 1","−1, 0, 0","Belief"),("D","1, 1, −1","0, 0, −1","Neither"))
#tab(6, [World], [$5 beta$], [$5 gamma$], [$Q_(10)$ ↑], [$Q_(01)$ ↑], [Effective repair],
  ..worlds.map(((w,b,g,repair)) => {
    let q = theory.p7.cells.at(w).at("1")
    (w,b,g,q.at("10"),q.at("01"),repair)
  }).flatten())
#note[*Table 3.* Play probability at both signals. The true Play mean is 0.54 and the fitted mean is 0.4325. Repairing the response leaves the fitted belief in 10. In World D both single repairs fail. The labels A–D match the archived receipt and Appendix A.]

*Decision problem.* After observing the transcript, a maintainer chooses exactly one of two oracle services. Each costs one unit, the entire budget. The service replaces the selected module by truth and leaves the other fixed. The planner and its action interface are locked. No pre-deployment queries of either service are available. For action $j in {10,01}$ the loss in world $w$ is $bold(1){V_j^w (n_2)-V_j^w (n_1)<=0}$. A maintainer who knows the world incurs Bayes risk $1/4$, because only World D is unsalvageable. Every transcript-based choice has risk $1/2$, hence excess risk $1/4$. Directly choosing Play would solve a different, unconstrained problem.

The learner can estimate the real value of Play by trying it at both signals. For a fixed policy, the chance of observing any given visible outcome depends only on the frequency of Play and its true mean. Thus even a player who knows the best action cannot use its transcript to distinguish rows of Table 3. A choice between the two repairs still matters when only one component can be replaced. Changing the signal process would also change how the responses are weighted.

This impossibility depends on the observation protocol. Revealing the hidden signs at termination, reusing a persistent type across hands, or granting an oracle that evaluates the mixed cells would change the experiment. The next result asks exactly which observed frequencies distinguish opponent plans under a specified protocol.

== A credited identification criterion
Let $y$ list opponent sequence realization weights in a finite perfect-recall game. Each visible terminal outcome or prefix has probability linear in $y$ once chance and the collection policy are fixed. Stack those linear maps over allowed loggers in $M$. In particular, all possible active experiments in Proposition 1 leave the four opponents in a common observation fiber.

#result[*Proposition 2 (Nguyen et al., Eq. 7; Guo, App. A.5, Prop. 4).* Let $Y={y>=0: E y=e}$. Ordinary flow constraints admit a fully mixed strategy positive on every legal sequence; delete structural zeros only if extra support restrictions in $E$ force them. A target is identified globally over $Y$ exactly when it is constant on each nonempty fiber $Y ∩ {y:M y=m}$. For a linear target $C y$ this is equivalent to
$ ker [E;M] subset.eq ker C, quad "rank"[E;M;C] = "rank"[E;M], $
where brackets stack rows. At a given boundary point $y_0$ only feasible differences $d$ with $y_0+d in Y$ and $M d=0$ count.]

The criterion is due to the cited work. Our use is the four repair labels of Table 3 and the explicit card-removal blocks below. For a nonlinear target such as a hybrid recommendation, a change along a payoff-null direction needs its own demonstration; Table 3 supplies one. Full rank of the stacked flow and observation rows suffices for the plan and for behavior at positive parent reach.

== Passive identification across public streets
Deal a uniformly shuffled deck without replacement to two players with one private card each. Public cards form a fixed ordered prefix of the remaining chance sequence, observed only on paths that reach the street. Policies depend on ranks, public cards and observed actions. Use independent hands, a stationary opponent and a fixed logger with known positive sequence factors for every active own rank at each target prefix. Mask opponent cards *and payoffs on every hand*.

#result[*Theorem 2 (passive identification without replacement).* Conditional on the public cards under chance alone, let $m$ list the remaining rank multiplicities before removing either private card, $K$ the number of active ranks and $M=sum_j m_j>=2$. The opponent distribution given own rank and its inverse are
$ A(m)=(bold(1) m^top-I_K)/(M-1), quad A(m)^(-1)=bold(1) m^top-(M-1) I_K. $
Thus passive frequencies identify all next-action probabilities with positive opponent parent reach. For uniform multiplicities and $K>=2$, $kappa_2 (A)=M-1$. A single active rank has condition number one.]

*Proof sketch.* Exchangeability leaves $m_j-bold(1)[i=j]$ copies of rank $j$ after the logger holds $i$. With $U=bold(1) m^top$ we have $U^2=M U$. The matrix $A(m)=(U-I)/(M-1)$ is a rank-one update of $-I/(M-1)$; the Sherman–Morrison formula, equivalently direct multiplication using $(U-I)(U-(M-1)I)=(M-1)I$, gives the displayed inverse. With uniform counts the matrix is symmetric, with eigenvalues $1$ and $-1/(M-1)$ on the constant direction and its orthogonal complement. For ordered public history $c$ let $d_i$ be its chance-only probability given own rank. On active rows $d_i>0$, so the joint block $K_c="diag"(d)A(m)$ has inverse $A(m)^(-1)"diag"(d)^(-1)$. Dividing out logger reach leaves flows $K_c "diag"(w)p_a$. Invert each and divide by its positive sum over actions. The strong law and continuity give consistency. Appendix A gives the full argument.

*Leduc.* Deal from two copies each of J, Q and K. Before the board $m=(2,2,2)$, $M=6$ and $A=(2 bold(1)bold(1)^top-I_3)/5$, with $kappa_2=5$. After board rank $c$ the multiplicities are $(1,2,2)$ in board-first order, $A_c=(bold(1)m^top-I_3)/4$, $det A_c=1/16$ and $norm(A_c^(-1))_infinity=7$. Recording no opponent-card label is compatible with retaining every hand. Filtering for folded hands could discard terminal calls and bias the frequencies. On public MCCFR seed 1, independent enumeration recovered all #local.infos.len() rows across both seats with maximum error below $6.54 times 10^(-15)$.

A logger assigning zero probability to a required sequence loses the corresponding observation row. Adaptive collection needs its own coverage and convergence argument. Independent dice give identical rows $bold(1)bold(1)^top \/ k$ of rank one, so this particular inverse is unavailable; later public events or terminal labels can still carry information. This is exactly the chance channel of the one-die-per-player protocol used by #cite(<li2026certify>, form: "prose"), and it is why their dice evidence and the Leduc evidence are not interchangeable.

== How much information survives at finite reach?
For a binary opponent move write $theta$ for its probabilities across private types. With type-mixture matrix $A$ and observed row $i$, success has probability $(A theta)_i$. Even a full-rank mixture can leave some directions difficult to estimate. A rare row matters most when the inverse matrix amplifies its sampling noise.

#result[*Proposition 3 (local covariance and minimax error).* Let $A$ be known, invertible and row-stochastic. Either fix positive integer row counts $n_i=T pi_i$, or draw rows independently on each trial with known probabilities $pi_i>0$ and a null event of probability $1-sum_i pi_i>=0$. The observed design is parameter-independent. Outcomes given the rows are independent Bernoulli draws. Null trials are uninformative. Put $D="diag"(pi)$, $B=A^(-1)D^(-1/2)$ and $L=norm(B)_2$. At $theta_0=bold(1)/2$, locally unbiased estimators satisfy
$ "Cov"_0 (hat(theta)) ⪰ (B B^top)/(4T). $
For arbitrary estimators, including biased ones,
$ inf_(hat(theta)) sup_(theta in [1/4,3/4]^k) EE_theta norm(hat(theta)-theta)_2^2 >= 1/256 min(1,L^2/T). $]

*Proof of the risk bound.* Choose a unit left singular vector $u$ of $B$ for $L$. Then $norm(D^(1/2) A u)_2=1/L$. Take $theta_±=theta_0 ± h u$ with $h=min(1/4,L/(8 sqrt(T)))$. Explicitly, $x_i=h(A u)_i$ and $abs(x_i)<=1/4$. The two means differ by $2x_i$. For each observed row,
$ "KL"("Ber"(1/2+x_i) parallel "Ber"(1/2-x_i)) <= chi^2 = (2x_i)^2/(1/4-x_i^2) <= 64/3 x_i^2. $
Summing with fixed or expected counts bounds total divergence by $64T h^2/(3L^2)<=1/3$. Pinsker’s inequality gives total variation below one half. A nearest-point test must err at least one quarter of the time on average, incurring squared error at least $h^2$ on each error. Appendix A gives the covariance proof, attainability and scope of the rate.

*Scope.* This is a benchmark for a masked binary leaf with a known upstream reach $w$, no revealed labels or payoffs and no informative downstream observations. In the full policy problem $pi_i$ varies with $(M_c w)_i$ and upstream parameters enter both the design and the action likelihood; Section 5 also uses showdown labels. The benchmark therefore supplies no risk or payoff bound for those fitted policies. Its role in the diagnostic chain is to rule out asymptotic ambiguity at covered Leduc rows, not to predict the chip losses measured below.

*Oracle reduction for the second round.* At a reached prefix the actual channel is $A="diag"(K w)^(-1) K "diag"(w)$. Row probabilities include seat, rank, logger actions and $(K w)_i$. Fix any feasible positive $w$ at a last binary fold/call decision with masked labels and payoffs. Giving the true upstream $w$ to the estimator for free can only reduce minimax risk. The remaining observations supply no further information on this action. The oracle lower bound therefore applies when $w$ is unknown. Downstream observations or revealed cards can add information at other decisions.

#let noise = theory.noise.designs.first()
At $T=#noise.T$ with counts (8, 64, 64), the center variance in the worst direction is #f(noise.variance), against #f(noise.empirical) across #theory.noise.trials simulated repetitions. This motivates shrinkage. A covariance bound on unbiased estimates alone cannot predict a regularized planner’s chip loss.

== Mechanism transfer: a full-rank game with observed losses
Theorem 1 is an existence result about a single mean under a common continuation. Leduc is the complementary controlled field: its covered passive flows are invertible by Theorem 2, so a measured loss cannot be attributed to rank deficiency or to an unidentified opponent plan. What remains is finite data, restricted model classes, simulated continuation and policy selection.

The pure-interaction pattern is also an existence witness rather than the only route to degradation. Under aligned continuation in the large-budget window, a *single*-error cell already has a negative sign for MCCFR seed 101 (01: #plus(local.seeds.at("101").cells.at("01").aligned.delta) chips per hand), whereas the main panel’s matched-continuation 01 mean remains positive (#plus(v51-aligned.at("01").V)). Separately, under reference continuation on the four same-author public policies (three rules plus CFR+, §4.7), cell 01 is already negative for pair trap (#plus(v51-public.trap.large.at("01").first())), bet tempo (#plus(v51-public.tempo.large.at("01").first())) and polarised (#plus(v51-public.polar.large.at("01").first())); both 01 and 11 are negative in all three cases (with polarised 11 at #plus(v51-public.polar.large.at("11").first()) slightly less negative than 01), and bet tempo already degrades in 00. The experiments therefore separate single-component from joint degradation by intervention cell, not by a causal decomposition of one fitted system.

The three sections form an elimination chain. Section 3 fixes what a log can and cannot identify, and how much local information a covered leaf carries. Section 4 locates the losses in a full-rank game and shows that they concentrate at heavily visited decisions. Section 5 asks whether an allocation rule can exploit the same quantities, and answers with a joint estimator–opponent–access comparison.

#marker("4")
= Empirical Mechanism in Leduc Poker
== Small budgets attenuate improvement on the development panel
We use two-player rank-isomorphic Leduc in OpenSpiel @openspiel2019. The reference averages 1,000 iterations of counterfactual regret minimization (CFR) @cfr2007 with 5% legal-uniform smoothing. The library contains uniform, call-biased, raise-biased and reference play. Bias adds 0.70 to a legal preferred action on top of a 0.30 uniform component, reverting to uniform when unavailable.

We weight three families equally. The two CFR temperature variants split one share. A smoothed external-sampling MCCFR @mccfr2009 average after 10,000 iterations (seed 1) and a hand-written policy each receive another share. We report the fold stress case and two matched controls separately. Each opponent provides #run.batches independent batches of #run.hands_per_batch reference hands alternating seats. MAP selects the most likely library model under equal prior weights. We sum over hidden cards on folds and use revealed ranks at showdown. The choice stays fixed within a batch.

#tab(5, [Cell], [24 samples], [96 samples], [384 samples], [Change ↓],
  ..cells.map(c => (c, ..("24","96","384").map(n => f(scores.at("R"+c+"_"+n))), plus(scores.at("D"+c)))).flatten())
#note[*Table 4.* Exact finite-sampling regret in chips per decision (↓ better), averaged over the observed histories. Every cell improved. The fitted gain was smaller by #f(scores.H), with a fixed-panel Hoeffding interval of #ci(panel.H_hoeffding_95).]

#let effects(name,r) = (name, ..("D11","belief","response","interaction","H").map(k => f4(r.at(k))))
#tab(6, [Opponent], [$D_(11)$ ↓], [Belief ↓], [Response ↓], [Interaction], [$H$ ↓],
  ..names.enumerate().map(((i,n)) => effects(labels.at(i),run.opponents.at(n).scores)).flatten(),
  ..effects([*Family mean*],scores))
#note[*Table 5.* Belief and response subtract $D_(00)$ from $D_(10)$ and $D_(01)$ respectively. Interaction is the remainder of $H$. Only the first four opponents enter the family mean. Units are chips per decision; a positive $H$ means that truth-to-fit attenuation is harmful.]

#let loo = (("main","None"),("cfr","CFR"),("mccfr","MCCFR"),("handwritten","Hand-written"),("cfr_temp_0.5","CFR 0.5"),("cfr_temp_2.0","CFR 2.0"))
#tab(5, [Excluded family or opponent], [$H$ ↓], [$R_(11)$ ↑], [$A_(11)$ ↑], [Rule − random ↑],
  ..loo.map(((k,label)) => {
    let p = v51.panels.at(k)
    (label, f4(p.small.H), plus(p.reference.at("11").V), plus(p.aligned.at("11").V), plus(p.arms.original.vs_random.delta))
  }).flatten())
#note[*Table 6.* Leave-one-out recomputation of the three-family panel, with equal weight over the surviving families. $H$ is in chips per decision, $R_(11)$ and $A_(11)$ in chips per hand, and the last column is the rule minus a once-per-hand random mixture at equal mean simulations. Removing the hand-written opponent leaves $H=$ #f(v51-leave.small.H) #ci(v51-leave.small.H_hoeffding95), $R_(11)=$ #plus(v51-leave.reference.at("11").V), $A_(11)=$ #plus(v51-leave.aligned.at("11").V), and rule minus random $=$ #plus(v51-leave-arms.original.vs_random.delta); all three latter contrasts are positive.]

The fold stress case changes its sign when it is reported alone. Both that opponent and its uniform fit ignore rank, leaving the posterior unchanged. The response term accounts for the gap. Despite its steeper decline, fitted regret at 384 remains higher than under truth. Table 6 shows how much of the average depends on one family: removing the hand-written opponent halves $H$ but does not remove it, and turns the large-budget reference and aligned changes positive.

#let fit-local = evidence.local_effects.panel.at("11")
An average improvement also hides local harm. Taking signs before averaging over models and information sets, fitted regret increases on #pct(fit-local.harm_mass) of reference reach. Gross losses of #f(fit-local.gross_harm) are offset by gains of #f(fit-local.gross_benefit) chips per decision.

== A likelihood winner that plays poorly with more search
To separate uncertainty about the fit from search noise, we fix the population likelihood winner for the hand-written opponent. Uniform has the smallest visible-hand KL divergence and the largest greedy regret in the original library. Adding the row-wise average of the four models narrows the KL gap without changing the population winner.

#let models = ("uniform","call_biased","raise_biased","self_ref","slack_mix")
#let model-labels = ("Uniform","Call-biased","Raise-biased","Reference","Row mixture")
#tab(6,[Simulator],[KL (nats/hand) ↓],[$R(24)$ ↓],[$R(96)$ ↓],[$R(384)$ ↓],[$R(infinity)$ ↓],
  ..models.enumerate().map(((i,m)) => (model-labels.at(i), f4(hand.visible_KL_nats_per_hand.at(m)),
    ..("24","96","384").map(n => f4(hand.finite_regret.at(m).at(n))), f4(hand.greedy_regret.at(m)))).flatten())
#note[*Table 7.* KL per visible hand under reference collection and simple regret in chips per decision. The row mixture is an extra candidate. The greedy column uses the model’s exact maximizer.]

The distinction matters even with arbitrarily many fitting hands. Under repeated reference collection the posterior concentrates on a unique minimizer of the visible KL divergence (Berk 1966; Appendix B). The planner then samples from the wrong payoff distribution with increasing precision. A finite search can still choose an action that the fitted model ranks lower and the true opponent rewards more.

#let budget-row(n) = {
  let r = curve.at(str(n))
  (str(n), f(r.root_regret), f(r.gain_vs_greedy), f(r.loss_vs_greedy), f(r.closed_loop_chips))
}
#block(breakable: false)[
#tab(5,[Root samples],[Regret ↓],[Gain vs greedy ↑],[Loss vs greedy ↓],[Chips/hand ↑], ..search.budgets.map(budget-row).flatten())
#note[*Table 8.* Flat MC under joint substitution. Regret is chips per decision; return is chips per hand. Gains and losses split deviations from the uniform model’s greedy action by their true sign at each root. The return column integrates repeated planning over the entire hand.]
]

The best sampled regret on this grid occurs at 768. At larger budgets beneficial deviations become rarer. The difference between gross gains and gross losses shrinks, raising regret even as simulation error decreases. The identity $R_N-R_infinity=L_N-G_N$ and a Bernstein-form mixture certificate quantify this difference and its persistence in mixtures drawn once per hand (Appendix B).

*Remark (a correct simulator can still lose value).* For every $0<p<1/2$ there is a deterministic two-stage problem, with Stop paying one half and Enter offering actions paying one and zero, in which the reference selects one action with probability $p$. With $n=2m-1$ first-stage samples per action, entry has probability $q_n=F_n (p)$ from Appendix A, so $R_n=(1/2-p)q_n$ and the executed value is $V_n=1/2+q_n/2$. Both decrease in the odd count by the majority increment. Following the reference after entry would instead give $1/2-R_n$. This separates a *wrong continuation* from a wrong opponent: the simulator here is correct at every leaf. Classical rollout improvement compares an exact rollout with its base policy, a different pair of policies.

The comparison from 768 to 12,288 was selected after examining this curve. We fixed it before testing the next two planners. The smaller 24 to 384 comparison remains the sole prospective primary window in Appendix E.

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
#block(breakable: false)[
#tab(6,[Planner],[ΔV 00 ↑],[ΔV 10 ↑],[ΔV 01 ↑],[ΔV 11 ↑],[ΔR 11 ↓],
  [Flat MC], ..cells.map(c => plus(crossed.opponents.dev_handcrafted_v1.cells.at(c).reference.delta)),plus(flat-d),
  [Root-UCB1], ..changes("root"),plus(metric("root","regret").delta),
  [UCT], ..changes("tree"),plus(metric("tree","regret").delta))
#note[*Table 9.* Changes from 768 to 12,288 in chips per hand for $Delta V$ and chips per decision for $Delta R$. We integrate terminal paths for each sampled policy. The independent row draws have the expectation of fresh search because each row occurs at most once per hand.]
]

All three lose chips only in 11. Paired Bonferroni-adjusted intervals for fitted return are #ci(metric("root","chips").interval) for Root-UCB1 and #ci(metric("tree","chips").interval) for UCT. The corresponding regret intervals are #ci(metric("root","regret").interval) and #ci(metric("tree","regret").interval). The latter spans zero. Approximate 95% joint coverage concerns search noise in these four contrasts only.

== Separating a wrong opponent from a wrong continuation
Even a correct simulator can lose chips as its budget increases. Against uniform play, let $l,h$ denote low- and high-budget execution laws and $d_x (I)$ unnormalized reach under $x$. With equal seat averaging understood, define
$ F(x,y)=sum_I d_x (I) sum_a (h(a|I)-l(a|I)) Q_y (I,a). $
Replacing decisions in chronological order gives $Delta V=F(h,l)$. Each replacement has the high prefix and low suffix. Perfect recall makes the player’s prefix factor common within the information set. Insert $F(rho,rho)$ and $F(h,rho)$ to distinguish the initial gain, changed reach, and the effect of actually continuing with $l$.

#let original = evidence.replanning.scores.reference
#let aligned = evidence.replanning.scores.aligned
#let parts(name,r) = (name, ..("reference_gain","reach_shift","continuation_shift","sum").map(k => plus(r.decomposition.at(k))))
#tab(5,[Simulation],[Reference gain ↑],[Reach shift],[Suffix shift],[ΔV ↑],..parts("Reference",original),..parts("Aligned",aligned))
#note[*Table 10.* Uniform opponent and uniform simulator, Flat MC. Each entry is in chips per hand. The reference term uses raw reach. Regret in Table 4 normalizes within seats.]

Here the suffix shift alone outweighs the gain under reference play. Recomputing future actions to agree with execution reverses the decline. Alignment also improves the budget slope’s sign in the matched raise control. The effect changes with a misspecified opponent.

#let cross-row(label,r,mode) = (label, ..cells.map(c => plus(r.cells.at(c).at(mode).delta)))
#tab(5,[Opponent and suffix], ..cells.map(c => c + " ↑"),
  ..names.slice(0,4).enumerate().map(((i,n)) => {
    let r = crossed.opponents.at(n)
    (..cross-row(labels.at(i)+"   R",r,"reference"), ..cross-row(labels.at(i)+"   A",r,"aligned"))
  }).flatten(), ..cross-row("Family mean   R",crossed.panel,"reference"), ..cross-row("Family mean   A",crossed.panel,"aligned"))
#note[*Table 11.* High minus low return in chips per hand with reference (R) or aligned (A) simulation. Each fit is the modal rehearsal MAP. Both endpoints use the same opponent model.]

#let mc = crossed.opponents.dev_mccfr_1
For MCCFR 1, the change in budget effect from alignment is #plus(mc.G.at("11")) in 11. Its matched, belief, response and interaction contributions are #plus(mc.matched), #plus(mc.belief), #plus(mc.response) and #plus(mc.interaction). The last two terms are positive for the hand-written opponent. These policy comparisons share only the sign pattern with Theorem 1. Its distributional equalities would require a separate test.

== Where the losses occur across six public MCCFR seeds
We repeat the factorial intervention with a common fitted reference model. Each seed supplies a different true evaluation policy from the same solver family. For the aligned 11 comparison we charge each action its signed contribution
$ c(I,a)=1/2 d_h (I) (h(a|I)-l(a|I)) (Q_l (I,a)-max_b Q_l (I,b)). $
Centering fixes an action-level convention and leaves the sum at $I$ unchanged. Summing over all decisions gives the exact return change. We first aggregate actions at a decision, then sum the negative parts in magnitude to obtain gross loss. Positive contributions are retained separately.

#tab(8,size:8.8pt,[Seed],[A00 ↑],[A10 ↑],[A01 ↑],[A11 ↑],[Loss ↓],[Gain ↑],[Held ↑],
  ..seeds.map(s => {
    let row = loc.rows.at(s)
    (s,..cells.map(c => f4(local.seeds.at(s).cells.at(c).aligned.delta)), f4(row.gross_loss),f4(row.gross_gain),pct(row.held_coverage))
  }).flatten())
#note[*Table 12.* Effects in chips per hand. Held is the share of gross loss covered by the ten lowest mean contributions on the other five seeds. Seed 101 already deteriorates in 01.]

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

== Visitation and the difficulty of estimating a response
The two common decisions occur on a single betting line. Player zero holds J, checks, and faces a bet (I1). After a reraise and call, the public card is Q. The player checks and faces another bet (I19). At both decisions, sampling more often favors reraising. The first decision also changes how often the player reaches the second.

#let site(i,k) = {
  let rows = local.seeds.values().map(r => r.cells.at("11").aligned)
  let q = avg(rows.map(r => r.low.q.at(k) - r.low.q.at(k - 2)))
  let visits = ("low","high").map(m => f(avg(rows.map(r => r.at(m).reach.at(i)))))
  ("I"+str(i), ..("low","high").map(m => f4(rows.first().at(m).p.at(k))), ..visits, f(q), f(avg(seeds.map(s => contribution(s,i)))))
}
#tab(7,[Set],[Raise L],[Raise H],[Reach L],[Reach H],[Q gap ↑],[Net ↑],..site(1,4),..site(19,49))
#note[*Table 13.* Execution reach is conditional on the seat. Q gap subtracts folding from reraising under the low continuation. Net includes every action and the half weight for the seat. Net and Q gap are in chips per hand.]

To ask how well a passive logger might estimate the relevant response, we examine the public prefix immediately before the opponent’s latest move. A reference logger alternates seats for #raw.hands hands. We compute expected own-rank counts $n_i$ and the actual posterior matrix $A$ using the known opponent. Our diagnostic $1/sigma_"min"("diag"(sqrt(n))A)$ equals $L/sqrt(T)$ in Proposition 3. The fixed simulator in this analysis never fits these hypothetical logs.

#let profile(i) = {
  let ds = local.seeds.values().map(r => r.diagnostics.at(i))
  ("I"+str(i), ..range(3).map(j => fmt(avg(ds.map(d => d.counts.at(j))),n:3)), ..("kappa","noise","logger_count").map(k => fmt(avg(ds.map(d => d.at(k))),n:3)))
}
#block(breakable: false)[
#tab(7,[Set],[J],[Q],[K],[Condition ↓],[Weighted inverse ↓],[Visits ↑],..profile(1),..profile(19))
#note[*Table 14.* Average expected prefix counts by own rank, spectral condition number, weighted inverse norm and expected logger visits to the player’s decision. The last column concerns a later event than the first three columns.]
]

I19 has little data and a large penalty per mistaken raise. I1 has many more visits and a better conditioned channel. Its smaller per-action penalty accumulates into a larger net loss. Among the #worst.len() top-ten entries with a previous opponent decision, median high-budget reach is #f(med(worst.map(r => r.first()))) versus #f(med(diagnostics.map(r => r.first()))) across #diagnostics.len() comparable entries. Median weighted inverse norm is *lower*, #f2(med(worst.map(r => r.at(1)))) versus #f2(med(diagnostics.map(r => r.at(1)))).

Proposition 3 measures estimation difficulty. The contribution identity also depends on the change in choice probabilities, visitation and the payoff gap. A rule based on ill-conditioning alone can overlook expensive mistakes near the start of play. We therefore tested a rule that estimates all three decision quantities from the available history.

== Separately specified public policies
The development panel and its hand-written opponent were inspected before the estimator comparison. To test whether the large-budget loss is a property of that composition, the same authors added four public policies in a separate namespace after inspecting the development panel: one CFR+ average policy and three rule policies. CFR+ averages 1,000 iterations. *Pair trap* favours check-raising a made pair, *bet tempo* responds to the preceding betting tempo irrespective of cards, and *polarised* bets a J/K range while checking Q. All four use 5% legal-uniform smoothing, 128 batches of 256 hands, and share no table with the earlier hand-written policy. This gives 131,072 new development hands.

#let public-row(n,label) = {
  let p = v51-public.at(n)
  (label, f4(p.H), ..("00","10","01","11").map(c => plus(p.large.at(c).first())), plus(p.rule.vs_random.delta), str(p.counts.over))
}
#let public-mean(c) = v51-public-names.map(n => v51-public.at(n).large.at(c).first()).sum()/v51-public-names.len()
#tab(8,size:8.6pt,[Opponent],[$H$ ↓],[ΔV 00 ↑],[ΔV 10 ↑],[ΔV 01 ↑],[ΔV 11 ↑],[Rule − random ↑],[Over cap /128],
  ..v51-public-names.enumerate().map(((i,n)) => public-row(n, v51-public-labels.at(i))).flatten(),
  [Equal weight], f4(v51-public-H), ..("00","10","01","11").map(c => plus(public-mean(c))), plus(v51-public-panel.original.vs_random.delta), str(v51-public-over)+" / 512")
#note[*Table 15.* Public stress suite. $H$ and the large-budget columns are in chips per decision and chips per hand respectively. Each row uses its own modal fit for the large window and a refit for the rule; the last row weights the four policies equally. Over cap counts batches whose true expected cost exceeds the predicted limit.]

The equal-weight mean attenuation is #f(v51-public-H) chips per decision, the large-budget change is #f(v51-public-V11) chips per hand, and the rule still gains #plus(v51-public-panel.original.vs_random.delta) over its matched random mixture. It nevertheless exceeds its predicted cost in #v51-public-over of 512 batch-policy pairs. The 01 cell is already negative for the trap, tempo and polar policies; the tempo policy ignores private cards (so 00 equals 10 and 01 equals 11 with zero belief interaction) and already degrades in 00. The CFR+ opponent improves in every cell.

Two conclusions follow. The negative large-budget result is not an artefact of the single hand-written opponent: three separately specified same-author rule policies reproduce a large-budget loss under the same modal MAP fit (with polarised 11 slightly less negative than 01). At the same time, the pure-interaction pattern of Theorem 1 is not the only route, because single-error cells already change sign. A claim that joint substitution is *necessary* for degradation would be false on these logs. What survives is the weaker and empirically supported statement that a candidate ensemble can agree on an increase whose realized value is negative, and that the sign depends on the estimator, the opponent mixture and where execution actually visits.

#marker("5")
= Why Adaptive Budgeting Fails Under Finite History
Can a player choose where to spend simulations before it knows the true opponent? We fit a regularized model from #raw.hands visible hands, alternating the roles of two folds for prior selection and estimation. Starting at 768 samples everywhere, the rule upgrades one decision at a time to 12,288. It recomputes reach and future values, requiring a positive predicted gain and an expected whole-hand cost within 12,288 under all five candidates. In the original rule the candidates are the two priors, two fits and their mean fit. Appendix C gives the algorithm and ablations.

The seven development opponents and five sensitivity seeds contribute #raw.batches fresh batches each, or 393,216 fitting hands in total. We keep the original family weights and report the additional seeds separately. All methods use the same histories within a comparison.

#let allocation-row(label,v) = (label,f(v.first()),f2(v.at(1)),f(v.at(2)))
#tab(4,[Allocation with the original fit],[Chips/hand ↑],[Samples/hand],[Root regret ↓],
  ..allocation-row("Adaptive",means.adaptive), ..allocation-row("Fixed 1,536",means.at("1536")),
  ..allocation-row("Random endpoints",trial.random.metrics), ..allocation-row("Best constant mixture",trial.constant.metrics),
  ..allocation-row("Best with round schedules",trial.round.metrics))
#note[*Table 16.* The random baseline chooses the high table with probability #f(trial.random.rate) before play, matched retrospectively to actual mean simulations. Both optimized mixtures use true panel averages. The fixed 1,536 rule needs neither quantity.]

*The original allocation loses value.* Relative to random endpoints the change is #f(trial.random.delta) chips per hand, with a paired 95% bootstrap interval of #ci(trial.random.percentile95). The fixed 1,536 row also wins more while spending fewer samples. Including fitting, planning and selection, adaptive precomputation costs #fmt(dev.main_cpu_per_fit,n:3) CPU seconds per batch versus #fmt(dev.constant_cpu_per_fit.at("1536"),n:3) for fixed 1,536. Actual expected cost exceeds the predicted cap in #dev.over_cap/#dev.total development batches and #sens.over_cap/#sens.total sensitivity batches.

*Agreement can be misleading.* Against the hand-written opponent the mean of the within-batch minimum predicted gain over the all-low table is #plus(replay.min_candidate_gain). Every candidate predicts an improvement in every batch. All #replay.negative_batches/#raw.batches batches lose, averaging #f(loss.delta) #ci(loss.percentile95). Both folds always choose uniform as prior, so candidate agreement includes duplicate opinions. Replaying upgrades in order gives #plus(replay.round_one.at(3)) in round one and #plus(replay.round_two.at(3)) in round two. Four decisions (#four.map(str).join("/")) account for #pct(share) of gross losses. Each involves reraising with J against a Q board or Q against a J board after two first-round checks.

*Estimation and allocation differ.* Across the seven opponents, only #f2(dev.covered_of_96) of 96 public prefixes per fold on average cover all three rows. This illustrates the gap between Theorem 2 and Proposition 3. On the main panel, local shrinkage minus fixed $kappa=20$ gives #plus(trial.paired.at("adaptive-fixed").delta) chips per hand. Removing showdown labels costs #f(trial.paired.at("adaptive-masked").delta). At fixed high budget the regularized fit gains #plus(trial.paired.at("12288-map_12288").delta) over library MAP, but reference regret falls #pct(reduction), below the 10% development threshold.

Because the ensemble collapses onto one prior and the realized cost exceeds its own cap, the negative result invites a narrower explanation: the discrete library, not the allocation idea, may be at fault. The next subsection replaces the estimator while keeping the histories, budgets, selection rule and cost cap fixed.

== Three estimators on the same histories
Arm A replaces the four-model library with a continuous model. Each row receives a Dirichlet prior with total pseudo-count two, so MAP parameters are $1+2/k$ over $k$ legal actions, followed by three EM steps. Its five candidates are the two alternating fold fits, one seat-stratified ordinary bootstrap fit per fold, and the mean of the original pair. Arm B keeps those five candidates and mixes every row halfway toward the smoothed CFR blueprint, including the planning model. Every candidate therefore has full support and B has no restricted-game solve or safety certificate; it is a conservative modeling heuristic, not a certified response. Both arms share the uniform Dirichlet smoothing prior (while opponents and the CFR blueprint retain 5% smoothing), the two endpoint budgets and the same greedy selection rule.

Table 17 compares all three arms on the identical 896 archived batches. For context, at fixed 12,288 simulations the original shrinkage fit beats library MAP by #plus(trial.paired.at("12288-map_12288").delta) chips per hand, while fixed 1,536 uses about #pct(fixed-1536-savings) fewer simulations than the original adaptive mean.

#block(breakable: false)[
#tab(6,size:8.8pt,[Estimator],[Adaptive (chips/hand) ↑],[Samples/hand],[Rule − random ↑],[Rule − fixed 1,536 ↑],[Over cap /896],
  ..v51-arm-names.enumerate().map(((i,a)) => {
    let m = v51-main.at(a)
    (v51-arm-labels.at(i), f(m.means.adaptive.first()), f2(m.means.adaptive.at(1)),
      plus(m.vs_random.delta), plus(m.vs_fixed.delta), str(v51-counts(a)))
  }).flatten())
#note[*Table 17.* Chips per hand, samples per hand and paired contrasts on the 896 archived batches; 10,000-replicate paired 95% bootstrap intervals are reported in the text. The fourth column compares each arm with its own once-per-hand random mixture at equal realized cost; the fifth with the same arm at a fixed 1,536 samples. The last column counts batches whose true expected cost exceeds 12,288.]
]

Three patterns stand out. First, the continuous refit does not rescue the rule: Arm A returns #f(v51-main.A.means.adaptive.first()) chips per hand and still changes by #plus(v51-main.A.vs_random.delta) #ci(v51-main.A.vs_random.percentile95) against its matched random mixture, with #v51-counts("A") overspent batches. Without blueprint regularization, an unstructured Dirichlet prior of total strength two on sparse 256-hand logs overfits near-equilibrium solvers (MCCFR 1, CFR 0.5) and underfits rarely visited rows, motivating Arm B. Second, blueprint shrinkage changes the sign on this panel: #f(v51-main.B.means.adaptive.first()) chips per hand, a gain of #plus(v51-main.B.vs_random.delta) #ci(v51-main.B.vs_random.percentile95) over random and #plus(v51-main.B.vs_fixed.delta) over its own fixed 1,536 row. Third, neither repair is free. Both continuous arms underestimate post-upgrade reach expansion on sparsely observed branches, overspending the cap in #v51-counts("A") and #v51-counts("B") batches. Moreover, Arm B’s near-parity with the *original* rule at a shared mean cost—#plus(v51-main.B.shared_vs_original.delta) #ci(v51-main.B.shared_vs_original.percentile95), versus #plus(v51-main.A.shared_vs_original.delta) #ci(v51-main.A.shared_vs_original.percentile95) for A—masks severe opponent-level cancellation: B gains #plus(v51-handwritten.B.means.adaptive.first() - v51-handwritten.original.means.adaptive.first()) chips per hand on the hand-written opponent, yet once that opponent is removed it trails the original rule by #plus(v51-leave-arms.B.shared_vs_original.delta) #ci(v51-leave-arms.B.shared_vs_original.percentile95) at shared cost and its gain over random shrinks to #plus(v51-leave-arms.B.vs_random.delta) #ci(v51-leave-arms.B.vs_random.percentile95). These shared-cost interpolations use realized costs and true returns after the fact.

The reversal counts locate the change more precisely. On the hand-written opponent, the five candidates all predict a positive gain and the realized batch loses in 128 of 128 batches for the original rule, 38 for A and 0 for B. Summed over the seven opponents the counts are 166, 307 and 103. All five candidates are distinct in A and B, so the B repair is not an artefact of duplicate opinions. Its predicted minimum gains on the hand-written opponent average #plus(v51.counts.dev_handcrafted_v1.B.min_prediction), against a realized gain of #f(v51-handwritten.B.means.adaptive.first() - v51-handwritten.B.means.at("768").first()) over the all-low table, making the minimum prediction slightly conservative on average there, yet 103 reversals remain across the other six opponents (75 on MCCFR 1 and 28 on raise-biased).

== What the ablation isolates, and what it does not
The joint ablation changes the prior, its strength, the candidate composition and, in B, the planning model. It therefore cannot attribute the improvement to a single factor. What it does establish is weaker and sufficient for the claim: two natural repairs of the estimator move the realized sign in opposite directions on identical histories, and one of them removes the unanimous-candidate reversal without eliminating cap violations. The original rule's failure is thus neither a universal barrier nor a pure artifact of its library.

The core claim of the paper follows. *With finite histories, candidate-model agreement does not guarantee a search gain; we observe sharp sign heterogeneity across the estimator, the opponent mixture and the distribution of execution access.* The leave-one-out panel (Table 6) and the public suite (Table 15) supply the opponent-composition half of that sentence; the three arms supply the estimator half; the access half is the concentration of loss at heavily visited decisions in Section 4.

== Scope boundary: pre-specified neural and NFSP null check
Before committing to a full multi-family neural benchmark, we executed a pre-specified two-stage development screen (ruling frozen 15 December 2026; primary revealed-showdown matrix executed 17 December 2026 at audited Git revision `724dd77`) on two larger OpenSpiel games: 6-rank, 2-suit limit Leduc (`universal_poker`, 4,032 physical and 1,116 rank-isomorphic information sets) and six-sided single-die Liar’s Dice (`liars_dice`, `reset-face`, 24,576 information sets). In Stage 0 (CPU-only preflight), extended-precision numerical recovery confirmed Theorem 2 on 6-rank Leduc: the round-1 rank-isomorphic block has $kappa_2=11$ and inverse column-norm squared $101$ (physical 12-card block: $111$), with passive recovery errors $<= 1.1824 times 10^(-16)$ in round 1 and $<= 2.3918 times 10^(-16)$ in round 2 across covered prefixes, alongside an independent verification of all 1,320 showdown payoff rules. On six-sided Liar’s Dice, Stage 0 verified a rank-one initial chance-mixing channel and zero information-state tensor collisions (Appendix D).

In Stage 1 (capped at 4 A40 GPU-hours), we fixed the reference continuation $rho$ to a 5%-smoothed 1,000-iteration CFR+ blueprint @tammelin2014solving in each game, trained two domain-separated Neural Fictitious Self-Play (NFSP) opponents @heinrich2016deep per game (opponent IDs 31001 and 31002, 4,096 episodes, 5% legal-uniform smoothing; both RL and reservoir SL heads updated with finite final losses and distinct frozen hashes), and fitted two neural predictors from scratch on 16 independent 256-hand revealed-showdown histories per opponent (64 distinct training batches shared across capacities, 128 fits total; AdamW, learning rate $10^(-3)$, batch size 64, 20 epochs, exact visible-trajectory marginal NLL): *S* (2-layer 64-unit ReLU MLP over information tensors and legal masks) and *M* (1-layer 128-unit GRU over strictly causal prefix tokens). One fixed 256-hand held-out validation set per game and opponent (4 sets total) reports NLL only and never selects models.

To distinguish this pre-specified Stage 1 screen from the earlier 3-rank Leduc small ($24 arrow 384$) and exploratory large ($768 arrow 12,288$) windows, we evaluate Flat MC at total root budgets $N in {64, 256, 1024}$ with $D_(i j) = R_(i j)(1024) - R_(i j)(64)$, $H = D_(11) - D_(00)$, $I = D_(11) - D_(10) - D_(01) + D_(00)$, and closed-loop $Delta V_(i j) = V_(i j)(1024) - V_(i j)(64)$. When $k$ legal actions do not divide $N$, the remainder is allocated uniformly without replacement across distinct actions; ties among sample means are broken uniformly at random over 256 recommendation draws per information set, and given the resulting policy table the tree projection is exact. Units are chips per decision ($R, D, H, I$) and chips per hand ($V, Delta V$) in 6-rank Leduc, and $± 1$ payoff units per decision and per hand in six-sided Liar’s Dice; the two games are never pooled. Within each configuration, 10,000-replicate within-seed paired bootstrap (seed 31099, equal weight on both opponents) forms 95% percentile intervals conditional on these specified opponents.

Both engineering gates passed on the bound NVIDIA A40 (#f2(p2s1.budget.lock_elapsed_seconds) s locked wall time, #f4(p2-gpu-hours) GPU-hours, ~298 MiB peak VRAM): full-infoset CPU/GPU FP32 probability parity held within $1.1921 times 10^(-7) <= 10^(-5)$ across all four configurations, and batched forward plus legal normalization (including H2D/D2H transfer and synchronization at batch size 1,024) achieved an aggregate sum-of-medians speedup of #f4(p2-speedup)$times$ ($>= 3.0 times$; #f4(p2-cpu-sum-ms) ms CPU vs. #f4(p2-gpu-sum-ms) ms GPU). Per-configuration speedups were #fmt(p2-speedup-of("univ_6r2s:S"), n: 3)$times$ (Leduc S), #fmt(p2-speedup-of("univ_6r2s:M"), n: 3)$times$ (Leduc M), #fmt(p2-speedup-of("liars_dice_1x6:S"), n: 3)$times$ (Dice S) and #fmt(p2-speedup-of("liars_dice_1x6:M"), n: 3)$times$ (Dice M), so only the aggregate ratio and the two GRU configurations exceeded $3 times$.

However, as Table 18 shows, none of the four configurations triggered the pre-specified $H$ or $I$ effect gate ($delta = 0.005$ chips/decision in poker, $0.002$ units/decision in dice, requiring either lower 95% bound of $H > 0$ with $H >= delta$ or 95% interval of $I$ excluding zero with $abs(I) >= delta$), and all four configuration means for closed-loop $Delta V_(11)$ were strongly positive.

#let p2-row(idx) = {
  let k = p2-cfg-keys.at(idx)
  let g = p2s1.results.at(k).gate
  (
    p2-cfg-short.at(idx),
    plus(g.H.mean) + " " + ci(g.H.ci95),
    plus(g.I.mean) + " " + ci(g.I.ci95),
    plus(g.dV11.mean) + " " + ci(g.dV11.ci95),
    if g.passes_effect_gate { "Pass" } else { "Fail" },
  )
}
#block(breakable: false)[
#tab(5, size: 8.5pt, [Config], [$H = D_(11)-D_(00)$ (95% CI)], [$I$ interaction (95% CI)], [$Delta V_(11)$ (95% CI)], [Gate],
  ..range(4).map(i => p2-row(i)).flatten())
#note[*Table 18.* Pre-specified Stage 1 A40 development screen (`724dd77`, revealed showdowns; `Leduc`: 6-rank Leduc, `Dice`: Liar’s Dice (1,6); `S`: 2-layer 64 ReLU MLP, `M`: 1-layer 128 GRU; 2 NFSP opponents $times$ 16 shared 256-hand batches; Flat MC $N = 64 arrow 1024$; 10,000-replicate within-seed paired bootstrap, conditional on these opponents). Gate tests $H$ or $I$ against $delta=0.005$ (poker) / $0.002$ (dice); all four fail while mean $Delta V_(11)$ is positive. Per-cell means and NLL diagnostics appear in Tables D.5a–b.]]

Across all 16 configuration-by-cell 32-batch means, raising the root budget from 64 to 1,024 reduced reference simple regret monotonically ($D_(i j) in [$#f(p2-min-D), #f(p2-max-D)$]$) and increased mean closed-loop return ($Delta V_(11)$ means from #plus(p2s1.results.at("univ_6r2s:S").gate.dV11.mean) to #plus(p2s1.results.at("liars_dice_1x6:M").gate.dV11.mean)). At the individual batch level, 511 of 512 batch-by-cell endpoint differences were positive while one batch in Leduc M (`31001`, replicate 6, cell `11`) showed a small non-monotone dip ($V: 1.96143 arrow 1.99410 arrow 1.95637$, $Delta V_(11) = -0.00506$). At high budget ($N=1,024$) every fitted-cell mean had higher absolute regret than truth cell `00` (e.g., $R_(11)(1024)=0.03607$ vs. $R_(00)(1024)=0.00971$ for Leduc M), whereas at $N=64$ Dice S cell `10` averaged slightly below `00` (#f(p2-dice-s-r10-64) vs. #f(p2-dice-s-r00-64)). Following our pre-specified stop rule, we permanently closed Stage 2 without spending its unused 16 GPU-hour cap. This is a pre-specified development screen—not an external confirmation or an equivalence proof that all four interactions vanish—yet it establishes a concrete scope boundary: joint-error search degradation is not an automatic consequence of neural opponent modeling in larger games.

#marker("6")
= Related Work, Limitations, and Conclusion
== What is identified by earlier results?
*Placement and effort.* #cite(<almamun2026when>, form: "prose") cross an own-action prior with tree placement under time limits; our first switch instead perturbs the posterior over hidden histories, fixed sample counts remove latency, and Theorem 1 equates three complete sampling laws. #cite(<chen2026planning>, form: "prose") show in PushT world-model planning (§4, Table 3) that increasing optimization updates (4, 8, 12) at the single solve following a fixed ten-command prefix—with subsequent solves held at 8—can lower task success (9/16 to 7/16) while improving surrogate cost; their manipulated variable is optimization effort rather than an opponent belief/response split. #cite(<nguyen2024lookahead>, form: "prose") give a direct precedent for lookahead pathology in adversarial trees, and #cite(<kingston2026instrumenting>, form: "prose") score stated hidden-state beliefs and action quality of language-model agents at every node of imperfect-information games as behavioral diagnostics without counterfactual belief/response swaps or budget scaling. Because search pathology and offline–online mismatch have these direct precedents, our contribution is restricted to the fixed-Flat-MC two-use interaction and its repair-identifiability boundary.

*Equivalence and estimation.* #cite(<nguyen2026scalable>, form: "prose") relate realization weights to observation probabilities, establish convergence under coverage and likelihood conditions, and control response regret when utility is observed. Proposition 1 leaves the optimal action identified even with exact observational equivalence; the remaining ambiguity concerns the signs of counterfactual repairs. #cite(<guo2026safe>, form: "prose") gives all-policy indistinguishability and linear residual criteria. We use these ideas directly. Our specific results are the four different repair labels and the explicit passive Leduc blocks with all showdown labels masked. Guo’s reveal probes and adaptive testing bounds address a different observation design.

*Consistency and identifiability.* #cite(<ganzfried2026consistent>, form: "prose") obtains posterior concentration and almost-sure convergence of global MAP estimates under a fixed realization plan, a prior with parameters at least one, injectivity of the observation map and a positive limiting lower frequency for each collection action. Proposition 1 is a failure of the first substantive condition for the *signs of two repairs* while both action values remain identified. Theorem 2 is a constructive converse for one full-support logger: covered passive flows are invertible and no exploration schedule is required for population recovery.

*Which component is modeled?* #cite(<ge2024safe>, form: "prose") use estimates of entry reach in OX-Search while protecting against optimal replies inside the subgame. #cite(<milec2025adapting>, form: "prose") incorporate a given opponent beyond a depth limit to compute a restricted Nash response under a portfolio condition. #cite(<johanson2007computing>, form: "prose") define the restricted Nash response and prove its safety property; #cite(<johanson2009data>, form: "prose") give the confidence interpretation $n/(s+n)$ under bounded-strength independent Dirichlet priors; #cite(<ganzfried2015safe>, form: "prose") develop safe exploitation with an end-of-game private-information rule. We assess the finite sampling law when errors can enter at both the belief and the response. We provide no exploitability guarantee.

*Safe exploitation and certification.* #cite(<li2026certify>, form: "prose") schedule restricted responses and certify detection validity and loss for the deployed strategy. Their budget variable is evidence for deviation; ours counts simulations given a fixed fit, and our cap is a mean-cost cap rather than a worst-case payoff certificate. Their Leduc, Liar’s Dice and five-rank study also reports confirmation starvation: few diffuse opponents are confirmed as the horizon grows. Our secondary Liar’s Dice experiment in Appendix D.1 uses one three-sided die per player (and §5.3 / Appendix D.5 separately tests a six-sided single-die game), whose initial chance-mixing channel is rank one by Theorem 2, so we treat both as protocol contrasts rather than replications. #cite(<ganzfried2022multiplayer>, form: "prose") study repeated multiplayer Kuhn poker with partial private observations and posterior opponent modeling, #cite(<li2026multiplayer>, form: "prose") analyse multiplayer resolving, and #cite(<brown2017safe>, form: "prose") and #cite(<park2026robust>, form: "prose") treat nested subgame safety and belief mismatch. Those estimands differ from the budget slope of a fixed two-player fit and further limit generalization beyond two-player settings.

*Neural modeling and allocation.* #cite(<caen2026stratformer>, form: "prose") train a neural opponent model and report opponent-specific exploitation signs, including negative average returns against some passive and over-calling mid-level policies (e.g., `passive_mid` and `over_caller_mid`). Our original 3-rank Leduc panel reports the same kind of opponent heterogeneity without a neural model, while §5.3 tests neural MLP and GRU predictors on two larger games without benchmarking against StratFormer or GTO baselines. #cite(<kroer2015limited>, form: "prose") characterize commitment with limited lookahead, a direct precedent for decision-making under bounded search. #cite(<hay2012selecting>, form: "prose") give net metalevel value as expected terminal value minus computation charges; #cite(<tuisov2026search>, form: "prose") separates information gain from terminal decision value; #cite(<wan2024additive>, form: "prose") allocate draws across ranking-and-selection scenarios. A history-conditioned greedy upgrade is one specific allocation policy among these alternatives, and we claim no allocation optimality.

*From prediction to choice.* Poker likelihood models @southey2005bayes already separate game dynamics from opponent strategies under partial observation with non-showdown hands, so marginalizing hidden cards from play logs is background rather than a contribution. #cite(<kubicek2025lamir>, form: "prose") learn abstracted models directly from interaction for test-time look-ahead reasoning in imperfect-information games, and #cite(<nashdreamer2026>, form: "prose") study decentralized model-based reinforcement learning in zero-sum imperfect-information games, documenting identifiability barriers and impossible chance hallucinations (such as violating card removal in Leduc); our setting holds the chance rules exact and isolates errors in a fitted opponent strategy across belief inference and simulated replies. The value-equivalence principle @grimm2020value shows that distinct dynamics models can be equivalent for a given planning objective, and #cite(<voelcker2025calibrated>, form: "prose") analyze calibration failures in specific value-aware surrogate losses such as the MuZero loss; while misspecified posterior concentration @berk1966limiting and adaptive selection bias @russo2016controlling explain logger and reuse effects. We reuse inspected policies across development diagnostics, keep budget windows explicit, and separate conditional sampling intervals from population claims.

== Limits of the evidence
Theorem 1 is an existence result. Leduc exhibits the sign reversal but has multivalued returns and changing visitation. We did not establish equality of the two single-error return laws there, and the public suite shows that single-error cells can degrade on their own. Theorem 2 concerns population recovery from one full-support logger with known sequence factors; it does not cover adaptive collection, zero-reach rows or finite-sample rates. Proposition 3 is a benchmark for a masked binary leaf with known upstream reach. None of these results implies that a particular regularizer must fail.

The samples used to choose a model, the simulated trajectories used to select an action and the opponents in a panel are different sources of variation. The intervals in this study quantify the specified history or search randomness. Solver seeds share training code, and the hand-written diagnostic was selected after a pilot. The four public policies (three rule policies and one CFR+ average) were specified after inspecting the development panel; they are independent of its tables but not of its authors. We have no population sample of games or policies. In the secondary Liar’s Dice experiment the fitted small-budget gap changed sign across opponents, and all matched continuation checks gained value with more search. Its independent dice and reveal convention alter the observation channel (Appendix D).

The pre-specified Stage 1 neural development screen (§5.3) sharpens these limits. On 6-rank Leduc and six-sided Liar’s Dice with revealed showdowns, 256-hand histories and 4,096-episode NFSP opponents, neither MLP nor GRU predictors triggered the $H$ or $I$ effect gate (while one of 512 batch-by-cell closed-loop contrasts was slightly negative), and Stage 2 was permanently closed accordingly. That null screen is neither an external registration nor an equivalence proof across unseen opponents, masked showdowns, stronger distribution shift, or deeper adaptive tree search, but it rules out framing joint-error search degradation as a universal law across larger games and neural models.

This is a public development study. Every empirical receipt—including the pre-specified Stage 0 and Stage 1 P2 development receipts—is marked `DEVELOPMENT_ONLY` and carries `sealed_opponents_touched = false`. The independent protocol described in Appendix E has not been executed, and none of its reserved policies or author-isolated policies enters any number reported here. The Leduc large-budget comparisons, budget rule and four-policy suite are exploratory development analyses rather than prospective tests.

== Conclusion
A player can know which action wins while remaining unable to diagnose which simulator component to repair. When the dealing process supplies enough independent observations, the statistical question becomes how frequently those observations occur. The largest chip losses can still arise at common decisions. On identical histories, a continuous refit and a blueprint-shrunk refit move the realized sign in opposite directions; the shrunk ensemble removes a unanimous-candidate reversal but still overspends its own cost cap, and a separately specified, same-author public suite reproduces large-budget losses on three of four policies. Conversely, a pre-specified larger-game development screen with NFSP opponents and neural predictors passes hardware parity and aggregate speedup checks yet fails the $H$ or $I$ effect gate with positive mean closed-loop gains across all four configurations (and 511 of 512 batch-by-cell contrasts), permanently closing Stage 2. The practical distinction is between estimating an opponent accurately and predicting the value of changing a decision under the policy that will actually play the rest of the hand; across our experiments we observe sharp heterogeneity across the estimator, the opponent mixture, the game channel and execution access.

*Disclosure of Generative AI Use.* The author used generative AI tools, including OpenAI Codex/GPT, Anthropic Claude, Google Gemini, and xAI Grok, to assist with study design refinement, proof drafting and checking, literature comparison, implementation and review of experimental and verification scripts, numerical checks of the reported results, and manuscript drafting and revision. All experimental protocols, reported analyses, and final claims were directed and reviewed by the author, who takes full responsibility for the contents of this paper.

#marker("References")
#heading(numbering:none,outlined:false,level:1)[References]
#set bibliography(title:none,style:"springer-socpsych-author-date")
#block[#set text(size:9.5pt)
#bibliography(("../references/references.bib","../references/v5_references.bib","v5-methods.bib","v52-related.bib","v53-related.bib"))]
#set heading(numbering:"A.1")
#counter(heading).update(0)
#marker("A")
= Complete Proofs and Sampling Assumptions <app-A>
== Proof of Theorem 1
Since $(delta b)^top bold(1)=0$, subtract the midpoint of the extreme entries of $delta r$ from every entry. The resulting infinity norm is half the span. Hölder’s inequality with $norm(delta b)_1=2 "TV"(b_0,b_1)$ proves the first inequality after expansion. The second follows by bounding both extrema in absolute value. A constant shift preserves the span while the sup norm can increase.

Take independent uniform signs $x,y$ and parameters $0<a<1/4$, $0<d<1/3$. At signal $s in {+1,-1}$ define
$ b_0 (z) &= (1+2s a x)/4, & b_1 (z) &= (1+2s a x+2s a y)/4, \
  r_0 (z) &= 1/2+(s d x)/2, & r_1 (z) &= 1/2+(s d x)/2-s d y. $
The informed opponent sends $s$ with conditional probability $2 b_i (z)$ under model $i$. These probabilities sum to one across signals, have marginal one half and induce the stated posteriors. After Play its binary move has probability $r_j (z)$ of success and pays its indicator. Stop pays one half. No type is revealed. All kernels are interior. Using $EE x=EE y=EE(x y)=0$ and $x^2=y^2=1$ gives
$ Q_(00)=Q_(10)=Q_(01)=1/2+a d, quad Q_(11)=1/2-a d. $
Here $"TV"=a$, $"span"(delta r)=2d$ and $norm(delta r)_infinity=d$. Both bounds are attained. Table 2 takes $a=d=1/5$. Redraw the hidden history and opponent response independently in each Play sample. The marginal Play law is Bernoulli, hence identical means give identical sample vectors in law. Hidden histories themselves can differ.

For $n=2m-1$ the Play probability is $F_n (q)=Pr("Bin"(n,q)>=m)$. After two more draws only an initial count of $m-1$ followed by two successes or $m$ followed by two failures can change the recommendation. Subtraction gives the classical majority increment @shteingart2020majority
$ F_(n+2) (q)-F_n (q)=binom(2m-1,m) [q(1-q)]^m (2q-1). $
Delete a uniformly random draw from $2m$. This preserves any strict majority and breaks a tie fairly. Exchangeability yields
$ F_(2m) (q)=Pr("Bin"(2m,q)>m)+1/2 Pr("Bin"(2m,q)=m)=F_(2m-1) (q). $
The true payoff is $1/2+a d F_n (Q_(i j))$. Summing increments proves strict ordering for the stated counts, including even budgets with different half-counts.

*Sampling limits.* Equal means for multivalued rewards may hide unequal variances or higher moments. Common random numbers across actions may change their joint sample law. Sharing a draw with deterministic Stop alone is harmless. Dependence across Play draws would require a new argument.

== Proof of Proposition 1
The absolute signal perturbation before division by two is at most 0.6, and the response perturbation at most 0.45. All rows in Table 3 are feasible. Since $EE u=0$ and $EE u u^top=I$, the posterior given $s$ is $(1+s beta^top u)/4$. Averaging the success kernel against it cancels both linear terms. The remaining product is $s^2 beta^top gamma$, yielding the four entries for each world and either signal. The corresponding mixed-cell values straddle Stop in every possible sign combination.

Condition on the past and the learner’s randomization. Let $t_s$ be the probability of Play given $s$. At that signal the joint probabilities of Stop, Play-failure and Play-success are respectively
$ (1-t_s)/2, quad 0.46t_s/2, quad 0.54t_s/2. $
The signal, action, observed move and reward exhaust the transcript. These probabilities are common to all worlds for both signals. The hidden signs are independently redrawn each hand and never revealed. Induction on hands gives equality on all finite cylinders and hence on infinite transcripts, including stopping rules. Additional samples from a common simulator also have a common conditional law.

Sampling Play at each signal identifies its true advantage of 0.04. A policy that always stops would lack this support. The majority formula now assigns the slope signs according to whether the mixed means exceed one half. Each world has one distinct sign pair. The posterior remains the prior, so optimal pair accuracy equals the largest prior mass. With a uniform prior it is one quarter. For either component the sign is balanced. Any transcript-dependent choice of one repair succeeds with probability one half, by conditioning on that choice. Both choices fail in World D, and knowing the world succeeds in A, B and C, so the Bayes risk of the one-service decision is one quarter against one half for any transcript-based rule. The labels A–D match the archived receipt.

== Proof of Proposition 2
Each visible outcome is a sum over compatible histories of the product of known chance and logger reach with an opponent sequence weight. This gives the rows of $M$ @nguyen2026scalable. A common observation yields a unique target precisely under fiber constancy. Two compatible feasible plans differ by a vector in $ker E ∩ ker M$. Inclusion in $ker C$ therefore suffices.

Conversely, for each remaining coordinate choose a feasible witness positive there. Their average $overline(y)$ is strictly positive. Given a joint null direction $d$ with $C d != 0$, both $overline(y) ± epsilon d$ are feasible for sufficiently small positive $epsilon$. They have the same observations and different targets. This proves global necessity. The rank statement follows by row-space duality. At a boundary plan the nonnegative constraints may exclude such directions. Behavioral probabilities are recovered by dividing child weights by positive parent weights. A nonlinear target must still be checked on the feasible fiber itself, as in Table 3.

== Proof of Theorem 2
Fix a seat, a public prefix and an action $a$. The joint flow through $a$ is the product of the known logger factor, the chance of the remaining cards, the opponent’s previous realization weights and its next action, summed over opponent ranks. Dividing out the logger factor gives
$ v_a=K_c "diag"(w)p_a, quad sum_a v_a=K_c w, quad K_c="diag"(d)A(m). $
For $U=bold(1)m^top$ we have $U^2=M U$. Since $(U-I)(U-(M-1)I)=(M-1)I$, Sherman–Morrison gives the inverse of the rank-one update $A(m)=(U-I)/(M-1)$ as $U-(M-1)I$. Row $i$ of $A$ is $(m-e_i)/(M-1)$, the distribution of the opponent’s rank given own rank $i$. With uniform multiplicities $A$ is symmetric, with eigenvalue one on the constant direction and $-1/(M-1)$ on its orthogonal complement, so $kappa_2 (A)=M-1$ for $K>=2$. A single active rank gives $A=[1]$.

For Leduc before the board $m=(2,2,2)$, so $A=(2J_3-I_3)/5$ with eigenvalues $1,-1/5,-1/5$ and determinant $1/25$. After board rank $c$, $m=(1,2,2)$, $A_c=(bold(1)m^top-I_3)/4$ with determinant $1/16$ and $norm(A_c^(-1))_infinity=7$; the board marginal is $d=(1,2,2)^top/5$. The joint block $M_c="diag"(d)A_c$ has determinant $1/500$ and $norm(M_c^(-1))_infinity=25$.

Invert each flow, sum over actions to recover $w=K_c^(-1)sum_a v_a$, and divide row-wise by the positive parent reach. The strong law followed by continuity gives consistency at each covered prefix. Zero-reach behaviors remain undefined. Recording no opponent-card labels is compatible with including all hands. Keeping only folds may exclude an entire action and invalidate the flow equation.

*Without suit isomorphism.* If the log distinguishes each physical own and public card, the first block is six by six. After removing the public card, the conditional block on the five remaining cards is five by five. Here $m=(1,...,1)$ and
$ A_1^((6))=(J_6-I_6)/5, quad A_c^((5))=(J_5-I_5)/4. $
Using $J_k^2=k J_k$, the inverses are $J_6-5I_6$ and $J_5-4I_5$. The constant direction has eigenvalue one and the orthogonal complement has eigenvalue $-1/(k-1)$. Spectral condition numbers are 5 and 4. The board marginal is positive on the remaining rows. Rank aggregation reduces dimension while preserving invertibility.

These conclusions depend on the observed card resolution. One cannot generally recover suit-dependent policies from rank-only records by applying the physical-card inverse. Independent private draws give identical chance rows, as in the initial die roll in Appendix D.

== Proof of Proposition 3
For a sampled row $i$ with binary outcome $Y$, the center score contribution is $4 A_(i dot)^top (Y-1/2)$. A null contributes zero. Its conditional mean is zero. Summing the covariances at fixed counts or averaging over the independent row design gives information $J=4T A^top D A$. For the total score $S$, differentiation of the finite likelihood yields $EE_0[(hat(theta)-theta_0) S^top]=I$ when the estimator’s mean and derivative at the center agree with those of $theta$. Nonnegativity of the covariance of $hat(theta)-J^(-1)S$ gives the bound $J^(-1)=(B B^top)/(4T)$.

*Attainability.* With fixed positive counts, $A^(-1) overline(Y)$ using row means attains the center bound. With random indices $I_t$ a row can be absent with probability $(1-pi_i)^T$. The centered Horvitz–Thompson estimator is defined even then,
$ hat(q)=bold(1)/2+1/T D^(-1) sum_(t:I_t != emptyset) e_(I_t) (Y_t-1/2), quad hat(theta)=A^(-1)hat(q). $
Here $e_i$ is the $i$th coordinate vector. Each summand has mean $D(q-bold(1)/2)$ and center covariance $D/4$, so the estimator is globally unbiased and achieves the center bound unconditionally. Both estimators may leave the parameter cube. Clipping or shrinking changes the bias calculation.

*Two-point bound.* For the unit left singular vector in §3.5, $B^(-1)u=D^(1/2) A u$ has norm $1/L$. The two parameters lie in the stated cube. For $x_i=h(A u)_i$, the inequality $ln t<=t-1$ gives
$ "KL"("Ber"(1/2+x_i) parallel "Ber"(1/2-x_i)) <= chi^2 = (2x_i)^2/(1/4-x_i^2) <= 64/3 x_i^2. $
The row law is common. Summing $T pi_i$ times these bounds gives at most $64 T h^2/(3 L^2)<=1/3$. Total variation is at most $sqrt(1/6)$. Any estimate induces a nearest-point test. An error implies distance at least $h$, and the mean testing error under equal weights is at least $(1-"TV")/2>=1/4$. Thus the maximum risk is at least $h^2/4>=min(1,L^2/T)/256$. Restricting to fixed upstream reach and revealing it only helps estimation in the masked last-decision experiment of §3.5.

*Why rare rows need leverage.* For a rarest row $i$, $norm(A^(-1)e_i)_2^2/pi_i <= L^2 <= norm(A^(-1))_2^2/pi_i$. The minimum squared column norms for $A_1^(-1), A_c^(-1)$ are 17 and 11. For a counterexample take $A="diag"(1,H_e)$ where $H_e$ is a symmetric stochastic two-state block with eigenvalues $1,e$ and $0<e<1/2$. Give the first row mass $e^2$ and split the rest equally. Then $L^2$ grows as $e^(-2)$, whereas $norm(A^(-1))_infinity^2/(min_i pi_i)$ grows as $e^(-4)$. Ill-conditioning and the rarest row need not coincide.

#marker("B")
= Supporting Identities and Scope <app-B>
These concise notes record standard ingredients used to interpret §§4–5. We claim no priority for them. The two-stage correct-simulator counterexample is stated once as the compact Remark in §4.2 rather than repeated here.

*Misspecified-model note (Berk 1966).* For a finite candidate library with positive prior weights and a fixed logger, posterior mass concentrates almost surely on the set of candidates minimizing the seat-averaged visible divergence (collapsing to a single candidate when the minimizer is unique under appropriate support conditions)
$ K_m=1/2 sum_s "KL"(P_s parallel P_(s,m)) $.
The statement concerns the visible experiment and does not make the minimizing candidate behaviorally correct under hidden or counterfactual outcomes.

*Lemma B.1 (gain and loss relative to the greedy action).* At each root let $g_I$ be the unique maximizer of the model mean, and $z_(I a)=Q(I,a)-Q(I,g_I)$ the true gain from deviating. Let $w_I$ incorporate reference reach normalization and seat weights. Then
$ R_N-R_infinity=L_N-G_N, quad (G_N,L_N)=sum_(I,a) w_I P_N (a|I) (max(z_(I a),0), max(-z_(I a),0)). $
*Proof.* Subtract the two simple regrets; the best true action value cancels, and split the remaining terms by the sign of $z_(I a)$. This is the elementary decomposition used in §4.2.

*Mixture-certificate note (Bernstein bounds @hamadneh2019rational).* If a hidden opponent type is drawn once per hand with the same mixture in both seats, visible KL differences and forced-policy payoffs are affine in the mixture weights. For fixed recommendation laws, writing $A_s$ for the unnormalized difference and $B_s>0$ for reference reach gives
$ R(p)-R(q)=(A_0 B_1+A_1 B_0)/(2 B_0 B_1) >= min_(i,j) (C_(i j)+C_(j i))/(E_(i j)+E_(j i)), $
where $C_(i j)=A_(0 i) B_(1 j)+A_(1 i) B_(0 j)$, $E_(i j)=2B_(0 i) B_(1 j)$ and $i,j$ index vertices of a mixture polytope.
We use this certificate only for the specified development hull in Table 7. It is a finite mixture calculation, not a population guarantee for unseen opponents.

#let bounds = evidence.mixture_audit.lower_bounds
*Application to Table 7.* The vertices are the pure hand-written type and mixtures assigning #evidence.mixture_audit.max_certified_percent_on_grid% to one of seven alternative development types and the rest to that hand-written type. The uniform model retains a visible KL advantage of at least #fmt(bounds.KL_self_ref_minus_uniform,n:6) nats per hand against the nearest rival. The specified-hull bounds for the increase in regret and the decrease in chips per hand are #f(bounds.R_12288_minus_768) and #f(bounds.chips_768_minus_12288), respectively. This floating-point calculation certifies signs only on that hull; drawing a new type at each action changes the model.

*Lemma B.2 (aligned rollout bound).* Against the correct opponent let $u$ be a best response and $pi$ the aligned policy. At $I$ give each of $k_I$ actions $n_I$ independent samples with the correct posterior, continuation $pi$ and payoff range width at most $B$. With seat averaging understood,
$ 0<=V(u)-V(pi)<=B sum_I d_u (I) sqrt((ln k_I)/(2n_I)). $
*Proof sketch.* The expected maximum deviation of bounded independent action estimates is bounded by Hoeffding’s lemma and the exponential maximum inequality. Telescope the resulting local bounds along the best-response prefix and aligned suffix @schulman2015; nested-search integration gives the stated form @cazenave2009. The bound allows nonmonotone finite-budget changes.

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
#block(breakable: false)[
#tab(4,[Budget and selector],[Panel regret ↓],[Chips/hand ↑],[Hand-written regret ↓],
  ..selection("96","MAP"),..selection("96","DR"),..selection("384","MAP"),..selection("384","DR"))
#note[*Table C.1.* Return-based selection helps the hand-written case and increases panel regret at both budgets.]
]

#let guard = evidence.switch_pilot.results.at("384").panel.risk
The conservative variant accepts a proposed change only when the score advantage exceeds two hand-clustered standard errors. At 384 the guarded risk was #f(guard.guarded) versus #f(guard.random) under random acceptance of the same number of switches within opponent. Both matched controls deteriorated relative to MAP. We chose the penalty after viewing the original comparison. These standard errors carry no post-selection coverage guarantee.

#let alloc = evidence.budget_selector.panel
#let near = evidence.budget_comparison.panel
We then fixed MAP and compared the low and high budget DR scores on fresh batches. A positive estimated low-budget advantage selected 768, otherwise 12,288. The family-weighted low frequency was #pct(evidence.budget_selector.panel_fraction_low). At the same mean root count, the near-constant comparator mixes 6,000 and 6,006 equally to permit equal action counts.

#tab(3,[Budget choice],[Reference regret ↓],[Chips/hand ↑],
  ..("low","high","random","selected").map(k => (k,f(alloc.root_regret.at(k)),f(alloc.closed_loop_chips.at(k)))).flatten(),
  [Near constant],f(near.root_regret.near_constant.mean),f(near.closed_loop_chips.near_constant.mean))
#note[*Table C.2.* Selected minus near-constant regret is #f(near.root_regret.near_constant.selected_minus_comparator) with paired interval #ci(near.root_regret.near_constant.percentile_95). The modest reduction missed the method threshold. Equal root counts allow different costs per hand.]

== A betting-round rule for UCT
We first recombined previously sampled action tables by betting round. L means 768 samples, H means 12,288 and HL spends more in the first round. On the hand-written opponent HL saved #pct(1 - evidence.round_budgets.opponents.handcrafted.tree.schedules.HL.expected_rollouts.mean / evidence.round_budgets.opponents.handcrafted.tree.schedules.HH.expected_rollouts.mean) of the HH samples. HH performed best against the fold stress and uniform controls.

On new histories score the opponent’s win, tie or loss at each showdown as one, one half or zero. Subtract its expectation under a uniform draw from the remaining cards given the observer’s card and board. Divide the sum of residuals by the square root of their summed variances, using zero at a zero denominator. A score above two selected HL, otherwise HH. We fixed the threshold before drawing these batches.

#let rule = evidence.round_allocation
#let variants = ("handcrafted","fold_stress","uniform","beta_-4","beta_-2","beta_-1","beta_1","beta_2","beta_4")
#assert(rule.batches == 128 and rule.repeats == 512 and rule.opponents.handcrafted.fraction_HL == 0)
#tab(6,[Case],[HL batches],[HL ↑],[HH ↑],[Rule ↑],[Samples/hand],
  ..variants.map(n => {
    let r = rule.opponents.at(n)
    (n.replace("beta_","β = "),str(int(rule.batches*r.fraction_HL)),f(r.schedules.HL.first()),f(r.schedules.HH.first()),f(r.rule.first()),f2(r.rule.last()))
  }).flatten())
#note[*Table C.3.* Fresh streams, #rule.batches batches per opponent and #rule.repeats search tables. For the six variants use legal weights proportional to $exp(beta (2e-1)a)$ with uniform smoothing. Here $e$ is chance-only showdown equity and $a$ codes fold, call/check and raise as −1, 0 and 1.]

#let schedule(group,label,key) = {
  let r = rule.panels.at(group).at(key)
  (label, f(r.chips), plus(r.delta), ci(r.percentile_95))
}
#block(breakable: false)[
#tab(4,[Panel and alternatives],[Best return ↑],[Rule minus best ↑],[95% interval],
  ..schedule("known","Known, constant","constant"),..schedule("known","Known, allow LH/HL","scheduled"),
  ..schedule("tilted","Variants, constant","constant"),..schedule("tilted","Variants, allow LH/HL","scheduled"))
#note[*Table C.4.* Optimize a mixture under the rule’s mean cost using true returns. Resample search tables jointly across opponents and history batches independently within each opponent, recomputing the cap and mixture.]
]

HL beats HH by #f(rule.opponents.handcrafted.schedules.HL.first() - rule.opponents.handcrafted.schedules.HH.first()) on the hand-written opponent. The statistic never chose it there. The other six variants share a generator. We retained both panel results and discontinued this threshold.

== Regularization and the adaptive rule
*Preliminary scans.* Earlier calibration varied the likelihood temperature, prior sharpness and shrinkage strength. Tempering delays posterior concentration but cannot change the population ordering by multiplying all log likelihoods by a positive constant. Soft priors reduced some pooled errors while worsening the public MCCFR case. Sharpening the prior traded away part of that reduction. No setting passed the joint screen. Those exploratory scans have calibration-only provenance. The numerical comparison below uses the separately logged development experiment.

*Fitting.* Split each seat into alternating folds. Choose a library prior $p_0$ on one fold and fit on the other, then exchange roles. At prefix $h$ use the prior for upstream reach in $A$ from §3.4. Set $s_h=sigma_"min"^2 ("diag"(sqrt(n)) A)$, using zero if any row is missing or its denominator vanishes. Use $kappa_h=2+18/(1+s_h)$. In each of three EM updates weight compatible hidden deals by chance times the likelihood of all opponent actions, retaining only the revealed branch at showdown. With expected counts $C$ update
$ p(a|I)=(C_(I a)+kappa_h p_0 (a|I))/(sum_b C_(I b)+kappa_h). $
The final model averages both fitted rows. This finite iteration rule makes no assumption that the general convergence conditions of #cite(<nguyen2026scalable>, form: "prose") hold. Masking removes opponent labels in both prior selection and fitting.

*Allocation.* Precompute both endpoint recommendation tables under the mean fit with a reference suffix. Given the current execution table, compute visit probability $d_m$ and continuation values $Q_m$ under each candidate policy. The proposed gain per visit is $g_m (I)=sum_a (P_H-P_L)(a|I) Q_m (I,a)$. The product $d_m g_m$ is the candidate’s whole-hand change for a single replacement. Rank eligible rows by
$ (min_m d_m (I) g_m (I))/(max_m d_m (I)). $
Skip zero denominators. Require this score to exceed $10^(-10)$ and every candidate’s new expected whole-hand cost to be at most 12,288, including changes in downstream reach. Break ties by minimum gain and then row order. Recompute after each replacement. The common extra cost per upgraded visit cancels from the ranking. At most four player decisions give a path cap of 49,152. The single-model variant scores only the mean fit. Frozen ranking uses initial scores with current cost checks.

*Integration and uncertainty.* The fast convolution retains a central half-window of at least $ceil(4.5 B sqrt(n))$ lattice units for single-draw range $B$ or the entire support. Hoeffding bounds folded tail mass by $2 exp(-40.5)$ per action. We check selected batches against full-support convolution. Intervals resample paired batches within opponents #dev.replicates times. Each replicate rematches the endpoint rate and reoptimizes mixtures under the observed cost. Such optima can switch. Percentiles describe variation on these fixed policies.

== Complete policy and estimator comparisons
#let schedules = ("adaptive","single","frozen","768","1536","3072","6144","12288","LH","HL","map_768","map_12288","fixed","fixed_768","fixed_12288","masked","masked_768","masked_12288")
#let schedule-labels = ("Adaptive","Single candidate","Frozen ranking","768","1,536","3,072","6,144","12,288","LH","HL","MAP low","MAP high","Fixed κ, adaptive","Fixed κ, low","Fixed κ, high","Masked, adaptive","Masked, low","Masked, high")
#assert(schedules.sorted() == means.keys().sorted() and schedules.sorted() == sens.panel.means.keys().sorted())
#let triple(r) = (f(r.first()), f2(r.at(1)), f(r.at(2)))
#tab(7,size:8.8pt,inset:(x:4pt,y:3.6pt),[Policy],[Main V ↑],[Cost],[Risk ↓],[Seeds V ↑],[Cost],[Risk ↓],
  ..schedules.enumerate().map(((i,k)) => (schedule-labels.at(i),..triple(means.at(k)),..triple(sens.panel.means.at(k)))).flatten(),
  ..("random","constant","round").map(k => ("Mix, "+k,..triple(trial.at(k).metrics),..triple(sens.panel.at(k).metrics))).flatten())
#note[*Table C.5.* Main uses the three families. The seed panel weights 101–105 equally. V is chips per hand, cost is simulations per hand and risk is regret per reference decision. All mixtures use evaluated costs and the optimized ones also use evaluated returns. Fixed κ uses 20. Unmatched ablations retain their actual costs.]

#let contrasts = ("adaptive-768","adaptive-12288","adaptive-fixed","adaptive-masked","adaptive-single","adaptive-frozen","768-map_768","12288-map_12288","random","constant","round")
#let difference(r,k) = {
  let v = if k in r.paired { r.paired.at(k) } else { r.at(k) }
  (plus(v.delta),ci(v.percentile95))
}
#tab(5,size:8.7pt,inset:(x:3pt,y:3pt),[Signed comparison],[Main ↑],[95% interval],[Seeds ↑],[95% interval],
  ..contrasts.map(k => (if k in trial.paired {k.replace("_"," ")} else {"adaptive-"+k},..difference(trial,k),..difference(sens.panel,k))).flatten())
#note[*Table C.6.* Paired differences in chips per hand. For the two MAP rows, subtract whole-batch MAP from the regularized fit at the indicated common budget. Priors and EM both change.]

== Opponent-specific effects and costs
#let opponent-row(name,v) = (name,f(v.means.adaptive.first()),plus(v.paired.at("adaptive-768").delta),plus(v.random.delta),plus(v.paired.at("12288-map_12288").delta),str(v.true_over_cap))
#tab(6,size:9pt,[Opponent],[Adaptive ↑],[vs low ↑],[vs random ↑],[Fit gain H ↑],[Over cap],
  ..names.enumerate().map(((i,n)) => opponent-row(labels.at(i),dev.opponents.at(n))).flatten(),
  ..seeds.slice(1).map(s => opponent-row("MCCFR "+s,sens.opponents.at("mccfr_"+s))).flatten())
#note[*Table C.7.* Opponent-specific random rates match costs within each opponent. Their weighted average can differ from the panel comparison. The fit gain at high budget is positive for each sensitivity seed and negative for CFR 2.0. Over cap counts batches whose true expected cost exceeds 12,288.]

#let trace-row(label,x) = (label,plus(x.min_candidate_gain),plus(x.round_one.at(3)),plus(x.round_two.at(3)),plus(x.mean.at(3)),str(x.negative_batches),pct(x.top_ten_share))
#tab(7,size:8.9pt,[Opponent],[Predicted ↑],[First ↑],[Second ↑],[Net ↑],[Losing],[Top ten],
  ..trace-row("Hand-written",replay),..trace-row("MCCFR 1",audit.opponents.dev_mccfr_1))
#note[*Table C.8.* Predicted takes the minimum over whole-table gains before averaging batches. Replay adds one row at a time in the logged order. Each contribution uses current reach and suffix. Top ten is the share of gross negative increments after grouping losses by row.]

We chose these two opponents after the pilot, which yielded #f(pilot.panel.random.delta) against randomized endpoints on the main panel. Forward replay concerns a different intervention from the simultaneous endpoint comparison of §4.5. The split across upgrades depends on order. The net change is invariant. None of the replay labels are supplied during selection.

#let phase-row(label,r,s) = (label, f2(r.cpu_seconds),f2(r.wall_seconds),fmt(s.main_cpu_per_fit,n:3),fmt(s.selection_cpu_per_fit,n:3))
#tab(5,[Run],[CPU seconds],[Wall seconds],[CPU/batch],[Selection/batch],
  ..phase-row("Pilot",evidence.adaptive_pilot,pilot),..phase-row("Development",raw,dev),..phase-row("Sensitivity",evidence.adaptive_sensitivity,sens))
#note[*Table C.9.* Batch CPU includes fitting, the two planning integrals and selection. Total CPU includes controls and evaluation. The two full runs overlapped. Replay used #f2(audit.cpu_seconds) more CPU seconds, bringing recorded experiment CPU to #f2(cpu5) seconds. These are offline charges. Online latency was not measured.]

#marker("D")
= Secondary Game and Robustness Checks <app-D>
== One three-sided die per player
In two-player OpenSpiel Liar’s Dice we reveal both dice after each challenge. A chain-rule calculation weights opponent action KL by reference reach to choose the population fit. The library contains uniform, challenge-biased, minimum-action-biased and reference play. With independent dice the initial chance matrix has identical rows and rank one. Later public play and terminal reveals change the available information. This protocol is distinct from the masked Leduc calculation.

Binary returns allow direct integration of win counts with uniform ties across legal actions, including forced moves. With the same factorial convention as §2 we compare 60 to 960 samples, followed by a matched continuation check extending to 3,840.

#let dice = evidence.dice_transfer.opponents
#assert(dice.challenge.H == 0 and dice.values().all(v => v.D.at("11") < 0))
#tab(6,[Opponent],[D00 ↓],[D10 ↓],[D01 ↓],[D11 ↓],[H ↓],
  ..dice.pairs().map(((n,r)) => (n,..cells.map(c => plus(r.D.at(c))),plus(r.H))).flatten())
#note[*Table D.1.* Simple-regret changes in the dice game. The challenge-biased case is matched. Every fitted curve improves over this interval. The direction of attenuation varies.]

#let dice-labels = ("Uniform","Challenge","Minimum","Reference")
#let dice-matched = evidence.dice_continuation.opponents
#assert(dice-matched.values().all(r => (r.reference,r.aligned).all(x => x.delta > 0 and x.late_delta > 0)))
#tab(7,size:9pt,[Matched],[Early R ↑],[Early A ↑],[Late R ↑],[Late A ↑],[Gap R ↓],[Gap A ↓],
  ..("uniform","challenge","minimum","self_ref").enumerate().map(((i,n)) => {
    let r = dice-matched.at(n)
    (dice-labels.at(i),..("delta","late_delta","gap").map(k => (f(r.reference.at(k)),f(r.aligned.at(k)))).flatten())
  }).flatten())
#note[*Table D.2.* Whole-game value changes under reference and aligned simulation. Early uses 60 to 960, late 960 to 3,840. Gap subtracts final return from the exact best response on the unit win/loss scale. Small positive gaps can round to zero.]

All matched opponents gain under both continuations in both intervals. Only the challenge-biased case ends closer to its best response under alignment. The action counts, budget grid, payoff scale and observations differ from Leduc. With these simultaneous changes we cannot attribute the different empirical pattern to independent dealing alone.

== Small-budget search sensitivity
In Leduc a separate Root-UCB1 check conditions on rehearsal MAP frequencies. It gives $H=$ #plus(evidence.ucb_sensitivity.panel.H) with Monte Carlo standard error #f(evidence.ucb_sensitivity.panel.H_mc_se). The fold-stress gap is #plus(evidence.ucb_sensitivity.opponents.dev_fold_biased.H). In the small-budget UCT pilot the hand-written opponent’s fitted regret change is #plus(evidence.tree_pilot.opponents.dev_handcrafted_v1.D11). This provides context for the later change of sign in the large-budget window.

== Transfer across the Leduc model library
#let cases = ("uniform","call_biased","raise_biased","self_ref",..names.slice(0,5))
#let case-labels = (..model-labels.slice(0,4),..labels.slice(0,5))
#assert(cases.slice(0,4).all(n => transfer.opponents.at(n).aligned.delta > 0))
#tab(6,[Opponent],[ΔV R ↑],[ΔV A ↑],[Swap L ↑],[Swap H ↑],[Gap H ↓],
  ..cases.enumerate().map(((i,n)) => {
    let r = transfer.opponents.at(n)
    (case-labels.at(i),plus(r.reference.delta),plus(r.aligned.delta),plus(r.aligned_minus_reference.at("768")),plus(r.aligned_minus_reference.at("12288")),f(r.best_response - r.aligned.closed_loop_chips.at("12288")))
  }).flatten())
#note[*Table D.3.* The first four policies match their simulators. Others use the modal rehearsal fit. Swap compares aligned and reference at a fixed budget. Gap H measures best-response shortfall under alignment at 12,288.]

Each aligned table was inserted back into the finite-sample calculation to check consistency. The matched gains are consistent with Lemma B.2, which allows reversals at finite budgets. In the misspecified cases both the hand-written and MCCFR 1 declines persist. The family mean need not track either opponent.

== History variation in the original rehearsal
#let methods = ("0","24","96","384")
#tab(5,[Chips/hand ↑],[Reference],[24],[96],[384],
  [Seat-paired sample],..methods.map(m => f(scores.at("chips_"+m))),
  [Full-tree expectation],..methods.map(m => f(scores.at("expected_chips_"+m))))
#note[*Table D.4.* Each of #run.batches histories per opponent shares #run.deal_pairs_per_batch deals across methods in both seats. The paired change is #plus(scores.chips_change) chips per hand versus #plus(scores.expected_chips_change) by integration. The primary estimate uses the same four opponents as Table 5.]

For opponent $o$ let $L_o$ be the range of $H$ over the library and $w_o$ the panel weight. Independent batch sampling gives the two-sided Hoeffding half-width $sqrt(ln(40)/2 sum_o w_o^2 L_o^2/128)$ @hoeffding1963. Even selecting the lowest contrast separately for each main opponent yields #plus(panel.H_single_model_bounds.first()). The upper counterpart is #plus(panel.H_single_model_bounds.last()). A selector confined to one library model per batch therefore cannot reverse this panel’s sign. Updating behavioral rows or switching by information set changes that constraint.

== Pre-specified larger-game preflight and neural pilot
Stage 0 (`p2_stage0_preflight_2026-12-15_public.json`, 0 GPU, #f2(p2s0.cpu_seconds) CPU seconds) performed extended-precision numerical recovery checks of Theorem 2 on 6-rank, 2-suit limit Leduc (`universal_poker`, 40,392 decision nodes, 4,032 physical / 1,116 rank-isomorphic information sets): the round-1 rank-isomorphic uniform-deck block has $kappa_2=11$ and inverse column-norm squared $101$ (physical 12-card block: $111$), with round-1 and round-2 physical passive recovery errors $<= 1.1824 times 10^(-16)$ and $<= 2.3918 times 10^(-16)$ across covered prefixes; a separate rule check verified all 1,320 showdown payoff combinations. On six-sided Liar’s Dice (`liars_dice(1,6)`, 147,456 decision nodes, 24,576 information sets), the initial chance-mixing channel has singular values $(1, 0, 0, 0, 0, 0)$ (rank 1) with an explicit zero-difference witness for two distinct face-dependent responses; full information-state tensors have 0 collisions across all 24,576 sets whereas partial observation tensors exhibit 540 collisions. Both games qualified for exact CPU tree projection (`<= 0.95` s per pass).

Tables D.5a and D.5b report all four-cell means and training/validation NLL diagnostics from the pre-specified Stage 1 A40 pilot (`p2_stage1_formal_724dd77_public.json`, #f2(p2s1.budget.lock_elapsed_seconds) s locked wall time, #f2(p2s1.timings.cpu_seconds) CPU seconds). Each of the four NFSP opponents completed both RL (127–128) and reservoir SL (115–119) updates with finite final losses and verified distinct policy and weight hashes. All 128 neural fits reduced training NLL from epoch 1 to epoch 20, and all 16 configuration-by-cell 32-batch means decreased $R$ and increased $V$ monotonically across $N in {64, 256, 1024}$ (intermediate $N=256$ values are preserved in the public Stage 1 receipt for independent checking). At the batch level, 1 of 512 batch-by-cell endpoint differences was negative (Leduc M, seed `31001`, replicate 6, cell `11`, $Delta V_(11) = -0.00506$).

#let p2-d5a-row(idx) = {
  let k = p2-cfg-keys.at(idx)
  (
    p2-cfg-short.at(idx),
    plus(p2-mean-D(k, "00")),
    plus(p2-mean-D(k, "10")),
    plus(p2-mean-D(k, "01")),
    plus(p2-mean-D(k, "11")),
    plus(p2-mean-dV(k, "00")),
    plus(p2-mean-dV(k, "10")),
    plus(p2-mean-dV(k, "01")),
    plus(p2-mean-dV(k, "11")),
  )
}
#block(breakable: false)[
#tab(9, size: 7.5pt, inset: (x: 3.2pt, y: 4pt),
  [Config], [$D_(00)$ ↓], [$D_(10)$ ↓], [$D_(01)$ ↓], [$D_(11)$ ↓], [$Delta V_(00)$ ↑], [$Delta V_(10)$ ↑], [$Delta V_(01)$ ↑], [$Delta V_(11)$ ↑],
  ..range(4).map(i => p2-d5a-row(i)).flatten())
#note[*Table D.5a.* Four-cell regret ($D_(i j)$) and closed-loop return ($Delta V_(i j)$) means across 32 batches (2 NFSP seeds $times$ 16 shared batches; $N = 64 arrow 1024$) in the Stage 1 pilot. Poker entries use chips/decision ($D$) and chips/hand ($Delta V$); dice entries use $± 1$ payoff units. Intermediate $N=256$ tables are stored in `p2_stage1_formal_724dd77_public.json`.]]

#let p2-d5b-row(idx) = {
  let k = p2-cfg-keys.at(idx)
  (
    p2-cfg-labels.at(idx),
    f4(p2-mean-train(k, "initial_train_nll")),
    f4(p2-mean-train(k, "final_train_nll")),
    f4(p2-mean-train(k, "val_nll_raw")),
    f4(p2-mean-train(k, "val_nll_smoothed")),
  )
}
#block(breakable: false)[
#tab(5, size: 8.4pt, inset: (x: 4.5pt, y: 4.2pt),
  [Configuration], [Train NLL (ep. 1)], [Train NLL (ep. 20)], [Val NLL (raw)], [Val NLL (5% sm.)],
  ..range(4).map(i => p2-d5b-row(i)).flatten())
#note[*Table D.5b.* Mean training and held-out validation marginal NLL across the 32 fits per configuration in Stage 1. All 128 individual fits decreased training NLL from epoch 1 to epoch 20; validation NLL is reported on the fixed 256-hand held-out set per opponent without model selection.]]

#marker("E")
= Reproducibility and Independent Evaluation <app-E>
== Verification from the archive
Two separate environments produced the archived evidence. The local Windows verification and typesetting environment uses Python #theory.python, OpenSpiel #theory.spiel, NumPy #theory.numpy and Python Typst binding 0.15.2 (embedding Typst compiler 0.15.1; byte-exact PDF SHA-256 is the release criterion), pinned in `paper/requirements-v5.3-win-py313.lock` while leaving the historical `requirements-win-py313.lock` unchanged. The P2 Stage 0 and Stage 1 development receipts were generated in an isolated Linux virtual environment whose key package versions (`Python 3.10.12`, `OpenSpiel 1.6.11`, `NumPy 1.26.4`, `PyTorch 2.6.0+cu124` on a bound NVIDIA A40) are recorded inside the surviving receipts; full restoration of that deleted training environment is outside the claim of this receipt-level release. Typst reads the frozen v5.1 receipts through `v51-data.typ` and the two metadata-redacted public P2 receipts through `v53-data.typ`.

The public archive separates receipt digests cleanly across two CSV indexes and one build manifest: `paper/v51-evidence.csv` lists the four frozen v5.1 receipts, `paper/v53-evidence.csv` lists the two derived public P2 receipts (`*_public.json`, obtained by stripping private host, account-path, GPU-UUID and internal-document fields while preserving all scientific values unchanged), and `results/paper_v5_3_2026-12-18.json` binds the LF-normalized SHA-256 digests of the v5.3 public release sources alongside the archived `paper_v5_1_2026-12-14.json` manifest digest. The standalone verifier (`verify_v5_3_paper.py`) checks these digests, reads the 1,536 archived Stage 1 `(R, V)` pairs from the public Stage 1 receipt, verifies finiteness, asserts three-budget monotonicity of all 16 configuration-by-cell mean paths (`R(64) > R(256) > R(1024)` and `V(64) < V(256) < V(1024)`), independently derives all per-batch endpoint differences (`D`, `dV`), contrasts (`H`, `I`), 10,000-replicate within-seed paired bootstrap intervals (`seed 31099`), effect gates and 20-repeat timing medians in pure NumPy, checks the pure-ASCII arXiv abstract length ($<= 1,920$ characters), compiles with zero Typst warnings and verifies the output PDF and build receipt byte for byte. It does not regenerate raw `R`/`V` tables from policies, retrain models or re-run games. Neither the standalone public package nor Table E.1 invokes full-tree test discovery or any sealed-evaluation entry point.

#block(breakable: false)[
#text(size: 8.8pt, table(columns: (auto, 1fr), align: (left, left),
  table.header(repeat: true, [Read-only check under `scripts/`], [Scope]),
  [`verify_v5_3_paper.py`], [v5.3 public sources, v5.1 and public P2 receipt digests, receipt-level NumPy arithmetic/bootstrap/monotonicity/timing verification, byte-exact PDF and build receipt],
  [`verify_v5_3_stage0_public.py`], [Derived public Stage 0 6-rank Leduc passive recovery, Liar’s Dice (1,6) rank-one channel and CPU routing receipt],
  [`verify_v5_3_cpu_pool_public.py`], [Derived public dual-game nine-opponent CPU pool receipt, parameters, support invariants and frozen SHA-256 commitments]))
#note[*Table E.1.* Approved standalone public read-only checks (`CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`). Within the full repository checkout, historical frozen regressions (`verify_v5_1_paper.py`, `verify_v5_2_paper.py`) and original internal-receipt checks (`verify_p2_stage0.py`, `verify_p2_cpu_pool.py`) remain separate.]]

The standalone public archive (`leduc-development-2026-12-18-v5.3.zip`) bundles the release-only `README.md`, `paper/requirements-v5.3-win-py313.lock`, Typst/Bib sources, evidence CSV indexes, public JSON receipts (including the three derived `*_public.json` P2 receipts), the three standalone read-only verifiers in Table E.1, the built PDF, the build receipt, the ASCII abstract and `SHA256SUMS`, excluding internal operational records, host/account identifiers, sealed-panel scripts, blind-author kits, nested prior archives and third-party PDFs. `SHA256SUMS` and the external `.zip.sha256` sidecar provide SHA-256 integrity checksums rather than cryptographic digital signatures. Extracting the archive into an empty directory with a clean Python 3.13.7 environment installed from `requirements-v5.3-win-py313.lock` reproduces all three checks in Table E.1 without a parent repository, user site packages or fallback caches.

== Independent evaluation protocol
The development opponents, solver variants, histories and pilots—including the Stage 1 neural development screen—are ineligible for confirmation. The prospective panel assigns equal weight to two families, with equal members within family. One family consists of five reserved solver policies. The other requires two authors isolated from calibration. Each author receives only a blind kit containing the brief and legal-action template. Submissions and declarations stay with the custodian. The custodian checks prior exposure, independence, licenses and duplicates before binding policy digests with the protocol, implementation and environment in a dated public commitment.

The sole primary estimand is $H$ in the original small-budget window ($24 arrow 384$). The conservative lower confidence limit must exceed zero to support attenuation. A secondary paired outcome cannot replace it. The designated attempt directory is exclusive. Failure consumes the attempt, requires preservation of the record and a dated amendment before recovery. This protocol is specified but has not been executed, so no independent result enters this paper; the study closes as a public development paper with a pre-specified larger-game null screen.

== Input receipt index
Paths below are relative to `results/`. Each digest covers the entire file with LF line endings. The first four receipts are listed by filename in `paper/v51-evidence.csv`; the final two entries are the metadata-redacted public P2 receipts listed in `paper/v53-evidence.csv` (verified directly by `verify_v5_3_paper.py`, with scientific payloads verified identical to the private audit originals). The v5.3 build receipt (`results/paper_v5_3_2026-12-18.json`) records these two public P2 receipt hashes directly alongside the archived `paper_v5_1_2026-12-14.json` manifest digest (rather than duplicating all four v5.1 and 29 v5 filenames).

#let file-row(path,digest) = {
  let name = path.replace("_2026-12-14.json", " · 14").replace("_2026-12-15_public.json", " · 15 (pub)").replace("_public.json", " (pub)").replace(".json", "")
  (name,text(font:"DejaVu Sans Mono",size:7.2pt,digest))
}
#block(breakable: false)[
#tab(2,size:8.4pt,inset:(x:3pt,y:4.6pt),[Receipt label (see legend)],[SHA-256],
  ..index51.pairs().map(((path,digest)) => file-row(path,digest)).flatten(),
  ..index53.pairs().map(((path,digest)) => file-row(path,digest)).flatten())
#note[*Table E.2.* Suffix legend: `· 14` expands to `_2026-12-14.json` (`v51-evidence.csv`), `· 15 (pub)` expands to `_2026-12-15_public.json` (`v53-evidence.csv`), and `p2_stage1_formal_724dd77 (pub)` expands to `p2_stage1_formal_724dd77_public.json` (`v53-evidence.csv`). Literal filenames live in the two CSV indexes.]]
#context metadata((name:"end",page:counter(page).final().first()))
