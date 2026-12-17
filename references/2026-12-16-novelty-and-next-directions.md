# Embodied-StepCredit：论文查重与研究方向

2026-12-16 JST · 复核：Kandima；独立调研：Astra（现稿）、Iris（数据口径）、Orion（用户模拟）。

## 审查版本与结论

- 本地基线为 main 的 976fa648，冻结稿为 [v5.1 正文](../paper/manuscript.typ)（[PDF](../paper/manuscript-v5.1-2026-12-14.pdf)），题目为 *When Opponent Model Errors Interact: Identifiability and Search Degradation in Imperfect-Information Games*。仓库历史名称不是本轮论文主张。原稿附录 E 独立评估未执行。本地 [P2 裁决](../docs/p2-gatekeeper-ruling.md) 与 [交接](../HANDOFF.md) 是扩展规划及排队记录；未核实远端执行，CPU 冒烟不是 Stage 1 结果。本轮未运行实验、未接触封存测试材料。
- **不能主张新颖**：加大搜索量会变差、离线拟合更好不保证下游收益、从不完整牌局学习对手、允许观测上等价的模型具有同一最优应对。这些分别有直接先例。
- **尚未找到完整同构先例**：固定同一 Flat MC、继续策略和评价规则；根后验 b 与未来对手响应 r 独立切换并保持样本数可比；存在例中 00、10、01 的整个 rollout 和选择分布一致，只有 11 随预算严格恶化；另构造可见实验能识别最优行动、却不能识别哪种单模块修复会恢复正收益斜率的例子。区别于已知的观测等价/零空间判据，贡献是窄的反例、改变哪一个模型用途与何时可修复。混合格使用真值，是**离线诊断**，不是可部署方法。没有找到完全相同不等于证明首创。
- **可识别性限定**：Leduc 的具体结论依靠已知无放回发牌、自己持牌与公共牌、覆盖前缀的固定记录策略和正父流；在指定掩码观测实验中按牌型解线性块再恢复行为，条件数 M−1。普通线性等价与秩论证已有先例。独立骰子相应的初始混合通道秩一，仅表示这个逆不可用，不代表后续公开出价或终局揭示永远无法识别。
- **证据不是总体规律**：[公开开发压力面板](../docs/v51-results.md) 中四个新策略里三个 01 已经退化，且跟随下注节奏的对手在 00 也退化；未复现“必须两个误差同时出现”。这些公开策略在看过开发面板后写成，不属于独立留出。H 是相对真值格的预算收益衰减，不是 11 绝对退化；I 是四格交互，不等于闭环收益为负。单列 D00、D10、D01、D11 与闭环 ΔV；不得把对手、共享生成器种子或重复同一手牌当独立样本。
- **推荐**：主线保留现稿的机制、反例及部分可识别性，按现有 P2 门槛决策，不开新的 A40 分支。若预设有意义的四格信号和独立对手族复核不支持外推，就写明条件和负结果，收成窄工作稿，不把它包装成「所有对手都越搜越差」或自适应分配算法。若需要另外一项非游戏方向，优先给下文 A 做两周 CPU 门禁，B 暂缓。不要同时启动两条新主线。

## 一、现稿最接近的原始文献

| 文献 | 概要及与现稿的边界 | 本地 PDF |
| --- | --- | --- |
| Al Mamun 等，[*When Better Models Play Worse: Investigating Model Accuracy, Placement, and Search Effort in Competitive Pokémon Search Agents*](https://arxiv.org/abs/2612.08749) | 最接近的领域实证。比较行为模型放到根动作先验、树内策略或叶估计的影响；控制对局及时间预算，离线优势不保证赢。这里 root prior 是自己的根动作先验，不是我方对隐藏状态的后验；未见相同的真值/拟合四格、三格同分布定理或修复不可识别构造。 | [本地](papers/almamun2026when_2612.08749.pdf) |
| Chen，[*When More Planning Hurts: Learned Planners for World Models*](https://arxiv.org/html/2610.37891v1)，§4 / Table 3 | 固定 PushT 前缀与后续规划，只改变当前 4/8/12 次优化更新，成功 9/16、8/16、7/16；两处变化来自同一个场景簇。更高搜索预算可让代理成本变好、真实结果变差这一现象已做；其变量是优化步数，无对手后验/响应拆分。 | [本地](papers/chen2026_when_more_planning_hurts_2610.37891.pdf) |
| Khoi P. N. Nguyen、Ramanujan，[*Lookahead Pathology in Monte-Carlo Tree Search*](https://arxiv.org/abs/2212.05208) | 有合成对抗游戏的理论和实验显示 UCT 更大预算更差；本稿只能强调固定 Flat MC 中的两用途联合错误机制，不能以「发现搜索病理」为新贡献。 | [本地](papers/nguyen2024lookahead_2212.05208.pdf) |
| Jiaxing Guo，[*Safe Observation Capacity for Opponent Exploitation under Showdown Censoring*](https://arxiv.org/abs/2608.09954)，§A.5 | 研究摊牌选择删失、主动安全询证、序列形式观测零空间/收益等价。现稿必须引用一般判据，保留四修复标签的非线性识别反例及 Leduc 特定发牌矩阵的被动逆；不声称首次发现不可识别。 | [本地](papers/guo2026safe_2608.09954.pdf) |
| Tri-An D. Nguyen 等，[*Scalable Opponent Strategy Estimation in Imperfect-Information Games*](https://arxiv.org/abs/2611.40619)，OISR、Theorem 2 | 用部分轨迹做序列形式估计，定义观测等价与最佳应对；根模型拟合、线性观测算子和等价概念不是新点。现稿不同的问题是：同一应对值能否提示该修复哪个局部组件；三步 EM 不等同于 OISR 的优化保证。 | [本地](papers/nguyen2026scalable_2611.40619.pdf) |
| Kingston 等，[*Instrumenting Failure: Scoring Language Model Agents at Every Decision Node in Imperfect-Information Games*](https://arxiv.org/html/2611.20644v1)，§4.4 | 五个博弈逐节点评估对手隐态信念与行动一致性，明确是行为诊断，不是因果结论；未互换两个模拟模块或改变 rollout 数。 | [本地](papers/kingston2026_instrumenting_failure_2611.20644.pdf) |
| Ganzfried，[*Consistent Opponent Modeling*](https://arxiv.org/abs/2508.17671)，Prop. 4 | 在注入性、正访问等假设下给出后验收缩/MAP 一致性。此稿的存在反例展示注入性可能失败；Leduc 的覆盖结果只是指定观测协议。 | [本地](papers/ganzfried2026consistent_2508.17671.pdf) |
| Southey 等，[*Bayes' Bluff: Opponent Modelling in Poker*](https://arxiv.org/abs/1207.1411) | 早就将牌局动态的未知量与策略区分，从含未摊牌牌局的部分观测做贝叶斯推断与应对。不要把隐牌边际化或从历史拟合对手当贡献。 | [本地](papers/southey2005bayes_1207.1411.pdf) |
| Ganzfried、Wang、Chiswick，[*Opponent Modeling in Multiplayer Imperfect-Information Games*](https://arxiv.org/abs/2212.06027) | 三人 Kuhn 的重复交互、部分私有观测与后验对手建模；不是预算四格的结果。进一步限制泛称。 | [本地](papers/ganzfried2022_multiplayer_opponent_2212.06027.pdf) |
| Grimm 等，[*The Value Equivalence Principle for Model-Based Reinforcement Learning*](https://arxiv.org/abs/2011.03506)；Voelcker 等，[*Calibrated Value-Aware Model Learning with Probabilistic Environment Models*](https://proceedings.mlr.press/v267/voelcker25a.html) | 对规划来说，不同模型可以在目标决策上等价；某些常用模型损失也不能可靠恢复正确价值。用来定位 NLL 不等于真实收益这个背景，不能把一般目标错配当新发现。 | [Grimm](papers/grimm2020_value_equivalence_2011.03506.pdf) · [Voelcker](papers/voelcker2025_calibrated_value_aware_2505.22772.pdf) |

历史逐步归因（非现稿主张）：[*Learned Hindsight Credit Assignment for Long-Horizon LLM Agents*](https://arxiv.org/abs/2612.09361) 已从行动级事后归因构造 GRPO 学习信号；[*Causal Agent Replay: Counterfactual Attribution for LLM-Agent Failures*](https://arxiv.org/abs/2606.08275) 已用单步干预、固定策略向前重放与预算型 Monte Carlo Shapley。不能把「换一个 embodied 任务上的轨迹归因」当新题。两篇 [LHCA](papers/yerram2026_lhca_2612.09361.pdf)、[CAR](papers/shah2026_causal_agent_replay_2606.08275.pdf) 供历史方向查重。参见上一轮 [v5.1 文献审计](../paper/v51-literature-audit.md)；其中已记载一个旧下载文件题目不符，勿引用该误名 PDF。

## 二、若需要另开非游戏方向

### A：同名字段跨版本何时可比？（优先验证数据，不正式立项）

始终提供两个正确的原始版本；不做版本路由，不把单位转换本身当研究。用真实的发布口径变化检验「直接可比、带额外条件可比、不可比」，要求小模型提供两端定义、缺失的必要条件和能运行的转换。按独立发布者/修订事件拆分；错误拼接率与安全回收率、误拒都报。强基线为名称/单位规则、人工 crosswalk/PUDL、同证据的规则以及小模型自由回答。以 [EIA-923 官方口径变更说明](https://www.eia.gov/electricity/data/eia923/) 为有根据的入口，另核查 [EIA-860 的 PUDL 转换文档](https://docs.catalyst.coop/pudl/en/v2026.6.0/autoapi/pudl/transform/eia860/index.html)；单位换算只作阳性对照。先找 2 个发布者、至少 20 个独立真实版本边界，含 ≥8 个非纯单位变化、≥6 个有独立核验办法的条件转换。达不到，或简单规则在留出来源已足够，就停。过门后才试 4B 短前向，9B 只抽样复核；单 A40，Colab 可选。

| 文献 | 概要与撞车边界 | 本地 PDF |
| --- | --- | --- |
| Sobhani 等，[*Time Present and Time Past: Benchmarking Large Language Models on Temporally Evolving Document Understanding*](https://arxiv.org/abs/2608.08512) | TIDE 在演变中的官方文件中找适用版本并拒绝错误版本；不验证两个都适用的历史版本能否合并同名数值。 | [本地](papers/sobhani2026_tide_2608.08512.pdf) |
| [*Temporal Misgrounding in Legal RAG: A Versioned-Corpus Benchmark for French Tax Law*](https://proceedings.mlr.press/v356/cymbler26a.html) | 法规历史值与正确版本证据，用可执行规则评答案；不是横跨两个正确版本的口径许可/条件转换。 | [本地](papers/cymbler2026_temporal_misgrounding.pdf) |
| [*StructHallu-Drift: Benchmarking Structured Hallucinations Under Schema Evolution in LLMs*](https://aclanthology.org/2026.surgellm-1.22/) | 考察模式变化下的结构化输出失误；仍须另外证明对同名、同类型但实际口径改变的真实数据有什么增量。 | [本地](papers/structhallu_drift_acl_2026_22.pdf) |
| Kim 等，[*Large Language Model–Assisted Semiautomated Data Harmonization Pipeline for the Multiple Chronic Disease Disparities Research Consortium: Framework Development and Comparative Validation Study*](https://ai.jmir.org/2026/1/e93996/) | 已有人机结合的字典对应、代码变换与验证；通用 LLM 数据 harmonization 不能当贡献。本题剩的是已定正确版本的真实断点下，核查有条件转换与不可比较。 | 官方页面在线；PDF 未落盘（直链返回非 PDF） |

### B：模拟用户早说一句话，是否会改变小 Agent 策略排名？（高重叠、等待数据）

同任务、同必要信息、同工具、同成功标准，随机改变某一个字段首次披露时机；另有等长度的无关字段改时点作为对照。在相同任务集比较不同询问/执行策略的净效用和配对排名，只改变披露时点而不改变用户可提供的信息。单 A40，4B 短推，无训练。须先有真实行为证据，覆盖至少 30 个独立可回放任务，并确认早/晚都有实际合理性；只在获准后手工审阅 [TAU-USI 数据卡所述受控数据](https://huggingface.co/datasets/cmu-lti/tau-usi/blob/main/README.md)，不下载或训练、不把固定旧轨迹当反事实。若强缺项规则距公开信息上界小于 5pp，或排名只在不自然脚本条件下翻转，停。

| 文献 | 概要与撞车边界 | 本地 PDF |
| --- | --- | --- |
| Jain、Sandhu，[*UserProxyBench: Evaluating LLM User Simulators for Agent Benchmarks and Training*](https://arxiv.org/html/2609.38043#S3) | 已发现提前泄露常见，固定同一被测 Agent 的成功轨迹中，过早披露与更少工具调用关联；未随机操纵时机，也没测小 Agent 策略间的交互。 | [本地](papers/jain2026_userproxybench_2609.38043.pdf) |
| Zhou 等，[*Mind the Sim2Real Gap in User Simulation for Agentic Tasks*](https://arxiv.org/abs/2603.11245)；[*Lost in Simulation: LLM-Simulated Users are Unreliable Proxies for Human Users in Agentic Evaluations*](https://aclanthology.org/2026.acl-long.2192/) | 真人与模型用户的评测差异已经被直接研究，不能以测一个 sim-to-real 差为新贡献；需要实测同一字段早晚与策略的定向交互。 | [Zhou](papers/zhou2026_sim2real_2603.11245.pdf) · [Lost](papers/lost_in_simulation_acl_2026_2192.pdf) |
| Liu 等，[*Disclosure-Gated User Simulation for Companion-Agent Evaluation*](https://arxiv.org/abs/2609.00982) | 已做行为触发式披露门控，并报告其消融改变 12 系统排名。泛称「披露方式会影响策略排名」已碰撞；只能保留在同内容、同轨迹前缀的字段时序操纵下，能否识别不同小模型策略的收益机制。 | [本地](papers/liu2026_disclosure_gate_2609.00982.pdf) |

## 后续如何避免重复

对每条论文主张先记五项：固定什么、操纵什么、结论测什么、在哪类样本、与最近三篇原文已做内容如何区分。按主张对照，而不只按论文标题。每次改核心表述就再跑一遍，并将数据无法取得、规则已经足够和未能复现的结果保留。未下载的文献只保留在线引用，未将下载内容提交或公开。
