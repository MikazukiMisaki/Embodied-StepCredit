# v5 论文骨架重构蓝图与投稿去向对标（2026-12-14）

**署名：** Nanami
**审读基线：** `paper/manuscript.typ`（v4，commit `ce894b0`，687 行，22 页 `paper/manuscript-v4-2026-12-14.pdf`）
**协同边界：** 本蓝图以独立文档落盘，不修改 `paper/manuscript.typ`、`HANDOFF.md` 或 Astra 正在开发的 `src/leduc_adaptive.py`。

---

## 一、v4 现行稿件的结构诊断

当前 v4 稿件的数学内核和实验收据质量已达顶会门槛，但正文组织仍呈**“新头接旧身”**的拼接状态：

1. **核心理论被埋进 `= Motivation`：** 论文真正具备独立理论贡献的 **命题 6–9**（`L75–L121`）目前仅作为第 1 节 `Motivation` 的四个二级小节，在视觉层级上甚至低于后面探索性的开发小节。
2. **一级标题碎片化（14 个一级大节）：** 从第 2 节 `Experimental design` 到第 13 节 `Replanning under a correct model`，正文按开发时间线平铺了 12 个一级实验大节（含大量已终止的负结果探索，如历史回报换模、分轮阈值规则、旧命题 1–5），审稿人前 3 页很难一眼看出“论文的 3 个主声明是什么”。
3. **旧命题编号与新主线倒置：** 摘要和引言已声明不主张旧命题 1–5 的首创性，但正文后半段仍沿用“Proposition 1–5”的旧编号，而真正作为主定理的新结果编号反而排在“Proposition 6–9”。在 v5 重组时必须把核心理论重编号为 **Theorem 1–4（或 Proposition 1–4）**，旧命题 1–5 统一退居附录并标注为辅助引理/说明性构造（Lemma A.1–A.5）。
4. **方法节处于未决悬空态：** `L606–L611`（`== What could a logger learn?`）末尾仅放了一段尚未实现的自适应预算设想；需等 Astra 的 8 批 CPU 实测结果落地后，按成败双分支决定 v5 第 5 节形态。

---

## 二、v5 目标骨架（6 节正文 + 5 份结构化附录）

**主标题维持：** *When Opponent Model Errors Interact: Identifiability and Search Degradation in Imperfect-Information Games*

| v5 章节 | 建议标题 | 核心职责与承载主张 | 目标篇幅（TMLR / 8页会议） |
|---|---|---|---|
| **§1** | Introduction | 提出核心科学问题（单模块看似无害为何联合拖垮搜索？可见历史能否归因？）；直接列出 3 条清晰贡献；一句话声明范围与与 2026 近邻三篇（`2612.08749`、`2611.40619`、`2608.09954`）的理论边界 | 1.5 页 / 1.2 页 |
| **§2** | Problem Setup & Factorial Intervention Framework | 定义不完全信息博弈、固定参考后续 vs 对齐重规划后续、四格干预 `00/10/01/11`、精确有限采样律积分（原 `L122–L139`） | 1.5 页 / 1.0 页 |
| **§3** | Theory: Error Interaction, Non-Identifiability, and Finite-Sample Limits | **全篇理论核心**，将原 Prop 6–9 升级为主定理并重编号：**Thm 1**（双误差交互 span 紧界 + 单因素全同但联合严格退化）、**Thm 2**（四世界观测等价与 25% 联合 / 50% 单模块归因上限）、**Thm 3**（线性观测纤维秩判据 + Leduc 零摊牌满秩发牌推论）、**Thm 4**（满秩通道的局部 Cramér-Rao 与截断 Minimax 平方误差下界 + 未知上游到达 $w$ 归约） | 3.5 页 / 2.2 页 |
| **§4** | Empirical Mechanism in Leduc Poker | **精炼主实验主线**：① 24→384 精确四格主效应与对手构成敏感性（含 `dev_handcrafted_v1` 似然-决策背离与 `dev_fold_biased` 符号边界）；② 768→12,288 大预算三搜索器（Flat MC / Root-UCB1 / UCT）与匹配/对齐后续交叉四格；③ 六公开 MCCFR 种子的逐信息集/逐动作局部归因（`I1`/`I19` 共现、73.12% 留一覆盖、以及“高访问低病态”反直觉诊断） | 4.5 页 / 2.3 页 |
| **§5** | Identifiability-Aware Regularization & Budget Allocation *(双分支预案)* | **见第三节双分支裁决**：若 Astra 8 批实测在真实等成本下显著获胜，则作为正式方法节；若持平或被诊断开销抵消，则收缩为 0.8 页“Implications for Adaptive Budgeting”分析负结果并下沉细节至附录 | 2.0 页 / 0.8 页 |
| **§6** | Related Work, Limitations, and Conclusion | 精准对照 `2612.08749`、`2611.40619`、`2608.09954`、`2609.01549` 及经典先例（Berk, Southey, Russo & Zou, Ge, Milec, Nguyen & Ramanujan）；明确诚实声明开发面板边界与 `PREREG` 独立确认待执行状态 | 1.5 页 / 0.8 页 |
| **App. A** | Complete Proofs & Adversarial Edge Cases | `paper/interaction-proofs.md` 完整证明、偶数样本等价性 $F_{2m}=F_{2m-1}$、随机设计 Horvitz-Thompson 可达性、块矩阵反例、6 牌无花色同构推广 | 附录 |
| **App. B** | Supporting Identities & Illustrative Constructions (Former Props. 1–5) | 原命题 1–5（明确标注引用先例、无首创声明）：KL 集中、收益/损失恒等式、39% 混合 Bernstein 证书、两阶段闭环反例、对齐 rollout 上界 | 附录 |
| **App. C** | Negative Method Trials & Exploratory Diagnostics | 历史回报换模（`value_selector`）、保守换模（`switch_pilot`）、分轮 UCT 阈值规则（`round_allocation`）、温度与收缩网格扫描（`shrinkage_em_nanami` / `prior_sharpness`） | 附录 |
| **App. D** | Secondary Game & Robustness Checks | 单骰三面 Liar's Dice 转移与匹配对照（`dice_transfer` / `dice_continuation`）、跨库迁移、128 批历史方差 | 附录 |
| **App. E** | Reproducibility, Code Verification & Preregistration Protocol | `verify_*.py` 清单、收据 SHA-256 索引、`PREREG.md` 摘要、隔离盲写协议（`blind-author-kit.zip`） | 附录 |

---

## 三、v4 现有章节逐行迁移映射表（`paper/manuscript.typ` L64–L687）

| v4 原行号与标题 | 当前角色 | v5 归宿 | 处理动作 |
|---|---|---|---|
| `L64–L68` `= Motivation` | 引言 | **§1** | 保留并扩充三项核心贡献列表与 2026 近邻一句话划界 |
| `L69–L74` `== A local counterexample` | 终局局部反例 | **§1.1 / §2** | 保留作 1 段直觉引子（16→512 遗憾上升） |
| `L75–L121` `== Prop 6 / 7 / 8 / 9` | **新理论核心** | **§3 (Thm 1–4)** | 升级为独立大节，补齐对抗审稿中的 3 项高优先级数学说明（见 `docs/proofs-adversarial-review-nanami.md`） |
| `L122–L139` `= Experimental design` | 四格定义与精确积分 | **§2** | 保留精简，加入固定参考后续 vs 对齐后续的统一记号 |
| `L140–L187` `= Development results` | 24→384 主效应 | **§4.1** | 保留核心四格表与对手构成敏感性 |
| `L188–L211` `= Robustness and interpretation` | 历史方差、闭环、数值核对 | **§4.1 + App. E** | 保留 1 段摘要于 §4.1，细表移至 App. E |
| `L212–L235` `= When prediction and decisions disagree` | 旧 Prop 1（KL 集中） | **§4.1 (1段) + App. B** | 保留 `handcrafted` 似然-决策背离的经验数字，旧 Prop 1 下沉 App. B |
| `L236–L274` `= Why finite simulation can help` & `Sensitivity to mixtures` | 旧 Prop 2、旧 Prop 3（39% 混合） | **App. B** | 下沉为辅助分析，正文 §4.2 一句话引用 |
| `L275–L334` `= Adaptive allocation` & `Selecting a budget` | 历史回报换模 / 保守换模 | **App. C** | 作为有价值的负结果完整归档于 App. C，避免稀释主文 |
| `L335–L360` `= Exploratory transfer checks` | 树搜索小试 & Liar's Dice | **§4.2 + App. D** | 树搜索并入 §4.2，Liar's Dice 移入 App. D（正文 3 句交代跨博弈边界） |
| `L361–L423` `= Large budgets in adaptive search` | 768→12,288 三搜索器 + 单因素分解 | **§4.2** | 保留主图（四格八档曲线）与核心表，是实证支撑 Thm 1 的最强证据 |
| `L424–L476` `= Allocating search by betting round` | 分轮 HL/HH 事后交换与阈值负结果 | **App. C** | 下沉至 App. C；若 §5 走 Branch A，将其作为基线对照之一 |
| `L477–L584` `= Replanning under a correct model` | 旧 Prop 4/5、对齐后续交叉四格、Dice 匹配 | **§4.3 (核心) + App. B/D** | 保留“对齐后续下四格交叉与 6 种子 MCCFR 退化”支撑主线；旧 Prop 4/5 下沉 App. B，Dice 匹配下沉 App. D |
| `L585–L611` `= Where additional simulations cost chips` & `What could a logger learn?` | 六种子逐信息集归因 + v4 预算预告 | **§4.4 + §5** | 保留为核心诊断节（`I1`/`I19`、73.12%、高访问低病态反直觉发现），承接 §5 |
| `L612–L687` `= Relation to previous work` / `Scope` / `Conclusion` / `References` | 相关工作、局限、结论 | **§6** | 补全 2026 三篇近邻的逐定理对照表，统一引用 `references/references.bib` |

---

## 四、§5 双分支决策规则（对接 Astra 正在运行的 `src/leduc_adaptive.py` 8 批实测）

等 Astra 产出 7 对手 × 8 批实测收据后，严格按以下预先判据拍板 v5 的 §5 结构：

- **Branch A（方法晋升主节）：** 若 `leduc_adaptive` 在三家族等权开发面板上，计入拟合/诊断/规划成本后，在真实等期望模拟量下**稳定优于**最强固定/随机等成本基线且配对区间具统计清晰度，则将完整 128 批开发对照写入 **§5**，论文定位为 **“理论边界 + 机制诊断 + 识别感知方法”** 三位一体。
- **Branch B（负结果收口，锁定纯理论+诊断定位）：** 若 `leduc_adaptive` 在真实等成本或计入 CPU 开销后无法超过固定/随机基线，**切勿强行调参硬凑正结果**。直接保留诚实负结果并写入 §5（0.8 页“Why Adaptive Budgeting Remains Hard Under Finite History”，细节入 App. C），将论文彻底定性为 **“交互误差理论 + 归因不可识别性 + 精确局部诊断”** 硬核分析论文（与 `Al Mamun et al. 2026` 和 `Guo 2026` 对标，反而结构更紧致、无“凑方法”嫌疑）。

---

## 五、两条目标投稿通道的裁剪清单

| 维度 | 通道 A：**TMLR**（强烈推荐首投） | 通道 B：**NeurIPS / ICML / AAAI / IEEE CoG**（限页会议） |
|---|---|---|
| **篇幅与结构** | 无硬页数限制；推荐 **14–16 页正文 + 完整 App. A–E** | **8–9 页正文**（IEEE CoG 8 页双栏；NeurIPS 9 页单栏）+ 不限页附录 |
| **与本稿契合度** | **极高**：TMLR 审稿标准明确看重“主张与证据精准对齐”、欢迎诚实负结果与严格理论边界，不强求 SOTA 刷榜 | **高，但需强压缩**：正文必须砍掉所有非主线负结果与次要实验，突出 Thm 1–4 + Leduc 精确四格 + MCCFR 归因 |
| **封存确认要求** | 即使暂无独立确认，只要标题/摘要诚实标注开发边界即可投稿；**若补齐 `PREREG.md` 两位隔离作者盲写 + `mccfr_201..205` 一次开封，录用把握大幅跃升** | 顶会审稿人对“Independent evaluation remains pending”较敏感；**强烈建议在投稿前完成 `PREREG.md` 的唯一一次封存确认运行** |
| **限页版必砍清单** | 无需硬砍，仅按 §1–§6 重排即可 | ① 正文删除旧 Prop 1–5 推导（全移 App. B）；② 删减 Liar's Dice 表（正文保留 3 句结论，表移 App. D）；③ 删减历史回报换模、保守换模、分轮阈值规则正文（全移 App. C）；④ 仅保留 3 张核心图（四格概念图、768→12,288 四格八档曲线、MCCFR 局部贡献分布）+ 3 张核心表（Prop 7 四世界、24→384 主表、MCCFR 六种子归因表） |

---

*Signed: -Nanami — 2026-12-14 (local CPU-free design blueprint, zero edits to Astra active files)*
