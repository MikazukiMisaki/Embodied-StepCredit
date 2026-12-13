# 扩展本地文献逐页定理审计（4 篇 2024–2026 近邻 PDF，2026-12-14）

**署名：** Nanami
**定位：** 补全 `paper/interaction-priority.md`（已审 `2612.08749`、`2611.40619`、`2608.09954`）之外的另外 4 篇本地高近邻 PDF，确保 v5 `§6 Related Work` 对全部关键先例达到页码/定理级精确划界，排除隐藏定理重叠。

| 本地 PDF（`references/papers/`） | 实际作者、标题与页数 | SHA-256 |
|---|---|---|
| `nashdreamer2026_2609.01549.pdf` | Holeček & Lisý (2026), *NashDreamer: Model-Based Reinforcement Learning for Zero-Sum Imperfect-Information Games*, 44 pp. | `f1647ba3889e8043fd6537d8bfb1d0069525ce4dca46f6b6479222383c9ad50b` |
| `aguilarmartin2026coverage_2607.14169.pdf` | Aguilar Martín (2026), *When a Verified World Model Still Loses: Play-Adequacy vs Prediction-Accuracy in LLM-Synthesized Code World Models*, 43 pp. | `192794c6459487ce732b026453b3573b52fa5a626f85b0da7935132c95ebb074` |
| `milec2025adapting_2501.10464.pdf` | Milec, Kovařík & Lisý (2025), *Adapting Beyond the Depth Limit: Counter Strategies in Large Imperfect Information Games*, 9 pp. | `8c7de89a62d646226ee6598705f61cfb07b96b1f22f65b0b54e5ab181799cad5` |
| `ge24b.pdf` | Zhenxing Ge, Zheng Xu, Tianyu Ding, Linjian Meng, Bo An, Wenbin Li & Yang Gao (ICML 2024), *Safe and Robust Subgame Exploitation in Imperfect Information Games*, 16 pp. | `62407ed4ca84543931c51ae4de30c0605be007ed7efb03800166fa6f932c724f` |

---

## 一、逐篇定理与边界对照

### 1. Holeček & Lisý (2026) · `arXiv:2609.01549` (*NashDreamer*)
| 位置 | 原文结果 | 与本论文 v5 主定理（Thm 1–4）的精确边界 |
|---|---|---|
| pp. 3–4 (`Action identifiability`, `Policy-physics entanglement`) | 未观测对手动作的去中心化世界模型无法区分真实环境转移 $T$ 与被对手策略扭曲的 $T'$，故论证中心化 MARSSM 联合动作建模的必要性 | **无重叠（正交问题）：** NashDreamer 的不可识别性源于**环境物理 $T$ 未知**且对手动作未观测；本论文假定**博弈规则与机会发牌 $T$ 完全已知**，Thm 2 证明即便在已知物理且完全观测公开动作下，单个未知对手的“发信号（信念）”与“后续响应”两角色仍可在观测等价纤维内相互抵消 |
| p. 6 Thm 1; pp. 16–19 Lemmas 1–2, Thm 2, Cor. 1–2 | 分析中心化 MARSSM 的后验坍缩脆弱性、信息集同构世界模型与分支复制/信息划分泄漏的 KL 损失分离，及固定模型下 RNaD 收敛至纳什均衡 | 聚焦在线世界模型表征学习与均衡收敛；不涉及固定预算有限采样搜索的符号反转（Thm 1）、四格修复归因（Thm 2）或无放回发牌逆矩阵样本下界（Thm 3–4） |

### 2. Aguilar Martín (2026) · `arXiv:2607.14169` (*When a Verified World Model Still Loses*)
| 位置 | 原文结果 | 与本论文 v5 主定理（Thm 1–4）的精确边界 |
|---|---|---|
| pp. 15–18 Props. 1–2, Cor. 1; p. 21 Prop. 3, Cor. 2 | 揭示“通过 100% 抽样转移验证门的 LLM 代码世界模型仍会在对局中系统性输棋”：漏检率 $(1-r)^N$ 乘以漏检代价 $\kappa$ 构成危险律，未命中错误区时观测等价 | 与本论文 §4–§5“预测准确率/候选共识与规划收益背离”平行呼应；但其机制是**验证分布对罕见规则区的覆盖缺口**（$N$ 指验证轨迹数），而非同一拟合对手在搜索树内双角色交互导致的**追加搜索预算反而有害** |
| pp. 24–28 Lemmas 1–2, Thms 1–2, Cors. 3–6 | 证明均匀随机门在 $N\gtrsim b^{d_{\max}} p_{\text{chance}}^{-1}\log|\mathcal{I}|$ 下识别所有可达信息集，并给出无枚举错误质量界 $\mu_\sigma(E_f)\le b^{\bar d}\ln(1/\delta)/N$ | 依赖直接比对 `infer_states` 与真实信息集标签（oracle 验证门）；本论文 Thm 3–4 仅利用被动可见日志（遮蔽所有对手底牌和收益），分析无放回发牌通道的矩阵求逆与极小极大估计方差 |
| **p. 33 Prop. 5 (`belief–transition orthogonality`)** | 全真实状态转移数据集 $(s,a,s',u)$ 在定义上不包含观测掩码/信息划分，转移门无法检测 `infer_states` 错误；原文明确注记“观测到观测 $(o,a,o')$ 数据集会约束信息划分” | **重要区分（必须写清）：** Prop. 5 是验证数据格式导致的定义性正交；本论文 Thm 2 恰恰在**信息划分完全已知、且提供任意自适应 $(o,a,o')$ 完整交互轨迹**的更强观测下，证明四格修复归因仍严格受限于 25% 联合 / 50% 单模块上限 |

### 3. Ge et al. (ICML 2024) · `PMLR 235` (*Safe and Robust Subgame Exploitation*, `ge24b.pdf`)
| 位置 | 原文结果 | 与本论文 v5 主定理（Thm 1–4）的精确边界 |
|---|---|---|
| pp. 4–5 Def. 4.1, Thm 4.3, **Thm 4.4**; p. 7 Thms 4.5–4.6 | 提出 Adaptation Safety（$\exp(\sigma')\le\exp(\sigma)$）与 OX-Search；**Thm 4.4 (p.5) 明确指出 OX-Search 仅利用对手在到达子博弈前的估计分布 $\hat p(I_1)$，并假设对手在子博弈内采取最优（最坏）响应**，给出 $(1-\epsilon)\delta$ 的安全收益下界 | **角色解耦对照：** Ge et al. 把对手模型误差严格限制在“子博弈入口信念/到达分布 $\hat p(I_1)$”一侧（`10` 角色），而对未来响应采取最坏情况保护；本论文研究同一拟合模型同时驱动**根后验信念（`10`）与未来模拟响应（`01`）**时的双误差交互（Thm 1）及有限预算收益变化，不主张最坏情况可利用度保证 |

### 4. Milec, Kovařík & Lisý (2025) · `arXiv:2501.10464` (*Adapting Beyond the Depth Limit*)
| 位置 | 原文结果 | 与本论文 v5 主定理（Thm 1–4）的精确边界 |
|---|---|---|
| pp. 2–3 Defs. 1–2; p. 6 **Prop. 5** | 提出 ABD 算法，以策略组合（矩阵值状态）把已知固定对手 $\sigma_2^{\text{fix}}$ 的行为引入深度截断之外；当组合包含全部纯未支配策略时，ABD 产出精确的 $p$-受限纳什响应（$p$-RNR） | 与 Ge et al. 互补：ABD 将对手模型显式推进到**深度截断后的未来响应**（`01` 角色），但假定给定准确 $\sigma_2^{\text{fix}}$ 并关注最坏/受限均衡解；本论文则研究拟合误差在根后验与未来响应间的双向交互、有限采样预算增长的符号反转与被动日志可识别性 |

---

## 二、可直接并入 v5 `§6 Related Work` 的精炼定位段（草稿）

> Beyond the three closest 2026 preprints [Al Mamun et al., 2026; Nguyen et al., 2026; Guo, 2026], four adjacent lines clarify the scope of our results. First, **OX-Search** [Ge et al., 2024, Thms. 4.3–4.6] restricts opponent-model estimates to subgame-entry reach beliefs while guarding against optimal future replies, whereas **ABD** [Milec et al., 2025, Prop. 5] incorporates a known opponent model beyond a depth cutoff to compute restricted Nash responses; neither isolates the two-way interaction when one fitted model drives both root posteriors and simulated replies under finite sampling budgets. Second, **NashDreamer** [Holeček & Lisý, 2026, pp. 3–4, Thms. 1–2] studies policy–physics entanglement when environment dynamics are unknown under decentralized observations, whereas our non-identifiability (Theorem 2) arises with completely known game rules inside an exact observational-equivalence fiber. Third, **Aguilar Martín** [2026, Props. 1–3, Thms. 1–2, Prop. 5] shows that full-state transition accuracy misses rare play-critical rules and is definitionally orthogonal to information-partition inference; in contrast, our Theorem 2 holds even when the information partition is known and all adaptive observation-action transcripts $(o, a, o')$ are available, while Theorems 3–4 characterize when passive own-card stratification nevertheless recovers opponent behavior and why finite histories still limit adaptive budgeting.

---

*Signed: -Nanami — 2026-12-14 (verified directly against local PDF bytes in `references/papers/`)*
