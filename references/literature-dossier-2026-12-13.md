# 本地核心文献档案与边界对照（2026-12-13）

**署名：** Nanami
**配套文件：** `references/references.bib`（可直接导入论文）、`references/download_papers.ps1`（本机一键下载全部开放获取 PDF 至 `references/papers/`；PDF 已由 `references/papers/.gitignore` 排除出 Git 以防仓库膨胀）。

---

## 一、2026 极近邻文献（必须正面引用并做精确理论划界）

| 引用键 | 文献与标识符 | 核心结论 / 定理 | 与本论文新理论主线的精确边界 |
|---|---|---|---|
| `almamun2026when` | Al Mamun, Ameen & Islam (2026), *When Better Models Play Worse*, `arXiv:2612.08749` | 在不完全信息游戏（Pokémon Showdown 等）上开展 2×2 实验，研究模型准确率、放置位置（动作先验 vs 树内模型）与搜索预算的交互效应 | **必须正面引用**。其动作先验（prior over our actions）不同于我们的隐状态后验（posterior over hidden histories conditional on opponent's past actions）× 未来对手响应分解；我们的**命题 6/7** 为其经验现象补上了精确交互界、单因素无害反例与归因不可识别性理论 |
| `nguyen2026scalable` | Nguyen, Seo & Wang (2026, WWW 2027), *Scalable Opponent Strategy Estimation in Imperfect-Information Games*, `arXiv:2611.40619` | 提出 `SLME / OISR`，在 Leduc 等不完全信息博弈上证明可表对手下的渐近观测等价（Theorem 1） | **核心理论分离锚点**：观测等价足以识别真实动作价值 $Q_{00}$ 与最优策略，但**命题 7** 证明即使在无穷历史下，观测等价仍无法识别模块化误差归因（四世界识别率上限 25%） |
| `guo2026safe` | Guo (2026), *Safe Observation Capacity under Showdown Censoring*, `arXiv:2608.09954` | 研究选择性摊牌删失下的对手可观测容量（Theorems 2–3），利用主动摊牌探针与序列形式流守恒分析被动删失纤维（censored-fiber directions） | **关键差异化**：Guo 依赖主动摊牌探针与流守恒解弃牌删失；我们的 **Leduc 无放回发牌矩阵可识别性**证明在**完全零摊牌（100% 弃牌删失）**下，只要发牌耦合矩阵 $A_1, A_2^{(c_{\text{pub}})}$ 满秩仍可被动求逆恢复，但逆矩阵范数 $\|A^{-1}\|_\infty$ 与到达率下界 $\pi_{\min}$ 给出有限样本方差鸿沟 |
| `nashdreamer2026` | NashDreamer Authors (2026), `arXiv:2609.01549` | 讨论去中心化不完全信息世界模型中策略与环境动态纠缠导致的可识别性困难 | 与命题 7 形成互补：我们把不可识别性精确落到单决策器四格归因（`00/10/01/11`）的严格 25% 贝叶斯上界，并给出可识别秩判据 |
| `aguilarmartin2026coverage` | Aguilar Martín (2026), `arXiv:2607.14169` | 分析错误推断函数的覆盖率与验证轨迹数 | 样本量针对离线验证轨迹，而非固定评估器下有限在线模拟预算的双向符号变化 |

---

## 二、覆盖旧命题 1–5 的经典数学与博弈先例（`paper/priority-audit.md` 核验）

| 引用键 | 文献与标识符 | 覆盖的旧命题 / 关键公式 | 在新论文中的定位 |
|---|---|---|---|
| `berk1966limiting` | Berk (1966), *Annals of Math. Stat.* | 覆盖旧命题 1（误设下贝叶斯后验向 KL 最近点集中） | 引用作为有限库后验坍缩的经典基础 |
| `southey2005bayes` | Southey et al. (UAI 2005), `arXiv:1207.1411` | 弃牌时对隐牌边缘求和的扑克对手贝叶斯建模（§§3.3–3.4） | 引用作为 Leduc 边际似然与 EM 收缩的直接先例 |
| `hamadneh2019rational` | Hamadneh et al. (2019), `arXiv:1906.11037` | 公式 (9)–(10) 直接覆盖旧命题 3（单纯形上有理 Bernstein 系数比界） | 降级为数值证书工具，不宣称理论首创 |
| `shteingart2020majority` | Shteingart & Loewenstein (2020), `arXiv:2002.03153` | Theorem 2 / 公式 (7) 与旧命题 4 奇数多数投票递推完全同构 | 仅将两阶段例子保留为说明性构造 |
| `russo2016controlling` | Russo & Zou (AISTATS 2016, PMLR 51) | Proposition 1（$\sigma\sqrt{2I}$）连常数直接推出旧命题 5 局部遗憾上界 | 降级为推论直接引用 |
| `nguyen2024lookahead` | Nguyen & Ramanujan (ICAPS 2024), `arXiv:2212.05208` | 对抗 UCT 探索条件下的前瞻病态（Theorem 1） | 作为“更多搜索反而变差”的直接树搜索先例引用 |
| `ge2024safe` / `milec2025adapting` | Ge et al. (ICML 2024) / Milec et al. (2025, `arXiv:2501.10464`) | 对手模型误差下的安全适应与深度截断外对手组合 | 对比其最坏情况可利用度保证与我们的有限预算符号退化与归因理论 |

---

*Signed: -Nanami — 2026-12-13*
