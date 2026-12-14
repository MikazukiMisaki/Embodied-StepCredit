# Adversarial Review of Embodied-StepCredit v5

**Reviewer:** Grok Web  
**Date:** 2026-12-14  
**Baseline:** main `d9bb5f9`  
**Scope:** Strict read-only adversarial review + Action Editor perspective of the v5 manuscript (`paper/manuscript.typ` / `paper/manuscript-v5-2026-12-14.pdf`), mathematical supplements (`paper/interaction-proofs.md`, `paper/interaction-priority.md`), literature audit (`docs/extended-literature-audit-nanami.md`), preregistration (`PREREG.md`), handoff (`HANDOFF.md`), and adaptive-budget results (`docs/adaptive-budget-results.md`).

No modifications to source, no execution of sealed confirmatory scripts, no access to sealed opponents `mccfr_201..205`, no GPU/SSH.

---

## 维度 1：核心创新性与 2025–2026 近邻划界

**真实增量（可保留）**  
- **Theorem 1**（正文 p.4 / App. A）：固定 continuation 下交互项 `|(δb)ᵀδr|` 的紧界 + 单步二元玩具中 00/10/01 的完整 rollout-return 与 recommendation law 严格相同，而 11 在奇数样本多数表决下严格反转。这不是纯初等代数——它给出“搜索器看不到单模块替换却看到联合替换”的操作反例，直接服务有限预算搜索叙事。  
- **Theorem 2**（正文 p.5 / App. A）：四个观测等价世界，最佳动作已识别，但两个混合格斜率符号的联合 Bayes 准确率仅 1/4、边际 1/2。这比 Guo 的 residual-space / 全策略不可区分更具体（针对两个可修复模块的符号）。`interaction-priority.md` 已正确标注与 Guo Prop. 1 的重叠并划界。  
- **Leduc 零摊牌推论**（Thm 3 后）：无放回发牌下 `A₁`、`M_c` 显式可逆，被动日志（屏蔽对手牌与终局收益）即可恢复正父支持上的行为。这是具体、可验证的贡献。  
- **§5 候选共识失败反例**（`docs/adaptive-budget-results.md`）：五候选最小预测 +0.01734，真实整局 −0.06507，且 128/128 批全亏。诊断清晰（前四位置贡献 84.65% 损失）。

**易被 dismiss 或过度声明的部分**  
- Thm 3 的一般秩准则直接来自 Guo App. A.5 Prop. 4（`interaction-priority.md` 已承认），Leduc 特例是应用而非新工具。  
- Thm 4 是标准本地无偏协方差 + Pinsker 极小极大界，常数与 Leduc 条件数绑定后才有价值；单独看偏教科书。  
- 摘要与引言对“search degradation”的表述在开发面板上成立，但若未明确“仅开发对手”，审稿人会视为过强。

**漏引风险（必须补）**  
- **Ganzfried (arXiv:2508.17671)**：序列形式一致对手建模 + 贝叶斯可识别性假设。直接相关 Thm 3–4 的被动识别通道与一致性。当前完全未引，风险高。  
- **Caen et al. StratFormer (arXiv:2604.25796)**：Leduc 神经对手建模 + 两阶段课程，+0.106 BB/hand 平均利用。虽非理论，但作为 2026 Leduc OM 基线必须引，否则“仅固定库 4 模型”显得过时。  
- **Li & Huang CS-RNR (arXiv:2607.28520)**：同一测试床（Leduc / Liar’s Dice / 5-rank Leduc）的置信调度安全利用。重叠中等，需在 Related Work 明确“我们不主张安全证书，只研究双角色交互与预算斜率”。  
- **Li & Huang Safe Subgame (arXiv:2611.25981)** 与 **Park et al. (arXiv:2610.40999)**：前者多玩家 resolving 安全，后者连续信念失配鲁棒控制。主题邻近但机制正交，可简短引用以展示覆盖广度，漏引风险较低。

已引文献（Al Mamun / Nguyen / Guo / Holeček / Aguilar / Ge / Milec）的划界在 `interaction-priority.md` 与 Nanami 审计中做得较扎实，但正文 Related Work 必须同步这些精确页码/定理边界，否则审稿人会认为划界不足。

---

## 维度 2：数学严谨性与理论—实验叙事割裂

**证明检查（`interaction-proofs.md` + 正文）**  
- Thm 1：多数表决增量、`F_{2m}=F_{2m-1}`、正交性展开均正确；Scope 段落明确指出多值收益（Leduc chips）与 CRN 会破坏分布相等。边界清晰。  
- Thm 2：四世界表与转录律相等的归纳正确；Bayes 1/4 计算无误。  
- Thm 3：秩条件与 Guo 残差空间一致；Leduc 逆矩阵（`A₁^{-1}=2**1**1ᵀ−5I`、`M_c^{-1}`）显式给出并数值验证。  
- Thm 4：本地无偏下界与 Pinsker 风险界标准，奇异向量选择正确。固定设计与随机行两种情形均覆盖。

**核心拷问（Two-Paper Split）**  
Thm 1–2 的关键假设是玩具中 `Q₁₀=Q₀₁=Q₀₀`（单替换不可见），而 Leduc 实证明确不满足此条件（正文 p.3 与后续四格分析）。Thm 2 证“修复符号不可识别”，Thm 3 证“Leduc 满秩可识别”——逻辑上不矛盾（前者是混合细胞符号，后者是行为概率），但读者极易感到割裂。

当前桥接靠“factorial cells + closed-loop 分解”支撑，但不够强：正文未明确写出“Leduc 中联合替换（11 vs 00）是退化的充分条件而非必要条件，与玩具的严格不可见性不同”。修补建议：在 §3 末或 §4 首增加 1 段“Transfer of the interaction mechanism”，用已有四格收据（`results/continuation_cells_2026-12-13.json`）定量说明“仅联合替换时出现负斜率”的经验对应关系，并承认玩具是极端情形。

---

## 维度 3：实验设计、统计口径与外部效度

**杀伤力评估**  
- 开发面板 + 单一 288 信息集 Leduc + 固定 4 模型库 + `dev_handcrafted_v1` 主导多项核心结论 + `PREREG.md` 明确 DRAFT 且“Independent evaluation remains pending”（摘要与页眉均标注）。在 NeurIPS/ICML 主会这是硬伤；在 TMLR 也需大幅降调主张。  
- 同一求解器家族（MCCFR 1, 101–105）的泛化表述必须严格限定为“公开种子敏感性”，不可写“solver family”。  
- 根简单遗憾（chips/decision，负为改善）与闭环整局收益（chips/hand，正为改善）的符号约定在正文 p.3 已定义，但仍易误导。所有图表与摘要必须强制标注单位与符号方向。  
- §5 负结果（自适应 −0.00791、共识 +0.01734 却全亏 −0.06507）诊断扎实，但审稿人会问“这是启发式设计太差还是普遍现象”。当前证据仅覆盖一种两折 + EM 规则。反驳需：(i) 明确这是“候选共识失败的操作反例”而非“所有自适应均失败”；(ii) 补充至少一种简单基线（如固定高档或历史回报选择器）的对照，证明不是唯一 strawman。

**绝对必须补（冲刺主会）**  
1. 完成 `PREREG.md` 封存独立评估（至少 201–205 + 两名盲写策略）。  
2. 更大博弈或神经对手：6-rank Leduc 或 `liars_dice(1,6)` 上引入至少一个神经/深度模型（哪怕只是 StratFormer 风格的 frozen 对手）。  
3. 手写对手主导结论的消融：去掉它后核心交互现象是否仍在。

锦上添花：更多搜索器、跨游戏正负对照的完整曲线、在线延迟测量。

---

## 维度 4：写作、篇幅、结构与图表

- 摘要与引言精炼有力，页眉“DEVELOPMENT STUDY / Independent evaluation pending”诚实。  
- 正文 15 页偏紧，理论部分（Thm 1–4）信息密度高，实证部分图表引用收据充分，但部分关键数字（如 −0.06507、128/128）藏在附录或 docs 中，正文应提升。  
- 符号前后一致（`Q_ij`、`H`、`ΔV`），无重大重载。  
- 附录 B（旧命题 1–5 降级为 Lemma B.1–B.5）篇幅可接受，但需在正文明确“无优先权主张”，否则审稿人会质疑附录必要性。  
- Refs 格式与正文引用匹配良好；需补入 Ganzfried、StratFormer、CS-RNR。

---

## 维度 5：分区与刊会裁决

**NeurIPS / ICML 主会（假设压缩至 9 页正文，当前实验不变）**  
- 模拟评分：**3.5 / 10**（Reject）。  
- Top 3 拒稿理由：  
  1. 外部效度极弱（单一 Leduc + 开发面板 + 手写主导 + 独立评估 pending）。  
  2. 理论与实证桥接不足，读者易视为两篇拼接。  
  3. 近邻漏引（尤其 Ganzfried 一致性与 StratFormer 神经基线）+ 主张校准不足。  
- 升至 Accept 的最小硬补强：完成封存独立评估 + 至少一个更大博弈或神经对手 + 明确桥接段 + 完整文献划界。

**TMLR（无硬页数，重 Claim-Evidence Alignment）**  
- 当前 v5：**Borderline**（接近 Accept，但未达）。  
- 必改项：  
  1. 全文主张降调为“development study on Leduc, independent evaluation pending”。  
  2. 补齐漏引与精确划界段。  
  3. 增加理论-实证桥接段。  
  4. 负结果明确为“操作反例”而非普遍否定。  
  5. 附录旧命题优先权声明强化。  
  完成后可达 TMLR Accept。

---

## 维度 6：按优先级排序的可执行修改清单

| 优先级 | 修改项 | 锚定位置 | 预期影响 |
|--------|--------|----------|----------|
| **P0** | 全文（摘要、引言、结论、页眉）强制标注“development only, independent evaluation pending”；所有主张限定于公开对手与开发面板 | 摘要、p.1、页眉 | 消除最致命的过度声明 |
| **P0** | 在 §3 末或 §4 首增加“Mechanism transfer”段，用已有四格收据定量桥接玩具不可见性与 Leduc 联合替换现象 | 正文 p.4–6 与 `continuation_cells` 收据 | 修补叙事割裂 |
| **P1** | Related Work 补 Ganzfried、StratFormer、CS-RNR，并同步 Nanami 审计的精确边界 | §6 / Refs p.16 | 消除漏引风险 |
| **P1** | 将 −0.06507 / 128/128 全亏与前四位置 84.65% 提升至正文 §5，并明确“候选共识失败反例” | 正文 §5 与 `adaptive-budget-results.md` | 强化负结果说服力 |
| **P1** | 附录 B 开头明确“旧命题无优先权主张，仅作支持引理” | App. B | 避免审稿人质疑附录 |
| **P2** | 完成 `PREREG.md` 封存独立评估（201–205 + 盲写） | `PREREG.md` + HANDOFF | 主会必需 |
| **P2** | 在 6-rank Leduc 或 Liar’s Dice 上引入至少一个神经/深度冻结对手 | 新实验 | 外部效度跃升 |
| **P2** | 手写对手消融：去掉后核心交互与预算退化是否仍在 | 现有收据重分析 | 降低单对手依赖 |

---

## 总评审意见（Meta-Review）

当前 v5 是一份**严谨、诚实、机制诊断清晰的开发研究**，理论部分（尤其 Thm 1 的操作反例与 Thm 2 的修复符号不可识别）有真实增量，Leduc 零摊牌识别与自适应预算共识失败的诊断具有参考价值。然而，它目前处于**单一玩具博弈 + 开发面板 + 独立评估 pending**的阶段，理论与实证的桥接不够紧密，且存在关键近邻漏引。

**真实水平裁定：TMLR Borderline（完成 P0+P1 后可达 TMLR Accept）；NeurIPS/ICML 主会 Reject（需 P2 硬补强才可能进入 Borderline）。**  
更适合 IEEE CoG Full / AAAI 游戏 AI 轨道或 Workshop，而非当前目标的主会。若目标坚持 NeurIPS/ICML，必须先完成封存独立评估并扩展外部效度；若转向 TMLR，优先完成主张校准、桥接与文献补强即可投稿。

---

*Generated by Grok Web on 2026-12-14 as an independent adversarial reviewer. This document is a read-only assessment and does not modify any other files in the repository.*
