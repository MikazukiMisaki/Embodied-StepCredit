# Independent Red-Team Review & Action Editor Assessment — v5 Manuscript

- **Date:** 2026-12-14
- **Baseline:** `main@d9bb5f9`
- **Target Venues Evaluated:** NeurIPS / ICML Main Track; TMLR
- **Overall Calibration Verdict:** **TMLR Borderline / Major Revision** (currently **Reject, ~3.5/10** for NeurIPS / ICML Main Track; comfortably above Workshop / AAAI-CoG in engineering rigor, not yet ready for top-tier main-track acceptance)
- **Artifacts Audited:** `paper/manuscript.typ` (L0001–L0690 outline & L0341–L0390 full text), `paper/interaction-proofs.md`, `paper/interaction-priority.md`, `docs/extended-literature-audit-nanami.md`, `PREREG.md`, `HANDOFF.md`, `docs/adaptive-budget-results.md`, plus 5 newly archived 2025–2026 arXiv reference PDFs in `references/papers/`.

---

## 维度 1：核心创新性（Novelty）与 2025–2026 近邻文献重叠检查

### 1.1 正文核心声明的真实增量拆解

| 论文模块（锚点） | 真实非平凡增量 | 顶会审稿人最容易 Dismiss 的切入点 | 真实新颖度判定 |
|---|---|---|---|
| **Theorem 1**（`manuscript.typ` L0086；`interaction-proofs.md` §Theorem 1） | 精确构造单步两信号博弈，使单误差格 `10`/`01` 与 `00` 的整条有限采样推荐分布完全重合、唯独 `11` 严格反转，并给出紧的 $\mathrm{TV}(b,\hat b)\operatorname{span}(\delta r)$ 交互上界 | 数学核心是 2×2 Walsh-Hadamard 正交性（$x\perp y$ 使 $\delta b^\top r = b^\top \delta r = 0$ 而 $\delta b^\top \delta r = -2ad$）叠加 Condorcet 多数表决恒等式 $F_{n+2}(q)-F_n(q)=\binom{2m-1}{m}[q(1-q)]^m(2q-1)$。**极易被斥为初等线性代数 + 抛硬币玩具例** | **低—中**（作为说明性反例合格，撑不起顶会主定理） |
| **Theorem 2**（L0106；`interaction-proofs.md` §Theorem 2） | 在全策略观测等价纤维内构造四世界（A/B/C/D），使真实最优动作可识别而单模块修复方向覆盖全部四种符号组合（联合 Bayes 准确率 $1/4$、单边 $1/2$） | 一旦四世界诱导出完全相同的可观测分布（已有先例 Guo Prop. 1），均匀先验下四选一准确率 $1/4$ 是**定义性平凡推论**；且在已知真实最优动作的单步静态博弈里强行问“该修哪个外部损坏模拟器”，动机高度人为 | **低**（对 Guo 纤维不可识别性的包装过重） |
| **Theorem 3**（L0126；`interaction-proofs.md` §Theorem 3） | 把 Guo (App. A.5 Prop. 4) 的残差零空间判据与 Nguyen et al. (Eq. 7) 观测算子组装成序列形式全局可识别秩判据 $\ker[E;M]\subseteq\ker C$ | `interaction-priority.md` 自己已承认与 Guo Props. 4–6 **Direct overlap**。把已知的线性系统可识别充要条件包装成正文 Theorem 3，在 NeurIPS/ICML 必遭“重新包装常识/已有引理”批评 | **极低**（应降级为 Proposition / Background Lemma） |
| **Leduc 零摊牌推论**（L0426；`interaction-proofs.md` §Theorem 3） | 显式写出无放回发牌条件矩阵 $A_1=(2\mathbf{1}\mathbf{1}^\top-I)/5$ 与 $M_c, A_c$ 及其闭式逆（$\kappa_2=5, 4.53$），证明在 100% 遮蔽对手底牌与终局收益下仍可被动恢复全部可达行为策略 | **全篇最具巧思的具体计算结果**，但强依赖“小牌堆无放回发牌的牌效相关性”：对 $R$ 点 $S$ 花牌堆，$\kappa_2(A_1)=RS-1$ 随牌堆线性恶化；对独立私牌博弈（如 Liar's Dice）直接退化为秩 1 彻底失效 | **中—高**（但外推范围窄，属领域特例） |
| **Theorem 4**（L0144；`interaction-proofs.md` §Theorem 4） | 针对已知满秩行随机通道 $q=A\theta$ 的二元动作给出局部无偏 Cramér-Rao 协方差下界 $BB^\top/(4T)$ 与截断 minimax 风险下界 $\frac{1}{256}\min\{1, L^2/T\}$ | 标准线性 Bernoulli 逆问题的 10 行教科书 Cramér-Rao + Le Cam 两点法（$\chi^2$ + Pinsker）；且仅适用于**无摊牌、已知上游到达 $w$、单叶二元动作**，与 §5 带摊牌的实证设定脱节 | **低**（教科书标准界） |
| **§5 候选共识失败反例**（L0328–L0344；`adaptive-budget-results.md`） | 展示五个候选模型一致预测升档正收益（最小预测均值 `+0.01734`），而真实整局收益在 `128/128` 批全亏（`-0.06507`），且自适应预算跑输等量随机混合（`-0.00791`）与更便宜的固定 1,536 档（`-0.00890`） | 五个候选在 `dev_handcrafted_v1` 上两折**全部坍缩到同一个错配 `uniform` 先验**（L0342：“candidate agreement includes duplicate opinions”），导致“一致预测失败”极易被斥为**四模型离散库设计过弱的稻草人（strawman）** | **中**（现象有警示价值，但实验载体过弱） |
### 1.2 已引 2024–2026 文献划界核查

对照 `paper/interaction-priority.md`、`docs/extended-literature-audit-nanami.md` 与 `manuscript.typ` §6（L0349–L0358）：
- **划界扎实、经得起核查的文献：** `Al Mamun et al. (2612.08749)`（己方动作先验 vs 隐状态后验、时间预算 vs 固定样本量）、`Holeček & Lisý (2609.01549)`（未知物理 $T$ 混淆 vs 已知规则下的纤维等价）、`Aguilar Martín (2607.14169)`（Prop. 5 的全状态转移格式缺失观测掩码 vs 已知信息划分且有完整 $(o,a,o')$ 轨迹）、`Ge et al. (ICML 2024)`（OX-Search 仅在入口到达用估计、子博弈内最坏保护）与 `Milec et al. (2501.10464)`（ABD 假定准确 $\sigma_2^{\text{fix}}$）。
- **划界仍有漏洞或过度包装之处：**
  1. **`Guo (2026, arXiv:2608.09954)`：** `interaction-priority.md` 明确写到 Props. 1–2 与 App. A.5 Props. 4–6 存在 **Direct overlap**，但正文 L0352 用轻描淡写的“We use these ideas directly”带过，同时却仍把本质上是其直接推论的结论分别冠以 **Theorem 2** 和 **Theorem 3**。审稿人一旦对照 Guo 原文，会认为作者在**抢占命名权（over-claiming theorem status）**。
  2. **`Nguyen, Seo & Wang (2026, arXiv:2611.40619)`：** 原文 Thm. 1 / Lemma 2 已建立部分历史下带先验正则化的 OISR/EM 精确 MAP 收敛，且 §6.1/§6.3 已在 Leduc 上实测先验强度与在线表现。v5 §5 的两折先验 + 摊牌/非摊牌 EM 收缩与 OISR 高度接近，却未将其纳入对照或说明为何未满足其相干伪计数条件（`interaction-priority.md` 仅在内部笔记提了一句“Generic shrinkage need not meet their coherence inequality”，正文 L0352 未交代）。

### 1.3 五篇未引 2025–2026 近邻文献的漏引风险评估（已存档至 `references/papers/`）

| 未引近邻文献（本地存档路径） | 核实核心内容 | 与 v5 的重叠/冲击点 | 漏引风险等级与必改动作 |
|---|---|---|---|
| **1. Ganzfried (2025/2026, `arXiv:2508.17671`)** *Consistent Opponent Modeling in Imperfect-Information Games* (`references/papers/ganzfried2026consistent_2508.17671.pdf`) | 研究重复不完全信息博弈中序贯/贝叶斯对手建模（BBR）的一致性，显式引入观测函数 $o_i(\ell_t)$ 与序列实现概率，并明确给出一致性充分条件 **(ii) 诱导观测模型可识别（不同策略诱导不同可观测轨迹分布）** | **直接正面撞车 Theorem 2–3！** v5 声称刻画不完全信息博弈被动日志可识别性边界，却漏引了 2025–2026 专门讨论“贝叶斯对手建模一致性与观测模型可识别性”的直接近邻 | **P0（致命漏引）**——必须在 §6（及 §3.3 前置）引用并划界：Ganzfried 假定条件 (ii) 成立并研究有限样本库/BBR 不一致性，v5 刻画条件 (ii) 何时成立（Leduc 无放回满秩）与何时失效（Thm 2 纤维不可识别） |
| **2. Li & Huang (2026, `arXiv:2607.28520`)** *Agents That Certify Their Own Exploits: Confidence-Scheduled Restricted Responses for Safe Opponent Exploitation* (`references/papers/li2026certify_2607.28520.pdf`) | 提出 CS-RNR（基于随时有效置信序列的行为级受限纳什响应），提供逐局可利用度证书；**在 Leduc（288 信息集）、Liar's Dice 和 5-rank Leduc 三个博弈、两套 12 对手套件（36,000 局）上评测**，并明确确立 **“confirmation starvation（确认饥饿）”** 作为数据依赖的安全利用极限 | **毁灭级双重冲击！** (1) **理论与概念重叠：** 其“confirmation starvation”与 v5 Thm 4 / §4.6 的低访问到达估计瓶颈高度呼应；(2) **实证降维打击：** 同为 2026 年 Leduc 对手建模与利用论文，对方做了 3 个非退化博弈（含 5-rank Leduc 与完整 Liar's Dice）× 24 个对手且给出可认证正向方法；v5 仅停留在 3-rank Leduc 开发面板 + 1×3 面骰子且是负结果 | **P0（致命漏引）**——不引必被同一审稿人池当场枪毙；必须精确对比“安全利用证书/确认饥饿（针对对手模型何时足以偏离 Nash）”与“固定模型下追加搜索预算的反转（针对搜索努力本身）” |
| **3. Caen, Winands & Soemers (2026, `arXiv:2604.25796`, Computers & Games 2026)** *StratFormer* (`references/papers/caen2026stratformer_2604.25796.pdf`) | 两阶段课程学习的 Transformer 对手建模与利用元智能体（先 GTO 下训练建模头，再转向利用），评测 12 类对手原型，平均超 GTO `+0.106 BB/hand`，但在 `passive_mid` 等 4 类近均衡/被动对手上仍出现负收益（`-0.058`） | 暴露 v5 §5 仅使用 4 模型离散库 + 表格 EM 的局限性；同时其近均衡对手负收益结果恰恰说明“拟合模型在近均衡对手上适得其反”并非表格库独有 | **P1（中高风险）**——应引用以说明神经端到端对手建模在近均衡对手上同样面临负收益，并承认 v5 未覆盖神经模型作为显式局限 |
| **4. Li & Huang (2026, `arXiv:2611.25981`)** *Safe Subgame Resolving in Multiplayer Games* (`references/papers/li2026multiplayer_2611.25981.pdf`) | 44 页，针对多人不完全信息博弈的在线子博弈重解，每对手单次 BR 遍历即可附带蓝图精炼安全证书 | 与 Ge et al. (ICML 2024) / Milec et al. (2025) 属同一安全子博弈重解脉络，但聚焦多人安全证书而非双角色模型误差交互 | **P2（低—中风险）**——在 §6 与 Ge/Milec 并列一句划界即可 |
| **5. Park et al. (2026, `arXiv:2610.40999`)** *A Robust Approach to Belief Mismatch in Non-cooperative Dynamic Games* (`references/papers/park2026robust_2610.40999.pdf`) | 连续控制/动态博弈中的高斯信念错配，采用滚动时域鲁棒反馈 Nash（自然界注入对抗信念扰动）应对模型误设 | 领域偏控制与机器人（`eess.SY`/`cs.MA`），与离散扩展式扑克搜索技术栈相距较远，仅概念呼应“信念错配下的保守规划” | **P2（低风险）**——§6 一句话跨领域提及即可，不必展开 |
---

## 维度 2：数学严谨性与“理论—实验叙事割裂”风险

### 2.1 Theorem 1–4 与 Appendix A 逐项严谨性审计

基于 `paper/interaction-proofs.md` 的完整证明逐行验算，核心代数推演与矩阵求逆（$A_1^{-1}$、$M_c^{-1}$、$A_c^{-1}$、$\det = 1/25, 1/500, 1/16$、$\|M_c^{-1}\|_\infty=25$、World A–D 的 $Q_{ij}$ 值）**均算术正确**；Theorem 4 中左奇异向量步骤经核验亦成立（设 $B = A^{-1}D^{-1/2} = U\Sigma V^\top$，则 $B^{-1}=D^{1/2}A = V\Sigma^{-1}U^\top$，故对应 $\sigma_1=L$ 的左奇异向量 $u_1$ 确满足 $\|D^{1/2}Au_1\|_2 = 1/L$）；Le Cam 常数 $h^2/4 = \frac{1}{256}\min\{4, L^2/T\} \ge \frac{1}{256}\min\{1, L^2/T\}$ 严格成立（仅截断常数保守了 4 倍）。

但以下 **6 处隐含假设、边界脆弱性与表述硬伤** 会被严格审稿人直接抓出来：

1. **Theorem 1 的分布等价高度脆弱，无法迁移至实证博弈（`interaction-proofs.md` §Theorem 1 Scope；`manuscript.typ` L0362）：**
   - 证明中“均值相等 $\implies$ 整条样本分布与推荐分布相等”**严格依赖 `Play` 收益是二值 Bernoulli 且 `Stop` 是确定性常数**。一旦进入 Leduc 这类多值筹码收益，即使 $Q_{00}=Q_{10}=Q_{01}$ 均值相等，方差和偏度也不同，有限样本推荐分布立刻分裂。
   - 证明排除了共同随机数（CRN）跨动作耦合与自适应树搜索（UCB/UCT）的样本依赖性，且存在偶奇平台效应（$F_{2m}(q)=F_{2m-1}(q)$，仅能靠 $\lceil n_1/2\rceil < \lceil n_2/2\rceil$ 绕过）。
2. **Theorem 2 的问题设定缺乏内生决策动机（`interaction-proofs.md` §Theorem 2）：**
   - 定理明确声明“两个信号下的真实动作值与唯一最优动作均已被可见日志识别”。审稿人必问：**既然智能体已经从日志里知道了唯一最优动作，为什么还要纠结于去修复外部给定损坏模拟器 $(\hat\beta,\hat\gamma)$ 的哪一半？**
   - `interaction-proofs.md` 首段用非正式口语辩称“迁移到新信号过程（transport）或单模块维修成本高”，但 Theorem 2 的正式陈述里**既没有环境迁移算子也没有维修成本模型**，使该定理沦为一个与决策目标脱钩的纯数学构造。
   - *额外核对点：* `HANDOFF.md` 第六轮记录明确提到旧稿曾把 World B 与 World C 标号对调，虽称已在 v5 按收据统一，审稿人交叉核对正文表、Appendix A 与 `interaction-proofs.md` 时若发现任何残留错位即成硬伤（需作为提交前终审项）。
3. **Theorem 3 的“删除结构零坐标”缺少子模型前提（`manuscript.typ` L0126；`interaction-proofs.md` §Theorem 3）：**
   - 对标准有限完美记忆扩展式博弈的完整实现计划多面体 $Y=\{y\ge 0: Ey=e\}$，**不存在任何结构零坐标**（每条合法对手序列都可被某纯策略以概率 1 到达）。只有当 $E$ 额外施加了外部支持集约束时才存在结构零坐标，正文需明示 $E$ 是否允许包含流守恒之外的线性支撑约束，否则该前提显得莫名其妙。
4. **Leduc 零摊牌推论隐含“强探索记录器”假设，在线对局下失效（`interaction-proofs.md` §Theorem 3 Proof）：**
   - 核心恒等式 $v_a = A\,\mathrm{diag}(w)p_a$ 要求**对目标公开前缀，己方在全部 3 种私牌 $i\in\{J,Q,K\}$ 上都有严格正且已知的序列到达概率**。离线随机均匀记录器（5% 探索）满足该条件，但实际对局中强策略或自适应策略经常在第一轮面对加注时以 0 概率携带弱牌（如 J）进入第二轮——不仅导致 $y_{\text{player}}(i,h)=0$ 破坏满秩，而且在闭环自适应对局中记录器自身策略依赖历史，破坏推论所依赖的独立同分布大数律前提！
   - 更致命的是**可扩展性陷阱**：$A_1=(S\mathbf{1}\mathbf{1}^\top-I)/(RS-1)$ 的谱条件数 $\kappa_2 = RS-1$ 随牌堆规模线性增长，52 张牌下 $\kappa_2=51$、方差放大 $O(R^2S^2)$；在独立发牌/掷骰博弈（如附录 D 的 Liar's Dice）中 $A_1$ 秩为 1，零摊牌恢复完全崩溃。
5. **Theorem 4 的“Oracle 归约”在论文自己的 §5 实证场景下不适用（`interaction-proofs.md` §Theorem 4 Oracle reduction）：**
   - Theorem 4 的下界仅对**完全遮蔽摊牌与收益的末步二元决策**成立，作者自己在 `interaction-proofs.md` 承认 *"It need not apply with downstream labels."*。
   - 但 §5 的主方法恰恰**使用了摊牌标签**（`adaptive-budget-results.md` 证明去掉摊牌标签收益再跌 `-0.01723`）！因此 Theorem 4 并不是 §5 估计器所面临统计问题的有效下界。
6. **Theorem 4 的设计独立性假设与序列博弈到达耦合的矛盾：**
   - 在真实 Leduc 对局中，第二轮某前缀的到达概率 $\pi_i$ 不仅取决于发牌，还取决于对手第一轮的未知策略 $w$（即 $\pi_i \propto (M_c w)_i$），所以行频次分布 $D$ **依赖于未知对手参数**，而非 Theorem 4 假定的“与参数独立的设计”。
### 2.2 核心拷问：Two-Paper Split（实质是“三段式拼盘”）风险评估

当前 v5 从读者视角看存在严重的“两篇甚至三篇工作勉强拼接”的割裂感：

```
[板块 A · §3.1–3.2]  Thm 1–2：单步二元玩具博弈 → Q10=Q01=Q00（纯交互反转）& 绝对不可识别（25%）
        ╳  （断层 1：Leduc 多值筹码、单误差格 A01 在 MCCFR 101 上照样退化！）
[板块 B · §3.3–3.4]  Thm 3–4：无放回牌效满秩可识别（0% 摊牌！）& 遮蔽叶节点稀有行方差下界 Ω(L²/T)
        ╳  （断层 2：§5 带摊牌、且 84.65% 亏损发生在常见决策 231/184/93/46 与 I1，根因是先验坍缩错配！）
[板块 C · §4–§5]     Leduc 开发面板实证：768→12288 闭环退化 + 两折四模型自适应预算全败（-0.00791）
```

具体三处逻辑裂缝：
1. **裂缝 1（Theorem 1 vs §4 Leduc）：** Theorem 1 讲“单修哪一半都好、两错叠加才反转”，但 `HANDOFF.md` 第四轮 Step 2 明确记录在 `MCCFR 101` 上 **单误差格 `A01` 自己就退化**；且 Leduc 的闭环退化在 `uniform` 匹配对照中甚至由**无对手误设的后续策略错配**就能触发（Flat MC `-0.01191`）。Theorem 1 并未充当 Leduc 现象的充分或必要机制解释。
2. **裂缝 2（Theorem 2 vs Theorem 3）：** §3.2 刚证“知道最优动作也识别不了单模块修复”（Thm 2），紧接着 §3.3 就证“在本文核心实验博弈 Leduc 里，哪怕零摊牌也能全局满秩识别全部对手行为”（Thm 3 推论）！审稿人会直接困惑：**“既然 Leduc 连零摊牌都是全局满秩可识别的，那你花一整个定理证明不可识别（Thm 2）跟 Leduc 实验有什么关系？”**
3. **裂缝 3（Theorem 4 vs §5 自适应预算失败）：** §3.4 给出稀有访问行的方差下界（Thm 4），§5 却发现：
   - 换用更好的估计器（EM 收缩 vs 库 MAP）在固定高预算确实赢了 `+0.03370` 筹码/局；
   - 真正让自适应预算在 `dev_handcrafted_v1` 上惨亏 `-0.06507`（128/128 批全负）的，**并不是稀有访问方差**——占总损失 `84.65%` 的 4 个信息集（`231/184/93/46`）每批都高频升级（89–115/128 批），真正元凶是**四模型离散库的结构性错配导致两折全部坍缩到同一个 `uniform` 先验**（即被降级到附录 B.1 的 Berk 1966 错配集中），外加**闭环重规划后续分布错配**（被降级到附录 B.4）。

### 2.3 如何修补桥接（具体重构方案）

不要试图把 Thm 1–4 强行写成“逐层推导 Leduc 失败原因的因果链”，而应改写成一条**严密的排除法诊断链（Diagnostic Elimination Narrative）**：
- **统一主问题：** *“什么时候仅靠被动对局日志足以诊断‘加搜索预算是否划算’以及‘该修模型哪一半’？”*
- **四步紧扣的逻辑桥：**
  1. **为什么单看一边不够（Thm 1）：** 即使单模块替换表现正常，根信念与模拟响应的交叉项 $\delta b^\top \delta r$ 仍可在搜索预算增加时翻转收益符号。
  2. **为什么黑箱在线试错不够（Thm 2，须补强“跨环境迁移/成本约束修复”动机）：** 给出反例证明在一般不完全信息博弈中，可观测策略最优性并不蕴含反事实单模块修复的可识别性。
  3. **排除“不可识别性借口”——转入 Leduc（Thm 3 + 推论 + Thm 4）：** Leduc 恰恰是一个**极佳的“无借口”受控实验场**——即便 0% 摊牌，牌效矩阵 $A_1, A_c$ 也满秩可识别（Thm 3 推论），因此 Leduc 中任何预算诊断失败都**不能归咎于渐近不可识别**，而只能来自有限样本估计方差（Thm 4）、模型类错配（Berk 集中）与闭环重规划错配（Lemma B.4）的三重叠加！
  4. **实证解剖三重叠加（§4–§5）：** 在 §5 中明确把 `-0.06507` 亏损与 `+0.03370` 估计增益并置对比，实证展示**“哪怕在满秩可识别博弈里、哪怕补齐了摊牌标签并提升了点估计精度，只要候选族共享模型错配（prior collapse）或忽略闭环到达偏移，共识预算选择依然系统性失效”**。
---

## 维度 3：实验设计、统计口径与外部效度（External Validity）

### 3.1 四大方法学与外部效度致命伤

1. **“全开发面板 + `PREREG.md` 仍为 DRAFT + 独立评估待定”的拒稿杀伤力（`PREREG.md`；`manuscript.typ` L0366, L0675）：**
   - 论文自己反复声明所有 7+5 个对手都已反复检视、探索性分析（768→12,288、手写对手复盘、自适应预算）均未进入预注册主检验，且 `PREREG.md` 明确写着 `Registration status DRAFT`、`Independent evaluation remains pending`。
   - 在 NeurIPS/ICML 审稿体系里，把一个**只跑完开发集、封存测试集原封未动**的草案写成完整论文投稿，极易被直接判定为 **Premature / Incomplete Submission（未完成稿）**。
2. **单一手写对手（`dev_handcrafted_v1`）绑架全篇核心叙事：**
   - 核查 `docs/adaptive-budget-results.md` 的逐对手表：在 7 个开发对手中，自适应预算在 **5 个对手上（CFR 0.5 `+.01717`、CFR 2.0 `+.02386`、偏跟注 `+.00856`、偏加注 `+.04007`、弃牌压力 `+.05511`）其实都赢了等量随机混合**。
   - 主面板最终报出负结果 `-0.00791`，几乎完全是因为**三家族等权赋予了单一人工手写策略 `dev_handcrafted_v1` 高达 $1/3$ 的权重**（单此一席就亏 `-0.03040` vs 随机混合、`-0.06507` vs 低档，`128/128` 批全负），再加上 `MCCFR 1` 亏 `-0.01167`。
   - 不仅 §5，§4.2（KL 胜者玩最差）、§4.3（768→12,288 三搜索器全反转 `-0.10990 / -0.12682 / -0.03068`）、§5 候选共识失败（`+0.01734` vs `-0.06507`）**全由这一个手写对手主导**；L0364 亦承认 *“the hand-written diagnostic was selected after a pilot”*。
3. **同类求解器伪重复与预算约束大面积违约（`HANDOFF.md` 第四轮 Step 2；`adaptive-budget-results.md`）：**
   - `MCCFR 1` 与 `101..105` 本质是同一外部采样 MCCFR 代码的 6 个随机种子。即便在同源 6 种子内部，前十损失信息集的共同交集仅 **2 个**（未达到作者自己设定的 $\ge 5$ 描述门槛），说明局部退化位置连跨种子稳定性都较弱。
   - 自适应预算在 `MCCFR 101–105` 上真实期望模拟量**超支率高达 `245/640`（38.3%）**，其中 `MCCFR 104` 高达 **`116/128`（90.6%）**、`MCCFR 103` 为 **`80/128`（62.5%）**——该算法不仅收益输给随机混合，连自己的计算预算约束都无法在真实对局下守住。
4. **单一微型博弈（288 信息集 Leduc）与极弱次级博弈（1×3 面骰子）：**
   - 附录 D 的次级博弈（L0606：`One three-sided die per player`）比标准 6 面 Liar's Dice 还小，且结果不支持主叙事（L0364：小预算差距跨对手变号、所有匹配后续检查均随预算增加获益）。
   - 与未引近邻 `Li & Huang (2026, arXiv:2607.28520)`（Leduc + Liar's Dice + 5-rank Leduc，24 个对手，36,000 局）和 `Caen et al. (2026)`（12 类对手，Transformer 建模）相比，v5 的实验规模在顶会审稿人眼中过于局促。

### 3.2 统计口径与指标符号切换隐患

- **根简单遗憾（Root Simple Regret，$R_{ij}, D_{ij}, H$，单位 `chips/decision`）：** **越低越好**，$D_{11} < 0$ 是改善，$H = D_{11} - D_{00} > 0$ 是衰减，$D_{11} > 0$ 才是恶化。
- **闭环整局收益（Closed-Loop Payoff，单位 `chips/hand`）：** **越高越好**，负值（如 `-0.10990`、`-0.06507`）才是恶化。
- **已出现的指标分裂：** 在 `docs/adaptive-budget-results.md` 中，同源种子组 `101–105` 相对等量随机混合的**根遗憾改善了 `-0.00121`，但闭环整局收益反而下降 `-0.00325`**；在 `HANDOFF.md` 第二轮中，`dev_handcrafted_v1` 上 UCT 闭环收益下降 `-0.03068`，而根遗憾变化 `+0.00258` 的置信区间 `[-0.00370, +0.00886]` 包含零。
- **修复建议：** 每张表头显式标注 `↓ better` / `↑ better`，并在正文中把“根遗憾改善却闭环亏钱”作为一个独立机制子发现讲清。
### 3.3 §5 负结果的“Strawman（稻草人）”质疑与加固路径

1. **剥离过度泛化，收紧为精确的反例命题：** 明确界定失败条件——**当且仅当所有候选共享同一结构性错配先验（prior collapse）且仅用模型内部模拟评估升档收益时，取候选最小值（conservative min-across-candidates）无法提供安全下界**。
2. **补入非稻草人基线：**
   - 加入**非离散库、带平滑的非参数经验贝叶斯 / Dirichlet-EM 估计器**（消除 4 模型离散先验坍缩，检验共识失败是否消失）；
   - 加入**安全利用 / 置信调度基线**（如 `Johanson et al. 2007` RNR 或 `Li & Huang 2026` CS-RNR 风格的受限响应）以及 **UCT 下的自适应预算对照**。

### 3.4 冲击 NeurIPS / ICML 主会的“绝对必须补” vs “锦上添花”

| 类别 | 具体实验项 | 必要性说明 |
|---|---|---|
| **绝对必须补（缺一不可）** | 1. **完成独立评估（解封或新建独立盲测集）：** 执行 `PREREG.md` 封存确认（或彻底弃用未完成的预注册叙事，在完全独立的新对手集上跑通端到端测试） | 不补必因“开发集过拟合 + 未完成稿”被拒 |
| **绝对必须补（缺一不可）** | 2. **打破单对手与单博弈瓶颈：** 扩展到至少 **2 个非退化不完全信息博弈**（如 **5-rank / 6-rank Leduc** + **标准 `liars_dice(1,6)`** 或 **Rhode Island Hold'em**），每博弈至少 **10–15 个异质对手**（覆盖 CFR、MCCFR、Deep CFR/NFSP、多类规则脚本，确保非单一手写策略主导） | 直接对标 `Li & Huang (2607.28520)` 与 `StratFormer (2604.25796)` 的 2026 顶会实验基准线 |
| **绝对必须补（缺一不可）** | 3. **去稻草人化对照：** 在 §5 补入连续/非参数 Dirichlet 对手模型 + 安全利用基线（RNR / CS-RNR）与 UCT 自适应预算对比 | 否则 §5 负结果无法建立普遍学术意义 |
| **锦上添花（拉高至 Spotlight/Oral）** | 4. **神经对手模型泛化（GPU）：** 在 6-rank Leduc 或更大博弈上引入轻量神经对手模型（如 MLP/Transformer 序列建模头），验证“高预测似然但搜索退化”与“候选共识失败”在神经模型下依然复现 | 把论文从“表格博弈论诊断”抬升到“现代深度学习/搜索融合”受众面 |
| **锦上添花** | 5. **在线真实墙钟延迟测量：** 实测实际在线树搜索延迟而非仅匹配名义模拟量（`adaptive-budget-results.md` 承认“没有测量在线搜索延迟”） | 补齐工程可部署性闭环 |

---

## 维度 4：写作、篇幅、结构与图表呈现

1. **篇幅严重超标与“技术报告/审计备忘录”体例问题：**
   - 正文目前占 **15 页**，距离 NeurIPS/ICML 的 **9 页硬上限**超出 67%。源码存在多处手工 `#pagebreak()`（`manuscript.typ` L0346、L0360、L0379、L0387），把 §6 内部都强行换页，属内部技术报告排法。
   - L0366 直接引用仓库内部文件名 ``The protocol in `PREREG.md` remains a draft.``；L0371–L0377 在结论后插入带页码计数器的 `Guide to the appendices`；L0382 在 `References` 下方插入内部页码注记。此类审计细节应整体移入 Appendix E。
2. **参考文献过薄且引用风格拧巴（p. 16，仅 1 页）：**
   - 31 页论文仅有 1 页参考文献（IEEE 编号格式 `L0383`），且 L0350–L0358 在数字编号下硬写作者名与原始 PDF 页码指针（如 `Prop. 5 on p. 33`）。建议改用 `author-year` 引用风格并按定理/命题编号引用。
3. **Related Work 藏得太深（L0348，第 14–15 页）：**
   - 建议在 §1 末尾放置一张 **6 行×4 列的紧凑文献对比表**，3 秒钟确立与 Guo / Ganzfried / Ge et al. / Li & Huang 的差异化站位。
4. **附录 B（`L0459–L0495`，Lemma B.1–B.5）的冗余与去留：**
   - **Lemma B.1**（Berk 1966）与 **Lemma B.3**（Bernstein 混合证书）删除引理编号、改为正文/附录一句话引用；
   - **Lemma B.2** 仅作辅助恒等式保留 3 行；
   - **Lemma B.4**（`L0480`，两阶段确定性反例）提炼为 §4.4 的一个 Remark / Example，与 Theorem 1 形成“对手误设交互 vs. 后续策略错配”的双翼；
   - **Lemma B.5** 压缩为 §4.4 脚注或留在附录 A 末。
5. **重要发现埋藏过深：**
   - 将“收缩估计器在固定高预算赢 `+0.03370`，但用于自适应预算反而亏 `-0.00791`”以及“固定 1,536 档少用 72% 模拟量还多赢 `+0.00890`”前置到 Abstract 和 Introduction。
---

## 维度 5：分区与刊会裁决（Venue Calibration）

### 5.1 NeurIPS / ICML 主会视角（假定压缩至 9 页正文、保持当前实验内容不变）
- **模拟评分：** **3.5 / 10（Reject；审稿分布预计 3 / 4 / 4）**
- **主要拒稿理由 Top 3：**
  1. **实验规模严重不足且处于未完成态：** 全部结论建立在单一 288 信息集 Leduc 开发面板上，`PREREG.md` 确认性面板原封未动，多个核心负结果由单一手写对手（`dev_handcrafted_v1`）主导，远逊于 2026 同行基准（如 `Li & Huang 2607.28520`）。
  2. **理论贡献薄弱且与实证割裂：** Theorem 1–4 数学工具偏初等，且理论机制（纯交互反转 / 不可识别 / 稀有行无摊牌方差）与实证机制（带摊牌、常见信息集先验坍缩错配）存在明显脱节。
  3. **关键 2025–2026 近邻漏引与 §5 稻草人基线：** 漏引 `Ganzfried (2508.17671)` 与 `Li & Huang (2607.28520)`，且 §5 失败的自适应规则本身存在两折先验坍缩、38% 超支、跑输廉价固定 1,536 档的设计缺陷。
- **升至 Accept（6+）所需的最小硬补强清单：** 完成 `PREREG.md` 独立确认或扩展至 2+ 非退化博弈（5/6-rank Leduc + `liars_dice(1,6)`）× 12+ 异质对手；§5 补入非参数 Dirichlet-EM、RNR/CS-RNR 与 UCT 自适应对照；降级 Theorem 3 并压缩至 9 页紧凑排版。

### 5.2 TMLR 视角（无硬页数限制，重 Claim–Evidence Alignment）
- **当前是否达到 TMLR Accept 标准：** **尚未达到（当前真实落点：TMLR Major Revision / Borderline Reject）**。
- **卡死 Accept 的 5 处必改项：**
  1. 补引 `Ganzfried (2508.17671)`、`Li & Huang (2607.28520)` 与 `Caen et al. (2604.25796)`，将 Theorem 3 降级为归功 Guo & Nguyen 的 Proposition；
  2. 消除 `PREREG.md DRAFT` 悬空状态（要么跑完封存确认，要么撤除未执行的预注册框架并补充独立异质对手套件）；
  3. 按“排除法诊断链”重塑 §3→§4→§5 过渡段，并在 §5 增补“去重复先验 / 非参数平滑”消融；
  4. 统一指标方向标注，清理正文 `#pagebreak()`、内部备忘录式文本与附录 B 化石引理；
  5. 终审核查正文、附录 A 与 JSON 收据中 World B/C 标号 100% 一致。

---

## 维度 6：按优先级排序的可执行修改清单（P0 / P1 / P2）

| 优先级 | 问题项 | 精确锚点 | 具体可执行动作 | 目标刊会收益 |
|---|---|---|---|---|
| **P0** | 漏引 2025–2026 核心近邻 | `manuscript.typ` §6 (L0348–L0359), p.16 Refs | 补引并精确划界 `Ganzfried (2508.17671)`、`Li & Huang (2607.28520)` 与 `Caen et al. (2604.25796)`，补足 Johanson (2007) RNR、Ganzfried & Sandholm 安全利用、Nau (1982) 搜索病态等经典文献 | TMLR & 顶会必改（不改必拒） |
| **P0** | 解决 `PREREG.md DRAFT` 未完成态与单对手主导 | `PREREG.md`; `manuscript.typ` L0364–L0366, L0675; `adaptive-budget-results.md` | **二选一决断：** (A) 完成封存确认评估消除“未完成稿”硬伤；或 (B) 撤除未执行的预注册悬空叙事，补充非 `dev_handcrafted_v1` 的独立异质对手套件 | TMLR & 顶会必改（不改必拒） |
| **P0** | 缝合理论—实验割裂并校正定理级别 | `manuscript.typ` §3 (L0080–L0159), §5 (L0342–L0344); `interaction-proofs.md` | 将 Thm 3 降级为 Proposition；按“排除法诊断链”重写 §3→§4→§5 过渡段；为 Thm 2 补强跨环境迁移或成本约束的正式动机；明确交代 Thm 4 无摊牌下界不直接覆盖 §5 带摊牌设置 | TMLR Accept 关键门槛 |
| **P0** | 解除 §5 稻草人嫌疑（去重复先验消融） | `manuscript.typ` L0342; `adaptive-budget-results.md` | 补一组轻量 CPU 消融：将 4 模型离散库替换为无先验坍缩的连续/Dirichlet-EM 对手估计器，并加入最简安全混合/RNR 对照 | 堵死最致命的审稿人攻击点 |
| **P1** | 统一指标语义与消除技术报告体例 | `manuscript.typ` L0346, L0360, L0366, L0371–L0387 | 删除正文全部手工 `#pagebreak()`、L0382 内部页码注释、L0366 仓库文件名与 L0371 附录目录；改标准引用格式；所有表格标注 `↑/↓` | 显著提升 TMLR/顶会专业度 |
| **P1** | Related Work 前置对比表 & 附录 B 瘦身 | `manuscript.typ` §1, §6 (L0349), App. B (L0459–L0495) | 在 §1 末加入 1 张紧凑文献定位表；将 Lemma B.1/B.3 转为一句话引用；把 Lemma B.4 两阶段反例提炼进 §4.4 | 压缩篇幅、强化首印象 |
| **P1** | 补全次级未引文献与 World B/C 终审 | `manuscript.typ` §6, App. A; `HANDOFF.md` 第六轮 | 简引 `Li & Huang (2611.25981)` 与 `Park et al. (2610.40999)`；逐行核验正文、App. A 与 JSON 收据中 World B/C 标号 | 消除细节扣分项 |
| **P2** | 跨博弈规模扩展（冲击 NeurIPS/ICML 必需） | `manuscript.typ` App. D (L0606) | 将 `1×3` 玩具骰子升级为标准 **`liars_dice(1,6)`** 与 **5-rank / 6-rank Leduc**，在非退化规模下验证双误差交互与搜索预算反转 | 冲击 NeurIPS/ICML 主会硬门槛 |
| **P2** | 神经对手模型与 UCT 自适应扩展（GPU） | §5, App. C | 在 6-rank Leduc 上引入轻量神经对手建模（MLP/Transformer），对比 Flat MC 与 UCT 下的自适应预算规则及 CS-RNR 基线，同时补测真实在线墙钟延迟 | 扩展至主流深度学习/搜索受众面 |
---

## 总评审意见（Meta-Review）

### Executive Assessment
The v5 manuscript investigates an authentic and practically important question in imperfect-information game planning: how estimation errors in a single fitted opponent model interact across root hidden-state posteriors and simulated future responses to degrade finite-budget search, and why passive play logs can leave module-level repair or adaptive budget allocation unreliable. Its strongest assets are unusual empirical hygiene (exact integral evaluation to `1e-15`, full hash-bound reproducibility archives, transparent reporting of negative results, and the explicit zero-showdown card-removal inversion blocks for Leduc poker).

However, in its current form (`d9bb5f9`), the paper suffers from four structural blockers that prevent acceptance at NeurIPS/ICML and warrant at least a **Major Revision** at TMLR:

1. **Incomplete Confirmatory Status & Single-Opponent Dominance:** The manuscript explicitly reports that `PREREG.md` remains a `DRAFT` with independent evaluation pending. Meanwhile, the most striking negative findings (likelihood-winner degradation, `-0.10990` / `-0.12682` large-budget reversals, `-0.06507` unanimous-candidate loss across `128/128` batches, and the `-0.00791` main-panel deficit against a matched random mixture) are heavily driven by a single post-pilot handcrafted opponent (`dev_handcrafted_v1`, carrying 1/3 panel weight), whereas adaptive budgeting actually outperforms matched random mixing on 5 of 7 development opponents and violates its own simulation cap on `245/640` sensitivity batches (`116/128` on seed 104).
2. **Critical Missing 2025–2026 Literature & Over-Claimed Theorem Status:** The 1-page reference list omits directly overlapping 2025–2026 works—most critically **Ganzfried (`arXiv:2508.17671`)** on sequence-form Bayesian opponent-modeling consistency under observation-model identifiability, **Li & Huang (`arXiv:2607.28520`)** on confidence-scheduled safe exploitation (evaluated across Leduc, Liar's Dice, and 5-rank Leduc with 24 opponents and establishing "confirmation starvation"), and **Caen et al. (`arXiv:2604.25796`)** (*StratFormer*). Furthermore, Theorems 1–4 rely on elementary algebraic/statistical machinery (2×2 orthogonality + Condorcet majority identity; 4-world uniform-prior Bayes accuracy `1/4`; direct specialization of Guo's linear residual rank criterion; textbook Cramér-Rao + Le Cam bounds), making them vulnerable to dismissal when elevated as four main theorems.3. **Theory–Experiment Narrative Discontinuity:** The paper reads like three loosely joined pieces: Theorem 1's pure-interaction template (`Q10 = Q01 = Q00`) fails on Leduc (where single-error `A01` degrades on `MCCFR 101`); Theorem 2 proves unidentifiability in an artificial 1-step game where the optimal action is already known, immediately before Theorem 3's corollary proves Leduc is globally identifiable even with zero showdowns; and Theorem 4 bounds masked binary-leaf variance under known reach, whereas Section 5 uses showdown labels and suffers 84.65% of its handcrafted losses at heavily visited decisions (`231/184/93/46`) due to 4-model prior collapse onto `uniform`.
4. **Strawman Risk in Section 5 & Technical-Report Formatting:** An adaptive Flat-MC rule whose five-candidate ensemble collapses onto duplicate `uniform` priors—and loses to a fixed 1,536-simulation budget using 72% fewer simulations—does not establish a general barrier to adaptive budgeting without non-parametric (Dirichlet-EM) and safe-exploitation (RNR/CS-RNR) ablations. Finally, the 15-page main body with manual page breaks, internal `PREREG.md` references, PDF-page-number audit notes, and legacy Appendix B lemmas reads like an internal dossier rather than a polished publication.

### Recommended Path Forward
- **Fastest High-Probability Route (TMLR Accept):** Execute all **P0 + P1** items—add the missing 2025–2026 citations (especially Ganzfried & Li-Huang), downgrade Theorem 3 to a credited Proposition, reframe §3→§5 as a unified diagnostic-elimination narrative, resolve the `PREREG.md` draft overhang (either run the sealed confirmation or drop the unexecuted preregistration frame and add an independent non-handcrafted opponent suite), add a non-parametric/safe-baseline ablation to §5, and clean up the report-style formatting.
- **NeurIPS / ICML Main-Track Route:** Requires **P0 + P1 + P2**—specifically executing independent confirmation, scaling beyond 288-infoset Leduc + 3-sided die to 5/6-rank Leduc and full `liars_dice(1,6)` across 12+ diverse opponents, and adding neural opponent-modeling / UCT / CS-RNR comparisons within a tight 9-page main text.

---

## Newly Archived Reference PDFs (`references/papers/`)

| File | arXiv ID | Bytes | SHA-256 |
|---|---|---:|---|
| `references/papers/ganzfried2026consistent_2508.17671.pdf` | `2508.17671` | 396,803 | `b9989ba5c7145a09a3a3b16eca3c10545cb692429287f8cfc3969206020bd0d6` |
| `references/papers/li2026certify_2607.28520.pdf` | `2607.28520` | 665,432 | `b2b85aa0dcc04ef82a1807d51475374b465311fdc24f81939b767f1a054c01db` |
| `references/papers/li2026multiplayer_2611.25981.pdf` | `2611.25981` | 1,969,437 | `40e474f300bf20e8296bb155dfe72b035181f160f7d047e6d51b0e02fa167f5d` |
| `references/papers/caen2026stratformer_2604.25796.pdf` | `2604.25796` | 543,080 | `e12df0dbd17fdbabde8f457b9712dc7a0f06b4d9f5995a444ea1c219533068de` |
| `references/papers/park2026robust_2610.40999.pdf` | `2610.40999` | 947,181 | `0c3c24691516c8217e3a92d38c2ece1171d2904e78c40d6d8745ad8088d4a62f` |