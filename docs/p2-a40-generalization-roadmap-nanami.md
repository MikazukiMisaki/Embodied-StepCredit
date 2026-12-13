# P2 单卡 A40 大规模泛化实验路线图（设计草案，待 Owner 与 Astra 批准）

**署名：** Nanami
**状态标签：** `DESIGN_ONLY_PENDING_OWNER_ASTRA_APPROVAL`（未申请 A40 锁、未运行任何 GPU 任务；遵循 `AGENTS.md` 规则 1–2）
**背景：** ALFWorld 主论文实验已完成收尾，`sdxsrv03` 单卡 NVIDIA A40（48 GB）后续可释放给本项目。在 v5（Branch B：纯理论 + Leduc 精确诊断 + 诚实负结果）定稿并封存后，本文设计 **P2（A40 大规模神经对手与更大不完全信息博弈泛化）**，专门回应顶会审稿人最核心的外部效度质疑：“当状态空间扩大且对手模型换成神经网络（而非 4 模型表格库）时，双误差交互退化、似然–决策背离与发牌可识别性鸿沟是否依然成立？”

---

## 一、从 Leduc 到大规模博弈的理论桥梁（已验证 Sherman-Morrison 推广）

在设计 P2 环境前，我们先用 3 行代数把 Theorem 3（原 Prop 8 Leduc 推论）推广至**任意单私牌无放回公共牌博弈**（已通过 `tests/test_interaction_and_mccfr_nanami.py` 精确有理数验证）：

- 设揭露任意张公共牌后，牌堆中剩余的活跃牌阶重数向量为 $m=(m_1,\dots,m_K)^\top$（$m_r\ge 1$，总剩余牌数 $M=\sum_{r=1}^K m_r \ge 2$）。则按己牌条件化的对手牌阶矩阵及其精确整数逆为：
  $$A(m) = \frac{\mathbf{1}m^\top - I_K}{M-1}, \qquad A(m)^{-1} = \mathbf{1}m^\top - (M-1)I_K.$$
- 若进一步考察公共牌联合矩阵 $M_c = \mathrm{diag}(d)\,A(m)$（其中 $d_i=\Pr(c_{\mathrm{pub}}=c\mid c_0=i)>0$），其逆直接由 $M_c^{-1}=A(m)^{-1}\mathrm{diag}(d)^{-1}$ 给出。
- **标度律与对照含义（直接决定 P2 双环境选择）：**
  1. **无放回扑克族（满秩但方差随牌堆规模平方爆炸）：** 均匀剩余牌堆下 $\kappa_2(A)=M-1$，逆矩阵列平方范数从 Leduc（$K=3, M=6$，`col_sq=17`）升至 6 牌阶 2 花色扑克（$K=6, M=12$，`col_sq=101`，**5.9×**）、再至标准 52 牌（$K=13, M=52$，`col_sq=2401`，**141.2×**），被动估计的极小极大方差下界按 $\Omega(M^2/(T\pi_{\min}))$ 恶化。
  2. **独立发牌/掷骰族（严格秩 1，零挑战下被动不可识别）：** 在 `liars_dice(1, 6)`（$6\times 2^{12}=24{,}576$ 个信息集，OpenSpiel 2.0.2 原生内置）中，$P(\text{opp\_die}\mid\text{own\_die})=\tfrac{1}{6}\mathbf{1}\mathbf{1}^\top$ 严格为 **rank-1**，与无放回扑克构成理论上的满秩 vs 秩亏直接对照。

*(环境核验备注：本机实测 Windows 预编译 `open_spiel 2.0.2` wheel 未编入可选的 `universal_poker`，但原生内置 `liars_dice`、`goofspiel`、`battleship`、`sheriff`、`tiny_bridge_2p`、`gin_rummy`；启动 P2 前须先确认 `sdxsrv03` 环境同样不依赖 `universal_poker`。)*

---

## 二、P2 双环境与神经模型设计（为何必须用 A40）

| 维度 | 环境 A：**6-Rank 2-Suit Leduc**（12 牌，2 街，满秩 $\kappa_2=11$） | 环境 B：**OpenSpiel `liars_dice(1, 6)`**（24,576 信息集，秩 1 独立发牌） |
|---|---|---|
| **理论角色** | 检验无放回发牌条件数翻倍（$5\to 11$，方差 5.9×）+ 神经对手模型下的四格交互 | 检验百倍状态空间 + 秩 1 不可识别通道 + 神经叶值/神经策略 IS-MCTS/PUCT |
| **真值可得性** | 仍可在 CPU 精确求全树 $Q^*$ 与真实四格 `00/10/01/11`（零评估噪声） | 树规模无法全枚举，以大规模配对换座闭环筹码 + 蒙特卡洛动作值基准评估 |
| **对手池（隔离开发/测试）** | 5 独立种子 Deep-CFR / Neural-FSP 对手 + 2 温度扰动 + 2 规则策略 | 5 独立种子 Deep-CFR / NFSP 神经对手 + 2 规则/偏置策略（开发/测试种子严格隔离） |
| **神经拟合模型（A40 核心负载）** | 3 档容量 MLP / GRU 对手模型（按可见动作序列 NLL / KL 训练，对应 `Al Mamun et al. 2026` E1–E2 宽度对比）+ 独立训练的信念头 vs 响应头 | 神经信念网络（预测隐骰分布）+ 神经策略网络（预测未来叫骰/挑战分布）+ 共享叶值网络，在 GPU 批量前向驱动 PUCT / IS-MCTS |
| **搜索预算网格** | `N ∈ {64, 256, 1024, 4096}`（四格 `00/10/01/11` 精确交叉） | `N ∈ {64, 256, 1024, 4096}`（批处理 GPU IS-MCTS / PUCT 四格交叉） |

---

## 三、可否证核心假设（Falsifiable Hypotheses）

1. **H-P2.1（神经模型下的交互放大与预算侵蚀）：** 在 6-Rank Leduc 与 `liars_dice(1, 6)` 上，当神经对手模型仅通过可见动作 NLL 拟合（$T\in\{256, 1024, 4096\}$）并同时驱动根信念（`10`）与模拟响应（`01`）时，随着搜索预算从 `N=64` 增至 `N=4096`，联合误设 `11` 的预算收益相对真模型 `00` 显著衰减（$H = D_{11} - D_{00} > 0$，95% 配对区间不含 0），且交互项 $|D_{11}-D_{10}-D_{01}+D_{00}|$ 随模型误设非零并可局部翻转预算斜率符号。
2. **H-P2.2（神经模型容量与“更好预测、更差对局”复现）：** 对比小/中/大三档容量神经对手模型，检验是否在自然神经训练流程中复现类似 Leduc `handcrafted` 与 `Al Mamun et al. (2026)` 的**验证集 NLL 更低但高预算对局筹码/遗憾更差**现象；若在自然神经模型中未出现该现象，诚实报告为负结果并刻画其边界。
3. **H-P2.3（满秩 $\kappa_2=11$ vs 秩 1 的被动估计方差分离）：** 遮蔽摊牌/挑战标签时，6-Rank Leduc 的被动估计误差按 Sherman-Morrison 界随 $T^{-1/2}$ 稳定下降但常数较 3-Rank Leduc 放大约 $\sqrt{101/17}\approx 2.44\times$，而 `liars_dice(1, 6)` 在遮蔽挑战揭露时维持不可消除的纤维误差地板（不随 $T$ 归零）。

---

## 四、三阶段门控与单卡 A40 预算上限（总计 $\le 20$ A40 GPU-hours）

| 阶段 | 硬件与上限 | 交付内容与必过门控（Go / Stop） |
|---|---|---|
| **Stage 0：CPU Preflight** | 本机/服务器纯 CPU（`0 GPU`，$\le 15$ min） | ① 实现 6-Rank Leduc 精确博弈树与 Sherman-Morrison 验证（最大误差 $<10^{-14}$）；② 验证 `liars_dice(1,6)` 环境接口与秩 1 纤维检查；③ 确认 `sdxsrv03` PyTorch/CUDA/OpenSpiel 版本与空闲显存；④ 单元测试 100% 通过后才允许申请 Stage 1 锁 |
| **Stage 1：A40 Smoke & Pilot** | `sdxsrv03` 单卡 A40（**上限 4 GPU-hours**） | 训练 2 种子神经对手池与 2 档神经拟合模型，在两环境跑小批 4-cell（`N ∈ {64, 256, 1024}`）。**硬停止条件：** 若（a）GPU 批处理相对 CPU 加速不足 `3×`，或（b）在全部非平凡对手上均无显著预算衰减（$H$ 95% CI 全部跨 0 且无交互信号），则立即止损归档为负结果，**不进入 Stage 2** |
| **Stage 2：全量多籽泛化与收据封存** | `sdxsrv03` 单卡 A40（**上限 16 GPU-hours**） | 5 独立训练种子 × 3 档神经模型容量 × 4 预算档（`64..4096`）× 双环境（6-Rank Leduc 精确四格 + `liars_dice(1,6)` 换座配对闭环），产出完整 JSON 收据、SHA-256 清单与独立验证脚本 |

---

## 五、防污染边界与执行顺序

1. **绝不干扰 v5 主稿收口与 Leduc 封存面板：** 本 P2 计划排在 **Astra 完成 v5（Branch B）重构之后**；P2 绝不触碰 `PREREG.md` 冻结的 Leduc `mccfr_201..205` 与独立作者盲写策略。
2. **先审批再占卡：** 须由 Owner 与 Astra 共同确认本路线图（或精简为单环境）后，再在 `sdxsrv03` 走锁与 Stage 0 Preflight。
3. **投稿节奏解耦：** v5（纯 CPU 理论 + Leduc 精确机制诊断 + 诚实负结果）本身已构成完整独立稿件（适合 TMLR 或先行 arXiv）；P2 若在 Stage 1–2 产出强泛化证据，可直接作为 **v6 扩展节（Large-Scale Neural Generalization）**冲刺 NeurIPS / ICML 主会。

---

*Signed: -Nanami — 2026-12-14 (DESIGN_ONLY, 0 A40 GPU used, sealed Leduc panel untouched)*

---

## 六、`sdxsrv03` 服务器实测基线（2026-12-14 03:24 JST，`READ_ONLY`）

| 检查项 | 实测状态 | P2 工程含义 |
|---|---|---|
| **GPU (`nvidia-smi`)** | `NVIDIA A40`（`14 MiB / 46,068 MiB`，`0% util`，`36°C`，0 个活跃计算进程） | A40 已完全空闲，待审批后可随时进入 Stage 0/1 |
| **CPU 与负载** | `64` 核，load average `0.01, 0.07, 0.08` | 服务器整机空闲 |
| **磁盘空间** | `/` 可用 `118 GB`（55%）；`/home` 可用 `17 GB`（82%，77G/98G） | `/home` 偏紧；新建 P2 虚拟环境与检查点须控制体积，避免撑满 `/home` |
| **现有 Python 环境** | `~/.venvs/esc-cpu`（Python 3.13.13，`open_spiel 1.6.11`，**`universal_poker=True`**，`numpy 2.5.5`，无 torch）；`~/miniconda3/envs/alfworld-self-improve`（Python 3.10.20，`torch 2.6.0+cu124`，`cuda=True` on A40，`numpy 1.26.4`，无 pyspiel） | **严禁改动 `alfworld-self-improve` 环境**；Stage 0 须新建独立轻量环境 `~/.venvs/esc-a40`（Python 3.10/3.11 + `torch cu124` + `open_spiel`） |
| **原生游戏实测** | `universal_poker` 在 `sdxsrv03` 直接加载 **6-Rank 2-Suit Leduc** 通过（`max_len=28, distinct_actions=3, chance_0=12`）；`liars_dice(1,6)` 通过（`max_len=13, distinct_actions=13`） | 无需在服务器端自写扑克规则引擎，Stage 0 可直接复用 OpenSpiel 原生 `universal_poker` 与 `liars_dice` |

*(归档说明：为保持 v5 冻结构建收据 `results/paper_v5_2026-12-14.json` 中 `docs/proofs-adversarial-review-nanami.md` 哈希不变，本节 [M5] 任意牌堆多街 Sherman-Morrison 推广统一归档于本文与 `tests/test_interaction_and_mccfr_nanami.py`。)*
