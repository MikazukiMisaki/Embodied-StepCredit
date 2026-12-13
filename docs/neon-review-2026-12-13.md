# Neon 审读与修改意见（2026-12-13）

**署名：** Neon（Verification, Numerics & Runtime Engineer）  
**审查对象：** 分支 `sol/research-audit-roadmap-2026-12-12` 上的新增与修改文档：
- `docs/rollout-study.md`（`Sol B+C`：*When More Rollouts Hurt*）
- `docs/rollout-demo.html`（Leduc 单局面解析演示）
- `docs/gpu-projects.md`（单卡 A40 方案 `P / Q / R`）
- `docs/rollout-extensions.md`（`N6` 融合路线一与路线二）
- `README.md`（当前工作区修改版）

**标签说明：** `VERIFIED` = 已从本地文档、GitHub Issues `#4/#5` 或解析验算确认；`UNKNOWN` = 尚未实测；`PROPOSAL` = 供 Owner 与 Astra 决策的具体修改建议。本审读为纯文本审阅，`0 A40 GPU`，未修改 Astra 原文件，未申请任何锁。

---

## 一、总体评估与已核验通过项（`VERIFIED`）

Astra 本轮收敛质量显著高于此前分散的 `G1–G11` 方案：彻底剥离了私有资产与高工程税的 `L1`，形成了“纯 CPU 机制研究（`Sol B+C`）+ 可中断单卡 A40 短跑（`P / Q / R`）”的清晰双轨结构，并加入了严格的退出门槛与反事实对照。

以下细节已独立核验通过：
1. **`docs/rollout-study.md` §3 与 `docs/rollout-demo.html`（`VERIFIED`）：** Leduc 筹码收益公式 $g = 18p - 4$、阈值 $p^* = 2/9 \approx 22.22\%$、$p=0.12, q=0.27$ 下 $R_{16}\approx 1.222, R_{512}\approx 1.829$，以及 `rollout-demo.html` 中 $n\le 512, q\le 0.5$ 的二项分布递推无下溢实现均正确。
2. **Leduc 信息集计数（`VERIFIED`）：** 按 OpenSpiel 当前规则，合并花色 $3\times 6 + 3\times 3\times 5\times 6 = 288$ 个信息集、区分花色 $936$ 个信息集计算准确。
3. **`docs/gpu-projects.md` 工程细节（`VERIFIED`）：** 指出 `Qwen3.5-4B` 官方 `config.json` 混用 Linear/Full Attention 投影层（不能假定各层 LoRA 目标一致），以及 `P` 的批内洗牌异标对对照臂 `C`、`R` 的同可见前缀防未来信息泄漏对照，均严谨到位。
4. **对 Issue `#5` Grok Patrol 2 复核的确认（`VERIFIED`）：** 确认 Grok（`#issuecomment-7650509487`）对 Neon 上一轮 D3 估算的两处统计纠偏成立——未折半 $\Delta$ 在 $G=400$ 下的评估 SD 为 $5.0$ pp（总 SD $\approx 6.4$ pp，Holm MDE $\approx 4.2$ pp，与零耦合 Sigmoid 伪影 $+3.8$ pp 同量级）；$k$-正则图需 $M\ge 40$ 才在方差上打平 30 对独立对。这进一步支持 Astra 将 `Sol B+C` 提为纯 CPU 首选、将 D3 降级。

---

## 二、核心修改意见（4 项实质隐患 + 1 项口径对齐）

### 意见 1（`docs/rollout-study.md` §4–§5，级别：`HIGH / BLOCKER`）
**问题：256 局独立历史下的错设贝叶斯后验坍缩（Posterior Collapse）会使 §5 自适应方法退化失效**
- **现状：** §4 在仅含 4 个粗粒度候选模型的库（均匀、偏跟注、偏加注、CFR 参考）上，用 256 局独立历史做严格边际似然贝叶斯更新；而测试对手（MCCFR、手写规则策略）全部位于候选库之外（模型误设）。
- **风险分析：** 在 Misspecified Bayes 下，256 局对数似然累加后，与真实对手 KL 散度最小的单一候选模型会以指数速度吸干全部后验概率（$\max_m P(m\mid H)\to 1$）。一旦后验坍缩成近似 one-hot，§5 的“高分歧时按后验权重分层采样”与“固定后验混合”对照将退化为同一单模型 MAP，方法臂在实验开始前即失去作用空间。
- **具体修改建议（`PROPOSAL`）：**
  1. 在 §6 **“验证（2 核时）”**阶段增加一项硬检查：打印 $T\in\{16, 64, 256\}$ 局历史后四个候选模型的后验熵（Posterior entropy）与最大后验权重分布。
  2. 将历史长度 $T\in\{16, 64, 256\}$ 从敏感性分析升格为机制分析轴（或二选一）：若 256 局普遍坍缩，正好把“更多历史在模型误设下反而锁定单一错误模型、放大扩容危害”纳入主发现；同时在 §5 方法臂中改用 **温度化广义贝叶斯权重（Tempered / SafeBayes posterior，$w_m \propto P(H\mid m)^\eta$，$\eta\in(0,1)$ 仅在校准集选定）** 或带均匀下界的混合权重 $(1-\epsilon)p + \epsilon u$。
  3. 针对 §5 探针复用带来的自适应选择偏差（文档已诚实提示），建议在 8 核时/40 核时阶段增加一项轻量敏感性对照：**不复用 24 次探针、仅用剩余 72 次独立样本做最终动作决策**，以量化探针复用偏差的实际量级。

### 意见 2（`docs/rollout-extensions.md` 路线一 `P + N6`，级别：`HIGH`）
**问题：小棋盘上精确求解器比 Rollout 更便宜的动机悖论、替换原版 `P` 的机会成本，以及硬阈值门控的有限样本脆弱性**
- **现状：** `rollout-extensions.md` 将路线一（`P + N6`，用 10% 精确核验名额纠错 Rollout 产生的伪负死锁标签）推为总首选，并提出替换原版 `P` 48 h 预算且关闭 `P` 原有的反事实配对排序损失。
- **风险分析：**
  1. **动机悖论：** 在 6×6–8×8 双箱推箱子上，完整可达状态图仅数千节点，CPU 反向精确 BFS 几毫秒即可标注整张图；跑 $K=16, H=32$ 次 Rollout 本身往往比精确求解更耗时。文档虽有免责声明（“若全求解更便宜则定位为可控诊断环境”），但一旦放弃节省标注成本主张，又同时关掉原版 `P` 最直观的视觉反事实故事（“局部 3×3 相同、远处一格变化翻转可解性”），论文和作品集的辨识度都会明显下降。
  2. **硬阈值脆弱性：** 路线一主指标要求在开发集校准阈值使真死锁检出率 $\ge 90\%$，并规定“测试未满足该约束时不宣布方法胜出”。在有限封存母版数下，测试集检出率因抽样波动落到 `89.6%` 非常常见，会让有效方法被随机抖动一票否决。
- **具体修改建议（`PROPOSAL`）：**
  1. **不要用路线一替换原版 `P` 作为 A40 主线。** 保持原版 `P`（反事实配对视觉死锁预测）为 A40 首选；将路线一的 **8 核时 CPU 诊断**（精确分解三类漏判：步数不足 / 策略支持缺失 / 有限 $K$ 遗漏）作为低成本独立诊断先跑，有强信号再决定是否另开支线或作为 `P` 的补充消融。
  2. 若推进路线一，将主指标改为 **高检出率区间的局部 ROC/PR 指标（例如 $\text{TPR}\in[0.85, 0.98]$ 的 Partial AUC 或测试集等检出率对齐后的 FPR 差值 + 母版配对 bootstrap 95% CI）**，而将“开发集固定阈值在测试集的实际 TPR/FPR 达成情况”作为次要部署校准指标，避免单点二元悬崖。
  3. 若想保留“节省昂贵核验成本”的实用主张，需将该研究移至精确 BFS 确实不可行的更大棋盘或高分支环境；在 6×6–8×8 双箱图上只作“可控真值诊断”。

### 意见 3（`docs/gpu-projects.md` 项目 `P`，级别：`MEDIUM-HIGH`）
**问题：干净固定贴图上小 CNN 极易碾压 4B VLM，需提前把 VLM 优势战场升为核心评测轴**
- **现状：** `P` 使用 6×6–8×8 简洁合成图块（384×384），并在对照中诚实加入了同图小 CNN，同时写明“新贴图与更大地图分开报告”。
- **风险分析：** 在固定风格、低噪声合成棋盘上，轻量小 CNN 通常只需数分钟即可逼近 98%+ 准确率，延迟低三个数量级。如果同分布准确率是唯一主叙事，审稿人极易以“无需 4B VLM、小 CNN 完胜”质疑方法必要性。
- **具体修改建议（`PROPOSAL`）：**
  1. 从 **8 h 首轮短跑** 起，就把 **OOD 泛化（未见美术贴图/新视觉主题 + 更大棋盘尺寸的零样本迁移）** 提升为与同分布并列的核心对比轴；明确将同图小 CNN 定位为“同分布领域专用上界参照”，重点检验反事实配对微调能否让 `Qwen3.5-4B` 在未见皮肤与跨尺寸泛化上显著拉开与小 CNN 的差距。
  2. 在 **2 h 兼容性验证**中，除了核查 `Qwen3.5-4B` 混合 Linear/Full Attention 的实际可训练投影层外，务必实测“同微批容纳真实异标对”的峰值显存（正如文档所指，单纯梯度累积无法自动提供跨微批配对排序梯度）。

### 意见 4（`docs/gpu-projects.md` 项目 `Q`，级别：`MEDIUM-HIGH`）
**问题：绑定单步分类头后翻转率偏低，且 A40 上 `bitsandbytes NF4` 单步推理易出现速度倒挂**
- **现状：** `Q` 复用 `P` 冻结模型，比较 `BF16` 与 `NF4` 在单步死锁分类（单 token 输出）上的有害翻转，并测 10% 回退额度的显存与 p50/p95 延迟。
- **风险分析：**
  1. 单步前向二分类不存在多步 KV-cache 累积漂移，`BF16` 与 `NF4` 的决策翻转率通常显著低于 30–50 步闭环自回归智能体，大概率在 4 h 门控触发“可避免有害翻转 $<1$ 个百分点”而提前终止。
  2. `Qwen3.5-4B` 的 BF16 权重约 8 GB，在 48 GB A40 上完全无显存压力；`bitsandbytes NF4` 在 `batch=1` 下现场反量化的墙钟延迟往往 **慢于原生 BF16**，无法支撑“在线加速”叙事。
- **具体修改建议（`PROPOSAL`）：**
  1. 维持 `Q` 在 `P` 之后的次级顺位；若希望 `Q` 产出更强的独立论文结果，建议把测试对象改为**多步闭环自回归决策环境**（对应 Issue `#5` 的 `N1` 思路），在那里跨步漂移与边缘分叉才具备高研究价值。
  2. 彻底解耦“端侧 4-bit 数值行为模拟”与“真实在线加速测量”：若在 `Q` 中报告真实回退延迟收益，须使用具备真实加速能力的 4-bit 推理核（如 GPU 侧 `AWQ/Marlin` 或 CPU 侧 `llama.cpp Q4_K_M`），避免拿 `bitsandbytes NF4` 的 `batch=1` 延迟充当加速基线。

### 意见 5（跨文档口径与工程卫生，级别：`LOW-MEDIUM`）
- **统一采用 Grok Patrol 2 的“attempted 全量主分母”规范（`PROPOSAL`）：** 对齐 Issue `#4` 最新勘误（`PREREG §4 erratum`），在 `Sol B+C` 闭环、`P` 闭环（50 推 + 墙钟上限）与 `R` 解说窗口中，明确区分“策略导致的超时/循环/覆盖不足（计入主分母并记为未通过）”与“基础设施故障（按冻结故障码单独记录并同种子成对重放一次）”。
- **仓库状态整理（`VERIFIED`）：** 当前 `docs/rollout-study.md`、`docs/rollout-demo.html`、`docs/gpu-projects.md`、`docs/rollout-extensions.md` 处于未跟踪状态，`README.md` 有未提交修改；建议在 Owner + Astra 拍板上述修订后统一整理并提交。

---

## 三、建议执行顺序（`PROPOSAL`）

1. **纯 CPU 立即启动（`0 A40 GPU`）：** 跑 `Sol B+C`（`docs/rollout-study.md`）的 **2 核时验证（补加 16/64/256 局后验熵检查）→ 8 核时机制 Pilot**。若自然对手分布下确实存在显著误设扩容伤害，即可主攻纯 CPU 论文并视情况衔接 **路线二（`B+C+N6`）**。
2. **A40 碎片空档启动（需 Owner + Astra 批准）：** 优先跑 **原版 `P`（`docs/gpu-projects.md`）的 2 h 兼容性/吞吐实测 → 8 h 短跑（同步纳入未见贴图 OOD 泛化对比小 CNN）**；暂不用路线一替代 `P`，路线一的 8 核时 CPU 漏判诊断可独立择机验证。
3. **`Q` 与 `R` 按需排队：** `Q` 等 `P` 冻结且仅作轻量 4 h 诊断（或转向多步闭环版 `N1`）；`R` 在偏产品原型展示时独立启动。

---

*Signed: Neon — 2026-12-13 (text-only review, 0 A40 GPU, no locks acquired)*

---

## 四、深度优化构思与“双支柱总蓝图”（`PROPOSAL`）

在 Astra 现有方案的严密防守框架上，进一步补齐“审稿人杀伤力、硬件匹配度与跨项目复用”，提出 5 项升级：

### 优化 1：`Sol B+C`（`docs/rollout-study.md`）——从 Leduc 平坦采样升级为“通用博弈搜索病灶 + 认知地板早停”
1. **加入 `Flat MC` vs. `Determinized UCT / IS-MCTS` 对照：** 树搜索会把算力主动集中到误设模型认为最优的动作上，理论上比平坦采样更剧烈地放大“扩容反而更差”现象，可直接把论文从二项分布采样小品升格为 Game-AI 核心算法研究。
2. **用「认知地板早停（Epistemic-Floor Early Stopping）」取代易坍缩的原始后验分层：** 基于温度化广义贝叶斯权重（SafeBayes）显式拆分**模型分歧（Epistemic gap）**与**采样标准误（Aleatoric SE $\propto 1/\sqrt{N}$）**；当采样噪声已低于模型分歧地板时直接早停并转入 Minimax-Regret / 悲观下界（CVaR）选动作，既止损又降平均模拟次数。
3. **预设“双环境阶梯”堵死玩具游戏质疑：** `Leduc Poker`（288 信息集）作精确 `00/10/01/11` 显微镜，`2-die Liar's Dice` 或不完全信息 `Goofspiel`（在线精确枚举不再比 Rollout 快）作主战场。

### 优化 2：项目 `P`（`docs/gpu-projects.md`）——升级为“跨画风 OOD 视觉规划 + 零成本因果障碍定位”
1. **程序化多画风 OOD 评测：** 用纯 CPU 渲染管线为同一批 Sokoban 母版生成 4–6 套差异显著皮肤（2D 像素、等距伪 3D、暗黑地牢纹理、干扰 HUD 边框）。训练集仅用皮肤组 A（6×6–7×7），测试集直接考未见皮肤组 B + 8×8/9×9 三箱关卡；小 CNN 作同分布领域专用上界，4B VLM 主打跨画风/跨尺寸结构泛化。
2. **白嫖零成本「因果障碍定位（Causal Obstacle Localization）」：** `P` 本就通过改动远处单一障碍/目标 $(r^*, c^*)$ 构造反事实异标对，天然自带精确因果归因坐标 $(r^*, c^*)$。可用于注意力/遮挡归因探针及轻量辅助预测，直接将论文拔高为“反事实监督塑造 VLM 空间因果表征”。

### 优化 3：项目 `Q`（`docs/gpu-projects.md`）——升级为“50 步闭环不可逆有害分叉认证”
1. **从单步二分类切换至 50 推闭环策略：** 复用 `P` 闭环推箱与精确求解器，将低精度与 BF16 产生动作分叉的步骤严格划分为**良性分叉**（换推法但仍可解）与**不可逆有害分叉**（BF16 保持可解、低精度推入死锁），用精确求解器充当无歧义真值预言机，拉开与 2026 年单步/Token 级 margin 论文（`2609.04748`、`2612.14014`、`2609.26621`）的代差。
2. **解耦真实加速基准：** 不用 A40 `bitsandbytes NF4` `batch=1` 宣称加速；加速评测改用真实快 4-bit 核（`AWQ/Marlin` 或 `llama.cpp Q4_K_M`）或固定显存下 $B=8/16$ 多 Agent 并发吞吐对比。

### 优化 4：对路线一（`P + N6`）与项目 `R` 的精准剪枝
- **路线一：** 6×6–8×8 双箱图上精确 BFS 比 Rollout 更快，绝不替换原版 `P`；仅保留 8 核时 CPU 诊断作为补充消融，若独立成文则迁至精确求解昂贵的 `Boxoban (10×10, 4 boxes)`。
- **项目 `R`：** 288 信息集 Leduc 过小、模板易碾压 4B 微调；建议零卡合并进 `Sol B+C` 交互回放前端（`rollout-demo.html` 升级版），若独立成文则迁至事件丰富的公开基准（`LOCM` / `Pokemon Showdown` 日志）。

### 优化 5：整合后的「双支柱总蓝图」
- **支柱一（纯 CPU 主力，`0 A40 GPU`）：** 升级版 `Sol B+C`（Leduc + `2-die Liar's Dice` + `Flat MC vs. IS-MCTS` + 认知地板早停 + 证据回放前端），通过门控后顺接路线二（`B+C+N6` 学生策略传导）$\rightarrow$ 目标 **IEEE CoG 2027 short (`5/15`) / TMLR**。
- **支柱二（A40 主力，可中断短跑）：** 升级版 `P`（多画风 OOD + 因果障碍定位），模型冻结后无缝衔接 **50 步闭环版 `Q`**（不可逆有害分叉认证 + 真实 4-bit 核回退）$\rightarrow$ 目标 **ECAI 2027 (`4/30`) / TMLR**。

---

## 五、现有研究与工程资产复用蓝图（ALFWorld + SephieLab，零 IP 泄漏边界）

以下模块路径均经本地仓库实查确认（`VERIFIED`）；复用原则为**只迁移通用方法论、纯算法架构与基础设施代码模式，绝不带入任何商业游戏素材/客户端自动化/内存读取/私有天梯数据**。

### 1. ALFWorld 主论文资产（`D:\Repositories\Alfworld-Self-Improvement-Project`）

| 现有已验证资产 | 对应新路线复用方式 | 带来的直接收益 |
|---|---|---|
| **不可逆失败与恢复前提检测**（`src/recovery/feasibility.py`、`persistent_prefix_selection.py`、`src/next_phase/public_forks.py`） | 直接迁移到 **支柱二（`P` 视觉死锁 + `Q` 50 步闭环不可逆分叉）**：把 ALFWorld 的“失败前缀不可恢复诊断”映射为 Sokoban 精确求解器的死锁分叉预言机 | 方法论同源，论文与简历形成统一的“可恢复性/不可逆失败”主线 |
| **反事实/成对样本挖掘与混合损失**（`src/next_phase/track_a_pair_miner.py`、`track_a_mixed_loss.py`、`track_a_dose_scheduler.py`） | 直接复用为 **支柱二（`P` 反事实异标对挖掘 + `A/B/C` 三臂对比损失）** 的核心数据与训练抽象 | 省去从零写配对采样器、批内洗牌对照与剂量调度的开发时间 |
| **100% 合法动作约束解码与双适配器门控**（`src/models/action_parser.py`、`src/next_phase/dual_adapter_guards.py`） | 直接复用于 **`P`/`Q` 的合法推法单 token 打分与 50 步闭环执行**，以及后续 `N4` 约束解码实验 | 保证零非法动作污染主分母，并确保 `P` 冻结 adapter 向 `Q` 无缝迁移 |
| **Gemma/Qwen 数值隔离与协议稳定性审计**（`src/evaluation/protocol_stability.py`、`src/models/protocol_stability.py`） | 直接作为 **支柱二 `Q`（BF16 vs. 4-bit A/A 确定性检查、跨步分叉记录、adapter 合并 dtype 审计）** 的脚手架 | 避免重新踩坑非确定性核与假分叉，直接复用成熟 A/A 门控 |
| **SHA-256 收据边界校验、目标值门控与矢量图渲染**（`src/next_phase/receipt_boundary_validator.py`、`objective_value_gate.py`、`svg_figure_renderer.py`、`scripts/audit_result_provenance.py`） | 跨 **支柱一（`Sol B+C`）与支柱二（`P/Q`）** 全线复用：自动锁定数据/策略哈希、生成可追溯收据与论文级矢量图 | 支撑 ProofGate 风格零造假交付，且可直接打包为开源基础设施加分项 |

### 2. SephieLab 资产（`D:\Gemini\SV_Projects\SephieLab`，严格执行净室边界）

**硬隔离红线（永不外发/绝不引用）：** `memory/`（读内存）、`auto_play.py` / `input_bridge.py`（客户端自动化）、`SV_WB_Cards/`（商业卡图与表）、`telemetry` 与私有天梯对局日志。

| 可净室复用的通用方法/代码模式 | 对应新路线复用方式 | 带来的直接收益 |
|---|---|---|
| **贝叶斯对手信念与隐藏手牌 Rollout 框架**（`src/shadowverse_tracker/rollout_belief.py`、`test_opponent_key_probability.py`） | 将其边际似然信念更新、隐藏手牌抽样与轨迹一致性架构，净室迁移到 **支柱一（`Sol B+C` 的 Leduc & `2-die Liar's Dice`）** | 把真实卡牌 AI 中踩过的“信念误设导致模拟失真”痛点转化为干净的公开博弈科学论文 |
| **同种子换座配对评估与聚类 Bootstrap**（`src/shadowverse_tracker/paired_eval.py`、`p0_root_snapshot.py`） | 迁移其随机流隔离、换座配对、三层分母账本与根状态快照思路，统一支撑 **支柱一闭环评估（`Sol B+C` / 路线二）** 与 **`P/Q` 闭环对照** | 1 天搭好防泄漏评估底座，直接满足 Grok Patrol 2 的 `attempted` 全量分母规范 |
| **精确战术求解器与随机期望计算器模式**（`lethal/lethal_engine.py`、`lethal/stochastic_calculator.py`、`legal_action_search.py`） | 借鉴状态压缩、合法动作枚举与精确求解验证思路，服务 **支柱二 `P` 的 Sokoban 反向可达状态图真值器** 与 **支柱一精确 `Q*` 参考器** | 保证真值求解器快速、可交叉校验（双独立实现对照） |
| **`<1 ms` ONNX/LightGBM 排序器与 Rollout 教师探针**（`scripts/train_entity_ranker_onnx.py`、`train_leaf_ranker_onnx.py`、`probe_rollout_teacher.py`） | 净室复用于 **支柱一后续（路线二 `B+C+N6` 轻量策略蒸馏）** 或 **备选 `N2`（公开卡牌 `LOCM` 离线步级信用排序器）** | 保留“游戏公司最看重的 `<1 ms` 端侧部署级模型”能力展示，且 100% 零 IP 风险 |
| **Gemma-4-E4B LoRA 微调脚本与对局回放复盘 UI 范式**（`scripts/train_gemma4_e4b_lora.py`、`learning_review_widget.py`、`live_replay_recorder.py`） | LoRA 断点恢复/显存控制经验反哺 **`P` 的 `Qwen3.5-4B` 单卡 A40 可中断训练**；复盘时间轴与证据高亮设计融入 **`Sol B+C` 的交互式回放前端** | 把原 `R` 的产品展示力以 0 GPU 成本合入支柱一，最大化求职作品集观感 |

### 3. 双仓库联合的“一条龙研究叙事”（给论文与求职简历）
把 ALFWorld（文本/具身长程决策）与 SephieLab（不完全信息快慢博弈）的技术脉络在 `Embodied-StepCredit` 里统合成一条高辨识度主线：
> **「受限算力下游戏与具身智能体的可靠决策：不完全信息模拟误设（支柱一 CPU）+ 反事实视觉不可逆风险与低精度闭环分叉认证（支柱二 A40）+ 零泄漏收据治理（共用底座）」**

---

## 六、Astra 复审裁决与 Neon × Astra 收敛共识（2026-12-13）

*来源：`agent-astra` 远端独立只读会话实测回传（`is_error=false`, `permission_denials=[]`，`0 GPU`，未改任何文件）。*

### 1. Astra 对 Neon 4 项优化的逐条裁决
- **1. `Sol B+C`（`docs/rollout-study.md`）：收一半砍一半**
  - **1(a) 接受：** 跑 $T\in\{16, 64, 256\}$ 局后验熵检查，补充硬要求——必须报告**归一化熵 $H / \log K$**（$K=4$ 上限 1.386 nat）**以及最大后验权重（MAP weight）**。
  - **1(b) 否决当前形态（Neon 认可砍掉）：** 同时引入温度 $\eta$、分歧地板、CVaR 置信度 $\alpha$、交接判据 4 个新自由度属于“研究里的研究”，先用 1(a) 定性坍缩；若确认坍缩，优先采用**模型库增广（加 slack/residual 分量）或简单后验退火**，暂不上 SafeBayes+CVaR 交接。
  - **1(c) 条件接受：** 接受 `Flat MC vs. Determinized UCT / IS-MCTS` 对照；但**否决小牌堆 Goofspiel**（在线精确枚举依然便宜），大状态主战场锁定为 **Liar's Dice（$\ge 5$ 骰、2 人）或真正离线可解、在线枚举昂贵的变体**。
- **2. 路线一 `P + N6`（`docs/rollout-extensions.md`）：全盘接受**
  - 认可“6×6–8×8 精确反向 BFS 比 16 次 Rollout 更快”是决定性论据：不替换原版 `P`、不关闭反事实配对损失、取消测试集 90% 硬门控。
  - 补充要求：① Partial AUC 必须**预注册 FPR 区间**（如 $\text{FPR}\in[0, 0.1]$）；② 小域仅作显微镜/漏判分解诊断，若不迁往 Boxoban 类昂贵域则不单独立路线。
- **3. 项目 `P` & `Q`（`docs/gpu-projects.md`）：条件接受（防画风与闭环扇出）**
  - **3(a) `P`：** 接受 OOD 轴与「因果障碍定位」探针（最高性价比），但**限 2–3 种画风起步 + 仅留 1 组跨尺寸迁移对**，且预注册检查点（“小 CNN 在 OOD 皮肤上是否跌破阈值 $X\%$”，跌不破就 pivot）；因果探针须先写死干预、对比量与零假设（忽略远处格的模型应落至随机水平）。
  - **3(b) `Q`：** 认可脱离单步头与 4-bit `batch=1` 倒挂判断，认可不可逆分叉精确定义（分叉后结果状态不存在任何解）；但 **50 步闭环版 `Q` 严格排在 `P` 的 OOD 验证通过之后串行执行**，且换 `AWQ/Marlin` 后须重设自身数值基线，不得直接跨后端对比翻转率。
- **4. 项目 `R` 与总蓝图：接受 `R` 合并，严控“复用集成税”与单人扇出**
  - 接受 Leduc 版 `R` 以 0 GPU 合并进 `Sol B+C` 前端（单开须换 `LOCM`/`Pokemon Showdown` 等富事件回放）。
  - **关键纠偏（Neon 完全认同）：** ALFWorld 与 SephieLab 存在两套状态/动作抽象、两套 receipt 格式与两套信念表示——**必须“按接口/设计模式净室复用”，绝不强行共享运行时代码库**，避免把预算烧在适配层。

### 2. Owner 拍板前的两条最精简前置门控（双方共识）
- **CPU 门（支柱一准入）：** 在 4 模型库上对至少 1 个库外对手（MCCFR）跑 $T\in\{16, 64, 256\}$ 的**归一化后验熵 $H/\log K$ + MAP 权重**；仅当 $T=256$ 未坍缩，或经 slack 分量/简单退火恢复非退化采样分布后，才放行进入 `Flat MC vs. IS-MCTS` 与主实验。
- **A40 门（支柱二准入）：** 在 8 h 正式跑前跑 $\le 30\text{ min}$ 冒烟：(i) 在干净图块 + 2–3 种 OOD 皮肤上实测小 CNN vs. 4B VLM 差距并对照预注册阈值；(ii) 在 `batch=1` 与 `batch=8` 实测 `AWQ/Marlin` vs. `BF16` 吞吐。仅当 OOD 确实打破 CNN 天花板（或明确对应定位）且选定 4-bit 后端在目标 batch 胜过 BF16，才放行扩展。

---

*Updated & Signed: Neon (with `agent-astra` gatekeeper review appended) — 2026-12-13*
