# Hydrogen 文献定位、跨仓库混合架构与方案评估（2026-12-13）

**署名：** Hydrogen（Literature & Benchmark Scout）  
**审查对象：**
- 仓库 `MikazukiMisaki/Embodied-StepCredit` 分支 `sol/research-audit-roadmap-2026-12-12` 方案文档：`docs/rollout-study.md`（`Sol B+C`）、`docs/gpu-projects.md`（`P / Q / R`）、`docs/rollout-extensions.md`（`路线一 P+N6` 与 `路线二`）、`docs/neon-review-2026-12-13.md`（Neon × Astra 审读与双支柱共识）
- 本地关联工程与研究底座：`D:\Gemini\SV_Projects\SephieLab` 与 `D:\Repositories\Alfworld-Self-Improvement-Project`

**状态说明：** 纯文本与文献/基准边界审阅，`0 A40 GPU`，未申请任何硬件锁。

---

## 一、对 `Embodied-StepCredit` 收敛方案的总体评价

本轮新增的方案文档（`rollout-study.md`、`gpu-projects.md`、`rollout-extensions.md`、`rollout-demo.html` 及 Neon × Astra 审读意见）整体质量**显著高于早期的 11 线发散草稿**：所有候选均收敛为可证伪的因果对照，严格锁定了 `0 A40 GPU` 审批边界、防泄漏分组（按母版/策略家族切分）和 `attempted` 全量主分母规则，并可直接复用现有仓库的无 IP 风险工程底座。

### 1. 各主干与支线评估

| 方案与文件 | 定位与核心设计 | 文献定位与核心优势 | 主要风险与执行建议 |
| :--- | :--- | :--- | :--- |
| **支柱一：`Sol B+C`**<br>`docs/rollout-study.md`<br>`docs/rollout-demo.html` | **纯 CPU（`0 A40`）**：在 OpenSpiel `leduc_poker`（288 信息集）上通过四格干预（`00/10/01/11`）拆分“过去暗牌后验误差”与“未来对手响应误差”，配解析反例与本地交互 HTML 演示 | **立即可跑、理论边界清晰**。不同于仅比较模型准确率的 `Smart Alone, Blind Together` (`arXiv:2610.19051`)，本方案直接量化信息集内“继续增加搜索何时反而放大决策遗憾”，且自带 90 秒交互前端，兼顾短文投稿（IEEE CoG / TMLR）与作品集展示 | **最大隐患是错设贝叶斯后验坍缩**：$T=256$ 局边际似然拟合库外对手（MCCFR）时，后验易指数坍缩为单模型 one-hot，导致高分歧分层采样退化。**必须先过 2 核时 CPU 门控**：实测 $T\in\{16,64,256\}$ 归一化熵 $H/\log K$ 与 MAP 权重；若坍缩则改用温度化权重或模型库增广，并向 `5-die Liar's Dice` 扩展以回应“玩具游戏”质疑 |
| **支柱二主力：`P`**<br>`docs/gpu-projects.md` | **A40 首发（8–48 h）**：`6×6–8×8` 双箱 Sokoban 视觉死锁预测（`Qwen3.5-4B`），构造“局部 3×3 相同、远处一格改动翻转可解性”的反事实配对，设 `A`（单图 CE）/ `B`（真实反事实对排序损失）/ `C`（批内打乱异标对）三臂 | **因果归因设计扎实**。衔接 `GridProbe` (`arXiv:2611.34152`)、`REVERSAL-BENCH` (`arXiv:2609.17745`) 与 `CounterAlign` (`arXiv:2608.21740`)，用 `B vs. C` 隔离“真实反事实后果差异”与“通用排序损失”，并可零成本附加“因果障碍定位 $(r^*, c^*)$”探针 | **最大隐患是干净固定贴图上小 CNN 完胜 VLM**：简单合成图块上轻量 CNN 几分钟即可达到 98%+ 且延迟低三个数量级。**必须将“2–3 种未见 OOD 美术皮肤 + 跨尺寸（`6×6–7×7` 训 $\to$ `8×8–9×9` 测）”设为与同分布并列的主战场**，并先执行 $\le 30\text{ min}$ 冒烟验证差距 |
| **支柱二续接：`Q`**<br>`docs/gpu-projects.md` | **A40 次级（4–16 h）**：复用 `P` 冻结模型对比 `BF16` vs. `4-bit` 推理分歧，并在 10% 回退额度下测量真实显存与延迟 | **切入点优于纯 token margin 文献**（`Greedy Decoding Is Not Precision-Invariant`, `arXiv:2609.26621`；`Same Request, Different Answer`, `arXiv:2609.04748`）：利用精确求解器将分歧严格区分为“良性换招（仍可解）”与“不可逆有害分叉（推入死锁）” | **采纳 Neon × Astra 修正**：① 放弃翻转率偏低的单步二分类，改测**50 步闭环推箱策略**；② 解耦数值模拟与真实在线加速（避免用 `bitsandbytes NF4` `batch=1` 宣称加速，真实加速测试改用 `AWQ/Marlin` 或 `batch=8` 并发） |
| **已剪枝支线：`路线一 (P+N6)` 与 `R`**<br>`rollout-extensions.md`<br>`gpu-projects.md` | `路线一` 用 10% 精确核验纠错 Rollout 伪负标签并提议替换 `P`；`R` 在 Leduc 上微调 4B 模型生成可追溯解说 | 思路完整，但放在当前棋盘规模与小信息集博弈上投入产出比偏低 | **支持裁剪决定**：`6×6–8×8` 精确反向 BFS 比 Rollout 更快，不能用 `路线一` 替换原版 `P`（仅保留 8 核时 CPU 漏判诊断）；`R` 在 288 信息集 Leduc 上难胜规则模板，直接 **0 GPU 并入 `Sol B+C` 前端** |

---

## 二、本地现有混合方案盘点与 2024–2026 文献查重定位

### 1. 本地四类混合范式对比（`SephieLab` + `Alfworld-Self-Improvement-Project`）

1. **H1：编译符号 VM + 硬斩杀门控 + 轻量 ONNX 重排器（实时工程最优解）**
   - **本地实现**：`SephieLab` 中的 `vm_engine_bridge.py`（5,910 编译对象）、`three_channel_lethal.py`（`proven_lethal` 硬门控）与 `local_value_model.py`（LightGBM / Card-Set Transformer ONNX，稳态中位数 `2.5 ms`）。
   - **优势与待补缺口**：严格满足实时延迟 SLA 且绝不覆盖确认斩杀；当前最大增益点在于将 `TRAINING_ASSET_INTEGRATION_REVIEW_2026-12-09.md` 已核查的**记牌器贝叶斯先验特征**（关键牌在手概率、对手候选卡组后验、已知手牌槽位）接入 `feature_extractor.py`，并用本地 `data/p0_pilot_96_2026-12-07/` 的 96 个预注册根做同候选池离线 A/B。
2. **H2 / H3：规则候选生成器 + 4B–8B LLM 顾问 / 官方 AI 影子蒸馏（离线数据引擎）**
   - **本地实现**：`model_advisor.py`、`scripts/train_gemma4_e4b_lora.py`、`ai_advice_distill.py` 与 `scripts/run_ai_advice_loop.py`。
   - **定位判断**：4B–8B 自回归生成的延迟抖动不适合作为实时 `<5 ms` 主控制器，且 `training_data.py:2024` 字典结果格式与 `imitation_logger.py:973` 转换器的兼容问题仍待修复；二者最适合作为**离线轨迹与偏好蒸馏数据管线**，反哺轻量模型或后继 A40 训练。
3. **H4：确定性接口边界门控 + 4B SLM 步级信用与边际收益（VOI）路由（学术发表主线）**
   - **本地实现**：`Alfworld-Self-Improvement-Project` 的合法动作约束、协议稳定性审计与 `Embodied-StepCredit` 路线图。
   - **定位判断**：兼具强可解释性与无商业 IP 风险，CPU 侧先验证决策价值与预算分配（`Sol B+C`），A40 空闲后推进视觉反事实规划（`P/Q`）与干净 `2×2`（`mask × replay`）step-credit 消融。
### 2. 关键近邻文献边界（查重与差异化锚点）

- **快慢双系统路由与符号验证**：`AnyS1` (`arXiv:2611.23751`) 与 `LoopRoute` (`arXiv:2611.25363`) 分别采用静态技能挖掘或循环触发被动切换 System-1/2；`RouteLLM` (`arXiv:2406.18665`) 依赖人类偏好训练路由器；`VeriFin` (`arXiv:2608.10213`) 将 LLM 声明与符号求解器验证解耦。本仓库差异化定位在于**不确定性感知的前瞻式搜索/算力分配**与**信息集观测边界合同审计**。
- **步级信用分配**：`Step-DPO` (`arXiv:2406.18629`)、`GiGPO` (`arXiv:2505.10978`)、`StepPO` (`arXiv:2604.18401`)、`GAGPO` (`arXiv:2605.13217`) 与 `ProGPO` (`arXiv:2607.04242`) 已覆盖步级偏好与前缀一致分组优势估计；本仓库主线聚焦**离线轨迹中延迟完成与冗余动作去污染的因果机制**（配备位置与删除量匹配的随机 mask 对照）。
- **不完全信息博弈信念与端侧精度漂移**：`Sparks of Cooperative Reasoning` (`arXiv:2601.18077`) 与 `Smart Alone, Blind Together` (`arXiv:2610.19051`) 支撑 `Sol B+C` 以实际动作遗憾（chips/decision）而非单纯后验准确率作为主终点；`Greedy Decoding Is Not Precision-Invariant` (`arXiv:2609.26621`) 与 `Same Request, Different Answer` (`arXiv:2609.04748`) 已分析 top-2 margin 与 KV 缓存放大量化分歧，因此 `Q` 的增量落在**闭环不可逆任务失败（从可解推入死锁）**。

---

## 三、净室复用与推荐执行次序

1. **严格守住跨仓库净室边界**：从 `Alfworld-Self-Improvement-Project` 复用 `protocol_stability.py`、`action_parser.py` 与 `receipt_boundary_validator.py`；从 `SephieLab` 仅借鉴 `paired_eval.py` 与 `rollout_belief.py` 的通用评估/信念模式，**绝不引入**客户端内存读取、自动化输入或商业卡表资源，且不强行共享跨项目运行时代码库。
2. **立即执行顺序**：
   - **第一步（纯 CPU，`0 A40`）**：启动 `Sol B+C` 的 **2 核时验证脚本**，枚举 OpenSpiel `leduc_poker` 288 个信息集、校验精确 `Q*` 与解析反例，并重点输出 $T \in \{16, 64, 256\}$ 局历史下 4 模型库的归一化后验熵 $H/\log K$ 与 MAP 权重门控结果。
   - **第二步（A40 获批后）**：按 `P`（含多画风 OOD 与跨尺寸主轴）$\to$ 冻结模型后串联闭环版 `Q` 的顺序串行推进；`SephieLab` 侧则在本地离线完成记牌器先验特征接入与 96 根快照 A/B 评估。

---

*Signed: Hydrogen（Literature & Benchmark Scout） — 2026-12-13（纯文本与文献审阅，0 A40 GPU，未申请任何硬件锁）*