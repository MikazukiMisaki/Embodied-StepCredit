# 研究交接记录

从这里接手。每轮完成后在「工作记录」顶部追加一条，写清日期、完成内容、证据路径、验证情况、未决问题和下一步。保留旧条目，结论改变时在新条目里注明原因。

## 当前状态

- 研究主线为对手模型误差交互、机制归因可识别性和有限预算搜索退化。当前交付为 [v5.1 英文稿](paper/manuscript-v5.1-2026-12-14.pdf)、[v5.1 构建收据](results/paper_v5_1_2026-12-14.json)、[理论补充](paper/interaction-proofs.md)、[文献审计](paper/v51-literature-audit.md)、[六种子定位](docs/mccfr-local-results.md)、[预算评估](docs/adaptive-budget-results.md)与[结果说明](docs/v51-results.md)。v5 稿件、收据与复现包保持归档不变。目标和验收条件见[路线图](docs/paper-roadmap.md)。收据索引及构建方式见[复现说明](paper/README.md)。
- v5.1 的独立评价协议位于稿件附录 E，尚未执行。旧 [预注册草案](PREREG.md) 仅作历史材料保留，不再是当前稿件的主对比来源。
- v5、v5.1 已冻结。`18b822c` 是 27 页 v5.1、清单、复现包及锁定源码的基线。旧正式独立评价、入口、保留求解器及两名隔离作者策略继续封存，禁止读取、导入或执行。P2 不使用这些材料。
- Owner 与 Astra 已批准路径 B。按 [P2 裁决](docs/p2-gatekeeper-ruling.md) 在 `sdxsrv03` 的 `~/p2-dev` 和独立 `~/.venvs/esc-a40` 工作。Stage 0 仅 CPU。推送成功后才查 A40，须空闲 ≥24,576 MiB 并持有共享锁，锁内复查后才可启动。Stage 1 ≤4 GPU-h，Stage 2 ≤16 GPU-h。`/home` 保留 ≥10 GiB，检查点放 `/tmp`。本地 Windows `.venv` 使用 Python 3.13.7、OpenSpiel 2.0.2、NumPy 2.5.5。

## 快速核验

在仓库根目录执行。新实验使用新文件名，已归档收据依赖原始源码哈希。

```powershell
git status --short --branch
.\.venv\Scripts\python.exe scripts\verify_interaction_rank.py
.\.venv\Scripts\python.exe -m unittest tests.test_interaction_and_mccfr_nanami tests.test_v51_ablation tests.test_leduc_audit tests.test_leduc_budget tests.test_replanning tests.test_ucb_sensitivity tests.test_p2_stage0
.\.venv\Scripts\python.exe scripts\verify_p2_stage0.py
.\.venv\Scripts\python.exe scripts\verify_v51_ablation.py
.\.venv\Scripts\python.exe scripts\verify_v5_1_paper.py
```

`test_leduc_study` 直接导入旧封存入口，`test_leduc_manifest` 经准备脚本间接导入，撤回上一轮将后者列为安全单测的口径。冻结期间只按上列模块运行，不能执行无过滤的全库发现。历史 v5 验证使用归档包或 `6efd3f8`，HEAD 运行 v5.1 验证。

## 开发实验 CPU 台账

按 [v5 证据索引](paper/v5-evidence.csv) 的各次实验总时间汇总，独立搜索进程时间另加一次。已含在总数内的预计算、拟合与选择耗时不重复相加。时间单位为进程 CPU 秒。构建收据的 `recorded_experiment_cpu_seconds` 可复核合计。

|阶段|已记录 CPU 秒|核时|口径|
|---|---:|---:|---|
|第一轮及开发演练|294.750000|0.08188|含早期 UCB 和选择试验，似然枚举缺进程时间|
|第二轮|463.546875|0.12876|大预算搜索及分轮交换|
|第三轮|345.812500|0.09606|分轮复验、重规划、后续干预与骰子对照，含追加三份|
|第四轮|未记录|未记录|秩分析和六种子定位无完整进程 CPU 时间|
|第五轮|7,104.500000|1.97347|试跑 154.78125、开发 3,915.765625、敏感性 2,898.90625、回放 135.046875|
|第六轮|0.000000|0.00000|复用归档收据，无新对手实验|
|第七轮 v5.1|3,114.750000|0.86521|配对消融 2,057.390625、公开首跑 305.328125、公开复跑 750.640625、汇总 1.390625|
|可核算累计|11,323.359375|3.14538|不含独立核验、编译、打包及缺失项|

第六轮复用已归档收据。未做新对手实验。历史缺项不能按零计或用并行墙钟代替，无法由上述下界精确推算剩余开发配额。

## 工作记录

### 2026-12-18 · 补入生成式 AI 使用披露、重建 v5.3 制品与独立复现包并推送封箱（0 GPU、0 SSH，-Claude）

- 响应 [docs/v53-step4-final-review.md](docs/v53-step4-final-review.md) 中唯一剩余的外发关卡，经作者确认后在 [paper/manuscript-v5.3.typ](paper/manuscript-v5.3.typ) 结论段（`== Conclusion`）末尾、`#marker("References")` 之前补入 `*Disclosure of Generative AI Use.*` 段落，如实披露 OpenAI Codex/GPT、Anthropic Claude、Google Gemini 与 xAI Grok 在研究设计完善、证明起草与核对、文献比较、实验与校验脚本实现复核、数值检查及稿件起草修订中的辅助范围，并明确由作者全程主导审核并对论文内容负全责。全程 0 GPU、0 SSH，冻结 `v5` / `v5.1` / `v5.2` 制品、原始 P2 收据与封存测试面板零触碰。
- **重建制品与最新 SHA-256（仍为 32 页、0 Typst 告警，首页与 PDF `/Author` 保持 `Zening Li`，分页 `1:1, 2:3, 3:4, 4:8, 5:14, 6:17, References:20, A:21, B:24, C:25, D:29, E:31`）：**
  - [paper/manuscript-v5.3.typ](paper/manuscript-v5.3.typ)（LF 规范化）：`06509b2b104e167ddf317e3db579136ce8722890292d4b6ae26d3524ccbd4202`
  - [paper/manuscript-v5.3-2026-12-18.pdf](paper/manuscript-v5.3-2026-12-18.pdf)（32 页）：`2544df1fbe9462e60f48720f9e408983c1571d8dfba3d27bbfb29395aa0a1bbb`
  - [results/paper_v5_3_2026-12-18.json](results/paper_v5_3_2026-12-18.json)：`fabf35647eca230becec5b3fcd79fc1f3b57c8f1327933c8a4d9f0efcb6eed43`
  - [paper/leduc-development-2026-12-18-v5.3.zip](paper/leduc-development-2026-12-18-v5.3.zip)（58 干净文件 + `SHA256SUMS`，`8,652,192 B`）：`417c7138c44f2026002d5405f0f55656bdb6ea067c52cf3115e0eb1e746d5680`（旁签 `.zip.sha256` 同步）
- **核验结果（仓库 9/9 + 全新隔离环境 3/3 全过，均在无 `--write` 只读模式下 `exit=0`）：**
  - 仓库 9/9：`prepare_v5_3_public_receipts.py`、`verify_v5_3_paper.py`、`verify_v5_3_stage0_public.py`、`verify_v5_3_cpu_pool_public.py`、`package_v5_3_paper.py`、`verify_v5_2_paper.py`（30 页）、`verify_v5_1_paper.py`（27 页）、`verify_p2_stage0.py`、`verify_p2_cpu_pool.py`。
  - 全新隔离复现 3/3：将最新 ZIP 解压至仓库外临时目录，仅用 `--no-deps` 安装 `paper/requirements-v5.3-win-py313.lock` 中的 8 个锁定包（含 `typst==0.15.2`），设置 `PYTHONNOUSERSITE=1`、清空 `PYTHONPATH`、置空 `LOCALAPPDATA` 后，跑通 `verify_v5_3_paper.py`、`verify_v5_3_stage0_public.py`、`verify_v5_3_cpu_pool_public.py`，PDF 与收据逐字节一致。
- **下一步：** 上传 arXiv `cs.GT` 前由人类作者确认许可协议、公开归档托管链接并检查最终上传预览；P2 保持关闭、附录 E 保持未执行，科研主线正式封箱，可切换下一项研究。

### 2026-12-18 · Astra 复核 Claude 的 dea46ad，Step 4 技术通过，上传待作者签核

- [终审更新](docs/v53-step4-final-review.md)取代对 `cdcdf6a` 的技术暂缓。复跑仓库 9/9，通过新锁独立安装 Python 3.13.7 环境并隔离缓存复测 3/3。PDF `152a3e83…`、收据 `0969f870…`、ZIP `c68133b8…` 与提交一致。三份脱敏收据科学字段不变。只分发经核验的独立包，不公开内部仓库快照。
- 逐页检查 32 页，首页与 PDF Author 均为 Zening Li，最终文件内嵌 7 个字体子集。84 个表值、E.2 六个摘要、三档均值路径一致。双盘仍各 20/23，缺失三份环境文件的勘误符合收据级复现范围。0 GPU、0 SSH，P2 不重开，附录 E 未执行。
- [TODO] 上传前由作者核实实质性 AI 工具使用并在稿内披露，确认许可、再分发权与公开托管位置。更新后重建、重算哈希并复验上传预览。当前仅通过技术验收，未外发。

### 2026-12-18 · 完成 Step 4 全部 4 项阻断有界返修与漏引补齐，进入预印本封箱待签状态（0 GPU、0 SSH，-Claude）

- 严格按 [docs/v53-step4-final-review.md](docs/v53-step4-final-review.md) 完成唯一一次有界返修，全程 0 GPU、0 SSH，冻结 `v5` / `v5.1` / `v5.2` 制品、原始 P2 收据、历史锁文件与封存测试面板零触碰：
  1. **阻断 1（独立环境锁与干净环境复现）：** 保留历史 `paper/requirements-win-py313.lock` 不动，新增完整版 [paper/requirements-v5.3-win-py313.lock](paper/requirements-v5.3-win-py313.lock)（含 `typst==0.15.2`）；[scripts/verify_v5_3_paper.py](scripts/verify_v5_3_paper.py) 改为直接导入当前环境 `typst==0.15.2`（移除 `LOCALAPPDATA/uv/cache` 回退）。实测在全新临时目录解包并用独立 Python 3.13.7 虚拟环境（仅装 8 个锁定包、`PYTHONNOUSERSITE=1`、清空 `PYTHONPATH`、置空 `LOCALAPPDATA`）连续跑通全部 3 项公开只读校验并逐字节重建 PDF 与收据。
  2. **阻断 2（脱敏公开收据与干净公开包）：** 新增内部生成与全字段等价校验脚本 [scripts/prepare_v5_3_public_receipts.py](scripts/prepare_v5_3_public_receipts.py)（不入公开包），生成 3 份脱敏派生公开 P2 收据（`results/p2_stage0_preflight_2026-12-15_public.json` `a33f3a9d…`、`results/p2_stage1_formal_724dd77_public.json` `00f9c3ca…`、`results/p2_dev_cpu_opponents_2026-12-15_public.json` `334cf9ff…`），逐字段记录红线脱敏清单并程序验证 100% 科学数值与原收据一致；新增发布专用 [paper/PUBLIC_README_v5.3.md](paper/PUBLIC_README_v5.3.md)（入包根目录 `README.md`）与两份独立公开核验器 [scripts/verify_v5_3_stage0_public.py](scripts/verify_v5_3_stage0_public.py)、[scripts/verify_v5_3_cpu_pool_public.py](scripts/verify_v5_3_cpu_pool_public.py)；重构 [scripts/package_v5_3_paper.py](scripts/package_v5_3_paper.py) 彻底剔除内部运维文档、主机/账户路径、GPU UUID、无关项目名及旧全库发现命令，明确区分 SHA-256 完整性校验和与数字签名。
  3. **阻断 3（数学措辞、核验边界、漏引补齐与排版抛光）：** 修复 [paper/manuscript-v5.3.typ](paper/manuscript-v5.3.typ) 全部 5 处 `$H/I$` 分式为 `$H$ or $I$`（同步更新 [paper/arxiv-abstract-v5.3.txt](paper/arxiv-abstract-v5.3.txt)，`1,889 <= 1,920` 纯 ASCII 字符）；两份摘要均明确“非联合三格抽样回报向量与推荐具有相同联合分布”；统一 §6.2 与 §4.7（三规则 + 一 CFR+）；在 [paper/v53-data.typ](paper/v53-data.typ) 与 `verify_v5_3_paper.py` 双向断言 16 条三档预算均值路径单调性，并在 Appendix E.1/Table E.1/Table E.2 如实界定收据级复算与 CSV 分工；新增 [paper/v53-related.bib](paper/v53-related.bib) 补齐 `LAMIR`（Kubíček & Lisý, 2026）与 `NashDreamer`（Holeček & Lisý, 2026）边界（Table 1、§6.1、References）；表格 `tab()` 启用 `table.header(repeat: true)` 并将 Table 8/9/14/17/C.1/C.4 与题注锁定同页（全稿 32 页，0 告警，6 嵌入字体，一级标题正上距最小 `16.41 pt`，逐页隐私与符号扫描零泄漏、零残余 `H/I`）。
  4. **阻断 4（双盘环境清单缺损勘误）：** 保留双盘原始清单与文件不动，出具内部勘误 [docs/p2-server-closure-2026-12-18-errata.md](docs/p2-server-closure-2026-12-18-errata.md)，更正“缺失项：无”为 `20/23` 完整保留、`esc_a40_env/{env_manifest.json,pip_freeze.txt,pyvenv.cfg}` 双盘零字节缺损，并明确 Linux 版本信息派生自现存收据、不包含复训环境还原承诺。
- **新交付制品与 SHA-256（已补齐首页作者署名与 PDF 元数据 `Zening Li`）：**
  - [paper/manuscript-v5.3-2026-12-18.pdf](paper/manuscript-v5.3-2026-12-18.pdf)（32 页）：`152a3e83ebe1bfe148af7f302ff6488fa7bd836d8e7e245c282ca9384aa02ed3`
  - [results/paper_v5_3_2026-12-18.json](results/paper_v5_3_2026-12-18.json)：`0969f8704562891ecd49e4998c422bbfedadc9df6d0aec94b3adb44048cb8e19`
  - [paper/leduc-development-2026-12-18-v5.3.zip](paper/leduc-development-2026-12-18-v5.3.zip)（58 干净文件 + `SHA256SUMS`，`8,651,196 B`）：`c68133b8bd952797ab06f16a0f5b34ea816d32b043cae040429294d88970a717`（校验和旁签 `.zip.sha256` 同步）
- **核验结果（9/9 全过 + 独立干净虚拟环境全过）：** `prepare_v5_3_public_receipts.py`、`verify_v5_3_paper.py`、`verify_v5_3_stage0_public.py`、`verify_v5_3_cpu_pool_public.py`、`package_v5_3_paper.py`、`verify_v5_2_paper.py`（30 页）、`verify_v5_1_paper.py`（27 页）、`verify_p2_stage0.py`、`verify_p2_cpu_pool.py` 全部 `exit=0`。
- **遗留与下一步（`[TODO]`）：** 上传 arXiv `cs.GT` 前由人类作者确认许可协议、公开归档托管链接与按需 AI 披露，并仅通过干净的新 Release 附件分发本次 `c68133b8…` 包；完成后即可封箱切回新研究主线。

### 2026-12-18 · Astra Step 4 终审 cdcdf6a，暂缓外发，限一次返修

- [终审记录与验收条件](docs/v53-step4-final-review.md)。本机 0 GPU、0 SSH，未运行封存入口。仓库六项只读核验全过，32 页逐页目检，Table 18 与 D.5a/b 共 84 个数、E.2 六个哈希均匹配。P2 止损成立，Stage 2 与遮蔽诊断继续关闭，附录 E 未执行。
- 全新 Python 3.13.7 环境只装包内锁定依赖、屏蔽用户缓存后，论文核验缺 Typst，单独装入 `typst==0.15.2` 后重建字节一致。候选 ZIP 含运维标识和旧版全库发现命令。正文五处将 H 或 I 排为分式，E.1 仍夸大摘要覆盖范围与 R/V 复算能力。当前 PDF 和 ZIP 均不放行。
- 更正上一条归档现状。双盘各 20/23 项与原清单相符。两边的 `env_manifest.json`、`pip_freeze.txt`、`pyvenv.cfg` 现均为零字节，原因未明。账本、NFSP 文件、策略表和 CPU 缓存通过。保留原清单，只接受原哈希匹配的恢复件。无法恢复则出具缺失勘误，限于收据级复算。
- 下一步由 Nanami 完成一次有界返修，核署名、来源、许可和工具披露，Astra 复验后再决定 Step 5。仍有阻断项则内部封箱。未修改候选件、备份或冻结版本。

### 2026-12-18 · 完成 Step 1 服务器保全清理、Step 2 v5.3 全部 8 项 P0 勘误与 Step 3 独立复现包（0 GPU，-Nanami）

- 严格按 [v5.2 复审与封箱路线图](docs/v52-review-and-closure-plan.md)（`51e0c6c`）完成 Step 1–3，全程 0 GPU，保持冻结 `v5` / `v5.1` / `v5.2` 制品与封存面板零改动：
  - **Step 1（`sdxsrv03` 保全与清理）：** 23 份关键文件（`/tmp/p2_gpu_budget_ledger.json`、8 件 NFSP `.npy/.pt`、2 份 CPU 池 `.npz`、正式/Stage 0/CPU 池收据、`esc-a40` 环境清单）双副本流式归档至本地两块独立磁盘并逐字节及张量哈希复验通过；原位保留 `/tmp/p2_gpu_budget_ledger.json`（`463 B`）与 `~/p2-dev/results/` 5 份轻量证据并写入 `~/p2-dev/CLOSURE_NOTE.md`，释放 `/tmp/p2-stage1-724dd77`、`~/p2-dev` 重复检出/缓存及 P2 独占 `~/.venvs/esc-a40`（`5.4G`），`/home` 余量由 `12G` 恢复至 `17G`（`83% used`）。详见 [服务器封箱验收记录](docs/p2-server-closure-2026-12-18.md)。
  - **Step 2（`v5.3` 单轮勘误，32 页 0 告警）：** 独立构建 [manuscript-v5.3.typ](paper/manuscript-v5.3.typ) → [manuscript-v5.3-2026-12-18.pdf](paper/manuscript-v5.3-2026-12-18.pdf)（SHA-256 `fcc8afe690714f67187db0ccbb20256417609cfca285d026f40baca902e8dbea`）与构建收据 [paper_v5_3_2026-12-18.json](results/paper_v5_3_2026-12-18.json)（SHA-256 `c30a80e7bf659f592f999190d0760d411e2ee544107f0c100227d44b99f330b8`），附 [纯 ASCII arXiv 摘要](paper/arxiv-abstract-v5.3.txt)（`1,907 <= 1,920` 字符）与 [Stage 1 报告勘误说明](docs/p2-stage1-results-2026-12-17-errata-v5.3.md)。一次性关闭全部 8 项 P0 与 P1（含 FP32 `<= 1.1921e-7`、单项加速 `0.973/6.256/1.020/8.360×`、Table 18 窗口/单位/门控口径、Table D.5a/D.5b 不跨页补全 4 格 `ΔV` 与首末轮训练 NLL、披露单批 `ΔV11 = -0.00506` 与 `Dice S` `R10(64) < R00(64)` 反例、校正 §1/§3.6/Table 1/§6/附录 B、恢复一级标题正上距最小 `16.41 pt`、修复 Table E.1 列宽并撤除全库测试发现命令）。[verify_v5_3_paper.py](scripts/verify_v5_3_paper.py) 内置纯 NumPy 独立复算 1,536 对 `R/V`、10,000 次重采样与 20 次计时中位数。
  - **Step 3（独立公开复现包与 README）：** 新增 [package_v5_3_paper.py](scripts/package_v5_3_paper.py) 按白名单生成 [leduc-development-2026-12-18-v5.3.zip](paper/leduc-development-2026-12-18-v5.3.zip)（68 文件 + `SHA256SUMS`，`8,700,219 B`，SHA-256 `a386c3056fcf98d9c1b99f0d32d0baec780719ebea0a3f40e20b4654b89c8082`，不含封存入口、盲写材料、嵌套旧包或第三方 PDF），在全新空目录解包实测 `SHA256SUMS`、`verify_v5_3_paper.py`、`verify_p2_stage0.py` 与 `verify_p2_cpu_pool.py` 全部通过；同步更新 [paper/README.md](paper/README.md)。
- 仓库回归核验：`verify_v5_3_paper.py`、`package_v5_3_paper.py`、`verify_v5_2_paper.py`、`verify_v5_1_paper.py`、`verify_p2_stage0.py`、`verify_p2_cpu_pool.py` 全部 `exit=0`。待 Astra 执行第 4 步终审放行。

### 2026-12-18 · Astra 复审 f858d61 / a83f490，P2 封箱，v5.2 暂缓外发

- `git pull origin main` 已同步至 `a83f490`。以[复审与封箱路线图](docs/v52-review-and-closure-plan.md)取代页首旧的排队与扩容安排。仅文档，0 GPU、0 SSH，未修改论文、冻结制品或接触封存面板。未执行远端清理、打包或投稿。
- 本机 `.venv` 无写入参数运行 `verify_v5_2_paper.py`、`verify_v5_1_paper.py`、`verify_p2_stage0.py`、`verify_p2_cpu_pool.py` 全部退出 0。30/27 页重建均无告警，CPU 池仅验收据。独立复算[正式收据](results/p2_stage1_formal_724dd77.json)的 1,536 对 R/V、种子内配对区间、原始计时和调度清单。[PDF](paper/manuscript-v5.2-2026-12-17.pdf)关键页目检，Table 18、D.5 已刊数值及 E.2 六个摘要相符。
- 更正旧交接用语。FP32 最大误差约 `1.1921e-7`，速度门按汇总 `5.7023×` 判定。双头更新不证明 NFSP 收敛。四组平均 ΔV11 均正，但 Leduc M 种子 31001 的 `rep=6` 为负。Dice S 的低预算 R10 低于 R00。四组均未过效应门，按原裁决永久关闭本协议 Stage 2，不补遮蔽诊断。附录 E 未执行，保持封存。
- 待 Owner 确认后，Nanami 先保全服务器临时权重与账本，按计划处理 8 项 P0，补独立 ZIP 及 README。附录全库发现命令不可执行。Astra 验收后再按署名预印本、匿名 TMLR 的顺序申请外发。封箱即切回既定研究线，方向 A 仅作另批的两周 CPU 备选。

### 2026-12-17 · 发布 v5.2 审稿防御版英文稿（合并近邻查重边界与 Stage 1 负结果，0 GPU，-Nanami）

- 严格保持冻结 v5 / v5.1 制品（`paper/manuscript.typ`、`v51-data.typ`、17 份锁定源码、27 页 PDF 与收据）及封存测试集零改动，以独立命名空间构建并发布 30 页可复现英文稿 [manuscript-v5.2-2026-12-17.pdf](paper/manuscript-v5.2-2026-12-17.pdf) 与构建收据 [paper_v5_2_2026-12-17.json](results/paper_v5_2_2026-12-17.json)：
  - 新增源码与数据绑定：[manuscript-v5.2.typ](paper/manuscript-v5.2.typ)、[v52-data.typ](paper/v52-data.typ)、[v52-evidence.csv](paper/v52-evidence.csv)、[v52-related.bib](paper/v52-related.bib)、[verify_v5_2_paper.py](scripts/verify_v5_2_paper.py)，并一并入库补齐断链的 [2026-12-16 查重与后续方向](references/2026-12-16-novelty-and-next-directions.md)（本地论文 PDF 不入库）。
  - **文献边界补齐（Table 1 + Section 6）：** 逐篇核实本地 PDF 元数据后，在摘要、引言定位表、相关工作与局限中明确划清与 Chen (2026)、Kingston et al. (2026)、Ganzfried et al. (2022)、Grimm et al. (2020)、Voelcker et al. (2025) 以及已有 Al Mamun et al. (2026)、Guo (2026)、Nguyen et al. (2026)、Ganzfried (2026)、Southey et al. (2005) 的边界，收缩主张至「固定 Flat MC 双用途交互、修复不可识别边界与被动发牌逆」。
  - **预注册负结果整合（Section 5.3 Table 18 + Appendix D Table D.5 + Appendix E Table E.2）：** 直接绑定 `p2_stage0_preflight_2026-12-15.json` 与 `p2_stage1_formal_724dd77.json`（零手抄数字），完整报告 6-Rank Leduc 与六面 Liar’s Dice 的 Stage 0 精确数值核验与 Stage 1 实测结果（工程门控 FP32 `<= 1.19e-7`、`5.7023×` 核级加速全部通过；效应门控 4/4 失败、`ΔV11 ∈ [+0.13905, +0.18586]`，按规终止 Stage 2 节省 16 GPU-h）。
- 核验（全部 `exit=0`，0 告警）：
  - `verify_v5_2_paper.py`：**30 页，0 告警，逐字节可复现**；PDF SHA-256 `f1778adeb38a59bebe1752af43aa2e411d04fad9a94cabfdc3ea4f1a994981c4`，Receipt SHA-256 `f159111df497f8699cf409a139e585e939830a48f180d5cfeec8178bdc0385ee`。
  - `verify_v5_1_paper.py`（27 页冻结基线 `3b702542...`）、`verify_p2_stage0.py`（`P2_STAGE0_OK`）、`verify_p2_cpu_pool.py`（`P2_CPU_POOL_OK`）全部通过。

### 2026-12-17 · P2 Stage 1 正式实测无信号（`a40_formal_no_signal`），按规止损归档并关闭 Stage 2（-Nanami）

- `sdxsrv03` 排队调度器（`scripts/dispatch_p2_pilot.py`，PID `3164095`）在 A40 空闲达 `45,390 MiB` 后，按审核基线 `724dd77`（11 文件合并清单 SHA-256 `8b73139d195b87c9a8e293c0eaa7262c02a7730975099f90e7e10df3fce19a71`）自动完成正式 Stage 1 揭牌主矩阵（UTC `2026-12-17T09:19:49Z`–`09:52:37Z`，锁内墙钟 **`1,968.45 s` / `0.5468 A40 GPU-h`**，进程 CPU `9,035.97 s`，峰值显存 `~298 MiB`）。
- **两道门槛实测结论：**
  - **工程门槛（PASS）：** 4 组全信息集 FP32 一致性最大误差 `5.96e-8 ~ 1.19e-7 <= 1e-5`；核级批推理汇总加速比 **`5.7023× >= 3.0×`**（`17.1036 / 2.9994 ms`）；4 个 NFSP（4,096 局）双头均实训收敛（`rl_upd=127–128`, `sl_upd=115–119`）。
  - **效应门槛（4/4 FAIL，`stage1_formal_passed = false`）：** `univ_6r2s:S`（`H=-0.004313`, `I=-0.000783`, `ΔV11=+0.139053`）、`univ_6r2s:M`（`H=+0.003620 [-0.000628,+0.008141]`, `I=+0.000136`, `ΔV11=+0.141832`）、`liars_dice_1x6:S`（`H=-0.009601`, `I=-0.001686`, `ΔV11=+0.179798`）、`liars_dice_1x6:M`（`H=-0.013877`, `I=+0.002222 [-0.000437,+0.004760]`, `ΔV11=+0.185857`）。全部配置与四格均呈预算加大时参考简单遗憾单调下降、闭环收益强正提升。
- **按规止损与归档：** 已拉回并入库[正式收据](results/p2_stage1_formal_724dd77.json)（`645,496` 字节，SHA-256 `7b42acffd760eacc85500f336c8a89d4750203330f6c717119e6541a69b4ba79`）、[校验文件](results/p2_stage1_formal_724dd77.json.sha256)、[调度记录](results/p2_stage1_formal_724dd77.dispatch.json)与[Stage 1 结果归档报告](docs/p2-stage1-results-2026-12-17.md)。本地复算 `verify_stage1_receipt_math`、`dispatch_p2_pilot.verify_result`、`verify_p2_stage0.py`、`verify_p2_cpu_pool.py`、`verify_v5_1_paper.py` 均通过；冻结 v5/v5.1 制品与封存测试集零触碰。按[P2 裁决](docs/p2-gatekeeper-ruling.md)正式关闭 Stage 2，保留 `16 A40 GPU-h` 预算不予消耗。

### 2026-12-16 · v5.1 论文查重与后续方向（Kandima / Astra / Iris / Orion）

- 完成 [查重矩阵与两个备选方向](references/2026-12-16-novelty-and-next-directions.md)，按现稿 976fa64 与冻结 v5.1 审查。现有工作已覆盖通用搜索退化与部分观测估计，仍可保留四格机制和单修复识别边界，开发面板不支持纯交互普遍成立。
- 原稿及 P2 门槛不变。公开论文 PDF 仅存本机；未运行实验、未访问封存测试、未改动冻结成果。若另开非游戏题，先做真实跨版本口径的两周 CPU 数据门禁；用户模拟备选等数据许可。

### 2026-12-15 · Stage 1 复审通过并排队，等待 A40（Astra）

- 对照[上卡前审计](docs/p2-stage1-prelaunch-audit.md)复核 `724dd77`。同意该版本经[单次调度入口](scripts/dispatch_p2_pilot.py)执行正式揭牌矩阵。双端 11 个输入文件的合并 SHA-256 为 `8b73139d195b87c9a8e293c0eaa7262c02a7730975099f90e7e10df3fce19a71`。双博弈平滑 CFR+ 参考表、[新 CPU 冒烟](results/p2_stage1_audit_smoke_2026-12-15.json)的逐格差值、区间和 8 个 NFSP 权重及策略文件均复核通过。四个平均头更新次数为扑克 23/23、骰子 19/20，冒烟 `stage1_formal_passed=null`。
- 服务器 `esc-a40` 隐藏 CUDA 后运行 `test_p2_stage1_audit_gates` 与 `test_p2_neural_and_nfsp` 共 12/12 通过。本机监督器与参数检查 5/5 通过。复审另发现原监督器在解锁后才写台账，进程创建失败会漏记。[调度器 `be30aa1`](scripts/dispatch_p2_pilot.py) 在锁外复核输入和参考表，保留同一把锁直至记账完成，启动失败及监督异常时回收并记账，附加完整配置及逐格差值核查。服务器用临时锁和 CPU 子进程演练了 5 条路径，含两种异常和停止后拒绝重复启动。
- `sdxsrv03` 的 `tmux` 会话 `esc-stage1-724dd77` 已启动，调度器 PID `3164095`，目录 `~/p2-dev`。`07:32:49 UTC` 的 `results/p2_stage1_formal_724dd77.dispatch.json` 记录 `waiting`，A40 空闲 `9,784 MiB`，尚未取共享锁，累计 GPU 用时为零。每 60 秒检查 UUID `GPU-b08bc603-ebdb-787d-b5b6-ec796ea3022a`，空闲 ≥24,576 MiB 后由监督器双检、非阻塞独占并绑定该卡。实卡全行 FP32 和 3× 通过才进入 128 次拟合及 1,536 对 `R/V`。正式尝试或任一硬门停止后不自动重跑。
- 下一步查同目录 `results/p2_stage1_formal_724dd77.{dispatch.json,progress.json,log}` 和最终 `.json`、`.json.sha256`，核对 `/tmp/p2_gpu_budget_ledger.json` 与 `/tmp/p2-stage1-724dd77`。本轮仅授权 Stage 1，已有队列，避免并行重复提交。

### 2026-12-15 · Stage 1 上卡前合规审计（0 GPU，Astra）

- 同步至 `36a3828`，完成[上卡前审计与修复清单](docs/p2-stage1-prelaunch-audit.md)。**继续 HOLD**。正式运行前需绑定所查 A40 与实际执行的 UUID，按完整锁期累计预算并强制超时回收，显式核对两端 FP32 掩码和概率，确保正式矩阵完整、异常可归档、每批每格三档 `R/V` 可复判。默认未传 `--out` 时完整收据不会写入文件。
- Stage 1 与 Stage 2 统一使用 P2 缓存 `avg_cfr_plus` 的 1,000 轮均值，温度 1，混入一次 5% 合法均匀概率。两表哈希已在远端复算并记入审计。主分析沿用揭牌版。旧 NFSP 冒烟的四个 `sl_updates` 均为 0，单批 `effect_gate_passed=true` 仅作流程诊断。遮蔽记录仍含真值字段，现有打包器未使用该字段。
- 本机与 `sdxsrv03:~/p2-dev` 六个审计文件 SHA-256 一致。远端 `~/.venvs/esc-a40`、`CUDA_VISIBLE_DEVICES=""`，只读核查前后 CUDA 均未初始化。本机模拟锁、参数和输出路径，核对 8,448 次余数分配及 10,000 次配对重采样。远端四格 PMF 质量最大误差约 `6.66e−16`，与 Stage 2 抽查根后验最大差约 `1.67e−16`。下一步由 Nanami 修复 P0 并完成 CPU 故障演练，达标后再执行实卡一致性与速度门。

### 2026-12-15 · P2 因果前缀 S/M/L 神经网络与 NFSP 对手生成器入库（0 GPU，-Nanami）

- 在 `7be3a4a`（Astra 纯 CPU 开发池与 Stage 2 基线）之上零冲突补齐 P2 神经建模与 NFSP 基础设施（全程 0 GPU，旧 v5 / v5.1 冻结制品与封存面板零触碰，且严格避开 `test_leduc_study` / `test_leduc_manifest`）：
  - [因果前缀编码与 S/M/L 模型](src/p2_neural_models.py)：`build_prefix_features` 构造 `(seat, own_private, public_events...)` 严格因果 token 序列并校验双博弈全信息集 0 碰撞；统一实现 `S`（双层 64 ReLU MLP）、`M`（单层 128 序列 GRU）与 `L`（StratFormer-lite 4 层 4 头因果 Transformer，`d_model=128`, `FFN=512`，浮点掩码 0 告警），内置精确边际 NLL 训练器、CPU/GPU FP32 一致性校验（`<= 1e-5`）与含传输/同步的批推理加速基准。
  - [NFSP 自博弈对手生成器](src/p2_nfsp.py)：双隐藏层 128 ReLU Q 网络（目标网络 + 循环经验池）与平均策略头（Vitter Algorithm R 蓄水池，`eta=0.1`），输出 5% 合法均匀平滑冻结策略表与 `policy_sha256`（小试 4,096 局 / 全量 65,536 局）。
  - 升级[Stage 1 带锁启动器](scripts/run_p2_stage1.py)，默认接入 NFSP 小试对手与因果前缀 `S/M`（支持 `--capacities S M L`），新增[单元测试](tests/test_p2_neural_and_nfsp.py)。
- 核验：
  - `sdxsrv03` 独立环境 `~/.venvs/esc-a40`（`CUDA_VISIBLE_DEVICES=""`）：`tests.test_p2_neural_and_nfsp` **4/4 OK**（`23.48 s`，0 告警，含未来 token 扰动 `< 1e-6` 因果检验与 NFSP 确定性校验）；端到端 `--cpu-smoke --opp-mode nfsp --capacities S M L`（1 批 × 32 局 × 3 轮，仅流程贯通不作效应裁决）成功落盘[收据](results/p2_stage1_nfsp_sml_smoke_2026-12-15.json)（SHA-256 `5ef68f86bd2f4b7c3df3f088f1b3c48aebf63842a1f178caf3e305489594281e`，墙钟 `71.04 s` / CPU `930.03 s`，`gpu_used=false`）。
  - 本机 Windows `.venv`：`verify_p2_stage0.py`、`verify_p2_cpu_pool.py`、`verify_v5_1_paper.py` 均 `exit=0`；安全公开单测（7 个基线安全模块 + `test_p2_neural_and_nfsp`，共 `33` 项，2 项按 PyTorch 依赖优雅跳过）全过。
- A40 现状：实测宿主机外部进程仍占 `35,620 / 46,068 MiB`（空闲 `9,784 MiB < 24,576 MiB`，`100% util`），继续 HOLD Stage 1 GPU 运行。

### 2026-12-15 · 双博弈 CPU 开发池冻结与 Stage 2 基线冒烟（0 GPU，Astra）

- 在 Nanami 的 `c96fdad` 基础上完成[开发对手生成](src/p2_opponents.py)、[搜索与受限响应](src/p2_search_baselines.py)和[核验脚本](scripts/verify_p2_cpu_pool.py)。`sdxsrv03` 全程使用 `~/.venvs/esc-a40`、`CUDA_VISIBLE_DEVICES=""`，未初始化 CUDA，未申请 A40 锁。双博弈并行生成墙钟 183.76 秒，两工作进程合计 366.13 CPU 秒。
- [开发池收据](results/p2_dev_cpu_opponents_2026-12-15.json) SHA-256 `963a411a63494fd552f846c08f3b8b3f4a9608c68a96fe209176c1a1960ccba0`。每博弈预留 NFSP `32001..32005`，其余 `32006..32014` 依次为 2 个外采样 MCCFR、2 个共享确定性 CFR+ 均值的温度变体、4 个开发流参数化规则和公共均匀控制。各 9 张策略表哈希互异，合法全支持，非法概率为零，最大行和误差 `5.56e-16` 以下。原始均值和行为表仅存于 `sdxsrv03:~/p2-dev/cache/p2_dev_cpu_{univ_6r2s,liars_dice_1x6}.npz`，共 1,470,324 字节。
- 运行 `scripts/verify_p2_cpu_pool.py` 可校验源码、裁定、配方和有序哈希。远端加 `--cache` 从原始均值重建并逐表核验，加 `--baselines` 可复现下表的开发冒烟。对手 `32006`，64 局 P1 可见历史，Dirichlet-EM 双折均值，逐行伪计数总量 2、3 步 EM。半蓝图只作 50% 模型收缩。每个搜索器 32 个交替席位的根，预算 64，各实跑 2,048 次模拟。UCT 分确定化建树，存在策略融合风险。

|博弈|IS-MCTS 在线 p50/p95（ms）|UCT 在线 p50/p95（ms）|CS 检出行/已知行|RNR / CS 求解残差|RNR / CS 等席最坏收益|
|---|---:|---:|---:|---:|---:|
|`univ_6r2s`|3.266 / 4.729|2.635 / 3.621|0 / 45|0.05829 / 0.16871|−0.48291 / −0.08435|
|`liars_dice_1x6`|1.793 / 2.624|1.587 / 2.075|1 / 53|0.07268 / 0.10739|−0.09649 / −0.05275|

- 两种响应均求解 64 轮。RNR 在根以 `p=0.5` 固定对手。CS-RNR 风格按行检验相对蓝图的偏离，全局 `α=0.05`，首次拒绝后该行权重由 0 升到 0.5，未揭牌的兼容行采用保守似然比下界。残差为两席受限博弈鞍点间隙的最大值。只有完整部署策略面对无限制全树最佳响应的最坏收益界计作安全证书。低检出和非零残差均保留，冒烟数据仅验证流程。
- [对手测试](tests/test_p2_opponents.py)与[基线测试](tests/test_p2_baselines.py)在服务器 12/12 通过，本机通过 10 项、按 `universal_poker` 依赖跳过 2 项。全树最佳响应与 OpenSpiel 独立求值对齐。六个交付文件双端 SHA-256 一致。本机 `verify_p2_stage0.py` 和 `verify_v5_1_paper.py` 通过。下一步等待 A40 达到裁定余量并按 Stage 1 门槛执行。Stage 2 全量和 NFSP 训练仍待门控。

### 2026-12-15 · P2 Stage 1 完整流水线与 0-GPU 端到端 CPU 冒烟闭环（-Nanami）

- 完成 P1 全部 Stage 1 流水线模块并同步至 `sdxsrv03:~/p2-dev/`（全程 0 GPU，旧 v5 / v5.1 冻结制品与封存面板零触碰）：
  - [可见历史采样与精确边际 NLL 训练器](src/p2_stage1_train.py)：交替坐席可见手牌采样（揭牌/遮蔽双模式，零未来事件泄漏）、向量化隐藏类型边缘化 `marginal_nll_loss`、AdamW（`lr=1e-3, batch=64, epochs=20`）、独立验证集 NLL 及 CPU/GPU FP32 一致性校验（`<= 1e-5`）。
  - [向量化精确树 DP 与四格 Flat MC 评估器](src/p2_stage1_eval.py)：分层 $O(H)$ 精确树 DP 计算双席四格（`00/10/01/11`）参考简单遗憾 `R_ij(N)`、`H`、`I` 与闭环 `ΔV`；二元收益 7 点 Gauss–Legendre 精确平局积分、无放回余数分配向量化 Flat MC 与 10,000 次种子内配对重采样门控（种子 `31099`）。
  - [Stage 1 带锁启动器](scripts/run_p2_stage1.py)：内置 `/tmp/alfworld-a40-shared.lock` 非阻塞独占 `flock`、锁内外双重检查 GPU UUID 与 `>= 24,576 MiB` 空闲显存、5 预热 + 20 计时 `< 3×` 自动止损门控、`<= 4 GPU-h` 硬超时与 `--cpu-smoke` 模式。
- 在 `sdxsrv03` 独立环境 `~/.venvs/esc-a40`（`CUDA_VISIBLE_DEVICES=""`）跑通全链路 `--cpu-smoke`（微小规模：2 批 × 64 局 × 4 轮，仅作流程贯通验证、不作 Stage 1 效应裁决），收据[p2_stage1_cpu_smoke_2026-12-15.json](results/p2_stage1_cpu_smoke_2026-12-15.json)（SHA-256 `ac71621f5603a9b4dee66659b9ee2a18d69c3707d71381ded6f449d8062c7d37`，墙钟 `118.62 s` / CPU `1,070.41 s`，`gpu_used=false`）：`univ_6r2s:S/M` 呈 `H=+0.09109/+0.09294`、`I=+0.00961/+0.01553`、`ΔV11=-0.01483/-0.01691`；`liars_dice_1x6:S/M` 呈 `H=-0.03833/-0.03674`、`I=-0.07195/-0.06462`、`ΔV11=+0.12597/+0.12130`。
- 双端验证全部通过：`sdxsrv03` 上 `tests.test_p2_stage1_pipeline` **4/4 OK**（`52.99 s`）；本机 Windows `.venv` 上 `test_p2_stage1_pipeline` **3 passed / 1 skipped**、`verify_p2_stage0.py` 与 `verify_v5_1_paper.py` 均 `exit=0`、8 个安全公开单测模块 **31/31 OK**。A40 当前仍被外部进程占用 `35,620 / 46,068 MiB`（空闲 `9,784 MiB`），待空出 `>= 24,576 MiB` 后立刻按锁执行正式 Stage 1（`16 批 × 256 局 × 20 轮`）。

### 2026-12-15 · P2 Stage 1 精确投影引擎与 S/M 神经拟合器骨架入库（0 GPU，-Nanami）

- 新增[Stage 1 核心引擎](src/p2_stage1_engine.py)与[单元测试](tests/test_p2_stage1_engine.py)（已同步至 `sdxsrv03:~/p2-dev/`），在不占 GPU 的前提下完成 Stage 1 基础设施：
  - **双环境树编译与精确全树投影：** 支持 `univ_6r2s`（4,032 信息集 / 59,928 终局）与 `liars_dice_1x6`（24,576 信息集 / 147,420 终局），分离决策槽与机会槽索引，提供 `exact_closed_loop_ev0` 与 `exact_root_q_values`，并与 OpenSpiel `expected_game_score.policy_value` 精确对齐（均匀对局期望分别为 `-0.078125` 与 `-0.032407407407`）；
  - **域分离种子与小试对手池：** `domain_seed` 通过 SHA-256 隔离开发/测试与用途随机流；`build_pilot_opponent_pool` 生成 `uniform` 与 4,096 迭代平滑 MCCFR 开发小试对手（`31001, 31002`）；
  - **神经模型与门控基准：** `OpponentModelNet`（`S`: 双层 64 ReLU MLP，`M`: 128 GRU，以 `information_state_tensor` 为输入）、`predict_masked_probs_cpu` 与支持 CPU/CUDA 同步计时的 `benchmark_batch_inference`；PyTorch 在无 GPU 的本机 `.venv` 中惰性导入以免阻断本机测试发现。
- 核验：`sdxsrv03` 独立环境 `~/.venvs/esc-a40`（`CUDA_VISIBLE_DEVICES=""`）跑通 `tests.test_p2_stage1_engine` **4/4 OK**；本机 Windows `.venv` 跑通 `test_p2_stage1_engine`（2 项运行通过、2 项按依赖优雅跳过）、`verify_p2_stage0.py`、`verify_v5_1_paper.py` 及 8 个安全公开单测模块（`31/31 OK`）；v5 / v5.1 冻结制品与封存面板零触碰。
- A40 现状：实测宿主机外部进程 `1517884` 仍占 `35,620 / 46,068 MiB`（空闲 `9,784 MiB < 24,576 MiB`），继续 HOLD Stage 1 GPU 训练并准备在等待期补齐 Stage 1 历史采样器与 4-cell 评估流程。

### 2026-12-15 · P2 Stage 0 独立环境复跑、无穷范数修正与 Step 1 正式闭环（-Nanami × Astra）

- 接续 Astra 本地裁决提交 `5a7e531`（[P2 路径 B 裁决](docs/p2-gatekeeper-ruling.md)）与独立环境 `~/.venvs/esc-a40`（`Python 3.10.12`，`include-system-site-packages = false`，`torch 2.6.0+cu124` / `numpy 1.26.4` / `open_spiel 1.6.11` 全部位于独立前缀内，`/home` 剩余 `12.01 GiB`，`/tmp/pip-cache-esc` 已清理，ALFWorld 环境未触碰）。
- 补完 `src/p2_stage0_preflight.py` 环境隔离强校验与 `ruling_sha256` 绑定，将 `inverse_inf_norm` 改为从精确逆矩阵实时计算，修正初版物理牌第二街联合逆无穷范数误记（`220 → 209`，`rank_r1=19, rank_r2_joint=154, physical_r1=21, physical_r2_joint=209`）。
- 在新独立环境 `~/.venvs/esc-a40`（`CUDA_VISIBLE_DEVICES=""`，`0 GPU`）重新生成[Stage 0 收据](results/p2_stage0_preflight_2026-12-15.json)（SHA-256 `8a769ebaed338892201f82693dbe10ac5f4c11316d9180a8ebf6e8681263eacd`，CPU `10.03 s` / 墙钟 `9.35 s`）；同步更新[核验脚本](scripts/verify_p2_stage0.py)与[单测](tests/test_p2_stage0.py)。
- 全部安全验收通过：`verify_p2_stage0.py`、`verify_v5_1_paper.py`（v5.1 27 页 PDF 与收据逐字节一致）及 8 个安全公开单测模块（严格排除含封存入口导入的两个旧测试，共 `31/31` 通过）；v5 / v5.1 冻结制品与封存面板零触碰。Step 1 正式闭环并连同 `5a7e531` 推送至 `origin/main`。

### 2026-12-15 · P2 Stage 0 环境搭建与纯 CPU Preflight 完成（-Nanami）

- 在 `sdxsrv03` 建立独立轻量环境 `~/.venvs/esc-a40`（`188 MB`，`Python 3.10.20` + `torch 2.6.0+cu124` CPU 校验且 `cuda_initialized=false` + `open_spiel 1.6.11` 含 `universal_poker`）；`/home` 剩余 `17.30 GiB`（`>= 10 GiB`），`alfworld-self-improve` 确认未改动；全程 0 GPU，旧 v5 / v5.1 归档与封存面板零触碰。
- 新增[Stage 0 预检脚本](src/p2_stage0_preflight.py)、[独立核验](scripts/verify_p2_stage0.py)、[单测](tests/test_p2_stage0.py)与[实测收据](results/p2_stage0_preflight_2026-12-15.json)（SHA-256 `bc64c2585de1b6dac0d96b9b1abc7fbcd1793f7d2062e0d79848b27b8e6ba5d9`，CPU `10.52 s` / 墙钟 `9.73 s`）：
  - **6-Rank 2-Suit Leduc (`universal_poker`, `stack="100 100"`)：** `4,032` 物理信息集 / `1,116` 牌阶同构、`40,392` 决策节点、`59,928` 终局节点、`1,320` 摊牌规则与全终局零和通过；Theorem 2 闭式 Sherman–Morrison 零摊牌被动恢复 80-bit `longdouble` 最大误差 `8.70e-17 / 1.24e-16`（牌阶）与 `1.18e-16 / 2.39e-16`（物理，均 `< 1e-14`），`float64` 最大误差 `1.33e-15 / 6.81e-14`（牌阶）与 `9.40e-15 / 2.04e-13`（物理），$\kappa_2=11$，逆列平方范数 `101 / 111`。
  - **`liars_dice(1, 6)` (`reset-face`)：** `24,576` 信息集、`147,456` 决策节点、`147,420` 终局节点；初始机会矩阵严格秩 1（异型响应见证最大观测差 `0.0`）；张量碰撞检查发现 `information_state_tensor`（21 维）`0` 碰撞而 `observation_tensor` 存在 `540` 处碰撞（后续神经模型须强制用 `information_state_tensor`）。
  - **评估器路由门控：** 双环境单遍全树精确投影分别耗时 `0.314 s`（索引 `3.43 MiB`）与 `0.932 s`（索引 `10.68 MiB`），双双锁定 `cpu_exact_projection`。
- 核验：`verify_p2_stage0.py`、`verify_v5_1_paper.py` 与全量 `unittest`（`38/38`）全部通过。A40 外部进程当前仍占 `35,620 / 46,068 MiB`，待显存空出 `>= 24 GiB` 后按 `docs/p2-gatekeeper-ruling.md` 推进 Stage 1。

### 2026-12-15 · v5.1 二审销号定稿与复现包更新（-Nanami）

- 合并三份独立 TMLR 二审（均裁定 `Accept with Minor Revisions`，含 Grok Web `docs/reviews/rebuttal-review-v5.1-2026-12-15.md`）的全部 P0/P1 意见，完成 `paper/manuscript.typ` 定向修稿：修正 Abstract `published allocation rule` → `our baseline allocation rule` 并统一有符号差值前导符号；修正 Table 2 注释与 Table 13 标反箭头（`Q gap ↑ / Net ↑`）；统一 Table 15 列头、澄清 `tempo` 零信念交互及 `modal MAP fit` 口径；修正 §5 `Theorem 2 and Proposition 3` 与 Appendix B 两处 `§4.2` 跨节引用；修正 §5.1 均匀 Dirichlet 先验表述与 Table 17 标题，补齐 Arm A/B `vs_random` 95% 区间、Arm A 稀疏过拟合机理与 Arm B 去手写对消（`+0.34172` vs `−0.17336`）；修正 §6.1 Caen 对手描述、Conclusion 同组作者披露，并补齐 Appendix C/D 全部 12 张表方向箭头。
- 重建 [27 页 v5.1 PDF](paper/manuscript-v5.1-2026-12-14.pdf)（SHA-256 `3b70254235d707672b97dd7e63a38f338c6d7ee9c02ea8edfa64c9b3acdc0fd9`）、[构建收据](results/paper_v5_1_2026-12-14.json)（SHA-256 `162866b7771022ddb9ac23b2c7d41b400e68bacf16411bdae838722d548cfb64`）与 [v5.1 复现包](paper/leduc-development-2026-12-14-v5.1.zip)（146 个文件 + `SHA256SUMS`，SHA-256 `c969731514ac4681c04ac72b452421a4f53a6f0fee897480c24b50a678055301`），同步 `paper/README.md`；分节页 `1:1, 2:2, 3:3, 4:7, 5:13, 6:15, Refs:16, A:17, B:20, C:21, D:25, E:26`，0 告警、0 溢出、43/43 内部链接有效，解包校验及全量单测（35/35）通过；旧 v5 归档哈希不变，封存面板 0 触碰。

### 2026-12-14 · 第七轮最终出版微调与 v5.1 复现包归档（-Nanami）

- 针对独立 PDF 审读抓出的四处细节瑕疵完成定向修稿（`paper/manuscript.typ`）：修正 §5.1 手写对手上最小预测 `+0.05486` 低于实际 `+0.05932` 的方向表述（改为 `slightly conservative on average there` 并列出其余六对手 103 次反转）；将参考文献 CSL 切换为 `springer-socpsych-author-date` 消除会议期刊字段重复；修复三处正文主语/介词后带括号引文；优化 §1 Table 1 列宽与左对齐排版并补入 `Al Mamun et al. (2026)`。
- 重建 [27 页 v5.1 PDF](paper/manuscript-v5.1-2026-12-14.pdf)（SHA-256 `8b73bca73dd5537f3ab0fcd570e308804faaea8d044bf9e332856ce9d1ffcf8f`）与[构建收据](results/paper_v5_1_2026-12-14.json)（SHA-256 `e662c68226e312aef9ba6d0b6c0d16cc89a20c9d5deac610622da13ae6e8f78f`），分节页为 `1:1, 2:2, 3:3, 4:7, 5:13, 6:14, References:16, A:17, B:20, C:21, D:25, E:26`，0 告警、0 边距溢出、45/45 内部链接有效。
- 新增[打包脚本](scripts/package_v5_1_paper.py)并生成 [v5.1 复现包](paper/leduc-development-2026-12-14-v5.1.zip)（146 个文件 + `SHA256SUMS`，SHA-256 `bede89711052cebac93b347a1f07ba62d284331967cc84e5051a27e5c177e065`），临时解包完成全部哈希校验与 `verify_v5_1_paper.py` / 28 项安全单测复跑通过；旧 v5 归档（PDF `b50c6dce...`、收据 `304e60c7...`、ZIP `28c7fe76...`）保持原字节不变，封存面板 0 触碰。

### 2026-12-14 · 第七轮收口复核与 v5.1 出版排版清理

- 接管时 `origin/main` 已包含 Step 2 `42fb341` 与先前 v5.1 提交 `e3d9618`；Step 2 的四文件暂存内容、`git diff --cached --check` 和远端哈希均已核对。旧 v5 PDF、JSON 收据、ZIP 及历史实验收据保持原字节不变。
- 对 v5.1 做出版级收口：摘要与 §1 前置固定高档收缩相对 MAP 的 `+0.03370`、原规则相对随机的 `−0.00791` 和固定 1,536 档约 72% 的成本节省；§5 绑定原规则/A/B 的真实手写对手差值；`v51-data.typ` 在 Typst 编译期逐份断言四份新收据为 `DEVELOPMENT_ONLY` 且 `sealed_opponents_touched == false`。
- 删除所有显式分页指令；附录 B 将 Berk 与 Bernstein 内容压缩为引用说明、保留两条支持性结果，并把两阶段闭环反例保留在 §4 Remark。正文、附录 A、证明补充和收据中的 World A–D 标号继续与 `interaction_rank` 一致。
- 新 [28 页 PDF](paper/manuscript-v5.1-2026-12-14.pdf) SHA-256 `a82ecee337269fcf38f71668b9a5d44e43e8463699f7fe431f3995615095eac3`；新[构建收据](results/paper_v5_1_2026-12-14.json) SHA-256 `0d52949c8f5012570e49b3fa71955ef5e6805d5705905ef282229d248574aabf`。分节页为 `1:1, 2:3, 3:4, 4:8, 5:13, 6:15, References:17, A:18, B:21, C:22, D:25, E:27`；Typst 0.15.2 无警告，PDF/收据独立只读复现一致，45 个内部链接目标有效且无页面越界。
- 核验：`verify_v51_ablation.py` 1,408 条历史全匹配、FFT 最大误差 `2.9057602319941344e-12`；`verify_interaction_rank.py` 通过；安全公开单测 `28/28` 通过。全部使用本机 Windows CPU；本轮未访问封存确认性入口、保留对手或隔离作者策略。下一步为外部审读和投稿材料整理。

### 2026-12-14 · 第七轮，v5.1 成稿、公开压力组与三臂消融

- Step 1 在评分前固定[设计](docs/v51-design.md)，复用第五轮 896 批历史逐批配对，新增连续 Dirichlet-EM（A）与 CFR 蓝图收缩（B）两臂。主面板原规则 `0.16562` 筹码/局，减随机 `−0.00791 [−0.00911,−0.00672]`；A `−0.06222`，减随机 `−0.00725`；B `0.16419`，减随机 `+0.01349 [+0.01196,+0.01497]`，等成本对原规则仍为 `−0.00152 [−0.00743,+0.00456]`。手写对手反转批数 128/128、38、0，七对手合计 166、307、103；超支 13、264、223。公开组 CFR+/trap/tempo/polar 各 128 批，等权 `H=0.04572`、11 格 `−0.03365`、规则减随机 `+0.01433`、超支 276/512。证据见[结果说明](docs/v51-results.md)与[核验脚本](scripts/verify_v51_ablation.py)。
- Step 2 推送 `42fb341`：重定理论层级为 Theorem 1、Proposition 1、Proposition 2（归功 Guo App. A.5 Prop. 4 与 Nguyen Eq. 7）、Theorem 2（无放回多街被动识别，Sherman–Morrison 与条件数）、Proposition 3；更新 [证明](paper/interaction-proofs.md)、[13 篇文献逐页审计](paper/v51-literature-audit.md) 与两份 BibTeX。13 份 PDF SHA-256 全匹配。
- Step 3 重构 `paper/manuscript.typ`：改成 v5.1 数据装载、author-year 参考文献、§1 文献定位表、§3 机制转移段、§4 留一敏感性与公开对手表、§5 三臂对比与双向机制剖析、§6 2025–2026 文献划界。核心主张收窄为：有限历史下候选共识不保证搜索增益，失效联合取决于估计器、对手构成与执行访问分布。
- Step 4 生成 [35 页 PDF](paper/manuscript-v5.1-2026-12-14.pdf) SHA-256 `204941a71e37ecc32d595108e1c322b682ae1f21f892bafdf06c6af2427f43ce` 与[构建收据](results/paper_v5_1_2026-12-14.json) SHA-256 `99bf0d5066be56ca875359ff94ed856e2f2e39e2c5cb7ec049e2797965ddefee`。Typst 0.15.2 无警告；`verify_v5_1_paper.py` 只读模式逐字节复现，绑定 4 份新证据与 17 份源文件，累计 `recorded_experiment_cpu_seconds = 11323.359375`（3.14538 核时，含 v5 归档 8,208.609375 与 v5.1 新增 3,114.750000）。
- 核验：`verify_v51_ablation.py` 1,408 批历史全匹配、FFT 最大误差 `2.9057602319941344e-12`；`verify_interaction_rank.py` 通过；`tests/test_v51_ablation.py` 4/4。全部本机 Windows CPU，零 SSH、零 GPU，封存面板与确认性入口未访问。v5 的 PDF、收据、ZIP 与历史收据均未改动。
- 下一步：外部审读与 v5.1 投稿准备；独立协议与作者隔离仍待执行，旧 `PREREG.md` 仅作历史材料。

### 2026-12-14 · 第六轮，Branch B 理论与机制诊断稿 v5

- 接续 `5afc8f9`。Nanami 已提交四篇文献精读 `2f71df2`，本机核对四份 PDF 原始字节，补齐 Ge 作者及标题 `b050c4b`。正文与证明重构 `21a9aec`。31 页中六节正文占 1–15 页，参考文献在第 16 页，附录 A–E 占 17–31 页。定理 1–4 对应历史命题 6–9，辅助引理 B.1–B.5 保留先例。世界 B、C 以 `interaction_rank` 收据中的标号为准，旧补充中两者对调。
- [PDF](paper/manuscript-v5-2026-12-14.pdf) SHA-256 `b50c6dcee10983cb272ec38a4ac00bc9ba1408ddd6d9955abea9429ad624cee1`。[构建收据](results/paper_v5_2026-12-14.json) SHA-256 `304e60c7299a697b3a54f4c514734c80916121119352644ab95d1f34e45c0589`。Typst 0.15.2 无警告，独立进程逐字节一致。绑定 29 份证据、28 份源码与文档及 v4 构建清单。历史校准扫描仅作定性说明。§5 保留升档失败、固定高档换模正收益与超支次数。
- 完整快速核验均通过。工作区发现 31 项测试，含协作者新增的跨牌堆与独立骰子测试。原 30 项属于 `21a9aec` 已提交基线。全部使用本机 Windows CPU，零 SSH、零 GPU。单测仅导入协议辅助函数用于合成样例，确认性入口未运行，封存面板未访问。
- [v5 复现包](paper/leduc-development-2026-12-14-v5.zip) SHA-256 `28c7fe764ac7c0dadc4e68d60bc92be723302fcfcfe8b05764121bde0a6f2ce2`。临时解包后 128 份文件与 `SHA256SUMS` 一致，10 条验证命令全部退出 0，已提交基线的单测 30/30 通过，PDF 和构建收据逐字节复现。打包脚本为 `scripts/package_v5_paper.py`。
- 待办为外部审读、独立作者隔离与协议和制品的公开承诺。预算规则维持暂停。正式主对比仍按草案的 24→384 家族等权 H，开发结果不能替代独立确认。

### 2026-12-14 · 第五轮，完整预算试验与逐次升档复核

- 成本试验已推送 `6793d55`，并接入 Nanami 的 `17caead`。新增[完整开发分析、五份收据与 SHA-256](docs/adaptive-budget-results.md)。每对手 128 批，七对手 896 批，101–105 单列 640 批。两组 CPU 合计 1.89 核时，高于初测外推，另有 135.05 CPU 秒回放。全部使用本机 Windows CPU，确认性面板继续封存。
- 自适应分配在三家族主面板比同模拟量随机混合少赢 .00791 筹码/局，真实均值超支 13/896 批，种子敏感性超支 245/640 批。手写对手 128 批全部低于全低表，前四处再加注占总损失 84.65%。高档收缩估计器相对库 MAP 多赢 .03370，参考遗憾下降 9.41%，未达到方法门槛。暂停升档规则。
- `scripts/verify_adaptive.py` 三组分别通过，`scripts/verify_upgrade_diagnosis.py` 通过，Nanami 新增五项单测通过。下一步按[结构建议](docs/v5-manuscript-blueprint-nanami.md)的负结果分支整理 v5，吸收[理论审读](docs/proofs-adversarial-review-nanami.md)。

### 2026-12-14 · 第五轮，收缩与自适应预算成本试验

- 在 `ce894b0` 后实现 `src/leduc_adaptive.py` 和 `src/leduc_adaptive_run.py`，新增[试验口径](docs/adaptive-budget-run.md)和[成本试验记录及收据哈希](docs/adaptive-budget-pilot.md)。本机 CPU 七对手各 8 批，墙钟 25.64 秒，累计 154.78 CPU 秒。`.\.venv\Scripts\python.exe scripts\verify_adaptive.py pilot` 通过。主面板相对同模拟量随机混合 −.00437 筹码/局。手写对手的候选预测和真实增益方向相反。
- 按实测成本，完整开发比较及单列敏感性约需 1.15 核时。沿用参数和新命名空间推进每对手 128 批，进一步核对手写对手损失的位置和候选预测。保持正式面板封存、仅本机 CPU。

### 2026-12-14 · 第四轮 v4 英文稿和自适应预算设计

- Step 2 已推送 `5044a98`。更新 `paper/manuscript.typ`，新增第 1.2–1.5 和 13.8–13.9 节，保留原研究的编号。22 页 [v4 PDF](paper/manuscript-v4-2026-12-14.pdf) SHA-256 `03ceb39df060563e2bb899d2b068b697a3183f3c98800c41ef5e7ea56c03733d`。旧 `paper/manuscript.pdf` 仍为 v3。更正多数投票文献条目。
- [构建收据](results/paper_v4_2026-12-14.json) SHA-256 `8a21de8964fe74eebcc48f3a47cd8e2b0c0a1b264e77d4f1c3ae2fa62f210639`。`.\.venv\Scripts\python.exe scripts\verify_v4_paper.py` 用本地缓存 Typst 0.15.2 无警告重建，PDF 和 32 个输入的清单逐字节通过。本轮全程本机 CPU。新分析未记录可重建的进程 CPU 秒，核时累计暂缺本轮数据。
- [预算方案](docs/adaptive-budget-v4.md)采用两折先验、逐前缀可识别强度、摊牌和非摊牌联合 EM、候选收益和到达复核。当前仅完成方案设计。下一步先测七个公开对手各 8 批的计算费用并补记进程时间，再判断完整开发对比的可行性。确认面板继续封存。

### 2026-12-14 · 第四轮 Step 2，六个公开种子的四格逐动作归因

- Step 1 已推送 `e9a6dbe`。[设计](docs/mccfr-local-design.md)、[结果与数据接口](docs/mccfr-local-results.md)、[收据](results/mccfr_local_2026-12-14.json)，SHA-256 `5ee461fe57c244e123c768c345a75125be4ffb870e40f7cdf7ab0ca7b65e3856`。`src/leduc_mccfr_local.py` 补齐 101–105 的三格。`.\.venv\Scripts\python.exe scripts\verify_mccfr_local.py` 独立复核 96 张表、每表 288 集 × 共 672 个动作项，最大偏差 `5.33e-15`。
- A11 六个种子都退化，101 的 A01 也退化。前十信息集留一覆盖中位数 73.12%，共同前十只有两个，未通过至少五个的开发描述门槛。共同动作均为 J 的再加注。I1 访问频繁，I19 的日志行稀少且后续损失大。排序对替换顺序有部分敏感性，条件数单独不足以筛查。后续仅设计使用可见信息的自适应预算方案并更新 v4 稿，独立评价继续封存。

### 2026-12-14 · 第四轮 Step 1，交互、可识别性与样本界

- [完整证明](paper/interaction-proofs.md)和[三篇逐定理比对](paper/interaction-priority.md)。Nguyen 等渐近等价为定理 2。Guo 附录命题 1、4 已给全策略等价反例、收益零空间判据。保留双干预反转、四格归因的构造和具体 Leduc 计算，放弃一般工具的首创声明。按本地原文修正三条 BibTeX。
- `.\.venv\Scripts\python.exe scripts\verify_interaction_rank.py` 逐字节复核 [JSON](results/interaction_rank_2026-12-14.json)，SHA-256 `0d9259841b44b497fed6df4553eb00bad2bd9f419b4b9956283e6fa043edbd92`。分数精确核对双信号与四格、逆矩阵和奇数预算。公开 seed 1、两席 288 个信息集最大误差 `6.54e-15`。五个固定设计各 60,000 次 CPU 模拟通过。
- 零摊牌指所有局隐藏对手牌及终局收益，按弃牌筛局会产生选择偏差。方差界要求局部无偏，一般估计器给截断 minimax MSE。稀有行需有对应逆矩阵列放大。旧 Nanami 收据的 `357.8` 是确定性上界，原文件 CRLF 哈希与交接吻合，Git LF 版本字节不同。下一步是六个公开种子的逐信息集与动作定位。

### 2026-12-14 · 第四轮补录，Step 0 核验结果

- 当前工作树起点为 ba40809，与 origin/main 同步。更新本记录、README 与路线图，明确本阶段本机 CPU、0 SSH、0 GPU；封存对手和确认性入口未运行。
- 快速核验通过：verify_leduc_study.py --check-sources 输出 DEVELOPMENT_ONLY，H=+0.043058、Hoeffding 区间 [+0.038118,+0.047998]；verify_mechanism.py 核对 17 份扩展收据；verify_search_tables.py 核对 32,768 张策略表，终局投影最大偏差 1.22e-15；verify_replanning.py 的计划、历史、线性规划基准、四格与最佳响应核验通过；完整单测 25/25 通过。首次在受限沙箱中执行单测时，四个临时目录写入受阻；随后在本机原虚拟环境中重跑通过，未改测试代码。
- 继续保留既有 Nanami 收据及其 SHA-256。v1、v2、v3 包和盲写材料包均作为已有版本化材料保留；工作区不含新增实验临时产物。
- 下一步：本机逐页精读三篇近邻论文，给出精确定理位置、主定理完整证明和独立核验。

### 2026-12-13 · 第四轮，首创性审计、新理论主线与资源边界校正

- 放弃旧命题 1–5 的独立首创声明。候选新主线为 *When Opponent Model Errors Interact: Identifiability and Search Degradation in Imperfect-Information Games*，涵盖双误差交互的操作反例、机制归因的观测不可识别性，以及 Leduc 无放回发牌的秩可识别性和有限样本方差界。
- 接入 Nanami 对应 `ba40809` 的独立审计、脚本和收据。其报告为 `docs/astra-theory-novelty-feasibility-audit-2026-12-13.md`，复核脚本为 `src/verify_astra_identifiability_nanami.py`，既有收据 `results/astra_theory_verification_nanami_2026-12-13.json` 的 SHA-256 为 `f16740c611fbd3da01e5e30ec9e04ea7c0d81f59791125f1855d07b3b498cba7`。其余结论以接下来的本地论文精读和独立证明核验为准。
- 更正旧记录中“当前项目可使用 A40”的说法。Owner 将服务器 A40 留给 ALFWorld 主论文实验，本阶段严格使用本机 `.venv` CPU，0 SSH、0 GPU。封存确认性面板与入口保持未运行，开发分析只使用公开对手及公开种子。
- 核验结果、版本资产归档与远端同步记录见 2026-12-14 补录。
- 后续工作：精读三篇本地 2026 年论文，完成新命题证明与独立数值核验；之后逐信息集分析公开 MCCFR 种子。

### 2026-12-13 · 第三轮追加，后续策略四格干预、跨博弈检查与最终复现包

- 当前交付以[19 页英文稿](paper/manuscript.pdf)、[复现说明](paper/README.md)和[第三版复现包](paper/leduc-development-2026-12-13-v3.zip)为准。包内 86 份文件及 SHA256SUMS，ZIP 的 SHA-256 为 `8416e83a193d65f20f4802e9100ad968da8f84c5a6777d939cca053a4fe8b572`。临时解包后四个验算脚本、17 份扩展收据、25 项测试通过。独立重建 PDF 与工作区逐字节一致，SHA-256 为 `21efed55afdbc3bc0789a5f053a259b14cc3b1a2a6039e854a96508b3ac21184`。第二版保留为中间快照。
- [后续策略四格设计](docs/continuation-cells-design.md)与[64 张策略表](results/continuation_cells_2026-12-13.json)经终局投影核验，11 格逐动作复现第三轮前段结果。在手写和 MCCFR 种子 1 上，768→12,288 的闭环变化都仅在同时替换根信念和未来响应时为负。对齐后续使 MCCFR 的 11 格变化进一步降低 0.05202 筹码/局，未来响应项 −0.03145、交互项 −0.02503，手写对手上这两项均为正。[种子敏感性](results/continuation_seeds_2026-12-13.json)复用 `self_ref` 模拟器，公开种子 101–105 中只有 101 在参考后续下随预算增加退化，对齐后五个均退化。此追加分析仅覆盖 11 格，五个种子属于同一求解器。
- [单骰匹配对照](results/dice_continuation_2026-12-13.json)的 32 张表和四个最佳响应已复核。四种匹配对手、两种后续在 60→960 和 960→3,840 都有收益，3,840 档仅偏挑战对手在对齐后更接近最佳响应。第三轮六份新增收据共记录 345.81 进程 CPU 秒，含搜索子进程。正式评价维持封存，A40 尚未使用。
- 下一步按[路线图](docs/paper-roadmap.md)定位公开 MCCFR 各种子上贡献损失最大的决策，检验是否集中在相同信息集及动作。独立作者、协议公开承诺和正式执行端仍待落实。

### 2026-12-13 · 第三轮，闭环退化的机制、分轮规则检验与第二版复现包

- [匹配对手机制](results/replanning_2026-12-13.json)与[代码](src/leduc_replanning.py)给出精确分数和逐席分解。命题 4 证明对任意 `0 < p < 1/2`，每动作样本数沿奇数递增时，两阶段例的参考遗憾和闭环收益均严格下降。独立枚举至 9，递推核对至 31。均匀对手上的 Flat MC 闭环变化由参考贡献 +0.02961、到达变化 +0.00109、后续变化 −0.04261 合成 −0.01191 筹码/局。对齐模拟后续和实际重规划分布后变成 +0.06665。
- [后续替换设计](docs/continuation-transfer-design.md)和[结果](results/continuation_transfer_2026-12-13.json)覆盖四个匹配、五个误设对手。对齐后四个匹配对手上提高预算均增益，手写对手和 MCCFR 种子 1 仍分别为 −0.04605 和 −0.05332。四个主开发对手按家族等权的两端绝对收益均低于参考后续。命题 5 用最佳响应到达和每动作采样数给出正确模型下的渐近上界。逐信息集和逐席核对通过。对齐需要预计算，当前比较只匹配根模拟数。初步[文献核对](paper/related-work.md)已找到 rollout、搜索退化、嵌套搜索和性能差分的先例，精确构造的优先权仍未确立。
- [分轮设计](docs/round-allocation-design.md)与[新随机流结果](results/round_allocation_2026-12-13.json)覆盖三个已知对手和同一生成族的六个变体，512 张新 UCT 表、每个对手 128 批各 256 局、10,000 次联合重采样。手写对手 HL 比 HH 多赢 0.11284，但可见摊牌规则在 128 批中一次也没选 HL。相对同等模拟成本上限下允许分轮的最优固定混合，已知组少赢 0.00195，变体组少赢 0.02026。保留负结果，暂停该阈值规则。三份新增实验收据合计记录 156.42 进程 CPU 秒，含搜索子进程，不含核验和编译。
- [第二版复现包](paper/leduc-development-2026-12-13-v2.zip)保存了当时的 18 页英文稿、Typst 源和证据索引。78 份文件及 SHA256SUMS，压缩包 SHA-256 为 `6229b715bf88c7e0de19906295704792cf30370603ec28a80b15e2147097175a`。临时解包后四个核验脚本、14 份扩展收据、25 项测试通过。独立终局路径复核分轮费用、收益、九个最佳响应，线性规划核对混合对照。Typst 0.15.2 从解包源码重建 PDF 与当时工作区逐字节一致，SHA-256 为 `e26441de66bd76ba011b701aa31e31acc19c986d47ba83fba096d3a8e7e78c96`。
- 下一步按[路线图](docs/paper-roadmap.md)将两种后续与四格干预交叉，解释为何对齐使 MCCFR 上降幅扩大。优先检查不同后续与对手误设的交互及第二博弈上的匹配对照。正式面板仍封存。

### 2026-12-13 · 第二轮，大预算搜索与分轮交换（补录）

- [大预算搜索设计](docs/search-extension-design.md)、[搜索收据](results/search_extension_2026-12-13.json)与[核验脚本](scripts/verify_search_tables.py)。四格八档、每格每搜索器 512 次重复，32,768 张策略表终局投影最大偏差 `1.22e-15`。手写对手上 768→12,288，Flat MC、Root-UCB1、UCT 闭环依次变化 −0.10990、−0.12682、−0.03068。UCT 根遗憾变化 +0.00258，校正区间 [−0.00370, +0.00886] 含零。
- [分轮交换](results/round_budgets_2026-12-13.json)重用相同推荐表，属于事后探索。手写对手上 UCT 的 HL（12,288、768）收益 0.43094 筹码/局，较 HH 少用 40.17% 的期望模拟量。弃牌压力和均匀对手上 HH 更高。均匀匹配对照中的闭环退化见于 Flat MC 和 Root-UCB1，UCT 在该对照改善。提出两阶段解析例，留待核验、查重和更新论文。上述交付已在第三轮补齐。

### 2026-12-13 · 第一轮，机制研究与方法初筛（补录）

- 完成[总体似然枚举](results/likelihood_audit_2026-12-13.json)、[扩展预算与闭环](results/budget_audit_2026-12-13.json)、[逐局混合下界](results/mixture_audit_2026-12-13.json)。手写对手上，四模型库的 `uniform` 是唯一可见 KL 最小者，贪心遗憾最大。768→12,288 次时，Flat MC 根遗憾增加 0.03419，闭环收益减少 0.10990 筹码/局。768 仅为已测网格的最优点。混合对手与原实验共享端点。
- [独立历史预算分配试验](results/budget_comparison_2026-12-13.json)在同一批公开对手上相对近恒定预算改善约 1.05%，未过方法门槛。保守换模也未通过。Liar’s Dice 四格试验方向不一致。树搜索只覆盖 24、96、384。
- [首版复现包](paper/leduc-development-2026-12-13.zip)含 11 页工作稿、61 份文件和校验清单。解压后通过 22 项测试及两项收据核验。压缩包 SHA-256 为 `ba1733441d55f08e095c23c32a0c594f869822a55932cb2edcdcf794afeb69fb`。
- 下轮检验大预算反转对搜索器的依赖，同时报告固定后续策略的根遗憾和反复规划的整局收益。
