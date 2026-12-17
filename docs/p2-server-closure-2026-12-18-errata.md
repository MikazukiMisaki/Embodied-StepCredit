# 勘误说明：sdxsrv03 P2 离机备份中三份环境清单文件的零字节缺损 · 2026-12-18

本文件为 [docs/p2-server-closure-2026-12-18.md](p2-server-closure-2026-12-18.md) 的带日期内部勘误（原文件与双盘原始 `SHA256SUMS.txt` 清单保持原样不改）。本轮全程 **0 GPU、0 SSH**，未改动任何冻结制品或封存测试材料。

---

## 一、对“缺失项：无”表述的正式更正

在 2026-12-18 Step 4 终审复查（[docs/v53-step4-final-review.md](v53-step4-final-review.md)）中发现，两块离机物理卷归档目录中 **20 / 23** 项文件与原清单字节数及 SHA-256 完全一致，包括：

* 预算账本 `ledger/p2_gpu_budget_ledger.json`（`463 B`，Stage 1 `1,968.4474379047751 s`，Stage 2 `0.0 s`）；
* 全部 8 件 NFSP 产物（4 个 `.npy` 策略表与 4 个 `.pt` 平均头权重，均匹配 `results/p2_stage1_formal_724dd77.json` 哈希）；
* 全部 2 份 CPU 开发池缓存 `.npz` 及缓存 CFR+ 均值表；
* 全部 P2 正式/Stage 0/CPU 池收据及调度、进度记录。

但 `esc_a40_env/` 子目录下的 **3 份环境清单文件在双盘上目前均为 0 字节**（写入时间戳晚于原清单，具体成因未明），本地两处备份根及临时目录中均未找到与原三项 SHA-256 匹配的副本，而远端 P2 独占虚拟环境 `~/.venvs/esc-a40` 已在 Step 1 中释放且不再重连或重建：

| 归档相对路径 | 原记录字节数 | 原记录 SHA-256 | 双盘实测现状 |
|---|---:|---|---|
| `esc_a40_env/env_manifest.json` | 337 | `25e3bcc920049cb446a00d015b071807e7a9133e37cf9b8ce0aaf399dddc94db` | 0 B（双盘均空） |
| `esc_a40_env/pip_freeze.txt` | 732 | `a68d64916931b07d4cc4b83564f66f9f29aae637b26bffdc2171a873fb02d4e0` | 0 B（双盘均空） |
| `esc_a40_env/pyvenv.cfg` | 74 | `8b359341c82a133dcc9d86f6c92263ca8ecdb01b87b3d554d81da286da5cab2f` | 0 B（双盘均空） |

因此，正式撤回原记录第 69 行“缺失项：无”的结论，更正为：**双盘有效保留 20 / 23 项核心证据与模型产物，缺失 3 份 Linux 训练环境元数据清单文件**。双盘原 `SHA256SUMS.txt` 与零字节文件均按原状保留，不以未匹配原哈希的文件覆盖冒充恢复。

---

## 二、对公开版本与可验证范围的影响界定

1. **已核实的版本级报告来源（派生信息）：** 论文与公开说明中引用的远端 Linux 运行环境关键版本号（Python `3.10.12`、OpenSpiel `1.6.11`、NumPy `1.26.4`、PyTorch `2.6.0+cu124`、`system_site_packages = false`、`cuda_initialized = false`）均直接来源于现存且通过哈希核验的 `results/p2_stage0_preflight_2026-12-15.json`、`results/p2_dev_cpu_opponents_2026-12-15.json` 与 `results/p2_stage1_formal_724dd77.json`（及其公开脱敏派生副本）。除上述收据已记录字段外，不再对已删除 Linux 训练环境的完整 `pip freeze` 列表作还原或完整复训承诺。
2. **收据级公开复现范围不变：** 本次 `v5.3` 预印本及独立公开复现包仅声明“基于已归档收据的数值/统计/单调性复算与确定性 PDF 重建”（不涵盖重新训练 NFSP 或神经网络）；因此上述 3 份训练环境清单的缺损不影响公开包的独立数值复算、PDF 字节级复现及所有 8 件 NFSP 产物的完整性校验。
