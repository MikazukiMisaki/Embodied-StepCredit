# sdxsrv03 P2 易失证据保全与环境清理验收记录 · 2026-12-18

执行人：Nanami · 依据：[v5.2 复审与封箱路线图 §4](v52-review-and-closure-plan.md)（`main@51e0c6c`）· 全程 **0 GPU**（`CUDA_VISIBLE_DEVICES=""`），未触碰 ALFWorld、共享锁 `/tmp/alfworld-a40-shared.lock` 或其他项目环境。

---

## 一、清理前核查与归属确认

* **活动进程与定时任务：** `ps -ef` 与 `crontab -l` 确认零进程、零 cron 引用 `esc-a40`、`p2-dev`、`run_p2_stage1` 或 `dispatch_p2_pilot`。
* **跨项目引用：** 核查 `~/.bashrc`、`~/.profile`、`~/.zshrc` 与宿主机目录确认 `~/.venvs/esc-a40` 仅由 P2 独占；保留历史无关目录 `~/.venvs/esc-a40.pre-p2-20261215` 与 `~/.venvs/esc-cpu` 未动。
* **清理前磁盘余量：** `/home` `82G / 98G`（可用 **`12G`**，89% used）；`/` (`/tmp`) `185G / 271G`（可用 `75G`）。

---

## 二、双份离机归档与逐项复验

在 `/home` 零新增大文件写入的前提下，直接流式拉取 **23 个文件**至本机两块独立物理卷并校验双副本逐字节一致：

* **离机副本 1：** `D:\Backups\Embodied-StepCredit-P2-Archive-2026-12-18\`（含 `SHA256SUMS.txt`）
* **离机副本 2：** `C:\Users\acce1\Backups\Embodied-StepCredit-P2-Archive-2026-12-18\`（含 `SHA256SUMS.txt`）

### 深度内容复验（全部 PASS）

1. **预算账本对账：** `/tmp/p2_gpu_budget_ledger.json`（`463 B`，SHA-256 `0b2468d67c3e51100532aefb5bd1a2b787e4020ded321521e0bf83d78a3e233a`）记录 `stage1_used_seconds = 1968.4474379047751`、`stage2_used_seconds = 0.0`、`outcome = a40_formal_no_signal`、`recorded_utc = 2026-12-17T09:52:37Z`，与正式收据完全一致。
2. **8 件 NFSP 产物（文件哈希 + 张量哈希双复验）：** 4 份 `.npy` 策略表与 4 份 `.pt` 平均头权重的文件 SHA-256 全部匹配 `results/p2_stage1_formal_724dd77.json` 中 `opponents.*.artifacts`；4 份 `.npy` 经本机 `table_sha256` 复验、4 份 `.pt` 在释放 `esc-a40` 前于服务器 `0 GPU` 下经 `torch.load(..., map_location="cpu", weights_only=True)` + `hash_state_dict` 复验，均与收据 `policy_sha256` / `avg_state_sha256` 逐位一致。
3. **2 份 CPU 池 NPZ 缓存：** 字节数（`221,332 B` / `1,248,992 B`）、文件 SHA-256 与抽读 `avg_cfr_plus` 策略表哈希均匹配 `results/p2_dev_cpu_opponents_2026-12-15.json`。
4. **环境清单导出：** 已导出 `esc_a40_env/{env_manifest.json, pip_freeze.txt, pyvenv.cfg}`，核实为 Python `3.10.12`、OpenSpiel `1.6.11`、NumPy `1.26.4`、PyTorch `2.6.0+cu124`、`include-system-site-packages = false`、`cuda_initialized = false`。

### 23 文件校验摘要

| 归档相对路径 | 字节数 | SHA-256 |
|---|---:|---|
| `ledger/p2_gpu_budget_ledger.json` | 463 | `0b2468d67c3e51100532aefb5bd1a2b787e4020ded321521e0bf83d78a3e233a` |
| `stage1_724dd77_artifacts/nfsp_univ_6r2s_31001_avg_state.pt` | 127,214 | `3aa3fbdbf2a814b31b8c7b4a50cb1dc9f6b464d0b89cd6d1333ce87146c572d7` |
| `stage1_724dd77_artifacts/nfsp_univ_6r2s_31001_policy.npy` | 96,896 | `a4b9cca43063c5188096868ef9da6754b447bffbd17dc2f548926fab210089c2` |
| `stage1_724dd77_artifacts/nfsp_univ_6r2s_31002_avg_state.pt` | 127,214 | `346d272e8e3b7e346a8892e79ad4335d86cf490a50c6ae8682e45ba566b48b82` |
| `stage1_724dd77_artifacts/nfsp_univ_6r2s_31002_policy.npy` | 96,896 | `6720eaf9c8539778cbc9092cad44587eeba6591cb7bc0e195d741b31c632b644` |
| `stage1_724dd77_artifacts/nfsp_liars_dice_1x6_31001_avg_state.pt` | 86,880 | `6f2f238fdda2cfbfa1f8415fc4527f1987b9cf921711de4c51815645805c0e2b` |
| `stage1_724dd77_artifacts/nfsp_liars_dice_1x6_31001_policy.npy` | 2,556,032 | `2e0a9f5d1a4e92e95a7ca23930ba77c38be3689f4305dc4cf50e60dde8bded1f` |
| `stage1_724dd77_artifacts/nfsp_liars_dice_1x6_31002_avg_state.pt` | 86,880 | `84bb257a0c11867985378cc80280947d18ef7c0e3d6fb27e767ebe766ccd2bbe` |
| `stage1_724dd77_artifacts/nfsp_liars_dice_1x6_31002_policy.npy` | 2,556,032 | `bac7e2c325494dcbf67b92545688fcb591e1d50fea75c619985f72a54f27970d` |
| `p2_dev_cache/p2_dev_cpu_univ_6r2s.npz` | 221,332 | `c9719452d96aa71cd19faa542874f2c2f3812989f9dc26378d0a0787e5af2a8a` |
| `p2_dev_cache/p2_dev_cpu_liars_dice_1x6.npz` | 1,248,992 | `d3c2083bdbaada5410d3a4718928c2cab6d1394024dab2068acf5599b7dad26c` |
| `p2_dev_results/p2_stage1_formal_724dd77.json` | 645,496 | `7b42acffd760eacc85500f336c8a89d4750203330f6c717119e6541a69b4ba79` |
| `p2_dev_results/p2_stage1_formal_724dd77.json.sha256` | 96 | `8a9d65e33b497f2a43275bc9155092e1be086434b4e45c656114efdfabed4161` |
| `p2_dev_results/p2_stage1_formal_724dd77.dispatch.json` | 446 | `41259e04c5671e33343d192836bb93640d0153462205a281ee0639988e3d4a77` |
| `p2_dev_results/p2_stage1_formal_724dd77.worker.json` | 640,070 | `80aee43b7060aab1f6027c8c95445044e1709c41e4e0461eef37cada5a7ce81c` |
| `p2_dev_results/p2_stage1_formal_724dd77.progress.json` | 3,972 | `3f05aaa23d936a795dec5a66a6adbf8953d032cdcb9b4248718ce126120d23d9` |
| `p2_dev_results/p2_stage1_formal_724dd77.dispatch.lock` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `p2_dev_results/p2_stage1_formal_724dd77.log` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `p2_dev_results/p2_stage0_preflight_2026-12-15.json` | 10,958 | `8a769ebaed338892201f82693dbe10ac5f4c11316d9180a8ebf6e8681263eacd` |
| `p2_dev_results/p2_dev_cpu_opponents_2026-12-15.json` | 11,449 | `963a411a63494fd552f846c08f3b8b3f4a9608c68a96fe209176c1a1960ccba0` |
| `esc_a40_env/env_manifest.json` | 337 | `25e3bcc920049cb446a00d015b071807e7a9133e37cf9b8ce0aaf399dddc94db` |
| `esc_a40_env/pip_freeze.txt` | 732 | `a68d64916931b07d4cc4b83564f66f9f29aae637b26bffdc2171a873fb02d4e0` |
| `esc_a40_env/pyvenv.cfg` | 74 | `8b359341c82a133dcc9d86f6c92263ca8ecdb01b87b3d554d81da286da5cab2f` |

---

## 三、服务器处置结果与清理后空间

* **保留原位：**
  * `/tmp/p2_gpu_budget_ledger.json`（`463 B`，防重复调度账本原位保留，SHA-256 复验未变）；
  * `~/p2-dev/CLOSURE_NOTE.md`（封箱说明）；
  * `~/p2-dev/results/` 仅留 5 份正式轻量证据（`p2_stage0_preflight_2026-12-15.json`、`p2_dev_cpu_opponents_2026-12-15.json`、`p2_stage1_formal_724dd77.{json,json.sha256,dispatch.json}`，合计 `672 KiB`）。
* **已清理：**
  * `/tmp/p2-stage1-724dd77` 与 `/tmp/p2-stage1-smoke-artifacts`；
  * `~/p2-dev/{src,tests,docs,scripts,stage0-20261215,cache}` 及临时冒烟/进度/worker 副本；
  * P2 独占虚拟环境 `~/.venvs/esc-a40`（`5.4G`）。
* **缺失项：** 无。
* **清理后空间：** `/home` `77G / 98G`（可用 **`17G`**，83% used，净释放 `5G`，远高于 `>= 10 GiB` 安全底线）。
