# VBench Local Evaluation Pipeline

使用本地部署的视频生成模型（通过 Video Gateway API）生成视频，并使用 VBench 框架进行自动化评测，最终得出 Quality / Semantic / Total 评测分数。

## 架构概览

```
run_vbench_main.py (主入口)
  │
  ├── Step 1: sample_videos.py      调用模型 API 生成视频
  │     └── Video Gateway API (POST /v1/videos)
  │
  ├── Step 2: evaluate_videos.py     使用 VBench 评测视频
  │     ├── static_filter.py          (temporal_flickering 专用过滤)
  │     └── evaluate.py               (VBench 原始评测脚本，不修改)
  │
  └── Step 3: 输出评测分数             Quality / Semantic / Total Score
```

### 新增脚本说明

| 脚本 | 说明 | 是否修改原始代码 |
|------|------|:---:|
| `sample_videos.py` | 采样桥接脚本：读取 VBench Prompt，调用模型 API 生成视频 | 否 |
| `evaluate_videos.py` | 评测脚本：调用原始 `evaluate.py` 逐维度评测，计算总分 | 否 |
| `run_vbench_main.py` | 主入口：串联 Step 1 → Step 2 → Step 3，含环境预检 | 否 |
| `compare_runs.py` | 对比工具：汇总多次运行的 `final_scores.json` 生成对比表 | 否 |
| `setup_env.sh` / `run.sh` / `vbench.env.example` | 一键环境安装 / 配置化运行包装 / 配置模板 | 否 |

> 以上均为独立新增文件，**不修改 VBench 仓库的任何原始源代码**。

## 如何使用本文档

| 你的情况 | 阅读章节 |
|---|---|
| 全新机器、没有任何已生成的视频，要从零跑完整流程（生成 + 评测 + 出分） | **第一章** |
| 已有全量的 `sampled_videos`（例如 6220 个视频已生成好），只要评测出分 | **第二章** |
| 查参数、维度口径、文件结构、通用 FAQ | **附录** |

两章各自**独立成文**（环境准备部分有意重复），按你所在的章节从头读到尾即可完成全部操作，无需交叉跳转。

---

# 第一章：全新环境 · 从零到出分

**适用条件**：一台全新的评测机，没有任何已生成视频；被测模型服务 + Video Gateway 在线（采样阶段必需）。

**流程总览**：

```
环境准备(1.1) → 环境体检(1.2) → 冒烟测试(1.3) → 正式全量运行(1.4) → 查看结果(1.5)
```

## 1.1 环境准备（每台机器一次）

### 1.1.1 获取代码

```bash
git clone https://github.com/Wentao274/VBench-test.git
cd VBench-test
```

### 1.1.2 安装 Python 环境

推荐直接跑一键脚本 —— 建 venv、装 cu118 torch、装 requirements.txt、装 detectron2、预下载 bert 分词器（scene 维度需要）、跑环境自检，一条命令完成，幂等可重复：

```bash
./setup_env.sh                       # 不测 GRiT 4 维可加 --skip-detectron2
```

> 机器上装有 `uv` 时，脚本**自动优先使用 uv**（`uv venv` + `uv pip`，安装更快）；未装则回退标准 venv + pip（venv 缺 pip 时用 ensurepip 自动引导）；`--use-pip` 可强制经典模式。

detectron2 安装失败只会 `[WARN]` 不会中断（GitHub 源码编译约 5~15 分钟，机器需可访问 github.com），其余依赖不受影响。bert 分词器预下载失败同样只 `[WARN]`（按提示配代理或 `HF_ENDPOINT=https://hf-mirror.com` 后重跑本脚本补齐）。**分词器与评测权重就绪后，评测阶段无需任何外网/代理。**

<details>
<summary>手动等价步骤（脚本不可用 / Windows）</summary>

```bash
# venv 用户先执行: python -m venv .venv && source .venv/bin/activate
# uv   用户先执行: uv venv --python 3.10 && source .venv/bin/activate，并把下面的 pip 换成 uv pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install --no-build-isolation detectron2@git+https://github.com/facebookresearch/detectron2.git   # 可选
```
</details>

**为什么 detectron2 不在 requirements.txt 里**：它无 PyPI 官方包（只能从 GitHub 源码编译），构建期要 `import torch`（必须 torch 先装好），且需 `--no-build-isolation` 绕开 pip 构建隔离 —— 无法随 `pip install -r` 可靠安装，VBench 官方在 requirements.txt 中也是注释掉的（第 27 行）。若 GitHub 不可达：在有外网、相同 torch/Python 版本的机器上执行 `pip wheel 'detectron2@git+https://github.com/facebookresearch/detectron2.git' -w wheels/`，把 `wheels/` 拷到本机安装即可。

**验收**：脚本末尾自动打印环境自检（torch / CUDA / detectron2 / 关键依赖逐项 `[OK]`/`[WARN]`）；手动验收：

```bash
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available())"   # 期望输出 True
```

### 1.1.3 预下载评测权重

16 个维度的评测要用十几个第三方模型文件（DINO、CLIP、GRiT、RAFT、UMT、ViCLIP 等，合计数 GB）。提前下到 `~/.cache/vbench/`，避免评测中途才发现缺权重：

```bash
python evaluate_videos.py --all --download_weights
```

```bash
# 网络受限（访问不了部分外网）的机器改用本地权重模式：
python evaluate_videos.py --all --download_weights --load_ckpt_from_local
# 注意：下载与之后的评测必须保持同一模式。用 vbench.env 的 LOAD_LOCAL=true 最省心，
# ./run.sh 会自动为评测附加该标志；下载则如上手动带上。
```

**验收**：输出 `Weight download complete`；`ls ~/.cache/vbench/` 出现 `amt_model`、`raft_model`、`grit_model` 等目录。

> 只测部分维度时把 `--all` 换成 `--dimensions ...`，只下载所选维度所需权重。

> bert 分词器（bert-base-uncased，scene 维度用）已由 `./setup_env.sh` 预下载到 HF 缓存；权重 + 分词器均就绪后，评测阶段无需任何外网/代理（`LOAD_LOCAL=true` 模式下完全离线）。

### 1.1.4 创建配置文件 vbench.env（推荐）

`gateway_url`、`model`、`output_dir` 这类每次都一样的参数集中到 `vbench.env`，日常只敲 `./run.sh`；临时参数在命令行追加（命令行优先于配置文件）。

```bash
cp vbench.env.example vbench.env   # 1. 从模板创建真实配置
vim vbench.env                     # 2. 只需替换 GATEWAY_URL 等真实值
chmod +x run.sh                    # 3. 赋予执行权限（之后 ./run.sh 直接可用）
```

`vbench.env` 配置项说明：

| 配置项 | 必填 | 说明 |
|---|---|---|
| `GATEWAY_URL` | 是 | 网关地址。模型同机：`http://localhost:8000`；模型在其他机器：`http://<IP>/<路由名>`（如 `http://10.xxx.xxx.xxx/sp-xxx-xxxx`） |
| `MODEL` | 是 | 模型名，必须出现在网关 `GET /v1/models` 列表中 |
| `OUTPUT_DIR` | 是 | 采样输出根目录，每次运行自动创建时间戳子目录 |
| `GPU_ID` | 否 | 多卡节点指定空闲卡（留空 = 默认 0 号卡） |
| `CONCURRENCY` | 否 | 同时挂起的生成任务数（留空 = 默认 4；单并发填 `1`，全量耗时约增至 4 倍） |
| `DIMENSIONS` | 否 | 只测部分维度，空格分隔（留空 = 全部 16 个维度） |
| `LOAD_LOCAL` | 否 | `true` = 附加 `--load_ckpt_from_local`（内网受限机器用，下载权重时也要同样设置） |
| `API_TOKEN` | 否 | 预留。将来网关增加鉴权时填，当前脚本尚未使用 |

> **敏感信息管理**：真实配置 `vbench.env` 不入库（已加入 `.gitignore`），内网地址、未来的鉴权 token 等敏感值只存在于此文件；入库的模板 `vbench.env.example` 只含占位符。`run.sh` 每次运行会先打印实际执行的完整命令，便于核对参数。

## 1.2 环境体检

正式开跑前一次性检查 6 项，全过再继续（正式运行时这些检查也会自动先执行）：

```bash
./run.sh --preflight
```

| 检查项 | 查什么 | 不通过怎么办 |
|---|---|---|
| Gateway | 网关可达、模型在模型列表中 | 核对地址与网络连通性 |
| 磁盘 | 按 6220 条视频估算 ~95GB | 清理空间或换目录 |
| CUDA | torch 可用、各卡显存余量（<8GB 告警） | 重装 CUDA 版 torch；显存紧张用 `--gpu_id` 换卡 |
| 权重 | `~/.cache/vbench/` 按维度逐一核对 | 回到 1.1.3 补齐 |
| detectron2 | 选了 GRiT 4 维度时才检查 | 回到 1.1.2 补装，或去掉这 4 个维度 |
| 视频 | `--skip_sample` 模式下目录里有视频 | `--output_dir` 指向正确的目录 |

**验收**：`0 preflight check(s) FAILED`。

## 1.3 冒烟测试（约 15 分钟）

只取 1 个提示词生成 5 条视频，走完「生成 → 下载 → 落盘 → 评测 → 出分」全链路。全通了再跑全量，避免全量跑几小时后在最后一环翻车：

```bash
./run.sh --dimensions subject_consistency --max_prompts 1 --output_dir ./sampled_videos/smoke
```

> 冒烟测试特意用独立的 `--output_dir ./sampled_videos/smoke`（命令行临时覆盖配置），冒烟视频与正式全量目录隔离，不会干扰后续 `--skip_sample` / `--resume` 对"最新目录"的判断。

**验收**：
- 采样统计 `success 5 / failed 0`
- `sampled_videos/smoke/<时间戳>/` 下有 5 个 `.mp4`，手动播放确认画面正常
- 终端分数表 `subject_consistency` 有 [0,1] 区间分数，`evaluation_results/final_scores.json` 已生成

> 首次评测 `subject_consistency` 会联网下载 DINO 权重，多等几分钟属正常。
> 若报 `submit HTTP 400` 且提示 `generate_sound`，说明该网关版本不认识此字段：把 `sample_videos.py` 提交 payload 中的 `generate_sound` 一行删掉即可（VBench 不评音频）。

## 1.4 正式全量运行（数小时~数天，建议 tmux）

16 维度 × 944 提示词 = **6220 条视频**（约 95GB 磁盘），采样耗时取决于模型推理速度与并发数，评测约 30~60 分钟（空卡）。在 `tmux` 中运行，SSH 断线不影响：

```bash
tmux new -s vbench
./run.sh 2>&1 | tee full_run_$(date +%Y%m%d_%H%M%S).log
# Ctrl+B 再按 D 脱离会话；重新登录后 tmux attach -t vbench 回来看进度
# 查看真实退出码（管道默认返回 tee 的退出码）：echo ${PIPESTATUS[0]}
```

> 运行日志已同步落盘（`tee`），事后分析直接看日志文件。

### 中断续跑（--resume）

采样或评测中途断掉（断网/断电/手动 Ctrl+C）后，**加 `--resume` 重跑**同一命令即可续跑：

```bash
./run.sh --resume
```

`--resume` 会复用 `--output_dir` 下**最新**的时间戳目录，然后：

| 阶段 | 行为 |
|---|---|
| 采样续跑 | 已落盘的视频自动跳过，只补缺失的（Idempotency-Key 保证服务端不会重复生成） |
| 评测续跑 | 已成功的维度直接复用（分数表标 `(reused)`），只重评失败/未完成的维度 |

细节与注意事项：

- **每个维度评完立即落盘** `final_scores.json` —— Ctrl+C 最多损失正在评测的那一个维度
- **切勿**在续跑前先运行不带 `--resume` 的命令：那会新建一个空时间戳目录并成为"最新"，旧目录的视频就不会被续用
- `--resume` 可叠加临时参数：`./run.sh --resume --skip_eval`（只补视频不评测）、`./run.sh --resume --force`（忽略旧结果全部重评）、`./run.sh --resume --gpu_id 1`（换卡续跑）
- 评测跑完但个别维度失败时，也用 `--resume` 补齐——成功维度自动复用，只补失败维度

不用 run.sh 的等价手动流程：

```bash
# 1. 直接指向旧时间戳目录，只补缺失视频
python sample_videos.py --gateway_url <GATEWAY_URL> --model minimax-h3 --all \
    --output_dir ./sampled_videos/h3/<旧时间戳目录>
# 2. 评测该目录（成功维度复用）
./run.sh --skip_sample
```

## 1.5 查看结果与对比

**结果位置**：`<output_dir>/<时间戳>/evaluation_results/final_scores.json`，运行结束时终端也会打印 16 维度分数表 + Quality / Semantic / Total 汇总。

多次评测（不同模型/参数）后一键对比：

```bash
python compare_runs.py \
    ./sampled_videos/h3/<时间戳1> \
    ./sampled_videos/h3/<时间戳2>

# 或自动发现基础目录下所有含评测结果的时间戳目录
python compare_runs.py --base ./sampled_videos/h3
```

每行标注各次运行中的最优值（`*`），未评测的维度显示 `-`。

## 1.6 第一章 FAQ

**Q: 采样失败率过高会怎样？**
`sample_videos.py` 在失败率超过 `--max_fail_rate`（默认 5%）时以错误码退出，`run_vbench_main.py` 据此中止流水线，避免对残缺数据出分。失败率低于阈值时仅提示，重跑同一命令即可补齐（已生成视频自动跳过）。

**Q: 采样有哪些防呆设计？**
- 断点续采：已存在的视频自动跳过，中断后重跑同一命令即可继续
- 幂等提交：每个 (prompt, index) 生成唯一 `Idempotency-Key`，重试不会创建重复任务
- 确定性种子：基于 `base_seed + md5(prompt-index)` 生成可复现的随机种子
- 超时任务复查：轮询超时被标记为失败的任务，会在结束时向服务端做一次最终状态复查，抢救"迟到"的完成结果
- 采样日志：生成 `{output_dir}/_sampling_log.json` 记录所有任务状态

**Q: 磁盘空间不够怎么办？**
全部 16 维度约需 100~200 GB。多次运行的时间戳目录会累积占用，可删除旧的 `{timestamp}` 目录（或先备份其中的 `evaluation_results/final_scores.json` 供 `compare_runs.py` 对比）。预检也会给出磁盘空间估算。

**Q: Windows 上 `wget` 不可用怎么办？**
手动下载模型权重到 `~/.cache/vbench/`，然后使用 `--load_ckpt_from_local` 标志。各模型下载地址见 `pretrained/` 目录下的 `model_path.txt` 文件。

---

# 第二章：已有全量视频 · 只评测出分（--skip_sample）

**适用条件**：全量视频已生成完毕（目录形如 `./sampled_videos/<model>/<时间戳>/`，如 6220 个 `.mp4`），只需评测出分。

**开始前必读的三条关键认知**：

1. **评测纯本地**——只读视频文件和 VBench 自带的评测模型（DINO/CLIP/GRiT/RAFT 等），**不需要被测模型服务/Gateway 在线**。采样结束后即可停掉 serving。
2. **评测需要 GPU**——约需 8~16GB 空闲显存；`evaluate.py` 硬编码 CUDA。
3. **与 serving 共存会 OOM**——同机还有模型 serving 占卡时，先停掉它；或用 `--gpu_id N` 换空闲卡（等价 `CUDA_VISIBLE_DEVICES=N`）。

**流程总览**：

```
环境准备(2.1) → 确认视频目录(2.2) → 前置体检(2.3) → 启动评测(2.4) → 补跑失败维度(2.5) → 查看结果(2.6)
```

## 2.1 环境准备（每台机器一次）

> 与第一章的环境准备内容相同，为保持本章独立阅读而**有意重复**。

### 2.1.1 获取代码与视频就位

```bash
git clone https://github.com/Wentao274/VBench-test.git
cd VBench-test
```

若全量视频是在**另一台机器**生成的，把视频目录原样拷贝过来（`scp` / `rsync` 均可），要求保持目录结构：

```
./sampled_videos/<model>/<时间戳>/*.mp4        # 例如 ./sampled_videos/h3/20261119_184127/
```

> **务必保留时间戳目录名**：`--skip_sample` 自动选择 `--output_dir` 下**最新**的时间戳目录，改了名字可能导致选错目录。

### 2.1.2 安装 Python 环境

推荐直接跑一键脚本 —— 建 venv、装 cu118 torch、装 requirements.txt、装 detectron2、预下载 bert 分词器（scene 维度需要）、跑环境自检，一条命令完成，幂等可重复：

```bash
./setup_env.sh                       # 不测 GRiT 4 维可加 --skip-detectron2
```

> 机器上装有 `uv` 时，脚本**自动优先使用 uv**（`uv venv` + `uv pip`，安装更快）；未装则回退标准 venv + pip（venv 缺 pip 时用 ensurepip 自动引导）；`--use-pip` 可强制经典模式。

detectron2 安装失败只会 `[WARN]` 不会中断（GitHub 源码编译约 5~15 分钟，机器需可访问 github.com），其余依赖不受影响。bert 分词器预下载失败同样只 `[WARN]`（按提示配代理或 `HF_ENDPOINT=https://hf-mirror.com` 后重跑本脚本补齐）。**分词器与评测权重就绪后，评测阶段无需任何外网/代理。**

<details>
<summary>手动等价步骤（脚本不可用 / Windows）</summary>

```bash
# venv 用户先执行: python -m venv .venv && source .venv/bin/activate
# uv   用户先执行: uv venv --python 3.10 && source .venv/bin/activate，并把下面的 pip 换成 uv pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install --no-build-isolation detectron2@git+https://github.com/facebookresearch/detectron2.git   # 可选
```
</details>

**为什么 detectron2 不在 requirements.txt 里**：它无 PyPI 官方包（只能从 GitHub 源码编译），构建期要 `import torch`（必须 torch 先装好），且需 `--no-build-isolation` 绕开 pip 构建隔离 —— 无法随 `pip install -r` 可靠安装，VBench 官方在 requirements.txt 中也是注释掉的（第 27 行）。若 GitHub 不可达：在有外网、相同 torch/Python 版本的机器上执行 `pip wheel 'detectron2@git+https://github.com/facebookresearch/detectron2.git' -w wheels/`，把 `wheels/` 拷到本机安装即可。

**验收**：脚本末尾自动打印环境自检（torch / CUDA / detectron2 / 关键依赖逐项 `[OK]`/`[WARN]`）；手动验收：

```bash
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available())"   # 期望输出 True
```

### 2.1.3 预下载评测权重

评测权重与生成视频**无关**，评测机必须自己具备。16 个维度要用十几个第三方模型文件（DINO、CLIP、GRiT、RAFT、UMT、ViCLIP 等，合计数 GB），提前下到 `~/.cache/vbench/`：

```bash
python evaluate_videos.py --all --download_weights
```

```bash
# 网络受限（访问不了部分外网）的机器改用本地权重模式：
python evaluate_videos.py --all --download_weights --load_ckpt_from_local
# 注意：下载与之后的评测必须保持同一模式。用 vbench.env 的 LOAD_LOCAL=true 最省心，
# ./run.sh 会自动为评测附加该标志；下载则如上手动带上。
```

**验收**：输出 `Weight download complete`；`ls ~/.cache/vbench/` 出现 `amt_model`、`raft_model`、`grit_model` 等目录。

> 只测部分维度时把 `--all` 换成 `--dimensions ...`，只下载所选维度所需权重。

> bert 分词器（bert-base-uncased，scene 维度用）已由 `./setup_env.sh` 预下载到 HF 缓存；权重 + 分词器均就绪后，评测阶段无需任何外网/代理（`LOAD_LOCAL=true` 模式下完全离线）。

### 2.1.4 创建配置文件 vbench.env（推荐）

```bash
cp vbench.env.example vbench.env   # 1. 从模板创建真实配置
vim vbench.env                     # 2. 只需替换 GATEWAY_URL 等真实值
chmod +x run.sh                    # 3. 赋予执行权限（之后 ./run.sh 直接可用）
```

`vbench.env` 配置项说明：

| 配置项 | 必填 | 说明 |
|---|---|---|
| `GATEWAY_URL` | 是 | 网关地址。**`--skip_sample` 模式不会实际访问它**（本模式跳过 Gateway 检查），但字段必填，保留原值即可 |
| `MODEL` | 是 | 模型名，填被测模型名（如 `minimax-h3`） |
| `OUTPUT_DIR` | 是 | 视频所在根目录（如 `./sampled_videos/h3`），评测自动选其下**最新**时间戳目录 |
| `GPU_ID` | 否 | 多卡节点指定空闲卡（留空 = 默认 0 号卡） |
| `CONCURRENCY` | 否 | 本模式不采样，该值不生效（保留默认即可） |
| `DIMENSIONS` | 否 | 只评部分维度，空格分隔（留空 = 全部 16 个维度） |
| `LOAD_LOCAL` | 否 | `true` = 附加 `--load_ckpt_from_local`，须与 2.1.3 下载时的模式一致 |
| `API_TOKEN` | 否 | 预留。将来网关增加鉴权时填，当前脚本尚未使用 |

> **敏感信息管理**：真实配置 `vbench.env` 不入库（已加入 `.gitignore`），内网地址、未来的鉴权 token 等敏感值只存在于此文件；入库的模板 `vbench.env.example` 只含占位符。`run.sh` 每次运行会先打印实际执行的完整命令，便于核对参数。

## 2.2 确认目标视频目录

`--skip_sample` 自动使用 `--output_dir` 下**最新**的时间戳目录，跑之前务必确认"最新"就是全量目录：

```bash
ls -lt ./sampled_videos/h3/                                  # 最新时间戳排最上
find ./sampled_videos/h3/<时间戳> -name "*.mp4" | wc -l      # 数量核对（全量 6220）
```

> 若目录下还有更新的**冒烟/实验目录**（视频只有几十个、或为空），先把它们改名归档（如 `mv 20261119_172530 archive_20261119_172530`）或移出，避免被误选为"最新"。

## 2.3 评测前置体检

该模式自动跳过 Gateway 检查，只查 CUDA / 权重 / detectron2 / 视频数：

```bash
./run.sh --skip_sample --preflight
```

| 常见不通过项 | 处理 |
|---|---|
| 显存不足（被 serving 占用） | `nvidia-smi` 查看；停掉 serving，或 `GPU_ID=N` / `--gpu_id N` 换空闲卡 |
| 缺评测权重 | 回到 2.1.3 补下载 |
| detectron2 未安装 | 回到 2.1.2 补装（或接受 GRiT 4 维失败） |
| 视频数为 0 / 目录不对 | `OUTPUT_DIR` 指向正确根目录；确认最新时间戳目录（2.2） |

**验收**：`0 preflight check(s) FAILED`。

## 2.4 启动评测（建议 tmux）

```bash
nvidia-smi                               # 最后确认 GPU 空闲（8~16G 显存）
tmux new -s vbench_eval
./run.sh --skip_sample 2>&1 | tee eval_run_$(date +%Y%m%d_%H%M%S).log
# Ctrl+B 再按 D 脱离；回来: tmux attach -t vbench_eval
# 查看真实退出码（管道默认返回 tee 的退出码）：echo ${PIPESTATUS[0]}
```

16 个维度顺序评测，**每完成一个维度立即落盘** `final_scores.json`；中断后重跑同一命令，成功维度自动复用（标 `(reused)`），只补失败/未完成的维度。

## 2.5 中断与部分失败补跑

- **中途中断**：重跑 `./run.sh --skip_sample` 即可，成功维度自动复用
- **个别维度失败**（结果表标 `FAIL`）：先按 2.7 排查根因（缺包/权重/显存），修复后重跑 `./run.sh --skip_sample` —— 只补失败维度，其余复用
- **强制重评个别维度**：`--force` 使指定维度全部重评，其余维度的历史结果仍合并保留：

```bash
python evaluate_videos.py \
    --videos_path ./sampled_videos/h3/<时间戳> \
    --dimensions object_class multiple_objects \
    --output_path ./sampled_videos/h3/<时间戳>/evaluation_results \
    --force [--load_ckpt_from_local]
```

- **部分评测的分数口径**：未完成的维度不参与计分，日志会提示 `Partial evaluation (N/16 dimensions)`，此时 Quality / Semantic / Total 为暂定值；补齐 16 维后自动更新为最终值。

## 2.6 查看结果与对比

**结果位置**：`<output_dir>/<时间戳>/evaluation_results/final_scores.json`，结束时终端打印 16 维分数表 + Quality / Semantic / Total 汇总（口径与官方 `scripts/cal_final_score.py` 完全一致）。

多次评测对比：

```bash
python compare_runs.py \
    ./sampled_videos/h3/<时间戳1> \
    ./sampled_videos/h3/<时间戳2>
# 或: python compare_runs.py --base ./sampled_videos/h3
```

## 2.7 第二章 FAQ（故障对照）

| 现象 / 报错 | 原因 | 处理 |
|---|---|---|
| `torch.OutOfMemoryError` | GPU 被 serving 占用 | 停 serving 或 `--gpu_id` 换卡（见 2.3） |
| `SHA256 checksum does not match` | CLIP 权重下载损坏 | `rm -f ~/.cache/clip/ViT-L-14.pt`（或对应文件）后重跑，自动重下 |
| `ModuleNotFoundError: No module named 'detectron2'`，4 个 GRiT 维度秒失败 | venv 里没装 detectron2 | `./setup_env.sh` 补装（见 2.1.2），重跑只补这 4 维 |
| `Can't load tokenizer for 'bert-base-uncased'`（scene 维度） | huggingface.co 不可达，bert 分词器首次使用需联网下载 | 环境准备阶段解决（2.1.2）：`export HF_ENDPOINT=https://hf-mirror.com` 或配代理后重跑 `./setup_env.sh` 预下载；或从有外网机器拷 `~/.cache/huggingface/hub/models--bert-base-uncased/` 整目录到同路径 |
| Preflight 提示 Gateway 检查失败 | 误用了非 skip_sample 模式 | 确认命令带 `--skip_sample`（serving 已停时 Gateway 检查会失败，属预期） |
| 个别维度 `eval_failed` | 见该维度 stderr 输出 | 修复后重跑 `./run.sh --skip_sample`，只补失败维度（见 2.5） |
| 权重缺失告警 | 2.1.3 没做或没做完 | `python evaluate_videos.py --all --download_weights` 后重跑 |

---

# 附录

## 附录 A：命令与参数速查

### run.sh 常用命令

```bash
./run.sh                                                  # 按配置全量运行（生成 + 评测 + 出分）
./run.sh --preflight                                      # 环境体检
./run.sh --skip_sample                                    # 只评测最新一批已生成的视频
./run.sh --resume                                         # 中断后续跑（补缺失视频 + 复用成功维度）
./run.sh --dimensions subject_consistency --max_prompts 1 # 冒烟测试（临时参数覆盖配置）
```

> **覆盖规则**：配置文件管每次都一样的参数，命令行管本次临时参数；两者冲突时命令行优先。
> `run.sh` 已处理 `--all` 与 `--dimensions` 的优先级问题（命令行带维度时自动不附加 `--all`）；直接调 `python run_vbench_main.py` 时注意两者**同时出现则 `--all` 生效**。

### run_vbench_main.py 完整参数

```bash
python run_vbench_main.py \
    --gateway_url http://localhost:8000 \      # Video Gateway 地址
    --model minimax-h3 \                       # 模型名称
    --all \                                    # 全部 16 维度
    --output_dir ./sampled_videos/my_model \   # 基础目录（时间戳子目录会创建在此下）
    # --- 采样参数 ---
    --seconds 5 \                              # 视频时长
    --size 1344x768 \                          # 视频尺寸
    --fps 24 \                                 # 帧率
    --num_inference_steps 50 \                 # 推理步数
    --base_seed 0 \                            # 基础种子
    --concurrency 4 \                          # 并发数
    --poll_interval 10 \                       # 轮询间隔（秒）
    --poll_timeout 900 \                       # 单任务超时（秒）
    --max_prompts 0 \                          # 限制提示词数（烟雾测试）
    --generate_sound \                         # 生成音频（默认关闭）
    --max_fail_rate 0.05 \                     # 采样失败率阈值
    # --- 评测参数 ---
    --eval_output_path ./eval_results \        # 评测结果目录（默认 {run_dir}/evaluation_results）
    --load_ckpt_from_local \                   # 使用本地模型权重
    --skip_static_filter \                     # 跳过静态过滤
    --ngpus 1 \                                # GPU 数量
    --gpu_id 1 \                               # 指定空闲卡（等价 CUDA_VISIBLE_DEVICES）
    --force \                                  # 强制重评已有结果的维度
    --skip_integrity_check \                   # 跳过完整性校验
    # --- 流程控制 ---
    --skip_sample \                            # 跳过采样（评测已有视频）
    --skip_eval \                              # 跳过评测（只生成视频）
    --dry_run \                                # 预览不执行
    --preflight                                # 仅运行环境预检
```

### sample_videos.py（Step 1 手动分步执行）

```bash
python sample_videos.py \
    --gateway_url http://localhost:8000 \
    --model minimax-h3 \
    --all \
    --output_dir ./sampled_videos/my_model/20260923_153045
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--gateway_url` | (必填) | Video Gateway 地址 |
| `--model` | `minimax-h3` | 模型名称 |
| `--all` | - | 生成全部 16 个维度的视频 |
| `--dimensions` | - | 指定维度，与 `--all` 互斥 |
| `--output_dir` | (必填) | 视频输出目录 |
| `--seconds` | 5 | 视频时长（4-15 秒） |
| `--size` | `1344x768` | 视频尺寸 |
| `--num_inference_steps` | 50 | 推理步数 |
| `--concurrency` | 4 | 并发生成数 |
| `--base_seed` | 0 | 基础随机种子 |
| `--max_prompts` | 0 | 限制提示词数量（烟雾测试），0 = 不限制 |
| `--generate_sound` | 关 | 同时生成音频（VBench 不评音频，默认关闭以节省算力） |
| `--max_fail_rate` | 0.05 | 失败率超过此值时以错误码退出 |
| `--dry_run` | - | 仅预览计划 |

> 分步执行时需手动指定时间戳目录；推荐直接使用 `run_vbench_main.py` / `./run.sh`，自动创建时间戳目录并串联两步。

### evaluate_videos.py（Step 2 手动分步执行）

```bash
python evaluate_videos.py \
    --videos_path ./sampled_videos/my_model/20260923_153045 \
    --all \
    --output_path ./sampled_videos/my_model/20260923_153045/evaluation_results
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--videos_path` | (必填) | 视频目录（Step 1 的 output_dir） |
| `--all` | - | 评测全部 16 个维度 |
| `--dimensions` | - | 指定维度 |
| `--output_path` | `./evaluation_results` | 评测结果输出目录 |
| `--load_ckpt_from_local` | - | 使用本地下载的模型权重 |
| `--skip_static_filter` | - | 跳过 temporal_flickering 的静态过滤 |
| `--force` | - | 强制重评已有成功结果的维度（默认复用跳过） |
| `--skip_integrity_check` | - | 跳过评测前的视频完整性校验 |
| `--download_weights` | - | 预下载所选维度的评测权重后退出（不需视频） |
| `--ngpus` | 1 | GPU 数量 |
| `--keep_temp` | - | 保留临时目录 |

**评测流程**：
1. **完整性校验**：对照 Prompt 套件检查视频数量缺口（WARNING）；检测零字节/损坏视频并自动排除（避免评测崩溃）
2. **结果合并**：读取已有 `final_scores.json`，本次已成功的维度直接复用（`--force` 可强制重评）
3. 创建临时目录，通过硬链接只包含 `.mp4` 文件（解决 VBench `os.listdir` 取后缀的问题）
4. 对 `temporal_flickering` 维度，先运行 `static_filter.py` 过滤静态视频
5. 逐维度调用原始 `evaluate.py` 进行评测
6. **合并写出**：本次结果与历史成功结果合并后写入 `final_scores.json`（旧文件备份为 `.bak`），重评部分维度**不会丢失**其他维度的结果
7. 计算 Quality / Semantic / Total Score

## 附录 B：评测维度说明

VBench 共 16 个评测维度，分为两大类：

### Quality Score（技术质量，7 维，权重 4）

| 维度 | 说明 | 每提示词视频数 |
|------|------|:---:|
| `subject_consistency` | 主体一致性（DINO） | 5 |
| `background_consistency` | 背景一致性（CLIP） | 5 |
| `temporal_flickering` | 时序闪烁 | 25 |
| `motion_smoothness` | 运动平滑度（AMT） | 5 |
| `aesthetic_quality` | 美学质量（CLIP+LAION） | 5 |
| `imaging_quality` | 成像质量（MUSIQ） | 5 |
| `dynamic_degree` | 动态程度（RAFT，计分权重 0.5） | 5 |

### Semantic Score（语义遵循，9 维，权重 1）

| 维度 | 说明 | 每提示词视频数 |
|------|------|:---:|
| `object_class` | 物体类别（GRiT） | 5 |
| `multiple_objects` | 多物体（GRiT） | 5 |
| `human_action` | 人体动作（UMT） | 5 |
| `color` | 颜色（GRiT） | 5 |
| `spatial_relationship` | 空间关系（GRiT） | 5 |
| `scene` | 场景识别（Tag2Text，需 bert 分词器） | 5 |
| `appearance_style` | 外观风格（CLIP） | 5 |
| `temporal_style` | 时序风格（ViCLIP） | 5 |
| `overall_consistency` | 整体一致性（ViCLIP） | 5 |

### 总分计算

```
Total Score = (Quality Score * 4 + Semantic Score * 1) / 5
```

每个维度分数经过归一化：`(score - min) / (max - min)`，归一化参数见 `scripts/constant.py`；与官方 `scripts/cal_final_score.py` 完全一致（不做 [0,1] 截断）。评测失败的维度不参与计分，仅在结果表中标记 FAIL。

## 附录 C：文件结构

```
VBench-test/
├── sample_videos.py              # [新增] 采样桥接脚本
├── evaluate_videos.py            # [新增] 评测脚本
├── run_vbench_main.py            # [新增] 主入口
├── compare_runs.py               # [新增] 多次运行分数对比
├── setup_env.sh                  # [新增] 一键环境安装
├── run.sh                        # [新增] 配置化运行包装
├── vbench.env.example            # [新增] 配置模板（真实 vbench.env 不入库）
├── README_LOCAL.md               # [新增] 本文档
│
├── evaluate.py                   # [原始] VBench 评测入口
├── static_filter.py              # [原始] 静态视频过滤
├── vbench/                       # [原始] VBench 核心库
├── prompts/                      # [原始] Prompt 套件
│
└── sampled_videos/my_model/      # --output_dir 基础目录
    ├── 20260923_153045/          # 第 1 次运行（时间戳子目录）
    │   ├── a person swimming in ocean-0.mp4
    │   ├── a person swimming in ocean-1.mp4
    │   ├── ...
    │   ├── _sampling_log.json     # 采样日志
    │   └── evaluation_results/   # 评测结果
    │       ├── subject_consistency/
    │       │   └── results_*_eval_results.json
    │       ├── color/
    │       │   └── results_*_eval_results.json
    │       ├── static_filter_results/  # temporal_flickering 过滤结果
    │       │   └── filtered_videos/
    │       └── final_scores.json     # 最终分数汇总
    │
    └── 20260924_091030/          # 第 2 次运行（互不覆盖）
        ├── a person swimming in ocean-0.mp4
        ├── ...
        └── evaluation_results/
            └── final_scores.json
```

> 每次运行自动创建 `YYYYMMDD_HHMMSS` 时间戳子目录（同一秒内启动两次自动追加 `_N` 后缀），多次测试数据互不覆盖。使用 `--skip_sample` 时自动评测最新目录。

## 附录 D：通用 FAQ

**Q: 重新评测会覆盖已有结果吗？**
不会。`evaluate_videos.py` 采用**合并写入**：本次请求的维度中已有成功结果的 → 自动复用跳过（`--force` 强制重评）；本次未请求的维度 → 保留历史结果合并进新的 `final_scores.json`；覆盖前旧文件自动备份为 `final_scores.json.bak`。

**Q: 某些维度评测失败，结果里如何标记？**
失败的维度不参与计分，`final_scores.json` 中 `details` 字段的 `status` 标记为 `eval_failed`。常见原因：模型权重未下载（用 `--load_ckpt_from_local` 或手动下载）、detectron2 未安装（`./setup_env.sh` 补装）、GPU 显存不足（`--gpu_id` 换卡）。

**Q: 评测需要多长时间？**
采样取决于模型推理速度和并发数（6220 个视频数小时~数天）；评测取决于 GPU 和维度，单维度通常 1~25 分钟，全部 16 维度约 30~60 分钟（空卡）。

**Q: 视频文件名中的特殊字符会出问题吗？**
VBench Prompt 套件已检查过，不含 Windows 非法字符（`< > : " \ | ? *`）。文件名格式为 `{prompt}-{index}.mp4`，与 VBench `vbench_standard` 模式完全匹配。

**Q: 为什么评测时要创建临时目录？**
VBench 的 `build_full_info_json` 方法通过 `os.listdir(videos_path)[0]` 获取文件后缀。如果目录中有非 `.mp4` 文件（如 `_sampling_log.json`）排在前面，后缀会错误地变为 `.json`，导致找不到视频。`evaluate_videos.py` 创建只含 `.mp4` 硬链接的临时目录来规避此问题，不修改原始代码。

**Q: 如何只重新评测失败的维度？**
见第二章 2.5 —— `--force` 加 `--dimensions`，或不加 `--force` 直接重跑（成功维度自动复用）。
