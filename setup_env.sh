#!/usr/bin/env bash
# ============================================================
# VBench 一键环境安装脚本
#
# 用法:
#   ./setup_env.sh                     默认: 装有 uv 时优先用 uv，否则回退标准 venv+pip
#   ./setup_env.sh --use-pip           强制使用标准 venv + pip（不用 uv）
#   ./setup_env.sh --skip-detectron2   跳过 detectron2（不测 GRiT 4 维时）
#   ./setup_env.sh --venv <目录>       指定虚拟环境目录（默认 .venv）
#   ./setup_env.sh -h                  帮助
#
# 说明:
#   - 幂等，可重复运行：已有 venv 直接复用；torch / detectron2 已装则跳过。
#   - 优先使用 uv：安装更快，且 uv 创建/管理的 venv 与 uv pip 完全一致；
#     机器未装 uv 时自动回退标准 venv + pip（pip 缺失时用 ensurepip 引导）。
#   - detectron2 无法并入 requirements.txt（PyPI 无官方包、构建期依赖
#     torch、需 --no-build-isolation 绕开 pip 构建隔离），因此由本脚本
#     统一安装，避免部署时漏装导致 object_class / multiple_objects /
#     color / spatial_relationship 四个维度失败。
#   - 预下载 bert-base-uncased 分词器（scene 维度运行时依赖）：环境准备
#     阶段拉到本地缓存后，评测阶段无需任何外网/代理。
#   - 需在仓库根目录运行（依赖 requirements.txt）。
# ============================================================
set -euo pipefail

usage() {
    cat <<'EOF'
用法: ./setup_env.sh [选项]

  --use-pip           强制使用标准 venv + pip（默认: 有 uv 用 uv）
  --skip-detectron2   跳过 detectron2 安装（不测 GRiT 4 维时）
  --venv <目录>       虚拟环境目录（默认 .venv）
  -h, --help          显示本帮助
EOF
    exit "${1:-0}"
}

VENV_DIR="${VENV_DIR:-.venv}"
FORCE_PIP=false
SKIP_DETECTRON2=false
while [ $# -gt 0 ]; do
    case "$1" in
        --use-pip) FORCE_PIP=true; shift ;;
        --skip-detectron2) SKIP_DETECTRON2=true; shift ;;
        --venv) VENV_DIR="${2:?--venv 需要一个目录参数}"; shift 2 ;;
        -h|--help) usage 0 ;;
        *) echo "ERROR: 未知参数: $1" >&2; usage 1 ;;
    esac
done

REQ_FILE="requirements.txt"
[ -f "$REQ_FILE" ] || { echo "ERROR: 找不到 $REQ_FILE — 请在仓库根目录运行本脚本" >&2; exit 1; }

PYTHON_BIN="${PYTHON_BIN:-python3}"
# 用实际执行探测而非 command -v（Windows 存在无法运行的 python3.exe 商店桩）
if ! "$PYTHON_BIN" -c 'import sys' >/dev/null 2>&1; then
    PYTHON_BIN=python
fi
if ! "$PYTHON_BIN" -c 'import sys' >/dev/null 2>&1; then
    { echo "ERROR: 未找到可用的 python3 / python，请先安装 Python >= 3.8（推荐 3.10）" >&2; exit 1; }
fi

if ! "$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then
    echo "ERROR: 需要 Python >= 3.8（推荐 3.10），当前: $("$PYTHON_BIN" --version 2>&1)" >&2
    exit 1
fi

# uv 检测：默认有 uv 用 uv；--use-pip 强制经典模式
USE_UV=false
if [ "$FORCE_PIP" = false ] && command -v uv >/dev/null 2>&1; then
    USE_UV=true
fi

echo "============================================================"
echo " VBench 环境安装"
echo "============================================================"
echo "  Python:    $("$PYTHON_BIN" --version 2>&1)"
echo "  Venv:      $VENV_DIR"
if [ "$USE_UV" = true ]; then
    echo "  Installer: uv ($(uv --version 2>/dev/null || echo uv))"
else
    echo "  Installer: venv + pip$( [ "$FORCE_PIP" = true ] && echo '（--use-pip 强制）' || echo '' )"
fi
echo

# ---- 1. 虚拟环境 ----
if [ -x "$VENV_DIR/bin/python" ]; then
    VENV_PY="$VENV_DIR/bin/python"
    echo "[SKIP] 虚拟环境已存在: $VENV_DIR"
elif [ -x "$VENV_DIR/Scripts/python.exe" ]; then
    VENV_PY="$VENV_DIR/Scripts/python.exe"
    echo "[SKIP] 虚拟环境已存在: $VENV_DIR"
else
    echo "[1/6] 创建虚拟环境: $VENV_DIR"
    if [ "$USE_UV" = true ]; then
        uv venv --python "$PYTHON_BIN" "$VENV_DIR"
    else
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
    if [ -x "$VENV_DIR/bin/python" ]; then
        VENV_PY="$VENV_DIR/bin/python"
    else
        VENV_PY="$VENV_DIR/Scripts/python.exe"
    fi
fi

# 安装器统一封装：uv 模式用 uv pip（指定解释器），经典模式用 python -m pip
pip_install() {
    if [ "$USE_UV" = true ]; then
        uv pip install --python "$VENV_PY" "$@"
    else
        "$VENV_PY" -m pip install "$@"
    fi
}

# ---- 1b. 经典模式专用：venv 缺 pip 时用 ensurepip 引导（uv 创建的 venv 默认不装 pip）----
if [ "$USE_UV" = false ] && ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
    echo "[FIX] 虚拟环境中没有 pip（uv 创建的 venv 默认不装），正在用 ensurepip 引导..."
    if ! "$VENV_PY" -m ensurepip --upgrade >/dev/null 2>&1; then
        echo "ERROR: ensurepip 引导失败。可选方案:" >&2
        echo "  a) 机器上有 uv: 重跑本脚本（默认自动用 uv，无需 pip）" >&2
        echo "  b) 重建带 pip 的标准 venv: rm -rf $VENV_DIR && python3 -m venv $VENV_DIR 后重跑本脚本" >&2
        echo "     （重建会清空 venv 内已装依赖，需重下 torch 等；视频数据不受影响）" >&2
        exit 1
    fi
fi

# ---- 2. 构建工具链（detectron2 的 --no-build-isolation 需要它们在环境内）----
if [ "$USE_UV" = true ]; then
    echo "[2/6] 安装构建工具链（uv 模式: setuptools / wheel / pip）"
    pip_install setuptools wheel pip
else
    echo "[2/6] 升级 pip / setuptools / wheel"
    pip_install --upgrade pip setuptools wheel
fi

# ---- 3. torch（cu118，必须先于 requirements.txt 单独安装）----
if "$VENV_PY" -c 'import torch' >/dev/null 2>&1; then
    echo "[SKIP] torch 已安装: $("$VENV_PY" -c 'import torch; print(torch.__version__)')"
else
    echo "[3/6] 安装 GPU 版 torch / torchvision (cu118)..."
    pip_install torch torchvision \
        --index-url https://download.pytorch.org/whl/cu118
fi

# ---- 4. requirements.txt ----
echo "[4/6] 安装 requirements.txt..."
pip_install -r "$REQ_FILE"

# ---- 5. detectron2（可选，失败不中断）----
if [ "$SKIP_DETECTRON2" = true ]; then
    echo "[SKIP] 跳过 detectron2（--skip-detectron2）"
elif "$VENV_PY" -c 'import detectron2' >/dev/null 2>&1; then
    echo "[SKIP] detectron2 已安装"
else
    echo "[5/6] 安装 detectron2（GitHub 源码编译，约 5~15 分钟，需可访问 github.com）..."
    if ! pip_install --no-build-isolation \
        'detectron2@git+https://github.com/facebookresearch/detectron2.git'; then
        echo "[WARN] detectron2 安装失败 — 常见原因: github.com 不可达、缺少编译器 / CUDA toolkit" >&2
        echo "       不影响其余 12 个维度。需要 GRiT 4 维（object_class / multiple_objects /" >&2
        echo "       color / spatial_relationship）时，可稍后重跑本脚本自动补装；或在有外网、" >&2
        echo "       相同 torch/Python 版本的机器上执行:" >&2
        echo "         pip wheel 'detectron2@git+https://github.com/facebookresearch/detectron2.git' -w wheels/" >&2
        echo "       再把 wheels/ 拷贝到本机安装。详见 README_LOCAL.md 前置条件 3。" >&2
    fi
fi

# ---- 6. bert-base-uncased 分词器（scene 维度运行时依赖；预下载后评测无需外网）----
echo "[6/6] 检查 / 预下载 bert-base-uncased 分词器（scene 维度需要）..."
if "$VENV_PY" - <<'PYEOF' >/dev/null 2>&1
from transformers import BertTokenizer
BertTokenizer.from_pretrained('bert-base-uncased')
PYEOF
then
    echo "  [OK]   bert-base-uncased 分词器已就绪（scene 可离线评测）"
else
    echo "  [WARN] bert-base-uncased 分词器不可用 — scene 维度评测时将需要外网（huggingface.co）" >&2
    echo "         环境准备阶段任选其一解决（处理后重跑本脚本自动补齐，幂等）:" >&2
    echo "         a) 配置代理: export http_proxy=http://<addr>:<port> https_proxy=http://<addr>:<port>" >&2
    echo "         b) HF 镜像: export HF_ENDPOINT=https://hf-mirror.com" >&2
    echo "         c) 从有外网机器拷贝 ~/.cache/huggingface/hub/models--bert-base-uncased/ 整目录到本机同路径" >&2
fi

# ---- 环境自检 ----
echo
echo "============================================================"
echo " 环境自检"
echo "============================================================"
"$VENV_PY" - <<'PYEOF'
import importlib

def ok(msg):
    print(f"  [OK]   {msg}")

def warn(msg):
    print(f"  [WARN] {msg}")

try:
    import torch
    ok(f"torch {torch.__version__}")
    if torch.cuda.is_available():
        ok(f"CUDA 可用（{torch.cuda.device_count()} 卡，{torch.cuda.get_device_name(0)}）")
    else:
        warn("CUDA 不可用 — VBench 评测必须有 CUDA GPU")
except Exception as e:
    warn(f"torch 导入失败: {e}")

try:
    import torchvision
    ok(f"torchvision {torchvision.__version__}")
except Exception as e:
    warn(f"torchvision 导入失败: {e}")

for mod in ("cv2", "transformers", "pyiqa", "clip", "decord", "PIL", "numpy"):
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "")
        line = f"{mod} {ver}" if ver else mod
        if mod == "numpy" and ver and int(ver.split(".")[0]) >= 2:
            warn(f"{line} — requirements.txt pin 为 numpy<2.0.0，版本异常")
        else:
            ok(line)
    except Exception as e:
        warn(f"{mod} 导入失败: {e}")

try:
    import detectron2
    ok(f"detectron2 {detectron2.__version__}")
except Exception:
    warn("detectron2 未安装 — GRiT 4 维（object_class/multiple_objects/color/spatial_relationship）会失败")

try:
    from transformers import BertTokenizer
    BertTokenizer.from_pretrained('bert-base-uncased')
    ok("bert-base-uncased 分词器已缓存（scene 可离线评测）")
except Exception:
    warn("bert-base-uncased 分词器未缓存 — scene 评测时需外网（解决方法见 setup_env.sh 第 6 步提示）")
PYEOF

echo
echo "============================================================"
echo " 完成。后续步骤:"
echo "   1) source $VENV_DIR/bin/activate    （Windows: $VENV_DIR\\Scripts\\activate）"
echo "   2) python evaluate_videos.py --all --download_weights   # 预下载权重（README 第 3 步）"
echo "   3) ./run.sh --preflight                                 # 环境体检（README 第 4 步）"
echo "（评测权重 + bert 分词器均就绪后，评测阶段无需任何外网/代理）"
echo "============================================================"
