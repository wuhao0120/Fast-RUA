#!/usr/bin/env bash
# Sequential, resumable environment installer for Fast-RUA shared work directory:
#   1) work/envs/robolab + work/robolab_runtime (Isaac Sim 5.1 + Isaac Lab 2.3.2 + assets)
#   2) work/envs/sam3    (Python 3.11.17 + PyTorch 2.7 cu128 + harness requirements + SAM3)
#   3) work/envs/server  (vLLM 0.28.0 + Transformers 5.10.4 + FlashInfer + Fast-RUA editable)
#
# All caches, temp dirs, wheels, and venvs stay strictly inside WORK_DIR.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work}"
CONCURRENCY="${UV_CONCURRENT_DOWNLOADS:-2}"
TARGETS="all"

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_envs.sh [OPTIONS]
  --work-dir DIR        Shared Fast-RUA work directory (default: <repo>/work)
  --targets CSV         Comma-separated subset of: robolab,sam3,server or "all" (default: all)
  --concurrency N       uv concurrent downloads (default: 2, gentle on SSH)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --targets) TARGETS="$2"; shift 2 ;;
        --concurrency) CONCURRENCY="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
    esac
done

want() {
    [[ "$TARGETS" == "all" || ",$TARGETS," == *",$1,"* ]]
}

mkdir -p "$WORK_DIR"/{bin,cache/tmp,cache/uv,cache/pip,envs,wheels,logs}
export WORK_DIR
export TMPDIR="$WORK_DIR/cache/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export UV_PYTHON_INSTALL_DIR="$WORK_DIR/envs/uv-python"
export UV_CACHE_DIR="$WORK_DIR/cache/uv"
export PIP_CACHE_DIR="$WORK_DIR/cache/pip"
export UV_CONCURRENT_DOWNLOADS="$CONCURRENCY"
export UV_HTTP_TIMEOUT=300
export UV_LOCK_TIMEOUT=3600
export PATH="$WORK_DIR/bin:$PATH"

cd "$REPO_ROOT"

if want robolab; then
    echo "============================================================"
    echo "[1/3] Installing RoboLab + Isaac Sim 5.1 (concurrency=$CONCURRENCY)"
    echo "============================================================"
    bash scripts/install.sh robolab
    "$WORK_DIR/envs/robolab/bin/python" -c "import robolab; print('[OK] robolab import succeeded')"
fi

if want sam3; then
    echo "============================================================"
    echo "[2/3] Installing SAM3 + Policy Harness env (work/envs/sam3)"
    echo "============================================================"
    SAM3_ENV="$WORK_DIR/envs/sam3"
    "$WORK_DIR/bin/uv" venv --clear --python 3.11.17 "$SAM3_ENV"
    "$WORK_DIR/bin/uv" pip install --python "$SAM3_ENV/bin/python" \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.7.0 torchvision==0.22.0
    "$WORK_DIR/bin/uv" pip install --python "$SAM3_ENV/bin/python" \
        -r harness/requirements.txt timm einops iopath ftfy==6.1.1 regex pycocotools scipy hydra-core omegaconf psutil
    "$WORK_DIR/bin/uv" pip install --python "$SAM3_ENV/bin/python" \
        --no-build-isolation --no-deps "git+https://github.com/facebookresearch/sam3.git"
    "$SAM3_ENV/bin/python" -c "import torch, torchvision, cv2, httpx, yaml, sam3; print('[OK] sam3 env:', torch.__version__)"
fi

if want server; then
    echo "============================================================"
    echo "[3/3] Installing vLLM server env (work/envs/server)"
    echo "============================================================"
    if ! bash scripts/install.sh server; then
        echo "[retry] install.sh server hit a transient wheel issue; pre-fetching flashinfer_cubin with curl resume..."
        rm -rf "$WORK_DIR/cache/uv/wheels-v6"/*flashinfer* "$WORK_DIR/cache/uv/archive-v0"/*flashinfer* 2>/dev/null || true
        WHL="$WORK_DIR/wheels/flashinfer_cubin-0.6.16.post3-py3-none-any.whl"
        curl -fSL -C - --retry 5 --retry-delay 3 -o "$WHL" \
            "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.6.16.post3/flashinfer_cubin-0.6.16.post3-py3-none-any.whl"
        echo "c79fba990aee2a7c7ef64208bb65900e45fe23c3a223f3dfc21eef225f43cba2  $WHL" | sha256sum --check
        # shellcheck source=install/common.sh
        source "$REPO_ROOT/scripts/install/common.sh"
        SERVER_ENV="$ENVS/server"
        PYTHON="$SERVER_ENV/bin/python"
        create_environment "$SERVER_ENV" "$SERVER_PYTHON_VERSION"
        uv pip install --python "$PYTHON" --constraint "$INSTALL_DIR/verl/constraints.txt" \
            --override "$INSTALL_DIR/verl/overrides.txt" --torch-backend="$CUDA_TAG" \
            --find-links "$WORK_DIR/wheels" \
            -r "$ROOT/pyproject.toml" --extra server
        CUDA_TOOLKIT=$("$PYTHON" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/nvidia/cu13
        link_cuda_toolkit "$CUDA_TOOLKIT"
        uv pip install --python "$PYTHON" --no-deps -e "$ROOT"
    fi
    "$WORK_DIR/envs/server/bin/python" -c "import vllm, transformers, fast_rua; print('[OK] server env:', vllm.__version__, transformers.__version__)"
fi

echo "============================================================"
echo "[ALL DONE] Requested environments installed in $WORK_DIR/envs"
echo "============================================================"
