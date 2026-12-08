#!/usr/bin/env bash
# Single-node PRO 6000 (2/4/8-GPU) RoboLab-120 evaluation launcher for Fast-RUA.
# Launches local SAM3 service(s), local vLLM server, local_gateway.py, and per-GPU
# RoboLab worker loops with strict cache/tmp isolation under the project directory,
# then generates a structured failure report via scripts/summarize_robolab_results.py.
#
# Usage example (4-GPU sanity check):
#   bash scripts/run_robolab_eval_job.sh \
#     --mode sanity \
#     --model-path /project/.../Fast-RUA/checkpoints/Fast-RUA-27B-RL \
#     --sam3-ckpt /project/.../Fast-RUA/checkpoints/sam3.pt \
#     --vllm-gpus 0,1 --sam3-gpus 2 --sim-gpus 3 \
#     --out-dir /project/.../Fast-RUA/runs/robolab_sanity
set -euo pipefail

IDEA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
REPO_ROOT="$(cd "$IDEA_DIR/.." && pwd -P)"

# ---- CLI defaults (all overridable; no hardcoded machine-specific paths) ----
MODE="sanity"
MODEL_PATH=""
SAM3_CKPT=""
WORK_DIR="${WORK_DIR:-$REPO_ROOT/work}"
OUT_DIR=""
TASKS_JSON="$REPO_ROOT/src/fast_rua/envs/rua_harness/configs/robolab_val.json"
TASKS_FILE=""
TASKS_CSV=""
SEEDS=""
PILOT_COUNT=20

VLLM_GPUS="0,1"
SAM3_GPUS="2"
SIM_GPUS="3"

VLLM_PORT=18080
GATEWAY_PORT=48710
SAM3_BASE_PORT=18300

SERVED_NAME="fast-rua-qwen27b"
TEMPERATURE="0.0"
TOP_P="1.0"
MAX_MODEL_LEN=65536
MAX_NUM_SEQS=48
GPU_MEM_UTIL="0.85"
ENABLE_THINKING="false"
RETRIES=2
SKIP_COMPLETED="true"
SAVE_VIDEO="all"
VIDEO_FPS="2.0"
DRY_RUN="false"

VLLM_PYTHON=""
POLICY_PYTHON=""
SAM3_PYTHON=""
ROBOLAB_PYTHON=""
SIM_RUNTIME_DIR=""

usage() {
    cat <<'EOF'
Usage: bash scripts/run_robolab_eval_job.sh [OPTIONS]

Required (unless --dry-run):
  --model-path DIR          Local HuggingFace checkpoint dir (e.g. Fast-RUA-27B-RL)
  --sam3-ckpt FILE          Local SAM3 checkpoint file (sam3.pt)

Mode & Task Selection:
  --mode MODE               sanity (1 task) | pilot (20 tasks) | full (120 tasks) | custom (default: sanity)
  --seeds CSV               Comma-separated seeds (default: "0" for sanity/pilot, "0,1" for full)
  --pilot-count N           Number of evenly spaced tasks in pilot mode (default: 20)
  --tasks CSV               Comma-separated task names (used with --mode custom)
  --tasks-file FILE         Text file with one task name per line (used with --mode custom)
  --tasks-json FILE         Path to robolab_val.json (default: repo config)

GPU Topology (single-node PRO 6000):
  --vllm-gpus CSV           GPU indices for vLLM (default: 0,1; TP_SIZE = count)
  --sam3-gpus CSV           GPU indices for SAM3 services (default: 2; e.g. 2,3 for 8-GPU)
  --sim-gpus CSV            GPU indices for RoboLab workers, 1 worker/GPU (default: 3; e.g. 3,4,5,6,7)

Paths & Python Environments:
  --work-dir DIR            Shared Fast-RUA work dir from scripts/install.sh (default: <repo>/work)
  --sim-runtime-dir DIR     RoboLab runtime dir (default: <work-dir>/robolab_runtime)
  --out-dir DIR             Output directory for logs, episodes, and summary
  --vllm-python BIN         Python with vLLM (default: <work-dir>/envs/server/bin/python or python3)
  --policy-python BIN       Python for rua_harness + gateway (default: <vllm-python>)
  --sam3-python BIN         Python with torch + sam3 (default: <policy-python>)
  --robolab-python BIN      RoboLab Isaac Sim 5.1 Python (default: <work-dir>/envs/robolab/bin/python)

Serving & Execution Options:
  --served-name NAME        Served model name (default: fast-rua-qwen27b)
  --temperature FLOAT       Sampling temperature (default: 0.0)
  --top-p FLOAT             Sampling top-p (default: 1.0)
  --max-model-len INT       vLLM max_model_len (default: 65536)
  --max-num-seqs INT        vLLM max_num_seqs (default: 48)
  --gpu-mem-util FLOAT      vLLM gpu_memory_utilization (default: 0.85)
  --enable-thinking BOOL    true|false (default: false)
  --vllm-port INT           vLLM port (default: 18080)
  --gateway-port INT        local_gateway.py port (default: 48710)
  --sam3-base-port INT      Starting port for SAM3 service(s) (default: 18300)
  --retries INT             Infra-failure retries per episode (default: 2)
  --no-skip-completed       Re-run episodes even if valid result.json already exists
  --dry-run                 Validate arguments, generate plan/env files, and exit without starting GPUs
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        --sam3-ckpt) SAM3_CKPT="$2"; shift 2 ;;
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --sim-runtime-dir) SIM_RUNTIME_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --tasks-json) TASKS_JSON="$2"; shift 2 ;;
        --tasks-file) TASKS_FILE="$2"; shift 2 ;;
        --tasks) TASKS_CSV="$2"; shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --pilot-count) PILOT_COUNT="$2"; shift 2 ;;
        --vllm-gpus) VLLM_GPUS="$2"; shift 2 ;;
        --sam3-gpus) SAM3_GPUS="$2"; shift 2 ;;
        --sim-gpus) SIM_GPUS="$2"; shift 2 ;;
        --vllm-port) VLLM_PORT="$2"; shift 2 ;;
        --gateway-port) GATEWAY_PORT="$2"; shift 2 ;;
        --sam3-base-port) SAM3_BASE_PORT="$2"; shift 2 ;;
        --served-name) SERVED_NAME="$2"; shift 2 ;;
        --temperature) TEMPERATURE="$2"; shift 2 ;;
        --top-p) TOP_P="$2"; shift 2 ;;
        --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
        --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
        --gpu-mem-util) GPU_MEM_UTIL="$2"; shift 2 ;;
        --enable-thinking) ENABLE_THINKING="$2"; shift 2 ;;
        --retries) RETRIES="$2"; shift 2 ;;
        --save-video) SAVE_VIDEO="$2"; shift 2 ;;
        --video-fps) VIDEO_FPS="$2"; shift 2 ;;
        --no-skip-completed) SKIP_COMPLETED="false"; shift ;;
        --vllm-python) VLLM_PYTHON="$2"; shift 2 ;;
        --policy-python) POLICY_PYTHON="$2"; shift 2 ;;
        --sam3-python) SAM3_PYTHON="$2"; shift 2 ;;
        --robolab-python) ROBOLAB_PYTHON="$2"; shift 2 ;;
        --dry-run) DRY_RUN="true"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

case "$MODE" in
    sanity|pilot|full|custom) ;;
    *) echo "Invalid --mode: $MODE (expected sanity|pilot|full|custom)" >&2; exit 2 ;;
esac

if [[ -z "$SEEDS" ]]; then
    if [[ "$MODE" == "full" ]]; then
        SEEDS="0,1"
    else
        SEEDS="0"
    fi
fi

if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="$IDEA_DIR/runs/robolab_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)"
fi
SIM_RUNTIME_DIR="${SIM_RUNTIME_DIR:-$WORK_DIR/robolab_runtime}"

# Resolve Python binaries
if [[ -z "$VLLM_PYTHON" ]]; then
    if [[ -x "$WORK_DIR/envs/server/bin/python" ]]; then
        VLLM_PYTHON="$WORK_DIR/envs/server/bin/python"
    else
        VLLM_PYTHON="$(command -v python3)"
    fi
fi
if [[ -z "$SAM3_PYTHON" ]]; then
    if [[ -x "$WORK_DIR/envs/sam3/bin/python" ]]; then
        SAM3_PYTHON="$WORK_DIR/envs/sam3/bin/python"
    else
        SAM3_PYTHON="$VLLM_PYTHON"
    fi
fi
POLICY_PYTHON="${POLICY_PYTHON:-$SAM3_PYTHON}"
ROBOLAB_PYTHON="${ROBOLAB_PYTHON:-$WORK_DIR/envs/robolab/bin/python}"

# Parse GPU CSV lists
IFS=',' read -r -a VLLM_GPU_ARR <<< "$VLLM_GPUS"
IFS=',' read -r -a SAM3_GPU_ARR <<< "$SAM3_GPUS"
IFS=',' read -r -a SIM_GPU_ARR <<< "$SIM_GPUS"
TP_SIZE="${#VLLM_GPU_ARR[@]}"

if (( TP_SIZE < 1 || ${#SAM3_GPU_ARR[@]} < 1 || ${#SIM_GPU_ARR[@]} < 1 )); then
    echo "GPU lists (--vllm-gpus, --sam3-gpus, --sim-gpus) must be non-empty" >&2
    exit 2
fi

# ---- Storage isolation: keep ALL caches & temp files inside project storage ----
CACHE_ROOT="$WORK_DIR/cache"
RUNTIME_DIR="$OUT_DIR/_runtime"
LOG_DIR="$OUT_DIR/logs"
EPISODES_DIR="$OUT_DIR/episodes"
ENV_DIR="$RUNTIME_DIR/env"
GATEWAY_RECORDS_DIR="$OUT_DIR/gateway_records"

mkdir -p "$CACHE_ROOT"/{tmp,hf,modelscope,uv,pip,xdg,torch,vllm} \
         "$RUNTIME_DIR" "$LOG_DIR" "$EPISODES_DIR" "$ENV_DIR" "$GATEWAY_RECORDS_DIR"

export TMPDIR="$CACHE_ROOT/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export HF_HOME="$CACHE_ROOT/hf"
export MODELSCOPE_CACHE="$CACHE_ROOT/modelscope"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TORCH_HOME="$CACHE_ROOT/torch"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_KIT_ALLOW_ROOT=1
export PRIVACY_CONSENT=N
export PYTHONNOUSERSITE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy || true

# ---- Build task queue (<task> <seed> per line) ----
QUEUE_FILE="$RUNTIME_DIR/episodes.queue"
"$POLICY_PYTHON" - "$MODE" "$TASKS_JSON" "$TASKS_FILE" "$TASKS_CSV" "$SEEDS" "$PILOT_COUNT" "$QUEUE_FILE" <<'PY'
import json, sys
from pathlib import Path

mode, tasks_json, tasks_file, tasks_csv, seeds_csv, pilot_n, out_path = sys.argv[1:]
pilot_n = int(pilot_n)
seeds = [s.strip() for s in seeds_csv.split(",") if s.strip()]
all_tasks = json.loads(Path(tasks_json).read_text())["env"]["task"]

if mode == "sanity":
    tasks = ["BananaInBowlTask"]
elif mode == "pilot":
    if pilot_n >= len(all_tasks):
        tasks = all_tasks
    else:
        step = len(all_tasks) / pilot_n
        tasks = [all_tasks[int(i * step)] for i in range(pilot_n)]
elif mode == "full":
    tasks = all_tasks
elif mode == "custom":
    if tasks_csv:
        tasks = [t.strip() for t in tasks_csv.split(",") if t.strip()]
    elif tasks_file:
        tasks = [l.strip() for l in Path(tasks_file).read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    else:
        raise SystemExit("--mode custom requires --tasks or --tasks-file")
else:
    raise SystemExit(f"Unsupported mode: {mode}")

lines = [f"{t} {s}" for s in seeds for t in tasks]
Path(out_path).write_text("\n".join(lines) + "\n")
print(f"[queue] mode={mode}, tasks={len(tasks)}, seeds={seeds}, total_episodes={len(lines)}")
PY

# ---- Generate per-sim-GPU RoboLab env files (solves ROBOLAB_RENDER_GPU + OMNI_CONFIG_PATH) ----
for g in "${SIM_GPU_ARR[@]}"; do
    cat > "$ENV_DIR/robolab_gpu${g}.env" <<EOF
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${g}
export ROBOLAB_RENDER_GPU=${g}
export ROBOLAB_FAST_RUA_ROOT=${REPO_ROOT}
export OMNI_CONFIG_PATH=${SIM_RUNTIME_DIR}/omni_config
export LD_LIBRARY_PATH=${SIM_RUNTIME_DIR}/host/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_KIT_ALLOW_ROOT=1
export PRIVACY_CONSENT=N
export TMPDIR=${TMPDIR}
export XDG_CACHE_HOME=${XDG_CACHE_HOME}
EOF
done

# ---- Print resolved plan ----
cat <<EOF
============================================================
Fast-RUA RoboLab-120 Evaluation Job Plan
  Mode            : $MODE (seeds=$SEEDS)
  Model Path      : ${MODEL_PATH:-<unset>}
  SAM3 Checkpoint : ${SAM3_CKPT:-<unset>}
  vLLM GPUs       : $VLLM_GPUS (TP_SIZE=$TP_SIZE, port=$VLLM_PORT)
  SAM3 GPUs       : $SAM3_GPUS (ports starting at $SAM3_BASE_PORT)
  Sim GPUs        : $SIM_GPUS (${#SIM_GPU_ARR[@]} concurrent worker(s))
  Work Dir        : $WORK_DIR
  Sim Runtime Dir : $SIM_RUNTIME_DIR
  Output Dir      : $OUT_DIR
  vLLM Python     : $VLLM_PYTHON
  Policy Python   : $POLICY_PYTHON
  SAM3 Python     : $SAM3_PYTHON
  RoboLab Python  : $ROBOLAB_PYTHON
============================================================
EOF

if [[ "$DRY_RUN" == "true" ]]; then
    echo "[dry-run] Queue preview (first 10 lines of $QUEUE_FILE):"
    head -n 10 "$QUEUE_FILE"
    echo "[dry-run] Generated env file preview ($ENV_DIR/robolab_gpu${SIM_GPU_ARR[0]}.env):"
    cat "$ENV_DIR/robolab_gpu${SIM_GPU_ARR[0]}.env"
    echo "[dry-run] Done. No GPU processes launched."
    exit 0
fi

# ---- Pre-flight checks ----
[[ -n "$MODEL_PATH" && -d "$MODEL_PATH" ]] || { echo "Error: --model-path directory not found: $MODEL_PATH" >&2; exit 1; }
[[ -n "$SAM3_CKPT" && -f "$SAM3_CKPT" ]] || { echo "Error: --sam3-ckpt file not found: $SAM3_CKPT" >&2; exit 1; }
[[ -x "$VLLM_PYTHON" ]] || { echo "Error: vLLM python not executable: $VLLM_PYTHON" >&2; exit 1; }
[[ -x "$POLICY_PYTHON" ]] || { echo "Error: policy python not executable: $POLICY_PYTHON" >&2; exit 1; }
[[ -x "$SAM3_PYTHON" ]] || { echo "Error: SAM3 python not executable: $SAM3_PYTHON" >&2; exit 1; }
[[ -x "$ROBOLAB_PYTHON" ]] || { echo "Error: RoboLab python not executable: $ROBOLAB_PYTHON (run: WORK_DIR=$WORK_DIR bash scripts/install.sh robolab)" >&2; exit 1; }
[[ -d "$SIM_RUNTIME_DIR/omni_config" ]] || { echo "Error: missing $SIM_RUNTIME_DIR/omni_config (run: WORK_DIR=$WORK_DIR bash scripts/install.sh robolab)" >&2; exit 1; }

echo "[preflight] GPU & NVIDIA driver check:"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv || true
if ! "$VLLM_PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('[preflight] vLLM torch:', torch.__version__, 'cuda:', torch.version.cuda, 'device0:', torch.cuda.get_device_name(0))" ; then
    echo "Error: vLLM Python ($VLLM_PYTHON) cannot initialize CUDA on this node." >&2
    echo "Hint: if host driver < CUDA 13, switch image to inference/vllm-openai:v0.28.0 and pass --vllm-python \$(which python3)." >&2
    exit 1
fi

# ---- Background process management ----
BG_PIDS=()
SAM3_PORTS=()

cleanup() {
    local rc=$?
    echo "[cleanup] Stopping background services (exit code=$rc)..."
    for pid in "${BG_PIDS[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 2
    for pid in "${BG_PIDS[@]}"; do
        kill -KILL "$pid" 2>/dev/null || true
    done
    for port in "${SAM3_PORTS[@]}"; do
        SAM3_PYTHON="$SAM3_PYTHON" SAM3_CHECKPOINT_PATH="$SAM3_CKPT" \
            bash "$REPO_ROOT/harness/scripts/sam3_service.sh" stop "$port" >/dev/null 2>&1 || true
    done
}
trap cleanup EXIT INT TERM

wait_http() {
    local label="$1" url="$2" timeout_s="$3"
    local i
    for ((i = 0; i < timeout_s; i++)); do
        if curl -sf --max-time 5 "$url" >/dev/null 2>&1; then
            echo "[ready] $label ($url) ready after ${i}s"
            return 0
        fi
        sleep 1
    done
    echo "[error] $label ($url) did not become ready within ${timeout_s}s" >&2
    return 1
}

# ---- 1. Start SAM3 service(s) ----
for idx in "${!SAM3_GPU_ARR[@]}"; do
    g="${SAM3_GPU_ARR[$idx]}"
    port=$((SAM3_BASE_PORT + idx))
    SAM3_PORTS+=("$port")
    echo "[start] SAM3 service on GPU $g, port $port"
    SAM3_PYTHON="$SAM3_PYTHON" SAM3_CHECKPOINT_PATH="$SAM3_CKPT" \
        bash "$REPO_ROOT/harness/scripts/sam3_service.sh" start "$g" "$port"
done

# ---- 2. Start local vLLM server ----
echo "[start] vLLM server on GPUs=$VLLM_GPUS (TP=$TP_SIZE), port=$VLLM_PORT"
CUDA_VISIBLE_DEVICES="$VLLM_GPUS" \
MODEL_PATH="$MODEL_PATH" \
SERVED_NAME="$SERVED_NAME" \
PORT="$VLLM_PORT" \
TP_SIZE="$TP_SIZE" \
MAX_MODEL_LEN="$MAX_MODEL_LEN" \
MAX_NUM_SEQS="$MAX_NUM_SEQS" \
GPU_MEM_UTIL="$GPU_MEM_UTIL" \
TEMPERATURE="$TEMPERATURE" \
ENABLE_THINKING="$ENABLE_THINKING" \
PYTHON_BIN="$VLLM_PYTHON" \
    bash "$REPO_ROOT/serving/serve_vllm.sh" > "$LOG_DIR/vllm.log" 2>&1 &
VLLM_PID=$!
BG_PIDS+=("$VLLM_PID")
wait_http "vLLM" "http://127.0.0.1:${VLLM_PORT}/v1/models" 600

# ---- 3. Start local capture gateway ----
GW_ARGS=(
    --host 127.0.0.1
    --port "$GATEWAY_PORT"
    --model "$SERVED_NAME"
    --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"
    --records-dir "$GATEWAY_RECORDS_DIR"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
)
if [[ "$ENABLE_THINKING" == "true" ]]; then
    GW_ARGS+=(--enable-thinking)
fi
echo "[start] local_gateway.py on port=$GATEWAY_PORT"
"$POLICY_PYTHON" "$REPO_ROOT/serving/local_gateway.py" "${GW_ARGS[@]}" > "$LOG_DIR/gateway.log" 2>&1 &
GW_PID=$!
BG_PIDS+=("$GW_PID")
wait_http "Gateway" "http://127.0.0.1:${GATEWAY_PORT}/" 60

# ---- 4. Shard queue across sim GPUs and run concurrently (1 worker per sim GPU) ----
NUM_WORKERS="${#SIM_GPU_ARR[@]}"
for ((w = 0; w < NUM_WORKERS; w++)); do
    : > "$RUNTIME_DIR/worker_${w}.queue"
done

line_idx=0
while read -r task seed; do
    [[ -n "${task:-}" && -n "${seed:-}" ]] || continue
    w=$((line_idx % NUM_WORKERS))
    echo "$task $seed" >> "$RUNTIME_DIR/worker_${w}.queue"
    line_idx=$((line_idx + 1))
done < "$QUEUE_FILE"

has_valid_result() {
    local task="$1" seed="$2"
    "$POLICY_PYTHON" - "$EPISODES_DIR" "$task" "$seed" <<'PY'
import json, sys
from pathlib import Path
root, task, seed = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
matches = sorted(root.glob(f"{task}_s{seed}-*/result.json"))
for path in reversed(matches):
    try:
        r = json.loads(path.read_text())
        v = r.get("verdict") or {}
        if v.get("infrastructure_valid") is True and not v.get("failure") and r.get("end") not in ("error", "gateway_error"):
            sys.exit(0)
    except Exception:
        pass
sys.exit(1)
PY
}

run_worker() {
    local worker_idx="$1"
    local sim_gpu="${SIM_GPU_ARR[$worker_idx]}"
    local sam3_port="${SAM3_PORTS[$((worker_idx % ${#SAM3_PORTS[@]}))]}"
    local env_file="$ENV_DIR/robolab_gpu${sim_gpu}.env"
    local wqueue="$RUNTIME_DIR/worker_${worker_idx}.queue"
    local wlog="$LOG_DIR/worker_${worker_idx}_gpu${sim_gpu}.log"

    echo "[worker $worker_idx] GPU=$sim_gpu, SAM3=127.0.0.1:$sam3_port, episodes=$(wc -l < "$wqueue")" | tee -a "$wlog"
    while read -r task seed; do
        [[ -n "${task:-}" && -n "${seed:-}" ]] || continue
        if [[ "$SKIP_COMPLETED" == "true" ]] && has_valid_result "$task" "$seed"; then
            echo "[worker $worker_idx] SKIP completed: $task seed=$seed" | tee -a "$wlog"
            continue
        fi
        local attempt
        for ((attempt = 1; attempt <= RETRIES + 1; attempt++)); do
            local tag="${task}_s${seed}_a${attempt}"
            echo "[worker $worker_idx] $(date '+%F %T') START $tag on GPU=$sim_gpu" | tee -a "$wlog"
            OPENAI_API_KEY="dummy" \
            PYTHONPATH="$REPO_ROOT/harness/src${PYTHONPATH:+:$PYTHONPATH}" \
            "$POLICY_PYTHON" -m rua_harness.benches.run \
                --bench robolab \
                --task "$task" \
                --seed "$seed" \
                --height-seed "$seed" \
                --python "$ROBOLAB_PYTHON" \
                --env-file "$env_file" \
                --egl "$sim_gpu" \
                --out "$EPISODES_DIR" \
                --set "api_base=http://127.0.0.1:${GATEWAY_PORT}/v1" \
                --set "model=${SERVED_NAME}" \
                --set "responses=false" \
                --set "stream=false" \
                --set "sam3_url=http://127.0.0.1:${sam3_port}" \
                > "$LOG_DIR/ep_${tag}.log" 2>&1 || true

            if has_valid_result "$task" "$seed"; then
                echo "[worker $worker_idx] $(date '+%F %T') DONE(valid) $tag" | tee -a "$wlog"
                break
            fi
            echo "[worker $worker_idx] $(date '+%F %T') RETRY(infra/invalid) $tag (attempt $attempt/$((RETRIES + 1)))" | tee -a "$wlog"
        done
    done < "$wqueue"
    echo "[worker $worker_idx] Finished queue." | tee -a "$wlog"
}

WORKER_PIDS=()
for ((w = 0; w < NUM_WORKERS; w++)); do
    run_worker "$w" &
    WORKER_PIDS+=("$!")
done

WORKER_FAIL=0
for pid in "${WORKER_PIDS[@]}"; do
    wait "$pid" || WORKER_FAIL=1
done

# ---- 5. Summarize results & failure analysis ----
echo "[summary] Generating RoboLab failure report..."
"$POLICY_PYTHON" "$IDEA_DIR/scripts/summarize_robolab_results.py" \
    --results-dir "$EPISODES_DIR" \
    --queue-file "$QUEUE_FILE" \
    --save-video "$SAVE_VIDEO" \
    --video-fps "$VIDEO_FPS" \
    --out-json "$OUT_DIR/summary.json" \
    --out-md "$OUT_DIR/failure_report.md"

echo "[done] Summary written to $OUT_DIR/summary.json and $OUT_DIR/failure_report.md"
exit "$WORKER_FAIL"
