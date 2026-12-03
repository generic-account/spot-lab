#!/usr/bin/env bash
# Run one side of the M1 pair on an already provisioned p5.48xlarge.
set -euo pipefail

if [[ $# -ne 2 || ! $1 =~ ^[12]$ ]]; then
    echo "Usage: $0 {1|2} NEW_EVIDENCE_DIRECTORY" >&2
    exit 2
fi
dcp=$1
evidence=$2

version=$(python -I -c 'from importlib.metadata import version; print(version("vllm"))')
if [[ $version != 0.32.0 ]]; then
    echo "Expected vLLM 0.32.0, found $version" >&2
    exit 2
fi

fail() {
    echo "$*" >&2
    exit 2
}

ready_timeout=${M1_READY_TIMEOUT_SECONDS:-2700}
overall_timeout=${M1_OVERALL_TIMEOUT_SECONDS:-5100}
if [[ ! $ready_timeout =~ ^[1-9][0-9]*$ || ! $overall_timeout =~ ^[1-9][0-9]*$ ]]; then
    fail "M1 timeout settings must be positive integer seconds"
fi

imds=http://169.254.169.254/latest
token=$(curl -fsS --noproxy '*' --max-time 5 -X PUT \
    -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' "$imds/api/token")
[[ -n $token ]] || fail "IMDSv2 returned an empty token"
instance_type=$(curl -fsS --noproxy '*' --max-time 5 \
    -H "X-aws-ec2-metadata-token: $token" "$imds/meta-data/instance-type")
[[ $instance_type == p5.48xlarge ]] || fail "Expected p5.48xlarge from IMDS, found $instance_type"

gpu_list=$(nvidia-smi -L)
gpu_memory=$(nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits)
awk -F ', *' '
    NF != 3 || $1 !~ /(^| )H100( |$)/ ||
    $2 !~ /^[0-9]+$/ || $2 < 78000 || $2 > 83000 ||
    $3 !~ /^[0-9]+$/ || $3 > 256 { bad = 1 }
    END { exit (bad || NR != 8) }
' <<< "$gpu_memory" || fail "Expected 8 H100 80GB GPUs with at most 256 MiB used each: $gpu_memory"
gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $gpu_processes ]] || fail "GPU compute processes are already running: $gpu_processes"
gpu_status=$(nvidia-smi)

# Reject a listener that could otherwise answer the readiness probe.
python -I -c 'import socket; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", 8000))'

revision=b939f17ff56df5c734de72b3d06cb51164ac0489
args=(
    serve Qwen/Qwen3-235B-A22B-Instruct-2507-FP8
    --revision "$revision" --tokenizer-revision "$revision"
    --tensor-parallel-size 8 --pipeline-parallel-size 1 --data-parallel-size 1
    --enable-expert-parallel --prefill-context-parallel-size 1
    --decode-context-parallel-size "$dcp" --dcp-comm-backend ag_rs
    --cp-kv-cache-interleave-size 1
    --attention-backend FLASH_ATTN --block-size 16
    --dtype bfloat16 --kv-cache-dtype bfloat16 --quantization fp8
    --enable-prefix-caching --enable-chunked-prefill
    --max-model-len 262144 --max-num-seqs 33 --max-num-batched-tokens 8192
    --gpu-memory-utilization 0.9 --host 127.0.0.1 --port 8000
    --aggregate-engine-logging
)

# The CLI logs overrides before resolving defaults. Record the value in use.
entrypoint='
from functools import wraps
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.cli.main import main
from vllm.logger import init_logger

create_config = AsyncEngineArgs.create_engine_config
logger = init_logger("vllm.spotlab.m1")

@wraps(create_config)
def log_resolved_config(self, *args, **kwargs):
    config = create_config(self, *args, **kwargs)
    logger.info("Resolved engine args: dcp_q_replicate=%s",
                config.parallel_config.dcp_q_replicate)
    return config

AsyncEngineArgs.create_engine_config = log_resolved_config
main()
'
command=(python -I -u -c "$entrypoint" "${args[@]}")
mkdir -- "$evidence"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_LOGGING_LEVEL=INFO
log="$evidence/launch.log"
{
    date -u +%FT%TZ
    printf 'instance_type=%s (IMDSv2) vllm=%s\n' "$instance_type" "$version"
    printf '%s\n' "$gpu_list" "$gpu_status"
    printf 'GPU memory at preflight (name, total MiB, used MiB):\n%s\n' "$gpu_memory"
    printf 'VLLM_USE_V2_MODEL_RUNNER=%s VLLM_LOGGING_LEVEL=%s\n' "$VLLM_USE_V2_MODEL_RUNNER" "$VLLM_LOGGING_LEVEL"
    printf 'ready_timeout_seconds=%s overall_timeout_seconds=%s\n' "$ready_timeout" "$overall_timeout"
    printf '%q ' "${command[@]}"
    printf '\n'
} > "$log"

watchdog_pid=
finish() {
    if [[ -n $watchdog_pid ]]; then
        kill -TERM "$watchdog_pid" 2>/dev/null || true
        wait "$watchdog_pid" || true
    fi
    (cd -- "$evidence" && sha256sum launch.log > launch.log.sha256)
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

timeout --kill-after=30s "${overall_timeout}s" "${command[@]}" >> "$log" 2>&1 &
watchdog_pid=$!
deadline=$((SECONDS + ready_timeout))
while true; do
    if ! kill -0 "$watchdog_pid" 2>/dev/null; then
        echo "vLLM exited before readiness. See $log" >&2
        wait "$watchdog_pid" || exit "$?"
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "vLLM readiness timed out after ${ready_timeout}s" | tee -a "$log" >&2
        exit 124
    fi
    if curl -fsS --noproxy '*' --max-time 2 http://127.0.0.1:8000/health > /dev/null; then
        break
    fi
    sleep 2
done
echo "vLLM ready at http://127.0.0.1:8000 (log: $log)" | tee -a "$log"

status=0
wait "$watchdog_pid" || status=$?
watchdog_pid=
if [[ $status == 124 || $status == 137 ]]; then
    echo "vLLM watchdog exited with status $status (limit: ${overall_timeout}s)" | tee -a "$log" >&2
fi
exit "$status"
