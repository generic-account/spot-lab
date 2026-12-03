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
    --gpu-memory-utilization 0.9 --host 127.0.0.1
)
mkdir -- "$evidence"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_LOGGING_LEVEL=DEBUG
{
    date -u +%FT%TZ
    printf 'instance_type=p5.48xlarge vllm=%s\n' "$version"
    printf 'VLLM_USE_V2_MODEL_RUNNER=%s VLLM_LOGGING_LEVEL=%s\n' "$VLLM_USE_V2_MODEL_RUNNER" "$VLLM_LOGGING_LEVEL"
    printf '%q ' python -I -m vllm.entrypoints.cli.main "${args[@]}"
    printf '\n'
} > "$evidence/launch.log"

finish() {
    (cd -- "$evidence" && sha256sum launch.log > launch.log.sha256)
}
trap finish EXIT
python -I -m vllm.entrypoints.cli.main "${args[@]}" 2>&1 | tee -a "$evidence/launch.log"
