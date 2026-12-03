#!/usr/bin/env bash
# Regenerate fixtures/agentx_3sessions.aisim_times.json with AISim (client: agentx, fixed timing).
# Needs the AISim venv; set AICONFIGURATOR_SYSTEMS_PATH as for any AISim run (arch.md §8.5).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${AISIM:-}" ]]; then
  ROOT="$(cd "${SPOTLAB_ROOT:-$HERE/../../..}" && pwd)"
  AISIM="$ROOT/.venvs/aisim/bin/aisim"
fi
WORK="$(mktemp -d)"
mkdir -p "$WORK/tiny-model"
# AISim's tests/e2e tiny-model fixture with max_position_embeddings raised to 2M tokens.
cat > "$WORK/tiny-model/config.json" <<'JSON'
{"architectures": ["LlamaForCausalLM"], "bos_token_id": 1, "eos_token_id": 2, "hidden_act": "silu",
 "hidden_size": 2048, "intermediate_size": 5632, "max_position_embeddings": 2097152,
 "model_type": "llama", "num_attention_heads": 32, "num_hidden_layers": 22,
 "num_key_value_heads": 4, "pretraining_tp": 1, "rms_norm_eps": 1e-05, "rope_scaling": null,
 "tie_word_embeddings": false, "torch_dtype": "float32", "use_cache": true, "vocab_size": 32000}
JSON
cp "$HERE/agentx_3sessions.jsonl" "$HERE/aisim_agentx_fixed.yaml" "$WORK/"
cd "$WORK"
AISIM_DATA_OFFLINE=1 "$AISIM" predict --config aisim_agentx_fixed.yaml --capture-per-request \
  --format json --output-dir ./out > /dev/null
python3 "$HERE/extract_aisim_times.py" out/requests.jsonl > "$HERE/agentx_3sessions.aisim_times.json"
echo "wrote $HERE/agentx_3sessions.aisim_times.json (work dir $WORK)"
