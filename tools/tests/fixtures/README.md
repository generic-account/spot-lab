# Test fixtures

- `agentx_3sessions.jsonl`: three unmodified sessions (`2a2da059…`, `04dba6fe…`, `c84315dc…`)
  from Hugging Face `semianalysisai/cc-traces-weka-062126` @ `23f152f6` (Apache-2.0).
  Together they cover subagents, concurrent (dispatch-anchored) children, flattened chains,
  chains inside a subagent, joins and a negative recorded gap.
- `agentx_3sessions.aisim_times.json`: AISim's per-request `dispatched_at_ms` /
  `terminal_time_ms` for those sessions, replayed with `client: agentx` and fixed timing
  (`aisim_agentx_fixed.yaml`). Regenerate with `run_aisim_reference.sh`
  (uses `extract_aisim_times.py`).
