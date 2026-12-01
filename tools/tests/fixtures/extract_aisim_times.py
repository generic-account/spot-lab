"""Compact AISim per-request times for the agentx validation test.

Usage: python extract_aisim_times.py <aisim out dir>/requests.jsonl > agentx_3sessions.aisim_times.json

Output: {"<session id>": {"<source id>": [dispatched_at_ms, terminal_time_ms]}}
"""
import json
import sys

out = {}
with open(sys.argv[1]) as f:
    for line in f:
        r = json.loads(line)
        play = r["play_id"].split(":play:")[1]
        src = r["request_id"].split(":request:")[1]
        assert r["terminal_status"] == "completed"
        assert r["dispatched_at_ms"] == r["arrival_time_ms"]
        out.setdefault(play, {})[src] = [r["dispatched_at_ms"], r["terminal_time_ms"]]
json.dump(out, sys.stdout, indent=0, sort_keys=True)
sys.stdout.write("\n")
