#!/usr/bin/env python
"""Render `long_context.json` (from long_context.py) as markdown tables.

    python tools/coverage/long_context_report.py data/coverage/long_context.json [--label X] > section.md
"""

from __future__ import annotations

import collections
import json
import sys

K = 1024


def pct(x):
    return "—" if x is None else f"{100 * x:.0f}"


def fmt_tokens(n):
    if n is None:
        return "—"
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def entry_row(e):
    m = e["memory"]
    k = e.get("key", e)
    key = f"{k['gpu']} {k['backend']} TP{k['tp']}" + (f" EP{k['ep']}" if k.get("ep") else "")
    if not m.get("fits"):
        return f"| {key} | no fit | | | | | | | |"
    if not e.get("usable"):
        err = (e.get("errors") or [str(e.get("compile_attempts"))])[0][:90].replace("|", "/")
        return f"| {key} | fits, **not usable**: {err} | | | | | | | |"
    cp = {p["context_end"]: p for p in e.get("chunked_prefill", [])}
    dc = {(p["batch"], p["context"]): p for p in e.get("decode", [])}
    tt = {p["input"]: p["ttft_s"] for p in e.get("ttft_chunked", [])}
    curve = m.get("aisim_kv_curve_per_rank", {})
    r1m = curve.get(str(1024 * K), {}).get("requests_per_replica")
    c8, c1m = cp.get(8 * K, {}), cp.get(1024 * K, {})
    d64, d1m = dc.get((1, 64 * K), {}), dc.get((1, 1024 * K), {})
    return (f"| {key} | {k['database_mode']} | {m['weights_gib_per_rank']} | {fmt_tokens(m['kv_tokens_per_replica'])} / {r1m} | "
            f"{pct(c8.get('fractions', {}).get('silicon'))}/{pct(c8.get('measured_frac'))} → "
            f"{pct(c1m.get('fractions', {}).get('silicon'))}/{pct(c1m.get('measured_frac'))} | "
            f"{pct(d64.get('fractions', {}).get('silicon'))}/{pct(d64.get('measured_frac'))} → "
            f"{pct(d1m.get('fractions', {}).get('silicon'))}/{pct(d1m.get('measured_frac'))} | "
            f"{tt.get(256 * K, '—')} / {tt.get(1024 * K, '—')} | "
            f"{d64.get('latency_ms', '—')} / {d1m.get('latency_ms', '—')} | "
            f"{dc.get((4, 256 * K), {}).get('latency_ms', '—')} |")


def main():
    data = json.load(open(sys.argv[1]))
    entries_by_label = collections.defaultdict(list)
    for entry in data.get("entries", []):
        entries_by_label[entry["label"]].append(entry)
    only = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else None
    for c in data["candidates"]:
        if only and c["label"] != only:
            continue
        print(f"\n#### {c['label']} (`{c['model']}`), {c['role']}\n")
        print(f"Max context {c['max_context']:,}: {c['context_source']}.\n")
        if c.get("il"):
            il = c["il"]
            one = il[str(1024 * K)]
            print(f"IL TOML `{il['toml']}`: content KV {il['content_bytes_per_token']} B/token (whole model), "
                  f"window {one['window_bytes'] / 1e6:.1f} MB + state {one['state_bytes'] / 1e6:.1f} MB per request; "
                  f"1M-token request = {one['total_bytes'] / 2**30:.2f} GiB.\n")
        entries = c.get("entries", entries_by_label[c["label"]])
        if not entries:
            print("(not evaluated)\n")
            continue
        print("| Key | Mode | Weights GiB/rank | KV tok/replica / 1M-req per replica | Chunk-prefill sil/meas % @8k → @1M "
              "| Decode b1 sil/meas % @64k → @1M | TTFT s 256k / 1M (8k chunks) | Decode b1 ms 64k / 1M | Decode b4@256k ms |")
        print("|---|---|---|---|---|---|---|---|---|")
        for e in entries:
            print(entry_row(e))


if __name__ == "__main__":
    main()
