"""Input spec for the PP reference (JSON or TOML). See README.md for the format."""
from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GRAPH_MODES = ("eager", "full_and_piecewise", "piecewise", "full_decode_only")
RUNNERS = ("sync_v1", "async_v2")  # pp.md §3.3 A0 / A8 (DECISIONS.md D32)
ASYNC_STOPS = ("eos", "max_tokens")


@dataclass
class Arrival:
    id: str
    t: float
    prompt: int
    output: int
    prefix_id: str | None = None
    prefix_len: int = 0
    timeout_s: float | None = None
    # Optional explicit identities of the prompt's full KV blocks, block 0 first
    # (DECISIONS.md D29). Blocks past the list use the prefix / per-request rule.
    block_hashes: list | None = None


@dataclass
class Clients:
    """Closed loop: each client issues its next request `think_s` after the previous
    one finishes (or is cancelled/rejected)."""
    count: int
    requests_per_client: int
    prompt: int
    output: int
    think_s: float = 0.0
    start_t: float = 0.0
    stagger_s: float = 0.0
    prefix_id: str | None = None
    prefix_len: int = 0


@dataclass
class StageTime:
    kind: str  # constant | table | affine | il_roofline
    tau: float = 0.0  # constant: per-stage time
    points: list[tuple[float, float]] = field(default_factory=list)  # table: (tokens, T)
    base: float = 0.0  # affine: T = base + per_token*N + per_context_token*sum(ctx)
    per_token: float = 0.0
    per_context_token: float = 0.0
    per_seq: float = 0.0
    # il_roofline (DECISIONS.md D28): T = max(floor_s, per_token_s*N)
    #                                    + per_ctx_s * sum(start + ceil(count/2))
    floor_s: float = 0.0
    per_token_s: float = 0.0
    per_ctx_s: float = 0.0

    def full_traversal(self, entries) -> float:
        """T(b) for a batch (entries carry .start and .count)."""
        n = sum(e.count for e in entries)
        if self.kind == "table":
            return _interp(self.points, n)
        if self.kind == "affine":
            # attention work: each new position attends to start..start+i
            ctx = sum(e.count * e.start + e.count * (e.count + 1) / 2 for e in entries)
            return (self.base + self.per_token * n + self.per_context_token * ctx
                    + self.per_seq * len(entries))
        if self.kind == "il_roofline":
            # weight stream max(read floor, matmul compute) plus one KV read per
            # entry at its mean causal context start + ceil(count/2)
            ctx = sum(e.start + -(-e.count // 2) for e in entries)
            return max(self.floor_s, self.per_token_s * n) + self.per_ctx_s * ctx
        raise AssertionError(self.kind)

    def stage_time(self, entries, P: int) -> tuple[float, float]:
        """(T, tau) with the equal-stage split tau = T/P (pp.md §3.2)."""
        if self.kind == "constant":
            return self.tau * P, self.tau
        T = self.full_traversal(entries)
        return T, T / P


@dataclass
class StageSplit:
    """Per-stage split of the full traversal (pp.md §3.2, per-stage timing):
    tau_s = (layers_s / sum(layers)) * (T - E) + extras_s, E = sum(extras), so the stage
    times add up to T. When T < E the whole of T goes to the extras in proportion to them
    (DECISIONS.md D31)."""
    layers: list[int]
    extras_s: list[float]

    def taus(self, T: float) -> list[float]:
        E = sum(self.extras_s)
        if T < E:
            return [T * e / E for e in self.extras_s]
        L = sum(self.layers)
        return [(T - E) * n / L + e for n, e in zip(self.layers, self.extras_s)]


def _interp(points, x):
    """Piecewise-linear T(tokens): clamped below the first point, extended along
    the last segment above the last point (DECISIONS.md D13)."""
    if len(points) == 1 or x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    return y1 + (y1 - y0) * (x - x1) / (x1 - x0)


@dataclass
class Network:
    hop_latency_s: float = 0.0
    link_rate_Bps: float | None = None  # None = infinite
    rate_schedule: list[tuple[float, float]] = field(default_factory=list)
    tensors: int = 2
    hidden: int = 8192
    dtype_bytes: int = 2
    graph_mode: str = "eager"
    capture_sizes: list[int] = field(default_factory=list)
    max_capture_size: int = 0  # resolved; capture_sizes are filtered to <= this
    max_num_seqs: int = 256  # FULL keys exist only for padded size <= max_num_seqs * qlen

    def rate_at(self, t: float) -> float | None:
        r = self.link_rate_Bps
        for t0, r0 in self.rate_schedule:
            if t >= t0:
                r = r0
        return r


@dataclass
class Spec:
    case: str
    P: int
    Q: int
    max_num_batched_tokens: int
    max_num_scheduled_tokens: int
    long_prefill_token_threshold: int
    max_num_seqs: int
    max_model_len: int | None
    num_blocks: int
    block_size: int
    prefix_caching: bool
    stage: StageTime
    net: Network
    engine_loop: str
    arrivals: list[Arrival]
    clients: Clients | None
    long_prompt_tokens: int
    # Diagnostic only (DECISIONS.md D30): emulate legacy IL behaviours that differ from vLLM
    # 0.32, to attribute legacy-gate residues. Empty = vLLM semantics (the default).
    legacy_quirks: frozenset = frozenset()
    # Per-stage timing (DECISIONS.md D31); None = equal-stage split tau = T/P.
    split: StageSplit | None = None
    # Runner (pp.md §3.3 A8, DECISIONS.md D32): sync_v1 (Q = P by default) or async_v2
    # (Q = P + 1, output placeholders, decode every P steps, sampled-token ring).
    runner: str = "sync_v1"
    async_stop: str | None = None  # eos | max_tokens, async_v2 only

    def stage_times(self, entries) -> tuple[float, float, list[float] | None]:
        """(T, mean tau = T/P, per-stage taus or None under the equal split)."""
        T, tau = self.stage.stage_time(entries, self.P)
        return T, tau, (None if self.split is None else self.split.taus(T))


LEGACY_QUIRKS = ("threshold_always", "prompt_hashes_only", "publish_partial_prompt_blocks",
                 "hit_cap_prompt")


def default_capture_sizes(max_size: int) -> list[int]:
    """vLLM's default cudagraph capture sizes, filtered to <= max_size."""
    sizes = [1, 2, 4] + list(range(8, 256, 8)) + list(range(256, max(max_size, 256) + 1, 16))
    return [c for c in sizes if c <= max_size]


def _get(d: dict, key: str, default: Any = ...):
    if key in d:
        return d[key]
    if default is ...:
        raise ValueError(f"spec: missing required key {key!r}")
    return default


def parse(d: dict) -> Spec:
    pipe = _get(d, "pipeline")
    P = int(_get(pipe, "P"))
    runner = pipe.get("runner", "sync_v1")
    if runner not in RUNNERS:
        raise ValueError(f"pipeline.runner {runner!r}: expected one of {RUNNERS}")
    asynch = runner == "async_v2"
    Q = int(pipe.get("Q", P + 1 if asynch else P))
    if P < 1 or Q < 1:
        raise ValueError("pipeline.P and pipeline.Q must be >= 1")
    if asynch and Q != P + 1:
        raise ValueError("pipeline.runner = async_v2 runs with Q = P + 1 (vLLM max_concurrent_batches)")
    stop = pipe.get("async_stop")
    if asynch:
        stop = stop or "eos"
        if stop not in ASYNC_STOPS:
            raise ValueError(f"pipeline.async_stop {stop!r}: expected one of {ASYNC_STOPS}")
    elif stop is not None:
        raise ValueError("pipeline.async_stop needs runner = async_v2")
    b = _get(d, "budgets")
    inp = int(_get(b, "max_num_batched_tokens"))
    sched = b.get("max_num_scheduled_tokens")
    sched = inp if sched is None else int(sched)
    if not 1 <= sched <= inp:
        raise ValueError("budgets: require 1 <= max_num_scheduled_tokens <= max_num_batched_tokens")
    kv = _get(d, "kv")
    st = _get(d, "stage_time")
    kind = _get(st, "kind")
    if kind == "constant":
        stage = StageTime("constant", tau=float(_get(st, "tau")))
    elif kind == "table":
        pts = sorted((float(x), float(y)) for x, y in _get(st, "points"))
        if not pts:
            raise ValueError("stage_time.points is empty")
        stage = StageTime("table", points=pts)
    elif kind == "affine":
        stage = StageTime("affine", base=float(st.get("base", 0.0)),
                          per_token=float(st.get("per_token", 0.0)),
                          per_context_token=float(st.get("per_context_token", 0.0)),
                          per_seq=float(st.get("per_seq", 0.0)))
    elif kind == "il_roofline":
        stage = StageTime("il_roofline", floor_s=float(st.get("floor_s", 0.0)),
                          per_token_s=float(st.get("per_token_s", 0.0)),
                          per_ctx_s=float(st.get("per_ctx_s", 0.0)))
    else:
        raise ValueError(f"stage_time.kind {kind!r}: expected constant|table|affine|il_roofline")
    n = d.get("network", {})
    g = n.get("cudagraph", {"mode": "eager"})
    mode = g.get("mode", "eager")
    if mode not in GRAPH_MODES:
        raise ValueError(f"network.cudagraph.mode {mode!r}: expected one of {GRAPH_MODES}")
    rate = n.get("link_rate_Bps")
    rate = None if rate is None or (isinstance(rate, float) and math.isinf(rate)) else float(rate)
    net = Network(
        hop_latency_s=float(n.get("hop_latency_s", 0.0)),
        link_rate_Bps=rate,
        rate_schedule=sorted((float(t), float(r)) for t, r in n.get("rate_schedule", [])),
        tensors=int(n.get("tensors", 2)), hidden=int(n.get("hidden", 8192)),
        dtype_bytes=int(n.get("dtype_bytes", 2)), graph_mode=mode,
    )
    # pp.md §3.3: default max capture size min(2 * max_num_seqs * qlen, 512)
    # (1024 on Blackwell: pass max_capture_size), capped at max_num_batched_tokens
    max_seqs = int(b.get("max_num_seqs", 256))
    mcs = g.get("max_capture_size")
    mcs = min(2 * max_seqs, 512) if mcs is None else int(mcs)
    mcs = min(mcs, inp)
    sizes = g.get("capture_sizes")
    sizes = default_capture_sizes(mcs) if sizes is None else sorted(int(c) for c in sizes)
    net.capture_sizes = [c for c in sizes if c <= mcs]
    net.max_capture_size = mcs
    net.max_num_seqs = max_seqs
    arrivals = []
    for i, a in enumerate(d.get("arrivals", [])):
        pre = a.get("prefix") or {}
        arrivals.append(Arrival(
            id=str(a.get("id", f"r{i}")), t=float(_get(a, "t")), prompt=int(_get(a, "prompt")),
            output=int(_get(a, "output")), prefix_id=pre.get("id"), prefix_len=int(pre.get("len", 0)),
            timeout_s=None if a.get("timeout_s") is None else float(a["timeout_s"]),
            block_hashes=None if a.get("block_hashes") is None else
            [tuple(h) if isinstance(h, list) else h for h in a["block_hashes"]]))
    for a in arrivals:
        if a.prompt < 1 or a.output < 1:
            raise ValueError(f"arrival {a.id}: prompt and output must be >= 1")
    if len({a.id for a in arrivals}) != len(arrivals):
        raise ValueError("arrival ids must be unique")
    clients = None
    if "clients" in d:
        c = d["clients"]
        pre = c.get("prefix") or {}
        clients = Clients(count=int(c["count"]), requests_per_client=int(c["requests_per_client"]),
                          prompt=int(c["prompt"]), output=int(c["output"]),
                          think_s=float(c.get("think_s", 0.0)), start_t=float(c.get("start_t", 0.0)),
                          stagger_s=float(c.get("stagger_s", 0.0)),
                          prefix_id=pre.get("id"), prefix_len=int(pre.get("len", 0)))
    eng = d.get("engine", {})
    loop = eng.get("loop", "vllm")
    if loop not in ("vllm", "refill_on_events"):
        raise ValueError("engine.loop: expected vllm|refill_on_events")
    if asynch and loop != "vllm":
        raise ValueError("pipeline.runner = async_v2 needs engine.loop = vllm")
    split = None
    if d.get("stage_split") is not None:
        ss = d["stage_split"]
        layers = [int(n) for n in _get(ss, "layers")]
        extras = [float(e) for e in ss.get("extras_s", [0.0] * len(layers))]
        if len(layers) != P or len(extras) != P or min(layers) < 1 or min(extras) < 0:
            raise ValueError("stage_split: P layer counts >= 1 and P extras >= 0")
        split = StageSplit(layers, extras)
    mml = b.get("max_model_len")
    quirks = frozenset(k for k, v in (d.get("legacy_quirks") or {}).items() if v)
    if quirks - set(LEGACY_QUIRKS):
        raise ValueError(f"legacy_quirks: unknown {sorted(quirks - set(LEGACY_QUIRKS))}")
    return Spec(
        case=str(d.get("case", "unnamed")), P=P, Q=Q,
        max_num_batched_tokens=inp, max_num_scheduled_tokens=sched,
        long_prefill_token_threshold=int(b.get("long_prefill_token_threshold", 0)),
        max_num_seqs=int(b.get("max_num_seqs", 256)),
        max_model_len=None if mml is None else int(mml),
        num_blocks=int(_get(kv, "num_blocks")), block_size=int(_get(kv, "block_size")),
        prefix_caching=bool(kv.get("prefix_caching", True)),
        stage=stage, net=net, engine_loop=loop, arrivals=arrivals, clients=clients,
        long_prompt_tokens=int(d.get("long_prompt_tokens", 262_144)),
        legacy_quirks=quirks, split=split, runner=runner, async_stop=stop,
    )


def load(path: str | Path) -> Spec:
    p = Path(path)
    if p.suffix == ".toml":
        with p.open("rb") as f:
            return parse(tomllib.load(f))
    return parse(json.loads(p.read_text()))
