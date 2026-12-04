"""Markdown section for the availability pilot (docs/design/availability.md §6.3–6.4).

Renders the result of `analysis.avail_rules.analyze`. Wording follows the spec: Stage 1 is a
"finite-horizon pilot"; tiers are "material" / "nonzero, estimated ≥ 5%"; the v4 trigger is an
OR of four pre-declared screens with no joint error rate; absolute costs are vLLM 0.32-class.
"""
from __future__ import annotations

import math
from typing import Optional


def _f(x, nd=4) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        if math.isnan(x):
            return "NaN"
        if math.isinf(x):
            return "∞" if x > 0 else "−∞"
        return f"{x:.{nd}f}"
    return str(x)


def _hstr(h) -> str:
    return f"{float(h):g}" if isinstance(h, (int, float)) else str(h)


def fmt_log(e: Optional[dict]) -> str:
    """A log-ratio estimate with its 90% CI and the implied percentage change."""
    if not e:
        return "–"
    pct = lambda v: f"{(math.exp(v) - 1) * 100:+.1f}%" if isinstance(v, float) and math.isfinite(v) else "NaN"  # noqa: E731
    return (f"{_f(e['value'])} [{_f(e['lo'])}, {_f(e['hi'])}] "
            f"({pct(e['value'])} [{pct(e['lo'])}, {pct(e['hi'])}]), n = {e['n']}")


def _sel(o) -> str:
    st, c = o
    return f"chosen({c})" if st == "chosen" else st


def _rule_line(name: str, r: dict) -> str:
    if r["status"] == "evaluated":
        return (f"- **{name}**: {fmt_log(r['estimate'])}; tier **{r['tier']}**; "
                f"{'fires' if r['fired'] else 'does not fire'}." + (f" {r['note']}" if r.get("note") else ""))
    return f"- **{name}**: {r['status'].replace('_', ' ')} ({r.get('reason', '')})."


def render(res: dict) -> str:
    cfg = res["config"]
    out = [f"## Spot launch unavailability: {res['label']}", ""]
    out.append(f"Stage 1 is a **{res['label']}** (1 h warm-up plus 12 costed hours, below the 20-cycle criterion). "
               f"Paired contrasts on held-out reps, 90% delta-t intervals; Q ≥ {cfg['q_min']} feasibility; "
               f"materiality m = ln 1.05. Absolute costs are vLLM 0.32-class; read the relative contrasts."
               + (" **Extension analysis**: selection frozen from reps 0–2; intervals have nominal coverage only."
                  if res.get("extension_analysis") else ""))
    out.append("")
    es = res["event_stream"]
    out += ["### Event-stream identity", "",
            f"{es['checked']} long-horizon runs in {es['groups']} (rep, hazard cell) groups share one "
            f"cutoff and one pool-event digest per group (failure-free runs excluded)."
            + (f" Unchecked (no digest): {len(es['unchecked'])}." if es["unchecked"] else ""), ""]
    c = res["completeness"]
    out += ["### Completeness against the planned grid", "",
            f"Missing: {len(c['missing'])}; completed-infeasible: {len(c['completed_infeasible'])}; "
            f"unsupported (removed before selection): {len(c['unsupported'])}."
            + (" Missing runs are rerun once, then reported: " + ", ".join(c["missing"][:20]) if c["missing"] else ""),
            ""]
    out += ["### Selectors (selection reps)", "", "| Selector | Outcome | Eligible | Ineligible | Missing | Removed |",
            "|---|---|---|---|---|---|"]
    for n, s in res["selectors"].items():
        out.append(f"| {n} | {_sel((s['status'], s['chosen']))} | {len(s['eligible'])} | {', '.join(s['ineligible']) or '–'} "
                   f"| {', '.join(s['missing']) or '–'} | {', '.join(s['removed']) or '–'} |")
    out.append("")
    out += [f"### Primary rules at h = {cfg['gate_h']:g}, {cfg['alt']} vs {cfg['base']}", ""]
    out.append(_rule_line("P1 (F1 envelope cost)", res["P1"]))
    out.append(_rule_line("P2 (F2 regret change)", res["P2"]))
    fq = res["F-Q"]
    fq_fire = [x for x in fq["comparisons"] if x.get("fires")]
    out.append(f"- **F-Q (feasibility)**: {fq['status'].replace('_', ' ')}"
               + (": " + "; ".join(f"{x['candidate']} feasible under {x['home']}, held-out infeasible under {x['other']}"
                                   for x in fq_fire) if fq_fire else "")
               + (f". Selector none (reported only): {', '.join(fq['selector_none'])}" if fq["selector_none"] else "")
               + f". Candidate counts: {fq['candidate_counts']['feasible_to_infeasible']} lose and "
               f"{fq['candidate_counts']['infeasible_to_feasible']} gain feasibility of "
               f"{fq['candidate_counts']['n_candidates']} (secondary).")
    fb = res["F-B"]
    out.append(f"- **F-B (break-even)**: {fb['status'].replace('_', ' ')}"
               + (": " + "; ".join(f"{d['sigma']} at h = {d['h']}: {d[cfg['base']]} → {d[cfg['alt']]}" for d in fb["differences"])
                  if fb["differences"] else "") + ".")
    t = res["trigger"]
    out += ["", f"**v4 trigger: {'yes' if t['v4'] else 'no'}**"
            + (f" (fired: {', '.join(t['fired'])})" if t["fired"] else "")
            + f". {t['note'][0].upper() + t['note'][1:]}. A rule that is incomplete neither fires nor blocks the others.", ""]
    if fb["table"]:
        out += ["#### F-B classes", "", f"| Class | h | {cfg['base']} | {cfg['alt']} |", "|---|---|---|---|"]
        for sigma, by_h in fb["table"].items():
            for hk in sorted(by_h, key=float):
                d = by_h[hk]
                cell = lambda v: v["class"] + (f" (B = {fmt_log(v.get('B'))})" if v.get("B") else "") + \
                    ("" if v.get("B") else f", n = {v['n'] if v.get('n') is not None else '–'}") + \
                    (f" – {v['reason']}" if v["class"] == "unresolved" and v.get("reason") else "")  # noqa: E731
                out.append(f"| {sigma} | {hk} | {cell(d[cfg['base']])} | {cell(d[cfg['alt']])} |")
        out.append("")
        if fb.get("n_differs_across_h"):
            out.append("**Note: classes at different h rest on different n** (" + "; ".join(
                f"h = {hk}: n = {', '.join(str(n) for n in ns)}"
                for hk, ns in sorted(fb["n_by_h"].items(), key=lambda t: float(t[0])))
                + "; §6.3: after the extension only h = 10 has reps 9–12).")
        if fb["crossings"]:
            out.append("Crossing brackets: " + "; ".join(
                f"{x['sigma']} {x['variant']}: {x['from']} → {x['to']} between h = {x['between_h'][0]:g} and "
                f"{x['between_h'][1]:g}" for x in fb["crossings"]) + ".")
        if fb["non_monotone"]:
            out.append("**Non-monotone in h**: " + "; ".join(
                f"{x['sigma']} {x['variant']}: " + ", ".join(f"h = {h:g} {c}" for h, c in x["sequence"])
                for x in fb["non_monotone"]) + ".")
        out.append("")
    dc = res["decision_change"]
    out += ["### Decision-change claim (F2)", "",
            ("Claimed: " if dc["claimed"] else "Not claimed: ") + dc.get("reason", "")
            + (f"; S = {fmt_log(dc['switching_cost'])}, tier {dc['tier']}" if dc.get("switching_cost") else "")
            + (" (incomplete; rerun once)" if dc.get("incomplete") else "") + ".", ""]
    ex = res["extension"]
    out += ["### Extension rule (pre-declared, once)", "",
            ("Extend: " + "; ".join(ex["reasons"]) + f". Runs: {ex['runs']}." if ex["extend"]
             else f"No extension ({ex.get('runs') or 'no evaluated rule with a wide or undefined CI'})."), ""]
    hz = res["horizon"]
    out += ["### Early/late diagnostic (§6.4)", ""]
    if hz.get("computed"):
        out.append(f"L₁ early {fmt_log(hz['L1_early'])}; late {fmt_log(hz['L1_late'])}; "
                   f"δ = late − early {fmt_log(hz['delta'])}"
                   + (f". **{hz['flag']}** (a label, not a trigger)." if hz["horizon_sensitive"] else "."))
    else:
        out.append(f"δ not computed: {hz.get('reason')}.")
    for v, halves in (hz.get("per_half") or {}).items():
        out.append(f"- {v}: " + "; ".join(
            f"{half} Q {_f((d['Q'] or {}).get('value'))} [{_f((d['Q'] or {}).get('lo'))}, {_f((d['Q'] or {}).get('hi'))}] "
            f"({d['class']})" + (f", spot share {d['spot_share']}" if d.get("spot_share") else "")
            for half, d in halves.items()))
    out.append("")
    sec = res["secondary"]
    if sec["P1_by_variant"]:
        out += ["### Secondary (reported, never triggering)", ""]
        for k, r in sec["P1_by_variant"].items():
            out.append(_rule_line(f"P1 analogue {k} vs {cfg['base']}", r))
        out.append("")
    deg = [d for d in res["spot_degraded"] if d["degraded"]]
    out += ["### Spot-degraded arms", "",
            ("; ".join(f"{d['candidate']} {d['variant']} h = {_hstr(d['h'])} {d['role']}: realized {d['realized_mean']:.3f} < 0.9 × "
                       f"{d['configured']:.3f}" for d in deg) if deg else "None (realized share ≥ 0.9 × configured).")
            , ""]
    rs = res["residuals"]
    out += ["### Sub-window cost residuals", "",
            f"{rs['n_runs']} runs; max |summary.cost − Σ sub-window cost| = {_f(rs['max_abs'], 6)} "
            "(reported as computed, not attributed to specific billing adjustments)."
            + (f" Without sub-windows: {len(rs['missing'])}." if rs["missing"] else ""), ""]
    return "\n".join(out)
