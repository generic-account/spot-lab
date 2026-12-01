"""Print the Markdown tables for data/env/README.md from the generated files."""

from __future__ import annotations

import glob
import json
import os
import sys


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, (int,)):
        return str(x)
    if abs(x) >= 1000 or (abs(x) < 1e-2 and x != 0):
        return f"{x:.{nd}g}"
    return f"{x:.{nd}g}"


def ci(p):
    lo = ("≤" if p["lo_at_grid_edge"] else "") + fmt(p["lo"])
    hi = ("≥" if p["hi_at_grid_edge"] else "") + fmt(p["hi"])
    return f"{fmt(p['mle'])} [{lo}, {hi}]"


def main(d: str) -> None:
    print("### Pool-event files\n")
    print("| file | events | clamped | h (N=4) | h (N=16) | B (N=16) | B (N=4) | Fano 1 h (N=16) | trace net loss / live node-day |")
    print("|---|---|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(d, "skypilot_*.meta.json"))):
        m = json.load(open(f))
        r = m["reference_fleet"]["by_fleet_size"]
        name = os.path.basename(f)[: -len(".meta.json")]
        print(f"| {name} | {m['n_events']} | {m['clamped']} | {fmt(r['4']['hazard_per_instance_day'])} | "
              f"{fmt(r['16']['hazard_per_instance_day'])} | {fmt(r['16']['B_120s'])} | {fmt(r['4']['B_120s'])} | "
              f"{fmt(r['16']['fano_1h'])} | {fmt(m['trace_stats']['net_loss_rate_per_live_node_day'])} |")
    print()
    fits = [f for f in sorted(glob.glob(os.path.join(d, "fit_*.json")))]
    if fits:
        print("### Fits (MLE [95% profile CI]; ≤/≥ = interval reaches the grid edge)\n")
        print("| fit | h /inst-day | pi_T | kappa | tau_T (h) | sev mean | sev conc | loglik | 2Δll vs 1-regime |")
        print("|---|---|---|---|---|---|---|---|---|")
        for f in fits:
            j = json.load(open(f))
            p, pc = j["params"], j["profile_ci"]
            tau = dict(pc["tau_T_s"]) if "tau_T_s" in pc else None
            if tau:
                for k in ("mle", "lo", "hi"):
                    tau[k] = tau[k] / 3600
            hstr = ci(pc["h"]) if "h" in pc else (fmt(j["h_estimate_per_instance_day"]) + " (wtd; per-AZ: " +
                                                     ", ".join(fmt(v) for v in j["diagnostics"]["h_by_source"].values()) + ")")
            print(f"| {os.path.basename(f)} | {hstr} | {ci(pc['pi_T'])} | {ci(pc['kappa'])} | {ci(tau)} | "
                  f"{ci(pc['sev_mean'])} | {ci(pc['sev_conc'])} | {j['loglik']:.1f} | "
                  f"{j['diagnostics']['lrt_vs_single_regime']['delta_2ll']:.1f} |")
        print()
        print("### Model reference statistics at the fitted parameters (MC 2000 days)\n")
        print("| fit | h analytic | B (N=16) | Fano 1 h (N=16) | B (N=4) | r_1, r_2, r_3, r_4+ per day (N=16) | regime cycle (h) |")
        print("|---|---|---|---|---|---|---|")
        for f in fits:
            j = json.load(open(f))
            s16, s4 = j["diagnostics"]["reference_stats_N16"], j["diagnostics"]["reference_stats_N4"]
            rk = s16["analytic_cluster_rate_per_day"]
            r4p = sum(v for k, v in rk.items() if int(k) >= 4)
            print(f"| {os.path.basename(f)} | {fmt(s16['analytic_hazard_per_instance_day'])} | {fmt(s16['B'])} | "
                  f"{fmt(s16['fano'])} | {fmt(s4['B'])} | {fmt(rk['1'])}, {fmt(rk['2'])}, {fmt(rk['3'])}, {fmt(r4p)} | "
                  f"{fmt(j['diagnostics']['derived_at_h_estimate']['mean_regime_cycle_days'] * 24)} |")
        print()
        print("### Coincidence vs independence (5-min bins)\n")
        print("| AZ | per-node bin loss prob | bins ≥1 obs / indep | bins ≥2 obs / indep (Poisson p) | P(≥2 given ≥1) obs / indep |")
        print("|---|---|---|---|---|")
        j = json.load(open(os.path.join(d, "fit_pooled.json")))
        for name, c in j["diagnostics"]["coincidence_vs_independence"].items():
            print(f"| {name} | {fmt(c['per_node_bin_loss_prob'])} | {c['bins_with_loss']['observed']} / "
                  f"{fmt(c['bins_with_loss']['expected_indep'])} | {c['bins_with_ge2']['observed']} / "
                  f"{fmt(c['bins_with_ge2']['expected_indep'])} ({fmt(c['bins_with_ge2']['poisson_p_upper'])}) | "
                  f"{fmt(c['P_ge2_given_ge1']['observed'])} / {fmt(c['P_ge2_given_ge1']['indep'])} |")
        print()
    pc_path = os.path.join(d, "predictive_check_loao.json")
    if os.path.exists(pc_path):
        res = json.load(open(pc_path))["results"]
        print("### Leave-one-AZ-out predictive check (observed [5%, 95%] of simulations; ** = outside)\n")
        stats = ["losses", "loss_rate_per_exposed_node_day", "loss_bins", "bins_ge2", "frac_losses_in_multi_bins",
                 "fano_1h", "max_hourly", "B_adjacent_bins"]
        print("| held out | sim mode | variant | h used | " + " | ".join(stats) + " |")
        print("|---|---|---|---|" + "---|" * len(stats))
        for name, r in res.items():
            for mode in ("dynamic", "conditional"):
                for var in ("transfer", "shape_only", "indep"):
                    s = r["dynamic"][var] if mode == "dynamic" else r[var]
                    h = {"transfer": r["h_transfer"], "shape_only": r["h_shape_only_refit"], "indep": None}[var]
                    cells = []
                    for k in stats:
                        if k not in s:
                            cells.append("-")
                            continue
                        v = s[k]
                        flag = "**" if (v["observed"] < v["sim_q05"] or v["observed"] > v["sim_q95"]) else ""
                        cells.append(f"{flag}{fmt(v['observed'])} [{fmt(v['sim_q05'])}, {fmt(v['sim_q95'])}]{flag}")
                    print(f"| {name} | {mode} | {var} | {fmt(h)} | " + " | ".join(cells) + " |")
        print()
    ins = os.path.join(d, "predictive_check_insample.json")
    if os.path.exists(ins):
        res = json.load(open(ins))["results"]
        print("### In-sample check (own-AZ fit; observed [5%, 95%] of 200 sims; ** = outside)\n")
        stats = ["losses", "loss_rate_per_exposed_node_day", "loss_bins", "bins_ge2", "frac_losses_in_multi_bins",
                 "fano_1h", "max_hourly", "B_adjacent_bins"]
        print("| AZ | sim mode | " + " | ".join(stats) + " |")
        print("|---|---|" + "---|" * len(stats))
        for name, r in res.items():
            for mode in ("dynamic", "conditional"):
                s = r[mode]
                cells = []
                for k in stats:
                    v = s[k]
                    flag = "**" if (v["observed"] < v["sim_q05"] or v["observed"] > v["sim_q95"]) else ""
                    cells.append(f"{flag}{fmt(v['observed'])} [{fmt(v['sim_q05'])}, {fmt(v['sim_q95'])}]{flag}")
                print(f"| {name} | {mode} | " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
