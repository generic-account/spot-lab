"""Shared-prefix estimate: for each f9b22ae3 run, the first notice/kill time; group runs identical
except policy/replace_at; the shared prefix of a group is min first-notice time (all members identical
before any notice, under common random numbers). Savings if each group ran its prefix once."""
import json, glob, os, tomllib, collections
import pandas as pd
rows = []
for rd in glob.glob(os.path.expanduser("~/logs/burst/f9b22ae3a2a740268a5b1365c523313b/tasks/*/out/runs/*")):
    if not os.path.exists(f"{rd}/timing.json"):
        continue
    t = json.load(open(f"{rd}/timing.json"))
    r = tomllib.load(open(f"{rd}/run.toml", "rb"))
    first = None
    for l in open(f"{rd}/instance_events.jsonl"):
        e = json.loads(l)
        if e["kind"] in ("notice", "kill"):
            first = e["t_s"]; break
    a = r["candidate"]["aggregated"]
    grp = (a["instance_type"], a["tp"], a["replicas"], a["spot_fraction"], a.get("standby"), r["rep"],
           json.dumps(r.get("environment"), sort_keys=True), json.dumps(r.get("lifecycle"), sort_keys=True), json.dumps(r.get("network"), sort_keys=True))
    rows.append(dict(run=os.path.basename(rd), grp=hash(grp), policy=r["candidate"]["policy"], ra=r["candidate"].get("replace_at"),
                     first=first, t_end=r["windows"]["t_end_s"], wall=t["wall_s"], spot=a["spot_fraction"]))
d = pd.DataFrame(rows)
d["first"] = d["first"].fillna(d.t_end)
print("runs", len(d), "groups", d.grp.nunique())
print("first-notice time / t_end quantiles:", (d["first"] / d.t_end).quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
print("runs with spot_fraction 0:", (d.spot == 0).sum())
g = d.groupby("grp").agg(n=("run", "count"), pref=("first", "min"), t_end=("t_end", "first"), wall=("wall", "mean"))
saved = ((g.n - 1) * g.pref / g.t_end * g.wall).sum()
print("group size dist", g.n.value_counts().to_dict())
print("total wall h", d.wall.sum() / 3600, "saved by prefix sharing h", saved / 3600, "frac", saved / d.wall.sum())
