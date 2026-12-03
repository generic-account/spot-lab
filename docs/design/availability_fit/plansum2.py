import json, sys, collections, tomllib, os
base = os.path.dirname(sys.argv[1])
rows = [json.loads(l) for l in open(sys.argv[1])]
seen = {}
for r in rows:
    if r["mode"] != "long_horizon":
        continue
    m = r["meta"]
    t = tomllib.load(open(os.path.join(base, r["toml"]), "rb"))
    h = t["environment"]["h_per_instance_day"]
    cand = t["candidate"]
    a = cand["aggregated"]
    k = (h, m["candidate_key"])
    seen[k] = dict(h=h, pol=cand.get("policy"), ra=cand.get("replace_at"), sf=a.get("spot_fraction"),
                   sb=a.get("standby"), it=a.get("instance_type"))
c = collections.Counter()
for k, v in seen.items():
    spot = "od" if v["sf"] == 0 else ("full" if v["sf"] >= 1 else "mixed")
    c[(v["h"], v["pol"], v["ra"], spot)] += 1
for k, v in sorted(c.items(), key=str):
    print(k, v)
c2 = collections.Counter()
for k, v in seen.items():
    fixed = (v["pol"] == "drain" and v["ra"] == "notice") or v["pol"] == "overprovision_fallback"
    c2[(v["h"], "fixed" if fixed else "other", "g6e" if v["it"].startswith("g6e") else "nog6e", "spot" if v["sf"] > 0 else "od")] += 1
for k, v in sorted(c2.items(), key=str):
    print(k, v)
