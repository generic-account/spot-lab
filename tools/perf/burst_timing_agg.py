import json, sys, glob, os, tomllib, csv
out = csv.writer(sys.stdout)
out.writerow(["burst","task","worker","run","mode","itype","tp","ep","replicas","spot_frac","standby","policy","replace_at","copies","t_end","env","wall_s","sim_s","write_s","rss_mib","parquet"])
for burst in sys.argv[1:]:
    res = {}
    for l in open(os.path.expanduser(f"~/logs/burst/{burst}/results.jsonl")):
        x = json.loads(l); res[x["task"]] = x["worker"]
    for td in sorted(glob.glob(os.path.expanduser(f"~/logs/burst/{burst}/tasks/*"))):
        task = os.path.basename(td)
        for rd in sorted(glob.glob(f"{td}/out/runs/*")):
            tj = f"{rd}/timing.json"
            if not os.path.exists(tj): continue
            t = json.load(open(tj))
            try: r = tomllib.load(open(f"{rd}/run.toml", "rb"))
            except Exception: r = {}
            c = r.get("candidate", {}); a = c.get("aggregated", {})
            env = r.get("environment", {})
            envs = json.dumps(env, sort_keys=True)
            out.writerow([burst[:8], task, res.get(task), os.path.basename(rd), r.get("mode"), a.get("instance_type"), a.get("tp"), a.get("ep"), a.get("replicas"), a.get("spot_fraction"), a.get("standby"), c.get("policy"), c.get("replace_at"),
                          r.get("workload", {}).get("composition", {}).get("copies"), r.get("windows", {}).get("t_end_s"), envs,
                          t.get("wall_s"), t.get("sim_s"), t.get("outputs_write_s"), round(t.get("peak_rss_kib", 0)/1024, 1), int(os.path.exists(f"{rd}/requests.parquet"))])
