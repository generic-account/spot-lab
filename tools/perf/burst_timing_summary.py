import pandas as pd, json, sys
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
d = pd.read_csv(sys.argv[1])
d["hazard"] = d.env.str.extract(r'"h_per_instance_day": ([0-9.]+)').astype(float)
d["proc"] = d.env.str.extract(r'"process": \{"name": "([a-z_]+)"')
d["gpus"] = d.tp * d.ep.fillna(1) * d.replicas
d["speed"] = d.sim_s / d.wall_s
print("== per sweep")
print(d.groupby("burst").agg(n=("run","count"), wall_h=("wall_s", lambda x: x.sum()/3600), wall_mean=("wall_s","mean"), wall_p50=("wall_s","median"), wall_max=("wall_s","max"),
      speed_med=("speed","median"), rss_med=("rss_mib","median"), rss_max=("rss_mib","max"), write_sum_h=("write_s", lambda x: x.sum()/3600), write_med=("write_s","median"), parquet=("parquet","mean")))
print("== per sweep x mode x proc")
print(d.groupby(["burst","mode","proc"]).agg(n=("run","count"), wall_h=("wall_s", lambda x: x.sum()/3600), wall_med=("wall_s","median"), speed=("speed","median")))
print("== per sweep x worker")
print(d.groupby(["burst","worker"]).agg(n=("run","count"), wall_med=("wall_s","median"), speed=("speed","median")))
print("== wall vs shape (failure_free main sweeps, w1/w2 only)")
ff = d[(d.worker != "w0")]
print(ff.groupby(["burst","mode","itype","tp"]).agg(n=("run","count"), reps=("replicas","median"), gpus=("gpus","median"), wall_med=("wall_s","median"), rss=("rss_mib","median")).head(80))
print("== corr wall vs replicas / gpus by burst")
for b, g in d.groupby("burst"):
    print(b, g[["wall_s","replicas","gpus","hazard","copies","t_end"]].corr()["wall_s"].round(2).to_dict())
print("== hazard effect")
print(d.groupby(["burst","hazard"]).agg(n=("run","count"), wall_med=("wall_s","median"), wall_mean=("wall_s","mean")))
print("== write fraction")
w = d.dropna(subset=["write_s"])
print(len(w), (w.write_s.sum()/w.wall_s.sum()))
print("== policy (main)")
print(d.groupby(["burst","policy","replace_at"]).agg(n=("run","count"), wall_med=("wall_s","median")))
print("== copies / t_end distinct"); print(d.groupby("burst")[["copies","t_end"]].agg(lambda x: sorted(set(x.dropna()))))
