# SpotHedge traces vs SpotLab's environment model

Status: analysis complete. No simulator behaviour changed. The proposals in §6 were put to the owner. **Decisions (2026-12-06):** multi-zone placement is wanted, so changes 1–3 (P1 regional pool hierarchy, P2 region-coupled availability, P3 pool-wipe severity) go with it, none built yet; change 4 (P4, slow hazard heterogeneity and age dependence) is **not approved**. P5 and P6 need no decision.
Script: `analysis/research/spothedge/` (`run.py` makes every table below; tests in `analysis/tests/test_spothedge.py`).
Data: SpotHedge artifact `MaoZiming/spothedge_ae@df02263` (`data/`), stored only under `data/raw/spothedge/` (no licence file; never committed).
Reproduce:

```
.venvs/tools/bin/python -m analysis.research.spothedge.run --data data/raw/spothedge/repo/data \
    --fit-dir data/env --skypilot data/raw/skypilot-repo --out data/figures/spothedge   # ~3 min, 6 workers
```

Evidence labels used below:
- **strong**: large effect, many events, robust to definitional choices;
- **moderate**: clear effect, but one trace, or collector semantics matter;
- **weak**: few events or a definition-dependent result.

Every trace is a 2022–24 V100 (AWS) or A100 (GCP) history covering 1.3–70 days. None says anything direct about current H100/B200 pools.

## 1. Conclusions

1. **Within a zone, losses cluster hard, and our model reproduces most of it** (strong).
   - Same-zone follow-on is reproduced. In AWS2 (16 nodes), P(a second loss in the same 5-min tick or the next | a loss tick) is 0.84–0.97. The paper says 83–97%; we get 84/87/97% per zone.
   - The pooled-shape model, with h calibrated per zone, gives 0.85 [0.80, 0.91]. It also matches the fraction of losses in multi-loss bursts (0.98–1.00).
2. **The model misses two within-zone features** (moderate):
   - **Whole-pool wipes.**
     - Traces: 12–48% of AWS2 loss ticks take all 16 nodes at once (17 / 44 / 48 ticks).
     - Model: 0–13%. It spreads a burst over consecutive ticks: P(a loss in the next tick | a loss tick) is 0.35–0.47, against 0.03–0.14 observed.
     - Reading: severity is not at its floor at N = 16. The 4-node fits could not identify this (data/env/README: within-bin severity is unidentified for k ≤ 4).
   - **Hazard falls with instance age.**
     - Traces: the per-instance hazard drops 10–50× from the 10–30 min age bin (20–55/day) to more than 10 h (0.4–1.8/day). This holds under every victim-identity rule.
     - Model: flat after about 30 min. Applying the same reconstruction to simulated counts recovers the model's flat curve, so the trace decline is not a reconstruction artifact.
     - Cause: quiet spells (fleet at target) are heavy-tailed (median 0.3–2.6 h, max 15–87 h). The model's calm sojourn is exponential with a mean of about 3 h.
     - SkyNomad reports the same qualitative decline for GCP H100.
3. **Across zones, correlation is mostly regional and mostly about availability, not kill timing** (strong for direction, moderate for magnitude).
   - **Same-region pairs:**
     - A loss in zone A is followed within ±5 min by a loss in zone B 1.4–13× more often than under a circular-shift null (median about 3×).
     - The live-count / availability series correlate at 0.25–0.70.
   - **Cross-region pairs:**
     - Co-occurrence is mostly at the null: median lift 0.8–1.15.
     - Series correlation is 0.0–0.27.
     - Exception: us-east-1 ↔ us-east-2, with lift 1.8–2.9 (p < 0.05) in AWS3.
   - **Instantaneous kill correlation is small even within a region** (per-tick loss r ≤ 0.25). Most of the dependence is in shared multi-hour "empty" periods.
4. **Whole-region unavailability is reproduced and is 2–3× (up to 33×) what independence predicts** (strong).
   - **AWS2 us-west-2:** both zones empty 33.4% of the time. The paper says 33.1%; the independence product is 17%.
   - **AWS3:** all zones of a region unobtainable 28.7% (us-east-1, 4 zones; independent 10%), 19.4% (us-east-2; 7.6%) and 3.9% (us-west-2; 0.12%).
   - **All 9 zones in 3 regions:** unobtainable together only 0.8% of the time. That is the paper's 99.2% multi-region availability.
5. **Model consistency verdict.** The common-shock model is consistent with *within-zone clustering* and *cross-region independence*. At ρ ≈ 0.5·ρ_max it is also consistent with *same-region kill co-occurrence*. It is not consistent with *same-region joint unavailability*:
   - **The shortfall:** no ρ or shared-chain setting gives series correlation above about 0.35 (observed 0.40–0.70). The joint-empty excess stays at most about 1.4× independence in AWS2 (observed 2×).
   - **Why:** availability windows are per pool and short (median 30 min), and ρ couples kill times, not outages.
   - **What does match:** the per-zone marginal empty fraction. For AWS2 the model gives 0.31–0.44 against 0.37–0.41 observed, out of sample, with h calibrated only to the loss rate.
6. **For multi-zone placement:**
   - Spreading replicas across zones of one region removes most simultaneous *kills*: P(co-loss within ±5 min) falls from 0.6–0.97 in the same zone to 0.08–0.27 in another zone of the region.
   - It removes much less *replacement unavailability*: a 4-zone spread in us-east-1 still had nowhere to relaunch 29% of the time.
   - Cross-region spreading gives near-independence for both.
   - Defensible sweep: same-region ρ ∈ [0, ρ_max] with 0.5·ρ_max central; cross-region ρ ∈ [0, 0.25·ρ_max] with 0 central.
   - Joint unavailability needs its own regional coupling (§6, P2). Without it, ρ = 0 is optimistic for same-region spreads, and even ρ_max understates joint outages.

## 2. The traces

| Group (paper) | Values | Zones | N | Tick | Length | Source overlap |
|---|---|---|---|---|---|---|
| AWS1 | live count 0–4 | us-east-1f, us-east-2a, us-west-2c | 4 | 300 s | 11.0 d | **Subset of the SkyPilot 4-node trace our model is fitted on:** 1f ticks [0, 3156), 2a/2c ticks [1975, 5131). In-sample for us. |
| AWS2 | live count 0–16 | us-east-2b, us-west-2a, us-west-2c | 16 | 300 s | 11.3–11.4 d | SkyPilot `availability/16-node/aws-08-27-2023`: 2b identical; 2a/2c ticks [1462, 4736). We held it but had not used it. Out-of-sample. |
| AWS3 | binary obtainable 0/1 | 9: us-east-1{a,c,d,f}, us-east-2{a,b}, us-west-2{a,b,c} | 1 | **300 s here, 195 s in SkyPilot** | 70 d (or 45.5 d) | Byte-identical data to SkyPilot `availability/1-node/aws-02-15-2023`. Out-of-sample. |
| GCP1 | live count 0–4 | asia-northeast1-a, europe-west4-a, us-central1-{a,b}, us-east1-b, us-west1-b | 4 | 150 s | 1.34 d | New. File label `a100_40gb_8`; the paper says a2-ultragpu-4g. |

**What a value means.**
- The paper (§5.2) says each value is "the number of preemptions experienced". The data contradict this:
  - values never exceed the fleet size and sit at it for long runs;
  - increases equal decreases (AWS1 1f 163/164, AWS2 2b 910/910);
  - relaunches come in partial steps.
- The artifact's simulator reads the value as the number of obtainable spot instances (`utils/utils.py::num_available_spot`), with AWS3's 1 mapped to unlimited.
- So we read AWS1/2 and GCP1 as **live counts of a keep-alive collector that relaunches** (the paper's Fig. 3 caption says the same), and AWS3 as **launch-probe obtainability**.
- AWS2 sits in SkyPilot's `availability/` folder but behaves like a keep-alive trace.
- Net counts hide a loss and relaunch inside one tick, so every loss count is a lower bound.

**Other ambiguities.**
- **Path matching:** the artifact's loader keys on path substrings (`"4"`, `"16"`, `"2-month"`) that the published `AWS1..3` directory names do not contain.
- **Cross-zone alignment:** within AWS1 and AWS2 it is the artifact authors' choice (files carry no timestamps). AWS1 us-east-1f is offset from 2a/2c, which may be why its cross-zone co-occurrence is null; it is cross-region in any case.
- **AWS3 tick:** 300 s vs 195 s scales rates and durations by 0.65. It does not affect fractions or correlations.
- **Zone count:** the paper's correlation figure says 8 zones, while the data has 9.

**Data artifacts.**
- **GCP1 collector outage (suspected):** at tick 237, asia-northeast1-a, us-central1-a and us-central1-b (two regions) all drop to 0 together and all return 32 ticks later. Independence predicts 0.08 such coincident pairs in the whole trace. We forward-fill those ticks; the unmasked numbers are in `tables.md`.
- **us-east1-b** is empty for the whole GCP1 trace.
- **us-west1-b** flaps between 1 and 2 instances, which looks like a capacity cap, not preemptions.
- **Overall:** GCP1 has 0–36 losses per zone over 32 h. It is **weak** evidence for everything.

## 3. Reproducing the paper's numbers

| Paper claim | Our reproduction | Match? |
|---|---|---|
| AWS (16 × p3, 3 zones): after a preemption another follows within 5 min in 83–97% | Per loss tick, P(≥2 lost in that 5-min tick, or a loss in the next tick): **0.87 / 0.84 / 0.97**. Same-tick only: 0.87 / 0.82 / 0.95. Per lost instance: 0.98–1.00. Later ticks only: 0.03–0.14. | **Yes** under the per-loss-tick, same-tick-counts definition. The number is definition-sensitive (0.03–1.00). |
| GCP a2-ultragpu (4 × 6 zones): 34–95% of the time others in the zone are preempted within 150 s | Per lost instance, same tick: 0.28 / 0.55 (us-central1-a/b, raw), 0.14 / 0.38 (outage masked), 0 (us-west1-b). The other zones have 0–3 losses. | **No.** The best case is 0.55 on 11 losses. The paper's definition is not stated, and the published trace may not be the one used. Weak. |
| Little to no cross-region correlation; intra-region groups {east-1a,c,d,f}, {east-2a,b}, {west-2a,b} | Same-region series r 0.25–0.59 (AWS3), cross-region 0.03–0.27. Loss co-occurrence lift same-region median 3.05, cross-region 1.15. | **Yes** qualitatively. We also find west-2c in the west-2 group, and a weak us-east-1 ↔ us-east-2 link. |
| All zones of a region unavailable 33.1% of the time (AWS2) | us-west-2 (2a and 2c) both empty **33.4%** of ticks. Both below target: 36.3%. | **Yes.** |
| Single zone → multi-region availability 68.2% → 99.2% (V100, AWS3) | Any of the 9 zones obtainable: **99.2%**. Single zones 17–90% (the paper's 68.2% is not a single-zone value we can identify). | **Yes** for the multi-region figure. |

## 4. Trace statistics

### 4.1 Same-zone follow-on and bursts

| Group | Zone | Loss ticks | Follow-on (tick, same-tick counts, ≤ next tick) | Independent null | Frac. losses in multi-loss bursts | Loss ticks taking all N |
|---|---|---|---|---|---|---|
| AWS1 | us-east-1f | 110 | 0.57 | 0.11 | 0.83 | 2 |
| AWS1 | us-east-2a | 30 | 0.30 | 0.02 | 0.53 | 0 |
| AWS1 | us-west-2c | 133 | 0.72 | 0.07 | 0.92 | 6 |
| AWS2 | us-east-2b | 136 | 0.87 | 0.40 | 0.98 | 17 |
| AWS2 | us-west-2a | 103 | 0.84 | 0.39 | 0.99 | 44 |
| AWS2 | us-west-2c | 99 | 0.97 | 0.42 | 1.00 | 48 |
| GCP1 | us-central1-a (masked) | 19 | 0.05 | 0.05 | 0.14 | 0 |
| GCP1 | us-west1-b | 36 | 0.11 | 0.14 | 0.22 | 0 |

How to read it:
- Clustering at 4 and 16 nodes far exceeds independence. AWS2 losses are mostly fleet collapses: mean burst 7–12 of 16; P(burst ≥ N/2) 0.33–0.78.
- GCP1 losses in this short trace look independent (weak).

### 4.2 Cross-zone

| Relation | Pairs | P(loss in B within ±5 min \| loss in A) | Lift vs shift null | Series r |
|---|---|---|---|---|
| Same zone (for scale: §4.1) | — | 0.30–0.97 | — | — |
| Other zone, same region (AWS2 west-2; AWS3) | 1 + 10 | 0.19–0.22; median 0.13 (0.02–0.30) | 2.4–3.0; median 3.05 (0.55–13) | 0.70; 0.25–0.59 |
| Other region (AWS1, AWS2, AWS3) | 3 + 2 + 26 | median 0.06 / 0.09 / 0.04 | median 0.8 / 0.87 / 1.15 (0.5–3.0) | ≤ 0.27 (AWS1 1f–2a 0.55; see the alignment caveat) |

- Per-tick loss correlation is ≤ 0.25 even within a region, and loss counts per hour correlate ≤ 0.40 (AWS2 west-2) or ≤ 0.35 (AWS3).
- The large correlations are in the *series*, which are dominated by long empty / unobtainable periods.

### 4.3 Whole-region unavailability

| Trace | Region | Zones | All empty | Independent product | Ratio |
|---|---|---|---|---|---|
| AWS2 | us-west-2 | 2 | 0.334 | 0.170 | 2.0 |
| AWS3 | us-east-1 | 4 | 0.287 | 0.100 | 2.9 |
| AWS3 | us-east-2 | 2 | 0.194 | 0.077 | 2.5 |
| AWS3 | us-west-2 | 3 | 0.039 | 0.0012 | 33 |
| AWS3 | all 3 regions | 9 | 0.0079 | 9e-6 | — |
| GCP1 | us-central1 | 2 | 0.003 | 0.0003 | (weak) |

### 4.4 Lifetimes and hazard by age

Instance identities are reconstructed from net counts. The victim is the oldest, a random, or the newest live instance; for AWS1 and AWS2 the three rules agree to within about 25% from 10 min to 30 h, and all show the decline (GCP1 diverges; weak). Values are hazard per instance-day, pooled over each group's zones, random rule:

| Group | <10 m | 10–30 m | 30 m–1 h | 1–3 h | 3–10 h | 10–30 h | >30 h | KM median lifetime |
|---|---|---|---|---|---|---|---|---|
| AWS1 | 6.7 | 20.4 | 11.7 | 9.6 | 4.4 | 1.8 | 0.66 | 1.2–1.7 h |
| AWS2 | 5.7 | 55.6 | 21.5 | 12.8 | 4.0 | 1.7 | 0.45 | 0.4–0.6 h |
| GCP1 (weak) | 41.8 | 33.9 | 12.4 | 6.1 | 4.0 | 1.3 | 0 | 0.2–6.5 h |

- The <10 min bin is depressed by tick granularity: an instance launched and killed inside one tick is invisible. The model's reconstruction shows the same dip (§5.1).
- Quiet spells (fleet at target) have a median of 0.3–2.6 h, p90 2–29 h and max 15–87 h.
- AWS3 obtainable spells: median 0.5–1.9 h, mean 1.1–15 h. Unobtainable spells: median 0.6–1.1 h, mean 1.2–5.5 h (300 s tick; ×0.65 for 195 s).
- SkyNomad (GCP H100, 13 zones, 16-instance gang; paper only) reports gang median lifetimes from under 1 h to over 20 h by zone, and a hazard that falls with age. Our trace medians (0.4–1.7 h, single instances, V100) sit at the low end of that bracket. The direction agrees.

## 5. The model on the same footing

**Method.**
- **Simulator:** `model_sim.py` is a Python oracle of the Rust `RegimeCompound` (per-pool C/T chains, market shocks with ρ_p, optional shared chain) plus the `Windowed` availability model:
  - trigger p = 1 − (1 − f)^4, no_extend;
  - durations from the 224 pooled T1 spells (median 30 min, mean 1.79 h);
  - relaunch at the kill or at the window end, live 150 s later.
- **Rates:** solved by `tools.env.model`, the same code the fits use.
- **Unit test:** recovers h for a fully exposed fleet.
- **Not CRN-identical with Rust:** `spotlab-refstats` reports r_k, age at kill and realized hazard, but not kill times, so it cannot produce these statistics.
- **Matching:** each trace zone is simulated with its N, tick and length, and observed exactly as the collector would (net counts at ticks).
- **h:** calibrated so the simulated loss per live node-day matches the zone. This makes the comparison a **shape** test. AWS1 rows also use each AZ's own fit at its fitted h (in-sample).
- **Shapes:** the pooled shape and the three per-AZ shapes, the sweep points of arch §12.3.
- **Replications:** 30 per cell for §5.1 and 15 for §5.2. Bands are 5–95%.

### 5.1 Within-zone (observed | model median [5%, 95%], pooled shape unless noted)

| Zone | Follow-on (as §4.1) | Next-tick only | Multi-loss frac. | P(loss tick takes all N) | Frac. empty | Mean quiet spell (h) |
|---|---|---|---|---|---|---|
| AWS1 us-east-1f (own fit, h = 19) | 0.57 \| 0.55 [0.47, 0.59] | 0.34 \| 0.24 [0.18, 0.28] | 0.83 \| 0.80 [0.74, 0.85] | 0.02 \| 0.03 [0.01, 0.07] | 0.60 \| 0.45 [0.22, 0.66] | 1.9 \| 1.6 [1.3, 1.9] |
| AWS1 us-west-2c (own fit, h = 9.8) | 0.72 \| 0.68 [0.63, 0.75] | 0.38 \| 0.18 [0.11, 0.24] | 0.92 \| 0.90 [0.85, 0.93] | 0.05 \| 0.14 [0.09, 0.24] | 0.21 \| 0.30 [0.11, 0.56] | 3.1 \| 3.5 [2.7, 4.5] |
| AWS2 us-east-2b | 0.87 \| 0.85 [0.82, 0.91] | 0.03 \| 0.45 [0.41, 0.49] | 0.98 \| 0.99 | 0.12 \| 0.02 [0.00, 0.04] | 0.37 \| 0.38 [0.15, 0.63] | 1.7 \| 2.5 [2.1, 2.9] |
| AWS2 us-west-2a | 0.84 \| 0.85 [0.80, 0.88] | 0.14 \| 0.42 [0.38, 0.47] | 0.99 \| 0.99 | 0.43 \| 0.02 [0.01, 0.04] | 0.41 \| 0.35 [0.15, 0.50] | 2.2 \| 2.4 [2.0, 2.9] |
| AWS2 us-west-2c | 0.97 \| 0.86 [0.81, 0.89] | 0.06 \| 0.43 [0.38, 0.47] | 1.00 \| 0.99 | 0.48 \| 0.03 [0.01, 0.05] | 0.41 \| 0.31 [0.21, 0.53] | 2.2 \| 2.3 [1.9, 2.9] |
| AWS2 us-west-2c, us-west-2c shape | 0.97 \| 0.88 [0.84, 0.94] | 0.06 \| 0.35 [0.31, 0.42] | 1.00 \| 1.00 | 0.48 \| 0.13 [0.06, 0.18] | 0.41 \| 0.42 [0.18, 0.61] | 2.2 \| 2.9 [2.2, 3.5] |
| GCP1 us-central1-a (weak) | 0.05 \| 0.66 [0.50, 0.87] | 0.00 \| 0.26 | 0.14 \| 0.91 | 0.00 \| 0.13 | 0.10 \| 0.30 | — |

**What fits.**
- Follow-on probability, multi-loss fraction, and the empty fraction.
- The empty fraction is an out-of-sample check of the T1 windows for AWS2.
- Mean quiet-spell length.
- The us-east-1f and us-west-2c shapes behave like pooled.
- The us-east-2a shape under-clusters at N = 16: follow-on 0.59, multi-loss 0.86. Treat it as the low-clustering end of the sweep.

**What does not fit.**
- **Collapse timing.** The traces lose a pool within one tick and then nothing (next-tick 0.03–0.14). The model's T-regime spreads losses over 3–4 ticks.
- **Whole-pool wipes:** observed 12–48% of loss ticks, model ≤ 13%.
- **Hazard by age.**
  - The model's exact lifetimes give a high hazard for fresh instances (52–57/day under 10 min, as replacements launch into a turbulent period).
  - After that the model is flat (7–8/day from 30 min to 10 h); the traces fall from 20–55 to under 2.
  - The reconstruction applied to simulated counts reproduces the model's flat curve, so the difference is real.
  - Every per-AZ shape is flat too, including us-east-2a with its 28 h cycle: κ = 71 leaves the calm regime too lethal.
- **GCP1** shows no clustering, but it is 32 h with ≤ 36 losses per zone and a capacity-flapping zone. It neither supports nor refutes the model.

### 5.2 Cross-zone and joint unavailability (pooled shape; median over reps of the per-pair median)

Model ρ_p = x · min(1, h_p / h_M), with h_M = max h_p unless noted.

**AWS2 us-west-2 (2 zones, N = 16)**

| Config | Lift ±5 min | Series r | Loss r per hour | All empty | Independent product |
|---|---|---|---|---|---|
| **observed** | 2.68 | 0.70 | 0.40 | **0.334** | 0.170 |
| ρ = 0 (default) | 0.89 | 0.05 | 0.03 | 0.11 | 0.13 |
| ρ = 0.5 max | 2.18 [1.67, 3.25] | 0.14 | 0.15 | 0.25 | 0.22 |
| ρ = max | 5.92 | 0.27 | 0.52 | 0.13 | 0.14 |
| ρ = max, shock-coupled windows | 6.38 | 0.27 | 0.60 | 0.13 | 0.10 |
| ρ = 1, h_M = min h_p, coupled windows | 4.65 | 0.20 | 0.45 | 0.19 | 0.18 |
| shared regime chain, ρ = 0 | 6.00 | 0.24 | 0.56 | 0.18 | 0.14 |

**AWS3 us-east-1 (4 zones, probes = "not in a window")**

The h of each zone is calibrated to its unobtainable fraction (h = 641 for us-east-1a, which is 83% unobtainable: the windows saturate).

| Config | Lift | Series r | Loss r per hour | All empty | Independent product |
|---|---|---|---|---|---|
| **observed** | 2.21 | 0.40 | 0.07 | **0.287** | 0.100 |
| ρ = 0 | 0.99 | 0.01 | 0.00 | 0.06 | 0.06 |
| ρ = 0.5 max | 2.22 | 0.08 | 0.08 | 0.21 | 0.17 |
| ρ = max | 5.89 | 0.15 | 0.26 | 0.15 | 0.06 |
| ρ = 1, h_M = min h_p, coupled | 2.48 | 0.06 | 0.10 | 0.17 | 0.14 |
| shared chain, ρ = 0 | 5.72 | 0.14 | 0.24 | 0.15 | 0.07 |

**Reading.**
- **Kill co-occurrence and hourly loss correlation:** ρ ≈ 0.5·ρ_max reproduces both cases (lift 2.2 vs 2.2–2.7). ρ_max and a shared regime chain overshoot the lift by about 2×.
- **Series correlation:** no configuration reaches it (≤ 0.35 vs 0.40–0.70).
- **Joint "all empty" excess:** no configuration reaches it either. The model gives at most 1.4× (AWS2) or about 2.5× in the ρ_max case for AWS3, where the marginals themselves drop. Observed: 2.0× and 2.9×.
- **Where the cross-zone dependence lives:** mostly in long, shared outages, which our per-pool windows cannot couple. Per-pool marginal outage fractions are fine (§5.1).

## 6. Recommendations

No behaviour changes are made here. Each proposal is a design change for the owner.

- **P1. Regional pool hierarchy for ρ** (needed for multi-zone placement).
  - **Problem:** today there is one market for all pools, so any ρ > 0 couples cross-region pairs as strongly as same-region pairs. The data say they differ.
  - **Change:** add a per-region market (pool → region from the zone name) with its own ρ_region, plus the global market with ρ_global.
  - **Default ranges:**
    - ρ_region / ρ_max ∈ {0, 0.25, **0.5**, 1}. 0.5 matches AWS2/AWS3 lift; 1 is the stress case.
    - ρ_global / ρ_max ∈ {**0**, 0.1, 0.25}. 0.25 covers the us-east-1 ↔ us-east-2 link.
  - Keep h_p fixed while sweeping (arch §5.2). Evidence: strong for direction, moderate for values (pooled shape; V100 2023).
- **P2. Region-coupled availability.**
  - **Problem:** joint outages are 2–3× independence and last hours, and they are the main reason a same-region spread fails. Shock-coupled windows do not produce them.
  - **Change (preferred):** a region-level outage process: a regional episode opens windows in every pool of the region, with durations drawn from the AWS3 unobtainable spells. The current per-pool T1 windows stay alongside.
  - **Calibration targets:**
    - joint-empty / independent ratio 2–3;
    - same-region obtainability r ≈ 0.4–0.6 (AWS3);
    - us-west-2 (AWS2) both-empty ≈ 0.33.
  - **Sensitivity until then:** report multi-zone results under "windows independent" vs "windows region-coupled (shared trigger and duration across the region)". Label the first as optimistic.
  - Evidence: strong (three regions in two traces, plus the paper).
- **P3. Severity: add a pool-wipe component**, refitted with AWS2 (N = 16 identifies it).
  - **Problem:** 12–48% of AWS2 loss ticks take all 16 nodes, and bursts last one tick.
  - **Change:** a two-component severity, f ~ w·δ(≈1) + (1 − w)·Beta(m, c) per regime, or a fitted Beta with large mean in T. Make it a sweep axis with w ∈ {0, 0.2, 0.5}.
  - **Impact:** matters for pools holding many of our instances (large DP fleets in one zone); minor at 1–4 instances per pool. Spreading across zones directly hedges this.
  - Evidence: moderate. One trace; the collector may also tear down and relaunch.
- **P4. Slow hazard heterogeneity / age dependence.**
  - **Problem:** quiet periods are heavy-tailed (up to 87 h), so the hazard falls 10–50× with instance age. SkyNomad agrees in direction.
  - **Change (option a, preferred, stays exogenous):** K = 3 regimes, adding a slow "quiet" regime with mean sojourn of tens of hours.
  - **Change (option b):** the arch §5.2 T2 "age-dependent" victim mapping, e.g. hazard ∝ age^(−β). This is endogenous to instance age; keep it as a robustness alternative.
  - **Why it matters:**
    - it raises the relative risk of fresh replacements (recovery cascades);
    - it lowers the risk for long-lived replicas;
    - it changes the value of rebalancing and migration.
  - Evidence: moderate. The decline holds under all identity rules, but net counts are lower bounds.
- **P5. Sweep and label hygiene** (no code change):
  - Keep h as the primary axis. Out of sample, the calibrated fully exposed h for AWS2 is 31–53 per instance-day (pooled shape), so the 1e-3–30 sweep should keep its upper end at 30 or above.
  - Report same-zone vs same-region vs cross-region placements separately, and do not call ρ = 0 "realistic" for same-region spreads.
  - Label the cross-zone ρ as "calibrated to 2022–23 V100 co-occurrence".
- **P6. Tooling** (small, no behaviour change): let `spotlab-refstats` optionally emit kill times per pool. These statistics could then be computed on the Rust process directly instead of on the Python oracle.

## 7. How much does spreading help? (for the placement feature)

With the evidence above, for replicas spread one per zone:

| Placement | Simultaneous loss of another replica within ±5 min | Nowhere to relaunch (all chosen zones out) |
|---|---|---|
| All in one zone | 0.3–0.97 (higher for bigger fleets) | single-zone empty fraction, 0.1–0.83 |
| One per zone, same region | 0.02–0.30 (median 0.13) | 0.04–0.33, which is 2–33× the independence product |
| One per zone across 2–3 regions | 0.01–0.10 (median 0.04–0.09) | ≈ product of marginals (9 zones in 3 regions: 0.8%) |

- **Expected result in the model:**
  - with P1 at ρ_region = 0.5·ρ_max, same-region spreading should cut correlated-kill exposure about 3–5× against one zone;
  - with P2, it should still leave a large residual of replacement unavailability;
  - cross-region spreading should cut both by an order of magnitude more.
- **This is a hypothesis.** "Correlated shocks are what hurt" remains to be tested (AGENTS.md).
- **Sweep bracket:** same-region ρ ∈ [0, ρ_max] (central 0.5); cross-region ρ ∈ [0, 0.25·ρ_max] (central 0).
- **SkyNomad bracket.** Zone medians spanning under 1 h to over 20 h argue for sweeping per-zone h over at least 20× within one placement, i.e. heterogeneous h_p across the chosen zones, not one h. A falling hazard with age supports P4. Its finding that "simultaneous preemptions across regions are rare" supports ρ_global ≈ 0. Paper only; no data.
