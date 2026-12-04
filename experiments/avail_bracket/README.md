# Pooled Stage 1 availability fit

Reproduce from the repository root with the tools environment and the shared data checkout.

```bash
DATA_CHECKOUT=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
"$DATA_CHECKOUT/.venvs/tools/bin/python" -m tools.env.fit_availability \
  "$DATA_CHECKOUT/data/raw/skypilot-repo" experiments/avail_bracket/params_pooled_v3.json
```

The fitting defaults are seed 7, 4,000 empirical resamples and 1,000 lognormal refits per set. Pooled empirical sampling uses every completed spell and includes right-censored spells at their elapsed length. The pooled hazard fit is a separate input used by the planner.

The empirical fit gives 224 spells, including two right-censored spells.
The median is 30 min, the completed-spell mean is 1.733 h, the mean with
censored elapsed lengths is 1.788 h, and the completed-spell p90 is 2.0 h.
These agree with §0 of the availability design. The observation is time to
net recovery on legacy SkyPilot V100 pools. Interpreting it as spot launch
unavailability and transferring it to modern GPU pools are assumptions.

## Input SHA-256 digests

Paths are relative to the shared checkout. The one-node traces contribute corroboration only.

```text
bfd67f8b3bfb267f3145e22ff1c52a036e0151ad2c3826f08d7668c54fd60dbe  data/raw/skypilot-repo/preemption/4-node/aws-08-03-2023/us-east-1f_v100_1.json
ce9eb00a1c6f49a77c5258e12363a5acc10a2180a793e99c10457fe47d0d7f47  data/raw/skypilot-repo/preemption/4-node/aws-08-03-2023/us-east-2a_v100_1.json
19548cb2e5ec120fb5e12a11203e0a22ee9d9387993cfbe909d8fea4e04fa400  data/raw/skypilot-repo/preemption/4-node/aws-08-03-2023/us-west-2c_v100_1.json
8405520cdc1f8327997709972c7fb7df63e28d320416223a65f94bc7115bb8c9  data/raw/skypilot-repo/preemption/1-node/aws-04-22-2023/us-east-1c_v100_1.json
05dd39a548ed2714d23c19188b5385051547cd3650d3327c2bee90be92893dbc  data/raw/skypilot-repo/preemption/1-node/aws-04-22-2023/us-east-1f_v100_1.json
6e9b7f7fec8be121ce94cc0e0e9d9a14dd57a5dcf6911388f49641f47a2bb064  data/raw/skypilot-repo/preemption/1-node/aws-04-22-2023/us-west-2b_v100_1.json
68ddceb31103227f62ec2ef3e8459e47810eb42b573a7b8e6d501885e073cd63  data/raw/skypilot-repo/preemption/1-node/aws-04-22-2023/us-west-2c_v100_1.json
31f3c09e206d7ca6fdff4f21ad2e85a6535ef4ba7f4f5f61ff8cb6135458bb24  data/env/fit_pooled.json
```

The generated `params_pooled_v3.json` SHA-256 is
`a5b4bec93bc0b36e3a125cd1c6e4c2ab2c2c83e7b02b626728286d80a97abbfe`.
