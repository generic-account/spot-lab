"""SpotLab run planner and runner (arch §4.2, §10).

    python -m tools.planner plan      <experiment.toml> --out plans/<exp>
    python -m tools.planner calibrate <experiment.toml> --out plans/<exp>   (rate = "calibrate")
    python -m tools.planner run       plans/<exp> --runs runs/<exp>
"""
