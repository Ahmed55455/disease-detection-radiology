import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import random
import numpy as np
import pandas as pd

from config import (
    RESULTS, MAIN_WEIGHTS, SEED, N_RUNS,
    MEAN_READING_MIN, MEAN_INTERARRIVAL_MIN,
    HIGH_LOAD_INTERARRIVAL_MIN
)

from step3_simulation_calibrated import simulate, metrics, ci

folder = RESULTS / "validation_calibrated"

df = pd.read_csv(folder / "urgency_scores.csv")
thresholds = pd.read_csv(folder / "urgency_threshold.csv")

labels = df["label"].to_numpy()
urg = df[f"urgency [{MAIN_WEIGHTS}]"].to_numpy()

high = float(
    thresholds.loc[
        thresholds["weights"] == MAIN_WEIGHTS,
        "high_threshold"
    ].iloc[0]
)

def simulate_capped(urg, arrivals, readings, k, cap):
    # All times are minutes; bonus is in urgency-score units.
    order = np.argsort(arrivals, kind="stable")
    waiting = []
    waits = np.zeros(len(urg))
    pos = 0
    now = 0.0
    while pos < len(order) or waiting:
        if not waiting and pos < len(order):
            now = max(now, arrivals[order[pos]])
        while pos < len(order) and arrivals[order[pos]] <= now:
            waiting.append(int(order[pos]))
            pos += 1
        if not waiting:
            continue
        j = max(range(len(waiting)), key=lambda j: (
            urg[waiting[j]] + min(k * (now - arrivals[waiting[j]]), cap),
            -arrivals[waiting[j]], -waiting[j]))
        i = waiting.pop(j)
        waits[i] = now - arrivals[i]
        now += readings[i]
    return waits

aging_rates = [0.001, 0.003, 0.005, 0.01]

aging_caps = [0.1, 0.25, 0.5]

scenarios = {
    "Normal load": MEAN_INTERARRIVAL_MIN,
    "High load": HIGH_LOAD_INTERARRIVAL_MIN
}

rows = []

for scenario, interarrival in scenarios.items():
    for run in range(N_RUNS):
        rng = random.Random(SEED + run)

        readings = np.array([
            rng.expovariate(1 / MEAN_READING_MIN)
            for _ in labels
        ])

        gaps = np.array([
            rng.expovariate(1.0)
            for _ in labels
        ])

        arrivals = np.cumsum(gaps * interarrival)

        strategies = {
            "FIFO": simulate(
                urg, arrivals, readings, "FIFO"
            ),
            "AI priority": simulate(
                urg, arrivals, readings, "AI"
            )
        }

        for k in aging_rates:
            adjusted = urg - k * arrivals

            strategies[f"AI + Aging {k}"] = simulate(
                adjusted, arrivals, readings, "AI"
            )

            for cap in aging_caps:
                strategies[f"AI + Aging {k} cap {cap}"] = simulate_capped(
                    urg, arrivals, readings, k, cap
                )

        for strategy, wait in strategies.items():
            result = metrics(
                wait, readings, labels, urg, high
            )

            for metric, value in result.items():
                rows.append({
                    "scenario": scenario,
                    "run": run + 1,
                    "strategy": strategy,
                    "metric": metric,
                    "value": value
                })

        print(f"{scenario}: run {run + 1}/{N_RUNS}")

raw = pd.DataFrame(rows)

summary = []

for keys, group in raw.groupby(
    ["scenario", "strategy", "metric"]
):
    mean, half = ci(group["value"].tolist())

    summary.append({
        "scenario": keys[0],
        "strategy": keys[1],
        "metric": keys[2],
        "mean": round(mean, 3),
        "ci95_half_width": round(half, 3)
    })

summary = pd.DataFrame(summary)

output = folder / "aging_analysis_capped"
output.mkdir(exist_ok=True)

raw.to_csv(
    output / "aging_runs.csv", index=False
)

summary.to_csv(
    output / "aging_summary.csv", index=False
)

print("\nHIGH LOAD RESULTS\n")

selected = summary[
    (summary["scenario"] == "High load") &
    (summary["metric"].isin([
        "mean wait, true COVID",
        "95th percentile wait, true Normal",
        "true disease labeled STANDARD: mean wait"
    ]))
]

print(selected.to_string(index=False))
print("\nSaved results in:", output)
