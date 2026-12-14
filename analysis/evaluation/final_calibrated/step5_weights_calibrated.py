import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import random
import numpy as np
import pandas as pd

from config import (
    RESULTS, WEIGHT_SETS, MAIN_WEIGHTS, SEED, N_RUNS,
    MEAN_READING_MIN, MEAN_INTERARRIVAL_MIN,
    HIGH_LOAD_INTERARRIVAL_MIN
)

from step3_simulation_calibrated import simulate, metrics, ci

folder = RESULTS / "validation_calibrated"

df = pd.read_csv(folder / "urgency_scores.csv")
thresholds = pd.read_csv(folder / "urgency_threshold.csv")

labels = df["label"].to_numpy()

high = dict(zip(
    thresholds["weights"],
    thresholds["high_threshold"]
))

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

        for w in WEIGHT_SETS:
            urg = df[f"urgency [{w}]"].to_numpy()

            wait = simulate(
                urg, arrivals, readings, "AI"
            )

            result = metrics(
                wait, readings, labels, urg, high[w]
            )

            for metric, value in result.items():
                rows.append({
                    "scenario": scenario,
                    "run": run + 1,
                    "weights": w,
                    "metric": metric,
                    "value": value
                })

        print(f"{scenario}: run {run + 1}/{N_RUNS}")

raw = pd.DataFrame(rows)

summary = []

for keys, group in raw.groupby(
    ["scenario", "weights", "metric"]
):
    mean, half = ci(group["value"].tolist())

    summary.append({
        "scenario": keys[0],
        "weights": keys[1],
        "metric": keys[2],
        "mean": round(mean, 3),
        "ci95_half_width": round(half, 3)
    })

summary = pd.DataFrame(summary)

output = folder / "weights_analysis_paired"
output.mkdir(exist_ok=True)

raw.to_csv(
    output / "weights_runs.csv", index=False
)

summary.to_csv(
    output / "weights_summary.csv", index=False
)

# Paired differences: alternative minus W1, matched by scenario, run and metric.
from scipy.stats import t as student_t
wide = raw.pivot(index=["scenario", "run", "metric"], columns="weights", values="value")
paired_rows = []
paired_summary = []
for w in WEIGHT_SETS:
    if w == MAIN_WEIGHTS:
        continue
    diff = (wide[w] - wide[MAIN_WEIGHTS]).rename("difference").reset_index()
    diff["alternative"] = w
    diff["reference"] = MAIN_WEIGHTS
    paired_rows.append(diff)
    for (scenario, metric), group in diff.groupby(["scenario", "metric"]):
        values = group["difference"].dropna().to_numpy()
        n = len(values)
        mean = float(np.mean(values)) if n else np.nan
        half = float(student_t.ppf(0.975, n-1) * np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        paired_summary.append({"scenario": scenario, "metric": metric,
            "alternative": w, "reference": MAIN_WEIGHTS, "n_pairs": n,
            "mean_difference": mean, "ci95_lower": mean-half, "ci95_upper": mean+half})
pd.concat(paired_rows, ignore_index=True).to_csv(output / "weights_paired_runs.csv", index=False)
pd.DataFrame(paired_summary).to_csv(output / "weights_paired_summary.csv", index=False)
print(pd.DataFrame(paired_summary).to_string(index=False))
print("\nSaved results in:", output)
