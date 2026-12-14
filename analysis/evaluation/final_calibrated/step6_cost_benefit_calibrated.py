import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from config import (
    APP_MODEL, CLASSES, COST_RATIOS,
    WEIGHT_SETS, PRED_DIR, RESULTS
)

from step2_threshold_calibrated import (
    load, best_threshold, rates
)

validation = load(
    PRED_DIR / f"{APP_MODEL}_val_probs_cal.csv"
)

test = load(
    PRED_DIR / f"{APP_MODEL}_test_probs_cal.csv"
)

sick_val = (validation["label"] != "Normal").to_numpy()
sick_test = (test["label"] != "Normal").to_numpy()

rows = []

for name in WEIGHT_SETS:

    col = f"urgency [{name}]"

    val_score = validation[col].to_numpy()
    test_score = test[col].to_numpy()

    for ratio in COST_RATIOS:

        threshold, _ = best_threshold(
            val_score, sick_val, ratio
        )

        flagged = test_score >= threshold

        result = rates(
            sick_test, flagged, ratio
        )

        row = {
            "weights": name,
            "cost_ratio_fn_fp": ratio,
            "high_threshold": threshold,
            **result,
            "HIGH_cases": int(flagged.sum()),
            "STANDARD_cases": int((~flagged).sum()),
            "HIGH_percentage": 100 * flagged.mean(),
            "test_cases": len(test)
        }

        for c in CLASSES:
            mask = test["label"].to_numpy() == c

            row[f"HIGH_share_{c}"] = (
                flagged[mask].mean()
            )

        rows.append(row)

summary = pd.DataFrame(rows)

output = RESULTS / "validation_calibrated" / "cost_benefit"
output.mkdir(parents=True, exist_ok=True)

summary.to_csv(
    output / "cost_benefit_summary.csv",
    index=False,
    float_format="%.6f"
)

print("\nCOST-BENEFIT ANALYSIS\n")
print(summary.to_string(index=False))

print("\nValidation cases:", len(validation))
print("Test cases:", len(test))
print("Total combinations:", len(summary))
print("\nSaved results in:", output)

