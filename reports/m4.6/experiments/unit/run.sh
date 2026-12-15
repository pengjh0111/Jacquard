#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../results"
python - <<'PY' > unit_fits.md
import json
import numpy as np
data=json.load(open("calibration_unit.json"))
assert not data["stamp"]["dirty"]
print("Source [calibration_unit.json](calibration_unit.json) with its command, clean commit and GPU stamp. Run experiments/unit/run.sh to regenerate.\n")
print("The last column identifies the largest residual component for each fit below 0.9. Repeat scatter is within a fixed page count. Systematic error compares mean duration at each depth to the fitted line. A change in the finish interval contributes to that error. Hardware causes remain unconfirmed.\n")
print("| Shape | R² | Residual ns min / p10 / p50 / p90 / max | Dominant term |")
print("|---|---:|---|---|")
for row in sorted(data["rows"], key=lambda r:r["r2"]):
    pages,times,tail=np.array(row["points"]).T
    err=times-row["command"]-row["page"]*pages-row["finish"]
    mean=np.array([err[pages==n].mean() for n in pages])
    term="repeat scatter" if np.linalg.norm(err-mean)>np.linalg.norm(mean) else "systematic depth error"
    if np.linalg.norm(err-(tail-row["finish"])) < np.linalg.norm(err)/2:
        term="variable finish interval"
    q=" / ".join(f"{v:.1f}" for v in row["residual_ns"])
    print(f'| {row["key"]} | {row["r2"]:.4f} | {q} | {term if row["r2"]<0.9 else ""} |')
PY
