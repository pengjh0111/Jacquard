#!/usr/bin/env bash
set -euo pipefail
# Both clean release trees need their own installed packages.
driver="$(pwd)/reports/m4.5/experiments/e1_latency/measure.py"
mkdir -p "$JQ_RESULTS/delta"
for release in m45a m46a m46b m45b
do
  if [[ "$release" == m45* ]]
  then
    (cd "$JQ_M45_TREE" && PYTHONPATH="bench:tests:$JQ_M45_PACKAGE" "$JQ_M45_PYTHON" "$driver" --out "$JQ_RESULTS/delta/$release.json")
  else
    PYTHONPATH=bench:tests python "$driver" --out "$JQ_RESULTS/delta/$release.json"
  fi
done
JQ_RESULTS="$JQ_RESULTS/delta" bash reports/m4.5/experiments/e3_ablate/run.sh profile
grid="$(pwd)/reports/m4.5/experiments/e3_ablate/profile.json"
(cd "$JQ_M45_TREE" && PYTHONPATH="bench:$JQ_M45_PACKAGE" "$JQ_M45_PYTHON" -m jqbench.ablate --grid "$grid" --out "$JQ_RESULTS/delta/profile45.jsonl")
python "$(dirname "$0")/delta.py" "$JQ_RESULTS/delta" > "$JQ_RESULTS/delta/table.md"
