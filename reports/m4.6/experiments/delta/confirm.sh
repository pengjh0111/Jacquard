#!/usr/bin/env bash
set -euo pipefail
driver="$PWD/reports/m4.5/experiments/e1_latency/measure.py"
mkdir -p "$JQ_RESULTS"
for rev in 43bca98 2b45938 2b45938 43bca98 e444b7d 617ab5d 617ab5d e444b7d
do
  suffix=a
  if [[ -e "$JQ_RESULTS/$rev-a.json" ]]
  then
    suffix=b
  fi
  (cd "$JQ_ROOT/tree$rev"
   PYTHONPATH="bench:tests:$JQ_ROOT/pkg$rev" "$JQ_INTERPRETER" "$driver" --out "$JQ_RESULTS/$rev-$suffix.json")
done
