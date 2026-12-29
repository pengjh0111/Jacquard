#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
: "${LAB:?fresh external lab directory}" "${CUDA_VISIBLE_DEVICES:?select an idle device}"
exp=reports/m5.3.1/experiments
export PYTHONPATH="$PWD/bench:$PWD/tests:$PWD/$exp"
[[ "$LAB" == /* && "$(realpath -m "$LAB")" != "$PWD/"* && ! -e "$LAB/qualification.json.xz" ]]
mkdir "$LAB/peers"
methods=$(python -c 'from qualification import BACKENDS; print(" ".join(BACKENDS))')
for method in $methods; do
    bash "$exp/peers/run.sh" --method "$method" --out "$LAB/peers/$method"
done
python -O "$exp/peers/catalog.py" --lab "$LAB/peers" --out "$LAB/qualification.json.xz"
bash "$exp/verify.sh" --catalog --results "$LAB/qualification.json.xz"
