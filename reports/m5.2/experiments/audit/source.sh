#!/usr/bin/env bash
# Inspect the measured revision, including the disabled-observer and resource paths.
set -euo pipefail
test -z "$(git status --porcelain)"
printf 'command=bash reports/m5.2/experiments/audit/source.sh\ncommit=%s\ndirty=false\n' "$(git rev-parse HEAD)"
legacy='\b(H800|H100|132|131|3\.35e12|resetLastCTA)\b|active = groups - 1'
printf 'Excluded production literals and retired expressions\n%s\n' "$legacy"
git grep -nEi "$legacy" -- compiler/lib compiler/include lib/jq runtime/csrc python bench/calibrate scripts || test "$?" -eq 1
printf '\nRemaining constraints, selection and handoffs\n'
git grep -nE 'active = 1|active < groups|residentBytes =|mma_inflight", 1|expected version 4|expected schema 6|struct (LastArrival|CombineUnit)|borrow|__ballot_sync|validTokens|staticLoad|bank|counters.depart' -- \
  compiler/lib/Transforms/ChooseCapabilities.cpp compiler/lib/Support/{Capabilities,CostModel}.cpp \
  lib/jq/l1/counters.cuh lib/jq/l2/{ctrl/{expert,bootstrap},route/combine_unit,xform/partial}.cuh
printf '\nRuntime environment and occupancy checks\n'
git grep -nE 'cuOccupancy|SMs|compute capability|smem|cooperative' -- runtime/csrc/engine.cpp
printf '\nArchitecture and calibration keys\n'
git grep -nE 'sm_90a|sm90a|calibration_key' -- python/jacquard bench/calibrate scripts
