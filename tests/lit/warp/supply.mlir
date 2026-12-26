// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp >%t
// RUN: jq-opt %t --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.self" -o /dev/null
// RUN: sed 's/#warp<supply self>/#warp<supply delegate>/g' %t | jq-opt --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.delegate" -o /dev/null
// RUN: cmp %t.self/kernel.cu %t.delegate/kernel.cu
// RUN: %python -c 'import json,sys,pathlib as p; a,b=map(p.Path,sys.argv[1:]); x,y=[json.loads((d/"schedule.json").read_text()) for d in (a,b)]; assert set(x["runtime"]["tables"].pop("feed"))=={"self"} and set(y["runtime"]["tables"].pop("feed"))=={"delegate"} and x==y; assert (a/"runtime.bin").read_bytes()!=(b/"runtime.bin").read_bytes()' %t.self %t.delegate
// RUN: sed 's/@chain0/@relabelled/g' %t | jq-opt --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.rename" -o /dev/null
// RUN: cmp %t.self/kernel.cu %t.rename/kernel.cu
// RUN: cmp %t.self/runtime.bin %t.rename/runtime.bin
// RUN: sed 's/impl @mma_step/impl @worker/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=GROUP
// GROUP: registry participant_warps or handoff mismatch
// RUN: sed 's/#warp<shape row>/#warp<shape share_weight>/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PAIR
// PAIR: shape requires matching collective and pair self supply
