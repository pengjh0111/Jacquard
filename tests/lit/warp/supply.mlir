// RUN: jq-opt %inputs/internal.mlir %program --jq-tile-events --jq-tile-decompose --jq-choose-capabilities --jq-tile-to-warp >%t
// RUN: jq-opt %t --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.self" -o /dev/null
// RUN: sed 's/#warp<supply self>/#warp<supply delegate>/g' %t | jq-opt --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.delegate" -o /dev/null
// RUN: cmp %t.self/kernel.cu %t.delegate/kernel.cu
// RUN: %python -c 'import json,sys,pathlib as p; a,b=map(p.Path,sys.argv[1:]); x,y=[json.loads((d/"schedule.json").read_text()) for d in (a,b)]; assert set(x["runtime"]["tables"].pop("feed"))=={"self"} and set(y["runtime"]["tables"].pop("feed"))=={"delegate"} and x["runtime"]["tables"].pop("chain_fixed")!=y["runtime"]["tables"].pop("chain_fixed") and x["compile"]==y["compile"]; assert (a/"runtime.bin").read_bytes()!=(b/"runtime.bin").read_bytes()' %t.self %t.delegate
// RUN: sed 's/@chain0/@relabelled/g' %t | jq-opt --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.rename" -o /dev/null
// RUN: cmp %t.self/kernel.cu %t.rename/kernel.cu
// RUN: cmp %t.self/runtime.bin %t.rename/runtime.bin
// RUN: sed 's/impl @mma_step/impl @worker/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=GROUP
// GROUP: registry participant_warps or handoff mismatch
// RUN: sed 's/#warp<shape row>/#warp<shape share_weight>/' %t | not jq-opt 2>&1 | FileCheck %s --check-prefix=PAIR
// PAIR: shape requires matching collective and pair self supply
// RUN: sed -E 's/split [0-9]+ snap/split 0 snap/' %t | not jq-opt --jq-warp-workers --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=PTR
// PTR: split or snap pointer disagrees with schedule
// RUN: sed '/warp.worktype .* chain /s/T = "bf16"/T = "f16"/' %t | not jq-opt --jq-warp-workers --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=TYPE
// TYPE: warp.worktype.T
// RUN: jq-opt %t --jq-warp-workers > %t.ops
// RUN: sed '/warp.opcode .*worktype @feed/d' %t.ops | not jq-opt --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=FEED
// FEED: unbound feed worktype
// RUN: sed '/warp.opcode .*worktype @combine/d' %t.ops | not jq-opt --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=COMBINE
// COMBINE: unbound combine worktype
// RUN: sed '/warp.opcode .*worktype @control/d' %t.ops | not jq-opt --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=CONTROL
// CONTROL: unbound control worktype
// RUN: sed -E '/warp.mode /s/@chain0, //' %t | not jq-opt --jq-warp-workers --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=ELIGIBLE
// ELIGIBLE: inconsistent eligibility
// RUN: sed -E '/warp.mode /s/@combine[0-9]+, //g' %t | not jq-opt --jq-warp-workers --jq-warp-to-sched 2>&1 | FileCheck %s --check-prefix=NONE
// NONE: no capable executor
// RUN: sed -E '/warp.mode /s/@combine[0-9]+, //' %t | jq-opt --jq-warp-workers --jq-warp-to-sched --jq-emit-cuda="out-dir=%t.masked" -o /dev/null
// RUN: %python -c 'import struct,sys; d=open(sys.argv[1],"rb").read(); sys.exit(struct.unpack_from("<4I",d,48)!=(191,)*4)' %t.masked/runtime.bin
