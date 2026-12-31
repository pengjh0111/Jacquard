// RUN: for m in glm qwen; do for n in 8 4; do %layer $m $n > %t.$m.$n || exit 1; jq-opt %t.$m.$n \
// RUN:   --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13 ranks=$n \
// RUN:   link=%jq_targets/link/nvlink.yaml" %tile --jq-tile-to-warp --jq-check-schedule=ops=%jq_ops \
// RUN:   > %t.warp || exit 1; FileCheck %s --check-prefix=WARP < %t.warp || exit 1; jq-opt %t.warp \
// RUN:   --jq-warp-to-sched --jq-emit-cuda=output=%t.cu -o /dev/null || exit 1; FileCheck %s \
// RUN:   --check-prefix=CUDA < %t.cu || exit 1; done; done
// WARP: warp.role @io warps(2)
// WARP: warp.role @feed warps(2)
// WARP: warp.role @compute warps(8)
// WARP: warp.do [@io, @feed, @compute] [@encode, @count, @publish]
// WARP: warp.do [@io] [@pull]
// WARP: verified

// One flag per rank pair announces all that a phase wrote for other ranks. A pulled block is
// published once and waited for once per tile. The epilogue follows the pull through the pages, so
// the row origins need no event.
// CUDA: void f3(
// CUDA-NEXT: Context c(smem
// CUDA-NEXT: c.setRole(0,64);
// CUDA-NEXT: c.raise<[[RANKS:[48]]]>([[READY:[0-9]+]],
// CUDA-NEXT: c.waitAll<[[RANKS]]>([[READY]],
// CUDA-NEXT: fence.proxy.async.global
// CUDA: jq::l2::mem::Pull
// CUDA-NEXT: jq::l0::named_bar_sync(
// CUDA-NEXT: c.signalPage([[BLOCK:[0-9]+]],1,
// CUDA-NEXT: }
// CUDA: void f4(
// CUDA: c.waitPage([[BLOCK]],1,0,1);
// CUDA-NEXT: fence.proxy.async.global
// CUDA-NEXT: #pragma unroll 1
// CUDA: void f6(
// CUDA: c.raise<[[RANKS]]>(

// Two roles share the first warpgroup. It changes its registers as a whole and splits afterwards.
// CUDA: void layer(
// CUDA: if(threadIdx.x<128) {
// CUDA-NEXT: jq::l0::regs_dec<{{[0-9]+}}>();
// CUDA-NEXT: if(threadIdx.x<64) f3(a,smem);
// CUDA-NEXT: else f4(a,smem);
// CUDA-NEXT: }
// CUDA-NEXT: else {
// CUDA-NEXT: jq::l0::regs_inc<{{[0-9]+}}>();
// CUDA-NEXT: f5(a,smem);

// The last schedule above is Qwen on four ranks. Combining in the same phase would wait for a flag
// that only the end of the phase raises.
// RUN: sed -z -e 's/@fc2\]) {/@fc2, @combine]) {/' \
// RUN:   -e 's/ *} {specialized}\n *warp.phase @drain over(\[@combine\]) {\n//' %t.warp > %t.early
// RUN: not jq-opt %t.early --jq-check-schedule=ops=%jq_ops 2>&1 | FileCheck %s --check-prefix=EARLY
// EARLY: error: R5 @combine needs a phase boundary after

// RUN: sed 's/bulk_read, //' %jq_targets/link/nvlink.yaml > %t.link
// RUN: not jq-opt %t.qwen.4 --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13 ranks=4 \
// RUN:   link=%t.link" %tile --jq-tile-to-warp --jq-check-schedule=ops=%jq_ops 2>&1 | FileCheck %s \
// RUN:   --check-prefix=R7
// R7: error: R7 @pull needs bulk_read

// RUN: %layer bf16 1 > %t.bf16
// RUN: not jq-compile %t.bf16 --gpu %jq_targets/gpu/sm100.yaml --sms 13 --ops %jq_ops \
// RUN:   --output %t.cu 2>&1 | FileCheck %s --check-prefix=LEAVES
// LEAVES: missing leaf ops for sm100:
// LEAVES-SAME: mma bf16
