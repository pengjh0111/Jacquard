// RUN: for m in qwen glm; do for n in 4 8; do %layer $m $n > %t.$m.$n || exit 1; jq-opt %t.$m.$n \
// RUN:   --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13 ranks=$n \
// RUN:   link=%jq_targets/link/nvlink.yaml" %tile --jq-tile-to-warp --jq-check-schedule=ops=%jq_ops \
// RUN:   > %t.warp || exit 1; FileCheck %s --check-prefix=WARP < %t.warp || exit 1; not jq-compile \
// RUN:   %t.$m.$n --gpu %jq_targets/gpu/sm90.yaml --link %jq_targets/link/nvlink.yaml --sms 13 \
// RUN:   --ranks $n --ops %jq_ops --output %t.cu 2>&1 | FileCheck %s --check-prefix=LEAVES || exit \
// RUN:   1; done; done
// WARP: warp.role @io warps(2)
// WARP: warp.role @feed warps(2)
// WARP: warp.role @compute warps(8)
// WARP: warp.do [@io, @feed, @compute] [@encode, @count]
// WARP: warp.do [@io] [@pull]
// WARP: verified
// LEAVES: missing leaf ops for sm90:
// LEAVES-SAME: copy hbm<peer> to hbm<self> e4m3
// LEAVES-SAME: count hbm<self> to hbm<peer> i32
// LEAVES-SAME: encode e4m3
// LEAVES-SAME: finish acc to hbm<peer> bf16
// LEAVES-SAME: mma e4m3 software scale

// RUN: sed 's/bulk_read, //' %jq_targets/link/nvlink.yaml > %t.link
// RUN: not jq-opt %t.qwen.4 --jq-attach-specs="gpu=%jq_targets/gpu/sm90.yaml sms=13 ranks=4 \
// RUN:   link=%t.link" %tile --jq-tile-to-warp --jq-check-schedule=ops=%jq_ops 2>&1 | FileCheck %s \
// RUN:   --check-prefix=R7
// R7: error: R7 @pull needs bulk_read
