// RUN: jq-opt %inputs/external.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile | FileCheck %s

// CHECK-NOT: @partials
// CHECK: jq_tile.layer @layer
// CHECK: jq_tile.buffer @x input abi(x) [tokens, 1024] bf16
// CHECK: jq_tile.buffer @out output abi(out) [tokens, 1024] bf16
// CHECK: jq_tile.buffer @topk_ids input abi(topk_ids) [tokens, 6] i32
// CHECK: jq_tile.buffer @topk_w input abi(topk_weights) [tokens, 6] f32
// CHECK: jq_tile.buffer @w13 weight [64, 512, 1024] bf16 {layout = #jq_graph.layout<gate_up_interleave, 8>, param = "jq_w13"}
// CHECK: jq_tile.buffer @w2 weight [64, 1024, 256] bf16 {layout = #jq_graph.layout<row_major>, param = "jq_w2"}
// CHECK: jq_tile.buffer @ws13 weight [1024, 1024] bf16 {layout = #jq_graph.layout<gate_up_interleave, 8>, param = "jq_ws13"}
// CHECK: jq_tile.buffer @ws2 weight [1024, 512] bf16 {layout = #jq_graph.layout<row_major>, param = "jq_ws2"}
// CHECK: jq_tile.buffer @h1 workspace [pairs, 256] bf16
// CHECK: jq_tile.buffer @h1s workspace [tokens, 512] bf16
// CHECK: jq_tile.buffer @staging workspace [pairs_plus_tokens, 1024] f32
// CHECK: jq_tile.route_plan @plan reads(@topk_ids)
// CHECK: jq_tile.family @shared_w13 domain(g : 8, tb : token_blocks) {
// CHECK: %0 = jq_tile.load_w @ws13 rows(g) k(all)
// CHECK: %1 = jq_tile.gather @x rows(dense[tb]) k(all)
// CHECK: %2 = jq_tile.mma %0, %1
// CHECK: %3 = jq_tile.epilogue swiglu %2
// CHECK: jq_tile.store %3, @h1s rows(dense[tb]) cols(g)
// CHECK: jq_tile.family @w13 domain(e : 64, g : 4, c : chains(e)) {
// CHECK: %0 = jq_tile.load_w @w13 rows(g) expert(e) k(all)
// CHECK: %1 = jq_tile.gather @x rows(csr_tokens[e, c]) k(all)
// CHECK: %2 = jq_tile.mma %0, %1
// CHECK: %3 = jq_tile.epilogue swiglu %2
// CHECK: jq_tile.store %3, @h1 rows(csr_slots[e, c]) cols(g)
// CHECK: jq_tile.family @shared_w2 domain(g : 8, tb : token_blocks) {
// CHECK: %0 = jq_tile.load_w @ws2 rows(g) k(all)
// CHECK: %1 = jq_tile.gather @h1s rows(dense[tb]) k(all)
// CHECK: %2 = jq_tile.mma %0, %1
// CHECK: %3 = jq_tile.epilogue identity %2
// CHECK: jq_tile.store %3, @staging rows(shared_rows[tb]) cols(g)
// CHECK: jq_tile.family @w2 domain(e : 64, g : 8, c : chains(e)) {
// CHECK: %0 = jq_tile.load_w @w2 rows(g) expert(e) k(all)
// CHECK: %1 = jq_tile.gather @h1 rows(csr_slots[e, c]) k(all)
// CHECK: %2 = jq_tile.mma %0, %1
// CHECK: %3 = jq_tile.epilogue identity %2
// CHECK: jq_tile.store %3, @staging rows(csr_pairs[e, c]) cols(g)
// CHECK: jq_tile.family @combine domain(t : token_tasks(16)) {
// CHECK: jq_tile.combine @staging, @topk_ids, @topk_w -> @out tokens(16) {shared}
