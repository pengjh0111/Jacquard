// RUN: jq-opt %inputs/internal.mlir --jq-attach-specs="calibration=%inputs/calibration_synthetic.json target=%jq_targets/sm90a.yaml device=%inputs/device_cc90_132sm.json policy=%jq_policy ops=%jq_ops" --jq-graph-normalize --jq-graph-layout --jq-graph-to-tile | jq-opt | FileCheck %s

// CHECK: jq_tile.layer @layer
// CHECK: jq_tile.buffer @x input abi(x) [tokens, 2048] bf16
// CHECK: jq_tile.buffer @out output abi(out) [tokens, 2048] bf16
// CHECK: jq_tile.buffer @topk_ids output abi(topk_ids) [tokens, 8] i32
// CHECK: jq_tile.buffer @topk_w output abi(topk_weights) [tokens, 8] f32
// CHECK: jq_tile.buffer @w_router weight [128, 2048] bf16 {layout = #jq_graph.layout<row_major>, param = "jq_w_router"}
// CHECK: jq_tile.buffer @w13 weight [128, 1536, 2048] bf16 {layout = #jq_graph.layout<gate_up_interleave, 8>, param = "jq_w13"}
// CHECK: jq_tile.buffer @w2 weight [128, 2048, 768] bf16 {layout = #jq_graph.layout<row_major>, param = "jq_w2"}
// CHECK: jq_tile.buffer @partials workspace [8, tokens, 128] f32
// CHECK: jq_tile.buffer @h1 workspace [pairs, 768] bf16
// CHECK: jq_tile.buffer @staging workspace [pairs, 2048] f32
// CHECK: jq_tile.route_plan @plan reads(@topk_ids)
// CHECK: jq_tile.family @router domain(r : 1, s : 8, tb : token_blocks) {
// CHECK: %0 = jq_tile.load_w @w_router rows(r) k(split(s, 4))
// CHECK: %1 = jq_tile.gather @x rows(dense[tb]) k(split(s, 4))
// CHECK: %2 = jq_tile.mma %0, %1
// CHECK: %3 = jq_tile.epilogue identity %2
// CHECK: jq_tile.store %3, @partials rows(dense[tb]) cols(r) split(s)
// CHECK: jq_tile.family @topk domain(t : token_tasks(16)) {
// CHECK: jq_tile.topk_select @partials -> @topk_ids, @topk_w tokens(16) {logits_type = bf16, renorm = true, score = #jq_graph.score<softmax>, splits = 8 : i64}
// CHECK: jq_tile.family @w13 domain(e : 128, g : 12, c : chains(e)) {
// CHECK: %0 = jq_tile.load_w @w13 rows(g) expert(e) k(all)
// CHECK: %1 = jq_tile.gather @x rows(csr_tokens[e, c]) k(all)
// CHECK: %2 = jq_tile.mma %0, %1
// CHECK: %3 = jq_tile.epilogue swiglu %2
// CHECK: jq_tile.store %3, @h1 rows(csr_slots[e, c]) cols(g)
// CHECK: jq_tile.family @w2 domain(e : 128, g : 16, c : chains(e)) {
// CHECK: %0 = jq_tile.load_w @w2 rows(g) expert(e) k(all)
// CHECK: %1 = jq_tile.gather @h1 rows(csr_slots[e, c]) k(all)
// CHECK: %2 = jq_tile.mma %0, %1
// CHECK: %3 = jq_tile.epilogue identity %2
// CHECK: jq_tile.store %3, @staging rows(csr_pairs[e, c]) cols(g)
// CHECK: jq_tile.family @combine domain(t : token_tasks(16)) {
// CHECK: jq_tile.combine @staging, @topk_ids, @topk_w -> @out tokens(16)
