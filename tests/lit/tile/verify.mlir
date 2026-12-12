// RUN: jq-opt %s --split-input-file --verify-diagnostics

// -----

// expected-error @+2 {{'jq_tile.buffer' expected ::jq::tile::BufferKind to be one of: input, output, weight, workspace}}
// expected-error @+1 {{'jq_tile.buffer' failed to parse Tile_BufferKindAttr parameter 'value' which is to be a `::jq::tile::BufferKind`}}
jq_tile.buffer @x invalid [1] bf16

// -----

// expected-error @+2 {{'jq_tile.buffer' expected ::jq::tile::Abi to be one of: x, out, topk_ids, topk_weights}}
// expected-error @+1 {{'jq_tile.buffer' failed to parse Tile_AbiAttr parameter 'value' which is to be a `::jq::tile::Abi`}}
jq_tile.buffer @x input abi(invalid) [1] bf16

// -----

// expected-error @+1 {{'jq_tile.buffer' expected one of [tokens, pairs, pairs_plus_tokens] for SymDim, got: invalid}}
jq_tile.buffer @x workspace [invalid] bf16

// -----

// expected-error @+1 {{'jq_tile.event' expected one of [token_blocks, tokens] for EventSpace, got: invalid}}
jq_tile.event @ev [invalid]

// -----

// expected-error @+1 {{'jq_tile.family' expected one of [static, token_blocks, token_tasks, chains] for ExtentKind, got: invalid}}
jq_tile.family @f domain(i : invalid) {

}

// -----

// expected-error @+1 {{'jq_tile.gather' expected one of [dense, csr_tokens, csr_slots, csr_pairs, shared_rows] for RowsKind, got: invalid}}
%0 = jq_tile.gather @x rows(invalid[tb]) k(all) : <64xbf16>

// -----

// expected-error @+1 {{'jq_tile.notify' expected one of [var, block_of, tokens, rows] for IndexKind, got: invalid}}
jq_tile.notify @ev[invalid(t)]

// -----

// expected-error @+2 {{'jq_tile.wait' expected ::jq::tile::CountKind to be one of: const, token_tasks, per_chain, per_pair}}
// expected-error @+1 {{'jq_tile.wait' failed to parse Tile_Count parameter 'kind' which is to be a `::jq::tile::CountKind`}}
jq_tile.wait @ev target(<invalid, 8>)

// -----

// expected-error @+1 {{'jq_tile.load_w' expected one of [all, split] for KRangeKind, got: invalid}}
%0 = jq_tile.load_w @w rows(g) k(invalid) : <64x64xbf16>

// -----

// expected-error @+2 {{'jq_tile.epilogue' expected ::jq::tile::EpilogueKind to be one of: swiglu, identity}}
// expected-error @+1 {{'jq_tile.epilogue' failed to parse Tile_EpilogueKindAttr parameter 'value' which is to be a `::jq::tile::EpilogueKind`}}
%0 = jq_tile.epilogue invalid %a : (!jq_tile.acc<64xf32>) -> !jq_tile.out<32xbf16>

// -----

// expected-error @+1 {{abi required exactly for input or output, got workspace}}
jq_tile.buffer @x workspace abi(x) [1] bf16

// -----

// expected-error @+1 {{abi required exactly for input or output, got input}}
jq_tile.buffer @x input [1] bf16

// -----

// expected-error @+1 {{weight requires layout and param}}
jq_tile.buffer @x weight [1] bf16

// -----

// expected-error @+1 {{invalid dimension for weight}}
jq_tile.buffer @x weight [tokens] bf16 {param = "p", layout = #jq_graph.layout<row_major>}

// -----

// expected-error @+1 {{invalid dimension for workspace: 0 : i64}}
jq_tile.buffer @x workspace [0] bf16

// -----

// expected-error @+1 {{expected at most one event index: [1, 2]}}
jq_tile.event @ev [1, 2]

// -----

// expected-error @+1 {{invalid event extent 0 : i64}}
jq_tile.event @ev [0]

// -----

// expected-error @+1 {{'jq_tile.wait' jq_tile.count: invalid value 0 or shared 0 for const}}
jq_tile.wait @ev target(<const, 0>)

// -----

// expected-error @+1 {{'jq_tile.wait' jq_tile.count: invalid value 2 or shared 1 for const}}
jq_tile.wait @ev target(<const, 2, shared = 1>)

// -----

// expected-error @+1 {{'jq_tile.gather' jq_tile.rows: invalid index arity for dense: 2}}
%0 = jq_tile.gather @x rows(dense[e, c]) k(all) : <64xbf16>

// -----

// expected-error @+1 {{'jq_tile.load_w' jq_tile.krange: invalid split size 0}}
%0 = jq_tile.load_w @w rows(g) k(split(s, 0)) : <64x64xbf16>

// -----

// expected-error @+1 {{duplicate variable "e"}}
jq_tile.family @f domain(e : 1, e : 2) {

}

// -----

// expected-error @+1 {{chains requires a preceding static variable: "e"}}
jq_tile.family @f domain(c : chains(e), e : 8) {

}

// -----

// expected-error @+1 {{chains requires a preceding static variable: "b"}}
jq_tile.family @f domain(b : token_blocks, c : chains(b)) {

}

// -----

// expected-error @+1 {{duplicate extent chains}}
jq_tile.family @f domain(e : 2, c : chains(e), d : chains(e)) {

}

// -----

// expected-error @+1 {{duplicate extent token_blocks}}
jq_tile.family @f domain(a : token_blocks, b : token_blocks) {

}

// -----

// expected-error @+1 {{duplicate extent token_tasks}}
jq_tile.family @f domain(a : token_tasks(1), b : token_tasks(2)) {

}

// -----

// expected-error @+1 {{chains permits only static companion variables}}
jq_tile.family @f domain(e : 2, c : chains(e), b : token_blocks) {

}

// -----

// expected-error @+1 {{'jq_tile.family' jq_tile.var: invalid static extent 0 for "e"}}
jq_tile.family @f domain(e : 0) {

}

// -----

// expected-error @+1 {{'jq_tile.family' jq_tile.var: invalid token_tasks extent 0 for "t"}}
jq_tile.family @f domain(t : token_tasks(0)) {

}

// -----

jq_tile.family @f domain(g : 8) {
// expected-error @+1 {{unknown variable "missing"}}
  %w = jq_tile.load_w @w rows(missing) k(all) : <128x64xbf16>
}

// -----

jq_tile.family @f domain(g : 8) {
// expected-error @+1 {{unknown variable "e"}}
  %w = jq_tile.load_w @w rows(g) expert(e) k(all) : <128x64xbf16>
}

// -----

jq_tile.family @f domain(g : 8, b : token_blocks) {
// expected-error @+1 {{split requires static variable "b"}}
  %w = jq_tile.load_w @w rows(g) k(split(b, 4)) : <128x64xbf16>
}

// -----

jq_tile.family @f domain(g : 8, b : token_blocks) {
  %w = jq_tile.load_w @w rows(g) k(all) : <128x64xbf16>
// expected-error @+1 {{inconsistent k range #jq_tile.krange<split(g, 4)>}}
  %a = jq_tile.gather @x rows(dense[b]) k(split(g, 4)) : <64xbf16>
}

// -----

jq_tile.family @f domain(g : 8, t : token_tasks(8)) {
// expected-error @+1 {{incompatible with token_tasks}}
  %w = jq_tile.load_w @w rows(g) k(all) : <128x64xbf16>
}

// -----

jq_tile.family @f domain(e : 8, c : chains(e)) {
// expected-error @+1 {{invalid rows #jq_tile.rows<csr_pairs[e, c]>}}
  %a = jq_tile.gather @x rows(csr_pairs[e, c]) k(all) : <64xbf16>
}

// -----

jq_tile.family @f domain(e : 8, c : chains(e)) {
// expected-error @+1 {{invalid rows #jq_tile.rows<csr_tokens[z, c]>}}
  %a = jq_tile.gather @x rows(csr_tokens[z, c]) k(all) : <64xbf16>
}

// -----

jq_tile.family @f domain(b : 2) {
// expected-error @+1 {{invalid rows #jq_tile.rows<dense[b]>}}
  %a = jq_tile.gather @x rows(dense[b]) k(all) : <64xbf16>
}

// -----

jq_tile.family @f domain(b : token_blocks) {
// expected-error @+1 {{invalid rows index #jq_tile.index<rows(dense[b])>}}
  jq_tile.wait @ev[rows(dense[b])] target(<const, 1>)
}

// -----

jq_tile.family @f domain(b : token_blocks) {
// expected-error @+1 {{expected token_tasks wait index, got #jq_tile.index<block_of(b)>}}
  jq_tile.wait @ev[block_of(b)] target(<const, 1>)
}

// -----

jq_tile.family @f domain(t : token_tasks(8)) {
// expected-error @+1 {{expected token_tasks wait index, got #jq_tile.index<tokens(t)>}}
  jq_tile.notify @ev[tokens(t)]
}

// -----

jq_tile.family @f domain(b : token_blocks) {
// expected-error @+1 {{unknown variable "missing"}}
  jq_tile.notify @ev[var(missing)]
}

// -----

jq_tile.family @f domain(b : token_blocks) {
// expected-error @+1 {{invalid rows index #jq_tile.index<rows(shared_rows[b])>}}
  jq_tile.notify @ev[rows(shared_rows[b])]
}

// -----

// expected-error @+1 {{missing or invalid dimension H}}
jq_tile.layer @layer attributes {buckets = array<i64: 1>, templates = array<i64: 8>, dtype = bf16, mode = #jq_graph.mode<external>, dims = {I = 64, E = 8, K = 1, BM = 128, BK = 64, Nmax = 8, Bmax = 1, G13 = 1, G2 = 1}} {

}

// -----

// expected-error @+1 {{dimension required only for internal routing: R}}
jq_tile.layer @layer attributes {buckets = array<i64: 1>, templates = array<i64: 8>, dtype = bf16, mode = #jq_graph.mode<internal>, dims = {H = 64, I = 64, E = 8, K = 1, BM = 128, BK = 64, Nmax = 8, Bmax = 1, G13 = 1, G2 = 1}} {

}

// -----

// expected-error @+1 {{dimension required only for internal routing: R}}
jq_tile.layer @layer attributes {buckets = array<i64: 1>, templates = array<i64: 8>, dtype = bf16, mode = #jq_graph.mode<external>, dims = {R = 1, H = 64, I = 64, E = 8, K = 1, BM = 128, BK = 64, Nmax = 8, Bmax = 1, G13 = 1, G2 = 1}} {

}

// -----

// expected-error @+1 {{Is and G13s must occur together}}
jq_tile.layer @layer attributes {buckets = array<i64: 1>, templates = array<i64: 8>, dtype = bf16, mode = #jq_graph.mode<external>, dims = {Is = 64, H = 64, I = 64, E = 8, K = 1, BM = 128, BK = 64, Nmax = 8, Bmax = 1, G13 = 1, G2 = 1}} {

}

// -----

jq_tile.layer @layer attributes {buckets = array<i64: 1>, templates = array<i64: 8>, dtype = bf16, mode = #jq_graph.mode<external>, dims = {H = 64, I = 64, E = 8, K = 1, BM = 128, BK = 64, Nmax = 8, Bmax = 1, G13 = 1, G2 = 1}} {
jq_tile.buffer @a input abi(x) [1] bf16
// expected-error @+1 {{duplicate ABI binding x}}
jq_tile.buffer @b input abi(x) [1] bf16
}

// -----

jq_tile.layer @layer attributes {buckets = array<i64: 1>, templates = array<i64: 8>, dtype = bf16, mode = #jq_graph.mode<external>, dims = {H = 64, I = 64, E = 8, K = 1, BM = 128, BK = 64, Nmax = 8, Bmax = 1, G13 = 1, G2 = 1}} {
jq_tile.family @f domain(e : 1) {}
// expected-error @+1 {{duplicate task family @f}}
jq_tile.family @f domain(e : 1) {}
}

// -----

func.func @bad_rows(%value: !jq_tile.out<128xf32>) {
  jq_tile.family @f domain(e : 2, g : 1, c : chains(e)) {
    // expected-error @+1 {{invalid rows #jq_tile.rows<csr_tokens[e, c]>}}
    jq_tile.store %value, @dst rows(csr_tokens[e, c]) cols(g) : <128xf32>
  }
  return
}

// -----

func.func @bad_column(%value: !jq_tile.out<128xf32>) {
  jq_tile.family @f domain(tb : token_blocks) {
    // expected-error @+1 {{unknown variable "g"}}
    jq_tile.store %value, @dst rows(dense[tb]) cols(g) : <128xf32>
  }
  return
}

// -----

func.func @bad_split(%value: !jq_tile.out<128xf32>) {
  jq_tile.family @f domain(g : 2, tb : token_blocks) {
    // expected-error @+1 {{unknown variable "s"}}
    jq_tile.store %value, @dst rows(dense[tb]) cols(g) split(s) : <128xf32>
  }
  return
}
