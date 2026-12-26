warp.config @layer warps(12) attributes {realloc, warpgroups = 3 : i64, threads = 384 : i64, register_pool = 65536 : i64, smem_limit = 232448 : i64} {
  warp.worktype @load combine warp regs 32 smem 0 impl @combine_unit cost 0 params {}
  warp.worktype @mat chain warpgroup regs 144 smem 1024 impl @mma_step cost 1 params {shape = #warp<shape row>, supply = #warp<supply self>, N = 64 : i64, S = 1 : i64}
  warp.worktype @pick control warp regs 64 smem 256 impl @worker cost 2 params {}
  warp.mode @stream caps [88, 208, 208] allowed [[@load, @pick], [@mat], [@mat]] slots 5 activation 49152 reserve 2, 16384 inflight 1
  warp.pool bytes 8192 slots 8 activation_page 8192 fixed 4096 page_k [64, 64] depth 2 unit 1024 full 33 empty 8 phase 0 supply [@mat, @pick] drain [@mat] rows [64] tokens [64]
  warp.lease_line @shared w13 static after [] split 0 snap 0
  warp.lease_line @up w13 after [@shared] split 1 snap 1
  warp.lease_line @down w2 after [@up] split 2 snap 2
  warp.static_lease @shared placement {workers = 4 : i64}
  warp.controller count 1 table 0 phi 1024
}
