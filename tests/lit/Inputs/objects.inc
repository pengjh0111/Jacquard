jq_warp.config @execution warps(12) attributes {choices = {}, realloc} {
  jq_warp.role @plan_role control warps(0, 1) regs(40)
  jq_warp.role @read weight warps(1, 2) regs(40)
  jq_warp.role @read_x act warps(2, 3) regs(40)
  jq_warp.role @selection_role aux warps(3, 4) regs(40)
  jq_warp.role @math compute warps(4, 12) regs(232) {interpreter = [@step, @store]}
  jq_warp.ring @weights weight group 0 slots 2 bytes 8192 consumers 1 scope cta impl @wg_ring
  jq_warp.queue @commands command group 0 capacity 32 scope cta impl @command_queue
  jq_warp.queue @fills fill group 0 capacity 32 ring @weights scope cta impl @fill_queue
  jq_warp.opcode @step code 0 @math step scope wg impl @mma_step params {}
  jq_warp.opcode @store code 1 @math finish scope wg impl @epi_weighted_slot params {}
  jq_warp.opcode @fetch code 2 @read fill scope cta impl @tma_page params {}
  jq_warp.line @work contract @down rows 64 pages 12 page_k 64 cut row_tile step @step finish @store {option = #jq_tile.option<line, 1, 256, 1, row_tile>}
  jq_warp.static_program @router commands [@fetch, @step]
}
