warp.schedule @separate threads(384) launch_regs(168) {
  warp.role @load warps(4) regs(72)
  warp.role @issue warps(4) regs(216)
  warp.role @store warps(4) regs(216)
  warp.phase @open over([@count, @publish]) {
    warp.do [@load, @issue, @store] [@count]
    warp.do [@load, @issue, @store] [@publish]
  }
  warp.phase @steady over([@fc1, @fc2]) {
    warp.do [@load] [@fc1::@load_x, @fc1::@load_w, @fc2::@load_x, @fc2::@load_w]
    warp.do [@issue] [@fc1::@mma, @fc2::@mma]
    warp.do [@store] [@fc1::@finish, @fc2::@finish]
  }
  warp.phase @drain over([@combine]) {
    warp.do [@store] [@combine]
  }
}
