warp.schedule @split threads(384) launch_regs(168) {
  warp.role @inputs warps(2) regs(72)
  warp.role @weights warps(2) regs(72)
  warp.role @compute warps(8) regs(216)
  warp.phase @open over([@count, @publish]) {
    warp.do [@inputs, @weights, @compute] [@count]
    warp.do [@inputs, @weights, @compute] [@publish]
  }
  warp.phase @steady over([@fc1, @fc2]) {
    warp.do [@inputs] [@fc1::@load_x, @fc2::@load_x]
    warp.do [@weights] [@fc1::@load_w, @fc2::@load_w]
    warp.do [@compute] [@fc1::@mma, @fc1::@finish, @fc2::@mma, @fc2::@finish]
  }
  warp.phase @drain over([@combine]) {
    warp.do [@compute] [@combine]
  }
}
