warp.schedule @early threads(384) launch_regs(168) {
  warp.role @feed warps(4) regs(64)
  warp.role @compute warps(8) regs(216)
  warp.phase @open over([@count, @publish]) {
    warp.do [@feed, @compute] [@count]
    warp.do [@feed, @compute] [@publish]
  }
  warp.phase @steady over([@fc1, @fc2, @combine]) {
    warp.do [@feed] [@fc1::@load_x, @fc1::@load_w, @fc2::@load_x, @fc2::@load_w, @combine]
    warp.do [@compute] [@fc1::@mma, @fc1::@finish, @fc2::@mma, @fc2::@finish]
  }
}
