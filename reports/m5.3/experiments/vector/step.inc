    // This experiment accepts exactly one live activation per tile.
    if constexpr (TokenM || Sharing != Share::none) {
      __trap();
    } else {
      struct alignas(16) Vector {
        T x[8];
      };
      int chunk = threadIdx.x % 4;
      int base = threadIdx.x / warpSize % warpsPerGroup * 16 + threadIdx.x % warpSize / 4;
#pragma unroll
      for (int p = 0; p < panels; ++p) {
#pragma unroll
        for (int c = 0; c < 8; c += 4) {
          auto act = *reinterpret_cast<const Vector *>(a + sw128_offset(p * tokens, chunk + c));
#pragma unroll
          for (int i = 0; i < S; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              int r = p * rows + i * 64 + base + 8 * j;
              auto weight = *reinterpret_cast<const Vector *>(w + sw128_offset(r, chunk + c));
#pragma unroll
              for (int k = 0; k < 8; ++k)
                math.acc[i][2 * j] = fmaf(float(weight.x[k]), float(act.x[k]), math.acc[i][2 * j]);
            }
          }
        }
      }
      __syncwarp();
    }
