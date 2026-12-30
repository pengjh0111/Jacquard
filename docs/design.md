# Compiling a layer

The compiler specializes one layer for a GPU, a rank count and a maximum
token count per rank. Runtime inputs select experts and assign weights.
The examples below omit unrelated fields and surrounding operations.

## 1. dynamic_graph

`from_checkpoint` reads configuration and safetensors headers. The family
adapter identifies projections and quantization rules. The returned loader
reads tensor data only for the requested rank and any shared expert.
The layer description records the set of ranks that hold each expert.

```mlir
%r = dynamic_graph.exchange %x by %ids :
  (!dynamic_graph.rows<token, 2048xbf16>, tensor<?x8xi32>)
  -> !dynamic_graph.rows<routed, 2048xbf16>
```

An encoding specifies the element type and the rows and columns covered by
one scale. A stored FP8 value times its scale gives the real value. Qwen
stores 128 by 128 weight blocks and encodes activations in 128-channel
row segments. GLM stores one scale per row for both. Layer 1 is its first
MoE layer. Its shared projections consume token rows locally.

`encode` changes representation. `exchange` turns tokens into routed rows.
`contract` selects expert weights by row or uses a shared matrix.
`map` splits the result into scalar inputs, then evaluates arithmetic traced
with torch.fx. `reduce` applies routing weights and adds any shared output.

## 2. tileview

```mlir
tileview.action @fc1::@load_w copy
  read [#tileview.view<@arg3, range, cols[0, 128], self, bf16, []>]
  write [#tileview.view<@fc1_w, range, cols[0, 128], smem, bf16, []>]
  {stage = 1 : i64}
```

A view identifies storage, row indexing, column extent, location, element
type and scale. A peer view also specifies its link. A page covers 128
channels. The six actions are encode, count, copy, mma, finish and combine.

`jq-graph-to-tile` builds a row table and per-expert counts. One rank can
gather input rows directly. With peers the row table identifies the source
of each row. A remote read uses copy. A remote finish writes an unweighted
slot back to the source, where combine reads the routing weights.
A map and its output encoding fuse into the preceding finish.

`jq-tile-decompose` enumerates legal shapes and activation paths, selecting
the first that fits. Use `--tile 64x128:direct` to pull peer activations
straight into shared memory, or `64x128:hbm` to stage in local memory.
`jq-tile-events` intersects read and write views. Two independent 64-column
finishes publish one 128-column page. Their reader waits for two arrivals.
A routed-to-token dependency waits for all producer tiles. Local barriers
cover block-local storage. Global counters cover local or peer HBM.

## 3. warp

```mlir
warp.schedule @base threads(384) launch_regs(168) {
  warp.role @feed warps(4) regs(72)
  warp.role @compute warps(8) regs(216)
  warp.phase @open {
    warp.do [@feed, @compute] [@count]
  }
  warp.phase @steady over([@fc1, @fc2]) {
    warp.do [@feed] [@fc1::@load_x, @fc1::@load_w, @fc2::@load_x, @fc2::@load_w]
    warp.do [@compute] [@fc1::@mma, @fc1::@finish, @fc2::@mma, @fc2::@finish]
  }
  warp.phase @drain {
    warp.do [@feed, @compute] [@combine]
  }
}
```

`jq-tile-to-warp` constructs the schedule or reads one from `--schedule`.
A peer copy assigns two producer warps to I/O. Different issue and drain
widths produce separate MMA and finish roles. The whole block changes
roles at phase boundaries. Open uses the launch quota. Steady redistributes
registers with setmaxnreg and drain retains those quotas.

All first projections precede all second projections. Block s takes tile s
and advances by the number of resident blocks. Producers and consumers
walk this same sequence, carrying the ring position across tile boundaries.
The two compute groups share activations and each owns 64 output columns.
Gate and up weights alternate every eight rows.

### Hardware descriptions

The GPU YAML file supplies a name, CUDA architecture and compute capability.
`warp` specifies lanes and the per-block warp limit. `mma` describes issue
and drain widths, accumulator placement, tile ranges, K bytes and supported
operand, accumulator and scale encodings. Hardware scaling specifies block
width and scale format. `registers` gives capacity, allocation granularity
and valid quotas. `memory` sets shared and tensor memory limits in bytes.
`barriers.named` bounds barrier IDs and `copy` lists available instructions.

The link YAML file gives its name, access operations, addressing model and
publication rule. Every pair of ranks is directly connected. The Python
driver checks device limits and supplies the SM count. Offline tools use
`--sms` and `--ranks`.

### Schedule checks

| Rule | Requirement |
| --- | --- |
| R1 | Roles contain aligned groups of issue or drain warps. |
| R2 | Readers can see their inputs. Register accumulators stay with the issuing group. Tensor memory is block-visible. |
| R3 | Phase totals, allocation units, per-role quotas and known leaf demands fit the register file. |
| R4 | Pages, synchronization storage and accumulators fit their memory spaces. |
| R5 | Each wait has an earlier producer in phase or tile order, with local dependencies ordered within a tile. |
| R6 | Block and group barrier IDs fit the named barrier budget. |
| R7 | The link supports the required peer reads, writes and publication operations. |
| R8 | Operand types, accumulator type and scale handling match an MMA encoding. |

## 4. execplan and CUDA

```mlir
execplan.plan {barrier_base = 1 : i64, ring_bytes = 196608 : i64,
               smem = 196672 : i64, threads = 384 : i64} {
  // Verified schedule with warp ranges and register quotas
}
```

`jq-warp-to-sched` allocates counters, row tables, intermediate buffers
and rank windows. The BF16 ring has four 48 KiB stages, with a full and
empty mbarrier per stage. The launch passes one window base per rank.

The library publishes template bindings, page locations, encodings, tile
constraints and register bounds in `ops.json`. Missing bindings defer only
the corresponding leaf register check. `jq-emit-cuda` reports all missing
bindings before writing CUDA. It generates a scalar functor for the map,
a function for each phase and role, and an entry point for initialization
and dispatch. The library implements page transport and arithmetic.

The driver rejects ptxas C7509, C7510, stack use and spills. The runtime
loads the cubin and launches one cooperative block per SM on the engine
stream. The BF16 kernel synchronizes blocks after counting and before
combining FP32 slots into the BF16 output.
