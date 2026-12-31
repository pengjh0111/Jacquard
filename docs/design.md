# Compiling a layer

The compiler specializes one layer for a GPU, a rank count and a maximum
token count per rank. Token counts, expert IDs and routing weights arrive
at run time. The examples below omit unrelated fields.

## 1. dynamic_graph

`from_checkpoint` reads configuration and safetensors headers. The family
adapter identifies projections and encodings. The returned loader reads
tensor data only for the requested rank and any shared expert. The layer
description records the set of ranks that hold each expert.

```mlir
%r = dynamic_graph.exchange %x by %ids :
  (!dynamic_graph.rows<token, 2048xf8E4M3FN, scale = [1, 128]>, tensor<?x8xi32>)
  -> !dynamic_graph.rows<routed, 2048xf8E4M3FN, scale = [1, 128]>
```

An encoding specifies the element type and the rows and columns that share
one scale. A stored FP8 value times its scale gives the real value. Weights
keep the encoding of the checkpoint, one scale per 128 by 128 block in Qwen
and one per row in GLM. Activations are encoded at run time with one scale
per row and 128 channels, so a tile can finish without the rest of its row.

`encode` changes representation. `exchange` turns tokens into routed rows.
`contract` selects expert weights by row or uses a shared matrix. `map`
splits the result into scalar inputs, then evaluates arithmetic traced with
torch.fx. `reduce` applies routing weights and adds any shared output.

## 2. tileview

```mlir
tileview.action @fc1::@load_x copy tiles group @fc1
  read [#tileview.view<@routed, routed as routed, k cols[0, 128], self,
        f8E4M3FN, [1, 128] arrival = {scope = "counter", count = 1,
        writers = [@pull]}>]
  write [#tileview.view<@fc1_x, routed as routed, k cols[0, 128], smem,
         f8E4M3FN, [1, 128]>]
```

A view identifies storage, row indexing, column extent, location, element
type and scale. The axis tells what moves the columns: `k` follows the page
loop, `out` the output channels, `all` is the whole row. A peer view also
names its link. A page covers 128 channels and owns its scales. An encoded
row carries them behind the data.

An action belongs to an iteration group and runs over tokens, experts,
blocks or tiles. A block is a tile height of consecutive rows of one expert.
Routed buffers are dense, expert by expert, each padded to whole blocks. The
six kinds are encode, count, copy, mma, finish and combine.

`jq-graph-to-tile` expands an exchange into three actions. `@count` writes
every pair into the row table of the rank that holds the expert and counts
in `@tally`. `@publish` sends the totals once all blocks have counted.
`@pull` copies routed rows into local memory and notes in `@origin` where
each came from. The last finish writes unweighted slots back there. A map
and its output encoding fuse into the preceding finish.

`jq-tile-decompose` enumerates legal shapes and activation paths, selecting
the first with leaf ops. `--tile 64x256:direct` merges the pull into the
page loads, `64x256:hbm` stages rows in local memory. One rank tries direct
first, several ranks hbm. Shared memory holds the stages of the page ring,
the staging area of finish (`scratch`) and rows on their way (`transit`). A
stage starts on a 1,024-byte boundary. Elsewhere TMA and WGMMA disagree on
the swizzle pattern.

`jq-tile-events` intersects read and write views. Each read gets an arrival
with its writers, their number of notifications, the scope and the ranks.

## 3. warp

```mlir
warp.schedule @base threads(384) launch_regs(168) {
  warp.role @io warps(2) regs(48)
  warp.role @feed warps(2) regs(48)
  warp.role @compute warps(8) regs(224)
  warp.phase @open over([@encode, @count, @publish]) {
    warp.do [@io, @feed, @compute] [@encode, @count, @publish]
  }
  warp.phase @steady over([@pull, @fc1, @fc2]) {
    warp.do [@io] [@pull]
    warp.do [@feed] [@fc1::@load_x, @fc1::@load_w, @fc2::@load_x, @fc2::@load_w]
    warp.do [@compute] [@fc1::@mma, @fc1::@finish, @fc2::@mma, @fc2::@finish]
  }
  warp.phase @drain over([@combine]) {
    warp.do [@io, @feed, @compute] [@combine]
  }
}
```

`jq-tile-to-warp` constructs the schedule or reads one from `--schedule`.
An action per token or expert goes to the open phase, or to the drain phase
if it depends on a tile. Roles are fixed inside a phase and `over` orders
its iteration groups. Block s takes tile s and advances by the number of
resident blocks, across tile and group boundaries. Producers and consumers
of the page ring walk this same sequence. Two compute groups share a tile,
split by columns or by rows.

The open phase runs with the launch quota. The first phase with tiles gives
every role its own quota, computed from what the leaf ops declare.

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
| R3 | Phase totals, per-role quotas and leaf demands fit the register file. Roles in one allocation unit have one quota. |
| R4 | Pages, staging areas, synchronization storage and accumulators fit their memory spaces. |
| R5 | Each read names a writer of its buffer, earlier in phase, group or tile order. What a peer writes is read in a later phase. |
| R6 | Block, group, role and leaf barrier IDs fit the named barrier budget. |
| R7 | The link supports the required peer reads and writes. |
| R8 | Operand types, accumulator type and scale handling match an MMA encoding. |

## 4. execplan

`jq-warp-to-sched` turns views and schedule into a program and deletes them.
It acts on domains, views, arrivals and leaf declarations only.

| Op | Meaning |
| --- | --- |
| `plan`, `scalar` | Memory layout and kernel parameters. A traced activation. |
| `func`, `invoke` | One role in one phase, and the place where its warps enter it. |
| `entry`, `warps`, `init` | The kernel body. Warps that share a quota. A fresh page ring. |
| `for` | A loop over tokens, experts, blocks, tiles or pages. |
| `wait`, `signal` | An mbarrier in the block, a counter in the rank or a flag between ranks. |
| `fence`, `sync`, `regs` | A proxy fence, a named or block barrier, a register quota. |
| `page`, `zero`, `call` | A page address, cleared accumulators, a leaf op. |

- **State.** Roles and phases exchange state only through shared or global
  memory. Every `func` builds its own context from the kernel arguments. The
  registers of one role stay out of the others.
- **Waits.** A role waits once for an event that covers all tiles, once per
  tile for an event per block, else per page. A read that already follows
  its writer through other pages of the tile needs no event.
- **Fences.** A fence follows the wait when writer and reader use different
  proxies. In global memory they are different blocks, so it also follows
  when both are async.
- **Registers.** setmaxnreg belongs to a whole warpgroup. `warps` changes the
  quota first and splits into roles afterwards.

`jq-emit-cuda` prints these ops one by one, or lists the missing leaf ops.

## 5. Several ranks

Every rank owns one window with the same layout in symmetric memory.

| Part | Size | Written by | Read by |
| --- | --- | --- | --- |
| Flags | writing phases x ranks | every rank | this rank |
| Encoded rows | tokens | this rank | ranks with the experts |
| Row table, counts | local experts x ranks x tokens | source ranks | this rank |
| Returned slots | tokens x top-k | ranks with the experts | this rank |

Launches are numbered alike on all ranks. After a phase that wrote for
others, each block of a rank arrives on a counter and the last one puts the
launch number into a flag on every rank. Readers wait until the flags of all
ranks hold it. A launch has two such flags per pair of ranks, for inputs and
for results. Numbers only grow, so windows are cleared once, at creation. A
rank starts the next launch after all result flags have arrived. By then
nobody reads its inputs any more. Local counters are cleared before a launch.

## 6. Leaf ops, driver and runtime

`lib/jq/registry/ops.h` declares every leaf op once: action, encodings,
places, tile shape, registers, staging bytes, barriers, rows in transit and
the proxy of its reads and writes. The manifest tool prints this as
`ops.json`, the only thing the compiler knows about the library.

The driver rejects ptxas C7509, C7510, stack use and spills. It turns off
precise division, whose slow path is a call. `encode` still divides exactly,
because bf16 rows are full of ties and the reference has to round alike.

The runtime loads the cubin, packs weights, binds pointers and TMA maps from
the parameter list, and launches one cooperative block per SM on the engine
stream. `Engine` drives one rank.
