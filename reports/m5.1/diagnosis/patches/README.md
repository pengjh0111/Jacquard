# Experimental configurations

All hunks target **835eef4**. They are data for this experiment. None are installed in the normal compiler or runtime. Check each from the repository containing this report with a clean reference checkout in `JQ_BASE`.

```bash
for f in "$PWD"/reports/m5.1/diagnosis/patches/*.patch; do
    git -C "$JQ_BASE" apply --check "$f"
done
```

To inspect one configuration in isolation use an empty scratch path.

```bash
git worktree add --detach "$scratch" 835eef4
git -C "$scratch" apply "$PWD/reports/m5.1/diagnosis/patches/P2-token-frames.patch"
```

The matching schedule edits are necessary. See `../build.py`, `../instrument.py`, `../collect.py` and the full acquisition driver `../measure.sh`. P1 and P5 use equivalent substitutions on generated CUDA for the experiment. P3 and P4 are applied to an out-of-tree copy of the reference headers. P2 and P6 use an isolated compiler installation. Production timing uses the original nine-word timestamp ABI and no diagnostic macros. Instrumented kernels have separate output directories.

| File | Experiment | Change and restricted use |
| --- | --- | --- |
| P1-lookahead.patch | D2 | Pass the local pending scan horizon through the unused non-debug runtime delay word. The driver bounds it to 1–32. Only the dispatch scan changes. Queue selection retains the schedule limit. L1 uses 8 and 32, L3 uses 1, 8 and 32, and L6 adds 32. D10 selected ordinary horizon 2. |
| P2-token-frames.patch | D2, D3, D10 | Permit active frames equal to group count. L6 uses two groups, K=64, two slots per frame, self supply and the original token visitor. Both groups can take control between fragments. The W5 internal menu drops an unused row-16 visitor after the full visitor spilled. L5 used ordinary schedule editing and failed assembly admission on all four workload and routing combinations. |
| P3-combine-release.patch | D3 | Save offset, count and panel count in the item, finish the slot producer and enqueue combine using the saved coordinates. Assumes the default token-major layout and its CSR block stride. The shared expert uses dense coordinates. |
| P4-window.patch | D7 | Eliminate the resident region only on the measured non-resident tables. The generated config sets depth and both reserves to D, slot declarations to D+1 and allocation units to 4096 bytes. D=3 keeps the original allocation, D=4 uses the schedule SMEM limit. The two D=4 internal kernels fail the storage assertion. |
| P5-small-menu.patch | D5 | On W1 retain only the token-128 visitor with the selected K and mode. This removes unreachable row visitors. A schedule selecting a row would be invalid for this build. |
| P6-pair-width.patch | D11 | Allow a weight-sharing entry without a dormant row of twice the width, include that entry in maximum width, and skip the uncalibrated paired schedule prediction. The measured pair uses two N=64 halves, K=64 and self supply. No estimates from that compiler enter the cost comparison. |

The unpatched N=8 pair, L2 and L4 use existing override support. P6 is separate because the ordinary N=16/32/64 imports failed during service lookup, dispatch-axis lookup or menu construction. See [the original diagnostics](rejections.txt), [resources](../D2/resources.csv) and the five assembler logs in D2. The diagnostic builds may spill. Every admitted production cubin passed the production assembly checks.

All admitted production configurations were checked using the unchanged oracle. The `bitwise` field of a graph trial compares to L0. A different cut, input router arithmetic or tile can change those bits. D2's nested `timed.bitwise` compares the same tile and cuts to its own parent, including the lookahead overrides. D10's nested `same_cut` compares per-expert splits for max_parts=2. P3, P4 and P5 require identical output to L0 on every admitted point.
