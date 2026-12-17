# Handwritten schedules

Run `reports/m4.6/experiments/sweep/run.sh` from a clean checkout with
JQ_RESULTS and JQ_WINNERS pointing outside the checkout. The two commands
search and cross-evaluate each workload on its own inputs. Use
`--workloads W1 --buckets 8` to select a complete route group.
The final comparison reads the winners copied into this directory.

## Starting points

The template overlays the resolved per-bucket rule. Keep the per-spec
registers, streaming rings, widths, router and placement unless specified
below. Use cost partitioning with derived static load. W1 runs all powers
of two from 1 to 1024 on natural, uniform, zipf:1.2 and hot:8. Each of
W2–W5 runs 1, 8, 64, 256 and 1024 on natural and hot:8.

| B | W1 | W2 | W3 | W4 | W5 |
| --- | --- | --- | --- | --- | --- |
| 1, 2, 4 | A | A | A | A | A |
| 8, 16, 32 | B | B | B | B | B |
| 64, 128, 256 | C | C | C | C | C |
| 512, 1024 | D | D | D | D | D |

A uses uniform blocks and no claims. B enables the claim pool at 10%
on both lines and lookahead one. C uses fit and descending counts.
D adds temporal traversal. C and D retain the rule's pairing and leave
the pool off because it requires independent streaming workers.
M4.5 E3 measured lower natural latency with pairing at B=256 and
1024 and higher latency for both resident variants on its small grid.
These measurements concern W1. The other shapes test how well those
choices transfer. W2 doubles hidden size, W3 changes expert count,
W4 has eight experts and W5 has a shared expert plus a different
register budget. The rule resolves page size and registers for each.
Inspect the resolved template in the second JSONL record.

## Evidence from the fixed geometry

M4.6 E1 at ac65c9a found a median 10.92% latency reduction across
20 W1 cases with template B's 10% pool and lookahead one. The
largest reduction reached 32.61%, with a worst loss of 6.38%.
Merged order was slower on all 20 cases. Retain phase at the
starting point. On W5, removing static loads increased median
latency by 8.55%. These measurements were collected alongside
the sweep. They provide a cross-check on the templates. They do
not determine the winners or change the rule chooser.

## Candidate order

| Coordinate | Menu |
| --- | --- |
| page_k | 64, 128, 256 |
| depth | 2, 3, 4 |
| widths through B=32 | [8], [8,16,32] |
| widths above B=32 | [8,16,32,64], [16,32,64,128], [64,128,256] |
| pair, states | 1, 2 each |
| act.mode.w13, act.mode.w2 | stream, resident each |
| act.depth | 2, 3 |
| act.warps, mma_inflight | 1, 2 each |
| router.splits | 1, 2, 4, 8 |
| select.placement | replicated, distributed |
| prefix form and pages | none 0, l2 1, l2 2, ring 1, ring 2 |
| cluster | 1, 2 |
| static.placement | round_robin, packed, lpt |
| partition.rule | equal_pages, cost |
| expert_order | id, count_desc |
| order | phase, merged |
| traversal | spatial, temporal |
| blocks | uniform, fit |
| snap.cta, snap.cluster, snap.global | 0, 0.25, 0.5, 1 each |
| claims.phi on both lines | 0, 0.05, 0.1, 0.2 |
| claims.lookahead | 0, 1 |
| w13, w2 weight cache | normal, first, last, reuse each |
| w13, w2 activation cache | normal, first, last each |

Keep the incumbent score as the control for each field. Each legal
point uses two sets of 50 graph replays after five warmups. Estimate
noise as the absolute difference of the two medians divided by their
mean. Require a gain above the larger of 1% and twice the larger noise
of incumbent and candidate. Select the fastest qualifying candidate per
field. Measure a separate diagnostic launch with tracing. Record normal
kernel spill stores and loads in bytes. A 1200 second alarm bounds both
passes together, including compilation. Validation failures retain the
diagnostic. Replays divide each median by the winner on that target
route and by its default. External transfer clears absent router fields.
Search inputs use jqbench seeds. Final comparison uses seed 919.
