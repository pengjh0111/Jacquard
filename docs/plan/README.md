# Jacquard roadmap, revision 1.2

The [technical design](../design.md) describes the implemented compiler and executor.
The [acceptance ledger](../../reports/m5.3.1/REPORT.md) distinguishes implemented
behavior from verified evidence. The [A1 audit](../../reports/m5.3/REVIEW.md) narrows
the earlier fixed-baseline claims. The 47 active identifiers are stable across rounds.

| Round | Work | Gate |
|---|---|---|
| Prompt 7 A1 | A33 and A01–20, Heddle naming and EP1 fixed control | Keep R53 as the reference. Only the naming migration has full prior acceptance. |
| Prompt 7 A2 | Revisit the same 21 items. Bind typed accesses and cooperation, resolve costs, compare direct and queued execution, and isolate primitive and tail losses. | G0 requires complete paired attribution. G1 additionally requires the regression and fresh holdout matrices, interventions and reproducible evidence. |
| Prompt 7 A3 | A21 placement, A22 dispatch, A23 arrivals, A24 returns and termination, A25 EP2/4/8 | Start after G1. Check G2 independently per topology. |
| A3 integration | A26 calibration portability, A27 ABI and cache, A28 vLLM, A29 SGLang and TensorRT-LLM, A30 service validation, A32 second target | Verify actual paths and checkpoints. A31 low precision remains paused. |
| Prompt 8 | B01–05 cost and candidate opportunity, B06–10 binding, adaptation and budgets, B11–15 controlled attribution, portability, services and research findings | G3 requires measured interventions or explicit evidence against an option on accepted topologies. |

The retired v3/v4 planning documents and M5.1 remediation plan are available
in Git at the immutable A1 audit revision 4b6cd99. Earlier reports retain
their historical task names and command lines.
