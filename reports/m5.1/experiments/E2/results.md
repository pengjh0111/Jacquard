# E2. Schedule interventions

## Setup

W1 and W5 each use six lengths and three distributions. Each intervention runs two passes over independent layers. The same-layout control and changed schedule run ABBA, with one repeat for round drift above 3%. Trace and production timestamps come from independent launches. [Per-point medians, tails, executor wait fractions, transfers and transitions](ablation.csv) use the final attempt. JSONL files preserve both.

## Results

Ratios above one favor the intervention.

| Case | W1 ratio | W1 wins | W5 ratio | W5 wins |
|---|---:|---:|---:|---:|
| H_0 | 1.0032 | 13/18 | 1.0019 | 14/18 |
| H_2 | 1.0132 | 16/18 | 1.0030 | 14/18 |
| alpha_16384 | 1.0123 | 12/18 | 1.0020 | 12/18 |
| default | 1.0018 | 13/18 | 1.0029 | 15/18 |
| delegate | 1.0020 | 12/18 | 1.0021 | 14/18 |
| double_min | 0.9405 | 10/18 | 0.8901 | 9/18 |
| double_poll | 0.9998 | 8/18 | 1.0030 | 13/18 |
| fixed | 0.9998 | 11/18 | 0.9989 | 12/18 |
| force_compute | 1.0038 | 16/18 | 1.0013 | 14/18 |
| half_min | 0.8895 | 5/18 | 1.0269 | 10/18 |
| horizon_0 | 1.0068 | 9/18 | 1.0017 | 11/18 |
| horizon_2 | 0.9662 | 5/18 | 0.9941 | 9/18 |
| migration_off | 0.8749 | 7/18 | 1.0063 | 11/18 |
| mixed_auto | 1.5055 | 18/18 | 1.4005 | 18/18 |
| mixed_compute | 1.0327 | 17/18 | 1.0744 | 17/18 |
| mixed_stream | 0.9940 | 5/18 | 0.9999 | 7/18 |
| move_limit_1 | 1.0152 | 11/18 | 1.0231 | 13/18 |
| move_limit_8 | 0.9964 | 5/18 | 0.9572 | 4/18 |
| no_controller | 0.8856 | 8/18 | 1.0396 | 12/18 |
| outer | 1.1479 | 13/18 | 1.0558 | 12/18 |
| packed | 1.0020 | 11/18 | 1.0007 | 12/18 |
| pool_fraction | 1.0008 | 11/18 | 0.9692 | 6/18 |
| pool_threshold_double | 1.0005 | 10/18 | 1.0036 | 14/18 |
| prefetch_off | 1.0030 | 13/18 | 1.0035 | 15/18 |
| preissue_off | 1.0106 | 16/18 | 1.0158 | 15/18 |
| resident_eligible | 1.0436 | 10/18 | 1.0165 | 12/18 |
| row_only | 1.0265 | 9/18 | 0.9962 | 6/18 |
| self | 1.0130 | 14/18 | 0.9871 | 3/18 |
| share_activation | 1.0061 | 17/18 | 1.0118 | 15/18 |
| share_weight | 0.9958 | 7/18 | 0.9897 | 5/18 |
| single_activation | 1.0017 | 15/18 | 1.0013 | 14/18 |
| single_weight | 1.0028 | 15/18 | 1.0011 | 12/18 |
| spin_1210 | 1.0018 | 14/18 | 1.0009 | 10/18 |
| stream | 0.9781 | 5/18 | 0.9177 | 1/18 |

![Ablations](summary.svg)

## Observations

The default menu has one active frame and no paired handler. Compiling three groups adds a second frame and changes eligible shapes and activation ranges. Restricting it to row-major tiles also removes token-major work. The packed intervention is a repeat control when every range already packs. The resident intervention changes only eligible counts. Forcing outer tiles also changes geometry. Fixed masks reserve one collective group for control, supply and combine. Other groups accept only chains.

The no-controller and mixed-layout ratios use the separately compiled default. The mixed compute and stream rows compare with automatic mode on their own layout. Each paired intervention compares with its single-group counterpart at matched width on the same paired-capable layout. The automatic launch has a single cap class where resource limits exclude a mixed token-major entry. Independent instrumented samples can take different migration paths. First-page wait is a subset of page wait.
