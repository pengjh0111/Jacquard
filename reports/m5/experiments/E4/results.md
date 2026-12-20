# E4. Work and waits on W1

Each row shows one worker. A column represents one of 128 equal time bins. The dominant executor-cycle category is placed at the item midpoint. Missing samples are blank. A red marker is a migration, a black marker is a mode change. The component table below reports proxies and an explicit unassigned residual.

![natural at 1 tokens](natural-1.svg)
![natural at 64 tokens](natural-64.svg)
![natural at 1024 tokens](natural-1024.svg)
![hot:8 at 1 tokens](hot-8-1.svg)
![hot:8 at 64 tokens](hot-8-64.svg)
![hot:8 at 1024 tokens](hot-8-1024.svg)

[Gap reconciliation in µs](gap.csv). Opening and tail are scaled span fractions. The residual includes idle and dependency time, unsaturated bandwidth, overlapping work and trace perturbation. Weight wait alone cannot identify a bandwidth loss. The hardware counter request was denied.
