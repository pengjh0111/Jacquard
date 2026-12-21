## D11 · Repeated traversal

The P6 schedule runs the existing weight-sharing handler with N=64 in each half. The stock pair menu uses N=8. The main comparison uses the 128-token pair and the default 64-token tile. W1 is hot:8.

| w | B | wide speedup | byte ratio | default ns/page | wide ns/page | N8 speedup |
| --- | --- | --- | --- | --- | --- | --- |
| W1 | 256 | 0.627 | 0.941 | 1894.049 | 1670.862 | 1.237 |
| W1 | 512 | 0.606 | 0.895 | 2026.926 | 1717.385 | 0.866 |
| W1 | 1024 | 0.744 | 0.844 | 2117.240 | 1822.478 | 0.747 |
| W2 | 256 | 0.477 | 1.000 | 803.891 | 1633.453 | 0.571 |
| W2 | 512 | 0.564 | 1.000 | 838.458 | 1669.363 | 0.483 |
| W2 | 1024 | 0.741 | 0.698 | 856.947 | 1775.260 | 0.476 |
| W4 | 256 | 0.575 | 0.641 | 797.741 | 1692.296 | 0.301 |
| W4 | 512 | 0.515 | 0.600 | 796.568 | 1843.359 | 0.237 |
| W4 | 1024 | 0.537 | 0.556 | 796.061 | 1869.355 | 0.219 |

Page times are trace chain durations divided by page counts. Tile shapes and bytes per page differ. Reuse rates use the per-SM median for sequential passes on a private MiB. A faster repeat can reflect caching and cannot establish an L2 hit fraction.

![Repeat traversal (B/ns/SM)](summary.svg)
