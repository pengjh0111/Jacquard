## D1 · Fragment boundaries

Order chains by first MMA issue per CTA. Clamp finish, chain publish, selection and first full to the exposed interval. All zero gaps count. Percentages use pooled time and omit boundaries without a publication clock.

| layout | B | edges | p50 µs | overlap % | tail % | control % | pickup % | full % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 1 | 3310 | 29.920 | 0.000 | 40.500 | 54.452 | 2.371 | 2.630 |
| default | 64 | 19722 | 24.480 | 0.000 | 49.206 | 44.364 | 3.194 | 3.189 |
| default | 1024 | 47802 | 17.888 | 0.000 | 76.835 | 19.947 | 1.842 | 1.356 |
| auto | 1 | 2420 | 12.640 | 16.033 | 24.838 | 62.476 | 6.942 | 5.589 |
| auto | 64 | 18272 | 6.400 | 27.747 | 50.764 | 40.660 | 4.758 | 3.716 |
| auto | 1024 | 76276 | 8.896 | 35.176 | 65.665 | 29.088 | 3.043 | 2.089 |
| compute | 1 | 2420 | 11.840 | 15.992 | 25.697 | 61.861 | 7.224 | 5.070 |
| compute | 64 | 18272 | 6.240 | 28.607 | 51.024 | 40.702 | 4.725 | 3.447 |
| compute | 1024 | 76276 | 8.704 | 41.435 | 66.750 | 28.457 | 2.980 | 1.703 |
| stream | 1 | 2420 | 12.992 | 15.868 | 25.002 | 62.255 | 7.007 | 5.585 |
| stream | 64 | 18272 | 7.424 | 24.967 | 51.670 | 38.810 | 4.896 | 4.509 |
| stream | 1024 | 76276 | 9.248 | 31.537 | 65.226 | 29.268 | 3.077 | 2.317 |
| small | 1 | 634 | 30.656 | 0.000 | 27.872 | 68.217 | 2.216 | 1.675 |
| small | 64 | 6710 | 21.856 | 0.000 | 41.450 | 51.122 | 4.682 | 2.693 |
| small | 1024 | 10182 | 29.568 | 0.000 | 87.226 | 10.847 | 1.219 | 0.696 |

The control interval includes blocked scans and scheduling gaps. Substeps in distribution.csv are inclusive service intervals and can overlap. The group code orders phase, migrated and previously blocked flags. A feed becomes eligible only after chain pickup. The first full interval includes delay waiting for the supplier. The residual from full to first MMA is retained.

| global operation | idle ns | stream ns |
| --- | --- | --- |
| ld.acquire.gpu | 201.500 | 2817.750 |
| atom.cas.acq_rel.gpu | 542.000 | 12015.375 |
| red.add.relaxed.gpu | 75.500 | 75.250 |
| fence.acq_rel.gpu | 397.500 | 8659.750 |
| red then fence | 428.000 | 8565.500 |
| ld.acquire.gpu.u64 | 201.250 | 3038.750 |
| atom.cas.acq_rel.gpu.u64 | 557.750 | 12120.125 |
| fence then red | 413.000 | 8589.125 |

![Exposed switch median (µs)](summary.svg)
