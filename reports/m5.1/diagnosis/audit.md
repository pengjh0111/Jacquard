# Recomputed checks and cross-table statistics

| set | GPU | rows | accepted | rejected | ABBA | retry | final drift >3% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D2 | 1 | 480 | 480 | 0 | 480 | 3 | 0 |
| D3 | 0 | 144 | 144 | 0 | 48 | 1 | 0 |
| D5 | 2 | 6 | 6 | 0 | 6 | 0 | 0 |
| D6 | 2 | 72 | 72 | 0 | 72 | 0 | 0 |
| D7 | 0 | 24 | 18 | 6 | 18 | 0 | 0 |
| D9 | 0 | 180 | 144 | 36 | 0 | 0 | 0 |
| D10 | 2 | 480 | 480 | 0 | 480 | 5 | 1 |
| D11 | 0 | 45 | 45 | 0 | 45 | 1 | 0 |

## Observation overhead

| build | pairs | p10 µs | median µs | p90 µs | median ratio |
| --- | --- | --- | --- | --- | --- |
| directtime | 36 | 8.560 | 55.992 | 236.808 | 1.049 |
| log | 146 | 99.576 | 129.008 | 240.936 | 1.120 |
| repeat | 6 | -35.192 | 75.392 | 129.208 | 1.077 |
| timestamps | 146 | -42.888 | -2.176 | 12.608 | 0.997 |
| timing | 164 | 6.608 | 41.488 | 154.805 | 1.046 |
| trace | 194 | -2.195 | 20.560 | 248.037 | 1.030 |

## D1 publication and edge position

| menu | B | edges | missing | ahead % | first µs | later µs |
| --- | --- | --- | --- | --- | --- | --- |
| auto | 1 | 2420 | 0 | 17.355 | 0.000 | 12.832 |
| auto | 64 | 18272 | 0 | 33.248 | 0.000 | 6.688 |
| auto | 1024 | 76276 | 0 | 48.066 | 0.000 | 9.120 |
| compute | 1 | 2420 | 0 | 16.860 | 0.000 | 12.032 |
| compute | 64 | 18272 | 0 | 33.083 | 0.000 | 6.592 |
| compute | 1024 | 76276 | 0 | 48.492 | 0.000 | 8.928 |
| default | 1 | 3310 | 0 | 0.000 | 29.216 | 45.840 |
| default | 64 | 19722 | 0 | 0.000 | 26.288 | 23.584 |
| default | 1024 | 47802 | 0 | 0.000 | 18.928 | 17.856 |
| small | 1 | 634 | 0 | 0.000 | 81.136 | 19.552 |
| small | 64 | 6710 | 0 | 0.000 | 28.608 | 21.312 |
| small | 1024 | 10182 | 0 | 0.000 | 18.272 | 32.304 |
| stream | 1 | 2420 | 0 | 16.736 | 0.000 | 13.408 |
| stream | 64 | 18272 | 0 | 33.324 | 0.000 | 7.872 |
| stream | 1024 | 76276 | 0 | 48.096 | 0.000 | 9.440 |

## D1 mixed auto coverage

| B | service | samples | covered % |
| --- | --- | --- | --- |
| 1 | chain_pickup | 2420 | 43.932 |
| 1 | expand | 2420 | 16.495 |
| 1 | feed_pickup | 504 | 41.368 |
| 1 | full | 2420 | 25.668 |
| 1 | inbox | 2420 | 52.870 |
| 1 | issue | 2420 | 22.905 |
| 1 | prime | 2420 | 22.512 |
| 1 | publish | 2420 | 88.013 |
| 1 | select | 2420 | 28.327 |
| 64 | chain_pickup | 18272 | 39.229 |
| 64 | expand | 18272 | 51.446 |
| 64 | feed_pickup | 1946 | 54.396 |
| 64 | full | 18272 | 32.628 |
| 64 | inbox | 10095 | 50.268 |
| 64 | issue | 9554 | 42.492 |
| 64 | prime | 18272 | 41.237 |
| 64 | publish | 18272 | 44.168 |
| 64 | select | 10091 | 42.599 |
| 1024 | chain_pickup | 76276 | 65.755 |
| 1024 | expand | 76276 | 50.880 |
| 1024 | feed_pickup | 38282 | 51.930 |
| 1024 | full | 76276 | 34.707 |
| 1024 | inbox | 16838 | 59.615 |
| 1024 | issue | 14090 | 48.877 |
| 1024 | prime | 76276 | 50.831 |
| 1024 | publish | 76276 | 45.972 |
| 1024 | select | 16826 | 59.811 |

## D2 ratio of paired speedups

| case | control | all | B=1024 |
| --- | --- | --- | --- |
| L1-32 | L0-1 | 0.999 | 1.010 |
| L1-8 | L0-1 | 0.999 | 1.012 |
| L2-2 | L4-1 | 1.334 | 1.489 |
| L3-1 | L2-2 | 1.000 | 0.998 |
| L3-32 | L2-2 | 0.997 | 1.008 |
| L3-8 | L2-2 | 0.998 | 1.017 |
| L6-2 | L0-1 | 1.173 | 1.481 |
| L6-32 | L0-1 | 1.172 | 1.488 |

## D4 first call at W=131

| experts | ns |
| --- | --- |
| 8 | 12512.000 |
| 64 | 12464.000 |
| 128 | 12448.000 |

## D5 P5 graph speedup

1.01084

## D6 replay accuracy

| layout | n | used | median absolute % |
| --- | --- | --- | --- |
| auto | 66 | 63 | 6.614 |
| default | 66 | 65 | 1.995 |

## D7 production speedup

| workload | D | ratio |
| --- | --- | --- |
| W1 | D3 | 0.999 |
| W1 | D4 | 1.009 |
| W3 | D3 | 1.015 |
| W3 | D4 | 1.007 |

## D8 controller and transfer intervals

2431 rounds and 901 transfers.

| interval | p10 µs | median µs | p90 µs |
| --- | --- | --- | --- |
| controller minus notify | 4.800 | 8.176 | 13.395 |
| final_begin minus notify | 5.898 | 8.416 | 16.704 |
| final_end minus final_begin | 36.406 | 36.960 | 37.686 |
| exit minus final_end | 0.064 | 0.064 | 0.064 |
| exit minus notify | 42.250 | 45.328 | 53.939 |
| poll50 | 2.627 | 2.720 | 3.094 |
| early | -135.040 | 549.952 | 2881.856 |
| forecast_gain | -1509.235 | 63.492 | 818.418 |
| samples | 0.640 | 0.768 | 1.216 |
| candidates | 6.464 | 11.552 | 13.824 |
| transfers | 0.736 | 0.800 | 2.368 |
| mail | 0.000 | 0.000 | 0.000 |
| sleep | 0.160 | 0.640 | 1.024 |
| total | 9.056 | 13.184 | 17.280 |

## D10 equal cut check

All 136 equal-cut two-part trials passed bitwise comparison. 24 had different cuts.

## D11 reuse

| pass | B/ns/SM |
| --- | --- |
| 1 | 18.618 |
| 2 | 23.306 |
| 3 | 23.719 |
| 4 | 31.001 |
