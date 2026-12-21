# E4. Worker timelines and gap analysis

## Setup

E1 supplies the uninstrumented median and active-weight floor. Separate runs with the same inputs supply production timestamp fractions, a lease log and an executor trace. [Worker records](workers.csv) include the intersection of the initial expert sets in both phases and the observed readiness gap. Each timeline shows the first-to-last span on a worker. Intervals between fragments can contain other work. Markers denote transfers to the worker and register switches.

## Results

| Workload | Slower points | Median gap µs at slower points | Most frequent largest term |
|---|---:|---:|---|
| W1 | 60 | 1333.66 | residual |
| W2 | 60 | 1628.98 | residual |
| W3 | 60 | 1301.08 | residual |
| W4 | 60 | 1725.59 | residual |
| W5 | 60 | 921.41 | residual |

The residual was the largest term for 235 of 300 slower inputs. Among named terms, the tail was largest at 217 inputs. Neither rank proves causation. The raw executor idle-cycle column and the gap between consecutive chains are independent indicators of unfilled execution time. A chain gap can include useful work. Adding it to the estimate would double count some of the other terms.

[All points](gap.csv) and [every slower case](slower.csv) include the leading estimate, the largest named term, a measured diagnostic, ruled-out input or admission errors and a follow-up experiment. The diagnostic quotes the fastest tested E2 intervention when available. Ratios below unity favor the control. Short interventions can be within run-to-run noise. Logged finish times include logging costs. All values are in µs. Each row reconciles both to the streaming floor and to its own fastest baseline.

## Observations

The decomposition is diagnostic. Only the total difference between matched medians is measured directly. Opening uses the fraction through bootstrap and tail uses the latest minus median useful completion fraction. The remaining span scales the trace shares for control, combine and page waits. The data-path term takes only page wait above the entire floor, clipped at zero. It cannot identify the actual bandwidth loss. The dependency proxy uses the mean positive gap from a worker's last up completion to the first ready down dependency, normalized to the logged span. It misses later stalls and can include work before a migrated lease arrives.

Activation charges the measured parallel packing cost for each packed token, scaled to hidden length. The merge estimate charges the largest calibrated two-part service per split unit divided by worker count. The signed residual captures overlap, unclassified gaps, partial size mismatch, and measurement perturbation. Negative residuals indicate over-attribution. The baseline's own excess above the floor is subtracted as a single term. The logs cannot uniquely assign another implementation's latency to Jacquard operations. Direct DRAM and cache traffic requires profiling permission. The [permission test](counters.log) returned ERR_NVGPUCTRPERM. The E2 trace and timestamp fractions are measured on a separate H800 from the E1 graph comparison.


### W1-hot:8-1

![W1-hot:8-1 timeline](W1-hot:8-1.svg)

[Intervals, wait cycles and events](W1-hot:8-1.json)

### W1-hot:8-1024

![W1-hot:8-1024 timeline](W1-hot:8-1024.svg)

[Intervals, wait cycles and events](W1-hot:8-1024.json)

### W1-hot:8-64

![W1-hot:8-64 timeline](W1-hot:8-64.svg)

[Intervals, wait cycles and events](W1-hot:8-64.json)

### W1-natural-1

![W1-natural-1 timeline](W1-natural-1.svg)

[Intervals, wait cycles and events](W1-natural-1.json)

### W1-natural-1024

![W1-natural-1024 timeline](W1-natural-1024.svg)

[Intervals, wait cycles and events](W1-natural-1024.json)

### W1-natural-64

![W1-natural-64 timeline](W1-natural-64.svg)

[Intervals, wait cycles and events](W1-natural-64.json)

### W2-natural-64

![W2-natural-64 timeline](W2-natural-64.svg)

[Intervals, wait cycles and events](W2-natural-64.json)

### W3-natural-64

![W3-natural-64 timeline](W3-natural-64.svg)

[Intervals, wait cycles and events](W3-natural-64.json)

### W4-natural-64

![W4-natural-64 timeline](W4-natural-64.svg)

[Intervals, wait cycles and events](W4-natural-64.json)

### W5-natural-64

![W5-natural-64 timeline](W5-natural-64.svg)

[Intervals, wait cycles and events](W5-natural-64.json)
