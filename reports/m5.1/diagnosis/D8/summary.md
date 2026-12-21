## D8 · Controller and termination

All rows are timing-build intervals except transfer estimates, which use independent plan launches. Report µs per round including repeated candidate reductions. The final sample that discovers completion has no decision.

| w | route | B | rounds | update | candidate | choose | mail | sleep | total | exit lag | moves | gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | natural | 1 | 9 | 0.953 | 17.415 | 8.345 | 0.622 | 0.708 | 28.043 | 43.872 | 7 | 34.688 |
| W1 | natural | 1024 | 332 | 0.837 | 13.623 | 5.686 | 0.532 | 0.504 | 21.180 | 67.552 | 231 | 1480.992 |
| W1 | natural | 64 | 49 | 0.937 | 18.203 | 11.594 | 1.142 | 0.628 | 32.505 | 42.912 | 80 | 136.064 |
| W1 | zipf:1.2 | 1 | 9 | 1.042 | 16.441 | 8.370 | 0.608 | 0.725 | 27.186 | 41.664 | 7 | -21.472 |
| W1 | zipf:1.2 | 1024 | 343 | 0.773 | 14.948 | 5.813 | 0.650 | 0.782 | 22.965 | 54.240 | 273 | 1479.104 |
| W1 | zipf:1.2 | 64 | 129 | 0.765 | 13.978 | 4.809 | 0.590 | 0.744 | 20.887 | 44.320 | 90 | 131.744 |
| W5 | natural | 1 | 13 | 0.926 | 16.618 | 8.172 | 0.448 | 0.596 | 26.759 | 48.832 | 8 | -29.376 |
| W5 | natural | 1024 | 684 | 1.024 | 9.099 | 1.119 | 0.036 | 0.572 | 11.850 | 51.232 | 36 | 1099.296 |
| W5 | natural | 64 | 37 | 1.006 | 17.994 | 13.114 | 1.283 | 0.532 | 33.929 | 46.336 | 66 | 97.712 |
| W5 | zipf:1.2 | 1 | 13 | 0.815 | 15.399 | 7.163 | 0.482 | 0.554 | 24.414 | 43.072 | 7 | -4.352 |
| W5 | zipf:1.2 | 1024 | 656 | 0.924 | 10.067 | 1.210 | 0.042 | 0.638 | 12.881 | 50.784 | 40 | 712.880 |
| W5 | zipf:1.2 | 64 | 157 | 0.749 | 13.246 | 3.525 | 0.333 | 0.394 | 18.247 | 42.176 | 56 | 111.504 |

Choose is the decision remainder including synchronization. Mail brackets successful inbox publication. The source estimate uses the latest predecessor completion on the source, the transfer time and the hidden dependency. The separate forecast includes the entire remaining queue. Positive gain means earlier issue at the final destination. It cannot establish causal net speedup. A small negative lag is possible because notify is timed after publication.

![Mean controller round (µs)](summary.svg)
