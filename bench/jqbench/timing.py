from collections.abc import Callable, Sequence

import numpy as np
import torch


def time_calls(
    calls: Sequence[Callable], warmup: int = 5, reps: int = 50, *, raw: bool = False
) -> dict:
    """Run inside the engine's dedicated stream context."""
    stream = torch.cuda.current_stream()
    for call in calls:
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for call in calls:
            call()
    for _ in range(warmup):
        graph.replay()
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(reps)
    ]
    for begin, end in pairs:
        begin.record()
        graph.replay()
        end.record()
    pairs[-1][1].synchronize()
    elapsed = [begin.elapsed_time(end) for begin, end in pairs]
    samples = np.array(elapsed) * 1000 / len(calls)
    if raw:
        return dict(samples_us=samples.tolist(), events_ms=elapsed, calls=len(calls), warmup=warmup)
    return dict(zip(("median", "p10", "p90"), np.percentile(samples, [50, 10, 90]), strict=True))
