"""External deadline and a CUDA-independent last-state dump for a diagnostic build."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

folder = Path(os.environ["OUT"])
path = folder / "status.bin"
shape = (1024, 32)
fields = (
    "sequence epoch worker warp issued completed head tail retired credits free_low free_high "
    "feed chain combine control current owner grant_epoch grant_status next end "
    "wait_base wait_expert page stop frame_lease frame_unit frame_base frame_started "
    "frame_done stopped"
).split()
assert len(fields) == shape[1]
state = np.memmap(path, mode="w+", dtype=np.uint32, shape=shape)
state[:] = 0
start = time.monotonic()
proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).with_name("stress.py"))])
try:
    while proc.poll() is None:
        if time.monotonic() - start > 300:
            # No CUDA API call on this branch. An odd sequence identifies
            # a publication interrupted while the fields were changing.
            snapshot = state.copy()
            dump = [dict(zip(fields, row.tolist(), strict=True)) for row in snapshot if row[0]]
            (folder / "timeout.json").write_text(json.dumps(dump, indent=2))
            raise TimeoutError(f"watchdog captured {len(dump)} workers in {folder}")
        time.sleep(0.2)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=15)
