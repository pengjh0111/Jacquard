"""Keep the original native compiler in its own interpreter during compare.run."""

import json
import os
import subprocess

from compare import run

original = os.environ["ORIGINAL_PYTHON"]
state = json.loads(
    subprocess.check_output(
        [
            original,
            "-I",
            "-c",
            """
import json,subprocess,jacquard
from pathlib import Path
root=Path(jacquard.__file__).resolve().parents[2]
def git(*args):
    return subprocess.check_output(["git","-C",root,*args],text=True).strip()
print(json.dumps(dict(commit=git("rev-parse","HEAD"),dirty=bool(git("status","--porcelain")),root=str(root))))
""",
        ],
        text=True,
    )
)
assert state["commit"] == "7043f769e26fe49626d0b33e9bd4ccf0764aa5ac" and not state["dirty"]
original_benchmark = run.benchmark


def benchmark(args, key, workers, stamp):
    stamp["original"] = state
    with_old = dict(workers)
    with_old["jq-original"] = previous
    original_benchmark(args, key, with_old, stamp)


# Remove the linked JQ implementation from the peer set computed inside rounds.
original_rounds = run.rounds


def rounds(*args):
    attempts = original_rounds(*args)
    for a in attempts:
        rows = a["results"]
        peers = {
            k: r["median"]
            for k, r in rows.items()
            if not k.startswith("jq-") and r.get("graph") and r["source"] != "untuned"
        }
        for name in ("jq-default", "jq-original"):
            r = rows.get(name, {})
            if peers and r.get("graph"):
                r["speedups"] = {k: v / r["median"] for k, v in peers.items()}
                r["fastest_ratio"] = min(r["speedups"].values())
    return attempts


class LazyWorker:
    worker = None

    def request(self, job):
        if self.worker is None:
            self.worker = run.Worker(original, "")
        return self.worker.request(job)

    def close(self):
        if self.worker:
            self.worker.close()


previous = LazyWorker()
run.benchmark = benchmark
run.rounds = rounds
try:
    run.main()
finally:
    previous.close()
