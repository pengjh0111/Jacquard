"""Retain individual token receipt times from fixed loopback SSE requests."""

import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


def trial(port, record, arm):
    payload = dict(
        model="smoke",
        prompt=list(range(4, 12)),
        max_tokens=6,
        temperature=0,
        ignore_eos=True,
        stream=True,
        return_token_ids=True,
    )
    req = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    def one():
        offsets = []
        ids = []
        start = time.monotonic_ns()
        with urlopen(req, timeout=45) as res:
            for line in res:
                t = time.monotonic_ns() - start
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                choices = json.loads(line[6:])["choices"]
                for result in choices:
                    tokens = result["token_ids"] or []
                    assert len(tokens) <= 1
                    if tokens:
                        offsets.append(t)
                        ids.extend(tokens)
        assert len(ids) == payload["max_tokens"]
        return dict(ids=ids, receipt_ns=offsets, total_ns=time.monotonic_ns() - start)

    record.update(
        command="bash reports/m5.2/experiments/streaming/run.sh",
        arm=arm,
        payload=payload,
        warmups=[one() for _ in range(5)],
        trials=[one() for _ in range(50)],
    )
    record["memory"] = [
        s.split("] ")[-1]
        for s in Path("server.log").read_text().splitlines()
        if any(
            k in s for k in ("Model loading took", "GPU KV cache size", "Graph capturing finished")
        )
    ]
    Path(f"stream-{arm}.json").write_text(json.dumps(record) + "\n")
