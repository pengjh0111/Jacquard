"""Run independent plugin rejection paths in installed vLLM workers."""

import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path


def probe(case):
    import torch

    (entry,) = entry_points(group="vllm.general_plugins", name="jacquard")
    install = entry.load()
    assert not torch.cuda.is_initialized()
    install()
    install()
    print("DISCOVERY", torch.cuda.is_initialized(), flush=True)
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    llm = LLM(
        model=str(Path("model").resolve()),
        skip_tokenizer_init=True,
        dtype="float16" if case == "dtype" else "bfloat16",
        max_model_len=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        gpu_memory_utilization=0.2,
        enforce_eager=True,
        seed=731,
        disable_log_stats=True,
    )
    llm.llm_engine.engine_core.shutdown()
    raise AssertionError("accepted " + case)


if len(sys.argv) > 1:
    probe(sys.argv[1])
else:
    base = json.loads(Path("vllm.json").read_text())
    result = {k: base[k] for k in ("commit", "dirty", "uuid", "versions")}
    result["command"] = "bash reports/m5.2/experiments/plugin/run.sh"
    for case, target in (("dtype", "Jacquard requires dtype"), ("missing", "no exact match")):
        env = os.environ.copy()
        if case == "missing":
            env["XDG_CACHE_HOME"] = str(Path("no-profile").resolve())
        test = subprocess.run(
            [sys.executable, __file__, case],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        Path(case + ".log").write_text(test.stdout)
        print(case, test.returncode, test.stdout[-320:], flush=True)
        assert test.returncode and target in test.stdout
        result[case] = [
            v for v in test.stdout.splitlines() if target in v or v.startswith("DISCOVERY")
        ]
    Path("reject.json").write_text(json.dumps(result, indent=2) + "\n")
