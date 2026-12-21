"""Start the installed OpenAI-compatible API on loopback with local token IDs."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

vocab = {f"t{i}": i for i in range(256)}
tok = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(
    tokenizer_object=tok,
    unk_token="t0",
    bos_token="t1",
    eos_token="t2",
    pad_token="t3",
    model_max_length=64,
).save_pretrained("model")
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
args = [
    sys.executable,
    "-m",
    "vllm.entrypoints.openai.api_server",
    "--model",
    str(Path("model").resolve()),
    "--served-model-name",
    "smoke",
    "--host",
    "127.0.0.1",
    "--port",
    str(port),
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "64",
    "--max-num-seqs",
    "4",
    "--max-num-batched-tokens",
    "64",
    "--gpu-memory-utilization",
    "0.2",
    "--seed",
    "731",
]
arm = os.getenv("JQ_STREAM_ARM")
if arm:
    args.append("--no-enable-prefix-caching")
server = subprocess.Popen(
    args, stdout=Path("server.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True
)


def call(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(
        f"http://127.0.0.1:{port}" + path, data=body, headers={"Content-Type": "application/json"}
    )
    with urlopen(req, timeout=45) as res:
        return res.read()


try:
    for _attempt in range(240):
        if server.poll() is not None:
            raise RuntimeError("server exited, see server.log")
        try:
            call("/health")
            break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError("vLLM startup")
    results = []
    for n in (1, 3, 2, 1):
        job = dict(
            model="smoke",
            prompt=[list(range(4, 12 + j)) for j in range(n)],
            max_tokens=6,
            temperature=0,
            ignore_eos=True,
        )
        out = json.loads(call("/v1/completions", job))
        assert out["usage"]["completion_tokens"] == n * 6
        results.append(
            dict(input=job, text=[c["text"] for c in out["choices"]], usage=out["usage"])
        )
    record = dict(
        commit=Path("commit").read_text().strip(),
        dirty=False,
        command="bash reports/m5.2/experiments/serve/run.sh",
        args=args,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        results=results,
    )
    if arm:
        from streaming import trial

        trial(port, record, arm)
    else:
        Path("serve.json").write_text(json.dumps(record, indent=2) + "\n")
finally:
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
