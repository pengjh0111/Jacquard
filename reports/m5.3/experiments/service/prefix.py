"""Compare the disputed decision with the same preceding decode history."""

import json
import os
import sys
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.plugins import load_general_plugins

load_general_plugins()
root = Path(sys.argv[1])
plugin = os.environ["JQ_VLLM"]
data = json.loads((root / "vllm.json").read_text())
assert data["runs"]["run1"][1]["tokens"][2][:3] == data["runs"]["run0"][1]["tokens"][2][:3]
llm = LLM(
    model=str(root / "model"),
    skip_tokenizer_init=True,
    dtype="bfloat16",
    max_model_len=64,
    max_num_seqs=4,
    max_num_batched_tokens=64,
    gpu_memory_utilization=0.2,
    enforce_eager=False,
    seed=731,
    disable_log_stats=True,
)
try:
    rows = []
    for n in [1, 3]:
        requests = [{"prompt_token_ids": list(range(4, 12 + i))} for i in range(n)]
        results = llm.generate(
            requests,
            SamplingParams(
                temperature=0, max_tokens=6, ignore_eos=True, detokenize=False, logprobs=5
            ),
            use_tqdm=False,
        )
        rows.append(
            [
                dict(
                    tokens=r.outputs[0].token_ids,
                    top=[{k: v.logprob for k, v in top.items()} for top in r.outputs[0].logprobs],
                )
                for r in results
            ]
        )
    fixed = [
        {"prompt_token_ids": list(range(4, 12 + i)) + data["runs"]["run0"][1]["tokens"][i][:3]}
        for i in range(3)
    ]
    forced = llm.generate(
        fixed,
        SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False, logprobs=5),
        use_tqdm=False,
    )
    top = [{k: v.logprob for k, v in r.outputs[0].logprobs[0].items()} for r in forced]
    doc = dict(
        command="bash reports/m5.3/experiments/service/prefix.sh",
        commit=data["commit"],
        dirty=data["dirty"],
        uuid=data["uuid"],
        plugin=plugin,
        rows=rows,
        forced=fixed,
        prefill_top=top,
    )
    (root / ("prefix-" + plugin + ".json")).write_text(json.dumps(doc, indent=2))
finally:
    llm.llm_engine.engine_core.shutdown()
