import os
import sys
from dataclasses import replace

from jacquard import DType, Encoding, from_checkpoint
from jacquard.frontend.importer import import_layer

model, ranks = sys.argv[1:]
key, layer = ("JQ_GLM_4_5_AIR_PATH", 1) if model == "glm" else ("JQ_QWEN3_30B_A3B_PATH", 0)
spec, _ = from_checkpoint(os.environ[key], layer=layer, ranks=int(ranks))
if model == "bf16":
    spec = replace(spec, act=Encoding(DType.bf16), weight=Encoding(DType.bf16))
print(import_layer(spec))
