import os
import sys
from pathlib import Path

import jacquard as jq
from compare.workloads import SPECS
from jqbench import env

env.require_idle(0)
print(env.stamp())
spec = jq.MoESpec.from_json(SPECS["W1"])
opts = dict(cache=Path(os.environ["CACHE_CHECK"]))
if sys.argv[1] == "after":
    try:
        jq.prepare(spec, read_only=True, **opts)
    except jq.CompileError as ex:
        assert "no exact match" in str(ex)
        print(str(ex))
    else:
        raise AssertionError("old cache entry accepted")
entry = jq.prepare(spec, **opts)
assert jq.prepare(spec, read_only=True, **opts).dir == entry.dir
print("hit", entry.dir)
