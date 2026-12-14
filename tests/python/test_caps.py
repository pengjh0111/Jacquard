"""Check device-pass preprocessor gates independently of the local GPU."""

import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("target", sorted((ROOT / "targets").glob("*.yaml")), ids=lambda p: p.stem)
def test_capability_macros(target: Path, tmp_path: Path) -> None:
    spec = yaml.safe_load(target.read_text())
    copy = spec["copy"]
    caps = {
        "WGMMA": spec["mma"]["family"] == "warpgroup_async",
        "SETMAXNREG": "realloc" in spec["regs"],
        "CLUSTER": spec["cluster"]["max_portable"] > 1,
        "DSMEM": spec["cluster"]["dsmem"],
        "REMOTE_ARRIVE": spec["sync"]["remote_arrive"],
        "TMA": copy["tma"],
        "TMA_MULTICAST": copy["tma_multicast"],
        "ST_ASYNC": copy["st_async"],
        "BULK": copy["bulk"],
        "BULK_PREFETCH": copy["bulk_prefetch_l2"],
        "CP_ASYNC": copy["cp_async"],
        "CACHE_HINT": copy["cache_hint"],
        "PDL": spec["launch"]["pdl"],
    }
    source = tmp_path / "caps.cu"
    checks = "".join(
        f"#if defined(JQ_CAP_{key}) != {int(enabled)}\n#error {key}\n#endif\n"
        for key, enabled in caps.items()
    )
    source.write_text('#include "jq/l0/caps.cuh"\n#ifdef __CUDA_ARCH__\n' + checks + "#endif\n")
    subprocess.run(
        ["nvcc", "-ptx", "-arch=" + spec["nvcc_arch"], "-I", ROOT / "lib", source],
        cwd=tmp_path,
        check=True,
    )
