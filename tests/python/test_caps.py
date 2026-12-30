"""Exercise the compiler's hardware description reader without CUDA."""

import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
OPT = ROOT / "build/compiler/tools/jq-opt/jq-opt"
GPU = ROOT / "targets/gpu"
LINK = ROOT / "targets/link/nvlink.yaml"


def read_specs(gpu: Path, link: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [OPT, f"--jq-attach-specs=gpu={gpu} link={link} ranks=4 sms=13"],
        text=True,
        capture_output=True,
        input="module {}",
    )


@pytest.mark.parametrize("gpu", sorted(GPU.glob("*.yaml")), ids=lambda path: path.stem)
def test_descriptions(gpu: Path) -> None:
    result = read_specs(gpu, LINK)
    assert not result.returncode, result.stderr
    for value in [gpu.stem, LINK.stem, "jq.sms = 13", "jq.ranks = 4"]:
        assert value in result.stdout


@pytest.mark.parametrize("key", ["mma.issue_warps", "mma.tile.n.step", "access", "publish"])
def test_invalid_description(tmp_path: Path, key: str) -> None:
    gpu = GPU / "sm90.yaml"
    source = gpu if key.startswith("mma.") else LINK
    data = yaml.safe_load(source.read_text())
    if key == "mma.issue_warps":
        del data["mma"]["issue_warps"]
    elif key == "mma.tile.n.step":
        data["mma"]["tile"]["n"]["step"] = 0
    elif key == "access":
        data[key].append("invalid")
    else:
        del data[key]
    path = tmp_path / source.name
    path.write_text(yaml.safe_dump(data))
    result = read_specs(path, LINK) if source == gpu else read_specs(gpu, path)
    assert result.returncode and f"{path}.{key}" in result.stderr, result.stderr
