"""Expand only the probe requests in a scratch copy of the installed revision."""

import gzip
import importlib.util
import json
import re
import sys

import yaml
from jacquard.spec import calibration_key
from jqbench import env

from build import ROOT, path

out = ROOT / "caps"
spec = importlib.util.spec_from_file_location("jacquard.experiment", out / "experiment.py")
drv = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = drv
spec.loader.exec_module(drv)
pkg = drv.package_dir()
target = pkg / "targets/sm90a.yaml"
src = path("W1", "external", "mixed")
meta = json.loads((src / "device.json").read_text())
probes = json.loads((src / "probes.json").read_text())
extra = drv.probe_menu(yaml.safe_load(target.read_text()), meta, [])
(out / "probes.json").write_text(json.dumps(probes + extra))
results = []
for name, caps in (
    ("high184", [136, 184, 184]),
    ("high192", [120, 192, 192]),
    ("high208", [88, 208, 208]),
    ("high200", [104, 200, 200]),
    ("four", [48, 48, 208, 208]),
    ("unbalanced", [96, 208, 208]),
    ("pair64", None),
):
    d = path("W1", "external", name)
    d.mkdir(parents=True, exist_ok=True)
    if caps:
        s = json.loads((src / "schedule.json").read_text())
        c = s["compile"]
        if len(caps) == 4:
            c["kernel"].update(warpgroups=4, threads=512)
            c["modes"][0].update(caps=[128] * 4, executors=["mma"] * 4)
            s["runtime"]["ablation"]["capability_masks"] = [255] * 16
        c["modes"][1].update(caps=caps, executors=["warp"] * (len(caps) - 2) + ["mma"] * 2)
        s["runtime"]["ablation"]["mode"] = "stream"
    else:
        s = json.loads((path("W1", "external", "pair") / "overrides.json").read_text())
    result = dict(name=name, caps=caps, schedule=s)
    (d / "overrides.json").write_text(json.dumps(s))
    try:
        drv._run(
            [
                str(pkg / "bin/jq-compile"),
                "--probes",
                str(out / "probes.json"),
                str(src / "input.mlir"),
                "--target",
                str(target),
                "--device",
                str(src / "device.json"),
                "--policy",
                str(src / "policy.yaml"),
                "--calibration",
                str(pkg / "data/calibration" / (calibration_key(meta) + ".json")),
                "--ops",
                str(pkg / "data/ops.json"),
                "--out-dir",
                str(d),
                "--schedule",
                str(d / "overrides.json"),
            ]
        )
        manifest = json.loads((d / "manifest.json").read_text())
        log = drv._assemble(d, manifest["target"]["nvcc_arch"], [])
        drv._resources(manifest, log)
        result.update(kernel=manifest["kernels"][0], ptxas=log)
        assert not re.search(r"\bC75(?:07|08|09|10|15)\b", log)
        if any(v for k, v in result["kernel"]["resources"].items() if k != "registers"):
            result["rejected"] = "nonzero stack or spills"
        else:
            (d / "manifest.json").write_text(json.dumps(manifest))
            (d / "OK").touch()
    except drv.CompileError as exc:
        result["rejected"] = str(exc)
    print(name, result.get("rejected", "assembled")[-380:])
    results.append(result)
stamp = env.git_state()
stamp.update(command="bash reports/m5.2/experiments/caps/run.sh")
with gzip.open(out / "caps.json.gz", "wt") as f:
    json.dump(dict(stamp=stamp, extra=extra, device=meta, results=results), f)
