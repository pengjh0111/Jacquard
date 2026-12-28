"""Exercise full and incremental schedule contracts on native artifacts."""

import json
import shutil
import subprocess
from pathlib import Path

from contracts.suffix import sha
from jacquard import driver

PKG = driver.package_dir()
COMPILER = PKG / "bin/jq-compile"
TRACKED = ("schedule.json", "runtime.bin", "compile_report.json")


def compile_args(template: Path, dst: Path, calibration: Path, update: Path) -> list:
    return [
        COMPILER,
        template / "input.mlir",
        "--target",
        PKG / "targets/sm90a.yaml",
        "--ops",
        PKG / "data/ops.json",
        "--policy",
        template / "policy.yaml",
        "--device",
        template / "device.json",
        "--probes",
        template / "probes.json",
        "--calibration",
        calibration,
        "--out-dir",
        dst,
        "--schedule",
        update,
    ]


def load(directory: Path, name: str = "schedule.json") -> dict:
    return json.loads((directory / name).read_text())


def probe(
    root: Path,
    folder: Path,
    case: str,
    patch: dict,
    expected: str | None,
    calibration: Path,
    template: Path,
) -> tuple:
    paired = {}
    reports = {}
    for incremental in (False, True):
        label = (
            ("provider_runtime" if incremental else "provider_compile")
            if case == "provider"
            else ("update_" if incremental else "") + case
        )
        path = root / label
        path.mkdir()
        update = path / "update.json"
        update.write_text(json.dumps(patch))
        command = compile_args(template, path, calibration, update)
        if incremental:
            for file in TRACKED:
                shutil.copyfile(folder / file, path / file)
            command = [COMPILER, "--runtime-only", "--schedule", update, "--out-dir", path]
        result = subprocess.run(command, capture_output=True, text=True, timeout=45)
        observed = result.stderr.splitlines()[0] if result.stderr else ""
        if expected:
            if result.returncode != 1 or expected not in observed:
                raise ValueError(
                    f"{case}: {expected} not rejected, {result.returncode} {observed[:300]}"
                )
            for f in TRACKED:
                if (incremental and sha(folder / f) != sha(path / f)) or (
                    not incremental and (path / f).exists()
                ):
                    raise ValueError(f"{case} wrote {f} after failure")
        else:
            result.check_returncode()
            report = load(path, "compile_report.json")
            reports[label] = {k: report[k] for k in ("predictions", "tables", "services")}
            if load(path)["runtime"]["tables"] != report["tables"]:
                raise ValueError(f"{case} report table mismatch")
        paired[label] = dict(
            update=patch,
            incremental=incremental,
            observed=observed,
            expected=expected or "resolved",
            exit=result.returncode,
            files={f: sha(path / f) for f in TRACKED if (path / f).exists()},
        )
    if not expected:
        a, b = paired
        if reports[a] != reports[b] or any(
            (root / a / f).read_bytes() != (root / b / f).read_bytes() for f in TRACKED[:2]
        ):
            raise ValueError(f"{case}: inconsistent full/update service or device words")
    return paired, reports


def exercise(base: Path, work: Path) -> tuple:
    w1 = base / "W1-external"
    w2 = base / "W2-internal"
    calibration = PKG / "data/calibration" / (load(w1 / "normal")["device"] + ".json")
    cases = {}
    pairs = {}
    control = load(w1 / "normal")
    n = len(control["compile"]["variants"])
    for key, patch, why in [
        ("old", {"schema": 8}, "unknown schema value"),
        ("unknown", {"runtime": {"unsupported": 1}}, "runtime.unsupported: unknown field"),
        (
            "migrate",
            {"runtime": {"ablation": {"migrate": True}}},
            "requires runtime.ablation migrate=false",
        ),
        (
            "invalid_override",
            {"runtime": {"ablation": {"strategy": "unsupported"}}},
            "runtime.ablation.strategy",
        ),
        (
            "zero_packed",
            {
                "runtime": {
                    "ablation": {"strategy": "packed"},
                    "tables": {"up_source_cost": [0] * (2 * n)},
                }
            },
            "missing or overflowing Up service",
        ),
    ]:
        rows, _ = probe(work, w1 / "normal", key, patch, why, calibration, w1 / "normal")
        cases.update(rows)
    providers = load(w2 / "normal")["runtime"]["tables"]["feed"]
    if "delegate" not in providers:
        raise ValueError("C2 requires delegated starting service")
    rows, details = probe(
        work,
        w2 / "normal",
        "provider",
        {"runtime": {"tables": {"feed": ["self"] * len(providers)}}},
        None,
        calibration,
        w2 / "normal",
    )
    cases.update(rows)
    pairs["C2"] = details["provider_compile"]
    # Fill every middle-prime coordinate except one. A broken resolver
    # cannot pass by failing on another service earlier in menu order.
    cal = json.loads(calibration.read_text())
    cells = cal["groups"]["fragment"]
    key = "64_3_2_128_1_1_0_1_0_1"
    for name, value in list(cells.items()):
        if name.startswith("64_3_1_"):
            cells[name.replace("_3_1_", "_3_2_", 1)] = value
    saved = cells.pop(key)
    request = {"runtime": {"pool": {"preissue": {"depth": 2}}}}
    for complete in (False, True):
        tag = "complete" if complete else "missing"
        if complete:
            cells[key] = saved * 1.25
        file = work / (tag + ".json")
        file.write_text(json.dumps(cal))
        initial = work / tag
        initial.mkdir()
        # Freeze the original templates and strategy. Fixture services are
        # synthetic. The released calibration is never edited.
        config = initial / "config.json"
        constraints = {
            "compile": control["compile"],
            "runtime": {
                "pool": control["runtime"]["pool"],
                "tables": {
                    name: control["runtime"]["tables"][name] for name in ("strategy", "feed")
                },
            },
        }
        config.write_text(json.dumps(constraints))
        subprocess.run(compile_args(w1 / "normal", initial, file, config), check=True)
        # Full and incremental requests see identical compiled resources.
        update = {
            "compile": control["compile"],
            "runtime": {
                "pool": request["runtime"]["pool"],
                "tables": constraints["runtime"]["tables"],
            },
        }
        rows, details = probe(
            work,
            initial,
            tag + "_prime",
            update,
            None if complete else "missing fragment service " + key,
            file,
            w1 / "normal",
        )
        if complete:
            pairs["C1"] = details["complete_prime"]
        else:
            cases.update(rows)
    return cases, pairs
