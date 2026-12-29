"""Recount sanitizer statuses from the terminal summaries and separate controls."""

import copy
import hashlib
import lzma
import re
from pathlib import Path

from archive import strict
from evidence import Reject, require

NATIVE = {
    *(
        f"test_{name}-{check}"
        for name in ("combine_unit", "dispatch", "expert")
        for check in ("memcheck", "synccheck", "initcheck", "racecheck")
    ),
    *(f"test_{name}-synccheck" for name in ("gather_rows", "tma_rows", "page_pool", "fragment")),
    *("native-test_" + name for name in ("page_pool", "fragment", "expert")),
    "native-test_dispatch-racecheck",
    "native-test_expert-racecheck",
}
CONTROLS = {
    *(f"{prefix}-{mode}" for prefix in ("plain", "barrier") for mode in range(5)),
    *(f"queue-{mode}{suffix}" for mode in range(2) for suffix in ("", "-racecheck")),
    *("serial-test_" + name for name in ("page_pool", "fragment", "expert")),
    "serial-test_expert-racecheck",
}


def inspect(log: dict, name: str) -> tuple:
    text = log["output"]
    require(type(log["exit"]) is int and log["exit"] in (0, 1) and text.strip(), "detector exit")
    if name.startswith("plain-") or name in ("queue-0", "queue-1"):
        expected = "queue" if name.startswith("queue-") else "mode " + name[-1]
        require(
            text.strip() == expected + " payload verified" and log["exit"] == 0, "payload check"
        )
        return 0, 0
    lines = text.splitlines()
    require(
        lines[0] == "========= COMPUTE-SANITIZER"
        and sum("SUMMARY:" in line for line in lines) == 1,
        "sanitizer log extent",
    )
    if name.endswith("-racecheck"):
        match = re.fullmatch(
            r"========= RACECHECK SUMMARY: (\d+) hazards? displayed "
            r"\((\d+) errors?, (\d+) warnings?\)",
            lines[-1],
        )
        require(match is not None, "racecheck summary")
        count, errors, warnings = map(int, match.groups())
        require(
            count <= errors + warnings and (count > 0) == bool(errors + warnings),
            "racecheck counts",
        )
    else:
        match = re.fullmatch(r"========= ERROR SUMMARY: (\d+) errors?", lines[-1])
        require(match is not None, "detector summary")
        errors, warnings = int(match[1]), 0
    require(bool(log["exit"]) == bool(errors or warnings), "summary contradicts exit")
    if name.startswith("queue-"):
        require("queue payload verified" in lines, "missing queue result")
    return errors, warnings


def verify(record: dict, revision: str) -> dict:
    files, logs = record["files"], record["logs"]
    require(
        record["commit"] == revision == files["revision"].strip()
        and record["dirty"] is False
        and record["command"]
        and files["tool.txt"]
        and "Uncommitted changes: 0" in files["env.txt"]
        and revision in files["env.txt"],
        "detector source",
    )
    for name, file in (("source.sha256", "barrier.cu"), ("queue.sha256", "queue.cu")):
        require(
            files[name].split()[0]
            == hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest(),
            "detector fixture",
        )
    require(logs.keys() == NATIVE | CONTROLS, "detector cases")
    summaries = {name: inspect(log, name) for name, log in logs.items()}

    def section(domain):
        return {k: summaries[k] for k in sorted(domain) if any(summaries[k])}

    return dict(cases=len(logs), native=section(NATIVE), controls=section(CONTROLS))


def read(path: Path, revision: str) -> dict:
    return verify(strict(lzma.decompress(path.read_bytes())), revision)


def faults(path: Path) -> None:
    doc = strict(lzma.decompress(path.read_bytes()))
    revision = doc["commit"]
    verify(doc, revision)
    for reason in ("detector cases", "summary contradicts exit", "sanitizer log extent"):
        bad = copy.deepcopy(doc)
        log = bad["logs"]["test_expert-synccheck"]
        if reason == "detector cases":
            del bad["logs"]["test_expert-synccheck"]
        elif reason == "summary contradicts exit":
            log["exit"] = 1 - log["exit"]
        else:
            log["output"] = log["output"].split("ERROR SUMMARY:")[0]
        try:
            verify(bad, revision)
        except Reject as exc:
            require(str(exc) == reason, "detector diagnostic")
        else:
            raise Reject("accepted " + reason)
