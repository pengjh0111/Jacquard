"""Join the detector runs to their idle window and test the evidence cutoff."""

import copy
import gzip
import lzma
import shlex
from pathlib import Path

from archive import strict
from evidence import Reject, require
from monitors import validate
from retirement.collect import TOOLS, failures, verify


def bind(doc: dict, command: list) -> None:
    """Join the supervisor, collector and the four detector paths in invocation order."""
    cmd = shlex.split(doc["stamp"]["command"])
    expected = [doc["tools"][v]["path"] for v in TOOLS]
    tail = command[command.index("--") + 1 :]
    require(
        len(tail) == 5 + len(TOOLS)
        and tail[0] == "bash"
        and Path(tail[1]).parts[-2:] == ("retirement", "run.sh")
        and tail[2] == "--out"
        and Path(tail[3]).is_absolute()
        and tail[4:] == ["--tools", *expected]
        and cmd[1:2] == ["-u"]
        and len(cmd) >= 3
        and Path(cmd[2]).parts[-2:] == ("retirement", "collect.py")
        and cmd[3:] == tail[2:],
        "retirement invocation",
    )


def read(path: Path, revision: str) -> dict:
    doc = strict(lzma.decompress(path.read_bytes()))
    report = verify(doc, Path(__file__).resolve().parents[4], revision)
    rows = [
        strict(r) for r in gzip.decompress(path.with_suffix(".guard.gz").read_bytes()).splitlines()
    ]
    window = validate(rows, [doc["stamp"]], slack_mib=192, exit_status=int(bool(failures(report))))
    bind(doc, rows[0]["command"])
    return {"window": window, "tools": report, "native": failures(report)}


def faults(path: Path) -> None:
    doc = strict(lzma.decompress(path.read_bytes()))
    root = Path(__file__).resolve().parents[4]
    rev = doc["stamp"]["commit"]
    read(path, rev)
    guard = strict(gzip.decompress(path.with_suffix(".guard.gz").read_bytes()).splitlines()[0])
    for reason in (
        "retirement invocation",
        "retirement matrix",
        "retirement build expert_lanes",
        "retirement action page_pool-sync",
        "retirement action page_reuse-single",
        "incomplete page hazards",
        "refill address",
    ):
        altered = copy.deepcopy(doc)
        current = altered["tools"][TOOLS[-1]]["runs"]
        if reason == "retirement invocation":
            altered["stamp"]["command"] += " --other"
        elif reason == "retirement matrix":
            del altered["tools"][TOOLS[0]]
        elif reason.startswith("retirement build"):
            altered["images"]["expert_lanes"]["sources"] = altered["images"]["expert"]["sources"]
        elif reason.endswith("page_pool-sync"):
            current[0]["binary"] = altered["images"]["fragment"]["sha256"]
        elif reason.endswith("page_reuse-single"):
            current[-7]["command"][-2] = "2"
        else:
            row = current[-6]
            text = row["output"]
            if reason == "incomplete page hazards":
                row["output"] = text.replace("Potential WAR", "Dropped WAR", 1)
            else:
                row["output"] = text.replace("Read Thread (", "Read Thread (9", 1)
            require(text != row["output"], "absent retirement witness")
        try:
            verify(altered, root, rev)
            bind(altered, guard["command"])
        except Reject as exc:
            require(str(exc) == reason, f"wrong retirement rejection {exc}")
        else:
            raise Reject("accepted retirement fault " + reason)
