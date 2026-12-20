"""Check the current and reference populations while the long graph campaign runs."""

import json
from pathlib import Path
import sys

folder = Path(sys.argv[1]) / "E1"
for file in sorted((folder / "current").glob("W*.json")):
    data = json.loads(file.read_text())
    source = json.loads((folder / "reference" / file.name).read_text())
    assert source["stamp"]["uuid"] == data["stamp"]["uuid"]
    times = []
    for r in data["rows"]:
        default = r["attempts"][-1]["results"].get("jq-default", {})
        if not default.get("graph"):
            print(
                file.name, r["dist"], r["b"], default, r["checks"].get("jq-default", {})
            )
        else:
            times.append(default["median"])
    print(file.name, len(times), len(data["rows"]))
