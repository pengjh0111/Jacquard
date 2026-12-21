"""Archive production handler probes and entry resource use from E2 builds."""

import argparse
import csv
import json
from pathlib import Path


def read(file):
    return json.loads(file.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    folder = out / "results"
    folder.mkdir(exist_ok=True)
    entries = []
    for file in sorted((out / "E2").glob("W*.json")):
        w, routing, case = file.stem.split("-")
        meta = read(file)
        stamp = meta["stamp"]
        assert not stamp["dirty"]
        cfg = meta["schedule"]["compile"]
        tables = meta["schedule"]["runtime"]["tables"]
        run = out / "artifacts" / w / routing / case / "production"
        if run.exists():
            probes = read(run / "probes.json")
            if not entries:
                (folder / "probes.json").write_text(
                    json.dumps(dict(stamp=stamp, probes=probes)) + "\n"
                )
            assert probes == read(folder / "probes.json")["probes"]
            assert cfg == read(run / "schedule.json")["compile"]
        for i, metrics in enumerate(meta["resources"]):
            entries.append(
                dict(
                    w=w,
                    route=routing,
                    case=case,
                    entry=i,
                    **metrics,
                    groups=cfg["kernel"]["warpgroups"],
                    modes=len(cfg["modes"]),
                    page_up=cfg["pool"]["page_k"][0],
                    page_down=cfg["pool"]["page_k"][1],
                    depth=cfg["pool"]["window"],
                    pre=meta["schedule"]["runtime"]["pool"]["preissue"]["depth"],
                    route_form=cfg["route"]["form"],
                    splits=cfg["route"]["splits"],
                    strategy=json.dumps(tables["strategy"], sort_keys=True),
                    feed=json.dumps(tables["feed"]),
                    command=stamp["command"],
                    commit=stamp["commit"],
                    dirty=stamp["dirty"],
                )
            )
    assert len(entries) >= 28
    with (folder / "resources.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    menu = read(folder / "probes.json")
    assert all(r["commit"] == menu["stamp"]["commit"] for r in entries)
    lines = [
        "# Register and handler probes",
        "",
        "The driver compiles each operation with its launch size, initial cap and region cap. An accepted handler still has to pass the assembled entry check. The [probe records](probes.json) and [production entries](resources.csv) come from the E2 builds. A dash indicates a missing resource report after an assembler rejection.",
        "",
        "| Operation | Family | N | S | Threads | Initial | Cap | Registers | Stack | Spill stores | Spill loads | Codes | Legal |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for x in menu["probes"]:
        family = (
            ("token" if x["token"] else "row") if x["share"] == "none" else "share " + x["share"]
        )
        if x["kind"] != "chain":
            family = "—"
        cells = [x["kind"], family, x["n"], x["s"], x["threads"], x["launch"], x["cap"]]
        cells += [
            x.get(k, "—")
            for k in ("registers", "stack_bytes", "spill_store_bytes", "spill_load_bytes")
        ]
        cells += [", ".join(x["codes"]) or "—", "yes" if x["legal"] else "no"]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += [
        "",
        "## Default entries",
        "",
        "| Workload | Source | Registers | Stack | Spills | Groups | Modes | Up K | Down K | Depth | Preissue | Route | Splits |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in entries:
        if r["case"] == "default":
            lines.append(
                "| {w} | {route} | {registers} | {stack_bytes} | {spill_store_bytes} / {spill_load_bytes} | {groups} | {modes} | {page_up} | {page_down} | {depth} | {pre} | {route_form} | {splits} |".format(
                    **r
                )
            )
    (folder / "menu.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
