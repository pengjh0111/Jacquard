"""Collect original assembler usage, failed menus and graph references."""

import csv

from build import HERE, load, path


def write(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


records = []
for w in ("W1", "W5"):
    for mode in ["internal", "external"]:
        for n in ("L0", "L2", "L4", "L5", "L6", "L6-full"):
            for kind in ["prod", "P1", "trace", "time"]:
                d = path(w, mode, n, kind)
                if not (d / "ptxas.log").exists():
                    continue
                if kind == "prod" and not (d / "OK").exists():
                    (HERE / "D2" / f"{w}-{mode}-{n}.log").write_text((d / "ptxas.log").read_text())
                    continue
                if not (d / "OK").exists():
                    continue
                a = load(d)
                c = a.schedule["compile"]
                k = a.manifest["kernels"][0]
                records.append(
                    dict(
                        w=w,
                        routing=mode,
                        layout=n,
                        build=kind,
                        warpgroups=c["kernel"]["warpgroups"],
                        capacity=c["fragments"]["capacity"],
                        page_k=c["pool"]["page_k"][0],
                        window=c["pool"]["window"],
                        dynamic_smem=k["smem_bytes"],
                        **k["resources"],
                    )
                )
write(HERE / "D2/resources.csv", records)
with (HERE.parent / "experiments/E1/latency.csv").open() as f:
    write(
        HERE / "D2/reference.csv",
        [
            {k: r[k] for k in ["workload", "route", "b", "best", "version", "best_us", "weight_us"]}
            for r in csv.DictReader(f)
            if r["workload"] in ("W1", "W5") and int(r["b"]) in (1, 4, 16, 64, 256, 1024)
        ],
    )
with (HERE / "patches/rejections.txt").open("w") as f:
    for w, m, n, k in [
        ("W1", "internal", "L6", "prod"),
        ("W1", "internal", "L0", "P4d4"),
        ("W3", "internal", "L0", "P4d4"),
        ("W4", "external", "pair64", "prod"),
        ("W4", "external", "pair32", "prod"),
        ("W1", "internal", "pair16", "prod"),
        ("W1", "internal", "mma16", "prod"),
    ]:
        p = path(w, m, n, k) / "error"
        if p.exists():
            print(w, m, n, k, file=f)
            print(p.read_text().split("jacquard.driver.CompileError:")[-1].strip(), file=f)
