"""Reversible column storage of the full per-warp clock capture."""

import argparse
import hashlib
import io
import lzma
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from archive import serial, strict, write_once
from clock_index import METHODS
from columns import decode, encode
from evidence import require

FILE = "events.json.xz"
RECORD = np.dtype([("time", "<u8"), ("code", "<u4"), ("value", "<u4")])


def compress(source: Path) -> bytes:
    payload = {}
    for arm in METHODS:
        folder = source / arm
        meta = (folder / "observation.json").read_bytes()
        layers = []
        for index, trace in enumerate(strict(meta)["traces"]):
            data = (folder / f"layer-{index}.npz").read_bytes()
            require(hashlib.sha256(data).hexdigest() == trace["digest"], "source trace digest")
            with np.load(io.BytesIO(data), allow_pickle=False) as doc:
                rows = doc["records"]
                require(rows.dtype == RECORD, "clock packet type")
                layers.append(
                    dict(
                        counts=encode(doc["counts"][:, None]),
                        stamps=encode(doc["stamps"]),
                        records=encode(np.column_stack([rows[k] for k in RECORD.names])),
                    )
                )
        payload[arm] = dict(meta=meta.decode(), layers=layers)
    return lzma.compress(serial(payload))


def restore(data: bytes, target: Path) -> None:
    payload = strict(lzma.decompress(data))
    require(set(payload) == set(METHODS), "clock arm set")
    target.mkdir()
    for arm, record in payload.items():
        folder = target / arm
        folder.mkdir()
        meta = record["meta"].encode()
        write_once(folder / "observation.json", meta)
        for index, (layer, trace) in enumerate(
            zip(record["layers"], strict(meta)["traces"], strict=True)
        ):

            def matrix(name, dtype, layer=layer):
                values = np.array(decode(layer[name]), dtype="<u8")
                out = values.astype(dtype)
                require(
                    np.all(out >= 0) and np.array_equal(values, out.astype("<u8")),
                    "clock column precision",
                )
                return out

            samples = matrix("records", "<u8")
            require(
                samples.shape[1] == 3 and np.all(samples[:, 1:] < 2**32), "clock packet precision"
            )
            rows = np.empty(len(samples), dtype=RECORD)
            for name, column in zip(RECORD.names, samples.T, strict=True):
                rows[name] = column
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                counts=matrix("counts", "<i4").squeeze(1),
                stamps=matrix("stamps", "<i8"),
                records=rows,
            )
            raw = buf.getvalue()
            require(hashlib.sha256(raw).hexdigest() == trace["digest"], "reconstructed NPZ digest")
            write_once(folder / f"layer-{index}.npz", raw)


@contextmanager
def opened(root: Path):
    path = root / FILE
    if not path.exists():
        yield root
        return
    require(not path.is_symlink() and set(root.iterdir()) == {path}, "mixed clock evidence")
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "capture"
        restore(path.read_bytes(), target)
        yield target


def pack(source: Path, target: Path) -> None:
    payload = compress(source)
    require(len(payload) <= 5_000_000, "oversized clock capture")
    with tempfile.TemporaryDirectory() as td:
        check = Path(td) / "clock"
        restore(payload, check)

        def files(base):
            return {p.relative_to(base): p.read_bytes() for p in base.rglob("*") if p.is_file()}

        require(files(source) == files(check), "timeline archive changed")
    target.mkdir()
    write_once(target / FILE, payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("pack", "unpack"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.source, args.target)
    else:
        restore((args.source / FILE).read_bytes(), args.target)
