"""Lossless storage of CUDA event arrays, including exact off-grid values."""

import hashlib
import lzma
from pathlib import Path

import numpy as np
from archive import serial, strict, write_once
from evidence import Reject, require


def encode(raw: bytes) -> bytes:
    """Use an integer predictor only where it reproduces the binary32 bits."""
    data = strict(raw)
    values = []
    for item in data["records"]:
        timing = item["timing"]
        events = timing.pop("events_ms")
        require(len(events) == 50, "event count")
        values.extend(events)
        del timing["samples_us"]
    numbers = np.asarray(values, dtype="<f4")
    require(
        np.isfinite(numbers).all() and (numbers > 0).all() and numbers.tolist() == values,
        "event precision",
    )
    # A 32 ns predictor is only an encoding. Escape every other bit
    # pattern verbatim, even when its value is very close to a tick.
    ticks = np.rint(numbers.astype(np.float64) * (1e6 / 32))
    escape = (ticks > 0xFFFFFFFF) | ((ticks * (32 / 1e6)).astype("<f4") != numbers)
    integers = np.where(escape, 0, ticks).astype("<u4")
    planes = integers.view("u1").reshape(-1, 4).T.tobytes()
    data["event_columns"] = dict(
        predicted=planes.hex(),
        exact=numbers[escape].tobytes().hex(),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    result = serial(data)
    require(serial(decode(result)) == raw, "event payload changed")
    return result


def decode(line: bytes) -> dict:
    data = strict(line)
    block = data.pop("event_columns")
    count = 50 * len(data["records"])
    require(
        block.keys() == {"predicted", "exact", "sha256"}
        and count > 0
        and len(block["predicted"]) == count * 8,
        "event column length",
    )
    planes = np.frombuffer(bytes.fromhex(block["predicted"]), dtype="u1")
    ticks = planes.reshape(4, count).T.copy().view("<u4").ravel()
    exact = np.frombuffer(bytes.fromhex(block["exact"]), dtype="<f4")
    require(len(exact) == np.count_nonzero(ticks == 0), "event escape count")
    values = (ticks.astype(np.float64) * (32 / 1e6)).astype("<f4")
    values[ticks == 0] = exact
    for item, group in zip(data["records"], values.reshape(-1, 50), strict=True):
        timing = item["timing"]
        require(
            "events_ms" not in timing and "samples_us" not in timing and timing["calls"] > 0,
            "ambiguous event stream",
        )
        timing["events_ms"] = group.tolist()
        timing["samples_us"] = [ms * 1000 / timing["calls"] for ms in timing["events_ms"]]
    require(hashlib.sha256(serial(data)).hexdigest() == block["sha256"], "event payload changed")
    return data


def pack(raw: bytes) -> bytes:
    result = b"".join(encode(line) + b"\n" for line in raw.splitlines())
    require(
        b"".join(serial(decode(line)) + b"\n" for line in result.splitlines()) == raw, "event file"
    )
    return lzma.compress(result, preset=6)


def faults() -> None:
    events = [float(np.float32(0.0128)), float(np.float32(0.000011))] * 25
    timing = dict(calls=2, events_ms=events, samples_us=[v * 1000 / 2 for v in events])
    row = dict(records=[dict(timing=timing)])
    good = encode(serial(row))
    require(decode(good) == row, "event inverse")
    for key, reason in (("predicted", "event column length"), ("exact", "event escape count")):
        bad = strict(good)
        bad["event_columns"][key] = bad["event_columns"][key][8:]
        try:
            decode(serial(bad))
        except Reject as exc:
            require(str(exc) == reason, "event fault diagnostic")
        else:
            raise Reject("accepted truncated " + key)
    timing["samples_us"][0] += 1
    try:
        encode(serial(row))
    except Reject as exc:
        require(str(exc) == "event payload changed", "event normalization diagnostic")
    else:
        raise Reject("accepted stale normalized event")


if __name__ == "__main__":
    import sys

    source, target = map(Path, sys.argv[1:])
    write_once(target, pack(lzma.decompress(source.read_bytes())))
