"""Reversible unsigned integer columns for dense diagnostic matrices."""

import numpy as np
from evidence import require


def encode(rows: list) -> dict:
    values = np.asarray(rows)
    require(
        values.ndim == 2
        and min(values.shape) > 0
        and values.dtype.kind in "ui"
        and values.min() >= 0,
        "unsigned record matrix",
    )
    numbers = values.astype("<u8")
    delta = np.diff(numbers, axis=0)
    columns = []
    for col in delta.T:
        # Keep the minimum number of signed bytes. Store byte planes
        # separately so changing low clock bits do not disrupt high bits.
        s = col.view("<i8")
        bits = max(int(s.max(initial=0)), ~int(s.min(initial=0))).bit_length()
        width = 1 + bits // 8
        raw = col.copy().view("u1").reshape(-1, 8)[:, :width].T.tobytes()
        columns.append([width, raw.hex()])
    return dict(count=len(rows), first=numbers[0].tolist(), columns=columns)


def decode(data: dict) -> list:
    count = data["count"]
    first = data["first"]
    columns = data["columns"]
    require(
        type(count) is int
        and count >= 1
        and len(columns) == len(first) > 0
        and all(type(v) is int and 0 <= v < 2**64 for v in first),
        "matrix extent",
    )
    decoded = []
    for initial, (width, payload) in zip(first, columns, strict=True):
        require(
            type(width) is int and 1 <= width <= 8 and len(payload) == 2 * width * (count - 1),
            "matrix column length",
        )
        planes = np.frombuffer(bytes.fromhex(payload), dtype="u1").reshape(width, count - 1).T
        buf = np.empty((count, 8), dtype="u1")
        numbers = buf.view("<u8").ravel()
        numbers[0] = initial
        buf[1:, :width] = planes
        buf[1:, width:] = np.where(planes[:, -1:] >= 128, 255, 0)
        decoded.append(np.cumsum(numbers, dtype="<u8"))
    return np.stack(decoded, axis=1).tolist()


def faults() -> None:
    from evidence import Reject

    matrices = [
        [[0, 42]],
        [[int(i > 0), (1 << 62) - i, i * 128, 255 - i] for i in range(12)],
        [[1 << 44], [0], [1 << 60], [0]],
    ]
    for rows in matrices:
        data = encode(rows)
        require(decode(data) == rows, "matrix round trip")
        data["count"] += 1
        try:
            decode(data)
        except Reject as exc:
            require(str(exc) == "matrix column length", "wrong matrix diagnostic")
        else:
            raise Reject("accepted truncated matrix")
