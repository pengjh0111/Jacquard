"""Reversible column storage for raw paired controls. No timing outliers are removed."""

import hashlib

import numpy as np
from archive import serial
from evidence import require

FIELDS = ("artifact", "physical", "identity", "errors", "plans")


def codes(stream: str) -> dict:
    """Encode complete checked transactions. Require a byte-identical inverse."""
    warp, tag, value = np.frombuffer(bytes.fromhex(stream), "<u4").reshape(-1, 3).T
    require(len(warp) and warp.max() < 65536 and np.all(warp[1:] >= warp[:-1]), "loan warp order")
    offer = value[tag == 120]
    result = value[tag == 121]
    require(len(offer) == len(result) > 0, "loan decision count")
    tokens = ((offer >> 16) << 5) | (((offer & 65535) >> 6) << 3) | result
    out = dict(
        counts=np.bincount(warp[tag == 120]).astype("<u4").tobytes().hex(),
        decisions=tokens.astype("u1").tobytes().hex(),
        tickets=value[tag == 122].tobytes().hex(),
    )
    require(packets(out) == stream, "lossy loan transaction")
    return out


def packets(columns: dict) -> str:
    counts = np.frombuffer(bytes.fromhex(columns["counts"]), "<u4")
    tokens = np.frombuffer(bytes.fromhex(columns["decisions"]), "u1").astype("<u4")
    require(0 < len(counts) <= 65536 and int(counts.sum()) == len(tokens) > 0, "loan column extent")
    ticket = np.frombuffer(bytes.fromhex(columns["tickets"]), "<u4")
    result = tokens & 7
    origin = tokens >> 5
    require(
        np.isin(result, [0, 6, 7]).all() and np.isin(origin, [4, 6, 7]).all(), "loan column tag"
    )
    claimed = result != 0
    require(len(ticket) == int(claimed.sum()), "loan column count")
    # Every opening is followed by one decision and one return. Only a
    # successful claim has a dispatch and matching completion in between.
    length = 3 + 2 * claimed
    start = np.cumsum(length) - length
    finish = start + length - 1
    selected = start[claimed]
    raw = np.empty((int(length.sum()), 3), dtype="<u4")
    raw[:, 0] = np.repeat(np.repeat(np.arange(len(counts)), counts), length)
    raw[start, 1] = 120
    raw[start, 2] = (origin << 16) | (((tokens >> 3) & 3) << 6)
    raw[start + 1, 1] = 121
    raw[start + 1, 2] = result
    raw[selected + 2, 1] = 90 + result[claimed]
    raw[selected + 2, 2] = ticket
    raw[selected + 3, 1] = 122
    raw[selected + 3, 2] = ticket
    raw[finish, 1] = 123
    raw[finish, 2] = result
    return raw.tobytes().hex()


def transform(point: dict, dictionary: dict, *, packing: bool) -> None:
    """Share only identical complete subtrees within one experiment key."""
    lookup = {}

    def fields(doc):
        for k in FIELDS:
            if k not in doc:
                continue
            if packing:
                key = (k, serial(doc[k]))
                if key not in lookup:
                    bucket = dictionary.setdefault(k, [])
                    lookup[key] = len(bucket)
                    bucket.append(doc[k])
                doc[k] = lookup[key]
            else:
                i = doc[k]
                require(type(i) is int and 0 <= i < len(dictionary[k]), "study dictionary index")
                doc[k] = dictionary[k][i]

    for session in point["groups"].values():
        for item in session["admission"].values():
            fields(item)
            run = item["run"]
            fields(run)
            for layer in run.get("loans", {}).get("layers", []):
                if packing:
                    layer["columns"] = codes(layer.pop("packets"))
                else:
                    layer["packets"] = packets(layer.pop("columns"))
        for attempt in session["attempts"]:
            for result in attempt["results"].values():
                fields(result)
                for obs in result["observations"]:
                    fields(obs)
                    if packing:
                        raw = np.array(obs.pop("events_ms"), "<f4")
                        require(raw.shape == (50,) and obs["calls"] > 0, "study timing shape")
                        obs["events_binary32"] = raw.tobytes().hex()
                        del obs["samples_us"]
                    else:
                        values = np.frombuffer(bytes.fromhex(obs.pop("events_binary32")), "<f4")
                        require(len(values) == 50 and obs["calls"] > 0, "study timing shape")
                        obs["events_ms"] = values.tolist()
                        obs["samples_us"] = [v * 1000 / obs["calls"] for v in obs["events_ms"]]


def loans_only(point: dict) -> dict:
    """Keep every offer through rejoin. Index unrelated standalone dispatches by digest."""
    from loans import check

    group = point["groups"].get("borrowing")
    if group is None:
        return point
    for item in group["admission"].values():
        original = check(item, point["layers"])
        for layer in item["run"]["loans"]["layers"]:
            raw = bytes.fromhex(layer["packets"])
            data = np.frombuffer(raw, dtype="<u4").reshape(-1, 3)
            tags = data[:, 1]
            # In the validated state machine a selected loan dispatch is
            # immediately preceded by the issue result on this warp.
            keep = tags >= 120
            keep[1:] |= tags[:-1] == 121
            layer["full_packets"] = hashlib.sha256(raw).hexdigest()
            layer["standalone"] = int((~keep).sum())
            layer["packets"] = data[keep].tobytes().hex()
        require(original == check(item, point["layers"]), "changed loan count")
    return point


def encode(point: dict) -> dict:
    original = hashlib.sha256(serial(point)).hexdigest()
    dictionary = {}
    transform(point, dictionary, packing=True)
    return dict(point=point, dictionary=dictionary, original=original)


def decode(row: dict) -> dict:
    point = row["point"]
    transform(point, row["dictionary"], packing=False)
    require(
        hashlib.sha256(serial(point)).hexdigest() == row["original"], "lossy study reconstruction"
    )
    return point


def faults() -> None:
    """Dropped packets and non-reconstructible measurements must invalidate packing."""
    from archive import strict
    from evidence import Reject

    items = np.array(
        [
            [2, 120, 7 << 16],
            [2, 121, 0],
            [2, 123, 0],
            [17, 120, (4 << 16) | 64],
            [17, 121, 6],
            [17, 96, 8],
            [17, 122, 8],
            [17, 123, 6],
        ],
        dtype="<u4",
    )
    raw = items.tobytes().hex()
    require(packets(codes(raw)) == raw, "loan round trip")
    run = dict(identity=dict(uuid="unit"), loans=dict(layers=[dict(packets=raw)]))
    obs = dict(identity=run["identity"], calls=4, events_ms=[0.125] * 50, samples_us=[31.25] * 50)
    attempt = dict(results=dict(queue=dict(observations=[obs])))
    doc = dict(groups=dict(borrowing=dict(admission=dict(queue=dict(run=run)), attempts=[attempt])))
    positive = serial(doc)
    require(serial(decode(encode(strict(positive)))) == positive, "study round trip")
    for v in (0.1250000000001, 0.25):
        obs["events_ms"][4] = v
        try:
            decode(encode(strict(serial(doc))))
        except Reject as exc:
            if str(exc) != "lossy study reconstruction":
                raise
        else:
            raise Reject("accepted rounded event or stale sample")
    items[-2, 2] = 9
    try:
        codes(items.tobytes().hex())
    except Reject as exc:
        require(str(exc) == "lossy loan transaction", "wrong loan identity diagnostic")
    else:
        raise Reject("accepted different completion key")
    malformed = codes(raw)
    malformed["tickets"] = ""
    try:
        packets(malformed)
    except Reject as exc:
        if str(exc) != "loan column count":
            raise
    else:
        raise Reject("accepted truncated loan column")
