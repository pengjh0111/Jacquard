"""Reversible column storage for raw paired controls. No timing outliers are removed."""

import hashlib

import numpy as np
from archive import serial
from evidence import require

FIELDS = ("artifact", "physical", "identity", "errors", "plans")
TAGS = (96, 97, 120, 121, 122, 123)


def codes(packets: str) -> dict:
    warp, tag, value = np.frombuffer(bytes.fromhex(packets), "<u4").reshape(-1, 3).T
    require(len(warp) and warp.max() < 65536 and np.all(warp[1:] >= warp[:-1]), "loan warp order")
    require(np.isin(tag, TAGS).all(), "loan column tag")
    return dict(
        counts=np.bincount(warp).astype("<u4").tobytes().hex(),
        tags=tag.astype("u1").tobytes().hex(),
        values=[value[tag == k].tobytes().hex() for k in TAGS],
    )


def packets(columns: dict) -> str:
    counts = np.frombuffer(bytes.fromhex(columns["counts"]), "<u4")
    tags = np.frombuffer(bytes.fromhex(columns["tags"]), "u1")
    require(
        len(counts) <= 65536 and int(counts.sum()) == len(tags) and np.isin(tags, TAGS).all(),
        "loan column extent",
    )
    raw = np.empty((len(tags), 3), dtype="<u4")
    raw[:, 0] = np.repeat(np.arange(len(counts)), counts)
    raw[:, 1] = tags
    for k, values in zip(TAGS, columns["values"], strict=True):
        data = np.frombuffer(bytes.fromhex(values), "<u4")
        take = tags == k
        require(len(data) == int(take.sum()), "loan column count")
        raw[take, 2] = data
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

    items = np.array([[2, 120, 7 << 16], [2, 121, 0], [2, 123, 0], [17, 96, 8]], dtype="<u4")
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
    malformed = codes(raw)
    malformed["values"][0] = ""
    try:
        packets(malformed)
    except Reject as exc:
        if str(exc) != "loan column count":
            raise
    else:
        raise Reject("accepted truncated loan column")
