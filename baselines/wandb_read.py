"""Read an offline wandb run file (run-*.wandb) without network or `wandb sync` (wandb 0.31 has no offline reader).
The file is a leveldb-style log of protobuf Records (32 KiB blocks, 7-byte headers: crc, length, type full/first/
middle/last); works on a file still being written. Prints record counts and the first/last history rows.
Usage: python wandb_read.py RUN.wandb [KEY ...]  (with KEY: print _step and those keys for every history row)
"""
import json
import struct
import sys
from collections import Counter

from wandb.proto import wandb_internal_pb2 as pb


def records(path):
    b = open(path, "rb").read()
    assert b[:4] == b":W&B", path
    pos, bs, cur, out = 7, 32768, b"", []
    while pos + 7 <= len(b):
        off = pos % bs
        if bs - off < 7:
            pos += bs - off
            continue
        _crc, ln, ty = struct.unpack("<IHB", b[pos:pos + 7])
        pos += 7
        if ty == 0 and ln == 0:
            break
        data = b[pos:pos + ln]
        if len(data) < ln:  # record still being written: stop at the last complete one
            break
        pos += ln
        if ty == 1:
            out.append(data)
        elif ty == 2:
            cur = data
        elif ty == 3:
            cur += data
        elif ty == 4:
            out.append(cur + data)
    for d in out:
        r = pb.Record()
        r.ParseFromString(d)
        yield r


def history(path):
    for r in records(path):
        if r.WhichOneof("record_type") == "history":
            yield {(i.key or "/".join(i.nested_key)): json.loads(i.value_json) for i in r.history.item}


if __name__ == "__main__":
    path, keys = sys.argv[1], sys.argv[2:]
    c = Counter(r.WhichOneof("record_type") for r in records(path))
    print("records:", dict(c))
    rows = list(history(path))
    if keys:
        for h in rows:
            if any(k in h for k in keys):
                print({k: h.get(k) for k in ["_step", *keys] if k in h})
    else:
        print("history rows:", len(rows))
        if rows:
            print("first:", rows[0])
            print("last:", rows[-1])
