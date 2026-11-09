"""Minimal CEPXS bxslib reader: Fortran sequential records, little-endian 4-byte markers.

  bxs.py A.bxslib B.bxslib   compares two libraries record by record.
"""
import struct
import sys

import numpy as np


def records(path):
    with open(path, "rb") as f:
        d = f.read()
    i, out = 0, []
    while i < len(d):
        n = struct.unpack_from("<I", d, i)[0]
        out.append(d[i + 4:i + 4 + n])
        i += 8 + n
    return out


def load(path):
    r = records(path)
    meta = np.frombuffer(r[1], dtype="<i4")
    return {"title": r[0], "meta": meta, "groups": np.frombuffer(r[2], "<f8"),
            "moments": [np.frombuffer(x, "<f8") for x in r[3:]]}


def rel(x, y):
    s = np.maximum(np.abs(x), np.abs(y)).max()
    return np.abs(x - y).max() / s if s > 0 else 0.0


if __name__ == "__main__":
    a, b = load(sys.argv[1]), load(sys.argv[2])
    print("meta a", a["meta"][:10], "\nmeta b", b["meta"][:10])
    print("title equal", a["title"] == b["title"], len(a["moments"]), len(b["moments"]))
    print("group record max rel diff", rel(a["groups"], b["groups"]))
    for k, (x, y) in enumerate(zip(a["moments"], b["moments"])):
        print(f"moment {k}: max rel diff {rel(x, y):.3e}")
