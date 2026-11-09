"""Standalone CEPXS-BFP BXSLIB reader mirroring framework/materials/multi_group_xs/cepxs_import.cc
(CSDA row format)."""
import struct
import numpy as np


def _records(path):
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    while pos < len(data):
        (n,) = struct.unpack_from("<I", data, pos)
        pos += 4
        payload = data[pos:pos + n]
        pos += n
        (tail,) = struct.unpack_from("<I", data, pos)
        pos += 4
        assert tail == n
        yield payload


def _bounds(vals, G):
    nb = G + 1

    def valid(s):
        w = vals[s:s + nb]
        if len(w) < nb or not np.all(np.isfinite(w)):
            return False
        if np.any(w[:-1] <= 0) or w[-1] < 0:
            return False
        return np.all(w[:-1] > w[1:])

    def window(s):
        w = vals[s:s + nb]
        return len(w) == nb and np.all(np.isfinite(w)) and np.all(w > 0) and np.any(w[1:] != w[:-1])

    for test in (valid, window):
        if test(96):
            return vals[96:96 + nb].copy()
        for s in range(len(vals) - nb + 1):
            if test(s):
                return vals[s:s + nb].copy()
    raise RuntimeError("no group structure")


def read_csda(path, material_id=0):
    recs = list(_records(path))
    meta = np.frombuffer(recs[1], dtype="<i4")
    G, nmat, ne = int(meta[0]), int(meta[1]), int(meta[2])
    tot_row, self_row, nmom = int(meta[3]) - 1, int(meta[4]) - 1, int(meta[5])
    bounds = _bounds(np.frombuffer(recs[2], dtype="<f8"), G)
    tables = [np.frombuffer(r, dtype="<f8") for r in recs[3:3 + nmat * nmom]]
    assert len(tables) == nmat * nmom
    sig = np.zeros((nmom, G, G))  # sig[l, g_to, g_from]
    sigma_t = np.zeros(G)
    S = np.zeros(G)
    first_transfer = min(self_row, tot_row + 1)
    for mom in range(nmom):
        t = tables[material_id * nmom + mom]
        for gto in range(G):
            for row in range(ne):
                v = t[row + ne * gto]
                if mom == 0:
                    if row == 4:
                        S[gto] = v
                    elif row == tot_row:
                        sigma_t[gto] = v
                if row < first_transfer or v == 0.0:
                    continue
                if row < self_row:
                    gfrom = self_row - row + gto
                elif row == self_row:
                    gfrom = gto
                else:
                    gfrom = gto - (row - self_row)
                if 0 <= gfrom < G:
                    sig[mom, gto, gfrom] = v
    # Species-reset aware widths (matches e_upper_bounds_ in LoadFromCEPXS)
    upper = np.array([bounds[0] if bounds[g] <= bounds[g + 1] else bounds[g] for g in range(G)])
    dE = upper - bounds[1:]
    return dict(G=G, L=nmom - 1, sigma_t=sigma_t, sig=sig, S=S, bounds=bounds, dE=dE,
                E=0.5 * (upper + bounds[1:]))
