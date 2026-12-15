#!/usr/bin/env python3
"""Generate the CEPXS-BFP libraries used by the OpenSn CEPXS benchmarks and the angular-multigrid
study, with one CEPXS executable and one rule for every library.

Decks (../decks) are the SAND89-2211 Results Guide inputs (Lorence, Morel, Valdez, 1990; plastic
written with DENSITY as its own secondary-keyword line, which this CEPXS requires). The standard
library is the deck as written. The CSDA library is the same deck with a MONTE-CARLO card after
the title (the restricted-CSD BFP form OpenSn's CSDA solver reads); no deck uses the CSDA card.

Usage:
  generate_libraries.py benchmark OUTDIR [--compare REPO_XS_DIR] [--cepxs-dir DIR]
  generate_libraries.py mmg OUTDIR [--orders 15 11 9 7 5 3] [--cepxs-dir DIR]
DIR (default: $CEPXS_DIR) holds the CEPXS executable a.out and its data files tape9 and tape10.
Each run writes OUTDIR/MANIFEST.txt with the executable's MD5 and every library's SHA-256.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DECKS = os.path.join(HERE, "..", "decks")

# deck file: (standard library name, CSDA library name or None)
BENCHMARK = {
    "al_40ge.inp": ("Al_40ge_p15_CEPXS_standard.bxslib", "Al_40ge_p15_CEPXS_CSDA.bxslib"),
    "cu_40ge_40gp.inp": ("Cu_40ge_40gp_p15_CEPXS_standard.bxslib",
                         "Cu_40ge_40gp_p15_CEPXS_CSDA.bxslib"),
    "al_50ge_30gp.inp": ("Al_50ge_30gp_p7_CEPXS_standard.bxslib",
                         "Al_50ge_30gp_p7_CEPXS_CSDA.bxslib"),
    "plastic.inp": ("plastic.bxslib", "plastic_csda.bxslib"),
    "w_50ge_30gp_50gpos.inp": ("W_50ge_30gp_50gpos_p15_CEPXS_standard.bxslib",
                               "W_50ge_30gp_50gpos_p15_CEPXS_CSDA.bxslib"),
}
# CSDA library name: (deck file, Legendre order) of benchmark libraries at a lower order
BENCHMARK_ORDERS = {"Al_40ge_p7_CEPXS_CSDA.bxslib": ("al_40ge.inp", 7)}
# deck file: CSDA library name pattern for the study, {L} = Legendre order
MMG = {
    "al_40ge.inp": "Al_40ge_p{L}_CEPXS_CSDA.bxslib",
    "cu_40ge_40gp.inp": "Cu_40ge_40gp_p{L}_CEPXS_CSDA.bxslib",
    "plastic.inp": "plastic_p{L}_csda.bxslib",
}


def read_deck(name):
    with open(os.path.join(DECKS, name)) as f:
        return f.read()


def csda_deck(deck):
    """Insert MONTE-CARLO after the title line pair."""
    lines = deck.splitlines(keepends=True)
    assert lines[0].strip().lower() == "title", "deck must start with TITLE"
    return "".join(lines[:2] + ["MONTE-CARLO\n"] + lines[2:])


def with_order(deck, order):
    out, n = re.subn(r"(?im)^(\s*legendre\s+)\d+", rf"\g<1>{order}", deck)
    assert n == 1, "deck must have one LEGENDRE card"
    return out


def run_cepxs(cepxs_dir, deck, dest):
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "cepinp"), "w") as f:
            f.write(deck)
        for tape in ("tape9", "tape10"):
            shutil.copy(os.path.join(cepxs_dir, tape), tmp)
        subprocess.run([os.path.join(cepxs_dir, "a.out")], cwd=tmp, check=True,
                       capture_output=True)
        lib = os.path.join(tmp, "bxslib")
        if not os.path.exists(lib) or os.path.getsize(lib) == 0:
            with open(os.path.join(tmp, "cepout")) as f:
                raise RuntimeError(f"CEPXS produced no library for {dest}:\n{f.read()[-2000:]}")
        shutil.copy(lib, dest)
        shutil.copy(os.path.join(tmp, "cepinp"), dest + ".inp")


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["benchmark", "mmg"])
    ap.add_argument("outdir")
    ap.add_argument("--compare", help="directory of checked-in libraries to compare against")
    ap.add_argument("--orders", type=int, nargs="+", default=[15, 11, 9, 7, 5, 3])
    ap.add_argument("--cepxs-dir", default=os.environ.get("CEPXS_DIR"),
                    help="directory with a.out, tape9, and tape10 (default: $CEPXS_DIR)")
    a = ap.parse_args()
    if not a.cepxs_dir:
        ap.error("give --cepxs-dir or set CEPXS_DIR")
    cepxs = os.path.join(a.cepxs_dir, "a.out")
    os.makedirs(a.outdir, exist_ok=True)

    jobs = []
    if a.mode == "benchmark":
        for deck_name, (std, csda) in BENCHMARK.items():
            deck = read_deck(deck_name)
            jobs.append((std, deck))
            if csda:
                jobs.append((csda, csda_deck(deck)))
        for name, (deck_name, order) in BENCHMARK_ORDERS.items():
            jobs.append((name, csda_deck(with_order(read_deck(deck_name), order))))
    else:
        for deck_name, pattern in MMG.items():
            deck = read_deck(deck_name)
            for order in a.orders:
                jobs.append((pattern.format(L=order), csda_deck(with_order(deck, order))))

    manifest = [f"CEPXS a.out md5 {digest(cepxs, 'md5')}"]
    for name, deck in jobs:
        dest = os.path.join(a.outdir, name)
        run_cepxs(a.cepxs_dir, deck, dest)
        line = f"{name} sha256 {digest(dest, 'sha256')}"
        if a.compare:
            ref = os.path.join(a.compare, name)
            line += ("  [identical to checked-in]" if os.path.exists(ref)
                     and digest(ref, "sha256") == digest(dest, "sha256") else "  [CHANGED]")
        manifest.append(line)
        print(line)
    with open(os.path.join(a.outdir, "MANIFEST.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")


if __name__ == "__main__":
    main()
