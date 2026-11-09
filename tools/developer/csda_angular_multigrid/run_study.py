#!/usr/bin/env python3
"""Rerun every problem of the CSDA angular-multigrid note and measure time to solution.

Each case is one SteadyStateSourceSolver solve of drivers/csda_case.py (setup and solve timed
between MPI barriers). Cases run one at a time, ranks bound to cores, OPENSN_NUM_THREADS=1, and
only when the node is idle, so the timings of different schemes are comparable. Short cases are
repeated and summarized by the median. A case is not started if its estimated run would overlap
the quiet window (default 23:00-07:00, when the nightly CI runs), and it waits for the window to
end instead. Results are appended to OUT/results.jsonl; finished runs are skipped on restart.

  run_study.py run --build BUILD_DIR --source-root OPENSN_TREE --out OUT [--only REGEX]
  run_study.py list
  run_study.py summary --out OUT

BUILD_DIR goes on PYTHONPATH (pyopensn); OPENSN_TREE provides test/assets/mesh/cube3.2.msh.
Libraries come from xs/benchmark and xs/mmg next to this script (tools/generate_libraries.py).
"""
import argparse
import datetime as dt
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
XS = os.path.join(HERE, "xs", "mmg")
DRIVER = os.path.join(HERE, "drivers", "csda_case.py")

SCHEMES = {"SI": [], "WGDSA": ["--wgdsa", "1"], "MG": ["--mmg", "1"],
           "MG+WGDSA": ["--mmg", "1", "--wgdsa", "1"]}
LIBS = {  # name: (file pattern, extra driver args, slab width for 0.54 g/cm2)
    "Al": ("Al_40ge_p{L}_CEPXS_CSDA.bxslib", [], 0.2),
    "Cu": ("Cu_40ge_40gp_p{L}_CEPXS_CSDA.bxslib",
           ["--particle-order", "electron", "photon", "--electron-groups", "40"], 0.0603),
    "plastic": ("plastic_p{L}_csda.bxslib", [], 0.54),
}


def lib(name, L):
    pattern, extra, _ = LIBS[name]
    return ["--lib", os.path.join(XS, pattern.format(L=L))] + extra


def case(name, group, ranks, est_min, args):
    return {"name": name, "group": group, "ranks": ranks, "est_min": est_min, "args": args}


def cases():
    out = []
    # 1D vacuum slab, 0.54 g/cm2, S16, Richardson, 200 cells: schemes x libraries x orders.
    for libname, (_, _, width) in LIBS.items():
        for L in (15, 11, 9, 7, 5, 3):
            for s in ("SI", "WGDSA", "MG", "MG+WGDSA"):
                if s == "SI" and not (libname == "Al" and L == 15):
                    continue
                if s == "MG" and L != 15 and libname != "Al":
                    continue
                out.append(case(f"slab_{libname}_P{L}_{s}", "slab" if L == 15 else "order", 1,
                                8 if s == "SI" else 2,
                                ["--geom", "slab", "--width", str(width), "--cells", "200",
                                 "--npolar", "16"] + lib(libname, L) + SCHEMES[s]))
    # 1D Krylov: GMRES(30) on the Al slab, and the III-1a plastic beam.
    for s in ("SI", "WGDSA", "MG", "MG+WGDSA"):
        tag = "none" if s == "SI" else s
        out.append(case(f"krylov_Al_slab_{tag}", "krylov", 1, 2,
                        ["--geom", "slab", "--width", "0.2", "--cells", "200", "--npolar", "16",
                         "--method", "petsc_gmres"] + lib("Al", 15) + SCHEMES[s]))
        out.append(case(f"krylov_iii1a_{tag}", "krylov", 1, 2,
                        ["--geom", "slab", "--width", "0.5", "--cells", "50", "--npolar", "16",
                         "--source", "beam", "--single-aggregation", "1", "--tol", "1e-12",
                         "--its", "5000", "--method", "petsc_gmres"]
                        + lib("plastic", 15) + SCHEMES[s]))
    # 1D and 2D reflecting (infinite medium), Al P15.
    for geom, width, cells, extra, label in (
            ("slab", "0.2", "200", [], "refl_slab_0p2"),
            ("slab", "0.001", "4", [], "refl_slab_0p001"),
            ("square", "0.001", "4", ["--nazimuthal", "32"], "refl_square")):
        for s in ("SI", "WGDSA", "MG", "MG+WGDSA"):
            if s in ("SI", "WGDSA") and label == "refl_slab_0p2":
                continue
            out.append(case(f"{label}_{s}", "reflect", 1, 10 if s == "SI" else 3,
                            ["--geom", geom, "--width", width, "--cells", cells, "--npolar", "16",
                             "--bc", "reflecting"] + extra + lib("Al", 15) + SCHEMES[s]))
    # 3D cube 0.032 cm, Al P7 (8x16) and P15 (16x32), l_abs_tol 1e-8.
    p7 = ["--npolar", "8", "--nazimuthal", "16", "--tol", "1e-8", "--its", "1000"] + lib("Al", 7)
    for s, est in (("WGDSA", 30), ("MG", 45), ("MG+WGDSA", 30)):
        out.append(case(f"tet_refl_P7_{s}", "3d", 32, est,
                        ["--geom", "tet", "--width", "0.032", "--bc", "reflecting"] + p7
                        + SCHEMES[s]))
    for s in ("WGDSA", "MG+WGDSA"):
        out.append(case(f"hex_refl_P7_{s}", "3d", 8, 10,
                        ["--geom", "hex", "--width", "0.032", "--cells", "8", "--bc",
                         "reflecting"] + p7 + SCHEMES[s]))
        out.append(case(f"tet_hetero_gmres_P7_{s}", "3d", 32, 25,
                        ["--geom", "tet", "--width", "0.032", "--bc", "vacuum", "--hetero", "1",
                         "--method", "petsc_gmres"] + p7 + SCHEMES[s]))
    p15 = ["--npolar", "16", "--nazimuthal", "32", "--tol", "1e-8", "--its", "1000"] + lib("Al", 15)
    for s, est in (("MG+WGDSA", 75), ("WGDSA", 200)):
        out.append(case(f"tet_refl_P15_{s}", "p15", 48, est,
                        ["--geom", "tet", "--width", "0.032", "--bc", "reflecting"] + p15
                        + SCHEMES[s]))
    # Follow-up, P7 3D: GMRES on the reflecting cubes, Richardson on the heterogeneous vacuum
    # cube, and a normally incident beam on a 0.2 cm (0.54 g/cm2) vacuum hex cube.
    gmres = ["--method", "petsc_gmres"]
    for s in ("WGDSA", "MG+WGDSA"):
        out.append(case(f"tet_refl_gmres_P7_{s}", "followup", 32, 15,
                        ["--geom", "tet", "--width", "0.032", "--bc", "reflecting"] + p7 + gmres
                        + SCHEMES[s]))
        out.append(case(f"hex_refl_gmres_P7_{s}", "followup", 8, 8,
                        ["--geom", "hex", "--width", "0.032", "--cells", "8", "--bc",
                         "reflecting"] + p7 + gmres + SCHEMES[s]))
        out.append(case(f"tet_hetero_P7_{s}", "followup", 32, 15,
                        ["--geom", "tet", "--width", "0.032", "--bc", "vacuum", "--hetero", "1"]
                        + p7 + SCHEMES[s]))
        for method, extra in (("rich", []), ("gmres", gmres)):
            out.append(case(f"hex_beam_{method}_P7_{s}", "followup", 8, 15,
                            ["--geom", "hex", "--width", "0.2", "--cells", "10", "--source",
                             "beam"] + p7 + extra + SCHEMES[s]))
    return out


def in_window(t, window):
    if window is None:
        return False
    a, b = window
    m = t.hour * 60 + t.minute
    return (a <= m < b) if a < b else (m >= a or m < b)


def overlaps_window(start, minutes, window):
    t = start
    end = start + dt.timedelta(minutes=minutes)
    while t < end:
        if in_window(t, window):
            return True
        t += dt.timedelta(minutes=5)
    return in_window(end, window)


def wait_until_allowed(est_min, window, max_load, log):
    while True:
        now = dt.datetime.now()
        if overlaps_window(now, est_min, window):
            log(f"waiting: a {est_min} min run would overlap the quiet window")
            time.sleep(300)
            continue
        load = os.getloadavg()[0]
        if load > max_load:
            log(f"waiting: 1-min load {load:.1f} > {max_load}")
            time.sleep(60)
            continue
        return load


def parse_log(text, first_group_tag):
    # Richardson logs iterations 0..k-1 (phi_change); Krylov logs the initial residual as
    # iteration 0 and then one line per Krylov iteration.
    last, krylov, changes, rhos = -1, False, [], []
    for line in text.splitlines():
        if first_group_tag not in line:
            continue
        m = re.search(r"iteration = (\d+)", line)
        if not m:
            continue
        last = max(last, int(m.group(1)))
        krylov = krylov or "residual =" in line
        c = re.search(r"(phi_change|residual) = ([0-9.eE+-]+)", line)
        if c:
            changes.append(float(c.group(2)))
        r = re.search(r"rho_est = ([0-9.]+)", line)
        if r:
            rhos.append(float(r.group(1)))
    rate = float("nan")
    k = [i for i, c in enumerate(changes) if 1e-13 < c < 1e-3]
    if len(k) >= 8 and k[-1] > k[len(k) // 2]:
        i0, i1 = k[len(k) // 2], k[-1]
        rate = math.exp(math.log(changes[i1] / changes[i0]) / (i1 - i0))
    converged = "status = converged" in text or "CONVERGED" in text
    its = max(last, 0) if krylov else last + 1
    return {"iterations": its, "rate": rate, "converged": converged}


def run(a):
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    results = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(results):
        for line in open(results):
            r = json.loads(line)
            done.add((r["case"], r["repeat"]))
    window = None
    if a.quiet != "none":
        h0, h1 = (dt.datetime.strptime(x, "%H:%M") for x in a.quiet.split("-"))
        window = (h0.hour * 60 + h0.minute, h1.hour * 60 + h1.minute)
    mesh = os.path.join(a.source_root, "test", "assets", "mesh", "cube3.2.msh")
    env = dict(os.environ, OPENSN_NUM_THREADS="1",
               PYTHONPATH=os.path.abspath(a.build) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    build_id = subprocess.run(["git", "-C", a.source_root, "describe", "--always", "--dirty"],
                              capture_output=True, text=True).stdout.strip()

    def log(msg):
        print(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)

    selected = [c for c in cases()
                if re.search(a.only, c["name"]) or re.search(a.only, c["group"])]
    if a.max_est is not None:
        selected = [c for c in selected if c["est_min"] <= a.max_est]
    # Longest first (multi-hour cases start early in the allowed day) or fastest first.
    selected.sort(key=lambda c: c["est_min"] if a.order == "fastest" else -c["est_min"])
    if a.max_ranks is not None:
        for c in selected:
            c["ranks"] = min(c["ranks"], a.max_ranks)
    for c in selected:
        repeats = a.repeats if c["est_min"] <= a.repeat_below else 1
        for rep in range(repeats):
            if (c["name"], rep) in done:
                continue
            load = wait_until_allowed(c["est_min"], window, a.max_load, log)
            args = list(c["args"])
            if c["args"][1] == "tet":
                args += ["--mesh-file", mesh]
            cmd = [a.mpiexec] + a.mpi_flags.split() + ["-n", str(c["ranks"]), sys.executable,
                                                       DRIVER] + args
            logfile = os.path.join(a.out, "logs", f"{c['name']}__r{rep}.log")
            log(f"start {c['name']} repeat {rep} ({c['ranks']} ranks, est {c['est_min']} min)")
            t0 = time.time()
            with open(logfile, "w") as f:
                f.write("COMMAND " + " ".join(cmd) + "\n")
                f.flush()
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            wall = time.time() - t0
            text = open(logfile, errors="replace").read()
            m = re.search(r"^RESULT (\{.*\})$", text, re.M)
            rec = {"case": c["name"], "group": c["group"], "repeat": rep, "ranks": c["ranks"],
                   "exit": proc.returncode, "wall_s": wall, "load_before": load,
                   "load_after": os.getloadavg()[0], "host": os.uname().nodename,
                   "build": build_id, "date": dt.datetime.now().isoformat(timespec="seconds"),
                   "args": c["args"]}
            if m:
                rec.update(json.loads(m.group(1)))
            rec.update(parse_log(text, "WGS groups [0-"))
            with open(results, "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"done  {c['name']} repeat {rep}: exit {proc.returncode}, "
                f"solve {rec.get('solve_s', float('nan')):.1f} s, sweeps {rec.get('sweeps')}, "
                f"its {rec['iterations']}, rate {rec['rate']:.3f}")


def summary(a):
    sys.path.insert(0, os.path.join(HERE, "model"))
    rows = {}
    for line in open(os.path.join(a.out, "results.jsonl")):
        r = json.loads(line)
        rows.setdefault(r["case"], []).append(r)
    ref_cache = {}
    print(f"{'case':34s} {'its':>5s} {'sweeps':>6s} {'rate':>6s} "
          f"{'solve s (median, range, n)':>32s} {'setup s':>8s} {'err vs inf':>10s}")
    for c in cases():
        rs = rows.get(c["name"])
        if not rs:
            continue
        ok = [r for r in rs if r.get("exit") == 0 and "solve_s" in r]
        if not ok:
            print(f"{c['name']:34s} FAILED (exit {rs[-1].get('exit')})")
            continue
        t = sorted(r["solve_s"] for r in ok)
        r0 = ok[0]
        err = ""
        if "--bc" in c["args"] and c["args"][c["args"].index("--bc") + 1] == "reflecting":
            libfile = c["args"][c["args"].index("--lib") + 1]
            if libfile not in ref_cache:
                from bxslib import read_csda
                from mmg_test_reference import infinite_medium_phi
                xs = read_csda(libfile)
                ref_cache[libfile] = infinite_medium_phi(xs, xs["L"])
            ref = ref_cache[libfile]
            err = max(abs(v - ref[int(g)]) / abs(ref[int(g)]) for g, v in r0["phi_avg"].items())
            err = f"{err:.1e}"
        spread = f"{statistics.median(t):9.2f} [{t[0]:.2f}, {t[-1]:.2f}] n={len(t)}"
        conv = "" if r0["converged"] else " (not converged)"
        print(f"{c['name']:34s} {r0['iterations']:5d} {r0['sweeps']:6d} {r0['rate']:6.3f} "
              f"{spread:>32s} {statistics.median(r['setup_s'] for r in ok):8.2f} {err:>10s}{conv}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--build", required=True)
    r.add_argument("--source-root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--only", default=".")
    r.add_argument("--max-est", type=float, default=None, help="skip cases estimated longer (min)")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--repeat-below", type=float, default=10.0, help="repeat cases up to N min")
    r.add_argument("--mpiexec", default="mpiexec")
    r.add_argument("--mpi-flags", default="-bind-to core")
    r.add_argument("--max-load", type=float, default=2.0)
    r.add_argument("--quiet", default="23:00-07:00", help="HH:MM-HH:MM or none")
    r.add_argument("--order", choices=["longest", "fastest"], default="longest")
    r.add_argument("--max-ranks", type=int, default=None, help="cap every case's rank count")
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "summary":
        summary(a)
    else:
        for c in cases():
            print(f"{c['group']:8s} {c['name']:34s} ranks {c['ranks']:3d} "
                  f"est {c['est_min']:4.0f} min")


if __name__ == "__main__":
    main()
