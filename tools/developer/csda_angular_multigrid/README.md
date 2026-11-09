# CSDA angular-multigrid study

The libraries, model, timed study, and write-up behind `note/csda_acceleration_summary.tex`,
the summary of the CSDA angular multigrid (groupset option `apply_moment_multigrid`).

- `decks/`: CEPXS inputs from SAND89-2211 (L. J. Lorence, Jr., J. E. Morel, and G. D. Valdez,
  "Results Guide to CEPXS/ONELD", 1990).
- `tools/generate_libraries.py`: builds every library with one CEPXS executable and one rule.
  The standard library is the deck as written; the CSDA library is the deck with `MONTE-CARLO`
  after the title; no library uses the `CSDA` card. `--cepxs-dir` (or `CEPXS_DIR`) names the
  directory that holds `a.out`, `tape9`, and `tape10`.
  - `benchmark OUT --compare ../../../test/assets/xs`: the OpenSn CEPXS test libraries.
  - `mmg OUT`: the Al, Cu, and plastic CSDA libraries of the study at P15, P11, P9, P7, P5, P3.
  Each run writes `OUT/MANIFEST.txt` with the executable MD5 and every library's SHA-256. The
  manifests of the libraries used for the note are in `xs/benchmark` and `xs/mmg`; the
  libraries themselves are not checked in.
- `tools/bxs.py`: a minimal bxslib reader that compares two libraries record by record.
- `model/`: the continuous-space slab Fourier model of the discrete scheme (`fourier.py`,
  library reader `bxslib.py`).
  - `mmg_test_reference.py LIB`: the iteration counts and infinite-medium solution checked by
    `csda_moment_multigrid_convergence.py`.
  - `spectral_radii.py LIB ...`: model spectral radii of SI, WGDSA, Ang. MG, Ang. MG + WGDSA.
  - `schedules.py LIB L`: model sweeps for each level schedule.
  - `coarse_quadrature.py LIB`: coarse-level quadratures, rate and cost per sweep.
  - `krylov.py LIB inf|periodic`: Richardson against GMRES on the model operator.
- `drivers/csda_case.py`: one timed solve (setup and solve between MPI barriers); slab, square,
  tetrahedral and hexahedral cubes, uniform source or a beam on `zmin`.
- `run_study.py`: the case list (`list`), the timed runner (`run`), and the table (`summary`).
  Cases run one at a time and only on an idle node, ranks bound to cores, one thread per rank;
  cases estimated under ten minutes run three times and report the median.

Regenerate the study libraries, then run and summarize the study:

    tools/generate_libraries.py mmg xs/mmg --cepxs-dir "$CEPXS_DIR"
    tools/generate_libraries.py benchmark xs/benchmark --cepxs-dir "$CEPXS_DIR" \
        --compare ../../../test/assets/xs
    python3 run_study.py run --build BUILD_DIR --source-root OPENSN_TREE --out results \
        --order fastest --max-ranks 32 --quiet none
    python3 run_study.py summary --out results

`BUILD_DIR` must contain the `pyopensn` module, and `OPENSN_TREE` provides
`test/assets/mesh/cube3.2.msh`. `--quiet HH:MM-HH:MM` keeps cases out of a time window (default
23:00-07:00) and `--only REGEX` selects cases by name or group.

The note's Richardson results for problems with lagged angular fluxes (reflecting boundaries
or sweep cycles between partitions) were run with the lagged angular-flux stopping test that
scales each lagged entry by the local scalar flux. Without it, Richardson can keep iterating
after the flux has converged, and those cases take more iterations than the note reports.
