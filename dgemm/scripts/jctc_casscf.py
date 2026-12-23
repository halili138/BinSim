"""Run the packed, one-step CASSCF protocol for Table 4, Table S4 and Figure S1."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

# Set the OpenMP defaults before either the Python wheel or the local runtime loads.
if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("OMP_PROC_BIND", "close")
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pyscf
from pyscf import gto, lib, mcscf, scf

from scripts.casscf import DEFAULT_DAVIDSON, with_binsim, with_packed_ci, with_pyscf_opt


def prepare(case, backend, protocol):
    config = protocol["settings"]
    if case == "n2":
        model = dict(geometry="N 0 0 0; N 0 0 1.10", unit="Angstrom", basis="sto-3g",
                     charge=0, spin=0, point_group="D2h", norb=6, nelec=[3, 3], ncore=4)
        gib = 4
    else:
        model = protocol["inputs"][case]
        gib = protocol["resources"]["pyscf_max_memory_gib"]

    if not DEFAULT_DAVIDSON.is_file():
        raise FileNotFoundError(f"Build the parallel Davidson library at {DEFAULT_DAVIDSON}")
    if backend == "pyscf":
        local_fci = ROOT / "third_party/pyscf/build/libpyscf_fci.so"
        if not local_fci.is_file():
            raise FileNotFoundError(f"Build the PySCF reference contraction at {local_fci}")

    memory = gib * 2**30 / 1e6  # PySCF takes decimal MB.
    mol = gto.M(atom=model["geometry"], unit=model["unit"], basis=model["basis"],
                charge=model["charge"], spin=model["spin"], symmetry=model["point_group"],
                max_memory=memory, verbose=0)
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf.max_memory = memory
    mf.max_cycle = config["scf_max_cycle"]
    mf.conv_tol = config["scf_tol"]
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")

    mc = mcscf.CASSCF(mf, model["norb"], tuple(model["nelec"]))
    if backend == "binsim":
        with_binsim(mc)
    elif backend == "pyscf_opt":
        with_pyscf_opt(mc)
    else:
        with_packed_ci(mc, davidson_library=DEFAULT_DAVIDSON)
    mc.chkfile = None
    mc.max_memory = memory
    mc.wfnsym = 0
    mc.conv_tol = config["mc_tol"]
    mc.small_rot_tol = 0.01
    mc.max_cycle_macro = config["max_macro"]
    mc.max_cycle_micro = config["max_micro"]
    mc.ci_response_space = config["ci_response_space"]
    solver = mc.fcisolver
    solver.threads = lib.num_threads()
    solver.max_memory = memory
    solver.nroots = 1
    solver.davidson_storage = config["storage"]
    solver.max_cycle = config["max_cycle"]
    solver.max_space = config["max_space"]
    solver.conv_tol = config["ci_tol"]
    solver.conv_tol_residual = config["residual_tol"]
    solver.lindep = config["lindep"]
    if mc.ncore != model["ncore"] or mc.frozen is not None:
        raise RuntimeError("Unexpected core or frozen orbital selection")
    return mc


def run(mc, backend):
    solver = mc.fcisolver
    absorb, contract = solver.absorb_h1e, solver.contract_2e
    schedule, response = mc.micro_cycle_scheduler, mc.solve_approx_ci
    defects, products, history = [], [], []
    macro = 0
    source = "DAVIDSON"

    def symmetric_integrals(*args, **kwargs):
        g = absorb(*args, **kwargs)
        error = float(np.max(np.abs(g - g.T)))
        if not math.isfinite(error) or error > 1e-9:
            raise ValueError(f"Invalid pair exchange defect {error}")
        defects.append(error)
        return (g + g.T) * 0.5

    def measure(*args, **kwargs):
        start = perf_counter()
        result = contract(*args, **kwargs)
        products.append(dict(macro=macro, source=source, hv_s=perf_counter() - start))
        return result

    def ci_response(*args, **kwargs):
        nonlocal source
        source = "CI_RESPONSE"
        try:
            return response(*args, **kwargs)
        finally:
            source = "DAVIDSON"

    def begin(env):
        nonlocal macro
        if macro == 0:
            history.append(dict(macro=0, micro=0, energy_Ha=float(env["e_tot"])))
        macro = int(env["imacro"])
        return schedule(env)

    def callback(env):
        if env["rota"] is None:
            history.append(dict(macro=macro, micro=int(env["imicro"]), energy_Ha=float(env["e_tot"]),
                                delta_e_Ha=float(env["de"]), orbital_gradient=float(env["norm_gorb0"]),
                                density_change=float(env["norm_ddm"])))

    # SI section S8 reports the two native costs inside contract_2e.
    native_seconds = Counter()

    def timed(function, name):
        def call(*args):
            start = perf_counter()
            result = function(*args)
            native_seconds[name] += perf_counter() - start
            return result
        return call

    if backend == "binsim":
        dll = solver._dll
        dll.binsim_casscf_create = timed(dll.binsim_casscf_create, "create_s")
        dll.binsim_casscf_update = timed(dll.binsim_casscf_update, "update_s")
    solver.absorb_h1e = symmetric_integrals
    solver.contract_2e = measure
    mc.solve_approx_ci = ci_response
    mc.micro_cycle_scheduler = begin
    start = perf_counter()
    energy, _, ci, mo, _ = mc.kernel(callback=callback)
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if not (mc.converged and np.all(solver.converged)):
        raise RuntimeError("CASSCF or final CASCI did not converge")
    timings = [row["hv_s"] for row in products]
    result = dict(backend=backend, pyscf=pyscf.__version__, threads=solver.threads,
                  memory_MB=mc.max_memory, norb=mc.ncas, dimension=ci.size,
                  orbsym=list(map(int, solver.orbsym)), energy_Ha=float(energy),
                  casscf_s=elapsed, peak_rss_bytes=peak, calls=len(products),
                  calls_by_source=Counter(row["source"] for row in products),
                  mean_hv_s=math.fsum(timings) / len(timings), history=history, products=products)
    if backend == "binsim":
        result["solve_stats"] = solver.binsim_stats
        result.update(native_seconds)

    # Rebuild the final active integrals and verify once, outside all timed calls.
    h1, core = mc.get_h1eff(mo)
    args = mc.ncas, mc.nelecas
    g = symmetric_integrals(h1, mc.get_h2eff(mo), *args, 0.5)
    x = ci.ravel()
    y = contract(g, ci, *args).ravel()
    norm = float(np.linalg.norm(x))
    rayleigh = float(np.dot(x, y) / norm**2 + core)
    # Avoid a third sector-sized vector during verification.
    for pos in range(0, x.size, 1 << 20):
        part = slice(pos, pos + (1 << 20))
        y[part] -= (energy - core) * x[part]
    residual = float(np.linalg.norm(y))
    orth = float(np.linalg.norm(mo.T @ mc._scf.get_ovlp() @ mo - np.eye(mo.shape[1])))
    result.update(verified_residual_Ha=residual, rayleigh_Ha=rayleigh, ci_norm=norm,
                  max_pair_asymmetry_Ha=max(defects), orbital_orthogonality=orth)
    result["success"] = bool(abs(norm - 1) < 1e-8 and residual < solver.conv_tol_residual
                             and abs(rayleigh - energy) < 1e-9 and orth < 1e-8)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("pyscf", "pyscf_opt", "binsim"))
    parser.add_argument("--case", required=True, choices=("n2", "20", "24"),
                        help="N2/STO-3G check or number of active Cr2 orbitals")
    args = parser.parse_args()
    if args.case == "24" and args.backend != "binsim":
        parser.error("The published 24-orbital calculation used BinSim only")
    protocol = json.loads((ROOT / "jctc/anc/cr2.json").read_text())
    result = run(prepare(args.case, args.backend, protocol), args.backend)
    print(json.dumps(result, allow_nan=False))
    if not result["success"]:
        raise SystemExit("Final CI verification failed")


if __name__ == "__main__":
    main()
