#!/usr/bin/env python3
"""Check the full DGEMM product and both FCI solvers against PySCF for N2/STO-3G."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OMP_DYNAMIC", "FALSE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Keep PySCF from pinning the launching thread to one core before spawning BinSim.
binsim_env = os.environ.copy()
binsim_env.setdefault("OMP_PLACES", "cores")
binsim_env.setdefault("OMP_PROC_BIND", "close")
os.environ["OMP_PROC_BIND"] = "FALSE"

import numpy as np
from pyscf.fci import direct_spin1_symm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pyscf_integrals import generate


def check(build, work):
    request = dict(geo="N 0 0 0; N 0 0 1.10", basis="sto-3g", charge=0, molecular_spin=0,
                   symmetry_projection=True)
    h1, eri, offset, labels, nelec = generate(request, work)
    config = work / "ham.toml"
    config.write_text('input.integrals = "integrals.bin"\noutput.ham = "operator.ham"\n')
    subprocess.run([build / "binsim_ham2", config], check=True, env=binsim_env)
    ham = work / "operator.ham"

    norb = len(labels)
    solver = direct_spin1_symm.FCISolver()
    energy, _ = solver.kernel(h1, eri, norb, nelec, orbsym=labels, wfnsym=0, ecore=offset, tol=1e-12)
    if not solver.converged:
        raise RuntimeError("PySCF FCI did not converge")
    print(f"PySCF FCI energy = {energy:.14f} Ha")

    # In the Ag sector, both programs pack blocks by alpha irrep with beta varying fastest.
    dimension = sum(block.size for block in solver.sym_allowed_idx)
    shifted = h1 + np.eye(norb) * (offset / sum(nelec))
    effective = solver.absorb_h1e(shifted, eri, norb, nelec, 0.5)

    def apply(x):
        if x.size != dimension:
            raise ValueError(f"Expected {dimension} coefficients, got {x.size}")
        return solver.contract_2e(effective, x, norb, nelec, wfnsym=0)

    raw = subprocess.check_output([build / "binsim_test_vector", str(dimension)], env=binsim_env)
    with tempfile.TemporaryFile(dir=work) as reference:
        apply(np.frombuffer(raw, dtype=np.float64)).tofile(reference)
        fd = reference.fileno()
        command = [build / "binsim_windowed_hv", ham, str(fd)]
        hv = json.loads(subprocess.check_output(command, pass_fds=(fd,), env=binsim_env))
    print(f"Hv dimension = {dimension}, relative L2 = {hv['relative_l2']:.3e}, max abs = {hv['max_abs']:.3e}")
    if not (hv["relative_l2"] <= 1e-12 and hv["max_abs"] <= 1e-12):
        raise AssertionError("DGEMM Hv differs from PySCF")

    for name, tolerance in (("davidson", "--tol-residual"), ("lobpcg", "--tol")):
        vector = work / f"{name}.bin"
        command = [build / f"binsim_{name}_fci", ham, "--hv", "dgemm", "--guess", "hf",
                   tolerance, "1e-8", "--output-vector", vector]
        result = json.loads(subprocess.check_output(command, env=binsim_env))
        state = np.fromfile(vector, dtype=np.float64)
        residual = np.linalg.norm(apply(state) - result["energy"] * state)
        print(f"{name} energy = {result['energy']:.14f} Ha, PySCF residual = {residual:.3e} Ha")
        if not (result["converged"] and abs(result["energy"] - energy) <= 1e-9
                and abs(np.linalg.norm(state) - 1) <= 1e-10
                and result["residual"] <= 1e-8 and residual <= 1e-8):
            raise AssertionError(f"FCI check failed for {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check(args.build_dir.resolve(), Path(directory))
