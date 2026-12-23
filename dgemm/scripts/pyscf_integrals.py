#!/usr/bin/env python3
"""Generate BSI1 molecular integrals and metadata from a JSON request."""

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

from molecule_inputs import GROUPS

MAGIC = 0x31495342  # "BSI1"
VERSION = 1

# The XOR labels use an Abelian subgroup.
ABELIAN_FALLBACK = {
    "C3v": "Cs", "C4v": "Cs", "C5v": "Cs", "C6v": "Cs", "C3h": "Cs",
    "D3h": "C2h", "D3d": "C2h", "D4h": "D2h", "D5h": "D2h", "D6h": "D2h",
    "Td": "C2v", "Oh": "D2h",
}


def write_array(f, array, dtype):
    flat = np.ascontiguousarray(np.asarray(array, dtype=dtype).ravel(order="F"))
    np.asarray([flat.size], dtype="<u8").tofile(f)
    flat.tofile(f)


def write_integrals(path, norb, na, nb, physical_irreps, offset, labels, h1, h2):
    complex_factors = np.iscomplexobj(h1) or np.iscomplexobj(h2)
    dtype = "<c16" if complex_factors else "<f8"
    with open(path, "wb") as f:
        f.write(struct.pack("<I", MAGIC))
        f.write(struct.pack("<i", 2 if complex_factors else VERSION))
        f.write(struct.pack("<iii", norb, na, nb))
        f.write(struct.pack("<Q", physical_irreps))
        f.write(struct.pack("<i", 0))  # aabb
        f.write(struct.pack("<d", float(offset)))
        write_array(f, labels, "<u8")
        write_array(f, labels, "<u8")
        write_array(f, h1, dtype)
        write_array(f, h2, dtype)


def generate(request, directory):
    """Write the BinSim input and return the same integrals in PySCF order."""
    import pyscf
    from pyscf import ao2mo, gto, mcscf, scf

    directory = Path(directory)
    mol = gto.M(atom=request["geo"], unit="Angstrom", basis=request["basis"],
                charge=request["charge"], spin=request["molecular_spin"],
                symmetry=True, verbose=0)
    mol.build()
    requested = request.get("symmetry", "auto")
    if requested and requested != "auto":
        mol.build(symmetry=requested)
    # Reduce linear molecules and atoms to finite Abelian groups.
    if mol.groupname in ("Dooh", "Coov", "SO3"):
        mol.build(symmetry="C2v" if mol.groupname == "Coov" else "D2h")
    elif mol.groupname not in GROUPS:
        if mol.groupname not in ABELIAN_FALLBACK:
            raise ValueError(f"unsupported point group: {mol.groupname}")
        mol.build(symmetry=ABELIAN_FALLBACK[mol.groupname])
    if mol.groupname not in GROUPS:
        raise ValueError(f"unsupported point group: {mol.groupname}")
    irrep_count = GROUPS[mol.groupname]

    method = request.get("scf_method", "rhf")
    if method not in ("rhf", "rohf"):
        raise ValueError("scf_method must be rhf or rohf")
    mf = scf.RHF(mol) if method == "rhf" else scf.ROHF(mol)
    mf.conv_tol = request.get("scf_tol", 1e-10)
    mf.max_cycle = request.get("scf_maxiter", 200)
    mf.kernel()
    if not mf.converged:
        raise ValueError("SCF did not converge")
    print(f"PySCF SCF: {mol.groupname} {mol.nbas} shells", flush=True)

    n = mf.mo_coeff.shape[1]
    ncore = int(request.get("ncore", 0))
    active = int(request.get("active_norb") or n - ncore)
    limit = int(request.get("max_active_norb", 63))
    if not (0 <= ncore and 0 < active <= limit and ncore + active <= n):
        raise ValueError(f"invalid active orbital range (1..{limit})")
    nelec = [int(e) - ncore for e in mol.nelec]
    if any(e < 0 or e > active for e in nelec):
        raise ValueError("invalid active electron count")
    if not (np.all(mf.mo_occ[:ncore] == 2) and np.all(mf.mo_occ[ncore + active:] == 0)):
        raise ValueError("frozen core must be doubly occupied and omitted virtuals empty")

    labels = np.asarray(getattr(mf, "orbsym", np.zeros(n, dtype=int)), dtype=int)
    if np.any(labels < 0) or np.any(labels >= irrep_count):
        raise ValueError("invalid/missing orbital symmetry labels")

    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), n)
    if ncore or active != n:
        mc = mcscf.CASCI(mf, active, tuple(nelec))
        mc.ncore = ncore
        h1, offset = mc.get_h1eff()
        eri = ao2mo.restore(1, mc.get_h2eff(), active)
        labels = labels[ncore:ncore + active]
        occupations = mf.mo_occ[ncore:ncore + active]
    else:
        offset = mol.energy_nuc()
        occupations = mf.mo_occ

    projection = request.get("symmetry_projection", False)
    if projection:
        pair = labels[:, None] ^ labels[None, :]
        for name, values, forbidden in (
            ("h1", h1, pair != 0),
            ("eri", eri, pair[:, :, None, None] != pair[None, None, :, :]),
        ):
            maximum = np.max(np.abs(values[forbidden]), initial=0.0)
            if not maximum <= 1e-9:
                raise ValueError(f"symmetry-forbidden {name} magnitude {maximum} exceeds 1e-9")
            values[forbidden] = 0.0

    # Chemists' eri[p,q,r,s] -> BinSim h2[p,r,s,q].
    h2 = np.ascontiguousarray(eri.transpose(0, 2, 3, 1))
    directory.mkdir(parents=True, exist_ok=True)
    write_integrals(directory / "integrals.bin", active, nelec[0], nelec[1],
                    irrep_count, offset, labels, h1, h2)

    metadata = dict(norb=active, nelec=nelec, ncore=ncore, point_group=mol.groupname,
                    physical_irreps=irrep_count, symmetry_projection=projection, hf_energy=float(mf.e_tot),
                    pyscf_version=pyscf.__version__, numpy_version=np.__version__,
                    integrals="integrals.bin", occupations=occupations.tolist())
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"PySCF integrals: norb={active}, nelec={nelec}, ncore={ncore}", flush=True)
    return h1, eri, offset, labels, tuple(nelec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        generate(json.loads(args.request.read_text()), args.directory)
    except Exception as error:
        sys.exit(f"pyscf_integrals: {error}")
