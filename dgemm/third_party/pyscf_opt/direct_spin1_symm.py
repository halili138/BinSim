"""Use the shared PySCF sector layout with the optimized C contraction."""

from third_party.pyscf.direct_spin1_symm import _SymmetryLinks

from . import direct_spin1
from ._library import libfci


def contract_2e(eri, fcivec, norb, nelec, link_index=None, orbsym=None, wfnsym=0):
    """Apply the Hamiltonian to a packed symmetry sector or an unlabeled CI."""
    if orbsym is None:
        return direct_spin1.contract_2e(eri, fcivec, norb, nelec, link_index)
    links = _SymmetryLinks(norb, nelec, orbsym, wfnsym, link_index)
    return links.contract_2e(eri, fcivec, libfci)
