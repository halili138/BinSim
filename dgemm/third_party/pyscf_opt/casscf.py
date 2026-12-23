"""PySCF CASSCF solvers with only the two-electron contraction replaced."""

from pyscf.fci import direct_spin1
from pyscf.fci.addons import _unpack_nelec

from third_party.pyscf.direct_spin1_symm_packed import FCISolver as PackedFCI

from . import contract_2e
from ._library import libfci


class FCISolver(direct_spin1.FCISolver):
    def contract_2e(self, eri, fcivec, norb, nelec, link_index=None):
        nelec = _unpack_nelec(nelec, self.spin)
        return contract_2e(eri, fcivec, norb, nelec, link_index)


class SymmetryFCISolver(PackedFCI):
    _hv_lib = libfci
    _max_hv_size = None  # The optimized contraction accumulates block offsets in size_t.
