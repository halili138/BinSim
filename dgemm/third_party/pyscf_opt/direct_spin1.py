"""Use the shared rectangular CI wrapper with the local spin1 kernel."""

from functools import partial

from third_party.pyscf.direct_spin1 import _contract_2e

from ._library import libfci


contract_2e = partial(_contract_2e, libfci)
