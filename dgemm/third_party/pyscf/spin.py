# Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real rectangular CI specialization of PySCF 2.12.1 fci.spin_op.spin_square0."""

import ctypes as ct
import math

import numpy as np
from pyscf import lib
from pyscf.fci import cistring
from pyscf.fci.addons import _unpack_nelec


def _spin_maps(norb, na, nb):
    # Apply S+ for positive Ms and S- for negative Ms. At Ms=0 either
    # direction gives the same norm. Pick the denser beta index map.
    if max(na, nb) == norb or min(na, nb) == 0:
        return np.empty((0, 0, 4), np.int32), np.empty((0, 0, 10), np.int32)
    raise_spin = na > nb or (na == nb and 2 * nb <= norb)
    create, destroy = cistring.gen_cre_str_index, cistring.gen_des_str_index
    # Inverse links enumerate the sources contributing to each target.
    if raise_spin:
        alpha = destroy(range(norb), na + 1)
        beta = create(range(norb), nb - 1)
    else:
        alpha = create(range(norb), na - 1)
        beta = destroy(range(norb), nb + 1)

    # Each packet contains a validity mask, a sign mask, and eight source
    # addresses. Padded lanes at the end of a beta row are always masked.
    blocks = (len(beta) + 7) // 8
    packets = np.zeros((norb, blocks, 10), dtype=np.int32)
    signs = np.zeros((norb, blocks, 8), dtype=np.int8)
    row = np.arange(len(beta))[:, None]
    orbital = beta[:, :, 0 if raise_spin else 1]
    packets[orbital, row // 8, row % 8 + 2] = beta[:, :, 2]
    signs[orbital, row // 8, row % 8] = beta[:, :, 3]
    packets[:, :, 0] = np.packbits(signs != 0, axis=2, bitorder="little")[:, :, 0]
    packets[:, :, 1] = np.packbits(signs < 0, axis=2, bitorder="little")[:, :, 0]
    return alpha, packets


def spin_square(self, fcivec, norb, nelec):
    """Compute <CI|S²|CI> without constructing S²|CI> or a full spin-flipped CI."""
    if (not isinstance(fcivec, np.ndarray) or fcivec.dtype != np.float64
            or not fcivec.flags.c_contiguous or not fcivec.flags.aligned
            or not 1 <= norb < 64):
        return NotImplemented
    na, nb = map(int, _unpack_nelec(nelec, self.spin))
    if not (0 <= na <= norb and 0 <= nb <= norb):
        return NotImplemented
    rows, cols = math.comb(norb, na), math.comb(norb, nb)
    if fcivec.size != rows * cols or max(rows, cols) > np.iinfo(np.int32).max:
        return NotImplemented

    fn = getattr(self._davidson_library, "pyscf_spin_square", None)
    if fn is None:
        return NotImplemented
    key = (norb, na, nb)
    if getattr(self, "_spin_maps", (None,))[0] != key:
        self._spin_maps = (key, *_spin_maps(*key))
    _, alpha, beta = self._spin_maps
    index = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    ci = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int, ct.c_double, ci,
                   ct.c_size_t, ct.c_int, index, ct.c_size_t, index]
    fn.restype = ct.c_double
    threads = min(self.threads or lib.num_threads(), max(1, fcivec.size // 2048))
    m = abs(na - nb) * .5
    ss = fn(fcivec.size, cols, threads, m * (m + 1), fcivec,
            alpha.shape[0], alpha.shape[1], alpha, beta.shape[1], beta)
    return ss, math.sqrt(1 + 4 * ss)
