#!/usr/bin/env python
# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

"""Single-step driver adapted from PySCF 2.12.1/2.14.0 mcscf.mc1step.

Pass the gradient norm through the current microiteration only. The
installed CASSCF frontend still handles symmetry, setup and finalization.
"""

import numpy
from pyscf.lib import logger
from pyscf.mcscf import mc1step, mc1step_symm

from .davidson import ParallelDavidson
from . import orbital
from .storage import check_scratch


class ResponseEnv(dict):
    """PySCF iteration variables and the optional norm produced by update_casdm."""

    norm_gci = None
    keyframe = None


class Keyframe:
    """One handoff between update_casdm and the suspended orbital generator."""

    ready = False
    partials = None

    def clear(self):
        self.ready = False
        self.partials = None


def _ao2mo(mc, mo, log):
    check_scratch("AO2MO")
    eris = mc.ao2mo(mo)
    file = getattr(eris, "feri", None)
    if file is not None and hasattr(file, "filename") and hasattr(file, "driver"):
        log.info("AO2MO out-of-core HDF5 file=%s driver=%s", file.filename, file.driver)
    elif isinstance(eris, mc1step.mc_ao2mo._ERIS):
        log.info("AO2MO in-core")
    return eris


def _fixed_orbitals(mc, nmo):
    # Only the unwrapped PySCF one-step drivers have a fixed Hamiltonian
    # here. Solvent models can require updates even with no orbital variables.
    from .response import ParallelResponse
    if type(mc).__bases__ not in ((ParallelResponse, mc1step.CASSCF),
                                  (ParallelResponse, mc1step_symm.SymAdaptedCASSCF)):
        return False
    if (mc.internal_rotation or mc.natorb or getattr(mc, "with_solvent", None) is not None
            or getattr(mc._scf, "with_solvent", None) is not None
            or not isinstance(mc.fcisolver, ParallelDavidson) or mc.fcisolver.nroots != 1):
        return False
    return not mc.uniq_var_indices(nmo, mc.ncore, mc.ncas, mc.frozen).any()


def kernel(casscf, mo_coeff, tol=1e-7, conv_tol_grad=None,
           ci0=None, callback=None, verbose=logger.NOTE, dump_chk=True):
    '''quasi-newton CASSCF optimization driver
    '''
    from pyscf.mcscf.addons import StateAverageMCSCFSolver
    log = logger.new_logger(casscf, verbose)
    cput0 = (logger.process_clock(), logger.perf_counter())
    log.debug('Start 1-step CASSCF')
    if callback is None:
        callback = casscf.callback

    if ci0 is None:
        ci0 = casscf.ci

    mo = mo_coeff
    nmo = mo_coeff.shape[1]
    ncore = casscf.ncore
    ncas = casscf.ncas
    nocc = ncore + ncas

    eris = _ao2mo(casscf, mo, log)
    e_tot, e_cas, fcivec = casscf.casci(mo, ci0, eris, log, locals())

    if conv_tol_grad is None:
        conv_tol_grad = numpy.sqrt(tol)
        logger.info(casscf, 'Set conv_tol_grad to %g', conv_tol_grad)
    conv_tol_ddm = conv_tol_grad * 3
    fixed = _fixed_orbitals(casscf, nmo)
    conv = fixed and bool(casscf.fcisolver.converged)
    totmicro = totinner = 0
    norm_gorb = norm_gci = -1
    de, elast = e_tot, e_tot
    r0 = None

    t1m = log.timer('Initializing 1-step CASSCF', *cput0)
    if conv:
        log.info('No independent orbital rotations, initial CI converged')
        casdm1 = casdm2 = None
        if casscf.canonicalization or (dump_chk and casscf.chkfile):
            casdm1 = casscf.fcisolver.make_rdm1(fcivec, ncas, casscf.nelecas)
    else:
        casdm1, casdm2 = casscf.fcisolver.make_rdm12(fcivec, ncas, casscf.nelecas)
    norm_ddm = 1e2
    casdm1_prev = casdm1_last = casdm1
    t3m = t2m = log.timer('CAS DM', *t1m)
    imacro = 0
    dr0 = None
    while not conv and imacro < casscf.max_cycle_macro:
        imacro += 1
        max_cycle_micro = casscf.micro_cycle_scheduler(locals())
        max_stepsize = casscf.max_stepsize_scheduler(locals())
        imicro = 0
        reuse = (getattr(casscf.rotate_orb_cc, "__func__", None) is orbital.rotate_orb_cc
                 and getattr(casscf.gen_g_hop, "__func__", None) is orbital.gen_g_hop)
        keyframe = Keyframe() if reuse else None
        casscf._orbital_jk_work = None
        rota = casscf.rotate_orb_cc(mo, lambda:fcivec, lambda:casdm1, lambda:casdm2,
                                    eris, r0, conv_tol_grad*.3, max_stepsize, log,
                                    **({"keyframe": keyframe} if reuse else {}))
        for u, g_orb, njk, r0 in rota:
            imicro += 1
            norm_gorb = numpy.linalg.norm(g_orb)
            if imicro == 1:
                norm_gorb0 = norm_gorb
            norm_t = numpy.linalg.norm(u-numpy.eye(nmo))
            t3m = log.timer('orbital rotation', *t3m)
            if imicro >= max_cycle_micro:
                log.debug('micro %2d  |u-1|=%5.3g  |g[o]|=%5.3g',
                          imicro, norm_t, norm_gorb)
                break

            response = ResponseEnv(locals())
            response.keyframe = keyframe
            casdm1, casdm2, gci, fcivec = casscf.update_casdm(
                mo, u, fcivec, e_cas, eris, response)
            norm_gci = response.norm_gci
            # Once a microstep has replaced the last CASCI vector, the
            # standard single-root solver will next start from fcivec.
            solver = casscf.fcisolver
            if (isinstance(solver, ParallelDavidson) and solver.nroots == 1
                    and solver.ci is response['fcivec'] and solver.ci is not fcivec):
                solver.ci = None
            del response
            norm_ddm = numpy.linalg.norm(casdm1 - casdm1_last)
            norm_ddm_micro = numpy.linalg.norm(casdm1 - casdm1_prev)
            casdm1_prev = casdm1
            t3m = log.timer('update CAS DM', *t3m)
            if isinstance(gci, numpy.ndarray):
                if norm_gci is None:
                    norm_gci = numpy.linalg.norm(gci)
                log.debug('micro %2d  |u-1|=%5.3g  |g[o]|=%5.3g  |g[c]|=%5.3g  |ddm|=%5.3g',
                          imicro, norm_t, norm_gorb, norm_gci, norm_ddm)
            else:
                norm_gci = None
                log.debug('micro %2d  |u-1|=%5.3g  |g[o]|=%5.3g  |g[c]|=%s  |ddm|=%5.3g',
                          imicro, norm_t, norm_gorb, norm_gci, norm_ddm)

            if callable(callback):
                callback(locals())

            # CPython through 3.12 caches a locals() dict on the frame.
            # Refresh it to drop the prior CI and gradient before the next
            # rotation, even when there is no callback.
            gci = None
            locals()
            t3m = log.timer('micro iter %2d'%imicro, *t3m)
            if (norm_t < conv_tol_grad or
                (norm_gorb < conv_tol_grad*.5 and
                 (norm_ddm < conv_tol_ddm*.4 or norm_ddm_micro < conv_tol_ddm*.4))):
                break

        rota.close()
        casscf.__dict__.pop("_orbital_jk_work", None)
        if keyframe is not None:
            keyframe.clear()
        rota = None

        totmicro += imicro
        totinner += njk

        eris = None
        locals()  # Release the old integral tensors or HDF5 file before ao2mo.
        # keep u, g_orb in locals() so that they can be accessed by callback
        mo = casscf.rotate_mo(mo, u, log)
        eris = _ao2mo(casscf, mo, log)
        t2m = log.timer('update eri', *t3m)

        max_offdiag_u = numpy.abs(numpy.triu(u, 1)).max()
        if max_offdiag_u < casscf.small_rot_tol:
            small_rot = True
        else:
            small_rot = False
        if not isinstance(casscf, StateAverageMCSCFSolver):
            # The fcivec from builtin FCI solver is a numpy.ndarray
            if not isinstance(fcivec, numpy.ndarray):
                fcivec = small_rot
        else:
            newvecs = []
            for subvec in fcivec:
                # CI vector obtained by builtin FCI is a numpy array
                if not isinstance(subvec, numpy.ndarray):
                    newvecs.append(small_rot)
                else:
                    newvecs.append(subvec)
            fcivec = newvecs

        e_tot, e_cas, fcivec = casscf.casci(mo, fcivec, eris, log, locals())
        locals()  # Do not retain the pre-CASCI guess throughout the RDM build.
        casdm1, casdm2 = casscf.fcisolver.make_rdm12(fcivec, ncas, casscf.nelecas)
        norm_ddm = numpy.linalg.norm(casdm1 - casdm1_last)
        casdm1_prev = casdm1_last = casdm1
        log.timer('CASCI solver', *t2m)
        t3m = t2m = t1m = log.timer('macro iter %2d'%imacro, *t1m)

        de, elast = e_tot - elast, e_tot
        if (numpy.all(casscf.fcisolver.converged) and
                abs(de) < tol and norm_gorb0 < conv_tol_grad and
                norm_ddm < conv_tol_ddm and
                (max_offdiag_u < casscf.small_rot_tol or casscf.small_rot_tol == 0)):
            conv = True

        if dump_chk and casscf.chkfile:
            casscf.dump_chk(locals())

        if callable(callback):
            callback(locals())

    if conv:
        log.info('1-step CASSCF converged in %3d macro (%3d JK %3d micro) steps',
                 imacro, totinner, totmicro)
    else:
        log.info('1-step CASSCF not converged, %3d macro (%3d JK %3d micro) steps',
                 imacro, totinner, totmicro)

    if casscf.canonicalization:
        log.info('CASSCF canonicalization')
        mo, fcivec, mo_energy = \
                casscf.canonicalize(mo, fcivec, eris, casscf.sorting_mo_energy,
                                    casscf.natorb, casdm1, log)
        if casscf.natorb and dump_chk: # dump_chk may save casdm1
            occ, ucas = casscf._eig(-casdm1, ncore, nocc)
            casdm1 = numpy.diag(-occ)
    else:
        if casscf.natorb:
            # FIXME (pyscf-2.0): Whether to transform natural orbitals in
            # active space when this flag is enabled?
            log.warn('The attribute natorb of mcscf object affects only the '
                     'orbital canonicalization.\n'
                     'If you would like to get natural orbitals in active space '
                     'without touching core and external orbitals, an explicit '
                     'call to mc.cas_natorb_() is required')
        mo_energy = None

    if dump_chk and casscf.chkfile:
        casscf.dump_chk(locals())

    log.timer('1-step CASSCF', *cput0)
    return conv, e_tot, e_cas, fcivec, mo, mo_energy
