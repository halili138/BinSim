"""Disk-only scratch and checkpoints for the Linux PySCF CASSCF adapter."""

import inspect
import os

from pyscf import lib
from pyscf.lib import logger


# Resolve the mount by device, including bind mounts. Do not assume that
# /tmp is disk-backed or that /dev/shm is the only tmpfs on a cluster.
_DISK_FS = frozenset({
    "ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "bcachefs",
    "nfs", "nfs4", "lustre", "gpfs", "beegfs", "ceph", "cifs", "panfs",
})


def _filesystem(path):
    try:
        try:
            dev = os.stat(path).st_dev
        except FileNotFoundError:
            # A checkpoint may not yet exist, including the target of a
            # dangling symlink. Check the directory that will host it.
            dev = os.stat(os.path.dirname(os.path.realpath(path))).st_dev
        device = f"{os.major(dev)}:{os.minor(dev)}"
        with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as mounts:
            for line in mounts:
                if line.split(None, 3)[2] == device:
                    return line.partition(" - ")[2].split()[0]
    except (AttributeError, OSError):
        pass
    return "unknown"


def require_disk(path, stage):
    fs = _filesystem(path)
    driver = lib.param.H5F_WRITE_KWARGS.get("driver")
    if fs not in _DISK_FS or driver not in (None, "sec2", "stdio"):
        raise RuntimeError(
            f"{stage} requires disk storage (path={path}, filesystem={fs}, driver={driver}). "
            "Set TMPDIR and PYSCF_TMPDIR to a disk directory before importing PySCF "
            "and use disk-backed checkpoints and the default HDF5 driver.")
    return fs


def check_scratch(stage, log=None):
    # H5TmpFile captures TMPDIR at import in 2.12 and at use in 2.14.
    directory = inspect.signature(lib.misc.H5TmpFile.__init__).parameters.get("dir")
    path = (directory and directory.default) or lib.param.TMPDIR
    if path != lib.param.TMPDIR:
        require_disk(lib.param.TMPDIR, stage)
    fs = require_disk(path, stage)
    if log is not None:
        logger.info(log, "%s out-of-core HDF5 directory=%s filesystem=%s driver=%s",
                    stage, path, fs, lib.param.H5F_WRITE_KWARGS.get("driver", "default"))


def check_casscf(mc, mo_coeff=None):
    check_scratch("CASSCF")
    if getattr(mc, "chkfile", None):
        require_disk(mc.chkfile, "CASSCF checkpoint")
    if mo_coeff is None and getattr(mc, "mo_coeff", None) is None:
        mf = getattr(mc, "_scf", None)
        for path in (getattr(mf, "chkfile", None), getattr(mf, "diis_file", None),
                     getattr(getattr(mf, "diis", None), "filename", None)):
            if path:
                require_disk(path, "SCF")
