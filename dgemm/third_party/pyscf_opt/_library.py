from pathlib import Path

from third_party.pyscf._openmp import open_library


libfci = open_library(str(Path(__file__).resolve().parent / "build" / "libpyscf_opt_fci.so"))
