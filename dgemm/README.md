# Single-node DGEMM for molecular FCI

This directory contains the C++20 CPU implementation from BinSim v1.13, the two FCI
solvers and the [JCTC reproduction guide](jctc/README.md). For the published numbers,
[regenerate the tables from the archived records](jctc/README.md#tables-and-figures).
That step needs only Python and Make.

The commands below start in `BinSim/dgemm/`. This build is independent of the
Julia package and its Makefile. It reuses [unordered_dense](../src/third_party/ankerl/)
from the repository. Keep the repository layout intact.

## Build

Use Linux on x86-64 with AVX-512F/DQ/VL, AVX2, FMA, BMI2 and POPCNT. The build
requires CMake 3.20 or later, a C++20 compiler with OpenMP, LP64 OpenBLAS,
LAPACKE and OpenSSL development files. The optional PySCF comparison libraries
also require a C compiler and CMake 3.22 or later.

```bash
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native
cmake --build build --parallel 4
```

Use the target CPU architecture when building on another machine. For a local
linear algebra installation, add `-DBINSIM_DEPS=/path/to/prefix` to the configure
command. For symmetry buckets wider than 65,536 spin strings, configure with
`-DBINSIM_DGEMM_WIDE_X4_INDICES=ON`. The default uses 16-bit source indices.

Each worker needs a distinct physical core. BinSim checks OpenMP places and the
Linux CPU, socket and shared L3 topology at setup. It supports one or two sockets
with up to eight workers per L3 group. Choose the thread count accordingly.

```bash
export OMP_NUM_THREADS=2 OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## From a molecule to Hv and FCI

The small example uses all 14 electrons in 10 spatial orbitals for N₂ at 1.10 Å.
The D₂h totally symmetric sector has 1,824 coefficients. The Python generator
needs NumPy, SciPy and PySCF. Python 3.10 with PySCF 2.12.1 is one working setup.

```bash
python3 -m pip install numpy scipy pyscf==2.12.1
case_dir=build/n2-sto-3g
python3 scripts/pyscf_integrals.py jctc/data/pyscf/inputs/n2-sto-3g/request.json "$case_dir"
cp examples/ham.toml "$case_dir/"
build/binsim_ham2 "$case_dir/ham.toml"
build/binsim_windowed_hv "$case_dir/operator.ham"
build/binsim_davidson_fci "$case_dir/operator.ham" --hv dgemm --guess hf --tol-residual 1e-8
build/binsim_lobpcg_fci "$case_dir/operator.ham" --hv dgemm --guess hf --tol 1e-8
```

1. [PySCF](scripts/pyscf_integrals.py) writes real molecular integrals in BSI1
   format and records the orbital and SCF metadata. Coordinates are in angstroms.
   For an active slice, set `ncore` and `active_norb` in the request.
2. [binsim_ham2](src/bshu/svd2/ham.cpp) reads paths relative to its
   [TOML file](examples/ham.toml). It performs Jordan–Wigner mapping, the group
   SVD and the shared spin-axis SVD, then writes the BSHU file. The file can
   be reused for the benchmark and both solvers.
3. [DGEMM](src/dgemm/dispatch/dispatch.cpp) prepares diagonal terms, same-spin
   two- and four-orbital flips and mixed-spin routes. The OpenMP executor reuses
   the tables and work buffers for every product. Single-node DGEMM uses real FP64.
4. [Davidson](src/davidson/main.cpp) and [LOBPCG](src/lobpcg/main.cpp) each
   expand the preconditioner diagonal into their own workspace. Both report
   energy, residual norm and convergence as JSON. Use `--help` for initial guesses,
   vector I/O, memory and convergence options. LOBPCG also supports multiple roots.
   Exit status 2 means the solver did not converge.

The equivalent general benchmark command is
`build/binsim_hvec_benchmark HAM --hv dgemm --hv-samples 3`.
The benchmark fixes the normalized input at seed 2026, performs one warmup and
reports the mean of three timed products, individual samples and process peak
RSS. Set `BINSIM_DGEMM_PROFILE=1` for additional stage diagnostics.
`build/binsim_windowed_hv HAM 3 3<reference.bin` compares the complete result to
a raw FP64 reference in canonical CI order. Both the relative L₂ error and
maximum absolute error must be at most 1e-12.

## Optional numerical checks

```bash
ctest --test-dir build --output-on-failure
python3 tests/check_pyscf.py --build-dir build
```

The C++ checks cover exact products, table reuse and both eigensolvers.
The molecular check uses temporary files and independently evaluates the
two returned eigenvector residuals in PySCF. See the [Hv comparison](jctc/hv/README.md)
and [CASSCF](jctc/casscf.md) instructions for the local PySCF and pyscf_opt libraries.

The source baseline is v1.13 revision `4e38892`. The paper records retain
their original versions. The single-node distribution includes the PySCF
[license](third_party/pyscf/LICENSE) and [notices](third_party/pyscf/NOTICE),
the [optimized variant](third_party/pyscf_opt/README.md) and
[toml++](src/third_party/tomlplusplus/toml.hpp).
