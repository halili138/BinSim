# SVD1 and SVD2 on one CPU node (SI Table S3)

Table S3 used the CPU implementations from BinSim v1.10.1,
revision `180d538ae7feb41f2cea2179f8e19a470a517ba7`. SVD1 evaluates the
group factors during each product. SVD2 uses the historical CPU gather
kernel with precomputed transitions and shared phase tables. The main
article's single-node DGEMM code lives in [../../src](../../src/).

This directory extracts the four CPU programs and their dependencies from
that revision. The build and command-line driver are restricted to the
comparison. The port omits unused identifiers for in-memory objects and
uses the repository's copies of the MIT-licensed
[unordered_dense 4.8.1](../../../src/third_party/ankerl/) and
[toml++ 3.4.0](../../src/third_party/tomlplusplus/). Keep the build separate.
The two compilers here produce BSH1 and BSH2 files for their corresponding
executors. The current DGEMM workflow uses BSHU.

## Recreate the published table

Run the commands below from `dgemm/`. This command reads the 28 archived
runs in [svd-pairs.csv](../anc/svd-pairs.csv) with the Python standard library.

```bash
python3 jctc/anc/cpu_table.py --svd
```

## Run a new comparison

Use Linux on x86-64 with BMI2 and POPCNT, a C++20 compiler, CMake 3.20 or
later, OpenMP, OpenBLAS and LAPACKE. The integral generator uses NumPy and
PySCF. The original measurement used PySCF 2.12.1 and GCC 13.2.0 with
`-O3 -DNDEBUG -march=znver4 -mtune=znver4`. For a local build on the target
machine, use the commands below. Add `-DBINSIM_DEPS=/path/to/prefix` if the
linear algebra libraries are installed outside the system search path.

```bash
cmake -S jctc/svd-pair -B build-pair -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native
cmake --build build-pair --parallel 4

export OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
python3 jctc/svd-pair/run_pair.py C2H4 --build-dir build-pair --output-dir build-pair/c2h4
```

Choose a new output directory for each run. The smallest case, C2H4/STO-3G,
has 1,131,361 determinants. [svd-inputs.json](../anc/svd-inputs.json)
also defines C2, C2H6, N2, O2, HCN and C2H2. Check memory before launching
large cases. The two FP64 vectors alone require 16 bytes per determinant.
The original paired runs used one exclusive AMD EPYC 9A14 node per system,
192 OpenMP threads pinned to distinct physical cores and local NUMA allocation.

The driver regenerates full-electron RHF integrals with a tolerance of
`1e-10` Ha, then checks the spin populations, point group and CI dimension.
For C2H6 and C2H2 it zeroes terms with nonzero XOR of orbital labels and
records the projection in `projection.json`. Both compilers read the same
integral file in sector 0 with alpha orbitals first, Jordan-Wigner mapping
and thresholds of `1e-12` Ha for mapping and the first SVD. The second SVD
uses a relative threshold of 64 times machine epsilon.

Each invocation runs SVD1, SVD2, SVD2 and SVD1, starting each process
from the same normalized random input (seed 2026). Each normalized output
becomes the next input. The default includes six calls per process. The
first call is excluded from the mean. For a shorter check, append
`--samples 3` to retain three calls after the first.

The four JSON reports in the output directory contain individual wall times,
peak RSS and output norms. The driver checks the norms at corresponding
steps, then prints the mean over retained calls and the larger of the two
process peaks per method. Table S3 uses SVD1/SVD2 for time and SVD2/SVD1
for peak RSS. The timing interval covers the complete product and excludes
preparation and normalization.
