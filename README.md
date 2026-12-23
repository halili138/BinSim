# BinSim

BinSim simulates quantum many-body systems and molecular electronic structure.
The repository includes a standalone C++ implementation for the JCTC paper
and a Julia interface to C++ and CUDA libraries.

## Single-node DGEMM and JCTC reproduction

The [single-node C++ guide](dgemm/README.md) covers integral generation with
PySCF, two stages of singular value decomposition (SVD), full Hamiltonian–vector
products (Hv), and the Davidson and LOBPCG solvers for full configuration
interaction (FCI). This implementation uses CMake and builds without Julia or CUDA.

The [reproduction guide for the article and Supporting Information](dgemm/jctc/README.md)
covers comparisons with PySCF and `pyscf_opt`, paired SVD1 and SVD2 runs, and
Cr₂ CASSCF calculations.

To regenerate the eight tables and three figures from the archived records,
run these commands from the repository root. Neither command runs a quantum
chemistry calculation.

```bash
make -C dgemm/jctc tables
make -C dgemm/jctc figures
```

## Julia, C++ and CUDA

The Julia interface calls shared libraries built from the C++ and CUDA sources
in `src/extern/`. It supports the following systems, methods and backends.

- Molecules, systems with periodic boundary conditions (PBC), and custom models
- FCI with Davidson diagonalization
- The variational quantum eigensolver (VQE) and ADAPT-VQE
- Real-time evolution using TDVA or RK4
- OpenMP on CPUs and optional CUDA acceleration on NVIDIA GPUs
- `UInt32`, `UInt64` and `UInt128` bit strings for bases with or without symmetry

The rest of this README covers the Julia interface.

## Requirements

### System and compilers

| Component | Requirement or default | Notes |
| --- | --- | --- |
| Linux | Recommended | The Makefile and library paths use Linux shared objects (`.so`). |
| C++ compiler | GCC/G++ 13+ or another C++20 compiler with OpenMP support | `src/Makefile` uses `-std=c++20`, `-fopenmp`, `-fPIC` and `-shared`. |
| CPU target | `-march=znver4 -mtune=znver4` | For a local build, use `-march=native -mtune=native` to target the host CPU. |
| CUDA Toolkit | `/usr/local/cuda-12.9/bin/nvcc` | Required only for the CUDA shared library. |
| NVIDIA GPU target | `sm_120` | Set the architecture for your GPU. For example, use `sm_80` for an A100. |

### Julia

Use Julia 1.11 or later. The repository includes `Project.toml` and a
`Manifest.toml` generated with Julia 1.11.7. To install the pinned package
versions, run the following command from the repository root.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

If your Julia version is incompatible with the manifest, you can add the
dependencies manually.

```bash
julia --project=. -e 'using Pkg; Pkg.add(["BitIntegers","JLD2","Combinatorics","Optim","NLSolversBase","LineSearches","DataFrames","Arpack","LinearMaps","PyCall"])'
```

Julia provides `LinearAlgebra`, `SparseArrays`, `Random`, `Printf`, `Dates` and
`Base.Threads` out of the box.

For GPU runs, `jl/cubinsim.jl` loads CUDA.jl before including
`jl/cuda/cunetwork.jl`. If CUDA.jl is missing, install it in the project
environment before running the GPU examples.

```bash
julia --project=. -e 'using Pkg; Pkg.add("CUDA")'
```

### Python packages

The molecular examples use PySCF to generate integrals on the first run.
Some tests and plotting scripts also use Python. Install the packages you need
in the Python environment used by PyCall.

```bash
python3 -m pip install numpy opt-einsum pyscf matplotlib openfermion
```

### Using PyCall with Conda

To use a dedicated Conda environment, activate it and rebuild PyCall against
its Python interpreter.

```bash
conda create -n binsim python=3.11 -y && conda activate binsim
pip install numpy opt-einsum pyscf matplotlib openfermion

julia --project=. -e '
    ENV["PYTHON"] = readchomp(`which python3`);
    using Pkg;
    Pkg.build("PyCall")
'
```

## Molecular integral cache

On the first run, `build(mole)` calls PySCF to compute one- and two-electron
integrals and saves them in `jld2file/`. The filename combines the molecule
name, bond-length scale factor and basis set.

```text
jld2file/<molecule>-<scale-factor>-<basis>.jld2
```

For example, subsequent runs with the same settings reuse
`jld2file/n2-1.0-sto-3g.jld2` and skip the PySCF calculation.
The `jld2path` constant in `jl/binsim.jl` sets the cache directory.

**If you change a molecular geometry in `jl/geo.jl`, remove the corresponding
cached `.jld2` file.** The next run will regenerate the integrals for the
updated geometry.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/halili138/BinSim.git
cd BinSim
```

### 2. Install the Julia dependencies

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### 3. Configure threading

Set `OMP_NUM_THREADS` to an integer before loading `jl/binsim.jl`. The module
also uses this value to set the BLAS thread count.

```bash
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=close
export OMP_PLACES=cores
```

### 4. Build the C++ and CUDA shared libraries

```bash
cd src
```

Check the following settings in `Makefile` before building. The ellipses
stand for the other compiler flags already in the file.

```makefile
CXX := g++
CXXFLAGS := ... -march=znver4 -mtune=znver4 ...
CUXX := /usr/local/cuda-12.9/bin/nvcc
CUXXFLAGS := ... -arch=sm_120 ...
```

- To target the local CPU, replace the two `znver4` flags in `CXXFLAGS` with `-march=native -mtune=native`.
- For an NVIDIA A100, set `-arch=sm_80` in `CUXXFLAGS`.
- To use the CUDA compiler on your `PATH`, set `CUXX := nvcc`.

For a **CPU-only build**, request the five CPU libraries explicitly.

```bash
make clean && make -j lib/libham.so lib/libham_real.so lib/libbasis.so lib/libdiag.so lib/libotf_native.so
cd ..
```

For a **CPU and CUDA build**, use the default target.

```bash
make clean && make -j
cd ..
```

The build places the CPU libraries in `src/lib/`.

| Library | Purpose |
| --- | --- |
| `libham.so` and `libham_real.so` | Hamiltonian construction |
| `libbasis.so` | Basis management through `BasisManager` |
| `libdiag.so` | Davidson diagonalization |
| `libotf_native.so` | Native operators including `hvec`, `expm` and `grad` with 32- or 64-bit unsigned indices |

Git ignores the locally built `src/lib/*.so` files.

## Examples

Start each example from the repository root. Both scripts set the molecule,
bond-length scale factor and basis in the Julia source. The three command-line
arguments determine the checkpoint filename.

### CPU VQE

```bash
cd example
mkdir -p callback
export OMP_NUM_THREADS=8
julia --project=.. host_vqe.jl c2h4 1.0 sto-3g
```

### Single-GPU VQE

This example resumes optimization from a saved parameter vector `x0`.
Supply a checkpoint containing the vector under the key `x` at
`example/callback/vqe_uccgsd_n2_1.0_6-31g.jld2` before running the command.
The repository does not include this file.

```bash
cd example
julia --project=.. cuda_vqe.jl n2 1.0 6-31g
```

## Troubleshooting

### 1. `ArgumentError: invalid base 10 digit 'N' in "Not Set"`

Set `OMP_NUM_THREADS` before starting Julia.

```bash
export OMP_NUM_THREADS=8
```

### 2. `could not load library "src/lib/lib*.so"`

If the shared libraries are missing, repeat the CPU-only or CUDA build
from step 4. To rebuild all libraries from the repository root, run the
following command.

```bash
cd src && make clean && make && cd ..
```

### 3. `Illegal instruction (core dumped)`

Check that the compiler flags match the CPU running BinSim. For a local
build, set `-march=native -mtune=native` in `src/Makefile` and rebuild.

### 4. `nvcc: command not found` or CUDA compilation fails

Check that the CUDA Toolkit is installed, that `CUXX` points to `nvcc`,
and that `-arch` matches your GPU. For CPU-only builds, omit the CUDA
target as described in the build instructions.

### 5. Missing molecular integrals or repeated PySCF calculations

BinSim now looks for `jld2file/<filename>.jld2`. Older versions used
`jld2file/<basis>/<filename>.jld2`. Check the cache location and rerun
the example to generate the new file. Once the new cache is in place,
you can remove obsolete directories such as `jld2file/sto-3g/`,
`jld2file/6-31g/` and `jld2file/cc-pvdz/`.
