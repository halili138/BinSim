# Complete Hamiltonian–vector products

Run the following commands from `dgemm/` on a Linux host that supports the
[single-node DGEMM backend](../../README.md). Use Python 3.10 or later with
NumPy, SciPy and PySCF. The paper used PySCF 2.8.0 for the reference
contractions. The two local C libraries use LP64 OpenBLAS and OpenMP.

## Build

```bash
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target binsim_ham2 binsim_jctc_product binsim_windowed_hv --parallel
for variant in pyscf pyscf_opt; do
    cmake -S third_party/$variant -B third_party/$variant/build \
        -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS
    cmake --build third_party/$variant/build --target ${variant}_fci --parallel
done
```

The [PySCF 2.8.0 wrapper](../../third_party/pyscf/paper_spin1_symm.py) keeps
the packing and unpacking of full vectors in the C1 case. Both modes use the
same packing helpers from `libpyscf_fci.so`. The contraction uses
`libpyscf_fci.so` for `compare` and `pyscf`, and `libpyscf_opt_fci.so` for
`pyscf_opt`.

## Small example

Use N₂/STO-3G to check the workflow before preparing the larger paper cases.
Each case directory needs matching `integrals.bin` and `operator.ham` files.
The script checks both spin axes, the orbital labels, the irrep order, the
occupation masks and the sector dimension against the compiled operator.

```bash
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case_dir=build/n2-sto-3g
python scripts/pyscf_integrals.py jctc/data/pyscf/inputs/n2-sto-3g/request.json "$case_dir"
printf '%s\n' 'input.integrals = "integrals.bin"' 'output.ham = "operator.ham"' > "$case_dir/ham.toml"
build/binsim_ham2 "$case_dir/ham.toml"

python jctc/hv/run.py compare "$case_dir" --build-dir build > "$case_dir/accuracy.json"
python jctc/hv/run.py pyscf "$case_dir" --build-dir build > "$case_dir/pyscf.json"
python jctc/hv/run.py pyscf_opt "$case_dir" --build-dir build > "$case_dir/pyscf_opt.json"
BINSIM_DGEMM_PROFILE=1 build/binsim_windowed_hv "$case_dir/operator.ham" --hv-samples 3 > "$case_dir/binsim.json"
```

## Accuracy and timing protocols

[Table 1](../anc/svd2-accuracy.csv) uses CH₃OOH, CH₃CN, CH₄, H₂O and O₂.
[Table 3 and the N₂ scaling plot](../anc/cpu-hv.csv) use those five inputs
and N₂/6-31G. The [molecular specifications](../anc/cpu-inputs.json)
fix the geometries, orbital order, active spaces and point groups.
All six cases use equal spin populations, real integrals, `aabb` order and
the totally symmetric sector. The largest case has 736,145,424 coefficients.
Allow for several full FP64 vectors plus kernel and link-table storage.
Set `TMPDIR` to a local filesystem with room for two FP64 vectors for
`compare` and one for each timing run. These mappings close automatically.

For every case, the random input uses MT19937-64 with seed 2026. BinSim
and PySCF both include the scalar offset. The PySCF driver adds the
offset divided by the electron count to each one-electron diagonal entry
before calling `absorb_h1e` with a factor of 0.5.

- **Accuracy.** Run `compare` once per case. The C++ helper normalizes the
  input once. BinSim and PySCF read the same array via shared temporary
  file mappings and each compute one product without warmup. The script subtracts
  the raw products element by element, sums squared differences in chunks
  of at most 2²⁰ coefficients and reports `difference_norm_Ha`. It returns
  a nonzero status if this norm reaches 10⁻¹² Ha. The paper used 48 physical
  cores on an EPYC 9A14 node. See the [protocol](../anc/svd2-protocol.json).
- **Timing.** Launch a separate process for each method and thread count.
  PySCF normalizes the initial vector independently and feeds the normalized
  output of every call, including warmup, to the next call. The timer covers
  the full `contract_2e` call, including reordering and writeback. Initial
  link construction, integral preparation and normalization are outside
  the timer. BinSim reuses one fixed normalized input and times `apply`.
  Each process records one warmup and three timed calls. Use the mean of
  the three wall times (`mean_s` or `mean_hv_s`) and `peak_rss_bytes`.
  Output norms from later calls reflect different input vectors.

For the N₂ scaling series use 1, 2, 4 and every multiple of 8 through
256 threads. The paper used two EPYC 9755 sockets, one thread per physical
core, filling each eight-core L3 group before the next and the first
socket before the second. Set an explicit `OMP_PLACES` list for that
topology, run under `numactl --localalloc` and inspect the reported
affinity masks. The data files retain the final measurements and hardware
settings. Rebuilding an operator with different SCF orbitals or numerical
libraries can change the last digits of the error norm.
