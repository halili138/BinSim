# JCTC article and Supporting Information

## Tables and figures

Run from `BinSim/dgemm/`. The following commands read the archived data.
They do not run SCF, Hv, FCI or CASSCF.

```bash
make -C jctc tables
make -C jctc figures
```

Tables 1–4 and S1–S4 are written as LaTeX fragments under `jctc/build/`.
Tables require Python 3.8+ and Make. Figures 1, 2 and S1 use pdfLaTeX with
TikZ and standalone, plus Matplotlib. Set `PYTHON` on the Make command line
to choose an interpreter. See [the file formats](anc/README.txt) for the
definitions of individual columns, the historical code revisions and protocols.

| Article or SI item | Inputs and measurements | Code |
| --- | --- | --- |
| Figure 1 and SI S1 | Four mixed-spin groups | [TikZ diagram](figures/spin-sharing.tex) |
| Table 1, SI S6 | [Five complete product differences](anc/svd2-accuracy.csv) and [normalization protocol](anc/svd2-protocol.json) | [Shared-input comparison](hv/README.md) |
| Table 2 and Table S1 | [N₂ inputs](data/pyscf/inputs/) and [group counts](data/pyscf/n2-structure-20261128/) | [Structure counts](tests/pyscf/count_structure.cpp) and [table generator](anc/structure_table.py) |
| Figure 2, Table 3 and Table S2 | [Molecules](anc/cpu-inputs.json), [CPU measurements](anc/cpu-hv.csv) and [optimized reference](anc/cpu-reference.csv) | [BinSim, PySCF and pyscf_opt](hv/README.md) |
| Table S3 | [Seven inputs](anc/svd-inputs.json) and [paired runs](anc/svd-pairs.csv) | [Historical SVD1 and SVD2 comparison](svd-pair/README.md) |
| Table 4, Figure S1 and Table S4 | [Cr₂ settings and results](anc/cr2.json), [macroiterations](anc/cr2-macro.csv) and [products](anc/cr2-hv.csv) | [One-step CASSCF with three backends](casscf.md) |
| SI S5 | [73-orbital numerical rank check](anc/diagonal-rank.json) | Historical singular values and thresholds |

## New calculations

Build the [single-node programs](../README.md) first and set the thread variables
there. The following examples are separate from regenerating the tables.
The production cases have large memory requirements. A single N₂/6-31G vector
contains 126,608,256 double-precision values. The Cr₂ 24-orbital calculation
used a 670 GiB memory budget.

### Molecular product comparison

Build both local PySCF libraries as shown in the [Hv guide](hv/README.md).
Choose a new case directory. The preparation command accepts N2, CH3OOH, CH3CN,
CH4, H2O and O2. It applies the SI symmetry projection to CH3CN, CH4, H2O and O2,
then checks the point group, active space and sector dimension.

```bash
python3 jctc/hv/prepare.py N2 build/N2
python3 jctc/hv/run.py compare build/N2
python3 jctc/hv/run.py pyscf build/N2 > build/N2/pyscf.json
python3 jctc/hv/run.py pyscf_opt build/N2 > build/N2/pyscf_opt.json
BINSIM_DGEMM_PROFILE=1 build/binsim_windowed_hv build/N2/operator.ham > build/N2/binsim.json
```

Table 1 uses a single shared input and complete output differences. Timings
use separate processes. BinSim keeps its input fixed. PySCF normalizes each
output for the next call. For the published N₂ sweep the thread counts were
1, 2, 4 and every multiple of 8 through 256. The historical timings use
the PySCF 2.8.0 wrapper, including its C1 packing and unpacking.
The CASSCF driver uses the packed interface and updates weights from new
integrals while keeping the transition tables.

### Nitrogen structure and storage counts

The four structural requests use the RHF tolerance of 1e-10 Ha. They differ
from the 1e-11 Ha timing requests. The counting program uses spin-string
combinatorics and the two SVDs without allocating a full CI vector.

```bash
for basis in sto-3g 6-31g cc-pvdz cc-pvtz; do
    python3 scripts/pyscf_integrals.py "jctc/data/pyscf/inputs/n2-$basis/request.json" "build/counts/n2-$basis"
done
build/count_structure build/counts/structure.csv build/counts/group-shapes.csv build/counts/n2-*/integrals.bin
```

Compare these files with the [archived counts](data/pyscf/n2-structure-20261128/).
The SI S5 threshold example is a separate historical calculation. Its raw
73-orbital integral file is unavailable here. The archive retains the reported
singular values and rank so the threshold comparison can be checked directly.
