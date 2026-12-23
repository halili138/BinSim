CPU Hamiltonian-vector products on AMD EPYC 9755

cpu-hv.csv contains 40 pairs of PySCF and BinSim results. The 35 pairs
for N2/6-31G cover 1, 2, 4, and every multiple of 8 through 256 threads.
The single-thread table reports one pair for each of five additional
molecules. The N2 single-thread point appears in the scaling figure.
cpu-inputs.json contains the molecular inputs, including the geometry in
angstroms, electron counts, orbital and sector specifications. The separate
input requests under data/pyscf/ are for the N2 structural counts.

cpu-reference.csv supplies the 50 additional measurements for Table S2.
The pyscf_opt rows give the PySCF timings labeled Optimized in Table S2
(Section S7). They cover all 35 thread counts for N2 and 1 and 256
threads for the other five molecules. Five BinSim rows add their 256-thread
measurements. All other BinSim samples are reused from cpu-hv.csv.
The two CSV files have the same columns through step. Only cpu-hv.csv
has the derived ratios, efficiency, and memory in GiB.

Each row describes one process on a dual-socket 256-core node, with one
thread per selected physical core and single-threaded BLAS. Each node
and Slurm step identifies the retained run. We built BinSim from revision
9da2470b2fabcbefadd0d41300de69184b8bf155. The reference is the original
PySCF 2.8.0 direct_spin1_symm contraction. Section S7 of the Supporting
Information gives the timing boundaries, binding, and repeat policy.
The timed kernels used GCC 14.2.0. Offline operator generation used
revision 41eef09 with GCC 13.1.0 for N2 and revision 9da2470 with
GCC 15.2.0 for the other five molecules.
Both programs used an MT19937-64 sequence with seed 2026. BinSim used a
fixed input, while PySCF normalized the output for the next call.

sample1_s through sample3_s are wall seconds for complete products after
one warmup. mean_s is their arithmetic mean T(p) at p threads.
warmup_s gives the separate first product time. For BinSim, setup_s
includes loading a compiled operator, table construction, workspace
and vector allocation, initialization, and checking thread placement.
This time excludes operator compilation and the warmup product.
The setup field is empty for the PySCF contractions.
speedup_vs_one_thread is T(1)/T(p) for that program, and efficiency_pct
is 100 times this ratio divided by p. speedup_vs_pyscf is PySCF time
divided by the program time at the same thread count. peak_rss_bytes is
the process peak resident set size including preparation. peak_rss_gib
divides this value by 2^30, and rss_ratio_to_pyscf divides it by the
PySCF peak at the same thread count.

initial_product_norm_Ha is the norm of the product on the initial state.
It comes from the PySCF warmup or the last timed BinSim call on the
fixed input. This field is a diagnostic of the timing run. Table 1 uses
a separate comparison of the complete outputs.

Run "python3 anc/cpu_table.py" from the jctc directory to print
Table 3 from the three samples per row. Add --reference for Table S2.
The script uses only the Python standard library. With Matplotlib, run
"python3 anc/plot_cpu_scaling.py" to recreate figures/cpu-scaling.pdf.
The curves use all 35 points. Markers are spaced more sparsely at high
thread counts for readability on the base-2 logarithmic axis.

Paired SVD1 and SVD2 measurements on AMD EPYC 9A14

Table S3 uses BinSim revision 180d538ae7feb41f2cea2179f8e19a470a517ba7
(GCC 13.2.0, Zen 4) and PySCF 2.12.1 for the integrals.
SVD1 evaluated the group factors within each call. SVD2 reused prepared
transitions and phase tables. The seven full-electron inputs are listed
in svd-inputs.json, with coordinates in angstroms and the computational
point group and irreducible representation for each system. The flag
symmetry_projection marks integrals zeroed by point-group symmetry
before preparing both operators. All runs used real double precision,
alpha before beta, and the thresholds given in Sections S6 and S7.

svd-pairs.csv contains four runs per system in the order SVD1, SVD2,
SVD2, SVD1. Each sequence ran in one job on one exclusive node with
192 pinned OpenMP threads, one per core, and single-threaded OpenBLAS.
The job requested local NUMA allocation. Each run restarted the same
random sequence (seed 2026) and normalized each output for the next
call. The columns call1_s through call6_s give the complete product
times in seconds, excluding setup, initialization and normalization.
We excluded call1_s from the time average and retained calls 2 through
6 from each run. The peak_rss_bytes column includes setup and the first
call. Table S3 uses the larger of the two process peaks for each method.
Run "python3 anc/cpu_table.py --svd" to reproduce Table S3.

Cr2 CASSCF optimizations on AMD EPYC 9755

cr2.json gives the geometry, basis, orbital selection and symmetries,
common solver settings, node and step identifiers, and final checks.
The method field identifies the contraction. Table 4 and Figure S1 use
PySCF and BinSim with 20 active orbitals and BinSim with 24. Table S4
uses the additional 20-orbital run with optimized PySCF (pyscf_opt)
and the same 20-orbital BinSim run as Table 4. Each run started from
its own RHF calculation on one 256-core node. All four runs used the
same one-step CASSCF driver, packed CI interface, parallel Davidson
solver, density matrices and CI response routines. See Section S8.

cr2-macro.csv contains the initial CASCI solution (macro 0) followed by
one row per orbital macroiteration. micro counts the orbital microsteps.
wall_s covers that interval in seconds. energy_Ha is the total energy,
delta_e_Ha its signed change, orbital_gradient the initial gradient norm
in hartree, and density_change the Frobenius norm of the change in the
active one-particle density matrix. These last three fields are empty
for macro 0. davidson_limit is the actual limit on subspace vectors.

cr2-hv.csv lists every complete contract_2e call during each solve.
call numbers start at 1. macro links to cr2-macro.csv. source separates
DAVIDSON and CI_RESPONSE products. hv_s is wall time in seconds including
allocation, initial setup and weight updates as applicable. These times
are included in the macroiteration times.

In cr2.json, casscf_s measures the entire optimization in seconds,
including the initial CASCI and finalization. It excludes RHF and the
additional product used for verified_residual_Ha. peak_rss_bytes is the
process high-water mark at the end of the timed call. core_energy_Ha
includes nuclear repulsion. rayleigh_Ha includes this scalar offset.
spin_squared is the final expectation of S squared in units of hbar squared.
For BinSim, create_s and update_s are the cumulative seconds spent
building the transition tables and filling the weights. Both are included
in hv_s and exclude the verification call. The corresponding event counts
are solve_counts.plan_builds and solve_counts.integral_updates.
Time outside Hv is casscf_s minus the sum of hv_s for that solve.

Run "python3 anc/cr2.py" from the jctc directory to print Table 4.
Run "python3 anc/cr2.py --reference" to print Table S4. The speedups use
unrounded mean product times and total optimization times, respectively.
With Matplotlib, run "python3 anc/cr2.py --plot figures/cr2-convergence.pdf"
to recreate Figure S1.

Full-vector comparison on AMD EPYC 9A14

svd2-accuracy.csv lists the Euclidean norm of the difference between the
two raw products in hartree (difference_norm_Ha) for each molecule in
Table 3. The point_group and irrep columns give the computational point
group and selected irreducible representation in cpu-inputs.json. We used
the same integral files and compiled operators as those timing runs.
Each program applied the Hamiltonian once to a common real vector.
svd2-protocol.json gives the versions, numerical settings, random input
and summation rules for this check. Run "python3 anc/cpu_table.py --accuracy"
to regenerate Table 1 from the unrounded norms.

SVD2 structure for nitrogen

data/pyscf/n2-structure-20261128/structure.csv gives the spin-string and
Ag determinant counts, retained ranks and expanded table sizes for
N2 in STO-3G, 6-31G, cc-pVDZ and cc-pVTZ. The counts assume full
tabulation on each spin axis. The three phase columns count
the mixed keys, the moving-spin keys of pure groups and their spectator
keys, summed over both axes. Their sum is phase_entries. core_entries
counts the scalar entries of all nondiagonal coupling matrices. The
manuscript table uses ag_determinants for the length of one CI vector
alongside the three phase counts and core_entries. The
diagonal_entries column records the two SVD1 diagonal factor tables,
and discarded and shared_error are coefficient-space diagnostics.

group-shapes.csv counts groups with the same numbers of flipped orbitals,
numerical SVD1 rank and dimensions of the two indices of the SVD2 core.
The molecular input specifications are under data/pyscf/inputs/.
To generate Table 2 from the two CSV files with the Python standard
library, run "python3 anc/structure_table.py". Add --details to print the
exact phase counts in Table S1. Ratio in Table 2 divides the independently tabulated
nondiagonal phase count by phase_entries (Section S4). It excludes
diagonal factors, cores, and workspace. Figure 1 shows both SVDs for four mixed
groups and the resulting shared bases. Its TikZ source is
figures/spin-sharing.tex. Section S1 works through a three-orbital example.

The counting driver tests/pyscf/count_structure.cpp is built as
count_structure by the single-node CMake project. See ../README.md for
the build commands. The table and plotting scripts work from the
supplied records without a solver installation.
