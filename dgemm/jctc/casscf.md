# JCTC 正文表 4、SI 表 S4 和图 S1 的 CASSCF 计算

[计算入口](../scripts/jctc_casscf.py)从 [cr2.json](anc/cr2.json) 读取几何、活性空间和收敛阈值。
三种后端共用仓库中的单根并行 Davidson、压缩 CI、一步法轨道优化和 CI 响应。
`pyscf` 调用 [PySCF 2.8.0 的 C 收缩](../third_party/pyscf/README.md),
`pyscf_opt` 调用[优化实现](../third_party/pyscf_opt/README.md),
`binsim` 使用[可更新积分的单机 DGEMM](../third_party/pyscf/lib/mcscf/binsim_casscf.cpp)。
本版本让 CASSCF 和命令行 Hv 共用单机内核源码, 通过 `BINSIM_CASSCF` 在共享库中保留权重更新所需的索引。

## 构建

以下命令从仓库的 `dgemm/` 目录执行。依赖 Linux、CMake 3.22+、OpenMP、LP64 OpenBLAS、
LAPACKE、OpenSSL 和 [DGEMM 支持的 CPU](../README.md)。构建机和计算节点 CPU 不同时,
请将 `-march=native` 替换成计算节点的架构参数。依赖位于本地前缀时, 可在 CASSCF 库的配置命令中加
`-DBINSIM_DEPS=/path/to/prefix`。两种 PySCF 收缩的 `build/` 路径由各自的 Python 加载器使用。

```bash
python -m pip install numpy scipy h5py pyscf==2.14.0
for lib in pyscf pyscf_opt
do
    cmake -S "third_party/$lib" -B "third_party/$lib/build" \
        -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS -DCMAKE_C_FLAGS=-march=native
    cmake --build "third_party/$lib/build" --target "${lib}_fci" --parallel 3
done
cmake -S third_party/pyscf -B third_party/pyscf/build-casscf \
    -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS \
    -DPYSCF_ENABLE_BINSIM=ON -DPYSCF_ENABLE_AVX512=ON \
    -DCMAKE_C_FLAGS=-march=native -DCMAKE_CXX_FLAGS=-march=native
cmake --build third_party/pyscf/build-casscf --target binsim_casscf --parallel 3
```

最后一个目标同时构建 `libpyscf_davidson.so` 和 `libbinsim_casscf.so`。
论文运行环境为 GCC 14.2.0、OpenBLAS 0.3.34、Python 3.12.7 和 PySCF 2.14.0。
本地小体系亦可使用 PySCF 2.12.1。安装的 PySCF 提供分子积分和 SCF 等功能。

## 小体系核验

使用磁盘目录作为临时空间。先设置线程变量再启动 Python, 每个后端独立从 RHF 开始。
`n2` 为 N₂/STO-3G、1.10 Å、D₂h、CAS(6e,6o)。输出为 JSON, 收敛和最终残差核验通过时
`success` 为 `true`。三者的 `energy_Ha` 应在约 −107.63823347 Ha 处一致。

```bash
mkdir -p build/scratch
export TMPDIR="$PWD/build/scratch" PYSCF_TMPDIR="$PWD/build/scratch"
export OMP_NUM_THREADS=2 OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for backend in pyscf pyscf_opt binsim
do
    python scripts/jctc_casscf.py --case n2 --backend "$backend" > "build/n2-$backend.json"
done
PYTHONPATH="$PWD/tests" python -m unittest test_casscf test_pyscf_opt
```

## Cr₂ 正式算例

Cr₂/cc-pVDZ 的核间距为 1.68 Å, 取 D₂h 的 A_g 单根。按 RHF 返回顺序使用第 19–38 或 19–42
个轨道 (从 1 计数), 两个自旋各 6 个活性电子。每次运行检查压缩扇区维度与实际轨道标签时,
可对照 [cr2.json](anc/cr2.json) 中的 `dimension` 和 `active_orbsym`。简并轨道的顺序可能随 SCF 环境变化。

**请在内存充足的独占计算节点上执行。** 每个进程的 PySCF 预算为 670 GiB。
20 轨道的压缩维度为 187,800,544, 论文运行的峰值 RSS 约 61–67 GiB。
24 轨道的压缩维度为 2,264,555,002, 论文运行的峰值约 644 GiB, 只测了 BinSim。
每个作业使用已编译好的库, 沿用上述磁盘和线程环境。论文使用双路 EPYC 9755, 单进程,
每物理核一个 OpenMP 线程, 共 256 线程, 按插槽、NUMA 域和共享 L3 排列物理核。
以下为该节点上的运行命令, 应分别在调度器分配的资源中执行。

```bash
export OMP_NUM_THREADS=256
numactl --localalloc python scripts/jctc_casscf.py --case 20 --backend pyscf > build/cr2-20-pyscf.json
numactl --localalloc python scripts/jctc_casscf.py --case 20 --backend pyscf_opt > build/cr2-20-pyscf_opt.json
numactl --localalloc python scripts/jctc_casscf.py --case 20 --backend binsim > build/cr2-20-binsim.json
numactl --localalloc python scripts/jctc_casscf.py --case 24 --backend binsim > build/cr2-24-binsim.json
```

## 数值和计时口径

- 驱动用 `absorb_h1e(..., 0.5)` 得到有效积分矩阵 G, 若轨道对交换误差超过 10⁻⁹ Ha 则终止,
  否则对三种收缩均使用 (G + Gᵀ)/2。BinSim 按对称性构建跃迁表, 轨道改变时直接更新权重。
- 每项做一次完整优化。计时从 `mc.kernel()` 开始, 到其返回结束, 随即读取进程峰值 RSS。
  `products` 保留每次 `contract_2e` 的完整墙钟和调用来源, 包括首次建表及积分更新。
  `create_s` 和 `update_s` 分别是 BinSim 原生建表和更新的累计时间, 已包含在完整乘积内。
- `history` 给出初始 CASCI 与宏步记录。求解计时结束后重新生成最终轨道上的积分, 再调用一次同后端 Hv。
  `verified_residual_Ha` 为 ‖H_act c − (E_tot − E_core)c‖₂, 需小于 10⁻⁷ Ha。另检查 Rayleigh 商、
  CI 归一化及轨道正交性。该次 Hv 不计入求解调用数或时间。
- 要从论文原始汇总重建表格和图, 运行 `python jctc/anc/cr2.py`、`python jctc/anc/cr2.py --reference`
  和 `python jctc/anc/cr2.py --plot build/cr2.pdf`。绘图需要 Matplotlib。这些命令读取随稿记录,
  新计算的 JSON 与随稿记录分开保存。
