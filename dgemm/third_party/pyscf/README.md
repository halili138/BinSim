# PySCF

## PySCF 2.8.0 的 `contract_2e` 和点群压缩 CI

收缩内核取自 v1.10.1 的 `d5e6d78` (`Extract PySCF contract_2e sources`), 用作
[`pyscf_opt`](../pyscf_opt/README.md) 的优化前基线。C 端对称收缩沿用固定的 160 列
β 分块, 每块清零并归约全部输出行。

源码摘自 [PySCF v2.8.0](https://github.com/pyscf/pyscf/tree/v2.8.0) 官方 Linux wheel。
各摘录文件头标明上游路径, 许可证和 NOTICE 随源码保留。

源文件归档为 `pyscf-2.8.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`。
其 SHA-256 为 `4baa59297de8a2992e8afa5b20a12164b6128c14ccc09431d05f73e3eefdf008`。

`contract_2e(eri, fcivec, norb, nelec, link_index=None, orbsym=None, wfnsym=0)`
沿用 `pyscf.fci.direct_spin1_symm.contract_2e` 的签名。`eri` 是有效二电子积分,
例如用 PySCF 的 `absorb_h1e(..., fac=0.5)` 并入一电子项后得到的积分。

指定 `orbsym` 时, 输入和输出均为 PySCF 点群扇区的一维 `float64` 数组, 要求 C 连续且对齐。
按 α 不可约表示 `g` 升序拼接各块, β 不可约表示为 `g ^ wfnsym`。块内各自沿用 PySCF
的占据串顺序, β 下标变化最快。总长度为 `sum(nas[g] * nbs[g ^ wfnsym])`。
即使所有行列式都允许, 也直接使用这一布局。传入矩形数组、错误长度或非连续切片会报错。

- `direct_spin1_symm.py` 将输入地址和一条清零的等长输出直接传给 `FCIcontract_2e_symm1`。
  只有积分和占据串连接表按不可约表示重排。
- `direct_spin1.py` 提供 `orbsym=None` 时的回退, 调用 `FCIcontract_2e_spin1`。
- `lib/mcscf/` 保留上述 C 收缩、连接表压缩、线程私有缓冲和归约。

Python 端复用已安装的 PySCF 提供的积分格式转换、占据串生成和 `FCIvector`。
收缩使用本目录构建的 `build/libpyscf_fci.so`。缺少此库时, 点群路径直接调用已安装的 PySCF
提供的同名 C 函数, 仍由本目录管理压缩向量。C 核心使用 OpenMP 和 32 位整数接口的 BLAS,
并保留上游的 256 线程上限和 32 位对称扇区偏移。

在 Linux 上, 从仓库的 `dgemm/` 目录用 CMake 3.22 以上版本、支持 OpenMP 的 C 编译器和 OpenBLAS 构建并导入。

```bash
cmake -S third_party/pyscf -B third_party/pyscf/build \
    -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS
cmake --build third_party/pyscf/build --parallel
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
    python -c 'from third_party.pyscf.direct_spin1_symm import contract_2e'
```

在启动 Python 进程前用 `OMP_NUM_THREADS` 控制本地共享库的线程数。
本目录省略 `__init__.py`, 避免设置 `PYTHONPATH=third_party` 时遮蔽已安装的 `pyscf` 包。
两个版本均构建后, 可在仓库的 `dgemm/` 目录同时导入。

```python
from third_party.pyscf.direct_spin1_symm import contract_2e as native_contract_2e
from third_party.pyscf_opt import contract_2e as optimized_contract_2e
```

## PySCF 2.12.1 的压缩 CASSCF

[`direct_spin1_symm_packed.py`](direct_spin1_symm_packed.py) 提取并改写了
[PySCF 2.12.1 的对称 FCI 求解器](https://github.com/pyscf/pyscf/blob/v2.12.1/pyscf/fci/direct_spin1_symm.py)
及其对角元、初猜、密度矩阵和自旋计算。安装 PySCF 2.12.1 和 NumPy 后可直接运行,
无需构建本目录的 C 或 C++ 目标。使用当前 Python 环境的 `mcscf.CASSCF` 和 Davidson。
点群 Hv 和本目录的 `contract_2e` 共用压缩入口。默认连接表及积分分块索引随扇区缓存,
轨道旋转后读取当前积分。显式传入 `link_index` 时单次使用该表。

```bash
python scripts/casscf.py --molecule n2 --basis sto-3g --symmetry D2h --ncas 6 --nelecas 6
```

脚本默认用 `--backend pyscf` 和 C1, 也可用 `--atom` 指定以 Å 为单位的几何。
选择 [`--backend pyscf_opt`](../pyscf_opt/README.md) 时, 优化库的两电子收缩内核接入
并行 CASSCF。比较两套 PySCF 收缩时, 对 `pyscf` 和 `pyscf_opt` 均传入
`--library /path/to/libpyscf_davidson.so`, Python 入口分别使用
`with_packed_ci(mc, davidson_library=path)` 和 `with_pyscf_opt(mc, davidson_library=path)`。
两者与同一目录下的 BinSim 共用并行 Davidson、密度矩阵、CI 响应和轨道优化。
单独使用标准 PySCF 且未指定库时沿用安装环境的求解器。
`--nelecas` 指活性电子总数, `--spin` 指 α 和 β 电子数之差。按 RHF 或 ROHF 原序选取双占核心之后的
`--ncas` 个轨道。已有参考态 `mf` 时, 在其他 PySCF 包装器之前接入。

```python
from pyscf import mcscf
from third_party.pyscf.direct_spin1_symm_packed import with_packed_ci

mc = with_packed_ci(mcscf.CASSCF(mf, ncas, nelecas))
mc.kernel()
```

对实数、受限轨道、Abelian 点群的单态 CASSCF, 对角元、Davidson 向量、微迭代响应和最终
`mc.ci` 均按 α 不可约表示升序分块, 块内 β 下标连续。每块只含满足
`irrep_alpha ^ irrep_beta == wfnsym` 的系数。密度矩阵按中间态对称性分片收缩,
保留不同 CI 块之间的贡献。PySCF 点群后端的 `ci0` 也要求上述压缩布局,
重启时应指定原来的 `mc.wfnsym` 和相同的活性轨道顺序。
无对称性时保留标准 `direct_spin1` 的矩形 CI。两种 Hv 都使用 `davidson_only=True`
和 `pspace_size=0`, 使小空间也调用 Hv。原生 PySCF 对称 Hv 的 CI 偏移和位串连接表仍有 32 位上限。
要求完整矩形 CI 的其他后处理接口未在此改写。

## CASSCF 可选的 BinSim Hv

[`binsim_casscf.cpp`](lib/mcscf/binsim_casscf.cpp) 使用
[单机 DGEMM](../../src/dgemm/) 的 `WindowedHv::apply` 执行完整 Hv。
CMake 用相同的派分、预计算和收缩源码构建独立的 `libbinsim_casscf.so`。
该目标启用 `BINSIM_CASSCF`, 保留轨道更新需要的索引, 并在 mixed 内核中为
`alpha_lane_product.hpp` 的模板使用隐藏可见性。四个 C 接口仍对外导出。
[Cr₂ 计算与小体系核验](../../jctc/casscf.md)给出三种后端的运行方式。

积分变化时, 适配层按 X4 面板已有的源行和四行分组遍历双激发, 由两端占据位串确定积分下标和符号,
直接覆盖面板权重。每个权重无需另存积分下标。α 和 β 共用面板且电子数与占据块相同时,
只计算一次并复制到另一侧。固定积分下的后续 Hv 直接使用这些权重。

在具有 AVX-512F/DQ/VL、AVX2 和 FMA 的 CPU 上, 从仓库的 `dgemm/` 目录构建。
依赖独立前缀内的 OpenBLAS 或 LAPACKE 时, 在配置命令中添加 `-DBINSIM_DEPS=/path/to/prefix`。

```bash
cmake -S third_party/pyscf -B third_party/pyscf/build-casscf \
    -DPYSCF_ENABLE_BINSIM=ON -DPYSCF_ENABLE_AVX512=ON \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-march=native" -DCMAKE_CXX_FLAGS="-march=native"
cmake --build third_party/pyscf/build-casscf --target binsim_casscf --parallel
python scripts/casscf.py --backend binsim --molecule n2 --basis sto-3g --symmetry D2h --ncas 6 --nelecas 6
```

其他构建目录用 `--library` 指定 `libbinsim_casscf.so`。脚本默认单线程, 多线程或从 Python 导入时,
在启动前设置 `OMP_NUM_THREADS`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`、`OMP_DYNAMIC=FALSE`
和 `OPENBLAS_NUM_THREADS=1`, 遵守 [DGEMM 线程绑定要求](../../README.md)。

每个求解器持有一个 Hv 计划, 并发计算使用独立求解器。脚本输出三个计数。

- `plan_builds` 统计建表次数。活性轨道数、两种自旋电子数、有序轨道标签、目标扇区或线程数变化时重建。
  首次构建预留对称性允许的连接, 包括当次积分为零的连接。
- `integral_updates` 统计系数刷新次数。逐元素比较 PySCF 吸收一电子项后的积分与上次快照,
  变化时只刷新对角场、X2 权重与旁观场、X4 面板、mixed 权重和第二插槽的权重副本。保留位串、连接、调度和工作区。
- `hv_calls` 统计成功执行的矩阵向量乘积次数。核心能量由 PySCF 单独处理。

## 单根并行 Davidson

[`davidson.py`](davidson.py) 从 PySCF 2.12.1 的 `lib.linalg_helper.davidson1` 提取实数单根流程。
[`davidson.c`](lib/mcscf/davidson.c) 用 OpenMP 执行向量运算, 只依赖 OpenMP 运行时。
构建 `binsim_casscf` 时同时生成 `libpyscf_davidson.so`。使用 `--library` 时将两个库放在同一目录。
`scripts.casscf.with_binsim(mc)` 在 C1 和点群压缩路径上自动启用新求解器。使用旧版单库时会提示并沿用安装的 PySCF。
直接构造 `BinSimFCI` 或 `BinSimSymmetryFCI` 只会替换 Hv。也可单独给标准 PySCF 添加并行 Davidson。

```python
from third_party.pyscf.davidson import with_parallel_davidson

mc = mcscf.CASSCF(mf, ncas, nelecas)
with_parallel_davidson(mc.fcisolver)
mc.fcisolver.davidson_only = True
mc.fcisolver.pspace_size = 0
mc.kernel()
```

并行 Davidson 默认使用 `davidson_storage="incore"`、`max_cycle=9999`、`max_space=20`、
`conv_tol_residual=1e-7`、`conv_tol=1e-10`、`lindep=1e-18`。C1、点群压缩和直接调用
`eig` 共用以上默认值。首次接入时替换 PySCF 的 CASCI/CASSCF 初始化默认值。
需要指定其他值时, 可在接入后设置 `mc.fcisolver` 的属性。外层 CASSCF 的 `mc.conv_tol` 独立设置。

使用 `with_binsim` 时, C1 的 FCI 入口也复用 PySCF 的 `kernel_ms1`, 跳过 Hv 不使用的单串连接表。
单根初猜直接取对角元最小值, 两种自旋电子数相同时并行扫描下三角。保持原来的首尾扰动。
并列最小值取行优先顺序的首个允许位置, 可能与 NumPy `argpartition` 的选择不同。
每次求解重新生成对角元和子空间。常规迭代调用一次给定的 Hv, 计算投影矩阵的新列并用 SciPy 对角化。
按 512 个连续 CI 系数分块组合 Ritz 向量及其像, 同时计算残差、带能级移位的对角预条件和投影系数。
扣除投影后若范数平方低于原先的一半, 再正交化一次。重启时保留同一组系数组合出的
`x` 和 `Hx`, 使用同一范数缩放两者。释放旧基后, 修正向量只对保留的 `x` 正交化。
下一步直接扩展到二维, 不重复调用 Hv。若 `max_space=1` 则计算初猜残差后返回,
不能扩展子空间。触发 `follow_state` 回退时恢复上一根, 下一轮重新执行 Hv。
每个线程至少分到约 4096 个系数时才增加线程,
线程数上限取 `fcisolver.threads` 或 PySCF 的 OpenMP 线程数。

并行 Davidson 仅在单个连续实数 FP64 初猜、标准对角预条件和足够内存下启用。多根、磁盘子空间、自定义预条件和
`pick` 等选项交给原生求解器。轨道优化和宏迭代仍由 PySCF 控制。

Davidson 的 `verbose=5` 日志逐步输出 Hv、投影与小矩阵对角化、Ritz 与预条件、正交化与重启和总耗时。
`fcisolver.kernel(..., callback=callback)` 的回调每步触发一次, 包括收敛步。回调映射提供
`icyc`、`space`、`_incore`、`e`、`de`、`dx_norm`、`conv`、`restarted`、`x0` 及 `timings`。
`restarted` 标记本步发生了正常重启。回调接收只读映射, `x0` 是当前 Ritz 向量的只读临时视图,
只供当次回调读取。普通中间步按需生成 `x0`, 仅访问标量和计时字段时不写回完整向量。
使用新版重启内核需要重新构建 `pyscf_davidson`。
`timings` 的 `hv_s`、`project_s`、`ritz_s`、`orth_s`、`wall_s` 均以秒计。

## CASSCF 密度矩阵、自旋和微迭代

`libpyscf_davidson.so` 也提供密度矩阵、自旋和轨道优化的 OpenMP 内核。所有大向量运算使用 FP64。
新建构建目录时, `PYSCF_ENABLE_AVX512` 默认跟随 `PYSCF_ENABLE_BINSIM`。
开启后 C 编译器以 `-mavx512f -mfma` 构建, 部署机器须支持这些指令。
独立构建通用版时关闭这两个选项, 并避免在 `CMAKE_C_FLAGS` 中打开 AVX-512。
指令路径由编译时的 `__AVX512F__` 选择。只需 PySCF 自身的 Hv 时可单独构建 `pyscf_davidson`。

- [`density.py`](density.py) 和 [`rdm.c`](lib/mcscf/rdm.c) 实现自旋求和的 `make_rdm12`。
  在 C1 中, 总电子数不超过轨道数时湮灭电子对, 超过时产生电子对并从空穴矩阵恢复电子矩阵。
  固定一个中间占据串后, 只打包允许的轨道对。AVX-512 内核按 8×24 和 8×8 分块累加 Gram 矩阵的下三角,
  同自旋利用反对称性恢复另一顺序。线程私有的轨道对累加器仅保留下三角, Gram 工作区以 8 行为一组
  存到对角块为止, 归并时再恢复完整的对称输出。按 `fcisolver.max_memory` 扣除当前 RSS 后的预算限制
  线程私有工作区, 至少使用一个线程。显式 `link_index`、电子或空穴总数小于 2 等情况回退到 PySCF。
  压缩点群路径由 [`packed_density.py`](packed_density.py) 和
  [`packed_density.c`](lib/mcscf/packed_density.c) 按轨道对的不可约表示划分任务,
  跨 CI 块并行填充 96 行的中间态面板, 复用三角 Gram 内核。直接写入最终 2-RDM 布局,
  从粒子数算符的收缩恢复 1-RDM。单独请求 1-RDM 时只处理全对称的轨道对。
  新工作区使用 `pyscf_pair_gram_tri` 接口, 需要重新构建 `pyscf_davidson`。旧库缺少该符号时
  C1 密度矩阵回退到已安装的 PySCF, 避免向旧内核传入过小的缓冲区。
- [`spin.py`](spin.py) 和 [`spin.c`](lib/mcscf/spin.c) 用一次自旋翻转的范数计算 C1 的
  `spin_square`。根据自旋投影选择升降算符, 分块归约并保留 CI 归一化因子。压缩点群按扇区遍历,
  用 64 位行偏移和扇区内的 β 地址访问原 CI, 无需完整矩形波函数。
- [`response.py`](response.py) 从 PySCF 的 `mc1step.CASSCF` 提取 `update_casdm` 和
  `solve_approx_ci`。通过 [`response.c`](lib/mcscf/response.c) 和 Davidson 投影内核处理
  1 到 7 维实数单根 CI 响应的残差、投影、线性组合和信赖域检查。小型广义本征问题沿用
  `lib.safe_eigh`。自定义响应方法和其他求解路径继续使用上游实现。
- [`mc1step.py`](mc1step.py) 提取标准一步法 CASSCF 迭代循环。CI 响应中 `ecore=0` 时,
  梯度和第一条残差共用存储。其他情况按各自的能量偏移计算。内核在写入梯度时累加范数平方,
  信赖域检查和外层微迭代在本步内复用同一个范数。未提供范数的求解器仍走原有计算。
  对称性标记、初始化和最终结果处理由已安装的 PySCF 完成。

标准单根一步法根据 `uniq_var_indices` 判断是否存在独立轨道旋转, 包括冻结轨道和点群限制。
若没有旋转变量且初始 CI 已收敛, 直接进入收尾, 跳过轨道迭代、CI 响应、重复积分变换和第二次 CASCI。
此时宏迭代和微迭代均为零, 不触发对应的回调。轨道规范化和检查点共用一次 `make_rdm1`,
两者都关闭时不求密度矩阵。C1 的单体密度矩阵通过单电子湮灭或产生振幅的 Gram 矩阵计算,
压缩点群路径使用相应的串连接表。存在轨道旋转时也要求最后一次 CASCI 收敛。
内部旋转、自然轨道、溶剂耦合和自定义驱动不启用上述跳过逻辑。

`with_binsim(mc)` 会自动接入这些模块。单独使用 PySCF 的 Hv 时, 在上节
`with_parallel_davidson(mc.fcisolver)` 之后调用以下函数接入微迭代。

```python
from third_party.pyscf.response import with_parallel_response

with_parallel_response(mc)
```

密度矩阵和自旋在求解器内缓存与活性空间、电子数和对称性相关的单串索引表。
每次调用重新读取当前 CI 系数。没有跨轨道步缓存 CI 向量、残差或密度矩阵。

## 一步法轨道优化

新内核随 `pyscf_davidson` 构建。使用 `with_binsim` 或手动挂接上述两个并行模块时,
应在自定义轨道方法之前接入标准受限 CASSCF 对象。适配器检测到已有自定义轨道和响应方法时保留原方法。
所有线程在一个进程内工作, 建议限制外部 BLAS 为单线程。

- [`orbital.py`](orbital.py) 从 PySCF 2.14.0 的 `mcscf/mc1step.py` 提取
  `gen_g_hop` 和 `rotate_orb_cc`。微步结束后, 只向紧接着的关键帧传递新密度和
  `p1aa`、`paa1`, 更新梯度后立即释放。增广 Hessian 保持本轮开始时的密度。
  轨道 Davidson 取到最后一个允许的结果后停止, 避免多算一次 Hessian 作用和 JK。
- [`orbital_ao2mo.c`](lib/mcscf/orbital_ao2mo.c) 将实数 s4/s8 内存变换合并到一个 OpenMP 线程组。
  MO 系数的两个布局各准备一次。半变换仅保留至少一个指标属于芯层或活性空间的唯一轨道对。
  活性对的变换结果在 `ppaa` 和 `papa` 之间复用, `j_pc` 和 `k_pc` 直接收缩对角元。
- [`orbital_response.c`](lib/mcscf/orbital_response.c) 按 MO 对分块构造梯度和 Hessian 中间量。
  对上述变换生成的 `ppaa`, 同时利用 MO 对和活性对各自的置换对称性。微步在外层分配轨道,
  线程内做小矩阵乘。关键帧先收缩三个活性指标, 再旋转剩余的 MO 指标。
  Hessian 作用按输出行分配, 每次只打包旋转矩阵的活性切片。
- [`orbital_jk.c`](lib/mcscf/orbital_jk.c) 用 RHF 缓存的 s8 积分收缩一或两份实对称密度。
  按积分数量切分连续的 AO 对行, 按输出块平行归并私有 J 和 K。工作区只在轨道迭代中复用,
  下一轮积分变换前释放。其他积分表示、自定义 JK、非 Hermitian 密度或范围分离交给原生方法。

## 内存和临时文件

在 `with_binsim(mc)` 或 `with_parallel_davidson(f)` 之后设置 `f.davidson_storage`,
其中 `f = mc.fcisolver`。该属性控制 Davidson 子空间和并行 CI 微步响应的存储。下表为 Davidson 行为。

| 设置 | 行为 |
|---|---|
| `"incore"` (默认) | 单根并行路径在预算不足时告警并缩小子空间, 至少保留两维。无法保证内存求解时在创建 Davidson 临时文件前抛出 `MemoryError`。 |
| `"auto"` | 同样按预算缩小子空间, 仍放不下时回退原生 PySCF HDF5。 |
| `"outcore"` | 显式使用原生 PySCF 的磁盘子空间, 保留请求的子空间大小和 Hv 接口。 |

单根预算沿用 PySCF 的严格不等式, 可用字节数须大于 `(2 * m + 3) * 单向量字节数`。
`m` 的上限为 `min(max_space, max_cycle)`。缩小子空间会改变重启次数和收敛轨迹。
CASCI 传入的剩余预算为 `max(400, mc.max_memory - 当前 RSS)` MB, 直接调用 FCI 而未指定
`max_memory` 时使用 `f.max_memory - 当前 RSS`。单位为十进制 MB, 建议一起设置这两个上限。
预算在首次 Hv 前确定, 不保证覆盖尚未创建的 Hv 计划、其他库工作区和调用者持有的数组。
磁盘求解仍需要内存保存对角元和运算临时向量。

CI 响应保留原来的维数 `m = min(ci_response_space, ci.size)`。扣除当前 RSS 后,
内存路径最多额外需要 `max(2, m + int(ecore != 0))` 个向量。
`incore` 放不下时报错, `auto` 放不下时和 `outcore` 一样把旧方向写入磁盘 HDF5,
按块投影和组合。磁盘路径为输入以外的常驻向量和最多 8 MiB 的读取缓冲预留预算,
不够时在创建临时文件前报错。预算取 `mc.max_memory` 与 `f.max_memory` 的较小值,
不包含 HDF5 库的额外管理开销。

AO 到 MO 的积分变换单独检查预算。标准一步法中, `mol.incore_anyway` 强制使用内存
(包括 `fcidump.to_scf`), 否则需已有 AO 积分且预计占用加当前 RSS 小于 `0.9 * mc.max_memory`。
并行内核还检查临时工作区。布局或预算不满足要求时, 由 PySCF 选择原生内存或磁盘变换。PySCF 2.12.1 和 2.14.0 的磁盘积分变换有 3000 MB 工作预算下限。

**临时文件和检查点只允许使用磁盘。** 启动 Python 前将 `TMPDIR` 和 `PYSCF_TMPDIR` 设到同一磁盘目录,
SCF 对象在构造时就可能创建临时检查点。适配器不会改写进程级配置。导入压缩 CI 入口时先检查
PySCF 临时目录, 标准 CASSCF 入口和写入前再检查。外部代码在接入适配器之前已经执行的 SCF
不受保护。PySCF 2.12.1 还需核对导入时绑定的 HDF5 临时目录。

[`storage.py`](storage.py) 通过 Linux `/proc/self/mountinfo` 和路径的设备号识别文件系统,
包括指向其他挂载点的软链接。拒绝 `/dev/shm`、tmpfs、ramfs、无法确认的文件系统和 HDF5
内存驱动。仅允许列出的本地或集群磁盘文件系统和默认、`sec2`、`stdio` 驱动。实际落盘路径可用
`verbose=4` 核对。OpenMP 线程共享进程地址空间, 线程私有缓冲区仍计入 RSS。

常规重启复用最后一条自有基向量存放 Ritz 向量, 与 Hv 输出重叠时另行分配。CI 响应按实对称性
投影当前 `Hx`, 每步释放其存储。微迭代回调结束后释放 `gci`, 宏迭代仍可读取标量 `norm_gci`。
迭代中读取波函数用回调内的 `fcivec`, 旧 CASCI 解被替换后 `f.ci` 可暂时为 `None`。
调用者保存的回调数组、初猜和最终解由调用者管理。连续计算复用 Hv 计划和索引。
完成一组计算后可调用 `f.release_workspace()` 释放这些可重建缓存, 保留解和统计, 下次使用时重建。
