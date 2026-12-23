# PySCF 优化收缩与 CASSCF

源码来自 EPYC 9755 扫描留存的 PySCF 2.8.0 官方 Linux wheel，版本与 9A14 扫描一致。
各摘录文件头标明上游路径，许可证和 NOTICE 随源码保留。[PySCF v2.8.0](https://github.com/pyscf/pyscf/tree/v2.8.0)

源文件归档为 `pyscf-2.8.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`。
其 SHA-256 为 `4baa59297de8a2992e8afa5b20a12164b6128c14ccc09431d05f73e3eefdf008`。

## 波函数布局

`contract_2e(eri, fcivec, norb, nelec, link_index=None, orbsym=None, wfnsym=0)`
与 [PySCF 基线](../pyscf/README.md)共用 Python 收缩入口的布局和检查。
`eri` 为用 `absorb_h1e(..., fac=0.5)` 并入一电子项后的有效积分。

- 指定 `orbsym` 时, 输入和输出为对齐、C 连续的一维 `float64` 数组。按 α 不可约表示
  `g` 升序排列各块, β 不可约表示为 `g ^ wfnsym`, 块内 β 下标变化最快。
  [共用的扇区收缩](../pyscf/direct_spin1_symm.py)直接把输入和等长输出交给
  `FCIcontract_2e_symm1`。全零轨道标签也使用此布局。矩形输入、长度不符或非连续切片会报错。
- `orbsym=None` 时, [共用的完整空间收缩](../pyscf/direct_spin1.py)调用
  `FCIcontract_2e_spin1`, 支持矩形 CI, 输出保持输入形状。

两个 C 入口都来自本目录的 `build/libpyscf_opt_fci.so`。C 核心使用 OpenMP 和 32 位整数接口的 BLAS，
并保留上游的 256 线程上限。各对称块的元素数和连接表偏移仍受 32 位有符号整数限制，
块间 CI 偏移按 `size_t` 累加，因此压缩向量总长度可以超过 2³¹−1。

## 编译和运行

在 Linux 上，从仓库的 `dgemm/` 目录用 CMake 3.22 以上版本、支持 OpenMP 的 C 编译器和 OpenBLAS 构建并导入。

```bash
cmake -S third_party/pyscf -B third_party/pyscf/build-casscf -DCMAKE_BUILD_TYPE=Release
cmake --build third_party/pyscf/build-casscf --target pyscf_davidson --parallel
cmake -S third_party/pyscf_opt -B third_party/pyscf_opt/build \
    -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS
cmake --build third_party/pyscf_opt/build --parallel
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
    python -c 'from third_party.pyscf_opt import contract_2e'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    python scripts/casscf.py --backend pyscf_opt --molecule n2 --basis sto-3g \
        --symmetry D2h --ncas 6 --nelecas 6
```

在启动 Python 进程前用 `OMP_NUM_THREADS` 设置本地共享库的线程数。
通过 [`with_pyscf_opt`](../../scripts/casscf.py) 接入已有的受限 CASSCF 对象。

```python
from pyscf import mcscf
from scripts.casscf import with_pyscf_opt

mc = with_pyscf_opt(mcscf.CASSCF(mf, ncas, nelecas))
mc.kernel()
```

[`casscf.py`](casscf.py) 只替换收缩内核。`with_pyscf_opt` 通过
[`with_packed_ci`](../pyscf/direct_spin1_symm_packed.py) 接入并行 Davidson、密度矩阵、
CI 响应与轨道优化。默认读取 `third_party/pyscf/build-casscf/libpyscf_davidson.so`。
其他构建位置可用 `davidson_library` 或命令行 `--library` 指定。与标准 PySCF 对照时,
两边传入同一个 `libpyscf_davidson.so`。单独调用 `contract_2e` 无需此库。
点群求解器在同一扇区复用
连接表和积分分块索引, 每次读取当前积分。显式传入的 `link_index` 只对本次调用生效。
命令行的 `--symmetry C1` 关闭点群对称性, 使用无标签的矩形 CI 路径。

## 对称收缩内核

构建时加入 `-DPYSCF_OPT_PROFILE=ON` 可开启对称收缩的分段计时。每次调用在标准错误输出一条
`pyscf_opt_profile` JSON，记录 C 侧连接表过滤、缓冲清零、收集、DGEMM、散回、归约和
OpenMP 屏障等待。每段以 OpenMP 工作线程的累计耗时均值计，单位为秒。

对称收缩按实际 OpenMP 线程数选择写回方式。单线程在过滤 β 连接时按正负号预存
CI 列号和面板偏移, 每 32 个 α 行遍历所有 β 分块, 收集和散回复用同一份偏移表。
α 贡献直接累加到输出数组, 无需线程私有输出缓冲和归约。
多线程按行分工过滤 α、β 连接表, 每组不可约表示共用一份过滤结果。
两种自旋引用相同的输入行且形状相同时, β 直接读取 α 表。每个线程仍独立记录
本次 β 分块实际写入的输出行, 在首次写入时清零, 随后只归约这些行。
ERI 块较小时, β 分块从 160 列增至 320 或 480 列, 两个 DGEMM 中间面板合计最多使用
384 KiB 的空间来扩大分块。
