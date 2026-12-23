// =============================================================================
// hvec 共用层: 轻量数据结构 / 扁平视图 / 内核句柄.
// 数学原语在 math_flat.hpp.
// =============================================================================

#pragma once

#include "math_flat.hpp"
#include "block_index.hpp"

#include <algorithm>
#include <ankerl/unordered_dense.h>
#include <cmath>
#include <memory>
#include <omp.h>
#include <utility>
#include <vector>

// =============================================================================
// 轻量数据结构 (扁平内核使用): BlockStrings_OTF / BlockContractBuffers_OTF.
// =============================================================================
template <typename Ti>
struct BlockStrings_OTF
{
	const Ti* astrs = nullptr;
	int64 num_a		= 0;
	const Ti* bstrs = nullptr;
	int64 num_b		= 0;
};

// ---- 内核工作缓冲区 ----
template <typename Tv, bool UseBetaIdx>
struct BlockContractBuffers_OTF
{
	std::vector<Tv> Fb; // β 侧相位向量缓冲
	std::vector<int> src_b_idxs;
	std::vector<int> dst_b_idxs;
	std::vector<int> valid_b;
	std::vector<Tv> diag_fb, diag_fa;
	int64 max_b_count = 0;

	size_t bytes() const
	{
		return sizeof(Tv) * (Fb.capacity() + diag_fb.capacity() + diag_fa.capacity())
			 + sizeof(int) * (src_b_idxs.capacity() + dst_b_idxs.capacity() + valid_b.capacity());
	}

	// hvec reuses one beta tile across batches. Allocate before the parallel region.
	void ensure_hvec(int64 max_b_count_)
	{
		max_b_count			  = max_b_count_;
		const int64 b1		  = std::min<int64>(max_b_count, H_TILE_B_RANK<1, Tv>);
		const int64 b2		  = std::min<int64>(max_b_count, H_TILE_B_RANK<2, Tv>);
		const int64 b0		  = std::min<int64>(max_b_count, H_TILE_B_RANK<0, Tv>);
		const int64 fb_count  = std::max({ H_TILE_G_R1 * b1, H_TILE_G_R2 * b2 * 2, H_TILE_G_R3 * b0 * H_MAX_RANK });
		const int64 idx_count = std::max({ H_TILE_G_R1 * b1, H_TILE_G_R2 * b2, H_TILE_G_R3 * b0 });
		const int64 nbatch	  = std::max({ H_TILE_G_R1, H_TILE_G_R2, H_TILE_G_R3 });
		// Explicit reserve avoids resize's geometric growth past the tile budget.
		// Keep the high-water allocation for subsequent, possibly smaller blocks.
		const auto grow = [](auto& values, int64 count)
		{
			if (values.size() < (size_t)count)
			{
				values.reserve((size_t)count);
				values.resize((size_t)count);
			}
		};
		grow(Fb, fb_count);
		if constexpr (UseBetaIdx)
		{
			grow(src_b_idxs, idx_count);
			grow(dst_b_idxs, idx_count);
			grow(valid_b, nbatch);
		}
	}

	// Untiled kernels still need phases and indices for the full beta axis.
	void ensure(int64 max_b_count_)
	{
		max_b_count		   = max_b_count_;
		const int64 nbatch = H_TILE_G_R1; // 最大 g 轴 tile (256)
		if ((int64)Fb.size() < nbatch * max_b_count)
			Fb.resize((size_t)nbatch * max_b_count);
		if constexpr (UseBetaIdx)
		{
			if ((int64)src_b_idxs.size() < nbatch * max_b_count)
			{
				src_b_idxs.resize((size_t)nbatch * max_b_count);
				dst_b_idxs.resize((size_t)nbatch * max_b_count);
			}
			if ((int64)valid_b.size() < nbatch)
				valid_b.resize((size_t)nbatch);
		}
	}
};

// Scratch belongs to one synchronous execution handle, never to process threads.
// Workers borrow distinct entries. Capacity changes occur before parallel regions.
template <typename Tv>
struct NativeWorkspace
{
	BlockContractBuffers_OTF<Tv, true> hvec;
	std::vector<BlockContractBuffers_OTF<Tv, true>> workers;

	void ensure_workers()
	{
		const size_t n = static_cast<size_t>(omp_get_max_threads());
		if (workers.size() < n)
			workers.resize(n);
	}

	size_t bytes() const
	{
		size_t n = hvec.bytes() + workers.capacity() * sizeof(BlockContractBuffers_OTF<Tv, true>);
		for (const auto& w : workers)
			n += w.bytes();
		return n;
	}

	void trim()
	{
		hvec = {};
		std::vector<BlockContractBuffers_OTF<Tv, true>>().swap(workers);
	}
};

// =============================================================================
// 扁平直读数据结构: 内核直接按下标访问, 不重建 std::vector<SVDGroup_OTF> /
// BlockDesc / BlockSubGroup_OTF.
// =============================================================================
template <typename Ti>
struct FlatBasisView
{
	int num_blocks			  = 0;
	const BlockLabel* asyms	  = nullptr;
	const BlockLabel* bsyms	  = nullptr;
	const int64* num_a		  = nullptr;
	const int64* num_b		  = nullptr;
	const Ti* const* astrs	  = nullptr;
	const Ti* const* bstrs	  = nullptr;
	const int64* offsets	  = nullptr;
	int a_num_irreps		  = 0;
	int b_num_irreps		  = 0;
	const BlockMap* block_map = nullptr;
	int64 dim				  = 0;
	int max_b_count			  = 0;
	void* workspace			  = nullptr;
};

template <typename Tv, typename Ti>
NativeWorkspace<Tv>& execution_workspace(const FlatBasisView<Ti>& basis)
{
	return *static_cast<NativeWorkspace<Tv>*>(basis.workspace);
}

// Evolution receives the same sparse, sorted block axes as hvec. The legacy
// dense maps may be empty; query the routed source block without a 2^n table.
template <typename Ti>
static BINSIM_FORCE_INLINE int block_string_index(const Ti* strings, int64 n, Ti key)
{
	const Ti* it = std::lower_bound(strings, strings + n, key);
	return it != strings + n && *it == key ? static_cast<int>(it - strings) : -1;
}

template <typename Ti, typename Tv>
struct FlatGroupsView
{
	int64 num_groups		= 0;
	const Ti* axs			= nullptr;
	const Ti* bxs			= nullptr;
	const BlockLabel* asyms = nullptr;
	const BlockLabel* bsyms = nullptr;
	const uint8_t* types	= nullptr;
	const int64* orig_idx	= nullptr;
	const int* ranks		= nullptr;
	const int* num_zas		= nullptr;
	const int* num_zbs		= nullptr;
	const int64* az_off		= nullptr;
	const int64* bz_off		= nullptr;
	const int64* wa_off		= nullptr;
	const int64* wb_off		= nullptr;
	const Ti* azs			= nullptr;
	const Ti* bzs			= nullptr;
	const Tv* wa			= nullptr;
	const Tv* wb			= nullptr;
};

template <typename Ti, typename Tv>
struct FlatSubGroupsView
{
	int64 num_subgroups		 = 0;
	const BlockLabel* asyms	 = nullptr;
	const BlockLabel* bsyms	 = nullptr;
	const int64* group_start = nullptr;
};

// 内核句柄: 保存指向本进程扁平数组的视图 (不拷贝数据, 仅存指针).
//
// 派生状态: a/b_idx (str -> 块内 0-based 下标, ankerl 哈希).
//   生命周期与视图一致; 惰性构建 (首个 hvec 调用时),
//   之后同一张图跨调用共享, 零重建.
// =============================================================================
template <typename Ti>
struct BasisIndices
{
	BlockMap block_map;
	ankerl::unordered_dense::map<Ti, int> a_idx, b_idx;
	bool built = false;

	size_t bytes() const
	{
		return (a_idx.values().capacity() + b_idx.values().capacity()) * sizeof(typename decltype(a_idx)::value_type)
			 + (a_idx.bucket_count() + b_idx.bucket_count()) * 8
			 + block_map.values().capacity() * sizeof(BlockMap::value_type) + block_map.bucket_count() * 8;
	}
};

template <typename Ti, typename Tv>
struct FlattenNetHandle
{
	FlatBasisView<Ti> basis;
	FlatSubGroupsView<Ti, Tv> subs;
	FlatGroupsView<Ti, Tv> groups;
	const int64* pool_group_idx = nullptr; // 全局组号(0-based) -> 扁平 group 下标
	const uint8_t* pool_types	= nullptr; // 全局组号(0-based) -> 0/1/2/3
	int64 num_pool_groups		= 0;

	// ---- str -> (块内局部下标, 块号) 哈希 (handle 持有, 惰性构建, 跨调用共享) ----
	// mutable: 内核以 const handle* 访问, 首次调用时在 omp 并行区外单点构建
	// (本库所有内核调用均为 host 单线程入口, 与 buf.ensure 的约定一致)。
	std::shared_ptr<BasisIndices<Ti>> indices = std::make_shared<BasisIndices<Ti>>();
	mutable NativeWorkspace<Tv> workspace;

	void build_idx_dicts() const
	{
		if (indices->built)
			return;
		const int64 nb = basis.num_blocks;
		indices->a_idx.clear();
		indices->b_idx.clear();
		for (int64 bi = 0; bi < nb; ++bi)
		{
			const Ti* as = basis.astrs[bi];
			const Ti* bs = basis.bstrs[bi];
			for (int64 j = 0; j < basis.num_a[bi]; ++j)
				indices->a_idx[as[j]] = (int)j;
			for (int64 j = 0; j < basis.num_b[bi]; ++j)
				indices->b_idx[bs[j]] = (int)j;
		}
		indices->built = true;
	}
};
