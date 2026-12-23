// =============================================================================
// hvec 收缩内核: 纯块收缩 + rank 分派 + block 派分驱动 (扁平直读版).
// 依赖: common.hpp (数据结构/视图/handle).
// =============================================================================

#pragma once

#include "common.hpp"

// =============================================================================
// hvec 收缩内核 (扁平直读版): 纯块收缩 + rank 分派 + block 派分驱动 + 源块索引.
//
// 数学原语与轻量数据结构 (BlockStrings_OTF /
// BlockContractBuffers_OTF / Flat*View) 来自 common.hpp.
// =============================================================================

// =============================================================================
// 扁平直读纯块收缩 (contract_block_impl 的扁平版; 算法一致, 数据访问改为下标).
// =============================================================================
// Direct/Alpha/Beta use positions only on verified source-aligned axes.
enum class HvecAxisMode
{
	Direct,
	Alpha,
	Beta,
	Both
};

// C++20 structural value: one template argument carries all compile-time choices.
struct HvecIndexMode
{
	HvecAxisMode axes;
};

consteval HvecIndexMode make_hvec_index_mode(HvecAxisMode axes)
{
	return { axes };
}

template <HvecIndexMode IndexMode, int Rank, typename Ti, typename Tv>
static BINSIM_FORCE_INLINE void contract_target_flat_impl(int64 src_num_b,
														  const Tv* v_block,
														  const BlockStrings_OTF<Ti>& dst,
														  Tv* w_block,
														  int64 gi_begin,
														  int64 gi_end,
														  const FlatGroupsView<Ti, Tv>& gv,
														  const ankerl::unordered_dense::map<Ti, int>& a_idx,
														  const ankerl::unordered_dense::map<Ti, int>& b_idx,
														  BlockContractBuffers_OTF<Tv, true>& buf)
{
	constexpr bool UseAIdx	  = IndexMode.axes == HvecAxisMode::Alpha || IndexMode.axes == HvecAxisMode::Both;
	constexpr bool UseBetaIdx = IndexMode.axes == HvecAxisMode::Beta || IndexMode.axes == HvecAxisMode::Both;
	constexpr int MAX_RANK	  = (Rank == 0) ? H_MAX_RANK : Rank;
	constexpr int TILE_G	  = (Rank == 1) ? H_TILE_G_R1 : (Rank == 2 ? H_TILE_G_R2 : H_TILE_G_R3);
	constexpr int TILE_B	  = H_TILE_B_RANK<Rank, Tv>;
	const int64 num_a = dst.num_a, num_b = dst.num_b;

	// b 轴 tile 串行扫描 (与 GPU TILE_B 同构): 典型情形 tile_b == num_b (单 tile).
	for (int64 b_tile_start = 0; b_tile_start < num_b; b_tile_start += TILE_B)
	{
		const int64 tile_b	   = std::min<int64>(TILE_B, num_b - b_tile_start);
		const int stride	   = (int)tile_b;
		const int batch_stride = stride * MAX_RANK;

		for (int64 batch_start = gi_begin; batch_start < gi_end; batch_start += TILE_G)
		{
			const int64 cur_batch = std::min<int64>(TILE_G, gi_end - batch_start);

#pragma omp for schedule(dynamic)
			for (int g = 0; g < cur_batch; ++g)
			{
				const int64 gi	 = batch_start + g;
				const Ti ax		 = gv.axs[gi];
				const Ti bx		 = gv.bxs[gi];
				const int rank	 = (int)gv.ranks[gi];
				const int num_za = (int)gv.num_zas[gi];
				const int num_zb = (int)gv.num_zbs[gi];
				const Ti* azs	 = gv.azs + gv.az_off[gi];
				const Ti* bzs	 = gv.bzs + gv.bz_off[gi];
				const Tv* wa	 = gv.wa + gv.wa_off[gi];
				const Tv* wb	 = gv.wb + gv.wb_off[gi];

				Tv* fb = buf.Fb.data() + g * batch_stride;
				if constexpr (UseBetaIdx)
				{
					int* src_b_idx = buf.src_b_idxs.data() + g * tile_b;
					int* dst_b_idx = buf.dst_b_idxs.data() + g * tile_b;
					int n_valid	   = 0;
					for (int b = 0; b < tile_b; ++b)
					{
						const Ti dst_str = dst.bstrs[b_tile_start + b];
						const Ti src_str = dst_str ^ bx;
						auto it			 = b_idx.find(src_str);
						if (it == b_idx.end())
							continue;
						const int sib	   = it->second;
						src_b_idx[n_valid] = sib;
						dst_b_idx[n_valid] = b_tile_start + b;
						precompute_phase<Rank, Ti, Tv>(src_str, bzs, num_zb, wb, fb + n_valid, stride, rank);
						++n_valid;
					}
					buf.valid_b[g] = n_valid;
				}
				else
				{
					for (int b = 0; b < tile_b; ++b)
						precompute_phase<Rank, Ti, Tv>(dst.bstrs[b_tile_start + b],
													   bzs,
													   num_zb,
													   wb,
													   fb + b,
													   stride,
													   rank);
				}
			}

			// 每个线程一块, 跨 a 复用; precompute_phase 会写满 rank 个槽, 不需要清零.
			Tv Fa[MAX_RANK];
#pragma omp for schedule(dynamic)
			for (int a = 0; a < num_a; ++a)
			{
				const Ti dst_str_a = dst.astrs[a];
				Tv* w_row		   = w_block + a * dst.num_b;
				for (int g = 0; g < cur_batch; ++g)
				{
					const int64 gi	 = batch_start + g;
					const Ti ax		 = gv.axs[gi];
					const Ti bx		 = gv.bxs[gi];
					const int rank	 = (int)gv.ranks[gi];
					const int num_za = (int)gv.num_zas[gi];
					const int num_zb = (int)gv.num_zbs[gi];
					const Ti* azs	 = gv.azs + gv.az_off[gi];
					const Ti* bzs	 = gv.bzs + gv.bz_off[gi];
					const Tv* wa	 = gv.wa + gv.wa_off[gi];
					const Tv* wb	 = gv.wb + gv.wb_off[gi];

					int n_valid = 0;
					if constexpr (UseBetaIdx)
					{
						n_valid = buf.valid_b[g];
						if (n_valid == 0)
							continue;
					}

					Ti str_a;
					int src_a;
					if constexpr (UseAIdx)
					{
						const Ti src_str_a = dst_str_a ^ ax;
						auto it			   = a_idx.find(src_str_a);
						if (it == a_idx.end())
							continue;
						src_a = it->second;
						str_a = src_str_a;
					}
					else
					{
						src_a = a;
						str_a = dst_str_a;
					}

					precompute_phase<Rank, Ti, Tv>(str_a, azs, num_za, wa, Fa, 1, rank);
					const Tv* fb	= buf.Fb.data() + g * batch_stride;
					const Tv* v_row = v_block + int64(src_a) * src_num_b;

					if constexpr (UseBetaIdx)
					{
						const int* src_b_idx = buf.src_b_idxs.data() + g * tile_b;
						const int* dst_b_idx = buf.dst_b_idxs.data() + g * tile_b;
#pragma omp simd
						for (int jb = 0; jb < n_valid; ++jb)
						{
							const Tv vt = compute_coeff<Rank, Tv>(jb, Fa, fb, stride, rank);
							hvec_update<Tv>(v_row + src_b_idx[jb], w_row + dst_b_idx[jb], vt);
						}
					}
					else
					{
#pragma omp simd
						for (int b = 0; b < tile_b; ++b)
						{
							const int db = b_tile_start + b;
							const Tv vt	 = compute_coeff<Rank, Tv>(b, Fa, fb, stride, rank);
							hvec_update<Tv>(v_row + db, w_row + db, vt);
						}
					}
				}
			}
		}
	}
}

// Rank=0 means generic rank, not a zero-rank group. No rank truncation.
template <HvecIndexMode IndexMode, typename Ti, typename Tv>
static BINSIM_FORCE_INLINE void dispatch_target_rank(int rank,
													 int64 src_num_b,
													 const Tv* v,
													 const BlockStrings_OTF<Ti>& target,
													 Tv* w,
													 int64 gi,
													 int64 gj,
													 const FlatGroupsView<Ti, Tv>& groups,
													 const ankerl::unordered_dense::map<Ti, int>& a_idx,
													 const ankerl::unordered_dense::map<Ti, int>& b_idx,
													 BlockContractBuffers_OTF<Tv, true>& buf)
{
	if (rank == 1)
		contract_target_flat_impl<IndexMode, 1>(src_num_b, v, target, w, gi, gj, groups, a_idx, b_idx, buf);
	else if (rank == 2)
		contract_target_flat_impl<IndexMode, 2>(src_num_b, v, target, w, gi, gj, groups, a_idx, b_idx, buf);
	else if (rank > 0)
		contract_target_flat_impl<IndexMode, 0>(src_num_b, v, target, w, gi, gj, groups, a_idx, b_idx, buf);
}

// ---- 扁平版 rank 分派 ----
template <typename Ti, typename Tv>
static BINSIM_FORCE_INLINE void dispatch_block_subgroup_flat(const BlockStrings_OTF<Ti>& src,
															 const Tv* v_block,
															 const BlockStrings_OTF<Ti>& dst,
															 Tv* w_block,
															 int64 gi_begin,
															 int64 gi_end,
															 const FlatGroupsView<Ti, Tv>& gv,
															 const ankerl::unordered_dense::map<Ti, int>& a_idx,
															 const ankerl::unordered_dense::map<Ti, int>& b_idx,
															 BlockContractBuffers_OTF<Tv, true>& buf)
{
	constexpr auto DirectMode = make_hvec_index_mode(HvecAxisMode::Direct);
	constexpr auto AlphaMode  = make_hvec_index_mode(HvecAxisMode::Alpha);
	constexpr auto BetaMode	  = make_hvec_index_mode(HvecAxisMode::Beta);
	constexpr auto BothMode	  = make_hvec_index_mode(HvecAxisMode::Both);

	int64 gi = gi_begin;
	while (gi < gi_end)
	{
		const uint8 kind = gv.types[gi];
		const int rank	 = (int)gv.ranks[gi];
		int64 gj		 = gi;
		while (gj < gi_end && gv.types[gj] == kind && gv.ranks[gj] == rank)
			++gj;

		switch (kind)
		{
			case 0:
				dispatch_target_rank<DirectMode>(rank, src.num_b, v_block, dst, w_block, gi, gj, gv, a_idx, b_idx, buf);
				break;
			case 1:
				dispatch_target_rank<AlphaMode>(rank, src.num_b, v_block, dst, w_block, gi, gj, gv, a_idx, b_idx, buf);
				break;
			case 2:
				dispatch_target_rank<BetaMode>(rank, src.num_b, v_block, dst, w_block, gi, gj, gv, a_idx, b_idx, buf);
				break;
			case 3:
				dispatch_target_rank<BothMode>(rank, src.num_b, v_block, dst, w_block, gi, gj, gv, a_idx, b_idx, buf);
				break;
		}
		gi = gj;
	}
}

// ---- 扁平版 block 派分驱动 (hvec_blocks_apply_impl 的扁平版) ----
template <typename Ti, typename Tv, class Source, class Destination>
static inline void hvec_blocks_apply(const FlattenNetHandle<Ti, Tv>& net, Source source, Destination destination)
{
	const FlatBasisView<Ti>& basis		  = net.basis;
	const FlatSubGroupsView<Ti, Tv>& subs = net.subs;
	const FlatGroupsView<Ti, Tv>& groups  = net.groups;

	for (int64 i = 0; i < basis.num_blocks; ++i)
		std::fill_n(destination(size_t(i)), size_t(basis.num_a[i]) * size_t(basis.num_b[i]), Tv{});

	// str -> 块内下标: handle 惰性构建的 ankerl 对图 (首个调用构建一次, 跨调用共享).
	net.build_idx_dicts();

	// 并行区外按各 rank 分支的最大 tile 容量分配, 跨 block/batch/tile 复用.
	auto& buf = net.workspace.hvec;
	buf.ensure_hvec(basis.max_b_count);

#pragma omp parallel
	{
		for (int64 di = 0; di < basis.num_blocks; ++di)
		{
			const BlockStrings_OTF<Ti> dst{ basis.astrs[di], basis.num_a[di], basis.bstrs[di], basis.num_b[di] };
			Tv* w_block = destination(size_t(di));

			for (int64 si = 0; si < subs.num_subgroups; ++si)
			{
				const int64 sblk =
					find_block(basis.block_map, basis.asyms[di] ^ subs.asyms[si], basis.bsyms[di] ^ subs.bsyms[si]);
				if (sblk == -1)
					continue;

				const BlockStrings_OTF<Ti> src{ basis.astrs[sblk],
												basis.num_a[sblk],
												basis.bstrs[sblk],
												basis.num_b[sblk] };
				dispatch_block_subgroup_flat(src,
											 source(size_t(sblk)),
											 dst,
											 w_block,
											 subs.group_start[si],
											 subs.group_start[si + 1],
											 groups,
											 net.indices->a_idx,
											 net.indices->b_idx,
											 buf);
			}
		}
	}
}
