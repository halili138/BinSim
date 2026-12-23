#pragma once
#include "svd1/compiler.hpp"
#include "types.hpp"
#include "svd1/hvec.hpp"
#include "space.hpp"

// 组内一次 SVD 的 hvec 内核 (来自 v1.10): 接收 Space 与 compiler.hpp 的结果,
// 把块/轴/组填成内核内部的视图; apply() 只做收缩.
// 对象不可复制或移动, 内部指针指向自身存储.
template <class Tv, class Ti = uint64_t>
class Kernel
{
  public:
	Kernel(const Space& s, const Compiled<Tv>& c) : layout(s)
	{
		build(s, c);
	}

	Kernel(const Kernel&)			 = delete;
	Kernel& operator=(const Kernel&) = delete;

	size_t group_count() const
	{
		return size_t(net.groups.num_groups);
	}

	void apply(const Tv* src, Tv* dst) const
	{
		check_hvec_buffers(src, dst, size_t(net.basis.dim));
		hvec_blocks_apply(
			net,
			[&](size_t i) { return src + block_offset[i]; },
			[&](size_t i) { return dst + block_offset[i]; });
	}

	void apply(const BlockVector<Tv>& src, BlockVector<Tv>& dst) const
	{
		check_hvec_vectors(src, dst, layout);
		hvec_blocks_apply(
			net,
			[&](size_t i) { return src.blocks[i].data(); },
			[&](size_t i) { return dst.blocks[i].data(); });
	}

	void check(const BlockVector<Tv>& vector) const
	{
		vector.check(layout);
	}

	// Excitation sequences use original pool indices, independent of subgroup sorting.
	const FlattenNetHandle<Ti, Tv>& flat_view() const
	{
		return net;
	}

  private:
	void build(const Space& s, const Compiled<Tv>& c)
	{
		require(s.norb == c.norb && s.order == c.order && s.qubits.kind == c.options.mapping,
				"space and Hamiltonian/excitation encoding differ");
		const auto& groups = c.groups;
		require(s.blocks.size() <= size_t(INT32_MAX), "too many blocks for SVD1");
		const int nb = int(s.blocks.size());
		a_strings.resize(s.alpha.strings.size());
		for (size_t i = 0; i < a_strings.size(); ++i)
			a_strings[i] = Ti(s.alpha.strings[s.alpha.order[i] - 1]);
		b_strings.resize(s.beta.strings.size());
		for (size_t i = 0; i < b_strings.size(); ++i)
			b_strings[i] = Ti(s.beta.strings[s.beta.order[i] - 1]);

		block_astrs.resize(nb);
		block_bstrs.resize(nb);
		int max_b = 0;
		for (int i = 0; i < nb; ++i)
		{
			auto& b = s.blocks[i];
			block_asym.push_back(b.ga);
			block_bsym.push_back(b.gb);
			block_na.push_back(int64(b.na));
			block_nb.push_back(int64(b.nb));
			block_offset.push_back(int64(b.offset));
			block_astrs[i] = a_strings.data() + s.alpha.offsets[b.ai];
			block_bstrs[i] = b_strings.data() + s.beta.offsets[b.bi];
			max_b		   = std::max(max_b, int(b.nb));
		}

		// 按 (翻转标签) 排序, 同一标签偏移的组连续, 形成 subgroup.
		std::vector<size_t> order(groups.size());
		std::iota(order.begin(), order.end(), size_t(0));
		auto asym = [&](size_t i) { return s.alpha.label_masks(groups[i].ax); };
		auto bsym = [&](size_t i) { return s.beta.label_masks(groups[i].bx); };
		std::stable_sort(order.begin(),
						 order.end(),
						 [&](size_t a, size_t b)
						 { return std::make_tuple(asym(a), bsym(a), a) < std::make_tuple(asym(b), bsym(b), b); });

		int64 az_off = 0, bz_off = 0, wa_off = 0, wb_off = 0;
		pool_group.resize(groups.size());
		pool_type.resize(groups.size());
		for (size_t k = 0; k < order.size(); ++k)
		{
			auto& g = groups[order[k]];
			require(g.wa.cols > 0 && g.wa.cols <= H_MAX_RANK, "group rank exceeds kernel capacity");
			pool_group[order[k]] = int64(k);
			pool_type[order[k]]	 = uint8_t(kind(g.ax, g.bx));
			ax.push_back(Ti(g.ax));
			bx.push_back(Ti(g.bx));
			g_asym.push_back(asym(order[k]));
			g_bsym.push_back(bsym(order[k]));
			type.push_back(uint8_t(kind(g.ax, g.bx)));
			rank.push_back(int(g.wa.cols));
			nza.push_back(int(g.az.size()));
			nzb.push_back(int(g.bz.size()));
			az_off_.push_back(az_off);
			bz_off_.push_back(bz_off);
			wa_off_.push_back(wa_off);
			wb_off_.push_back(wb_off);
			orig.push_back(int64(order[k]));
			az.insert(az.end(), g.az.begin(), g.az.end());
			bz.insert(bz.end(), g.bz.begin(), g.bz.end());
			wa.insert(wa.end(), g.wa.data.begin(), g.wa.data.end());
			wb.insert(wb.end(), g.wb.data.begin(), g.wb.data.end());
			az_off += int64(g.az.size());
			bz_off += int64(g.bz.size());
			wa_off += int64(g.wa.data.size());
			wb_off += int64(g.wb.data.size());
			if (k == 0 || g_asym[k] != g_asym[k - 1] || g_bsym[k] != g_bsym[k - 1])
				sub_start.push_back(int64(k));
		}
		sub_start.push_back(int64(order.size()));
		const int nsub = int(sub_start.size()) - 1;
		sub_asym.resize(nsub);
		sub_bsym.resize(nsub);
		for (int i = 0; i < nsub; ++i)
		{
			sub_asym[i] = g_asym[sub_start[i]];
			sub_bsym[i] = g_bsym[sub_start[i]];
		}

		net.basis.num_blocks   = nb;
		net.basis.asyms		   = block_asym.data();
		net.basis.bsyms		   = block_bsym.data();
		net.basis.num_a		   = block_na.data();
		net.basis.num_b		   = block_nb.data();
		net.basis.astrs		   = block_astrs.data();
		net.basis.bstrs		   = block_bstrs.data();
		net.basis.offsets	   = block_offset.data();
		net.basis.a_num_irreps = int(s.alpha.labels.size());
		net.basis.b_num_irreps = int(s.beta.labels.size());
		net.basis.block_map	   = &net.indices->block_map;
		net.basis.dim		   = int64(s.dim);
		net.basis.max_b_count  = max_b;
		net.basis.workspace	   = &net.workspace;
		net.indices->block_map = s.block_map;

		net.subs.num_subgroups = nsub;
		net.subs.asyms		   = sub_asym.data();
		net.subs.bsyms		   = sub_bsym.data();
		net.subs.group_start   = sub_start.data();

		net.groups.num_groups = int(order.size());
		net.groups.axs		  = ax.data();
		net.groups.bxs		  = bx.data();
		net.groups.asyms	  = g_asym.data();
		net.groups.bsyms	  = g_bsym.data();
		net.groups.types	  = type.data();
		net.groups.orig_idx	  = orig.data();
		net.groups.ranks	  = rank.data();
		net.groups.num_zas	  = nza.data();
		net.groups.num_zbs	  = nzb.data();
		net.groups.az_off	  = az_off_.data();
		net.groups.bz_off	  = bz_off_.data();
		net.groups.wa_off	  = wa_off_.data();
		net.groups.wb_off	  = wb_off_.data();
		net.groups.azs		  = az.data();
		net.groups.bzs		  = bz.data();
		net.groups.wa		  = wa.data();
		net.groups.wb		  = wb.data();
		net.pool_group_idx	  = pool_group.data();
		net.pool_types		  = pool_type.data();
		net.num_pool_groups	  = int64(groups.size());
	}

	BlockLayout layout;
	std::vector<Ti> a_strings, b_strings;
	std::vector<const Ti*> block_astrs, block_bstrs;
	std::vector<BlockLabel> block_asym, block_bsym;
	std::vector<int64> block_na, block_nb, block_offset;
	std::vector<Ti> ax, bx, az, bz;
	std::vector<Tv> wa, wb;
	std::vector<BlockLabel> g_asym, g_bsym;
	std::vector<int> rank, nza, nzb;
	std::vector<int64> az_off_, bz_off_, wa_off_, wb_off_, sub_start, orig;
	std::vector<BlockLabel> sub_asym, sub_bsym;
	std::vector<uint8_t> type;
	std::vector<int64> pool_group;
	std::vector<uint8_t> pool_type;
	FlattenNetHandle<Ti, Tv> net;
};
