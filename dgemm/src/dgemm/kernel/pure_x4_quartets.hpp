#pragma once

#include "../precompute/builder.hpp"
#include <immintrin.h>

namespace svd2::windowed::x4
{
	// Each nonempty target subset gets its own straight-line updates. The
	// shared input occupies four registers alongside the sixteen accumulators.
	class QuartetCall
	{
		const PureX4Panels* table = nullptr;
		std::vector<std::array<std::span<const PurePanel>, 2>> panel_views;

		static constexpr size_t width	= quartet_columns;
		static constexpr size_t vectors = width / 8;

#if defined(__AVX512F__) && defined(__FMA__)
		template <unsigned Mask>
		BINSIM_FORCE_INLINE static void segment(const PurePanel& panel,
												const PurePanel::RowQuartet& group,
												const double* packed,
												const double*& weights,
												__m512d (&sums)[4][vectors])
		{
			// A singleton segment has only four dependent FMA chains. Split it
			// in two so alternate sources can issue while the first chain retires.
			if constexpr (std::has_single_bit(Mask))
			{
				constexpr auto lane = std::countr_zero(Mask);
				__m512d even[vectors], odd[vectors];
				for (size_t j = 0; j < vectors; ++j)
				{
					even[j] = sums[lane][j];
					odd[j]	= _mm512_setzero_pd();
				}
				size_t p	   = group.offsets[Mask - 1];
				const auto end = group.offsets[Mask];
				for (; p + 1 < end; p += 2, weights += 2)
				{
					const auto* a = packed + size_t(panel.sources[p]) * width;
					const auto* b = packed + size_t(panel.sources[p + 1]) * width;
					const auto wa = _mm512_set1_pd(weights[0]), wb = _mm512_set1_pd(weights[1]);
					for (size_t j = 0; j < vectors; ++j)
					{
						even[j] = _mm512_fmadd_pd(_mm512_loadu_pd(a + 8 * j), wa, even[j]);
						odd[j]	= _mm512_fmadd_pd(_mm512_loadu_pd(b + 8 * j), wb, odd[j]);
					}
				}
				if (p < end)
				{
					const auto* a = packed + size_t(panel.sources[p]) * width;
					const auto w  = _mm512_set1_pd(*weights++);
					for (size_t j = 0; j < vectors; ++j)
						even[j] = _mm512_fmadd_pd(_mm512_loadu_pd(a + 8 * j), w, even[j]);
				}
				for (size_t j = 0; j < vectors; ++j)
					sums[lane][j] = _mm512_add_pd(even[j], odd[j]);
				return;
			}
			for (auto p = group.offsets[Mask - 1]; p < group.offsets[Mask]; ++p, weights += std::popcount(Mask))
			{
				const auto* row = packed + size_t(panel.sources[p]) * width;
				__m512d x[vectors];
				for (size_t j = 0; j < vectors; ++j)
					x[j] = _mm512_loadu_pd(row + 8 * j);
				size_t k = 0;
#pragma GCC unroll 4
				for (unsigned i = 0; i < 4; ++i)
					if (Mask & (1u << i))
					{
						const auto w = _mm512_set1_pd(weights[k++]);
						for (size_t j = 0; j < vectors; ++j)
							sums[i][j] = _mm512_fmadd_pd(x[j], w, sums[i][j]);
					}
			}
		}

		template <bool Clear, size_t... M>
		BINSIM_FORCE_INLINE static void apply(const PurePanel& panel,
											  const PurePanel::RowQuartet& group,
											  const double* packed,
											  const double* weights,
											  double* tile,
											  std::index_sequence<M...>)
		{
			__m512d sums[4][vectors];
			for (size_t i = 0; i < 4; ++i)
				for (size_t v = 0; v < vectors; ++v)
					sums[i][v] = !Clear && group.rows[i] < panel.rows
								   ? _mm512_loadu_pd(tile + size_t(group.rows[i]) * width + 8 * v)
								   : _mm512_setzero_pd();
			(segment<M + 1>(panel, group, packed, weights, sums), ...);
			for (size_t i = 0; i < 4; ++i)
				if (group.rows[i] < panel.rows)
					for (size_t v = 0; v < vectors; ++v)
						_mm512_storeu_pd(tile + size_t(group.rows[i]) * width + 8 * v, sums[i][v]);
		}
#endif
	  public:
		static QuartetCall prepare(precompute::Builder& build, std::span<uint8_t> covered)
		{
			const auto& panels = build.x4_panels();
			precompute::mark_coverage(covered, panels.couplings);
			QuartetCall call;
			call.table = &panels;
			call.panel_views.resize(panels.by_pair.size());
			for (size_t pair = 0; pair < panels.by_pair.size(); ++pair)
				for (size_t side = 0; side < 2; ++side)
				{
					const auto ref = panels.by_pair[pair][side];
					if (ref != SIZE_MAX)
						call.panel_views[pair][side] = panels.panels[ref];
				}
			return call;
		}

		template <size_t Side>
		std::span<const PurePanel> panels(size_t block) const
		{
			return panel_views[block][Side];
		}

		size_t binding_bytes() const
		{
			return panel_views.capacity() * sizeof(panel_views.front());
		}

		size_t window_entries() const
		{
			return table->window_entries;
		}

		X4Statistics statistics() const
		{
			return { table->index_bytes,   table->shared_index_bytes,
					 table->shared_blocks, panel_views.size() - table->shared_blocks,
					 table->panel_counts,  table->alpha_windows,
					 table->beta_windows,  table->pure_madds,
					 table->source_values, true };
		}

		// An unseeded panel starts in registers unless it has no quartets.
		template <size_t Side, bool Clear>
		static void contract(const PurePanel& panel, const double* packed, double* tile)
		{
#if defined(__AVX512F__) && defined(__FMA__)
			if constexpr (Clear)
				if (panel.quartets.empty())
					std::fill_n(tile, panel.rows * width, 0.);
			for (const auto& group : panel.quartets)
			{
				if (!Clear && group.offsets.front() == group.offsets.back())
					continue;
				const auto* w = panel.weights[Side].data();
				if (group.weight)
					w += group.weight;
				apply<Clear>(panel, group, packed, w, tile, std::make_index_sequence<15>{});
			}
#else
			throw std::runtime_error("DGEMM quartets require AVX-512F and FMA");
#endif
		}
	};
}
