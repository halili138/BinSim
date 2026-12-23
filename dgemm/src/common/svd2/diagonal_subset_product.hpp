#pragma once
#include "diagonal_subsets.hpp"
#include "bshu/base.hpp"
#if defined(__AVX512F__) && defined(__FMA__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace svd2::diagonal_subsets
{
	// A column's energy is its beta-only scalar plus a constant alpha
	// field and the fields selected by its occupied beta orbitals.
	template <class Data, bool Uniform = false>
	struct Occupancy
	{
		using Table		   = Data;
		const Table* table = nullptr;

		explicit operator bool() const
		{
			return table != nullptr;
		}

		size_t workspace_elements(size_t rows) const
		{
			return table ? product(table->entries, 8 * ((rows + 7) / 8)) : 0;
		}

#if defined(__AVX512F__) && defined(__FMA__) && !defined(__CUDACC__)
		// Form the subset sums once per alpha batch. The last group has
		// only as many entries as its actual number of orbitals requires.
		template <int V>
		void prepare(size_t first, int count, double* sums) const
		{
			const auto& t	  = *table;
			const auto stride = t.entries * 8;
			for (int v = 0; v < V; ++v)
			{
				auto* base		 = sums + stride * v;
				const auto lanes = std::clamp(count - 8 * v, 0, 8);
				if (!lanes)
				{
					std::fill_n(base, stride, 0.);
					continue;
				}
				const auto mask	  = __mmask8((1u << lanes) - 1);
				const auto* field = t.field.data() + first + 8 * v;
				for (size_t bit = 0; bit < t.bits_used; bit += Table::bits)
				{
					auto* group = base + (bit / Table::bits) * Table::values * 8;
					_mm512_storeu_pd(group, bit ? _mm512_setzero_pd() : _mm512_maskz_loadu_pd(mask, field));
					const auto n = std::min(Table::bits, t.bits_used - bit);
					for (size_t k = 0; k < n; ++k)
					{
						const auto delta	= _mm512_maskz_loadu_pd(mask, field + (1 + bit + k) * t.rows);
						const size_t length = size_t(1) << k;
						for (size_t j = 0; j < length; ++j)
							_mm512_storeu_pd(group + 8 * (j + length),
											 _mm512_add_pd(_mm512_loadu_pd(group + 8 * j), delta));
					}
				}
			}
		}

		// The caller may pack the complete input or just one source window.
		// Each column has 8*V contiguous alpha values in both buffers. Seed
		// starts at column lo and reserves a final padded eight-column tile.
		template <int V, bool Add = false, bool Pad = true>
		void contract(size_t lo, size_t hi, const double* sums, const double* packed, double* seed, size_t origin = 0)
			const
		{
			if (lo >= hi)
				return;
			const auto& t		= *table;
			const size_t groups = t.groups(), stride = t.entries * 8;
			const auto* codes = t.columns.data();
			const auto apply  = [&]<int G>(size_t first, size_t last)
			{
				__m512d high[V];
				if constexpr (G == 3)
				{
#pragma GCC unroll 8
					for (int v = 0; v < V; ++v)
						high[v] = _mm512_loadu_pd(sums + stride * v + codes[first].offsets[2]);
				}
#pragma GCC unroll 4
				for (size_t j = first; j < last; ++j)
				{
					const auto code	  = codes[j];
					const auto scalar = _mm512_set1_pd(code.scalar);
#pragma GCC unroll 8
					for (int v = 0; v < V; ++v)
					{
						const auto* base = sums + stride * v;
						auto d			 = _mm512_loadu_pd(base + code.offsets[0]);
						if constexpr (Uniform)
						{
							// Gather visits each six-orbital group in order, including
							// columns that share their high key with a neighbor.
							for (size_t i = 1; i < groups; ++i)
							{
								const auto offset =
									i < Table::inline_groups
										? code.offsets[i]
										: t.extra[j * (groups - Table::inline_groups) + (i - Table::inline_groups)];
								d = _mm512_add_pd(d, _mm512_loadu_pd(base + offset));
							}
						}
						else if constexpr (G >= 2)
							d = _mm512_add_pd(d, _mm512_loadu_pd(base + code.offsets[1]));
						if constexpr (G == 3)
							d = _mm512_add_pd(d, _mm512_add_pd(high[v], scalar));
						else if constexpr (G >= 4)
						{
							const auto upper = _mm512_add_pd(_mm512_loadu_pd(base + code.offsets[2]),
															 _mm512_loadu_pd(base + code.offsets[3]));
							d				 = _mm512_add_pd(d, _mm512_add_pd(upper, scalar));
						}
						else
							d = _mm512_add_pd(d, scalar);
						if constexpr (G > Table::inline_groups)
						{
							const auto n = groups - Table::inline_groups;
							for (size_t i = 0; i < n; ++i)
								d = _mm512_add_pd(d, _mm512_loadu_pd(base + t.extra[j * n + i]));
						}
						const auto x = _mm512_loadu_pd(packed + 8 * ((j - origin) * V + v));
						auto* out	 = seed + 8 * ((j - lo) * V + v);
						if constexpr (Add)
							_mm512_storeu_pd(out, _mm512_fmadd_pd(d, x, _mm512_loadu_pd(out)));
						else
							_mm512_storeu_pd(out, _mm512_mul_pd(d, x));
					}
				}
			};
			if constexpr (Uniform)
				apply.template operator()<0>(lo, hi);
			else
				switch (groups)
				{
					case 1: apply.template operator()<1>(lo, hi); break;
					case 2: apply.template operator()<2>(lo, hi); break;
					case 3:
						// Beta strings are ordered by spin mask. Keep the shared
						// high field in registers within each consecutive run.
						for (size_t first = lo; first < hi;)
						{
							const auto last = std::min(hi, first + codes[first].offsets[3]);
							apply.template operator()<3>(first, last);
							first = last;
						}
						break;
					case 4: apply.template operator()<4>(lo, hi); break;
					default: apply.template operator()<5>(lo, hi); break;
				}
			const auto rem = (hi - lo) % 8;
			if (Pad && rem)
				std::fill_n(seed + 8 * (hi - lo) * V, 8 * (8 - rem) * V, 0.);
		}
#endif
	};
}
