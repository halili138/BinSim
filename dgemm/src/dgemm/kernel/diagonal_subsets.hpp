#pragma once

#include "../precompute/builder.hpp"
#include "common/svd2/diagonal_subset_product.hpp"

namespace svd2::windowed::diagonal
{
	class SubsetCall
	{
		using Kernel				 = diagonal_subsets::Occupancy<DiagonalSubsets::Table>;
		static constexpr int vectors = quartet_columns / 8;
		const DiagonalSubsets* table = nullptr;

	  public:
		static SubsetCall prepare(precompute::Builder& build)
		{
			SubsetCall call;
#if defined(__AVX512F__) && defined(__FMA__)
			call.table = build.diagonal_subsets();
#endif
			return call;
		}

		explicit operator bool() const
		{
			return table != nullptr;
		}

		size_t workspace_elements() const
		{
			return table ? table->entries * quartet_columns : 0;
		}

		size_t factor_bytes() const
		{
			return table->dynamic_bytes();
		}

		void expand(size_t id, size_t first, int columns, double* sums) const
		{
#if defined(__AVX512F__) && defined(__FMA__)
			const auto& t = *table->blocks[id].alpha;
			if (!DiagonalSubsets::compact(t))
			{
				Kernel{ &t }.prepare<vectors>(first, columns, sums);
				return;
			}
			// Store all four vectors of a subset consecutively. Expand the three
			// fixed-width groups first, followed by the remainder of the occupation mask.
			using D				 = DiagonalSubsets;
			const size_t bases[] = { 0, D::second, D::third, D::fourth };
			const size_t bits[]	 = { 0, D::low_bits, 2 * D::low_bits, D::split, t.bits_used };
			const auto load		 = [&](size_t field, int v)
			{
				const int n		= std::clamp(columns - 8 * v, 0, 8);
				const auto* row = t.field.data() + field * t.rows + first;
				return _mm512_maskz_loadu_pd(__mmask8((1u << n) - 1), row + std::min(columns, 8 * v));
			};
			for (size_t g = 0; g < 4; ++g)
			{
				auto* group	   = sums + bases[g] * quartet_columns;
				const size_t n = bits[g + 1] - bits[g];
				for (int v = 0; v < vectors; ++v)
					_mm512_storeu_pd(group + 8 * v, g ? _mm512_setzero_pd() : load(0, v));
				for (size_t k = 0; k < n; ++k)
				{
					__m512d delta[vectors];
					for (int v = 0; v < vectors; ++v)
						delta[v] = load(1 + bits[g] + k, v);
					const size_t length = size_t(1) << k;
					for (size_t j = 0; j < length; ++j)
						for (int v = 0; v < vectors; ++v)
						{
							auto* dst = group + j * quartet_columns + 8 * v;
							_mm512_storeu_pd(dst + length * quartet_columns,
											 _mm512_add_pd(_mm512_loadu_pd(dst), delta[v]));
						}
				}
			}
#endif
		}

		void prefetch(size_t id, size_t first, size_t rows) const
		{
			if (!table)
				return;
			const auto* codes = table->blocks[id].beta->columns.data();
			for (size_t z = first; z < first + rows; z += 4)
				_mm_prefetch(reinterpret_cast<const char*>(codes + z), _MM_HINT_T0);
		}

		template <bool Add = false>
		void contract(size_t id, size_t first, size_t rows, const double* sums, const double* packed, double* output)
			const
		{
#if defined(__AVX512F__) && defined(__FMA__)
			const auto& t = *table->blocks[id].beta;
			if (!DiagonalSubsets::compact(t))
			{
				Kernel{ &t }.contract<vectors, Add, false>(first, first + rows, sums, packed, output);
				return;
			}
			const auto* codes = t.columns.data();

			size_t next = first;
			__m512d high[vectors]{};
#pragma GCC unroll 1
			for (size_t row = first; row < first + rows; ++row)
			{
				if (row == next)
				{
					next = row + codes[row].offsets[3];
					for (int v = 0; v < vectors; ++v)
						high[v] = _mm512_add_pd(
							_mm512_loadu_pd(sums + (codes[row].offsets[2] & 255u) * quartet_columns + 8 * v),
							_mm512_loadu_pd(sums + (codes[row].offsets[2] >> 8) * quartet_columns + 8 * v));
				}
				if (row + 4 < first + rows)
					for (int v = 0; v < vectors; ++v)
						_mm_prefetch(reinterpret_cast<const char*>(packed + (row + 4) * quartet_columns + 8 * v),
									 _MM_HINT_T0);
				const auto& c	  = codes[row];
				const auto scalar = _mm512_set1_pd(c.scalar);
				const auto* a	  = sums + c.offsets[0];
				const auto* b	  = sums + c.offsets[1];
				for (int v = 0; v < vectors; ++v)
				{
					const auto low = _mm512_add_pd(_mm512_loadu_pd(a + 8 * v), _mm512_loadu_pd(b + 8 * v));
					const auto d   = _mm512_add_pd(low, _mm512_add_pd(high[v], scalar));
					auto* dst	   = output + (row - first) * quartet_columns + 8 * v;
					const auto x   = _mm512_loadu_pd(packed + row * quartet_columns + 8 * v);
					if constexpr (Add)
						_mm512_storeu_pd(dst, _mm512_fmadd_pd(d, x, _mm512_loadu_pd(dst)));
					else
						_mm512_storeu_pd(dst, _mm512_mul_pd(d, x));
				}
			}
#endif
		}
	};
}
