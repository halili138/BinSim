#pragma once

#include "../precompute/builder.hpp"
#include <immintrin.h>

namespace svd2::windowed::x2
{
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx512f,avx512dq,fma"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,fma")
#endif

	template <int Vectors>
	BINSIM_FORCE_INLINE void apply_columns(const Edge* edges,
										   int count,
										   const double* fields,
										   const double* input,
										   size_t stride,
										   double* out)
	{
		// Unroll the edge loop to overlap indirect loads without
		// changing the accumulation order within a spectator row.
		__m512d sum[Vectors];
		for (int v = 0; v < Vectors; ++v)
			sum[v] = _mm512_loadu_pd(out + 8 * v);
#pragma GCC unroll 4
		for (int j = 0; j < count; ++j)
		{
			const auto& e		= edges[j];
			const double* field = fields + size_t(e.field_sign >> 1) * spectator_window;
			const double* x		= input + e.source * stride;
			const auto sign		= _mm512_castsi512_pd(_mm512_set1_epi64(uint64_t(e.field_sign) << 63));
			const auto fixed	= _mm512_set1_pd(e.fixed);
			for (int v = 0; v < Vectors; ++v)
			{
				const auto w = _mm512_add_pd(fixed, _mm512_xor_pd(_mm512_loadu_pd(field + 8 * v), sign));
				sum[v]		 = _mm512_fmadd_pd(w, _mm512_loadu_pd(x + 8 * v), sum[v]);
			}
		}
		for (int v = 0; v < Vectors; ++v)
			_mm512_storeu_pd(out + 8 * v, sum[v]);
	}

	inline void apply_full_window_row(const Edge* edges,
									  int count,
									  const double* fields,
									  const double* input,
									  double* out)
	{
		apply_columns<spectator_window / 8>(edges, count, fields, input, spectator_window, out);
	}

	inline void apply_row(const Edge* edges,
						  int count,
						  const double* fields,
						  const double* input,
						  size_t stride,
						  double* out,
						  uint32_t width)
	{
		uint32_t col = 0;
		for (; col + 32 <= width; col += 32)
			apply_columns<4>(edges, count, fields + col, input + col, stride, out + col);
		for (; col + 8 <= width; col += 8)
			apply_columns<1>(edges, count, fields + col, input + col, stride, out + col);
		for (; col < width; ++col)
		{
			double value = out[col];
			for (int j = 0; j < count; ++j)
			{
				const auto& e  = edges[j];
				const double f = fields[size_t(e.field_sign >> 1) * spectator_window + col];
				value += (e.fixed + ((e.field_sign & 1) ? -f : f)) * input[e.source * stride + col];
			}
			out[col] = value;
		}
	}

#ifdef __clang__
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

	class SpectatorCall
	{
		struct Block
		{
			std::span<const double> fields;
			std::span<const uint32_t> offsets;
			std::span<const Edge> edges;
			uint32_t channels;
		};

		std::array<std::vector<Block>, 2> blocks;
		std::array<uint64_t, 2> contributions{};

	  public:
		static SpectatorCall prepare(precompute::Builder& build, std::span<uint8_t> covered)
		{
			const auto& rows   = build.x2_edges();
			const auto& fields = build.x2_fields();
			SpectatorCall call;
			for (size_t s = 0; s < rows.by_pair.size(); ++s)
			{
				call.blocks[s].reserve(rows.by_pair[s].size());
				for (size_t b = 0; b < rows.by_pair[s].size(); ++b)
				{
					auto& view	   = call.blocks[s].emplace_back();
					const auto ref = rows.by_pair[s][b];
					if (ref == SIZE_MAX)
						continue;
					const auto& block = rows.blocks[s][ref];
					view = { fields.blocks[s][fields.by_pair[s][b]], block.offsets, block.edges, fields.channels[s] };
				}
			}
			call.contributions = rows.contributions;
			precompute::mark_coverage(covered, rows.couplings);
			return call;
		}

		const auto& counts() const
		{
			return contributions;
		}

		struct Window
		{
			const uint32_t* offsets;
			const Edge* edges;
			const double* fields;

			BINSIM_FORCE_INLINE void accumulate_row(size_t row, const double* packed, uint32_t width, double* out) const
			{
				const uint32_t first = offsets[row];
				const uint32_t count = offsets[row + 1] - first;
				if (!count)
					return;
				if (width == spectator_window)
					apply_full_window_row(edges + first, count, fields, packed, out);
				else
					apply_row(edges + first, count, fields, packed, width, out, width);
			}

			template <unsigned Width>
			BINSIM_FORCE_INLINE void accumulate_fixed(size_t row, const double* packed, double* out) const
			{
				static_assert(Width >= 8 && Width <= 32 && Width % 8 == 0);
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__FMA__)
				const auto first = offsets[row];
				const auto count = offsets[row + 1] - first;
				if (count)
					apply_columns<Width / 8>(edges + first, count, fields, packed, Width, out);
#else
				accumulate_row(row, packed, Width, out);
#endif
			}

			uint64_t edge_count(size_t first, size_t rows) const
			{
				return offsets[first + rows] - offsets[first];
			}
		};

		Window window(size_t side, size_t id, size_t first) const
		{
			const auto& block = blocks[side][id];
			return { block.offsets.data(),
					 block.edges.data(),
					 block.fields.data() + (first / spectator_window) * (block.channels + 1) * spectator_window
						 + first % spectator_window };
		}

		size_t binding_bytes() const
		{
			return (blocks[0].capacity() + blocks[1].capacity()) * sizeof(Block);
		}
	};
}
