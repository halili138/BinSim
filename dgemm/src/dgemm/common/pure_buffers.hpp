#pragma once

#include "execution.hpp"
#include "bshu/base.hpp"
#include "common/svd2/transpose8.hpp"
#include <cstring>
#include <omp.h>

namespace svd2::windowed::pure_buffers
{
	inline constexpr size_t transpose_tile = 32;

	BINSIM_FORCE_INLINE void transpose_columns(const double* input,
											   double* packed,
											   uint32_t width,
											   size_t columns,
											   size_t col)
	{
		const size_t end = std::min(columns, col + transpose_tile);
		for (size_t a0 = 0; a0 < width; a0 += transpose_tile)
		{
			const size_t a1 = std::min<size_t>(width, a0 + transpose_tile);
			for (size_t b = col; b < end; ++b)
			{
#pragma omp simd
				for (size_t a = a0; a < a1; ++a)
					packed[b * width + a] = input[a * columns + b];
			}
		}
	}

	BINSIM_FORCE_INLINE void pack_beta_columns(const double* input,
											   double* packed,
											   uint32_t width,
											   size_t columns,
											   size_t first)
	{
#if defined(__AVX512F__)
		if (width % 8 == 0 && first + transpose_tile <= columns)
		{
			for (size_t a = 0; a < width; a += 8)
				for (size_t b = first; b < first + transpose_tile; b += 8)
				{
					__m512d rows[8];
					for (size_t k = 0; k < 8; ++k)
						rows[k] = _mm512_loadu_pd(input + (a + k) * columns + b);
					transpose8(rows);
					for (size_t k = 0; k < 8; ++k)
						_mm512_storeu_pd(packed + (b + k) * width + a, rows[k]);
				}
			return;
		}
#endif
		transpose_columns(input, packed, width, columns, first);
	}

	BINSIM_FORCE_INLINE void finish_beta_range(double* output,
											   const double* transposed,
											   uint32_t width,
											   size_t columns,
											   uint32_t a0,
											   uint32_t a1,
											   size_t stride)
	{
		for (size_t b0 = 0; b0 < columns; b0 += transpose_tile)
		{
			const size_t end = std::min(columns, b0 + transpose_tile);
			for (uint32_t a = a0; a < a1; ++a)
			{
				const size_t start = size_t(a) * stride;
#pragma omp simd
				for (size_t b = b0; b < end; ++b)
					output[start + b] += transposed[b * width + a];
			}
		}
	}

	BINSIM_FORCE_INLINE void finish_beta_tile(double* output,
											  const double* transposed,
											  uint32_t width,
											  size_t columns,
											  uint32_t a,
											  size_t stride = 0)
	{
		stride = stride ? stride : columns;
#if defined(__AVX512F__)
		if (a + 8 <= width)
		{
			const size_t full = columns / 8 * 8;
			for (size_t b = 0; b < full; b += 8)
			{
				__m512d rows[8];
				for (size_t k = 0; k < 8; ++k)
					rows[k] = _mm512_loadu_pd(transposed + (b + k) * width + a);
				transpose8(rows);
				for (size_t k = 0; k < 8; ++k)
				{
					const auto offset = (a + k) * stride + b;
					const auto alpha  = _mm512_loadu_pd(output + offset);
					_mm512_storeu_pd(output + offset, _mm512_add_pd(alpha, rows[k]));
				}
			}
			for (size_t k = a; k < a + 8; ++k)
			{
				const auto row = k * stride;
				for (size_t b = full; b < columns; ++b)
					output[row + b] += transposed[b * width + k];
			}
			return;
		}
#endif
		finish_beta_range(output, transposed, width, columns, a, std::min(width, a + 8), stride);
	}
}
