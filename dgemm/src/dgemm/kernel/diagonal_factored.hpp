#pragma once

#include "../precompute/builder.hpp"
#include <cblas.h>
#include <immintrin.h>

namespace svd2::windowed::diagonal
{
	class FactoredCall
	{
		const DiagonalFactors* table = nullptr;

#if defined(__AVX512F__) && defined(__FMA__)
		BINSIM_FORCE_INLINE static void seed_vectors(int rank,
													 const double* alpha,
													 const double* beta,
													 size_t stride,
													 const double* input,
													 double* tile)
		{
			__m512d sum[4][4];
			for (auto& row : sum)
				for (auto& v : row)
					v = _mm512_setzero_pd();
			for (int k = 0; k < rank; ++k)
			{
				__m512d factors[4];
				for (size_t v = 0; v < 4; ++v)
					factors[v] = _mm512_load_pd(beta + size_t(k) * diagonal_columns + 8 * v);
				for (size_t a = 0; a < 4; ++a)
				{
					const auto weight = _mm512_set1_pd(alpha[a * rank + k]);
					for (size_t v = 0; v < 4; ++v)
						sum[a][v] = _mm512_fmadd_pd(weight, factors[v], sum[a][v]);
				}
			}
			for (size_t a = 0; a < 4; ++a)
				for (size_t v = 0; v < 4; ++v)
				{
					const auto offset = a * stride + 8 * v;
					_mm512_storeu_pd(tile + offset, _mm512_mul_pd(sum[a][v], _mm512_loadu_pd(input + offset)));
				}
		}
#endif

	  public:
		static FactoredCall prepare(precompute::Builder& build)
		{
			FactoredCall call;
			call.table = &build.diagonal();
			return call;
		}

		size_t factor_bytes() const
		{
			return table->dynamic_bytes();
		}

		// Contract the axis factors into the existing alpha accumulator for this Hv.
		void contract(size_t id, size_t row, size_t rows, size_t col, size_t width, const double* input, double* tile)
			const
		{
			const auto rank = table->rank;
			if (!rank)
			{
				std::fill_n(tile, rows * width, 0.);
				return;
			}
			const auto& block	= table->blocks[id];
			const double* alpha = block.alpha.data() + row * rank;
			for (size_t offset = 0; offset < width;)
			{
				const size_t first	 = col + offset;
				const size_t inner	 = first % diagonal_columns;
				const size_t columns = std::min(width - offset, diagonal_columns - inner);
				const double* beta	 = block.beta.data() + (first / diagonal_columns) * rank * diagonal_columns + inner;
				size_t a			 = 0;
#if defined(__AVX512F__) && defined(__FMA__)
				if (columns == diagonal_columns)
					for (; a + 4 <= rows; a += 4)
						seed_vectors(rank,
									 alpha + a * rank,
									 beta,
									 width,
									 input + a * width + offset,
									 tile + a * width + offset);
#endif
				if (a < rows)
				{
					cblas_dgemm(CblasRowMajor,
								CblasNoTrans,
								CblasNoTrans,
								rows - a,
								columns,
								rank,
								1.,
								alpha + a * rank,
								rank,
								beta,
								diagonal_columns,
								0.,
								tile + a * width + offset,
								width);
					for (; a < rows; ++a)
					{
						double* dst		  = tile + a * width + offset;
						const double* src = input + a * width + offset;
#pragma omp simd
						for (size_t j = 0; j < columns; ++j)
							dst[j] *= src[j];
					}
				}
				offset += columns;
			}
		}
	};
}
