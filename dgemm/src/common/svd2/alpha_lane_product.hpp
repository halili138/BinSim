#pragma once
#include "alpha_lane.hpp"
#include "transpose8.hpp"
#include <type_traits>

#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx512f,fma"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx512f,fma")
#endif

namespace svd2::alpha_lane
{
	// Each lane accumulates one alpha destination row. Transpose both the
	// source amplitudes and their row-specific weights into that order.

	template <class LaneEdge>
	BINSIM_FORCE_INLINE void lane_write(const LaneEdge& edge, __m512d val, __m512d* output)
	{
		// source_sign holds twice the source lane plus its sign bit.
		// Broadcast the mask directly, keeping the accumulation order unchanged.
		static constexpr double sign[16] = { 0., -0., 0., -0., 0., -0., 0., -0., 0., -0., 0., -0., 0., -0., 0., -0. };
		auto& dst						 = output[edge.target];
		const auto mask					 = _mm512_set1_pd(sign[edge.source_sign]);
#if defined(__AVX512DQ__)
		dst = _mm512_add_pd(dst, _mm512_xor_pd(val, mask));
#else
		dst = _mm512_add_pd(dst,
							_mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(val), _mm512_castpd_si512(mask))));
#endif
	}

	template <int S, int N, class LaneEdge>
	BINSIM_FORCE_INLINE void lane_rectangle(const LaneEdge* edge,
											const __m512d* packed,
											const __m512d* weights,
											size_t q,
											size_t K,
											__m512d* out)
	{
		// The builder stores rectangles in source-major order.
		__m512d accum[S][N]{};
		size_t src[S], channel[N];
		for (int i = 0; i < S; ++i)
			src[i] = edge[i * N].source_sign >> 1;
		for (int j = 0; j < N; ++j)
			channel[j] = edge[j].channel;
#pragma GCC unroll 1
		for (size_t k = 0; k < K; ++k)
		{
			const auto* x = packed + 8 * k;
			const auto* w = weights + q * k;
			__m512d row[S];
#pragma GCC unroll 4
			for (int i = 0; i < S; ++i)
				row[i] = x[src[i]];
#pragma GCC unroll 8
			for (int j = 0; j < N; ++j)
			{
				const auto weight = w[channel[j]];
#pragma GCC unroll 4
				for (int i = 0; i < S; ++i)
					accum[i][j] = _mm512_fmadd_pd(row[i], weight, accum[i][j]);
			}
		}
#pragma GCC unroll 4
		for (int i = 0; i < S; ++i)
		{
#pragma GCC unroll 8
			for (int j = 0; j < N; ++j)
				lane_write(edge[i * N + j], accum[i][j], out);
		}
	}

	template <int N, class LaneEdge>
	BINSIM_FORCE_INLINE void lane_dot(const LaneEdge* edge,
									  const __m512d* packed,
									  const __m512d* weights,
									  size_t q,
									  size_t K,
									  __m512d* out)
	{
		__m512d a[N]{};
#pragma GCC unroll 2
		for (size_t k = 0; k < K; ++k)
		{
			const auto* x = packed + 8 * k;
			const auto* w = weights + q * k;
			for (int i = 0; i < N; ++i)
				a[i] = _mm512_fmadd_pd(x[edge[i].source_sign >> 1], w[edge[i].channel], a[i]);
		}
		for (int i = 0; i < N; ++i)
			lane_write(edge[i], a[i], out);
	}

	template <bool Tail, bool Parallel>
	BINSIM_FORCE_INLINE void lane_pack(size_t K,
									   const WeightedRow* terms,
									   size_t first,
									   size_t remaining,
									   __m512d* packed)
	{
		// The parallel DGEMM batches stream several independent rows per core.
		// Fetch just the next line to avoid evicting the transposed weights.
		constexpr size_t distance = Parallel ? 8 : 16;
		const size_t ahead		  = remaining > distance ? distance : 0;

		for (size_t k = 0; k < K; ++k)
		{
			__m512d v[8];
			for (int i = 0; i < 8; ++i)
			{
				const auto* row = terms[k * 8 + i].input + first;
				_mm_prefetch(reinterpret_cast<const char*>(row + ahead), Parallel ? _MM_HINT_T0 : _MM_HINT_T1);
				if constexpr (Tail)
					v[i] = _mm512_maskz_loadu_pd((1u << std::min<size_t>(8, remaining)) - 1, row);
				else
					v[i] = _mm512_loadu_pd(row);
			}
			transpose8(v);
			for (int i = 0; i < 8; ++i)
				packed[k * 8 + i] = v[i];
		}
	}

	template <bool Parallel, bool AlwaysMasked = false, class Plan>
	inline void lane_contract(const Plan& route,
							  size_t K,
							  const WeightedRow* terms,
							  __m512d* packed,
							  const __m512d* all_weights,
							  __m512d* out,
							  size_t columns)
	{
		const auto* edge  = route.lane_edges.data();
		const size_t q	  = route.channels;
		const auto* group = route.lane_blocks.data();
		const auto* end	  = group + route.lane_blocks.size();
		while (group != end)
		{
			const size_t first = group->first, remaining = columns - first;
			if (!AlwaysMasked && remaining >= 8)
				lane_pack<false, Parallel>(K, terms, first, remaining, packed);
			else
				lane_pack<true, Parallel>(K, terms, first, remaining, packed);
			do
			{
				const auto& batch	= *group++;
				const auto* weights = all_weights + batch.channel_base;
				for (size_t m = 0; m < batch.rectangles[0]; ++m)
				{
					lane_rectangle<4, 4>(edge, packed, weights, q, K, out);
					edge += 16;
				}
				for (size_t m = 0; m < batch.rectangles[1]; ++m)
				{
					lane_rectangle<2, 4>(edge, packed, weights, q, K, out);
					edge += 8;
				}
				for (size_t m = 0; m < batch.rectangles[2]; ++m)
				{
					lane_rectangle<1, 8>(edge, packed, weights, q, K, out);
					edge += 8;
				}
				for (size_t m = 0; m < batch.rectangles[3]; ++m)
				{
					lane_rectangle<1, 4>(edge, packed, weights, q, K, out);
					edge += 4;
				}
				auto n = batch.extra;
				while (n >= 7)
				{
					lane_dot<7>(edge, packed, weights, q, K, out);
					n -= 7;
					edge += 7;
				}
				while (n >= 5)
				{
					lane_dot<5>(edge, packed, weights, q, K, out);
					n -= 5;
					edge += 5;
				}
				switch (n)
				{
					case 4: lane_dot<4>(edge, packed, weights, q, K, out); break;
					case 3: lane_dot<3>(edge, packed, weights, q, K, out); break;
					case 2: lane_dot<2>(edge, packed, weights, q, K, out); break;
					case 1: lane_dot<1>(edge, packed, weights, q, K, out); break;
				}
				edge += n;
			}
			while (group[-1].more);
		}
	}

	inline void prepare_weights(size_t K,
								size_t q,
								const size_t (&counts)[8],
								WeightedRow* terms,
								const double* input,
								__m512d* weights)
	{
		auto* zero = reinterpret_cast<double*>(weights + K * (8 + q));
		std::fill_n(zero, q, 0.);
		for (int i = 0; i < 8; ++i)
			for (size_t k = counts[i]; k < K; ++k)
				terms[8 * k + i] = { input, zero };
		for (size_t k = 0; k < K; ++k)
		{
			for (size_t j = 0; j < q; j += 8)
			{
				const auto n		 = std::min(size_t(8), q - j);
				const __mmask8 lanes = (1u << n) - 1;
				__m512d v[8];
				for (int i = 0; i < 8; ++i)
					v[i] = _mm512_maskz_loadu_pd(lanes, terms[8 * k + i].weights + j);
				transpose8(v);
				for (size_t i = 0; i < n; ++i)
					weights[k * q + j + i] = v[i];
			}
		}
	}

	// Two sparse routes can share one accumulator. A first pass initializes
	// it, and a last pass commits it once all prior writers have finished.
	enum class Accumulation
	{
		single,
		first,
		last
	};

	template <class Plan, class BeforeWrite = std::nullptr_t>
	inline void contract(const Plan& route,
						 size_t K,
						 const WeightedRow* terms,
						 double* scratch,
						 size_t source_columns,
						 double* output,
						 size_t columns,
						 size_t r,
						 const uint32_t* picks,
						 size_t rows,
						 BeforeWrite before_write = nullptr,
						 Accumulation pass		  = Accumulation::single)
	{
		const size_t q	   = route.channels;
		const size_t width = (route.target_width + 7) / 8 * 8;
		auto* out		   = reinterpret_cast<__m512d*>(scratch);
		auto* weights	   = out + width;
		auto* packed	   = weights + K * q;
		if (pass != Accumulation::last)
			for (size_t j = 0; j < width; ++j)
				out[j] = _mm512_setzero_pd();
		constexpr bool parallel = !std::is_same_v<BeforeWrite, std::nullptr_t>;
		if (K)
			lane_contract<parallel>(route, K, terms, packed, weights, out, source_columns);
		if (pass == Accumulation::first)
			return;
		if constexpr (parallel)
			before_write();
		for (size_t j = 0; j < width; j += 8)
		{
			__m512d v[8];
			for (size_t i = 0; i < 8; ++i)
				v[i] = out[j + i];
			transpose8(v);
			if (columns - j < 8)
			{
				const __mmask8 mask = (1u << (columns - j)) - 1;
				for (size_t i = 0; i < rows; ++i)
				{
					auto* dest = output + size_t(picks ? picks[i] : r + i) * columns + j;
					_mm512_mask_storeu_pd(dest, mask, _mm512_add_pd(_mm512_maskz_loadu_pd(mask, dest), v[i]));
				}
				continue;
			}
			for (size_t i = 0; i < rows; ++i)
			{
				auto* dest = output + size_t(picks ? picks[i] : r + i) * columns + j;
				if constexpr (parallel)
					if (columns - j > 32)
						__builtin_prefetch(dest + 32, 1, 3);
				_mm512_storeu_pd(dest, _mm512_add_pd(_mm512_loadu_pd(dest), v[i]));
			}
		}
	}
}
#ifdef __clang__
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
