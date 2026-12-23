#pragma once
#include "bshu/types.hpp"
#include <immintrin.h>

namespace svd2
{
	BINSIM_FORCE_INLINE __attribute__((target("avx512f"))) void transpose8(__m512d (&x)[8])
	{
		const auto p0 = _mm512_unpacklo_pd(x[0], x[1]);
		const auto p1 = _mm512_unpackhi_pd(x[0], x[1]);
		const auto p2 = _mm512_unpacklo_pd(x[2], x[3]);
		const auto p3 = _mm512_unpackhi_pd(x[2], x[3]);
		const auto p4 = _mm512_unpacklo_pd(x[4], x[5]);
		const auto p5 = _mm512_unpackhi_pd(x[4], x[5]);
		const auto p6 = _mm512_unpacklo_pd(x[6], x[7]);
		const auto p7 = _mm512_unpackhi_pd(x[6], x[7]);
		const auto q0 = _mm512_shuffle_f64x2(p0, p2, 0x88);
		const auto q1 = _mm512_shuffle_f64x2(p1, p3, 0x88);
		const auto q2 = _mm512_shuffle_f64x2(p0, p2, 0xdd);
		const auto q3 = _mm512_shuffle_f64x2(p1, p3, 0xdd);
		const auto q4 = _mm512_shuffle_f64x2(p4, p6, 0x88);
		const auto q5 = _mm512_shuffle_f64x2(p5, p7, 0x88);
		const auto q6 = _mm512_shuffle_f64x2(p4, p6, 0xdd);
		const auto q7 = _mm512_shuffle_f64x2(p5, p7, 0xdd);
		x[0]		  = _mm512_shuffle_f64x2(q0, q4, 0x88);
		x[1]		  = _mm512_shuffle_f64x2(q1, q5, 0x88);
		x[2]		  = _mm512_shuffle_f64x2(q2, q6, 0x88);
		x[3]		  = _mm512_shuffle_f64x2(q3, q7, 0x88);
		x[4]		  = _mm512_shuffle_f64x2(q0, q4, 0xdd);
		x[5]		  = _mm512_shuffle_f64x2(q1, q5, 0xdd);
		x[6]		  = _mm512_shuffle_f64x2(q2, q6, 0xdd);
		x[7]		  = _mm512_shuffle_f64x2(q3, q7, 0xdd);
	}

}
