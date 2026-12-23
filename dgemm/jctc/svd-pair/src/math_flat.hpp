#pragma once
// =============================================================================
// 收缩原语. 类型与 popcnt/math_conj 复用项目统一的 bit.hpp,
// 这里只保留 kernel 自己的相位/系数计算.
// =============================================================================

#include "consts.hpp"
#include "bit.hpp"
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// =============================================================================
// 收缩原语 (core/math.hpp 原样, 无依赖).
// =============================================================================
template <int Rank, typename Ti, typename Tv>
BINSIM_FORCE_INLINE void precompute_phase(Ti str, const Ti* zs, int num_zs, const Tv* w0, Tv* p0, int stride, int rank)
{
	if constexpr (Rank == 1)
	{
		Tv v0 = {};
		for (int k = 0; k < num_zs; ++k)
		{
			bool parity = popcnt(str & zs[k]) & 1;
			v0 += parity ? -w0[k] : w0[k];
		}
		p0[0] = v0;
	}
	else if constexpr (Rank == 2)
	{
		const Tv* w1 = w0 + num_zs;
		Tv v0		 = {};
		Tv v1		 = {};
		for (int k = 0; k < num_zs; ++k)
		{
			bool parity = popcnt(str & zs[k]) & 1;
			v0 += parity ? -w0[k] : w0[k];
			v1 += parity ? -w1[k] : w1[k];
		}
		p0[0]	   = v0;
		p0[stride] = v1;
	}
	else
	{
		for (int r = 0; r < rank; ++r)
		{
			const Tv* wr = w0 + r * num_zs;
			Tv vr		 = {};
			for (int k = 0; k < num_zs; ++k)
			{
				bool parity = popcnt(str & zs[k]) & 1;
				vr += parity ? -wr[k] : wr[k];
			}
			p0[r * stride] = vr;
		}
	}
}

template <int Rank, typename Tv>
BINSIM_FORCE_INLINE Tv compute_coeff(int b, const Tv* pa, const Tv* pb, int stride, int rank)
{
	Tv vt = {};
	if constexpr (Rank == 1)
	{
		vt = pa[0] * pb[b];
	}
	else if constexpr (Rank == 2)
	{
		vt = pa[0] * pb[b] + pa[1] * pb[b + stride];
	}
	else
	{
		for (int r = 0; r < rank; ++r)
		{
			vt += pa[r] * pb[b + r * stride];
		}
	}
	return vt;
}

template <typename Tv>
BINSIM_FORCE_INLINE void hvec_update(const Tv* sp, Tv* dp, Tv vt)
{
	*dp += *sp * vt;
}

template <typename Tv>
BINSIM_FORCE_INLINE Tv fast_diag_exp(const Tv& vt, double theta)
{
	if constexpr (std::is_arithmetic_v<Tv>)
	{
		return static_cast<Tv>(1.0);
	}
	else
	{
		double val = vt.imag() * theta;
		return Tv(std::cos(val), std::sin(val));
	}
}

template <typename Tv>
BINSIM_FORCE_INLINE Tv fast_diag_grad(const Tv& vt, double theta)
{
	if constexpr (std::is_arithmetic_v<Tv>)
	{
		return static_cast<Tv>(0.0);
	}
	else
	{
		double val = vt.imag() * theta;
		Tv u(std::cos(val), std::sin(val));
		return vt * u;
	}
}

template <typename Tv>
BINSIM_FORCE_INLINE void expm_update(Tv* sp, Tv* dp, Tv vt, double cd, double co)
{
	const Tv vt_c	= math_conj(vt);
	const Tv vd		= 1.0 + cd * (vt * vt_c);
	const Tv vo_fwd = co * vt;
	const Tv vo_rev = co * vt_c;
	const Tv vi		= *sp;
	const Tv vj		= *dp;
	*sp				= vi * vd - vj * vo_rev;
	*dp				= vj * vd + vi * vo_fwd;
}

template <typename Tv>
BINSIM_FORCE_INLINE void tvec_update(const Tv* ss, const Tv* sd, Tv* ds, Tv* dd, Tv vt)
{
	*ds = *sd * (-math_conj(vt));
	*dd = *ss * vt;
}

template <typename Tv>
BINSIM_FORCE_INLINE void tvec_update(Tv* sp, Tv* dp, Tv vt)
{
	const Tv vi = *sp;
	const Tv vj = *dp;
	*sp			= vj * (-math_conj(vt));
	*dp			= vi * vt;
}

template <typename Tv>
BINSIM_FORCE_INLINE void grad_update(Tv& res,
									 const Tv* ls,
									 const Tv* ld,
									 const Tv* rs,
									 const Tv* rd,
									 Tv vt,
									 double cd,
									 double co)
{
	const Tv vt_c	= math_conj(vt);
	const Tv vd		= cd * (vt * vt_c);
	const Tv vo_fwd = co * vt;
	const Tv vo_rev = co * vt_c;
	const Tv rvi	= *rs;
	const Tv rvj	= *rd;
	res += math_conj(*ls) * (rvi * vd + rvj * vo_rev) + math_conj(*ld) * (rvj * vd - rvi * vo_fwd);
}

template <typename Tv>
BINSIM_FORCE_INLINE void tran_update(Tv& res, const Tv* ls, const Tv* ld, const Tv* rs, const Tv* rd, Tv vt)
{
	res += math_conj(*ls * vt) * *rd - math_conj(*ld) * vt * *rs;
}

template <typename Tv>
BINSIM_FORCE_INLINE void expm_batch_update_matrix(Tv* __restrict__ matrix,
												  int ld,
												  int num_vecs,
												  int64 si,
												  int64 di,
												  Tv vt,
												  double cd,
												  double co)
{
	const Tv vt_c			 = math_conj(vt);
	const Tv vd				 = 1.0 + cd * (vt * vt_c);
	const Tv vo_fwd			 = co * vt;
	const Tv vo_rev			 = co * vt_c;
	Tv* __restrict__ sp_base = matrix + si * ld;
	Tv* __restrict__ dp_base = matrix + di * ld;
	for (int k = 0; k < num_vecs; ++k)
	{
		const Tv vi = sp_base[k];
		const Tv vj = dp_base[k];
		sp_base[k]	= vi * vd - vj * vo_rev;
		dp_base[k]	= vj * vd + vi * vo_fwd;
	}
}

template <typename Tv>
BINSIM_FORCE_INLINE void expm_batch_update_diag(Tv* __restrict__ matrix, int ld, int num_vecs, int64 i, Tv u)
{
	Tv* __restrict__ p_base = matrix + i * ld;
	for (int k = 0; k < num_vecs; ++k)
		p_base[k] *= u;
}

template <typename Tv>
BINSIM_FORCE_INLINE void backgrad_update(Tv& res,
										 Tv* ls,
										 Tv* ld,
										 Tv* rs,
										 Tv* rd,
										 Tv vt,
										 double ecd,
										 double eco,
										 double gcd,
										 double gco,
										 bool accum = true)
{
	const Tv vt_c	 = math_conj(vt);
	const Tv evd	 = 1.0 + ecd * (vt * vt_c);
	const Tv evo_fwd = eco * vt;
	const Tv evo_rev = eco * vt_c;
	const Tv gvd	 = gcd * (vt * vt_c);
	const Tv gvo_fwd = gco * vt;
	const Tv gvo_rev = gco * vt_c;
	const Tv lvi	 = *ls;
	const Tv lvj	 = *ld;
	const Tv rvi	 = *rs;
	const Tv rvj	 = *rd;
	const Tv els	 = lvi * evd - lvj * evo_rev;
	const Tv eld	 = lvj * evd + lvi * evo_fwd;
	if (accum)
		res += math_conj(els) * (rvi * gvd + rvj * gvo_rev) + math_conj(eld) * (rvj * gvd - rvi * gvo_fwd);
	*ls = els;
	*ld = eld;
	*rs = rvi * evd - rvj * evo_rev;
	*rd = rvj * evd + rvi * evo_fwd;
}
