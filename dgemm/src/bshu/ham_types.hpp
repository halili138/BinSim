#pragma once
#include "bit.hpp"
#include <cstddef>

enum class SpinOrder
{
	AABB,
	ABAB
};

template <SpinOrder Order>
BINSIM_FORCE_INLINE constexpr int spin_index(int p, int spin, int norbs)
{
	if constexpr (Order == SpinOrder::AABB)
		return p + spin * norbs;
	else
		return 2 * p + spin;
}

template <SpinOrder Order, typename Ti>
BINSIM_FORCE_INLINE half_width_t<Ti> split_spin(Ti v, int spin, int norbs)
{
	if constexpr (Order == SpinOrder::ABAB)
		return spin ? zip_odd_bit_bmi2(v) : zip_even_bit_bmi2(v);
	else
	{
		using Th	  = half_width_t<Ti>;
		const Th mask = (Th(1) << norbs) - 1;
		if constexpr (std::is_same_v<Ti, uint256>)
			return (spin ? ((v.lo >> norbs) | (v.hi << (128 - norbs))) : v.lo) & mask;
		else
			return static_cast<Th>(v >> (spin * norbs)) & mask;
	}
}

template <typename Ti>
struct Pauli
{
	Ti z;
	Ti x;

	bool operator<(const Pauli& o) const
	{
		if (x != o.x)
			return x < o.x;
		return z < o.z;
	}

	bool operator==(const Pauli& o) const
	{
		return x == o.x && z == o.z;
	}

	bool operator!=(const Pauli& o) const
	{
		return !(*this == o);
	}
};

template <typename Tv>
struct HamResult
{
	void* axs;	// xs 的 α 部分
	void* azs;	// zs 的 α 部分
	void* bxs;	// xs 的 β 部分
	void* bzs;	// zs 的 β 部分
	Tv* cs;		// Float64/ComplexF64
	size_t ncs; // cs 长度
};
