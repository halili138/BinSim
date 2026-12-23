#pragma once

#include "types.hpp"
#include <ankerl/unordered_dense.h>
#include <bit>
#include <complex>
#include <cstdint>
#include <functional>
#include <immintrin.h>
#include <type_traits>
#include <utility>

using uint128 = __uint128_t;

struct uint256
{
	uint128 lo;
	uint128 hi;

	uint256 operator<<(int p) const
	{
		if (p == 0)
			return *this;
		if (p < 128)
			return { lo << p, (hi << p) | (lo >> (128 - p)) };
		return { 0, lo << (p - 128) };
	}

	uint256 operator>>(int p) const
	{
		if (p == 0)
			return *this;
		if (p < 128)
			return { (lo >> p) | (hi << (128 - p)), hi >> p };
		return { hi >> (p - 128), 0 };
	}

	uint256 operator|(const uint256& o) const
	{
		return { lo | o.lo, hi | o.hi };
	}

	uint256 operator~() const
	{
		return { ~lo, ~hi };
	}

	uint256 operator^(const uint256& o) const
	{
		return { lo ^ o.lo, hi ^ o.hi };
	}

	uint256 operator&(const uint256& o) const
	{
		return { lo & o.lo, hi & o.hi };
	}

	bool operator==(const uint256& o) const
	{
		return lo == o.lo && hi == o.hi;
	}

	bool operator!=(const uint256& o) const
	{
		return lo != o.lo || hi != o.hi;
	}

	bool operator<(const uint256& o) const
	{
		if (hi != o.hi)
			return hi < o.hi;
		return lo < o.lo;
	}

	bool operator>(const uint256& o) const
	{
		return o < *this;
	}

	bool operator<=(const uint256& o) const
	{
		return !(*this > o);
	}

	bool operator>=(const uint256& o) const
	{
		return !(*this < o);
	}

	uint256 operator-(const uint256& o) const
	{
		if (lo < o.lo)
			return { lo - o.lo, hi - o.hi - 1UL };
		return { lo - o.lo, hi - o.hi };
	}
};

BINSIM_FORCE_INLINE constexpr int popcnt(uint128 v)
{
	return std::popcount(static_cast<uint64>(v >> 64)) + std::popcount(static_cast<uint64>(v));
}

BINSIM_FORCE_INLINE constexpr int popcnt(const uint256& v)
{
	return popcnt(v.lo) + popcnt(v.hi);
}

BINSIM_FORCE_INLINE uint64 extract_bits(uint64 bits, uint64 mask)
{
	return _pext_u64(bits, mask);
}

BINSIM_FORCE_INLINE uint128 extract_bits(uint128 bits, uint128 mask)
{
	const auto low = uint64(mask);
	return (uint128(extract_bits(uint64(bits >> 64), uint64(mask >> 64))) << popcnt(low))
		 | extract_bits(uint64(bits), low);
}

BINSIM_FORCE_INLINE uint64 deposit_bits(uint64 bits, uint64 mask)
{
	return _pdep_u64(bits, mask);
}

BINSIM_FORCE_INLINE uint128 deposit_bits(uint128 bits, uint128 mask)
{
	const auto low = uint64(mask);
	return (uint128(deposit_bits(uint64(bits >> popcnt(low)), uint64(mask >> 64))) << 64)
		 | deposit_bits(uint64(bits), low);
}

BINSIM_FORCE_INLINE uint32 zip_even_bit_bmi2(uint64 v)
{
	return static_cast<uint32>(_pext_u64(v, 0x5555555555555555ULL));
}

BINSIM_FORCE_INLINE uint64 zip_even_bit_bmi2(uint128 v)
{
	uint64 lo	  = static_cast<uint64>(v);
	uint64 hi	  = static_cast<uint64>(v >> 64);
	uint64 res_lo = _pext_u64(lo, 0x5555555555555555ULL);
	uint64 res_hi = _pext_u64(hi, 0x5555555555555555ULL);
	return (res_hi << 32) | res_lo;
}

BINSIM_FORCE_INLINE uint128 zip_even_bit_bmi2(const uint256& v)
{
	uint64 res_lo = zip_even_bit_bmi2(v.lo);
	uint64 res_hi = zip_even_bit_bmi2(v.hi);
	return (static_cast<uint128>(res_hi) << 64) | res_lo;
}

BINSIM_FORCE_INLINE uint32 zip_odd_bit_bmi2(uint64 v)
{
	return static_cast<uint32>(_pext_u64(v, 0xAAAAAAAAAAAAAAAAULL));
}

BINSIM_FORCE_INLINE uint64 zip_odd_bit_bmi2(uint128 v)
{
	uint64 lo	  = static_cast<uint64>(v);
	uint64 hi	  = static_cast<uint64>(v >> 64);
	uint64 res_lo = _pext_u64(lo, 0xAAAAAAAAAAAAAAAAULL);
	uint64 res_hi = _pext_u64(hi, 0xAAAAAAAAAAAAAAAAULL);
	return (res_hi << 32) | res_lo;
}

BINSIM_FORCE_INLINE uint128 zip_odd_bit_bmi2(const uint256& v)
{
	uint64 res_lo = zip_odd_bit_bmi2(v.lo);
	uint64 res_hi = zip_odd_bit_bmi2(v.hi);
	return (static_cast<uint128>(res_hi) << 64) | res_lo;
}

BINSIM_FORCE_INLINE uint64 uzip_even_bit_bmi2(uint32 v)
{
	return _pdep_u64(static_cast<uint64>(v), 0x5555555555555555ULL);
}

BINSIM_FORCE_INLINE uint128 uzip_even_bit_bmi2(uint64 v)
{
	uint64 lo	  = v & 0xFFFFFFFFULL;
	uint64 hi	  = v >> 32;
	uint64 res_lo = _pdep_u64(lo, 0x5555555555555555ULL);
	uint64 res_hi = _pdep_u64(hi, 0x5555555555555555ULL);
	return (static_cast<uint128>(res_hi) << 64) | res_lo;
}

BINSIM_FORCE_INLINE uint256 uzip_even_bit_bmi2(uint128 v)
{
	uint128 res_lo = uzip_even_bit_bmi2(static_cast<uint64>(v));
	uint128 res_hi = uzip_even_bit_bmi2(static_cast<uint64>(v >> 64));
	return { res_lo, res_hi };
}

BINSIM_FORCE_INLINE uint64 uzip_odd_bit_bmi2(uint32 v)
{
	return _pdep_u64(static_cast<uint64>(v), 0xAAAAAAAAAAAAAAAAULL);
}

BINSIM_FORCE_INLINE uint128 uzip_odd_bit_bmi2(uint64 v)
{
	uint64 lo	  = v & 0xFFFFFFFFULL;
	uint64 hi	  = v >> 32;
	uint64 res_lo = _pdep_u64(lo, 0xAAAAAAAAAAAAAAAAULL);
	uint64 res_hi = _pdep_u64(hi, 0xAAAAAAAAAAAAAAAAULL);
	return (static_cast<uint128>(res_hi) << 64) | res_lo;
}

BINSIM_FORCE_INLINE uint256 uzip_odd_bit_bmi2(uint128 v)
{
	uint128 res_lo = uzip_odd_bit_bmi2(static_cast<uint64>(v));
	uint128 res_hi = uzip_odd_bit_bmi2(static_cast<uint64>(v >> 64));
	return { res_lo, res_hi };
}

BINSIM_FORCE_INLINE constexpr int ctz_gen(uint32 v)
{
	return __builtin_ctz(v);
}

BINSIM_FORCE_INLINE constexpr int ctz_gen(uint64 v)
{
	return __builtin_ctzll(v);
}

BINSIM_FORCE_INLINE constexpr int ctz_gen(uint128 v)
{
	uint64 lo = static_cast<uint64>(v);
	uint64 hi = static_cast<uint64>(v >> 64);
	return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll(hi);
}

template <typename Ti>
BINSIM_FORCE_INLINE constexpr Ti get_zero();

template <>
BINSIM_FORCE_INLINE constexpr uint128 get_zero<uint128>()
{
	return 0;
}

template <>
BINSIM_FORCE_INLINE constexpr uint256 get_zero<uint256>()
{
	return { 0, 0 };
}

template <typename Ti>
BINSIM_FORCE_INLINE constexpr Ti get_one();

template <>
BINSIM_FORCE_INLINE constexpr uint128 get_one<uint128>()
{
	return 1;
}

template <>
BINSIM_FORCE_INLINE constexpr uint256 get_one<uint256>()
{
	return { 1, 0 };
}

template <typename T>
struct half_width;

template <typename T>
struct double_width;

#define BINSIM_WIDTH_PAIR(Narrow, Wide)                                                                                \
	template <>                                                                                                        \
	struct half_width<Wide>                                                                                            \
	{                                                                                                                  \
		using type = Narrow;                                                                                           \
	};                                                                                                                 \
	template <>                                                                                                        \
	struct double_width<Narrow>                                                                                        \
	{                                                                                                                  \
		using type = Wide;                                                                                             \
	}

BINSIM_WIDTH_PAIR(uint8, uint16);
BINSIM_WIDTH_PAIR(uint16, uint32);
BINSIM_WIDTH_PAIR(uint32, uint64);
BINSIM_WIDTH_PAIR(uint64, uint128);
BINSIM_WIDTH_PAIR(uint128, uint256);

#undef BINSIM_WIDTH_PAIR

template <typename T>
using half_width_t = typename half_width<T>::type;

template <typename T>
using double_width_t = typename double_width<T>::type;

BINSIM_FORCE_INLINE constexpr uint64 fold_for_hash(uint128 v)
{
	return static_cast<uint64>(v >> 64) ^ static_cast<uint64>(v);
}

BINSIM_FORCE_INLINE constexpr uint64 fold_for_hash(const uint256& v)
{
	return fold_for_hash(v.hi) ^ fold_for_hash(v.lo);
}

BINSIM_FORCE_INLINE constexpr uint32 mix_hash(uint64 h)
{
	h ^= h >> 30;
	h *= 0xbf58476d1ce4e5b9ULL;
	h ^= h >> 27;
	h *= 0x94d049bb133111ebULL;
	h ^= h >> 31;
	return static_cast<uint32>(h);
}

template <>
struct std::hash<__uint128_t>
{
	std::size_t operator()(__uint128_t const& x) const noexcept
	{
		return fold_for_hash(x);
	}
};

template <>
struct std::hash<uint256>
{
	std::size_t operator()(uint256 const& x) const noexcept
	{
		return fold_for_hash(x);
	}
};

template <>
struct ankerl::unordered_dense::hash<__uint128_t>
{
	using is_avalanching = void;

	auto operator()(__uint128_t const& x) const noexcept -> uint64_t
	{
		return ankerl::unordered_dense::hash<std::pair<uint64, uint64>>{}({ uint64(x), uint64(x >> 64) });
	}
};

template <>
struct ankerl::unordered_dense::hash<uint256>
{
	using is_avalanching = void;

	auto operator()(uint256 const& x) const noexcept -> uint64_t
	{
		return fold_for_hash(x);
	}
};
