#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <omp.h>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER)
#define BINSIM_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define BINSIM_FORCE_INLINE inline __attribute__((always_inline))
#else
#define BINSIM_FORCE_INLINE inline
#endif

using uint8	 = uint8_t;
using uint16 = uint16_t;
using uint32 = uint32_t;
using uint64 = uint64_t;

using int8	= int8_t;
using int16 = int16_t;
using int32 = int32_t;
using int64 = int64_t;

using complexf64 = std::complex<double>;

#pragma omp declare reduction(+ : std::complex<double> : omp_out += omp_in)                                            \
	initializer(omp_priv = std::complex<double>(0.0, 0.0))

BINSIM_FORCE_INLINE constexpr int popcnt(uint8 v)
{
	return std::popcount(v);
}

BINSIM_FORCE_INLINE constexpr int popcnt(uint16 v)
{
	return std::popcount(v);
}

BINSIM_FORCE_INLINE constexpr int popcnt(uint32 v)
{
	return std::popcount(v);
}

BINSIM_FORCE_INLINE constexpr int popcnt(uint64 v)
{
	return std::popcount(v);
}

template <typename T>
BINSIM_FORCE_INLINE constexpr T math_conj(const T& x)
{
	if constexpr (std::is_arithmetic_v<T>)
	{
		return x;
	}
	else
	{
		return std::conj(x);
	}
}

template <typename T>
BINSIM_FORCE_INLINE constexpr int64 find_index(const T* arr, int64 len, T val)
{
	const T* it = std::lower_bound(arr, arr + len, val);
	if (it != arr + len && *it == val)
	{
		return std::distance(arr, it);
	}
	return -1;
}

template <typename T>
BINSIM_FORCE_INLINE constexpr int64 get_string_sym(T str, const int64* orbsym)
{
	int64 sym = 0;
	int64 pos = 0;
	while (str > 0)
	{
		if (str & 1)
		{
			sym ^= *(orbsym + pos);
		}
		str >>= 1;
		++pos;
	}
	return sym;
}

template <typename T>
BINSIM_FORCE_INLINE constexpr T next_combination(T v)
{
	if (v == 0)
		return 0;
	T c = (v & -v);
	T r = v + c;
	return (((r ^ v) >> 2) / c) | r;
}

template <typename Ti>
BINSIM_FORCE_INLINE constexpr Ti get_zero();

template <>
BINSIM_FORCE_INLINE constexpr uint8 get_zero<uint8>()
{
	return 0;
}

template <>
BINSIM_FORCE_INLINE constexpr uint16 get_zero<uint16>()
{
	return 0;
}

template <>
BINSIM_FORCE_INLINE constexpr uint32 get_zero<uint32>()
{
	return 0;
}

template <>
BINSIM_FORCE_INLINE constexpr uint64 get_zero<uint64>()
{
	return 0;
}

template <typename Ti>
BINSIM_FORCE_INLINE constexpr Ti get_one();

template <>
BINSIM_FORCE_INLINE constexpr uint8 get_one<uint8>()
{
	return 1;
}

template <>
BINSIM_FORCE_INLINE constexpr uint16 get_one<uint16>()
{
	return 1;
}

template <>
BINSIM_FORCE_INLINE constexpr uint32 get_one<uint32>()
{
	return 1;
}

template <>
BINSIM_FORCE_INLINE constexpr uint64 get_one<uint64>()
{
	return 1;
}

BINSIM_FORCE_INLINE constexpr uint64 fold_for_hash(uint8 v)
{
	return v;
}

BINSIM_FORCE_INLINE constexpr uint64 fold_for_hash(uint16 v)
{
	return v;
}

BINSIM_FORCE_INLINE constexpr uint64 fold_for_hash(uint32 v)
{
	return v;
}

BINSIM_FORCE_INLINE constexpr uint64 fold_for_hash(uint64 v)
{
	return v;
}
