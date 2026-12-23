#pragma once
#include "aligned_allocator.hpp"
#include "bit.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Mask							   = uint64_t;
using QubitMask						   = double_width_t<Mask>;
inline constexpr int orbital_mask_bits = 8 * sizeof(Mask);
inline constexpr int max_orbitals	   = orbital_mask_bits - 1;
using Complex						   = std::complex<double>;

inline constexpr void require(bool ok, const std::string& message)
{
	if (!ok)
		throw std::runtime_error(message);
}

inline constexpr size_t product(size_t a, size_t b)
{
	require(!b || a <= size_t(INT64_MAX) / b, "array dimension overflow");
	return a * b;
}

template <class T>
constexpr T conjugate(T x)
{
	if constexpr (std::is_same_v<T, double>)
		return x;
	else
		return std::conj(x);
}

template <class T>
bool finite_value(T x)
{
	return std::isfinite(std::real(x)) && std::isfinite(std::imag(x));
}

template <class T>
constexpr double square(T x)
{
	if constexpr (std::is_same_v<T, double>)
		return x * x;
	else
		return std::norm(x);
}

template <class T, class Allocator>
void check_finite(const std::vector<T, Allocator>& v)
{
	for (auto x : v)
		require(finite_value(x), "nonfinite numerical payload");
}

template <class T>
struct Matrix
{
	size_t rows = 0;
	size_t cols = 0;
	AlignedVector<T> data;
	Matrix() = default;

	Matrix(size_t r, size_t c) : rows(r), cols(c), data(product(r, c))
	{}

	T& operator()(size_t i, size_t j)
	{
		return data[i + j * rows];
	}

	const T& operator()(size_t i, size_t j) const
	{
		return data[i + j * rows];
	}
};

template <class T>
double frobenius(const Matrix<T>& m)
{
	double s = 0;
	for (auto x : m.data)
		s += square(x);
	return std::sqrt(s);
}

inline constexpr uint64_t label(Mask s, const std::vector<uint64_t>& labels)
{
	uint64_t g = 0;
	while (s)
	{
		auto p = ctz_gen(s);
		g ^= labels[p];
		s &= s - 1;
	}
	return g;
}

inline constexpr int kind(Mask a, Mask b)
{
	return a ? (b ? 3 : 1) : (b ? 2 : 0);
}
