#pragma once
#include "aligned_allocator.hpp"
#include "bit.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <openssl/evp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef BINSIM_SCI_MASK128
using Mask = uint128;
#else
using Mask = uint64_t;
#endif
using QubitMask						   = double_width_t<Mask>;
inline constexpr int orbital_mask_bits = 8 * sizeof(Mask);
inline constexpr int max_orbitals	   = orbital_mask_bits - 1;
using Complex						   = std::complex<double>;

// Avoid allocating a diagnostic string on successful checks inside parallel loops.
inline constexpr void require(bool ok, const char* message)
{
	if (!ok)
		throw std::runtime_error(message);
}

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

struct Digest
{
	std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{ EVP_MD_CTX_new(), EVP_MD_CTX_free };

	Digest()
	{
		require(std::endian::native == std::endian::little, "cache encoding requires little-endian host");
		require(bool(ctx) && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "SHA-256 initialization failed");
	}

	void bytes(const void* p, size_t n)
	{
		require(EVP_DigestUpdate(ctx.get(), p, n) == 1, "SHA-256 update failed");
	}

	void add(uint64_t x)
	{
		bytes(&x, sizeof(x));
	}

#ifdef BINSIM_SCI_MASK128
	void add(Mask x)
	{
		bytes(&x, sizeof(x));
	}
#endif

	void add(int x)
	{
		add(uint64_t(x));
	}

	void add(double x)
	{
		bytes(&x, sizeof(x));
	}

	void add(const std::string& s)
	{
		add(uint64_t(s.size()));
		bytes(s.data(), s.size());
	}

	template <class T, class Allocator>
	void add(const std::vector<T, Allocator>& v)
	{
		add(uint64_t(v.size()));
		bytes(v.data(), product(v.size(), sizeof(T)));
	}

	template <class T>
	void add(const Matrix<T>& m)
	{
		add(uint64_t(m.rows));
		add(uint64_t(m.cols));
		add(m.data);
	}

	std::string finish()
	{
		unsigned char out[32];
		unsigned n = 0;
		require(EVP_DigestFinal_ex(ctx.get(), out, &n) == 1 && n == 32, "SHA-256 finalization failed");
		std::ostringstream s;
		for (auto x : out)
			s << std::hex << std::setw(2) << std::setfill('0') << unsigned(x);
		return s.str();
	}
};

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

template <class T>
constexpr std::string scalar_name()
{
	if constexpr (std::is_same_v<T, double>)
		return "f64";
	else
		return "c128";
}
