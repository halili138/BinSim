#pragma once
#include "space.hpp"

#include <fstream>
#include <string>
#include <vector>

inline void put(std::ofstream& f, const void* p, size_t n)
{
	f.write(static_cast<const char*>(p), std::streamsize(n));
	require(f.good(), "cache write failed");
}

inline void get(std::istream& f, void* p, size_t n)
{
	f.read(static_cast<char*>(p), std::streamsize(n));
	require(f.good(), "cache read failed (truncated file)");
}

template <class T>
void put_value(std::ofstream& f, const T& x)
{
	put(f, &x, sizeof(T));
}

template <class T>
T get_value(std::istream& f)
{
	T x{};
	get(f, &x, sizeof(T));
	return x;
}

inline void put_vector(std::ofstream& f, const auto& v)
{
	using T = typename std::decay_t<decltype(v)>::value_type;
	put_value<std::size_t>(f, v.size());
	if (!v.empty())
		put(f, v.data(), v.size() * sizeof(T));
}

template <class T>
std::vector<T> get_vector(std::istream& f, size_t maximum = SIZE_MAX)
{
	const std::size_t n = get_value<std::size_t>(f);
	require(n <= maximum, "cache vector exceeds expected length");
	std::vector<T> v(n);
	if (n)
		get(f, v.data(), n * sizeof(T));
	return v;
}

// Widen real Hamiltonian factors once while reading a complex execution plan.
template <class T>
void get_scalars(std::istream& f, T* data, size_t count, bool real_file)
{
	if constexpr (std::is_same_v<T, Complex>)
		if (real_file)
		{
			double buffer[512];
			while (count)
			{
				const auto n = std::min(count, std::size(buffer));
				get(f, buffer, n * sizeof(double));
				data = std::copy_n(buffer, n, data);
				count -= n;
			}
			return;
		}
	if (count)
		get(f, data, product(count, sizeof(T)));
}

inline int32_t order_code(const std::string& order)
{
	require(order == "aabb" || order == "abab", "invalid fermion order");
	return order == "aabb" ? 0 : 1;
}

inline std::string order_name(int32_t code)
{
	require(code == 0 || code == 1, "invalid fermion order code");
	return code == 0 ? "aabb" : "abab";
}

// Shared BSH space layout used by the unified cache.
inline void put_space(std::ofstream& f, const SpaceHeader& s)
{
	put_value<int32_t>(f, s.norb);
	put_value<int32_t>(f, s.na);
	put_value<int32_t>(f, s.nb);
	put_value<uint64_t>(f, s.physical_irreps);
	put_value<uint64_t>(f, s.sector);
	put_value<int32_t>(f, order_code(s.order));
	put_value<int32_t>(f, int32_t(s.qubits.kind));
	put_vector(f, s.a_physical);
	put_vector(f, s.b_physical);
	put_vector(f, s.a_virtual);
	put_vector(f, s.b_virtual);
}

inline SpaceHeader get_space_header(std::istream& f, bool has_mapping, bool has_virtual)
{
	const int norb			   = get_value<int32_t>(f);
	const int na			   = get_value<int32_t>(f);
	const int nb			   = get_value<int32_t>(f);
	const auto physical_irreps = get_value<uint64_t>(f);
	const auto sector		   = get_value<uint64_t>(f);
	const auto order		   = order_name(get_value<int32_t>(f));
	const auto mapping		   = has_mapping ? qubit_mapping(get_value<int32_t>(f)) : ham::Mapping::JW;
	require(norb > 0 && norb <= max_orbitals, "invalid cache orbital count");
	auto ap = get_vector<uint64_t>(f, norb);
	auto bp = get_vector<uint64_t>(f, norb);
	auto av = has_virtual ? get_vector<uint64_t>(f, norb) : std::vector<uint64_t>{};
	auto bv = has_virtual ? get_vector<uint64_t>(f, norb) : std::vector<uint64_t>{};
	return SpaceHeader(norb,
					   na,
					   nb,
					   physical_irreps,
					   sector,
					   order,
					   std::move(ap),
					   std::move(bp),
					   std::move(av),
					   std::move(bv),
					   mapping);
}

inline Space get_space(std::istream& f, bool has_mapping, bool has_virtual)
{
	return Space(get_space_header(f, has_mapping, has_virtual));
}
