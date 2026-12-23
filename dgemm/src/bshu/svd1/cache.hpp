#pragma once
#include "compiler.hpp"
#include "bshu/cache_io.hpp"
#include "bshu/ham_cache.hpp"

#include <fstream>
#include <string>
#include <vector>

// 两级缓存的二进制格式 (小端):
//   integrals: 魔数 BSI1 + 体系元数据 + h1/h2
//   ham:       魔数 BSHU + Space 元数据 + 每组一次 SVD 的因子

inline constexpr uint32_t integrals_magic = 0x31495342; // "BSI1"

inline constexpr int32_t version = 1;

inline constexpr int32_t complex_integrals_version = 2;

template <class T>
void write_integrals(const std::string& path, const Integrals<T>& in)
{
	std::ofstream f(path, std::ios::binary);
	require(f.good(), "cannot open " + path);
	put_value<uint32_t>(f, integrals_magic);
	static_assert(std::is_same_v<T, double> || std::is_same_v<T, Complex>);
	put_value<int32_t>(f, std::is_same_v<T, double> ? version : complex_integrals_version);
	put_value<int32_t>(f, in.norb);
	put_value<int32_t>(f, in.na);
	put_value<int32_t>(f, in.nb);
	put_value<uint64_t>(f, in.physical_irreps);
	put_value<int32_t>(f, order_code(in.order));
	put_value<double>(f, in.offset);
	put_vector(f, in.a_labels);
	put_vector(f, in.b_labels);
	put_vector(f, in.h1);
	put_vector(f, in.h2);
}

inline int32_t integral_version(std::ifstream& f, const std::string& path)
{
	require(f.good(), "cannot open " + path);
	require(get_value<uint32_t>(f) == integrals_magic, "not an integrals cache: " + path);
	const auto v = get_value<int32_t>(f);
	require(v == version || v == complex_integrals_version, "unsupported integrals cache version");
	return v;
}

template <class T>
Integrals<T> read_integral_payload(std::ifstream& f)
{
	Integrals<T> in;
	in.norb			   = get_value<int32_t>(f);
	in.na			   = get_value<int32_t>(f);
	in.nb			   = get_value<int32_t>(f);
	in.physical_irreps = get_value<uint64_t>(f);
	in.order		   = order_name(get_value<int32_t>(f));
	in.offset		   = get_value<double>(f);
	in.a_labels		   = get_vector<uint64_t>(f);
	in.b_labels		   = get_vector<uint64_t>(f);
	in.h1			   = get_vector<T>(f);
	in.h2			   = get_vector<T>(f);
	return in;
}

inline Integrals<double> read_integrals(const std::string& path)
{
	std::ifstream f(path, std::ios::binary);
	require(integral_version(f, path) == version, "complex integral cache requires complex execution");
	return read_integral_payload<double>(f);
}

template <class F>
auto visit_integrals(const std::string& path, F&& run)
{
	std::ifstream f(path, std::ios::binary);
	if (integral_version(f, path) == complex_integrals_version)
		return run(read_integral_payload<Complex>(f));
	return run(read_integral_payload<double>(f));
}

template <class T, class SpaceType = Space>
struct TypedHamCache
{
	SpaceType space;
	Compiled<T> compiled;
};

using HamCache = TypedHamCache<double>;

// Optional metadata after the factor payload. Older BSH files imply zero weights.
// Factor layout and scalar tags are unchanged, so existing readers still apply H.
inline constexpr uint32_t ham_penalties_magic = 0x31505342; // "BSP1"

inline void put_ham_penalties(std::ofstream& f, const ham::Penalties& p, const SpaceHeader& s)
{
	if (!p.enabled())
		return;
	require(p == p.resolved(s.norb, s.na, s.nb), "invalid Hamiltonian penalty metadata");
	put_value<uint32_t>(f, ham_penalties_magic);
	put_value<double>(f, p.n);
	put_value<double>(f, p.s2);
	put_value<double>(f, p.sz);
	put_value<int32_t>(f, p.two_s);
}

inline ham::Penalties get_ham_penalties(std::ifstream& f, const SpaceHeader& s)
{
	if (f.peek() == std::char_traits<char>::eof())
		return {};
	require(get_value<uint32_t>(f) == ham_penalties_magic, "invalid Hamiltonian penalty metadata tag");
	const ham::Penalties p{ get_value<double>(f), get_value<double>(f), get_value<double>(f), get_value<int32_t>(f) };
	require(p.enabled() && p == p.resolved(s.norb, s.na, s.nb), "invalid Hamiltonian penalty metadata");
	return p;
}

// Read an integral payload, widening real data when a complex execution asks for it.
template <class T>
Integrals<T> read_integral_payload_as(std::ifstream& f, bool real_file)
{
	if constexpr (std::is_same_v<T, Complex>)
		if (real_file)
		{
			auto real = read_integral_payload<double>(f);
			Integrals<T> out;
			out.norb			= real.norb;
			out.na				= real.na;
			out.nb				= real.nb;
			out.physical_irreps = real.physical_irreps;
			out.a_labels		= std::move(real.a_labels);
			out.b_labels		= std::move(real.b_labels);
			out.order			= std::move(real.order);
			out.offset			= real.offset;
			out.h1.reserve(real.h1.size());
			for (auto x : real.h1)
				out.h1.emplace_back(x);
			out.h2.reserve(real.h2.size());
			for (auto x : real.h2)
				out.h2.emplace_back(x);
			return out;
		}
	return read_integral_payload<T>(f);
}

// Unified BSH cache reader: collect the complete SVD1 group set.
template <class T, class SpaceType = Space>
TypedHamCache<T, SpaceType> read_unified_ham(const std::string& path)
{
	auto file = read_ham_file<T>(path, ham_space | ham_options | ham_svd1, true);
	TypedHamCache<T, SpaceType> out{ SpaceType(std::move(file.space)), {} };
	auto& c		= out.compiled;
	c.norb		= out.space.norb;
	c.order		= out.space.order;
	c.options	= file.options;
	c.request	= std::move(file.request);
	c.id		= std::move(file.id);
	c.discarded = file.discarded;
	for (auto* part : { &file.diagonal, &file.pure, &file.mixed })
		if (*part)
			for (auto& g : **part)
				c.groups.push_back(std::move(g));
	return out;
}

template <class T = double, class SpaceType = Space>
TypedHamCache<T, SpaceType> read_ham(const std::string& path)
{
	static_assert(std::is_same_v<T, double> || std::is_same_v<T, Complex>);
	require(ham_file_magic_of(path) == ham_file_magic, "not a unified ham cache: " + path);
	return read_unified_ham<T, SpaceType>(path);
}
