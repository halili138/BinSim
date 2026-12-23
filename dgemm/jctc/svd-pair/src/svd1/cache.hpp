#pragma once
#include "svd1/compiler.hpp"
#include "cache_io.hpp"

#include <fstream>
#include <string>
#include <vector>

// 两级缓存的二进制格式 (小端):
//   integrals: 魔数 BSI1 + 体系元数据 + h1/h2
//   ham:       魔数 BSH1 + Space 元数据 + 每组一次 SVD 的因子

inline constexpr uint32_t integrals_magic = 0x31495342; // "BSI1"
inline constexpr uint32_t ham_magic		  = 0x31485342; // "BSH1"
inline constexpr int32_t version		  = 1;
inline constexpr int32_t ham_version	  = 3;

inline void write_integrals(const std::string& path, const Integrals<double>& in)
{
	std::ofstream f(path, std::ios::binary);
	require(f.good(), "cannot open " + path);
	put_value<uint32_t>(f, integrals_magic);
	put_value<int32_t>(f, version);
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

inline Integrals<double> read_integrals(const std::string& path)
{
	std::ifstream f(path, std::ios::binary);
	require(f.good(), "cannot open " + path);
	require(get_value<uint32_t>(f) == integrals_magic, "not an integrals cache: " + path);
	require(get_value<int32_t>(f) == version, "unsupported integrals cache version");
	Integrals<double> in;
	in.norb			   = get_value<int32_t>(f);
	in.na			   = get_value<int32_t>(f);
	in.nb			   = get_value<int32_t>(f);
	in.physical_irreps = get_value<uint64_t>(f);
	in.order		   = order_name(get_value<int32_t>(f));
	in.offset		   = get_value<double>(f);
	in.a_labels		   = get_vector<uint64_t>(f);
	in.b_labels		   = get_vector<uint64_t>(f);
	in.h1			   = get_vector<double>(f);
	in.h2			   = get_vector<double>(f);
	return in;
}

struct HamCache
{
	Space space;
	Compiled<double> compiled;
};

inline void write_ham(const std::string& path, const Space& s, const Compiled<double>& c)
{
	require(s.norb == c.norb && s.order == c.order && s.qubits.kind == c.options.mapping,
			"space and Hamiltonian encoding differ");
	std::ofstream f(path, std::ios::binary);
	require(f.good(), "cannot open " + path);
	put_value<uint32_t>(f, ham_magic);
	put_value<int32_t>(f, ham_version);
	put_space(f, s);
	put_value<double>(f, c.discarded);
	put_value<uint64_t>(f, uint64_t(c.groups.size()));
	for (auto& g : c.groups)
	{
		put_value<uint64_t>(f, g.ax);
		put_value<uint64_t>(f, g.bx);
		put_value<int32_t>(f, int32_t(g.wa.cols));
		put_vector(f, g.az);
		put_vector(f, g.bz);
		put_vector(f, g.wa.data);
		put_vector(f, g.wb.data);
	}
}

inline HamCache read_ham(const std::string& path)
{
	std::ifstream f(path, std::ios::binary);
	require(f.good(), "cannot open " + path);
	require(get_value<uint32_t>(f) == ham_magic, "not a ham cache: " + path);
	const auto stored_version = get_value<int32_t>(f);
	require(stored_version >= 1 && stored_version <= ham_version, "unsupported ham cache version");
	HamCache out{ get_space(f, stored_version >= 2, stored_version >= 3), {} };
	out.compiled.norb			 = out.space.norb;
	out.compiled.order			 = out.space.order;
	out.compiled.options.mapping = out.space.qubits.kind;
	out.compiled.discarded		 = get_value<double>(f);
	const uint64_t ngroups		 = get_value<uint64_t>(f);
	out.compiled.groups.reserve(ngroups);
	for (uint64_t i = 0; i < ngroups; ++i)
	{
		Retained<double> g;
		g.ax			   = get_value<uint64_t>(f);
		g.bx			   = get_value<uint64_t>(f);
		const int32_t rank = get_value<int32_t>(f);
		g.az			   = get_vector<Mask>(f);
		g.bz			   = get_vector<Mask>(f);
		auto wa			   = get_vector<double>(f);
		auto wb			   = get_vector<double>(f);
		require(rank >= 1 && wa.size() == g.az.size() * size_t(rank) && wb.size() == g.bz.size() * size_t(rank),
				"inconsistent ham cache group");
		g.wa = Matrix<double>(g.az.size(), size_t(rank));
		g.wb = Matrix<double>(g.bz.size(), size_t(rank));
		std::copy(wa.begin(), wa.end(), g.wa.data.begin());
		std::copy(wb.begin(), wb.end(), g.wb.data.begin());
		out.compiled.groups.push_back(std::move(g));
	}
	return out;
}
