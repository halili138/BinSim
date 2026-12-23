#pragma once
#include "ham.hpp"
#include "qubit_mapping.hpp"
#include "linalg.hpp"
#include <tuple>
#include <utility>

struct CompileOptions
{
	ham::Mapping mapping = ham::Mapping::JW;
	double jw_tol		 = 1e-12;
	double svd_tol		 = 1e-12;
	double factor_atol	 = 0;
	double basis_atol	 = 0;
	double basis_rtol	 = 64 * std::numeric_limits<double>::epsilon();

	void validate() const
	{
		qubit_mapping(int32_t(mapping));
		for (auto x : { jw_tol, svd_tol, factor_atol, basis_atol, basis_rtol })
			require(std::isfinite(x) && x >= 0, "invalid compiler tolerance");
	}
};

template <class T>
struct Integrals
{
	int norb				 = 0;
	int na					 = 0;
	int nb					 = 0;
	uint64_t physical_irreps = 1;
	std::vector<uint64_t> a_labels;
	std::vector<uint64_t> b_labels;
	std::string order = "aabb";
	double offset	  = 0;
	std::vector<T> h1;
	std::vector<T> h2;

	void validate() const
	{
		require(norb > 0 && norb <= max_orbitals, "supported orbital count is 1.." + std::to_string(max_orbitals));
		require(na >= 0 && nb >= 0 && na <= norb && nb <= norb, "invalid electron counts");
		require(order == "aabb" || order == "abab", "fermion_order must be aabb or abab");
		require(h1.size() == product(norb, norb) && h2.size() == product(h1.size(), h1.size()),
				"integral dimensions differ from norb");
		require(a_labels.size() == size_t(norb) && b_labels.size() == size_t(norb), "orbital label count mismatch");
		require(std::has_single_bit(physical_irreps), "physical_irreps must be a positive power of two");
		for (auto* ls : { &a_labels, &b_labels })
			for (auto x : *ls)
				require(x < physical_irreps, "physical label exceeds physical_irreps");
		require(std::isfinite(offset), "nonfinite energy offset");
		check_finite(h1);
		check_finite(h2);
		for (int p = 0; p < norb; ++p)
			for (int q = 0; q < norb; ++q)
				require(std::abs(h1[p + q * norb] - conjugate(h1[q + p * norb])) < 1e-10,
						"one-body integrals are not Hermitian");
		for (int p = 0; p < norb; ++p)
			for (int q = 0; q < norb; ++q)
				for (int r = 0; r < norb; ++r)
					for (int s = 0; s < norb; ++s)
					{
						auto at = [&](int i, int j, int k, int l)
						{ return h2[i + norb * (j + norb * (k + norb * l))]; };
						require(std::abs(at(p, q, r, s) - conjugate(at(s, r, q, p))) < 1e-10,
								"two-body integrals are not Hermitian");
					}
	}
};

template <class T>
struct Term
{
	Mask ax;
	Mask bx;
	Mask az;
	Mask bz;
	T value;
};

template <class T>
std::vector<Term<T>> mapped_hamiltonian(const Integrals<T>& in, double tol, ham::Mapping mapping)
{
	// The generic engine also handles integrals without molecular permutation symmetry.
	qubit_mapping(int32_t(mapping));
	auto r = ham::dispatch_parts<Mask, T, false, max_orbitals>(T(in.offset),
															   in.h1.data(),
															   in.h2.data(),
															   in.norb,
															   tol,
															   false,
															   in.order.c_str(),
															   ham::mapping_name(mapping));

	struct Owner
	{
		HamResult<T>& r;

		~Owner()
		{
			// The explicit array also compiles under nvcc's host front end, which
			// rejects a dependent static_cast inside a braced range-for.
			void* pointers[] = { r.axs, r.azs, r.bxs, r.bzs, static_cast<void*>(r.cs) };
			for (void* p : pointers)
				std::free(p);
		}
	} owner{ r };

	require(r.cs != nullptr, "mapped Hamiltonian construction failed");
	std::vector<Term<T>> result;
	result.reserve(r.ncs);
	for (size_t i = 0; i < r.ncs; ++i)
		result.push_back({ static_cast<Mask*>(r.axs)[i],
						   static_cast<Mask*>(r.bxs)[i],
						   static_cast<Mask*>(r.azs)[i],
						   static_cast<Mask*>(r.bzs)[i],
						   r.cs[i] });
	std::sort(result.begin(),
			  result.end(),
			  [](auto& a, auto& b) { return std::tie(a.ax, a.bx, a.az, a.bz) < std::tie(b.ax, b.bx, b.az, b.bz); });
	return result;
}

template <class T>
std::vector<Term<T>> jordan_wigner(const Integrals<T>& in, double tol)
{
	return mapped_hamiltonian(in, tol, ham::Mapping::JW);
}

template <class T>
void use_basis_coordinates(std::vector<Term<T>>& terms, const QubitMapping& mapping)
{
	if (mapping.kind == ham::Mapping::JW)
		return;
	for (auto& t : terms)
	{
		const auto p		 = mapping.coordinates({ mapping.join(t.az, t.bz), mapping.join(t.ax, t.bx) });
		std::tie(t.ax, t.bx) = mapping.split(p.x);
		std::tie(t.az, t.bz) = mapping.split(p.z);
	}
	std::sort(terms.begin(),
			  terms.end(),
			  [](const auto& a, const auto& b)
			  { return std::tie(a.ax, a.bx, a.az, a.bz) < std::tie(b.ax, b.bx, b.az, b.bz); });
}

template <class T>
struct Retained
{
	Mask ax = 0;
	Mask bx = 0;
	std::vector<Mask> az;
	std::vector<Mask> bz;
	Matrix<T> wa;
	Matrix<T> wb;
};

template <class T>
struct Compiled
{
	int norb = 0;
	std::string order;
	CompileOptions options;
	double discarded = 0;
	std::vector<Retained<T>> groups;
};

template <class X>
void sort_unique(std::vector<X>& x)
{
	std::sort(x.begin(), x.end());
	x.erase(std::unique(x.begin(), x.end()), x.end());
}

// 组内一次 SVD 的编译: 每组保留自己的 az/bz 与 wa/wb, 到此为止.
template <class T>
Compiled<T> compile(const Integrals<T>& in, const CompileOptions& o)
{
	in.validate();
	o.validate();
	Compiled<T> out;
	out.norb	= in.norb;
	out.order	= in.order;
	out.options = o;
	auto terms	= mapped_hamiltonian(in, o.jw_tol, o.mapping);
	use_basis_coordinates(terms, QubitMapping(in.norb, in.order, o.mapping));

	// 组之间互相独立, 先切出范围再并行做组内 SVD. 结果按组号回收,
	// 因此线程数不影响输出顺序和 discarded 的累加次序.
	std::vector<std::pair<size_t, size_t>> ranges;
	for (size_t begin = 0; begin < terms.size();)
	{
		size_t end = begin + 1;
		while (end < terms.size() && terms[end].ax == terms[begin].ax && terms[end].bx == terms[begin].bx)
			++end;
		ranges.emplace_back(begin, end);
		begin = end;
	}

	out.groups.resize(ranges.size());
	std::vector<double> dropped(ranges.size(), 0.0);
#pragma omp parallel for schedule(dynamic)
	for (int64_t k = 0; k < int64_t(ranges.size()); ++k)
	{
		const size_t begin = ranges[size_t(k)].first;
		const size_t end   = ranges[size_t(k)].second;
		Retained<T> g;
		g.ax = terms[begin].ax;
		g.bx = terms[begin].bx;
		for (size_t i = begin; i < end; ++i)
		{
			g.az.push_back(terms[i].az);
			g.bz.push_back(terms[i].bz);
		}
		sort_unique(g.az);
		sort_unique(g.bz);
		Matrix<T> m(g.az.size(), g.bz.size());
		for (size_t i = begin; i < end; ++i)
			m(std::lower_bound(g.az.begin(), g.az.end(), terms[i].az) - g.az.begin(),
			  std::lower_bound(g.bz.begin(), g.bz.end(), terms[i].bz) - g.bz.begin()) += terms[i].value;
		auto f		= svd(std::move(m));
		size_t rank = 0;
		double drop = 0;
		for (auto s : f.s)
		{
			if (s > o.svd_tol)
				++rank;
			else
				drop = std::hypot(drop, s);
		}
		dropped[size_t(k)] = drop;
		if (!rank)
			continue;
		g.wa = Matrix<T>(g.az.size(), rank);
		g.wb = Matrix<T>(g.bz.size(), rank);
		for (size_t j = 0; j < rank; ++j)
		{
			double w = std::sqrt(f.s[j]);
			for (size_t i = 0; i < g.az.size(); ++i)
				g.wa(i, j) = f.u(i, j) * w;
			for (size_t i = 0; i < g.bz.size(); ++i)
				g.wb(i, j) = f.vt(j, i) * w;
		}
		out.groups[size_t(k)] = std::move(g);
	}

	for (double drop : dropped)
		out.discarded = std::hypot(out.discarded, drop);
	std::erase_if(out.groups, [](const auto& group) { return group.wa.cols == 0; });
	return out;
}
