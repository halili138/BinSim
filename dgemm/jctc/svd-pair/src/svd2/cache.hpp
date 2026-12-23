#pragma once
#include "svd1/cache.hpp"
#include "svd2/compiler.hpp"

// Local BSH2 cache: reuse BSI1 input and binary I/O, without an HDF5 dependency.
// This is separate from BSH0/BSH1 and from the upstream HDF5 format.
namespace svd2
{
	inline constexpr uint32_t ham_magic	   = 0x32485342; // "BSH2"
	inline constexpr int32_t cache_version = orbital_mask_bits == 64 ? 2 : 3;

	template <class T, class SpaceType = Space>
	struct HamCache
	{
		SpaceType space;
		Compiled<T> compiled;
	};

	template <class T>
	void put_matrix(std::ofstream& f, const Matrix<T>& m)
	{
		put_value<uint64_t>(f, m.rows);
		put_value<uint64_t>(f, m.cols);
		put_vector(f, m.data);
	}

	// Charge large resident arrays before allocation, including the temporary validation keys.
	struct ReadBudget
	{
		size_t limit, used = 0;

		void charge(size_t n, size_t width)
		{
			auto bytes = product(n, width);
			require(bytes <= limit - used, "BSH2 payload exceeds the memory budget");
			used += bytes;
		}

		template <class T>
		std::vector<T> vector(std::ifstream& f)
		{
			size_t n = get_value<uint64_t>(f);
			charge(n, sizeof(T));
			std::vector<T> v(n);
			if (n)
				get(f, v.data(), n * sizeof(T));
			return v;
		}

		template <class T>
		Matrix<T> matrix(std::ifstream& f)
		{
			const auto rows = get_value<uint64_t>(f), cols = get_value<uint64_t>(f);
			size_t n = product(rows, cols);
			require(get_value<uint64_t>(f) == n, "inconsistent SVD2 matrix payload");
			charge(n, sizeof(T));
			Matrix<T> m(rows, cols);
			if (n)
				get(f, m.data.data(), n * sizeof(T));
			return m;
		}
	};

	template <class T>
	void write_ham(const std::string& path, const SpaceHeader& s, const Compiled<T>& h)
	{
		static_assert(std::is_same_v<T, double> || std::is_same_v<T, Complex>);
		validate(h);
		require(s.norb == h.norb && s.order == h.order && s.qubits.kind == h.options.mapping,
				"SVD2 space and Hamiltonian encoding differ");
		std::ofstream f(path, std::ios::binary);
		require(f.good(), "cannot open " + path);
		put_value<uint32_t>(f, ham_magic);
		put_value<int32_t>(f, cache_version);
		put_value<int32_t>(f, std::is_same_v<T, double> ? 0 : 1);
		put_space(f, s);
		for (auto x : { h.options.jw_tol,
						h.options.svd_tol,
						h.options.factor_atol,
						h.options.basis_atol,
						h.options.basis_rtol,
						h.discarded,
						h.clearing,
						h.shared_error })
			put_value<double>(f, x);
		put_value<uint64_t>(f, h.diagonal.size());
		for (const auto& g : h.diagonal)
		{
			put_vector(f, g.az);
			put_vector(f, g.bz);
			put_matrix(f, g.wa);
			put_matrix(f, g.wb);
		}
		for (const auto* factors : { &h.alpha, &h.beta })
		{
			put_value<uint64_t>(f, factors->size());
			for (const auto& factor : *factors)
			{
				put_value<Mask>(f, factor.mask);
				put_value<int32_t>(f, factor.kind);
				put_vector(f, factor.zs);
				put_matrix(f, factor.q);
			}
		}
		put_value<uint64_t>(f, h.groups.size());
		for (const auto& g : h.groups)
		{
			put_value<Mask>(f, g.ax);
			put_value<Mask>(f, g.bx);
			put_value<uint64_t>(f, g.ai);
			put_value<uint64_t>(f, g.bi);
			put_matrix(f, g.core);
		}
		f.close();
		require(f.good(), "SVD2 cache write failed");
	}

	template <class T = double, class SpaceType = Space>
	HamCache<T, SpaceType> read_ham(const std::string& path, size_t limit = SIZE_MAX, size_t* resident = nullptr)
	{
		static_assert(std::is_same_v<T, double> || std::is_same_v<T, Complex>);
		std::ifstream f(path, std::ios::binary);
		require(f.good(), "cannot open " + path);
		require(get_value<uint32_t>(f) == ham_magic, "not an SVD2 ham cache: " + path);
		const auto stored_version = get_value<int32_t>(f);
		require(stored_version == cache_version || (cache_version == 2 && stored_version == 1),
				"unsupported SVD2 cache version for this orbital mask width");
		require(get_value<int32_t>(f) == (std::is_same_v<T, double> ? 0 : 1), "SVD2 cache scalar type mismatch");
		HamCache<T, SpaceType> out{ SpaceType(get_space_header(f, stored_version >= 2, true)), {} };
		auto& h				  = out.compiled;
		h.norb				  = out.space.norb;
		h.order				  = out.space.order;
		h.options.mapping	  = out.space.qubits.kind;
		h.options.jw_tol	  = get_value<double>(f);
		h.options.svd_tol	  = get_value<double>(f);
		h.options.factor_atol = get_value<double>(f);
		h.options.basis_atol  = get_value<double>(f);
		h.options.basis_rtol  = get_value<double>(f);
		h.discarded			  = get_value<double>(f);
		h.clearing			  = get_value<double>(f);
		h.shared_error		  = get_value<double>(f);
		ReadBudget budget{ limit };
		budget.charge(1, sizeof(out));
		budget.charge(out.space.norb, 4 * sizeof(uint64_t));
		if (out.space.qubits.kind != ham::Mapping::JW)
			budget.charge(out.space.norb, 4 * sizeof(QubitMask));
		const auto nd = get_value<uint64_t>(f);
		require(nd <= 1, "duplicate diagonal group");
		budget.charge(nd, sizeof(Retained<T>));
		h.diagonal.reserve(nd);
		for (uint64_t i = 0; i < nd; ++i)
		{
			Retained<T> g;
			g.az = budget.vector<Mask>(f);
			g.bz = budget.vector<Mask>(f);
			g.wa = budget.matrix<T>(f);
			g.wb = budget.matrix<T>(f);
			h.diagonal.push_back(std::move(g));
		}
		for (auto* factors : { &h.alpha, &h.beta })
		{
			const auto count = get_value<uint64_t>(f);
			budget.charge(count, sizeof(Factor<T>));
			factors->reserve(count);
			for (uint64_t i = 0; i < count; ++i)
			{
				Factor<T> factor;
				factor.mask = get_value<Mask>(f);
				factor.kind = get_value<int32_t>(f);
				factor.zs	= budget.vector<Mask>(f);
				factor.q	= budget.matrix<T>(f);
				factors->push_back(std::move(factor));
			}
		}
		const auto ng = get_value<uint64_t>(f);
		budget.charge(ng, sizeof(Coupling<T>));
		h.groups.reserve(ng);
		for (uint64_t i = 0; i < ng; ++i)
		{
			Coupling<T> g;
			g.ax   = get_value<Mask>(f);
			g.bx   = get_value<Mask>(f);
			g.ai   = get_value<uint64_t>(f);
			g.bi   = get_value<uint64_t>(f);
			g.core = budget.matrix<T>(f);
			h.groups.push_back(std::move(g));
		}
		if (resident)
			*resident = budget.used;
		budget.charge(std::max({ h.alpha.size(), h.beta.size(), h.groups.size() }), sizeof(std::pair<Mask, Mask>));
		validate(h);
		return out;
	}
} // namespace svd2
