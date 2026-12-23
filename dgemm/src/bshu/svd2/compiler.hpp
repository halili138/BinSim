#pragma once
#include "bshu/svd1/compiler.hpp"

// Shared-factor preparation ported from v1.12.1 at 57da721.
// Reuse the current parallel SVD1 compiler and keep its representation separate.
namespace svd2
{
	template <class T>
	struct Factor
	{
		Mask mask = 0;
		int kind  = 0;
		std::vector<Mask> zs;
		Matrix<T> q;
	};

	template <class T>
	struct Coupling
	{
		Mask ax	  = 0;
		Mask bx	  = 0;
		size_t ai = 0;
		size_t bi = 0;
		Matrix<T> core;
	};

	template <class T>
	struct Compiled
	{
		int norb = 0;
		std::string order;
		CompileOptions options;
		double discarded	= 0;
		double clearing		= 0;
		double shared_error = 0;
		std::vector<Retained<T>> diagonal;
		std::vector<Factor<T>> alpha;
		std::vector<Factor<T>> beta;
		std::vector<Coupling<T>> groups;
	};

	template <class T>
	void validate_matrix(const Matrix<T>& m)
	{
		require(m.data.size() == product(m.rows, m.cols), "invalid matrix payload size");
		check_finite(m.data);
	}

	inline void validate_masks(const std::vector<Mask>& zs, int norb)
	{
		require(std::is_sorted(zs.begin(), zs.end()) && std::adjacent_find(zs.begin(), zs.end()) == zs.end(),
				"phase masks must be sorted and unique");
		for (auto z : zs)
			require((z >> norb) == 0, "phase mask exceeds norb");
	}

	template <class T>
	void validate_retained(const Retained<T>& g, int norb)
	{
		require((g.ax >> norb) == 0 && (g.bx >> norb) == 0, "flip mask exceeds norb");
		require(!g.az.empty() && !g.bz.empty() && g.wa.rows == g.az.size() && g.wb.rows == g.bz.size()
					&& g.wa.cols == g.wb.cols && g.wa.cols > 0,
				"invalid retained factors");
		validate_masks(g.az, norb);
		validate_masks(g.bz, norb);
		validate_matrix(g.wa);
		validate_matrix(g.wb);
	}

	template <class T>
	void validate(const Compiled<T>& h)
	{
		require(h.norb > 0 && h.norb <= max_orbitals && (h.order == "aabb" || h.order == "abab"),
				"invalid Hamiltonian metadata");
		h.options.validate();
		const double values[] = { h.discarded, h.clearing, h.shared_error };
		for (double x : values)
			require(std::isfinite(x) && x >= 0, "invalid compiler error report");
		require(h.diagonal.size() <= 1, "duplicate diagonal group");
		for (const auto& g : h.diagonal)
		{
			require(g.ax == 0 && g.bx == 0, "invalid diagonal masks");
			validate_retained(g, h.norb);
		}
		for (bool alpha : { true, false })
		{
			const auto& factors = alpha ? h.alpha : h.beta;
			std::vector<std::pair<Mask, int>> seen;
			seen.reserve(factors.size());
			for (const auto& f : factors)
			{
				require((f.mask >> h.norb) == 0 && f.kind >= 1 && f.kind <= 3 && !f.zs.empty()
							&& f.q.rows == f.zs.size() && f.q.cols <= f.q.rows,
						"invalid shared factor");
				require((f.mask == 0) == (f.kind == (alpha ? 2 : 1)), "invalid spectator factor");
				validate_masks(f.zs, h.norb);
				validate_matrix(f.q);
				seen.emplace_back(f.mask, f.kind);
			}
			std::sort(seen.begin(), seen.end());
			require(std::adjacent_find(seen.begin(), seen.end()) == seen.end(), "duplicate shared factor");
		}
		std::vector<std::pair<Mask, Mask>> seen;
		seen.reserve(h.groups.size());
		for (const auto& g : h.groups)
		{
			require(g.ai < h.alpha.size() && g.bi < h.beta.size(), "invalid group axis reference");
			const auto& a = h.alpha[g.ai];
			const auto& b = h.beta[g.bi];
			require(g.ax == a.mask && g.bx == b.mask && kind(g.ax, g.bx) == a.kind && a.kind == b.kind
						&& g.core.rows == a.q.cols && g.core.cols == b.q.cols && g.core.rows > 0 && g.core.cols > 0,
					"invalid group dimensions or masks");
			validate_matrix(g.core);
			seen.emplace_back(g.ax, g.bx);
		}
		std::sort(seen.begin(), seen.end());
		require(std::adjacent_find(seen.begin(), seen.end()) == seen.end(), "duplicate group masks");
	}

	// Consume or copy an SVD1 result; no Jordan-Wigner or first-stage truncation is repeated.
	// SVD1 leaves factor_atol/basis_atol/basis_rtol unused; they take effect here.
	template <class T>
	Compiled<T> share(::Compiled<T> first)
	{
		static_assert(std::is_same_v<T, double> || std::is_same_v<T, Complex>);
		require(first.norb > 0 && first.norb <= max_orbitals && (first.order == "aabb" || first.order == "abab"),
				"invalid SVD1 metadata");
		const auto& o = first.options;
		o.validate();
		require(std::isfinite(first.discarded) && first.discarded >= 0, "invalid SVD1 error report");
		{
			std::vector<std::pair<Mask, Mask>> seen;
			seen.reserve(first.groups.size());
			for (const auto& g : first.groups)
			{
				validate_retained(g, first.norb);
				seen.emplace_back(g.ax, g.bx);
			}
			std::sort(seen.begin(), seen.end());
			require(std::adjacent_find(seen.begin(), seen.end()) == seen.end(), "duplicate retained group masks");
		}

		Compiled<T> out;
		out.norb	   = first.norb;
		out.order	   = first.order;
		out.options	   = o;
		out.discarded  = first.discarded;
		auto& retained = first.groups;
		for (auto& g : retained)
		{
			if (o.factor_atol > 0)
			{
				auto old = multiply(g.wa, g.wb, 'N', 'T');
				for (auto* w : { &g.wa, &g.wb })
					for (auto& x : w->data)
						if (std::abs(x) < o.factor_atol)
							x = 0;
				auto now = multiply(g.wa, g.wb, 'N', 'T');
				for (size_t i = 0; i < old.data.size(); ++i)
					old.data[i] -= now.data[i];
				out.clearing = std::hypot(out.clearing, frobenius(old));
			}
			if (kind(g.ax, g.bx) == 0)
				out.diagonal.push_back(std::move(g));
		}
		std::erase_if(retained, [](const auto& group) { return kind(group.ax, group.bx) == 0; });
		std::vector<Matrix<T>> ac(retained.size());
		std::vector<Matrix<T>> bc(retained.size());
		std::vector<size_t> ai(retained.size());
		std::vector<size_t> bi(retained.size());
		std::vector<double> ae(retained.size());
		std::vector<double> be(retained.size());
		for (bool alpha : { true, false })
		{
			auto& factors = alpha ? out.alpha : out.beta;
			auto& cs	  = alpha ? ac : bc;
			auto& ids	  = alpha ? ai : bi;
			auto& errs	  = alpha ? ae : be;
			std::map<std::pair<Mask, int>, std::vector<size_t>> buckets;
			for (size_t i = 0; i < retained.size(); ++i)
			{
				auto& g = retained[i];
				buckets[{ alpha ? g.ax : g.bx, kind(g.ax, g.bx) }].push_back(i);
			}
			for (auto& [key, gs] : buckets)
			{
				Factor<T> factor;
				factor.mask = key.first;
				factor.kind = key.second;
				size_t cols = 0;
				for (auto i : gs)
				{
					auto& g	 = retained[i];
					auto& zs = alpha ? g.az : g.bz;
					factor.zs.insert(factor.zs.end(), zs.begin(), zs.end());
					cols += g.wa.cols;
				}
				sort_unique(factor.zs);
				factor.zs.shrink_to_fit();
				Matrix<T> panel(factor.zs.size(), cols);
				size_t col = 0;
				for (auto i : gs)
				{
					auto& g	 = retained[i];
					auto& zs = alpha ? g.az : g.bz;
					auto& w	 = alpha ? g.wa : g.wb;
					for (size_t z = 0; z < zs.size(); ++z)
					{
						size_t row = std::lower_bound(factor.zs.begin(), factor.zs.end(), zs[z]) - factor.zs.begin();
						for (size_t j = 0; j < w.cols; ++j)
							panel(row, col + j) = w(z, j);
					}
					col += w.cols;
				}
				{
					auto f		  = svd(panel);
					double cutoff = std::max(o.basis_atol, o.basis_rtol * (f.s.empty() ? 0 : f.s[0]));
					size_t rank	  = std::count_if(f.s.begin(), f.s.end(), [&](auto s) { return s > cutoff; });
					factor.q	  = Matrix<T>(panel.rows, rank);
					std::copy_n(f.u.data.begin(), factor.q.data.size(), factor.q.data.begin());
				}
				const auto rank = factor.q.cols;
				// Projection uses the adjoint, including for complex factors.
				auto c		  = multiply(factor.q, panel, 'C', 'N');
				auto restored = multiply(factor.q, c);
				col			  = 0;
				for (auto i : gs)
				{
					size_t r	 = retained[i].wa.cols;
					ids[i]		 = factors.size();
					cs[i]		 = Matrix<T>(rank, r);
					double error = 0;
					for (size_t j = 0; j < r; ++j)
					{
						for (size_t k = 0; k < rank; ++k)
							cs[i](k, j) = c(k, col + j);
						for (size_t k = 0; k < panel.rows; ++k)
							error += square(panel(k, col + j) - restored(k, col + j));
					}
					errs[i] = std::sqrt(error);
					col += r;
				}
				factors.push_back(std::move(factor));
			}
		}
		out.groups.reserve(retained.size());
		for (size_t i = 0; i < retained.size(); ++i)
		{
			auto g			 = std::move(retained[i]);
			auto a			 = std::move(ac[i]);
			auto b			 = std::move(bc[i]);
			out.shared_error = std::hypot(out.shared_error,
										  ae[i] * frobenius(g.wb) + frobenius(multiply(out.alpha[ai[i]].q, a)) * be[i]);
			// beta already contains conjugated V from SVD1: the core uses ordinary transpose.
			if (a.rows && b.rows)
				out.groups.push_back({ g.ax, g.bx, ai[i], bi[i], multiply(a, b, 'N', 'T') });
		}
		return out;
	}

	template <class T>
	Compiled<T> compile(const Integrals<T>& in, const CompileOptions& options = {}, double* ham_seconds = nullptr)
	{
		return share(::compile(in, options, ham_seconds));
	}
} // namespace svd2
