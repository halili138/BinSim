#pragma once

#include "base.hpp"
#include "ham_types.hpp"

namespace ham
{
	struct Penalties
	{
		double n  = 0;
		double s2 = 0;
		double sz = 0;
		int two_s = -1;

		bool enabled() const
		{
			return n != 0 || s2 != 0 || sz != 0;
		}

		bool operator==(const Penalties&) const = default;

		void validate() const
		{
			for (auto weight : { n, s2, sz })
				require(std::isfinite(weight) && weight >= 0, "Hamiltonian penalties must be finite and nonnegative");
			require(two_s >= -1, "invalid Hamiltonian target 2S");
		}

		Penalties resolved(int norb, int na, int nb) const
		{
			validate();
			auto result = *this;
			if (!s2)
				result.two_s = -1;
			else
			{
				const int minimum = std::abs(na - nb);
				const int maximum = std::min(na + nb, 2 * norb - na - nb);
				if (result.two_s == -1)
					result.two_s = minimum;
				require(result.two_s >= minimum && result.two_s <= maximum && (result.two_s - minimum) % 2 == 0,
						"Hamiltonian target 2S is incompatible with the active electron counts");
			}
			return result;
		}
	};

	namespace penalty_detail
	{
		// Masks use occupation coordinates in the requested fermion order.
		// (x,z) denotes X^x Z^z with the parity evaluated on the source.
		using Key		   = std::pair<QubitMask, QubitMask>;
		using Coefficients = ankerl::unordered_dense::map<Key, double>;
		using Summand	   = std::pair<Pauli<QubitMask>, double>;

		struct SpinSite
		{
			QubitMask alpha, beta, between;
		};

		inline std::vector<SpinSite> spin_sites(int norb, const std::string& order)
		{
			std::vector<SpinSite> sites;
			sites.reserve(norb);
			const auto one = get_one<QubitMask>();
			for (int p = 0; p < norb; ++p)
			{
				const auto alpha = one << (order == "aabb" ? spin_index<SpinOrder::AABB>(p, 0, norb) : 2 * p);
				const auto beta	 = one << (order == "aabb" ? spin_index<SpinOrder::AABB>(p, 1, norb) : 2 * p + 1);
				sites.push_back({ alpha, beta, (beta - one) ^ (alpha | (alpha - one)) });
			}
			return sites;
		}

		// S^2 = 3/4 sum_p D_p + sum_{p<q}(2 s_p^z s_q^z + s_p^+ s_q^- + s_p^- s_q^+),
		// where D_p = (1 - Z_{p,alpha} Z_{p,beta}) / 2 detects single occupation.
		inline std::vector<Summand> shifted_spin_squared(const std::vector<SpinSite>& sites, int two_s)
		{
			const int norb = int(sites.size());
			std::vector<Summand> out;
			out.reserve(1 + norb + 6 * norb * (norb - 1));
			out.push_back({ {}, 0.375 * norb - 0.25 * two_s * (two_s + 2) });
			for (int p = 0; p < norb; ++p)
			{
				const auto& a = sites[p];
				out.push_back({ { a.alpha ^ a.beta, {} }, -0.375 });
				for (int q = p + 1; q < norb; ++q)
				{
					const auto& b = sites[q];
					out.push_back({ { a.alpha ^ b.alpha, {} }, 0.125 });
					out.push_back({ { a.beta ^ b.beta, {} }, 0.125 });
					out.push_back({ { a.alpha ^ b.beta, {} }, -0.125 });
					out.push_back({ { a.beta ^ b.alpha, {} }, -0.125 });

					// The input projector selects two singly occupied sites of opposite spin.
					// The two JW strings supply the phase of the simultaneous spin exchange.
					const auto ax = a.alpha ^ a.beta, bx = b.alpha ^ b.beta;
					const auto z	   = a.between ^ b.between;
					const auto x	   = ax ^ bx;
					const double phase = (popcnt(a.between & bx) & 1) ? -0.125 : 0.125;
					for (int bits = 0; bits < 8; ++bits)
					{
						auto mask = z;
						if (bits & 1)
							mask = mask ^ ax;
						if (bits & 2)
							mask = mask ^ bx;
						if (bits & 4)
							mask = mask ^ a.alpha ^ b.alpha;
						out.push_back({ { mask, x }, (std::popcount(unsigned(bits)) & 1) ? -phase : phase });
					}
				}
			}
			return out;
		}

		// In A^2, anticommuting strings cancel. Accumulate both orders of each
		// commuting pair at once. Squaring the unweighted coefficients first
		// keeps the spin terms' dyadic cancellations exact.
		inline Coefficients squared(const std::vector<Summand>& terms)
		{
			Coefficients out;
			for (size_t i = 0; i < terms.size(); ++i)
			{
				const auto& [a, ca] = terms[i];
				if (!ca)
					continue;
				out[{}] += (popcnt(a.z & a.x) & 1) ? -ca * ca : ca * ca;
				for (size_t j = 0; j < i; ++j)
				{
					const auto& [b, cb] = terms[j];
					const auto phase = popcnt(a.z & b.x), reverse = popcnt(b.z & a.x);
					if (cb && !((phase ^ reverse) & 1))
						out[{ a.x ^ b.x, a.z ^ b.z }] += (phase & 1 ? -2.0 : 2.0) * ca * cb;
				}
			}
			return out;
		}

		inline std::vector<Summand> affine_diagonal(const std::vector<SpinSite>& sites,
													double constant,
													double alpha,
													double beta)
		{
			std::vector<Summand> result{ { {}, constant } };
			result.reserve(1 + 2 * sites.size());
			for (const auto& site : sites)
			{
				result.push_back({ { site.alpha, {} }, alpha });
				result.push_back({ { site.beta, {} }, beta });
			}
			return result;
		}
	}

	template <class Emit>
	void penalty_terms(int norb, int na, int nb, const std::string& order, const Penalties& options, Emit emit)
	{
		using namespace penalty_detail;
		const auto sites = spin_sites(norb, order);
		const auto add	 = [&](double weight, const std::vector<Summand>& parts)
		{
			for (const auto& [key, coefficient] : squared(parts))
				if (coefficient)
					emit(Pauli<QubitMask>{ key.second, key.first }, weight * coefficient);
		};
		if (options.n)
			add(options.n, affine_diagonal(sites, norb - na - nb, -0.5, -0.5));
		if (options.s2)
			add(options.s2, shifted_spin_squared(sites, options.two_s));
		if (options.sz)
			add(options.sz, affine_diagonal(sites, -0.5 * (na - nb), -0.25, 0.25));
	}
}
