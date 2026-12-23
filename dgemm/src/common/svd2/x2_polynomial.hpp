#pragma once

#include "occupation.hpp"
#include <map>
#include <optional>

namespace svd2::cuda_hv
{
	struct X2Polynomial
	{
		Mask between;
		std::vector<double> fixed, field;

		static std::optional<X2Polynomial> make(const Retained<double>& group, bool alpha)
		{
			const Mask flip = alpha ? group.ax : group.bx;
			const auto low = flip & -flip, high = flip ^ low;
			const auto& az = alpha ? group.az : group.bz;
			const auto& bz = alpha ? group.bz : group.az;
			const auto& a  = alpha ? group.wa : group.wb;
			const auto& b  = alpha ? group.wb : group.wa;
			X2Polynomial result{ high - 2 * low, std::vector<double>(az.size()), std::vector<double>(bz.size()) };
			long double leakage = 0., norm = 0.;
			for (size_t w = 0; w < bz.size(); ++w)
			{
				std::map<Mask, double> folded;
				for (size_t z = 0; z < az.size(); ++z)
				{
					const double value = coefficient(a, z, b, w);
					if (!bz[w])
						result.fixed[z] = value;
					const Mask partner = az[z] ^ flip;
					folded[std::min(az[z], partner)] += partner < az[z] ? -value : value;
				}
				// Valid X2 sources occupy one of the flipped orbitals.
				// Nonconstant spectator terms share the moving-axis parity.
				for (const auto& [z, value] : folded)
				{
					const long double square = static_cast<long double>(value) * value;
					norm += square;
					if (bz[w])
					{
						if (z == result.between)
							result.field[w] = value;
						else
							leakage += square;
					}
				}
			}
			if (!std::isfinite(norm) || !within_roundoff(leakage, norm))
				return std::nullopt;
			return result;
		}
	};

	struct PureX2Factor
	{
		Mask flip;
		std::vector<Mask> moving_zs, spectator_zs;
		X2Polynomial polynomial;
	};

	inline PureX2Factor make_pure_x2_factor(const Retained<double>& group, Spin spin)
	{
		const bool alpha = spin == Spin::alpha;
		auto polynomial	 = X2Polynomial::make(group, alpha);
		require(polynomial.has_value(), "direct spin X2 spectator field is not representable");
		return { alpha ? group.ax : group.bx,
				 alpha ? group.az : group.bz,
				 alpha ? group.bz : group.az,
				 std::move(*polynomial) };
	}
}
