#pragma once

#include "occupation.hpp"

namespace svd2
{
	struct PureX4Factor
	{
		Mask mask;
		std::vector<Mask> zs;
		std::vector<double> values;

		double coefficient(Mask source) const
		{
			double value = 0;
			for (size_t z = 0; z < zs.size(); ++z)
				value += (std::popcount(zs[z] & source) & 1) ? -values[z] : values[z];
			return value;
		}
	};

}

namespace svd2::cuda_hv
{
	inline PureX4Factor make_pure_x4_factor(const Retained<double>& group, Spin spin)
	{
		const bool alpha		 = spin == Spin::alpha;
		const Mask flip			 = alpha ? group.ax : group.bx;
		const auto& zs			 = alpha ? group.az : group.bz;
		const auto& spectator_zs = alpha ? group.bz : group.az;
		const auto& moving		 = alpha ? group.wa : group.wb;
		const auto& spectator	 = alpha ? group.wb : group.wa;
		PureX4Factor factor{ flip, zs, std::vector<double>(zs.size()) };
		long double norm = 0., leakage = 0.;
		for (size_t w = 0; w < spectator_zs.size(); ++w)
			for (size_t z = 0; z < zs.size(); ++z)
			{
				const double value		 = coefficient(moving, z, spectator, w);
				const long double square = static_cast<long double>(value) * value;
				norm += square;
				if (spectator_zs[w] == 0)
					factor.values[z] = value;
				else
					leakage += square;
			}
		require(within_roundoff(leakage, norm), "pure X4 requires an identity spectator field");
		return factor;
	}

	std::vector<PureX4Factor> pure_x4_factors(BlockPair pair, Spin spin, std::span<const Retained<double>> terms);
}
