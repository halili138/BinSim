#pragma once

#include "bshu/svd2/compiler.hpp"
#include "common/svd2/pure_factors.hpp"
#include "bshu/space.hpp"
#include <array>
#include <set>

namespace svd2
{
	// Preparation-only selection. The saved Q/T representation is sufficient to
	// recover its spectator Z=0 component. Only roundoff-sized nonidentity terms
	// are discarded. The coverage check rejects unsupported X4 operators.
	struct PureX4Selection
	{
		std::array<std::vector<PureX4Factor>, 2> factors;
		std::set<const double*> cores;

		PureX4Selection(const Compiled<double>& op, const Space& space)
		{
			for (const auto& g : op.groups)
			{
				const bool alpha = g.bx == 0 && std::popcount(g.ax) == 4;
				const bool beta	 = g.ax == 0 && std::popcount(g.bx) == 4;
				if (!alpha && !beta)
					continue;
				const auto mask	 = alpha ? g.ax : g.bx;
				const auto& axis = alpha ? space.alpha : space.beta;
				if (axis.label_masks(mask) != 0)
					continue;
				const auto& fa		  = op.alpha[g.ai];
				const auto& fb		  = op.beta[g.bi];
				const auto& spectator = alpha ? fb : fa;
				const auto zero		  = std::lower_bound(spectator.zs.begin(), spectator.zs.end(), Mask(0));
				if (zero == spectator.zs.end() || *zero != 0)
					continue;
				const size_t identity = zero - spectator.zs.begin();
				const auto matrix	  = multiply(multiply(fa.q, g.core), fb.q, 'N', 'T');
				long double norm2 = 0, residual2 = 0;
				for (size_t a = 0; a < matrix.rows; ++a)
					for (size_t b = 0; b < matrix.cols; ++b)
					{
						const long double v = matrix(a, b);
						norm2 += v * v;
						if ((alpha ? b : a) != identity)
							residual2 += v * v;
					}
				constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
				if (std::sqrt(residual2) > roundoff * std::sqrt(norm2))
					continue;
				PureX4Factor factor{ mask, alpha ? fa.zs : fb.zs, {} };
				factor.values.resize(factor.zs.size());
				for (size_t z = 0; z < factor.zs.size(); ++z)
					factor.values[z] = alpha ? matrix(z, identity) : matrix(identity, z);
				factors[alpha ? 0 : 1].push_back(std::move(factor));
				cores.insert(g.core.data.data());
			}
		}
	};
}
