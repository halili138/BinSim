#pragma once

#include "../kernel/diagonal_factored.hpp"
#include "../kernel/diagonal_subsets.hpp"
#include "../kernel/mixed_alpha_lane.hpp"
#include "../kernel/pure_x2_spectator.hpp"
#include "../kernel/pure_x4_quartets.hpp"

namespace svd2::windowed
{
	struct PreparedHv
	{
		precompute::Space tables;
		diagonal::FactoredCall diagonal;
		diagonal::SubsetCall subsets;
		x2::SpectatorCall x2;
		x4::QuartetCall x4;
		mixed_alpha_lane::Call mixed;
		ThreadGroups pure_placement;

		size_t bytes() const;
	};

	PreparedHv prepare_hv(const Space& space, const Compiled<double>& op, int workers);
}
