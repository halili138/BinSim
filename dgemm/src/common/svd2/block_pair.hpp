#pragma once

#include "bshu/space.hpp"

namespace svd2::cuda_hv
{
	enum class Spin
	{
		alpha,
		beta
	};

	// Borrowed only while building tables. Source and target are Space::blocks indices.
	struct BlockPair
	{
		const Space& space;
		size_t source, target;

		const SpaceBlock& from() const
		{
			return space.blocks.at(source);
		}

		const SpaceBlock& to() const
		{
			return space.blocks.at(target);
		}
	};

	struct BlockShape
	{
		uint32_t na, nb;

		uint32_t axis(Spin spin) const
		{
			return spin == Spin::alpha ? na : nb;
		}

		size_t size() const
		{
			return product(na, nb);
		}

		bool operator==(const BlockShape&) const = default;
	};

	struct PairShape
	{
		BlockShape source, target;

		bool operator==(const PairShape&) const = default;
	};

	// Only the moving axis sizes determine the pure tables. The spectator
	// size may differ between routes but is unchanged within a route.
	inline bool same_pure_extents(PairShape a, PairShape b, Spin spin)
	{
		const auto spectator = spin == Spin::alpha ? Spin::beta : Spin::alpha;
		return a.source.axis(spin) == b.source.axis(spin) && a.target.axis(spin) == b.target.axis(spin)
			&& b.source.axis(spectator) == b.target.axis(spectator);
	}

	PairShape pair_shape(BlockPair pair);
}
