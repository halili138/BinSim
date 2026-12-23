#pragma once

#include "mixed_tables.hpp"
#include "../common/pure_numa.hpp"
#include <memory>
#include <string_view>

namespace svd2::windowed::precompute
{
	enum class Entry : size_t
	{
		pure_numa,
		mixed_lane_jobs,
		socket_replica,
		diagonal,
		x2_edges,
		x2_fields,
		x4_panels,
		mixed_factors,
		mixed_alpha_routes,
		mixed_lane_beta,
		diagonal_subsets,
		count
	};

	inline constexpr std::array<std::string_view, size_t(Entry::count)> entry_names{
		"pure_numa", "mixed_lane_jobs", "socket_replica",	  "diagonal",		 "x2_edges",		"x2_fields",
		"x4_panels", "mixed_factors",	"mixed_alpha_routes", "mixed_lane_beta", "diagonal_subsets"
	};

	struct EntryUsage
	{
		size_t builds = 0, bytes = 0;
	};

	struct SocketReplica
	{
		PureX4Panels x4;
		MixedAlphaRoutes alpha;
		MixedLaneBeta beta;

		size_t dynamic_bytes() const
		{
			return x4.dynamic_bytes() + alpha.dynamic_bytes() + beta.dynamic_bytes();
		}
	};

	struct Space
	{
		std::unique_ptr<const PureNuma> pure_numa;
		std::unique_ptr<const MixedLaneJobs> mixed_lane_jobs;
		std::unique_ptr<SocketReplica> socket_replica;
		std::unique_ptr<const DiagonalFactors> diagonal;
		std::unique_ptr<DiagonalSubsets> diagonal_subsets;
		std::unique_ptr<x2::Edges> x2_edges;
		std::unique_ptr<x2::Fields> x2_fields;
		std::unique_ptr<PureX4Panels> x4_panels;
		std::unique_ptr<MixedFactors> mixed_factors;
		std::unique_ptr<const MixedAlphaRoutes> mixed_alpha_routes;
		std::unique_ptr<MixedLaneBeta> mixed_lane_beta;
		std::array<EntryUsage, size_t(Entry::count)> usage{};

		// Lane tables contain the packed weights once preparation has completed.
		void release_mixed_factors()
		{
			mixed_factors.reset();
			usage[size_t(Entry::mixed_factors)].bytes = 0;
		}
	};
}
