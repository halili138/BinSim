#pragma once

#include "pure_tables.hpp"
#include "common/svd2/alpha_lane.hpp"
#include "../common/execution.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace svd2::windowed
{
	struct BlockRoute
	{
		size_t source, target;
	};

	struct Hop
	{
		Mask flip;
		double magnitude;
		int direction[2];
	};

	struct MixedFactors
	{
		std::vector<Hop> alpha, beta;
		std::vector<double> weights;
		std::vector<size_t> couplings;

		size_t dynamic_bytes() const;
	};

	struct AlphaRoute
	{
		struct Edge
		{
			uint32_t source, weight_index;
		};

		std::vector<uint32_t> offsets;
		std::vector<Edge> edges;
	};

	struct MixedAlphaRoutes
	{
		std::vector<AlphaRoute> routes;
		std::vector<size_t> by_pair;

		const AlphaRoute& at(size_t pair) const
		{
			return routes[by_pair[pair]];
		}

		size_t dynamic_bytes() const;
	};

	struct MixedLaneBeta
	{
		struct Route
		{
			size_t source, target, pair, layout;
		};

		struct Layout
		{
			size_t channels, weight_offset;
			size_t target_width = 0;
			std::vector<alpha_lane::Edge<PureX4SourceIndex>> lane_edges;
			std::vector<alpha_lane::Block> lane_blocks;
		};

		std::vector<Route> routes;
		std::vector<Layout> layouts;
		std::vector<double> weights;
		size_t workspace = 0, max_terms = 0;
		uint64_t useful_madds = 0;

		size_t dynamic_bytes() const;
	};

	struct MixedLaneJobs
	{
		struct Batch
		{
			size_t index, route, pair, count;
			std::array<uint32_t, 8> rows;
			size_t dependencies = 0;
			std::array<size_t, 8> previous;
		};

		size_t count		 = 0;
		uint64_t vector_fmas = 0;
		std::vector<std::vector<Batch>> queues;
		std::vector<std::vector<size_t>> visit;
		size_t dynamic_bytes() const;
	};
}
