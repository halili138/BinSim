#include "space.hpp"

namespace svd2::windowed
{
	namespace
	{
		template <class... Buffer>
		size_t bytes(const Buffer&... buffer)
		{
			return ((buffer.capacity() * sizeof(typename Buffer::value_type)) + ...);
		}
	}

	size_t PureNuma::dynamic_bytes() const
	{
		size_t total = bytes(ranks, sockets);
		for (const auto& socket : sockets)
			total += bytes(socket.rows);
		return total;
	}

	size_t MixedLaneJobs::dynamic_bytes() const
	{
		size_t total = bytes(queues, visit);
		for (const auto& queue : queues)
			total += bytes(queue);
		for (const auto& order : visit)
			total += bytes(order);
		return total;
	}

	size_t DiagonalFactors::dynamic_bytes() const
	{
		size_t total = bytes(blocks, alpha, beta);
		for (const auto& values : alpha)
			total += bytes(values);
		for (const auto& values : beta)
			total += bytes(values);
		return total;
	}

	size_t DiagonalSubsets::dynamic_bytes() const
	{
		size_t total = bytes(blocks, alpha, beta);
		for (const auto& table : alpha)
			total += bytes(table.field);
		for (const auto& table : beta)
			total += bytes(table.columns, table.extra);
		return total;
	}

	size_t x2::Edges::dynamic_bytes() const
	{
		size_t total = bytes(couplings, by_pair[0], by_pair[1]);
		for (const auto& side : blocks)
		{
			total += bytes(side);
			for (const auto& block : side)
				total += bytes(block.edges, block.offsets);
		}
		return total;
	}

	size_t x2::Fields::dynamic_bytes() const
	{
		size_t total = bytes(by_pair[0], by_pair[1]);
		for (const auto& side : blocks)
		{
			total += bytes(side);
			for (const auto& block : side)
				total += bytes(block);
		}
		return total;
	}

	size_t PureX4Panels::dynamic_bytes() const
	{
		size_t total = bytes(panels, by_pair, couplings);
		for (const auto& side : panels)
		{
			total += bytes(side);
			for (const auto& panel : side)
				total += bytes(panel.quartets, panel.sources, panel.weights[0], panel.weights[1]);
		}
		return total;
	}

	size_t MixedFactors::dynamic_bytes() const
	{
		return bytes(alpha, beta, weights, couplings);
	}

	size_t MixedAlphaRoutes::dynamic_bytes() const
	{
		size_t total = bytes(routes, by_pair);
		for (const auto& route : routes)
			total += bytes(route.offsets, route.edges);
		return total;
	}

	size_t MixedLaneBeta::dynamic_bytes() const
	{
		size_t total = bytes(routes, layouts, weights);
		for (const auto& layout : layouts)
			total += bytes(layout.lane_edges, layout.lane_blocks);
		return total;
	}
}
