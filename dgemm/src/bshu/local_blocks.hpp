#pragma once
#include "space.hpp"
#include "common/linear_operator.hpp"
#include <array>

namespace bshu
{
	inline void check_partition(const ::Space& ci, std::span<const size_t> owned, const binsim::LinearOperator& op)
	{
		size_t local	 = 0;
		const auto& comm = op.collective();
		std::vector<uint64_t> seen;
		collective_call(comm,
						"Invalid FCI partition on another rank",
						[&]
						{
							seen.resize(ci.blocks.size());
							for (size_t id : owned)
							{
								const auto& b = ci.blocks.at(id);
								++seen[id];
								local += b.na * b.nb;
							}
						});
		comm.sum(seen);
		require(comm.all(local == op.local_size() && ci.dim == op.dimension())
					&& std::ranges::all_of(seen, [](uint64_t n) { return n == 1; }),
				"Incomplete or duplicate FCI block ownership");
	}
}
