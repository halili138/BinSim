#pragma once
#include "../builder.hpp"

namespace binsim::reference
{
	inline constexpr auto hf_index	  = Builder::hf_index;
	inline constexpr auto random	  = Builder::random;
	inline constexpr auto determinant = Builder::determinant;

	inline void hf(const ::Space& ci, std::span<double> output)
	{
		require(output.size() == ci.dim, "Incorrect HF vector dimension");
		determinant(output, hf_index(ci));
	}

	template <class Segment, class Sum>
	inline constexpr auto random_segments = Builder::random_segments<Segment, Sum>;

	// Both full and rank-local CI partitions use the supplied block order.
	namespace blocks
	{
		inline constexpr auto random	  = Builder::distributed_random;
		inline constexpr auto determinant = Builder::distributed_determinant;

		inline void hf(const ::Space& ci, std::span<const size_t> owned, std::span<double> state)
		{
			determinant(ci, owned, state, hf_index(ci));
		}
	}
}
