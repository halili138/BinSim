#pragma once
#include "vector.hpp"
#include "bshu/space.hpp"

namespace binsim::reference
{
	// All storage and the partition are borrowed for this call only.
	class Builder
	{
		template <class Value>
		static void distributed(const ::Space& ci, std::span<const size_t> owned, std::span<double> output, Value value)
		{
			size_t length = 0;
			for (size_t id : owned)
			{
				const auto& block = ci.blocks.at(id);
				const size_t n	  = block.na * block.nb;
				require(n <= output.size() - length, "Local CI vector is too short");
				length += n;
			}
			require(length == output.size(), "Local CI vector is too long");
			// Consecutive CI blocks share one parallel loop, including the full serial partition.
			while (!owned.empty())
			{
				const size_t first = ci.blocks[owned.front()].offset;
				size_t count	   = 0;
				do
				{
					const auto& block = ci.blocks[owned.front()];
					count += block.na * block.nb;
					owned = owned.subspan(1);
				}
				while (!owned.empty() && ci.blocks[owned.front()].offset == first + count);
				detail::fill(output.first(count), first, value);
				output = output.subspan(count);
			}
		}

	  public:
		static size_t hf_index(const ::Space& ci)
		{
			const auto [id, offset] = ci.locate_encoded(ci.hf_state());
			return ci.blocks[id].offset + offset;
		}

		static void determinant(std::span<double> output, size_t global)
		{
			require(global < output.size(), "Invalid CI determinant");
			detail::fill(output, 0, [=](size_t i) { return double(i == global); });
		}

		static void random(std::span<double> output, uint64_t seed)
		{
			detail::fill(output, 0, [=](size_t i) { return detail::random_value(i, seed); });
		}

		template <class Segment, class Sum>
		static Sum random_segments(std::span<double> output,
								   size_t dimension,
								   std::span<const Segment> parts,
								   uint64_t seed)
		{
			std::mt19937_64 rng(seed);
			return detail::random_segments<Sum>(output, dimension, parts, rng);
		}

		static void distributed_determinant(const ::Space& ci,
											std::span<const size_t> owned,
											std::span<double> output,
											size_t global)
		{
			require(global < ci.dim, "Invalid CI determinant");
			distributed(ci, owned, output, [=](size_t i) { return double(i == global); });
		}

		static void distributed_random(const ::Space& ci,
									   std::span<const size_t> owned,
									   std::span<double> output,
									   uint64_t seed)
		{
			distributed(ci, owned, output, [=](size_t i) { return detail::random_value(i, seed); });
		}
	};
}
