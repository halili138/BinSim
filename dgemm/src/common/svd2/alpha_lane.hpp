#pragma once
#include <array>
#include <cstdint>

namespace svd2::alpha_lane
{
	struct WeightedRow
	{
		const double* input;
		const double* weights;
	};

	// Each edge keeps the entire beta column. Page-local channels are offsets
	// from a 32-bit base. The sign rides in the low bit of the source lane.
	template <class Index>
	struct Edge
	{
		Index target;
		uint8_t channel;
		uint8_t source_sign;
	};

	static_assert(sizeof(Edge<uint16_t>) == 4);

	struct Block
	{
		uint32_t first, channel_base;
		// Counts for 4x4, 2x4, 1x8, 1x4 source/channel rectangles.
		// Each page holds at most 8 * 256 edges.
		std::array<uint16_t, 4> rectangles{};
		uint16_t extra = 0;
		bool more	   = false;
	};

}
