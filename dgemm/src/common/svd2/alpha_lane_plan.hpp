#pragma once
#include "alpha_lane.hpp"
#include "bshu/base.hpp"
#include <bitset>
#include <numeric>
#include <stdexcept>

namespace svd2::alpha_lane
{
	// Greedily consume complete source/channel rectangles within a single
	// 256-channel page. Every output retains its column, sign and source lane.
	template <class LaneEdge>
	struct RectPage
	{
		using Mask = std::bitset<256>;
		std::array<Mask, 8> available{};
		const LaneEdge* entries[8][256];

		explicit RectPage(const std::array<std::vector<LaneEdge>, 8>& rows)
		{
			for (size_t i = 0; i < 8; ++i)
			{
				for (const auto& edge : rows[i])
				{
					if (available[i].test(edge.channel))
						throw std::runtime_error("Duplicate mixed source and channel");
					available[i].set(edge.channel);
					entries[i][edge.channel] = &edge;
				}
			}
		}

		template <size_t S, size_t Q>
		uint16_t append(std::vector<LaneEdge>& out)
		{
			const auto before = out.size();
			while (true)
			{
				std::array<size_t, S> source{}, selected{};
				std::iota(source.begin(), source.end(), size_t{});
				size_t best = Q - 1;
				Mask common;
				for (;;)
				{
					Mask present = available[source[0]];
					for (size_t i = 1; i < S; ++i)
						present &= available[source[i]];
					const auto count = present.count();
					if (count > best)
					{
						selected = source;
						common	 = present;
						best	 = count;
					}
					if (source[0] == 8 - S)
						break;
					size_t j = S - 1;
					while (source[j] == 8 - S + j)
						--j;
					++source[j];
					for (++j; j < S; ++j)
						source[j] = source[j - 1] + 1;
				}
				if (best < Q)
					break;
				size_t next = 0;
				for (size_t n = 0; n + Q <= best; n += Q)
				{
					std::array<size_t, Q> channel{};
					for (auto& q : channel)
					{
						while (!common[next])
							++next;
						q = next++;
					}
					for (auto src : selected)
					{
						for (auto q : channel)
						{
							out.push_back(*entries[src][q]);
							available[src].reset(q);
						}
					}
				}
			}
			return uint16_t((out.size() - before) / (S * Q));
		}
	};

	template <class Plan, class Visit>
	inline void build(Plan& plan, const Visit& visit)
	{
		using LaneEdge = typename decltype(plan.lane_edges)::value_type;

		struct Page
		{
			uint32_t base;
			std::array<std::vector<LaneEdge>, 8> rows;
		};

		std::vector<std::vector<Page>> tiles;
		size_t total = 0, page_count = 0;
		for (size_t q = 0; q < plan.channels; ++q)
		{
			const auto base = uint32_t(q) & ~uint32_t(255);
			visit(q,
				  [&](uint32_t source, auto target, bool negative)
				  {
					  const size_t tile = source / 8;
					  if (tiles.size() <= tile)
						  tiles.resize(tile + 1);
					  auto& pages = tiles[tile];
					  // The builder visits whole channels in increasing order.
					  if (pages.empty() || pages.back().base != base)
					  {
						  pages.emplace_back().base = base;
						  ++page_count;
					  }
					  plan.target_width = std::max(plan.target_width, size_t(target) + 1);
					  const auto lane	= source % 8;
					  pages.back().rows[lane].push_back({ target, uint8_t(q - base), uint8_t(2 * lane + negative) });
					  ++total;
				  });
		}
		plan.lane_edges.reserve(total);
		plan.lane_blocks.reserve(page_count);

		for (size_t tile = 0; tile < tiles.size(); ++tile)
			for (const auto& page : tiles[tile])
			{
				auto& packet		= plan.lane_blocks.emplace_back();
				packet.first		= uint32_t(tile * 8);
				packet.channel_base = page.base;
				packet.more			= &page != &tiles[tile].back();
				RectPage<LaneEdge> rect(page.rows);
				packet.rectangles[0] = rect.template append<4, 4>(plan.lane_edges);
				packet.rectangles[1] = rect.template append<2, 4>(plan.lane_edges);
				packet.rectangles[2] = rect.template append<1, 8>(plan.lane_edges);
				packet.rectangles[3] = rect.template append<1, 4>(plan.lane_edges);
				const size_t start	 = plan.lane_edges.size();
				for (size_t i = 0; i < 8; ++i)
					for (const auto& e : page.rows[i])
						if (rect.available[i][e.channel])
							plan.lane_edges.push_back(e);
				packet.extra = uint16_t(plan.lane_edges.size() - start);
			}
		require(plan.lane_edges.size() == total, "lane plan size mismatch");
	}

}
