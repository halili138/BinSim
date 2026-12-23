#pragma once

#include "../common/hardware.hpp"
#include "bshu/space.hpp"
#include "common/svd2/config.hpp"
#include "common/svd2/diagonal_subsets.hpp"
#include <array>
#include <span>
#include <vector>

namespace svd2::windowed
{
	inline constexpr size_t diagonal_columns = 32;

	struct DiagonalFactors
	{
		struct Block
		{
			std::span<const double> alpha, beta;
		};

		int rank = 0;
		std::vector<AlignedVector<double>> alpha, beta;
		std::vector<Block> blocks;
		size_t dynamic_bytes() const;
	};

	struct DiagonalSubsets
	{
		using Table = diagonal_subsets::Table<AlignedVector>;
		// Split the occupation into two five-bit groups and two smaller groups.
		// The last two groups form a key shared by adjacent rows.
		static constexpr size_t low_bits = 5, middle_bits = 4;
		static constexpr size_t split  = 2 * low_bits + middle_bits;
		static constexpr size_t second = 1 << low_bits, third = 2 * second, fourth = third + (1 << middle_bits);
		static_assert(fourth + (1 << (3 * Table::bits - split)) <= 256);

		static bool compact(const Table& table)
		{
			return table.groups() == 3 && table.bits_used > split;
		}

		struct Block
		{
			const Table* alpha;
			const Table* beta;
		};

		std::vector<Table> alpha, beta;
		std::vector<Block> blocks;
		size_t entries = 0;
		size_t dynamic_bytes() const;
	};

	namespace x2
	{
		inline constexpr unsigned spectator_window = cpu_x4_alpha_width;

		struct Edge
		{
			double fixed;
			uint32_t source, field_sign;
		};

		struct BlockEdges
		{
			std::vector<uint32_t> offsets;
			std::vector<Edge> edges;
		};

		struct Edges
		{
			std::array<std::vector<BlockEdges>, 2> blocks;
			std::array<std::vector<size_t>, 2> by_pair;
			std::array<uint64_t, 2> contributions{};
			std::vector<size_t> couplings;
			size_t dynamic_bytes() const;
		};

		struct Fields
		{
			std::array<std::vector<AlignedVector<double>>, 2> blocks;
			std::array<std::vector<size_t>, 2> by_pair;
			std::array<uint32_t, 2> channels{};
			size_t dynamic_bytes() const;
		};
	}

#ifdef BINSIM_DGEMM_WIDE_X4_INDICES
	using PureX4SourceIndex = uint32_t;
#else
	using PureX4SourceIndex = uint16_t;
#endif

	inline constexpr size_t quartet_rows = 128, quartet_columns = 32;

	struct PurePanel
	{
		struct RowQuartet
		{
			// A source belongs to one of the 15 nonempty subsets of four targets.
			// Segment m uses [offsets[m-1], offsets[m]) and popcount(m) weights per source.
			std::array<uint32_t, 16> offsets;
			uint32_t weight;
			std::array<uint8_t, 4> rows;
		};

		uint32_t first, rows;
		std::vector<RowQuartet> quartets;
		std::vector<PureX4SourceIndex> sources;
		std::array<AlignedVector<double>, 2> weights;
	};

	struct PureX4Panels
	{
		std::vector<std::vector<PurePanel>> panels;
		std::vector<std::array<size_t, 2>> by_pair;
		std::vector<size_t> couplings;
		size_t window_entries = 0;
		size_t index_bytes = 0, shared_index_bytes = 0, shared_blocks = 0;
		std::array<size_t, 2> panel_counts{};
		size_t alpha_windows = 0, beta_windows = 0;
		uint64_t pure_madds = 0, source_values = 0;

		size_t dynamic_bytes() const;
	};
}
