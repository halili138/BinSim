#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace svd2::diagonal_subsets
{
	inline constexpr size_t group_bits = 6;

	template <template <class> class TableArray>
	struct Table
	{
		static constexpr size_t bits		  = group_bits;
		static constexpr size_t values		  = 1u << bits;
		static constexpr size_t inline_groups = 4;

		struct Column
		{
			double scalar;
			// Offsets in doubles into the per-vector subset sums. With
			// three groups, offsets[3] counts columns remaining in this
			// run of identical high-group offsets, including this one.
			std::array<uint16_t, inline_groups> offsets;
		};

		size_t rows = 0, bits_used = 0, entries = 0;
		TableArray<double> field;
		TableArray<Column> columns;
		TableArray<uint16_t> extra;

		size_t groups() const
		{
			return (bits_used + bits - 1) / bits;
		}
	};

}
