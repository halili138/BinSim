#pragma once
#include "hardware.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <span>

struct Space;

namespace svd2::windowed
{
	using Clock = std::chrono::steady_clock;

	inline double seconds(Clock::time_point begin, Clock::time_point end)
	{
		return std::chrono::duration<double>(end - begin).count();
	}

	struct NumaRowRange
	{
		size_t first, end;
	};

	struct MixedArgs
	{
		const Space& space;
		const double* input;
		double* output;
		std::span<double> workspace;
	};

	struct MixedStatistics
	{
		size_t workspace_elements = 0, group_count = 0;
		uint64_t useful_madds = 0;
		uint64_t vector_fmas  = 0;
	};

	struct X4Statistics
	{
		size_t index_bytes = 0, shared_index_bytes = 0, shared_blocks = 0, split_blocks = 0;
		std::array<size_t, 2> panel_counts{};
		size_t alpha_windows = 0, beta_windows = 0;
		uint64_t pure_madds = 0, source_values = 0;
		bool use_quartets = false;
	};
}
