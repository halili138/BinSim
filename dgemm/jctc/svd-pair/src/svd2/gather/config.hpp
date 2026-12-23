#pragma once
#include "svd2/config.hpp"

namespace svd2
{
	// Gather compression and bounded contraction workspace settings.
	inline constexpr bool phase_compress	 = true;
	inline constexpr bool allow_beta_index16 = true;
	inline constexpr bool alpha_segments	 = true;
	inline constexpr int64_t beta_window	 = 4096;
	inline constexpr int pure_width			 = 64;
	inline constexpr int pure_components	 = 64;
} // namespace svd2
