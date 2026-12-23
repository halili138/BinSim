#pragma once
#include "svd2/config.hpp"

namespace svd2
{

	// Initial CPU panel/admission heuristics, not measured performance thresholds.
	// Alpha rows stay inside the existing gather owner; beta uses those same rows
	// as spectators. Changing these values requires rebuilding every consumer.
	inline constexpr int cpu_x4_alpha_rows	   = pure_rows;
	inline constexpr int cpu_x4_alpha_width	   = 128;
	inline constexpr int cpu_x4_beta_rows	   = 64;
	inline constexpr int cpu_x4_beta_width	   = pure_rows;
	inline constexpr int cpu_x4_k			   = 256;
	inline constexpr int cpu_x4_min_rows	   = 4;
	inline constexpr int cpu_x4_min_sources	   = 8;
	inline constexpr int cpu_x4_min_spectators = 16;
	inline constexpr double cpu_x4_min_density = .05;

	static_assert(cpu_x4_alpha_rows == pure_rows && cpu_x4_alpha_rows > 0);
	static_assert(cpu_x4_alpha_width > 0 && cpu_x4_beta_rows > 0 && cpu_x4_beta_width > 0 && cpu_x4_k > 0);
	static_assert(cpu_x4_min_rows > 0 && cpu_x4_min_sources > 0 && cpu_x4_min_spectators > 0);
	static_assert(cpu_x4_min_density > 0. && cpu_x4_min_density <= 1.);

} // namespace svd2
