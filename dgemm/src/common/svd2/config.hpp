#pragma once
#include <cstdint>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	// Row ownership in the CPU gather kernel.
	inline constexpr int alpha_grain = 16;
	inline constexpr int pure_rows	 = 16;

	// Row and spectator window sizes for windowed pure contractions.
	inline constexpr int cpu_x4_alpha_rows	= pure_rows;
	inline constexpr int cpu_x4_alpha_width = 128;

} // namespace svd2
