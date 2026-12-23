#pragma once
#include <cstdint>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	// Job sizes shared by gather and GEMM.
	inline constexpr int alpha_grain = 16;
	inline constexpr int pure_rows	 = 16;

} // namespace svd2
