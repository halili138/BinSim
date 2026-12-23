#pragma once
#include "common/profiled_operator.hpp"
#include <optional>

namespace benchmark::precompute
{
	class Space
	{
		friend class Builder;

		std::optional<binsim::VectorStorage> input, output;
		std::optional<std::any> diagnostics;
	};
}
