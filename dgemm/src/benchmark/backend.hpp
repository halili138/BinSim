#pragma once
#include "profile.hpp"
#include "reference/operator/operator.hpp"
#include <array>
#include <string>
#include <string_view>
#include <memory>
#include <span>
#include "dgemm/operator/profiled.hpp"

namespace benchmark
{
	inline constexpr auto random_input = binsim::reference::random_segments<binsim::Segment, double>;

	struct Backend
	{
		std::string_view name;
		using Operator = std::unique_ptr<binsim::ProfiledOperator>;
		Operator (*make)(bshu::InputBuilder&);
		std::string_view command{};
		detail::Serial group{};
	};

	inline constexpr std::array backends{
		Backend{ "dgemm", svd2::windowed::make_profiled_operator, "binsim_windowed_hv" }
	};

	inline const Backend& backend(std::string_view name)
	{
		for (const auto& entry : backends)
			if (entry.name == name)
				return entry;
		throw std::invalid_argument("Unknown Hv backend " + std::string(name));
	}
}
