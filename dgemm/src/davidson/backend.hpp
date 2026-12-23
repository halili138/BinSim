#pragma once
#include "bshu/svd2/cache.hpp"
#include "common/linear_operator.hpp"
#include "reference/operator/operator.hpp"
#include <array>
#include <memory>
#include <string_view>
#include "dgemm/operator/operator.hpp"

namespace davidson
{
	namespace initial = binsim::reference::blocks;

	struct Backend
	{
		std::string_view name;
		std::unique_ptr<binsim::LinearOperator> (*bind)(bshu::InputBuilder&);
	};

	inline constexpr std::array backends{ Backend{ "dgemm", svd2::windowed::make_operator } };

	inline const Backend& backend(std::string_view name)
	{
		for (const auto& entry : backends)
			if (entry.name == name)
				return entry;
		throw std::invalid_argument("Unsupported Hv backend " + std::string(name));
	}
}
