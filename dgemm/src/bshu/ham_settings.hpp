#pragma once

#include "ham_penalty.hpp"
#include "settings.hpp"

inline ham::Penalties ham_penalties(const Settings& settings)
{
	const auto weight = [&](const char* key)
	{
		const auto node = settings.at(key);
		if (!node)
			return 0.0;
		const auto value = node.value<double>();
		require(bool(value) && (node.is_integer() || node.is_floating_point()), std::string(key) + " must be numeric");
		return *value;
	};
	ham::Penalties p{ weight("compile.penalty_n"), weight("compile.penalty_s2"), weight("compile.penalty_sz") };
	if (const auto node = settings.at("compile.target_two_s"))
	{
		const auto value = node.value<int64_t>();
		require(node.is_integer() && value && *value >= 0 && *value <= INT32_MAX,
				"compile.target_two_s must be a nonnegative int32");
		p.two_s = int(*value);
	}
	p.validate();
	return p;
}
