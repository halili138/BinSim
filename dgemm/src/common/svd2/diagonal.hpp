#pragma once
#include "bshu/svd1/compiler.hpp"
#include "bshu/space.hpp"

namespace svd2
{
	void expand_diagonal(const ::Space& space,
						 std::span<const Retained<double>> factors,
						 std::span<const size_t> ids,
						 std::span<double> values);
}
