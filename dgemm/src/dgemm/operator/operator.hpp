#pragma once
#include "common/linear_operator.hpp"
#include "bshu/svd2/cache.hpp"

namespace svd2::windowed
{
	// InputSpace owns the canonical basis and must outlive the returned operator.
	std::unique_ptr<binsim::LinearOperator> make_operator(bshu::InputBuilder& input);
}
