#pragma once
#include "common/profiled_operator.hpp"
#include "bshu/svd2/cache.hpp"
#include <memory>

namespace svd2::windowed
{
	// InputSpace owns the canonical basis and must outlive the returned operator.
	std::unique_ptr<binsim::ProfiledOperator> make_profiled_operator(bshu::InputBuilder& input);
}
