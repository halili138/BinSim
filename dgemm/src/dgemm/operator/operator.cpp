#include "operator.hpp"
#include "execution.hpp"
#include "../precompute/builder.hpp"

namespace svd2::windowed
{
	std::unique_ptr<binsim::LinearOperator> make_operator(bshu::InputBuilder& input)
	{
		return std::make_unique<DgemmExecution>(input.basis(), precompute::Builder::factors(input));
	}
}
