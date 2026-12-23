#pragma once
#include "operator.hpp"
#include "../dispatch/hvec.hpp"

namespace svd2::windowed
{
	// Use the same placement and window plan for ordinary and profiled calls.
	class DgemmExecution final : public binsim::LinearOperator
	{
		size_t n;

	  public:
		WindowedHv hv;

		DgemmExecution(const ::Space& ci, const svd2::Compiled<double>& op)
			: n(ci.dim),
			  hv(ci, op, omp_get_max_threads())
		{}

		size_t local_size() const override
		{
			return n;
		}

		void apply(std::span<const double> x, std::span<double> hx) override
		{
			const auto a = reinterpret_cast<uintptr_t>(x.data()), b = reinterpret_cast<uintptr_t>(hx.data());
			require(x.size() == n && hx.size() == n && (a < b ? b - a : a - b) >= x.size_bytes(),
					"Expected disjoint CI vectors");
			hv.apply(x, hx);
		}
	};
}
