#pragma once
#include "svd2/cache.hpp"
#include "svd2/runtime.hpp"

namespace hvec_backend
{
	class HvecBackend
	{
	  public:
		// run_cli retains the cache for the complete lifetime of this backend.
		HvecBackend(const Space& space, const svd2::Compiled<double>& compiled, const std::string& contraction)
			: runtime(std::shared_ptr<const Space>(&space, [](const Space*) {}),
					  std::shared_ptr<const svd2::Compiled<double>>(&compiled, [](const auto*) {}),
					  svd2::cpu_backend(contraction))
		{}

		size_t dim() const
		{
			return runtime.space().dim;
		}

		void prepare(uint64_t memory_budget) const
		{
			runtime.prepare_kernels();
			runtime.prepare_apply(memory_budget, product(product(dim(), sizeof(double)), 2));
		}

		uint64_t payload_bytes() const
		{
			return runtime.payload_bytes();
		}

		auto contraction_info() const
		{
			return runtime.backend_info();
		}

		const Space& space() const
		{
			return runtime.space();
		}

		void apply(const BlockVector<double>& src, BlockVector<double>& dst) const
		{
			runtime.apply(src, dst);
		}

		void apply(const double* src, double* dst) const
		{
			runtime.apply(src, dst);
		}

	  private:
		mutable svd2::Runtime<double> runtime;
	};

	inline auto load(const std::string& path)
	{
		return svd2::read_ham(path);
	}

	inline auto make_kernel(const auto& ham, const std::string& contraction)
	{
		return HvecBackend(ham.space, ham.compiled, contraction);
	}
}
