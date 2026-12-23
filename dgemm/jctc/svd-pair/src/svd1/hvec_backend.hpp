#pragma once
#include "svd1/cache.hpp"
#include "svd1/kernel.hpp"

namespace hvec_backend
{
	class HvecBackend
	{
	  public:
		HvecBackend(const Space& space, const Compiled<double>& compiled)
			: space_(space),
			  compiled(compiled),
			  kernel(space, compiled)
		{}

		size_t dim() const
		{
			return space_.dim;
		}

		uint64_t payload_bytes() const
		{
			uint64_t bytes = 0;
			for (const auto& group : compiled.groups)
				bytes += (group.az.size() + group.bz.size()) * sizeof(Mask)
					   + (group.wa.data.size() + group.wb.data.size()) * sizeof(double);
			return bytes;
		}

		const Space& space() const
		{
			return space_;
		}

		void apply(const BlockVector<double>& src, BlockVector<double>& dst) const
		{
			kernel.apply(src, dst);
		}

		void apply(const double* src, double* dst) const
		{
			kernel.apply(src, dst);
		}

	  private:
		const Space& space_;
		const Compiled<double>& compiled;
		Kernel<double> kernel;
	};

	inline auto load(const std::string& path)
	{
		return read_ham(path);
	}

	inline auto make_kernel(const auto& ham, const std::string&)
	{
		return HvecBackend(ham.space, ham.compiled);
	}
}
