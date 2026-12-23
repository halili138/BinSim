#pragma once

#include "common/svd2/occupation.hpp"
#include <exception>
#include <omp.h>

namespace svd2::windowed::precompute
{
	inline int worker_count(size_t jobs, int workers)
	{
		return int(std::min(std::max<size_t>(1, jobs), size_t(std::max(1, workers))));
	}

	template <class Build>
	void parallel_for(size_t jobs, int workers, Build&& build)
	{
		const int threads = worker_count(jobs, workers);
		std::exception_ptr failure;
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static)
		for (size_t job = 0; job < jobs; ++job)
		{
			try
			{
				build(job);
			}
			catch (...)
			{
#pragma omp critical(svd2_cpu_precompute_error)
				{
					if (!failure)
						failure = std::current_exception();
				}
			}
		}
		if (failure)
			std::rethrow_exception(failure);
	}

	class OccupationRows
	{
		const Axis& axis;
		std::vector<uint32_t> positions;

	  public:
		explicit OccupationRows(const Axis& axis) : axis(axis)
		{
			// Use direct indexing for dense occupation masks. Sparse axes already
			// have an ordered index and need no additional allocation.
			if (!axis.strings.empty() && axis.strings.back() < 16 * axis.strings.size())
			{
				positions.resize(size_t(axis.strings.back()) + 1, UINT32_MAX);
				for (size_t i = 0; i < axis.strings.size(); ++i)
					positions[axis.strings[axis.order[i] - 1]] = uint32_t(i);
			}
		}

		Mask at(size_t bucket, size_t row) const
		{
			return axis.at(bucket, row);
		}

		uint32_t operator()(size_t bucket, Mask state) const
		{
			if (positions.empty())
				return cuda_hv::local_row(axis, bucket, state);
			if (state >= positions.size())
				throw std::runtime_error("Occupation is outside its axis");
			const auto row	 = positions[state];
			const auto first = axis.offsets[bucket];
			if (row < first || row >= axis.offsets[bucket + 1])
				throw std::runtime_error("Occupation is outside its bucket");
			return uint32_t(row - first);
		}
	};
}
