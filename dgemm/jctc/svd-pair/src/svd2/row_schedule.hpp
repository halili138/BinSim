#pragma once
#include <cstdint>
#include <omp.h>
#include <stdexcept>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	// OpenMP owns the team and dynamically distributes target rows or pure tiles.
	class RowScheduler
	{
	  public:
		template <class F>
		static int for_each(int64_t rows, F&& visit)
		{
			if (rows < 0)
				throw std::invalid_argument("negative row schedule dimensions");
			if (!rows)
				return 0;
			int workers = 0;
#pragma omp parallel
			{
				const int tid = omp_get_thread_num();
				if (tid == 0)
					workers = omp_get_num_threads();
#pragma omp for schedule(dynamic)
				for (int64_t j = 0; j < rows; ++j)
					visit(tid, j);
			}
			return workers;
		}
	};

} // namespace svd2
