#pragma once

#include "svd2/gemm/pure_x4_kernel.hpp"
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace svd2
{

	// Other scalar types retain their original workspace and never own FP64 slots.
	template <class T>
	struct CpuPureX4Workspace
	{
		size_t cpu_x4_bytes() const
		{
			return 0;
		}
	};

	template <>
	struct CpuPureX4Workspace<double>
	{
	  private:
		using Slot = std::unique_ptr<CpuPureX4Scratch>;
		std::unique_ptr<Slot[]> cpu_x4_slots;
		size_t cpu_x4_workers = 0;

	  public:
		size_t cpu_x4_bytes() const
		{
			return cpu_x4_workers * (sizeof(Slot) + sizeof(CpuPureX4Scratch));
		}

		// Additional peak payload during growth includes the replacement pointer
		// array while the old array remains alive. Numerical slots are never copied.
		size_t cpu_x4_growth_bytes(int workers) const
		{
			if (workers < 0)
				throw std::invalid_argument("negative CPU X4 worker count");
			if (size_t(workers) <= cpu_x4_workers)
				return 0;
			const size_t maximum = std::numeric_limits<size_t>::max();
			const size_t count	 = size_t(workers);
			if (count > maximum / sizeof(Slot)
				|| count - cpu_x4_workers > (maximum - count * sizeof(Slot)) / sizeof(CpuPureX4Scratch))
				throw std::overflow_error("CPU X4 worker workspace size overflow");
			return count * sizeof(Slot) + (count - cpu_x4_workers) * sizeof(CpuPureX4Scratch);
		}

		void prepare_cpu_x4(int workers)
		{
			if (!cpu_x4_growth_bytes(workers))
				return;
			std::unique_ptr<Slot[]> next(new Slot[size_t(workers)]);
			for (size_t i = cpu_x4_workers; i < size_t(workers); ++i)
			{
				// No parentheses: numerical pages are first touched by the worker.
				next[i].reset(new CpuPureX4Scratch);
				next[i]->counters = {};
			}
			for (size_t i = 0; i < cpu_x4_workers; ++i)
				next[i] = std::move(cpu_x4_slots[i]);
			cpu_x4_slots   = std::move(next);
			cpu_x4_workers = size_t(workers);
		}

		bool cpu_x4_prepared(int workers) const
		{
			return workers >= 0 && size_t(workers) <= cpu_x4_workers;
		}

		CpuPureX4Scratch& cpu_x4(int worker)
		{
			return *cpu_x4_slots[size_t(worker)];
		}

		void reset_cpu_x4_counters(int workers)
		{
			if (!cpu_x4_prepared(workers))
				throw std::invalid_argument("CPU X4 counter reset exceeds prepared workers");
			// Reset inactive slots as well, so smaller later teams cannot expose stale
			// counts. Numerical arrays remain untouched; workers own all increments.
			for (size_t i = 0; i < cpu_x4_workers; ++i)
				cpu_x4_slots[i]->counters = {};
		}

		CpuPureX4Counters cpu_x4_counters() const
		{
			CpuPureX4Counters result{};
			for (size_t i = 0; i < cpu_x4_workers; ++i)
			{
				const auto& counters = cpu_x4_slots[i]->counters;
				result.alpha_panels += counters.alpha_panels;
				result.beta_panels += counters.beta_panels;
				result.alpha_calls += counters.alpha_calls;
				result.beta_calls += counters.beta_calls;
				result.alpha_sparse_calls += counters.alpha_sparse_calls;
				result.alpha_sparse_madds += counters.alpha_sparse_madds;
			}
			return result;
		}
	};

} // namespace svd2
