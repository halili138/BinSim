#pragma once

#include "pure_numa.hpp"
#include "../precompute/pure_tables.hpp"

namespace svd2::windowed
{
	// Each full CCD owns a contiguous range of spectator windows. Its
	// teams alternate two buffers to pack ahead of the current contraction.
	class QuartetWindows
	{
		static constexpr size_t ccd = dgemm_profile.cores_per_ccd;

		struct alignas(64) Step
		{
			std::atomic<size_t> value{};
		};

		std::unique_ptr<Step[]> ready;
		std::span<const ThreadGroups::Worker> workers;
		std::span<const ThreadGroups::Group> groups;

	  public:
		static constexpr size_t tile = quartet_columns * quartet_rows;
		size_t stride				 = 0;

		void prepare(const ThreadGroups& placement, size_t count, size_t packed, size_t subsets, size_t mixed)
		{
			ready			= std::make_unique<Step[]>(count);
			workers			= placement.workers;
			groups			= placement.groups;
			const bool full = std::ranges::all_of(groups, [](const auto& group) { return group.workers == ccd; });
			// Two slots per four cooperating workers, one for an independent worker.
			const size_t slot = packed + subsets;
			const size_t each = std::max(mixed / count, tile + (full ? (slot + 1) / 2 : slot));
			stride = (each + workspace_page_elements - 1) / workspace_page_elements * workspace_page_elements;
		}

		void reset(size_t tid) const
		{
			ready[tid].value.store(0, std::memory_order_relaxed);
		}

		size_t index(size_t tid) const
		{
			return workers[tid].ordered_rank;
		}

		struct Group
		{
			size_t leader, member, size, first, width;
		};

		Group group(size_t tid) const
		{
			const auto& pos	  = workers[tid];
			const size_t rank = pos.ordered_rank;
			if (groups[pos.group].workers != ccd)
				return { rank, 0, 1, rank, 1 };
			constexpr size_t size = ccd / 2;
			const size_t member	  = pos.rank % size;
			return { rank - member, member, size, rank - pos.rank, ccd };
		}

		void publish(const Group& group, size_t epoch) const
		{
			ready[group.leader + group.member].value.store(epoch, std::memory_order_release);
			for (size_t i = 0; i < group.size; ++i)
				while (ready[group.leader + i].value.load(std::memory_order_acquire) < epoch)
					_mm_pause();
		}
	};
}
