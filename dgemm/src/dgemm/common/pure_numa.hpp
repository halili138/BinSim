#pragma once

#include "bshu/space.hpp"
#include "../precompute/pure_tables.hpp"
#include "execution.hpp"
#include "thread_groups.hpp"
#include <array>
#include <atomic>
#include <memory>
#include <sys/mman.h>

namespace svd2::windowed
{
	inline constexpr size_t workspace_page_bytes	= 4096;
	inline constexpr size_t workspace_page_elements = workspace_page_bytes / sizeof(double);

	struct PageBufferDelete
	{
		size_t bytes;

		void operator()(double* pointer) const
		{
			munmap(pointer, bytes);
		}
	};

	using PageBuffer = std::unique_ptr<double, PageBufferDelete>;

	inline PageBuffer allocate_pages(size_t elements)
	{
		const size_t bytes = product(elements, sizeof(double));
		void* storage	   = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (storage == MAP_FAILED)
			throw std::bad_alloc();
		return { static_cast<double*>(storage), { bytes } };
	}

	class PureNuma
	{
	  public:
		using Range = NumaRowRange;

		struct Rank
		{
			size_t socket, local;
		};

		struct Socket
		{
			size_t workers = 0;
			std::vector<Range> rows;
		};

		std::vector<Rank> ranks;
		std::vector<Socket> sockets;

		size_t dynamic_bytes() const;

	  private:
		static size_t pages(size_t elements)
		{
			return elements / workspace_page_elements + (elements % workspace_page_elements != 0);
		}

	  public:
		static Range divide(Range range, size_t rank, size_t count)
		{
			const auto length = range.end - range.first;
			const auto each = length / count, extra = length % count;
			const auto first = range.first + rank * each + std::min(rank, extra);
			return { first, first + each + (rank < extra) };
		}

		size_t socket_count() const
		{
			return sockets.size();
		}

		const Rank& rank(size_t tid) const
		{
			return ranks[tid];
		}

		const Socket& socket(size_t i) const
		{
			return sockets[i];
		}

		void touch_wavefunction(const ThreadGroups& placement, const Space& space, std::span<double> values) const
		{
			require(values.size() == space.dim
						&& reinterpret_cast<uintptr_t>(values.data()) % workspace_page_bytes == 0,
					"Expected a page-aligned full CI vector");
			placement.run_team(
				[&](size_t tid)
				{
					const auto& worker = rank(tid);
					const auto& team   = socket(worker.socket);
					for (size_t i = 0; i < space.blocks.size(); ++i)
					{
						const auto& b	= space.blocks[i];
						const auto rows = team.rows[i];
						// A page belongs to the row range containing its first element.
						const Range owned{ pages(b.offset + rows.first * b.nb), pages(b.offset + rows.end * b.nb) };
						const auto part = divide(owned, worker.local, team.workers);
						for (size_t page = part.first; page < part.end; ++page)
							values[page * workspace_page_elements] = 0.;
					}
				});
		}
	};
}
