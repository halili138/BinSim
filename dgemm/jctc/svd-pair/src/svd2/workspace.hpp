#pragma once
#include "config.hpp"
#include "gather/config.hpp"
#include "gemm/workspace.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	// One OpenMP team shares this pool across targets; each worker exclusively
	// owns its slot. Prepare all targets before the team starts. Independent
	// concurrent runtimes must own independent pools.
	template <class T>
	struct Workspace : CpuPureX4Workspace<T>
	{
		static constexpr int pure_width		 = svd2::pure_width;
		static constexpr int pure_rows		 = svd2::pure_rows;
		static constexpr int pure_components = svd2::pure_components;
		static_assert(pure_width > 0 && pure_width <= UINT16_MAX);
		static_assert(pure_rows > 0 && pure_components > 0);

		struct Pure
		{
			std::array<T, pure_width * pure_components> panel;
			std::array<T, pure_rows * pure_width> sum;
		};

		std::vector<Pure> pure;
		std::vector<std::vector<T>> coefficients;

		// Reserve requests below avoid geometric resize growth. Count replacement
		// allocations conservatively together with the current live payload; actual
		// capacities remain authoritative and must be checked after preparation.
		size_t growth_bytes(int workers, bool needs_pure, int64_t components) const
		{
			if (workers < 0 || components < 0)
				throw std::invalid_argument("negative workspace dimensions");
			size_t bytes   = 0;
			const auto add = [&](size_t count, size_t element)
			{
				if (count > (std::numeric_limits<size_t>::max() - bytes) / element)
					throw std::overflow_error("worker workspace size overflow");
				bytes += count * element;
			};
			if (needs_pure && pure.capacity() < size_t(workers))
				add(size_t(workers), sizeof(Pure));
			if (coefficients.capacity() < size_t(workers))
				add(size_t(workers), sizeof(std::vector<T>));
			if (components > 2)
				for (int i = 0; i < workers; ++i)
					if (size_t(i) >= coefficients.size() || coefficients[size_t(i)].capacity() < size_t(components))
						add(size_t(components), sizeof(T));
			return bytes;
		}

		void prepare(int workers, bool needs_pure, int64_t components)
		{
			if (workers < 0 || components < 0)
				throw std::invalid_argument("negative workspace dimensions");
			if (needs_pure && pure.size() < size_t(workers))
			{
				pure.reserve(size_t(workers));
				pure.resize(workers);
			}
			if (coefficients.size() < size_t(workers))
			{
				coefficients.reserve(size_t(workers));
				coefficients.resize(workers);
			}
			if (components > 2)
				for (int i = 0; i < workers; ++i)
					if (coefficients[i].size() < size_t(components))
					{
						coefficients[i].reserve(size_t(components));
						coefficients[i].resize(components);
					}
		}

		size_t bytes() const
		{
			size_t n = sizeof(*this) + pure.capacity() * sizeof(Pure) + coefficients.capacity() * sizeof(std::vector<T>)
					 + this->cpu_x4_bytes();
			for (const auto& c : coefficients)
				n += c.capacity() * sizeof(T);
			return n;
		}
	};

} // namespace svd2
