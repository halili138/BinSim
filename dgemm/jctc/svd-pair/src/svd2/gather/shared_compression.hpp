#pragma once

#include "svd2/gather/config.hpp"
#include "svd2/data.hpp"
#include <algorithm>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	template <class T>
	struct CompressedPhase
	{
		T amplitude;
		std::vector<int8_t> signs;
	};

	template <class T>
	struct CompressedGroup
	{
		int64_t a = -1;
		int64_t b = -1;
		T weight{};
	};

	// Borrows immutable runtime data; it owns no edge-sized allocations.
	template <class T>
	struct CompressionView
	{
		std::span<const Group<T>> source_groups;
		// Empty on the packed path; the original UInt32 buffers have been freed.
		std::span<const uint32_t> beta_src32;
		std::span<const uint32_t> beta_dst32;
		std::span<const uint16_t> beta_src;
		std::span<const uint16_t> beta_dst;
		std::span<const CompressedPhase<T>> phases;
		std::span<const CompressedGroup<T>> scalar_groups;
		int64_t compressed_groups = 0;
		bool packed				  = false;
	};

	// One owner per Runtime, shared by all target kernels of that runtime.
	template <class T>
	class SharedCompression
	{
		std::vector<uint16_t> beta_src;
		std::vector<uint16_t> beta_dst;
		std::vector<uint32_t> beta_src32;
		std::vector<uint32_t> beta_dst32;
		std::vector<CompressedPhase<T>> phases;
		std::vector<CompressedGroup<T>> scalar_groups;
		CompressionView<T> borrowed;

	  public:
		SharedCompression(std::span<const Group<T>> groups,
						  std::vector<uint32_t> src,
						  std::vector<uint32_t> dst,
						  uint32_t max_beta)
		{
			if (src.size() != dst.size())
				throw std::invalid_argument("beta connection sizes differ");
			borrowed.source_groups = groups;
			if constexpr (svd2::allow_beta_index16)
			{
				borrowed.packed = max_beta <= UINT16_MAX;
				for (size_t i = 0; borrowed.packed && i < src.size(); ++i)
					if (src[i] > UINT16_MAX || dst[i] > UINT16_MAX)
					{
						borrowed.packed = false;
						break;
					}
				if (borrowed.packed && !src.empty())
				{
					beta_src.assign(src.begin(), src.end());
					beta_dst.assign(dst.begin(), dst.end());
				}
			}
			if (!borrowed.packed)
			{
				beta_src32 = std::move(src);
				beta_dst32 = std::move(dst);
			}
			// Drop the preparation representation before building phase caches.
			std::vector<uint32_t>().swap(src);
			std::vector<uint32_t>().swap(dst);
			if constexpr (svd2::phase_compress)
			{
				scalar_groups.resize(groups.size());
				std::map<const T*, std::pair<int64_t, int64_t>> cache;
				const auto compress = [&](const T* p, int64_t n) -> int64_t
				{
					if (!n)
						return -1;
					auto found = cache.find(p);
					if (found != cache.end())
						return found->second.first == n ? found->second.second : -1;
					CompressedPhase<T> entry{ p[0], {} };
					entry.signs.resize(n);
					for (int64_t i = 0; i < n; ++i)
					{
						if (p[i] == entry.amplitude)
							entry.signs[i] = 1;
						else if (p[i] == -entry.amplitude)
							entry.signs[i] = -1;
						else
						{
							cache[p] = { n, -1 };
							return -1;
						}
					}
					const int64_t id = phases.size();
					phases.push_back(std::move(entry));
					cache[p] = { n, id };
					return id;
				};
				for (size_t i = 0; i < groups.size(); ++i)
				{
					const auto& g = groups[i];
					if (g.kind != 3 || g.ka != 1 || g.kb != 1)
						continue;
					auto& e = scalar_groups[i];
					e.a		= compress(g.a_phi, g.a_stride);
					e.b		= compress(g.b_phi, g.b_stride);
					if (e.a >= 0 && e.b >= 0)
					{
						e.weight = g.core[0] * phases[e.a].amplitude * phases[e.b].amplitude;
						++borrowed.compressed_groups;
					}
				}
			}
			borrowed.beta_src	   = beta_src;
			borrowed.beta_dst	   = beta_dst;
			borrowed.beta_src32	   = beta_src32;
			borrowed.beta_dst32	   = beta_dst32;
			borrowed.phases		   = phases;
			borrowed.scalar_groups = scalar_groups;
		}

		SharedCompression(const SharedCompression&)			   = delete;
		SharedCompression& operator=(const SharedCompression&) = delete;

		CompressionView<T> view() const
		{
			return borrowed;
		}

		size_t bytes() const
		{
			size_t n = sizeof(*this) + (beta_src.capacity() + beta_dst.capacity()) * sizeof(uint16_t);
			n += (beta_src32.capacity() + beta_dst32.capacity()) * sizeof(uint32_t);
			n += phases.capacity() * sizeof(CompressedPhase<T>) + scalar_groups.capacity() * sizeof(CompressedGroup<T>);
			for (const auto& p : phases)
				n += p.signs.capacity() * sizeof(int8_t);
			return n;
		}
	};

} // namespace svd2
