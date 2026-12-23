#pragma once

#include "bshu/bit.hpp"
#include "data.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <omp.h>
#include <stdexcept>
#include <vector>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	struct LinksTiming
	{
		double index = 0;
		double count = 0;
		double fill	 = 0;
	};

	constexpr int64_t tile_size = 1024;

	inline constexpr int64_t checked_product(int64_t a, int64_t b)
	{
		if (a < 0 || b < 0 || (b && a > INT64_MAX / b))
			throw std::overflow_error("preparation size overflow");
		return a * b;
	}

	inline constexpr int64_t tiles(int64_t n)
	{
		return n ? 1 + (n - 1) / tile_size : 0;
	}

	template <class Ti>
	struct StringHash
	{
		using is_avalanching = void;

		uint64_t operator()(Ti value) const noexcept
		{
			const auto hash = ankerl::unordered_dense::hash<uint64_t>{};
			const auto lo	= hash(static_cast<uint64_t>(value));
			if constexpr (sizeof(Ti) > 8)
				return lo ^ std::rotl(hash(static_cast<uint64_t>(value >> 64)), 1);
			else
				return lo;
		}
	};

	inline auto allocate_indices(int64_t n)
	{
		const auto bytes = checked_product(n, sizeof(int64_t));
		auto* p			 = n ? static_cast<int64_t*>(std::malloc(bytes)) : nullptr;
		if (n && !p)
			throw std::bad_alloc();
		return std::unique_ptr<int64_t, decltype(&std::free)>(p, &std::free);
	}

	// Count by (mask, target interval), prefix once, then fill disjoint intervals.
	// The map is immutable throughout both OpenMP passes. IDs returned to Julia
	// are one based; origins and the tile prefixes are zero based.
	template <class Ti>
	void links(const Ti* strings,
			   int64_t n,
			   const Ti* masks,
			   int64_t nm,
			   int64_t* origins,
			   int64_t* counts,
			   int64_t** src,
			   int64_t** dst,
			   LinksTiming* timing = nullptr)
	{
		using Clock		   = std::chrono::steady_clock;
		const auto elapsed = [](const Clock::time_point& begin)
		{ return std::chrono::duration<double>(Clock::now() - begin).count(); };
		checked_product(n, nm);
		const auto nt	= tiles(n);
		const auto jobs = checked_product(nm, nt);
		auto mark		= Clock::now();
		ankerl::unordered_dense::map<Ti, int64_t, StringHash<Ti>> index;
		index.reserve(n);
		for (int64_t i = 0; i < n; ++i)
			index.emplace(strings[i], i + 1);
		if (timing)
			timing->index = elapsed(mark);
		const auto& lookup = index;
		std::vector<int64_t> offsets(jobs + 1, 0);
		mark = Clock::now();
#pragma omp parallel
		{
#pragma omp for schedule(dynamic)
			for (int64_t job = 0; job < jobs; ++job)
			{
				const auto mask		= masks[job / nt];
				const int64_t first = (job % nt) * tile_size;
				const int64_t last	= std::min(n, first + tile_size);
				int64_t count		= 0;
				for (int64_t i = first; i < last; ++i)
					count += mask == 0 || lookup.find(strings[i] ^ mask) != lookup.end();
				offsets[job + 1] = count;
			}
		}
		if (timing)
			timing->count = elapsed(mark);
		mark = Clock::now();
		for (int64_t job = 0; job < jobs; ++job)
			offsets[job + 1] += offsets[job];
		for (int64_t m = 0; m < nm; ++m)
		{
			origins[m] = offsets[m * nt];
			counts[m]  = offsets[(m + 1) * nt] - origins[m];
		}
		auto sources = allocate_indices(offsets.back());
		auto targets = allocate_indices(offsets.back());
#pragma omp parallel
		{
#pragma omp for schedule(dynamic)
			for (int64_t job = 0; job < jobs; ++job)
			{
				const auto mask		= masks[job / nt];
				const int64_t first = (job % nt) * tile_size;
				const int64_t last	= std::min(n, first + tile_size);
				int64_t out			= offsets[job];
				for (int64_t i = first; i < last; ++i)
				{
					int64_t source = i + 1;
					if (mask != 0)
					{
						const auto found = lookup.find(strings[i] ^ mask);
						if (found == lookup.end())
							continue;
						source = found->second;
					}
					sources.get()[out]	 = source;
					targets.get()[out++] = i + 1;
				}
			}
		}
		*src = sources.release();
		*dst = targets.release();
		if (timing)
			timing->fill = elapsed(mark);
	}

	template <bool IndexRows>
	constexpr void check_bucket_width(int64_t width)
	{
		// Local coordinates and the exclusive loop bound share UInt32.
		if (width < 0 || width > UINT32_MAX)
			throw std::invalid_argument("axis bucket exceeds UInt32 loop bounds");
		if constexpr (IndexRows)
			if (width > INT32_MAX)
				throw std::invalid_argument("alpha bucket exceeds Int32 row-edge indices");
	}

	// Stable bucket scatter preserves ascending target IDs within each bucket.
	// No per-worker axis-sized scratch or edge-sized sorting permutation is needed.
	template <bool IndexRows>
	void bind(int64_t n,
			  int64_t nm,
			  int64_t nb,
			  const int64_t* origins,
			  const int64_t* counts,
			  const int64_t* gsrc,
			  const int64_t* gdst,
			  const int64_t* permutation,
			  const int64_t* bucket_offsets,
			  Range* ranges,
			  uint32_t* src,
			  uint32_t* dst,
			  int64_t* order,
			  int64_t* row_offsets,
			  int32_t* row_edges)
	{
		const auto nr	= checked_product(nm, nb);
		const auto work = checked_product(nm, n);
		if (nb < 0 || nb > INT32_MAX || bucket_offsets[0] != 0 || bucket_offsets[nb] != n)
			throw std::invalid_argument("invalid binding partition");
		for (int64_t b = 0; b < nb; ++b)
		{
			if (bucket_offsets[b + 1] < bucket_offsets[b])
				throw std::invalid_argument("invalid binding partition");
			check_bucket_width<IndexRows>(bucket_offsets[b + 1] - bucket_offsets[b]);
		}
		const int32_t bucket_count = nb;
		std::vector<int32_t> buckets(n);
		std::vector<uint32_t> positions(n);
		std::vector<int64_t> cursors(nr);
#pragma omp parallel
		{
#pragma omp for schedule(dynamic)
			for (int32_t b = 0; b < bucket_count; ++b)
			{
				const int64_t origin = bucket_offsets[b];
				const uint32_t count = bucket_offsets[b + 1] - origin;
				for (uint32_t p = 0; p < count; ++p)
				{
					const int64_t id = permutation[origin + p] - 1;
					buckets[id]		 = b;
					positions[id]	 = p;
				}
			}
#pragma omp for schedule(dynamic)
			for (int64_t m = 0; m < nm; ++m)
			{
				for (int32_t b = 0; b < bucket_count; ++b)
					ranges[m * nb + b] = { 0, 0 };
				for (int64_t e = origins[m]; e < origins[m] + counts[m]; ++e)
					++ranges[m * nb + buckets[gdst[e] - 1]].end;
			}
#pragma omp single
			{
				int64_t offset = 0;
				for (int64_t r = 0; r < nr; ++r)
				{
					const auto count = ranges[r].end;
					ranges[r]		 = { offset, offset + count };
					cursors[r]		 = offset;
					offset += count;
				}
				// Every kernel lookup expects -1 for a missing row. A contiguous
				// byte fill is substantially cheaper than an OpenMP scalar loop for
				// the alpha row-edge table, which can span hundreds of megabytes.
				// The fill must happen once, before the binding loop, and the single
				// region's implicit barrier keeps a late thread from clearing
				// entries that earlier threads have already written.
				if constexpr (IndexRows)
					std::memset(row_edges, 0xFF, size_t(work) * sizeof(int32_t));
			}
#pragma omp for schedule(dynamic)
			for (int64_t m = 0; m < nm; ++m)
			{
				if constexpr (IndexRows)
					for (int32_t b = 0; b < bucket_count; ++b)
						row_offsets[m * nb + b] = m * n + bucket_offsets[b];
				for (int64_t e = origins[m]; e < origins[m] + counts[m]; ++e)
				{
					const int64_t target = gdst[e] - 1;
					const int32_t bucket = buckets[target];
					const int64_t r		 = m * nb + bucket;
					const int64_t out	 = cursors[r]++;
					src[out]			 = positions[gsrc[e] - 1];
					dst[out]			 = positions[target];
					order[out]			 = e + 1;
					if constexpr (IndexRows)
						row_edges[m * n + bucket_offsets[bucket] + positions[target]] =
							static_cast<int32_t>(out - ranges[r].begin);
				}
			}
		}
	}

	template <class Ti, class T>
	struct PhaseJob
	{
		const Ti* strings;
		const int64_t* rows;
		const int64_t* sources;
		const Ti* zs;
		const T* weights;
		T* out;
		int64_t nrows;
		int64_t nz;
		int64_t ncols;
		int64_t stride;
	};

	// One team handles each factor batch. Rows are always one-based permutations;
	// off-diagonal batches also map through sources. Weights/out are column major.
	template <bool MapSources, class Ti, class T>
	void phases(const PhaseJob<Ti, T>* data, int64_t n)
	{
		if (n < 0)
			throw std::invalid_argument("negative phase job count");
		std::vector<int64_t> offsets(n + 1, 0);
		for (int64_t i = 0; i < n; ++i)
		{
			const auto& d = data[i];
			if (d.nrows < 0 || d.nz < 0 || d.ncols < 0 || d.stride < d.nrows)
				throw std::invalid_argument("invalid phase dimensions");
			const auto count = d.ncols ? tiles(d.nrows) : 0;
			if (count > INT64_MAX - offsets[i])
				throw std::overflow_error("phase job count overflow");
			offsets[i + 1] = offsets[i] + count;
		}
		const auto jobs = offsets.back();
#pragma omp parallel
		{
#pragma omp for schedule(dynamic)
			for (int64_t job = 0; job < jobs; ++job)
			{
				const auto i		= std::upper_bound(offsets.begin(), offsets.end(), job) - offsets.begin() - 1;
				const auto& d		= data[i];
				const int64_t first = (job - offsets[i]) * tile_size;
				const int64_t last	= std::min(d.nrows, first + tile_size);
				for (int64_t r = 0; r < d.ncols; ++r)
					for (int64_t row = first; row < last; ++row)
					{
						int64_t source = d.rows[row] - 1;
						if constexpr (MapSources)
							source = d.sources[source] - 1;
						const auto str = d.strings[source];
						T value{};
						for (int64_t z = 0; z < d.nz; ++z)
						{
							const auto& w = d.weights[z + r * d.nz];
							value += (popcnt(str & d.zs[z]) & 1) ? -w : w;
						}
						d.out[row + r * d.stride] = value;
					}
			}
		}
	}

} // namespace svd2
