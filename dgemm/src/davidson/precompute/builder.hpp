#pragma once
#include "space.hpp"
#include "common/collective.hpp"
#include <omp.h>
#include <utility>

namespace davidson::precompute
{
	class Builder
	{
		Space& tables;

		static Vector allocate(size_t n)
		{
			return Vector(n ? AlignedAllocator<double>{}.allocate(n) : nullptr, Release{ n });
		}

		static int reduction_threads(size_t n)
		{
			return int(std::min<size_t>(omp_get_max_threads(), std::max<size_t>(1, n / 4096)));
		}

		static size_t reduction_stride(size_t limit)
		{
			return (limit + 2 + 7) / 8 * 8;
		}

	  public:
		explicit Builder(Space& space) : tables(space)
		{}

		// Peak for a fresh local solve, after the diagonal and initial vector.
		// The active basis can reach limit before a restart discards directions.
		static size_t solve_bytes(size_t n, size_t limit)
		{
			require(limit <= INT32_MAX, "Davidson subspace exceeds LP64 capacity");
			const uint128 m = limit;
			uint128 bytes	= sizeof(Subspace) + 2 * m * sizeof(Vector);
			bytes += (2 * m + 1) * n * sizeof(double);
			// heff and the destructive dense solve have separate matrix storage.
			bytes += sizeof(Matrix<double>) + sizeof(Projection) + (2 * m * m + m) * sizeof(double);
			bytes += sizeof(Coefficients) + 2 * (m + 1) * sizeof(double);
			bytes +=
				sizeof(Reductions) + (uint128(reduction_stride(limit)) * reduction_threads(n) + m + 2) * sizeof(double);
			require(bytes <= SIZE_MAX, "Davidson workspace size overflow");
			return size_t(bytes);
		}

		bool finite_diagonal(std::span<const double> values) const
		{
			// This Space only publishes a checked diagonal. External vectors still need a scan.
			if (tables.diagonal && values.data() == tables.diagonal->data() && values.size() == tables.diagonal->size())
				return true;
			int invalid = 0;
#pragma omp parallel for simd schedule(static) if (parallel : values.size() >= 4096) reduction(| : invalid)
			for (size_t i = 0; i < values.size(); ++i)
				invalid |= !std::isfinite(values[i]);
			return !invalid;
		}

		template <class Fill>
		std::span<const double> diagonal(size_t n, const binsim::Collective& group, Fill&& fill)
		{
			if (tables.diagonal)
				return *tables.diagonal;
			AlignedVector<double> values;
			binsim::collective_call(group,
									"Davidson: diagonal setup failed on another rank",
									[&]
									{
										values.resize(n);
										fill(std::span<double>(values));
										require(finite_diagonal(values), "Davidson: nonfinite diagonal");
									});
			return tables.diagonal.emplace(std::move(values));
		}

		AlignedVector<double>& state(size_t n, const binsim::Collective& group = {})
		{
			binsim::collective_call(group,
									"Cannot prepare Davidson initial vector on another rank",
									[&]
									{
										if (tables.state && tables.state->size() == n)
											return;
										tables.state.emplace(n);
									});
			return *tables.state;
		}

		Matrix<double>& heff(size_t limit)
		{
			auto& slot = tables.heff;
			if (slot && slot->rows == limit)
				return *slot;
			slot.reset();
			slot = std::make_unique<Matrix<double>>(limit, limit);
			return *slot;
		}

		// Only rank zero needs the destructive eigensolver's packed copy.
		// Changing the active order within a solve never grows the allocation.
		Projection& projection(size_t limit, size_t m)
		{
			auto& slot = tables.projection;
			if (slot && slot->values.size() == limit && slot->matrix.rows == m)
				return *slot;
			if (!slot || slot->values.size() != limit)
			{
				auto data = std::make_unique<Projection>();
				data->matrix.data.reserve(product(limit, limit));
				data->values.resize(limit);
				slot = std::move(data);
			}
			auto& sub = slot->matrix;
			sub.data.resize(m * m);
			sub.rows = sub.cols = m;
			return *slot;
		}

		Coefficients& coefficients(size_t limit)
		{
			auto& slot = tables.coefficients;
			if (slot && slot->current.capacity() >= limit + 1 && slot->previous.capacity() >= limit + 1)
				return *slot;
			auto data = std::make_unique<Coefficients>();
			data->current.reserve(limit + 1);
			data->previous.reserve(limit + 1);
			slot = std::move(data);
			return *slot;
		}

		Reductions& reductions(size_t n, size_t limit)
		{
			auto& slot		  = tables.reductions;
			const int threads = reduction_threads(n);
			if (slot && slot->threads == threads && slot->moments.size() == limit + 2)
				return *slot;
			auto data	  = std::make_unique<Reductions>();
			data->threads = threads;
			data->stride  = reduction_stride(limit);
			data->partial.resize(product(data->stride, threads));
			data->moments.resize(limit + 2);
			slot = std::move(data);
			return *slot;
		}

		Subspace& subspace(size_t n, size_t limit)
		{
			auto& slot = tables.subspace;
			if (slot && slot->n == n && slot->xs.size() == limit)
				return *slot;
			slot.reset();
			auto data = std::make_unique<Subspace>();
			data->n	  = n;
			data->xs.resize(limit);
			data->ax.resize(limit);
			data->trial = allocate(n);
			slot		= std::move(data);
			return *slot;
		}

		// Reserve each vector pair on first use. A restart can free these slots
		// without invalidating the remaining storage or the trial buffer.
		static void direction(Subspace& basis, size_t index)
		{
			if (basis.xs[index] || !basis.n)
				return;
			auto x			= allocate(basis.n);
			basis.ax[index] = allocate(basis.n);
			basis.xs[index] = std::move(x);
		}

		Space& workspace(const binsim::Collective& group, size_t n, size_t limit)
		{
			binsim::collective_call(group,
									"Davidson workspace setup failed on another rank",
									[&]
									{
										subspace(n, limit);
										heff(limit);
										coefficients(limit);
										reductions(n, limit);
									});
			return tables;
		}
	};
}
