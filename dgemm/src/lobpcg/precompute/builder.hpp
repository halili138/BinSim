#pragma once
#include "space.hpp"
#include "common/collective.hpp"
#include <omp.h>
#include <utility>

namespace lobpcg::precompute
{
	class Builder
	{
		Space& tables;

		static constexpr size_t work_blocks = 5;

		static void columns(std::vector<AlignedVector<double>>& slot, size_t count, size_t n)
		{
			if (slot.size() == count && slot.front().size() == n)
				return;
			slot.clear();
			std::vector<AlignedVector<double>> data(count);
			for (auto& column : data)
				column.resize(n);
			slot = std::move(data);
		}

		void scratch(size_t roots, size_t n)
		{
			columns(tables.scratch, product(work_blocks, roots), n);
		}

		template <class T>
		static Matrix<T>& matrix(Matrix<T>& slot, size_t rows, size_t cols)
		{
			if (slot.rows == rows && slot.cols == cols)
				return slot;
			slot.data.resize(product(rows, cols));
			slot.rows = rows;
			slot.cols = cols;
			return slot;
		}

		static size_t workers(bool parallel)
		{
			return parallel ? size_t(omp_get_max_threads()) : 1;
		}

		template <class T>
		static size_t worker_stride(size_t entries)
		{
			constexpr size_t line = AlignedAllocator<T>::alignment / sizeof(T);
			return product((entries + line - 1) / line, line);
		}

		template <class T>
		static Matrix<T>& worker_columns(Matrix<T>& slot, size_t entries, bool parallel)
		{
			return matrix(slot, worker_stride<T>(entries), workers(parallel));
		}

	  public:
		explicit Builder(Space& space) : tables(space)
		{}

		static size_t local_size_limit(size_t roots, size_t bytes)
		{
			require(roots > 0, "LOBPCG: invalid root count");
			// One diagonal plus X, AX, P, AP, W and AW for each root.
			return bytes / sizeof(double) / (1 + product(1 + work_blocks, roots));
		}

		// Single real root, local host operations, fresh workspace. X and the
		// diagonal already exist. Only AX, P, AP, W and AW need full columns.
		static size_t solve_bytes(size_t n, size_t max_iterations)
		{
			using Sum			 = detail::CompensatedSum<double>;
			const size_t threads = workers(!omp_in_parallel() && n >= 4096);
			const size_t m		 = n == 1 ? 1 : 1 + std::min(size_t(2), max_iterations);
			uint128 bytes		 = work_blocks * (sizeof(AlignedVector<double>) + uint128(n) * sizeof(double));
			bytes += (1 + work_blocks) * sizeof(std::span<double>);
			// Search reserves basis and image pointers for three inputs and two
			// destinations. Ritz values, residual coefficients and the result persist.
			bytes += 2 * (3 + 2) * sizeof(std::span<double>*) + (3 + 2 + 2) * sizeof(double);
			bytes += threads * sizeof(detail::NormPartial);
			bytes += m * m * sizeof(double) + threads * worker_stride<Sum>(m * m) * sizeof(Sum);
			if (m >= 2)
				bytes += 4 * sizeof(double); // First two-column update.
			// Growing the Gram reduction from 2x2 to 3x3 overlaps the old
			// padded columns. This also covers the subsequent update resize
			// from four to at most eight doubles, after the old columns are gone.
			if (m == 3)
				bytes += threads * worker_stride<Sum>(4) * sizeof(Sum);
			require(bytes <= SIZE_MAX, "LOBPCG: workspace size overflow");
			return size_t(bytes);
		}

		bool finite_diagonal(std::span<const double> values) const
		{
			// The Space publishes its diagonal only after the collective check.
			if (tables.diagonal && tables.diagonal->data() == values.data() && tables.diagonal->size() == values.size())
				return true;
			const size_t n = values.size();
			int invalid	   = 0;
#pragma omp parallel for simd if (parallel : !omp_in_parallel() && n >= 4096) schedule(static) reduction(| : invalid)
			for (size_t i = 0; i < n; ++i)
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
									"LOBPCG: diagonal setup failed on another rank",
									[&]
									{
										values.resize(n);
										fill(std::span<double>(values));
										require(finite_diagonal(values), "LOBPCG: nonfinite diagonal");
									});
			return tables.diagonal.emplace(std::move(values));
		}

		std::vector<AlignedVector<double>>& states(size_t roots, size_t n, const binsim::Collective& group = {})
		{
			binsim::collective_call(group,
									"Cannot prepare LOBPCG initial block on another rank",
									[&]
									{
										require(roots > 0, "LOBPCG: empty initial block");
										columns(tables.states, roots, n);
									});
			return tables.states;
		}

		template <class T>
		Matrix<T>& projected(size_t n)
		{
			return matrix(std::get<Matrix<T>>(tables.projected), n, n);
		}

		template <class T>
		Matrix<T>& update(size_t n, size_t roots)
		{
			return matrix(std::get<Matrix<T>>(tables.update), n, product(2, roots));
		}

		template <class T>
		Matrix<T>& residual()
		{
			return matrix(std::get<Matrix<T>>(tables.residual), 2, 1);
		}

		Matrix<double>& compact_gram(size_t n)
		{
			return matrix(tables.compact_gram, n, product(2, n));
		}

		Matrix<long double>& coefficients(size_t n)
		{
			return matrix(tables.coefficients, n, n);
		}

		std::span<double> ritz_values(size_t n)
		{
			if (tables.ritz_values.size() != n)
				tables.ritz_values.resize(n);
			return tables.ritz_values;
		}

		std::span<detail::NormPartial> norm_partials(bool parallel)
		{
			const auto n = workers(parallel);
			if (tables.norm_partials.size() != n)
				tables.norm_partials.resize(n);
			return tables.norm_partials;
		}

		std::span<detail::SearchMoments> search_partials(bool parallel)
		{
			const auto n = workers(parallel);
			if (tables.search_partials.size() != n)
				tables.search_partials.resize(n);
			return tables.search_partials;
		}

		template <class T>
		Matrix<detail::CompensatedSum<T>>& gram_sums(size_t entries, bool parallel)
		{
			using Partial = Matrix<detail::CompensatedSum<T>>;
			return worker_columns(std::get<Partial>(tables.gram_sums), entries, parallel);
		}

		template <class T>
		Matrix<T>& combine_rows(size_t entries, bool parallel)
		{
			return worker_columns(std::get<Matrix<T>>(tables.combine_rows), entries, parallel);
		}

		template <class Vector>
		Search<Vector>& search(size_t roots)
		{
			auto& slot			   = std::get<Search<Vector>>(tables.search);
			const size_t max_basis = product(3, roots), output = product(2, roots);
			slot.basis.reserve(max_basis);
			slot.images.reserve(max_basis);
			slot.destinations.reserve(output);
			slot.adestinations.reserve(output);
			return slot;
		}

		Workspace<std::span<double>> workspace(std::span<AlignedVector<double>> states, const binsim::Collective& group)
		{
			const size_t k = states.size();
			auto& views	   = tables.views;
			views.clear();
			binsim::collective_call(group,
									"LOBPCG: workspace setup failed on another rank",
									[&]
									{
										scratch(k, states.front().size());
										views.reserve(product(1 + work_blocks, k));
									});
			for (auto& x : states)
				views.emplace_back(x);
			for (auto& v : tables.scratch)
				views.emplace_back(v);
			const auto block = [&](size_t i) { return std::span(views).subspan(i * k, k); };
			return { block(0), block(1), block(2), block(3), block(4), block(5) };
		}
	};
}
