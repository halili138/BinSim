#pragma once
#include "bshu/base.hpp"
#include <span>
#include <memory>
#include <optional>
#include <utility>

namespace davidson::precompute
{
	// Hv and the vector kernels overwrite entire buffers. Let the parallel
	// writer perform first touch instead of zeroing each vector on one thread.
	struct Release
	{
		size_t count = 0;

		void operator()(double* p) const noexcept
		{
			AlignedAllocator<double>{}.deallocate(p, count);
		}
	};

	using Vector = std::unique_ptr<double[], Release>;

	struct Subspace
	{
		size_t n;
		std::vector<Vector> xs, ax;
		Vector trial;

		// Restart keeps the trial vector and the retained directions in place.
		void discard_from(size_t first)
		{
			for (size_t i = first; i < xs.size(); ++i)
			{
				xs[i].reset();
				ax[i].reset();
			}
		}
	};

	// The dense solver overwrites its input. Keep heff intact between columns.
	struct Projection
	{
		Matrix<double> matrix;
		AlignedVector<double> values;
	};

	struct Coefficients
	{
		std::vector<double> current, previous;
	};

	struct Reductions
	{
		int threads;
		size_t stride;
		AlignedVector<double> partial, moments;
	};

	struct Space
	{
		std::optional<AlignedVector<double>> diagonal;

		// Reused by shape. Each solve replaces the initial values with Ritz vectors.
		std::optional<AlignedVector<double>> state;

		// Only the allocations are reusable. The active basis length, input
		// views, communicator and solution belong to the current solve.
		std::unique_ptr<Matrix<double>> heff;
		std::unique_ptr<Projection> projection;
		std::unique_ptr<Coefficients> coefficients;
		std::unique_ptr<Reductions> reductions;
		std::unique_ptr<Subspace> subspace;
	};
}
