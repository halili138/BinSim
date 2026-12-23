// Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
// Original author: Qiming Sun <osirpt.sun@gmail.com>
// SPDX-License-Identifier: Apache-2.0
// Single-root solver adapted from PySCF davidson.py for C++ operator callbacks.
// See third_party/pyscf/{LICENSE,NOTICE}.
#pragma once

#include "precompute/builder.hpp"
#include "common/linear_operator.hpp"
#include "profile.hpp"
#include "vector.hpp"
#include "bshu/blas_threads.hpp"
#include "bshu/linalg.hpp"
#include <array>
#include <exception>
#include <functional>
#include <numeric>
#include <span>

namespace davidson
{
	struct Options
	{
		size_t max_cycle = 9999, max_space = 20;
		double tol = 1e-10, tol_residual = 1e-7, lindep = 1e-18, level_shift = 1e-3;
		bool follow_state = false;
		// Remaining per-rank bytes for the in-core subspace, after reserving the diagonal.
		size_t memory_bytes = SIZE_MAX;
		std::function<void(const Step&)> progress;
	};

	namespace detail
	{
		inline size_t capacity(const binsim::LinearOperator& op, const Options& o)
		{
			const auto& comm = op.collective();
			const std::array counts{ op.dimension(), o.max_cycle, o.max_space, size_t(o.follow_state) };
			const std::array values{ o.tol, o.tol_residual, o.lindep, o.level_shift };
			comm.agree(std::as_bytes(std::span(counts)));
			comm.agree(std::as_bytes(std::span(values)));
			require(op.dimension() && o.max_cycle && o.max_space, "Invalid Davidson dimensions or iteration limits");
			require(std::ranges::all_of(values, [](double v) { return std::isfinite(v); }) && o.tol >= 0
						&& o.tol_residual >= 0 && o.lindep >= 0,
					"Invalid Davidson tolerances or level shift");
			const auto n = op.local_size();
			std::array<uint64_t, 1> total{ n };
			comm.sum(total);
			require(total[0] == op.dimension(), "Davidson partitions do not cover the global dimension");
			// PySCF requires a strict margin of (2*m+3) vectors. The tightest
			// worker sets m for all ranks, regardless of basis partition size.
			const size_t requested = std::min(o.max_space, o.max_cycle);
			size_t limit		   = requested;
			if (n)
			{
				const auto slots = o.memory_bytes ? (o.memory_bytes - 1) / product(n, sizeof(double)) : 0;
				limit			 = std::min(limit, slots > 3 ? (slots - 3) / 2 : 0);
			}
			limit = comm.min(limit);
			require(limit >= std::min<size_t>(requested, 2), "Davidson cannot fit the minimum in-core subspace");
			require(limit <= INT32_MAX, "Davidson subspace exceeds LP64 capacity");
			return limit;
		}

		// All ranks must observe identical energy, coefficients and root signs.
		// A failed rank-zero dense solve is signaled before anyone enters the next reduction.
		inline double lowest(precompute::Builder& make,
							 const binsim::Collective& comm,
							 const Matrix<double>& heff,
							 size_t m,
							 std::vector<double>& coeff)
		{
			coeff.resize(m + 1);
			std::exception_ptr failure;
			if (!comm.rank())
			{
				try
				{
					auto& projection = make.projection(heff.rows, m);
					auto& sub		 = projection.matrix;
					for (size_t col = 0; col < m; ++col)
						std::copy_n(&heff(0, col), m, &sub(0, col));
					ScopedBlasThreads single(BlasThreadMode::Single);
					eigen(sub, std::span(projection.values).first(m));
					coeff.back() = projection.values.front();
					std::copy_n(sub.data.begin(), m, coeff.begin());
				}
				catch (...)
				{
					failure		 = std::current_exception();
					coeff.back() = std::numeric_limits<double>::quiet_NaN();
				}
			}
			comm.broadcast(coeff);
			if (failure)
				std::rethrow_exception(failure);
			check_finite(coeff);
			const double energy = coeff.back();
			coeff.pop_back();
			return energy;
		}
	}

	// Lowest real root. State contains the initial guess on entry and the last
	// Ritz vector on return. All ranks participate, including empty partitions.
	// Reuse this builder for sequential solves. The work arrays contain no
	// persisted inputs or active basis, including after a failed invocation.
	inline Result solve(precompute::Builder& make,
						binsim::LinearOperator& op,
						std::span<const double> diagonal,
						AlignedVector<double>& state,
						const Options& options = {})
	{
		Result result;
		const auto& comm = op.collective();
		const auto n	 = op.local_size();
		require(comm.all(diagonal.size() == n && state.size() == n && (!n || state.data() != diagonal.data())
						 && make.finite_diagonal(diagonal)),
				"Invalid Davidson state or diagonal");
		const auto limit  = detail::capacity(op, options);
		result.max_space  = limit;
		const bool notify = !comm.all(!options.progress);
		const auto now	  = [&] { return options.progress ? omp_get_wtime() : 0.; };

		auto& work	   = make.workspace(comm, n, limit);
		auto& basis	   = *work.subspace;
		auto& trial	   = basis.trial;
		auto& heff	   = *work.heff;
		auto& coeff	   = work.coefficients->current;
		auto& previous = work.coefficients->previous;
		coeff.clear();
		previous.clear();
		detail::Vectors vectors(comm, diagonal, *work.reductions);
		size_t active	 = 0;
		const auto local = [n](const detail::Vector& v) { return std::span<double>{ v.get(), n }; };
		vectors.normalize(state, trial, options.lindep);

		for (size_t cycle = 0; cycle < options.max_cycle; ++cycle)
		{
			const double start = now();
			// Only the first m slots are live. The trial and image overwrite
			// any previous contents before a basis vector can be read.
			binsim::collective_call(comm,
									"Davidson vector allocation failed on another rank",
									[&] { make.direction(basis, active); });
			const auto m = ++active;
			auto xs		 = std::span(basis.xs).first(m);
			auto ax		 = std::span(basis.ax).first(m);
			xs.back().swap(trial);
			binsim::collective_call(comm,
									"Davidson operator failed on another rank",
									[&] { op.apply(local(xs.back()), local(ax.back())); });
			const double after_hv = now();

			const auto column = vectors.project(ax, local(xs.back()));
			require(std::ranges::all_of(column, [](double v) { return std::isfinite(v); }),
					"Nonfinite Davidson projection");
			for (size_t j = 0; j < m; ++j)
				heff(m - 1, j) = heff(j, m - 1) = column[j];
			previous.swap(coeff);
			const double old_energy = result.energy, last_residual = result.residual;
			result.energy = detail::lowest(make, comm, heff, m, coeff);
			// As in PySCF, a root change invalidates the previous energy match.
			const bool matched =
				m == 1 || std::abs(std::inner_product(previous.begin(), previous.end(), coeff.begin(), 0.)) > .5;
			const double de			   = matched ? result.energy - old_energy : result.energy;
			const double after_project = now();

			const bool boundary = m == limit && m > 1 && cycle + 1 < options.max_cycle;
			detail::Input correction;
			double norm2 = 0., xhx = 0., r2;
			if (boundary)
			{
				r2 = vectors.restart(xs, ax, coeff, result.energy, xs.back(), trial, norm2, xhx);
				require(std::isfinite(norm2) && norm2 > options.lindep && std::isfinite(xhx),
						"Invalid Davidson restart vector");
			}
			else
				r2 = vectors.ritz(xs, ax, coeff, result.energy, options.level_shift, trial, correction);
			require(std::isfinite(r2) && r2 >= 0, "Invalid Davidson residual");
			result.residual			= std::sqrt(r2);
			const double after_ritz = now();

			const bool small = result.residual < options.tol_residual;
			result.converged = std::abs(de) < options.tol && small;
			bool done		 = result.converged || cycle + 1 == options.max_cycle || limit == 1;
			const bool jump =
				options.follow_state && m > 3 && result.residual > 1 && result.residual > 3 * last_residual;
			if (!jump && r2 <= options.lindep)
			{
				result.converged = small;
				done			 = true;
			}
			const bool restore = jump && !done;
			const bool restart = boundary && !done && !restore;
			if (restore)
			{
				// The old basis except its last vector is intact even at a restart boundary.
				vectors.combine(xs, previous, local(trial));
				vectors.normalize(local(trial), trial, options.lindep);
				++result.restores;
			}
			else if (!done)
			{
				if (restart)
				{
					// Replace the entire subspace with x and Hx, reusing the
					// old first image as correction scratch. No extra Hv.
					xs.front().swap(xs.back());
					ax.front().swap(trial);
					active = 1;
					basis.discard_from(active);
					xs = xs.first(active);
					ax = ax.first(active);
					vectors.scale(local(xs[0]), local(xs[0]), norm2);
					vectors.scale(local(ax[0]), local(ax[0]), norm2);
					heff(0, 0) = xhx / norm2;
					coeff.assign(1, 1.);
					vectors.ritz(xs, ax, coeff, heff(0, 0), options.level_shift, trial, correction);
					++result.restarts;
				}
				if (!vectors.orthogonalize(xs, trial, correction, options.lindep))
				{
					result.converged = small;
					done			 = true;
				}
			}
			if (done)
			{
				if (boundary)
					vectors.scale(local(xs.back()), state, 1.);
				else
					vectors.combine(xs, coeff, state);
			}

			result.iterations = cycle + 1;
			if (notify)
			{
				const double end = now();
				const Timings time{ after_hv - start,
									after_project - after_hv,
									after_ritz - after_project,
									end - after_ritz,
									end - start };
				bool cached	  = done;
				const auto x0 = [&]() -> std::span<const double>
				{
					if (boundary && !done)
						return local(xs.back());
					if (!cached)
					{
						vectors.combine(xs, coeff, state);
						cached = true;
					}
					return state;
				};
				const Step step{ cycle,	  m,	   result.energy, de,			result.residual, result.converged,
								 restart, restore, time,		  std::cref(x0) };
				binsim::collective_call(comm,
										"Davidson progress callback failed on another rank",
										[&]
										{
											if (options.progress)
												options.progress(step);
										});
			}
			if (done)
				break;
			if (restore)
			{
				active = 0;
				basis.discard_from(active);
			}
		}
		return result;
	}
}
