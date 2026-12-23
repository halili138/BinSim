#pragma once
#include "precompute/builder.hpp"
#include "profile.hpp"
#include "vector.hpp"
#include "common/linear_operator.hpp"
#include <array>
#include <bit>
#include <functional>
#include <span>
#include <type_traits>

namespace lobpcg
{
	// Standard real symmetric / complex Hermitian eigenproblem A X = X Lambda.
	// Compute the smallest eigenpairs; the initial block must contain components
	// in the desired eigenspace. No full-vector allocation or storage access here.
	struct Options
	{
		size_t max_iterations		= 200;
		double absolute_tolerance	= 1e-8;
		double relative_tolerance	= 0;
		double dependence_tolerance = 1e-10;
		// Reapply A and restart the recurrence periodically. Zero disables periodic
		// refresh only; convergence and all other returns still use fresh A X.
		size_t residual_refresh = 20;
		bool timing				= false;
		// A rank may request progress after residual checks, including the final state.
		std::function<void(const Result&)> progress;
	};

	namespace detail
	{
		// Twice-reorthogonalized modified Gram-Schmidt. Apply the same operations
		// to cached A-images, without another operator application. Normalize first
		// so the rank test is relative to the candidate, not its residual magnitude.
		template <class Ops>
		bool orthogonalize(Ops& ops,
						   typename Ops::Vector& v,
						   typename Ops::Vector* av,
						   std::span<const typename Ops::Vector* const> basis,
						   std::span<const typename Ops::Vector* const> images,
						   double tolerance,
						   Timings& timings)
		{
			Timer timer(timings, Phase::Orthogonalization);
			using Scalar		= typename Ops::Scalar;
			const double before = norm(ops, v);
			if (before == 0)
				return false;
			double after = 0;
			if (basis.empty())
				after = axpby_norm(ops, Scalar(1 / before), v, Scalar(0), v);
			else
				ops.axpby(Scalar(1 / before), v, Scalar(0), v);
			if (av)
				ops.axpby(Scalar(1 / before), *av, Scalar(0), *av);
			for (int pass = 0; pass < 2; ++pass)
				for (size_t i = 0; i < basis.size(); ++i)
				{
					const Scalar c = ops.dot(*basis[i], v);
					require(finite_value(c), "LOBPCG: nonfinite inner product");
					if (pass == 1 && i + 1 == basis.size())
						after = axpby_norm(ops, -c, *basis[i], Scalar(1), v);
					else
						ops.axpby(-c, *basis[i], Scalar(1), v);
					if (av)
						ops.axpby(-c, *images[i], Scalar(1), *av);
				}
			if (after <= tolerance)
				return false;
			ops.axpby(Scalar(1 / after), v, Scalar(0), v);
			if (av)
				ops.axpby(Scalar(1 / after), *av, Scalar(0), *av);
			return true;
		}

		template <class DenseEigen, class T>
		void diagonalize(DenseEigen& dense_eigen, Matrix<T>& projected, std::span<double> values, Timings& timings)
		{
			{
				Timer timer(timings, Phase::Eigensolve);
				dense_eigen(projected, values);
			}
			require(std::is_sorted(values.begin(), values.end())
						&& std::ranges::all_of(values, [](double value) { return std::isfinite(value); }),
					"LOBPCG: dense eigensolver must return finite ascending eigenvalues");
			check_finite(projected.data);
		}

		template <class Ops, class DenseEigen>
		const Matrix<typename Ops::Scalar>& rayleigh_ritz(precompute::Builder& make,
														  Ops& ops,
														  std::span<const typename Ops::Vector* const> basis,
														  std::span<const typename Ops::Vector* const> images,
														  DenseEigen& dense_eigen,
														  std::span<double> values,
														  Timings& timings)
		{
			using Scalar	= typename Ops::Scalar;
			const size_t n	= basis.size();
			auto& projected = make.projected<Scalar>(n);
			{
				Timer timer(timings, Phase::Projection);
				ops.gram(basis, images, projected);
				for (size_t j = 0; j < n; ++j)
					for (size_t i = 0; i <= j; ++i)
					{
						const Scalar a = projected(i, j), b = projected(j, i);
						require(finite_value(a) && finite_value(b), "LOBPCG: nonfinite projected operator");
						projected(i, j) = (a + conjugate(b)) * 0.5;
						projected(j, i) = conjugate(projected(i, j));
					}
			}
			diagonalize(dense_eigen, projected, values, timings);
			return projected;
		}

		// Carry out the same reorthogonalization on coefficients in the
		// original basis. Its Hamiltonian images then need no separate updates.
		template <class Ops, class DenseEigen>
		Matrix<double>* compact_ritz_update(precompute::Builder& make,
											Ops& ops,
											std::span<const typename Ops::Vector* const> basis,
											std::span<const typename Ops::Vector* const> images,
											DenseEigen& dense_eigen,
											std::span<double> values,
											Timings& timings)
		{
			const size_t n	   = basis.size();
			auto& projected	   = make.projected<double>(n);
			auto& coefficients = make.coefficients(n);
			// The triangular recurrence accumulates into off-diagonal entries.
			std::ranges::fill(coefficients.data, 0.L);
			{
				Timer timer(timings, Phase::Projection);
				auto& gram = make.compact_gram(n);
				ops.projected_gram(basis, images, gram);
				if (!std::all_of(gram.data.begin(), gram.data.end(), [](double value) { return std::isfinite(value); }))
					return nullptr;
				auto inner = [&](size_t first, size_t second)
				{
					long double result = 0;
					for (size_t a = 0; a <= first; ++a)
						for (size_t b = 0; b <= second; ++b)
							result += coefficients(a, first) * gram(a, n + b) * coefficients(b, second);
					return result;
				};
				for (size_t j = 0; j < n; ++j)
				{
					const long double length = std::sqrt(static_cast<long double>(gram(j, n + j)));
					if (!(length > 0))
						return nullptr;
					coefficients(j, j) = 1 / length;
					for (int pass = 0; pass < 2; ++pass)
						for (size_t i = 0; i < j; ++i)
						{
							const long double overlap = inner(i, j);
							for (size_t r = 0; r <= i; ++r)
								coefficients(r, j) -= overlap * coefficients(r, i);
						}
					const long double remaining = inner(j, j);
					// Near dependence needs a norm of the explicitly projected
					// vector. A Gram matrix cannot resolve that cancellation.
					if (!(remaining >= 1.L / 64))
						return nullptr;
					const long double inverse = 1 / std::sqrt(remaining);
					for (size_t r = 0; r <= j; ++r)
						coefficients(r, j) *= inverse;
				}
				for (size_t j = 0; j < n; ++j)
					for (size_t i = 0; i <= j; ++i)
					{
						long double element = 0;
						for (size_t a = 0; a <= i; ++a)
							for (size_t b = 0; b <= j; ++b)
								element +=
									coefficients(a, i) * (0.5L * gram(a, b) + 0.5L * gram(b, a)) * coefficients(b, j);
						projected(i, j) = projected(j, i) = static_cast<double>(element);
					}
				if (!std::all_of(projected.data.begin(),
								 projected.data.end(),
								 [](double value) { return std::isfinite(value); }))
					return nullptr;
			}
			diagonalize(dense_eigen, projected, values, timings);
			auto& update = make.update<double>(n, 1);
			for (size_t i = 0; i < n; ++i)
			{
				long double tail = 0;
				for (size_t j = std::max(size_t(1), i); j < n; ++j)
					tail += coefficients(i, j) * projected(j, 0);
				update(i, 1) = static_cast<double>(tail);
				update(i, 0) = static_cast<double>(tail + coefficients(i, 0) * projected(0, 0));
			}
			check_finite(update.data);
			return &update;
		}
	}

	// The iteration uses both triangles of the Gram matrix to symmetrize
	// cached operator images, and reuses each work block in place.
	template <class Ops, class Apply, class Precondition, class DenseEigen>
	Result solve(precompute::Builder& make,
				 Ops& ops,
				 Apply&& apply,
				 Precondition&& precondition,
				 Workspace<typename Ops::Vector> work,
				 DenseEigen&& dense_eigen,
				 const Options& options = {})
	{
		using Vector = typename Ops::Vector;
		using Scalar = typename Ops::Scalar;
		static_assert(std::is_same_v<Scalar, double> || std::is_same_v<Scalar, Complex>);
		Result result;
		result.timings.enabled = options.timing;
		const size_t k		   = work.x.size();
		auto& search		   = make.search<Vector>(k);
		search.clear();
		auto& [basis, images, destinations, adestinations] = search;
		auto tolerance									   = [&](double energy)
		{ return options.absolute_tolerance + options.relative_tolerance * std::abs(energy); };
		{
			detail::Timer timer(result.timings, Phase::Validation);
			require(k > 0, "LOBPCG: empty initial block");
			require(std::isfinite(options.absolute_tolerance) && options.absolute_tolerance >= 0
						&& std::isfinite(options.relative_tolerance) && options.relative_tolerance >= 0
						&& std::isfinite(options.dependence_tolerance) && options.dependence_tolerance > 0
						&& options.dependence_tolerance < 1,
					"LOBPCG: invalid tolerances");
		}
		result.residual_norms.resize(k);
		result.eigenvalues.resize(k);
		const size_t max_basis = product(3, k);
		auto values			   = make.ritz_values(max_basis);

		for (size_t j = 0; j < k; ++j)
		{
			basis.push_back(&work.x[j]);
			images.push_back(&work.ax[j]);
			destinations.push_back(&work.x[j]);
			adestinations.push_back(&work.ax[j]);
		}
		for (size_t j = 0; j < k; ++j)
		{
			destinations.push_back(&work.p[j]);
			adestinations.push_back(&work.ap[j]);
		}
		const auto x = std::span(basis).first(k), ax = std::span(images).first(k);
		const auto out_x = std::span(destinations).first(k), out_ax = std::span(adestinations).first(k);

		auto apply_vector = [&](const Vector& v, Vector& av)
		{
			detail::Timer timer(result.timings, Phase::Operator);
			apply(v, av);
			++result.operator_applications;
		};
		auto prepare_x = [&](bool fresh)
		{
			for (size_t j = 0; j < k; ++j)
			{
				require(detail::orthogonalize(ops,
											  work.x[j],
											  fresh ? nullptr : &work.ax[j],
											  x.first(j),
											  ax.first(j),
											  options.dependence_tolerance,
											  result.timings),
						"LOBPCG: initial or updated eigenvector block is rank deficient");
				if (fresh)
					apply_vector(work.x[j], work.ax[j]);
			}
			const auto& c = detail::rayleigh_ritz(make, ops, x, ax, dense_eigen, result.eigenvalues, result.timings);
			detail::Timer timer(result.timings, Phase::Update);
			ops.combine(x, c, out_x);
			ops.combine(ax, c, out_ax);
		};
		auto residuals = [&]()
		{
			detail::Timer timer(result.timings, Phase::Residual);
			bool converged = true;
			auto& c		   = make.residual<Scalar>();
			c(1, 0)		   = 1;
			for (size_t j = 0; j < k; ++j)
			{
				c(0, 0) = -result.eigenvalues[j];
				std::array<const Vector*, 2> src{ x[j], ax[j] };
				std::array<Vector*, 1> dst{ &work.w[j] };
				ops.combine(src, c, dst);
				result.residual_norms[j] = detail::norm(ops, work.w[j]);
				converged &= result.residual_norms[j] <= tolerance(result.eigenvalues[j]);
			}
			return converged;
		};

		const auto& group	 = ops.collective();
		const bool reporting = !group.all(!options.progress);
		const auto report	 = [&]
		{
			if (reporting)
				binsim::collective_call(group,
										"LOBPCG: progress reporting failed on another rank",
										[&]
										{
											if (options.progress)
												options.progress(result);
										});
		};

		prepare_x(true);
		bool fresh = true, have_p = false;
		for (;;)
		{
			bool converged = residuals();
			if (!fresh
				&& (converged || result.iterations == options.max_iterations
					|| (options.residual_refresh && result.iterations % options.residual_refresh == 0)))
			{
				prepare_x(true);
				++result.residual_refreshes;
				fresh	  = true;
				have_p	  = false;
				converged = residuals();
			}
			if (converged || result.iterations == options.max_iterations)
			{
				result.status = converged ? Status::Converged : Status::IterationLimit;
				report();
				return result;
			}
			report();

			basis.resize(k);
			images.resize(k);
			Matrix<Scalar>* update = nullptr;
			// Soft locking: retain every Ritz vector, but form new search directions
			// only for unconverged roots. A root may become active again later.
			for (size_t j = 0; j < k; ++j)
			{
				if (result.residual_norms[j] <= tolerance(result.eigenvalues[j]))
					continue;
				bool image_ready = false;
				{
					detail::Timer timer(result.timings, Phase::Precondition);
					precondition(work.w[j], result.eigenvalues[j]);
				}
				if constexpr (std::is_same_v<Scalar, double>
							  && requires(Matrix<double>& gram) { ops.projected_gram(basis, images, gram); })
				{
					if (k == 1)
					{
						{
							detail::Timer timer(result.timings, Phase::Orthogonalization);
							const double magnitude = detail::norm(ops, work.w[j]);
							if (magnitude > 0)
							{
								ops.axpby(1 / magnitude, work.w[j], 0., work.w[j]);
								image_ready = true;
							}
						}
						if (image_ready)
						{
							apply_vector(work.w[j], work.aw[j]);
							basis.push_back(&work.w[j]);
							images.push_back(&work.aw[j]);
							if (have_p)
							{
								basis.push_back(&work.p[j]);
								images.push_back(&work.ap[j]);
							}
							update = detail::compact_ritz_update(make,
																 ops,
																 basis,
																 images,
																 dense_eigen,
																 values.first(basis.size()),
																 result.timings);
							if (update)
								break;
							basis.resize(k);
							images.resize(k);
						}
					}
				}
				if (!detail::orthogonalize(ops,
										   work.w[j],
										   image_ready ? &work.aw[j] : nullptr,
										   basis,
										   images,
										   options.dependence_tolerance,
										   result.timings))
				{
					++result.dropped_directions;
					continue;
				}
				if (!image_ready)
					apply_vector(work.w[j], work.aw[j]);
				basis.push_back(&work.w[j]);
				images.push_back(&work.aw[j]);
			}
			if (have_p && !update)
				for (size_t j = 0; j < k; ++j)
				{
					if (!detail::orthogonalize(ops,
											   work.p[j],
											   &work.ap[j],
											   basis,
											   images,
											   options.dependence_tolerance,
											   result.timings))
					{
						++result.dropped_directions;
						continue;
					}
					basis.push_back(&work.p[j]);
					images.push_back(&work.ap[j]);
				}
			if (basis.size() == k)
			{
				// Retry once with true images before reporting a search breakdown.
				if (!fresh)
				{
					prepare_x(true);
					++result.residual_refreshes;
					fresh  = true;
					have_p = false;
					continue;
				}
				result.status = Status::Stagnated;
				report();
				return result;
			}

			const bool compact = update != nullptr;
			if (!compact)
			{
				const auto& c = detail::rayleigh_ritz(make,
													  ops,
													  basis,
													  images,
													  dense_eigen,
													  values.first(basis.size()),
													  result.timings);
				update		  = &make.update<Scalar>(basis.size(), k);
				for (size_t j = 0; j < k; ++j)
					for (size_t i = 0; i < basis.size(); ++i)
					{
						(*update)(i, j)		= c(i, j);
						(*update)(i, k + j) = i < k ? Scalar(0) : c(i, j);
					}
			}
			// X_new = S*C; P_new = [W,P]*C_tail. Update their images by the
			// same linear combinations, preserving the six-block storage bound.
			{
				detail::Timer timer(result.timings, Phase::Update);
				ops.combine(basis, *update, destinations);
				ops.combine(images, *update, adestinations);
			}
			++result.iterations;
			fresh  = false;
			have_p = true;
			if (compact)
				result.eigenvalues[0] = values[0];
			else
				prepare_x(false);
		}
	}

	namespace detail
	{
		inline void check_input(const precompute::Builder& make,
								const binsim::LinearOperator& op,
								std::span<const double> diagonal,
								std::span<AlignedVector<double>> states,
								const Options& options,
								double floor)
		{
			const auto& group = op.collective();
			const size_t n	  = op.local_size();
			// Compare only control values. Timings, rank-local reporting and
			// storage lengths are permitted to differ.
			const std::array<uint64_t, 8> control{ op.dimension(),
												   states.size(),
												   options.max_iterations,
												   options.residual_refresh,
												   std::bit_cast<uint64_t>(options.absolute_tolerance),
												   std::bit_cast<uint64_t>(options.relative_tolerance),
												   std::bit_cast<uint64_t>(options.dependence_tolerance),
												   std::bit_cast<uint64_t>(floor) };
			group.agree(std::as_bytes(std::span(control)));
			require(std::isfinite(floor) && floor > 0, "LOBPCG: invalid preconditioner floor");
			require(!states.empty() && states.size() <= op.dimension(), "LOBPCG: invalid root count");
			uint64_t dimension = n;
			group.sum({ &dimension, 1 });
			require(dimension == op.dimension(), "LOBPCG: inconsistent distributed dimension");
			const bool valid = diagonal.size() == n
							&& std::ranges::all_of(states, [n](const auto& state) { return state.size() == n; });
			require(group.all(valid && make.finite_diagonal(diagonal)),
					"LOBPCG: invalid local vector size or nonfinite diagonal");
		}
	}

	// One aligned local column per root, in the operator's ownership order.
	// Columns are the initial block on entry and the Ritz vectors on return.
	// Even a rank owning zero rows supplies the same number of columns.
	inline Result solve(precompute::Builder& make,
						binsim::LinearOperator& op,
						std::span<const double> diagonal,
						std::span<AlignedVector<double>> states,
						const Options& options = {},
						double floor		   = 0.1)
	{
		using Vector = detail::Operations::Vector;
		detail::check_input(make, op, diagonal, states, options, floor);
		const auto& group	 = op.collective();
		const auto workspace = make.workspace(states, group);
		detail::Operations ops{ detail::Host{ make }, group };
		const auto apply = [&](const Vector& x, Vector& y)
		{ collective_call(group, "LOBPCG: operator failed on another rank", [&] { op.apply(x, y); }); };
		const auto small_eigen = [&](Matrix<double>& matrix, std::span<double> values)
		{
			collective_call(group,
							"LOBPCG: projected eigensolve failed on another rank",
							[&]
							{
								if (!group.rank())
									LapackEigensolver{ BlasThreadMode::Single }(matrix, values);
							});
			group.broadcast(values);
			group.broadcast(matrix.data);
		};
		return solve(
			make,
			ops,
			apply,
			[&](Vector& r, double e) { detail::precondition(r, diagonal, e, floor); },
			workspace,
			small_eigen,
			options);
	}
}
