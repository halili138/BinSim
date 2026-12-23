#pragma once
#include "precompute/builder.hpp"
#include "bshu/blas_threads.hpp"
#include "bshu/linalg.hpp"
#include "common/collective.hpp"
#include <array>
#include <span>
#include <type_traits>

namespace lobpcg
{
	struct IdentityPreconditioner
	{
		template <class Vector>
		void operator()(Vector&, double) const
		{}
	};

	namespace detail
	{
		template <class Ops>
		double norm(Ops& ops, const typename Ops::Vector& x)
		{
			const double value = ops.norm(x);
			require(std::isfinite(value) && value >= 0, "LOBPCG: invalid vector norm");
			return value;
		}

		template <class Ops>
		double axpby_norm(Ops& ops,
						  typename Ops::Scalar a,
						  const typename Ops::Vector& x,
						  typename Ops::Scalar b,
						  typename Ops::Vector& y)
		{
			const double value = ops.axpby_norm(a, x, b, y);
			require(std::isfinite(value) && value >= 0, "LOBPCG: invalid updated vector norm");
			return value;
		}

		template <class T>
		void CompensatedSum<T>::add(T term)
		{
			const T adjusted = term - correction;
			const T next	 = value + adjusted;
			correction		 = (next - value) - adjusted;
			value			 = next;
		}

		inline void ScaledSquares::merge(double other_scale, double other_sum)
		{
			if (other_scale == 0)
				return;
			if (scale < other_scale)
			{
				const double ratio = scale / other_scale;
				sum				   = other_sum + sum * ratio * ratio;
				scale			   = other_scale;
			}
			else
			{
				const double ratio = other_scale / scale;
				sum += other_sum * ratio * ratio;
			}
		}

		inline double ScaledSquares::value() const
		{
			return scale * std::sqrt(sum);
		}

		struct SearchChunk
		{
			double *x, *hx, *p, *hp, *staging;
			const double* diagonal;
			size_t size;
		};

		struct RitzCoefficients
		{
			std::array<double, 3> p{};
			double anchor = 0, energy = 0;
		};

		inline void finish_ritz_update(double* __restrict x,
									   double* __restrict hx,
									   const double* __restrict p,
									   const double* __restrict hp,
									   size_t begin,
									   size_t end,
									   double anchor)
		{
#pragma omp simd
			for (size_t i = begin; i < end; ++i)
			{
				x[i]  = std::fma(anchor, x[i], p[i]);
				hx[i] = std::fma(anchor, hx[i], hp[i]);
			}
		}

		// Input staging contains Hw when applying a Ritz update. Once each
		// element has been consumed, the same staging memory can hold the
		// next search direction. In that case the new x/hx are evaluated here
		// for the moments and materialized during the next operator application.
		// Bounded SIMD reductions and compensated merges preserve small terms.
		template <bool Update, bool Previous, bool Prepare>
		[[gnu::noinline]] std::array<double, SearchMomentCount> search_tile(const SearchChunk& data,
																			size_t begin,
																			size_t end,
																			double energy,
																			double floor,
																			const RitzCoefficients& ritz)
		{
			double* __restrict x_values		  = data.x;
			double* __restrict hx_values	  = data.hx;
			double* __restrict p_values		  = data.p;
			double* __restrict hp_values	  = data.hp;
			double* __restrict staging		  = data.staging;
			const double* __restrict diagonal = data.diagonal;
			double xx = 0, ww = 0, pp = 0, xw = 0, xp = 0, wp = 0;
			double xhx = 0, whx = 0, xhp = 0, whp = 0, php = 0, rr = 0;
			const double next_energy = Update ? ritz.energy : energy;
#pragma omp simd reduction(+ : xx, ww, pp, xw, xp, wp, xhx, whx, xhp, whp, php, rr)
			for (size_t i = begin; i < end; ++i)
			{
				double x = x_values[i], hx = hx_values[i];
				double p = Previous ? p_values[i] : 0., hp = Previous ? hp_values[i] : 0.;
				const double d = diagonal[i];
				if constexpr (Update)
				{
					const double w	= std::fma(-energy, x, hx) / std::max(std::abs(d - energy), floor);
					const double hw = staging[i];
					p				= x * ritz.p[0] + w * ritz.p[1] + p * ritz.p[2];
					hp				= hx * ritz.p[0] + hw * ritz.p[1] + hp * ritz.p[2];
					x				= std::fma(ritz.anchor, x, p);
					hx				= std::fma(ritz.anchor, hx, hp);
					p_values[i]		= p;
					hp_values[i]	= hp;
					if constexpr (!Prepare)
					{
						x_values[i]	 = x;
						hx_values[i] = hx;
					}
				}
				const double residual = std::fma(-next_energy, x, hx);
				rr += residual * residual;
				if constexpr (Prepare)
				{
					const double w = residual / std::max(std::abs(d - next_energy), floor);
					staging[i]	   = w;
					xx += x * x;
					ww += w * w;
					xw += x * w;
					xhx += x * hx;
					whx += w * hx;
					if constexpr (Previous || Update)
					{
						pp += p * p;
						xp += x * p;
						wp += w * p;
						xhp += 0.5 * (x * hp + p * hx);
						whp += w * hp;
						php += p * hp;
					}
				}
			}
			return { xx, ww, pp, xw, xp, wp, xhx, whx, xhp, whp, php, rr };
		}

		template <bool Update, bool Previous, bool Prepare>
		void scan_search(precompute::Builder& make,
						 const SearchChunk& data,
						 double energy,
						 double floor,
						 const RitzCoefficients& ritz,
						 SearchMoments& totals)
		{
			constexpr size_t tile = 4096;
			const bool parallel	  = !omp_in_parallel() && data.size >= tile;
			auto partial		  = make.search_partials(parallel);
			// A dynamic OpenMP team can leave some worker columns unused.
			std::ranges::fill(partial, SearchMoments{});
#pragma omp parallel if (parallel)
			{
				SearchMoments sums{};
#pragma omp for schedule(static) nowait
				for (size_t begin = 0; begin < data.size; begin += tile)
				{
					const auto local = search_tile<Update, Previous, Prepare>(data,
																			  begin,
																			  std::min(begin + tile, data.size),
																			  energy,
																			  floor,
																			  ritz);
					for (size_t j = 0; j < local.size(); ++j)
						sums[j].add(local[j]);
				}
				partial[omp_get_thread_num()] = sums;
			}
			for (const auto& local : partial)
				for (size_t j = 0; j < totals.size(); ++j)
					totals[j].add(local[j].value);
		}

		// The scale and sum passes share a cache tile. transform may update values
		// in place, so an AXPBY and its norm also share the same memory traversal.
		template <class T, class Transform>
		double cached_norm(precompute::Builder& make, std::span<const T> values, Transform&& transform)
		{
			constexpr size_t tile = 4096;
			const bool parallel	  = !omp_in_parallel() && values.size() >= tile;

			auto partial = make.norm_partials(parallel);
			std::ranges::fill(partial, NormPartial{});
#pragma omp parallel if (parallel)
			{
				ScaledSquares squares;
				int invalid = 0;
#pragma omp for schedule(static)
				for (size_t begin = 0; begin < values.size(); begin += tile)
				{
					const size_t end = std::min(begin + tile, values.size());
					double maximum	 = 0;
					int bad			 = 0;
#pragma omp simd reduction(max : maximum) reduction(| : bad)
					for (size_t i = begin; i < end; ++i)
					{
						const double a = std::abs(transform(i));
						bad |= !std::isfinite(a);
						maximum = std::max(maximum, a);
					}
					invalid |= bad;
					if (bad || maximum == 0)
						continue;
					double sum = 0;
#pragma omp simd reduction(+ : sum)
					for (size_t i = begin; i < end; ++i)
						sum += square(values[i] / maximum);
					squares.merge(maximum, sum);
				}
				partial[omp_get_thread_num()] = { squares, invalid };
			}
			ScaledSquares total;
			for (const auto& p : partial)
			{
				require(!p.invalid, "LOBPCG: nonfinite host vector");
				total.merge(p.squares.scale, p.squares.sum);
			}
			return total.value();
		}

		// GCC may use dynamic stack storage for SIMD array reductions. Keep one
		// tile in its own call frame so temporaries cannot accumulate across tiles.
		template <size_t Rows, size_t Cols, class T>
		[[gnu::noinline]] std::array<T, Rows * Cols> gram_tile(const std::array<const T*, Rows>& a,
															   const std::array<const T*, Cols>& b,
															   size_t begin,
															   size_t end)
		{
			constexpr size_t entries = Rows * Cols;
			double real[entries]{}, imag[entries]{};
#pragma omp simd reduction(+ : real[ : Rows * Cols], imag[ : Rows * Cols])
			for (size_t i = begin; i < end; ++i)
			{
				std::array<T, Rows> av;
				std::array<T, Cols> bv;
				for (size_t j = 0; j < Rows; ++j)
					av[j] = conjugate(a[j][i]);
				for (size_t j = 0; j < Cols; ++j)
					bv[j] = b[j][i];
				for (size_t c = 0; c < Cols; ++c)
					for (size_t r = 0; r < Rows; ++r)
					{
						const T value = av[r] * bv[c];
						real[c * Rows + r] += std::real(value);
						imag[c * Rows + r] += std::imag(value);
					}
			}
			std::array<T, entries> result;
			for (size_t j = 0; j < entries; ++j)
				if constexpr (std::is_same_v<T, double>)
					result[j] = real[j];
				else
					result[j] = T(real[j], imag[j]);
			return result;
		}

		// All small Gram products consume the same loaded vector elements. Bound
		// each reduction and compensate tile merges so a large leading coefficient
		// does not swallow millions of small contributions to norms and energies.
		template <size_t Rows, size_t Cols, class T>
		void gram_small(precompute::Builder& make,
						std::span<const std::span<T>* const> left,
						std::span<const std::span<T>* const> right,
						T* output,
						bool parallel)
		{
			constexpr size_t entries = Rows * Cols;
			std::array<const T*, Rows> a;
			std::array<const T*, Cols> b;
			for (size_t j = 0; j < Rows; ++j)
				a[j] = left[j]->data();
			for (size_t j = 0; j < Cols; ++j)
				b[j] = right[j]->data();

			auto& partial = make.gram_sums<T>(entries, parallel);
			std::ranges::fill(partial.data, CompensatedSum<T>{});
			const size_t n = left.front()->size();
#pragma omp parallel if (parallel)
			{
				const size_t tid = omp_get_thread_num();
				std::array<CompensatedSum<T>, entries> accum;
#pragma omp for schedule(static)
				for (size_t begin = 0; begin < n; begin += 512)
				{
					const size_t end = std::min(begin + 512, n);
					const auto tile	 = gram_tile<Rows, Cols, T>(a, b, begin, end);
					for (size_t j = 0; j < entries; ++j)
						accum[j].add(tile[j]);
				}
				for (size_t j = 0; j < entries; ++j)
					partial(j, tid).value = accum[j].value;
			}
			for (size_t j = 0; j < entries; ++j)
			{
				CompensatedSum<T> sum;
				for (size_t worker = 0; worker < partial.cols; ++worker)
					sum.add(partial(j, worker).value);
				output[j] = sum.value;
			}
		}

		// Fixed small blocks expose independent vector elements to SIMD. Load all
		// source elements before storing any destination, including aliased updates.
		template <size_t Inputs, size_t Outputs, class T>
		void combine_small(std::span<const std::span<T>* const> sources,
						   const Matrix<T>& c,
						   std::span<std::span<T>* const> destinations,
						   bool parallel)
		{
			std::array<const T*, Inputs> input;
			std::array<T*, Outputs> output;
			std::array<std::array<T, Inputs>, Outputs> coefficients;
			for (size_t s = 0; s < Inputs; ++s)
				input[s] = sources[s]->data();
			for (size_t d = 0; d < Outputs; ++d)
			{
				output[d] = destinations[d]->data();
				for (size_t s = 0; s < Inputs; ++s)
					coefficients[d][s] = c(s, d);
			}
			const size_t n = sources.front()->size();
#pragma omp parallel for simd schedule(static) if (parallel)
			for (size_t i = 0; i < n; ++i)
			{
				std::array<T, Inputs> row;
				for (size_t s = 0; s < Inputs; ++s)
					row[s] = input[s][i];
				for (size_t d = 0; d < Outputs; ++d)
				{
					T value{};
					for (size_t s = 0; s < Inputs; ++s)
						value += row[s] * coefficients[d][s];
					output[d][i] = value;
				}
			}
		}
	}

	// Optional host adapter. Handles are nonowning contiguous spans; all large
	// loops use size_t indices and OpenMP, without LP64 BLAS length limits.
	// Vector reductions and the solver share the caller's workspace.
	// Concurrent solves require separate mutable workspaces.
	template <class T>
	struct HostOperations
	{
		using Scalar = T;
		using Vector = std::span<T>;

	  private:
		precompute::Builder& make;

	  public:
		explicit HostOperations(precompute::Builder& make) : make(make)
		{}

		binsim::Collective collective() const
		{
			return {};
		}

		T dot(const Vector& x, const Vector& y) const
		{
			require(x.size() == y.size(), "LOBPCG: dot shape mismatch");
			std::array<const Vector*, 1> left{ &x }, right{ &y };
			T result;
			detail::gram_small<1, 1, T>(make, left, right, &result, !omp_in_parallel() && x.size() >= 4096);
			return result;
		}

		double norm(const Vector& x) const
		{
			return detail::cached_norm<T>(make, x, [&](size_t i) { return x[i]; });
		}

		double axpby_norm(T a, const Vector& x, T b, Vector& y) const
		{
			require(x.size() == y.size(), "LOBPCG: axpby norm shape mismatch");
			return detail::cached_norm<T>(make,
										  y,
										  [&](size_t i) { return y[i] = b == T(0) ? a * x[i] : a * x[i] + b * y[i]; });
		}

		void gram(std::span<const Vector* const> left, std::span<const Vector* const> right, Matrix<T>& g) const
		{
			require(!left.empty() && !right.empty() && g.rows == left.size() && g.cols == right.size(),
					"LOBPCG: Gram shape mismatch");
			const size_t n = left.front()->size();
			for (auto* v : left)
				require(v->size() == n, "LOBPCG: Gram left shape mismatch");
			for (auto* v : right)
				require(v->size() == n, "LOBPCG: Gram right shape mismatch");
			if (left.size() == 1 && right.size() == 1)
			{
				g(0, 0) = dot(*left[0], *right[0]);
				return;
			}
			const bool parallel = !omp_in_parallel() && n >= 4096;
			if constexpr (std::is_same_v<T, double>)
			{
				if (left.size() == 2 && right.size() == 4)
				{
					detail::gram_small<2, 4>(make, left, right, g.data.data(), parallel);
					return;
				}
				if (left.size() == 3 && right.size() == 6)
				{
					detail::gram_small<3, 6>(make, left, right, g.data.data(), parallel);
					return;
				}
			}
			if (left.size() <= 3 && right.size() <= 3)
			{
				auto dispatch = [&]<size_t Rows>()
				{
					switch (right.size())
					{
						case 1: detail::gram_small<Rows, 1>(make, left, right, g.data.data(), parallel); break;
						case 2: detail::gram_small<Rows, 2>(make, left, right, g.data.data(), parallel); break;
						case 3: detail::gram_small<Rows, 3>(make, left, right, g.data.data(), parallel); break;
					}
				};
				switch (left.size())
				{
					case 1: dispatch.template operator()<1>(); break;
					case 2: dispatch.template operator()<2>(); break;
					case 3: dispatch.template operator()<3>(); break;
				}
				return;
			}
			// Larger blocks reuse a bounded cache tile for all pairwise products.
			const size_t entries = g.data.size();
			using Sum			 = detail::CompensatedSum<T>;
			auto& partial		 = make.gram_sums<T>(entries, parallel);
			std::ranges::fill(partial.data, Sum{});
#pragma omp parallel if (parallel)
			{
				auto* accum = &partial(0, omp_get_thread_num());
#pragma omp for schedule(static)
				for (size_t begin = 0; begin < n; begin += 512)
					for (size_t c = 0; c < right.size(); ++c)
						for (size_t r = 0; r < left.size(); ++r)
						{
							double real = 0, imag = 0;
#pragma omp simd reduction(+ : real, imag)
							for (size_t i = begin; i < std::min(begin + 512, n); ++i)
							{
								const T value = conjugate((*left[r])[i]) * (*right[c])[i];
								real += std::real(value);
								imag += std::imag(value);
							}
							if constexpr (std::is_same_v<T, double>)
								accum[c * g.rows + r].add(real);
							else
								accum[c * g.rows + r].add(T(real, imag));
						}
			}
			for (size_t j = 0; j < entries; ++j)
			{
				Sum sum;
				for (size_t worker = 0; worker < partial.cols; ++worker)
					sum.add(partial(j, worker).value);
				g.data[j] = sum.value;
			}
		}

		void axpby(T a, const Vector& x, T b, Vector& y) const
		{
			require(x.size() == y.size(), "LOBPCG: axpby shape mismatch");
#pragma omp parallel for simd schedule(static) if (!omp_in_parallel() && x.size() >= 4096)
			for (size_t i = 0; i < x.size(); ++i)
				y[i] = b == T(0) ? a * x[i] : a * x[i] + b * y[i];
		}

		void combine(std::span<const Vector* const> sources,
					 const Matrix<T>& c,
					 std::span<Vector* const> destinations) const
		{
			require(!sources.empty() && c.rows == sources.size() && c.cols == destinations.size(),
					"LOBPCG: combine shape mismatch");
			const size_t n = sources.front()->size();
			for (const auto* v : sources)
				require(v->size() == n, "LOBPCG: combine source shape mismatch");
			for (const auto* v : destinations)
				require(v->size() == n, "LOBPCG: combine destination shape mismatch");
			const bool parallel = !omp_in_parallel() && n >= 4096;
			if (sources.size() <= 3 && destinations.size() <= 3)
			{
				auto dispatch = [&]<size_t Inputs>()
				{
					switch (destinations.size())
					{
						case 1: detail::combine_small<Inputs, 1>(sources, c, destinations, parallel); break;
						case 2: detail::combine_small<Inputs, 2>(sources, c, destinations, parallel); break;
						case 3: detail::combine_small<Inputs, 3>(sources, c, destinations, parallel); break;
					}
				};
				switch (sources.size())
				{
					case 1: dispatch.template operator()<1>(); break;
					case 2: dispatch.template operator()<2>(); break;
					case 3: dispatch.template operator()<3>(); break;
				}
				return;
			}
			// One source row per worker suffices even when every destination aliases
			// a source. Cache-line padding keeps workers from sharing scratch lines.
			auto& scratch = make.combine_rows<T>(sources.size(), parallel);
#pragma omp parallel if (parallel)
			{
				T* row = &scratch(0, omp_get_thread_num());
#pragma omp for schedule(static)
				for (size_t i = 0; i < n; ++i)
				{
					for (size_t j = 0; j < sources.size(); ++j)
						row[j] = (*sources[j])[i];
					for (size_t j = 0; j < destinations.size(); ++j)
					{
						T value{};
						for (size_t l = 0; l < sources.size(); ++l)
							value += row[l] * c(l, j);
						(*destinations[j])[i] = value;
					}
				}
			}
		}
	};

	// Only the small Rayleigh-Ritz eigensolve uses BLAS/LAPACK. A scope sets its
	// threads to the OpenMP limit (or explicitly one), then restores the caller.
	struct LapackEigensolver
	{
		BlasThreadMode threads = BlasThreadMode::OpenMP;

		template <class T>
		void operator()(Matrix<T>& matrix, std::span<double> values) const
		{
			ScopedBlasThreads scope(threads);
			eigen(matrix, values);
		}
	};

	namespace detail
	{
		using Host		 = HostOperations<double>;
		using Vector	 = Host::Vector;
		using Collective = binsim::Collective;

		struct Operations : Host
		{
			const Collective& group;

			const Collective& collective() const
			{
				return group;
			}

			// Preserve the local scale-safe norm across ranks. Propagate invalid
			// local values through the existing max collective, even on empty ranks.
			template <class Evaluate>
			double global_norm(Evaluate&& local_norm) const
			{
				if (group.size() == 1)
					return local_norm();
				double local;
				try
				{
					local = local_norm();
				}
				catch (...)
				{
					local = std::numeric_limits<double>::infinity();
				}
				double scale = local;
				group.max({ &scale, 1 });
				if (!scale || !std::isfinite(scale))
					return scale;
				double squares = square(local / scale);
				group.sum({ &squares, 1 });
				return scale * std::sqrt(squares);
			}

			double norm(const Vector& x) const
			{
				return global_norm([&] { return Host::norm(x); });
			}

			double axpby_norm(double a, const Vector& x, double b, Vector& y) const
			{
				return global_norm([&] { return Host::axpby_norm(a, x, b, y); });
			}

			double dot(const Vector& x, const Vector& y) const
			{
				double value = Host::dot(x, y);
				group.sum({ &value, 1 });
				return value;
			}

			void gram(std::span<const Vector* const> left,
					  std::span<const Vector* const> right,
					  Matrix<double>& g) const
			{
				Host::gram(left, right, g);
				group.sum(g.data);
			}
		};

		inline void precondition(Vector& residual, std::span<const double> diagonal, double energy, double floor)
		{
			// The work vectors always start on a cache line. The caller's
			// diagonal may be a slice with an arbitrary starting address.
			double* __restrict values  = residual.data();
			const double* __restrict d = diagonal.data();
			const bool use_threads	   = !omp_in_parallel() && residual.size() >= 4096;
#if defined(__AVX512F__)
#pragma omp parallel for simd if (parallel : use_threads) schedule(static) aligned(values : 64) simdlen(8)
#else
#pragma omp parallel for simd if (parallel : use_threads) schedule(static) aligned(values : 64)
#endif
			for (size_t i = 0; i < residual.size(); ++i)
				values[i] /= std::max(std::abs(d[i] - energy), floor);
		}
	}
}
