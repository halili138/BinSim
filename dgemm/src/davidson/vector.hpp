// Copyright 2014-2021 The PySCF Developers. All Rights Reserved.
// Original author: Qiming Sun <osirpt.sun@gmail.com>
// SPDX-License-Identifier: Apache-2.0
// Initial guesses adapted from PySCF direct_spin1_symm_packed.py and lib/mcscf/davidson.c.
// Aligned C++ vector operations adapted from PySCF lib/mcscf/{davidson.c,response.c}.
// See third_party/pyscf/{LICENSE,NOTICE}.
#pragma once

#include "precompute/space.hpp"
#include "common/collective.hpp"
#include <omp.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace davidson::detail
{
	using precompute::Vector;
	using Basis = std::span<const Vector>;
	using Input = std::span<const double>;

	// Four independent chains shorten the FMA dependency and reduction depth.
	inline double dot(size_t n, const double* x, const double* y)
	{
		size_t i = 0;
#ifdef __AVX512F__
		__m512d a = _mm512_setzero_pd(), b = a, c = a, d = a;
		for (; i + 32 <= n; i += 32)
		{
			a = _mm512_fmadd_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i), a);
			b = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 8), _mm512_loadu_pd(y + i + 8), b);
			c = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 16), _mm512_loadu_pd(y + i + 16), c);
			d = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 24), _mm512_loadu_pd(y + i + 24), d);
		}
		for (; i + 8 <= n; i += 8)
			a = _mm512_fmadd_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i), a);
		double value = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a, b), _mm512_add_pd(c, d)));
#else
		double value = 0.;
#endif
#pragma omp simd reduction(+ : value)
		for (size_t j = i; j < n; ++j)
			value += x[j] * y[j];
		return value;
	}

	inline void axpy(size_t n, double* __restrict y, double a, const double* __restrict x)
	{
		size_t i = 0;
#ifdef __AVX512F__
		const __m512d scale = _mm512_set1_pd(a);
		for (; i + 8 <= n; i += 8)
		{
			const auto sum = _mm512_fmadd_pd(scale, _mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i));
			_mm512_storeu_pd(y + i, sum);
		}
#endif
#pragma omp simd
		for (size_t j = i; j < n; ++j)
			y[j] += a * x[j];
	}

	class Vectors
	{
		static constexpr size_t tile = 512;
		const binsim::Collective& comm;
		const Input diag;
		precompute::Reductions& work;

		// A full cache line starts every worker row. Collect the small moments
		// in thread order, then do a single global reduction outside OpenMP.
		// The returned view stays valid through the next visit, which can
		// consume the previous projections before overwriting the moments.
		template <class Visit>
		Input reduce(size_t count, Visit visit)
		{
			const auto n		= diag.size();
			const int threads	= work.threads;
			const size_t stride = work.stride;
			auto& partial		= work.partial;
			std::ranges::fill(partial, 0.);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
			for (size_t start = 0; start < n; start += tile)
				visit(start, std::min(tile, n - start), partial.data() + size_t(omp_get_thread_num()) * stride);
			auto sums = std::span(work.moments).first(count);
			std::ranges::fill(sums, 0.);
			for (int t = 0; t < threads; ++t)
				for (size_t j = 0; j < count; ++j)
					sums[j] += partial[size_t(t) * stride + j];
			comm.sum(sums);
			return sums;
		}

		struct Pair
		{
			alignas(64) double x[tile]{}, hx[tile]{};

			Pair(Basis xs, Basis ax, Input coeff, size_t start, size_t len)
			{
				for (size_t j = 0; j < coeff.size(); ++j)
				{
					axpy(len, x, coeff[j], xs[j].get() + start);
					axpy(len, hx, coeff[j], ax[j].get() + start);
				}
			}
		};

	  public:
		Vectors(const binsim::Collective& comm, Input diag, precompute::Reductions& work)
			: comm(comm),
			  diag(diag),
			  work(work)
		{}

		Input project(Basis basis, Input x)
		{
			return reduce(basis.size(),
						  [&](size_t start, size_t len, double* row)
						  {
							  for (size_t j = 0; j < basis.size(); ++j)
								  row[j] += dot(len, x.data() + start, basis[j].get() + start);
						  });
		}

		void scale(Input x, std::span<double> out, double norm2) const
		{
			const auto n	  = x.size();
			const int threads = work.threads;
			const double a	  = 1. / std::sqrt(norm2);
			size_t tail		  = 0;
#ifdef __AVX512F__
			tail			  = n / 8 * 8;
			const auto factor = _mm512_set1_pd(a);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
			for (size_t i = 0; i < tail; i += 8)
				_mm512_store_pd(out.data() + i, _mm512_mul_pd(factor, _mm512_load_pd(x.data() + i)));
#else
#pragma omp parallel for simd num_threads(threads) schedule(static) if (threads > 1)
#endif
			for (size_t i = tail; i < n; ++i)
				out[i] = x[i] * a;
		}

		void normalize(Input x, Vector& out, double lindep)
		{
			const auto accumulate = [&](size_t start, size_t len, double* row)
			{
				const auto* p = x.data() + start;
				row[0] += dot(len, p, p);
			};
			const double norm2 = reduce(1, accumulate).front();
			require(std::isfinite(norm2) && norm2 > lindep, "Invalid or linearly dependent Davidson guess");
			scale(x, { out.get(), x.size() }, norm2);
		}

		// Only used on exit, on follow-state recovery or if the callback requests the state.
		void combine(Basis xs, Input coeff, std::span<double> out) const
		{
			const auto n	  = out.size();
			const int threads = work.threads;
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
			for (size_t start = 0; start < n; start += tile)
			{
				const size_t end = start + std::min(tile, n - start);
				size_t i		 = start;
#ifdef __AVX512F__
				for (; i + 8 <= end; i += 8)
				{
					__m512d value = _mm512_setzero_pd();
					for (size_t j = 0; j < coeff.size(); ++j)
						value = _mm512_fmadd_pd(_mm512_set1_pd(coeff[j]), _mm512_load_pd(xs[j].get() + i), value);
					_mm512_store_pd(out.data() + i, value);
				}
#endif
#pragma omp simd
				for (size_t k = i; k < end; ++k)
				{
					double value = 0;
					for (size_t j = 0; j < coeff.size(); ++j)
						value += coeff[j] * xs[j][k];
					out[k] = value;
				}
			}
		}

		// The newest basis vector is expendable. Read all of each tile before
		// overwriting it with the Ritz vector and saving the corresponding Hx.
		double restart(Basis xs,
					   Basis ax,
					   Input coeff,
					   double energy,
					   Vector& x,
					   Vector& hx,
					   double& norm2,
					   double& xhx)
		{
			const auto sums = reduce(3,
									 [&](size_t start, size_t len, double* row)
									 {
										 Pair p(xs, ax, coeff, start, len);
										 std::copy_n(p.x, len, x.get() + start);
										 std::copy_n(p.hx, len, hx.get() + start);
										 row[0] += dot(len, p.x, p.x);
										 row[1] += dot(len, p.x, p.hx);
										 axpy(len, p.hx, -energy, p.x);
										 row[2] += dot(len, p.hx, p.hx);
									 });
			norm2			= sums[0];
			xhx				= sums[1];
			return sums[2];
		}

		// Accumulate the residual, preconditioned correction and first
		// projection while both Ritz combinations are still resident in L1.
		double ritz(Basis xs, Basis ax, Input coeff, double energy, double shift, Vector& trial, Input& correction)
		{
			const size_t m		   = coeff.size();
			constexpr double floor = 1e-8;
			correction =
				reduce(m + 2,
					   [&](size_t start, size_t len, double* row)
					   {
						   Pair p(xs, ax, coeff, start, len);
						   auto* t		 = trial.get() + start;
						   const auto* d = diag.data() + start;
						   double r2 = 0, t2 = 0;
						   size_t tail = 0;
#ifdef __AVX512F__
						   const auto e = _mm512_set1_pd(energy), offset = _mm512_set1_pd(energy - shift);
						   const auto limit = _mm512_set1_pd(floor);
						   __m512d rr = _mm512_setzero_pd(), tt = rr;
						   for (; tail + 8 <= len; tail += 8)
						   {
							   const auto r =
								   _mm512_fnmadd_pd(e, _mm512_load_pd(p.x + tail), _mm512_load_pd(p.hx + tail));
							   const auto denom = _mm512_sub_pd(_mm512_loadu_pd(d + tail), offset);
							   const auto small = _mm512_cmp_pd_mask(_mm512_abs_pd(denom), limit, _CMP_LT_OQ);
							   const auto v		= _mm512_div_pd(r, _mm512_mask_mov_pd(denom, small, limit));
							   _mm512_store_pd(t + tail, v);
							   rr = _mm512_fmadd_pd(r, r, rr);
							   tt = _mm512_fmadd_pd(v, v, tt);
						   }
						   r2 = _mm512_reduce_add_pd(rr);
						   t2 = _mm512_reduce_add_pd(tt);
#endif
#pragma omp simd reduction(+ : r2, t2)
						   for (size_t i = tail; i < len; ++i)
						   {
							   const double r	  = p.hx[i] - energy * p.x[i];
							   const double denom = d[i] - (energy - shift);
							   const double v	  = r / (std::abs(denom) < floor ? floor : denom);
							   t[i]				  = v;
							   r2 += r * r;
							   t2 += v * v;
						   }
						   row[m] += r2;
						   row[m + 1] += t2;
						   for (size_t j = 0; j < m; ++j)
							   row[j] += dot(len, t, xs[j].get() + start);
					   });
			return correction[m];
		}

		bool orthogonalize(Basis xs, Vector& trial, Input sums, double lindep)
		{
			const auto n	   = diag.size();
			const double norm2 = sums.back();
			require(std::isfinite(norm2), "Nonfinite Davidson correction");
			for (int attempt = 0; attempt < 2; ++attempt)
			{
				const double remaining = reduce(1,
												[&](size_t start, size_t len, double* row)
												{
													auto* t = trial.get() + start;
													for (size_t j = 0; j < xs.size(); ++j)
														axpy(len, t, -sums[j], xs[j].get() + start);
													row[0] += dot(len, t, t);
												})
											 .front();
				require(std::isfinite(remaining), "Nonfinite Davidson trial vector");
				if (remaining <= lindep * norm2)
					return false;
				if (attempt || remaining >= .5 * norm2)
				{
					scale({ trial.get(), n }, { trial.get(), n }, remaining);
					return true;
				}
				sums = project(xs, { trial.get(), n });
			}
			return false;
		}
	};

	// Virtual labels can split a C1 rectangle into several blocks. Each
	// bucket preserves string order, so its lower triangle is a row prefix.
	inline size_t lower_count(const auto& ci, const auto& block, size_t i)
	{
		if (ci.blocks.size() == 1)
			return i + 1;
		const auto alpha = ci.alpha.order[ci.alpha.offsets[block.ai] + i];
		const auto begin = ci.beta.order.begin() + ci.beta.offsets[block.bi];
		return std::upper_bound(begin, begin + block.nb, alpha) - begin;
	}

	// PySCF breaks C1 ties and perturbs the endpoints in unblocked
	// determinant order. Virtual labels only change the storage order.
	inline size_t packed_index(const auto& ci, size_t index)
	{
		if (ci.physical_irreps != 1 || ci.blocks.size() == 1)
			return index;
		const size_t nb = ci.beta.strings.size();
		auto [id, off]	= ci.locate(ci.alpha.strings[index / nb], ci.beta.strings[index % nb]);
		return ci.blocks[id].offset + off;
	}

	inline size_t diagonal_minimum(const auto& ci,
								   std::span<const size_t> owned,
								   std::span<const double> diag,
								   const binsim::Collective& comm)
	{
		const bool lower  = ci.physical_irreps == 1 && ci.na == ci.nb;
		const int threads = int(std::min<size_t>(omp_get_max_threads(), std::max<size_t>(1, diag.size() / 4096)));
		using Entry		  = std::pair<double, size_t>;
		const Entry empty{ std::numeric_limits<double>::infinity(), SIZE_MAX };
		Entry best = empty;
#pragma omp parallel num_threads(threads) if (threads > 1)
		{
			Entry local	  = empty;
			size_t offset = 0;
			for (size_t id : owned)
			{
				const auto& block = ci.blocks[id];
#pragma omp for schedule(static, 8) nowait
				for (size_t i = 0; i < block.na; ++i)
				{
					const auto* row	 = diag.data() + offset + i * block.nb;
					const auto count = lower ? lower_count(ci, block, i) : block.nb;
					if (!count)
						continue;
					double value = std::numeric_limits<double>::infinity();
#pragma omp simd reduction(min : value)
					for (size_t j = 0; j < count; ++j)
						value = std::min(value, row[j]);
					if (value > local.first)
						continue;
					const size_t first = std::find(row, row + count, value) - row;
					size_t key		   = block.offset + i * block.nb + first;
					if (ci.physical_irreps == 1 && ci.blocks.size() > 1)
					{
						size_t a = ci.alpha.order[ci.alpha.offsets[block.ai] + i] - 1;
						size_t b = ci.beta.order[ci.beta.offsets[block.bi] + first] - 1;
						key		 = a * ci.beta.strings.size() + b;
					}
					local = std::min(local, Entry{ value, key });
				}
				offset += block.na * block.nb;
			}
#pragma omp critical(davidson_argmin)
			best = std::min(best, local);
		}

		const auto value = comm.minimum(best.first);
		const auto index = comm.min(best.first == value ? best.second : SIZE_MAX);
		require(index < ci.dim, "No Davidson initial determinant in the selected sector");
		return packed_index(ci, index);
	}

	inline void perturb_endpoints(const auto& ci, std::span<const size_t> owned, std::span<double> state)
	{
		const size_t first = packed_index(ci, 0);
		const size_t last  = packed_index(ci, ci.dim - 1);
		size_t local	   = 0;
		for (size_t id : owned)
		{
			const auto& b	   = ci.blocks[id];
			const size_t count = b.na * b.nb;
			if (first - b.offset < count)
				state[local + (first - b.offset)] += 1e-5;
			if (last - b.offset < count)
				state[local + (last - b.offset)] -= 1e-5;
			local += count;
		}
	}
}
