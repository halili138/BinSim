#pragma once

#include "diagonal_subsets.hpp"
#include "occupation.hpp"

namespace svd2::diagonal_subsets
{
	struct Axes
	{
		const std::vector<Mask>& az;
		const std::vector<Mask>& bz;
		const Matrix<double>& wa;
		const Matrix<double>& wb;
	};

	// The product of parity polynomials has no degree > 2 for a two-body
	// diagonal. Test its coefficients before reducing it to occupancy fields.
	// In particular an arbitrary retained SVD need not have this property.
	inline Mask diagonal_orbitals(const Axes& g, bool check_rank = true)
	{
		Mask orbitals = 0;
		for (auto mask : g.bz)
			if (popcnt(mask) == 1)
			{
				// Population codes enumerate the active bits in increasing order.
				if (mask <= orbitals)
					return {};
				orbitals |= mask;
			}
		if (std::count(g.bz.begin(), g.bz.end(), Mask{}) > 1
			|| (!g.az.empty() && std::find(g.az.begin() + 1, g.az.end(), Mask{}) != g.az.end()))
			return {};
		// Gather can reject unprofitable ranks here. DGEMM uses the same
		// polynomial and range checks for every nonempty diagonal.
		if (!orbitals || (check_rank && g.wa.cols <= (popcnt(orbitals) + group_bits - 1) / group_bits))
			return {};
		// Translating parity signs to occupations doubles the linear coefficients.
		// Reject factors whose expanded partial sums could overflow FP64.
		long double bound = 0.;
		for (size_t k = 0; k < g.wa.cols; ++k)
		{
			long double a = 0., b = 0.;
			for (size_t i = 0; i < g.az.size(); ++i)
				a += std::abs(g.wa(i, k));
			for (size_t j = 0; j < g.bz.size(); ++j)
				b += std::abs(g.wb(j, k));
			// A small product does not bound a factor before the
			// constant term has been subtracted from its parity sum.
			constexpr auto limit = std::numeric_limits<double>::max() / 2.;
			if (!(a <= limit && b <= limit))
				return {};
			bound += a * b;
		}
		if (!(bound <= std::numeric_limits<double>::max() / 4.))
			return {};
		long double norm = 0., leakage = 0.;
		for (size_t j = 0; j < g.bz.size(); ++j)
		{
			const int degree = popcnt(g.bz[j]);

			for (size_t i = 0; i < g.az.size(); ++i)
			{
				const long double value = cuda_hv::coefficient(g.wa, i, g.wb, j);
				const auto square		= value * value;
				norm += square;
				if (degree + popcnt(g.az[i]) > 2)
					leakage += square;
			}
		}
		return std::isfinite(norm) && cuda_hv::within_roundoff(leakage, norm) ? orbitals : Mask{};
	}

	struct Layout
	{
		Mask orbitals;
		size_t bits, groups, entries;

		explicit Layout(Mask active)
			: orbitals(active),
			  bits(popcnt(active)),
			  groups((bits + group_bits - 1) / group_bits),
			  entries(groups ? ((groups - 1) << group_bits) + (size_t(1) << (bits - (groups - 1) * group_bits)) : 0)
		{
			static_assert(8 * (size_t(1) << group_bits) * ((max_orbitals + group_bits - 1) / group_bits)
						  <= size_t(UINT16_MAX) + 1);
		}

		bool profitable(size_t columns, size_t rank) const
		{
			return groups && groups < rank && columns * (rank - groups) > entries - groups;
		}

		template <class Data, class Parallel>
		void build(Data& result,
				   const Axes& g,
				   const Axis& axis,
				   size_t bucket,
				   size_t rows,
				   size_t cols,
				   const double* a,
				   size_t alpha_stride,
				   const double* b,
				   size_t beta_stride,
				   const Parallel& parallel_build) const
		{
			using Table			= Data;
			const bool identity = !g.az.empty() && !g.az.front();

			result.bits_used = bits;
			// Separate successive SIMD vectors by an odd cache-line stride.
			// Otherwise a complete 6-bit group spans exactly 64 lines and
			// every vector's copy of a hot key maps to the same L1 set.
			result.entries = entries | size_t(1);
			result.rows	   = rows;
			result.field.resize(product(1 + bits, rows));
			result.columns.resize(cols);
			const auto extra = groups > Table::inline_groups ? groups - Table::inline_groups : 0;
			result.extra.resize(product(extra, cols));

			// Keep all beta-only terms in the scalar. The remaining dependence on
			// each beta occupation n is linear because its parity is 1 - 2*n.
			std::vector<size_t> active;
			for (size_t j = 0; j < g.bz.size(); ++j)
				if (popcnt(g.bz[j]) <= 1)
					active.push_back(j);
			constexpr size_t batch = 256;
			const size_t jobs	   = (rows + batch - 1) / batch;
			parallel_build(jobs + (cols + batch - 1) / batch,
						   [&](size_t job)
						   {
							   if (job < jobs)
							   {
								   const size_t first = job * batch, last = std::min(rows, first + batch);
								   double* base = result.field.data();
								   std::fill(base + first, base + last, 0.);
								   size_t bit = 0;
								   for (auto j : active)
								   {
									   double values[batch]{};
									   for (size_t k = 0; k < g.wa.cols; ++k)
									   {
										   const auto offset = identity ? g.wa(0, k) : 0.;
										   const auto weight = g.wb(j, k);
#pragma omp simd
										   for (size_t r = first; r < last; ++r)
											   values[r - first] += (a[r + k * alpha_stride] - offset) * weight;
									   }
									   for (size_t r = first; r < last; ++r)
										   base[r] += values[r - first];
									   if (g.bz[j])
									   {
										   auto* step = base + (++bit) * rows;
										   for (size_t r = first; r < last; ++r)
											   step[r] = -2. * values[r - first];
									   }
								   }
							   }
							   else
							   {
								   const auto first = (job - jobs) * batch, last = std::min(cols, first + batch);
								   for (size_t j = first; j < last; ++j)
								   {
									   auto& col		= result.columns[j];
									   col				= {};
									   const auto state = extract_bits(axis.at(bucket, j), orbitals);
									   for (size_t i = 0; i < groups; ++i)
									   {
										   const size_t key = size_t(state >> (i * Table::bits)) & (Table::values - 1);
										   const uint16_t offset = 8 * (i * Table::values + key);
										   if (i < Table::inline_groups)
											   col.offsets[i] = offset;
										   else
											   result.extra[j * extra + i - Table::inline_groups] = offset;
									   }
								   }
								   // Runs may stop at a build-batch boundary. This also
								   // bounds their lengths for very large beta sectors.
								   if (groups == 3)
								   {
									   static_assert(batch <= UINT16_MAX);
									   for (size_t j = last; j-- > first;)
									   {
										   auto& current = result.columns[j].offsets;
										   current[3]	 = 1;
										   if (j + 1 < last)
										   {
											   const auto& next = result.columns[j + 1].offsets;
											   if (current[2] == next[2])
												   current[3] += next[3];
										   }
									   }
								   }
								   if (identity)
									   for (size_t k = 0; k < g.wa.cols; ++k)
										   for (size_t j = first; j < last; ++j)
											   result.columns[j].scalar += g.wa(0, k) * b[j + k * beta_stride];
							   }
						   });
		}
	};
}
