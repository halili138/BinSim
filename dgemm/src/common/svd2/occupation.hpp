#pragma once

#include "block_pair.hpp"
#include "bshu/svd2/compiler.hpp"

namespace svd2::cuda_hv
{
	inline double parity(Mask z, Mask source)
	{
		return (popcnt(z & source) & 1) ? -1. : 1.;
	}

	inline double polynomial(Mask source, std::span<const Mask> masks, std::span<const double> coefficients)
	{
		double result = 0.;
		for (size_t z = 0; z < masks.size(); ++z)
			result += parity(masks[z], source) * coefficients[z];
		return result;
	}

	inline double coefficient(const Matrix<double>& a, size_t z, const Matrix<double>& b, size_t w)
	{
		double value = 0.;
		for (size_t k = 0; k < a.cols; ++k)
			value += a(z, k) * b(w, k);
		return value;
	}

	inline bool within_roundoff(long double leakage, long double norm)
	{
		constexpr long double epsilon = 64 * std::numeric_limits<double>::epsilon();
		return leakage <= epsilon * epsilon * norm;
	}

	inline size_t bucket_size(const Axis& axis, size_t bucket)
	{
		return axis.offsets[bucket + 1] - axis.offsets[bucket];
	}

	inline uint32_t local_row(const Axis& axis, size_t bucket, Mask state)
	{
		const auto found = std::lower_bound(axis.strings.begin(), axis.strings.end(), state);
		require(found != axis.strings.end() && *found == state, "CUDA Hv occupation is outside its axis");
		const auto row = axis.positions[found - axis.strings.begin()];
		require(axis.offsets[bucket] <= row && row < axis.offsets[bucket + 1],
				"CUDA Hv occupation is outside its bucket");
		return uint32_t(row - axis.offsets[bucket]);
	}

	template <class Visit>
	void visit_excitation(const Axis& axis, size_t from, size_t to, Mask flip, Visit&& visit)
	{
		const int count = popcnt(flip);
		if ((count & 1) || (axis.labels[from] ^ axis.labels[to]) != axis.label_masks(flip))
			return;
		for (uint32_t row = 0; row < bucket_size(axis, to); ++row)
		{
			const Mask target = axis.at(to, row);
			if (2 * popcnt(target & flip) == count)
			{
				const Mask source = target ^ flip;
				visit(row, local_row(axis, from, source), source);
			}
		}
	}

	struct PureBuckets
	{
		const Axis& moving;
		const Axis& spectator;
		size_t from, to, spectator_bucket;
		Mask shift;
	};

	inline PureBuckets pure_buckets(BlockPair pair, Spin spin)
	{
		const auto& from = pair.from();
		const auto& to	 = pair.to();
		if (spin == Spin::alpha)
		{
			require(from.bi == to.bi, "pure alpha requires an unchanged beta bucket");
			return { pair.space.alpha, pair.space.beta, from.ai, to.ai, from.bi, from.ga ^ to.ga };
		}
		require(from.ai == to.ai, "pure beta requires an unchanged alpha bucket");
		return { pair.space.beta, pair.space.alpha, from.bi, to.bi, from.ai, from.gb ^ to.gb };
	}
}
