#pragma once
#include "bshu/base.hpp"
#include <array>
#include <span>
#include <optional>
#include <tuple>

namespace lobpcg
{
	// X contains the initial block. The iteration overwrites all five work blocks.
	template <class Vector>
	struct Workspace
	{
		std::span<Vector> x, ax, p, ap, w, aw;
	};
}

namespace lobpcg::detail
{
	template <class T>
	struct CompensatedSum
	{
		T value{}, correction{};

		void add(T term);
	};

	enum SearchMoment : size_t
	{
		XNorm2,
		WNorm2,
		PNorm2,
		XW,
		XP,
		WP,
		XHX,
		WHX,
		XHP,
		WHP,
		PHP,
		Residual2,
		SearchMomentCount
	};

	using SearchMoments = std::array<CompensatedSum<double>, SearchMomentCount>;

	// Merge scaled sums of squares without squaring the vector's magnitude.
	struct ScaledSquares
	{
		double scale = 0, sum = 0;

		void merge(double other_scale, double other_sum);
		double value() const;
	};

	struct alignas(64) NormPartial
	{
		ScaledSquares squares;
		int invalid = 0;
	};
}

namespace lobpcg::precompute
{
	template <class Vector>
	struct Search
	{
		std::vector<const Vector*> basis, images;
		std::vector<Vector*> destinations, adestinations;

		void clear() noexcept
		{
			basis.clear();
			images.clear();
			destinations.clear();
			adestinations.clear();
		}
	};

	struct Space
	{
		std::optional<AlignedVector<double>> diagonal;

		// Reused by shape. Each solve replaces the initial values with Ritz vectors.
		std::vector<AlignedVector<double>> states;
		// AX, P, AP, W and AW are computed afresh in reusable storage.
		std::vector<AlignedVector<double>> scratch;
		// Only the capacity is reused. Each solve supplies its own vector addresses.
		std::vector<std::span<double>> views;
		std::tuple<Search<std::span<double>>, Search<std::span<Complex>>> search;

		// Real and complex solves have independent slots. Logical dimensions
		// follow the current Ritz subspace, while capacities survive restarts.
		using Matrices = std::tuple<Matrix<double>, Matrix<Complex>>;
		Matrices projected, update, residual;
		Matrix<double> compact_gram;
		Matrix<long double> coefficients;
		std::vector<double> ritz_values;

		// Worker columns are padded to whole cache lines. No reduced values
		// or compensation terms may be reused by the next operation.
		std::vector<detail::NormPartial> norm_partials;
		AlignedVector<detail::SearchMoments> search_partials;
		std::tuple<Matrix<detail::CompensatedSum<double>>, Matrix<detail::CompensatedSum<Complex>>> gram_sums;
		Matrices combine_rows;
	};
}
