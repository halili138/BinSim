#pragma once
#include "profile.hpp"
#include <array>

namespace benchmark::detail
{
	using binsim::Segment;

	inline void normalize(std::span<double> input, std::span<const Segment> parts, auto square, const auto& group)
	{
		const auto norm = std::sqrt(group.input_sum(square));
		require(norm > 0 && std::isfinite(norm), "Invalid Hv input norm");
		const double scale = double(1. / norm);
		for (const auto& part : parts)
		{
#pragma omp parallel for simd schedule(static) if (parallel : part.count >= 4096)
			for (size_t i = 0; i < part.count; ++i)
				input[part.local + i] *= scale;
		}
	}

	// Read reference data in canonical order without allocating a second CI vector.
	inline void check(Result& result,
					  std::span<const double> output,
					  const binsim::ProfiledExecution& op,
					  const auto& read_reference,
					  const auto& group)
	{
		enum
		{
			norm2,
			reference2,
			error2
		};

		double sums[3]{};
		double maximum = 0;
		double square  = 0.;
#pragma omp parallel for schedule(static) reduction(+ : square)
		for (size_t i = 0; i < output.size(); ++i)
			square += output[i] * output[i];
		sums[norm2] = square;
		if (read_reference)
		{
			std::array<double, 8192> reference;
			for (const auto& part : op.segments())
				for (size_t first = 0; first < part.count; first += reference.size())
				{
					const size_t count = std::min(reference.size(), part.count - first);
					read_reference(part.global + first, std::span(reference).first(count));
					for (size_t i = 0; i < count; ++i)
					{
						const auto at	   = first + i;
						const auto x	   = output[part.index(at)];
						const double delta = x - reference[i];
						sums[reference2] += reference[i] * reference[i];
						sums[error2] += delta * delta;
						maximum = std::max(maximum, std::abs(delta));
					}
				}
		}
		group.reduce(sums);
		result.output_norm = std::sqrt(sums[norm2]);
		require(std::isfinite(result.output_norm), "Nonfinite Hv output norm");
		if (read_reference)
		{
			const double relative_l2 = std::sqrt(sums[reference2] ? sums[error2] / sums[reference2] : sums[error2]);
			const double max_abs	 = group.maximum(maximum);
			require(std::isfinite(sums[reference2]) && relative_l2 <= 1e-12 && max_abs <= 1e-12,
					"Hv differs from reference");
			result.reference_error = ReferenceError{ relative_l2, max_abs };
		}
	}
}
