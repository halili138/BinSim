#pragma once
#include "bshu/base.hpp"
#include <random>
#include <span>
#include <type_traits>

namespace binsim::reference::detail
{
	// SplitMix64 indexed by global determinant, independent of rank count and block order.
	inline double random_value(size_t index, uint64_t seed)
	{
		uint64_t value = seed + (index + 1) * UINT64_C(0x9e3779b97f4a7c15);
		value		   = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
		value		   = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
		return double((value ^ (value >> 31)) >> 11) * 0x1.0p-52 - 1.;
	}

	template <class Value>
	void fill(std::span<double> output, size_t first, Value value)
	{
#pragma omp parallel for simd schedule(static) if (parallel : output.size() >= 4096)
		for (size_t i = 0; i < output.size(); ++i)
			output[i] = value(first + i);
	}

	// Preserve the benchmark stream in canonical order, including permuted columns.
	template <class Sum, class Segment>
	Sum random_segments(std::span<double> output,
						size_t dimension,
						std::span<const Segment> parts,
						std::mt19937_64& rng)
	{
		size_t offset												= 0;
		std::conditional_t<std::is_void_v<Sum>, double, Sum> square = 0;
		const auto next												= [&]
		{
			const double x = double(rng() >> 11) * 0x1.0p-52 - 1.;
			if constexpr (!std::is_void_v<Sum>)
				square += static_cast<Sum>(x) * x;
			return x;
		};
		for (const auto& part : parts)
		{
			require(part.global >= offset && part.global <= dimension && part.count <= dimension - part.global
						&& part.local <= output.size() && part.count <= output.size() - part.local,
					"Invalid Hv vector segment");
			rng.discard(part.global - offset);
			const auto values = output.subspan(part.local, part.count);
			if (part.columns.empty())
			{
				for (double& x : values)
					x = next();
			}
			else
			{
				require(part.count % part.columns.size() == 0
							&& std::ranges::all_of(part.columns, [&](auto i) { return i < part.columns.size(); }),
						"Invalid Hv column mapping");
				for (size_t row = 0; row < part.count; row += part.columns.size())
					for (auto column : part.columns)
						values[row + column] = next();
			}
			offset = part.global + part.count;
		}
		if constexpr (!std::is_void_v<Sum>)
			return square;
	}
}
