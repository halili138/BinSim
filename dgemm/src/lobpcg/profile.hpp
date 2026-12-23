#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <vector>

namespace lobpcg
{
	enum class Phase : size_t
	{
		Validation,
		Operator,
		Residual,
		Precondition,
		Orthogonalization,
		Projection,
		Eigensolve,
		Update,
		Count
	};
	inline constexpr size_t phase_count = size_t(Phase::Count);

	struct Timings
	{
		bool enabled = false;
		std::array<double, phase_count> seconds{};
	};

	enum class Status
	{
		Iterating,
		Converged,
		IterationLimit,
		Stagnated
	};

	struct Result
	{
		Status status = Status::Iterating;
		std::vector<double> eigenvalues, residual_norms;
		size_t iterations			 = 0;
		size_t operator_applications = 0; // Individual vectors, including refreshes.
		size_t residual_refreshes	 = 0;
		size_t dropped_directions	 = 0;
		Timings timings;
	};

	namespace detail
	{
		using Clock = std::chrono::steady_clock;

		class Timer
		{
			Timings& timings;
			size_t phase;
			Clock::time_point start{};

		  public:
			Timer(Timings& t, Phase p) : timings(t), phase(size_t(p))
			{
				if (timings.enabled)
					start = Clock::now();
			}

			~Timer()
			{
				if (timings.enabled)
					timings.seconds[phase] += std::chrono::duration<double>(Clock::now() - start).count();
			}
		};
	}
}
