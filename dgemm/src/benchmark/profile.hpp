#pragma once
#include "common/metrics.hpp"
#include "common/profiled_operator.hpp"
#include <optional>
#include <string_view>

namespace benchmark
{
	struct Sample
	{
		double wall_s;
		uint64_t peak_rss_bytes;
		int slowest_rank = 0;
		binsim::ProfileFields diagnostics;
	};

	struct ReferenceError
	{
		double relative_l2, max_abs;
	};

	struct Result
	{
		std::string_view backend;
		size_t dimension = 0;
		uint64_t seed	 = 0;
		binsim::ProfileFields plan, summary;
		Sample warmup{};
		std::vector<Sample> samples;
		double setup_s = 0, mean_hv_s = 0, output_norm = 0;
		std::optional<ReferenceError> reference_error;
		uint64_t peak_rss_bytes = 0;
	};

	namespace detail
	{
		struct Serial
		{
			void barrier() const
			{}

			void reduce(auto&) const
			{}

			double input_sum(double x) const
			{
				return x;
			}

			double maximum(double x) const
			{
				return x;
			}
		};

		inline Sample measure_hv(binsim::ProfiledExecution& op, binsim::Buffers b, const auto& group)
		{
			using Clock = std::chrono::steady_clock;
			op.before();
			group.barrier();
			const auto start = Clock::now();
			op.apply(std::span<const double>(b.input), b.output, b.diagnostics);
			const auto wall = std::chrono::duration<double>(Clock::now() - start).count();
			Sample sample{ wall, uint64_t(process_usage().ru_maxrss) * 1024, 0, {} };
			group.reduce(sample);
			sample.diagnostics = op.after(sample.slowest_rank, b.diagnostics);
			return sample;
		}
	}
}
