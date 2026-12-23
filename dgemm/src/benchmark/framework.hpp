#pragma once
#include "profile.hpp"
#include "vector.hpp"
#include <chrono>

namespace benchmark
{
	using Clock = std::chrono::steady_clock;

	// All samples use the same normalized input.
	inline Result run(binsim::ProfiledExecution& op,
					  binsim::Buffers buffers,
					  const auto& group,
					  const auto& reference,
					  size_t count,
					  Clock::time_point start = Clock::now())
	{
		op.ready(buffers);
		Result result;
		result.setup_s = std::chrono::duration<double>(Clock::now() - start).count();
		group.reduce(result.setup_s);
		result.plan = op.describe();
		result.samples.reserve(count);
		result.warmup		  = detail::measure_hv(op, buffers, group);
		result.peak_rss_bytes = result.warmup.peak_rss_bytes;
		for (size_t i = 0; i < count; ++i)
		{
			const auto& sample = result.samples.emplace_back(detail::measure_hv(op, buffers, group));
			result.mean_hv_s += sample.wall_s;
			result.peak_rss_bytes = std::max(result.peak_rss_bytes, sample.peak_rss_bytes);
		}
		result.summary = op.complete(buffers);
		result.mean_hv_s /= count;
		detail::check(result, buffers.output, op, reference, group);
		return result;
	}
}
