#pragma once
#include "base.hpp"
#include "table.hpp"
#include <chrono>
#include <fstream>
#include <ostream>
#include <sys/resource.h>
#include <unistd.h>
#include <utility>

inline uint64_t resident_bytes()
{
	std::ifstream statm("/proc/self/statm");
	uint64_t size	  = 0;
	uint64_t resident = 0;
	require(bool(statm >> size >> resident), "cannot read RSS from /proc/self/statm");
	long page_size = sysconf(_SC_PAGESIZE);
	require(page_size > 0, "cannot determine system page size");
	return product(resident, size_t(page_size));
}

inline rusage process_usage()
{
	rusage usage{};
	require(getrusage(RUSAGE_SELF, &usage) == 0, "cannot read process resource usage");
	return usage;
}

inline constexpr double seconds(const timeval& time)
{
	return double(time.tv_sec) + double(time.tv_usec) * 1e-6;
}

inline constexpr double mib(uint64_t bytes)
{
	return double(bytes) / (1024. * 1024.);
}

struct StepMetrics
{
	double wall_s			  = 0;
	double cpu_s			  = 0;
	double user_s			  = 0;
	double system_s			  = 0;
	uint64_t rss_before_bytes = 0;
	uint64_t rss_bytes		  = 0;
	uint64_t peak_rss_bytes	  = 0;
};

class StepTimer
{
	bool enabled;
	std::chrono::steady_clock::time_point start;
	rusage usage{};
	uint64_t rss = 0;

  public:
	explicit StepTimer(bool active = true) : enabled(active)
	{
		if (enabled)
		{
			rss	  = resident_bytes();
			usage = process_usage();
			start = std::chrono::steady_clock::now();
		}
	}

	StepMetrics finish() const
	{
		if (!enabled)
			return {};
		auto end  = std::chrono::steady_clock::now();
		auto last = process_usage();
		StepMetrics result;
		result.wall_s			= std::chrono::duration<double>(end - start).count();
		result.user_s			= seconds(last.ru_utime) - seconds(usage.ru_utime);
		result.system_s			= seconds(last.ru_stime) - seconds(usage.ru_stime);
		result.cpu_s			= result.user_s + result.system_s;
		result.rss_before_bytes = rss;
		result.rss_bytes		= resident_bytes();
		// Linux ru_maxrss is KiB and is a process-lifetime high-water mark.
		result.peak_rss_bytes = product(uint64_t(last.ru_maxrss), 1024);
		return result;
	}
};
