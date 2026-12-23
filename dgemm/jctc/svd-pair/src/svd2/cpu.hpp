#pragma once

#include "base.hpp"
#include <map>
#include <string>

// CPU Hvec port from v1.12.1 at 57da721.
namespace svd2
{

	enum class CpuContraction
	{
		gather,
		gemm
	};

	// Group kinds retain their native values; all selects the normal fused apply.
	enum class CpuContractionStage
	{
		all		 = -1,
		diagonal = 0,
		pure_a	 = 1,
		pure_b	 = 2,
		mixed	 = 3
	};

	// Optional diagnostic passes change scheduling and accumulation order. Their
	// times must not be interpreted as an additive breakdown of normal apply.
	struct CpuStageTimes
	{
		double diagonal_s = 0;
		double pure_a_s	  = 0;
		double pure_b_s	  = 0;
		double mixed_s	  = 0;
		double total_s	  = 0;
	};

	inline const char* cpu_backend_name(CpuContraction backend)
	{
		return backend == CpuContraction::gather ? "gather" : "gemm";
	}

	inline CpuContraction cpu_backend(const std::string& name)
	{
		require(name == "gather" || name == "gemm", "run.backend must be gather or gemm");
		return name == "gemm" ? CpuContraction::gemm : CpuContraction::gather;
	}

	// Observational metadata. Counts describe the prepared plan, not measured speed.
	struct CpuBackendInfo
	{
		std::string requested = "gather";
		std::string effective = "gather";
		std::string fallback_reason;
		std::string scope = "complete CPU gather";
		std::string blas_config;
		std::string blas_core;
		std::map<std::string, uint64_t> counts;
		std::map<std::string, double> values;
	};

} // namespace svd2
