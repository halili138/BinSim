#include "hvec_benchmark.hpp"

#if !defined(BINSIM_HVEC_BACKEND)
#error BINSIM_HVEC_BACKEND must select an Hvec backend
#elif BINSIM_HVEC_BACKEND == 1
#include "svd1/hvec_backend.hpp"
constexpr const char* backend_name	  = "svd1";
constexpr const char* executable_name = "binsim_hvec";
#elif BINSIM_HVEC_BACKEND == 2
#include "svd2/hvec_backend.hpp"
constexpr const char* backend_name	  = "svd2";
constexpr const char* executable_name = "binsim_hvec2";
#else
#error Unsupported BINSIM_HVEC_BACKEND
#endif

int main(int argc, char** argv)
{
	return hvec_benchmark::run_cli(
		argc,
		argv,
		backend_name,
		executable_name,
		[](const std::string& path) { return hvec_backend::load(path); },
		[](const auto& ham, const std::string& contraction) { return hvec_backend::make_kernel(ham, contraction); });
}
