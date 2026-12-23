#pragma once
#include <cstddef>

#ifdef BINSIM_DGEMM_CONFIGURED
#include <binsim/dgemm-profile.hpp>
#endif

namespace svd2::windowed
{
	struct DgemmProfile
	{
		size_t cores_per_ccd	= 8;
		size_t cores_per_socket = 0;
	};

#ifdef BINSIM_DGEMM_PROFILE
	inline constexpr DgemmProfile dgemm_profile BINSIM_DGEMM_PROFILE;
#else
	inline constexpr DgemmProfile dgemm_profile{};
#endif

	static_assert(dgemm_profile.cores_per_ccd == 8, "The DGEMM topology profile requires eight cores per CCD");
	static_assert(dgemm_profile.cores_per_socket % dgemm_profile.cores_per_ccd == 0);
}
