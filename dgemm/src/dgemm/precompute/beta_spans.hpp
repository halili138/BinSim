#pragma once

#include "mixed_tables.hpp"

namespace svd2::windowed::precompute
{
	inline Mask orbitals_between(Mask flip)
	{
		const Mask low = flip & -flip;
		return (flip ^ low) - 2 * low;
	}
}
