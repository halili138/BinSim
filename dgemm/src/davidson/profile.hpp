// Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// C++ adaptation of PySCF davidson.py. See third_party/pyscf/{LICENSE,NOTICE}.
#pragma once

#include <cstddef>
#include <functional>
#include <span>

namespace davidson
{
	struct Timings
	{
		double hv_s = 0, project_s = 0, ritz_s = 0, orth_s = 0, wall_s = 0;
	};

	struct Step
	{
		size_t icyc, space;
		double energy, de, residual;
		bool converged, restarted, restored;
		Timings timings;

		// The current Ritz vector is computed on demand inside the progress callback.
		std::function<std::span<const double>()> x0;
	};

	struct Result
	{
		bool converged = false;
		double energy = 0, residual = 0;
		size_t iterations = 0, restarts = 0, restores = 0, max_space = 0;
	};
}
