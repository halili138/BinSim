#pragma once
#include "bshu/svd2/cache.hpp"

namespace fci_fixture
{
	// CI order (alpha orbital, beta orbital): (0,0), (0,1), (1,0), (1,1).
	// The same occupation-basis Hamiltonian is used for every register encoding.
	inline constexpr double h[4][4] = {
		{ -1.25, 0.1875, -0.25, 0.125 },
		{ 0.1875, -0.25, 0.125, -0.25 },
		{ -0.25, 0.125, 0.25, 0.1875 },
		{ 0.125, -0.25, 0.1875, 1.25 },
	};

	inline double ground_energy()
	{
		Matrix<double> dense(4, 4);
		for (size_t i = 0; i < 4; ++i)
			for (size_t j = 0; j < 4; ++j)
				dense(i, j) = h[i][j];
		return eigen(dense).front();
	}

	inline void write(const std::string& path,
					  ham::Mapping mapping	   = ham::Mapping::JW,
					  const std::string& order = "aabb")
	{
		const SpaceHeader ci(2, 1, 1, 1, 0, order, { 0, 0 }, { 0, 0 }, {}, {}, mapping);
		svd2::Compiled<double> op;
		op.norb			   = ci.norb;
		op.order		   = order;
		op.options.mapping = mapping;

		// Diagonal 0.75 * (-1)^n_alpha0 + 0.5 * (-1)^n_beta0.
		auto& d = op.diagonal.emplace_back();
		d.az = d.bz = { 0, 1 };
		d.wa		= Matrix<double>(2, 2);
		d.wb		= Matrix<double>(2, 2);
		d.wa(1, 0)	= 0.75;
		d.wb(0, 0)	= 1.;
		d.wa(0, 1)	= 1.;
		d.wb(1, 1)	= 0.5;

		// A flip mask of 3 exchanges the two orbitals on a singly occupied axis.
		const auto hop = [&](Mask a, Mask b, double weight)
		{
			Matrix<double> unit(1, 1), core(1, 1);
			unit(0, 0) = 1.;
			core(0, 0) = weight;
			op.groups.push_back({ a, b, op.alpha.size(), op.beta.size(), std::move(core) });
			op.alpha.push_back({ a, kind(a, b), { 0 }, unit });
			op.beta.push_back({ b, kind(a, b), { 0 }, unit });
		};
		hop(3, 0, -0.25);
		hop(0, 3, 0.1875);
		hop(3, 3, 0.125);
		svd2::write_ham(path, ci, op);
	}
}
