#include "lobpcg/backend.hpp"
#include "lobpcg/framework.hpp"
#include "davidson/backend.hpp"
#include "davidson/framework.hpp"
#include "bshu/blas_threads.hpp"
#include "bshu/local_blocks.hpp"
#include "bshu/staged_file.hpp"
#include "bshu/svd2/cache.hpp"
#include "common/svd2/diagonal.hpp"
#include "fci_fixture.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace
{
	// Physical labels select (0,0) and (1,1), with H = [[-1, .75], [.75, 1]].
	// Virtual labels keep all four determinants and use a constant diagonal.
	void write_flip(const std::string& path, bool c1)
	{
		const auto ci = c1 ? SpaceHeader(2, 1, 1, 1, 0, "aabb", { 0, 0 }, { 0, 0 }, { 1, 0 }, { 1, 0 })
						   : SpaceHeader(2, 1, 1, 2, 0, "aabb", { 0, 1 }, { 0, 1 });
		svd2::Compiled<double> op;
		op.norb	 = ci.norb;
		op.order = ci.order;
		Matrix<double> unit(1, 1), flip(1, 1);
		unit(0, 0) = 1.;
		flip(0, 0) = .75;
		auto& d	   = op.diagonal.emplace_back();
		d.az	   = { c1 ? Mask(0) : Mask(1) };
		d.bz	   = { 0 };
		d.wa = d.wb = unit;
		op.alpha.push_back({ 3, kind(3, 3), { 0 }, unit });
		op.beta.push_back({ 3, kind(3, 3), { 0 }, unit });
		op.groups.push_back({ 3, 3, 0, 0, flip });
		svd2::write_ham(path, ci, op);
	}

	auto bind_hv(const auto& backend, bshu::InputBuilder& input)
	{
		return backend.bind(input);
	}

	auto layout(bshu::InputBuilder& input, const binsim::LinearOperator& op)
	{
		const auto owned = input.blocks();
		bshu::check_partition(input.basis(), owned, op);
		return owned;
	}

	auto diagonal(auto& make,
				  bshu::InputBuilder& input,
				  const binsim::LinearOperator& op,
				  std::span<const size_t> owned)
	{
		return make.diagonal(op.local_size(),
							 op.collective(),
							 [&](std::span<double> dst)
							 { svd2::expand_diagonal(input.basis(), input.diagonal(), owned, dst); });
	}

	void reject_input(const std::string& path, const char* message)
	{
		const auto& backend = lobpcg::backend("dgemm");
		bool rejected		= false;
		try
		{
			bshu::InputSpace source(path);
			bshu::InputBuilder input(source);
			const auto op	 = bind_hv(backend, input);
			const auto owned = layout(input, *op);
			lobpcg::precompute::Space tables;
			lobpcg::precompute::Builder make(tables);
			diagonal(make, input, *op, owned);
		}
		catch (const std::runtime_error&)
		{
			rejected = true;
		}
		require(rejected, message);
	}

	void check_invalid_inputs(const std::string& path)
	{
		const StagedFile alternate(path);

		// Finite factors overflow on expansion. Only the owner of the single block sees the
		// nonfinite values, but even empty ranks must reject the diagonal.
		const SpaceHeader ci(2, 1, 1, 1, 0, "aabb", { 0, 0 }, { 0, 0 });
		svd2::Compiled<double> op;
		op.norb	 = ci.norb;
		op.order = ci.order;
		auto& d	 = op.diagonal.emplace_back();
		d.az = d.bz = { 0 };
		d.wa = d.wb = Matrix<double>(1, 1);
		d.wa(0, 0)	= std::numeric_limits<double>::max();
		d.wb(0, 0)	= 2.;
		svd2::write_ham(alternate.temp.string(), ci, op);
		reject_input(alternate.temp.string(), "Nonfinite diagonal accepted");
	}

	void check_initialization(const Space& ci,
							  const binsim::LinearOperator& op,
							  std::span<const size_t> owned,
							  size_t hf)
	{
		// v1.10.1 SplitMix64 stream in global determinant order, seed 2026.
		constexpr std::array stream{ 0x1.6e71566246522p-1,
									 -0x1.d0db6084b2b00p-5,
									 0x1.56b8f3ae6f15cp-2,
									 -0x1.d7f6c752a5f00p-3 };
		const size_t n = op.local_size();
		AlignedVector<double> x(n), y(n);
		const auto check = [&](auto expected)
		{
			size_t local = 0;
			bool matches = x == y;
			for (size_t id : owned)
			{
				const auto& block = ci.blocks.at(id);
				for (size_t i = 0; i < block.na * block.nb; ++i)
					matches &= x.at(local++) == expected(block.offset + i);
			}
			require(op.collective().all(matches && local == n), "Initial state differs from global CI order");
		};
		lobpcg::initial::random(ci, owned, x, 2026);
		davidson::initial::random(ci, owned, y, 2026);
		check([&](size_t i) { return stream.at(i); });
		lobpcg::initial::hf(ci, owned, x);
		davidson::initial::hf(ci, owned, y);
		check([=](size_t i) { return double(i == hf); });
	}

	void diagonal_guess(const Space& ci,
						const binsim::LinearOperator& op,
						std::span<const size_t> owned,
						std::span<const double> diagonal,
						std::span<double> state)
	{
		const auto index = davidson::detail::diagonal_minimum(ci, owned, diagonal, op.collective());
		davidson::initial::determinant(ci, owned, state, index);
		if (ci.physical_irreps == 1)
			davidson::detail::perturb_endpoints(ci, owned, state);
	}

	void verify(const Space& ci,
				binsim::LinearOperator& op,
				std::span<const size_t> owned,
				std::span<const double> diagonal,
				const char* solver,
				std::string_view backend,
				bool pair,
				std::span<const double> state,
				double energy,
				double residual)
	{
		const auto& comm = op.collective();
		const auto n	 = state.size();
		require(op.dimension() == (pair ? 2u : 4u) && n == op.local_size() && n == diagonal.size(),
				"Unexpected FCI dimensions");
		uint64_t active = n != 0;
		comm.sum({ &active, 1 });
		require(active == uint64_t(std::min(comm.size(), pair ? 2 : 1)), "Unexpected FCI block distribution");

		// Probe the global determinant order without assuming which rank owns each block.
		AlignedVector<double> work(n), column(n);
		for (size_t i = 0; i < op.dimension(); ++i)
		{
			lobpcg::initial::determinant(ci, owned, work, i);
			const double expected = pair ? (i ? 1. : -1.) : fci_fixture::h[i][i];
			double entry		  = std::inner_product(work.begin(), work.end(), diagonal.begin(), 0.);
			comm.sum({ &entry, 1 });
			require(std::abs(entry - expected) < 1e-13, "Incorrect FCI diagonal");

			op.apply(work, column);
			size_t local = 0;
			for (size_t id : owned)
			{
				const auto& block = ci.blocks.at(id);
				for (size_t j = 0; j < block.na * block.nb; ++j)
				{
					const auto row	 = block.offset + j;
					const auto value = pair ? (row == i ? expected : .75) : fci_fixture::h[row][i];
					require(std::abs(column.at(local++) - value) < 1e-13, "Incorrect FCI operator column");
				}
			}
		}

		op.apply(state, work);
		double norms[2]{};
		for (size_t i = 0; i < n; ++i)
		{
			norms[0] += square(state[i]);
			norms[1] += square(work[i] - energy * state[i]);
		}
		comm.sum(norms);
		const auto actual = std::sqrt(norms[1]);
		const auto exact  = pair ? -1.25 : fci_fixture::ground_energy();
		if (!comm.rank())
			std::cout << std::setprecision(17) << solver << " hv=" << backend << " ranks=" << comm.size()
					  << " active=" << active << " dim=" << op.dimension() << " energy=" << energy << " exact=" << exact
					  << " norm2=" << norms[0] << " residual=" << actual << '\n';
		require(std::abs(energy - exact) < 1e-11 && std::abs(norms[0] - 1.) < 1e-11, "Incorrect FCI ground state");
		require(actual < 1e-7 && std::abs(actual - residual) < 1e-11, "Incorrect FCI residual");
	}

	void solve(const std::string& path, bool pair, std::string_view name)
	{
		bshu::InputSpace source(path);
		bshu::InputBuilder input(source);
		const auto& ci = input.basis();
		require(&input.basis() == &ci && !input.factor_reads() && !input.diagonal_reads(),
				"Basis-only request loaded factors or rebuilt CI axes");
		const auto hv	 = pair ? bind_hv(davidson::backend(name), input) : bind_hv(lobpcg::backend(name), input);
		const auto owned = layout(input, *hv);
		auto& op		 = *hv;
		const auto n	 = op.local_size();
		require(input.factor_reads() == 1 && input.diagonal_reads() == 1
					&& input.diagonal().data() == input.factors().diagonal.data(),
				"Hv did not reuse the input factors");
		const auto backend = name;
		require(input.blocks().data() == owned.data(), "Serial block table was rebuilt");
		if (!pair)
			check_initialization(ci, op, owned, 0);

		const auto* raw = input.diagonal().data();
		input.release_off_diagonal();
		require(input.diagonal().data() == raw && input.diagonal_reads() == 1,
				"Releasing Hv factors replaced the shared diagonal");
		// Both solvers borrow the same operator and input, but own separate diagonals.
		lobpcg::precompute::Space lob;
		davidson::precompute::Space dav;
		lobpcg::precompute::Builder build_lob(lob);
		davidson::precompute::Builder build_dav(dav);
		const auto l = diagonal(build_lob, input, op, owned);
		const auto d = diagonal(build_dav, input, op, owned);
		require(op.collective().all((!n || l.data() != d.data()) && std::ranges::equal(l, d)),
				"Solver diagonals alias or differ");
		input.release_diagonal();

		{
			const auto diag = diagonal(build_lob, input, op, owned);
			require(diag.data() == l.data(), "Rebuilt LOBPCG diagonal");
			auto& states = build_lob.states(1, n, op.collective());
			lobpcg::initial::random(ci, owned, states.front(), 2026);
			const auto r = lobpcg::solve(build_lob, op, diag, states);
			require(r.status == lobpcg::Status::Converged && states.size() == 1, "LOBPCG did not converge");
			verify(ci,
				   op,
				   owned,
				   diag,
				   "lobpcg",
				   backend,
				   pair,
				   states.front(),
				   r.eigenvalues.at(0),
				   r.residual_norms.at(0));

			// Reuse the same allocations with a fresh HF guess. Stop before any update so
			// stale Ritz vectors cannot pass by converging back to the same root.
			if (pair)
			{
				const auto* data	= states.front().data();
				const auto* scratch = lob.scratch.front().data();
				std::ranges::fill(states.front(), std::numeric_limits<double>::quiet_NaN());
				auto& initial = build_lob.states(1, n, op.collective());
				lobpcg::initial::hf(ci, owned, initial.front());
				lobpcg::Options options;
				options.max_iterations = 0;
				const auto hf		   = lobpcg::solve(build_lob, op, diag, initial, options);
				require(hf.status == lobpcg::Status::IterationLimit && hf.eigenvalues.at(0) == -1.
							&& hf.residual_norms.at(0) == .75 && initial.front().data() == data
							&& lob.scratch.front().data() == scratch,
						"Stale or rebuilt LOBPCG workspace");
			}
		}
		{
			const auto diag = diagonal(build_dav, input, op, owned);
			require(diag.data() == d.data(), "Rebuilt Davidson diagonal");
			auto& state = build_dav.state(n, op.collective());
			diagonal_guess(ci, op, owned, diag, state);
			const auto r = davidson::solve(build_dav, op, diag, state);
			require(r.converged, "Davidson did not converge");
			verify(ci, op, owned, diag, "davidson", backend, pair, state, r.energy, r.residual);
			if (pair)
			{
				const auto* data  = state.data();
				const auto* space = dav.subspace.get();
				std::ranges::fill(state, std::numeric_limits<double>::quiet_NaN());
				auto& initial = build_dav.state(n, op.collective());
				davidson::initial::hf(ci, owned, initial);
				davidson::Options options;
				// Stop at the first residual (.75 squared), without reducing subspace capacity.
				options.lindep = .75;
				const auto hf  = davidson::solve(build_dav, op, diag, initial, options);
				require(!hf.converged && hf.iterations == 1 && hf.energy == -1. && hf.residual == .75
							&& initial.data() == data && dav.subspace.get() == space,
						"Stale or rebuilt Davidson workspace");
			}
		}
		require(&input.basis() == &ci && input.factor_reads() == 1 && input.diagonal_reads() == 1,
				"CI basis or factors reread between solvers");
	}

	void check_c1_guess(const std::string& path)
	{
		bshu::InputSpace source(path);
		bshu::InputBuilder input(source);
		const auto hv	 = bind_hv(davidson::backend("dgemm"), input);
		const auto owned = layout(input, *hv);
		const auto& ci	 = input.basis();
		auto& op		 = *hv;
		davidson::precompute::Space tables;
		davidson::precompute::Builder make(tables);
		const auto diag = diagonal(make, input, op, owned);
		check_initialization(ci, op, owned, 3);
		require(op.dimension() == 4, "Expected all four C1 determinants");
		require(op.collective().all(std::ranges::all_of(diag, [](double value) { return value == 1.; })),
				"Expected a degenerate C1 diagonal");
		AlignedVector<double> guess(op.local_size()), unit(op.local_size());
		diagonal_guess(ci, op, owned, diag, guess);
		// Both axes use reversed virtual labels. BSHU stores (1,1), (1,0),
		// (0,1), (0,0). A tie must still choose the unblocked first determinant.
		double packed[4]{};
		for (size_t i = 0; i < op.dimension(); ++i)
		{
			davidson::initial::determinant(ci, owned, unit, i);
			packed[i] = std::inner_product(guess.begin(), guess.end(), unit.begin(), 0.);
		}
		op.collective().sum(packed);
		require(packed[3] == 1. + 1e-5 && packed[0] == -1e-5 && packed[1] == 0. && packed[2] == 0.,
				"Incorrect C1 tie-breaking or endpoint perturbations");
	}
}

int main(int argc, char** argv)
{
	int rank = 0;
	try
	{
		pin_openblas_single_thread();
		require(argc == 2, "Usage: fci NEW_TEMPORARY.ham");
		const std::string path = argv[1];
		if (!rank)
			require(!std::filesystem::exists(path), "Refusing to overwrite an existing Hamiltonian");
		for (bool pair : { false, true })
		{
			if (!rank)
				pair ? write_flip(path, false) : fci_fixture::write(path);
			if (!pair)
				check_invalid_inputs(path);
			solve(path, pair, "dgemm");
		}
		if (!rank)
			write_flip(path, true);
		check_c1_guess(path);
		if (!rank)
			std::filesystem::remove(path);
	}
	catch (const std::exception& e)
	{
		std::cerr << "rank " << rank << ": " << e.what() << '\n';
		return 1;
	}
}
