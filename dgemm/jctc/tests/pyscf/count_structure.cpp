// Count the SVD2 scalar arrays and determinant sectors for the all-electron nitrogen series.
#include "bshu/blas_threads.hpp"
#include "bshu/svd2/compiler.hpp"
#include "bshu/svd1/cache.hpp"
#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>

static uint64_t binomial(int n, int k)
{
	if (k < 0 || k > n)
		return 0;
	uint64_t count = 1;
	for (int i = 1; i <= std::min(k, n - k); ++i)
		count = count * (n - i + 1) / i;
	return count;
}

static auto irrep_counts(const std::vector<uint64_t>& labels, int electrons)
{
	using Counts = std::array<uint64_t, 8>;
	std::vector<Counts> ways(electrons + 1);
	ways[0][0] = 1;
	for (auto label : labels)
		for (int occupied = electrons; occupied >= 1; --occupied)
			for (size_t irrep = 0; irrep < ways[occupied].size(); ++irrep)
				ways[occupied][irrep] += ways[occupied - 1][irrep ^ label];
	return ways[electrons];
}

struct AxisCounts
{
	uint64_t dimensions			   = 0;
	uint64_t spectator_dimension   = 0;
	uint64_t mixed_phases		   = 0;
	uint64_t pure_active_phases	   = 0;
	uint64_t pure_spectator_phases = 0;
};

static AxisCounts count_axis(const std::vector<svd2::Factor<double>>& factors, int n, int electrons)
{
	AxisCounts counts;
	for (const auto& factor : factors)
	{
		const int flips = std::popcount(factor.mask);
		require(flips % 2 == 0, "unexpected odd flip count");
		const size_t dim	 = factor.q.cols;
		const uint64_t edges = binomial(flips, flips / 2) * binomial(n - flips, electrons - flips / 2);
		counts.dimensions += dim;
		if (!flips)
		{
			counts.spectator_dimension = dim;
			counts.pure_spectator_phases += edges * dim;
		}
		else if (factor.kind == kind(Mask(1), Mask(1)))
			counts.mixed_phases += edges * dim;
		else
			counts.pure_active_phases += edges * dim;
	}
	return counts;
}

int main(int argc, char** argv)
try
{
	require(argc >= 4, "usage: count_structure structure.csv group-shapes.csv CASE/integrals.bin ...");
	pin_openblas_single_thread();
	std::ofstream summary(argv[1]), shapes(argv[2]);
	summary.exceptions(std::ios::badbit | std::ios::failbit);
	shapes.exceptions(std::ios::badbit | std::ios::failbit);
	summary << "system,norb,nalpha,nbeta,spin_strings,ag_determinants,diagonal_rank,nondiagonal_groups,"
			   "alpha_keys,beta_keys,alpha_dimensions,beta_dimensions,alpha_spectator,beta_spectator,"
			   "mixed_phase_entries,pure_active_phase_entries,pure_spectator_phase_entries,"
			   "phase_entries,core_entries,diagonal_entries,discarded,shared_error\n"
			<< std::setprecision(17);
	shapes << "system,alpha_flips,beta_flips,group_rank,alpha_dimension,beta_dimension,groups\n";
	for (int i = 3; i < argc; ++i)
	{
		const auto system = std::filesystem::path(argv[i]).parent_path().filename().string();
		const auto in	  = read_integrals(argv[i]);
		require(in.order == "aabb" && in.physical_irreps == 8 && in.na == 7 && in.nb == 7 && in.a_labels == in.b_labels,
				"expected restricted all-electron nitrogen integrals in D2h and aabb order");
		const auto irrep			= irrep_counts(in.a_labels, in.na);
		const uint64_t spin_strings = std::accumulate(irrep.begin(), irrep.end(), uint64_t(0));
		require(spin_strings == binomial(in.norb, in.na), "irrep string counts do not sum to the fixed-spin axis size");
		const uint64_t ag_determinants = std::inner_product(irrep.begin(), irrep.end(), irrep.begin(), uint64_t(0));

		std::cerr << system << ": compiling " << in.norb << " orbitals\n";
		CompileOptions options;
		options.jw_tol = options.svd_tol = 1e-12;
		auto first						 = compile(in, options);
		std::map<std::pair<Mask, Mask>, size_t> ranks;
		for (const auto& group : first.groups)
			ranks.emplace(std::pair{ group.ax, group.bx }, group.wa.cols);
		const auto shared		 = svd2::share(std::move(first));
		const auto diagonal_rank = ranks.at({ 0, 0 });
		const LabelMasks label_mask(in.a_labels);
		uint64_t cores = 0;
		std::map<std::array<size_t, 5>, size_t> histogram;
		for (const auto& group : shared.groups)
		{
			require(label_mask(group.ax) == label_mask(group.bx), "group does not conserve the molecular irrep");
			const auto& core = group.core;
			++histogram[{ size_t(std::popcount(group.ax)),
						  size_t(std::popcount(group.bx)),
						  ranks.at({ group.ax, group.bx }),
						  core.rows,
						  core.cols }];
			cores += core.data.size();
		}
		for (const auto& [shape, count] : histogram)
		{
			shapes << system;
			for (auto value : shape)
				shapes << ',' << value;
			shapes << ',' << count << '\n';
		}
		const auto a			  = count_axis(shared.alpha, in.norb, in.na);
		const auto b			  = count_axis(shared.beta, in.norb, in.nb);
		const auto mixed		  = a.mixed_phases + b.mixed_phases;
		const auto pure_active	  = a.pure_active_phases + b.pure_active_phases;
		const auto pure_spectator = a.pure_spectator_phases + b.pure_spectator_phases;
		const auto diagonal		  = 2 * spin_strings * diagonal_rank;
		summary << system << ',' << in.norb << ',' << in.na << ',' << in.nb << ',' << spin_strings << ','
				<< ag_determinants << ',' << diagonal_rank << ',' << shared.groups.size() << ',' << shared.alpha.size()
				<< ',' << shared.beta.size() << ',' << a.dimensions << ',' << b.dimensions << ','
				<< a.spectator_dimension << ',' << b.spectator_dimension << ',' << mixed << ',' << pure_active << ','
				<< pure_spectator << ',' << mixed + pure_active + pure_spectator << ',' << cores << ',' << diagonal
				<< ',' << shared.discarded << ',' << shared.shared_error << '\n'
				<< std::flush;
		shapes << std::flush;
	}
	return 0;
}
catch (const std::exception& e)
{
	std::cerr << e.what() << '\n';
	return 1;
}
